"""Make the input of the tutorial "A realistic patient": a CT and organ masks on the simulation's grid.

    python docs/tutorials/data/prepare_patient.py

Needs PyTomography (for the data), pydicom and Matplotlib; spectmc itself needs none of them. The data are PyTomography's
tutorial dataset ``SPECT/Lu177-PSMA-GEDisc``: the CT of a patient's Lu-177-PSMA SPECT/CT (GE Discovery 670 Pro) and
the organs TotalSegmentator drew on it, as an RT structure set. This script

1. reads the CT in Hounsfield units and draws the structures wanted on its grid;
2. cuts 566 mm of the patient, from the liver to the bladder, and resamples it to 128 x 128 x 128 voxels of 4.4196 mm
   (the pixel of the camera's projections), averaging the CT and keeping, in every voxel, the organ that fills most
   of it;
3. finds the body (so that the bed and the air are not given activity), and adds two lesions by hand, spheres in the
   L2 vertebra and the left hip bone;
4. writes ``psma_patient.npz``: ``hu`` [x, y, z] (int16), ``labels`` [x, y, z] (uint8), ``names``, ``voxel_mm``
   and ``centre_mm``, where the grid's centre is in the CT's own DICOM frame.

Axes: x to the patient's left, y to the patient's back, z to the head; the grid's centre is on the axis of rotation.
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pydicom
from matplotlib.path import Path as Outline
from scipy import ndimage

from pytomography import datasets

N, VOXEL_MM = 128, 4.4196
ORGANS = {  # compartment: TotalSegmentator structures
    "kidneys": ["kidney_left", "kidney_right"],
    "liver": ["liver"],
    "spleen": ["spleen"],
    "bowel": ["small_bowel", "duodenum", "colon"],
    "bladder": ["urinary_bladder"],
}
LESIONS = {"vertebrae_L2": 9.0, "hip_left": 11.0}  # a sphere of this radius (mm) at the structure's centre


def main() -> None:
    folder = Path(datasets.fetch("SPECT/Lu177-PSMA-GEDisc"))
    slices = sorted((pydicom.dcmread(f) for f in glob.glob(str(folder / "CT" / "*.dcm"))),
                    key=lambda s: float(s.ImagePositionPatient[2]))
    first = slices[0]
    dx = float(first.PixelSpacing[0])
    dz = float(slices[1].ImagePositionPatient[2]) - float(first.ImagePositionPatient[2])
    hu = np.stack([s.pixel_array * float(s.RescaleSlope) + float(s.RescaleIntercept) for s in slices], axis=-1)
    hu = hu.transpose(1, 0, 2).astype(np.float32)                       # [x, y, z]
    x0, y0, z0 = (float(v) for v in first.ImagePositionPatient)
    rt = pydicom.dcmread(folder / "segmentations.dcm")
    number = {r.ROIName: r.ROINumber for r in rt.StructureSetROISequence}

    def mask(name: str) -> np.ndarray:                                   # the structure's contours, filled slice by slice
        m = np.zeros(hu.shape, bool)
        roi = next(c for c in rt.ROIContourSequence if c.ReferencedROINumber == number[name])
        for contour in roi.ContourSequence:
            pts = np.array(contour.ContourData, float).reshape(-1, 3)
            if len(pts) < 3:
                continue
            k = int(round((pts[0, 2] - z0) / dz))
            u, v = (pts[:, 0] - x0) / dx, (pts[:, 1] - y0) / dx         # in CT voxels
            i0, i1, j0, j1 = int(u.min()), int(u.max()) + 2, int(v.min()), int(v.max()) + 2
            I, J = np.meshgrid(np.arange(i0, i1), np.arange(j0, j1), indexing="ij")
            inside = Outline(np.column_stack([u, v])).contains_points(np.column_stack([I.ravel(), J.ravel()]))
            m[i0:i1, j0:j1, k] ^= inside.reshape(I.shape)                # a contour inside another is a hole
        return m

    organs = {k: np.any([mask(s) for s in v], axis=0) for k, v in ORGANS.items()}
    lesion_at = {s: np.array(ndimage.center_of_mass(mask(s))) for s in LESIONS}

    # the body: everything denser than -400 HU joined to the patient, holes (lungs, bowel gas) filled slice by slice
    dense = ndimage.binary_opening(hu > -400.0, iterations=3)            # the opening cuts the bed from the back
    lab, _ = ndimage.label(dense)
    body = lab == np.bincount(lab.ravel())[1:].argmax() + 1
    body = np.stack([ndimage.binary_fill_holes(body[:, :, k]) for k in range(body.shape[2])], axis=-1)

    # the piece simulated: centred on the CT's axis in x and y, from the bladder to the liver in z
    z_liver, z_bladder = np.where(organs["liver"].any((0, 1)))[0].max(), np.where(organs["bladder"].any((0, 1)))[0].min()
    centre = np.array([(hu.shape[0] - 1) / 2, (hu.shape[1] - 1) / 2, (z_liver + z_bladder) / 2])
    step = VOXEL_MM / np.array([dx, dx, dz])                             # CT voxels per simulation voxel
    centre[2] = np.clip(centre[2], N / 2 * step[2] - 0.5, hu.shape[2] - 0.5 - N / 2 * step[2])   # inside the CT
    grid = (np.indices((N, N, N), dtype=np.float32) - (N - 1) / 2)
    coords = grid * step[:, None, None, None] + centre[:, None, None, None]

    def resample(a: np.ndarray, fill: float) -> np.ndarray:              # the mean over a simulation voxel
        a = ndimage.uniform_filter(a.astype(np.float32), size=np.round(step).astype(int), mode="nearest")
        return ndimage.map_coordinates(a, coords, order=1, mode="constant", cval=fill)

    hu_grid = resample(hu, -1000.0)
    names = ["outside", "rest of the body", *ORGANS, "lesions"]
    share = np.stack([resample(m, 0.0) for m in organs.values()])
    labels = np.where(resample(body, 0.0) > 0.5, 1, 0).astype(np.uint8)
    labels[share.max(0) > 0.5] = (share.argmax(0) + 2)[share.max(0) > 0.5]
    x = (np.arange(N) - (N - 1) / 2) * VOXEL_MM
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    for s, radius in LESIONS.items():
        c = (lesion_at[s] - centre) / step * VOXEL_MM
        labels[(X - c[0]) ** 2 + (Y - c[1]) ** 2 + (Z - c[2]) ** 2 <= radius ** 2] = len(names) - 1

    out = Path(__file__).with_name("psma_patient.npz")
    centre_mm = np.array([x0, y0, z0]) + centre * np.array([dx, dx, dz])        # the grid's centre in the CT's frame
    np.savez_compressed(out, hu=np.round(hu_grid).astype(np.int16), labels=labels, names=np.array(names),
                        voxel_mm=VOXEL_MM, centre_mm=centre_mm)
    print(out, f"{out.stat().st_size / 1e6:.1f} MB")
    for i, name in enumerate(names):
        print(f"  {i} {name:18s} {np.sum(labels == i) * (VOXEL_MM / 10) ** 3:8.0f} mL")


if __name__ == "__main__":
    main()
