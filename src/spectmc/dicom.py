"""Write simulated scans as DICOM: the projections as a NM tomographic acquisition and the object as a CT series, so
that any software that reconstructs SPECT from DICOM can read them. Needs pydicom (``pip install spectmc[dicom]``).

    study = spectmc.dicom.Study(patient_name="Simulated patient")
    simulator.save_dicom("scan.dcm", counts, seconds_per_view=15, study=study)     # counts [window, view, r, z]
    spectmc.dicom.save_ct("ct", hu, voxel_mm, study=study)                          # hu [x, y, z]

The frame of the simulation is written as a patient's: x to the patient's left, y to the back and z to the head
(DICOM's LPS), with the grid's centre, on the axis of rotation, at ``centre_mm``. The simulation's view angle is
DICOM's: at 0 degrees the detector is behind the patient, at 90 degrees at the patient's left, at 180 degrees in
front (counter-clockwise seen from the feet). A projection's columns run along the detector, to the patient's left
in the view from the front, and its rows from head to foot. The headers follow those of the scanners' own files:
one detector, one rotation, a radial position for every view, and the position tags as GE writes them
(ImagePositionPatient is the centre of the first voxel of the grid the projections' bins define).
"""
from __future__ import annotations

import datetime
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

from .patient import HU_DENSITY

_NM, _CT = "1.2.840.10008.5.1.4.1.1.20", "1.2.840.10008.5.1.4.1.1.2"


def _pydicom():
    try:
        import pydicom
    except ImportError as error:
        raise ImportError("writing DICOM needs pydicom: pip install spectmc[dicom]") from error
    return pydicom


def _uid() -> str:
    return str(_pydicom().uid.generate_uid())


@dataclass
class Study:
    """What the files of one study share: the patient, the study and the frame of reference. Give the same ``Study``
    to ``save_projections`` and ``save_ct`` and readers take the CT as that scan's."""
    patient_name: str = "spectmc"
    patient_id: str = "spectmc"
    description: str = "Simulated SPECT/CT"
    when: datetime.datetime = field(default_factory=lambda: datetime.datetime(2026, 1, 1, 12, 0, 0))
    study_uid: str = field(default_factory=_uid)
    frame_of_reference_uid: str = field(default_factory=_uid)


def _dataset(sop_class: str, modality: str, study: Study, when: datetime.datetime, description: str, number: int):
    pydicom = _pydicom()
    from . import __version__

    meta = pydicom.dataset.FileMetaDataset()
    meta.MediaStorageSOPClassUID = sop_class
    meta.MediaStorageSOPInstanceUID = _uid()
    meta.TransferSyntaxUID = pydicom.uid.ExplicitVRLittleEndian
    meta.ImplementationClassUID = pydicom.uid.PYDICOM_IMPLEMENTATION_UID
    ds = pydicom.dataset.Dataset()
    ds.file_meta = meta
    ds.SpecificCharacterSet = "ISO_IR 100"
    ds.SOPClassUID, ds.SOPInstanceUID = sop_class, meta.MediaStorageSOPInstanceUID
    date, clock = when.strftime("%Y%m%d"), when.strftime("%H%M%S")
    ds.StudyDate = study.when.strftime("%Y%m%d")
    ds.StudyTime = study.when.strftime("%H%M%S")
    ds.SeriesDate = ds.AcquisitionDate = ds.ContentDate = date
    ds.SeriesTime = ds.AcquisitionTime = ds.ContentTime = clock
    ds.AccessionNumber = ""
    ds.Modality = modality
    ds.Manufacturer = "spectmc"
    ds.ManufacturerModelName = "Monte Carlo simulation"
    ds.SoftwareVersions = f"spectmc {__version__}"
    ds.ReferringPhysicianName = ""
    ds.StudyDescription, ds.SeriesDescription = study.description, description
    ds.PatientName, ds.PatientID = study.patient_name, study.patient_id
    ds.PatientBirthDate, ds.PatientSex = "", "O"
    ds.PatientPosition = "FFS"
    ds.StudyInstanceUID, ds.SeriesInstanceUID = study.study_uid, _uid()
    ds.FrameOfReferenceUID = study.frame_of_reference_uid
    ds.StudyID, ds.SeriesNumber, ds.InstanceNumber = "1", number, 1
    ds.PositionReferenceIndicator = ""
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
    return ds


def _code(value: str, scheme: str, meaning: str):
    item = _pydicom().dataset.Dataset()
    item.CodeValue, item.CodingSchemeDesignator, item.CodeMeaning = value, scheme, meaning
    return item


def save_projections(path, counts, windows: Sequence[tuple[float, float]], angles_deg, radii_mm, pixel_mm: float,
                     seconds_per_view: float, nuclide: str | None = None, window_names: Sequence[str] | None = None,
                     collimator: str = "", centre_mm: Sequence[float] = (0.0, 0.0, 0.0), study: Study | None = None,
                     when: datetime.datetime | None = None, description: str = "Simulated projections") -> Path:
    """Write the counts of a scan as one DICOM file, a NM tomographic acquisition (``simulator.save_dicom`` fills
    in what the simulator knows).

    Args:
        path: the file to write.
        counts: [window, view, r, z], whole numbers (a Poisson sample of what ``project`` gives, times the time per
            view); at most 65535 in a bin.
        windows: (lower, upper) keV of each window.
        angles_deg, radii_mm: of each view; the angles in equal steps, as DICOM gives only a start and a step.
        pixel_mm: the size of a detector bin.
        seconds_per_view: the time per view.
        nuclide: its name, e.g. ``"Lu-177"``; written as the radionuclide.
        window_names: a name per window (default: its limits).
        collimator: its name, for the header only.
        centre_mm: where the grid's centre is in the patient (mm, LPS); with a CT of your own, the point of that CT
            the simulated grid was centred on.
        study: the ``Study`` this scan belongs to (default: a new one).
        when: when the scan was acquired (default: the study's time); scans of several time points differ in it.
        description: the series description.

    Returns:
        the path.
    """
    pydicom = _pydicom()
    counts = np.asarray(counts)
    if counts.ndim != 4:
        raise ValueError("counts is [window, view, r, z]")
    n_windows, n_views, n_r, n_z = counts.shape
    whole = np.rint(counts)
    if counts.dtype.kind == "f" and not np.allclose(counts, whole, atol=1e-6):
        raise ValueError("counts are whole numbers: take a Poisson sample of the expected counts, "
                         "numpy.random.default_rng().poisson(rate * seconds_per_view)")
    if whole.min() < 0 or whole.max() > 65535:
        raise ValueError(f"counts must be between 0 and 65535 in every bin (found {whole.min():g} to {whole.max():g})")
    windows = [(float(lo), float(hi)) for lo, hi in windows]
    angles = np.asarray(angles_deg, np.float64).ravel()
    radii = np.broadcast_to(np.asarray(radii_mm, np.float64).ravel(), angles.shape)
    if len(windows) != n_windows or angles.size != n_views:
        raise ValueError(f"counts {counts.shape} do not have {len(windows)} windows and {angles.size} views")
    step = (angles[1] - angles[0]) if n_views > 1 else 0.0
    steps = (np.diff(angles) - step + 180.0) % 360.0 - 180.0
    if n_views > 1 and (np.abs(steps).max() > 1e-6 or step == 0.0):
        raise ValueError("DICOM holds a start angle and one angular step: the views' angles must be in equal steps")
    study = study or Study()
    when = when or study.when
    cx, cy, cz = (float(c) for c in centre_mm)

    ds = _dataset(_NM, "NM", study, when, description, number=1)
    ds.ImageType = ["ORIGINAL", "PRIMARY", "TOMO", "EMISSION"]
    ds.CountsAccumulated = int(whole.sum())
    ds.AcquisitionTerminationCondition = "TIME"
    ds.NumberOfFrames = n_windows * n_views
    ds.FrameIncrementPointer = [pydicom.tag.Tag(0x0054, 0x0010), pydicom.tag.Tag(0x0054, 0x0020),
                                pydicom.tag.Tag(0x0054, 0x0050), pydicom.tag.Tag(0x0054, 0x0090)]
    ds.Rows, ds.Columns = n_z, n_r
    ds.PixelSpacing = [float(pixel_mm), float(pixel_mm)]
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 0
    ds.SmallestImagePixelValue, ds.LargestImagePixelValue = int(whole.min()), int(whole.max())
    ds.WindowCenter, ds.WindowWidth = float(whole.max()) / 2, float(max(whole.max(), 1))

    ds.EnergyWindowVector = np.repeat(np.arange(1, n_windows + 1), n_views).tolist()
    ds.NumberOfEnergyWindows = n_windows
    names = list(window_names) if window_names is not None else [f"{lo:g}-{hi:g} keV" for lo, hi in windows]
    sequence = []
    for (lo, hi), name in zip(windows, names):
        limits = pydicom.dataset.Dataset()
        limits.EnergyWindowLowerLimit, limits.EnergyWindowUpperLimit = lo, hi
        item = pydicom.dataset.Dataset()
        item.EnergyWindowRangeSequence = [limits]
        item.EnergyWindowName = str(name)[:16]
        sequence.append(item)
    ds.EnergyWindowInformationSequence = sequence
    radiopharmaceutical = pydicom.dataset.Dataset()
    radiopharmaceutical.RadionuclideCodeSequence = [_code(str(nuclide), "99SPECTMC", str(nuclide))] if nuclide else []
    ds.RadiopharmaceuticalInformationSequence = [radiopharmaceutical]

    ds.DetectorVector = [1] * (n_windows * n_views)
    ds.NumberOfDetectors = 1
    detector = pydicom.dataset.Dataset()
    detector.CenterOfRotationOffset = 0.0
    detector.CollimatorGridName, detector.CollimatorType = str(collimator)[:16], "PARA"
    detector.FocalDistance = 0
    # the first voxel of the grid the bins define, and the first view's bins: columns along the detector, rows head to foot
    half = (n_r - 1) / 2 * float(pixel_mm)
    detector.ImagePositionPatient = [cx - half, cy - half, cz + (n_z - 1) / 2 * float(pixel_mm)]
    b = np.radians(angles[0])
    detector.ImageOrientationPatient = [float(-np.cos(b)), float(np.sin(b)), 0.0, 0.0, 0.0, -1.0]
    detector.ZoomFactor = [1.0, 1.0]
    detector.StartAngle = float(angles[0] % 360.0)
    ds.DetectorInformationSequence = [detector]

    ds.RotationVector = [1] * (n_windows * n_views)
    ds.NumberOfRotations = 1
    rotation = pydicom.dataset.Dataset()
    rotation.TableHeight, rotation.TableTraverse = 0.0, 0.0
    rotation.RotationDirection = "CC" if step >= 0 else "CW"
    rotation.RadialPosition = [float(r) for r in radii]
    rotation.ScanArc = float(abs(step) * n_views)
    rotation.AngularStep = float(abs(step))
    rotation.ActualFrameDuration = int(round(1000.0 * float(seconds_per_view)))
    rotation.NumberOfFramesInRotation = n_views
    rotation.StartAngle = float(angles[0] % 360.0)
    ds.RotationInformationSequence = [rotation]
    ds.AngularViewVector = np.tile(np.arange(1, n_views + 1), n_windows).tolist()
    ds.TypeOfDetectorMotion = "STEP AND SHOOT"
    orientation = _code("F-10450", "99SDM", "recumbent")
    orientation.PatientOrientationModifierCodeSequence = [_code("F-10340", "99SDM", "supine")]
    ds.PatientOrientationCodeSequence = [orientation]
    ds.PatientGantryRelationshipCodeSequence = [_code("F-10480", "99SDM", "feet-first")]

    frames = whole.astype(np.uint16).transpose(0, 1, 3, 2)[:, :, ::-1, :]         # [window, view, row (head first), r]
    ds.PixelData = np.ascontiguousarray(frames).tobytes()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.save_as(path, enforce_file_format=True)
    return path


def hu_from_density(density, table: Sequence = HU_DENSITY) -> np.ndarray:
    """Hounsfield units of a density (g/cm3) by the table ``Patient.from_hu`` reads the other way."""
    hu, rho = np.asarray(table, np.float64).T
    return np.interp(np.asarray(density, np.float64), rho, hu).astype(np.float32)


def save_ct(folder, hu, voxel_mm: float, centre_mm: Sequence[float] = (0.0, 0.0, 0.0), study: Study | None = None,
            when: datetime.datetime | None = None, description: str = "Simulated CT") -> Path:
    """Write an object as a CT series, one file per slice, in the frame ``save_projections`` writes.

    Args:
        folder: where the slices go (``ct_0001.dcm``...).
        hu: [x, y, z] in Hounsfield units, on the simulation's grid; ``hu_from_density`` gives them from a density.
        voxel_mm: the size of a voxel.
        centre_mm, study, when, description: as for ``save_projections``.

    Returns:
        the folder.
    """
    hu = np.asarray(hu, np.float32)
    if hu.ndim != 3:
        raise ValueError("hu is [x, y, z]")
    study = study or Study()
    when = when or study.when
    nx, ny, nz = hu.shape
    cx, cy, cz = (float(c) for c in centre_mm)
    series, d = _uid(), float(voxel_mm)
    stored = np.clip(np.rint(hu) + 1024, 0, 65535).astype(np.uint16)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for k in range(nz):
        ds = _dataset(_CT, "CT", study, when, description, number=2)
        ds.SeriesInstanceUID = series
        ds.ImageType = ["DERIVED", "SECONDARY", "AXIAL"]
        ds.InstanceNumber = k + 1
        ds.KVP = 120.0                                     # nominal: readers pick their HU-to-mu curve by it
        ds.AcquisitionNumber = 1
        ds.ImagePositionPatient = [cx - (nx - 1) / 2 * d, cy - (ny - 1) / 2 * d, cz + (k - (nz - 1) / 2) * d]
        ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        ds.SliceLocation = cz + (k - (nz - 1) / 2) * d
        ds.SliceThickness = d
        ds.Rows, ds.Columns = ny, nx
        ds.PixelSpacing = [d, d]
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 0
        ds.RescaleIntercept, ds.RescaleSlope, ds.RescaleType = -1024.0, 1.0, "HU"
        ds.WindowCenter, ds.WindowWidth = 40.0, 400.0
        ds.PixelData = np.ascontiguousarray(stored[:, :, k].T).tobytes()             # rows along y, columns along x
        ds.save_as(folder / f"ct_{k + 1:04d}.dcm", enforce_file_format=True)
    return folder
