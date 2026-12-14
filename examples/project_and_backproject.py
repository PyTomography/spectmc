"""A hot sphere in a cylinder of water, seen by a camera with a medium energy collimator: project it, back project it.

One source (Lu-177) and two windows: the smallest problems are one source and one window, the largest as many of each
as a study has. The first run generates the camera's table (a few minutes) and the scan's back projector (under a
minute); both are kept in the cache folder and reused.
"""
import numpy as np

import spectmc


def show(fraction, message):
    print(f"{100 * fraction:5.1f} %  {message}", flush=True)


# The patient: a cylinder of water holding Lu-177 at 0.1 MBq/mL, with a 4 cm sphere at 1 MBq/mL; 15 s per view
n, voxel_mm = 128, 4.8
x = (np.arange(n) + 0.5 - n / 2) * voxel_mm
X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
cylinder = ((X ** 2 + Y ** 2 <= 110.0 ** 2) & (np.abs(Z) <= 100.0)).astype(np.float32)
sphere = ((X - 40.0) ** 2 + (Y + 20.0) ** 2 + Z ** 2 <= 20.0 ** 2).astype(np.float32)
voxel_mL = (voxel_mm / 10.0) ** 3
decays = 15.0 * 1e6 * (0.1 * cylinder + 0.9 * sphere) * voxel_mL

# The camera, by what it is made of
camera = spectmc.Camera(
    spectmc.Collimator(hole_diameter_mm=2.94, septal_thickness_mm=1.14, hole_length_mm=40.64),
    crystal_mm=9.525,
    energy_resolution=spectmc.energy_resolution(-0.534, 0.946, 0.006),
    intrinsic_fwhm_mm=3.8,
    name="medium-energy",
)

# The problem: one source, the two photopeak windows of Lu-177; the scan: 96 views at 20 cm
simulator = spectmc.Simulator(
    camera,
    sources=["Lu-177"],
    windows=[(101.7, 124.3), (187.2, 228.8)],
    angles_deg=np.arange(0.0, 360.0, 3.75),
    radii_mm=np.full(96, 200.0),
    density=cylinder,
    voxel_mm=voxel_mm,
    progress=show,
)
print(simulator)

counts = simulator.project(decays[None], histories_per_view=2e7)           # [source, x, y, z] -> [window, view, r, z]
print(f"projection: {simulator.seconds:.1f} s; counts in the 113 and 208 keV windows: "
      f"{counts[0].sum():.4g} and {counts[1].sum():.4g}")

back_projector = simulator.backprojector(progress=show)
image = back_projector(counts)                                             # [source, x, y, z]
print(f"back projector: {back_projector.nbytes / 1e6:.0f} MB; back projection: {back_projector.seconds:.1f} s; "
      f"image {image.shape}")
