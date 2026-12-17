"""The engine on a GPU. Skipped without CUDA.

The fast tests transport photons through the explicit camera (no table needed). The slow test builds a small camera
table and a back projector (two minutes) and checks that the back projector is the transpose of the projector.
"""
import numpy as np
import pytest

import spectmc
from spectmc._engine import engine as E
from spectmc._engine import device
from spectmc._engine.physics import Lines

gpu = pytest.mark.skipif(not device.available()[0], reason="no CUDA GPU and no C++ compiler")
CAMERA = spectmc.Camera(spectmc.Collimator(1.11, 0.16, 24.05), crystal_mm=9.525,
                        energy_resolution=spectmc.energy_resolution(-0.534, 0.946, 0.006), intrinsic_fwhm_mm=3.8,
                        name="test-LEHR")
TC99M = Lines(np.array([140.511]), np.array([1.0]))


def _transport_engine(n=64, pixel_mm=4.8, camera=CAMERA, components=False):
    settings = E.Settings(windows=[(126.5, 154.6)], cutoff_keV=100.0, camera_model="transport", components=components)
    return E.Engine(camera.model(pixel_mm, n, n), settings, phantom_materials=("water",))


@gpu
def test_components_add_up_to_the_projection_and_the_spectrum():
    """A point in air, photon by photon: the sixteen components (object x collimator x backscatter) add up to the
    projection and the cells of the spectrum to the spectrum; in air nothing scatters in the object; through a low
    energy collimator at 140 keV most counts are geometric without backscatter, and penetration, collimator scatter
    and backscatter all occur, backscatter also after penetration."""
    eng = _transport_engine(components=True)
    r = eng.run(TC99M, [0.0], [15.0], 10_000_000, point_cm=(0.0, 0.0, 0.0), stream_id=3)
    eng.close()
    c = r.components                                              # [view, window, component, r, z]
    assert c.shape == (1, 1, E.N_COMP, 64, 64)
    assert np.allclose(c.sum(axis=2), r.total, rtol=1e-4, atol=1e-6 * r.total.max())
    assert r.spectra_parts.shape == (E.N_CAM, 11, r.spectra.shape[1])           # [camera cell, scatters, channel]
    assert np.allclose(r.spectra_parts.sum(axis=(0, 1)), r.spectra[0], rtol=1e-4, atol=1e-6 * r.spectra.max())
    assert float(r.spectra_parts[:, 1:].sum()) == 0.0              # no object: nothing scattered in it
    assert float(c[:, :, E.N_CAM:].sum()) == 0.0
    share = (c[0, 0, :E.N_CAM].sum(axis=(1, 2)) / c.sum()).reshape(4, 2)       # [collimator, backscatter]
    assert share[0, 0] > 0.8                                       # geometric, no backscatter
    assert share[1, 0] > 0 and share[2, 0] > 0                     # penetration, collimator scatter
    assert share[0, 1] > 0 and share[1, 1] > 0                     # backscatter after a hole, and after crossing lead


@gpu
def test_a_tabulated_energy_resolution_matches_its_formula():
    """The same random numbers through a camera with the formula and one with the same formula as a function give the
    same window counts and spectrum (the tabulation's interpolation aside)."""
    a, b, c = -0.534, 0.946, 0.006
    tabulated = spectmc.Camera(spectmc.Collimator(1.11, 0.16, 24.05), crystal_mm=9.525, intrinsic_fwhm_mm=3.8,
                               energy_resolution=lambda E: a + b * np.sqrt(E + c * E * E), name="test-LEHR")
    out = []
    for camera in (CAMERA, tabulated):
        eng = _transport_engine(camera=camera)
        out.append(eng.run(TC99M, [0.0], [15.0], 4_000_000, point_cm=(0.0, 0.0, 0.0), stream_id=4))
        eng.close()
    assert float(out[1].total.sum()) == pytest.approx(float(out[0].total.sum()), rel=1e-4)
    assert np.abs(out[1].spectra[0] - out[0].spectra[0]).sum() < 0.01 * out[0].spectra[0].sum()


@gpu
def test_point_source_in_air_has_the_collimator_sensitivity():
    """A low energy high resolution collimator detects about 90 counts per second per MBq of Tc-99m."""
    eng = _transport_engine()
    r = eng.run(TC99M, [0.0], [15.0], 20_000_000, point_cm=(0.0, 0.0, 0.0), stream_id=1)
    cps_per_MBq = 1e6 * float(r.total.sum())
    eng.close()
    assert 75.0 < cps_per_MBq < 105.0


@gpu
def test_water_attenuates_the_unscattered_photons():
    """A point source at the centre of a water sphere of radius 8 cm: unscattered counts fall by exp(-mu R)."""
    n, vox = 64, 0.48
    x = (np.arange(n) + 0.5 - n / 2) * vox
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    sphere = (X ** 2 + Y ** 2 + Z ** 2 <= 8.0 ** 2).astype(np.float32)
    source = np.zeros((n, n, n), np.float32)
    source[n // 2, n // 2, n // 2] = 1.0
    eng = _transport_engine()
    counts = {}
    for name, density in (("air", np.zeros_like(sphere)), ("water", sphere)):
        eng.set_phantom(E.Phantom.from_density(density, vox))
        r = eng.run(TC99M, [0.0], [15.0], 20_000_000, occupancy=source, stream_id=2)
        counts[name] = float((r.total - r.scatter).sum())
    eng.close()
    mu = 0.1536                                             # 1/cm, water at 140.5 keV
    assert counts["water"] / counts["air"] == pytest.approx(np.exp(-mu * 8.0), rel=0.04)


@gpu
def test_a_phantom_of_shapes_matches_its_voxelized_copy():
    """A hot sphere in a cylinder of water, simulated as shapes (photons born in the true shapes, attenuated along
    exact path lengths) and on the grid it voxelizes to: the same counts in every view, the same scattered share."""
    from spectmc import phantoms

    ph = phantoms.sphere_in_cylinder(sphere_radius_mm=25, sphere_activity=500, sphere_center_mm=(40, -20, 10),
                                     cylinder_radius_mm=100, cylinder_length_mm=180, background_activity=50)
    grid = ph.voxelize(64, 4.8)
    angles, radii, windows = np.arange(0.0, 360.0, 90.0), np.full(4, 180.0), [(126.5, 154.6)]
    sim = spectmc.Simulator(CAMERA, ["Tc-99m"], windows, angles, radii, phantom=ph, pixel_mm=4.8, bins=64)
    shapes, shapes_scatter = sim.project(histories_per_view=1e7, arf=False, return_scatter=True)
    sim.close()
    sim = spectmc.Simulator(CAMERA, ["Tc-99m"], windows, angles, radii, density=grid.density, voxel_mm=4.8)
    voxels, voxels_scatter = sim.project(grid.activity * 1000 * 0.48 ** 3, 1e7, arf=False, return_scatter=True)
    sim.close()
    assert np.allclose(shapes.sum(axis=(0, 2, 3)), voxels.sum(axis=(0, 2, 3)), rtol=0.02)
    assert float(shapes_scatter.sum() / shapes.sum()) == pytest.approx(float(voxels_scatter.sum() / voxels.sum()), abs=0.01)
    assert np.corrcoef(shapes[0, 0].ravel(), voxels[0, 0].ravel())[0, 1] > 0.99


@gpu
def test_point_sources_and_tissues():
    """Two points in air have the collimator's sensitivity each; behind bone a point loses more than behind the same
    thickness of water at the same density would at 140 keV... and a patient read from Hounsfield units runs."""
    from spectmc import phantoms

    points = phantoms.point_sources([(0, 0, 0), (60, 0, 0)], activity_MBq=[1.0, 2.0])
    sim = spectmc.Simulator(CAMERA, ["Tc-99m"], [(126.5, 154.6)], [0.0], [150.0], phantom=points, pixel_mm=4.8, bins=64)
    rate = sim.project(histories_per_view=1e7, arf=False)
    sim.close()
    assert 75.0 < float(rate.sum()) / 3.0 < 105.0                               # counts per second per MBq
    n = 32
    hu = np.full((n, n, n), -1000.0)
    hu[8:24, 8:24, 8:24] = 40.0                                                 # soft tissue
    hu[8:24, 20:24, 8:24] = 1200.0                                              # a slab of bone toward the camera
    decays = np.zeros((1, n, n, n), np.float32)
    decays[0, 16, 12, 16] = 1e6
    out = {}
    for name, patient in (("tissues", spectmc.Patient.from_hu(hu)),
                          ("water", spectmc.Patient.from_density(spectmc.Patient.from_hu(hu).density))):
        sim = spectmc.Simulator(CAMERA, ["Tc-99m"], [(126.5, 154.6)], [0.0], [150.0], patient=patient, voxel_mm=4.8)
        total, scattered = sim.project(decays, 1e7, arf=False, return_scatter=True)
        sim.close()
        out[name] = float((total - scattered).sum())
    mu_ratio = float(spectmc.physics.material("bone").mu_mass(140.5) / spectmc.physics.material("water").mu_mass(140.5))
    assert 0.95 < mu_ratio < 1.02                                               # bone and water differ little at 140 keV
    assert out["tissues"] == pytest.approx(out["water"], rel=0.05)


def _phantom(n=64, vox=4.8):
    x = (np.arange(n) + 0.5 - n / 2) * vox
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    cylinder = ((X ** 2 + Y ** 2 <= 90.0 ** 2) & (np.abs(Z) <= 80.0)).astype(np.float32)
    sphere = ((X - 30.0) ** 2 + (Y + 20.0) ** 2 + Z ** 2 <= 25.0 ** 2).astype(np.float32)
    return cylinder, sphere


@gpu
@pytest.mark.slow
def test_the_back_projector_is_the_transpose_of_the_projector():
    """<H f, g> = <f, H^T g> for sources f and the projections g of a warm cylinder, within the back projector's
    accuracy (it is a compressed operator) and the Monte Carlo noise of the forward projections. Two sources with the
    same emission (one named with "+ daughters"), so that each source's part of the back projector is checked."""
    cylinder, sphere = _phantom()
    sim = spectmc.Simulator(CAMERA, ["Tc-99m", "Tc-99m + daughters"], [(126.5, 154.6)],
                            angles_deg=np.arange(0.0, 360.0, 45.0), radii_mm=np.full(8, 180.0), density=cylinder,
                            voxel_mm=4.8)
    g = sim.project(np.stack([cylinder, 0.5 * cylinder]), histories_per_view=5e7)
    f = np.stack([sphere, 0.25 * cylinder])
    Hf = sim.project(f, histories_per_view=5e7)
    back = sim.backprojector()(g)                                         # [source, x, y, z]
    sim.close()
    assert back.shape == (2, 64, 64, 64)
    lhs, rhs = float((Hf.astype(np.float64) * g).sum()), float((f.astype(np.float64) * back).sum())
    assert rhs == pytest.approx(lhs, rel=0.05)
    # the same emission, so the two sources' parts back project alike
    assert float((cylinder * back[1]).sum()) == pytest.approx(float((cylinder * back[0]).sum()), rel=0.02)


@gpu
@pytest.mark.slow
def test_sources_add():
    """Projecting two sources at once is projecting each and adding (Monte Carlo noise aside)."""
    cylinder, sphere = _phantom()
    sim = spectmc.Simulator(CAMERA, ["Tc-99m", "Tc-99m + daughters"], [(126.5, 154.6)],
                            angles_deg=np.arange(0.0, 360.0, 90.0), radii_mm=np.full(4, 180.0), density=cylinder,
                            voxel_mm=4.8)
    zero = np.zeros_like(sphere)
    both = sim.project(np.stack([sphere, cylinder]), histories_per_view=4e7)
    each = sim.project(np.stack([sphere, zero]), 4e7) + sim.project(np.stack([zero, cylinder]), 4e7)
    sim.close()
    assert float(both.sum()) == pytest.approx(float(each.sum()), rel=0.01)


@gpu
@pytest.mark.slow
def test_the_spectrum_holds_what_the_windows_count():
    """The energy spectrum's counts in the window match the window's projections; its photopeak is at 140.5 keV; its
    unscattered and scattered parts add up to it."""
    cylinder, sphere = _phantom()
    sim = spectmc.Simulator(CAMERA, ["Tc-99m"], [(126.5, 154.6)], angles_deg=np.arange(0.0, 360.0, 90.0),
                            radii_mm=np.full(4, 180.0), density=cylinder, voxel_mm=4.8)
    decays = (1e4 * (0.1 * cylinder + sphere))[None]
    proj = sim.project(decays, 2e7)
    spec = sim.spectrum(decays, 4e6, components=True)
    sim.close()
    assert spec.in_window((126.5, 154.6)) == pytest.approx(float(proj.sum()) / 4, rel=0.03)    # one view's counts
    E, total = spec.energy_keV, spec["total"]
    keep = (E > 120) & (E < 160)
    assert abs(E[keep][np.argmax(total[keep])] - 140.5) < 2.0
    assert np.allclose(spec["unscattered"] + spec["scattered"], total, rtol=1e-5, atol=1e-12 * total.max())
    assert spec.components.shape == (1, 11, 4, 2, E.size)                       # [source, order, collimator, backscatter, n]
    assert np.allclose(spec.components.sum(axis=(2, 3)), spec.counts, rtol=1e-4, atol=1e-9 * total.max())
    assert np.allclose(spec["total", "all", "backscatter"] + spec["total", "all", "no backscatter"], total, rtol=1e-4,
                       atol=1e-9 * total.max())
    assert spec.from_keV == 20.0


@gpu
@pytest.mark.slow
def test_photon_by_photon_projections_match_the_arf():
    """The same acquisition projected photon by photon (no ARF) and from the camera's ARF: the same counts in every
    view (within the Monte Carlo noise), and the components of the first add up to it."""
    cylinder, sphere = _phantom()
    sim = spectmc.Simulator(CAMERA, ["Tc-99m"], [(126.5, 154.6)], angles_deg=np.arange(0.0, 360.0, 90.0),
                            radii_mm=np.full(4, 180.0), density=cylinder, voxel_mm=4.8)
    decays = (1e4 * (0.1 * cylinder + sphere))[None]
    from_arf = sim.project(decays, 2e7)
    parts = sim.project(decays, 2e7, arf=False, components=True)
    sim.close()
    by_view_arf, by_view = from_arf.sum(axis=(2, 3))[0], parts.total.sum(axis=(2, 3))[0]
    assert np.allclose(by_view, by_view_arf, rtol=0.03)
    share = parts.shares()[:, :, :, 0]                            # [object, collimator, backscatter]
    assert parts.counts.shape[:3] == (2, 4, 2)
    assert share.sum() == pytest.approx(1.0) and share[:, 0].sum() > 0.8 and share[1].sum() > 0.1


@gpu
@pytest.mark.slow
def test_the_angular_response_falls_beyond_the_holes_acceptance():
    arf = spectmc.angular_response(CAMERA, 140.5, [(126.5, 154.6)])
    mean = arf.mean_over_phi()[:, 0]
    assert arf.probability.shape == (arf.phi_deg.size, arf.theta_deg.size, 1)
    assert 0.1 < mean[0] < 1.0                                                  # through the holes, then the crystal
    assert np.interp(2 * arf.acceptance_deg, arf.theta_deg, mean) < 1e-3 * mean[0]
    # a simulator reads its own ARF the same way
    cylinder, _ = _phantom()
    sim = spectmc.Simulator(CAMERA, ["Tc-99m"], [(126.5, 154.6)], [0.0], [180.0], density=cylinder, voxel_mm=4.8)
    read = sim.response(140.5, arf.theta_deg[:, None], arf.phi_deg[None, :])       # [theta, phi, window]
    sim.close()
    assert read.shape == (arf.theta_deg.size, arf.phi_deg.size, 1)
    inside = arf.probability[:, :, 0] > 1e-3                                    # the tails are Monte Carlo noise
    assert np.allclose(read[:, :, 0].T[inside], arf.probability[:, :, 0][inside], rtol=0.1)   # two tables, steep edge


@gpu
@pytest.mark.slow
def test_psf_kernels_are_the_response_to_a_point_in_air():
    """Centred on the point's bin, with the collimator's sensitivity (about 90 counts per second per MBq for this
    LEHR collimator), and wider further from the collimator."""
    k = spectmc.psf_kernels(CAMERA, "Tc-99m", [(126.5, 154.6)], histories=4e6)[0]
    K = k(np.array([50.0, 100.0, 200.0]), (2.4, 2.4), (41, 41))
    assert K.shape == (3, 41, 41)
    for kernel in K:
        assert np.unravel_index(np.argmax(kernel), kernel.shape) == (20, 20)
    assert 70e-6 < float(K[0].sum()) < 105e-6
    widths = [float((kernel > 0.5 * kernel.max()).sum()) for kernel in K]
    assert widths[0] < widths[1] < widths[2]


@gpu
def test_memory_pytorch_holds_in_reserve_is_asked_back_when_an_allocation_fails(monkeypatch):
    import torch

    if not torch.cuda.is_available():
        pytest.skip("PyTorch without CUDA holds no device memory")
    from spectmc._engine import nvrtc

    nvrtc.init()
    cu, real, calls = nvrtc._load_cuda(), nvrtc._load_cuda().cuMemAlloc_v2, {"alloc": 0, "emptied": 0}

    def alloc(pointer, size):
        calls["alloc"] += 1
        return 2 if calls["alloc"] == 1 else real(pointer, size)          # out of memory the first time

    monkeypatch.setattr(cu, "cuMemAlloc_v2", alloc)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.__setitem__("emptied", calls["emptied"] + 1))
    a = nvrtc.DeviceArray(16, np.float32)
    a.free()
    assert calls == {"alloc": 2, "emptied": 1}
