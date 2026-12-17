"""The physics data and the camera description: no GPU needed."""
import sys

import numpy as np
import pytest

import spectmc
from spectmc._engine.xsdata import load_material
from spectmc.camera import cutoff_keV


def test_no_other_project_is_imported():
    assert not [m for m in sys.modules if m.split(".")[0] in ("pytomography", "spectarf")]


def _line(source, keV):
    """Photons per decay of the source's first nuclide in its line at ``keV``."""
    lines = source.lines
    return float(lines.yield_per_decay[np.abs(lines.energy_keV - keV) < 0.05].sum())


def test_a_nuclide_alone():
    lu = spectmc.source("Lu-177")
    assert lu.name == "Lu-177" and lu.members == ("Lu-177",)
    assert 0.10 < _line(lu, 208.366) < 0.11                      # the 208 keV line, photons per decay
    assert np.all(np.diff(lu.lines.energy_keV) >= 0)
    assert spectmc.source("Ac-225").members == ("Ac-225",)        # without "+ daughters", no daughters


def test_a_nuclide_with_its_daughters_in_transient_equilibrium():
    ac = spectmc.source("Ac-225 + daughters")
    assert {"Ac-225", "Fr-221", "At-217", "Bi-213", "Po-213", "Tl-209"} <= set(ac.members)
    # Bi-213 (45.6 min) below Ac-225 (9.92 d): A_Bi / A_Ac = lambda_Bi / (lambda_Bi - lambda_Ac) x branching
    assert ac.activity["Bi-213"] == pytest.approx(1.00342, abs=2e-5)
    assert _line(ac, 440.44) == pytest.approx(0.261 * ac.activity["Bi-213"], rel=1e-9)
    assert spectmc.source("Ac-225 + all daughters").lines.total == ac.lines.total


def test_a_daughter_that_outlives_the_first_nuclide_ends_the_chain():
    assert spectmc.source("Tc-99m + daughters").members == ("Tc-99m",)
    assert "Tc-99" in spectmc.source("Tc-99m + daughters").left_out
    bi = spectmc.source("Bi-213 + daughters")
    assert set(bi.members) == {"Bi-213", "Po-213", "Tl-209"} and "Pb-209" in bi.left_out


def test_before_and_from_a_nuclide_share_the_chain():
    full = spectmc.source("Ac-225 + daughters")
    up_to, from_bi = spectmc.source("Ac-225 + daughters before Bi-213"), spectmc.source("Bi-213 + daughters")
    assert set(up_to.members) == {"Ac-225", "Fr-221", "At-217", "Rn-217"}
    assert not set(up_to.members) & set(from_bi.members)
    assert set(up_to.members) | set(from_bi.members) == set(full.members) - {"Pb-209"}   # Pb-209 emits no photons
    assert _line(up_to, 218.12) == pytest.approx(_line(full, 218.12), rel=1e-12)          # Fr-221, per Ac-225 decay
    assert _line(from_bi, 440.44) == pytest.approx(0.261, rel=1e-12)                       # Bi-213, per Bi-213 decay
    assert from_bi.first == "Bi-213" and up_to.first == "Ac-225"


def test_kernels_of_some_lines_of_a_source():
    from spectmc.psf import _only

    ac = spectmc.source("Ac-225 + daughters")
    peak = _only(ac, [440.44])
    assert peak.lines.energy_keV.tolist() == [440.44]
    assert peak.lines.yield_per_decay[0] == pytest.approx(_line(ac, 440.44))     # per Ac-225 decay, branching included
    assert "440.44 keV only" in peak.name and peak.first == "Ac-225"
    with pytest.raises(ValueError):
        _only(ac, [300.0])


@pytest.mark.parametrize("name, error", [("Ac-225 + daughter", ValueError), ("Ac225", ValueError),
                                         ("Lu-177 + daughters before Bi-213", ValueError), ("Xx-1", KeyError)])
def test_names_that_are_refused(name, error):
    with pytest.raises(error):
        spectmc.source(name)


def test_sources_and_windows_are_lists():
    from spectmc.simulator import _window_list

    with pytest.raises(TypeError):
        spectmc.sources("Lu-177")
    with pytest.raises(ValueError):
        spectmc.sources(["Lu-177", "Lu-177"])
    with pytest.raises(TypeError):
        _window_list((187.2, 228.8))
    assert _window_list([(187.2, 228.8)]) == [(187.2, 228.8)]


@pytest.mark.parametrize("name, density", [("water", 1.0), ("lead", 11.34), ("nai", 3.667)])
def test_materials(name, density):
    m = load_material(name)
    assert m.density_g_cm3 == pytest.approx(density, rel=1e-3)
    assert m.energy_keV[1] - m.energy_keV[0] == pytest.approx(0.5)


def test_water_attenuation_at_140_keV():
    assert load_material("water").mu_mass(140.5) == pytest.approx(0.1537, rel=0.01)       # cm2/g
    assert spectmc.mass_attenuation("water", 140.5) == pytest.approx(0.1537, rel=0.01)


def test_energy_resolution_and_cutoff():
    res = spectmc.energy_resolution(-0.534, 0.946, 0.006)
    assert 0.08 < float(res.fwhm_keV(140.5)) / 140.5 < 0.11
    cut = cutoff_keV([(101.7, 124.3), (187.2, 228.8)], res)
    assert cut == pytest.approx(101.7 - 2 * float(res.fwhm_keV(101.7)))


def test_camera_model_units():
    cam = spectmc.Camera(spectmc.Collimator(2.94, 1.14, 40.64), crystal_mm=9.525,
                         energy_resolution=spectmc.energy_resolution(-0.534, 0.946, 0.006), intrinsic_fwhm_mm=3.8)
    m = cam.model(pixel_mm=4.8, n_r=64, n_z=64)
    assert (m.hole_cm, m.length_cm, m.crystal_cm, m.pixel_cm) == pytest.approx((0.294, 4.064, 0.9525, 0.48))
    assert m.materials() == ["nai", "lead", "aluminium", "pmt"]


def test_window_limits_read_in_single_precision_are_the_numbers_they_stand_for():
    from spectmc.camera import energy_windows

    assert energy_windows([(np.float32(101.7), np.float32(124.3)), (187.2, 228.8)]) == [(101.7, 124.3), (187.2, 228.8)]
    with pytest.raises(ValueError):
        energy_windows([(140.0, 126.0)])
    with pytest.raises(ValueError):
        energy_windows([(126.0, 154.0), (126.0, 154.0)])


def test_an_energy_resolution_given_as_a_function():
    """A camera takes any FWHM(E): tabulated every keV, found by its values, used for the cut-off."""
    import math

    from spectmc.camera import cutoff_keV

    def fwhm(E):
        return 0.095 * 140.5 * np.sqrt(E / 140.5)

    collimator = spectmc.Collimator(2.94, 1.14, 40.64)
    camera = spectmc.Camera(collimator, crystal_mm=9.525, energy_resolution=fwhm, intrinsic_fwhm_mm=3.8)
    res = camera.energy_resolution
    assert res.model == 6 and "tabulated" in repr(camera)
    for e in (40.0, 140.5, 208.4, 440.0, 1567.0, 2614.5):
        assert float(res.fwhm_keV(e)) == pytest.approx(fwhm(e), rel=2e-4)
    one_at_a_time = spectmc.Camera(collimator, crystal_mm=9.525, intrinsic_fwhm_mm=3.8,
                                   energy_resolution=lambda E: 0.095 * 140.5 * math.sqrt(E / 140.5))
    assert one_at_a_time.energy_resolution == res and one_at_a_time == camera
    other = spectmc.Camera(collimator, crystal_mm=9.525, intrinsic_fwhm_mm=3.8,
                           energy_resolution=lambda E: 0.11 * 140.5 * np.sqrt(E / 140.5))
    assert other.energy_resolution.key() != res.key() and repr(other) != repr(camera)
    assert cutoff_keV([(187.2, 228.8)], res) == pytest.approx(187.2 - 2.0 * fwhm(187.2), rel=1e-3)
    assert camera.record()["energy_resolution"] == res.key()          # a record holds a digest, not 3201 numbers
    with pytest.raises(TypeError):
        spectmc.Camera(collimator, crystal_mm=9.525, energy_resolution=0.1, intrinsic_fwhm_mm=3.8)
    with pytest.raises(ValueError):
        spectmc.Camera(collimator, crystal_mm=9.525, energy_resolution=lambda E: np.log(E - 100.0),
                       intrinsic_fwhm_mm=3.8)


def test_a_spectrum_and_projection_components_by_name():
    """Components are a matrix: scatter in the object x collimator part x backscatter part."""
    from spectmc.simulator import BACKSCATTER_PARTS, COLLIMATOR_PARTS, Components, Spectrum

    assert COLLIMATOR_PARTS == ("geometric", "penetration", "scatter", "x-rays")
    assert BACKSCATTER_PARTS == ("no backscatter", "backscatter")
    rng = np.random.default_rng(0)
    parts = rng.random((2, 4, 4, 2, 10))                      # [source, order, collimator, backscatter, channel]
    counts = parts.sum(axis=(2, 3))
    s = Spectrum(np.arange(10) + 0.5, counts, ["a", "b"], [(1.0, 2.0)], 20.0, parts)
    assert s.orders == (0, 1, 2, 3)
    assert np.allclose(s["total"], counts.sum(axis=(0, 1)))
    assert np.allclose(s["unscattered"], counts[:, 0].sum(axis=0))
    assert np.allclose(s["scattered"], counts[:, 1:].sum(axis=(0, 1)))
    assert np.allclose(s["order 2"], counts[:, 2].sum(axis=0)) and np.allclose(s[2], s["order 2"])
    assert np.allclose(s["total", "penetration"], parts[:, :, 1].sum(axis=(0, 1, 2)))
    assert np.allclose(s["unscattered", "penetration", "backscatter"], parts[:, 0, 1, 1].sum(axis=0))
    assert np.allclose(s["scattered", "all", False], parts[:, 1:, :, 0].sum(axis=(0, 1, 2)))
    assert np.allclose(s["total", "all", "backscatter"] + s["total", "all", "no backscatter"], s["total"])
    assert s.in_window((2.0, 5.0), "scattered", "x-rays", True) == pytest.approx(parts[:, 1:, 3, 1, 2:5].sum())
    assert np.allclose(s.source("b")["total"], counts[1].sum(axis=0))
    plain = Spectrum(np.arange(10) + 0.5, counts, ["a", "b"], [(1.0, 2.0)], 20.0)
    assert np.allclose(plain["scattered"], s["scattered"])
    with pytest.raises(ValueError):
        plain["total", "geometric"]
    with pytest.raises(KeyError):
        s["total", "septa"]
    with pytest.raises(KeyError):
        s["order 9"]
    c = Components(rng.random((2, 4, 2, 3, 4, 6, 6)), [(1.0, 2.0)] * 3)   # [object, collimator, backscatter, window, ...]
    assert np.allclose(c.total, c.counts.sum(axis=(0, 1, 2)))
    assert np.allclose(c["scattered", "all"], c.counts[1].sum(axis=(0, 1)))
    assert np.allclose(c["all", "penetration", "backscatter"], c.counts[:, 1, 1].sum(axis=0))
    assert np.allclose(c["unscattered", "geometric", False], c.counts[0, 0, 0])
    assert c.shares().shape == (2, 4, 2, 3) and np.allclose(c.shares().sum(axis=(0, 1, 2)), 1.0)


def test_materials_are_built_from_their_elements():
    """Attenuation adds by mass fraction; a compound made by hand is the library's own."""
    from spectmc import physics

    water = physics.material("water")
    again = physics.Material.from_elements("water again", 1.0, {"H": 0.111894, "O": 0.888106})
    assert np.array_equal(again.photo, water.photo) and np.array_equal(again.ff2, water.ff2)
    h, o = physics.element("H"), physics.element("O")
    e = 140.5
    by_hand = sum(w * np.exp(np.interp(np.log(e), np.log(el.energy_keV), np.log(el.photoelectric + el.compton
                                                                              + el.coherent)))
                  for w, el in ((0.111894, h), (0.888106, o)))
    assert float(water.mu_mass(e)) == pytest.approx(by_hand, rel=1e-3)
    assert set(physics.elements()) >= {"H", "C", "N", "O", "P", "Ca", "I", "Pb"}
    bone, soft = physics.material("bone"), physics.material("soft tissue")
    assert float(bone.mu_mass(60.0)) > 1.3 * float(soft.mu_mass(60.0))          # calcium's photoabsorption
    assert float(bone.mu_mass(400.0)) == pytest.approx(float(soft.mu_mass(400.0)), rel=0.06)
    assert physics.xray_probabilities("lead", 100.0)["Pb"] > 0.7 and physics.xray_probabilities("lead", 80.0)["Pb"] == 0
    mu = 1.0 - np.geomspace(1e-9, 2.0, 20001)[::-1]                        # dense toward the forward direction
    for pdf in (physics.compton_angular_pdf("water", 140.5, mu), physics.coherent_angular_pdf("water", 140.5, mu)):
        assert 2 * np.pi * np.trapezoid(pdf, mu) == pytest.approx(1.0, rel=2e-3)


def test_your_own_material():
    """A material from tables: water's own tables give water back; registering it makes its name usable, and
    replacing a library material lasts until it is unregistered."""
    from spectmc import physics

    water = physics.material("water")
    e = np.geomspace(10, 2700, 300)
    mine = physics.Material.from_tables("my water", 1.0, e, water.mu_mass(e, "photo"), water.mu_mass(e, "compton"),
                                        water.mu_mass(e, "coherent"), water.mu_mass(e, "pair"))
    for energy in (30.0, 140.5, 440.0, 1500.0):
        assert float(mine.mu_mass(energy)) == pytest.approx(float(water.mu_mass(energy)), rel=2e-3)
    assert np.array_equal(mine.s_ratio, water.s_ratio)                          # angles like water's
    physics.register(mine)
    try:
        assert "my water" in spectmc.materials() and physics.material("my water") is mine
        assert spectmc.mass_attenuation("my water", 140.5) == pytest.approx(float(water.mu_mass(140.5)), rel=2e-3)
    finally:
        physics.unregister("my water")
    assert "my water" not in spectmc.materials()
    with pytest.raises(ValueError):
        physics.Material.from_tables("bad", 1.0, e, water.mu_mass(e, "photo"), water.mu_mass(e, "compton"),
                                     water.mu_mass(e, "coherent"), x=[0.0, 1.0])


def test_a_patient_from_hounsfield_units():
    hu = np.array([-1000.0, -700.0, -80.0, 0.0, 40.0, 300.0, 1500.0, 2000.0]).reshape(2, 2, 2)
    p = spectmc.Patient.from_hu(hu)
    names = np.array(p.materials)[p.material].ravel().tolist()
    assert names == ["air", "lung", "adipose", "soft tissue", "soft tissue", "bone", "bone", "bone"]
    assert p.density.ravel() == pytest.approx([0.0012, 0.3008, 0.92, 1.0, 1.0245, 1.184, 1.92, 2.2267], rel=2e-3)
    assert p.mu(140.5).ravel()[3] == pytest.approx(0.1523, rel=5e-3)             # soft tissue at water's density, 1/cm
    mine = spectmc.Patient.from_hu(hu, tissues=[(-np.inf, "air"), (-500.0, "water")], density=[(-1000, 0.0012), (0, 1.0)])
    assert mine.materials == ["air", "water"] and float(mine.density.max()) == pytest.approx(3.0, rel=1e-3)
    assert sum(p.shares().values()) == pytest.approx(1.0)


def test_phantoms_of_shapes():
    from spectmc import phantoms

    nema = phantoms.nema_iq(sphere_activity=600, background_activity=60)
    volume = {s._label(): v for s, v in zip(nema.solids, nema.volumes_mL)}
    body = sum(v for s, v in zip(nema.solids, nema.volumes_mL) if s.density > 0.01)
    assert body == pytest.approx(9724.0, rel=3e-3)                               # the NEMA body holds 9.7 L
    assert volume["sphere 37 mm"] == pytest.approx(4 / 3 * np.pi * 1.85 ** 3)    # exact: nothing replaces it
    grid = nema.voxelize(96, 3.2)
    assert grid.activity_MBq[0] == pytest.approx(nema.activity_MBq[0], rel=5e-3)
    assert float(grid.density.max()) == pytest.approx(1.0) and 0.25 < float(grid.density[48, 48, 48]) < 0.35
    assert nema.which(49.5, 28.6, 22.0) == len(nema.solids) - 1                  # the last sphere replaces the body
    two = phantoms.sphere_in_cylinder(sphere_activity=(500.0, 0.0), background_activity=(50.0, 5.0))
    assert two.n_sources == 2 and two.activity_MBq[1] == pytest.approx(5 * two.volumes_mL[0] / 1000)
    points = phantoms.point_sources([(0, 0, 0), (10, 0, 0)], activity_MBq=[1.0, 2.0],
                                    medium=[phantoms.Cylinder(radius_mm=50, length_mm=100)])
    assert points.activity_MBq[0] == pytest.approx(3.0) and points._rows().shape == (3, 16)
    assert points.voxelize(32, 4.0).activity_MBq[0] == pytest.approx(3.0)
    with pytest.raises(ValueError):
        phantoms.Phantom([phantoms.Sphere(radius_mm=0.0)])


def test_a_source_from_your_own_lines():
    mine = spectmc.Source.from_lines("140 keV only", [140.511], [0.885])
    assert spectmc.source(mine) is mine and mine.photons_per_decay == pytest.approx(0.885)
    assert "140 keV only" in mine.describe()
    assert spectmc.physics.nuclide("Lu-177")["half_life_s"] == pytest.approx(574070.0)


def test_tb161():
    """Not in DDEP: ENSDF's lines, the Dy K x-rays included, under the same names as any other nuclide."""
    tb = spectmc.source("Tb-161 + daughters")
    assert tb.members == ("Tb-161",) and "Dy-161" in tb.left_out
    assert tb.lines.total == pytest.approx(0.7460, abs=1e-4)
    for keV, per_decay in [(25.651, 0.232), (48.915, 0.170), (74.567, 0.102), (45.208, 0.063), (45.988, 0.112)]:
        assert _line(tb, keV) == pytest.approx(per_decay, rel=1e-6)
    assert spectmc.physics.nuclide("Tb-161")["half_life_s"] == pytest.approx(6.953 * 86400)


def test_the_backend_is_metal_on_apple_silicon_and_the_cpu_with_a_warning_without_its_bindings(monkeypatch):
    import importlib.util
    import platform
    import warnings

    from spectmc._engine import device, nvrtc

    def no_cuda():
        raise OSError("no CUDA driver")

    monkeypatch.delenv("SPECTMC_BACKEND", raising=False)
    monkeypatch.setattr(nvrtc, "_load_cuda", no_cuda)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(platform, "machine", lambda: "arm64")
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    assert device._choose() == "metal"
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    with pytest.warns(RuntimeWarning, match="pip install pyobjc-framework-Metal"):
        assert device._choose() == "cpu"
    with warnings.catch_warnings():                  # no warning when the CPU is asked for, or on other machines
        warnings.simplefilter("error")
        monkeypatch.setenv("SPECTMC_BACKEND", "cpu")
        assert device._choose() == "cpu"
        monkeypatch.delenv("SPECTMC_BACKEND")
        monkeypatch.setattr(sys, "platform", "linux")
        assert device._choose() == "cpu"
