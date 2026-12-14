"""The DICOM files spectmc writes: what a reader finds in them (no GPU)."""
import datetime

import numpy as np
import pytest

pydicom = pytest.importorskip("pydicom")

from spectmc import dicom  # noqa: E402


def _scan(tmp_path, **options):
    rng = np.random.default_rng(0)
    counts = rng.poisson(5.0, (2, 8, 16, 12))                       # [window, view, r, z]
    angles = 180.0 + 45.0 * np.arange(8)
    radii = 200.0 + np.arange(8)
    path = dicom.save_projections(tmp_path / "scan.dcm", counts, [(101.7, 124.3), (187.6, 229.2)], angles, radii, 4.0,
                                  15.0, nuclide="Lu-177", centre_mm=(10.0, -20.0, 30.0), **options)
    return counts, angles, radii, pydicom.dcmread(path)


def test_projections_are_a_nm_tomo_file_with_every_bin_where_a_scanner_puts_it(tmp_path):
    counts, angles, radii, ds = _scan(tmp_path)
    assert ds.Modality == "NM" and list(ds.ImageType) == ["ORIGINAL", "PRIMARY", "TOMO", "EMISSION"]
    assert (ds.Rows, ds.Columns, ds.NumberOfFrames) == (12, 16, 16)
    frames = ds.pixel_array.reshape(2, 8, 12, 16)                   # [window, view, row, column]
    # columns run along the detector (r), rows from head to foot (z falling)
    np.testing.assert_array_equal(frames, counts.transpose(0, 1, 3, 2)[:, :, ::-1, :])
    assert list(ds.EnergyWindowVector) == [1] * 8 + [2] * 8 and list(ds.AngularViewVector) == list(range(1, 9)) * 2
    window = ds.EnergyWindowInformationSequence[1].EnergyWindowRangeSequence[0]
    assert (float(window.EnergyWindowLowerLimit), float(window.EnergyWindowUpperLimit)) == (187.6, 229.2)
    rotation, detector = ds.RotationInformationSequence[0], ds.DetectorInformationSequence[0]
    assert float(rotation.StartAngle) == 180.0 and float(rotation.AngularStep) == 45.0
    assert rotation.RotationDirection == "CC" and rotation.NumberOfFramesInRotation == 8
    assert int(rotation.ActualFrameDuration) == 15000
    np.testing.assert_allclose([float(r) for r in rotation.RadialPosition], radii)
    # from the front the columns run to the patient's left and the rows to the feet
    np.testing.assert_allclose([float(v) for v in detector.ImageOrientationPatient], [1, 0, 0, 0, 0, -1], atol=1e-12)
    # the first voxel of the grid the bins define: 16 x 16 across, 12 along z, centred on centre_mm
    np.testing.assert_allclose([float(v) for v in detector.ImagePositionPatient], [10 - 30, -20 - 30, 30 + 22])
    assert ds.RadiopharmaceuticalInformationSequence[0].RadionuclideCodeSequence[0].CodeMeaning == "Lu-177"
    assert int(ds.CountsAccumulated) == counts.sum()


def test_a_scan_and_its_ct_share_a_study_and_a_frame_of_reference(tmp_path):
    study = dicom.Study(patient_name="Test")
    _, _, _, scan = _scan(tmp_path, study=study, when=study.when + datetime.timedelta(hours=24))
    hu = np.full((6, 5, 4), -1000.0, np.float32)
    hu[1, 2, 3] = 250.0
    folder = dicom.save_ct(tmp_path / "ct", hu, 4.0, centre_mm=(10.0, -20.0, 30.0), study=study)
    slices = sorted((pydicom.dcmread(f) for f in folder.glob("*.dcm")), key=lambda s: float(s.ImagePositionPatient[2]))
    assert len(slices) == 4 and slices[0].Modality == "CT"
    assert scan.StudyInstanceUID == slices[0].StudyInstanceUID == study.study_uid
    assert scan.FrameOfReferenceUID == slices[0].FrameOfReferenceUID
    assert scan.AcquisitionDate == "20260102" and slices[0].StudyDate == "20260101"
    volume = np.stack([s.pixel_array * float(s.RescaleSlope) + float(s.RescaleIntercept) for s in slices], -1)
    np.testing.assert_array_equal(volume.transpose(1, 0, 2), hu)    # pixel_array is [row (y), column (x)]
    np.testing.assert_allclose([float(v) for v in slices[0].ImagePositionPatient], [10 - 10, -20 - 8, 30 - 6])
    np.testing.assert_allclose(float(slices[1].ImagePositionPatient[2]) - float(slices[0].ImagePositionPatient[2]), 4.0)


def test_what_dicom_cannot_hold_is_refused(tmp_path):
    counts = np.ones((1, 4, 8, 8))
    with pytest.raises(ValueError, match="whole numbers"):
        dicom.save_projections(tmp_path / "a.dcm", counts * 0.5, [(100, 120)], [0, 90, 180, 270], 250.0, 4.0, 10.0)
    with pytest.raises(ValueError, match="equal steps"):
        dicom.save_projections(tmp_path / "a.dcm", counts, [(100, 120)], [0, 90, 180, 200], 250.0, 4.0, 10.0)
    with pytest.raises(ValueError, match="65535"):
        dicom.save_projections(tmp_path / "a.dcm", counts * 70000, [(100, 120)], [0, 90, 180, 270], 250.0, 4.0, 10.0)


def test_hu_from_density_turns_from_hu_around():
    import spectmc

    hu = np.array([-1000.0, -500.0, 0.0, 300.0, 1500.0], np.float32).reshape(-1, 1, 1)
    np.testing.assert_allclose(dicom.hu_from_density(spectmc.Patient.from_hu(hu).density), hu, atol=0.5)
