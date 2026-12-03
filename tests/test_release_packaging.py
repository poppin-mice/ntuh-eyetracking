# -*- coding: utf-8 -*-
"""The release zip carries no developer or test data (poppin-mice/ntuh-eyetracking-qc#15): only the
default webcam model of calibration_profiles/, empty output folders, no Sol offset profiles, no
run-time settings or crash logs. packaging/release.py refuses to zip a dist/ that does."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _release():
    spec = importlib.util.spec_from_file_location("ntuh_release", ROOT / "packaging" / "release.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def touch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")


def clean_dist(dist):
    for app in ("VA_center_opt", "calibration"):
        for name in ("svr_x.xml", "svr_y.xml", "valid_feat_idx.npy"):
            touch(dist / app / "calibration_profiles" / "anonymous_9pt" / name)
            touch(dist / app / "_internal" / "calibration_profiles" / "anonymous_9pt" / name)
        touch(dist / app / f"{app}.exe")
        (dist / app / "logs").mkdir()
    (dist / "VA_center_opt" / "VA_output").mkdir()
    touch(dist / "VA_center_opt" / "stimulus_images" / "ball.jpg")
    touch(dist / "replayer" / "replayer.exe")
    touch(dist / "manual" / "VA_center_opt.md")


def test_a_clean_dist_passes(tmp_path):
    clean_dist(tmp_path)
    assert _release().dist_problems(tmp_path) == []


def test_developer_and_test_data_are_refused(tmp_path):
    clean_dist(tmp_path)
    bad = [
        "VA_center_opt/calibration_profiles/anonymous_9pt/edan_sol_2d_offset.json",
        "calibration/_internal/calibration_profiles/user1_9pt/svr_x.xml",
        "calibration/_internal/calibration_profiles/sol2d/s01_c3_20261203.json",
        "VA_center_opt/VA_output/VA_s01_c3_sess1_20261203_100000/trial_events.csv",
        "VA_center_opt/logs/console_20261203.log",
        "VA_center_opt/last_settings_opt.json",
        "VA_center_opt/va_crash_log.txt",
        "calibration/calibration_sessions/s01_9pt_20261203/session_meta.json",
        "VA_center_opt/_internal/ganzin_sol_sdk-2.0.1.dist-info/direct_url.json",
    ]
    for rel in bad:
        touch(tmp_path / rel)
    found = {line.split(":")[0] for line in _release().dist_problems(tmp_path)}
    assert found == set(bad)


def test_the_specs_bundle_only_the_default_webcam_model():
    for spec in ("VA_center_opt.spec", "calibration.spec"):
        text = (ROOT / "packaging" / spec).read_text(encoding="utf-8")
        assert "default_webcam_model_datas(ROOT)" in text
        assert "(os.path.join(ROOT, 'calibration_profiles'), 'calibration_profiles')" not in text
