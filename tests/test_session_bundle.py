# -*- coding: utf-8 -*-
"""Session bundle v1 core (ntuh/recording/session_bundle.py): session_meta.json, events.csv,
the console tee and exception recording. Synthetic data and participant codes only.
"""
import csv
import hashlib
import json
import socket
import sys
from datetime import datetime
from pathlib import Path

import pytest

from ntuh.recording import session_bundle as sb

# The dict a VA test runs with (settings_window.on_start), reduced to what the bundle reads.
CFG = {
    "user_name": "s01_c3", "operator_code": "OT1", "calib_dir": "calibration_profiles/s01_9pt",
    "screen_w": 3840, "screen_h": 2160, "screen_width_cm": 59.5, "view_distance_cm": 60.0,
    "dpi_scale": 1.5, "sol_offset_user_screen": "1: Subject (3840x2160)",
    "sol_offset_tester_screen": "0: Laptop (1920x1080)",
    "sol_gaze_method": "2D", "sol_gaze_smooth": 0.15, "sol_pose_smooth": 0.1, "eval_source": "Sol",
    "pass_dur": 2.0, "stim_dur": 5.0, "catch_enabled": True, "catch_trials": 6,
    "require_valid_start": True, "valid_start_threshold": 80.0, "radius": 400,
    "bg_color": (0, 0, 0),
}


def _meta(folder):
    return json.loads((Path(folder) / sb.META_FILE).read_text(encoding="utf-8"))


def _events(folder):
    with open(Path(folder) / sb.EVENTS_FILE, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


@pytest.fixture
def folder(bundle_app):
    return bundle_app / "VA_output" / "VA_s01_c3_sess1_20261122_100305"


# ---------- session_meta.json ----------
def test_start_writes_a_running_meta_with_every_required_block(folder):
    sb.start(folder, "va", cfg=CFG)
    meta = _meta(folder)
    assert (meta["schema"], meta["schema_version"]) == ("ntuh.session_meta", 1)
    assert (meta["session_id"], meta["session_kind"]) == (folder.name, "va")
    assert (meta["status"], meta["ended_at"], meta["abort_reason"]) == ("running", None, None)
    for block in ("software", "site", "operator", "subject", "condition", "display", "mapping",
                  "protocol_params", "config", "bundle"):
        assert isinstance(meta[block], dict), block
    assert meta["bundle"] == {"version": 1, "files": None}


def test_meta_holds_what_the_20260918_audit_had_to_reconstruct(folder):
    """App version, distance, screen width, pass and stimulus seconds, catch trials, the quality
    gate, the Sol gaze method, the scoring source and the smoothing: all by name."""
    sb.start(folder, "va", cfg=CFG).finish()
    meta = _meta(folder)
    from ntuh.version import get_version
    assert meta["software"]["app"] == "VA_center_opt"
    assert meta["software"]["app_version"] == get_version("VA_center_opt")
    assert {"build_id", "build_date", "dirty", "frozen", "sol_sdk_version"} <= set(meta["software"])
    assert meta["display"] == {"screen_w_px": 3840, "screen_h_px": 2160, "screen_width_cm": 59.5,
                               "view_dist_cm": 60.0, "dpi_scale": 1.5,
                               "subject_monitor_index": 1, "tester_monitor_index": 0}
    assert meta["mapping"] == {"gaze_method": "2D", "gaze_smooth": 0.15, "pose_smooth": 0.1,
                               "eval_source": "Sol"}
    assert meta["protocol_params"] == {
        "pass_dur_s": 2.0, "stim_dur_s": 5.0, "catch_enabled": True, "catch_trials": 6,
        "quality_gate_enabled": True, "quality_gate_threshold_pct": 80.0, "radius_px": 400}
    assert meta["config"]["bg_color"] == [0, 0, 0]          # the full settings snapshot is there too


def test_times_are_iso_8601_with_a_timezone(folder):
    sb.start(folder, "va", cfg=CFG).finish()
    meta = _meta(folder)
    started, ended = (datetime.fromisoformat(meta[k]) for k in ("started_at", "ended_at"))
    assert started.tzinfo is not None and ended.tzinfo is not None
    assert ended >= started


@pytest.mark.parametrize("user_name, subject, condition, take", [
    ("s01_c3", "s01", "C3", None),
    ("s05_c5-1", "s05", "C5", 1),
    ("K03", "K03", None, None),
    ("anonymous", None, None, None),
])
def test_identity_is_stored_as_separate_fields(folder, user_name, subject, condition, take):
    sb.start(folder, "accuracy_test", user_name=user_name, operator_code=" OT1 ").finish()
    meta = _meta(folder)
    assert meta["subject"] == {"subject_code": subject}
    assert meta["condition"] == {"condition_code": condition, "take": take, "repeat_index": None,
                                 "repeat_index_computed": None}
    assert meta["operator"] == {"operator_code": "OT1"}
    assert meta["user_name_legacy"] == user_name          # exactly as typed
    assert meta["identity_source"] == "parsed_from_user_name"


def test_a_selected_condition_wins_over_the_one_in_the_user_name(folder):
    sb.start(folder, "accuracy_test", user_name="s01_c2", condition_code="C3").finish()
    assert _meta(folder)["condition"]["condition_code"] == "C3"


def test_start_screen_fields_are_stored_as_chosen(folder):
    cfg = dict(CFG, subject_code="s01", condition_code="C3", repeat_index=2, repeat_index_computed=2,
               collection_label="20261124_NH")
    sb.start(folder, "va", cfg=cfg).finish()
    meta = _meta(folder)
    assert meta["identity_source"] == "start_screen"
    assert meta["subject"] == {"subject_code": "s01"}
    assert meta["condition"] == {"condition_code": "C3", "take": None, "repeat_index": 2,
                                 "repeat_index_computed": 2}
    assert meta["site"]["collection_label"] == "20261124_NH"
    assert meta["user_name_legacy"] == "s01_c3"


def test_start_screen_fields_can_be_passed_without_cfg(folder):
    sb.start(folder, "accuracy_test", user_name="K03", condition_code="C4",
             identity={"subject_code": "K03", "condition_code": "C4", "repeat_index": 1}).finish()
    meta = _meta(folder)
    assert (meta["subject"]["subject_code"], meta["condition"]["condition_code"]) == ("K03", "C4")
    assert meta["condition"]["repeat_index"] == 1


def test_the_hostname_is_stored_only_as_a_short_hash(folder, monkeypatch):
    monkeypatch.setattr(socket, "gethostname", lambda: "LAPTOP-TESTHOST1")
    sb.start(folder, "va", cfg=CFG).finish()
    text = (folder / sb.META_FILE).read_text(encoding="utf-8")
    assert "TESTHOST1" not in text
    assert _meta(folder)["site"] == {
        "laptop_id": hashlib.sha256(b"LAPTOP-TESTHOST1").hexdigest()[:8], "collection_label": None}


def test_paths_do_not_carry_this_pcs_folder_names(folder, bundle_app):
    cfg = dict(CFG, calib_dir=str(bundle_app / "calibration_profiles" / "s01_9pt"),
               vf_stim_path=str(Path.home() / "Pictures" / "ball.jpg"))
    sb.start(folder, "va", cfg=cfg).finish()
    config = _meta(folder)["config"]
    assert config["calib_dir"] == "calibration_profiles/s01_9pt"       # relative to the program folder
    assert config["vf_stim_path"] == "%USERPROFILE%/Pictures/ball.jpg"
    assert str(Path.home()) not in (folder / sb.META_FILE).read_text(encoding="utf-8")


def test_a_path_inside_an_error_message_is_hidden_too(folder):
    home = Path.home()
    bundle = sb.start(folder, "va", cfg=CFG)
    bundle.event("exception", where="trial", error=f"FileNotFoundError: {home / 'app' / 'ball.jpg'}")
    bundle.event("worker_message", message=f"could not open {home}/app/sol.log: denied")
    bundle.event("worker_message", message=f"{home}\\app: not a folder | or a file")   # absolute, not a path
    bundle.finish()
    details = [json.loads(e["detail_json"]) for e in _events(folder)[1:4]]
    assert "%USERPROFILE%" in details[0]["error"] and details[0]["error"].endswith("ball.jpg")
    assert "%USERPROFILE%" in details[1]["message"] and details[1]["message"].endswith("sol.log: denied")
    assert home.name not in (folder / sb.EVENTS_FILE).read_text(encoding="utf-8")


def test_a_copied_app_crash_log_hides_the_user_profile_folder(folder, bundle_app):
    bundle = sb.start(folder, "va", cfg=CFG)
    (bundle_app / "va_trial_crash_log.txt").write_text(      # what va_test.py writes next to the exe
        f'  File "{Path.home() / "app" / "ntuh" / "flows" / "va_test.py"}", line 1300\nKeyError: 3\n')
    bundle.finish()
    copy = (folder / "va_trial_crash_log.txt").read_text(encoding="utf-8")
    assert "KeyError: 3" in copy and "%USERPROFILE%" in copy
    assert Path.home().name not in copy
    assert "va_trial_crash_log.txt" in _meta(folder)["bundle"]["files"]


def test_settings_changed_by_the_flow_are_in_the_final_meta(folder):
    cfg = dict(CFG)
    bundle = sb.start(folder, "va", cfg=cfg)
    cfg["radius"] = 350                       # va_test shrinks the radius to keep clear of the markers
    bundle.finish()
    assert _meta(folder)["protocol_params"]["radius_px"] == 350
    assert _meta(folder)["config"]["radius"] == 350


# ---------- finish ----------
def test_finish_is_atomic_and_lists_every_file_with_its_hash(folder):
    bundle = sb.start(folder, "va", cfg=CFG)
    (folder / "trial_events.csv").write_text("trial_number,cpd\n1,2.0\n", encoding="utf-8")
    bundle.finish("aborted", "operator_q")
    meta = _meta(folder)
    assert (meta["status"], meta["abort_reason"]) == ("aborted", "operator_q")
    assert not list(folder.glob("*.tmp"))
    files = meta["bundle"]["files"]
    assert set(files) == {"events.csv", "console.log", "trial_events.csv"}   # not the meta itself
    for name, rec in files.items():
        data = (folder / name).read_bytes()
        assert rec == {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}, name


def test_a_session_that_is_never_finished_stays_running(folder):
    sb.start(folder, "va", cfg=CFG).event("gate_override", trial=1)
    assert _meta(folder)["status"] == "running"       # what a killed process leaves behind


def test_a_second_finish_changes_nothing(folder):
    bundle = sb.start(folder, "va", cfg=CFG)
    bundle.finish("aborted", "operator_q")
    before = (folder / sb.META_FILE).read_bytes()
    bundle.finish("completed")
    sb.finish_current()
    assert (folder / sb.META_FILE).read_bytes() == before


def test_the_caller_can_close_a_session_the_flow_left_open(folder):
    sb.start(folder, "va", cfg=CFG)
    sb.finish_current()
    assert (_meta(folder)["status"], _meta(folder)["abort_reason"]) == ("aborted", "not_finished_by_flow")
    assert sb.current() is None


def test_practice_mode_writes_nothing(bundle_app):
    bundle = sb.start(None, "va", cfg=CFG)          # DummyRecorder has no session folder
    bundle.event("gate_override", trial=1)
    bundle.finish()
    assert bundle is sb.NULL and sb.current() is None
    assert not (bundle_app / "VA_output").exists()


# ---------- exceptions ----------
def _raise():
    raise RuntimeError("camera frame was None")


def test_an_exception_ends_the_session_as_crashed_with_a_crash_log(folder):
    sb.start(folder, "va", cfg=CFG)
    try:
        _raise()
    except RuntimeError:
        sb.crash_current(*sys.exc_info(), where="VA test")
    assert _meta(folder)["status"] == "crashed"       # already on disk, before any finish
    sb.finish_current()                                # what the app's main loop does next
    meta = _meta(folder)
    assert meta["status"] == "crashed"
    assert meta["abort_reason"] == "exception:RuntimeError: camera frame was None"
    assert meta["ended_at"] is not None
    crash_log = (folder / sb.CRASH_FILE).read_text(encoding="utf-8")
    assert "RuntimeError: camera frame was None" in crash_log and "_raise" in crash_log
    assert sb.CRASH_FILE in meta["bundle"]["files"]
    assert [e["event"] for e in _events(folder)] == ["session_start", "exception", "session_end"]


def test_a_recorded_exception_wins_over_a_later_completed(folder):
    bundle = sb.start(folder, "vf", cfg=CFG)
    bundle.crash(RuntimeError, RuntimeError("boom"), None, where="vf_test")
    bundle.finish("completed")
    assert _meta(folder)["status"] == "crashed"


def test_an_exception_outside_a_session_reaches_the_next_session(folder):
    sb.crash_current(ValueError, ValueError("bad colour"), None, where="tk_callback")
    sb.start(folder, "va", cfg=CFG).finish()
    first = _events(folder)[0]
    assert first["event"] == "exception"
    assert json.loads(first["detail_json"]) == {"error": "ValueError: bad colour", "phase": "pre_session",
                                                "where": "tk_callback"}
    assert _meta(folder)["status"] == "completed"     # it did not happen during this session


# ---------- events ----------
def test_events_csv_has_the_spec_columns_and_typed_details(folder):
    bundle = sb.start(folder, "accuracy_test", user_name="s01_c3")
    bundle.event("collect_discard", target_idx=4, target_name="ring10_2", n_discarded=12)
    bundle.finish()
    with open(folder / sb.EVENTS_FILE, newline="", encoding="utf-8") as f:
        header = next(csv.reader(f))
    assert header == ["pc_timestamp_ms", "sdk_timestamp_ms_nearest", "event", "target_idx",
                      "target_name", "repeat_idx", "x", "y", "detail_json"]
    rows = _events(folder)
    assert [r["event"] for r in rows] == ["session_start", "collect_discard", "session_end"]
    discard = rows[1]
    assert (discard["target_idx"], discard["target_name"]) == ("4", "ring10_2")
    assert json.loads(discard["detail_json"]) == {"n_discarded": 12}
    assert json.loads(rows[2]["detail_json"]) == {"abort_reason": None, "status": "completed"}
    assert all(r["pc_timestamp_ms"].isdigit() for r in rows)


def test_what_happened_since_the_previous_session_is_copied_in(bundle_app):
    first, second = (bundle_app / "accuracy_test" / n for n in ("s01_c2_20261122_100000",
                                                               "s01_c3_20261122_100500"))
    sb.app_event("app_start", user_name="s01_c2")
    sb.start(first, "accuracy_test", user_name="s01_c2").finish()
    sb.app_event("clear_offset", method="2D", user_name="s01_c2", existed=True,
                 file=str(bundle_app / "calibration_profiles" / "s01_c2_sol_2d_offset.json"))
    sb.app_event("user_name_changed", old="s01_c2", new="s01_c3")
    sb.start(second, "accuracy_test", user_name="s01_c3").finish()

    assert [e["event"] for e in _events(first)] == ["app_start", "session_start", "session_end"]
    rows = _events(second)
    assert [e["event"] for e in rows] == ["clear_offset", "user_name_changed", "session_start", "session_end"]
    clear = json.loads(rows[0]["detail_json"])
    assert clear["phase"] == "pre_session"
    assert clear["file"] == "calibration_profiles/s01_c2_sol_2d_offset.json"
    assert json.loads(rows[1]["detail_json"]) == {"new": "s01_c3", "old": "s01_c2", "phase": "pre_session"}


def test_every_event_is_also_in_the_app_level_log(bundle_app):
    folder = bundle_app / "accuracy_test" / "s01_c3_20261122_100500"
    sb.app_event("user_name_changed", old="s01_c2", new="s01_c3")
    sb.start(folder, "accuracy_test", user_name="s01_c3").finish()
    (log,) = (bundle_app / "logs").glob("events_*.csv")
    with open(log, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [r["event"] for r in rows] == ["user_name_changed", "session_start", "session_end"]
    assert json.loads(rows[1]["detail_json"])["session_id"] == folder.name


def test_an_app_event_during_a_session_goes_into_that_session(folder):
    sb.start(folder, "accuracy_test", user_name="s01_c3")
    sb.app_event("user_name_changed", old="s01_c3", new="s02_c3")
    sb.finish_current("completed", None)
    assert [e["event"] for e in _events(folder)] == ["session_start", "user_name_changed", "session_end"]


def test_starting_a_session_closes_one_left_open(bundle_app):
    first, second = (bundle_app / "accuracy_test" / n for n in ("s01_c2_a", "s01_c2_b"))
    sb.start(first, "accuracy_test", user_name="s01_c2")
    sb.start(second, "accuracy_test", user_name="s01_c2")
    assert (_meta(first)["status"], _meta(first)["abort_reason"]) == ("aborted", "superseded_by_new_session")
    assert _meta(second)["status"] == "running"


# ---------- console tee ----------
def test_console_tee_keeps_the_app_log_and_a_slice_per_session(folder, bundle_app, capsys):
    log = sb.install_console_tee()
    try:
        print("before the session")
        bundle = sb.start(folder, "va", cfg=CFG)
        print("during the session")
        print("warning on stderr", file=sys.stderr)
        bundle.finish()
        print("after the session")
    finally:
        sb.uninstall_console_tee()
    shown = capsys.readouterr()
    assert "during the session" in shown.out and "warning on stderr" in shown.err   # screen unchanged
    app_log = log.read_text(encoding="utf-8")
    assert log.parent == bundle_app / "logs" and log.name.startswith("console_")
    for line in ("before the session", "during the session", "warning on stderr", "after the session"):
        assert line in app_log
    session_log = (folder / sb.CONSOLE_FILE).read_text(encoding="utf-8")
    assert "during the session" in session_log and "warning on stderr" in session_log
    assert "before the session" not in session_log and "after the session" not in session_log
    assert all(line.startswith("[") for line in session_log.splitlines())           # time-stamped


def test_console_tee_survives_a_windowed_build_without_a_console(bundle_app, monkeypatch):
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    log = sb.install_console_tee()
    try:
        print("no console here")
        print("nor here", file=sys.stderr)
        sys.stdout.flush()
    finally:
        sb.uninstall_console_tee()
    text = log.read_text(encoding="utf-8")
    assert "no console here" in text and "nor here" in text


def test_console_log_hides_the_user_profile_folder(bundle_app):
    home = str(Path.home())
    log = sb.install_console_tee()
    try:
        print(f"[Settings] Auto-loaded from {Path.home() / 'app' / 'last_settings_opt.json'}")
        print('  File "' + home.replace("\\", "/") + '/app/ntuh/flows/va_test.py", line 853')   # other slash
    finally:
        sb.uninstall_console_tee()
    lines = log.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2 and all("%USERPROFILE%" in line for line in lines)
    assert Path.home().name not in "".join(lines)


# ---------- calibration profiles (our_calibration) ----------
def _sol2d_profile(calib_dir, user_name, n_points=5):
    """A real Sol 2D offset profile, written by the app's own code. Returns its path."""
    from ntuh.sol import offset_calibration_2d as oc
    model = oc.Sol2DOffsetModel(offset_mode=oc.OFFSET_MODE_SCREEN)
    for i in range(n_points):
        model.add_calibration_point((100.0 + 300 * i, 200.0 + 150 * (i % 3)),
                                    (110.0 + 300 * i, 190.0 + 150 * (i % 3)), f"p{i}")
    assert model.train() and oc.save_sol_2d_offset(user_name, calib_dir, model, 3840, 2160)
    return oc.get_sol_2d_offset_path(user_name, calib_dir)


def test_a_loaded_profile_is_recorded_and_copied_byte_for_byte(bundle_app):
    calib_dir = bundle_app / "calibration_profiles"
    source = _sol2d_profile(calib_dir, "s01_c3")
    folder = bundle_app / "accuracy_test" / "s01_c3_20261122_100305"
    bundle = sb.start(folder, "accuracy_test", user_name="s01_c3")
    bundle.profile("sol2d_offset", source, True, applied=True)
    bundle.finish()

    block = _meta(folder)["our_calibration"]
    assert (block["expected"], block["loaded"]) == (True, True)             # C3 runs with our calibration
    (prof,) = block["profiles"]
    assert (prof["role"], prof["applied"], prof["loaded"], prof["load_error"]) == ("sol2d_offset", True, True, None)
    assert prof["looked_for_path"] == prof["source_path"] == "calibration_profiles/s01_c3_sol_2d_offset.json"
    assert prof["present"] == ["s01_c3_sol_2d_offset.json"]
    assert (prof["n_points"], prof["offset_mode"]) == (5, "screen")
    assert prof["calibration_timestamp"] and 0 <= prof["age_s_at_start"] < 60
    copy = folder / "calib_profile_snapshot.json"
    assert prof["snapshot"] == copy.name and copy.read_bytes() == source.read_bytes()
    assert prof["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert prof["bytes"] == source.stat().st_size
    loaded = [e for e in _events(folder) if e["event"] == "profile_loaded"]
    assert json.loads(loaded[0]["detail_json"])["looked_for_path"] == prof["looked_for_path"]


def test_the_20260918_failure_can_be_read_from_the_folder_alone(bundle_app):
    """A C3 test whose calibration folder holds only the C2 profile, after a Clear Offset and a
    changed User Name: the folder says our calibration was not loaded, which file the program
    looked for, which profiles were there, who ran it and what happened before the start."""
    from ntuh.sol import offset_calibration_2d as oc
    calib_dir = bundle_app / "calibration_profiles"
    _sol2d_profile(calib_dir, "s01_c2")
    sb.app_event("clear_offset", method="2D", user_name="s01_c3", existed=False, cleared=True,
                 file=str(calib_dir / "s01_c3_sol_2d_offset.json"))
    sb.app_event("user_name_changed", old="s01_c2", new="s01_c3")

    folder = bundle_app / "accuracy_test" / "s01_c3_20261122_100305"
    bundle = sb.start(folder, "accuracy_test", user_name="s01_c3", operator_code="OT1")
    data = oc.load_sol_2d_offset("s01_c3", calib_dir)                       # what the accuracy test does
    bundle.profile("sol2d_offset", oc.get_sol_2d_offset_path("s01_c3", calib_dir), data is not None,
                   applied=True)
    bundle.finish()

    meta = _meta(folder)                                                    # from here on: the folder only
    block = meta["our_calibration"]
    assert (block["expected"], block["loaded"]) == (True, False)
    (prof,) = block["profiles"]
    assert prof["looked_for_path"] == "calibration_profiles/s01_c3_sol_2d_offset.json"
    assert prof["present"] == ["s01_c2_sol_2d_offset.json"]
    assert (prof["source_path"], prof["sha256"], prof["snapshot"]) == (None, None, None)
    assert not (folder / "calib_profile_snapshot.json").exists()
    assert meta["operator"] == {"operator_code": "OT1"}
    assert (meta["subject"]["subject_code"], meta["condition"]["condition_code"]) == ("s01", "C3")
    rows = _events(folder)
    assert [e["event"] for e in rows] == ["clear_offset", "user_name_changed", "session_start",
                                          "profile_missing", "session_end"]
    assert all(json.loads(e["detail_json"])["phase"] == "pre_session" for e in rows[:2])
    missing = json.loads(rows[3]["detail_json"])
    assert (missing["exists"], missing["present"]) == (False, ["s01_c2_sol_2d_offset.json"])


def test_other_profiles_go_to_calib_profiles_and_a_big_webcam_folder_is_only_hashed(folder, bundle_app,
                                                                                    monkeypatch):
    calib_dir = bundle_app / "calibration_profiles" / "s01_9pt"
    calib_dir.mkdir(parents=True)
    (calib_dir / "svr_x.xml").write_text("<x/>", encoding="utf-8")
    (calib_dir / "svr_y.xml").write_text("<y/>", encoding="utf-8")
    offset_3d = calib_dir / "s01_c3_sol_offset.json"
    offset_3d.write_text('{"num_calibration_points": 3, "calibration_timestamp": "2026-11-22T09:00:00"}',
                         encoding="utf-8")
    bundle = sb.start(folder, "va", cfg=CFG)
    bundle.profile("webcam", calib_dir, True)
    bundle.profile("sol3d_offset", offset_3d, True)                         # loaded, but 2D is the method
    bundle.profile("sol2d_offset", calib_dir / "s01_c3_sol_2d_offset.json", False, applied=True)
    monkeypatch.setattr(sb, "PROFILE_COPY_MAX_BYTES", 5)
    bundle.profile("webcam", calib_dir, True)                               # the same folder, now "too big"
    bundle.finish()

    webcam, sol3d, sol2d, big = _meta(folder)["our_calibration"]["profiles"]
    assert [f["snapshot"] for f in webcam["files"]] == [
        "calib_profiles/webcam__s01_c3_sol_offset.json", "calib_profiles/webcam__svr_x.xml",
        "calib_profiles/webcam__svr_y.xml"]
    assert (folder / "calib_profiles" / "webcam__svr_x.xml").read_text(encoding="utf-8") == "<x/>"
    assert sol3d["snapshot"] == "calib_profiles/sol3d_offset__s01_c3_sol_offset.json"
    assert (sol3d["n_points"], sol3d["present"]) == (3, ["s01_c3_sol_offset.json"])
    assert (sol2d["loaded"], sol2d["snapshot"]) == (False, None)
    assert _meta(folder)["our_calibration"]["loaded"] is False              # the applied one is missing
    assert [f["snapshot"] for f in big["files"]] == [None, None, None]
    assert all(len(f["sha256"]) == 64 for f in big["files"])
    assert "calib_profiles/webcam__svr_y.xml" in _meta(folder)["bundle"]["files"]


@pytest.mark.parametrize("condition, expected", [("C1", False), ("C2", False), ("C3", True),
                                                 ("C4", False), ("C5", True), (None, None)])
def test_whether_our_calibration_is_expected_follows_the_condition(condition, expected):
    assert sb.our_calibration_expected(condition) is expected


# ---------- Sol built-in calibration, result files ----------
def test_the_sol_builtin_confirmation_is_in_every_session_started_after_it(bundle_app):
    first, second, third = (bundle_app / "accuracy_test" / n for n in ("a", "b", "c"))
    sb.start(first, "accuracy_test", user_name="s01_c2").finish()
    sb.note_sol_builtin(True, "2026-11-22T10:01:00.000+08:00", " s01_sol ")
    sb.start(second, "accuracy_test", user_name="s01_c4").finish()
    sb.note_sol_builtin(False, "2026-11-22T10:01:00.000+08:00", "s01_sol")
    sb.start(third, "accuracy_test", user_name="s01_c2").finish()
    assert _meta(first)["sol_builtin_calibration"] == {
        "source": "operator_confirmed", "confirmed": False, "performed_at": None, "chronus_participant": None}
    assert _meta(second)["sol_builtin_calibration"] == {
        "source": "operator_confirmed", "confirmed": True,
        "performed_at": "2026-11-22T10:01:00.000+08:00", "chronus_participant": "s01_sol"}
    assert _meta(third)["sol_builtin_calibration"]["performed_at"] is None  # unticked: no time


def test_a_result_file_is_written_into_the_folder_and_listed(folder):
    bundle = sb.start(folder, "va", cfg=CFG)
    bundle.write_json("va_result.json", {"n_trials": 9})
    bundle.finish()
    assert json.loads((folder / "va_result.json").read_text(encoding="utf-8")) == {"n_trials": 9}
    assert "va_result.json" in _meta(folder)["bundle"]["files"]
    sb.NULL.write_json("va_result.json", {})                                # practice mode: nothing


def test_write_csv_opens_in_excel_and_never_raises(folder, capsys):
    bundle = sb.start(folder, "va", cfg=CFG)
    assert bundle.write_csv("va_result.csv", ("a", "b"), [["1", "x y"]]) is True
    assert (folder / "va_result.csv").read_bytes() == b"\xef\xbb\xbfa,b\r\n1,x y\r\n"
    (folder / "taken.csv").mkdir()
    assert bundle.write_csv("taken.csv", ("a",), []) is False
    assert "taken.csv" in capsys.readouterr().out
    assert sb.NULL.write_csv("va_result.csv", ("a",), []) is False
