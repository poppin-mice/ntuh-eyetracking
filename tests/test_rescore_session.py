# -*- coding: utf-8 -*-
"""tools/rescore_session.py: scoring a session again with unchanged code reproduces the result it
saved, and never touches the session folder.
Synthetic sessions and participant codes only.
"""
import csv
import json

from ntuh.recording import session_bundle as sb
from ntuh.sol import accuracy_test as acc
from ntuh.vavf import va_scoring
from ntuh.version import get_version
from tools import check_session_bundle as chk
from tools import rescore_session as rs

# Passes 2 and 4, a catch trial, then fails 6 / passes 4 twice: four reversals, next level 6.
TRIALS = [(2.0, True, "normal"), (4.0, True, "normal"), (38.4, True, "catch"), (6.0, False, "normal"),
          (4.0, True, "normal"), (6.0, False, "normal"), (4.0, True, "normal")]
TRIAL_COLUMNS = ["trial_number", "cpd", "side", "start_timestamp", "end_timestamp", "result",
                 "stim_x", "stim_y", "eval_source", "trial_type"]          # as recorder.py writes them


def va_session(root, trials=TRIALS, saved=None, cfg=None):
    """A finished VA session folder: trial_events.csv and va_result.json as the test writes them.
    cfg: the settings the test ran with (session_meta.json -> config)."""
    folder = root / "VA_output" / "VA_s01_c3_sess1_20261122_100305"
    bundle = sb.start(folder, "va", user_name="s01_c3", cfg=cfg)
    with open(folder / "trial_events.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(TRIAL_COLUMNS)
        for i, (cpd, passed, kind) in enumerate(trials, start=1):
            writer.writerow([i, cpd, "left", 100.0 + i, 105.0 + i, "PASS" if passed else "FAIL",
                             960, 540, "Sol", kind])
    cfg = cfg or {}
    bundle.write_json(va_scoring.RESULT_FILE, saved or va_scoring.build_result(
        trials, cfg.get("va_threshold_rule"), cfg.get("va_conversion"), get_version("VA_center_opt")))
    bundle.finish()
    return folder


def accuracy_session(root):
    folder = root / "accuracy_test" / "s01_c3_20261122_100305"
    bundle = sb.start(folder, "accuracy_test", user_name="s01_c3")
    targets = [{"name": "center", "group": "center", "ecc_deg": 0.0, "x": 1920, "y": 1080},
               {"name": "ring10_0", "group": "10deg", "ecc_deg": 10.0, "x": 2603, "y": 1080},
               {"name": "ring10_1", "group": "10deg", "ecc_deg": 10.0, "x": 1237, "y": 1080}]
    records = [acc.compute_point_record(
        t, [(t["x"] + 31.7 + i, t["y"] - 12.3 + 0.7 * i) for i in range(30)],
        [(t["x"] + 3.1 + i / 3, t["y"] - 1.9 + 0.2 * i) for i in range(30)], 60.0, 3840, 59.5)
        for t in targets]
    acc.save_accuracy_report(folder, records, {"user": "s01_c3", "n_points": len(records),
                                               "result": acc.result_block(records)})
    bundle.finish()
    return folder


def _snapshot(folder):
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()}


# ---------- rescoring ----------
def test_rescoring_a_va_session_with_unchanged_code_reproduces_va_result(bundle_app):
    folder = va_session(bundle_app)
    before = _snapshot(folder)
    out, record = rs.rescore(folder)

    saved = json.loads((folder / va_scoring.RESULT_FILE).read_text(encoding="utf-8"))
    assert record["identical_to_saved"] is True
    assert record["result"] == saved                                    # every value, exactly
    assert (saved["stop_reason"], saved["legacy"]) == ("four_reversals", {"next_level_cpd": 6.0, "va_score": 0.3})
    version = get_version("VA_center_opt")
    assert out == bundle_app / "VA_output" / "_derived" / folder.name / f"rescore_{version}.json"
    assert json.loads(out.read_text(encoding="utf-8")) == record
    assert (record["session_id"], record["session_kind"]) == (folder.name, "va")
    assert record["session_app_version"] == record["rescored_with"]["app_version"] == version
    assert {"build_id", "dirty"} <= set(record["rescored_with"])        # which code did the rescoring
    assert record["inputs"] == {name: {"sha256": sb.sha256_file(folder / name)}
                                for name in ("trial_events.csv", sb.META_FILE)}
    assert _snapshot(folder) == before                                  # the session folder is only read
    assert chk.check_session(folder)["verdict"] == "PASS"


def test_rescoring_an_accuracy_test_reproduces_its_summary_and_result(bundle_app):
    folder = accuracy_session(bundle_app)
    before = _snapshot(folder)
    out, record = rs.rescore(folder, bundle_app / "derived")

    report = json.loads((folder / "accuracy_report.json").read_text(encoding="utf-8"))
    assert record["identical_to_saved"] is True
    assert record["result"] == {"summary": report["summary"], "result": report["meta"]["result"]}
    assert record["result"]["result"]["n"] == 3
    assert out.parent == bundle_app / "derived" / folder.name
    assert _snapshot(folder) == before


def test_a_result_the_current_code_would_not_give_is_reported_as_different(bundle_app, capsys):
    wrong = dict(va_scoring.build_result(TRIALS, app_version=get_version("VA_center_opt")), stop_reason="max_streak")
    folder = va_session(bundle_app, saved=wrong)
    assert rs.main([str(folder)]) == 1
    assert "DIFFERENT from the saved result" in capsys.readouterr().out
    out, record = rs.rescore(folder)
    assert record["identical_to_saved"] is False and record["result"]["stop_reason"] == "four_reversals"


def test_a_result_saved_by_another_version_still_compares_equal(bundle_app):
    folder = va_session(bundle_app, saved=va_scoring.build_result(TRIALS, app_version="0.0.1"))
    assert rs.main([str(folder)]) == 0                                   # app_version is not the result


def test_a_va_session_is_rescored_by_the_rule_and_conversion_it_ran_with(bundle_app):
    folder = va_session(bundle_app, cfg={"va_threshold_rule": "highest_passed", "va_conversion": "cpd_div_30"})
    _, record = rs.rescore(folder)
    assert record["identical_to_saved"] is True
    assert (record["result"]["threshold_rule"], record["result"]["threshold_cpd"]) == ("highest_passed", 4.0)
    assert (record["result"]["conversion"], record["result"]["decimal_va"]) == ("cpd_div_30", 0.133)


def test_what_cannot_be_rescored_is_refused(bundle_app, tmp_path, capsys):
    folder = va_session(bundle_app)
    assert rs.main([str(tmp_path)]) == 2                                 # not a session bundle
    assert rs.main([str(folder), "--out", str(folder / "derived")]) == 2
    assert "outside the session folder" in capsys.readouterr().err
    vf = bundle_app / "VF_output" / "VF_s01_c3_sess1_20261122_100305"
    sb.start(vf, "vf", user_name="s01_c3").finish()
    assert rs.main([str(vf)]) == 2
    assert "nothing to rescore for a 'vf' session" in capsys.readouterr().err

