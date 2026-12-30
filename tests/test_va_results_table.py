# -*- coding: utf-8 -*-
"""tools/va_results_table.py: one table from session folders and loose files. It never guesses,
never counts a test twice, never touches its input and never lets a typed name out.
Synthetic runs, names and participant codes only.
"""
import csv
import json
import shutil

import pytest
from test_va_table import COLUMNS_10, EXAMPLE, FOLDER, quality, session, table, trials_of, write_table

from ntuh.vavf import va_scoring, va_table
from ntuh.version import get_version
from tools import va_results_table as tool

MEASURED = "P2 P4 P6 F8 F6 P4 P6 P8 F10 P8"


def run(tmp_path, *inputs):
    """(exit code, the rows for NTUH, the LOCAL rows, the text of the README) of one run."""
    out = tmp_path / "out"
    shutil.rmtree(out, ignore_errors=True)
    code = tool.main([*map(str, inputs), "--out", str(out)])
    files = sorted(p.name for p in out.iterdir())
    stem = files[0][:-len(".csv")]
    assert files == [f"{stem}.csv", f"{stem}_LOCAL_paths.csv", f"{stem}_README.txt"]
    return (code, *(_read(out / f"{stem}{end}") for end in (".csv", "_LOCAL_paths.csv")),
            (out / f"{stem}_README.txt").read_text(encoding="utf-8-sig"))


def _read(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def snapshot(folder):
    return {p.relative_to(folder).as_posix(): (p.read_bytes(), p.stat().st_mtime_ns)
            for p in sorted(folder.rglob("*")) if p.is_file()}


def save_result(path, text=EXAMPLE, rule=None, **changes):
    """The va_result.json the app leaves beside a trial_events.csv."""
    result = va_scoring.build_result(trials_of(text), rule, app_version="1.8.0")
    (path.parent / "va_result.json").write_text(json.dumps({**result, **changes}), encoding="utf-8")


def save_meta(path, **blocks):
    """The session_meta.json of a VA session, as far as the tool reads it."""
    (path.parent / "session_meta.json").write_text(json.dumps({"session_kind": "va", **blocks}), encoding="utf-8")


# ---------- the table ----------
def test_a_folder_of_sessions_becomes_one_row_per_test(tmp_path, capsys):
    data = tmp_path / "data"
    quality(session(data / "day2", name="VA_s02_sess1_20261119_090000", text=MEASURED), 91.04)
    session(data / "day1")
    session(data / "day2", name="VA_s02_sess2_20261119_091500", text="P2 P4 F6")
    code, rows, local, _ = run(tmp_path, data)
    assert code == 0
    assert [(r["participant_code"], r["run"], r["status"]) for r in rows] == [
        ("s01", "1", "floor"), ("s02", "1", "measured"), ("s02", "2", "stopped_early")]       # by time
    assert tuple(rows[0]) == va_table.COLUMNS
    assert {r["notice"] for r in rows} == {va_scoring.PROVISIONAL_TEXT}
    assert {r["scored_by_version"] for r in rows} == {get_version("VA_center_opt")}
    assert (rows[1]["highest_passed_cpd"], rows[1]["last4_reversal_mean_cpd"], rows[1]["sol_valid_pct"]) == (
        "8", "7.5", "91.0")
    assert sorted((r["table_row"], r["note"]) for r in local) == [
        ("2", "floor"), ("3", "measured"), ("4", "stopped_early")]               # Excel's row numbers
    text = capsys.readouterr().out
    assert "3 trial files: 3 rows, 0 copies, 0 not a VA test" in text
    assert "1 measured, 0 ceiling, 1 floor, 1 stopped_early, 0 not_scored" in text


def test_the_input_is_only_read(tmp_path):
    data = tmp_path / "data"
    path = session(data)
    save_result(path)
    quality(path, 80.0)
    (path.parent / "webcam_video.mp4").write_bytes(b"video")
    before = snapshot(data)
    run(tmp_path, data)
    assert snapshot(data) == before


@pytest.mark.parametrize("out", ["data/out", "data", f"data/{FOLDER}/out", f"elsewhere/{FOLDER}/out"])
def test_the_output_never_goes_into_the_data(tmp_path, capsys, out):
    session(tmp_path / "data")
    session(tmp_path / "elsewhere")
    before = snapshot(tmp_path)
    assert tool.main([str(tmp_path / "data"), "--out", str(tmp_path / out)]) == 2
    assert "outside" in capsys.readouterr().err
    assert snapshot(tmp_path) == before


def test_usage_errors(tmp_path, capsys):
    session(tmp_path / "data")
    (tmp_path / "empty").mkdir()
    with pytest.raises(SystemExit) as e:
        tool.main([str(tmp_path / "data")])                                      # --out is required
    assert e.value.code == 2
    assert tool.main([str(tmp_path / "gone"), "--out", str(tmp_path / "out")]) == 2
    assert tool.main([str(tmp_path / "empty"), "--out", str(tmp_path / "out")]) == 2
    assert "no trial file" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()
    (tmp_path / "file").write_text("x", encoding="utf-8")
    assert tool.main([str(tmp_path / "data"), "--out", str(tmp_path / "file")]) == 2     # cannot be written


# ---------- which files ----------
def test_a_session_folder_is_not_searched_further(tmp_path):
    path = session(tmp_path / "data")
    write_table(path.parent / "copy" / "trial_events.csv", table(MEASURED))
    write_table(path.parent / "trial_events_old.csv", table(MEASURED))
    _, rows, local, _ = run(tmp_path, tmp_path / "data")
    assert len(rows) == len(local) == 1


def test_loose_files_are_found_by_name_or_by_columns(tmp_path, capsys):
    data = tmp_path / "data"
    write_table(data / "scores.csv", table(EXAMPLE))                             # has the three columns
    write_table(data / "sol_gaze_data.csv", [["pc_timestamp_ms", "is_valid"], ["1", "1"]])
    (data / "trial_events (2).xlsx").write_bytes(b"PK\x03\x04")
    (data / "VA_s02_sess1_20261119_090000.xlsx").write_bytes(b"PK\x03\x04 s02")
    (data / "Testname list.xlsx").write_bytes(b"PK\x03\x04")                     # somebody's other workbook
    (data / "~$trial_events (2).xlsx").write_bytes(b"lock")
    (data / "trial_events.mp4").write_bytes(b"video")
    (data / "VA_s03_sess1_20261119_100000").mkdir()                              # no trials were saved
    code, rows, local, _ = run(tmp_path, data)
    assert code == 1
    assert [(r["participant_code"], r["check"]) for r in rows] == [
        ("", "ok"), ("s02", "Excel workbook: need the CSV"), ("", "Excel workbook: need the CSV")]
    assert rows[0]["session_id"].startswith("file_") and rows[0]["test_time"] == "10:03:05"
    assert sorted(r["note"] for r in local if not r["file"]) == [
        "VA folder without trial_events.csv", "other Excel workbook, not read"]
    out = capsys.readouterr().out
    assert "1 VA folder without trial_events.csv" in out and "1 other Excel workbook, not read" in out


def test_a_file_can_be_named_directly_and_is_read_once(tmp_path):
    path = session(tmp_path / "data")
    code, rows, local, _ = run(tmp_path, path, path.parent, tmp_path / "data")
    assert (code, len(rows), len(local), rows[0]["session_id"]) == (0, 1, 1, FOLDER)
    other = write_table(tmp_path / "list.csv", [["a", "b"], ["1", "2"]])
    code, rows, _, _ = run(tmp_path, other)                                      # asked for, so answered
    assert (code, rows[0]["check"]) == (1, "not a trial_events file")


def test_a_relative_path_still_knows_its_folder(tmp_path, monkeypatch):
    path = session(tmp_path / "data")
    monkeypatch.chdir(path.parent)
    _, rows, local, _ = run(tmp_path, "trial_events.csv")
    assert (rows[0]["session_id"], local[0]["path"]) == (FOLDER, str(path))


def test_vf_and_accuracy_tests_give_no_row(tmp_path, capsys):
    data = tmp_path / "data"
    vf = [COLUMNS_10[:9]] + [[str(i), "0.0", "VF", "1", "2", "PASS", "1", "1", "Sol"] for i in (1, 2)]
    write_table(data / "VF_s01_sess1_20261118_110000" / "trial_events.csv", vf)
    write_table(data / "(012)VF_s02_sess1_20261118_110000" / "trial_events.csv", vf[:1])
    write_table(data / "012" / "trial_events.csv", vf)
    accuracy = session(data, name="s01_c3_20261118_120000")
    (accuracy.parent / "session_meta.json").write_text('{"session_kind": "accuracy_test"}', encoding="utf-8")
    code, rows, local, _ = run(tmp_path, data)
    assert (code, rows, [r["note"] for r in local]) == (0, [], ["not a VA test"] * 4)
    assert "4 trial files: 0 rows, 0 copies, 4 not a VA test" in capsys.readouterr().out


# ---------- names ----------
def test_a_typed_name_reaches_only_the_local_file(tmp_path):
    data = tmp_path / "data"
    session(data / "Testname 測試者", name="VA_測試者_sess1_20261118_100305")
    session(data / "Testname 測試者", name="(012)VA_Testname_sol_sess1_20261118_110000", start=1794970800.5)
    write_table(data / "Testname 測試者.csv", table(MEASURED))
    code, rows, local, readme = run(tmp_path, data)
    assert (code, len(rows)) == (0, 3) and not any(r["participant_code"] for r in rows)
    assert sorted(r["session_id"].split("_2026")[0] for r in rows)[:2] == [
        "(012)VA_[not-a-code]_sess1", "VA_[not-a-code]_sess1"]
    for sent in [p for p in (tmp_path / "out").iterdir() if "LOCAL" not in p.name]:
        assert "Testname".encode() not in sent.read_bytes() and "測試者".encode() not in sent.read_bytes()
    assert sum("Testname" in r["path"] for r in local) == 3
    assert {r["session_id"] for r in rows} == {r["session_id"] for r in local}


def test_the_code_comes_from_the_session_record_of_a_folder_with_another_name(tmp_path):
    path = session(tmp_path / "data", name="012")
    (path.parent / "session_meta.json").write_text(json.dumps({
        "session_kind": "va", "session_id": FOLDER, "subject": {"subject_code": "s01"},
        "condition": {"condition_code": "C3"}}), encoding="utf-8")
    _, rows, _, _ = run(tmp_path, tmp_path / "data")
    assert (rows[0]["participant_code"], rows[0]["condition"], rows[0]["session_id"]) == ("s01", "C3", FOLDER)


def test_two_names_for_one_test_are_not_a_choice_for_the_tool(tmp_path):
    """The folder was renamed to another participant than the record inside it says."""
    path = session(tmp_path / "data")
    (path.parent / "session_meta.json").write_text(json.dumps({
        "session_kind": "va", "session_id": FOLDER.replace("s01", "s02"), "subject": {"subject_code": "s02"}}),
        encoding="utf-8")
    code, rows, _, _ = run(tmp_path, tmp_path / "data")
    assert (code, rows[0]["check"]) == (1, "the names of this test give different participants or conditions")


# ---------- the same test twice ----------
def test_a_copy_gives_no_second_row(tmp_path, capsys):
    session(tmp_path / "a")
    session(tmp_path / "b")                                                      # the same bytes
    write_table(tmp_path / "c" / FOLDER / "trial_events.csv", table(EXAMPLE), "utf-8-sig", ";")
    write_table(tmp_path / "d" / "Testname.csv", table(EXAMPLE))                 # the same bytes, no name
    code, rows, local, _ = run(tmp_path, *(tmp_path / d for d in "abcd"))
    assert (code, len(rows), rows[0]["session_id"]) == (0, 1, FOLDER)
    assert sorted(r["note"] for r in local) == ["copy of row 2"] * 3 + ["floor"]
    assert "4 trial files: 1 rows, 3 copies, 0 not a VA test" in capsys.readouterr().out


def test_the_hospital_number_does_not_make_it_another_test(tmp_path):
    plain, numbered = (session(tmp_path / d, name=n) for d, n in (("a", FOLDER), ("b", "(012)" + FOLDER)))
    write_table(numbered, table(EXAMPLE), "utf-8-sig")                           # not the same bytes
    code, rows, local, _ = run(tmp_path, tmp_path / "a", tmp_path / "b")
    assert (code, [r["session_id"] for r in rows]) == (0, ["(012)" + FOLDER])    # the number is kept
    assert [r["note"] for r in local] == ["copy of row 2", "floor"]


def test_the_copy_that_tells_more_is_the_one_shown(tmp_path):
    session(tmp_path / "a", name="VA_Testname_sess1_20261118_100305")
    quality(session(tmp_path / "b", name="VA_s01_sess1_20261118_100305"), 66.6)  # renamed to the code later
    _, rows, _, _ = run(tmp_path, tmp_path / "a", tmp_path / "b")
    assert [(r["participant_code"], r["sol_valid_pct"]) for r in rows] == [("s01", "66.6")]


def test_one_name_with_different_trials_scores_neither(tmp_path):
    session(tmp_path / "a")
    session(tmp_path / "b", name="(012)" + FOLDER, text=MEASURED)
    code, rows, _, _ = run(tmp_path, tmp_path / "a", tmp_path / "b")
    assert code == 1
    assert [r["check"] for r in rows] == ["another file of this test has different trials"] * 2
    assert not any(r["highest_passed_cpd"] or r["trials"] for r in rows)


def test_a_damaged_copy_does_not_take_the_good_one_with_it(tmp_path):
    session(tmp_path / "a")
    write_table(tmp_path / "b" / FOLDER / "trial_events.csv", [["nothing", "useful"]])
    code, rows, _, _ = run(tmp_path, tmp_path / "a", tmp_path / "b")
    assert (code, sorted((r["status"], r["check"]) for r in rows)) == (
        1, [("floor", "ok"), ("not_scored", "not a trial_events file")])


def test_one_file_under_two_tests_scores_neither(tmp_path):
    """The trials of one test were copied into the folder of another one."""
    session(tmp_path / "data")
    session(tmp_path / "data", name="VA_s02_sess1_20261119_090000")
    code, rows, _, _ = run(tmp_path, tmp_path / "data")
    assert code == 1
    assert [(r["participant_code"], r["check"]) for r in rows] == [
        (code, "another test has exactly the same file") for code in ("s01", "s02")]


def test_two_tests_without_trials_are_two_tests(tmp_path):
    """Their files are equal, but only because both hold nothing but the header."""
    session(tmp_path / "data", text="")
    session(tmp_path / "data", name="VA_s02_sess1_20261119_090000", text="")
    _, rows, _, _ = run(tmp_path, tmp_path / "data")
    assert [(r["participant_code"], r["check"]) for r in rows] == [
        ("s01", "no trials recorded"), ("s02", "no trials recorded")]


def test_equal_outcomes_of_two_tests_are_two_rows(tmp_path):
    session(tmp_path / "data", text=MEASURED)
    session(tmp_path / "data", name="VA_s02_sess1_20261119_090000", text=MEASURED, start=1795050000.5)
    assert len(run(tmp_path, tmp_path / "data")[1]) == 2


# ---------- the result the app saved ----------
def test_a_saved_result_is_used_as_it_is(tmp_path):
    path = session(tmp_path / "data")
    save_result(path)
    code, rows, _, _ = run(tmp_path, tmp_path / "data")
    assert (code, rows[0]["source"], rows[0]["scored_by_version"]) == (0, "va_result.json", "1.8.0")
    assert (rows[0]["status"], rows[0]["judged_by"], rows[0]["highest_passed_cpd"]) == ("floor", "Sol", "6")
    session(tmp_path / "data", text="")                                          # Q before the first trial
    save_result(path, text="")
    assert run(tmp_path, tmp_path / "data")[1][0]["status"] == "stopped_early"


def test_the_rule_the_test_ran_with_is_used(tmp_path):
    """First that of va_result.json, then the settings in session_meta.json, then the default."""
    path = session(tmp_path / "data", text=MEASURED)
    seen = lambda: run(tmp_path, tmp_path / "data")[1][0]
    assert seen()["result_screen"] == "Threshold: 7.50 cpd"
    save_meta(path, config={"va_threshold_rule": "highest_passed", "va_conversion": "cpd_div_30"})
    assert (seen()["result_screen"], seen()["source"]) == ("Threshold: 8.00 cpd", "trial_events.csv")
    save_result(path, MEASURED, rule="legacy_next_level")
    assert (seen()["result_screen"], seen()["source"]) == ("Threshold: 10.00 cpd", "va_result.json")
    (path.parent / "va_result.json").unlink()
    for config in ({"va_threshold_rule": "Testname"}, {"va_threshold_rule": ["x"]}, "x", None):
        save_meta(path, config=config)
        assert seen()["result_screen"] == "Threshold: 7.50 cpd"


@pytest.mark.parametrize("changes", [
    {"threshold_cpd": 17.5}, {"measurable": False}, {"floor": True}, {"ceiling": True}, {"stop_reason": "max_streak"},
    {"stop_reason": None}, {"rules": {}}, {"legacy": {"next_level_cpd": 10.0, "va_score": 0.9}}, {"legacy": None},
    {"rules": {"last4_reversal_mean_cpd": 7.5, "highest_passed_cpd": 18.0, "legacy_next_level_cpd": 10.0}},
], ids=str)
def test_a_saved_result_with_another_value_is_refused(tmp_path, changes):
    save_result(session(tmp_path / "data", text=MEASURED), MEASURED, **changes)
    code, rows, _, readme = run(tmp_path, tmp_path / "data")
    assert (code, rows[0]["status"], rows[0]["check"]) == (
        1, "not_scored", "va_result.json has other values than its trials give")
    assert f"{rows[0]['check']}：" in readme


def test_a_saved_result_does_not_replace_the_check_of_the_trials(tmp_path):
    """Both files say the same, but no staircase of the VA test shows these levels."""
    save_result(session(tmp_path / "data", text="P2 P6 P8"), "P2 P6 P8")
    code, rows, _, _ = run(tmp_path, tmp_path / "data")
    assert (code, rows[0]["check"]) == (1, "row 2: 6 cpd, staircase expects 4")


@pytest.mark.parametrize("version, shown", [("1.18.0", "1.18.0"), ("=1+1", None), (None, None), ("Testname", None),
                                            ({"a": 1}, None)])
def test_only_a_version_number_is_shown_as_one(tmp_path, version, shown):
    save_result(session(tmp_path / "data"), app_version=version)
    row = run(tmp_path, tmp_path / "data")[1][0]
    assert (row["source"], row["scored_by_version"]) == ("va_result.json", shown or get_version("VA_center_opt"))


@pytest.mark.parametrize("trial", [{"result": ""}, {"result": None}, {"result": "FAIL"}, {"cpd": None}, {"cpd": 4.0},
                                   {"trial_type": "catch"}, None], ids=str)
def test_one_wrong_trial_in_a_saved_result_is_refused(tmp_path, trial):
    path = session(tmp_path / "data")
    trials = va_scoring.build_result(trials_of(EXAMPLE))["trials"]
    trials[0] = trial and {**trials[0], **trial}
    save_result(path, trials=trials)
    code, rows, _, _ = run(tmp_path, tmp_path / "data")
    assert (code, rows[0]["check"]) == (1, va_table.SAVED_DIFFERS)


def test_a_saved_result_of_other_trials_is_refused(tmp_path):
    """Also what an error trial leaves: a FAIL in the result that is no row of trial_events.csv."""
    path = session(tmp_path / "data", text="P2 P4 F6")
    save_result(path, text="P2 P4 F6 F4")
    code, rows, _, _ = run(tmp_path, tmp_path / "data")
    assert (code, rows[0]["status"]) == (1, "not_scored")
    assert rows[0]["check"] == "va_result.json and trial_events.csv have different trials"


@pytest.mark.parametrize("text", ["{", "[]", '{"schema": "other"}', '{"schema": "ntuh.va_result"}',
                                  '{"schema": "ntuh.va_result", "trials": 5}'])
def test_an_unusable_saved_result_is_computed_again(tmp_path, text):
    path = session(tmp_path / "data")
    (path.parent / "va_result.json").write_text(text, encoding="utf-8")
    code, rows, _, _ = run(tmp_path, tmp_path / "data")
    assert (code, rows[0]["source"], rows[0]["status"]) == (0, "trial_events.csv", "floor")


# ---------- refused files and the console ----------
def test_what_was_not_scored_is_listed_with_its_path(tmp_path, capsys):
    good, bad = session(tmp_path / "data"), session(tmp_path / "data", "P2 P6", "VA_s02_sess1_20261119_090000")
    code, rows, local, _ = run(tmp_path, tmp_path / "data")
    assert code == 1
    assert rows[1]["check"] == "row 2: 6 cpd, staircase expects 4"
    assert [r["note"] for r in local] == ["floor", "not_scored: row 2: 6 cpd, staircase expects 4"]
    out = capsys.readouterr().out
    assert str(bad) in out and str(good) not in out


def test_the_readme_explains_every_column_and_status(tmp_path):
    session(tmp_path / "data")
    readme = run(tmp_path, tmp_path / "data")[3]
    for name, meaning in {**va_table.COLUMN_MEANINGS, **va_table.STATUS_MEANINGS}.items():
        assert f"{name}：{meaning}" in readme
    assert b"\r\n" in next((tmp_path / "out").glob("*_README.txt")).read_bytes()
