# -*- coding: utf-8 -*-
"""ntuh/vavf/va_table.py: one row of the VA result table, and which trial files are refused.

Runs are written as in test_va_scoring.py ("P2 F4"), with "cF" / "cP" for a catch trial. Synthetic
runs, dates and participant codes only.
"""
import ast
import codecs
import csv
import json
import shutil
from datetime import datetime, timedelta, timezone

import pytest
from test_va_scoring import PATTERNS

from ntuh.recording import recorder as rec_mod
from ntuh.recording import session_bundle as sb
from ntuh.vavf import va_scoring, va_table
from ntuh.version import get_version
from tools import check_session_bundle as chk
from tools import va_results_table as tool

FOLDER = "VA_s01_c3_sess1_20261118_100305"
START = datetime(2026, 11, 18, 10, 3, 5, 250000, timezone(timedelta(hours=8))).timestamp()
CATCH_CPD = 26.12345678901234
COLUMNS_10 = ["trial_number", "cpd", "side", "start_timestamp", "end_timestamp", "result",
              "stim_x", "stim_y", "eval_source", "trial_type"]          # as recorder.py writes them
EXAMPLE = "P2 P4 cF cF cF P6 F8 P6 F8 F6 F4 F2"         # the worked example of doc/VA_center_opt.md


def trials_of(text):
    """"P2 cF" -> [(2.0, True, "normal"), (CATCH_CPD, False, "catch")]"""
    return [(CATCH_CPD, t[1] == "P", "catch") if t[0] == "c" else (float(t[1:]), t[0] == "P", "normal")
            for t in text.split()]


def table(text, source="Sol", start=START):
    """The content of trial_events.csv as a list of rows, header first."""
    return [list(COLUMNS_10)] + [
        [str(i), str(cpd), "left", str(start + 10 * i - 10), str(start + 10 * i - 5),
         "PASS" if passed else "FAIL", "960", "540", source, kind]
        for i, (cpd, passed, kind) in enumerate(trials_of(text), start=1)]


def write_table(path, rows, encoding="utf-8", delimiter=","):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding=encoding) as f:
        csv.writer(f, delimiter=delimiter).writerows(rows)
    return path


def session(root, text=EXAMPLE, name=FOLDER, **kwargs):
    """A session folder with only a trial_events.csv. Returns the path of that file."""
    return write_table(root / name / "trial_events.csv", table(text, **kwargs))


def problem_of(path):
    trials, problem = va_table.read_trials(path)
    return problem or va_table.path_problem(trials)


def problem_of_levels(text):
    return va_table.path_problem(trials_of(text))


def row_of(text, facts=None):
    result = va_scoring.build_result(trials_of(text), app_version="1.19.2")
    return va_table.row(result, va_table.identity(FOLDER), "trial_events.csv", facts)


# ---------- the row ----------
def test_the_worked_example_gives_exactly_the_documented_row():
    row = row_of(EXAMPLE, {"judged_by": "Sol", "sol_valid_pct": "87.3"})
    assert row == {
        "test_date": "2026-11-18", "test_time": "10:03:05", "participant_code": "s01",
        "condition": "C3", "run": "1", "judged_by": "Sol", "sol_valid_pct": "87.3", "status": "floor",
        "old_screen_cpd": "2", "old_screen_va": "0.1", "highest_passed_cpd": "6",
        "last4_reversal_mean_cpd": "", "result_screen": "Not measurable (<= 2 cpd floor)",
        "stop_reason": "four_consecutive_fails", "n_trials": "9", "n_catch_trials": "3",
        "catch_passed": "0", "trials": "2P 4P cF cF cF 6P 8F 6P 8F 6F 4F 2F",
        "source": "trial_events.csv", "scored_by_version": "1.19.2", "check": "ok",
        "notice": "PROVISIONAL - not for clinical use", "session_id": FOLDER}
    assert tuple(row) == va_table.COLUMNS


def test_the_columns_and_their_order():
    assert va_table.COLUMNS == (
        "test_date", "test_time", "participant_code", "condition", "run", "judged_by", "sol_valid_pct",
        "status", "old_screen_cpd", "old_screen_va", "highest_passed_cpd", "last4_reversal_mean_cpd",
        "result_screen", "stop_reason", "n_trials", "n_catch_trials", "catch_passed", "trials", "source",
        "scored_by_version", "check", "notice", "session_id")
    assert tuple(va_table.COLUMN_MEANINGS) == va_table.COLUMNS and all(va_table.COLUMN_MEANINGS.values())
    assert tuple(va_table.STATUS_MEANINGS) == ("measured", "ceiling", "floor", "stopped_early", "not_scored")


def test_the_explanations_agree_with_the_staircase():
    """18 cpd is the last level shown: 20 cpd is the limit and ends the test without a trial."""
    ceiling, streak = va_table.STATUS_MEANINGS["ceiling"], va_table.COLUMN_MEANINGS["stop_reason"]
    for text in (ceiling, streak):
        assert "18 cpd" in text and "20 cpd" in text and "最細" not in text
    assert problem_of_levels("P2 P4 P6 P8 P10 P12 P14 P16 P18") is None
    assert problem_of_levels("P2 P4 P6 P8 P10 P12 P14 P16 P18 P20").endswith("staircase had already ended")
    assert "前一題一般題目" in va_table.COLUMN_MEANINGS["last4_reversal_mean_cpd"]
    assert "1.13.0" in va_table.COLUMN_MEANINGS["run"]
    assert "#######" in va_table.COLUMN_MEANINGS["test_date"]


STATUS_OF_PATTERN = {"four_fails_in_a_row_at_the_floor": "floor", "passes_all_the_way_up": "ceiling",
                     "stopped_by_the_operator": "stopped_early"}


@pytest.mark.parametrize("name, text, legacy, highest, reversals, mean, stop, floor", PATTERNS,
                         ids=[p[0] for p in PATTERNS])
def test_status_and_values_of_each_pattern(name, text, legacy, highest, reversals, mean, stop, floor):
    row = row_of(text)
    assert row["status"] == STATUS_OF_PATTERN.get(name, "measured")
    values = [row[c] for c in ("old_screen_cpd", "old_screen_va", "highest_passed_cpd",
                               "last4_reversal_mean_cpd", "result_screen")]
    if stop is None:                            # stopped with Q: no value, the trials stay
        assert values == [""] * 5 and row["stop_reason"] == ""
    else:
        assert values == [f"{legacy:g}", f"{min(0.9, legacy / 20):g}", f"{highest:g}",
                          "" if mean is None else f"{mean:g}",
                          va_scoring.result_lines(va_scoring.build_result(trials_of(text)))[0]]
        assert row["stop_reason"] == stop
    assert (row["n_trials"], row["n_catch_trials"], row["catch_passed"]) == (str(len(text.split())), "0", "")
    assert row["trials"] == " ".join(t[1:] + t[0] for t in text.split())


def test_catch_passed_counts_the_passes_without_seeing():
    row = row_of("P2 P4 cP cF cP F6")
    assert (row["n_trials"], row["n_catch_trials"], row["catch_passed"]) == ("3", "3", "2")
    assert row["trials"] == "2P 4P cP cF cP 6F"


def test_a_refused_file_has_its_identity_the_reason_and_no_values():
    row = va_table.not_scored(va_table.identity(FOLDER), va_table.NO_TRIALS, "trial_events.csv")
    assert {c: v for c, v in row.items() if v} == {
        "test_date": "2026-11-18", "test_time": "10:03:05", "participant_code": "s01", "condition": "C3",
        "run": "1", "status": "not_scored", "source": "trial_events.csv", "check": "no trials recorded",
        "notice": va_scoring.PROVISIONAL_TEXT, "session_id": FOLDER}
    assert tuple(row) == va_table.COLUMNS


# ---------- who and when ----------
@pytest.mark.parametrize("name, code, condition, run", [
    ("VA_s01_c3_sess1_20261118_100305", "s01", "C3", "1"),
    ("VA_K03_sess12_20261118_100305", "K03", "", "12"),
    ("VA_s05_c5-1_sess1_20261118_100305", "s05", "C5", "1"),
    ("VA_s01_sol_sess2_20261118_100305", "s01", "", "2"),               # the tracker is not the code
    ("VA_s01_webcam_sess1_20261118_100305", "s01", "", "1"),
    ("VA_s01_Sol_c3_sess1_20261118_100305", "s01", "C3", "1"),
    ("VA_s01_c3_sol-2_sess1_20261118_100305", "s01", "C3", "1"),
    ("(012)VA_s01_sol_sess1_20261118_100305", "s01", "", "1"),          # the hospital's own number
])
def test_identity_from_a_folder_name(name, code, condition, run):
    assert va_table.identity(name) == {
        "test_date": "2026-11-18", "test_time": "10:03:05", "participant_code": code,
        "condition": condition, "run": run, "session_id": name}


@pytest.mark.parametrize("name, session_id", [
    ("VA_Testname_sess1_20261118_100305", "VA_[not-a-code]_sess1_20261118_100305"),
    ("VA_s01 Testname_sess1_20261118_100305", "VA_[not-a-code]_sess1_20261118_100305"),
    ("VA_測試者_sess1_20261118_100305", "VA_[not-a-code]_sess1_20261118_100305"),
    ("VA_s０1_sess1_20261118_100305", "VA_[not-a-code]_sess1_20261118_100305"),     # not ASCII
    ("(012)VA_Testname_sol_sess1_20261118_100305", "(012)VA_[not-a-code]_sess1_20261118_100305"),
    ("（012）VA_Testname_sess1_20261118_100305", "(012)VA_[not-a-code]_sess1_20261118_100305"),
])
def test_a_name_that_is_not_a_code_is_never_returned(name, session_id):
    ident = va_table.identity(name)
    assert (ident["participant_code"], ident["session_id"]) == ("", session_id)
    assert (ident["test_date"], ident["test_time"], ident["run"]) == ("2026-11-18", "10:03:05", "1")


@pytest.mark.parametrize("name", ["012", "new folder", "VF_s01_sess1_20261118_100305", "trial_events",
                                  "VA_s01_sess1_20261118_100305_Testname", "VA_s01_20261118_100305"])
def test_any_other_name_says_nothing(name):
    assert set(va_table.identity(name).values()) == {""}


def test_the_session_record_comes_before_the_folder_name():
    meta = {"subject": {"subject_code": "s02"}, "condition": {"condition_code": "C5"}}
    ident = va_table.identity("VA_Testname_sess1_20261118_100305", meta)
    assert (ident["participant_code"], ident["condition"]) == ("s02", "C5")
    assert ident["session_id"] == "VA_[not-a-code]_sess1_20261118_100305"       # still hides the name
    unknown = {"subject": {"subject_code": None}, "condition": {"condition_code": None}}
    assert va_table.identity(FOLDER, unknown) == va_table.identity(FOLDER)
    typed = {"subject": {"subject_code": "Testname"}, "condition": {"condition_code": "Testname"}}
    assert "Testname" not in va_table.identity("VA_x_sess1_20261118_100305", typed).values()


# ---------- reading trial_events.csv ----------
def test_a_file_written_by_the_app_is_read_in_full(tmp_path):
    assert va_table.read_trials(session(tmp_path)) == (trials_of(EXAMPLE), None)
    assert va_table.path_problem(trials_of(EXAMPLE)) is None


def test_the_9_column_file_of_the_older_versions_gives_the_same_trials(tmp_path):
    text = "P2 P4 P6 F8 F6 P4 P6 P8 F10 P8"
    old = write_table(tmp_path / "old.csv", [r[:9] for r in table(text)])
    assert va_table.read_trials(old) == va_table.read_trials(session(tmp_path, text)) == (trials_of(text), None)


def _short_numbers(rows):
    """What Excel writes for these cells: 2 for 2.0, 1.8E+09 for a time, a shorter catch level."""
    return [rows[0]] + [[r[0], "26.12346" if r[9] == "catch" else f"{float(r[1]):g}", r[2], "1.8E+09", "1.8E+09"]
                        + r[5:] for r in rows[1:]]


@pytest.mark.parametrize("change, encoding, delimiter", [
    (lambda rows: rows, "utf-8-sig", ","),
    (lambda rows: [rows[0] + ["備註"]] + [r + ["右眼"] for r in rows[1:]], "cp950", ","),
    (_short_numbers, "utf-8", ","),
    (lambda rows: rows + [[""] * 10] * 3, "utf-8", ","),
    (lambda rows: rows, "utf-8", ";"),
    (lambda rows: rows, "utf-8", "\t"),
    (lambda rows: rows, "utf-16", "\t"),                        # Excel's "Unicode text"
    (lambda rows: [rows[0]] + rows[:0:-1], "utf-8", ","),       # sorted another way
    (lambda rows: [[f" {c.upper()} " for c in r] for r in rows], "utf-8", ","),
], ids=["bom", "cp950", "short_numbers", "blank_rows", "semicolon", "tab", "utf16", "sorted", "case_and_spaces"])
def test_a_file_saved_again_by_excel_gives_the_same_trials(tmp_path, change, encoding, delimiter):
    path = write_table(tmp_path / "saved.csv", change(table(EXAMPLE)), encoding, delimiter)
    trials, problem = va_table.read_trials(path)
    assert problem is None and va_table.path_problem(trials) is None
    assert va_table.same_trials(trials, trials_of(EXAMPLE))
    normal = lambda ts: [t for t in ts if t[2] == "normal"]
    assert normal(trials) == normal(trials_of(EXAMPLE))


def _with(row, column, value):
    rows = table(EXAMPLE)
    rows[row][COLUMNS_10.index(column)] = value
    return rows


@pytest.mark.parametrize("rows, problem", [
    (table(EXAMPLE)[:1], "no trials recorded"),
    (table(EXAMPLE)[:1] + [[""] * 10] * 2, "no trials recorded"),
    ([["trial_number", "level", "result"], ["1", "2.0", "PASS"]], "not a trial_events file"),
    ([[]], "not a trial_events file"),
    ([table(EXAMPLE)[0] + ["cpd"]] + [r + ["4"] for r in table(EXAMPLE)[1:]], "not a trial_events file"),
    (_with(2, "cpd", "four"), "row 2: unreadable cpd"),
    (_with(2, "cpd", "nan"), "row 2: unreadable cpd"),
    (_with(2, "cpd", ""), "row 2: unreadable cpd"),
    (_with(7, "result", "?"), "row 7: unreadable result"),
    (_with(3, "trial_type", "acc_target"), "row 3: unreadable trial_type"),
    (_with(4, "trial_number", "3"), "a trial is missing or repeated"),
    (_with(4, "trial_number", ""), "a trial is missing or repeated"),
    (table(EXAMPLE)[:5] + table(EXAMPLE)[6:], "a trial is missing or repeated"),
    (table(EXAMPLE)[:1] + table(EXAMPLE)[2:], "a trial is missing or repeated"),
    (_with(6, "cpd", "8.0"), "row 6: 8 cpd, staircase expects 6"),
    (_with(3, "trial_type", ""), "row 3: 26.1234567890123 cpd, staircase expects 6"),   # an unlabelled catch trial
    (_with(6, "cpd", "6.0000001"), "row 6: 6.0000001 cpd, staircase expects 6"),
    (_with(3, "cpd", "6.0"), "row 3: 6 cpd, a catch trial is above 20"),            # a normal trial labelled catch
    (_with(3, "cpd", "20.0"), "row 3: 20 cpd, a catch trial is above 20"),
    (_with(6, "result", "FAIL"), "row 7: 8 cpd, staircase expects 4"),
    (table(EXAMPLE + " F2"), "row 13: 2 cpd, staircase had already ended"),
])
def test_what_is_refused_and_why(tmp_path, rows, problem):
    assert problem_of(write_table(tmp_path / "trial_events.csv", rows)) == problem


def test_a_missing_trial_is_refused_also_when_the_rows_were_numbered_again(tmp_path):
    """An error trial that moved the staircase without leaving a row."""
    assert problem_of(session(tmp_path, "P2 P4 P6 P6 P8")) == "row 4: 6 cpd, staircase expects 8"


def test_a_workbook_is_refused_whatever_it_is_called(tmp_path):
    for name in ("trial_events.xlsx", "trial_events.xls", "trial_events.csv"):
        (tmp_path / name).write_bytes(b"PK\x03\x04 not really a workbook")
        assert va_table.read_trials(tmp_path / name) == (None, "Excel workbook: need the CSV")


def test_bytes_that_are_no_text_and_a_file_that_cannot_be_opened(tmp_path):
    (tmp_path / "trial_events.csv").write_bytes(b"\xff\x00\x81\xfe\xff" * 9)
    assert va_table.read_trials(tmp_path / "trial_events.csv") == (None, "not a trial_events file")
    (tmp_path / "folder.csv").mkdir()
    assert va_table.read_trials(tmp_path / "folder.csv") == (None, "the file could not be opened")
    assert va_table.read_trials(tmp_path / "gone" / "trial_events.csv") == (None, "no trial_events.csv in the folder")


def test_a_vf_file_is_not_a_va_test(tmp_path):
    rows = [r[:2] + ["VF"] + r[3:9] for r in table("P2 P4")[1:]]
    path = write_table(tmp_path / "trial_events.csv", [COLUMNS_10[:9]] + rows)
    assert va_table.read_trials(path) == (None, va_table.NOT_VA)
    write_table(path, [COLUMNS_10] + rows + table("P2 P4 P6")[3:])              # one VA trial among them
    assert va_table.read_trials(path) == (None, "row 1: unreadable side")


def test_an_accuracy_test_file_is_not_a_va_test(tmp_path):
    """The rows ntuh/sol/accuracy_test.py writes: trial_type acc_target, no cpd."""
    rows = [[str(i), "", f"p{i}", "1.5", "2.5", result, "960", "540", "Sol", "acc_target"]
            for i, result in enumerate(("REC", "DISCARDED", "REC"), start=1)]
    path = write_table(tmp_path / "loose.csv", [COLUMNS_10] + rows)
    assert va_table.read_trials(path) == (None, va_table.NOT_VA)
    write_table(path, table("P2 P4") + [["3"] + rows[2][1:]])
    trials, problem = va_table.read_trials(path)
    assert trials is None and problem.startswith("row 3: unreadable")


def test_same_trials():
    trials = trials_of(EXAMPLE)
    assert va_table.same_trials(trials, [(round(cpd, 2), passed, kind) for cpd, passed, kind in trials])
    assert not va_table.same_trials(trials, trials[:-1])
    assert not va_table.same_trials(trials, trials[:-1] + [(2.0, True, "normal")])
    assert not va_table.same_trials(trials, trials[:-1] + [(4.0, False, "normal")])


# ---------- the facts beside the trials ----------
def quality(path, value):
    (path.parent / "sol_quality_metrics.json").write_text(
        json.dumps({"trial_validity": {"sol_combined": {"validity_pct": value, "samples": 100}}}), encoding="utf-8")


def test_judged_by_and_the_share_of_valid_gaze(tmp_path):
    path = session(tmp_path)
    assert va_table.facts(path) == {"judged_by": "Sol", "sol_valid_pct": ""}
    quality(path, 87.2649)
    assert va_table.facts(path) == {"judged_by": "Sol", "sol_valid_pct": "87.3"}
    session(tmp_path, source="Webcam")
    assert va_table.facts(path) == {"judged_by": "Webcam", "sol_valid_pct": ""}     # says nothing about this test
    rows = table(EXAMPLE)
    rows[1][8] = "Webcam"
    assert va_table.facts(write_table(path, rows))["judged_by"] == "mixed"
    for source in ("Sol", "Webcam"):                            # a cell without a judge: nobody knows
        for unknown in ("", "Testname"):
            rows = table(EXAMPLE, source)
            rows[2][8] = unknown
            assert va_table.facts(write_table(path, rows))["judged_by"] == ""
    assert va_table.facts(write_table(path, [r[:8] for r in table(EXAMPLE)]))["judged_by"] == ""
    assert va_table.facts(session(tmp_path, source="Testname"))["judged_by"] == ""  # never free text


@pytest.mark.parametrize("text", [
    "", "{", "[]", "null", '{"trial_validity": null}', '{"trial_validity": {}}', '{"trial_validity": {"sol_combined": 5}}',
    '{"trial_validity": {"sol_combined": {"validity_pct": null}}}',
    '{"trial_validity": {"sol_combined": {"validity_pct": "Testname"}}}',
    '{"trial_validity": {"sol_combined": {"validity_pct": NaN}}}',
    '{"trial_validity": {"sol_combined": {"validity_pct": true}}}',
    '{"trial_validity": {"sol_combined": {"validity_pct": -0.1}}}',
    '{"trial_validity": {"sol_combined": {"validity_pct": 100.1}}}'])
def test_a_bad_quality_file_leaves_the_cell_empty(tmp_path, text):
    path = session(tmp_path)
    (path.parent / "sol_quality_metrics.json").write_text(text, encoding="utf-8")
    assert va_table.facts(path) == {"judged_by": "Sol", "sol_valid_pct": ""}


def test_0_and_100_percent_are_shares(tmp_path):
    for value, text in ((0, "0.0"), (100, "100.0"), (100.0, "100.0")):
        quality(session(tmp_path), value)
        assert va_table.facts(tmp_path / FOLDER / "trial_events.csv")["sol_valid_pct"] == text


def test_only_trial_events_csv_itself_owns_the_files_beside_it(tmp_path):
    """A loose file shares its folder with other tests: what lies beside it can be theirs."""
    loose = write_table(tmp_path / "trial_events (1).csv", table(EXAMPLE))
    quality(loose, 50.0)
    assert va_table.facts(loose) == {"judged_by": "Sol", "sol_valid_pct": ""}
    assert va_table.beside(loose, "sol_quality_metrics.json") == {}


def test_the_start_times_of_a_file(tmp_path):
    assert va_table.start_times(session(tmp_path, "P2 P4 F6")) == {1: START, 2: START + 10, 3: START + 20}
    assert va_table.clock(START) == {"test_date": "2026-11-18", "test_time": "10:03:05"}
    assert va_table.clock(None) == {}
    for start in ("1.8E+09", "1790000000", ""):                 # rounded by Excel: not a time any more
        path = write_table(tmp_path / "x.csv", _with(1, "start_timestamp", start))
        times = va_table.start_times(path)
        assert times[1] is None and None not in [times[n] for n in times if n != 1]


# ---------- writing ----------
def test_the_file_opens_in_excel_and_no_cell_is_a_formula(tmp_path):
    path = tmp_path / "out.csv"
    va_table.write_csv(path, [{"a": "=1+1", "b": "-2"}, {"a": "@x", "b": "", "c": "2P, 4P"}], ("a", "b", "c"))
    assert path.read_bytes() == b"\xef\xbb\xbfa,b,c\r\n'=1+1,'-2,\r\n'@x,,\"2P, 4P\"\r\n"
    va_table.write_csv(path, [row_of(EXAMPLE)])
    assert path.read_bytes()[3:].isascii()
    with open(path, newline="", encoding="utf-8-sig") as f:
        assert list(csv.DictReader(f)) == [row_of(EXAMPLE)]


def test_the_version_that_scored_is_in_the_row():
    result = va_scoring.build_result(trials_of(EXAMPLE), app_version=get_version("VA_center_opt"))
    assert va_table.row(result, va_table.identity(FOLDER), "test")["scored_by_version"] == get_version("VA_center_opt")


# ---------- the row the app writes ----------
SECOND = "VA_s01_c3_sess2_20261118_101500"


def app_session(root, name=FOLDER, text=EXAMPLE, scored=None, user_name="s01_c3", rows=True, result=True):
    """A session folder as the VA test leaves it just before record(). `scored` is what the app
    scored from, when that is not what trial_events.csv holds."""
    folder = root / "VA_output" / name
    bundle = sb.start(folder, "va", user_name=user_name)
    if rows:
        write_table(folder / "trial_events.csv", table(text))
    if result:
        trials = trials_of(text if scored is None else scored)
        bundle.write_json(va_scoring.RESULT_FILE,
                          va_scoring.build_result(trials, app_version=get_version("VA_center_opt")))
    return bundle


def read_table(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def ids(root):
    return [r["session_id"] for r in read_table(root / "VA_output" / va_table.TABLE_FILE)]


def events(bundle):
    with open(bundle.folder / sb.EVENTS_FILE, newline="", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r["event"] == "va_table_not_updated"]


@pytest.mark.parametrize("kwargs, status, check", [
    ({}, "floor", "ok"),
    ({"text": "P2 P4 F6"}, "stopped_early", "ok"),
    ({"text": ""}, "stopped_early", "ok"),                              # Q before the first trial
    ({"scored": EXAMPLE + " F2"}, "not_scored", va_table.SAVED_DIFFERS),    # a trial that crashed
    ({"result": False}, "floor", "ok"),                                  # va_result.json was not written
    ({"rows": False}, "not_scored", va_table.NO_FILE),
    ({"user_name": "s02_c3"}, "not_scored", va_table.NAMES_DIFFER),
    ({"name": "VA_Testname_sess1_20261118_100305", "user_name": "Testname"}, "floor", "ok"),
], ids=["floor", "stopped", "no_trial", "crashed_trial", "no_json", "no_trials_file", "names_differ", "not_a_code"])
def test_the_app_row_is_the_tool_row_of_the_same_session(bundle_app, kwargs, status, check):
    bundle = app_session(bundle_app, **kwargs)
    quality(bundle.folder / "trial_events.csv", 91.04)
    assert va_table.record(bundle) is None
    row, = read_table(bundle.folder / va_table.ROW_FILE)
    assert (row["status"], row["check"], row["source"]) == (status, check, "test")
    by_tool = tool.read_test(bundle.folder / "trial_events.csv", 1).row
    assert {**row, "source": ""} == {**by_tool, "source": ""}
    assert read_table(bundle_app / "VA_output" / va_table.TABLE_FILE) == [row]
    assert "Testname" not in (bundle.folder / va_table.ROW_FILE).read_text(encoding="utf-8-sig")
    assert not events(bundle)


def test_the_row_has_the_running_version(bundle_app):
    bundle = app_session(bundle_app)
    va_table.record(bundle)
    assert read_table(bundle.folder / va_table.ROW_FILE)[0]["scored_by_version"] == get_version("VA_center_opt")


def test_the_batch_tool_does_not_take_the_app_tables_for_trial_files(bundle_app):
    va_table.record(app_session(bundle_app))
    files, _ = tool.find_files([bundle_app / "VA_output"])
    assert [p.name for p in files] == ["trial_events.csv"]


def test_practice_mode_writes_nothing(bundle_app):
    assert va_table.record(sb.NULL) is None
    assert not list(bundle_app.rglob("va_result*"))


def test_the_table_gets_each_session_once(bundle_app):
    root = bundle_app / "VA_output"
    va_table.record(app_session(bundle_app))
    first = (root / va_table.TABLE_FILE).read_bytes()
    assert first.startswith(codecs.BOM_UTF8 + ",".join(va_table.COLUMNS).encode() + b"\r\n")
    assert va_table.update_table(root) is None
    assert (root / va_table.TABLE_FILE).read_bytes() == first
    va_table.record(app_session(bundle_app, SECOND))
    assert (root / va_table.TABLE_FILE).read_bytes().startswith(first)
    assert ids(bundle_app) == [FOLDER, SECOND]
    shutil.copytree(root / FOLDER, root / (FOLDER + " - copy"))       # copied by hand
    assert va_table.update_table(root) is None
    assert ids(bundle_app) == [FOLDER, SECOND]


def test_an_old_session_is_not_read_again(bundle_app, monkeypatch):
    root = bundle_app / "VA_output"
    bundle = app_session(bundle_app)
    va_table.record(bundle)
    bundle.finish()
    (root / FOLDER).rename(root / ("(012)" + FOLDER))       # the hospital's number makes no other test
    va_table.record(app_session(bundle_app, "VA_Testname_sess1_20261118_110000", user_name="Testname"))
    read, real = [], va_table._saved_row
    monkeypatch.setattr(va_table, "_saved_row", lambda path: read.append(path.parent.name) or real(path))
    before = (root / va_table.TABLE_FILE).read_bytes()
    assert va_table.update_table(root) is None
    assert va_table.record(app_session(bundle_app, SECOND)) is None
    assert read == [] and (root / va_table.TABLE_FILE).read_bytes().startswith(before)
    assert ids(bundle_app) == [FOLDER, "VA_[not-a-code]_sess1_20261118_110000", SECOND]


def test_a_row_that_does_not_belong_to_its_folder_never_gets_in(bundle_app, capsys):
    root = bundle_app / "VA_output"
    va_table.record(app_session(bundle_app))
    good = (root / FOLDER / va_table.ROW_FILE).read_text(encoding="utf-8-sig")
    (root / va_table.TABLE_FILE).unlink()
    for name, text in (("VA_s01_c3_sess4_20261118_120000", good),                       # copied from another test
                       ("VA_s01_c3_sess5_20261118_120000", good.replace(FOLDER, "Testname")),
                       ("VA_s01_c3_sess6_20261118_120000",
                        good.replace(FOLDER, "VA_s01_c3_sess6_20261118_120000").replace(",s01,", ",Testname,")),
                       ("Testname", good)):                                              # not a test's folder
        (root / name).mkdir()
        (root / name / va_table.ROW_FILE).write_text(text, encoding="utf-8-sig", newline="")
    capsys.readouterr()
    assert va_table.record(app_session(bundle_app, SECOND)) is None
    assert ids(bundle_app) == [FOLDER, SECOND]
    assert "Testname" not in (root / va_table.TABLE_FILE).read_text(encoding="utf-8-sig")
    assert capsys.readouterr().out.count("[VA table] skipped") == 4


def test_the_console_never_shows_the_name_of_another_folder(bundle_app, monkeypatch, capsys):
    """These lines go into the console.log of the test that just ended."""
    root = bundle_app / "VA_output"
    for name in ("Testname", "VA_Testname_sess4_20261118_120000", "VA_s02_sess1_20261118_120000"):
        (root / name / va_table.ROW_FILE).mkdir(parents=True)            # opening it fails, with its path in the error
    (root / "Testname 2").mkdir()
    (root / "Testname 2" / va_table.ROW_FILE).write_bytes(b"cut")
    assert va_table.record(app_session(bundle_app)) is None
    out = capsys.readouterr().out
    assert "Testname" not in out and out.count("[VA table] skipped") == 4
    assert out.count("skipped a folder without a VA test name") == 2
    assert "VA_[not-a-code]_sess4_20261118_120000" in out and "VA_s02_sess1_20261118_120000" in out

    def full(file, mode="r", *args, **kwargs):
        if "a" in mode:
            raise OSError(28, "No space left on device", str(root / "Testname"))
        return open(file, mode, *args, **kwargs)
    monkeypatch.setattr(va_table, "open", full, raising=False)
    bundle = app_session(bundle_app, SECOND)
    assert va_table.record(bundle) == va_table.TABLE_NOT_UPDATED
    out = capsys.readouterr().out + events(bundle)[0]["detail_json"]
    assert out.count("No space left on device") == 2 and "Testname" not in out


def test_the_id_in_the_table_is_that_of_the_folder(bundle_app):
    """Not the text of the file, which a person can have changed."""
    root, name = bundle_app / "VA_output", "VA_Testname_sess1_20261118_100305"
    bundle = app_session(bundle_app, name, user_name="Testname")
    va_table.record(bundle)
    path = bundle.folder / va_table.ROW_FILE
    path.write_bytes(path.read_bytes().replace(b"[not-a-code]", b"Testname"))
    (root / va_table.TABLE_FILE).unlink()
    assert va_table.update_table(root) is None
    assert ids(bundle_app) == ["VA_[not-a-code]_sess1_20261118_100305"]


def test_the_code_of_the_session_record_belongs_to_the_folder(bundle_app, monkeypatch):
    """A User Name that is no code, with the code from the start screen; the table was open."""
    name = "VA_Testname_sess1_20261118_100305"
    bundle = sb.start(bundle_app / "VA_output" / name, "va", user_name="Testname", identity={"subject_code": "s01"})
    write_table(bundle.folder / "trial_events.csv", table(EXAMPLE))
    with monkeypatch.context() as m:
        locked(m)
        assert va_table.record(bundle) == va_table.TABLE_OPEN
    assert va_table.update_table(bundle_app / "VA_output") is None
    row, = read_table(bundle_app / "VA_output" / va_table.TABLE_FILE)
    assert (row["participant_code"], row["session_id"]) == ("s01", "VA_[not-a-code]_sess1_20261118_100305")


def test_two_tests_under_names_that_are_not_codes_are_both_kept(bundle_app):
    for name, user in (("VA_Testname_sess1_20261118_100305", "Testname"),
                       ("VA_Othername_sess1_20261118_101500", "Othername")):
        va_table.record(app_session(bundle_app, name, user_name=user))
    assert va_table.update_table(bundle_app / "VA_output") is None
    assert ids(bundle_app) == ["VA_[not-a-code]_sess1_20261118_100305", "VA_[not-a-code]_sess1_20261118_101500"]


def locked(monkeypatch):
    """Appending to the table fails, as it does while Excel has it open."""
    def no_append(file, mode="r", *args, **kwargs):
        if str(file).endswith(va_table.TABLE_FILE) and "a" in mode:
            raise PermissionError(13, "Permission denied")
        return open(file, mode, *args, **kwargs)
    monkeypatch.setattr(va_table, "open", no_append, raising=False)


def test_a_table_open_in_excel_gets_the_row_at_the_next_test(bundle_app, monkeypatch, capsys):
    root = bundle_app / "VA_output"
    va_table.record(app_session(bundle_app))
    before = (root / va_table.TABLE_FILE).read_bytes()
    with monkeypatch.context() as m:
        locked(m)
        bundle = app_session(bundle_app, SECOND)
        assert va_table.record(bundle) == va_table.TABLE_OPEN
        assert va_table.update_table(root) == va_table.TABLE_OPEN
    assert (root / va_table.TABLE_FILE).read_bytes() == before
    assert (bundle.folder / va_table.ROW_FILE).is_file()
    assert len(events(bundle)) == 1 and va_table.TABLE_FILE in capsys.readouterr().out
    third = "VA_s01_c3_sess3_20261118_103000"
    assert va_table.record(app_session(bundle_app, third)) is None
    assert ids(bundle_app) == [FOLDER, SECOND, third]


def test_what_a_person_added_to_the_table_stays(bundle_app):
    root = bundle_app / "VA_output"
    va_table.record(app_session(bundle_app))
    with open(root / va_table.TABLE_FILE, newline="", encoding="utf-8-sig") as f:
        header, row = list(csv.reader(f))
    write_table(root / va_table.TABLE_FILE, [header + ["備註"], row + ["右眼"]], "cp950")
    before = (root / va_table.TABLE_FILE).read_bytes().rstrip(b"\r\n")
    (root / va_table.TABLE_FILE).write_bytes(before)                # no final line break
    assert va_table.record(app_session(bundle_app, SECOND)) is None
    after = (root / va_table.TABLE_FILE).read_bytes()
    assert after.startswith(before + b"\r\n")
    rows = list(csv.DictReader(after.decode("cp950").splitlines()))
    assert [r["session_id"] for r in rows] == [FOLDER, SECOND]
    assert rows[0]["備註"] == "右眼" and rows[1]["status"] == "floor" and rows[1]["備註"] is None


@pytest.mark.parametrize("content", [
    ",".join(va_table.COLUMNS[::-1]) + "\r\n",
    ",".join(va_table.COLUMNS[:-1]) + "\r\n",
    ",".join(("note",) + va_table.COLUMNS) + "\r\n",
    ";".join(va_table.COLUMNS) + "\r\n",
    ",".join(va_table.COLUMNS),                                  # replaced below by UTF-16
], ids=["reordered", "older", "column_on_the_left", "semicolon", "utf16"])
def test_a_table_with_other_columns_is_left_alone(bundle_app, capsys, content):
    bundle = app_session(bundle_app)
    path = bundle_app / "VA_output" / va_table.TABLE_FILE
    path.write_bytes(content.encode("utf-8" if content.endswith("\n") else "utf-16"))
    before = path.read_bytes()
    assert va_table.record(bundle) == va_table.TABLE_NOT_UPDATED
    assert path.read_bytes() == before
    assert "columns" in capsys.readouterr().out and "columns" in events(bundle)[0]["detail_json"]


def test_a_damaged_table_is_left_alone(bundle_app, capsys):
    """An unfinished quoted cell takes everything after it: a row added there could not be read."""
    root = bundle_app / "VA_output"
    va_table.record(app_session(bundle_app))
    header, row = (root / va_table.TABLE_FILE).read_bytes().splitlines()
    for damaged in (header + b",note\r\n" + row + b',"unfinished\r\n',
                    header + b",note\r\n" + row + b',"unfinished\r\n' + row + b',"a note"\r\n'):
        (root / va_table.TABLE_FILE).write_bytes(damaged)
        bundle = app_session(bundle_app, SECOND)
        assert va_table.record(bundle) == va_table.TABLE_NOT_UPDATED
        assert (root / va_table.TABLE_FILE).read_bytes() == damaged
        assert "damaged" in capsys.readouterr().out and "damaged" in events(bundle)[0]["detail_json"]
    (root / va_table.TABLE_FILE).rename(root / "old.csv")
    assert va_table.record(app_session(bundle_app, SECOND)) is None
    assert ids(bundle_app) == [FOLDER, SECOND]


def test_a_half_written_last_row_is_a_damaged_table(bundle_app, capsys):
    """The power went off while the row was written. A short row of a person is a note, and fine."""
    root = bundle_app / "VA_output"
    va_table.record(app_session(bundle_app))
    whole = (root / va_table.TABLE_FILE).read_bytes()
    half = whole + b"2026-11-18,10:15:00,s01,C3,2,Sol,,floor"
    (root / va_table.TABLE_FILE).write_bytes(half)
    bundle = app_session(bundle_app, SECOND)
    assert va_table.record(bundle) == va_table.TABLE_NOT_UPDATED
    assert (root / va_table.TABLE_FILE).read_bytes() == half
    assert "damaged" in capsys.readouterr().out and "damaged" in events(bundle)[0]["detail_json"]
    header, row = whole.splitlines(keepends=True)
    for fine in (whole + b"a note,of mine\r\n", header + b"a note\r\n" + row.rstrip(b"\r\n"), header.rstrip(b"\r\n")):
        (root / va_table.TABLE_FILE).write_bytes(fine)
        assert va_table.update_table(root) is None
        assert (root / va_table.TABLE_FILE).read_bytes().startswith(fine)
        assert [i for i in ids(bundle_app) if i] == [FOLDER, SECOND]


def test_a_trial_file_that_cannot_be_opened_gives_no_row(bundle_app, capsys):
    """Something holds it at the end of the test. The batch tool can still score it later."""
    root = bundle_app / "VA_output"
    bundle = app_session(bundle_app, rows=False)
    (bundle.folder / "trial_events.csv").mkdir()
    assert va_table.record(bundle) == va_table.TABLE_NOT_UPDATED
    assert not (bundle.folder / va_table.ROW_FILE).exists() and not (root / va_table.TABLE_FILE).exists()
    assert "trial_events.csv" in capsys.readouterr().out
    assert ["trial_events.csv" in e["detail_json"] for e in events(bundle)] == [True]
    (bundle.folder / "trial_events.csv").rmdir()
    path = write_table(bundle.folder / "trial_events.csv", table(EXAMPLE))
    assert tool.read_test(path, 1).row["status"] == "floor"


def test_a_damaged_row_file_does_not_block_the_others(bundle_app, capsys):
    root = bundle_app / "VA_output"
    va_table.record(app_session(bundle_app))
    good = (root / FOLDER / va_table.ROW_FILE).read_bytes()
    (root / va_table.TABLE_FILE).unlink()
    names = [f"VA_s01_c3_sess{n}_20261118_12000{n}" for n in range(3, 9)]
    for name, data in zip(names, (b"", good[:-5], b"\xff\x00\x81" * 9, b"x,y\r\n1,2\r\n",
                                  good + good.split(b"\r\n")[1] + b"\r\n")):
        (root / name).mkdir()
        (root / name / va_table.ROW_FILE).write_bytes(data)
    (root / names[-1] / va_table.ROW_FILE).mkdir(parents=True)
    assert va_table.record(app_session(bundle_app, SECOND)) is None
    assert ids(bundle_app) == [FOLDER, SECOND]
    out = capsys.readouterr().out
    assert all(name in out for name in names)


def test_record_never_raises(bundle_app, monkeypatch, capsys):
    bundle = app_session(bundle_app)

    def broken(*args, **kwargs):
        raise RuntimeError("broken")
    monkeypatch.setattr(va_table, "score", broken)
    assert va_table.record(bundle) == va_table.TABLE_NOT_UPDATED
    assert "broken" in capsys.readouterr().out and "broken" in events(bundle)[0]["detail_json"]


def test_a_row_that_cannot_be_saved_in_its_folder_still_reaches_the_table(bundle_app, capsys, monkeypatch):
    bundle = app_session(bundle_app)
    (bundle.folder / va_table.ROW_FILE).mkdir()
    assert va_table.record(bundle) is None                      # the numbers are in the table: no line
    assert ids(bundle_app) == [FOLDER]
    assert va_table.ROW_FILE in capsys.readouterr().out and len(events(bundle)) == 1
    bundle = app_session(bundle_app, SECOND)
    (bundle.folder / va_table.ROW_FILE).mkdir()
    locked(monkeypatch)                                         # neither: closing Excel would not bring it back
    assert va_table.record(bundle) == va_table.TABLE_NOT_UPDATED
    assert ids(bundle_app) == [FOLDER] and len(events(bundle)) == 2


# ---------- the end of a test: the flow, the real recorder and the real session bundle ----------
@pytest.fixture
def flow(load_functions):
    """(close_recording, result_screen_lines) of ntuh/flows/va_test.py, which itself needs pygame."""
    return load_functions("ntuh/flows/va_test.py", ["close_recording", "result_screen_lines"],
                          {"va_table": va_table, "va_scoring": va_scoring})


def end_of_test(app_dir, close_recording, text, event=None, status="aborted"):
    """What run_test() does from the first trial on, without its window and its gaze."""
    recorder = rec_mod.Recorder(output_dir=str(app_dir / "VA_output"), subject_id="s01_c3")
    bundle = sb.start(recorder.session_dir, "va", cfg={"user_name": "s01_c3", "subject_code": "s01",
                                                       "condition_code": "C3", "va_threshold_rule": "highest_passed"})
    trials = trials_of(text)
    for i, (cpd, passed, kind) in enumerate(trials, start=1):
        recorder.log_trial_event(i, cpd, "left", START + 10 * i, START + 10 * i + 5, "PASS" if passed else "FAIL",
                                 960, 540, "Sol", kind)
    quality(bundle.folder / "trial_events.csv", 91.04)
    result = va_scoring.build_result(trials, "highest_passed", None, get_version("VA_center_opt"))
    bundle.write_json(va_scoring.RESULT_FILE, result)
    line = close_recording(recorder, bundle, None)
    if event:
        bundle.event("abort", key="q", **event)
    bundle.finish(status, "operator_q" if event else None)
    return bundle, result, line


@pytest.mark.parametrize("text, event, status, n_trials, screen", [
    ("", {"where": "quality_gate", "trial": 1}, "stopped_early", "0", ""),
    ("", {"where": "trial", "trial": 1}, "stopped_early", "0", ""),
    ("P2 P4 cF F6", {"where": "trial", "trial": 5}, "stopped_early", "3", ""),
    ("P2 P4 cF P6 F8 F6 P4 P6 P8 F10 P8", None, "measured", "10", "Threshold: 8.00 cpd"),
], ids=["q_at_the_gate", "q_in_the_first_trial", "q_after_trials", "finished"])
def test_every_end_of_a_test_gives_its_row(bundle_app, flow, text, event, status, n_trials, screen):
    bundle, result, line = end_of_test(bundle_app, flow[0], text, event, "aborted" if event else "completed")
    row, = read_table(bundle.folder / va_table.ROW_FILE)
    assert (line, row["status"], row["check"], row["n_trials"], row["source"]) == (None, status, "ok", n_trials, "test")
    assert row["result_screen"] == screen and (event or flow[1](result, line)[0] == screen)
    assert read_table(bundle_app / "VA_output" / va_table.TABLE_FILE) == [row]
    assert {**tool.read_test(bundle.folder / "trial_events.csv", 1).row, "source": "test"} == row
    assert chk.check_session(bundle.folder)["verdict"] == "PASS"


def test_a_row_saved_again_by_excel_does_not_fail_the_session(bundle_app, flow):
    bundle, _, _ = end_of_test(bundle_app, flow[0], EXAMPLE, status="completed")
    path = bundle.folder / va_table.ROW_FILE
    path.write_bytes(path.read_bytes().replace(b"2026-", b"2026/"))
    checked = chk.check_session(bundle.folder)
    assert (checked["verdict"], checked["reasons"]) == ("PASS", [])
    assert va_table.ROW_FILE not in bundle.meta["bundle"]["files"]
    assert {"trial_events.csv", "va_result.json"} <= set(bundle.meta["bundle"]["files"])


def test_the_table_line_is_on_the_result_screen(flow):
    result = va_scoring.build_result(trials_of(EXAMPLE))
    lines = va_scoring.result_lines(result)
    assert flow[1](result, None) == lines + ["Press Q to Exit"]
    for line in (va_table.TABLE_OPEN, va_table.TABLE_NOT_UPDATED):
        assert flow[1](result, line) == lines + [line, "Press Q to Exit"]


def test_the_recording_is_closed_before_the_table_and_the_bundle_after_it(flow, monkeypatch):
    order = []

    class Fake:
        def close(self, on_wait=None): order.append(("close", on_wait))
    monkeypatch.setattr(va_table, "record", lambda bundle: order.append(("record", bundle)) or "line")
    assert flow[0](Fake(), "bundle", "on_wait") == "line"
    assert order == [("close", "on_wait"), ("record", "bundle")]

    # ... and all three ends of run_test() go through it.
    source = (va_table.Path(__file__).resolve().parents[1] / "ntuh" / "flows" / "va_test.py").read_text(encoding="utf-8")
    run_test = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "run_test")
    calls = sorted((n.lineno, ast.unparse(n.func)) for n in ast.walk(run_test) if isinstance(n, ast.Call))
    steps = [name for _, name in calls if name in ("save_va_result", "close_recording", "result_screen_lines",
                                                   "recorder.close", "bundle.finish", "va_table.record")]
    stopped = ["save_va_result", "close_recording", "bundle.finish"]
    finished = ["save_va_result", "close_recording", "result_screen_lines",
                "recorder.close", "bundle.finish"]          # this last close() finds it closed already
    assert steps == stopped * 2 + finished
