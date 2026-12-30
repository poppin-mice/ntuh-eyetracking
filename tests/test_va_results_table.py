# -*- coding: utf-8 -*-
"""tools/va_results_table.py: one table from session folders and loose files. It never guesses,
never counts a test twice, never touches its input and never lets a typed name out.
Synthetic runs, names and participant codes only.
"""
import builtins
import csv
import io
import json
import shutil

import pytest
from test_va_table import COLUMNS_10, EXAMPLE, FOLDER, START, quality, session, table, trials_of, write_table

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


def excel_copy(path, rows, encoding="cp950", start=None):
    """The same trials saved again by Excel: whole seconds, or the start times given as `start`."""
    rows = [rows[0]] + [r[:3] + [start or str(round(float(r[3]))), start or str(round(float(r[4])))] + r[5:]
                        for r in rows[1:]]
    return write_table(path, rows, encoding)


@pytest.fixture
def opened(monkeypatch):
    """The names of all files opened from here on."""
    names, real = [], io.open

    def spy(file, *args, **kwargs):
        names.append(str(file))
        return real(file, *args, **kwargs)
    monkeypatch.setattr(builtins, "open", spy)
    monkeypatch.setattr(io, "open", spy)
    return names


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


def test_the_output_never_goes_beside_a_named_file(tmp_path, capsys):
    loose = write_table(tmp_path / "downloads" / "trial_events (1).csv", table(EXAMPLE))
    before = snapshot(tmp_path)
    assert tool.main([str(loose), "--out", str(loose.parent)]) == 2
    assert "outside" in capsys.readouterr().err and snapshot(tmp_path) == before
    assert tool.main([str(loose), "--out", str(loose.parent / "out")]) == 0


# ---------- which files ----------
def test_a_session_folder_gives_one_row(tmp_path):
    path = session(tmp_path / "data")
    save_meta(path, session_id=FOLDER)
    save_result(path)
    write_table(path.parent / "trial_events_old.csv", table(MEASURED))
    write_table(path.parent / "calib_profiles" / "webcam__points.csv", [["x", "y"], ["1", "2"]])
    _, rows, local, _ = run(tmp_path, tmp_path / "data")
    assert len(rows) == len(local) == 1


@pytest.mark.parametrize("name", ["trial_events.csv", "trial_events (1).csv"])
def test_the_files_of_one_session_do_not_hide_the_sessions_beside_them(tmp_path, name):
    """They were downloaded into the folder that holds the other sessions."""
    data = tmp_path / "data"
    save_meta(write_table(data / name, table(MEASURED, start=1795010000.5)), session_id="VA_s03_sess1_20261118_123000")
    session(data)
    session(data / "012", name="VA_s02_sess1_20261119_090000", text=MEASURED, start=1795050000.5)
    code, rows, local, _ = run(tmp_path, data)
    assert (code, len(rows), len(local)) == (0, 3, 3)
    assert {FOLDER, "VA_s02_sess1_20261119_090000"} < {r["session_id"] for r in rows}


def test_a_session_inside_another_session_is_found(tmp_path):
    outer = session(tmp_path / "data").parent
    session(outer, name="VA_s02_sess1_20261119_090000", text=MEASURED, start=1795050000.5)
    session(outer)                                                               # unpacked into itself
    code, rows, local, _ = run(tmp_path, tmp_path / "data")
    assert (code, [r["participant_code"] for r in rows]) == (0, ["s01", "s02"])
    assert sorted(r["note"] for r in local) == ["copy of row 2", "floor", "measured"]


def test_loose_files_are_found_by_name_or_by_columns(tmp_path, capsys):
    data = tmp_path / "data"
    write_table(data / "scores.csv", table(EXAMPLE))                             # has the three columns
    write_table(data / "sol_gaze_data.csv", [["pc_timestamp_ms", "is_valid"], ["1", "1"]])
    (data / "trial_events (2).xlsx").write_bytes(b"PK\x03\x04")
    (data / "VA_s02_sess1_20261119_090000.xlsx").write_bytes(b"PK\x03\x04 s02")
    (data / "Testname list.xlsx").write_bytes(b"PK\x03\x04")                     # somebody's other workbook
    (data / "~$trial_events (2).xlsx").write_bytes(b"lock")
    (data / "trial_events.mp4").write_bytes(b"video")
    code, rows, local, _ = run(tmp_path, data)
    assert code == 1
    assert [(r["participant_code"], r["check"]) for r in rows] == [
        ("", "ok"), ("s02", "Excel workbook: need the CSV"), ("", "Excel workbook: need the CSV")]
    assert rows[0]["session_id"].startswith("file_") and rows[0]["test_time"] == "10:03:05"
    assert [r["note"] for r in local if not r["file"]] == ["other Excel workbook, not read"]
    assert "1 other Excel workbook, not read" in capsys.readouterr().out


def test_a_loose_file_does_not_hide_the_sessions_around_it(tmp_path):
    data = tmp_path / "data"
    write_table(data / "trial_events.csv", table("P2 P4 F6", start=1795000000.5))
    write_table(data / "trial_events (1).csv", table(MEASURED, start=1795010000.5))
    session(data)
    session(data / "012", name="trial data", text="F2 F2 F2 F2", start=1795020000.5)      # no session folder either
    session(data / "012" / "trial data", name="VA_s02_sess1_20261119_090000", text=MEASURED, start=1795050000.5)
    code, rows, local, _ = run(tmp_path, data)
    assert (code, len(rows), len(local)) == (0, 5, 5)
    assert [r["status"] for r in rows if r["session_id"] == FOLDER] == ["floor"]
    assert [r["participant_code"] for r in rows].count("s02") == 1


def test_a_folder_with_a_session_record_is_a_session_whatever_its_name(tmp_path):
    path = session(tmp_path / "data", name="012")
    save_meta(path, session_id=FOLDER)
    write_table(path.parent / "trial_events_old.csv", table(MEASURED))
    assert [r["session_id"] for r in run(tmp_path, tmp_path / "data")[1]] == [FOLDER]


def test_a_video_is_never_opened(tmp_path, capsys, opened):
    data = tmp_path / "data"
    write_table(data / "trial_events.csv", table(EXAMPLE))
    for name in ("trial_events.mp4", "screen_record.mp4", "012/sol_video.mp4", f"{FOLDER}/webcam_video.mp4"):
        (data / name).parent.mkdir(exist_ok=True)
        (data / name).write_bytes(b"video")
    del opened[:]
    assert run(tmp_path, data)[0] == 1
    out = tmp_path / "out2"
    for name in ("screen_record.mp4", "trial_events.mp4"):                       # named directly: a usage error
        assert tool.main([str(data / "trial_events.csv"), str(data / name), "--out", str(out)]) == 2
        assert "video" in capsys.readouterr().err
    assert opened and not [name for name in opened if name.endswith(".mp4")] and not out.exists()


# ---------- tests without their trial file ----------
def test_a_va_folder_without_its_trial_file_is_a_row(tmp_path, capsys):
    """Tests of January 2026, before trial_events.csv existed. Also when there is nothing else."""
    data = tmp_path / "data"
    for name in ("VA_s03_sess1_20260119_100000", "(012)VA_Testname_sess1_20260120_100000"):
        (data / name).mkdir(parents=True)
        (data / name / "screen_record.mp4").write_bytes(b"video")
    code, rows, local, _ = run(tmp_path, data)
    assert code == 1
    assert [(r["test_date"], r["participant_code"], r["status"], r["check"]) for r in rows] == [
        ("2026-01-19", "s03", "not_scored", "no trial_events.csv in the folder"),
        ("2026-01-20", "", "not_scored", "no trial_events.csv in the folder")]
    assert [r["note"] for r in local] == ["not_scored: no trial_events.csv in the folder"] * 2
    out = capsys.readouterr().out
    assert "0 trial files and 2 session folders without one: 2 rows" in out and "trial_events.csv:" not in out
    assert {r["path"] for r in local} == {str(p) for p in data.iterdir()}         # the folder: there is no file


def test_only_va_tests_count_as_folders_without_a_trial_file(tmp_path, capsys):
    data = tmp_path / "data"
    for name, kind in (("t01_9pt_20261118_090000", "webcam_calibration"), ("s01_c3_20261118_120000", "accuracy_test"),
                       ("VF_s01_sess1_20261118_110000", "vf"), ("VA_s03_sess1_20261119_100000", "va")):
        (data / name).mkdir(parents=True)
        (data / name / "session_meta.json").write_text(json.dumps({"session_kind": kind}), encoding="utf-8")
    code, rows, local, _ = run(tmp_path, data)
    assert (code, [r["participant_code"] for r in rows]) == (1, ["s03"])
    assert "0 trial files and 1 session folders without one: 1 rows, 0 copies, 3 not a VA test" in capsys.readouterr().out
    assert {r["path"] for r in local} == {str(p) for p in data.iterdir()}


def test_another_copy_has_the_trial_file(tmp_path):
    name = "VA_s03_sess1_20261119_100000"
    (tmp_path / "a" / name).mkdir(parents=True)
    session(tmp_path / "b", name="(012)" + name)
    (tmp_path / "c" / name).mkdir(parents=True)
    session(tmp_path / "c" / name)                          # the folder was unpacked into another one
    (tmp_path / "c" / name / FOLDER).rename(tmp_path / "c" / name / name)
    code, rows, local, _ = run(tmp_path, *(tmp_path / d for d in "abc"))
    assert (code, [(r["session_id"], r["status"]) for r in rows]) == (0, [("(012)" + name, "floor")])
    assert sorted(r["note"] for r in local) == [
        "copy of row 2", "copy of row 2: no trial_events.csv in the folder",
        "copy of row 2: no trial_events.csv in the folder", "floor"]


def test_a_damaged_file_says_more_than_no_file(tmp_path):
    (tmp_path / "a" / FOLDER).mkdir(parents=True)
    write_table(tmp_path / "b" / FOLDER / "trial_events.csv", [["nothing", "useful"]])
    _, rows, _, _ = run(tmp_path, tmp_path / "a", tmp_path / "b")
    assert [r["check"] for r in rows] == ["not a trial_events file"]


# ---------- one bad file ----------
def test_one_bad_file_never_ends_the_run(tmp_path, monkeypatch, capsys):
    data = tmp_path / "data"
    session(data)
    session(data, name="VA_s02_sess1_20261119_090000")
    write_table(data / "Testname.csv", table(MEASURED))
    real = va_table.read_trials

    def broken(path):
        if "s02" in str(path) or "Testname" in str(path):
            raise RuntimeError(f"broken: {path}")
        return real(path)
    monkeypatch.setattr(va_table, "read_trials", broken)
    code, rows, local, _ = run(tmp_path, data)
    assert (code, [(r["session_id"].split("_")[0], r["participant_code"], r["check"]) for r in rows]) == (1, [
        ("VA", "s01", "ok"), ("VA", "s02", "unexpected error: RuntimeError"),
        ("file", "", "unexpected error: RuntimeError")])                          # not the name in its message
    assert len(local) == 3 and "broken" in capsys.readouterr().err


def test_a_file_name_that_is_no_text_never_ends_the_run(tmp_path):
    write_table(tmp_path / "data" / "x\udc80.csv", table(MEASURED))
    code, _, local, _ = run(tmp_path, tmp_path / "data")
    assert code == 0 and local[0]["path"].endswith("x\\udc80.csv")


def test_a_csv_that_cannot_be_read_in_the_search_is_listed(tmp_path, monkeypatch, capsys):
    data = tmp_path / "data"
    session(data)
    write_table(data / "locked.csv", table(MEASURED))
    (data / "old mac.csv").write_bytes(b"\r".join(",".join(r).encode() for r in table(MEASURED, start=1795050000.5)))
    real = va_table.has_trial_columns

    def locked(path):
        if path.name == "locked.csv":
            raise PermissionError(13, "Permission denied")
        return real(path)
    monkeypatch.setattr(va_table, "has_trial_columns", locked)
    code, rows, local, _ = run(tmp_path, data)
    assert (code, [r["status"] for r in rows]) == (0, ["floor", "measured"])
    assert [(r["note"], r["path"]) for r in local if not r["file"]] == [
        ("the file could not be opened", str(data / "locked.csv"))]
    assert "left out: 1 the file could not be opened" in capsys.readouterr().out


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


@pytest.mark.parametrize("name", ["(012)" + FOLDER, "012"])
@pytest.mark.parametrize("saved", ["va_result.json", "session_meta.json"])
def test_the_copy_that_says_how_it_was_scored_is_the_one_shown(tmp_path, saved, name):
    """The other one has only its CSV and would show the default rule, 7.50."""
    full = session(tmp_path / "a", text=MEASURED)
    if saved == "va_result.json":
        save_result(full, MEASURED, rule="highest_passed")
    else:
        save_meta(full, config={"va_threshold_rule": "highest_passed"})
    quality(session(tmp_path / "b", name=name, text=MEASURED), 91.0)             # with more filled cells
    for order in ("ab", "ba"):
        code, rows, _, _ = run(tmp_path, *(tmp_path / d for d in order))
        assert (code, [r["result_screen"] for r in rows]) == (0, ["Threshold: 8.00 cpd"])


def test_a_saved_result_says_more_than_the_settings(tmp_path):
    save_result(session(tmp_path / "a", text=MEASURED), MEASURED, rule="highest_passed")
    settings = session(tmp_path / "b", name="(012)" + FOLDER, text=MEASURED)
    save_meta(settings, config={"va_threshold_rule": "legacy_next_level"})
    assert [r["result_screen"] for r in run(tmp_path, tmp_path / "b", tmp_path / "a")[1]] == ["Threshold: 8.00 cpd"]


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


@pytest.mark.parametrize("saved_again", [False, True])
def test_the_same_trials_under_two_tests_score_neither(tmp_path, saved_again):
    """The trials of one test were copied into the folder of another one."""
    first = session(tmp_path / "data")
    second = first.parents[1] / "VA_s02_sess1_20261119_090000" / "trial_events.csv"
    excel_copy(second, table(EXAMPLE)) if saved_again else write_table(second, table(EXAMPLE))
    code, rows, _, _ = run(tmp_path, tmp_path / "data")
    assert code == 1
    assert [(r["participant_code"], r["check"]) for r in rows] == [
        (code, "another test has exactly the same trials") for code in ("s01", "s02")]


def _contradict(path, check):
    """Make the files of a session contradict each other."""
    if check == va_table.SAVED_DIFFERS:
        save_result(path, EXAMPLE + " F2")
    elif check == va_table.VALUES_DIFFER:
        save_result(path, threshold_cpd=17.5)
    else:
        save_meta(path, session_id=FOLDER.replace("s01", "s02"), subject={"subject_code": "s02"})


@pytest.mark.parametrize("copy", ["same_name", "no_name", "damaged", "other_trials"])
@pytest.mark.parametrize("check", [va_table.SAVED_DIFFERS, va_table.VALUES_DIFFER, va_table.NAMES_DIFFER])
def test_a_test_whose_files_contradict_each_other_is_not_saved_by_a_copy(tmp_path, check, copy):
    _contradict(session(tmp_path / "b"), check)
    quality(session(tmp_path / "a") if copy != "no_name" else
            write_table(tmp_path / "a" / "012" / "trial_events.csv", table(EXAMPLE)), 91.0)
    if copy == "damaged":
        write_table(tmp_path / "b" / FOLDER / "trial_events.csv", [["nothing", "useful"]])
        if check != va_table.NAMES_DIFFER:                  # without its trials there is nothing to contradict
            return
    if copy == "other_trials":
        session(tmp_path / "a", text=MEASURED)
    for order in ("ab", "ba"):
        code, rows, local, _ = run(tmp_path, *(tmp_path / d for d in order))
        assert code == 1 and {r["status"] for r in rows} == {"not_scored"}
        assert check in {r["check"] for r in rows} and not any(r["highest_passed_cpd"] for r in rows)
        assert all(r["run"] == "1" for r in rows)               # the test keeps its name
        if copy == "no_name" or copy == "same_name" and check != va_table.NAMES_DIFFER:
            assert len(rows) == 1 and [check in r["note"] for r in local] == [True, True]


@pytest.mark.parametrize("codes", [("s01", "s02"), ("s01", None)])
def test_other_participants_never_merge_also_without_a_test_name(tmp_path, codes):
    """The code of a file without a test name comes from its session_meta.json."""
    session(tmp_path / "a", name="VA_s01_sess1_20261118_100305")
    nameless = session(tmp_path / "b", name="012")
    if codes[1]:
        save_meta(nameless, subject={"subject_code": codes[1]})
    code, rows, _, _ = run(tmp_path, tmp_path / "a", tmp_path / "b")
    if codes[1]:
        assert (code, [(r["participant_code"], r["check"]) for r in rows]) == (1, [
            (c, "another test has exactly the same trials") for c in codes])
    else:
        assert (code, [r["participant_code"] for r in rows]) == (0, ["s01"])


def test_other_conditions_never_merge(tmp_path):
    session(tmp_path / "a")
    save_meta(session(tmp_path / "b", name="012"), condition={"condition_code": "C5"})
    code, rows, _, _ = run(tmp_path, tmp_path / "a", tmp_path / "b")
    assert (code, sorted(r["condition"] for r in rows)) == (1, ["C3", "C5"])
    assert {r["status"] for r in rows} == {"not_scored"}


def test_two_records_of_one_name_never_merge(tmp_path):
    name = "VA_Testname_sess1_20261118_100305"
    for d, participant in (("a", "s01"), ("b", "s02")):
        save_meta(session(tmp_path / d, name=name), subject={"subject_code": participant})
    code, rows, _, _ = run(tmp_path, tmp_path / "a", tmp_path / "b")
    assert (code, [(r["participant_code"], r["check"]) for r in rows]) == (1, [
        (c, va_table.NAMES_DIFFER) for c in ("s01", "s02")])


def test_a_loose_copy_saved_again_by_excel_is_the_same_test(tmp_path):
    session(tmp_path / "data")
    excel_copy(tmp_path / "data" / "s01 check.csv", table(EXAMPLE))
    excel_copy(tmp_path / "data" / "s01 check 2.csv", table(EXAMPLE), "utf-8-sig")
    code, rows, local, _ = run(tmp_path, tmp_path / "data")
    assert (code, [r["session_id"] for r in rows]) == (0, [FOLDER])
    assert sorted(r["note"] for r in local) == ["copy of row 2", "copy of row 2", "floor"]


@pytest.mark.parametrize("seconds, n_rows", [(0.9, 1), (1.5, 2), (3600, 2)])
def test_equal_trials_at_another_time_are_another_test(tmp_path, seconds, n_rows):
    write_table(tmp_path / "data" / "one.csv", table(MEASURED))
    write_table(tmp_path / "data" / "two.csv", table(MEASURED, start=START + seconds))
    code, rows, _, _ = run(tmp_path, tmp_path / "data")
    assert (code, len(rows)) == (0, n_rows)


@pytest.mark.parametrize("names", [("012", "013"), (FOLDER, "VA_s02_sess1_20261118_100305")], ids=["loose", "named"])
def test_copies_start_every_trial_at_the_same_time(tmp_path, names):
    """Two PCs: the same outcomes, trial 1 within a second, but another pace."""
    first, second = table("F2 F2 F2 F2"), table("F2 F2 F2 F2", start=START + 0.9)
    second[-1][3] = str(float(second[-1][3]) + 1.5)
    for name, rows in zip(names, (first, second)):
        write_table(tmp_path / "data" / name / "trial_events.csv", rows)
    code, rows, _, _ = run(tmp_path, tmp_path / "data")
    assert (code, [r["status"] for r in rows]) == (0, ["floor", "floor"])


def test_without_a_start_time_both_rows_stay_with_a_note(tmp_path, capsys):
    session(tmp_path / "data")
    excel_copy(tmp_path / "data" / "check.csv", table(EXAMPLE), start="1.8E+09")
    excel_copy(tmp_path / "data" / "other.csv", table(MEASURED), start="1.8E+09")
    code, rows, local, _ = run(tmp_path, tmp_path / "data")
    assert (code, [r["status"] for r in rows]) == (0, ["floor", "floor", "measured"])
    assert [r["note"] for r in local] == ["floor; possible copy of row 2", "measured", "floor; possible copy of row 3"]
    assert "  2 rows are a possible copy of another row" in capsys.readouterr().out
    one_gone = table(EXAMPLE)
    one_gone[-1][3] = "1.8E+09"                                                  # one start time is enough
    write_table(tmp_path / "data" / "check.csv", one_gone)
    (tmp_path / "data" / "other.csv").unlink()
    assert sum("possible copy" in r["note"] for r in run(tmp_path, tmp_path / "data")[2]) == 2
    (tmp_path / "data" / "check.csv").unlink()
    capsys.readouterr()
    run(tmp_path, tmp_path / "data")
    assert "possible" not in capsys.readouterr().out


def test_another_participant_is_no_possible_copy(tmp_path):
    session(tmp_path / "data")
    save_meta(excel_copy(tmp_path / "data" / "012" / "trial_events.csv", table(EXAMPLE), start="1.8E+09"),
              subject={"subject_code": "s02"})
    code, rows, local, _ = run(tmp_path, tmp_path / "data")
    assert (code, len(rows), [r["note"] for r in local]) == (0, 2, ["floor", "floor"])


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
    for check in ("ok", va_table.WORKBOOK, va_table.NOT_OPENED, va_table.NO_FILE, va_table.NOT_TRIALS,
                  va_table.NO_TRIALS, va_table.TRIAL_MISSING, va_table.NAMES_DIFFER, va_table.SAVED_DIFFERS,
                  va_table.VALUES_DIFFER, tool.TRIALS_DIFFER, tool.SAME_TRIALS, "row … unreadable …",
                  "row … staircase …", "row … a catch trial is above …", "unexpected error: …"):
        assert f"{check}：" in readme
    assert b"\r\n" in next((tmp_path / "out").glob("*_README.txt")).read_bytes()
