# -*- coding: utf-8 -*-
"""One Excel table of VA results from session folders or loose trial files, old or new
(doc/VA_center_opt.md, "VA result table").

    python tools/va_results_table.py <folder|file>... --out <folder>

One row per distinct VA test, scored with the code of this checkout from trial_events.csv, or taken
from the va_result.json the app saved beside it. A test whose files cannot be trusted is listed as
not_scored with the reason. The inputs are only read, videos are never opened. Written to <out>:

    VA_results_<date>_<time>.csv               the table, for the hospital team
    VA_results_<date>_<time>_README.txt        what its columns mean, in Traditional Chinese
    VA_results_<date>_<time>_LOCAL_paths.csv   which file gave which row. It holds folder names, which
                                               can be personal names: keep it, never send it

Exit code 0 every test was scored, 1 some were not, 2 usage error or a folder that cannot be read or written.
"""
import argparse
import hashlib
import os
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ntuh.recording import session_bundle as sb  # noqa: E402
from ntuh.vavf import va_scoring, va_table  # noqa: E402
from ntuh.version import get_version  # noqa: E402

LOCAL_COLUMNS = ("file", "table_row", "note", "session_id", "path")     # table_row: as Excel numbers it
VIDEOS = (".mp4", ".avi", ".mov", ".mkv", ".h264")
VF_NAME = re.compile(r"(?:[(（]\d+[)）]\s*)?VF_")

# Reasons besides those of va_table, and files that are no trial file of a VA test.
NAMES_DIFFER = "the names of this test give different participants or conditions"
SAVED_DIFFERS = "va_result.json and trial_events.csv have different trials"
TRIALS_DIFFER = "another file of this test has different trials"
SAME_FILE = "another test has exactly the same file"
NO_FILE = "VA folder without trial_events.csv"
OTHER_WORKBOOK = "other Excel workbook, not read"

CHECK_MEANINGS = {
    "ok": "這份紀錄沒有問題。",
    va_table.WORKBOOK: "檔案是 Excel 活頁簿，需要原本的 CSV 檔。",
    va_table.NOT_OPENED: "檔案打不開。",
    va_table.NOT_TRIALS: "檔案內容不是每一題的紀錄。",
    va_table.NO_TRIALS: "檔案裡沒有任何一題的紀錄。",
    va_table.TRIAL_MISSING: "少了某一題，或某一題重複。",
    "row … unreadable …": "第幾題的哪一欄看不懂（例如等級不是數字）。",
    "row … staircase …": "第幾題的等級和測驗的出題規則不合，可能少了一題，或紀錄被改過。",
    NAMES_DIFFER: "資料夾名稱和裡面的紀錄，寫的個案代碼或測驗條件不一樣。",
    SAVED_DIFFERS: "當時存下的結果，和每一題的紀錄對不起來。",
    TRIALS_DIFFER: "同一次測驗有兩份內容不同的檔案，無法確定哪一份正確。",
    SAME_FILE: "兩次不同的測驗有完全相同的檔案，無法確定是哪一次的。",
}


@dataclass
class Test:
    """One trial file and the row it gives."""
    number: int             # its place in the LOCAL file
    path: Path
    sha256: str | None
    name: tuple | None      # User Name, run, date, time of the folder; None without a VA test name
    trials: list | None
    row: dict | None        # None: not a VA test
    copy_of: "Test | None" = None


# ---------- finding the files ----------
def _is_trial_file(path):
    name = path.name.lower()
    if name.startswith(("~$", "._")) or path.suffix.lower() in VIDEOS:      # ~$ and ._: lock and Mac files
        return False
    if "trial_events" in name:
        return True
    if path.suffix.lower() in (".xlsx", ".xls"):
        return va_table.SESSION_NAME.fullmatch(path.stem) is not None
    return path.suffix.lower() == ".csv" and va_table.has_trial_columns(path)


def _raise(error):
    raise error


def find_files(inputs):
    """(the trial files, [(path, why)] of what looks like it could hold a VA test but was left out).
    A folder with a trial_events.csv is a session: nothing else in it is looked at."""
    files, left_out = {}, {}
    for given in inputs:
        if given.is_file():
            files.setdefault(given.resolve(), given)
            continue
        for root, folders, names in os.walk(given, onerror=_raise):
            folders.sort()
            paths = [Path(root, name) for name in sorted(names)]
            found = [p for p in paths if p.name.lower() == va_table.TRIALS_FILE]
            if found:
                folders.clear()
            else:
                found = [p for p in paths if _is_trial_file(p)]
                if not found and va_table.SESSION_NAME.fullmatch(Path(root).name):
                    left_out[Path(root).resolve()] = (Path(root), NO_FILE)
                for p in paths:
                    if p not in found and p.suffix.lower() in (".xlsx", ".xls") and not p.name.startswith("~$"):
                        left_out[p.resolve()] = (p, OTHER_WORKBOOK)
            for p in found:
                files.setdefault(p.resolve(), p)
    return list(files.values()), list(left_out.values())


# ---------- one file ----------
def _differ(idents, columns):
    """Whether two of them name something else; an empty cell names nothing."""
    return any(len({i[c].lower() for i in idents} - {""}) > 1 for c in columns)


def _score(path, trials, problem, ident):
    """The row of a VA trial file."""
    source, facts = va_table.TRIALS_FILE, va_table.facts(path)
    saved = va_table.beside(path, va_scoring.RESULT_FILE)
    if trials is not None and saved.get("schema") == "ntuh.va_result":
        try:
            row = va_table.row(saved, ident, va_scoring.RESULT_FILE, facts)
            same = va_table.same_trials(trials, [(t["cpd"], t["result"] == "PASS", t["trial_type"])
                                                 for t in saved["trials"]])
            return row if same else va_table.not_scored(ident, SAVED_DIFFERS, source)
        except (AttributeError, KeyError, TypeError, ValueError):
            pass                    # a damaged va_result.json: score the trials themselves
    problem = problem or va_table.path_problem(trials)
    if problem:
        return va_table.not_scored(ident, problem, source)
    result = va_scoring.build_result(trials, app_version=get_version("VA_center_opt"))
    return va_table.row(result, ident, source, facts)


def read_test(path, number):
    meta = va_table.beside(path, sb.META_FILE)
    trials, problem = va_table.read_trials(path)
    if (problem == va_table.NOT_VA or meta.get("session_kind") not in (None, "va")
            or VF_NAME.match(path.parent.name)):
        return Test(number, path, None, None, None, None)

    names = [path.parent.name, str(meta.get("session_id") or ""), path.stem]
    match = next(filter(None, map(va_table.SESSION_NAME.fullmatch, names)), None)
    ident = va_table.identity(match[0] if match else "", meta)
    if not match:
        ident.update(session_id=f"file_{number}", **va_table.first_start(path))
    if _differ([ident] + [va_table.identity(n) for n in names], ("participant_code", "condition")):
        row = va_table.not_scored(ident, NAMES_DIFFER, va_table.TRIALS_FILE)
    else:
        row = _score(path, trials, problem, ident)
    try:
        sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        sha256 = None
    return Test(number, path, sha256, match and match.group("user", "run", "date", "time"), trials, row)


# ---------- the same test twice ----------
def _refuse(test, check):
    if test.row["status"] != "not_scored":
        test.row = va_table.not_scored({c: test.row[c] for c in va_table.IDENTITY_COLUMNS}, check,
                                       va_table.TRIALS_FILE)


def _is_copy(a, b):
    """The same bytes, or the same test name (the hospital's number aside) with equal trials."""
    same_file = a.sha256 is not None and a.sha256 == b.sha256
    if a.name and a.name == b.name:
        return same_file or (None not in (a.trials, b.trials) and va_table.same_trials(a.trials, b.trials))
    return same_file and (bool(a.trials) or not (a.name and b.name))    # two empty files prove nothing


def one_per_test(tests):
    """The tests that get a row, in time order. A copy points at the test it repeats; what cannot
    be told apart is refused."""
    kept = []
    # Of two copies the one that says more stays: a code, the gaze quality, the hospital's number.
    for test in sorted(tests, key=lambda t: (-sum(map(bool, t.row.values())), -len(t.row["session_id"]), t.number)):
        twin = next((k for k in kept if _is_copy(k, test)), None)
        if twin and test.name and twin.name and _differ(
                [twin.row, test.row], ("participant_code", "condition", "run", "test_date", "test_time")):
            _refuse(twin, SAME_FILE)
            _refuse(test, SAME_FILE)
            twin = None
        if twin:
            test.copy_of = twin
        else:
            kept.append(test)
    readable = Counter(t.name for t in kept if t.name and t.trials is not None)
    for test in kept:
        if test.trials is not None and readable[test.name] > 1:
            _refuse(test, TRIALS_DIFFER)
    return sorted(kept, key=lambda t: (not t.row["test_date"], t.row["test_date"], t.row["test_time"],
                                       t.row["session_id"], t.number))


# ---------- output ----------
def readme(table_name):
    def block(meanings):
        return [f"{name}：{meaning}" for name, meaning in meanings.items()]
    return "\n".join([
        "VA 測驗結果表：說明", "",
        f"這份說明搭配 {table_name} 使用。表中每一列是一次 VA 測驗，可以直接用 Excel 開啟。", "",
        "【使用前請先知道】",
        "1. 表中的結果都是暫定的，不可用於臨床判斷。",
        "2. 數值是用測驗當時記錄的「通過／沒通過」計算的，沒有重新判斷每一題當時的判定對不對。",
        "3. 同一次測驗如果有好幾份相同的檔案，只會列一次。",
        "4. 紀錄不完整或無法確認的測驗也會列出來，但沒有數值，原因寫在 check 欄。", "",
        "【每一欄的意思】", *block(va_table.COLUMN_MEANINGS), "",
        "【status 欄：測驗結果屬於哪一種情況】", *block(va_table.STATUS_MEANINGS), "",
        "【check 欄：紀錄有沒有問題，不能計分的原因】", *block(CHECK_MEANINGS), ""])


def write_outputs(out, tests, kept, left_out):
    """Write the three files. Returns their paths."""
    out.mkdir(parents=True, exist_ok=True)
    stem = time.strftime("VA_results_%Y%m%d_%H%M%S")
    table, text, local = (out / f"{stem}{end}" for end in (".csv", "_README.txt", "_LOCAL_paths.csv"))
    va_table.write_csv(table, [t.row for t in kept])
    text.write_text(readme(table.name), encoding="utf-8-sig", newline="\r\n")
    excel_row = {t.number: i for i, t in enumerate(kept, start=2)}          # row 1 is the header
    lines = []
    for t in tests:
        if t.row is None:
            note = va_table.NOT_VA
        elif t.copy_of:
            note = f"copy of row {excel_row[t.copy_of.number]}"
        else:
            note = t.row["status"] + (f": {t.row['check']}" if t.row["check"] != "ok" else "")
        lines.append({"file": t.number, "table_row": excel_row.get(t.number, ""), "note": note,
                      "session_id": t.row["session_id"] if t.row else "", "path": t.path})
    lines += [{"note": why, "path": path} for path, why in left_out]
    va_table.write_csv(local, lines, LOCAL_COLUMNS)
    return table, text, local


def main(argv=None):
    ap = argparse.ArgumentParser(description="One Excel table of VA results, one row per test.")
    ap.add_argument("inputs", nargs="+", metavar="folder|file",
                    help="session folders, folders above them, or trial files")
    ap.add_argument("--out", required=True, type=Path, help="where the table goes, outside the inputs")
    args = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):         # a path the console cannot show must not stop the run
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")

    inputs = [Path(os.path.abspath(p)) for p in args.inputs]    # a file's folder name is part of its identity
    out = args.out.resolve()
    folders = {p.resolve() for p in inputs if p.is_dir()}
    try:
        for p in inputs:
            if not p.exists():
                raise ValueError(f"no such file or folder: {p}")
        if any(f in folders or (f / va_table.TRIALS_FILE).exists() or (f / sb.META_FILE).exists()
               for f in (out, *out.parents)):
            raise ValueError("--out must be outside the input folders and outside any session folder")
        files, left_out = find_files(inputs)
        if not files:
            raise ValueError("no trial file found in the inputs")
    except (OSError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2

    tests = [read_test(path, number) for number, path in enumerate(files, start=1)]
    kept = one_per_test([t for t in tests if t.row])
    try:
        written = write_outputs(out, tests, kept, left_out)
    except OSError as e:
        print(f"ERROR: the table could not be written: {e}", file=sys.stderr)
        return 2

    status = Counter(t.row["status"] for t in kept)
    print(f"{len(tests)} trial files: {len(kept)} rows, {sum(t.copy_of is not None for t in tests)} copies, "
          f"{sum(t.row is None for t in tests)} not a VA test")
    print("  " + ", ".join(f"{status[name]} {name}" for name in va_table.STATUS_MEANINGS))
    print(f"  {sum(not t.row['participant_code'] for t in kept)} rows without a participant code")
    for why, n in Counter(why for _, why in left_out).items():
        print(f"  left out: {n} {why}")
    for t in kept:
        if t.row["status"] == "not_scored":
            print(f"NOT SCORED  {t.row['check']}: {t.path}")
    for path in written:
        print(f"-> {path}")
    return 1 if status["not_scored"] else 0


if __name__ == "__main__":
    sys.exit(main())
