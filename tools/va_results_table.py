# -*- coding: utf-8 -*-
"""One Excel table of VA results from session folders or loose trial files, old or new
(doc/VA_center_opt.md, "VA result table").

    python tools/va_results_table.py <folder|file>... --out <folder>

One row per distinct VA test, scored with the code of this checkout from trial_events.csv by the rule
the test ran with; a va_result.json beside it must say the same. A test whose files are missing or
cannot be trusted is listed as not_scored with the reason. The inputs are only read, videos are never
opened. Written to <out>:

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

LOCAL_COLUMNS = ("file", "table_row", "note", "session_id", "path")     # table_row: as Excel numbers it
VIDEOS = (".mp4", ".avi", ".mov", ".mkv", ".h264")
VF_NAME = re.compile(r"(?:[(（]\d+[)）]\s*)?VF_")

# Reasons besides those of va_table, and files that are no trial file of a VA test.
TRIALS_DIFFER = "another file of this test has different trials"
SAME_TRIALS = "another test has exactly the same trials"
OTHER_WORKBOOK = "other Excel workbook, not read"
# The files of one session contradict each other: a copy of its trials does not settle that.
CONTRADICTIONS = (va_table.NAMES_DIFFER, va_table.SAVED_DIFFERS, va_table.VALUES_DIFFER)

CHECK_MEANINGS = {
    "ok": "這份紀錄沒有問題。",
    va_table.WORKBOOK: "檔案是 Excel 活頁簿，需要原本的 CSV 檔。",
    va_table.NOT_OPENED: "檔案打不開。",
    va_table.NO_FILE: "資料夾裡沒有每一題的紀錄檔（trial_events.csv），所以沒辦法計分。",
    va_table.NOT_TRIALS: "檔案內容不是每一題的紀錄。",
    va_table.NO_TRIALS: "檔案裡沒有任何一題的紀錄。",
    va_table.TRIAL_MISSING: "少了某一題，或某一題重複。",
    "row … unreadable …": "第幾題的哪一欄看不懂（例如等級不是數字）。",
    "row … staircase …": "第幾題的等級和測驗的出題規則不合，可能少了一題，或紀錄被改過。",
    "row … a catch trial is above …": "第幾題標示為「看不見的圖」，但等級沒有超過 20 cpd，和測驗的出題規則不合，紀錄可能被改過。",
    va_table.NAMES_DIFFER: "資料夾名稱和裡面的紀錄，寫的個案代碼或測驗條件不一樣。",
    va_table.SAVED_DIFFERS: "當時存下的結果，和每一題的紀錄對不起來。",
    va_table.VALUES_DIFFER: "當時存下的結果，數值和用每一題的紀錄算出來的不一樣。",
    TRIALS_DIFFER: "同一次測驗有兩份內容不同的檔案，無法確定哪一份正確。",
    SAME_TRIALS: "兩次不同的測驗有完全相同的題目紀錄，無法確定是哪一次的。",
    "unexpected error: …": "讀這份紀錄時程式發生錯誤，請把這一列告訴我們。",
}


@dataclass
class Test:
    """One trial file and the row it gives."""
    number: int             # its place in the LOCAL file
    path: Path
    sha256: str | None
    name: tuple | None      # User Name, run, date, time of the folder; None without a VA test name
    trials: list | None
    problem: str | None     # why there are no trials
    starts: dict            # va_table.start_times()
    row: dict | None        # None: not a VA test
    rule_from: int = 0      # who says how it was scored: 2 its va_result.json, 1 its settings, 0 nobody
    copy_of: "Test | None" = None

    @property
    def shown_path(self):
        """The file, or the folder that does not have it."""
        return self.path.parent if self.problem == va_table.NO_FILE else self.path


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
    A folder with the name of a test or a session_meta.json is a session: its trial_events.csv is
    listed also when it is missing, and no other file in it is looked at when it is there. In any
    other folder every trial file counts. Subfolders are always searched, those of a session too."""
    files, left_out = {}, {}
    for given in inputs:
        if given.is_file():
            files.setdefault(given.resolve(), given)
            continue
        for root, folders, names in os.walk(given, onerror=_raise):
            folders.sort()
            paths = [Path(root, name) for name in sorted(names)]
            name = Path(root).name
            session = va_table.SESSION_NAME.fullmatch(name) or VF_NAME.match(name) or sb.META_FILE in names
            found = [p for p in paths if session and p.name.lower() == va_table.TRIALS_FILE]
            if not found:
                for p in paths:
                    try:
                        if _is_trial_file(p):
                            found.append(p)
                        elif p.suffix.lower() in (".xlsx", ".xls") and not p.name.startswith("~$"):
                            left_out[p.resolve()] = (p, OTHER_WORKBOOK)
                    except Exception:           # one file that cannot be read never ends the search
                        left_out[p.resolve()] = (p, va_table.NOT_OPENED)
            if session and not found:
                found = [Path(root, va_table.TRIALS_FILE)]
            for p in found:
                files.setdefault(p.resolve(), p)
    return list(files.values()), list(left_out.values())


# ---------- one file ----------
def _read_test(path, number):
    meta = va_table.beside(path, sb.META_FILE)
    trials, problem = va_table.read_trials(path)
    if (problem == va_table.NOT_VA or meta.get("session_kind") not in (None, "va")
            or VF_NAME.match(path.parent.name)):
        return Test(number, path, None, None, None, problem, {}, None)

    match, row = va_table.score(path, trials, problem, meta, number)
    try:
        sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        sha256 = None
    rule_from = (2 if row["source"] == va_scoring.RESULT_FILE
                 else 1 if va_table.recorded(meta, "config", "va_threshold_rule") in va_scoring.THRESHOLD_RULES else 0)
    return Test(number, path, sha256, match and match.group("user", "run", "date", "time"), trials, problem,
                va_table.start_times(path), row, rule_from)


def read_test(path, number):
    """The Test of a trial file. Whatever goes wrong with one file, the others go on."""
    try:
        return _read_test(path, number)
    except Exception as e:
        print(f"ERROR: {path}: {e!r}", file=sys.stderr)
        problem = f"unexpected error: {type(e).__name__}"       # the message can hold a folder name
        ident = va_table.identity(path.parent.name)
        ident["session_id"] = ident["session_id"] or f"file_{number}"
        return Test(number, path, None, None, None, problem, {},
                    va_table.not_scored(ident, problem, va_table.TRIALS_FILE))


# ---------- the same test twice ----------
def _refuse(test, check):
    if test.row["status"] != "not_scored":
        test.row = va_table.not_scored({c: test.row[c] for c in va_table.IDENTITY_COLUMNS}, check,
                                       va_table.TRIALS_FILE)


def _same_trials(a, b):
    return bool(a.trials and b.trials) and va_table.same_trials(a.trials, b.trials)


def _same_starts(a, b):
    """Whether every trial started at the same time (Excel keeps whole seconds); None when one of
    the files no longer has all its start times."""
    if None in (*a.starts.values(), *b.starts.values()):
        return None
    return a.starts.keys() == b.starts.keys() and all(abs(a.starts[n] - b.starts[n]) <= 1 for n in a.starts)


def _other_person(a, b):
    return va_table.differ([a.row, b.row], ("participant_code", "condition"))


def _compare(a, b):
    """(whether b is a copy of a, why neither of them can be scored or None).

    They are the same test when they have the same name (the hospital's number aside) or are the same
    recording: the same bytes, or the same trials that all started at the same time. A copy then has
    the same trials, or no trial file at all."""
    named = bool(a.name and b.name)
    same_name = named and a.name == b.name
    same_file = a.sha256 is not None and a.sha256 == b.sha256
    same_recording = _same_trials(a, b) and _same_starts(a, b) or same_file and (
        bool(a.trials) or not named)                    # equal files without trials: two tests can have them
    if not (same_name or same_recording):
        return False, None
    if _other_person(a, b) or named and a.name[1:] != b.name[1:]:
        return False, va_table.NAMES_DIFFER if same_name else SAME_TRIALS
    why = next((t.row["check"] for t in (a, b) if t.row["check"] in CONTRADICTIONS), None)
    if same_file or _same_trials(a, b) or va_table.NO_FILE in (a.problem, b.problem):
        return True, why
    return False, why or (TRIALS_DIFFER if None not in (a.trials, b.trials) else None)


def one_per_test(tests):
    """The tests that get a row, in time order. A copy points at the test it repeats; what cannot
    be told apart is refused."""
    kept = []
    # Of two copies the one that says how it was scored stays (the other shows the default rule), then
    # the one that says more: a name, a code, the gaze quality, the hospital's number.
    for test in sorted(tests, key=lambda t: (t.problem == va_table.NO_FILE, -t.rule_from, not t.name,
                                             -sum(map(bool, t.row.values())), -len(t.row["session_id"]), t.number)):
        for other in kept:
            copy, why = _compare(other, test)
            if why:
                _refuse(other, why)
                _refuse(test, why)
            if copy and not test.copy_of:
                test.copy_of = other
        if not test.copy_of:
            kept.append(test)
    return sorted(kept, key=lambda t: (not t.row["test_date"], t.row["test_date"], t.row["test_time"],
                                       t.row["session_id"], t.number))


def _possible_copies(test, kept):
    """The rows with the same trials when nothing says whether it is the same test: one of the two has
    no name and one lacks a start time."""
    return [k for k in kept if k is not test and not (k.name and test.name) and _same_starts(k, test) is None
            and _same_trials(k, test) and not _other_person(k, test)]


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
        "4. 沒有紀錄檔，或紀錄不完整、無法確認的測驗也會列出來，但沒有數值，原因寫在 check 欄。", "",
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
        else:
            note = f"copy of row {excel_row[t.copy_of.number]}" if t.copy_of else t.row["status"]
            if t.row["check"] != "ok":
                note += f": {t.row['check']}"
            maybe = [] if t.copy_of else _possible_copies(t, kept)
            if maybe:
                note += "; possible copy of row " + ", ".join(str(excel_row[k.number]) for k in maybe)
        lines.append({"file": t.number, "table_row": excel_row.get(t.number, ""), "note": note,
                      "session_id": t.row["session_id"] if t.row else "", "path": t.shown_path})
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
            if p.is_file() and p.suffix.lower() in VIDEOS:
                raise ValueError(f"a video is not a trial file: {p}")
        if any(f in folders or (f / va_table.TRIALS_FILE).exists() or (f / sb.META_FILE).exists()
               for f in (out, *out.parents)) or out in {p.resolve().parent for p in inputs if p.is_file()}:
            raise ValueError("--out must be outside the input folders, any session folder and the folder of an "
                             "input file")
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
    n_files = sum(t.problem != va_table.NO_FILE for t in tests)
    missing = sum(t.problem == va_table.NO_FILE for t in kept)
    print(f"{n_files} trial files" + (f" and {missing} session folders without one" if missing else "")
          + f": {len(kept)} rows, {sum(t.copy_of is not None for t in tests)} copies, "
          f"{sum(t.row is None for t in tests)} not a VA test")
    print("  " + ", ".join(f"{status[name]} {name}" for name in va_table.STATUS_MEANINGS))
    print(f"  {sum(not t.row['participant_code'] for t in kept)} rows without a participant code")
    possible = sum(bool(_possible_copies(t, kept)) for t in kept)
    if possible:
        print(f"  {possible} rows are a possible copy of another row: see the notes in the LOCAL file")
    for why, n in Counter(why for _, why in left_out).items():
        print(f"  left out: {n} {why}")
    for t in kept:
        if t.row["status"] == "not_scored":
            print(f"NOT SCORED  {t.row['check']}: {t.shown_path}")
    for path in written:
        print(f"-> {path}")
    return 1 if status["not_scored"] else 0


if __name__ == "__main__":
    sys.exit(main())
