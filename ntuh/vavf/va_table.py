# -*- coding: utf-8 -*-
"""The VA result table: one row per VA test, for the hospital team to open in Excel
(doc/VA_center_opt.md, "VA result table").

This module makes the row, reads trial_events.csv (also one saved again by Excel) and refuses a
file it cannot trust: such a test is "not_scored" with a reason, never guessed. The values are
those of ntuh.vavf.va_scoring; nothing is scored here. The VA test (record()) and
tools/va_results_table.py both make their rows with score(). The name typed for a test leaves this
module only when it is a participant code. No pygame; files are only read, except by write_csv() and
by record() / update_table(), which add the app's va_result.csv and VA_results_all_tests.csv.
"""
import codecs
import csv
import io
import json
import math
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

from ntuh.recording.session_bundle import META_FILE, parse_identity
from ntuh.vavf import va_scoring
from ntuh.vavf.stimuli import Staircase
from ntuh.version import get_version

TRIALS_FILE = "trial_events.csv"
QUALITY_FILE = "sol_quality_metrics.json"
ROW_FILE = "va_result.csv"                      # one test, in its session folder
TABLE_FILE = "VA_results_all_tests.csv"         # every test, beside the session folders
# The extra line of the result screen when the row did not reach the table.
TABLE_OPEN = f"Result table not updated - close {TABLE_FILE}"
TABLE_NOT_UPDATED = "Result table not updated - see the console"

# Every column and what it says, in the words of the README for the hospital team.
COLUMN_MEANINGS = {
    "test_date": "測驗日期（以測驗電腦的時鐘為準）。如果 Excel 顯示成 #######，只是欄位太窄，把欄位拉寬就看得到。",
    "test_time": "測驗開始的時間（以測驗電腦的時鐘為準）。",
    "participant_code": "個案代碼。當時輸入的不是代碼時，這格留空。",
    "condition": "測驗條件 C1 到 C5。當時沒有記錄就留空。",
    "run": "第幾次測驗（資料夾名稱中 sess 後面的數字）。1.13.0 之前的程式一律寫 1，所以當時重複做的測驗也會顯示 1。",
    "judged_by": "用哪一種設備的視線資料判定通過或沒通過：Sol 是眼動眼鏡，Webcam 是網路攝影機，"
                 "mixed 是同一次測驗中兩種都有。檔案沒有記錄就留空。",
    "sol_valid_pct": "題目進行中，眼動眼鏡收到的視線資料裡，有效資料所占的比例（%）。數字越低，表示眼鏡越常"
                     "沒有抓到視線。用網路攝影機判定，或當時沒有記錄，就留空。",
    "status": "這次測驗的結果屬於哪一種情況，說明在下面。",
    "old_screen_cpd": "舊版程式（1.8.0 之前）結果畫面上的「Final Spatial Freq」。"
                      "這是「下一題會出現的等級」，個案不一定通過這個等級。",
    "old_screen_va": "舊版程式（1.8.0 之前）結果畫面上的「Estimated VA Score」。這個換算方式沒有經過驗證。",
    "highest_passed_cpd": "個案通過的最高等級。單位是 cpd（每一度視角裡有幾組條紋），數字越大，條紋越細。",
    "last4_reversal_mean_cpd": "最後 4 個轉折點的平均等級（cpd）。轉折點是指和前一題一般題目的結果不同的那一題"
                               "（從通過變成沒通過，或從沒通過變成通過），「看不見的圖」不算在內。"
                               "轉折點不到 4 個就留空。",
    "result_screen": "這次測驗如果用新版程式（1.8.0 起）計分，結果畫面第一行會顯示的文字。",
    "stop_reason": "測驗為什麼結束：four_reversals 是已經有 4 個轉折點；max_streak 是通過了 18 cpd，"
                   "而下一個等級 20 cpd 是測驗的上限，不會出題；"
                   "four_consecutive_fails 是連續 4 題沒通過；留空是還沒做完就停止。",
    "n_trials": "一般題目的題數。",
    "n_catch_trials": "「看不見的圖」的題數。這種題目的條紋細到沒有人看得見，不列入計分。",
    "catch_passed": "「看不見的圖」被判定為通過的題數。圖看不見，所以每一次通過都是在沒有看到圖的"
                    "情況下通過的。沒有這種題目就留空。",
    "trials": "依順序列出每一題：數字是等級（cpd），P 是通過，F 是沒通過；cP 和 cF 是「看不見的圖」。",
    "source": "這一列的數值從哪裡來：test 是測驗結束時直接記錄；va_result.json 是測驗當時存下的結果，"
              "而且和每一題的紀錄相符；trial_events.csv 是用每一題的紀錄重新計算。",
    "scored_by_version": "用哪一版的測驗程式計分。",
    "check": "ok 表示這份紀錄沒有問題；其他文字是這一列不能計分的原因。",
    "notice": "提醒：這是暫定結果，不可用於臨床判斷。",
    "session_id": "測驗資料夾的名稱。當時輸入的不是代碼時，那一段會換成 [not-a-code]；"
                  "file_ 加數字表示檔案沒有可以辨認的測驗名稱。",
}
COLUMNS = tuple(COLUMN_MEANINGS)
STATUS_MEANINGS = {
    "measured": "測驗正常做完，有測到結果。",
    "ceiling": "個案通過了 18 cpd，測驗就結束了，因為下一個等級 20 cpd 是測驗的上限，不會出題。"
               "實際能力可能更好，所以數值只代表「至少有這麼好」。",
    "floor": "最後連續 4 題沒通過，而且已經退到最粗的等級（2 cpd）。新版程式會顯示「無法測得」"
             "（Not measurable），舊版程式則會顯示一個分數。兩種都列在表中，要採用哪一種還沒有決定。",
    "stopped_early": "測驗還沒做完就停止，所以沒有結果，只保留每一題的紀錄。",
    "not_scored": "沒有紀錄檔，或紀錄不完整、無法確認，所以不計分，原因寫在 check 欄。",
}

# Why a file gives no values (the "check" column).
WORKBOOK = "Excel workbook: need the CSV"
NOT_OPENED = "the file could not be opened"
NO_FILE = "no trial_events.csv in the folder"
NOT_TRIALS = "not a trial_events file"
NO_TRIALS = "no trials recorded"
TRIAL_MISSING = "a trial is missing or repeated"
NOT_VA = "not a VA test"            # gives no row at all
NAMES_DIFFER = "the names of this test give different participants or conditions"
SAVED_DIFFERS = "va_result.json and trial_events.csv have different trials"
VALUES_DIFFER = "va_result.json has other values than its trials give"

IDENTITY_COLUMNS = ("test_date", "test_time", "participant_code", "condition", "run", "session_id")
# "(012)VA_s01_c3_sess1_20261118_100305": the hospital's own collection number (not always there), the
# User Name, the run and the start time.
SESSION_NAME = re.compile(r"(?:[(（](?P<number>\d+)[)）]\s*)?VA_(?P<user>.+)_sess(?P<run>\d+)"
                          r"_(?P<date>\d{8})_(?P<time>\d{6})", re.ASCII)
_TRACKER_TAG = re.compile(r"[_-](?:sol|webcam)(?![A-Za-z0-9])", re.IGNORECASE)     # "s01_sol": not the code
_REQUIRED = ("trial_number", "cpd", "result")
_JUDGES = {"sol": "Sol", "webcam": "Webcam"}
# The values of va_result.json that a row shows.
_SHOWN = ("threshold_cpd", "measurable", "floor", "ceiling", "stop_reason", "rules", "legacy")
# A start time in seconds, whole. Excel rounds it to 1.8E+09, which saved once more is 1800000000.
_EPOCH = re.compile(r"(?!\d{3}0{7})\d{10}(?:\.\d+)?", re.ASCII)
_TAIWAN = timezone(timedelta(hours=8))          # the clock of the test PCs, wherever this runs


# ---------- who and when ----------
def _codes(user):
    """(participant code, condition) in a typed User Name; "" for each one that is not there."""
    found = parse_identity(_TRACKER_TAG.sub("", user)) if user.isascii() else {}
    return found.get("subject_code") or "", found.get("condition_code") or ""


def recorded(meta, block, key):
    """The text of one setting in a session_meta.json; "" when it does not say."""
    block = (meta or {}).get(block)
    return str(block.get(key) or "") if isinstance(block, dict) else ""


def identity(name, meta=None):
    """The IDENTITY_COLUMNS of a test from its folder name and, before it, its session_meta.json.
    All empty for a name that is not one of a VA test. The User Name is returned only when it is a
    code; otherwise session_id has [not-a-code] in its place."""
    out = dict.fromkeys(IDENTITY_COLUMNS, "")
    m = SESSION_NAME.fullmatch(name)
    code, condition = _codes(m["user"]) if m else ("", "")
    if m:
        d, t = m["date"], m["time"]
        out.update(test_date=f"{d[:4]}-{d[4:6]}-{d[6:]}", test_time=f"{t[:2]}:{t[2:4]}:{t[4:]}", run=m["run"],
                   session_id=(f"({m['number']})" if m["number"] else "")
                   + f"VA_{m['user'] if code else '[not-a-code]'}_sess{m['run']}_{d}_{t}")
    said = recorded(meta, "condition", "condition_code")
    out["participant_code"] = _codes(recorded(meta, "subject", "subject_code"))[0] or code
    out["condition"] = said if re.fullmatch("C[1-5]", said) else condition
    return out


# ---------- the row ----------
def _blank(ident, source):
    return {**dict.fromkeys(COLUMNS, ""), **ident, "source": source, "notice": va_scoring.PROVISIONAL_TEXT}


def _g(value):
    return "" if value is None else f"{value:g}"


def row(result, ident, source, facts=None):
    """The row of a scored test: result is the content of va_result.json (va_scoring.build_result),
    ident from identity(), facts from facts(). Every value is text."""
    stop = result["stop_reason"]
    catch = [t["result"] for t in result["trials"] if t["trial_type"] == "catch"]
    out = _blank(ident, source)
    out.update(facts or {})
    out.update(
        status=("stopped_early" if stop is None else "floor" if result["floor"]
                else "ceiling" if stop == "max_streak" else "measured"),
        stop_reason=stop or "",
        n_trials=str(result["n_normal_trials"]), n_catch_trials=str(len(catch)),
        catch_passed=str(catch.count("PASS")) if catch else "",
        trials=" ".join(("c" if t["trial_type"] == "catch" else _g(t["cpd"])) + t["result"][0]
                        for t in result["trials"]),
        scored_by_version=result["app_version"] or "", check="ok")
    if stop is not None:            # a test stopped with Q showed no result, in any version
        out.update(old_screen_cpd=_g(result["legacy"]["next_level_cpd"]),
                   old_screen_va=_g(result["legacy"]["va_score"]),
                   highest_passed_cpd=_g(result["rules"]["highest_passed_cpd"]),
                   last4_reversal_mean_cpd=_g(result["rules"]["last4_reversal_mean_cpd"]),
                   result_screen=va_scoring.result_lines(result)[0])
    return out


def not_scored(ident, check, source):
    """The row of a test whose file cannot be trusted: who, when and why, and no values."""
    return {**_blank(ident, source), "status": "not_scored", "check": check}


# ---------- reading trial_events.csv ----------
def _decode(raw, errors="strict"):
    if raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return raw.decode("utf-16", errors)
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp950", errors)      # saved by Excel on a Chinese Windows


def _header(line):
    """(delimiter, column names) of the first line; no names when it is not a trial_events header."""
    delimiter = max(",;\t", key=line.count)
    names = [name.strip().lower() for name in next(csv.reader([line], delimiter=delimiter), [])]
    ok = all(names.count(c) == 1 for c in _REQUIRED)
    return delimiter, names if ok else []


def has_trial_columns(path):
    """Whether the first line of a CSV is a trial_events header. Reads no more than that line."""
    with open(path, "rb") as f:
        first = _decode(f.readline(4096), "ignore").splitlines()
    return bool(first and _header(first[0])[1])


def read_rows(path):
    """([{column: text}, ...], None) without the blank rows, or (None, why the file is refused)."""
    path = Path(path)
    if path.suffix.lower() in (".xlsx", ".xls"):
        return None, WORKBOOK
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return None, NO_FILE
    except OSError:
        return None, NOT_OPENED
    if raw.startswith(b"PK"):
        return None, WORKBOOK
    try:
        lines = _decode(raw).splitlines()
        delimiter, names = _header(lines[0] if lines else "")
        rows = [[c.strip() for c in r] for r in csv.reader(lines[1:], delimiter=delimiter)]
    except (UnicodeError, csv.Error):
        return None, NOT_TRIALS
    if not names:
        return None, NOT_TRIALS
    return [dict(zip(names, r)) for r in rows if any(r)], None


def _number(text):
    """A finite number, else None."""
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def read_trials(path):
    """([(cpd, passed, "normal" | "catch"), ...], None) in the order of the test, whatever order the
    rows are in. A file that is refused gives (None, why); one without a trial gives ([], NO_TRIALS)."""
    rows, problem = read_rows(path)
    if problem:
        return None, problem
    if not rows:
        return [], NO_TRIALS
    if all(r.get("side", "").upper() == "VF" for r in rows) or all(
            r.get("trial_type", "").lower() == "acc_target" for r in rows):    # ntuh/sol/accuracy_test.py
        return None, NOT_VA
    trials = []
    for n, r in enumerate(rows, start=1):
        cpd, result = _number(r.get("cpd")), r.get("result", "").upper()
        kind = r.get("trial_type", "").lower() or "normal"
        for column, ok in (("side", r.get("side", "").upper() != "VF"), ("cpd", cpd is not None),
                           ("result", result in ("PASS", "FAIL")), ("trial_type", kind in ("normal", "catch"))):
            if not ok:
                return None, f"row {n}: unreadable {column}"
        trials.append((_number(r.get("trial_number")), (cpd, result == "PASS", kind)))
    numbers = [number for number, _ in trials]
    if None in numbers or sorted(numbers) != list(range(1, len(trials) + 1)):
        return None, TRIAL_MISSING
    return [trial for _, trial in sorted(trials)], None


def path_problem(trials):
    """None when the normal trials are exactly the levels the staircase of the VA test shows for
    these outcomes and every catch trial is above them, else the first trial that is not. It finds a
    trial that left no row, a catch trial without its label, and any other staircase."""
    stair = Staircase(**va_scoring.STAIRCASE)
    for n, (cpd, passed, kind) in enumerate(trials, start=1):
        if kind == "catch":
            if cpd <= stair.maxv:           # the test makes no such catch trial
                return f"row {n}: {cpd:.15g} cpd, a catch trial is above {stair.maxv:g}"
            continue
        if stair.done():
            return f"row {n}: {cpd:.15g} cpd, staircase had already ended"
        if cpd != stair.freq:
            return f"row {n}: {cpd:.15g} cpd, staircase expects {stair.freq:g}"
        stair.update(passed)
    return None


def same_trials(a, b):
    """The same outcomes at the same levels. Excel may have shortened the level of a catch trial;
    the levels of the staircase are 2 cpd apart."""
    return len(a) == len(b) and all(abs(x[0] - y[0]) < 0.1 and x[1:] == y[1:] for x, y in zip(a, b))


# ---------- what else the session says ----------
def beside(path, name):
    """The JSON object saved beside a session's trial_events.csv; {} when there is none or it is
    unreadable. A trial file under another name may share its folder with other tests, so nothing
    beside it counts."""
    path = Path(path)
    if path.name.lower() != TRIALS_FILE:
        return {}
    try:
        data = json.loads((path.parent / name).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, RecursionError):
        return {}
    return data if isinstance(data, dict) else {}


def facts(path):
    """judged_by and sol_valid_pct of a trial file. Facts only: they never refuse a row."""
    judges = {_JUDGES.get(r.get("eval_source", "").lower(), "") for r in read_rows(path)[0] or []}
    judged_by = "mixed" if judges >= set(_JUDGES.values()) else "" if "" in judges else "".join(judges)
    valid = ""
    if judged_by != "Webcam":
        try:
            pct = beside(path, QUALITY_FILE)["trial_validity"]["sol_combined"]["validity_pct"]
            valid = f"{pct:.1f}" if type(pct) in (int, float) and 0 <= pct <= 100 else ""
        except Exception:           # whatever is wrong with this file, the row stays
            pass
    return {"judged_by": judged_by, "sol_valid_pct": valid}


def start_times(path):
    """{trial number: its start in seconds since 1970, or None when the file no longer has it}."""
    times = {}
    for r in read_rows(path)[0] or []:
        start = r.get("start_timestamp", "")
        times[_number(r.get("trial_number"))] = float(start) if _EPOCH.fullmatch(start) else None
    return times


def clock(start):
    """test_date and test_time of the start of trial 1."""
    if start is None:
        return {}
    at = datetime.fromtimestamp(start, _TAIWAN)
    return {"test_date": f"{at:%Y-%m-%d}", "test_time": f"{at:%H:%M:%S}"}


# ---------- the row of a session ----------
def differ(idents, columns):
    """Whether two of them name something else; an empty cell names nothing."""
    return any(len({i[c].lower() for i in idents} - {""}) > 1 for c in columns)


def _has_trials(saved, trials):
    """Whether a va_result.json lists exactly these trials."""
    try:
        return same_trials(trials, [(t["cpd"], {"PASS": True, "FAIL": False}[t["result"]], t["trial_type"])
                                    for t in saved["trials"]])
    except Exception:               # whatever it lists, it is not these trials
        return False


def _scored(path, trials, problem, meta, ident):
    """The row is what trial_events.csv gives, by the rule the test ran with. A va_result.json must
    say the same, or neither is believed; one that lists no trials at all is ignored."""
    saved = beside(path, va_scoring.RESULT_FILE)
    if trials is None or saved.get("schema") != "ntuh.va_result" or not isinstance(saved.get("trials"), list):
        saved = {}
    if saved:
        if not _has_trials(saved, trials):
            return not_scored(ident, SAVED_DIFFERS, TRIALS_FILE)
        problem = None              # both have no trial: stopped with Q before the first one
    problem = problem or path_problem(trials)
    if problem:
        return not_scored(ident, problem, TRIALS_FILE)
    rule, conversion = (saved.get(key) or recorded(meta, "config", "va_" + key)
                        for key in ("threshold_rule", "conversion"))
    result = va_scoring.build_result(trials, rule, conversion, get_version("VA_center_opt"))
    if saved and any(saved.get(key) != result[key] for key in _SHOWN):
        return not_scored(ident, VALUES_DIFFER, TRIALS_FILE)
    if re.fullmatch(r"\d+(\.\d+)+", str(saved.get("app_version")), re.ASCII):
        result["app_version"] = saved["app_version"]
    return row(result, ident, va_scoring.RESULT_FILE if saved else TRIALS_FILE, facts(path))


def score(path, trials, problem, meta, number=0):
    """(the match of the test's name, or None; the row) of the trial file of a VA test. trials and
    problem are what read_trials(path) gave, meta what beside(path, META_FILE) gave; a file without
    a test name anywhere is "file_<number>"."""
    path = Path(path)
    names = [path.parent.name, str(meta.get("session_id") or ""), path.stem]
    match = next(filter(None, map(SESSION_NAME.fullmatch, names)), None)
    ident = identity(match[0] if match else "", meta)
    if not match:
        ident.update(session_id=f"file_{number}", **clock(start_times(path).get(1)))
    if differ([ident] + [identity(n) for n in names], ("participant_code", "condition")):
        return match, not_scored(ident, NAMES_DIFFER, TRIALS_FILE)
    return match, _scored(path, trials, problem, meta, ident)


# ---------- writing ----------
def _cells(r, columns):
    """The cells of a row; a text that Excel would run as a formula gets a leading '."""
    cells = [str(r.get(c, "")) for c in columns]
    return ["'" + c if c.startswith(("=", "+", "-", "@")) else c for c in cells]


def write_csv(path, rows, columns=COLUMNS):
    """A CSV that a double-click opens correctly in Excel (UTF-8 with BOM, comma, CRLF), no cell of
    it a formula."""
    with open(path, "w", newline="", encoding="utf-8-sig", errors="backslashreplace") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows(_cells(r, columns) for r in rows)


# ---------- the app: one test ----------
def _test_of(name):
    """The test that a folder name or a session_id of the table names, without the hospital's number
    in front of it; "" for any other name."""
    return re.sub(r"^\(\d+\)", "", identity(name)["session_id"])


def _saved_row(path):
    """The row in the va_result.csv of a session folder, with the session_id of that folder;
    ValueError when the file is not one whole row, or is the row of another folder."""
    text = _decode(path.read_bytes(), "replace")
    rows = list(csv.DictReader(io.StringIO(text, newline="")))
    if (len(rows) != 1 or not text.endswith(("\r", "\n")) or None in rows[0] or None in rows[0].values()
            or not rows[0].get("session_id")):
        raise ValueError("not one whole row")
    folder = path.parent.name
    ident = identity(folder, beside(path.with_name(TRIALS_FILE), META_FILE))
    if (not _test_of(folder) or _test_of(rows[0]["session_id"]) != _test_of(folder)
            or rows[0].get("participant_code") != ident["participant_code"]):
        raise ValueError("not the row of this folder")
    return {**rows[0], "session_id": ident["session_id"]}


def update_table(root, own=None):
    """Add to root/VA_results_all_tests.csv `own`, the row of the test that just ended, and the row of
    every session folder under root whose test it does not have yet. It only appends: what a person
    wrote in the table stays. None when done, else why the table was left as it is (TABLE_OPEN when
    it may not be written to)."""
    table = Path(root) / TABLE_FILE
    try:
        try:
            old = table.read_bytes()
        except FileNotFoundError:
            old = b""
        have = set()
        if old:
            lines = csv.reader(io.StringIO(_decode(old, "replace"), newline=""), strict=True)
            header = next(lines, [])
            if old.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)) or header[:len(COLUMNS)] != list(COLUMNS):
                return (f"{TABLE_FILE} has other columns or another format than this version writes; "
                        "rename it and a new one is made")
            rows = list(lines)
            if rows and not old.endswith((b"\r", b"\n")) and len(rows[-1]) < len(COLUMNS):
                raise csv.Error("its last row is not whole")
            at = COLUMNS.index("session_id")
            have = {_test_of(r[at]) for r in rows if len(r) > at} - {""}

        new = []
        if own and _test_of(own["session_id"]) not in have:
            new.append(own)
            have.add(_test_of(own["session_id"]))
        for path in Path(root).glob(f"*/{ROW_FILE}"):
            if _test_of(path.parent.name) in have:              # not opened: the table has this test
                continue
            try:
                new.append(_saved_row(path))
                have.add(_test_of(path.parent.name))
            except (OSError, ValueError, csv.Error) as e:       # one damaged file never stops the others
                # This goes into the console.log of another participant's test: no typed name, and an
                # OSError has the path in its text.
                folder = identity(path.parent.name)["session_id"] or "a folder without a VA test name"
                why = type(e).__name__ if isinstance(e, OSError) else e
                print(f"[VA table] skipped {folder}: {ROW_FILE}: {why}")
        if not new:
            return None
        new.sort(key=lambda r: [r.get(c, "") for c in ("test_date", "test_time", "session_id")])

        out = io.StringIO(newline="")
        writer = csv.writer(out)
        if not old:
            writer.writerow(COLUMNS)
        writer.writerows(_cells(r, COLUMNS) for r in new)
        data = out.getvalue().encode("utf-8")
        if not old:
            data = codecs.BOM_UTF8 + data
        elif not old.endswith((b"\r", b"\n")):
            data = b"\r\n" + data
        with open(table, "ab") as f:
            f.write(data)
    except PermissionError:                     # Excel holds the file it has open
        return TABLE_OPEN
    except csv.Error as e:                      # a row added after an unfinished one could not be read
        return f"{TABLE_FILE} is damaged ({e}); repair it, or rename it and a new one is made"
    except OSError as e:                        # its text can have the path of another test's folder
        return f"{type(e).__name__}: {e.strerror}"
    return None


def record(bundle):
    """Called by the VA test once the recorder has closed its files: va_result.csv in the session
    folder and the same row in the table beside that folder. None, or the line for the result screen.
    Practice mode (no folder) writes nothing. It never raises: the table must not cost a test."""
    saved = False
    try:
        if bundle.folder is None:
            return None
        path = bundle.folder / TRIALS_FILE
        trials, problem = read_trials(path)
        if problem == NOT_OPENED:               # no row at all: the tool can still score this test later
            reason = f"{TRIALS_FILE}: {NOT_OPENED}"
        else:
            _, out = score(path, trials, problem, beside(path, META_FILE))
            out["source"] = "test"
            saved = bundle.write_csv(ROW_FILE, COLUMNS, [_cells(out, COLUMNS)])
            if not saved:                       # it has said why; the row still goes into the table
                bundle.event("va_table_not_updated", reason=f"{ROW_FILE} could not be written")
            reason = update_table(bundle.folder.parent, out)
    except Exception as e:
        reason = f"{type(e).__name__}: {e}"
    if reason is None:
        return None
    print(f"[VA table] not updated: {reason}")
    bundle.event("va_table_not_updated", reason=reason)
    # "close the table" helps only when the next test finds the row in the session folder
    return TABLE_OPEN if saved and reason == TABLE_OPEN else TABLE_NOT_UPDATED
