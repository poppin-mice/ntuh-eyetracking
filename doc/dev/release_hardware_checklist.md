# Pre-release hardware checklist (with Sol glasses)

The automated tests (`python -m pytest`, CI job `pytest`) cover logic only: scoring, the staircase,
calibration maths, file naming. Nothing that needs the Sol glasses, Chronus, a webcam or a display is
tested automatically, so **every release is checked by hand with the glasses on** before the zip is
handed off or the tags are pushed (see the release flow in
[`CLAUDE.md`](../../CLAUDE.md#releasing-scripted-local-release)).

- Run the **built exes** from `dist/` (what goes into the zip), each through its `run_debug.bat` so
  the console stays open. Do not run from source.
- **Build first.** `dist/` is git-ignored and keeps whatever was built last, however old. Run
  `python packaging/release.py` on the commit being released (it empties `dist/`, so move out
  anything you want to keep), then check that each window title shows the version in
  `ntuh/version.py` before doing anything else. A different version means a stale build: stop and
  rebuild. A VA_center_opt build older than 1.1.1, for example, fails at **Connect** with
  `No mapping found for keys: frozenset({...})`.
- Do the checks **in order**: they follow the field workflow (calibration → VA → replayer), and each
  one uses what the one before it produced.
- Use a test code that is not a participant's (below: `t01`), never a name.
- About 35 minutes. Paste the filled-in table at the bottom into the release PR or hand-off note:
  codes only, no face screenshots.

## Setup

- Glasses plugged into the phone, Chronus in the foreground with a live scene preview, phone and PC
  on the same Wi-Fi. Webcam connected.
- Two monitors, as in the clinic: *General → Screen & Viewing → Subject Screen / Examiner Screen*.

## Checks

### 1. Webcam calibration

1. `calibration.exe`: type a name with a space in *Participant code* and press **Start
   calibration**: it must be refused. Then *Participant code* `t01`, Calibration points **9**, on the
   screen the subject is tested on. **Start calibration**, SPACE through the camera preview and the
   guidance screen, look at each target until all are collected, then SPACE to accept the result.

Pass when: the name is refused; the camera preview shows the face and both eyes; every point
completes; on the results screen the green dots sit near the red ones; the "Done" dialog lists two
paths, both `calibration/calibration_profiles/t01_9pt/` and
`VA_center_opt/calibration_profiles/t01_9pt/` hold `svr_x.xml`, and
`calibration/calibration_sessions/t01_9pt_<date>_<time>/` holds `session_meta.json`.

### 2. Short VA with Sol (C2)

1. `VA_center_opt.exe`, *General* tab: Subject Code `t01`, Condition **C2**; Trackers Webcam + Sol
   on, Evaluation Source Sol. *Webcam* tab → Calibration Folder: the `t01_9pt` folder from check 1
   (the folder itself). *Sol Calib* tab: *Sol offset for VA/VF* OFF. *Sol* tab → **Connect**.
2. **Start Test**. Let it run to the result screen (looking away from the target on four trials in
   a row ends it soonest).

Pass when: no error dialog; the examiner dashboard shows the webcam picture and a live **SOL GAZE
QUALITY** percentage; no trial runs longer than Stimulus Duration + Pass Duration; before the result
screen the subject screen shows **Saving videos... Please wait** and both windows stay responsive
(no "Not Responding"); a new `VA_output/VA_t01_c2_sess<N>_<date>_<time>/` holds the files listed in
[`doc/VA_center_opt.md`](../VA_center_opt.md#session-folder), including `session_meta.json`,
`va_result.json` and `trial_quality.csv`; `calib_profiles/` there holds only the webcam model files
(no `*_offset.json`); the three `.mp4` files open in the Windows video player and last about as long
as the test.

Then, on a Chinese (zh-TW) Windows PC with Excel (*1.20.0*, REQ-0077):

1. Double-click `va_result.csv` of that test and `VA_output/VA_results_all_tests.csv`.
2. Keep the table open in Excel and run one more short test (finishing it, not Q). Close Excel.
3. Run one more short test and open the table again.

Pass when: both files open with split columns and readable text (`test_date` shown as `#######` is not a
fault: the column is too narrow, widen it and the date is there); at the end of the test of step 2 the
result screen says **Result table not updated - close VA_results_all_tests.csv**, and the test and its
videos are complete; after step 3 the table holds the rows of all the tests, each once.

### 3. 5-point 2D Sol calibration + C3 accuracy test (auto-advance)

1. *General* tab: Condition **C3** (Subject Code still `t01`). *Sol Calib* tab: Calibration Points
   **5**, Offset Mode **Screen-space**, Point Advance **auto**, then **Start Calibration**. On the
   second point keep looking at the first target's place for about 2 s before moving to the new
   one; look at the other targets normally.
2. *Sol* tab → *Preview Gaze Mapping* → **Accuracy Test** (Accuracy Test Advance **auto**); look at
   each target.

Pass when: the second point does not advance while the gaze stays on the first target's place, and
advances about a second after the gaze reaches the new target; the dialog is "Calibration
Complete" (a warning names any insufficient or missing points: then calibrate again);
`VA_center_opt/calibration_profiles/sol2d/` holds a new profile file; Subject Code and Condition are
locked until the accuracy test ends; a new `accuracy_test/t01_c3_<date>_<time>/` holds
`accuracy_data.csv`, `accuracy_report.json`, `points.csv` and `sol_gaze_data.csv`; in
`accuracy_report.json`, `meta.calib_model_loaded` is `true` and `meta.offset_mode` is `screen`
(`false` means the test ran on raw gaze: that is a C2 result, not C3).

### 4. Drop the Chronus stream mid-test

1. Condition back to **C2**. Start another VA test as in check 2. During a trial, stop the stream
   (switch the phone's Wi-Fi off, or close Chronus). Wait 10 seconds, restore it, wait 10 seconds
   more.
2. Repeat during an accuracy test, between two targets.

Pass when: in the VA test the examiner dashboard's Sol panel turns to a red **NO SIGNAL** within
the quality window; in the accuracy test the red **SCENE VIDEO STALLED** banner appears and the
point waits (auto) while it is shown; neither app freezes or closes, Q still aborts, and the VA
session folder is still written. Write down what happened after the stream came back (recovered by
itself, or needed **Connect** again).

> A PR that changes what the operator sees when the stream is lost (REQ-0028) updates this check in
> the same PR.

### 5. Replayer, and a killed session

1. Start one more short VA test (C2) and, during a trial, end `VA_center_opt.exe` with Task Manager.
2. `replayer.exe` → open the VA session folder from check 2, then the one from check 4, then the
   killed one from step 1, then the accuracy-test folder from check 3.

Pass when: the sessions load without an error; webcam, screen and Sol videos play in sync with the
gaze overlays; the timeline shows the trials and the validity strips; moving the mouse over a
timeline trial and pressing N / B / 1 / 2 / 3 does not crash. The session from check 4 shows the
dropout in the Sol validity strip. The killed session shows **Repairing videos**, then a message
that its videos were repaired, and plays; its folder is unchanged. The accuracy test opens in its
own window and every row of the per-point table says ok.

## Result

| Date | Build (`<app>-vX.Y.Z` ×3) | Checked by | 1 Webcam calib | 2 VA | 3 Sol calib + C3 | 4 Stream drop | 5 Replayer | Notes |
|------|---------------------------|------------|----------------|------|------------------|---------------|------------|-------|
|      |                           |            |                |      |                  |               |            |       |

Any failed check blocks the release: open a task issue in the private QC repo, fix, rebuild and run
the whole checklist again on the new build.
