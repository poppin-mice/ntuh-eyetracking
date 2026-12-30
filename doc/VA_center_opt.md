# VA_center_opt - Visual Acuity Test

A **grating visual acuity (VA)** test with gaze-based responses. It supports Sol glasses eye tracking and webcam gaze estimation.

## Overview

VA_center_opt measures **grating acuity**, not contrast sensitivity. Each trial shows a circular sinusoidal grating on a randomly chosen side of the screen (left or right). The other side shows a uniform disc in the average of the bright and dark colours (grey 128 in Paper Color Mode). The Bright/Dark colours (full white/black by default) set the nominal grating contrast and do not change during the test; the grating is drawn with a slight blur (5x5 Gaussian, sigma 1 px), which lowers the rendered contrast at high cpd (tracker REQ-0037). The staircase changes only the grating's **spatial frequency** (cycles per degree, cpd): it starts at 2 cpd, moves 2 cpd up after a pass and 2 cpd down after a fail, and stays within 2-20 cpd. A trial passes when the gaze of the Evaluation Source stays on the grating's half of the screen for the Pass Duration. Both sources (webcam + Sol glasses) can run together. Gaze data, screen video and webcam video are recorded throughout the test.

> **The result is provisional (since 1.8.0).** The end of a test shows the **threshold in cpd** that the subject actually reached, by the selected *VA Threshold Rule*, with the notice "PROVISIONAL - not for clinical use". The rule and the cpd→VA conversion are not yet agreed with the clinicians (tracker REQ-0025, REQ-0026), so both are settings and every candidate value is saved in `va_result.json`. See [VA result](#va-result-since-180).
>
> **Versions before 1.8.0 reported a different number.** "Final Spatial Freq" was the level the staircase would have shown *next*: after a final PASS that is 2 cpd above anything the subject passed. "Estimated VA Score" was that value divided by 20. Do not compare an old score with a new one directly; `va_result.json` keeps the old value as `legacy`.

## What's new (2026-07-21)

- **Accuracy-test tester view**: the Sol gaze **Accuracy Test** now opens an operator-only monitoring window on the configured **Examiner Screen**, showing a schematic of the subject's screen with the target (red), the subject's **live gaze dot** (green), and the live **target→gaze offset** in px/deg. Watch the dot settle on the target, then press SPACE to record. The dot is shown **only** on the examiner screen (never on the subject's screen, so it cannot be chased). SPACE/Q work regardless of which window has focus. Falls back to the previous single-window behavior with one monitor. See **Sol Calib Tab** below.

## What's new (2026-06-07)

- **Data-quality summary** on the tester screen at the end of a test: per-source **valid %** (100% = all data valid) for Sol (combined / left / right eye) and webcam (face / left / right eye), whole-test and trials-only. Also written to `sol_quality_metrics.json`.
- **Real-time gaze quality** readout during the test (rolling missing-rate).
- **Quality gate** (User & Tracker tab): optionally wait until the enabled trackers have stable valid data (≥ threshold, default 80%, over 3 s) before each trial; otherwise "WAITING FOR STABLE VALID DATA" is shown.
- **Webcam preview guide**: green/red boxes on the face + each eye and a face-oval centering guide with OK / TOO CLOSE / TOO FAR hints; plus a **Verify Gaze** preview (5 targets + live gaze dot). Each Verify Gaze leaves a short record in `verify_gaze/<User Name>_<date>_<time>/` (since 1.14.0): when, which webcam profile (copied), and on how many frames the gaze was on the screen; see [session_bundle.md](session_bundle.md#verify-gaze).
- **Steadier Sol gaze**: the scene→screen homography freezes while the head is still (no per-frame jitter) and self-recovers after a large head tilt. An intermittent native crash during Sol streaming was fixed.
- **Screen recording downscaled to 1080p** on 2K/4K screens (avoids dropped frames); the replayer scales gaze overlays to match.
- Eye labels are the **participant's actual left/right eye**.
- Data is now saved **next to the .exe** (see Output Data).

## Quick Start

1. **Calibrate first** - Run `calibration.exe` to create a user calibration profile (required for webcam tracking)
2. **Launch** - Double-click `VA_center_opt.exe` (or `run_debug.bat` for error output)
3. **Configure** - Enter settings in the GUI
4. **Run** - Click "Start Test" or "Start Practice"

## Settings

### General Tab - User & Tracker

| Setting | Description | Default |
|---------|-------------|---------|
| Subject Code | Participant **code** (e.g. `s01`, `K03`), never a real name. Checked as you type (since 1.13.0): the default format is 1–3 letters and 2–3 digits (`^[A-Za-z]{1,3}\d{2,3}$`, settings key `subject_code_regex`); a space or a non-ASCII letter is always refused. A test cannot start without a valid code. Not remembered between runs | (empty) |
| Condition | `C1` … `C5` (the list of the accuracy test), or empty. Required for *Start Calibration* and the *Accuracy Test*; optional for VA/VF. Not remembered between runs | (empty) |
| Run (第幾次) | Run number of the next VA/VF session, pre-selected: the sessions of the same subject, condition and test today + 1. It is the `sess<N>` of the folder name. Choosing another number is recorded (`repeat_index_manual` event) | computed |
| Collection | Collection label (收測場次, e.g. `20261124_NH`), stored in `session_meta.json`. Kept for the rest of the day | (empty) |
| User Name | **Read-only** since 1.13.0: made from Subject Code and Condition, `s01` + C3 → `s01_c3` (`s01` without a condition). It is part of the output folder names. Since 1.16.0 no Sol offset profile is looked up by it: the accuracy test finds the profile by Subject Code and Condition (see *Sol offset profiles* on the Sol Calib tab), VA/VF apply only a picked one | (empty) |
| Operator Code | Code of the person running the test (e.g. `OT1`), never a real name. Remembered between runs and stored in each session's `session_meta.json` (since 1.7.0) | (empty) |
| Trackers | Enable Webcam and/or Sol Glasses | Webcam: ON, Sol: ON |
| Evaluation Source | Which tracker to use for VA scoring (Webcam or Sol) | Sol |
| VA Threshold Rule | Which threshold the result screen reports (since 1.8.0): `last4_reversal_mean`, `highest_passed` or `legacy_next_level`. See [VA result](#va-result-since-180). The default is a placeholder until the rule is agreed | last4_reversal_mean |
| VA Conversion | Whether a decimal acuity is shown next to the cpd threshold (since 1.8.0): `none`, `cpd_div_30` (30 cpd = 1.0) or `cpd_div_20_legacy` (the old table) | none |
| Show Gaze Marker | Display gaze point on screen during test | ON |

**Lock (since 1.13.0).** *Start Calibration* (Sol Calib tab) locks Subject Code and Condition until the accuracy test of that condition is **completed**; an aborted test keeps the lock, because it is run again. The red note next to the User Name says so. **Unlock** ends the lock early (for example the wrong subject was entered); it asks first and is recorded (`identity_unlocked` event). The lock is not kept when the program is closed.

**Picking the condition twice.** The accuracy test's start dialog still asks for the condition, and it must be the Condition of the General tab; otherwise the dialog says so and does not start.

**Negative Sample Collection Mode** (General tab, under the quality gate) — **off by default**,
VA only. "Collect negative samples: *N*" asks the session for *N* negative ("non-target
fixation") samples. A normal trial the subject **fails** is already one, so real FAILs count
toward *N*; the rest are filled with **catch trials**. A catch trial renders the target grating
far too fine for anyone to resolve, so the target circle and the uniform baseline circle look
identical and the subject has no target to find: the gaze recorded between that trial's
timestamps is a negative sample. It looks, feels and scores exactly like a normal trial to the
subject, but **never touches the staircase or the VA score** — it only appears in
`trial_events.csv` with `trial_type=catch`, which is what the ML pipeline uses to label
`webcam_gaze_data.csv` and the video frames.

Catch trials are placed one trial at a time so the subject cannot learn a pattern:
trials 1 and 2 are always normal; a failed normal trial is always followed by a normal trial;
otherwise the next trial is a catch trial with a probability that tracks how many are still
owed versus how many normal trials the staircase still needs (a random shuffle of the remaining
catch trials among the remaining slots). Catch trials therefore spread over the whole test, can
occasionally come back to back, and for a subject who keeps passing always fit before the
staircase ends. A subject who keeps failing gets few or no catch trials — their fails are the
negatives. Only what is still owed when the staircase finishes early is forced in before the
test ends. Suggested *N*: 6 for adults, 3–4 for young children (a session gains ~7 s per catch
trial).

The catch frequency is derived, not configured: it is the highest the display can render without
aliasing (0.4 cycles/px, safely under the 0.5 Nyquist limit), i.e.
`0.4 x screen_width_px / screen_FOV_deg`. Push past Nyquist and the grating folds back into a
coarse moire that is *more* visible, which would defeat the purpose.

> **Requires a fine enough display.** If that derived frequency is not above the 20 cpd staircase
> ceiling, a "catch" trial would just be an ordinary hard trial, so the mode **refuses to run** and
> says so on the console. With the default geometry (53 cm wide screen, 60 cm away) that rules out
> 1080p (16.1 cpd); 2560 px wide gives 21.5 cpd and 4K gives 32.2 cpd. A 4K screen 59.5 cm wide at
> 60 cm gives 29.1 cpd. A longer viewing distance or a narrower screen raises it.

**Font** (bottom bar, next to the Start buttons): text size of this settings window. It
applies as you change it and is remembered between runs. The default is picked from the
screen height; raise it if the settings text is small on a high-resolution clinic monitor.
The tabs scroll, so a larger font never pushes controls out of reach.

### General Tab - Stimulus

| Setting | Description | Default |
|---------|-------------|---------|
| Stimulus Duration (s) | How long each grating is displayed | 5.0 |
| Pass Duration (s) | Time of valid gaze on the target's side that counts as a "pass" (see [Pass rule](#pass-rule)) | 2.0 |
| Max Gaze Age (s) | A gaze sample older than this does not count toward the Pass Duration (since 1.10.0). Default to be confirmed | 0.2 |
| Blink Grace (s) | How long the hold survives without valid gaze: shorter gaps pause the timer, longer ones start the hold over (since 1.10.0). Default to be confirmed | 0.3 |
| Blank Duration (s) | Duration of blank screen between stimulus and response | 1.0 |
| Circle Radius (px) | Radius of the circular grating stimulus. With Sol enabled it is reduced automatically to keep clear of the ArUco markers and the screen edges | 400 |
| Rotate Stimulus | Enable rotation of the grating | OFF |
| Speed (deg/s) | Rotation speed | 60.0 |

#### Pass rule

A trial is a PASS when the gaze stays on the target's side of the screen for the Pass Duration.
**Since 1.10.0 only valid, fresh gaze counts** (rule version 2). The rule is checked once per
rendered frame against the newest gaze sample:

| The newest sample | Effect on the hold |
|-------------------|--------------------|
| Valid, on the target's side, at most *Max Gaze Age* old | The time counts |
| Valid and fresh, but on the other side or off the screen | The hold starts over at once |
| Invalid, older than *Max Gaze Age*, or none | The timer pauses. Once *Blink Grace* has passed since the last sample that counted, the hold starts over |

Both thresholds are measured from the sample, not from the frame: the time between two frames
counts only as far as the last sample is not older than *Max Gaze Age*, and a sample that comes
*Blink Grace* or more after the last one that counted begins a new hold. Keep both longer than one
frame of the test (0.03 to 0.06 s).

A Sol sample is valid when the glasses report the combined gaze valid, at least one eye is seen
(not both eyes `NO_EYE`) and the sample could be mapped to the screen in that frame. The gaze marker
still shows the last mapped point, also an old one; the marker is not what the rule uses.

With the webcam as Evaluation Source the same rule applies, and a frame without a webcam gaze is
"no gaze". **The webcam gives a gaze point in every frame, also while the eyes are closed**, so
with the webcam the rule cannot tell closed eyes from looking at the target.

A trial ends as FAIL when the Stimulus Duration is over and no hold is in progress. A hold in
progress then gets at most one Pass Duration more, so a trial never runs longer than Stimulus
Duration + Pass Duration; a hold still open then is a FAIL (*1.19.2*; in 1.10.0 - 1.19.1 a hold that
kept pausing on alternating valid and invalid samples could keep a trial open without limit).

> **Versions before 1.10.0 passed trials this rule does not.** They took the last mapped gaze point
> every frame, whether or not the sample was valid, and kept using it when no new sample arrived, so
> a frozen point on the target's side counted as looking at the target. Results from before and
> after 1.10.0 are therefore not directly comparable; `trial_quality.csv` says which rule a session
> ran with. The defaults 0.2 s and 0.3 s are the suggestion of the 2026-09-18 audit and are still to
> be confirmed (tracker REQ-0027).

### General Tab - Colors & Display

| Setting | Description | Default |
|---------|-------------|---------|
| Bright Color | Bright bars of the grating (R,G,B) | 255,255,255 |
| Dark Color | Dark bars of the grating (R,G,B) | 0,0,0 |
| Background Color | Screen background color (R,G,B) | 0,0,0 |
| Paper Color Mode | Gray background with black/white grating and white border | OFF |

### General Tab - Screen & Viewing

| Setting | Description | Default |
|---------|-------------|---------|
| Examiner Screen | Operator-only monitor. When it differs from the Subject Screen, the examiner views open there. **Disabled with a single display**, where no examiner view opens at all | 1 (secondary) |
| Subject Screen | Monitor the subject sees (stimuli, calibration targets) | 0 (primary) |
| Screen Width (cm) | Physical width of the display monitor. Measure it: the grating cpd is computed from it | 53.0 |
| Viewing Distance (cm) | Distance from the participant's eyes to the screen. Measure it: the grating cpd is computed from it | 60 |

> **Note:** Subject Screen and Examiner Screen (formerly *Test Screen* / *Tester Screen*) used to live on the *Sol Calib* tab under *Display Settings*. They moved here because every flow uses them — the VA/VF test, Sol calibration and the accuracy test — not just Sol calibration. Saved settings carry over unchanged.

### General Tab - Inter-trial

| Setting | Description | Default |
|---------|-------------|---------|
| Image | Optional image displayed between trials | (none) |
| Image Duration (s) | How long the inter-trial image is shown | 1.5 |
| Background Hold (s) | Duration of blank background after inter-trial image | 1.0 |

### Webcam Tab

| Setting | Description | Default |
|---------|-------------|---------|
| Calibration Folder (webcam only) | The webcam profile folder to use: select the participant's own `<code>_<points>pt` folder. The profile is **not** picked by User Name. Since 1.16.0 it is used for the webcam model only, not for the Sol offset profiles | calibration_profiles/ (holds no profile itself, see note) |
| Select Camera | Webcam device index | 0 |

> **Note:** Profiles live in the `calibration_profiles/` folder **next to `VA_center_opt.exe`**. `calibration.exe` copies each finished profile here automatically (as well as to its own `calibration/calibration_profiles/`); if the two app folders are not side by side, copy the `<code>_<points>pt` folder here by hand. Then select that `<code>_<points>pt` folder itself as the Calibration Folder: a parent folder such as `calibration_profiles/` holds no profile. A default `anonymous_9pt` profile is included.
>
> **No webcam model in the folder (since 1.16.0, tracker REQ-0041).** If the selected folder holds no webcam profile (no `svr_x.xml`), *Start* (and *Preview Webcam Gaze*) asks: **Yes** = use the default model `anonymous_9pt`, **No** = pick a model folder, **Cancel** = do not start (run the webcam calibration first). The folder chosen becomes the Calibration Folder setting. The answer is logged (`webcam_model_choice` event) and a VA/VF session stores it in `session_meta.json` -> `config.webcam_model_choice`; its webcam profile entry shows which folder was used. Before 1.16.0, *Start* switched to `anonymous_9pt` without a warning and kept that setting.
>
> **The Sol offset profiles are no longer in this folder (since 1.16.0).** They are in `calibration_profiles/sol2d/` next to the program, whatever this setting is (see *Sol offset profiles* on the Sol Calib tab). Before 1.16.0 Sol calibration saved `<User Name>_sol_2d_offset.json` into the current Calibration Folder, so changing this folder (or the automatic switch above) lost the profile.

### Sol Tab

| Setting | Description | Default |
|---------|-------------|---------|
| IP / Port | Sol glasses network address | 192.168.1.100 : 8080 |
| Markers (HxV) | ArUco marker grid layout | 8 x 5 |
| Pattern Size (px) | Size of each ArUco marker on screen | 200 |
| Dict | ArUco dictionary type | DICT_4X4_250 |
| Gaze Method | 2D (homography) only. The 3D method and its offset calibration were removed in 1.15.0 (tracker REQ-0034); a saved `3D` setting is read as 2D, with a console notice | 2D |
| Pose Smooth / Gaze Smooth | Smoothing factors (0-1, higher = more smooth) | 1 / 1 |
| Sol built-in calibration done | Tick it after the Sol built-in calibration (Chronus, lighthouse mode) was done for this subject; untick it for the next subject. The program cannot read this from the glasses, so the tick and its time are what every session records (since 1.9.0). Not remembered between runs | OFF |
| Chronus participant code | The participant code used in the Chronus app. Remembered between runs and stored in every session (since 1.9.0) | (empty) |

> **Note:** Before running experiments, the tester should test different ArUco marker counts (HxV) and pattern sizes on the target screen to ensure markers do not overlap each other or the stimulus area. Choosing the right combination for the specific screen size is important for achieving the best gaze tracking accuracy.

### Sol Calib Tab

Offset calibration for Sol glasses. Corrects systematic gaze offset when the Sol built-in calibration is inaccurate.

| Setting | Description | Default |
|---------|-------------|---------|
| Target Image | *1.19.0.* Fixation target of the calibration: a picture (PNG, JPG) or an animated GIF (plays at its own speed), its centre on the point; empty = the accuracy-test ring. Any file can be chosen with *Browse...*. A file that is missing or cannot be read falls back to the ring (event `target_image_missing` / `target_image_unreadable`) | stimulus_images/ball.jpg |
| Target Size (deg) | *1.19.0*, replaces *Target Size (px)* (a saved px value is ignored). Longest edge of the picture in degrees of visual angle at the set viewing distance and screen width, so it is the same on every screen; also the accuracy test's picture. 2.5 deg is about 95 px on a 1920 px, 53 cm screen at 60 cm. The ring keeps its size | 2.5 |
| Centre dot | *1.19.0.* A small red dot on the centre of a picture (calibration and accuracy test) | OFF |
| Calibration Points | Number of calibration positions: 1, 3, 5 or 9 (1 point applies a constant offset; 3 or more use IDW interpolation) | 5 |
| Collect per Point (s) | *1.17.0.* How long each point collects after SPACE (at least 30 rendered frames) | 3.0 |
| Point Estimate | *1.17.0.* `steadiest_1s_median`: the median of the steadiest second of valid gaze within the collection; a point without one is not accepted ("NOT STEADY ... press SPACE again"). `legacy_30frame_mean`: the mean of the first 30 frames, the estimate before 1.17.0 | steadiest_1s_median |
| Point Advance | *1.18.0.* `auto`: each point starts as soon as the homography is good and ends by itself (see *Auto-advance* below); `space`: SPACE starts a point, which then collects *Collect per Point* and uses *Point Estimate* (the 1.17.0 behaviour) | auto |
| Stable per Point (s) | *1.18.0.* Auto-advance, calibration **and** accuracy test: how long the gaze must be stable before the next point | 1.0 |
| Max per Point (s) | *1.18.0.* Auto-advance: usable time after which a point without enough stable gaze is marked *insufficient* and the next point follows | 5.0 |
| Stable Spread (deg) | *1.18.0.* Auto-advance: 90 % of the valid gaze samples of that second must lie within this angle of their median | 1.5 |

**Auto-advance** (*1.18.0*, default for the calibration and the accuracy test). The program decides when a point has enough stable data (`ntuh/sol/stability.py`, `Dwell`):

- It looks at every Sol sample once (a repeated old value never counts), mapped to the screen through the homography (`raw_screen`, before any offset). *Stable* = the samples of the last *Stable per Point* seconds are valid (gaze_2d valid, both eyes open), at least half of that second is valid (a blink is allowed), and 90 % of the valid ones lie within *Stable Spread* of their median (degrees at the set viewing distance and screen width).
- As soon as a stable second has arrived, the next point follows. If *Max per Point* seconds pass first, the point is marked **insufficient** and the next point follows. Only time with a usable homography counts (accuracy test: `LIVE` only since *1.19.2*, it was `LIVE`/`CACHED`; calibration: the quality check passed and the scene video runs); while it is not usable the point waits (`(paused)` on the examiner view) and the stable second starts again. A stretch of more than 0.5 s without any Sol sample (a dropout) also starts the stable second again and adds no time (*1.19.2*).
- *1.19.2.* **The subject must have left the previous point.** A stable second counts only when its median lies at least half the distance between the previous and the current target away from where the gaze was stable on the previous point (both in `raw_screen`, so a constant gaze error cancels out). Before, a subject who kept looking at the previous target for about a second advanced the point there, and the calibration trained that point on the wrong target. The refused seconds are counted in the point's event (`not_moved`). An insufficient point whose steadiest second is still on the previous point gets no result. The first point has no check.
- **R** redoes the current point, **S** skips it. Q / ESC abort as before. SPACE does nothing in auto.
- The examiner view shows `AUTO <time>/<max> s  spread <now>/<threshold> deg` and a bar under the status line (green while the last second is within the threshold). The subject screen shows nothing new (in the accuracy test the target no longer turns red, as there is no "collecting" moment).
- Calibration: the point is the median gaze_2d of the valid samples of the stable second (`estimator` `stable_dwell_median`). An insufficient point uses the steadiest valid second of the point instead (smallest 2-D MAD on the screen; `insufficient` = 1); a point without any valid second (or skipped with S) is not used for training and has a `calib_points.csv` row with empty model columns.
- Accuracy test: see the `points.csv` notes below. The result dialog and `accuracy_report.json` still show the 30-frame headline.

**Accuracy Test** (button in *Preview Gaze Mapping*): measures Sol gaze accuracy + precision before and after the loaded 2D offset, over concentric-ring + corner targets, and saves a CSV/JSON report plus heatmap/by-angle PNGs under `accuracy_test/`. The subject fixates each target; with *Accuracy Test Advance* `auto` (*1.18.0*, the default, next to the button) the next target follows by itself (*Auto-advance* above; R redo, S skip), with `space` the operator presses **SPACE** as before (ESC/Q aborts). *Accuracy Target Image* (*1.19.0*, below the button): empty (default) = the ring as before; a PNG, JPG or GIF is drawn like the calibration target (*Target Size (deg)*, *Centre dot*). A picture does not turn red while collecting under `space`.

**`points.csv` under auto-advance (1.18.0).** The headline columns (`raw_x` … `n_samples`, also in `accuracy_data.csv`, `accuracy_report.json` and the result dialog) are the legacy estimate: the mean of the **last 30** render-frame samples before the point ended (under SPACE: the first 30 after SPACE, unchanged). They stay comparable with 2026-09-18 and recomputable (`tools/check_accuracy_replay.py` R3). The result from the stable data only is in the existing median columns, now computed over the stable second (insufficient: the steadiest second): `raw/corr_valid_median_x/y`, `err_raw/corr_valid_median_deg`, with `n_sdk_samples` / `n_sdk_valid` / `h_state_mix` of that second. New at the end: `dwell_s` (usable time spent on the point), `n_stable` (valid samples of the stable second; 0 when insufficient), `insufficient` (1/0), `threshold_deg`. Under SPACE the four are empty.

**Condition and our calibration (since 1.6.0).** The Accuracy Test opens with a start dialog in which the operator must pick the **Condition** (C1–C5; there is no default). The condition decides whether our offset profile (the one found for the subject and condition, see *Sol offset profiles* below; before 1.16.0 `<User Name>_sol_2d_offset.json` in the Calibration Folder) is used:

| Condition | Our calibration | What happens |
|-----------|-----------------|--------------|
| C1 practice, C2 no calibration, C4 Sol built-in | must **not** be applied | A profile found for the subject and condition is ignored (not deleted); the console says so. Nothing has to be cleared before these conditions (since 1.16.1 *Clear Offset* is no longer in the normal flow, see *Delete profile...* below). |
| C3 our calibration, C5 both | **required** | With a profile: it is applied. Without one: the test does **not** start. |

- **C3/C5 without a profile** shows an error dialog with the file that was looked for. *No* goes back, so the 5-point calibration can be run for this subject and condition. *Yes* continues **without** our calibration; it then asks for the operator code (a code, not a name) as confirmation, and the choice, the code and the time are written to the report.
- The start dialog shows the status once a condition is picked: `校正檔：已載入（file, time, points）` in green, or `校正檔：未載入` in grey (the condition does not use it) or red (C3/C5 and no profile).
- During the test the examiner view carries a banner with a status dot: green `OUR CALIB: LOADED <file> <n> pts <time>`, or grey `OUR CALIB: NOT LOADED (...)`. The bar at the bottom of the subject screen shows `Our calib: ON` / `OFF`, which is what a single-monitor setup has.
- The result dialog repeats the status. It is a **warning** dialog when a C3/C5 test ran without our calibration, or when a profile was loaded but corrected and raw gaze are identical on every point.
- The report folder name carries the condition: `accuracy_test/<User Name>_<YYYYMMDD_HHMMSS>/`, for example `s01_c3_20261122_100305`, where the User Name is made of Subject Code and Condition (since 1.13.0; 1.6.0–1.12.x: `<User Name as typed>_<condition>_<YYYYMMDD_HHMMSS>`, which gave `s01_c3_c3_...` for a User Name typed with its condition; before 1.6.0: `<User Name>_<YYYYMMDD_HHMMSS>`). Existing folders are not renamed.
- `accuracy_report.json` → `meta` keeps its ten keys (`user`, `timestamp`, `screen_w`, `screen_h`, `view_dist_cm`, `screen_width_cm`, `n_points`, `calib_model_loaded`, `offset_mode`, `aborted`) and gains five:

  | Key | Meaning |
  |-----|---------|
  | `condition_code` | `C1` … `C5`, as picked in the start dialog |
  | `our_calibration_expected` | `true` for C3 and C5 |
  | `profile_path` | The profile file found for the subject and condition (since 1.16.0; before, the file the User Name maps to), relative to the program folder when it is inside it. When none was found it is the pattern looked for, `calibration_profiles/sol2d/<User Name>_*.json`. It was loaded only if `calib_model_loaded` is `true` |
  | `profile_calibration_timestamp` | Calibration time stored in the profile; `null` unless the profile was applied |
  | `gate` | `{status, message, condition, operator_code, time}`. `status` is `ok` (applied), `not_applied_by_condition` (C1/C2/C4) or `no_calib_by_operator` (C3/C5 run without it by the operator's choice; `operator_code` and `time` are set) |

**Sol offset for VA/VF (since 1.11.0, tracker REQ-0031).** VA and VF **no longer apply our offset by
User Name**: before 1.11.0 they applied `<User Name>_sol_2d_offset.json` (2D gaze) or
`<User Name>_sol_offset.json` (3D gaze) whenever the file existed, and nothing in the output said so.
Now nothing is applied unless the operator picks a profile in the group *Sol offset for VA/VF* on this tab:

- **OFF** (the default, and after every program start): VA/VF use the Sol gaze without our offset.
- **Select profile...**: pick a profile directly in `calibration_profiles/sol2d/` (since 1.16.0), or a legacy
  `*_sol_2d_offset.json` directly in `calibration_profiles/` (marked `LEGACY`). Before 1.16.0: a
  `*_sol_2d_offset.json` in the Calibration Folder. The group then
  shows the file, the user name it was made under, the number of points and the calibration time. A
  profile not made today asks for a confirm. The pick is not remembered when the program closes.
- The profile is applied in 2D, the only gaze method (since 1.15.0; from 1.11.0 to 1.14.x a picked
  profile was recorded but not applied when *Gaze Method* was 3D). No 3D angular offset is applied in
  VA/VF any more.
- During the test the examiner view (Examiner Screen) has a strip under its panels with a status dot:
  green `OUR CALIB: APPLIED <file> user <name> <n> pts <time>`, or grey `OUR CALIB: NOT APPLIED (...)`.
- The pick stays when the User Name changes. *Start* asks for a confirm when the picked profile was made
  for another subject (the previous subject's); *No* does not start. Since 1.16.0 only the Subject Code is
  compared, so a profile of another condition of the same subject is applied without a question (before,
  the whole User Name was compared).
- A picked file that can no longer be read stops the test before it starts, with an error dialog.
- The session records the choice: `session_meta.json` → `our_calibration.expected` (a profile was picked),
  `gaze_method`, the profile entry with its sha256 and the copy `calib_profile_snapshot.json`, and the
  event `profile_selected` in `events.csv` ([session_bundle.md](session_bundle.md)).

**Calibration NOT saved.** When *Start Calibration* finishes but the profile file cannot be written (for example a read-only `calibration_profiles/sol2d/`), an error dialog **Calibration NOT saved / 校正未存檔** shows the path instead of *Calibration Complete*. The calibration is kept in memory, so an accuracy test run next under the same User Name still uses it (the status then reads `NOT SAVED (in memory)`); it is lost when the program closes.

- The accuracy test and the gaze preview both run on the subject screen set at *General → Screen & Viewing → **Subject Screen***, and the operator's monitoring screen is *General → Screen & Viewing → Examiner Screen*. When these are two different monitors, an **examiner view** opens on the Examiner Screen showing the subject's **live front (scene) camera** from the Sol glasses, with the offset-corrected gaze (green dot) and the raw gaze (gray) drawn on top in camera space, plus live **accuracy and precision** in px and deg. The target itself is not redrawn — you see the real one on the subject's screen in the video — and a yellow line runs from the gaze marker to it. Confirm the gaze dot is on the target, then press SPACE.
- The camera picture appears as soon as frames arrive; the target and corrected-gaze markers need a valid homography, so until the ArUco markers are found you see the video with the raw gaze only and a "no homography yet" note.
- The examiner view is shown only on the Examiner Screen; the subject never sees a gaze dot (so they cannot chase it and bias the measurement). With a single monitor the test runs as before, without a tester window.
- **The accuracy-test folder keeps every sample** (since 1.12.0): `sol_gaze_data.csv` (every Sol sample, about 120 per second, with the raw and corrected screen position), `homography_log.csv`, `targets.csv`, `points.csv` (the `accuracy_data.csv` columns plus collect window, sample counts and medians over all and over valid samples only) and `trial_events.csv` (one row per point). `accuracy_report.json`, `accuracy_data.csv` and the PNGs are unchanged; `meta` gains `session_id`. The headline numbers are still the mean of 30 render-frame samples. See [session_bundle.md](session_bundle.md#bundle-v2-replayable).
- **Every 2D offset calibration run leaves a folder** `calibration_sessions/<User Name>_<date>_<time>/` (since 1.9.0) with the statistics of each calibration point (`calib_points.csv`), a copy of the profile it saved and whether the save worked; see [session_bundle.md](session_bundle.md). Since 1.17.0 (bundle v2) it also keeps every Sol sample (`sol_gaze_data.csv`) and every homography (`homography_log.csv`), and `calib_points.csv` gains, at the end, the collect window, the sample counts, the estimator and its chosen window.
- **If the scene video stalls**, the header switches to `Homography: STALE` and a red **SCENE VIDEO STALLED &lt;age&gt;** banner appears over the picture. The gaze stream is independent of the video, so gaze keeps moving — but the head pose (homography) every measurement is mapped through is frozen at the last decoded frame, so **SPACE is refused while stale**, and a point that goes stale mid-collection is discarded and must be repeated. (Under auto-advance the point is not discarded: it waits until the video recovers, and the stable second starts again.) Wait for the banner to clear; the console logs when the stream stalls and recovers. This also applies on a single monitor, where there is no tester view to look at.

**Sol offset profiles (since 1.16.0, tracker REQ-0041 / REQ-0042).**

- **One new file per calibration, never overwritten**: `calibration_profiles/sol2d/<calib_session_id>.json`
  next to the program, where `calib_session_id` is the name of the run's folder in `calibration_sessions/`
  (for example `s01_c3_20261124_101500.json`). The Webcam tab's Calibration Folder does not move it.
  Before 1.16.0 a calibration overwrote `<User Name>_sol_2d_offset.json` in the Calibration Folder.
- Besides the model and the fields of the old file, a profile holds `calib_session_id`, `subject_code`,
  `condition_code`, `app_version`, `build_id` and `per_point`: the `calib_points.csv` rows of the run
  (n, SD, leave-one-out errors ...). Every session that uses a profile records its sha256.
- **Which profile the accuracy test uses** (and the status on this tab, the gaze preview and *Delete profile...*):
  the newest profile of the same Subject Code and Condition made **after the subject's previous test session
  in another condition** (VA, VF or accuracy test). A retake of the same condition still finds the profile;
  a profile from an earlier condition or an earlier visit does not. A profile not made today asks for a
  confirm (*No* goes back; the answer is logged as `profile_not_today`).
- **Legacy profiles** `<User Name>_sol_2d_offset.json` directly in `calibration_profiles/` are still read
  (their subject and condition come from the User Name), never written or deleted. They are marked
  `legacy_profile: true` in `session_meta.json` and `LEGACY` / `舊格式` in the dialogs. Legacy files in other
  folders (for example inside `anonymous_9pt/`) are not looked at.
- **Delete profile... / 刪除校正檔…** (since 1.16.1, tracker REQ-0033; it replaces the *Clear Offset* button)
  sits in the group *Advanced / 進階* at the bottom of the Sol Calib tab. It is **not** a routine step: the
  condition already decides whether our calibration is applied. It takes the profile currently found for the
  subject and condition, asks for a confirm that names the subject, the condition and the file, and then
  **moves** the file to `calibration_profiles/sol2d/_deleted/` (nothing is deleted; a name already there gets a
  time suffix). A moved profile is no longer found, and the VA/VF picker refuses it. The dialog after the move
  says which profile is found now (an older one of the same subject and condition, or none). When that file was
  picked in *Sol offset for VA/VF*, the pick is set back to OFF. With no profile the message is
  `沒有校正檔可刪除 / No profile to delete`; a legacy profile is never moved; the button is disabled while
  Subject Code and Condition are locked after *Start Calibration* (until that condition's accuracy test is
  completed). Before 1.16.1 *Clear Offset* deleted the file without asking (1.16.0: the profile found; before:
  `<User Name>_sol_2d_offset.json`) and said "cleared" also when there was nothing to delete.

### Recording Tab

| Setting | Description | Default |
|---------|-------------|---------|
| Resolution | Recording resolution (Original, 1920x1080, 1280x720) | Original |
| Record Webcam Data | Record webcam video + gaze data | ON |
| Record Sol Data | Record Sol glasses gaze data | ON |
| Export Raw Sol Video | Save raw Sol camera video | ON |

## Keyboard Controls During Test

| Key | Action |
|-----|--------|
| ESC | Abort the test and return to settings |
| Shift + Q | Abort the test (click the test window first) |

## Output Data

Experiment data is saved to `VA_output/` (VF: `VF_output/`) **next to `VA_center_opt.exe`**, also when the program is started from a shortcut or another folder (since 1.13.0; before, these two folders and the `va_crash_log.txt` / `vf_crash_log.txt` / `va_trial_crash_log.txt` files went to the folder the program was started from). Run from source, the program folder is the folder of `VA_center_opt.py`, or the folder in the environment variable `NTUH_APP_DIR`.

### Session Folder

Each session creates a timestamped folder:

```
VA_output/
  VA_results_all_tests.csv                    - One row per VA test, for Excel (since 1.20.0)
  VA_{User Name}_sess{run}_{date}_{time}/     - run = Run (第幾次); always sess1 before 1.13.0
    webcam_gaze_data.csv        - Webcam gaze coordinates per frame
    sol_gaze_data.csv           - Sol gaze coordinates per frame
    webcam_video.mp4            - Webcam recording
    screen_record.mp4           - Screen recording
    sol_video.mp4               - Sol camera recording (if enabled)
    webcam_video_timestamp.csv  - Frame timestamps for webcam video
    screen_video_timestamp.csv  - Frame timestamps for screen video
    sol_video_timestamp.csv     - Frame timestamps for Sol video
    sol_quality_metrics.json    - Per-source validity % (whole test + trials)
    webcam_quality.csv          - Per-frame webcam face/eye validity
    screen_meta.json            - Capture vs recorded screen resolution
    trial_events.csv            - Per-trial start/end, CPD, side, result, trial_type (normal/catch)
    trial_quality.csv           - Per-trial quality of the gaze the pass rule saw (since 1.10.0)
    va_result.json              - The result: threshold by every rule, reversals, stop reason (since 1.8.0)
    va_result.csv               - The test's row of the VA result table, for Excel (since 1.20.0)
    session_meta.json           - Program version, settings, identity, start/end, status (since 1.7.0)
    events.csv                  - Operator and program events (since 1.7.0)
    console.log                 - What the program printed during the session (since 1.7.0)
    crash_log.txt               - Only after an exception (since 1.7.0)
    calib_profile_snapshot.json - Copy of the Sol offset profile the test applied, if one loaded (since 1.9.0)
    calib_profiles/             - Copies of the other calibration profiles it loaded (since 1.9.0)
    review_labels.json          - Created later by replayer (review labels)
```

A VF session folder holds `vf_result.json` instead of `va_result.json` and no `va_result.csv`.

> **Session record (since 1.7.0).** `session_meta.json`, `events.csv` and `console.log` are written
> into every VA, VF and accuracy-test folder; [session_bundle.md](session_bundle.md) describes them.
> Everything the program prints is also kept in `logs/console_<date>_<time>.log` next to the exe.
> The accuracy-test folder (`accuracy_test/<User Name>_<date>_<time>/`) is now created when the test
> starts and named after the start time, and a test aborted before its first point leaves a folder too.
>
> **Since 1.9.0** the record also says which calibration profiles the test looked for and whether each
> was loaded (with a copy of every loaded profile), whether the Sol built-in calibration was confirmed,
> and the final result of a VF or accuracy test (`vf_result.json`, and `result` in
> `accuracy_report.json` → `meta`; its existing keys are unchanged). `va_result.json` is from 1.8.0.

> The screen video may be downscaled (e.g. 4K → 1080p); `screen_meta.json` records the
> original screen resolution so the replayer can align the gaze overlays.

> **Videos (since 1.19.1).** The three videos are finished when the last trial ends, before the result
> (VA) or summary (VF) screen appears, and also when the test is stopped with Q or ends with an error.
> Finishing waits until every frame is written; with a backlog the console shows `[Recorder] Saving
> videos: ... Do not close the program.` and then one line per video with the frames written and
> dropped. Each video has one timestamp row per frame; the timestamp CSVs are written to disk about
> once a second. A video left unplayable by a killed program can be recovered: see
> [session_bundle.md](session_bundle.md#unfinished-videos).

### Results CSV

Trial-by-trial VA results live in the session's `trial_events.csv` (CPD, side, pass/fail,
timestamps and `trial_type`).

`trial_quality.csv` (since 1.10.0) has one row for each row of `trial_events.csv`, with the same
`trial_number`. `trial_events.csv` itself is unchanged.

| Column | Meaning |
|--------|---------|
| `n_sol_samples` | Sol gaze samples received during the trial |
| `valid_fraction_trial` | Fraction of them that were valid (combined gaze valid and not both eyes `NO_EYE`) |
| `valid_fraction_final_window` | The same over the last Pass Duration of the trial: the stretch a PASS was decided on |
| `hold_start_s` | Seconds into the trial at which the hold that passed began; empty for a FAIL |
| `max_sample_age_ms` | The longest the trial went without a new Sol sample |
| `n_gaps_gt_300ms` | Stretches longer than 0.3 s without a valid Sol sample |
| `pass_rule_version` | `2`: the [pass rule](#pass-rule) above. Sessions without this file ran with the old rule |

The two fractions are empty when no Sol sample arrived (Sol off).

Recorded sessions can be run through the current rule to see which trials would change:
`python tools/replay_va_hold.py <folder of VA session folders>`. It only reads the folders, and it
is approximate for sessions recorded before 1.10.0 (the tool explains why).

Gaze data is recorded continuously during all phases (stimulus, feedback, inter-trial).

### VA result (since 1.8.0)

The staircase stops after 4 reversals, after 4 FAILs in a row, or when the next level would be 20 cpd (the top of the range) and the run has had 3 passes in a row. A *reversal* is the level of a trial whose outcome differs from the previous trial's. Catch trials are not part of the staircase and never enter the result.

The result screen shows, top to bottom:

1. `Threshold: <x> cpd` by the selected rule, or `Not measurable (<= 2 cpd floor)`.
2. `Rule: ...`, the rule that produced the value.
3. `Decimal VA: <y> (<convention>)`, only when *VA Conversion* is not `none`.
4. `PROVISIONAL - not for clinical use`.

| VA Threshold Rule | Value reported |
|-------------------|----------------|
| `last4_reversal_mean` | Mean of the last 4 reversal levels |
| `highest_passed` | Highest level with a PASS. Never a level the subject did not pass |
| `legacy_next_level` | The level the staircase would show next: what versions before 1.8.0 reported |

Special cases, the same for every rule:

- **Fewer than 4 reversals** (the subject passed every level shown, or failed 4 times in a row above 2 cpd): the mean does not exist, so the highest level passed is reported and the rule line says so. When every level shown was passed, the value is a lower bound and is written `>= 18.00 cpd`.
- **4 FAILs in a row ending at 2 cpd**: `Not measurable (<= 2 cpd floor)`. No number is shown. Earlier versions showed 0.1 here, which looked like a measured score.
- **Stopped with Q**: no result screen; `va_result.json` is written with `staircase_finished: false`.

`va_result.json` is written for every test except practice mode:

| Field | Meaning |
|-------|---------|
| `provisional` | Always `true` until the rule and conversion are agreed |
| `app_version` | VA_center_opt version that scored the run |
| `threshold_rule`, `threshold_rule_used` | The rule selected, and the rule that gave the value (they differ when there were fewer than 4 reversals) |
| `threshold_cpd` | The reported threshold; `null` when not measurable |
| `measurable`, `not_measurable_reason` | `floor`, `not_finished` or `nothing_passed` when not measurable |
| `floor`, `ceiling` | Ended on 4 FAILs at 2 cpd / passed every level shown (`threshold_cpd` is then a lower bound) |
| `staircase_finished`, `stop_reason` | `four_reversals`, `max_streak`, `four_consecutive_fails`, or `null` when stopped with Q |
| `rules` | `last4_reversal_mean_cpd`, `highest_passed_cpd`, `legacy_next_level_cpd`: all three, whichever is selected |
| `reversals` | The reversal levels in order |
| `trials` | Every trial: `trial`, `cpd`, `result` (PASS / FAIL), `trial_type` (normal / catch) |
| `n_trials`, `n_normal_trials` | Counts with and without catch trials |
| `conversion`, `decimal_va` | The conversion selected and its value (`null` for `none`) |
| `conversions` | The threshold under both conventions: `cpd_div_30`, `cpd_div_20_legacy` |
| `legacy` | `next_level_cpd` and `va_score`: what versions before 1.8.0 displayed, for comparison with scores already written down |
| `staircase` | `start`, `step`, `minv`, `maxv` in cpd |

### VA result table

One table with one row per VA test, to open in Excel (UTF-8 with BOM, comma, ASCII content).

**Written by the test (since 1.20.0).** Every VA test, also one stopped with Q, but not practice mode, writes:

| File | Content |
|------|---------|
| `va_result.csv`, in the session folder | The header and the row of this test |
| `VA_output/VA_results_all_tests.csv` | The rows of all tests. At the end of each test, once the recording is saved, its row is added at the bottom, with the `va_result.csv` of every other session folder whose test is not in the table |

- The table is only appended to: notes and extra columns on the right stay. Do not delete or move the columns of the program, and do not delete a row (it is added again while its folder is in `VA_output/`; mark it instead).
- While Excel has the table open it cannot be written: the result screen says `Result table not updated - close VA_results_all_tests.csv`, and the next test adds the missing rows. A test stopped with Q has no result screen; the console and `events.csv` (`va_table_not_updated`) record it.
- A table whose first columns are not the ones of this version (moved, or saved in another format), or that is damaged (a cell with an unfinished quotation mark, or a last row that was only half written), is left as it is: the result screen says `Result table not updated - see the console`. Rename it and the next test makes a new one from the session folders. The same line is shown when the row could be saved neither in the session folder nor in the table, and when the test's own `trial_events.csv` could not be opened: then no row is written, and only the tool below adds that test later.
- A session folder is known by its name, with or without the hospital's number in front. A `va_result.csv` that belongs to another folder (another `session_id` or participant code), or in a folder that is not named after a VA test, is skipped with a line in the console.
- The row is the one the tool below gives for the same folder, with `source` = `test`. So a test in which a trial raised an exception is `not_scored` (its `va_result.json` has a trial that `trial_events.csv` has not).
- Tests run before 1.20.0 are not added by the program. Use the tool for them.

**From recorded tests.** The tool makes the table from the session folders of any version, or from loose trial files, also ones that were saved again by Excel:

```
python tools/va_results_table.py <folder|file>... --out <folder>
```

A folder is searched for session folders (named after a test, or holding a `session_meta.json`) and loose trial files, which can lie side by side; every subfolder is searched, also one of a session. Of a session folder only its `trial_events.csv` counts, not another trial file beside it. A session folder without its `trial_events.csv` (tests of January 2026, before that file existed) gives a `not_scored` row. The inputs are only read and videos are never opened; `--out` must be outside the inputs and not the folder of a file named on the command line. Each run writes three files:

| File | Content |
|------|---------|
| `VA_results_<date>_<time>.csv` | The table |
| `VA_results_<date>_<time>_README.txt` | What the columns and values mean, in Traditional Chinese, to send with the table |
| `VA_results_<date>_<time>_LOCAL_paths.csv` | Which file gave which row (`table_row` as Excel numbers it), the copies, and what was left out. **It holds folder names, which can be personal names: never send it** |

| Column | Meaning | Example |
|--------|---------|---------|
| `test_date`, `test_time` | Start of the test, clock of the test PC. A date Excel shows as `#######` only needs a wider column | 2026-11-18, 10:03:05 |
| `participant_code` | The code only; empty when the name typed was not a code | s01 |
| `condition`, `run` | C1-C5 if recorded; the `sess` number. Programs before 1.13.0 always wrote 1, so a repeated test of that time also shows 1 | C3, 1 |
| `judged_by` | `Sol` or `Webcam`: whose gaze decided PASS / FAIL (`eval_source`). `mixed` when both occur, empty when a trial does not say | Sol |
| `sol_valid_pct` | Valid share of the Sol gaze samples during the trials, in % (`sol_quality_metrics.json` → `trial_validity.sol_combined.validity_pct`). Empty when judged by Webcam or not recorded | 87.3 |
| `status` | See below | floor |
| `old_screen_cpd` | "Final Spatial Freq" as shown before 1.8.0: the level that would have come next, possibly never passed | 2 |
| `old_screen_va` | "Estimated VA Score" of that old screen (cpd / 20 table, not validated) | 0.1 |
| `highest_passed_cpd` | Highest level with a PASS | 6 |
| `last4_reversal_mean_cpd` | Mean of the last 4 reversal levels; empty with fewer than 4. A reversal is a normal trial whose outcome differs from that of the previous normal trial | (empty: reversals 8, 6, 8) |
| `result_screen` | First line the result screen of 1.8.0 and later shows for this run, with the threshold rule the test ran with (the default for a test from before 1.8.0) | Not measurable (<= 2 cpd floor) |
| `stop_reason` | `four_reversals`; `max_streak`: 18 cpd was passed, and the next level, 20 cpd, is the limit of the test and is never shown; `four_consecutive_fails`; or empty | four_consecutive_fails |
| `n_trials`, `n_catch_trials` | Normal trials; catch trials (never scored) | 9, 3 |
| `catch_passed` | Catch trials with a PASS: the grating was invisible, so each one is a pass without seeing. Empty without catch trials | 0 |
| `trials` | Every trial in order, level and P / F; `cP` / `cF` is a catch trial | 2P 4P cF cF cF 6P 8F 6P 8F 6F 4F 2F |
| `source` | `test` (written by the test itself), `va_result.json` (saved by the app, and equal to what the trials give) or `trial_events.csv` (computed again from the trials) | trial_events.csv |
| `scored_by_version` | VA_center_opt version of the scoring code | 1.19.2 |
| `check` | `ok`, or why the row has no values | ok |
| `notice` | `PROVISIONAL - not for clinical use`, in every row | |
| `session_id` | The folder name. A User Name that is not a code becomes `[not-a-code]`; `file_<n>` when no test name was found (`file` *n* in the LOCAL file) | VA_s01_c3_sess1_20261118_100305 |

| `status` | When | Values |
|----------|------|--------|
| `measured` | The staircase finished | All that exist |
| `ceiling` | 18 cpd was passed, the last level the test shows (`max_streak`) | Lower bounds |
| `floor` | 4 FAILs in a row ending at 2 cpd | Side by side with "Not measurable"; which one counts is not decided |
| `stopped_early` | Stopped with Q | None; `trials` is kept |
| `not_scored` | The trial file is missing or cannot be trusted | None; `check` says why |

**Names.** The hospital's own number in front of a folder name (`(012)VA_s01_...`) is kept in `session_id`. `_sol` or `_webcam` in the name is not part of the code. The code and the condition come from `session_meta.json` when it has them, else from the folder name, else from the file name; when these disagree the test is `not_scored`.

**What makes a file `not_scored`:** it is missing; it is an Excel workbook; it is no `trial_events` file; it has no trials; a cell cannot be read; a trial number is missing or repeated; the levels are not exactly the ones the staircase shows after these outcomes; or a catch trial is not above 20 cpd. The levels find a trial that raised an exception (it moved the staircase but left no row) and a catch trial without its label. A `va_result.json` beside the trials must hold the same trials and the same values as the trials give; when it does not, neither is believed.

**The same test twice** gives one row: the same folder name (with or without the hospital's number) with the same trials, or, whatever the names, the same bytes or the same trials that all started at the same time (each within 1 s, because Excel keeps whole seconds). The copy that says how the test was scored is the one shown: first one with a `va_result.json`, then one with the rule in its `session_meta.json`, then the one that fills more columns. When Excel has destroyed a start time of either file and one has no test name, both rows stay, the LOCAL file says `possible copy of row ...` and the console how many rows that are. The same name with different trials, or the same trials under two different tests, participants or conditions, leaves both `not_scored`; so does a copy of a session whose own files contradict each other. VF and accuracy tests give no row.

The table uses the recorded PASS / FAIL. It cannot judge the pass rule of the version that recorded the test (it changed in 1.10.0).

## Practice Mode

Click "Start Practice" to run a practice session. Practice mode uses the same stimulus but does not record any data. Useful for familiarizing participants with the task.

## Troubleshooting

| Problem | Solution |
|---------|----------|
| "Calibration not found" | The selected Webcam tab → Calibration Folder holds no usable webcam profile. Run calibration.exe for this participant, then select its `<code>_<points>pt` folder (the profile is not found by User Name) |
| Camera not detected | Close other camera apps, try different camera index |
| Sol glasses not connecting | Check IP/port, ensure glasses are on the same network |
| Black screen | Press ESC, check camera and display settings |
| Webcam disconnects mid-test | Program auto-reconnects (up to 5 attempts) |
| "Wrong Ganzin Sol SDK version" dialog on Connect | The bundled SDK does not match this build. Running from source: `python -m pip install vendor/ganzin_sol_sdk-2.0.1-py3-none-any.whl` from the repo root — with the **same** interpreter you launch with (inside a venv use `python`, not `python3`). The dialog names the interpreter it found. |
| "the phone returned no scene camera parameters" | The phone and Wi-Fi are fine — the scene camera is on the **glasses**. Check they are plugged into the phone and that Chronus shows a live scene preview. If they are attached, check the Chronus app is **2.2.1 or newer**. |
| "the phone returned no device status" | Chronus is not answering. Check it is running, in the foreground, and on the same Wi-Fi as the PC. |
| `Homography: STALE` / red "SCENE VIDEO STALLED" banner in the accuracy test | The Sol scene video stopped; the head pose is frozen, so recording is blocked on purpose. Wait — it usually recovers in a few seconds. Repeat the point you were on. |

The console window logs the SDK version, the phone's remote API version and the minimum Chronus app version on every connect, plus each scene-stream (re)subscribe and any worker crash/respawn — quote those lines when reporting a connection or accuracy-test problem.
