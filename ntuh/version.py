"""Single source of truth for the release version of the three built apps.

Each app shows its version in the window title (e.g. "Calibration (v1.0.0)") so a
user can tell exactly which build they are running.

Release policy
--------------
- Versions are MAJOR.MINOR.PATCH.
    PATCH  -> bug fix / no behaviour change users would notice
    MINOR  -> new user-facing feature or option
    MAJOR  -> breaking change to the workflow or data layout
- Whenever a program is modified for a release, bump *that program's* entry below
  before building, and add a one-line note to its changelog so we know which
  version a given build corresponds to.

Changelog
---------
VA_center_opt
    1.0.0  Baseline: versioning introduced.
    1.0.1  Fix: the Sol gaze accuracy test gave the operator no way to tell whether the
           subject was fixating the target. Added an operator-only tester-monitor view
           (schematic of the subject screen with the target, the live gaze dot, and the
           target->gaze offset in px/deg) on the configured Tester Screen, with
           focus-independent SPACE/Q. Nothing is drawn on the subject screen (so the dot
           cannot be chased); no change on a single-monitor setup.
    1.1.0  The "wait for stable valid data" gate can now be overridden: pressing SPACE
           (from the subject or the tester window) starts the trial immediately. The
           dashboard banner shows the hint. VF trials are unaffected.
    1.1.1  Fix: connecting to Sol failed with 'No mapping found for keys: frozenset({...})'
           and leaked an aiohttp session, because the phone had moved to remote API 2.0.0
           while the vendored SDK was 1.2.2. Upgraded the vendored wheel to
           ganzin_sol_sdk-2.0.1 (2.x nests replies under .result and no longer matches them
           by exact field set). Connect errors now list every failed init step, not just the
           first. The vendored wheel must match the Chronus app's remote API version.
    1.2.0  The Accuracy Test's operator window now shows the subject's LIVE full-resolution
           Sol scene camera instead of the gray schematic, with the raw and offset-corrected
           gaze drawn in camera space and live accuracy/precision in px and deg. The target
           is not redrawn - the real one is visible on the subject's screen in the video -
           and a line runs from the gaze marker to it. Only when a separate Tester
           Screen is configured. This is the v1.0.2 view that was reverted, redone without its
           cost: the worker sends a plain contiguous frame copy (~1.0 ms) instead of a
           full-frame JPEG encode (~12.0 ms), so the crash-prone decode process is no longer
           starved. Worker errors are now printed instead of silently dropped.
           Test Screen / Tester Screen moved from the Sol Calib tab's "Display Settings" to
           General -> Screen & Viewing: every flow uses them, not just Sol calib. Same saved
           settings keys, so existing settings files keep working.
    1.2.1  Fix: when the Sol scene (front-camera) stream died mid accuracy-test, nothing said so.
           The worker keeps republishing its LAST homography at 15 Hz and gaze keeps streaming, so
           the tester view showed a frozen picture under a live gaze dot and a green "LIVE /
           press SPACE" banner - a 24 s stall went unnoticed for a whole 21-point run, and every
           point taken meanwhile was mapped through a frozen head pose (precision still looks
           healthy, so saved reports cannot reveal it). The worker now times its newest decoded
           frame and ships that age with each homography; the test shows Homography: STALE with a
           red "SCENE VIDEO STALLED <age>" banner, refuses to start a point while stale, and
           discards a point that goes stale mid-collection. Scene-stream subscribe / first-frame /
           silent-end / error are now reported to the parent console (they were prints inside the
           child, which has no console), as are worker crash and respawn. A recovered crash no
           longer counts against MAX_RESPAWNS, so several across a long test can't abort it.
           Also: Connect now verifies the installed Ganzin wheel is 2.x BEFORE opening a socket,
           and names the version and the interpreter if it is not. A stale 1.x wheel used to
           connect and then die on the first reply it could not parse, with
           "'NoneType' object has no attribute 'camera_param'" - which mentions neither the SDK
           nor the version. The phone's remote API version is logged next to the SDK's on every
           connect, and a reachable-but-not-ready phone (glasses detached, Chronus backgrounded)
           now reports its own FAILED message instead of that AttributeError.
    1.2.2  Fix: the app declared only legacy System-DPI awareness, so on a mixed-DPI
           multi-monitor setup DWM stretched the fullscreen window by the ratio between the
           selected screen's scale and the primary's. Stimulus geometry no longer matched the
           physical pixels EnumDisplaySettings reports (targets pushed off the right/bottom
           edge when scaling up, silently mis-sized when scaling down). Now per-monitor
           V2 aware, with a fallback chain for pre-1703 Windows.
           Fix: Test Screen / Tester Screen / Sol preview screen were restored from the
           settings file without checking the display still exists. After unplugging,
           renaming or re-resolutioning a monitor the picker showed a screen that was gone
           while the ':'-split index parsers resolved it to whatever monitor now sits at
           that index - so a test could run on a screen the operator never chose. All three
           are now re-resolved against the connected monitors (shared with the calibration
           app's picker), matched on the saved display's INDEX rather than on the whole
           saved label: the label also carries the monitor name and resolution, both of
           which Windows can report differently after a resolution or aspect-ratio change,
           and either used to invalidate the match and move the selection to another
           display. The choice is now just re-labelled, and only a display that is really
           gone falls back to the first screen.
    1.3.0  A "Font" spinner on the settings window's button bar (always reachable, whichever
           tab is open), applied live and remembered between runs. The settings text is small
           on the high-resolution clinic screens, more so now that the app is per-monitor DPI
           aware and Windows no longer stretches the window. The ttk styles and every
           per-widget font= now share five live font objects, so resizing those restyles the
           window with no rebuild; the Tk named fonts move too, because the vista theme
           ignores a style-level -font for Entry/Combobox/Spinbox and about half of those
           widgets here carry no explicit font. 15 hardcoded ("Arial", 9/10/12) sizes are
           gone with it.
           The Sol tab's "Preview Gaze Mapping -> Screen" picker is gone: the gaze preview
           and the Accuracy Test now run on General -> Screen & Viewing -> Test Screen, the
           screen the subject is actually tested on. It was a second, separately remembered
           copy of the same setting that silently defaulted to screen 0, so a preview or an
           accuracy test could run on a different monitor than the test itself. The saved
           'sol_preview_screen' key is dropped and ignored.
           General -> Screen & Viewing: "Test Screen" is renamed "Subject Screen" and
           "Tester Screen" is renamed "Examiner Screen", and the examiner one is now listed
           first. Labels only - the saved keys (sol_offset_user_screen /
           sol_offset_tester_screen) are unchanged, so existing settings files load as they
           did.
           Fix: with only one display connected, operator-only windows still opened - on the
           subject's screen, on top of the stimulus. The Sol 2D-calibration monitoring window
           was never gated at all, and the VA/VF tester dashboard placed itself via a rect
           that clamped an unusable examiner index to monitor 0. resolve_tester_rect now
           returns None whenever there is no separate examiner screen (one display, examiner
           == subject, or a stale index) and every examiner view honours that; the Examiner
           Screen picker is disabled on a single display, without touching the saved value so
           the choice survives until a second display is attached. The dashboard object still
           RUNS in that case and only draws no window: it is the only sampler of webcam
           validity (sol_quality.add_webcam), which the "wait for stable valid data" gate and
           the end-of-test quality metrics both read. Stopping it outright left the gate
           waiting forever, so every trial had to be force-started with SPACE.
    1.4.0  Negative Sample Collection Mode (VA only, OFF by default): inserts N "catch"
           trials at random positions among the normal trials. A catch trial renders the
           grating too fine to resolve, so the subject has no findable target and the gaze in
           that window is a negative ("non-target fixation") sample for the ML pipeline. The
           trial looks and scores like a normal one to the subject but never reaches the
           staircase or the VA score; trial_events.csv gains a trial_type column
           (normal/catch) that the pipeline labels from. The catch frequency is derived, not
           configured - the highest the display renders without aliasing (0.4 cycles/px,
           under the 0.5 Nyquist limit) - and the mode refuses to run when that is not above
           the 20 cpd staircase ceiling (a 1080p screen at 50 cm manages only 13.8 cpd) so it
           cannot silently collect mislabelled samples. Catch trials still owed when the
           staircase ends early are forced in before completion, and one that raises consumes
           its slot rather than looping forever.
           Removed the per-test VA_<user>_opt.csv summary: it duplicated trial_events.csv in a
           less useful form (no timestamps, no trial_type) and was the only reader of the
           in-memory `results` list, which is gone with it.
    1.5.0  Catch trials are now placed by an adaptive scheduler instead of a fixed window,
           and the setting means "N negative samples wanted", not "N catch trials". The
           1.4.0 scheduler drew N slots from trials 2-13 regardless of N or the subject: a
           subject who passes everything finishes in 9 trials, so a third of that window was
           dead and the catch trials landed as a block AFTER the staircase (observed in the
           first field session: both catch trials were trials 10-11); with N=2 both landing
           there had a 9% chance every session. Now (CatchScheduler in vavf/stimuli.py):
           trials 1-2 are always normal; a FAILED normal trial is always followed by a normal
           one; otherwise the next trial is a catch with probability k/(k+m-1), k = catch
           trials still needed, m = passes still needed to finish the staircase - a uniform
           shuffle of the remaining catches among the slots before the final normal trial.
           Chosen by Monte-Carlo simulation over the real staircase against the fixed window
           and two fixed-probability (75%) variants: it is the only one whose sequence is
           unpredictable from the previous trial (a next-trial guesser does no better than
           the base rate), it spreads catches over the whole test for small N instead of
           bunching them in the first half, and for a subject who keeps passing every catch
           trial fits before the staircase ends. Real FAIL trials count toward N (they are
           negatives already), so a low-VA subject gets few or no catch trials instead of a
           block of them at the end; only what is still owed is forced in when the staircase
           ends early. Settings keys (catch_enabled / catch_trials) are unchanged.
    1.6.0  Accuracy Test: a required Condition (C1-C5) in a new start dialog decides whether our
           Sol 2D offset profile is used. C3/C5 no longer start silently without it (4 of 14
           C3/C5 tests in one field session ran on raw gaze unnoticed): a missing profile is an
           error dialog, and continuing without calibration needs the operator code and is
           recorded. C1/C2/C4 ignore a profile that exists. The status is shown in the start
           dialog, as a banner with a status dot on the examiner view, on the subject-screen
           bar and in the result dialog (a warning when expected but not applied, or applied
           but corrected == raw). accuracy_report.json meta gains condition_code,
           our_calibration_expected, profile_path, profile_calibration_timestamp and gate; the
           ten existing keys are unchanged. The report folder name gains the condition:
           accuracy_test/<User Name>_<condition>_<date>_<time> (was <User Name>_<date>_<time>).
           Fix: a 2D offset calibration whose profile could not be written still said
           "Calibration Complete". It now says "Calibration NOT saved" with the path and keeps
           the model in memory for the accuracy test that follows.
           Fix: "Last Calibrated" kept the previous user's time when the new user had no
           profile (2D and 3D); it now follows the current user and gaze method.
    1.7.0  Session bundle v1, part 1 (doc/session_bundle.md): every VA, VF and accuracy-test
           folder now carries session_meta.json (program version and build, the settings the
           test ran with, subject / condition / operator as separate fields, start and end
           time, status completed / aborted / crashed, and a sha256 manifest of the folder),
           events.csv (aborts, the SPACE override of the quality gate, Clear Offset, a changed
           User Name or Calibration Folder, scene stalls, Sol worker crashes, exceptions,
           including what happened since the previous session) and console.log. Everything
           printed is also kept in logs/console_<time>.log. New "Operator Code" field on the
           General tab. The accuracy-test folder is created when the test starts and named
           after the start time; accuracy_report.json meta gains started_at (the ten existing
           keys are unchanged). tools/check_session_bundle.py checks the folders.
    1.8.0  THE VA RESULT CHANGES MEANING. Until now the result screen showed the level the
           staircase would have shown NEXT ("Final Spatial Freq"), which after a final PASS is
           2 cpd above anything the subject passed (two field runs reported a level that was
           never passed), and an "Estimated VA Score" from an uncited cpd / 20 table. It now
           shows a threshold the subject actually reached, in cpd, by a selectable rule (new
           setting "VA Threshold Rule": last4_reversal_mean [default, placeholder until agreed
           with the clinicians], highest_passed, legacy_next_level). A run without 4 reversals
           reports the highest level passed; 4 FAILs in a row ending at 2 cpd show "Not
           measurable (<= 2 cpd floor)" instead of 0.1. A decimal acuity is shown only when the
           new setting "VA Conversion" asks for it (none [default], cpd_div_30,
           cpd_div_20_legacy). Every result is marked "PROVISIONAL - not for clinical use".
           New file va_result.json in each VA session folder: every rule's value, the
           reversals, the trial sequence, the stop reason, both conversions and the old value
           (legacy.next_level_cpd / legacy.va_score) for comparison with scores already
           written down. The staircase itself is unchanged; trial_events.csv is unchanged.
    1.9.0  Session bundle v1, part 2 (doc/session_bundle.md). (1.8.0 is the VA threshold
           result.) session_meta.json now says which calibration profiles a test looked for,
           whether each was loaded, its sha256 and which profiles the folder held, and the
           folder keeps a byte copy of every loaded profile (calib_profile_snapshot.json,
           calib_profiles/). New "Sol built-in calibration done" checkbox and Chronus
           participant code on the Sol tab, stored in every session. Every Sol 2D offset
           calibration run writes its own folder under calibration_sessions/ with the
           per-point statistics and leave-one-out errors (calib_points.csv), a copy of the
           profile it saved, and whether the save worked. New result file vf_result.json
           (va_result.json is from 1.8.0); accuracy_report.json meta gains "result".
           tools/rescore_session.py scores a session again from its own files into a separate
           _derived folder.
    1.10.0 The VA pass rule changed: only VALID, FRESH gaze counts toward the Pass Duration.
           (1.6.0 - 1.9.0 are the profile guard, the session bundle and the VA threshold
           result.) Until now a trial took the last mapped Sol gaze point every frame, whether
           or not the sample behind it was valid, and kept it when no new sample arrived: a
           frozen point on the target's side passed a trial with no eye detected. On
           2026-09-18, 4 of 54 passes had under 50 % valid gaze in their last 2 s, one catch
           trial 0 %. Now (ntuh/vavf/hold_tracker.py, rule version 2) a sample counts only
           when the glasses report it valid, at least one eye is seen, it could be mapped to
           the screen in that frame and it is at most 0.2 s old. Without such a sample the
           timer pauses; after 0.3 s (longer than a blink) the hold starts over, and valid
           gaze on the other side starts it over at once. The same rule applies when the
           webcam is the evaluation source. PASS / FAIL can therefore differ from earlier
           versions on the same gaze. The two thresholds are new settings (VA Stimulus: Max
           Gaze Age, Blink Grace); their defaults are the audit's suggestion and still to be
           confirmed. New file trial_quality.csv in each VA session folder: per trial the
           number of Sol samples, the valid fraction of the trial and of its last Pass
           Duration, when the passing hold began, the longest time without a sample, the
           gaps over 0.3 s and the rule version (trial_events.csv is unchanged).
           tools/replay_va_hold.py replays recorded sessions through the rule.
    1.11.0 VA and VF no longer apply our Sol offset by User Name (REQ-0031). New setting "Sol
           offset for VA/VF" on the Sol Calib tab: OFF (default) or a 2D profile picked from
           the Calibration Folder, shown with its user, points and time (a confirm when not
           made today, and at Start when it was made under another User Name), applied with
           the 2D gaze method only. The examiner view shows the
           status for the whole test; session_meta.json our_calibration.expected = a profile
           was picked, plus gaze_method; events.csv gains profile_selected.
    1.12.0 Accuracy test: every Sol sample, homography and point is logged (bundle version 2:
           sol_gaze_data.csv, homography_log.csv, targets.csv, points.csv, trial_events.csv;
           new events gate_check, target_show, space_pressed, collect_start/end,
           h_state_change), so a test can be replayed; tools/check_accuracy_replay.py
           recomputes it. The report's headline is unchanged. Fix: every SDK sample reached the
           parent with time 0 (the SDK's field is timestamp_ms, not timestamp).
    1.13.0 Start screen (General tab): Subject Code (format-checked; spaces and non-ASCII
           refused), Condition, Run (computed per subject, condition and test today) and
           Collection; the User Name is derived (s01 + C3 -> s01_c3). Start Calibration locks
           subject and condition until that condition's accuracy test is done (Unlock asks and
           is logged); the accuracy dialog refuses another condition. Outputs always go under
           the program folder. Fix: the VF crash dialog named va_crash_log.txt.
    1.14.0 Verify Gaze (Webcam) writes a record in verify_gaze/<User Name>_<time>/ (every
           collection is logged; doc/dev/COLLECTION_FLOWS.md lists the flows).
    1.15.0 The 3D Sol gaze method and its 3D offset calibration are removed (REQ-0034): 2D
           is the only method; a saved "3D" setting is read as 2D with a console notice.
    1.16.0 Sol 2D profiles are never overwritten: each calibration is a new file
           calibration_profiles/sol2d/<calib_session_id>.json with subject, condition and its
           points. A test uses the newest profile of the same subject and condition made after
           the subject's previous session in another condition (a profile not made today asks
           first). Old <User Name>_sol_2d_offset.json files are still read, never written. The
           Sol profile folder is fixed; the Webcam tab's Calibration Folder is for the webcam
           model only, and a folder without one asks what to do (recorded).
    1.16.1 "Clear Offset" is gone from the routine flow: "Delete profile..." (Sol Calib tab,
           Advanced) asks first, names subject, condition and file, and moves the profile to
           sol2d/_deleted/ instead of deleting it; refused while locked and for old profiles.
    1.17.0 Sol 2D calibration: every sample is logged (sol_gaze_data.csv, homography_log.csv;
           calib_points.csv gains 12 columns at the end); about 3 s per point ("Collect per
           Point"); a point is the median of its steadiest valid second (steadiest_1s_median,
           the old 30-frame mean stays selectable). A point without a steady second is not
           accepted: SPACE again.
    1.18.0 Auto-advance (default) for the calibration and the accuracy test: a point ends after
           1 s of stable gaze (90 % of valid, fresh samples within 1.5 deg of their median) or
           after 5 s as "insufficient"; R redoes, S skips; SPACE stays selectable. points.csv
           and calib_points.csv gain dwell_s, n_stable, insufficient, threshold_deg.
    1.19.0 The calibration and accuracy-test target can be a picture (PNG, JPG) or an animated
           GIF, sized in degrees (default 2.5) with an optional centre dot; a file that cannot
           be read falls back to the ring with a warning event. Recorded in session_meta.json.
    1.19.1 The videos are finished on every way a VA or VF test ends (before the result
           screen, on Q, on an error, at exit), waiting for the last frame instead of giving up
           after 5 s; timestamp CSVs reach the disk about once a second.
           tools/recover_unfinished_videos.py restores the videos of a killed session.
    1.19.2 Fixes from the release review (2026-12-03):
           - A VA trial never runs past Stimulus + Pass Duration: with the 1.10.0 rule a hold
             that kept pausing (valid and invalid samples in turn) kept the trial open without
             limit. A hold still open then is a FAIL.
           - While the videos are saved (13-17 s after a one-minute test) the subject screen
             says "Saving videos... Do not close the program" and both windows keep answering;
             they froze before, and Windows offered to end the program.
           - Auto-advance needs the gaze to leave the previous point: a subject who kept
             looking at the previous target advanced the point there, and the calibration
             trained it on the wrong target. A sample dropout over 0.5 s breaks the stable
             second; the accuracy test under auto collects only through a LIVE homography; a
             calibration with fewer points than planned ends with a warning.
           - Settings are saved atomically (a power cut left a half file and every default).
           - Sol profile selection ignores the letter case of the subject code.
    1.20.0 Every VA test writes its row of the VA result table to va_result.csv in its session
           folder and adds it to VA_output/VA_results_all_tests.csv, for Excel. When that table
           cannot be written (open in Excel) the result screen says so and the next test adds
           the row (REQ-0077).
calibration
    1.0.0  Baseline: versioning introduced.
    1.0.1  Multi-screen selection, screen-width (cm) input, image size shown in
           cm, flexible/auto-sized config window, configurable profile output
           folder, remembered settings, a webcam preview button (identify cameras
           without calibrating), 'q'-to-quit on the calibration screens, and
           English-keyboard switch/restore with crash recovery (all matching
           VA_center_opt).
    1.1.0  A finished profile is now also copied to the sibling
           VA_center_opt/calibration_profiles/ folder (release layout), so it can be used
           without the manual copy step; the "Done" dialog shows both paths.
    1.1.1  Fix: the calibration target was clipped at the corner points on every screen
           below 4K. gazefollower places the corner targets W*50/1920 x H*50/1080 px from
           the screen edge, so the default 170x170 image lost 35 px per side at 1920x1080
           and ~29% of its area at 1366x768. The requested size is now capped to twice
           that margin for the selected screen (the image is never shifted inwards - its
           center must stay on the calibration coordinate). The cap for the selected screen
           is shown next to the size box and cannot be exceeded: the up arrow stops at it,
           typing a larger number snaps to it, and a too-large value from saved settings is
           reduced as soon as it is seen. Picking a calibration screen sets the size to that
           screen's cap (restoring the remembered screen at startup does not).
           The two "Image size" boxes became one: gazefollower draws the target aspect-fit
           inside the w x h box, so the rendered size was always min(w, h) and editing the
           larger dimension did nothing - e.g. on a 3200x2000 screen the per-axis cap was
           166 x 186 and everything from 166 up looked identical. Default is now 100 px
           (fits 1920x1080 exactly; the old 170 was clipped on every screen below 4K).
           Settings saved by an earlier version carry over as min(width, height) - the size
           that was really being drawn. Same DPI-awareness fix as VA_center_opt
           1.2.2: on a mixed-DPI setup the calibration window was stretched and the
           right/bottom points fell outside the visible screen.
           Also fixed: the saved screen was restored by index only, so after a monitor was
           unplugged, renamed or re-resolutioned the picker showed a display that no longer
           existed while the calibration ran on whatever monitor now sat at that index.
    1.2.0  A "GUI font size" spinner on the settings window, applied live as it changes and
           remembered between runs - the settings text is small on the high-resolution
           clinic screens (more so now that the app is per-monitor DPI aware and Windows no
           longer stretches the window). It retunes Tk's named fonts, so the whole window
           follows at once.
    1.3.0  Everything the program prints is kept in logs/console_<time>.log next to the exe
           (session bundle v1, doc/session_bundle.md).
    1.4.0  Every webcam calibration run writes its own record in
           calibration_sessions/<user>_<pts>pt_<time>/ (every calibration frame, per-point
           statistics, the training set, a copy and sha256 of the saved model,
           gazefollower.log). A model that was not saved says "Not saved"; an error during the
           calibration is recorded and shown. Fix: gazefollower.log was empty.
    1.5.0  Program folder resolved like VA_center_opt; file and folder names made safe in one
           place (names with spaces or punctuation change).
    1.5.1  The participant field is "Participant code" and takes a code only (1-3 letters and
           2-3 digits, or "anonymous"): a name typed there went into folder names and records.
replayer
    1.0.0  Baseline: versioning introduced.
    1.1.0  A "Font" spinner in the menu-bar corner, applied live and remembered between runs
           (QSettings), matching the control the other two apps gained. Qt needed a different
           mechanism than their Tk one: QApplication.setFont only reaches widgets created
           after the call, so each live widget is set explicitly, and the six hardcoded
           `font-size: 11/12px` stylesheet rules had to go first because a stylesheet beats
           the widget font and pinned the list, status bar and hint labels to a fixed size.
           The spinner sits at the bottom-left of the status bar; the status text became a
           label because statusBar().showMessage() hides every widget added with addWidget(),
           which would have made the spinner vanish on the first session load.
           Each video block's title badge ("Screen"/"Webcam"/"Sol") and its "No <stream>"
           placeholder are painted from the widget font instead of a hardcoded QFont, so they
           follow the control too; the badge box is measured from that font rather than a
           fixed 22px. Fixed alongside: the badge width was computed from the painter's
           PREVIOUS font because fontMetrics() was read before setFont().
           The timeline's validity strips, their SOL/CAM labels and the elapsed-time text are
           derived from the font too, and the widget's height with them (was a hardcoded 84px
           holding 10px strips and 7pt labels), so the labels grow without being clipped by
           their strip.
           The config panel moved into a QScrollArea: its five group boxes grow with the font
           and used to push the window's minimum height past the screen - at 16pt and above,
           a maximized window pushed the status bar off the bottom. Worst-case window minimum
           across 7-20pt is now 419px instead of 956px. The panel's setFixedWidth(260) went
           with it - pinned, it could neither shrink to the viewport (the vertical scrollbar
           left 245px, so a horizontal one appeared) nor widen when the splitter was dragged
           out. Width now comes from the splitter, floored so it cannot be dragged narrower
           than the content.
           Gaze-point labels keep their own size - they are drawn on the video canvas in video
           coordinates and scale with it, not with the UI chrome.
    1.2.0  Catch trials (VA_center_opt >= 1.4.0, trial_events.csv trial_type=catch) are now
           shown as such: the trial row carries a CATCH tag on a violet tint with a tooltip,
           the timeline marker gets a violet dashed outline over its label colour, and the
           Trials group title reads e.g. "Trials (9 normal + 2 catch)". Before this the
           replayer listed a catch trial like any other, so a reviewer could take its chance
           PASS/FAIL for an acuity result. review_labels.json now carries "trial_type"
           ("normal"/"catch") per trial (sessions recorded before the column existed read as
           normal), so the training pipeline can treat catch trials - negatives by
           construction - separately from the reviewer's pass/fail. Labels still pre-fill
           from the auto result; nothing else in the review workflow changed. cpd in the
           trial list is shown to one decimal (the catch frequency is a derived value like
           29.333345...).
    1.2.1  Fix: the replayer closed as soon as the mouse hovered a trial on the timeline. 1.2.0
           gave every timeline trial a 7th field (trial_type) but the hover tooltip still
           unpacked 6, so the first repaint raised inside paintEvent and PyQt6 ended the
           process. The tooltip text now comes from a small Qt-free function that reads the
           whole trial, and it tags a catch trial CATCH, like the trial list does.
    1.3.0  Accuracy-test and Sol 2D calibration sessions open in their own window (header
           badges, the subject screen redrawn with targets and gaze, a timeline, and a
           per-point table of logged next to recomputed values); batch QC export (one PNG per
           session and qc_summary.csv into a folder the user picks). Nothing is written into a
           session folder.
    1.3.1  A VA/VF session whose videos were never finished (a killed program) opens: the
           replayer makes playable copies by itself in %LOCALAPPDATA%, never in the session
           folder, and opens the session without video when none can be repaired (1.2.x refused
           the whole session). An accuracy / calibration session that ends in a cut-off row or
           NUL bytes opens, and one that cannot be shown gives a message instead of closing the
           replayer; the batch export goes on past it (qc_summary.csv gains "error").
           Auto-advance calibration points (stable_dwell_median) are recomputed.
"""

APP_VERSIONS = {
    "VA_center_opt": "1.20.0",
    "calibration": "1.5.1",
    "replayer": "1.3.1",
}


def get_version(app: str) -> str:
    """Return the 'MAJOR.MINOR.PATCH' string for an app key (see APP_VERSIONS)."""
    return APP_VERSIONS.get(app, "0.0.0")
