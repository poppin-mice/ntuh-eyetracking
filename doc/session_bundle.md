# Session bundle (v1)

Every folder a test writes carries its own record: which program version ran, with which settings,
which calibration it used, what the operator did, what the program printed and what the result was.
A problem can then be traced from the folder alone, without asking the site for files from the test
laptop, and a result can be computed again after a software fix without collecting the data again.

Bundle v1 came in two parts: the core in VA_center_opt 1.7.0 (and calibration 1.3.0), the calibration
evidence, result files and rescoring in VA_center_opt 1.9.0. Lines marked *1.9.0* need that version.
Participants are referred to by **code only** everywhere.

## Which folders

| Test | Folder | Since |
|------|--------|-------|
| VA | `VA_output/VA_<User Name>_sess<run>_<date>_<time>/` (always `sess1` before 1.13.0) | 1.7.0 |
| VF | `VF_output/VF_<User Name>_sess<run>_<date>_<time>/` (always `sess1` before 1.13.0) | 1.7.0 |
| Accuracy test | `accuracy_test/<User Name>_<date>_<time>/` | 1.7.0 |
| Sol 2D offset calibration | `calibration_sessions/<User Name>_<date>_<time>/` | 1.9.0 |
| Webcam calibration (calibration app) | `calibration_sessions/<user>_<pts>pt_<date>_<time>/` next to `calibration.exe` | calibration 1.4.0 |
| Verify Gaze (Webcam) | `verify_gaze/<User Name>_<date>_<time>/` | 1.14.0 |

Since 1.13.0 the User Name is made from the Subject Code and Condition fields (`s01` + C3 →
`s01_c3`) and every folder is under the program folder, whatever folder the program was started from.
The names are built in one place, `FOLDER_SCHEME` in `ntuh/common/identity.py`.
Practice mode writes no folder and therefore no bundle. The Sol 3D offset calibration never wrote a
folder; it was removed in 1.15.0 (tracker REQ-0034). Which flow writes which files:
[dev/COLLECTION_FLOWS.md](dev/COLLECTION_FLOWS.md).

## Files the bundle adds

| File | When | Content |
|------|------|---------|
| `session_meta.json` | always | The summary below. Written at the start with status `running`, replaced at the end in one step (written to `session_meta.json.tmp`, then renamed) |
| `events.csv` | always | Operator and program events, including what happened since the previous session |
| `console.log` | always | What the program printed during the session, each line with the time |
| `crash_log.txt` | only after an exception | Time, where it happened and the traceback |
| `*_crash_log.txt` | only after an exception | Copies of the crash logs the app writes to the program folder (before 1.13.0: its working folder) |
| `va_result.json`, `vf_result.json` | VA (*1.8.0*) / VF (*1.9.0*) | The final result, as the result screen shows it |
| `calib_profile_snapshot.json` | *1.9.0* | Byte copy of the Sol offset profile the test applied (only if one was loaded), or of the profile a calibration run saved |
| `va_result.csv` | VA (*1.20.0*) | The test's row of the [VA result table](VA_center_opt.md#va-result-table). A copy of what `va_result.json` and `trial_events.csv` hold, made to be opened in Excel, which may save it again: it is not in `bundle.files`, and a session where it changed or is missing still passes the check. The table of all tests, `VA_output/VA_results_all_tests.csv`, is outside the session folders |
| `calib_profiles/<role>__<file>` | *1.9.0* | Byte copies of the other calibration profiles the test loaded |
| `calib_points.csv` | calibration run, *1.9.0* | One row per calibration point: sample statistics and leave-one-out errors |
| `webcam_calib_samples.csv`, `webcam_calib_points.csv`, `webcam_calib_features.npz`, `gazefollower.log` | webcam calibration run | See [Webcam calibration runs](#webcam-calibration-runs) |

The files a session already had (`trial_events.csv`, the gaze CSVs, the videos, `accuracy_report.json`
...) keep their names and columns.

Required files per kind, as the check tool enforces them
(`REQUIRED_FILES` in `ntuh/recording/session_bundle.py`):

| Kind | Always | Only when `completed` |
|------|--------|-----------------------|
| `va` | `session_meta.json`, `events.csv`, `console.log`, `trial_events.csv` | `va_result.json` |
| `vf` | `session_meta.json`, `events.csv`, `console.log`, `trial_events.csv` | `vf_result.json` |
| `accuracy_test` | `session_meta.json`, `events.csv`, `console.log` | `accuracy_report.json`, `accuracy_data.csv` |
| `sol2d_calibration` | `session_meta.json`, `events.csv`, `console.log`, `calib_points.csv` | |
| `sol3d_calibration` (never written; 3D removed in 1.15.0) | `session_meta.json`, `events.csv`, `console.log` | |
| `webcam_calibration` | `session_meta.json`, `events.csv`, `console.log`, `webcam_calib_samples.csv`, `webcam_calib_points.csv` | |
| `verify_gaze` | `session_meta.json`, `events.csv`, `console.log` | |

A `crashed` session also needs `crash_log.txt`. A folder with `bundle.version` 2 also needs the
[bundle v2 files](#bundle-v2-replayable) of its kind (`BUNDLE_V2_FILES`), whatever its status.

## `session_meta.json`

`schema` is `ntuh.session_meta`, `schema_version` is `1`.

| Field | Meaning |
|-------|---------|
| `session_id` | The folder name |
| `session_kind` | `va`, `vf`, `accuracy_test`, `sol2d_calibration`, `sol3d_calibration`, `webcam_calibration`, `verify_gaze` |
| `started_at`, `ended_at` | ISO-8601 local time with timezone and milliseconds. `ended_at` is `null` while running |
| `status` | `running`, `completed`, `aborted` or `crashed` (see below) |
| `abort_reason` | `operator_q`, `operator_esc`, `window_close`, `worker_failed`, `stimulus_image_missing`, `stimulus_image_unreadable`, `superseded_by_new_session`, `profile_not_calibrated` (Verify Gaze), `not_finished_by_flow` (the test returned without closing its record), or `exception:<type>: <message>` |
| `software` | `app`, `app_version`, `app_versions` (all three apps), `build_id` (git short SHA), `commit_date`, `build_date`, `dirty` (built with uncommitted changes), `frozen` (exe or source), `python_version`, `sol_sdk_version`, `chronus_remote_api_version` (once Sol was connected) |
| `site.laptop_id` | First 8 hex characters of sha256(computer name). The name itself is never stored |
| `site.collection_label` | The **Collection** field (收測場次), `null` when empty. *1.13.0* |
| `operator.operator_code` | The **Operator Code** field on the General tab |
| `subject.subject_code` | The **Subject Code** field (*1.13.0*); before, parsed from the User Name (`s01_c3` → `s01`) |
| `condition.condition_code`, `condition.take` | The **Condition** field (*1.13.0*; the accuracy test: the condition of its start dialog); before, parsed from the User Name (`s05_c5-1` → `C5`, take `1`). `take` is only parsed from the User Name, so it is `null` since 1.13.0 |
| `condition.repeat_index`, `condition.repeat_index_computed` | *1.13.0*. The run number used (VA/VF: the `sess<N>` of the folder) and the one the program computed (sessions of the same subject, condition and test that day + 1). They differ when the operator chose another run number. `null` before 1.13.0 |
| `user_name_legacy` | The User Name: as typed before 1.13.0, made from Subject Code and Condition since |
| `identity_source` | `start_screen` (the validated fields, *1.13.0*) or `parsed_from_user_name` |
| `sol_builtin_calibration` | *1.9.0*. See [Sol built-in calibration](#sol-built-in-calibration) |
| `our_calibration` | *1.9.0*, VA / VF / accuracy test. See [Calibration profiles](#calibration-profiles) |
| `calibration_result` | *1.9.0*, calibration run. See [Sol calibration runs](#sol-calibration-runs) |
| `display` | `screen_w_px`, `screen_h_px`, `screen_width_cm`, `view_dist_cm`, `dpi_scale`, `subject_monitor_index`, `tester_monitor_index` |
| `mapping` | `gaze_method` (2D; `3D` only in sessions recorded before 1.15.0), `gaze_smooth`, `pose_smooth`, `eval_source` |
| `protocol_params` | VA: `pass_dur_s`, `stim_dur_s`, `catch_enabled`, `catch_trials`, `quality_gate_enabled`, `quality_gate_threshold_pct`, `radius_px`. VF: the quality gate and every `vf_*` setting. Accuracy test: `n_targets_planned`, `samples_per_point_render_frames`, ring layout. Calibration run: `offset_mode`, `n_points_planned`, `samples_per_point_render_frames`, `target_display_size_px` |
| `target` | *1.19.0*, accuracy test and Sol 2D calibration run: the target shown. `kind` (`ring` / `image` / `gif`), `file` (file name), `sha256` (of the file), `size_deg`, `size_px` (longest edge; the ring: 52), `n_frames`, `center_dot`, and for a picture that could not be used `fallback` (`target_image_missing` / `target_image_unreadable`) and `requested_file`. `file`, `sha256`, `size_deg` are `null` for the ring |
| `config` | The full settings the test ran with |
| `bundle` | `version` (1; 2 for a kind that writes the [v2 files](#bundle-v2-replayable)) and `files`: every file in the folder with its `sha256` and `bytes`, except `session_meta.json` itself and `va_result.csv` |
| `streams` | Bundle v2: per sample file `rows` written, `failed` (rows that could not be written) and, for `sol_gaze_data.csv`, `sdk_samples_received` |

A name that cannot be parsed (for example `anonymous`) gives `null` codes; `user_name_legacy` still
holds what was typed. `display`, `mapping`, `protocol_params` and `config` are read again at the end
of a VA/VF test, because the test may adjust a setting while it runs (the stimulus radius).

### Status

| Status | Meaning |
|--------|---------|
| `running` | The session has not ended. If the program is no longer running, it was closed or killed during the session |
| `completed` | Ran to the end |
| `aborted` | Stopped by the operator or by the program; see `abort_reason` |
| `crashed` | An exception happened during the session. `crash_log.txt` has the traceback. The status is written at once, so it is there even if the program dies right after |

An exception inside one VA trial does not end the test, so it is an `exception` event and not a
`crashed` status. A calibration run that reached its last point is `completed` even when the profile
could not be saved; `calibration_result.saved` says so.

## Calibration profiles

*1.9.0.* `our_calibration` records every calibration profile a VA, VF or accuracy test looked for.

| Field | Meaning |
|-------|---------|
| `expected` | Accuracy test: whether this condition is run with our offset calibration: `true` for C3 and C5, `false` for C1, C2 and C4, `null` when the condition is unknown. VA / VF (*1.11.0*): whether the operator picked a profile under *Sol offset for VA/VF* (`false` = OFF, or Sol off) |
| `gaze_method` | *1.11.0*, VA / VF: always `2D` since 1.15.0. Before, it could be `3D`, and then a picked profile was recorded but not applied |
| `loaded` | Whether the Sol offset profile the test applies was loaded. `false` also when Sol was off |
| `profiles` | One entry per profile looked for, below |

| Entry field | Meaning |
|-------------|---------|
| `role` | `sol2d_offset` (`calibration_profiles/sol2d/<calib_session_id>.json` since 1.16.0, or a legacy `<User Name>_sol_2d_offset.json`; an accuracy test that found none looked for `calibration_profiles/sol2d/<User Name>_*.json`), `sol3d_offset` (`<User Name>_sol_offset.json`; only in sessions recorded before 1.11.0, the 3D method was removed in 1.15.0) or `webcam` (the Calibration Folder with the webcam model) |
| `applied` | `true` for the Sol profile the test's gaze method uses. Since 1.11.0 VA / VF have a Sol entry only when a profile was picked (the file picked, not one named after the User Name); before, VA looked for both Sol profiles by User Name and applied one |
| `looked_for_path` | The file (or folder) the program looked for |
| `loaded`, `load_error` | Whether it was loaded; why not, when the file was there but unusable |
| `source_path`, `sha256`, `bytes` | The file that was found (`null` when there was none) |
| `calibration_timestamp`, `age_s_at_start` | When the profile was made, and how old it was when the session started |
| `n_points`, `offset_mode` | From the profile |
| `calib_session_id`, `legacy_profile` | *1.16.0*. The calibration run that made the profile; `legacy_profile` is `true` for a file without `calib_session_id` (made before 1.16.0, read-only) |
| `present` | The profile files of that kind in the folder at that moment (since 1.16.0 every `*.json` there). This is what shows a C3 test that found only the C2 profile |
| `snapshot` | Name of the byte copy in the session folder; `null` when nothing was loaded |
| `files` | `webcam` only: every file of the folder with `name`, `sha256`, `bytes`, `snapshot` |

A loaded profile is copied: the applied Sol profile to `calib_profile_snapshot.json`, any other to
`calib_profiles/<role>__<file name>`. A webcam profile folder above 5 MB is hashed but not copied.
Every lookup is also an event, `profile_loaded` or `profile_missing`.

VF records what it does: a 2D profile that was read but not applied has `loaded: false` and a
`load_error` (VF before 1.11.0 never applied a 2D profile it read by User Name).

## Sol built-in calibration

*1.9.0.* The glasses cannot tell the program whether their built-in (Chronus, lighthouse mode)
calibration was done, so the operator confirms it on the Sol tab. Every session stores

```json
"sol_builtin_calibration": {"source": "operator_confirmed", "confirmed": true,
                            "performed_at": "2026-11-22T10:01:00.000+08:00",
                            "chronus_participant": "s01_sol"}
```

`performed_at` is the time the checkbox was ticked, `null` while it is not ticked. The checkbox stays
as the operator left it until the program is closed: untick it for the next subject.

## Sol calibration runs

*1.9.0.* Every Sol 2D offset calibration writes a folder of its own, also when it is cancelled.

`calibration_result` in its `session_meta.json`: `saved` (`true` / `false`), `save_error` (why not),
`trained`, `points_recorded`, and for the profile file the same fields as a profile entry above
(`looked_for_path`, `sha256`, `bytes`, `calibration_timestamp`, `n_points`, `offset_mode`,
`calib_session_id`, `legacy_profile`, `snapshot`). Since 1.16.0 each run saves a new file
`calibration_profiles/sol2d/<calib_session_id>.json`, `calib_session_id` being the name of this folder;
it holds `per_point`, the rows of `calib_points.csv` below. Before 1.16.0, when the save failed and an
older profile was still in place, these fields described that older file.

`calib_points.csv` has one row per calibration point shown, in order:

| Column | Meaning |
|--------|---------|
| `point_idx`, `name` | Order and position name |
| `target_x`, `target_y` | Where the target was shown, screen px |
| `n`, `n_valid` | Samples collected (one per rendered frame) and how many had a valid `gaze_2d` |
| `mean_x/y`, `median_x/y`, `sd_x/y` | Of the raw `gaze_2d` samples, scene-camera px |
| `used_x`, `used_y` | The value fed to training: the mean mapped to the screen (screen mode) or the raw mean (camera mode) |
| `offset_x`, `offset_y` | The offset learned at this point, target minus used |
| `loo_idw_err_px` | Leave-one-out error: this point predicted from the others by the IDW model. 3 or more points |
| `loo_const_err_px` | Leave-one-out error with a constant offset (the mean of the other points). 2 or more points |
| `loo_idw_err_deg`, `loo_const_err_deg` | The same in degrees. Screen mode only |

`used`, `offset` and the errors are in the space the model works in: screen px in screen mode,
scene-camera px in camera mode (`protocol_params.offset_mode`). A point skipped for lack of a
homography has a row with empty model columns.

*1.17.0* appends, at the end of each row (bundle v2):

| Column | Meaning |
|--------|---------|
| `collect_start_ms`, `collect_end_ms` | The collect window, PC clock (ms since 1970; SPACE to the point's end) |
| `n_render_samples`, `n_sdk_samples`, `n_sdk_valid` | Render-frame samples (= `n`), Sol SDK samples, and the SDK samples that are valid (`gaze_2d` valid and both eyes NORMAL) |
| `estimator` | `steadiest_1s_median` or `legacy_30frame_mean` (setting *Point Estimate*) |
| `est_x`, `est_y` | The point's raw `gaze_2d` by that estimator, scene-camera px. `used` is this value mapped to the screen (screen mode) or this value (camera mode) |
| `window_start_sdk_ms`, `window_end_sdk_ms`, `window_n`, `window_spread_px` | `steadiest_1s_median` only: the chosen window (Sol device clock, = `sdk_timestamp_ms`), its valid samples, and their spread (median distance to their median, px) |

Since 1.17.0 the point collects `calib_collect_s` seconds (default 3.0; at least 30 render frames) and,
by default, is the median of the steadiest valid second (`ntuh/sol/stability.py`;
`doc/dev/LOGGING_SPEC.md` 4.6). Before, it was the mean of the first 30 render-frame samples
(`legacy_30frame_mean`, still selectable: the mean of the first 30 of them). A point with no steady
valid second is not accepted: no row, a `collect_discard` event (`reason: no_steady_window`), and the
operator presses SPACE again. `n`, `mean`, `median`, `sd` are over all render-frame samples of the
window (about 90 instead of 30). The profile keeps the same per point: each entry of
`model.calibration_points` gains `estimator`, `est_x`, `est_y` and the `window_*` fields.

*1.18.0* appends `dwell_s, n_stable, insufficient, threshold_deg` (auto-advance, *Point Advance* `auto`,
the default; empty under `space`). The point then starts by itself and ends by `stability.Dwell`
(`doc/dev/LOGGING_SPEC.md` 4.6): `estimator` = `stable_dwell_median`, `est` = the median `gaze_2d` of
the valid samples of the stable second, `window_*` = that second (`window_spread_px`: their 2-D MAD,
scene-camera px). `dwell_s` = usable time spent on the point (Sol device clock), `n_stable` = valid
samples of the stable second (0 when insufficient), `insufficient` = 1 when *Max per Point* passed
first (the point then uses the steadiest valid second, or, without one, is not trained: empty model
and `est` columns), `threshold_deg` = *Stable Spread*. A point skipped with S has a row with empty
model and `est` columns. `protocol_params` gains `point_advance`, `stable_s`, `max_dwell_s`,
`threshold_deg` (both kinds of session).

## Webcam calibration runs

*calibration 1.4.0.* Every run of the calibration program writes a folder of its own, also when it
is cancelled with Q. `<user>_<pts>pt` (the profile VA and VF use) is still overwritten in place and
copied to `VA_center_opt/calibration_profiles/`; the run folder is what keeps the history.

- `session_meta.json`: `software.app` is `calibration`; `display` has the screen size, width in cm and
  monitor index (the program has no viewing distance: `view_dist_cm` is `null`); `protocol_params` has
  `n_points_planned`, `camera_id`, `target_size_px`, `target_image`, `frames_per_point`,
  `prepare_time_s`, `eye_blink_threshold`; `config` is every setting of the window.
- `calibration_result`: `saved`, `save_error`, `trained`, `attempts` (R = redo starts a new one),
  `frames`, `points_recorded`, `mean_fit_err_px`, and `files`: every file of the profile folder with
  its `sha256`, `bytes` and, when the model was saved, `snapshot` (the copy in
  `calib_profiles/webcam__<file>`; a folder above 5 MB is hashed, not copied). Before VA_center_opt
  1.16.0 the folder could also hold Sol offset profiles (`<User Name>_sol_2d_offset.json`); those
  are listed and copied too. Since 1.16.0 Sol profiles are in `calibration_profiles/sol2d/` instead.
- `webcam_calib_samples.csv`: one row per camera frame gazefollower looked at during the
  calibration: `attempt, point_idx, target_x, target_y, pc_timestamp_ms, camera_timestamp_ns,
  gaze_status, left_openness, right_openness, raw_gaze_x, raw_gaze_y, used`. `point_idx` -1 is the
  centre target shown first, whose frames are not used. `target_*` are fractions of the screen width
  and height. `raw_gaze_*` is the gaze model's own estimate before calibration, in the model's
  unit: it is **not** a screen position (on one bench run x ran from -2.2 to 2.8 and y from -14.5
  to -1.1), so compare it between frames of a point, not with the target. `used` = 1 for the frames
  the model was trained on (45 per point, after the 1.5 s settling time, both eyes open).
- `webcam_calib_points.csv`: per attempt and point: `target_x, target_y, n_frames, n_used`, mean and SD
  of the used `raw_gaze` (`raw_mean_x/y`, `raw_sd_x/y`, in the model's unit), and `fit_err_px`: the mean distance between
  the trained model's prediction and the target, in screen px, on its own training frames (so an
  optimistic error). Only the last attempt was trained, so earlier attempts have none.
- `webcam_calib_features.npz`: the training set as gazefollower used it (`features`, `labels`,
  `point_idx`), to train the model again offline.
- `gazefollower.log`: gazefollower's own log (INFO and above). Its lines are in `console.log` too.

The old `logs/gazefollower_<time>.log` was always empty: `GazeFollower()` points gazefollower's
shared logger at `%USERPROFILE%/GazeFollower/log/` and drops the file set before. The program now sets
the log again after that, into the run folder.

## Verify Gaze

*1.14.0.* Every Verify Gaze (Webcam) writes a short record: start and end, `our_calibration` with the
webcam profile it used (role `webcam`, copied to `calib_profiles/`), and `verify_result`: `frames`
(drawn) and `frames_gaze_on_screen` (frames with the gaze dot on the screen). Verify Gaze computes no
offset per target. `mapping.gaze_method` is `webcam`.

## Bundle v2 (replayable)

*1.12.0, accuracy test.* Every sample and homography the test used, so each number of the report can
be computed again from the folder and other calibration methods can be tried on the same data
(contract: `doc/dev/LOGGING_SPEC.md` 4.1-4.5, 7.2).

*1.17.0, Sol 2D calibration run:* `sol_gaze_data.csv` and `homography_log.csv` as below (`phase`
`collecting` while a point collects; `target_idx` = the `point_idx` of `calib_points.csv` the samples
belong to; `homography_log.csv` `source` = `inprocess`: one row whenever the calibration's own
homography or its strict validity changes), plus the appended `calib_points.csv` columns above. No
`targets.csv`, `points.csv` or `trial_events.csv`. R1 of `tools/check_accuracy_replay.py` applies to
these two files (`check_r1`); the tool itself reads accuracy folders only.

| File | Content |
|------|---------|
| `sol_gaze_data.csv` | One row per Sol SDK sample (about 120 per second). The 14 columns of the VA file first, then `sdk_timestamp_ms`, `gaze2d_valid`, `raw_screen_x/y` (raw gaze through the homography), `corr_screen_x/y` (plus our offset), `h_id`, `h_state`, `scene_age_ms`, `phase` (`idle` / `collecting`), `target_idx`, `left/right_pupil2d_x/y`, `sample_idx`. `mapped_gaze_x/y` = `corr_screen`. Empty cell = no value |
| `homography_log.csv` | One row per homography the test held (each message of the Sol child, the cached one it started from, a child crash): `pc_timestamp_ms, h_id, source, valid, strict_valid, frame_age_ms, n_markers, marker_ids, h00 ... h22` (image -> screen) |
| `targets.csv` | `target_idx, name, group, ecc_deg, x, y, repeat_idx, order_idx` |
| `points.csv` | One row per recorded point: the `accuracy_data.csv` columns (unchanged headline: mean of 30 render-frame samples), then `target_idx, repeat_idx, collect_start_ms, collect_end_ms, n_render_samples, n_sdk_samples, n_sdk_valid, h_state_mix`, the medians of the SDK samples of the collect window (`raw/corr_median_x/y`, `err_raw/corr_median_deg`) and the same over the valid ones only (`raw/corr_valid_median_x/y`, `err_raw/corr_valid_median_deg`; valid = `gaze_2d` valid and both eyes NORMAL) |
| `points.csv`, *1.18.0* | Auto-advance (*Accuracy Test Advance* `auto`, the default): the headline is the mean of the **last** 30 render-frame samples before the point ended; the medians, `n_sdk_samples`, `n_sdk_valid` and `h_state_mix` are over the point's stable second (insufficient: its steadiest valid second; none: counts 0, medians empty), so `corr_valid_median_*` / `err_corr_valid_median_deg` are the result from stable data only. Appended: `dwell_s`, `n_stable`, `insufficient`, `threshold_deg` (empty under `space`). `collect_start_ms` = the target appeared (or R), `collect_end_ms` = the point ended |
| `trial_events.csv` | The VA columns, one row per recorded (`REC`) or discarded (`DISCARDED`) point: `trial_number` = target index, `side` = target name, start / end = collect window (seconds), `stim_x/y` = target, `trial_type` = `acc_target` |

`python tools/check_accuracy_replay.py <accuracy session folder>` recomputes the folder from its own
files (LOGGING_SPEC 8): R1 `raw_screen` from the raw gaze and the logged homography, R2 `corr_screen`
from `calib_profile_snapshot.json` (or `corr` = `raw` without a profile), R3 the `points.csv` /
`accuracy_data.csv` headline from the samples `collect_end` lists (*1.18.0*, auto-advance: the last 30
render-frame samples before the point ended). It prints, per check, how many rows
or points it compared and the largest difference in px; PASS at 1e-6 px. Exit code 0 when all pass.

`accuracy_report.json` → `meta` gains `session_id`. The files are written by background threads; the
test never waits for the disk. The replayer (1.3.0) opens an accuracy-test or calibration folder
without video in its Calibration / Accuracy mode (`doc/replayer.md`); it only reads the folder.
The R1-R3 checks live in `ntuh/sol/accuracy_replay.py`, which the tool and the replayer share.

## Result files

*1.9.0.*

- **`va_result.json`** (`ntuh.va_result` v1, since 1.8.0): the threshold the subject reached, by the
  selected rule, with every rule's value, the reversals and every trial. The fields are listed in
  [VA_center_opt.md](VA_center_opt.md#va-result-since-180). Also written when the test is stopped
  with Q. Since 1.9.0 it is written through the session record.
- **`vf_result.json`** (`ntuh.vf_result` v1): `finished`, `n_points`, `n_pass`, `points`.
- **`accuracy_report.json`**: `meta.result` holds what the result dialog shows: `n`, `raw_mean_deg`,
  `raw_mean_px`, `corr_mean_deg`, `corr_mean_px`, `prec_corr_deg`, `prec_corr_px`. The other keys of
  `meta` are unchanged.

## `events.csv`

Columns: `pc_timestamp_ms, sdk_timestamp_ms_nearest, event, target_idx, target_name, repeat_idx, x, y,
detail_json`. `pc_timestamp_ms` is the PC clock in milliseconds since 1970, the same clock as
`sol_gaze_data.csv`. `detail_json` is a JSON object; unused columns are empty.

| Event | When | Detail |
|-------|------|--------|
| `session_start`, `session_end` | | `kind`, `app` / `status`, `abort_reason` |
| `app_start` | The settings window opened | `user_name`, `calib_dir` |
| `user_name_changed` | The User Name changed (logged once it has settled, not per keystroke) | `old`, `new` |
| `identity_locked`, `identity_unlocked` | *1.13.0*. Start Calibration locked Subject Code and Condition; the lock ended because that condition's accuracy test completed, or the operator pressed Unlock | `subject_code`, `condition_code` / `reason` (`accuracy_test_completed`, `operator`), `operator_code` |
| `repeat_index_manual` | *1.13.0*. A VA/VF test started with a run number other than the computed one | `computed`, `chosen` |
| `calib_dir_changed` | The (webcam) Calibration Folder changed | `old`, `new`, `reason`: `operator`; since 1.16.0 `default_model` or `picked_folder` when the operator chose so at Start (before: `fallback_anonymous_9pt` when Start Test replaced it silently) |
| `webcam_model_choice` | *1.16.0*. The Calibration Folder had no webcam model and the operator answered (at `start` or `webcam_preview`) | `where`, `choice` (`default_model`, `picked_folder`, `run_webcam_calibration_first`, `default_model_missing`, `picked_folder_without_model`), `calib_dir`, `used` (the folder used, `null` = not started). The VA / VF session also stores `config.webcam_model_choice` (`calibration_folder` when the folder had a model) |
| `profile_not_today` | *1.16.0*. Accuracy test: the Sol profile found was not made today; the operator's answer | `path`, `calibration_timestamp`, `legacy_profile`, `confirmed` |
| `clear_offset` | Clear Offset was pressed (since 1.16.1: *Delete profile...*, which moves the file to `calibration_profiles/sol2d/_deleted/`) | `method` (2D; `3D` only before 1.15.0), `user_name`, `file`, `existed`, `cleared`, `legacy_profile` (*1.16.0*: a legacy profile is not deleted); *1.16.1*: `cleared` = moved, `file` = `null` when none was found, and `outcome` (`moved`, `nothing_to_delete`, `legacy_not_touched`, `refused_just_calibrated`, `cancelled`, `move_failed`), `moved_to`, `now_in_use` (the profile found after the move, `null` = none), `va_vf_pick_reset` (the VA/VF pick of that file was set back to OFF) |
| `profile_loaded`, `profile_missing` | *1.9.0*. A calibration profile was looked for, by a test or by the gaze preview | `role`, `applied`, `looked_for_path`, `exists`, `present`. From the preview only `role`, `where`, `looked_for_path` |
| `profile_selected` | *1.11.0*. The *Sol offset for VA/VF* setting: picked or set OFF in the settings (`where: settings`), the answer at Start when the picked profile was made under another User Name (`where: start_confirm`), and what a VA / VF test started with (`where: test_start`) | `where`, `path` (`null` = OFF); settings: `username`, `calibration_timestamp`, `n_points`, `not_today_confirmed` (*1.16.0* also `calib_session_id`, `subject_code`, `condition_code`, `legacy_profile`); start confirm: `username` (the profile's subject code since 1.16.0), `other_user_confirmed`; test start: `applied`, `gaze_method` |
| `sol_builtin_calib_confirmed` | *1.9.0*. The Sol built-in calibration checkbox was ticked or unticked | `confirmed`, `performed_at`, `chronus_participant` |
| `va_table_not_updated` | *1.20.0*. VA test: `va_result.csv` could not be written, or the row did not reach `VA_results_all_tests.csv` | `reason` |
| `gate_override` | SPACE started a VA trial before the signal was stable | `trial`, `waited_s`, `threshold_pct`, `sol_valid_pct`, `webcam_valid_pct` |
| `abort` | Q, ESC or the window was closed | `key`, `where`, `trial` or `target_idx` |
| `exception` | An exception was caught | `where`, `error` |
| `target_image_missing`, `target_image_unreadable` | *1.19.0*. Accuracy test / calibration run: the chosen target picture was not found or could not be decoded; the ring is shown instead | `file`, `fallback` (`ring`) |
| `scene_stall` | Accuracy test: SPACE while the scene video was stalled | `scene_age_s` |
| `collect_discard` | Accuracy test: a point was dropped because the scene stalled while collecting | `n_discarded` |
| `collect_end`, `point_skipped` | *1.9.0*. Calibration run: a point was recorded, or skipped for lack of a homography | `n`, `n_valid`; *1.17.0*: `n_sdk_samples`, `n_sdk_valid`, `h_id` (the homography `used` was mapped through) |
| `collect_start`, `collect_discard` | *1.17.0*. Calibration run: SPACE opened a point's collection / the point had no steady valid second and was not accepted | discard: `reason` (`no_steady_window`), `n_sdk_samples`, `n_sdk_valid` |
| `gate_check` | *1.12.0*. Accuracy test start: the calibration gate's decision and the Sol built-in calibration confirmation | `status`, `message`, `condition`, `operator_code`, `time`; `sol_builtin_calibration` = the same block as in `session_meta.json` (`source`, `confirmed`, `performed_at`, `chronus_participant`) |
| `target_show` | *1.12.0*. Accuracy test: a target appeared (columns `target_idx`, `target_name`, `x`, `y`) | |
| `space_pressed` | *1.12.0*. Accuracy test: every SPACE | `accepted`, `reject_reason` (`already_collecting`, `stale`, `no_homography`) |
| `collect_start`, `collect_end` | *1.12.0*. Accuracy test: a point's collect window opened / the point was recorded | end: `n_render_samples`, `n_sdk_samples`, `n_sdk_valid`, `render_samples` (`[[sample_idx, h_id], ...]`: the SDK sample and homography each of the 30 averaged samples used) |
| `point_auto_advance`, `point_insufficient` | *1.18.0*. Auto-advance (calibration and accuracy test): the point ended with a stable second / after *Max per Point* without one. Followed by the point's usual `collect_end` (or, calibration, `point_skipped` / no event when it is not trained) | `dwell_s`, `n_stable`, `insufficient`, `threshold_deg`, `spread_deg` (of the last second seen) |
| `point_retry`, `point_skip` | *1.18.0*. Auto-advance: the operator pressed R (the point starts again: a new `collect_start`) or S (the next point follows). Accuracy test: a `DISCARDED` row in `trial_events.csv` | as above |
| `collect_start` | *1.18.0*. Auto-advance: the point started by itself | `mode`: `auto` |
| `h_state_change` | *1.12.0*. Accuracy test: Homography LIVE / CACHED / STALE / WAITING changed | `from`, `to` |
| `profile_mirrored` | Webcam calibration run: the saved profile was copied to `VA_center_opt/calibration_profiles/` | `path`, `error` |
| `calib_trained`, `calib_saved` | *1.9.0*. Calibration run: the model was trained; the profile was saved or not | `trained`, `n_points`, mean leave-one-out errors / `saved`, `path`, `error` |
| `worker_crash`, `worker_respawn`, `worker_failed`, `worker_connected` | Accuracy test: the Sol child process crashed, was restarted, could not recover, (re)connected | `exit_code` |
| `worker_message` | Accuracy test: a note from the Sol child process. Most are status notes (stream subscribed, first frame), not errors | `type`, `where`, `message` |

Events from before the session have `"phase": "pre_session"` in the detail: everything since the
previous session ended (or since the program started). That is where a Clear Offset or a changed User
Name between a calibration and its test shows up.

`sol_stream_lost` and `sol_stream_recovered` are reserved for the Sol stream watchdog.

## Logs in the program folder

| File | Content |
|------|---------|
| `logs/console_<date>_<time>.log` | Everything the program printed in one run (VA_center_opt and calibration) |
| `logs/events_<date>_<time>.csv` | Every event of one run, in and between sessions (VA_center_opt) |
| `build_info.json` | Next to each exe: `build_id`, `commit_date`, `build_date`, `dirty`, `app_versions`. Written by `packaging/stage_release.py` |

The Sol child process has no console of its own; what it reports to the main program is recorded as
`worker_*` events.

## No personal data

- The computer name is stored only as a short hash.
- Paths are stored relative to the program folder, or with the user folder written as `%USERPROFILE%`.
  The console log, the crash logs (also the copied `*_crash_log.txt`) and free text in an event
  (an error message) replace the user folder the same way.
- Use codes in the Subject Code, Operator Code, Collection and Chronus participant code fields: they
  are stored as typed (the Subject Code is checked: no spaces, no non-ASCII letters). The copies of calibration profiles hold the User Name they were saved under.

## Checking bundles

```
python tools/check_session_bundle.py <folder> [--json]
```

`<folder>` is one session folder or any folder above session folders. One line per session:

| Verdict | Meaning |
|---------|---------|
| `PASS` | The record is complete and no listed file changed since the session ended |
| `FAIL` | A required file or field is missing, a file no longer matches its sha256, or a copy of a calibration profile is missing or is not the profile that was loaded. The reasons are listed |
| `INCOMPLETE` | Status is still `running`: the program was closed or killed during the session |
| `LEGACY` | No `session_meta.json`: data from before the bundle. Not a failure |

`PASS` is about the record, not about the session: the status (`completed`, `aborted`, `crashed`) is
printed next to it. The exit code is 1 when any folder is `FAIL` or `INCOMPLETE`.

A video that the recorder was still writing when the session ended is reported as changed. Since
VA_center_opt 1.19.1 the session ends only after the recorder has finished every video, on every way
a VA or VF test can end, so this points at an older version or at a file changed later.

## Unfinished videos

*1.19.1.* An mp4 is playable only after the recorder has finished it. If the program is killed while
it records (Task Manager, power loss), the videos are left without their index and no player opens
them, although every frame is in the file. Run, on a **copy** of the session folder:

```
python tools/recover_unfinished_videos.py <session folder> [--size webcam_video.mp4=1280x720]
```

It writes playable copies to `<session folder>_recovered/` (same file names) and never changes the
session folder. For each video it prints the frames recovered and the rows of its timestamp CSV; a
finished video is only counted, not copied, so the same command counts the frames of a good session.
A killed session can have fewer rows than frames: the last rows were still in the program's memory
when it died (about a second of them since 1.19.1, more before). The rows that are there belong to
the first frames, in order (by position, not by `frame_index`); the frames after the last row have
no timestamp.
The frame size is not in an unfinished file: screen from `screen_meta.json`, Sol 1328x1200, webcam
640x480. Give `--size` for a video recorded at another size; a wrong size gives a garbled video.
Move the `_recovered` folder out of `VA_output/` / `VF_output/` once checked: it is not a session.
The tool needs the repository and its Python environment; it is not in the release zip.

*replayer 1.3.1.* The replayer does the same by itself when it opens such a session (the method is
in `ntuh/recording/video_recovery.py`, shared with the tool): it uses a copy the tool already made in
`<session folder>_recovered/`, or makes one in `%LOCALAPPDATA%\NTUH_EyeTracking\replayer_repaired_videos\`
of that computer, never in or next to the session folder, and says which videos it repaired. With
no playable video at all the session opens from its timestamp CSVs, with the gaze data and trials.

## Rescoring

*1.9.0.* When a software fix changes how a result is computed, sessions already collected are scored
again instead of collected again:

```
python tools/rescore_session.py <session folder> [--out <folder>]
```

| Kind | Reads | Computes |
|------|-------|----------|
| `va` | `trial_events.csv`, and the threshold rule and conversion in `session_meta.json` → `config` | The content of `va_result.json` |
| `accuracy_test` | `accuracy_data.csv` | `summary` and `meta.result` of `accuracy_report.json` |

- The session folder is only read. The output is
  `<out>/<session id>/rescore_<app version>.json`; `<out>` defaults to a `_derived` folder next to the
  session folder (for example `VA_output/_derived/`) and may not be inside it.
- The output records the program version and build that did the rescoring (`rescored_with`), the
  version that recorded the session, the sha256 of every input file, the new `result`, and
  `identical_to_saved`: whether it equals the result the session saved (`app_version` is not compared).
- Rescoring with the version that recorded the session gives `identical_to_saved: true`. The exit code
  is 0 when identical, 1 when different or when the session saved no result, 2 when the folder cannot
  be rescored.
- A VA trial that raised an exception moved the staircase but is not in `trial_events.csv`; such a
  session (it has an `exception` event with `where: trial`) can rescore differently.
- Mapping the gaze samples again, with another homography or offset, needs the full-rate samples of
  bundle v2.
- For one table of many VA tests, also from before the bundle, use `python tools/va_results_table.py`
  ([VA result table](VA_center_opt.md#va-result-table); the VA test writes it itself since 1.20.0). It
  refuses a session with such an exception.

## Compatibility

- Bundle v1 file names and columns never change. Bundle v2 (full-rate samples, homography log, scene
  video) only adds files or appends columns, and raises `bundle.version` to 2 (accuracy test since
  1.12.0, Sol 2D calibration since 1.17.0). A folder of version 1 needs no v2 files to pass the check.
- The **accuracy-test folder** is now created when the test starts and named after the start time. It
  used to be created with the report and named after the end time. `accuracy_report.json` →
  `meta.timestamp` is still the end time; the new `meta.started_at` is the start. An accuracy test
  aborted before the first point now leaves a folder (with `session_meta.json`, `events.csv` and
  `console.log`, but no report).
- A folder written by 1.7.0 has no result file, and a VF folder written by 1.8.0 has none either, so
  the check tool reports such a completed VA or VF session as `FAIL` (missing `va_result.json` /
  `vf_result.json`).
