# Calibration - Webcam Eye Tracking Calibration

Creates user-specific calibration profiles for the webcam-based eye tracker. Must be run before using VA_center_opt with webcam tracking.

## Overview

The calibration program displays a series of targets on screen. The user looks at each target and presses SPACE to confirm. The program trains an SVR (Support Vector Regression) model that maps the user's eye features to screen coordinates.

## Quick Start

1. **Launch** - Double-click `calibration.exe` (or `run_debug.bat` for error output)
2. **Configure** - Enter the participant code (e.g. `s01`, never a real name) and settings
3. **Calibrate** - Click "Start calibration" and follow the on-screen targets

## Settings

| Setting | Description | Default |
|---------|-------------|---------|
| Participant code | Participant **code** (e.g. `s01`), never a real name. It names the profile folder `<code>_<points>pt`. *1.5.1:* Start refuses anything but a code of 1-3 letters and 2-3 digits (the VA start screen's default format) or `anonymous`; the field was called "User name" | anonymous |
| Select Camera | Webcam device index | 0 |
| Calibration points | Number of calibration targets: 5, 9, or 13 | 9 |
| Calibration image | Optional custom target image (from `calibration_images/`) | (default dot) |
| Image size (px) | Size of the calibration target, capped per screen (see below) | 100 |
| GUI font size | Text size of this settings window; applies as you change it | system default |

One number, not width x height: the target is always drawn to fit its box while keeping the
image's own proportions, so a second dimension could never change what appears on screen.

The corner targets sit close to the screen edge, and the image is drawn centred on each
target, so an oversized image is cut off there. The size is therefore capped to what fits on
the **selected screen** — the smaller of `screen width x 50 / 1920` and
`screen height x 50 / 1080`, doubled — e.g. **100 px** at 1920x1080, **72 px** at 1366x768,
**166 px** at 3200x2000, **200 px** at 4K. The cap is always shown next to the size box and
the size can never exceed it: the up arrow stops there, typing a larger number snaps to it
(the cap flashes red to show why), and a value restored from settings that is too big for the
current screen is reduced on the spot. **Picking a calibration screen sets the size to that
screen's cap**, so switching monitors gives you the largest target that fits; adjust it down
afterwards if you want a smaller one. The target is never shifted inwards to fit: its centre
must stay exactly on the calibration point.

## Calibration Process

### Step 1: Camera Preview

A camera preview window appears showing four panels: raw camera feed, detected face region, left eye, and right eye. Verify that the webcam can see your face and both eyes clearly.

Press **SPACE** to proceed when ready.

### Step 2: Guidance Screen

An instruction screen displays: *"Please look at the dot. Press 'SPACE' to continue."*

Press **SPACE** to begin calibration.

### Step 3: Calibration Point Collection (Automatic)

A calibration target (dot or custom image) appears at different positions on the screen with a progress counter (0-100%). A beep sounds each time the target moves.

1. Look directly at the target
2. Keep your eyes open - **do not blink** (blinked frames are rejected)
3. The progress counter advances automatically as valid gaze data is collected
4. After reaching 100%, the target moves to the next position
5. **No key press needed** - collection is fully automatic

For 5-point calibration, the targets appear at: center, top-left, top-right, bottom-left, bottom-right, then center again. Each point takes approximately 3-4 seconds.

### Step 4: Model Fitting

The screen displays *"Calibration model is fitting. Please wait."* while the SVR model trains (1-3 seconds).

### Step 5: Results Review

A visualization is displayed showing:
- **Red dots** - ground truth positions (where the targets were)
- **Green dots** - predicted positions (where the model thinks you looked)
- **Gray lines** - connecting each pair to show error

If the green dots are close to the red dots, calibration is good. If they are far apart or scattered, retry.

- Press **SPACE** to accept the calibration
- Press **R** to redo calibration

### Step 6: Save

The calibration profile is saved automatically and a confirmation dialog appears.

## Keyboard Controls

| Key | Action |
|-----|--------|
| SPACE | Proceed through preview/guidance screens; accept calibration result |
| R | Retry calibration (on results screen) |
| ESC | Cancel calibration |

## Output

Calibration profiles are saved **next to `calibration.exe`**, in:

```
calibration_profiles/{username}_{points}pt/
```

Example: code `s01` with 9 points creates `calibration/calibration_profiles/s01_9pt/`

Since 1.3.0 everything the program prints is also kept in `logs/console_<date>_<time>.log` next to
`calibration.exe`.

Since 1.4.0 every run, also one cancelled with Q, writes its own folder
`calibration_sessions/{username}_{points}pt_<date>_<time>/` next to `calibration.exe`: the settings,
every camera frame of the calibration with its timestamp and whether it was used, statistics per
point, the training set, gazefollower's log, and a copy (with sha256) of the model it saved. The
profile folder above is still overwritten in place; the run folders keep the earlier models. See
[session_bundle.md](session_bundle.md#webcam-calibration-runs). When the model could not be saved,
a "Not saved" dialog says so (it used to say "Done").

> **To use a profile in VA_center_opt:** the finished profile is **copied automatically** into
> `VA_center_opt/calibration_profiles/{username}_{points}pt/` when that folder exists next to
> `calibration/` (the standard release layout) — the "Done" dialog lists both paths. If the copy
> is skipped (custom layout, output folder moved), copy the folder by hand. Then select that
> `{username}_{points}pt` folder itself in VA_center_opt's **Webcam tab → Calibration Folder**:
> VA_center_opt does not pick the profile by User Name, and a folder without a profile makes it
> fall back to `anonymous_9pt` without a warning.

## Included Calibration Images

The `calibration_images/` folder (next to `calibration.exe`) contains optional target images. You
can drop your own images into this folder to use them as calibration targets.

## Tips

- Use **9 points** for a good balance of accuracy and speed
- Keep your head stable during the entire calibration
- Ensure good, consistent lighting on your face
- The webcam should clearly see both eyes
- Re-calibrate if you change seating position or distance
- Use the same camera index in both calibration and VA_center_opt

## Troubleshooting

| Problem | Solution |
|---------|----------|
| Camera not found | Close other camera apps, try index 0, 1, or 2 |
| Poor calibration accuracy | Ensure good lighting, stable head, clear eye visibility |
| Profile not loading in VA_center_opt | Check that VA_center_opt's Webcam tab → Calibration Folder points at the participant's own `<code>_<points>pt` folder (not its parent) |
