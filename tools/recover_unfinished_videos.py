# -*- coding: utf-8 -*-
"""Make playable copies of the videos of a session whose recording never finished
(doc/session_bundle.md, "Unfinished videos").

    python tools/recover_unfinished_videos.py <session folder> [--size webcam_video.mp4=1280x720]

An mp4 gets its index (the moov box) only when the recording is finished. Without it no player can
open the file, but the frames are all in its mdat box. This tool puts the MPEG-4 header that a
fresh OpenCV clip of the same size carries in front of those frames, decodes them and writes a new
mp4 to <session folder>_recovered/ (same file names). The session folder is only read. A finished
video is not copied: for it, and for each recovered one, the tool prints its frame count next to
the row count of its timestamp CSV (so it also counts the frames of a good session).

The frame size cannot be read from an unfinished file: screen from screen_meta.json, Sol 1328x1200,
webcam 640x480; --size for a video recorded at another size (a wrong size decodes into garbage).
Exit code 0 when every unfinished video came back, 1 when one did not, 2 for bad arguments.
OpenCV only: field laptops have no ffmpeg.
"""
import argparse
import csv
import sys
from pathlib import Path

if __package__ in (None, ""):                 # run as a script: make the repo importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ntuh.recording.video_recovery import (  # noqa: E402  (shared with the replayer)
    VIDEOS, mdat_payload, rebuild, screen_size, top_boxes)


def timestamp_rows(path):
    if not path.is_file():
        return None
    with open(path, newline="", encoding="utf-8") as f:
        return max(0, sum(1 for _ in csv.reader(f)) - 1)


def recover(folder, sizes=None):
    """Recover every unfinished video of one session folder; returns the exit code. sizes:
    {video file name: (w, h)} for a video not recorded at the size VIDEOS expects."""
    folder = Path(folder)
    out_dir = folder.parent / (folder.name + "_recovered")
    code = 0
    for name, (ts_name, size) in VIDEOS.items():
        size = (sizes or {}).get(name) or size or screen_size(folder)
        src = folder / name
        if not src.is_file():
            print(f"{name}: not in the folder")
            continue
        rows = timestamp_rows(folder / ts_name)
        data = src.read_bytes()
        boxes = top_boxes(data)
        if "moov" in boxes:
            import cv2
            cap = cv2.VideoCapture(str(src))
            frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            print(f"{name}: finished, {frames} frames; {ts_name}: {rows} rows")
            continue
        if "mdat" not in boxes:
            print(f"{name}: no frames found (no mdat box), not recovered")
            code = 1
            continue
        payload = mdat_payload(data)
        if (out_dir / name).exists():
            print(f"{name}: {out_dir / name} already exists, not overwritten")
            code = 1
            continue
        if size is None:
            print(f"{name}: frame size unknown (no screen_meta.json): give it with --size")
            code = 1
            continue
        out_dir.mkdir(exist_ok=True)
        n, vops = rebuild(payload, size, out_dir / name)
        if n < vops - 1:                         # the last frame is often cut in half
            code = 1
        # A wrong size still decodes, into garbage: the size is printed so it can be checked.
        print(f"{name}: {n} of {vops} frames recovered at {size[0]}x{size[1]}; {ts_name}: {rows} rows"
              f" -> {out_dir / name}")
    return code


def main(argv=None):
    ap = argparse.ArgumentParser(description="Playable copies of the unfinished videos of a session.")
    ap.add_argument("folder", help="one session folder (only read)")
    ap.add_argument("--size", action="append", default=[], metavar="VIDEO=WxH",
                    help="frame size of a video recorded at another size, e.g. webcam_video.mp4=1280x720")
    args = ap.parse_args(argv)
    if not Path(args.folder).is_dir():
        print(f"ERROR: not a folder: {args.folder}", file=sys.stderr)
        return 2
    try:
        sizes = {k: tuple(int(v) for v in wh.lower().split("x"))
                 for k, wh in (s.split("=", 1) for s in args.size)}
    except ValueError:
        print("ERROR: --size takes VIDEO=WxH, e.g. webcam_video.mp4=1280x720", file=sys.stderr)
        return 2
    return recover(args.folder, sizes)


if __name__ == "__main__":
    sys.exit(main())
