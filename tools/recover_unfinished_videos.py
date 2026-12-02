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
import json
import struct
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

VOP = b"\x00\x00\x01\xb6"          # start code of one MPEG-4 Part 2 frame
VOS = b"\x00\x00\x01\xb0"          # start of the decoder header (DecoderSpecificInfo)
# video -> (timestamp CSV, frame size the recorder writes; the screen size is in screen_meta.json)
VIDEOS = {"screen_record.mp4": ("screen_video_timestamp.csv", None),
          "sol_video.mp4": ("sol_video_timestamp.csv", (1328, 1200)),
          "webcam_video.mp4": ("webcam_video_timestamp.csv", (640, 480))}


def top_boxes(data):
    """{box type: (payload start, end)} of the top-level boxes; a size field 0 runs to the end."""
    boxes, pos = {}, 0
    while pos + 8 <= len(data):
        size, kind = struct.unpack(">I4s", data[pos:pos + 8])
        head = 8
        if size == 1:
            size, head = struct.unpack(">Q", data[pos + 8:pos + 16])[0], 16
        elif size == 0:
            size = len(data) - pos
        if size < head:
            break
        boxes.setdefault(kind.decode("latin-1"), (pos + head, min(pos + size, len(data))))
        pos += size
    return boxes


def decoder_header(size, tmp):
    """The DecoderSpecificInfo (descriptor tag 0x05) of a 2-frame OpenCV mp4v clip of this size."""
    w, h = size
    ref = str(Path(tmp) / f"ref_{w}x{h}.mp4")
    writer = cv2.VideoWriter(ref, cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (w, h))
    for _ in range(2):
        writer.write(np.zeros((h, w, 3), np.uint8))
    writer.release()
    data = Path(ref).read_bytes()
    start = data.find(VOS, data.find(b"esds"))
    for tag in range(start - 5, start):      # tag 0x05, then a length of 1 to 4 bytes
        if data[tag] != 0x05:
            continue
        length, i = 0, tag + 1
        while i < start:
            length = (length << 7) | (data[i] & 0x7F)
            i += 1
            if not data[i - 1] & 0x80:
                break
        if i == start:
            return data[start:start + length]
    raise RuntimeError(f"no decoder header in the {w}x{h} reference clip")


def decode(raw, out):
    """Decode a raw MPEG-4 stream into a new mp4; returns the number of frames."""
    cap, writer, n = cv2.VideoCapture(str(raw)), None, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if writer is None:
            writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), 30.0,
                                     (frame.shape[1], frame.shape[0]))
        writer.write(frame)
        n += 1
    cap.release()
    if writer is not None:
        writer.release()
    return n


def timestamp_rows(path):
    if not path.is_file():
        return None
    with open(path, newline="", encoding="utf-8") as f:
        return max(0, sum(1 for _ in csv.reader(f)) - 1)


def screen_size(folder):
    try:
        meta = json.loads((folder / "screen_meta.json").read_text(encoding="utf-8"))
        return int(meta["screen_video_width"]), int(meta["screen_video_height"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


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
            cap = cv2.VideoCapture(str(src))
            frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            print(f"{name}: finished, {frames} frames; {ts_name}: {rows} rows")
            continue
        if "mdat" not in boxes:
            print(f"{name}: no frames found (no mdat box), not recovered")
            code = 1
            continue
        payload = data[slice(*boxes["mdat"])]
        vops = payload.count(VOP)
        if (out_dir / name).exists():
            print(f"{name}: {out_dir / name} already exists, not overwritten")
            code = 1
            continue
        if size is None:
            print(f"{name}: frame size unknown (no screen_meta.json): give it with --size")
            code = 1
            continue
        out_dir.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw.m4v"
            raw.write_bytes(decoder_header(size, tmp) + payload)
            n = decode(raw, out_dir / name)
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
