# -*- coding: utf-8 -*-
"""Playable copies of session videos whose recording never finished (doc/session_bundle.md,
"Unfinished videos").

An mp4 gets its index (the moov box) only when the recorder finishes it. If the program is killed
while it records, no player can open the file, but every frame is in its mdat box. A copy is made by
putting the MPEG-4 header that a fresh OpenCV clip of the same size carries in front of those frames,
decoding them and writing a new mp4. The session folder is only read.

Used by tools/recover_unfinished_videos.py (copies into <session>_recovered/) and by the replayer,
which repairs an unfinished video by itself when it opens the session (copies into a cache folder of
the user, never into the session folder or next to it). OpenCV only: field laptops have no ffmpeg.
"""
import hashlib
import json
import os
import struct
import tempfile
from pathlib import Path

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


def box_types(path):
    """The top-level box types of a file, read from the box headers only (no full read)."""
    kinds, pos = set(), 0
    end = os.path.getsize(path)
    with open(path, "rb") as f:
        while pos + 8 <= end:
            f.seek(pos)
            head = f.read(16)
            size, kind = struct.unpack(">I4s", head[:8])
            hlen = 8
            if size == 1:
                if len(head) < 16:
                    break
                size, hlen = struct.unpack(">Q", head[8:16])[0], 16
            elif size == 0:
                size = end - pos
            if size < hlen:
                break
            kinds.add(kind.decode("latin-1"))
            pos += size
    return kinds


def is_unfinished(path):
    """True for an mp4 without its index (moov box): the recording was never finished."""
    try:
        return "moov" not in box_types(path)
    except (OSError, struct.error):
        return False


def decoder_header(size, tmp):
    """The DecoderSpecificInfo (descriptor tag 0x05) of a 2-frame OpenCV mp4v clip of this size."""
    import cv2
    import numpy as np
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


def decode(raw, out, progress=None, total=0):
    """Decode a raw MPEG-4 stream into a new mp4; returns the number of frames.
    progress(done, total) is called every 30 frames."""
    import cv2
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
        if progress and n % 30 == 0:
            progress(n, total)
    cap.release()
    if writer is not None:
        writer.release()
    return n


def screen_size(folder):
    try:
        meta = json.loads((Path(folder) / "screen_meta.json").read_text(encoding="utf-8"))
        return int(meta["screen_video_width"]), int(meta["screen_video_height"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def expected_size(folder, name):
    """Frame size the recorder wrote this video at, or None when it cannot be known."""
    return VIDEOS.get(name, (None, None))[1] or (screen_size(folder) if name == "screen_record.mp4" else None)


def mdat_payload(data):
    """The frames (mdat payload) of an unfinished mp4's bytes, or None."""
    boxes = top_boxes(data)
    return data[slice(*boxes["mdat"])] if "mdat" in boxes else None


def rebuild(payload, size, out, progress=None):
    """Write the frames of an mdat payload, decoded at size, to a new mp4 at out.
    Returns (frames written, frames found in the payload)."""
    vops = payload.count(VOP)
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "raw.m4v"
        raw.write_bytes(decoder_header(size, tmp) + payload)
        n = decode(raw, out, progress, vops)
    return n, vops


def default_cache_root():
    """Where the replayer keeps its repaired copies: the user's local app data, else the temp folder."""
    base = os.environ.get("LOCALAPPDATA") or tempfile.gettempdir()
    return Path(base) / "NTUH_EyeTracking" / "replayer_repaired_videos"


def _frame_count(path):
    import cv2
    cap = cv2.VideoCapture(str(path))
    try:
        return int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.isOpened() else 0
    finally:
        cap.release()


def playable_video(folder, name, cache_root=None, progress=None):
    """The path the replayer should play for <folder>/<name>, and a note for the user (None when the
    video is fine). An unfinished video is replaced by a repaired copy: one the tool already made in
    <folder>_recovered/, else one in the cache, which is made now when it is not there yet (about
    10-30 s per video). The session folder is never written to. Returns (None, note) when the video
    cannot be repaired, and (None, None) when the file is not there."""
    folder = Path(folder)
    src = folder / name
    if not src.is_file():
        return None, None
    if not is_unfinished(src):
        return str(src), None
    key = hashlib.sha1(str(folder.resolve()).lower().encode("utf-8")).hexdigest()[:10]
    cache_dir = Path(cache_root or default_cache_root()) / f"{folder.name}_{key}"
    # The copy is named after the size of the file it was made from, so a changed file is repaired again.
    cached = cache_dir / f"{Path(name).stem}.{src.stat().st_size}.mp4"
    for cand in (folder.parent / (folder.name + "_recovered") / name, cached):
        if cand.is_file() and not is_unfinished(cand) and _frame_count(cand) > 0:
            return str(cand), f"{name}: the recording was not finished; playing the repaired copy {cand}"
    size = expected_size(folder, name)
    if size is None:
        return None, f"{name}: the recording was not finished and its frame size is unknown; not shown"
    try:
        payload = mdat_payload(src.read_bytes())
        if payload is None:
            return None, f"{name}: the recording was not finished and holds no frames; not shown"
        cache_dir.mkdir(parents=True, exist_ok=True)
        part = cache_dir / (Path(name).stem + ".part.mp4")
        n, vops = rebuild(payload, size, part,
                          (lambda done, total: progress(name, done, total)) if progress else None)
        if n == 0:
            part.unlink(missing_ok=True)
            return None, f"{name}: the recording was not finished and could not be repaired; not shown"
        os.replace(part, cached)
    except (OSError, RuntimeError, MemoryError) as e:
        return None, f"{name}: the recording was not finished; repairing it failed ({e}); not shown"
    return str(cached), f"{name}: the recording was not finished; repaired {n} of {vops} frames into {cached}"
