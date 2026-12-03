# -*- coding: utf-8 -*-
"""The replayer opens a session whose videos were never finished (the 2026-10-30 field session:
the program was killed, all three mp4s had no index, and replayer 1.2.0 refused the whole session
with "No valid timestamp data found"). ntuh/recording/video_recovery.playable_video() hands the
replayer a repaired copy in a cache folder and never writes into or next to the session folder.
Synthetic frames only."""
import csv
import hashlib
import struct
from pathlib import Path

import cv2
import numpy as np
import pytest

from ntuh.recording import video_recovery as vr

W, H = 64, 48


def clip(path, n):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (W, H))
    for i in range(n):
        w.write(np.random.default_rng(i).integers(0, 256, (H, W, 3), np.uint8))
    w.release()


def unfinished(src, dst):
    """What a killed recording leaves: ftyp + mdat with size field 0, no moov box."""
    data = src.read_bytes()
    boxes = vr.top_boxes(data)
    start, end = boxes["mdat"]
    dst.write_bytes(data[:boxes["ftyp"][1]] + struct.pack(">I4s", 0, b"mdat") + data[start:end])


def frames_in(path):
    cap = cv2.VideoCapture(str(path))
    n = 0
    while cap.read()[0]:
        n += 1
    cap.release()
    return n


def snapshot(folder):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.rglob("*") if p.is_file()}


def session(tmp_path, n=20):
    """A VA session folder whose screen video was never finished; screen size in screen_meta.json."""
    folder = tmp_path / "VA_output" / "VA_s01_sess1_20261030_164024"
    folder.mkdir(parents=True)
    (folder / "screen_meta.json").write_text(
        f'{{"screen_width": {W}, "screen_height": {H}, "screen_video_width": {W}, '
        f'"screen_video_height": {H}}}', encoding="utf-8")
    clip(tmp_path / "clip.mp4", n)
    unfinished(tmp_path / "clip.mp4", folder / "screen_record.mp4")
    with open(folder / "screen_video_timestamp.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["frame_index", "timestamp"])
        for i in range(n - 2):                       # a killed run loses the last rows
            wr.writerow([i, 1793349624.0 + i / 30])
    return folder


def test_unfinished_and_finished_videos_are_told_apart(tmp_path):
    clip(tmp_path / "done.mp4", 5)
    unfinished(tmp_path / "done.mp4", tmp_path / "cut.mp4")
    assert not vr.is_unfinished(tmp_path / "done.mp4")
    assert vr.is_unfinished(tmp_path / "cut.mp4")


def test_a_finished_video_is_played_as_it_is(tmp_path):
    folder = tmp_path / "VA_s01_sess1"
    folder.mkdir()
    clip(folder / "webcam_video.mp4", 5)
    path, note = vr.playable_video(folder, "webcam_video.mp4", cache_root=tmp_path / "cache")
    assert Path(path) == folder / "webcam_video.mp4" and note is None
    assert not (tmp_path / "cache").exists()


def test_an_unfinished_video_is_repaired_into_the_cache_once(tmp_path):
    folder = session(tmp_path)
    before = snapshot(folder.parent)
    calls = []
    path, note = vr.playable_video(folder, "screen_record.mp4", cache_root=tmp_path / "cache",
                                   progress=lambda *a: calls.append(a))
    assert Path(path).is_relative_to(tmp_path / "cache")
    assert frames_in(path) == 20
    assert "repaired 20 of 20 frames" in note
    assert snapshot(folder.parent) == before                 # nothing written in or next to it
    assert not list((tmp_path / "cache").rglob("*.part.mp4"))
    again, note2 = vr.playable_video(folder, "screen_record.mp4", cache_root=tmp_path / "cache")
    assert again == path and "playing the repaired copy" in note2


def test_a_copy_made_by_the_recovery_tool_is_used(tmp_path):
    folder = session(tmp_path)
    tool_copy = folder.parent / (folder.name + "_recovered") / "screen_record.mp4"
    tool_copy.parent.mkdir()
    clip(tool_copy, 20)
    path, note = vr.playable_video(folder, "screen_record.mp4", cache_root=tmp_path / "cache")
    assert Path(path) == tool_copy and "repaired copy" in note
    assert not (tmp_path / "cache").exists()


@pytest.mark.parametrize("content", [b"", b"garbage"])
def test_a_video_without_frames_is_reported_not_raised(tmp_path, content):
    folder = tmp_path / "VA_s01_sess1"
    folder.mkdir()
    (folder / "sol_video.mp4").write_bytes(content)
    path, note = vr.playable_video(folder, "sol_video.mp4", cache_root=tmp_path / "cache")
    assert path is None and "not shown" in note


def test_the_screen_size_comes_from_screen_meta_and_is_unknown_without_it(tmp_path):
    folder = session(tmp_path)
    assert vr.expected_size(folder, "screen_record.mp4") == (W, H)
    (folder / "screen_meta.json").unlink()
    path, note = vr.playable_video(folder, "screen_record.mp4", cache_root=tmp_path / "cache")
    assert path is None and "frame size is unknown" in note


def test_the_replayer_opens_the_session_with_repaired_or_without_videos(tmp_path, monkeypatch):
    pytest.importorskip("pandas")
    pytest.importorskip("PyQt6.QtWidgets")
    from PyQt6.QtWidgets import QApplication
    from ntuh.replayer.playback_engine import PlaybackEngine

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "appdata"))
    app = QApplication.instance() or QApplication([])      # a QWidget needs one
    assert app is not None
    folder = session(tmp_path)
    eng = PlaybackEngine()
    assert eng.load_session(str(folder))
    assert eng.controllers["screen"].valid and len(eng.video_notes) == 1
    assert eng.duration == pytest.approx(17 / 30)

    (folder / "screen_record.mp4").write_bytes(b"garbage")   # nothing left to repair
    assert eng.load_session(str(folder))                     # gaze and trials still open
    assert "screen" not in eng.controllers and eng.duration == pytest.approx(17 / 30)
