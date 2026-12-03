# -*- coding: utf-8 -*-
"""The end of a recording (poppin-mice/ntuh-eyetracking-qc#35): Recorder.close() leaves playable
videos and complete timestamp CSVs, waits for a slow encoder, and the session bundle is finished
after it; tools/recover_unfinished_videos.py restores an mp4 that never got its index (moov).
Synthetic frames only."""
import csv
import hashlib
import struct
import time
from pathlib import Path

import cv2
import numpy as np

from ntuh.recording import recorder as rec_mod
from ntuh.recording import session_bundle as sb
from tools import check_session_bundle as chk
from tools import recover_unfinished_videos as rv

W, H = 64, 48


def frame(i):
    return np.full((H, W, 3), (i * 7) % 256, np.uint8)


def frames_in(path):
    cap = cv2.VideoCapture(str(path))
    n = 0
    while cap.read()[0]:
        n += 1
    cap.release()
    return n


def rows_in(path):
    with open(path, newline="", encoding="utf-8") as f:
        return len(list(csv.reader(f))) - 1


def record(root, n):
    rec = rec_mod.Recorder(output_dir=str(root), subject_id="s01", is_va=True)
    for i in range(n):
        rec.process_and_record(frame(i), None)
    return rec


def snapshot(folder):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.rglob("*") if p.is_file()}


# ---------- Recorder.close() ----------
def test_close_leaves_a_playable_video_with_one_timestamp_row_per_frame(tmp_path):
    rec = record(tmp_path, 40)
    rec.close()
    folder = Path(rec.session_dir)
    assert frames_in(folder / "webcam_video.mp4") == 40
    assert rows_in(folder / "webcam_video_timestamp.csv") == 40


def test_close_twice_is_safe_and_close_open_recorders_closes_the_rest(tmp_path):
    rec = record(tmp_path, 10)
    assert rec in rec_mod._open_recorders
    rec_mod.close_open_recorders()           # what the app does when a test flow raised
    assert rec not in rec_mod._open_recorders
    rec.close()
    assert frames_in(f"{rec.session_dir}/webcam_video.mp4") == 10


def test_a_slow_encoder_is_waited_for_and_the_bundle_is_finished_after_it(bundle_app, monkeypatch):
    """The 20261030 case: a backlog longer than the old 5 s limit. close() must not return before
    the last frame is written, so the manifest finish() writes stays true."""
    real = cv2.VideoWriter

    class SlowWriter:
        def __init__(self, *args):
            self._w = real(*args)

        def write(self, img):
            time.sleep(0.05)
            self._w.write(img)

        def release(self):
            self._w.release()

    monkeypatch.setattr(rec_mod.cv2, "VideoWriter", SlowWriter)
    rec = record(bundle_app / "VA_output", 130)           # 130 x 0.05 s = 6.5 s of backlog
    bundle = sb.start(rec.session_dir, "va", cfg={"user_name": "s01"})
    t0 = time.time()
    rec.close()
    assert time.time() - t0 > 5.0
    assert not rec.thread_webcam.is_alive()
    bundle.finish("aborted", "operator_q")

    folder = bundle.folder
    assert frames_in(folder / "webcam_video.mp4") == 130
    assert rows_in(folder / "webcam_video_timestamp.csv") == 130
    assert chk.check_session(folder)["verdict"] == "PASS"
    before = snapshot(folder)
    time.sleep(1.0)
    assert snapshot(folder) == before
    assert chk.check_session(folder)["verdict"] == "PASS"


def test_timestamp_csv_is_flushed_while_recording(tmp_path):
    """A hard kill loses at most about a second of timestamp rows."""
    rec = record(tmp_path, 5)
    time.sleep(1.2)
    rec.process_and_record(frame(5), None)
    time.sleep(0.5)
    try:
        assert rows_in(f"{rec.session_dir}/webcam_video_timestamp.csv") == 6
    finally:
        rec.close()


# ---------- recovery tool ----------
def unfinished_copy(src, dst):
    """What a killed recording leaves: ftyp + mdat with size field 0, no moov box."""
    data = src.read_bytes()
    boxes = rv.top_boxes(data)
    start, end = boxes["mdat"]
    dst.write_bytes(data[:boxes["ftyp"][1]] + struct.pack(">I4s", 0, b"mdat") + data[start:end])


def test_recovery_restores_every_frame_and_leaves_the_session_folder_alone(tmp_path, capsys):
    rec = record(tmp_path / "VA_output", 30)
    rec.close()
    finished = tmp_path / "finished.mp4"
    folder = Path(rec.session_dir)
    (folder / "webcam_video.mp4").replace(finished)
    unfinished_copy(finished, folder / "webcam_video.mp4")
    assert frames_in(folder / "webcam_video.mp4") == 0       # no player can open it
    before = snapshot(folder)

    assert rv.main([str(folder), "--size", f"webcam_video.mp4={W}x{H}"]) == 0

    out = folder.parent / (folder.name + "_recovered") / "webcam_video.mp4"
    assert frames_in(out) == 30
    assert snapshot(folder) == before
    assert f"30 of 30 frames recovered at {W}x{H}" in capsys.readouterr().out


def test_a_recording_cut_in_the_middle_of_a_frame_loses_only_that_frame(tmp_path):
    """A killed program: the last frame is half written. The screen size is read from
    screen_meta.json, as the recorder writes it."""
    folder = tmp_path / "VA_s01_sess1_20261030_164024"
    folder.mkdir()
    (folder / "screen_meta.json").write_text(
        f'{{"screen_video_width": {W}, "screen_video_height": {H}}}', encoding="utf-8")
    clip = tmp_path / "clip.mp4"
    w = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (W, H))
    for i in range(12):
        w.write(np.random.default_rng(i).integers(0, 256, (H, W, 3), np.uint8))
    w.release()
    unfinished_copy(clip, folder / "screen_record.mp4")
    data = (folder / "screen_record.mp4").read_bytes()
    (folder / "screen_record.mp4").write_bytes(data[:-200])
    assert rv.main([str(folder)]) == 0
    out = tmp_path / (folder.name + "_recovered") / "screen_record.mp4"
    assert frames_in(out) in (11, 12)
    cap = cv2.VideoCapture(str(out))
    assert cap.read()[1].shape == (H, W, 3)
    cap.release()

def test_a_finished_video_is_only_counted_not_copied(tmp_path, capsys):
    rec = record(tmp_path, 8)
    rec.close()
    assert rv.main([rec.session_dir]) == 0
    assert "webcam_video.mp4: finished, 8 frames; webcam_video_timestamp.csv: 8 rows" in capsys.readouterr().out
    assert not (tmp_path / (Path(rec.session_dir).name + "_recovered")).exists()


def test_close_calls_on_wait_while_the_encoder_is_still_writing(tmp_path, monkeypatch):
    """The flows pass saving_videos_notice() so the windows keep answering while the videos are
    finished; a slow encoder must get on_wait calls, and the practice recorder must accept it."""
    real_writer = cv2.VideoWriter

    class SlowWriter:
        def __init__(self, *a, **k):
            self._w = real_writer(*a, **k)

        def write(self, f):
            time.sleep(0.25)
            return self._w.write(f)

        def release(self):
            self._w.release()

    monkeypatch.setattr(rec_mod.cv2, "VideoWriter", SlowWriter)
    rec = record(tmp_path, 6)
    calls = []
    rec.close(on_wait=lambda: calls.append(1))
    assert frames_in(Path(rec.session_dir) / "webcam_video.mp4") == 6
    assert len(calls) >= 5                     # about 10 a second during ~1.5 s of writing
    rec_mod.DummyRecorder().close(on_wait=lambda: None)
