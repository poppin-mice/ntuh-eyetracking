"""Settings/configuration window (the operator setup GUI) for the VA/VF suite.

Extracted verbatim from VA_center_opt.py (no behaviour change).
"""
import ctypes
import json
import os
import queue
import threading
import time
import traceback
from pathlib import Path
import tkinter as tk
from tkinter import ttk, colorchooser, filedialog, messagebox, simpledialog, font as tkfont

import cv2
import numpy as np
import pygame

import gazefollower.face_alignment.MediaPipeFaceAlignment as mpa
from gazefollower import GazeFollower
from gazefollower.misc import DefaultConfig
from gazefollower.calibration import SVRCalibration
from gazefollower.camera import WebCamCamera

from ntuh.recording.recorder import Recorder
from ntuh.recording import session_bundle
from ntuh.ui import target_sprite
from ntuh.common.app_env import APP_DIR, LAST_SETTINGS_FILE
from ntuh.common.optics import px_to_cm, screen_width_deg_from_cm
from ntuh.version import get_version
from ntuh.vavf import va_scoring
from ntuh.common.pygame_utils import ensure_pygame_focus
from ntuh.common.win_monitors import (centered_on_monitor_at, get_monitor_info_windows,
                                      monitor_dpi_scale, screen_options, valid_screen_option)
from ntuh.ui.face_overlay import (
    draw_face_quality_overlay,
    _GUIDE_OVAL_SIZE_FRAC, _GUIDE_OVAL_BOTTOM_X_FRAC, _GUIDE_OVAL_BOTTOM_Y_FRAC,
)
from ntuh.ui.widgets import Camera, ScrollableFrame
from ntuh.ui.calib_status import draw_calib_status
from ntuh.sol import calib_gate, stability
from ntuh.common import identity
from ntuh.sol import offset_choice
from ntuh.sol import profile_delete
from ntuh.sol import sol2d_profiles
from ntuh.tracking.sol_session import run_sol_worker

try:
    from ntuh.sol.connector import SolConnector, SDK_AVAILABLE
    from ntuh.sol.projector import ScreenProjector3D, create_calibration_assets
except ImportError:
    SDK_AVAILABLE = False

try:
    from ntuh.sol.offset_calibration_2d import (
        Sol2DOffsetCalibrator, Sol2DOffsetModel,
        load_sol_2d_offset, save_sol_2d_offset,
        sample_stats, calib_point_rows, write_calib_points,
        CALIBRATION_POSITIONS_2D, compute_safe_calibration_positions,
        OFFSET_MODE_PIXEL, OFFSET_MODE_ANGULAR, OFFSET_MODE_SCREEN,
    )
    SOL_2D_OFFSET_AVAILABLE = True
except ImportError:
    SOL_2D_OFFSET_AVAILABLE = False
    OFFSET_MODE_PIXEL = 'pixel'
    OFFSET_MODE_ANGULAR = 'angular'
    OFFSET_MODE_SCREEN = 'screen'

try:
    from PIL import Image, ImageTk
except ImportError:
    pass


class SettingsWindow(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(f"Eye Tracking Test Settings (v{get_version('VA_center_opt')})")
        self.resizable(True, True)
        self.minsize(600, 400)  # Ensure buttons always visible

        # [NEW] Dynamic font size based on screen resolution
        screen_height = self.winfo_screenheight()
        screen_width = self.winfo_screenwidth()

        # Scale font size based on screen height
        # 1080p needs smaller fonts to fit everything
        if screen_height <= 900:
            font_size = 8
            window_height = 780
            window_width = 880
        elif screen_height <= 1080:
            font_size = 8
            window_height = 880
            window_width = 930
        elif screen_height <= 1200:
            font_size = 9
            window_height = 950
            window_width = 980
        elif screen_height <= 1440:
            font_size = 10
            window_height = 1020
            window_width = 1080
        else:  # 4K and above
            font_size = 11
            window_height = 1100
            window_width = 1150

        self.geometry(f"{window_width}x{window_height}")
        print(f"[UI] Screen: {screen_width}x{screen_height}, Font size: {font_size}, Window: {window_width}x{window_height}")

        self.ui_font_size = font_size  # Store for later use
        # Dynamic padding based on screen size
        self.ui_pad = {'padx': 5 if screen_height <= 1080 else 10, 'pady': 2 if screen_height <= 1080 else 5}
        # Live font objects. The ttk styles below and every per-widget `font=` in this
        # window point at these, so the "Font" spinner only has to resize the objects -
        # Tk re-measures and redraws the widgets itself (_apply_ui_font). The offsets
        # keep the relative sizes the UI was designed with (hints smaller, headings and
        # the big action buttons larger).
        self.ui_fonts = {
            'body':        tkfont.Font(family="Arial", size=font_size),
            'hint':        tkfont.Font(family="Arial", size=font_size - 1),
            'hint_italic': tkfont.Font(family="Arial", size=font_size - 1, slant="italic"),
            'head':        tkfont.Font(family="Arial", size=font_size + 1, weight="bold"),
            'big':         tkfont.Font(family="Arial", size=font_size + 4, weight="bold"),
        }
        self.f_body, self.f_hint = self.ui_fonts['body'], self.ui_fonts['hint']
        self.f_hint_italic, self.f_head = self.ui_fonts['hint_italic'], self.ui_fonts['head']
        self.f_big = self.ui_fonts['big']
        self.ui_font_size_var = tk.IntVar(value=font_size)

        LABEL_FONT = self.f_body
        ENTRY_FONT = self.f_body

        # 預設校正資料夾
        self.default_calib_dir = APP_DIR / "calibration_profiles"
        self.default_calib_dir.mkdir(parents=True, exist_ok=True)
        self.calib_dir_var = tk.StringVar(value=str(self.default_calib_dir))

        # --- General Vars ---
        self.user_var = tk.StringVar(value="")   # derived from subject + condition, shown read-only
        self.operator_code_var = tk.StringVar(value="")   # who runs the test; a code, never a name
        # Start-screen identity (B-D09). Subject and condition are not remembered between runs.
        self.subject_code_var = tk.StringVar(value="")
        self.condition_var = tk.StringVar(value="")       # "C3  <description>" or "" (none)
        self.repeat_var = tk.StringVar(value="1")         # run number, pre-selected (computed)
        self._repeat_suggested = 1
        self.collection_label_var = tk.StringVar(value="")   # remembered for the day
        self.subject_code_regex = identity.DEFAULT_SUBJECT_CODE_REGEX   # settings key subject_code_regex
        self._identity_lock = identity.IdentityLock()
        # Sol built-in (Chronus) calibration: the SDK cannot report it, so the operator confirms it.
        self.sol_builtin_done_var = tk.BooleanVar(value=False)     # not remembered between runs
        self.sol_builtin_done_at = None                            # when it was ticked (ISO time)
        self.chronus_participant_var = tk.StringVar(value="")      # the participant code in Chronus
        self.gaze_color_var  = tk.StringVar(value="0,255,0")
        self.gaze_radius_var = tk.StringVar(value="30")
        self.gaze_width_var  = tk.StringVar(value="4")
        self.stim_var   = tk.StringVar(value="5.0")
        self.pass_dur_var = tk.StringVar(value="2.0")
        # VA pass rule (ntuh/vavf/hold_tracker.py). Defaults are the audit's suggestion, to be confirmed.
        self.hold_max_age_var = tk.StringVar(value="0.2")       # a gaze sample older than this does not count
        self.hold_blink_grace_var = tk.StringVar(value="0.3")   # a hold survives this long without valid gaze
        self.blank_var  = tk.StringVar(value="1.0")
        self.rad_var    = tk.StringVar(value="400")
        self.rotate_var = tk.BooleanVar(value=False)
        self.rot_speed_var = tk.StringVar(value="60.0")
        self.rot_dir_var   = tk.StringVar(value="CW")
        self.color_light_var = tk.StringVar(value="255,255,255")
        self.color_dark_var  = tk.StringVar(value="0,0,0")
        self.bg_color_var    = tk.StringVar(value="0,0,0")
        self.scr_width_cm_var = tk.StringVar(value="53.0")
        self.view_dist_cm_var = tk.StringVar(value="60.0")
        self.interval_img_path_var = tk.StringVar(value="")
        self.interval_img_dur_var  = tk.StringVar(value="1.5")
        self.bg_after_inter_dur_var= tk.StringVar(value="1.0")
        
        # [NEW] Dual Tracker Vars
        self.enable_webcam_var = tk.BooleanVar(value=True)
        self.enable_sol_var = tk.BooleanVar(value=True)
        self.eval_source_var = tk.StringVar(value="Sol") # Webcam, Sol, Both (Both logic TBD, usually primary)
        # How the VA result is reported (ntuh/vavf/va_scoring.py). Both are provisional choices.
        self.va_threshold_rule_var = tk.StringVar(value=va_scoring.DEFAULT_THRESHOLD_RULE)
        self.va_conversion_var = tk.StringVar(value=va_scoring.DEFAULT_CONVERSION)

        # [NEW] Sol Vars
        self.sol_ip_var = tk.StringVar(value="192.168.1.100")
        self.sol_port_var = tk.StringVar(value="8080")
        self.sol_marker_k_var = tk.StringVar(value="8")
        self.sol_marker_n_var = tk.StringVar(value="5")
        self.sol_marker_size_var = tk.StringVar(value="200")
        self.sol_aruco_dict_var = tk.StringVar(value="DICT_4X4_250")
        # sol_screen_phy_width_var removed, using scr_width_cm_var * 10
        self.sol_pose_smooth_var = tk.StringVar(value="1.0")
        self.sol_gaze_smooth_var = tk.StringVar(value="1.0")
        self.sol_gaze_method_var = tk.StringVar(value="2D")  # always "2D": 3D retired (REQ-0034)
        self.sol_quality_window_var = tk.StringVar(value="3.0")  # Rolling window (s) for live gaze-quality gauge
        # Webcam face-guide (oval) geometry, settable on the Webcam tab
        self.webcam_oval_size_var = tk.StringVar(value="0.30")
        self.webcam_oval_bottom_x_var = tk.StringVar(value="0.50")
        self.webcam_oval_bottom_y_var = tk.StringVar(value="0.84")
        self.sol_cal_show_gaze_var = tk.BooleanVar(value=True)  # Show gaze during calibration

        # [NEW] Connection State
        self.is_sol_connected = False
        self.active_sol_connector = None
        self.sol_thread = None
        self.sol_gaze_queue = None
        self.sol_scene_queue = None
        self.sol_cam_params = None
        self.sol_cached_homography = None  # Cache homography between preview/calibration sessions

        # [NEW] Recording Vars
        self.rec_resolution_var = tk.StringVar(value="Original") # Original, 1920x1080, 1280x720
        # [NEW] Recording Vars - Optimized
        self.rec_resolution_var = tk.StringVar(value="Original")
        self.rec_webcam_var = tk.BooleanVar(value=True) # Webcam Video + Gaze
        self.rec_sol_data_var = tk.BooleanVar(value=True) # Sol Gaze (+ Screen implicity)
        self.rec_sol_raw_video_var = tk.BooleanVar(value=True) # Only if Sol Data is checked

        # [NEW] Preview Config (Init early for Load Last)
        self.camera_idx_var = tk.StringVar(value="0")
        self.preview_running = False
        self.camera_helper = None
        self.face_aligner = None
        
        # [NEW] Gaze Marker Toggle
        self.show_gaze_marker_var = tk.BooleanVar(value=True)

        # [NEW] Gate each trial on data quality: only start once the enabled trackers have
        # >= threshold valid data in the rolling gaze-quality window.
        self.require_valid_start_var = tk.BooleanVar(value=False)
        self.valid_start_threshold_var = tk.StringVar(value="80")
        # Catch trials (negative-sample collection). OFF by default: clinical runs must be
        # unaffected unless someone deliberately turns this on for data collection.
        self.catch_enabled_var = tk.BooleanVar(value=False)
        self.catch_trials_var = tk.StringVar(value="3")

        # [NEW] Paper Color Mode - gray bg, black/white grating, white border
        self.paper_color_var = tk.BooleanVar(value=False)

        # [NEW] Experiment Type (VA or VF)
        self.experiment_type_var = tk.StringVar(value="VA")

        # [NEW] VF-specific Vars
        self.vf_stim_path_var = tk.StringVar(value="pikachu.png")
        self.vf_goldmann_var = tk.StringVar(value="Goldmann IV")
        self.vf_stim_points_var = tk.StringVar(value="9")
        self.vf_threshold_var = tk.StringVar(value="500")
        self.vf_timeout_var = tk.StringVar(value="5.0")
        self.vf_dwell_var = tk.StringVar(value="2.0")
        self.vf_rotate_var = tk.BooleanVar(value=False)
        self.vf_rot_speed_var = tk.StringVar(value="90.0")
        self.vf_max_deg_h_var = tk.StringVar(value="15")
        self.vf_max_deg_v_var = tk.StringVar(value="10")
        self.vf_bg_color_var = tk.StringVar(value="0,0,0")

        # [NEW] Sol Offset Calibration Vars
        self.sol_offset_target_img_var = tk.StringVar(value="stimulus_images/ball.jpg")
        # Target picture (target_sprite.py): size in degrees and the centre dot are shared with the
        # accuracy test, whose picture is acc_target_img_var ("" = the ring, as before 1.19.0).
        self.sol_offset_target_deg_var = tk.StringVar(value="2.5")
        self.target_center_dot_var = tk.BooleanVar(value=False)
        self.acc_target_img_var = tk.StringVar(value="")
        self.sol_offset_num_points_var = tk.StringVar(value="5")
        # Offset space: screen-space (after homography, drift-free) vs camera-space (legacy);
        # selectable so the two can be compared with the accuracy test.
        self.sol_offset_mode_var = tk.StringVar(value="Screen-space (recommended)")
        self.sol_offset_user_screen_var = tk.StringVar(value="0")
        self.sol_offset_tester_screen_var = tk.StringVar(value="1")
        # Per calibration point: how long to collect, and how the point is estimated (stability.py)
        self.calib_collect_s_var = tk.StringVar(value="3.0")
        self.calib_point_estimator_var = tk.StringVar(value=stability.STEADIEST)
        # Per point auto-advance (stability.Dwell), shared by the calibration and the accuracy test
        self.calib_point_advance_var = tk.StringVar(value="auto")
        self.acc_point_advance_var = tk.StringVar(value="auto")
        self.point_stable_s_var = tk.StringVar(value=str(stability.STABLE_S))
        self.point_max_dwell_s_var = tk.StringVar(value=str(stability.MAX_DWELL_S))
        self.point_threshold_deg_var = tk.StringVar(value=str(stability.THRESHOLD_DEG))

        self.cfg = None

        # Auto-save control
        self._auto_save_timer = None
        self._suppress_auto_save = False  # Suppress during bulk loading
        self._flush_sol_timer = None  # Track flush_sol_queues timer for cleanup

        # Validation Registration
        self.vcmd_int = (self.register(self.validate_int), '%P')
        self.vcmd_float = (self.register(self.validate_float), '%P')

        # --- Consistent ttk styling ---
        style = ttk.Style()

        # Widget fonts - consistent across the entire UI. These reference the live font
        # objects, so the Font spinner resizes everything without a restyling pass.
        for cls in ("TLabel", "TCheckbutton", "TButton", "TSpinbox",
                    "TCombobox", "TEntry", "TRadiobutton"):
            style.configure(cls, font=self.f_body)
        # LabelFrame headings - slightly larger and bold
        style.configure("TLabelframe.Label", font=self.f_head)
        # Notebook tabs
        style.configure("TNotebook.Tab", font=self.f_body, padding=[10, 4])
        # Big action buttons
        style.configure("Big.TButton", font=self.f_big, padding=8)

        # --- Layout: pack buttons FIRST so they always show ---
        btn_frame = ttk.Frame(self)
        btn_frame.pack(side="bottom", fill="x", padx=10, pady=8)
        # Separator above buttons
        ttk.Separator(self, orient="horizontal").pack(side="bottom", fill="x", padx=5)

        self.btn_start = ttk.Button(btn_frame, text="Start Test", command=self.on_start, state="disabled", style="Big.TButton")
        self.btn_start.pack(side="right", padx=10)
        self.btn_practice = ttk.Button(btn_frame, text="Start Practice", command=self.on_start_practice, state="disabled", style="Big.TButton")
        self.btn_practice.pack(side="right", padx=10)

        # Font size lives on the button bar, not in a tab, so it is reachable from
        # whichever tab is too small to read.
        ttk.Label(btn_frame, text="Font:").pack(side="left")
        ttk.Spinbox(btn_frame, from_=7, to=20, width=4,
                    textvariable=self.ui_font_size_var).pack(side="left", padx=(4, 0))
        self.ui_font_size_var.trace_add("write", lambda *a: self._apply_ui_font())
        self._apply_ui_font()   # pull the named fonts up to the screen-derived size too

        # --- Notebook (fills remaining space) ---
        self.notebook = ttk.Notebook(self)
        self.notebook.pack(expand=True, fill="both", padx=5, pady=(5, 0))

        # Use scrollable frames for tabs to support smaller screens
        self.tab_general_scroll = ScrollableFrame(self.notebook)
        self.tab_sol_scroll = ScrollableFrame(self.notebook)
        self.tab_rec_scroll = ScrollableFrame(self.notebook)

        self.tab_general = self.tab_general_scroll.scrollable_frame
        self.tab_sol = self.tab_sol_scroll.scrollable_frame
        self.tab_rec = self.tab_rec_scroll.scrollable_frame

        self.notebook.add(self.tab_general_scroll, text='  General  ')
        self.notebook.add(self.tab_sol_scroll, text='  Sol  ')
        self.notebook.add(self.tab_rec_scroll, text='  Recording  ')

        self.build_general_tab(self.tab_general, LABEL_FONT, ENTRY_FONT)
        self.build_sol_tab(self.tab_sol, LABEL_FONT, ENTRY_FONT)
        self.build_rec_tab(self.tab_rec, LABEL_FONT, ENTRY_FONT)

        # Initial Check
        self.check_start_button_state()

        # Monitor changes for button state
        self.enable_webcam_var.trace_add('write', lambda *args: self.check_start_button_state())
        self.enable_sol_var.trace_add('write', lambda *args: self.check_start_button_state())

        # Webcam Tab
        self.tab_webcam = ttk.Frame(self.notebook)
        self.notebook.insert(1, self.tab_webcam, text='  Webcam  ')
        self.build_webcam_tab(self.tab_webcam, LABEL_FONT, ENTRY_FONT)

        # Sol Calibration Tab (scrollable so instructions are visible)
        self.tab_sol_offset_scroll = ScrollableFrame(self.notebook)
        self.tab_sol_offset = self.tab_sol_offset_scroll.scrollable_frame
        self.notebook.insert(3, self.tab_sol_offset_scroll, text='  Sol Calib  ')
        self.build_sol_offset_tab(self.tab_sol_offset, LABEL_FONT, ENTRY_FONT)

        # Enable mousewheel scrolling on all scrollable tabs
        self.tab_general_scroll.bind_mousewheel_recursive()
        self.tab_sol_scroll.bind_mousewheel_recursive()
        self.tab_rec_scroll.bind_mousewheel_recursive()
        self.tab_sol_offset_scroll.bind_mousewheel_recursive()

        # Cleanup on close
        self.protocol("WM_DELETE_WINDOW", self.on_close_window)

        # Force focus binding and Window Lift
        self.recursive_bind_focus(self)
        self.lift()
        self.attributes("-topmost", True)
        self.after_idle(self.attributes, "-topmost", False)
        self.focus_force()
        self.after(200, lambda: self.entry_user.focus_force() if hasattr(self, 'entry_user') else None)

        # Auto-load previous settings on startup (suppresses auto-save during load)
        self._auto_load_settings()

        # Setup auto-save traces on all settings variables (after load to avoid saving during load)
        self._setup_auto_save_traces()
        self._note_identity_changes()    # logs "app_start" with the restored User Name and folder

        # Watch for username changes to update user-dependent displays (offset calibration status)
        self.user_var.trace_add("write", self._on_username_changed)
        # The User Name and the run number follow the start-screen fields; the run number is
        # computed again whenever the window comes back (after a test).
        for var in (self.subject_code_var, self.condition_var):
            var.trace_add("write", self._on_identity_fields_changed)
        self.experiment_type_var.trace_add("write", lambda *a: self._suggest_repeat_index())
        self.bind("<Map>", lambda e: self._suggest_repeat_index() if e.widget is self else None)
        self._on_identity_fields_changed()

        # Update offset displays after loading settings (delayed to ensure UI is ready)
        self.after(200, self.update_sol_2d_offset_display)

        # Live px->cm readout for VA circle radius (req: cm field)
        self.rad_var.trace_add("write", self._update_radius_cm_label)
        self.scr_width_cm_var.trace_add("write", self._update_radius_cm_label)
        self.sol_offset_user_screen_var.trace_add("write", self._update_radius_cm_label)
        self.after(250, self._update_radius_cm_label)


    def recursive_bind_focus(self, widget):
        if isinstance(widget, (tk.Entry, tk.Spinbox, ttk.Entry, ttk.Spinbox)):
            widget.bind("<Button-1>", lambda e: e.widget.focus_force(), add="+")
        for child in widget.winfo_children():
            self.recursive_bind_focus(child)



    def build_webcam_tab(self, parent, label_font, entry_font):
        frame = ttk.Frame(parent, padding=10)
        frame.pack(fill="both", expand=True)

        # Calibration folder (webcam-specific)
        pad = self.ui_pad
        grp_calib = ttk.LabelFrame(frame, text="Calibration"); grp_calib.pack(fill="x", pady=(0, 5))
        ttk.Label(grp_calib, text="Calibration Folder (webcam only):", font=label_font).grid(row=0, column=0, sticky="w", **pad)
        cdir_frame = ttk.Frame(grp_calib); cdir_frame.grid(row=0, column=1, sticky="w", **pad)
        ttk.Entry(cdir_frame, textvariable=self.calib_dir_var, font=entry_font, width=40).pack(side="left")
        def _browse_calib_dir():
            p = filedialog.askdirectory(title="Choose calibration folder", initialdir=str(self.default_calib_dir))
            if p: self.calib_dir_var.set(p)
        ttk.Button(cdir_frame, text="Browse", command=_browse_calib_dir).pack(side="left", padx=5)

        # Controls
        ctrl = ttk.Frame(frame)
        ctrl.pack(fill="x", pady=(0,10))

        ttk.Label(ctrl, text="Select Camera:", font=label_font).pack(side="left", padx=5)
        
        # Probe Cameras
        cams = Camera.list_cameras()
        if not cams: cams = [0]
        
        self.combo_cam = ttk.Combobox(ctrl, textvariable=self.camera_idx_var, values=cams, state="readonly", width=5)
        self.combo_cam.pack(side="left", padx=5)
        self.combo_cam.current(0)
        
        ttk.Button(ctrl, text="Start Preview", command=self.start_preview).pack(side="left", padx=10)
        ttk.Button(ctrl, text="Stop Preview", command=self.stop_preview).pack(side="left", padx=10)
        ttk.Button(ctrl, text="Verify Gaze (Webcam)", command=self.preview_webcam_gaze).pack(side="left", padx=10)

        # Face-guide (oval) geometry - tune so an at-distance (~60 cm) face fits the guide.
        # The oval is anchored by its bottom, so changing height keeps the bottom in place.
        grp_guide = ttk.LabelFrame(frame, text="Face Guide (oval)")
        grp_guide.pack(fill="x", pady=(6, 0))
        ttk.Label(grp_guide, text="Size:", font=label_font).pack(side="left", padx=(8, 2))
        ttk.Spinbox(grp_guide, textvariable=self.webcam_oval_size_var, from_=0.10, to=1.0, increment=0.02, width=6).pack(side="left", padx=2)
        ttk.Label(grp_guide, text="Bottom X:", font=label_font).pack(side="left", padx=(12, 2))
        ttk.Spinbox(grp_guide, textvariable=self.webcam_oval_bottom_x_var, from_=0.0, to=1.0, increment=0.02, width=6).pack(side="left", padx=2)
        ttk.Label(grp_guide, text="Bottom Y:", font=label_font).pack(side="left", padx=(12, 2))
        ttk.Spinbox(grp_guide, textvariable=self.webcam_oval_bottom_y_var, from_=0.0, to=1.0, increment=0.02, width=6).pack(side="left", padx=2)
        ttk.Label(grp_guide, text="(fractions of the camera frame)", font=self.f_hint, foreground="gray").pack(side="left", padx=8)
        


        # Preview Area
        preview_frame = ttk.Frame(frame)
        preview_frame.pack(fill="both", expand=True)
        
        # Main Video
        self.lbl_video = ttk.Label(preview_frame, text="Camera Feed", relief="sunken", anchor="center")
        self.lbl_video.pack(side="top", fill="both", expand=True, pady=5)
        
        # Eye Crops
        eyes_frame = ttk.Frame(preview_frame)
        eyes_frame.pack(side="bottom", fill="x", pady=5)
        
        self.lbl_eye_l = ttk.Label(eyes_frame, text="Left Eye", relief="sunken", width=20, anchor="center")
        self.lbl_eye_l.pack(side="left", padx=10, expand=True)
        
        self.lbl_eye_r = ttk.Label(eyes_frame, text="Right Eye", relief="sunken", width=20, anchor="center")
        self.lbl_eye_r.pack(side="right", padx=10, expand=True)

    def start_preview(self):
        if self.preview_running: self.stop_preview()
        
        try:
            cid = int(self.camera_idx_var.get())
            self.camera_helper = Camera(camera_id=cid)
            self.camera_helper.start()
            
            # Reuse GazeFollower's mpa
            # Check if mpa is the class itself or module
            if hasattr(mpa, 'MediaPipeFaceAlignment'):
                self.face_aligner = mpa.MediaPipeFaceAlignment()
            else:
                self.face_aligner = mpa()
            
            self.preview_running = True
            self.update_preview_loop()
        except Exception as e:
            print(f"Preview Start Error: {e}")
            messagebox.showerror("Error", f"Could not start preview: {e}")

    def stop_preview(self):
        self.preview_running = False
        if self.camera_helper:
            self.camera_helper.stop()
            self.camera_helper = None
        # FaceAligner doesn't need explicit close usually, or doesn't have .close() exposed in base
        # But let's check if it has close. MediaPipeFaceAlignment wrapper might not.
        self.face_aligner = None
        
        # Clear images
        self.lbl_video.configure(image='')
        self.lbl_eye_l.configure(image='')
        self.lbl_eye_r.configure(image='')

    def on_close_window(self):
        self.stop_preview()
        # Cancel pending timers before destroying window
        if self._auto_save_timer is not None:
            self.after_cancel(self._auto_save_timer)
            self._auto_save_timer = None
        if self._flush_sol_timer is not None:
            self.after_cancel(self._flush_sol_timer)
            self._flush_sol_timer = None
        self._auto_save_settings()
        self.cfg = None  # Signal main loop that user wants to exit
        self.destroy()

    # Note: on_start is defined later in the class with full Sol support (line ~2374)

    def update_preview_loop(self):
        if not self.preview_running: return

        frame = self.camera_helper.get_frame() if self.camera_helper else None

        if frame is not None:
            # frame is BGR (raw OpenCV). detect() and the overlay both operate on this.
            t = time.time()
            try:
                fi = None
                try:
                    fi = self.face_aligner.detect(t, frame) if self.face_aligner else None
                except Exception:
                    fi = None

                # Draw green/red face & eye boxes + fixed face-shaped centering guide.
                # Drawn every frame (red oval + "NO FACE" when nothing is detected) so the
                # operator can position the subject inside the guide for best data quality.
                disp_frame = frame.copy()
                try:
                    draw_face_quality_overlay(
                        disp_frame, fi, draw_oval=True,
                        oval_size_frac=self.safe_get_float(self.webcam_oval_size_var, _GUIDE_OVAL_SIZE_FRAC),
                        oval_bottom_x_frac=self.safe_get_float(self.webcam_oval_bottom_x_var, _GUIDE_OVAL_BOTTOM_X_FRAC),
                        oval_bottom_y_frac=self.safe_get_float(self.webcam_oval_bottom_y_var, _GUIDE_OVAL_BOTTOM_Y_FRAC),
                    )
                except Exception as e:
                    print(f"Preview overlay error: {e}")

                self_img = self._cv2_tk(disp_frame, (480, 360))
                self.lbl_video.configure(image=self_img)
                self.lbl_video.image = self_img

                # Eye crop thumbnails (only when a face with eyes is available)
                def get_crop(img, rect):
                    x, y, w, h = rect
                    x, y, w, h = int(x), int(y), int(w), int(h)
                    H, W, _ = img.shape
                    x, y = max(0, x), max(0, y)
                    w = min(w, W - x); h = min(h, H - y)
                    if w > 0 and h > 0: return img[y:y+h, x:x+w]
                    return None

                if fi is not None and getattr(fi, 'status', False):
                    # "Left Eye" label = subject's LEFT eye = right_rect (image-right, non-mirror);
                    # "Right Eye" label = subject's RIGHT eye = left_rect (image-left).
                    l_crop = get_crop(frame, fi.right_rect)
                    r_crop = get_crop(frame, fi.left_rect)
                    if l_crop is not None:
                        l_img = self._cv2_tk(l_crop, (150, 100))
                        self.lbl_eye_l.configure(image=l_img); self.lbl_eye_l.image = l_img
                    if r_crop is not None:
                        r_img = self._cv2_tk(r_crop, (150, 100))
                        self.lbl_eye_r.configure(image=r_img); self.lbl_eye_r.image = r_img

            except Exception as e:
                print(f"Preview Error: {e}")

        self.after(30, self.update_preview_loop)

    def _cv2_tk(self, img, size):
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        im_pil = Image.fromarray(img_rgb)
        im_pil = im_pil.resize(size)
        return ImageTk.PhotoImage(image=im_pil)

    def validate_int(self, P):
        if P == "" or P == "-": return True
        try:
            int(P)
            return True
        except ValueError: return False

    def validate_float(self, P):
        if P == "" or P == "-": return True
        try:
            float(P)
            return True
        except ValueError: return False

    def test_screen_monitor(self):
        """The monitor dict for the Subject Screen picked on the General tab.

        The Sol gaze preview uses this too - it draws ArUco markers on the screen the
        subject will actually be tested on, so a separate picker for it was one more thing
        to keep in sync (and to get wrong)."""
        monitors = getattr(self, 'monitor_info_list', None) or get_monitor_info_windows()
        if not monitors:
            return {'index': 0, 'width': 1920, 'height': 1080, 'x': 0, 'y': 0}
        try:
            idx = int(str(self.sol_offset_user_screen_var.get()).split(':')[0].strip())
        except Exception:
            idx = 0
        if not 0 <= idx < len(monitors):
            idx = 0
        return monitors[idx]

    def _get_test_screen_width_px(self):
        """Pixel width of the currently selected test (user) screen, for px<->cm conversion."""
        try:
            return self.test_screen_monitor().get('width', 0)
        except Exception:
            return 0

    def _update_radius_cm_label(self, *args):
        """Live read-only readout converting the VA circle radius (px) to cm using the
        test screen's physical width and resolution."""
        if not hasattr(self, 'lbl_radius_cm'):
            return
        try:
            rad_px = self.safe_get_int(self.rad_var, 0)
            sw_cm = self.safe_get_float(self.scr_width_cm_var, 0.0)
            sw_px = self._get_test_screen_width_px()
            if rad_px <= 0 or sw_cm <= 0 or sw_px <= 0:
                self.lbl_radius_cm.configure(text="= -- cm")
                return
            r_cm = px_to_cm(rad_px, sw_cm, sw_px)
            d_cm = px_to_cm(rad_px * 2, sw_cm, sw_px)
            self.lbl_radius_cm.configure(text=f"= {r_cm:.2f} cm radius  (Ø {d_cm:.2f} cm)")
        except Exception:
            pass

    def build_general_tab(self, parent, l_font, e_font):
        pad = self.ui_pad  # Use dynamic padding

        # ── Section 0: Experiment Type ──
        grp_type = ttk.LabelFrame(parent, text="Experiment Type"); grp_type.pack(fill="x", padx=10, pady=5)
        ttk.Label(grp_type, text="Select Experiment:", font=l_font).grid(row=0, column=0, sticky="w", **pad)
        cmb_type = ttk.Combobox(grp_type, textvariable=self.experiment_type_var,
                                values=["VA", "VF"], state="readonly", font=e_font, width=10)
        cmb_type.grid(row=0, column=1, sticky="w", **pad)
        self.lbl_exp_desc = ttk.Label(grp_type, text="VA: Visual Acuity (two circles with grating)", font=l_font)
        self.lbl_exp_desc.grid(row=0, column=2, sticky="w", padx=10)

        # ── Section 1: User & Tracker ──
        grp_user = ttk.LabelFrame(parent, text="User & Tracker"); grp_user.pack(fill="x", padx=10, pady=5)
        r = 0
        # Who and what this session is (B-D09): chosen here, never typed as one free-text name.
        ttk.Label(grp_user, text="Subject Code:", font=l_font).grid(row=r, column=0, sticky="w", **pad)
        self.entry_user = ttk.Entry(grp_user, textvariable=self.subject_code_var, font=e_font, width=20)
        self.entry_user.grid(row=r, column=1, sticky="w", **pad)
        self.lbl_subject_hint = ttk.Label(grp_user, text="", font=self.f_hint)
        self.lbl_subject_hint.grid(row=r, column=2, sticky="w", **pad); r += 1
        ttk.Label(grp_user, text="Condition:", font=l_font).grid(row=r, column=0, sticky="w", **pad)
        self.cmb_condition = ttk.Combobox(grp_user, textvariable=self.condition_var, state="readonly",
                                          font=e_font, width=42,
                                          values=[""] + [f"{c}  {d}" for c, d in calib_gate.CONDITIONS.items()])
        self.cmb_condition.grid(row=r, column=1, columnspan=2, sticky="w", **pad); r += 1
        ttk.Label(grp_user, text="Run (第幾次):", font=l_font).grid(row=r, column=0, sticky="w", **pad)
        self.cmb_repeat = ttk.Combobox(grp_user, textvariable=self.repeat_var, state="readonly",
                                       font=e_font, width=5, values=[str(i) for i in range(1, 11)])
        self.cmb_repeat.grid(row=r, column=1, sticky="w", **pad)
        ttk.Label(grp_user, text="computed: same subject + condition + test today, + 1",
                  font=self.f_hint, foreground="gray").grid(row=r, column=2, sticky="w", **pad); r += 1
        ttk.Label(grp_user, text="Collection:", font=l_font).grid(row=r, column=0, sticky="w", **pad)
        ttk.Entry(grp_user, textvariable=self.collection_label_var, font=e_font, width=20).grid(
            row=r, column=1, sticky="w", **pad)
        ttk.Label(grp_user, text="收測場次, e.g. 20261124_NH (kept for the day)",
                  font=self.f_hint, foreground="gray").grid(row=r, column=2, sticky="w", **pad); r += 1
        ttk.Label(grp_user, text="User Name:", font=l_font).grid(row=r, column=0, sticky="w", **pad)
        ttk.Entry(grp_user, textvariable=self.user_var, font=e_font, width=20, state="readonly").grid(
            row=r, column=1, sticky="w", **pad)
        lock_frame = ttk.Frame(grp_user)
        lock_frame.grid(row=r, column=2, sticky="w", **pad); r += 1
        self.btn_unlock_identity = ttk.Button(lock_frame, text="Unlock", state="disabled",
                                              command=self._unlock_identity)
        self.btn_unlock_identity.pack(side="left")
        self.lbl_identity_lock = ttk.Label(lock_frame, text="", font=self.f_hint, foreground="#c00000")
        self.lbl_identity_lock.pack(side="left", padx=6)

        ttk.Label(grp_user, text="Operator Code:", font=l_font).grid(row=r, column=0, sticky="w", **pad)
        ttk.Entry(grp_user, textvariable=self.operator_code_var, font=e_font, width=20).grid(
            row=r, column=1, sticky="w", **pad); r += 1

        ttk.Label(grp_user, text="Trackers:", font=l_font).grid(row=r, column=0, sticky="w", **pad)
        tracker_frame = ttk.Frame(grp_user)
        tracker_frame.grid(row=r, column=1, sticky="w", **pad)
        ttk.Checkbutton(tracker_frame, text="Webcam", variable=self.enable_webcam_var).pack(side="left", padx=5)
        ttk.Checkbutton(tracker_frame, text="Sol Glasses", variable=self.enable_sol_var).pack(side="left", padx=5)
        r += 1

        ttk.Label(grp_user, text="Evaluation Source:", font=l_font).grid(row=r, column=0, sticky="w", **pad)
        ttk.Combobox(grp_user, textvariable=self.eval_source_var, values=["Webcam", "Sol"], state="readonly", font=e_font).grid(row=r, column=1, sticky="w", **pad); r += 1

        # VA result: which threshold is reported, and whether it is also shown as a decimal acuity.
        ttk.Label(grp_user, text="VA Threshold Rule:", font=l_font).grid(row=r, column=0, sticky="w", **pad)
        ttk.Combobox(grp_user, textvariable=self.va_threshold_rule_var, values=list(va_scoring.THRESHOLD_RULES),
                     state="readonly", font=e_font, width=22).grid(row=r, column=1, sticky="w", **pad)
        ttk.Label(grp_user, text="(provisional - every rule's value is saved in va_result.json)",
                  font=self.f_hint, foreground="gray").grid(row=r, column=2, sticky="w", padx=8); r += 1
        ttk.Label(grp_user, text="VA Conversion:", font=l_font).grid(row=r, column=0, sticky="w", **pad)
        ttk.Combobox(grp_user, textvariable=self.va_conversion_var, values=list(va_scoring.CONVERSIONS),
                     state="readonly", font=e_font, width=22).grid(row=r, column=1, sticky="w", **pad)
        ttk.Label(grp_user, text="(none = show cpd only; cpd_div_30 = cpd / 30; cpd_div_20_legacy = the old table)",
                  font=self.f_hint, foreground="gray").grid(row=r, column=2, sticky="w", padx=8); r += 1

        ttk.Checkbutton(grp_user, text="Show Gaze Marker during Test", variable=self.show_gaze_marker_var).grid(row=r, column=0, columnspan=2, sticky="w", **pad); r += 1

        # Quality gate: only start a trial once the enabled trackers have >= threshold valid data
        # in the rolling gaze-quality window (Sol: combined gaze; Webcam: face + both eyes).
        gate_frame = ttk.Frame(grp_user)
        gate_frame.grid(row=r, column=0, columnspan=3, sticky="w", **pad); r += 1
        ttk.Checkbutton(gate_frame, text="Require stable valid data before each trial",
                        variable=self.require_valid_start_var).pack(side="left")
        ttk.Label(gate_frame, text="min valid %:", font=l_font).pack(side="left", padx=(12, 2))
        ttk.Spinbox(gate_frame, textvariable=self.valid_start_threshold_var, from_=0, to=100,
                    increment=5, width=6).pack(side="left")
        ttk.Label(gate_frame, text="(enabled trackers, in the gaze-quality window)",
                  font=self.f_hint, foreground="gray").pack(side="left", padx=8)

        # Catch trials: research-only negative-sample collection. Default OFF so the normal
        # clinical workflow is untouched.
        catch_frame = ttk.Frame(grp_user)
        catch_frame.grid(row=r, column=0, columnspan=3, sticky="w", **pad); r += 1
        ttk.Checkbutton(catch_frame, text="Collect negative samples:",
                        variable=self.catch_enabled_var).pack(side="left")
        ttk.Spinbox(catch_frame, textvariable=self.catch_trials_var, from_=1, to=20,
                    width=6).pack(side="left", padx=(6, 2))
        ttk.Label(catch_frame, text="negative samples", font=l_font).pack(side="left")
        ttk.Label(catch_frame,
                  text="(VA only - real FAILs count; the rest are catch trials nobody can resolve, "
                       "interleaved at random, excluded from the score)",
                  font=self.f_hint, foreground="gray").pack(side="left", padx=8)

        # ── Section 2a: VA Stimulus (shown when VA selected) ──
        self.grp_va_stim = ttk.LabelFrame(parent, text="VA Stimulus")
        self.grp_va_stim.pack(fill="x", padx=10, pady=5)
        r = 0
        ttk.Label(self.grp_va_stim, text="Stimulus Duration (s):", font=l_font).grid(row=r, column=0, sticky="w", **pad)
        ttk.Spinbox(self.grp_va_stim, textvariable=self.stim_var, from_=0.5, to=30.0, increment=0.1, font=e_font, width=10).grid(row=r, column=1, sticky="w", **pad); r += 1

        ttk.Label(self.grp_va_stim, text="Pass Duration (s):", font=l_font).grid(row=r, column=0, sticky="w", **pad)
        ttk.Spinbox(self.grp_va_stim, textvariable=self.pass_dur_var, from_=0.1, to=10.0, increment=0.1, font=e_font, width=10).grid(row=r, column=1, sticky="w", **pad); r += 1

        # Only valid, fresh gaze counts toward the Pass Duration (the VA pass rule).
        ttk.Label(self.grp_va_stim, text="Max Gaze Age (s):", font=l_font).grid(row=r, column=0, sticky="w", **pad)
        ttk.Spinbox(self.grp_va_stim, textvariable=self.hold_max_age_var, from_=0.05, to=1.0, increment=0.05, font=e_font, width=10).grid(row=r, column=1, sticky="w", **pad)
        ttk.Label(self.grp_va_stim, text="(a gaze sample older than this does not count toward the pass)",
                  font=self.f_hint, foreground="gray").grid(row=r, column=2, sticky="w", **pad); r += 1

        ttk.Label(self.grp_va_stim, text="Blink Grace (s):", font=l_font).grid(row=r, column=0, sticky="w", **pad)
        ttk.Spinbox(self.grp_va_stim, textvariable=self.hold_blink_grace_var, from_=0.0, to=1.0, increment=0.05, font=e_font, width=10).grid(row=r, column=1, sticky="w", **pad)
        ttk.Label(self.grp_va_stim, text="(the hold pauses this long without valid gaze, then starts over)",
                  font=self.f_hint, foreground="gray").grid(row=r, column=2, sticky="w", **pad); r += 1

        ttk.Label(self.grp_va_stim, text="Blank Duration (s):", font=l_font).grid(row=r, column=0, sticky="w", **pad)
        ttk.Spinbox(self.grp_va_stim, textvariable=self.blank_var, from_=0.2, to=10.0, increment=0.1, font=e_font, width=10).grid(row=r, column=1, sticky="w", **pad); r += 1

        ttk.Label(self.grp_va_stim, text="Circle Radius (px):", font=l_font).grid(row=r, column=0, sticky="w", **pad)
        ttk.Spinbox(self.grp_va_stim, textvariable=self.rad_var, from_=50, to=800, increment=10, font=e_font, width=10).grid(row=r, column=1, sticky="w", **pad)
        self.lbl_radius_cm = ttk.Label(self.grp_va_stim, text="= -- cm", font=l_font, foreground="gray")
        self.lbl_radius_cm.grid(row=r, column=2, sticky="w", padx=10); r += 1

        rot_frame = ttk.Frame(self.grp_va_stim)
        rot_frame.grid(row=r, column=0, columnspan=3, sticky="w", **pad)
        ttk.Checkbutton(rot_frame, text="Rotate Stimulus", variable=self.rotate_var).pack(side="left")
        ttk.Label(rot_frame, text="Speed (deg/s):", font=l_font).pack(side="left", padx=(20, 5))
        ttk.Spinbox(rot_frame, textvariable=self.rot_speed_var, from_=0, to=2000, increment=10, width=8).pack(side="left")

        # ── Section 2b: VF Stimulus (shown when VF selected) ──
        self.grp_vf_stim = ttk.LabelFrame(parent, text="VF Stimulus")
        # Initially hidden (will be managed by _on_experiment_type_changed)
        r = 0
        ttk.Label(self.grp_vf_stim, text="Stimulus Image:", font=l_font).grid(row=r, column=0, sticky="w", **pad)
        vf_img_frame = ttk.Frame(self.grp_vf_stim); vf_img_frame.grid(row=r, column=1, sticky="w", **pad)
        ttk.Entry(vf_img_frame, textvariable=self.vf_stim_path_var, font=e_font, width=25).pack(side="left")
        def _browse_vf_img():
            p = filedialog.askopenfilename(filetypes=[("Images", "*.png;*.jpg;*.jpeg;*.bmp"), ("All", "*.*")])
            if p: self.vf_stim_path_var.set(p)
        ttk.Button(vf_img_frame, text="...", command=_browse_vf_img, width=4).pack(side="left", padx=5); r += 1

        ttk.Label(self.grp_vf_stim, text="Goldmann Size:", font=l_font).grid(row=r, column=0, sticky="w", **pad)
        ttk.Combobox(self.grp_vf_stim, textvariable=self.vf_goldmann_var,
                     values=["Goldmann II", "Goldmann III", "Goldmann IV", "Goldmann V"],
                     state="readonly", font=e_font, width=15).grid(row=r, column=1, sticky="w", **pad); r += 1

        ttk.Label(self.grp_vf_stim, text="Stimulus Points:", font=l_font).grid(row=r, column=0, sticky="w", **pad)
        ttk.Combobox(self.grp_vf_stim, textvariable=self.vf_stim_points_var,
                     values=["5", "9", "13"], state="readonly", font=e_font, width=10).grid(row=r, column=1, sticky="w", **pad); r += 1

        ttk.Label(self.grp_vf_stim, text="Max Horizontal (deg):", font=l_font).grid(row=r, column=0, sticky="w", **pad)
        ttk.Spinbox(self.grp_vf_stim, textvariable=self.vf_max_deg_h_var, from_=1, to=30, increment=1, font=e_font, width=10).grid(row=r, column=1, sticky="w", **pad); r += 1

        ttk.Label(self.grp_vf_stim, text="Max Vertical (deg):", font=l_font).grid(row=r, column=0, sticky="w", **pad)
        ttk.Spinbox(self.grp_vf_stim, textvariable=self.vf_max_deg_v_var, from_=1, to=30, increment=1, font=e_font, width=10).grid(row=r, column=1, sticky="w", **pad); r += 1

        ttk.Label(self.grp_vf_stim, text="Threshold Distance (px):", font=l_font).grid(row=r, column=0, sticky="w", **pad)
        ttk.Spinbox(self.grp_vf_stim, textvariable=self.vf_threshold_var, from_=50, to=2000, increment=50, font=e_font, width=10).grid(row=r, column=1, sticky="w", **pad); r += 1

        ttk.Label(self.grp_vf_stim, text="Timeout (s):", font=l_font).grid(row=r, column=0, sticky="w", **pad)
        ttk.Spinbox(self.grp_vf_stim, textvariable=self.vf_timeout_var, from_=1.0, to=30.0, increment=0.5, font=e_font, width=10).grid(row=r, column=1, sticky="w", **pad); r += 1

        ttk.Label(self.grp_vf_stim, text="Dwell Time to Pass (s):", font=l_font).grid(row=r, column=0, sticky="w", **pad)
        ttk.Spinbox(self.grp_vf_stim, textvariable=self.vf_dwell_var, from_=0.5, to=10.0, increment=0.1, font=e_font, width=10).grid(row=r, column=1, sticky="w", **pad); r += 1

        vf_rot_frame = ttk.Frame(self.grp_vf_stim)
        vf_rot_frame.grid(row=r, column=0, columnspan=3, sticky="w", **pad)
        ttk.Checkbutton(vf_rot_frame, text="Rotate Stimulus", variable=self.vf_rotate_var).pack(side="left")
        ttk.Label(vf_rot_frame, text="Speed (deg/s):", font=l_font).pack(side="left", padx=(20, 5))
        ttk.Spinbox(vf_rot_frame, textvariable=self.vf_rot_speed_var, from_=0, to=720, increment=10, width=8).pack(side="left")

        # ── Section 2b: VF Colors & Display ──
        self.grp_vf_color = ttk.LabelFrame(parent, text="VF Colors & Display")
        r = 0

        def choose_vf_color(tv):
            c = colorchooser.askcolor()[0]
            if c: tv.set(f"{int(c[0])},{int(c[1])},{int(c[2])}")

        ttk.Label(self.grp_vf_color, text="Background Color:", font=l_font).grid(row=r, column=0, sticky="w", **pad)
        ttk.Entry(self.grp_vf_color, textvariable=self.vf_bg_color_var, font=e_font, width=15).grid(row=r, column=1, sticky="w", **pad)
        ttk.Button(self.grp_vf_color, text="Pick", command=lambda: choose_vf_color(self.vf_bg_color_var)).grid(row=r, column=2, **pad)

        # ── Section 3: Colors & Display (VA only) ──
        self.grp_color = ttk.LabelFrame(parent, text="Colors & Display")
        self.grp_color.pack(fill="x", padx=10, pady=5)
        r = 0

        def choose_color(tv):
            c = colorchooser.askcolor()[0]
            if c: tv.set(f"{int(c[0])},{int(c[1])},{int(c[2])}")

        ttk.Label(self.grp_color, text="Bright Color:", font=l_font).grid(row=r, column=0, sticky="w", **pad)
        ttk.Entry(self.grp_color, textvariable=self.color_light_var, font=e_font, width=15).grid(row=r, column=1, sticky="w", **pad)
        ttk.Button(self.grp_color, text="Pick", command=lambda: choose_color(self.color_light_var)).grid(row=r, column=2, **pad); r += 1

        ttk.Label(self.grp_color, text="Dark Color:", font=l_font).grid(row=r, column=0, sticky="w", **pad)
        ttk.Entry(self.grp_color, textvariable=self.color_dark_var, font=e_font, width=15).grid(row=r, column=1, sticky="w", **pad)
        ttk.Button(self.grp_color, text="Pick", command=lambda: choose_color(self.color_dark_var)).grid(row=r, column=2, **pad); r += 1

        ttk.Label(self.grp_color, text="Background Color:", font=l_font).grid(row=r, column=0, sticky="w", **pad)
        ttk.Entry(self.grp_color, textvariable=self.bg_color_var, font=e_font, width=15).grid(row=r, column=1, sticky="w", **pad)
        ttk.Button(self.grp_color, text="Pick", command=lambda: choose_color(self.bg_color_var)).grid(row=r, column=2, **pad); r += 1

        ttk.Checkbutton(self.grp_color, text="Paper Color Mode", variable=self.paper_color_var).grid(row=r, column=0, columnspan=3, sticky="w", **pad)

        # ── Section 4: Screen & Viewing ──
        grp_screen = ttk.LabelFrame(parent, text="Screen & Viewing"); grp_screen.pack(fill="x", padx=10, pady=5)
        r = 0

        # Which monitor the subject sees and which one the operator watches. These live here
        # because every flow uses them (VA/VF test, Sol calib, accuracy test), not just Sol calib.
        # monitor_info_list is the cached list the screen-picking handlers read at run time.
        self.monitor_info_list = get_monitor_info_windows()
        screen_opts = screen_options(self.monitor_info_list)

        # Operator-only monitor. When it differs from the Subject Screen, the examiner views
        # open on it. No .current() on either: the vars default to "0"/"1", which the
        # ":"-split parsers already read correctly, and forcing a selection would clobber
        # values restored from settings. The saved keys keep their original
        # sol_offset_user_screen / sol_offset_tester_screen names so existing settings load.
        # Disabled with a single display: there is no second monitor to put examiner views on,
        # and every examiner view is suppressed anyway (resolve_tester_rect). The variable is
        # left untouched so the operator's choice survives until a second display is attached.
        single_display = len(self.monitor_info_list) < 2
        ttk.Label(grp_screen, text="Examiner Screen:", font=l_font).grid(row=r, column=0, sticky="w", **pad)
        self.cmb_tester_screen = ttk.Combobox(grp_screen, textvariable=self.sol_offset_tester_screen_var,
                                              values=screen_opts, width=30,
                                              state="disabled" if single_display else "readonly")
        self.cmb_tester_screen.grid(row=r, column=1, sticky="w", **pad)
        if single_display:
            ttk.Label(grp_screen, text="(single display - no examiner views)",
                      font=self.f_hint, foreground="gray").grid(row=r, column=2, sticky="w", **pad)
        r += 1

        ttk.Label(grp_screen, text="Subject Screen:", font=l_font).grid(row=r, column=0, sticky="w", **pad)
        self.cmb_test_screen = ttk.Combobox(grp_screen, textvariable=self.sol_offset_user_screen_var, values=screen_opts, state="readonly", width=30)
        self.cmb_test_screen.grid(row=r, column=1, sticky="w", **pad); r += 1

        ttk.Label(grp_screen, text="Screen Width (cm):", font=l_font).grid(row=r, column=0, sticky="w", **pad)
        ttk.Spinbox(grp_screen, textvariable=self.scr_width_cm_var, from_=10, to=300, increment=0.5, font=e_font, width=10).grid(row=r, column=1, sticky="w", **pad); r += 1

        ttk.Label(grp_screen, text="Viewing Distance (cm):", font=l_font).grid(row=r, column=0, sticky="w", **pad)
        ttk.Spinbox(grp_screen, textvariable=self.view_dist_cm_var, from_=10, to=300, increment=1, font=e_font, width=10).grid(row=r, column=1, sticky="w", **pad)

        # ── Section 5: Inter-trial ──
        grp_inter = ttk.LabelFrame(parent, text="Inter-trial"); grp_inter.pack(fill="x", padx=10, pady=5)
        r = 0
        ttk.Label(grp_inter, text="Image:", font=l_font).grid(row=r, column=0, sticky="w", **pad)
        img_frame = ttk.Frame(grp_inter); img_frame.grid(row=r, column=1, sticky="w", **pad)
        ttk.Entry(img_frame, textvariable=self.interval_img_path_var, font=e_font, width=30).pack(side="left")
        def _browse_img():
            p = filedialog.askopenfilename(filetypes=[("Images", "*.png;*.jpg;*.jpeg;*.bmp"),("All","*.*")])
            if p: self.interval_img_path_var.set(p)
        ttk.Button(img_frame, text="...", command=_browse_img, width=4).pack(side="left", padx=5); r += 1

        ttk.Label(grp_inter, text="Image Duration (s):", font=l_font).grid(row=r, column=0, sticky="w", **pad)
        ttk.Spinbox(grp_inter, textvariable=self.interval_img_dur_var, from_=0.2, to=10, increment=0.1, font=e_font, width=10).grid(row=r, column=1, sticky="w", **pad); r += 1

        ttk.Label(grp_inter, text="Background Hold (s):", font=l_font).grid(row=r, column=0, sticky="w", **pad)
        ttk.Spinbox(grp_inter, textvariable=self.bg_after_inter_dur_var, from_=0, to=10, increment=0.1, font=e_font, width=10).grid(row=r, column=1, sticky="w", **pad)

        # Wire experiment type switching
        self.experiment_type_var.trace_add("write", lambda *a: self._on_experiment_type_changed())
        self._on_experiment_type_changed()  # Apply initial visibility

    def _on_experiment_type_changed(self):
        """Show/hide experiment-specific settings based on selected type."""
        exp_type = self.experiment_type_var.get()
        # Forget all experiment-specific sections first
        for w in [self.grp_va_stim, self.grp_vf_stim, self.grp_color, self.grp_vf_color]:
            w.pack_forget()
        # Find the User & Tracker section (always second child after Experiment Type)
        children = self.tab_general.winfo_children()
        anchor = children[1]  # grp_user (index 0=grp_type, 1=grp_user)
        if exp_type == "VF":
            self.grp_vf_stim.pack(fill="x", padx=10, pady=5, after=anchor)
            self.grp_vf_color.pack(fill="x", padx=10, pady=5, after=self.grp_vf_stim)
            self.lbl_exp_desc.config(text="VF: Visual Field (moving stimulus)")
        else:
            self.grp_va_stim.pack(fill="x", padx=10, pady=5, after=anchor)
            self.grp_color.pack(fill="x", padx=10, pady=5, after=self.grp_va_stim)
            self.lbl_exp_desc.config(text="VA: Visual Acuity (two circles with grating)")

    def build_sol_tab(self, parent, l_font, e_font):
        pad = self.ui_pad  # Use dynamic padding
        r = 0
        
        # Connection
        grp_conn = ttk.LabelFrame(parent, text="Connection"); grp_conn.pack(fill="x", padx=10, pady=5)
        ttk.Label(grp_conn, text="IP:", font=l_font).grid(row=0, column=0, **pad)
        ttk.Entry(grp_conn, textvariable=self.sol_ip_var, font=e_font).grid(row=0, column=1, **pad)
        ttk.Label(grp_conn, text="Port:", font=l_font).grid(row=0, column=2, **pad)
        ttk.Entry(grp_conn, textvariable=self.sol_port_var, font=e_font, width=8).grid(row=0, column=3, **pad)
        
        self.btn_connect_sol = ttk.Button(grp_conn, text="Connect", command=self.toggle_sol_connection)
        self.btn_connect_sol.grid(row=0, column=4, **pad)
        self.lbl_sol_status = ttk.Label(grp_conn, text="Not Connected", foreground="red")
        self.lbl_sol_status.grid(row=1, column=0, columnspan=5, **pad)

        # Sol built-in calibration, done in the Chronus app: confirmed by the operator and stored
        # in every session record (session_meta.json -> sol_builtin_calibration).
        grp_builtin = ttk.LabelFrame(parent, text="Sol Built-in Calibration (Chronus)")
        grp_builtin.pack(fill="x", padx=10, pady=5)
        ttk.Checkbutton(grp_builtin, text="Sol built-in calibration done", variable=self.sol_builtin_done_var,
                        command=self._on_sol_builtin_toggled).grid(row=0, column=0, sticky="w", **pad)
        self.lbl_sol_builtin_at = ttk.Label(grp_builtin, text="", foreground="gray")
        self.lbl_sol_builtin_at.grid(row=0, column=1, columnspan=2, sticky="w", **pad)
        ttk.Label(grp_builtin, text="Chronus participant code:", font=l_font).grid(row=1, column=0, sticky="w", **pad)
        ttk.Entry(grp_builtin, textvariable=self.chronus_participant_var, font=e_font, width=20).grid(
            row=1, column=1, sticky="w", **pad)

        # Calibration
        grp_cal = ttk.LabelFrame(parent, text="Marker Calibration"); grp_cal.pack(fill="x", padx=10, pady=5)
        ttk.Label(grp_cal, text="Markers (HxV):", font=l_font).grid(row=0, column=0, **pad)
        h_frame = ttk.Frame(grp_cal)
        h_frame.grid(row=0, column=1, columnspan=3, **pad)
        ttk.Label(grp_cal, text="Markers (HxV):", font=l_font).grid(row=0, column=0, **pad)
        h_frame = ttk.Frame(grp_cal)
        h_frame.grid(row=0, column=1, columnspan=3, **pad)
        ttk.Spinbox(h_frame, textvariable=self.sol_marker_k_var, from_=2, to=20, width=5).pack(side="left")
        ttk.Label(h_frame, text="x").pack(side="left")
        ttk.Spinbox(h_frame, textvariable=self.sol_marker_n_var, from_=2, to=20, width=5).pack(side="left")
        
        ttk.Label(grp_cal, text="Pattern Size (px):", font=l_font).grid(row=1, column=0, **pad)
        ttk.Spinbox(grp_cal, textvariable=self.sol_marker_size_var, from_=20, to=400, width=8).grid(row=1, column=1, **pad)
        
        ttk.Label(grp_cal, text="Dict:", font=l_font).grid(row=1, column=2, **pad)
        # Assuming sol_tracker has dict mapping, hardcoding common ones for now
        dicts = ["DICT_4X4_50", "DICT_4X4_100", "DICT_4X4_250", "DICT_5X5_250", "DICT_6X6_250"]
        ttk.Combobox(grp_cal, textvariable=self.sol_aruco_dict_var, values=dicts, state="readonly", width=15).grid(row=1, column=3, **pad)

        # Screen Width removed from here, shared with General tab
        
        # Gaze Method
        grp_gaze = ttk.LabelFrame(parent, text="Gaze Mapping Method"); grp_gaze.pack(fill="x", padx=10, pady=5)
        ttk.Label(grp_gaze, text="Method:", font=l_font).grid(row=0, column=0, **pad)
        ttk.Label(grp_gaze, text="2D", font=l_font).grid(row=0, column=1, sticky="w", **pad)
        ttk.Label(grp_gaze, text="2D: Homography mapping (uses gaze_2d)", font=self.f_hint, foreground="gray").grid(row=2, column=0, columnspan=2, sticky="w", **pad)
        self.btn_clear_homography = ttk.Button(grp_gaze, text="Clear Homography Cache", command=self._clear_homography_cache)
        self.btn_clear_homography.grid(row=0, column=2, **pad)

        # Smoothing
        grp_sm = ttk.LabelFrame(parent, text="Smoothing"); grp_sm.pack(fill="x", padx=10, pady=5)
        ttk.Label(grp_sm, text="Pose Smooth Factor:", font=l_font).grid(row=0, column=0, **pad)
        ttk.Spinbox(grp_sm, textvariable=self.sol_pose_smooth_var, from_=0.01, to=1.0, increment=0.01, width=8).grid(row=0, column=1, **pad)
        ttk.Label(grp_sm, text="Gaze Smooth Factor:", font=l_font).grid(row=0, column=2, **pad)
        ttk.Spinbox(grp_sm, textvariable=self.sol_gaze_smooth_var, from_=0.01, to=1.0, increment=0.01, width=8).grid(row=0, column=3, **pad)

        # Gaze Quality Monitor (tester dashboard during the test)
        grp_q = ttk.LabelFrame(parent, text="Gaze Quality Monitor (Tester)"); grp_q.pack(fill="x", padx=10, pady=5)
        ttk.Label(grp_q, text="Quality Window (s):", font=l_font).grid(row=0, column=0, sticky="w", **pad)
        ttk.Spinbox(grp_q, textvariable=self.sol_quality_window_var, from_=0.5, to=30.0, increment=0.5, font=e_font, width=8).grid(row=0, column=1, sticky="w", **pad)
        ttk.Label(grp_q, text="Rolling window for the live missing-data-rate shown on the tester dashboard during the test.",
                  font=self.f_hint, foreground="gray").grid(row=1, column=0, columnspan=4, sticky="w", **pad)

        # Preview Gaze Mapping
        grp_preview = ttk.LabelFrame(parent, text="Preview Gaze Mapping"); grp_preview.pack(fill="x", padx=10, pady=5)
        ttk.Label(grp_preview, text="Test Sol gaze projection on screen with ArUco markers.", font=self.f_body).grid(row=0, column=0, columnspan=4, sticky="w", **pad)

        # No screen picker here: the preview runs on the General tab's Subject Screen, the
        # one the subject is actually tested on (test_screen_monitor).
        self.btn_preview_sol_gaze = ttk.Button(grp_preview, text="Preview Gaze", command=self.preview_sol_gaze, state="disabled")
        self.btn_preview_sol_gaze.grid(row=2, column=0, **pad)

        self.lbl_preview_note = ttk.Label(grp_preview, text="(Connect Sol glasses first)", foreground="gray")
        self.lbl_preview_note.grid(row=2, column=1, sticky="w", **pad)

        self.btn_sol_accuracy_test = ttk.Button(grp_preview, text="Accuracy Test", command=self.run_sol_accuracy_test, state="disabled")
        self.btn_sol_accuracy_test.grid(row=2, column=2, **pad)

        ttk.Label(grp_preview, text="Press Q or ESC to exit preview", font=self.f_hint, foreground="gray").grid(row=3, column=0, columnspan=4, sticky="w", **pad)
        ttk.Label(grp_preview, text="Accuracy Test Advance:", font=self.f_body).grid(row=4, column=0, sticky="w", **pad)
        ttk.Combobox(grp_preview, textvariable=self.acc_point_advance_var, values=["auto", "space"], state="readonly",
                     width=10).grid(row=4, column=1, sticky="w", **pad)
        ttk.Label(grp_preview, text="auto: next point after enough stable gaze (Sol Calib tab settings); space: operator",
                  font=self.f_hint, foreground="gray").grid(row=4, column=2, columnspan=2, sticky="w", **pad)
        ttk.Label(grp_preview, text="Accuracy Target Image:", font=self.f_body).grid(row=5, column=0, sticky="w", **pad)
        ttk.Entry(grp_preview, textvariable=self.acc_target_img_var, width=40).grid(row=5, column=1, columnspan=2, sticky="w", **pad)
        ttk.Button(grp_preview, text="Browse...", command=lambda: (p := filedialog.askopenfilename(
            parent=self, filetypes=target_sprite.FILETYPES)) and self.acc_target_img_var.set(p)).grid(row=5, column=3, **pad)
        ttk.Label(grp_preview, text="empty = the ring; PNG/JPG/GIF: size and centre dot on the Sol Calib tab",
                  font=self.f_hint, foreground="gray").grid(row=6, column=0, columnspan=4, sticky="w", **pad)

    def build_sol_offset_tab(self, parent, l_font, e_font):
        """Build the Sol Offset Calibration tab (2D offset calibration)."""
        pad = self.ui_pad  # Use dynamic padding

        # Target Settings
        grp_target = ttk.LabelFrame(parent, text="Calibration Settings")
        grp_target.pack(fill="x", padx=10, pady=5)

        ttk.Label(grp_target, text="Target Image:", font=l_font).grid(row=0, column=0, sticky="w", **pad)
        img_frame = ttk.Frame(grp_target)
        img_frame.grid(row=0, column=1, columnspan=2, sticky="w", **pad)
        ttk.Entry(img_frame, textvariable=self.sol_offset_target_img_var, font=e_font, width=40).pack(side="left")

        def _browse_target_img():
            p = filedialog.askopenfilename(parent=self, filetypes=target_sprite.FILETYPES)
            if p:
                self.sol_offset_target_img_var.set(p)
                print(f"[Offset Cal] Selected target image: {p}")
        ttk.Button(img_frame, text="Browse...", command=_browse_target_img).pack(side="left", padx=5)
        ttk.Label(img_frame, text="PNG/JPG/GIF; empty = ring", font=self.f_hint, foreground="gray").pack(side="left")

        ttk.Label(grp_target, text="Target Size (deg):", font=l_font).grid(row=1, column=0, sticky="w", **pad)
        ttk.Spinbox(grp_target, textvariable=self.sol_offset_target_deg_var, from_=0.5, to=10.0, increment=0.5, width=10).grid(row=1, column=1, sticky="w", **pad)
        ttk.Checkbutton(grp_target, text="Centre dot (pictures; also the accuracy test)",
                        variable=self.target_center_dot_var).grid(row=1, column=2, sticky="w", **pad)

        ttk.Label(grp_target, text="Calibration Points:", font=l_font).grid(row=2, column=0, sticky="w", **pad)
        ttk.Combobox(grp_target, textvariable=self.sol_offset_num_points_var, values=["1", "3", "5", "9"], state="readonly", width=10).grid(row=2, column=1, sticky="w", **pad)

        ttk.Label(grp_target, text="Offset Mode:", font=l_font).grid(row=3, column=0, sticky="w", **pad)
        ttk.Combobox(grp_target, textvariable=self.sol_offset_mode_var,
                     values=["Screen-space (recommended)", "Camera-space (legacy)"],
                     state="readonly", width=26).grid(row=3, column=1, columnspan=2, sticky="w", **pad)

        ttk.Label(grp_target, text="Collect per Point (s):", font=l_font).grid(row=4, column=0, sticky="w", **pad)
        ttk.Spinbox(grp_target, textvariable=self.calib_collect_s_var, from_=1.0, to=10.0, increment=0.5,
                    width=10).grid(row=4, column=1, sticky="w", **pad)
        ttk.Label(grp_target, text="Point Estimate:", font=l_font).grid(row=5, column=0, sticky="w", **pad)
        ttk.Combobox(grp_target, textvariable=self.calib_point_estimator_var, values=list(stability.ESTIMATORS),
                     state="readonly", width=26).grid(row=5, column=1, columnspan=2, sticky="w", **pad)
        # Auto-advance (stability.Dwell): Point Advance is the calibration's; the three values below
        # also drive the accuracy test (its Advance is next to the Accuracy Test button).
        ttk.Label(grp_target, text="Point Advance:", font=l_font).grid(row=6, column=0, sticky="w", **pad)
        ttk.Combobox(grp_target, textvariable=self.calib_point_advance_var, values=["auto", "space"],
                     state="readonly", width=10).grid(row=6, column=1, sticky="w", **pad)
        for _row, (_text, _var, _lo, _hi, _inc) in enumerate((
                ("Stable per Point (s):", self.point_stable_s_var, 0.5, 5.0, 0.1),
                ("Max per Point (s):", self.point_max_dwell_s_var, 1.0, 30.0, 0.5),
                ("Stable Spread (deg):", self.point_threshold_deg_var, 0.1, 10.0, 0.1)), start=7):
            ttk.Label(grp_target, text=_text, font=l_font).grid(row=_row, column=0, sticky="w", **pad)
            ttk.Spinbox(grp_target, textvariable=_var, from_=_lo, to=_hi, increment=_inc,
                        width=10).grid(row=_row, column=1, sticky="w", **pad)
        ttk.Label(grp_target, text="auto (calibration and accuracy test): a point ends after 'Stable per Point' of "
                  "gaze within 'Stable Spread',\nor after 'Max per Point' (marked insufficient). R = redo the point, "
                  "S = skip it. Collect per Point and Point Estimate apply to space only.",
                  font=self.f_hint, foreground="gray", justify="left").grid(row=10, column=0, columnspan=3, sticky="w", **pad)

        # Display Settings moved to the General tab (Screen & Viewing): the same two monitors are
        # used by the VA/VF test and the accuracy test, not only by Sol calib.

        # Current Offset Status
        grp_status = ttk.LabelFrame(parent, text="Current Offset Status")
        grp_status.pack(fill="x", padx=10, pady=5)

        # 2D offset status
        ttk.Label(grp_status, text="2D Offset:", font=self.f_head).grid(row=1, column=0, sticky="w", **pad)
        self.lbl_sol_2d_offset_status = ttk.Label(grp_status, text="Not calibrated", font=l_font)
        self.lbl_sol_2d_offset_status.grid(row=1, column=1, sticky="w", **pad)
        self.lbl_sol_2d_offset_points = ttk.Label(grp_status, text="", font=self.f_body)
        self.lbl_sol_2d_offset_points.grid(row=1, column=2, sticky="w", **pad)

        self.lbl_sol_offset_timestamp = ttk.Label(grp_status, text="Last Calibrated: Never", font=self.f_body)
        self.lbl_sol_offset_timestamp.grid(row=2, column=0, columnspan=3, sticky="w", **pad)

        # Our offset in VA/VF (REQ-0031): OFF unless a profile is picked here. Not saved between runs.
        grp_va_offset = ttk.LabelFrame(parent, text="Sol offset for VA/VF")
        grp_va_offset.pack(fill="x", padx=10, pady=5)
        self.sol_offset_profile = ""
        self.lbl_va_offset = ttk.Label(grp_va_offset, text=offset_choice.describe(offset_choice.choose({}))[1],
                                       font=l_font, wraplength=700)
        self.lbl_va_offset.pack(side="left", **pad)
        ttk.Button(grp_va_offset, text="OFF", command=lambda: self._set_va_offset_profile("")).pack(side="right", padx=5)
        ttk.Button(grp_va_offset, text="Select profile...", command=self._pick_va_offset_profile).pack(side="right", padx=5)

        # Buttons
        btn_frame = ttk.Frame(parent)
        btn_frame.pack(fill="x", padx=10, pady=10)

        self.btn_start_sol_offset_cal = ttk.Button(btn_frame, text="Start Calibration",
                                                    command=self.start_sol_offset_calibration_auto, state="disabled")
        self.btn_start_sol_offset_cal.pack(side="left", padx=5)
        # Keep reference for 2D button (same button, auto-detects method)
        self.btn_start_sol_2d_offset_cal = self.btn_start_sol_offset_cal

        self.lbl_sol_offset_connect_note = ttk.Label(btn_frame, text="(Connect Sol glasses first)", foreground="gray")
        self.lbl_sol_offset_connect_note.pack(side="left", padx=10)

        # Calibration options
        opt_frame = ttk.Frame(parent)
        opt_frame.pack(fill="x", padx=10, pady=5)
        ttk.Checkbutton(opt_frame, text="Show gaze during calibration (green circle on user screen)",
                       variable=self.sol_cal_show_gaze_var).pack(side="left")

        # Instructions
        grp_instr = ttk.LabelFrame(parent, text="Instructions")
        grp_instr.pack(fill="x", padx=10, pady=5)

        instr_text = """1. Connect Sol glasses in 'Sol Settings' tab.
2. Select a target image above.
3. Click 'Start Calibration' - target appears on user screen.
4. Have user look at each target. Point Advance auto: the next target follows once the gaze is
   stable (R = redo, S = skip); space: press SPACE when gaze is stable.
5. Repeat for all calibration points.

• 2D Method: Uses IDW/constant offset for position-dependent correction.

Controls: SPACE = Record point (space), R = Redo, S = Skip (auto), Q = Cancel"""

        ttk.Label(grp_instr, text=instr_text, font=self.f_body, justify="left").pack(anchor="w", **pad)

        # Not a routine step (B-D10): C1/C2/C4 never apply our calibration, nothing to clear first.
        grp_adv = ttk.LabelFrame(parent, text="Advanced / 進階")
        grp_adv.pack(fill="x", padx=10, pady=5)
        self.btn_clear_sol_offset = ttk.Button(grp_adv, text="Delete profile... / 刪除校正檔…",
                                               command=self.clear_sol_2d_offset)
        self.btn_clear_sol_offset.pack(side="left", **pad)
        ttk.Label(grp_adv, text="Not a routine step: C1/C2/C4 never apply our calibration. "
                  "Moves the profile to calibration_profiles/sol2d/_deleted/.",
                  font=self.f_hint, foreground="gray", wraplength=500).pack(side="left", **pad)

        # Load current offset on tab creation
        self.after(100, self.update_sol_2d_offset_display)

    def _pick_va_offset_profile(self):
        """Pick the Sol 2D offset profile VA/VF apply: from the Sol profile folder only, shown
        with its user name, time and points; one not made today needs a confirm."""
        folder = sol2d_profiles.profile_dir()
        folder.mkdir(parents=True, exist_ok=True)
        path = filedialog.askopenfilename(parent=self, initialdir=str(folder), title="Sol offset for VA/VF",
                                          filetypes=[("Sol 2D offset profile", "*.json")])
        if not path:
            return
        choice = offset_choice.choose({"enable_sol": True, offset_choice.SETTING: path})
        error = offset_choice.pick_error(path) or choice["load_error"]
        if error:
            messagebox.showerror("Sol offset for VA/VF", f"{path}\n\n{error}")
            return
        s = choice["summary"]
        old = not offset_choice.made_today(s["calibration_timestamp"])
        if old and not messagebox.askyesno(
                "Sol offset for VA/VF",
                f"這個校正檔不是今天做的 / This profile was NOT made today:\n\n{Path(path).name}"
                f"{'  (舊格式 / legacy)' if s['legacy_profile'] else ''}\n"
                f"user {s['username']}, {s['n_points']} pts, {s['calibration_timestamp']}\n\n"
                f"仍要在 VA/VF 套用？ Apply it to VA/VF anyway?"):
            return
        self._set_va_offset_profile(path, not_today_confirmed=old)

    def _set_va_offset_profile(self, path, **detail):
        self.sol_offset_profile = path
        choice = offset_choice.choose({"enable_sol": True, offset_choice.SETTING: path})
        self.lbl_va_offset.config(text=offset_choice.describe(choice)[1])
        session_bundle.app_event("profile_selected", where="settings", path=path or None,
                                 **(choice["summary"] or {}), **detail)

    def start_sol_offset_calibration_auto(self):
        """Start the Sol 2D offset calibration (the 3D one was retired, REQ-0034)."""
        print("[Offset Cal] Starting calibration for 2D method")
        # A calibration belongs to one subject and condition: both stay fixed from here until
        # that condition's accuracy test is completed.
        if not self._identity_ready(need_condition=True):
            return
        self._lock_identity_for_calibration()
        if SOL_2D_OFFSET_AVAILABLE:
            self.start_sol_2d_offset_calibration()
        else:
            messagebox.showerror("Error", "2D offset calibration module not available.\nPlease install scikit-learn: pip install scikit-learn")

    def _set_last_calibrated(self, method=None, timestamp=None):
        """Remember when the CURRENT user's 2D profile was made (None = no profile) and show it.
        The label used to be written only when a profile was found, so it kept the previous
        user's time."""
        if not hasattr(self, '_last_calibrated'):
            self._last_calibrated = {}
        if method is not None:
            self._last_calibrated[method] = timestamp
        if hasattr(self, 'lbl_sol_offset_timestamp'):
            shown = self._last_calibrated.get(self.sol_gaze_method_var.get())
            self.lbl_sol_offset_timestamp.config(text=f"Last Calibrated: {shown or 'Never'}")

    def update_sol_2d_offset_display(self):
        """Update the 2D Sol offset status display."""
        if not SOL_2D_OFFSET_AVAILABLE:
            if hasattr(self, 'lbl_sol_2d_offset_status'):
                self.lbl_sol_2d_offset_status.config(text="N/A (install scikit-learn)")
            return

        offset_data, path, _ = self._load_sol_2d_profile()

        if offset_data and offset_data.get('model'):
            num_points = offset_data.get('num_calibration_points', 0)
            timestamp = offset_data.get('calibration_timestamp', 'Unknown')

            if num_points <= 2:
                method_label = "Calibrated (Constant Offset)"
            else:
                method_label = "Calibrated (IDW)"
            self.lbl_sol_2d_offset_status.config(text=method_label)
            self.lbl_sol_2d_offset_points.config(text=f"({num_points} pts, {path.name})")
        else:
            timestamp = None
            self.lbl_sol_2d_offset_status.config(text="Not calibrated")
            self.lbl_sol_2d_offset_points.config(text="")
        self._set_last_calibrated("2D", timestamp)

        # Update button state
        self._update_offset_button_state()

    def _update_offset_button_state(self):
        """Update offset calibration button state based on connection."""
        if not hasattr(self, 'btn_start_sol_offset_cal'):
            return

        # Button is enabled when Sol is connected
        if self.is_sol_connected:
            self.btn_start_sol_offset_cal.config(state="normal")
            self.lbl_sol_offset_connect_note.config(text="")
        else:
            self.btn_start_sol_offset_cal.config(state="disabled")
            self.lbl_sol_offset_connect_note.config(text="(Connect Sol glasses first)")

    def clear_sol_2d_offset(self):
        """Delete profile... (B-D10): after a confirm naming subject, condition and file, MOVE the
        profile the selection rule finds to sol2d/_deleted/ and say which one is found now. Never
        a legacy profile, never right after a calibration of this condition. A VA/VF pick of the
        moved file is set back to OFF. Logic: ntuh/sol/profile_delete.py."""
        self._note_identity_changes()
        subject, condition = self.subject_code_var.get(), self._condition_code()
        found = sol2d_profiles.find(subject, condition)
        state = profile_delete.refusal(found, subject, condition, self._identity_lock.held)
        moved_to = now = error = None
        pick_reset = False
        if state is None:
            if not messagebox.askyesno("刪除校正檔 / Delete profile",
                                       profile_delete.confirm_text(found, subject, condition),
                                       icon="warning", parent=self):
                state = profile_delete.CANCELLED
            else:
                try:
                    moved_to = profile_delete.move(found["path"])
                    state = profile_delete.MOVED
                except OSError as e:
                    state, error = profile_delete.FAILED, e
        if state == profile_delete.MOVED:
            now = sol2d_profiles.find(subject, condition)
            picked = getattr(self, 'sol_offset_profile', "")
            if picked and Path(picked).resolve() == Path(found["path"]).resolve():
                self._set_va_offset_profile("")
                pick_reset = True
        session_bundle.app_event("clear_offset", method="2D", user_name=self.user_var.get(),
                                 file=found and found["path"], existed=bool(found),
                                 cleared=state == profile_delete.MOVED,
                                 legacy_profile=bool(found and found["legacy_profile"]), outcome=state,
                                 moved_to=moved_to and str(moved_to), now_in_use=now and now["path"],
                                 va_vf_pick_reset=pick_reset)
        self.update_sol_2d_offset_display()
        text = profile_delete.message(state, subject, condition, found, moved_to, now, error)
        if text:
            if pick_reset:
                text += "\n\nSol offset for VA/VF 已改回 OFF / was set back to OFF."
            messagebox.showinfo("刪除校正檔 / Delete profile", text, parent=self)

    def start_sol_2d_offset_calibration(self):
        """Start the 2D Sol offset calibration process."""
        if not SOL_2D_OFFSET_AVAILABLE:
            messagebox.showerror("Error", "Sol 2D offset calibration module not available.")
            return

        if not self.is_sol_connected:
            messagebox.showerror("Error", "Sol glasses not connected.")
            return

        target_img_path = self.sol_offset_target_img_var.get().strip()
        print(f"[2D Offset Cal] Target image path: {target_img_path}")
        # Empty = the ring; a missing or unreadable file falls back to the ring with a warning
        # event (target_sprite.load in the run below).

        if self.sol_cam_params is None:
            messagebox.showerror("Error", "Sol camera parameters not available.")
            return

        # Get monitor info for selected screen
        user_screen_str = self.sol_offset_user_screen_var.get()
        try:
            user_screen_idx = int(user_screen_str.split(':')[0].strip())
        except:
            user_screen_idx = 0

        monitors = getattr(self, 'monitor_info_list', None) or get_monitor_info_windows()
        if user_screen_idx >= len(monitors):
            user_screen_idx = 0

        user_screen = monitors[user_screen_idx]
        screen_w = user_screen['width']
        screen_h = user_screen['height']
        screen_x = user_screen.get('x', 0)
        screen_y = user_screen.get('y', 0)

        # Prepare ArUco assets for pose detection
        aruco_dict_key = self.sol_aruco_dict_var.get()
        aruco_dict_map = {
            "DICT_4X4_50": cv2.aruco.DICT_4X4_50,
            "DICT_4X4_100": cv2.aruco.DICT_4X4_100,
            "DICT_4X4_250": cv2.aruco.DICT_4X4_250,
            "DICT_5X5_250": cv2.aruco.DICT_5X5_250,
            "DICT_6X6_250": cv2.aruco.DICT_6X6_250,
        }
        selected_dict_id = aruco_dict_map.get(aruco_dict_key, cv2.aruco.DICT_4X4_250)
        adict = cv2.aruco.getPredefinedDictionary(selected_dict_id)

        sol_cfg_for_assets = {
            'marker_k': self.safe_get_int(self.sol_marker_k_var, 6),
            'marker_n': self.safe_get_int(self.sol_marker_n_var, 4),
            'marker_pattern_size': self.safe_get_int(self.sol_marker_size_var, 80)
        }
        aruco_markers_px, aruco_imgs = create_calibration_assets(screen_w, screen_h, adict, sol_cfg_for_assets)
        marker_container_size = sol_cfg_for_assets['marker_pattern_size'] + 30

        # Create calibrator
        target_size = target_sprite.size_px(self.safe_get_float(self.sol_offset_target_deg_var, 2.5),
                                            self.safe_get_float(self.view_dist_cm_var, 60.0), screen_w,
                                            self.safe_get_float(self.scr_width_cm_var, 53.0))
        num_points = self.safe_get_int(self.sol_offset_num_points_var, 5)

        # Offset space chosen in the Sol Calib tab. Screen-space (default) applies the correction
        # AFTER the homography (drift-free); camera-space (legacy) applies it BEFORE - kept so the
        # two can be compared with the accuracy test.
        offset_mode = OFFSET_MODE_PIXEL if "Camera" in self.sol_offset_mode_var.get() else OFFSET_MODE_SCREEN
        print(f"[2D Cal] Offset mode: {offset_mode}")
        calibrator = Sol2DOffsetCalibrator(
            target_image_path=target_img_path,
            screen_width=screen_w,
            screen_height=screen_h,
            num_points=num_points,
            target_display_size=target_size,
            offset_mode=offset_mode,
            camera_matrix=None
        )

        # Compute safe calibration positions that avoid ArUco markers (20px gap)
        safe_positions = compute_safe_calibration_positions(
            screen_w, screen_h, aruco_markers_px,
            marker_container_size, target_size, gap=20,
            num_points=num_points
        )
        calibrator.set_safe_positions(safe_positions)

        # Set flag to prevent queue flushing
        self.in_sol_offset_calibration = True

        # Resume scene stream for calibration (may have been paused when returning to settings)
        if self.active_sol_connector:
            self.active_sol_connector.resume_scene_stream()

        # Hide settings window
        self.withdraw()

        # Run the 2D calibration
        self._run_sol_2d_offset_calibration(
            calibrator, screen_w, screen_h, screen_x, screen_y,
            aruco_markers_px, aruco_imgs, marker_container_size, adict
        )

    def _run_sol_2d_offset_calibration(self, calibrator, screen_w, screen_h, screen_x, screen_y,
                                        aruco_markers_px, aruco_imgs, marker_container_size, adict):
        """Run the 2D offset calibration process with homography-based target positioning."""
        import os as os_module

        # Create a ScreenProjector3D for homography computation
        cam_matrix = self.sol_cam_params.get('cam_matrix')
        dist_coeffs = self.sol_cam_params.get('dist_coeffs')
        if cam_matrix is None:
            cam_matrix = np.array([[screen_w, 0, screen_w / 2], [0, screen_w, screen_h / 2], [0, 0, 1]], dtype=float)
            dist_coeffs = np.zeros(5)

        sol_projector = ScreenProjector3D(cam_matrix, dist_coeffs, adict,
                                          smoothing_factor=self.safe_get_float(self.sol_pose_smooth_var, 0.1))

        # Physical screen width in meters
        screen_width_m = self.safe_get_float(self.scr_width_cm_var, 53.0) / 100.0
        marker_physical_size_m = self.safe_get_int(self.sol_marker_size_var, 80) / screen_w * screen_width_m

        # Start background ArUco detection to build the homography
        sol_projector.start_background_detection(
            marker_physical_size_m,
            aruco_markers_px,
            marker_container_size,
            screen_w, screen_h, screen_width_m
        )

        # Examiner monitoring window - only when there IS a separate examiner screen.
        # It used to clamp an unusable index to monitor 0, which dropped the operator
        # window on top of the subject's calibration screen.
        try:
            tester_screen_idx = int(self.sol_offset_tester_screen_var.get().split(':')[0].strip())
        except Exception:
            tester_screen_idx = 1  # Default to second screen

        monitors = getattr(self, 'monitor_info_list', None) or get_monitor_info_windows()
        show_tester = (len(monitors) > 1 and 0 <= tester_screen_idx < len(monitors)
                       and tester_screen_idx != self.test_screen_monitor().get('index', 0))
        if show_tester:
            tester_x = monitors[tester_screen_idx].get('x', 0)
            tester_y = monitors[tester_screen_idx].get('y', 0)
        else:
            print("[2D Cal] No separate Examiner Screen - monitoring window suppressed.")

        # Setup user screen window - use NOFRAME instead of FULLSCREEN for multi-monitor support
        os_module.environ['SDL_VIDEO_WINDOW_POS'] = f"{screen_x},{screen_y}"
        pygame.init()
        win = pygame.display.set_mode((screen_w, screen_h), pygame.NOFRAME)
        pygame.display.set_caption("Sol 2D Offset Calibration")

        # Force window to front so SPACE key works immediately
        try:
            user32 = ctypes.windll.user32
            hwnd = pygame.display.get_wm_info()['window']
            fg_thread = user32.GetWindowThreadProcessId(user32.GetForegroundWindow(), None)
            our_thread = user32.GetCurrentThreadId()
            if fg_thread != our_thread:
                user32.AttachThreadInput(fg_thread, our_thread, True)
            user32.SetForegroundWindow(hwnd)
            user32.BringWindowToTop(hwnd)
            if fg_thread != our_thread:
                user32.AttachThreadInput(fg_thread, our_thread, False)
        except Exception as e:
            print(f"[2D Cal] Could not bring window to front: {e}")

        # Setup examiner monitoring window (OpenCV)
        tester_win_name = "Examiner View - Sol 2D Calibration"
        if show_tester:
            cv2.namedWindow(tester_win_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(tester_win_name, 800, 600)
            cv2.moveWindow(tester_win_name, tester_x + 50, tester_y + 50)

        clock = pygame.time.Clock()
        font = pygame.font.SysFont(None, 36)
        small_font = pygame.font.SysFont(None, 24)

        running = True
        latest_gaze = None
        latest_frame = None
        homography_ready = False
        homography_good = False  # True only when homography passes quality check
        H_screen_to_image = None
        target_pos_camera = None

        # Multi-sample collection (like GazeFollower's 45 frames per point)
        SAMPLES_TO_COLLECT = 30  # at least 30 render-frame samples (legacy_30frame_mean) ...
        collect_s = max(self.safe_get_float(self.calib_collect_s_var, 3.0), 0.0)   # ... and this long
        estimator = self.calib_point_estimator_var.get()
        if estimator not in stability.ESTIMATORS:
            estimator = stability.STEADIEST
        # Auto-advance (default): a point starts when the homography is good and ends by
        # stability.Dwell; "space": SPACE starts it and it collects collect_s (the two lines above).
        auto = self.calib_point_advance_var.get() != "space"
        # Auto-advance: the previous point's stable gaze and its target (stability.moved_from).
        prev_point_gaze, prev_point_target = None, None
        dwell_cfg = {"threshold_deg": self.safe_get_float(self.point_threshold_deg_var, stability.THRESHOLD_DEG),
                     "stable_s": self.safe_get_float(self.point_stable_s_var, stability.STABLE_S),
                     "max_dwell_s": self.safe_get_float(self.point_max_dwell_s_var, stability.MAX_DWELL_S)}
        dwell = None
        collecting_samples = False
        collected_gaze_samples = []
        collected_sdk = []          # every SDK sample of the point: (sdk ms, x, y, valid)
        collection_start_time = 0
        point_note = ""             # why the last point was not accepted
        scene_stale = True          # until the first scene frame (computed further down each frame)
        logged_strict = None        # strict validity of the last homography_log row

        # Minimum frames to wait for stable homography
        MIN_FRAMES_FOR_HOMOGRAPHY = 100
        frame_count = 0
        total_scene_frames = 0   # scene frames actually pulled from the queue (diagnostic)
        # The Sol scene stream can die mid-calibration (the SDK's H.264 decode is crash-prone).
        # ArUco then keeps re-detecting the LAST frame, so markers/"CALIBRATED" still look
        # healthy while nothing can ever change - the calibration just hangs. Same failure the
        # accuracy test got a STALE banner for in v1.2.1; this is the calibration's version.
        last_scene_t = None
        SCENE_STALE_S = 2.0

        # The target (ring, picture or GIF), every frame decoded before the loop (target_sprite.py)
        target = target_sprite.load(calibrator.target_image_path, calibrator.target_display_size,
                                    self.target_center_dot_var.get())
        calibrator.target_image_path = target.path or ""    # the profile names what was shown

        # Focus-independent key detection via Win32 API
        # Allows SPACE/Q to work even when the OpenCV tester window has focus
        _prev_space_down = False
        _prev_q_down = False
        _prev_r_down = _prev_s_down = False
        try:
            _user32_key = ctypes.windll.user32
        except Exception:
            _user32_key = None

        # Every calibration run is a session of its own (doc/session_bundle.md): its folder holds
        # the per-point statistics, the events and a copy of the profile it wrote.
        username = self.user_var.get().strip() or "anonymous"
        self._note_identity_changes()
        view_dist_cm = self.safe_get_float(self.view_dist_cm_var, 60.0)
        screen_width_cm = self.safe_get_float(self.scr_width_cm_var, 53.0)
        # The run folder's name is the calib_session_id, and the name of the profile it saves.
        calib_folder = identity.output_root("sol2d_calibration") / identity.session_folder_name(
            "sol2d_calibration", username, None, time.strftime('%Y%m%d_%H%M%S'))
        new_profile = sol2d_profiles.profile_path(calib_folder.name)
        bundle = session_bundle.start(
            calib_folder,
            "sol2d_calibration", user_name=username, operator_code=self.operator_code_var.get(),
            identity=self._identity_fields("sol2d_calibration"),
            display={"screen_w_px": screen_w, "screen_h_px": screen_h, "screen_width_cm": screen_width_cm,
                     "view_dist_cm": view_dist_cm, "dpi_scale": monitor_dpi_scale(screen_x + 1, screen_y + 1),
                     "subject_monitor_index": self.test_screen_monitor().get('index'),
                     "tester_monitor_index": tester_screen_idx if show_tester else None},
            mapping={"gaze_method": "2D", "gaze_smooth": None,
                     "pose_smooth": self.safe_get_float(self.sol_pose_smooth_var, 0.1), "eval_source": "Sol"},
            protocol_params={"offset_mode": calibrator.offset_mode, "n_points_planned": len(calibrator.positions),
                             "samples_per_point_render_frames": SAMPLES_TO_COLLECT,
                             "calib_collect_s": collect_s, "calib_point_estimator": estimator,
                             "target_display_size_px": calibrator.target_display_size,
                             "point_advance": "auto" if auto else "space", **dwell_cfg},
            config=self._collect_gui_values())
        target.note(bundle, self.safe_get_float(self.sol_offset_target_deg_var, 2.5))
        # Bundle v2: every SDK sample and every homography of the run (doc/session_bundle.md).
        from ntuh.recording import replay_streams
        from ntuh.sol import sol_ipc
        from ntuh.sol.accuracy_test import px_to_deg
        streams = replay_streams.SolStreams(bundle.folder, None)
        shown_points = []           # per point shown: name, target and the statistics of its samples
        collected_gaze_valid = []   # gaze_2d validity of each collected sample
        abort_key = None            # "q" / "window_close" when the operator cancelled
        # The per-point record (calib_points.csv, and the profile's per_point). LOO errors in
        # degrees only in screen mode, where px are screen px.
        to_deg = ((lambda px: px_to_deg(px, view_dist_cm, screen_w, screen_width_cm))
                  if calibrator.offset_mode == OFFSET_MODE_SCREEN else None)
        point_rows = None

        try:
            while running and not calibrator.calibration_complete:
                space_pressed = retry_pressed = skip_pressed = False

                # Handle events from pygame (works when user screen has focus)
                for ev in pygame.event.get():
                    if ev.type == pygame.QUIT:
                        running = False
                        abort_key = abort_key or "window_close"
                    elif ev.type == pygame.KEYDOWN:
                        if ev.key == pygame.K_q:
                            running = False
                            abort_key = abort_key or "q"
                        elif ev.key == pygame.K_SPACE:
                            space_pressed = True
                        elif _user32_key is None:   # R / S once only: the async poll below has them
                            retry_pressed = retry_pressed or ev.key == pygame.K_r
                            skip_pressed = skip_pressed or ev.key == pygame.K_s

                # Focus-independent key detection via Win32 GetAsyncKeyState
                # Detects key presses regardless of which window has focus
                if _user32_key and running:
                    space_down = bool(_user32_key.GetAsyncKeyState(0x20) & 0x8000)
                    q_down = bool(_user32_key.GetAsyncKeyState(0x51) & 0x8000)
                    if space_down and not _prev_space_down:
                        space_pressed = True
                    if q_down and not _prev_q_down:
                        running = False
                        abort_key = abort_key or "q"
                    _prev_space_down = space_down
                    _prev_q_down = q_down
                    r_down = bool(_user32_key.GetAsyncKeyState(0x52) & 0x8000)
                    s_down = bool(_user32_key.GetAsyncKeyState(0x53) & 0x8000)
                    retry_pressed, skip_pressed = r_down and not _prev_r_down, s_down and not _prev_s_down
                    _prev_r_down, _prev_s_down = r_down, s_down

                # Auto-advance: a point starts once the homography is good (again after R)
                if (auto and running and not collecting_samples and homography_good and not scene_stale
                        and H_screen_to_image is not None):
                    collecting_samples = True
                    collected_gaze_samples, collected_gaze_valid, collected_sdk, point_note = [], [], [], ""
                    collection_start_time = time.time()
                    dwell = stability.Dwell(to_deg=lambda px: px_to_deg(px, view_dist_cm, screen_w, screen_width_cm),
                                            accept=stability.moved_from(
                                                prev_point_gaze, prev_point_target,
                                                calibrator.get_current_target_screen_position()),
                                            **dwell_cfg)
                    bundle.event("collect_start", target_idx=len(shown_points),
                                 target_name=calibrator.get_current_position_name(),
                                 sdk_ts=streams.last_sdk_ts, mode="auto")

                # Process SPACE press (from any source)
                if space_pressed and running and not auto:
                    if homography_good and not collecting_samples and H_screen_to_image is not None:
                        collecting_samples = True
                        collected_gaze_samples = []
                        collected_gaze_valid = []
                        collected_sdk, point_note = [], ""
                        collection_start_time = time.time()
                        bundle.event("collect_start", target_idx=len(shown_points),
                                     target_name=calibrator.get_current_position_name(),
                                     sdk_ts=streams.last_sdk_ts)
                        print(f"[2D Cal] Starting sample collection for point {calibrator.current_point_index + 1}...")
                    elif not homography_good:
                        print(f"[2D Cal] Cannot record - homography not stable yet. Wait for quality check to pass.")

                # Drain the gaze queue (at most 20 per frame so a backlog cannot stall the loop)
                drained = []
                for _ in range(20):
                    try:
                        drained.append(self.sol_gaze_queue.get_nowait())
                    except queue.Empty:
                        break
                if drained:
                    latest_gaze = drained[-1]

                # Bundle v2: a homography_log row whenever the projector's homography or its strict
                # validity changes, then every drained sample mapped through it.
                H_log = sol_projector.get_homography()
                strict_now = sol_projector.is_homography_valid(strict=True)
                if (H_log is not None or streams.H is not None) and (
                        strict_now != logged_strict or not np.array_equal(H_log, streams.H)):
                    streams.homography(H_log, strict_now, source="inprocess",
                                       marker_ids=sol_projector.get_detected_marker_ids())
                    logged_strict = strict_now
                # (in the shape the Sol child sends: plain eye_status, timestamp = SDK timestamp_ms)
                sdk = [sol_ipc.reconstruct(d) for d in map(sol_ipc.gaze_to_dict, drained) if d is not None]
                _n0 = streams.n_samples                      # sample_idx of sdk[0]
                _logged = streams.samples(sdk, replay_streams.h_state(scene_stale, strict_now, H_log is not None),
                                          None if last_scene_t is None else time.time() - last_scene_t,
                                          "collecting" if collecting_samples else "idle", len(shown_points))
                if collecting_samples:
                    collected_sdk += [(g.timestamp, g.combined.gaze_2d.x, g.combined.gaze_2d.y,
                                       replay_streams.sample_valid(g)) for g in sdk]
                if auto and collecting_samples:     # in raw_screen; items for stability.dwell_estimate
                    for _s in _logged:
                        _g = sdk[_s[0] - _n0]
                        dwell.feed(_g.timestamp, _s[1], _s[3], homography_good and not scene_stale,
                                   (_g.timestamp, _g.combined.gaze_2d.x, _g.combined.gaze_2d.y, _s[3]))

                # If collecting samples, add ONE sample per render frame (30fps): the legacy estimate
                if collecting_samples and latest_gaze:
                    g2d = latest_gaze.combined.gaze_2d
                    collected_gaze_samples.append((g2d.x, g2d.y))
                    collected_gaze_valid.append(bool(getattr(g2d, 'validity', False)))

                # Collected long enough (calib_collect_s, and at least 30 render frames)? Then the
                # point estimate; a point without a steady valid second is not accepted: SPACE again.
                est = None
                if (not auto and collecting_samples and len(collected_gaze_samples) >= SAMPLES_TO_COLLECT
                        and time.time() - collection_start_time >= collect_s):
                    est = stability.point_estimate(estimator, collected_gaze_samples, collected_sdk)
                    if est is None:
                        point_note = "NOT STEADY (no 1 s of steady valid gaze) - press SPACE again"
                        print(f"[2D Cal] Point {calibrator.current_point_index + 1} not accepted: {point_note}")
                        bundle.event("collect_discard", target_idx=len(shown_points),
                                     target_name=calibrator.get_current_position_name(),
                                     reason="no_steady_window", n_sdk_samples=len(collected_sdk),
                                     n_sdk_valid=sum(s[3] for s in collected_sdk))
                        collecting_samples = False
                        collected_gaze_samples = []

                # Auto-advance decided (or R / S): the point is the median gaze_2d of the stable second
                # (insufficient: of the steadiest second; none: not trained, the next point follows).
                if auto and collecting_samples and (dwell.state or retry_pressed or skip_pressed):
                    _key = "point_retry" if retry_pressed else "point_skip" if skip_pressed else None
                    bundle.event(_key or ("point_auto_advance" if dwell.state == stability.ADVANCE
                                          else "point_insufficient"),
                                 target_idx=len(shown_points), target_name=calibrator.get_current_position_name(),
                                 spread_deg=dwell.spread_deg, not_moved=dwell.n_not_moved, **dwell.columns())
                    est = None if _key else stability.dwell_estimate(dwell)
                    if est is not None and dwell.window is not None:
                        prev_point_gaze = (dwell.window["x"], dwell.window["y"])
                        prev_point_target = calibrator.get_current_target_screen_position()
                    if est is None and not retry_pressed:   # a calib_points.csv row without a model point
                        point_target = calibrator.get_current_target_screen_position() or ("", "")
                        shown_points.append({"name": calibrator.get_current_position_name(),
                                             "target_x": point_target[0], "target_y": point_target[1],
                                             **(sample_stats(collected_gaze_samples, collected_gaze_valid)
                                                if collected_gaze_samples else {}),
                                             "collect_start_ms": int(collection_start_time * 1000),
                                             "collect_end_ms": int(time.time() * 1000),
                                             "n_render_samples": len(collected_gaze_samples),
                                             "n_sdk_samples": len(collected_sdk),
                                             "n_sdk_valid": sum(s[3] for s in collected_sdk), **dwell.columns()})
                        calibrator.current_point_index += 1
                        if calibrator.current_point_index >= len(calibrator.positions):
                            calibrator.calibration_complete = True
                    if est is None:
                        collecting_samples = False
                        collected_gaze_samples = []

                if est is not None:
                    try:
                        # For the calibration record: this point's target and sample statistics,
                        # whether or not the point ends up in the model.
                        points_before = len(calibrator.model.calibration_points)
                        point_target = calibrator.get_current_target_screen_position() or ("", "")
                        shown_points.append({"name": calibrator.get_current_position_name(),
                                             "target_x": point_target[0], "target_y": point_target[1],
                                             **sample_stats(collected_gaze_samples, collected_gaze_valid),
                                             "collect_start_ms": int(collection_start_time * 1000),
                                             "collect_end_ms": int(time.time() * 1000),
                                             "n_render_samples": len(collected_gaze_samples),
                                             "n_sdk_samples": len(collected_sdk),
                                             "n_sdk_valid": sum(s[3] for s in collected_sdk), **est,
                                             **(dwell.columns() if auto else {})})
                        # The point's gaze_2d: calib_point_estimator (stability.point_estimate)
                        avg_x, avg_y = est["est_x"], est["est_y"]
                        avg_gaze_2d = (avg_x, avg_y)

                        print(f"[2D Cal] Collected {len(collected_gaze_samples)} render / {len(collected_sdk)} SDK "
                              f"samples: {estimator}=({avg_x:.1f}, {avg_y:.1f}), window "
                              f"{est['window_start_sdk_ms']}-{est['window_end_sdk_ms']} ms")

                        if calibrator.offset_mode == OFFSET_MODE_SCREEN:
                            # SCREEN-SPACE: map the averaged raw gaze through the CURRENT forward
                            # homography (no offset/cull/smoothing) and record vs the target screen
                            # position. The learned offset is applied AFTER the homography.
                            H_now = H_log       # the matrix logged this frame (streams.h_id)
                            target_screen = calibrator.get_current_target_screen_position()
                            mapped_screen = None
                            if H_now is not None:
                                s_vec = np.array([avg_gaze_2d[0], avg_gaze_2d[1], 1.0], dtype=float)
                                d_vec = H_now @ s_vec
                                if abs(d_vec[2]) > 1e-6:
                                    mapped_screen = (float(d_vec[0] / d_vec[2]), float(d_vec[1] / d_vec[2]))
                            if mapped_screen is not None and target_screen is not None:
                                calibrator.record_calibration_point_screen(mapped_screen, target_screen)
                            else:
                                print("[2D Cal] WARNING: no valid homography to map this point; skipping")
                                calibrator.current_point_index += 1
                                if calibrator.current_point_index >= len(calibrator.positions):
                                    calibrator.calibration_complete = True
                        else:
                            # CAMERA-SPACE (legacy): record raw gaze vs the target's camera-image
                            # position via the inverse homography (offset applied BEFORE homography).
                            if H_screen_to_image is not None:
                                calibrator.record_calibration_point_with_homography(avg_gaze_2d, H_screen_to_image)
                            else:
                                print("[2D Cal] WARNING: no homography for camera-space point; skipping")
                                calibrator.current_point_index += 1
                                if calibrator.current_point_index >= len(calibrator.positions):
                                    calibrator.calibration_complete = True
                        recorded = len(calibrator.model.calibration_points) > points_before
                        if recorded:        # the profile keeps how its point was estimated
                            calibrator.model.calibration_points[-1].update(est)
                        bundle.event("collect_end" if recorded else "point_skipped",
                                     target_idx=len(shown_points) - 1, target_name=shown_points[-1]["name"],
                                     n=shown_points[-1]["n"], n_valid=shown_points[-1]["n_valid"],
                                     sdk_ts=streams.last_sdk_ts, h_id=streams.h_id,
                                     n_sdk_samples=shown_points[-1]["n_sdk_samples"],
                                     n_sdk_valid=shown_points[-1]["n_sdk_valid"])
                    except Exception as e:
                        print(f"[2D Cal] Error recording calibration point: {e}")
                        traceback.print_exc()
                        bundle.event("exception", where="calibration_point", error=f"{type(e).__name__}: {e}")

                    collecting_samples = False
                    collected_gaze_samples = []

                # Get latest scene frame and submit for ArUco detection
                # Limit to 10 items per frame to prevent long delays when queue builds up
                scene_frames_this_loop = 0
                for _ in range(10):
                    try:
                        frame = self.sol_scene_queue.get_nowait()
                        scene_frames_this_loop += 1
                        if hasattr(frame, 'img') and frame.img is not None:
                            latest_frame = frame.img
                        elif hasattr(frame, 'get_buffer'):
                            try:
                                w, h = 1328, 1200
                                buf = frame.get_buffer()
                                arr = np.frombuffer(buf, dtype=np.uint8)
                                latest_frame = arr.reshape((h, w, 3))
                            except:
                                pass
                        elif isinstance(frame, np.ndarray):
                            latest_frame = frame
                    except queue.Empty:
                        break

                # Submit frame for ArUco detection (builds homography)
                if latest_frame is not None:
                    sol_projector.submit_frame_for_pose(latest_frame.copy())

                # Count frames
                frame_count += 1
                total_scene_frames += scene_frames_this_loop
                if scene_frames_this_loop:
                    last_scene_t = time.time()
                scene_age_s = None if last_scene_t is None else time.time() - last_scene_t
                scene_stale = scene_age_s is None or scene_age_s > SCENE_STALE_S

                # Check homography status and quality (strict mode for calibration)
                homography_ready = sol_projector.is_homography_valid(strict=True)

                # Periodic diagnostic. "Waiting for ArUco
                # markers" has three very different causes - no scene frames reaching us, frames
                # but no markers detected, or markers but too few for a strict homography - and
                # the status bar cannot tell them apart.
                try:
                    n_ids = len(sol_projector.get_detected_marker_ids() or [])
                except Exception:
                    n_ids = -1
                if frame_count % 60 == 1:
                    print(f"[2D Cal DEBUG] loop={frame_count} scene_frames={total_scene_frames} "
                          f"scene_age={'never' if scene_age_s is None else f'{scene_age_s:.1f}s'} "
                          f"markers_detected={n_ids} homography_strict={homography_ready} "
                          f"homography_any={sol_projector.is_homography_valid()}")
                homography_good = False
                if homography_ready:
                    H_screen_to_image = sol_projector.get_screen_to_image_homography()

                    # Validate homography quality by checking if screen center maps reasonably
                    if H_screen_to_image is not None and frame_count >= MIN_FRAMES_FOR_HOMOGRAPHY:
                        # Test: screen center should map to somewhere within camera image
                        test_screen = (screen_w // 2, screen_h // 2)
                        test_cam = sol_projector.project_screen_to_image(test_screen)
                        if test_cam is not None:
                            cam_x, cam_y = test_cam
                            # Camera is 1328x1200 - check if result is reasonable
                            if 100 < cam_x < 1200 and 100 < cam_y < 1100:
                                homography_good = True
                            else:
                                # Bad homography - screen center maps outside camera
                                if frame_count % 100 == 0:
                                    print(f"[2D Cal] Homography quality check FAILED: screen({test_screen[0]}, {test_screen[1]}) -> cam({cam_x:.1f}, {cam_y:.1f})")

                    # Compute target position in camera image using homography
                    target_screen_pos = calibrator.get_current_target_screen_position()
                    if target_screen_pos and H_screen_to_image is not None and homography_good:
                        target_pos_camera = calibrator.compute_target_camera_position(H_screen_to_image)
                    else:
                        target_pos_camera = None

                # === EXAMINER MONITORING WINDOW ===
                if show_tester and latest_frame is not None:
                    tester_view = latest_frame.copy()

                    # Draw current gaze point (blue circle)
                    if latest_gaze:
                        g2d = latest_gaze.combined.gaze_2d
                        gaze_x, gaze_y = int(g2d.x), int(g2d.y)
                        cv2.circle(tester_view, (gaze_x, gaze_y), 15, (255, 0, 0), 3)
                        cv2.putText(tester_view, "Gaze", (gaze_x + 20, gaze_y - 10),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

                    # Draw projected target position (green circle)
                    if target_pos_camera:
                        tx, ty = int(target_pos_camera[0]), int(target_pos_camera[1])
                        cv2.circle(tester_view, (tx, ty), 20, (0, 255, 0), 3)
                        cv2.drawMarker(tester_view, (tx, ty), (0, 255, 0), cv2.MARKER_CROSS, 30, 2)
                        cv2.putText(tester_view, "Target", (tx + 25, ty - 15),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                    # Draw offset line between gaze and target
                    if latest_gaze and target_pos_camera:
                        gaze_x, gaze_y = int(latest_gaze.combined.gaze_2d.x), int(latest_gaze.combined.gaze_2d.y)
                        tx, ty = int(target_pos_camera[0]), int(target_pos_camera[1])
                        cv2.line(tester_view, (gaze_x, gaze_y), (tx, ty), (0, 255, 255), 2)
                        offset_dist = np.sqrt((gaze_x - tx)**2 + (gaze_y - ty)**2)
                        mid_x, mid_y = (gaze_x + tx) // 2, (gaze_y + ty) // 2
                        cv2.putText(tester_view, f"Offset: {offset_dist:.1f}px", (mid_x, mid_y - 10),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

                    # Status bar at top
                    pos_name = calibrator.get_current_position_name() or "Complete"
                    point_num = calibrator.current_point_index + 1
                    total_points = len(calibrator.positions)

                    status_text = f"Position: {pos_name} ({point_num}/{total_points})"

                    if collecting_samples and auto:
                        # Point progress: usable time of max, the spread of the latest second vs the threshold
                        _sp = "--" if dwell.spread_deg is None else f"{dwell.spread_deg:.2f}"
                        homog_status = (f"AUTO {dwell.dwell_ms / 1000.0:.1f}/{dwell_cfg['max_dwell_s']:.1f} s  spread "
                                        f"{_sp}/{dwell_cfg['threshold_deg']:.2f} deg"
                                        + ("" if homography_good and not scene_stale else "  (paused)"))
                        homog_color = (0, 255, 255)
                        _f = min(1.0, dwell.dwell_ms / (1000.0 * dwell_cfg['max_dwell_s'] or 1.0))
                        _ok = dwell.spread_deg is not None and dwell.spread_deg <= dwell_cfg['threshold_deg']
                        cv2.rectangle(tester_view, (0, 61), (int(tester_view.shape[1] * _f), 66),   # under the bar
                                      (0, 220, 0) if _ok else (0, 200, 255), -1)
                    elif collecting_samples:
                        homog_status = f"COLLECTING... {time.time() - collection_start_time:.1f}/{collect_s:.1f} s"
                        homog_color = (0, 255, 255)  # Yellow
                    elif homography_good:
                        homog_status = point_note or "READY - Press SPACE"
                        homog_color = (0, 255, 0)
                    elif homography_ready:
                        homog_status = f"Stabilizing... ({frame_count}/{MIN_FRAMES_FOR_HOMOGRAPHY})"
                        homog_color = (0, 200, 255)  # Orange
                    else:
                        homog_status = "Waiting for ArUco..."
                        homog_color = (0, 100, 255)

                    cv2.rectangle(tester_view, (0, 0), (tester_view.shape[1], 60), (40, 40, 40), -1)
                    cv2.putText(tester_view, status_text, (10, 25),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    cv2.putText(tester_view, homog_status, (10, 50),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, homog_color, 2)
                    cv2.putText(tester_view, "R=Redo S=Skip Q=Quit" if auto else "SPACE=Record  Q=Quit",
                                (tester_view.shape[1] - 250, 25),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

                    cv2.imshow(tester_win_name, tester_view)

                # Pump OpenCV's event loop every frame, examiner window or not. This process
                # keeps other HighGUI windows alive (webcam preview), and this waitKey used to
                # run unconditionally - it was inside the examiner block only by accident of
                # where the imshow sat.
                cv2.waitKey(1)

                # === USER SCREEN (Pygame) ===
                win.fill((50, 50, 50))

                # Draw ArUco markers
                for mid, pos in aruco_markers_px.items():
                    if mid in aruco_imgs:
                        cv_img = aruco_imgs[mid]
                        if len(cv_img.shape) == 2:
                            cv_img = cv2.cvtColor(cv_img, cv2.COLOR_GRAY2RGB)
                        elif cv_img.shape[2] == 4:
                            cv_img = cv2.cvtColor(cv_img, cv2.COLOR_BGRA2RGB)
                        else:
                            cv_img = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
                        py_img = pygame.image.frombuffer(cv_img.tobytes(), cv_img.shape[1::-1], "RGB")
                        win.blit(py_img, (pos[0], pos[1]))

                # Draw target at current calibration position
                target_screen_pos = calibrator.get_current_target_screen_position()
                if target_screen_pos:
                    target.draw(win, target_screen_pos)

                # Draw gaze visualization if enabled
                if self.sol_cal_show_gaze_var.get() and latest_gaze and sol_projector.is_homography_valid():
                    try:
                        g2d = latest_gaze.combined.gaze_2d
                        gaze_2d_pt = (g2d.x, g2d.y)
                        # Project gaze to screen using homography (without offset correction during calibration)
                        screen_pt = sol_projector.project_gaze_2d_to_screen(gaze_2d_pt, apply_smoothing=False, apply_offset=False)
                        if screen_pt:
                            gx, gy = int(screen_pt[0]), int(screen_pt[1])
                            # Only draw if within screen bounds
                            if 0 <= gx < screen_w and 0 <= gy < screen_h:
                                pygame.draw.circle(win, (0, 255, 0), (gx, gy), 20, 4)
                                pygame.draw.circle(win, (0, 200, 0), (gx, gy), 8)
                    except Exception as e:
                        pass  # Don't crash if gaze projection fails

                # Status bar
                pos_name = calibrator.get_current_position_name() or "Complete"
                point_num = calibrator.current_point_index + 1
                total_points = len(calibrator.positions)

                if scene_stale:
                    # Checked FIRST: with a dead stream the markers/homography readouts below
                    # describe a frozen frame and would send the operator chasing marker sizes.
                    status_color = (255, 80, 80)
                    detect_text = ("SCENE VIDEO STALLED"
                                   + (" - no frames yet" if scene_age_s is None else f" {scene_age_s:.0f}s")
                                   + " - reconnect Sol / restart Chronus, then calibrate again")
                elif collecting_samples:
                    status_color = (255, 255, 100)  # Yellow
                    detect_text = ("COLLECTING" if auto else      # auto: progress on the examiner view only
                                   f"COLLECTING... {time.time() - collection_start_time:.1f}/{collect_s:.1f} s"
                                   ) + " - Keep looking at target!"
                elif homography_good:
                    status_color = (100, 255, 100)
                    detect_text = point_note or "READY - Press SPACE to start recording"
                elif homography_ready:
                    status_color = (255, 200, 100)
                    detect_text = f"Stabilizing homography... ({frame_count}/{MIN_FRAMES_FOR_HOMOGRAPHY})"
                else:
                    status_color = (255, 100, 100)
                    # Show the count, not just "waiting": a homography needs 4 markers
                    # (projector.py), and the usual reason it never gets there is that the
                    # markers are too small for the camera to resolve on a dense panel -
                    # which the operator can only fix by raising Pattern Size (px).
                    detect_text = (f"Waiting for ArUco markers... {n_ids}/4 detected"
                                   + ("  - markers too small? raise Sol tab > Pattern Size (px)"
                                      if 0 < n_ids < 4 else ""))

                pygame.draw.rect(win, (30, 30, 30), (0, screen_h - 50, screen_w, 50))

                status_line = f"Position: {pos_name} ({point_num}/{total_points}) | {detect_text}"
                text1 = font.render(status_line, True, status_color)
                text2 = small_font.render("Press Q to cancel", True, (150, 150, 150))

                win.blit(text1, (20, screen_h - 38))
                win.blit(text2, (screen_w - 150, screen_h - 30))

                pygame.display.flip()
                clock.tick(30)

            # Calibration complete or cancelled
            if calibrator.calibration_complete:
                # Train the model
                trained = calibrator.finish_calibration()
                bundle.event("calib_trained", trained=bool(trained),
                             n_points=len(calibrator.model.calibration_points),
                             **{f"loo_{k}_mean": float(np.mean(v)) if v else None
                                for k, v in calibrator.model.loo_errors.items()})
                saved, save_errors = False, []
                if trained:
                    # Save the model
                    model = calibrator.get_model()
                    n_pts = len(model.calibration_points)
                    point_rows = calib_point_rows(shown_points, model, to_deg)
                    saved = save_sol_2d_offset(
                        username,
                        None,
                        model,
                        screen_w, screen_h,
                        calibrator.target_image_path,
                        error_out=save_errors,
                        filepath=new_profile,       # a new file per run, never overwritten
                        extra=sol2d_profiles.profile_fields(
                            calib_folder.name, self.subject_code_var.get(), self._condition_code(),
                            session_bundle.software_block("VA_center_opt"), point_rows)
                    )
                    # A profile that did not reach the disk must not read as success, but the
                    # subject has just sat through the calibration: keep the trained model in
                    # memory so the accuracy test that follows under this User Name can use it.
                    self._unsaved_sol_2d = None if saved else {
                        'username': username, 'model': model, 'num_calibration_points': n_pts,
                        'calibration_timestamp': time.strftime("%Y-%m-%dT%H:%M:%S"), 'unsaved': True}
                    kind, title, text = calib_gate.calibration_done_dialog(
                        saved, n_pts, new_profile,
                        n_insufficient=sum(1 for p in shown_points
                                           if p.get("insufficient") == 1 and p.get("est_x") not in (None, "")),
                        n_planned=len(calibrator.positions))
                    show = {"info": messagebox.showinfo, "warning": messagebox.showwarning}.get(
                        kind, messagebox.showerror)
                    self.after(0, lambda: show(title, text))
                else:
                    save_errors.append("the offset model could not be trained")
                    self.after(0, lambda: messagebox.showerror("Calibration Failed",
                        "Failed to train the offset model. Please try again."))
                # In the record: saved or not, why not, and a copy of the profile as written.
                bundle.profile_written("sol2d_offset", new_profile,
                                       saved, error="; ".join(save_errors) or None, trained=bool(trained),
                                       points_recorded=len(calibrator.model.calibration_points))
            else:
                bundle.event("abort", key=abort_key)
                self.after(0, lambda: messagebox.showinfo("Calibration Cancelled", "2D offset calibration was cancelled."))

        except Exception as cal_error:
            print(f"[2D Cal] FATAL ERROR in calibration: {cal_error}")
            traceback.print_exc()
            bundle.crash(type(cal_error), cal_error, cal_error.__traceback__, where="sol2d_calibration")
            self.after(0, lambda e=str(cal_error): messagebox.showerror("Calibration Error", f"Calibration crashed: {e}"))

        finally:
            # The calibration record: calib_points.csv (also for a cancelled or crashed run), then
            # the session is closed.
            try:
                write_calib_points(bundle.folder / "calib_points.csv",
                                   point_rows if point_rows is not None
                                   else calib_point_rows(shown_points, calibrator.model, to_deg))
            except Exception as e:
                print(f"[2D Cal] Could not write calib_points.csv: {e}")
            bundle.update(streams=streams.close())
            if calibrator.calibration_complete:
                bundle.finish("completed")
            else:
                bundle.finish("aborted", "window_close" if abort_key == "window_close" else "operator_q")
            # Save homography for next session
            try:
                H = sol_projector.get_homography()
                if H is not None:
                    self.sol_cached_homography = H
                    print(f"[2D Cal] Cached homography for next session")
            except Exception as e:
                print(f"[2D Cal] Error caching homography: {e}")
            # Cleanup (with error handling to prevent crashes)
            try:
                sol_projector.stop_background_detection()
            except Exception as e:
                print(f"[2D Cal] Error stopping ArUco: {e}")
            try:
                # Only if it was created - destroying a window that never existed raises, and
                # that aborted the block before destroyAllWindows() could run.
                if show_tester:
                    cv2.destroyWindow(tester_win_name)
                cv2.destroyAllWindows()
            except Exception as e:
                print(f"[2D Cal] Error destroying windows: {e}")
            try:
                pygame.quit()
            except Exception as e:
                print(f"[2D Cal] Error quitting pygame: {e}")
            self.in_sol_offset_calibration = False
            # Pause scene stream when returning to settings to avoid native crash
            if self.active_sol_connector:
                self.active_sol_connector.pause_scene_stream()
            self.deiconify()
            self.after(100, self.update_sol_2d_offset_display)

    def preview_sol_gaze(self):
        """Preview Sol gaze mapping with ArUco markers on screen."""
        if not self.is_sol_connected:
            messagebox.showerror("Error", "Sol glasses not connected.")
            return

        if self.sol_cam_params is None:
            messagebox.showerror("Error", "Sol camera parameters not available.")
            return

        # Prepare ArUco assets
        aruco_dict_key = self.sol_aruco_dict_var.get()
        aruco_dict_map = {
            "DICT_4X4_50": cv2.aruco.DICT_4X4_50,
            "DICT_4X4_100": cv2.aruco.DICT_4X4_100,
            "DICT_4X4_250": cv2.aruco.DICT_4X4_250,
            "DICT_5X5_250": cv2.aruco.DICT_5X5_250,
            "DICT_6X6_250": cv2.aruco.DICT_6X6_250,
        }
        selected_dict_id = aruco_dict_map.get(aruco_dict_key, cv2.aruco.DICT_4X4_250)
        adict = cv2.aruco.getPredefinedDictionary(selected_dict_id)

        # The preview runs on the Subject Screen (General tab), not a picker of its own.
        screen = self.test_screen_monitor()
        screen_w, screen_h = screen['width'], screen['height']
        screen_x, screen_y = screen.get('x', 0), screen.get('y', 0)
        print(f"[Sol Preview] Using test screen {screen.get('index', 0)}: "
              f"{screen_w}x{screen_h} at ({screen_x}, {screen_y})")

        # Create ArUco markers
        sol_cfg_for_assets = {
            'marker_k': self.safe_get_int(self.sol_marker_k_var, 6),
            'marker_n': self.safe_get_int(self.sol_marker_n_var, 4),
            'marker_pattern_size': self.safe_get_int(self.sol_marker_size_var, 80)
        }
        aruco_markers_px, aruco_imgs = create_calibration_assets(screen_w, screen_h, adict, sol_cfg_for_assets)
        marker_container_size = sol_cfg_for_assets['marker_pattern_size'] + 30

        # Physical screen width in meters
        screen_width_m = self.safe_get_float(self.scr_width_cm_var, 53.0) / 100.0

        # Load 2D offset model if available
        preview_2d_offset_model = None
        if SOL_2D_OFFSET_AVAILABLE:
            username = self.user_var.get().strip() or 'anonymous'
            preview_2d_offset_data, offset_path, _ = self._load_sol_2d_profile()
            print(f"[Sol Preview] Looking for 2D offset: {offset_path} (exists: {offset_path.exists()})")
            if preview_2d_offset_data and preview_2d_offset_data.get('model') and preview_2d_offset_data['model'].is_trained:
                preview_2d_offset_model = preview_2d_offset_data['model']
                print(f"[Sol Preview] Loaded 2D offset model for user '{username}' ({len(preview_2d_offset_model.calibration_points)} points)")
            else:
                print(f"[Sol Preview] No 2D offset model found for user '{username}' in {offset_path.parent}")
            session_bundle.app_event("profile_loaded" if preview_2d_offset_model else "profile_missing",
                                     role="sol2d_offset", where="preview", looked_for_path=str(offset_path))

        # ---- Process-isolated Sol scene pipeline (preview) ----
        # The crash-prone scene H.264 decode + ArUco run in a CHILD process; the parent keeps a
        # lightweight projector fed homography/pose over IPC and does only gaze->screen math, so a
        # native SDK decode crash kills only the child (auto-respawned) and never the Tk app.
        from ntuh.sol.preview_client import SolPreviewClient

        cam_matrix = self.sol_cam_params.get('cam_matrix')
        dist_coeffs = self.sol_cam_params.get('dist_coeffs')
        if cam_matrix is None:
            cam_matrix = np.array([[screen_w, 0, screen_w / 2], [0, screen_w, screen_h / 2], [0, 0, 1]], dtype=float)
            dist_coeffs = np.zeros(5)

        pose_smooth = self.safe_get_float(self.sol_pose_smooth_var, 0.1)
        sol_params = {
            'ip': self.sol_ip_var.get(), 'port': self.safe_get_int(self.sol_port_var, 8080),
            'aruco_dict_id': int(selected_dict_id),
            'screen_w': screen_w, 'screen_h': screen_h, 'screen_x': screen_x, 'screen_y': screen_y,
            'marker_k': sol_cfg_for_assets['marker_k'], 'marker_n': sol_cfg_for_assets['marker_n'],
            'marker_pattern_size': sol_cfg_for_assets['marker_pattern_size'],
            'marker_container_size': marker_container_size,
            'screen_width_m': screen_width_m, 'pose_smooth': pose_smooth,
            'seed_homography': (self.sol_cached_homography.tolist()
                                if self.sol_cached_homography is not None else None),
        }

        # Hand the single device session over from the in-process connector to the child.
        self._stop_inprocess_sol()
        sol_client = SolPreviewClient(sol_params)
        sol_client.start()

        # Parent-side lightweight projector: NO decode, NO ArUco - just gaze->screen math.
        sol_projector = ScreenProjector3D(cam_matrix, dist_coeffs, adict, smoothing_factor=pose_smooth)
        # start_background_detection (skipped here) normally sets these; project_gaze_2d_to_screen
        # needs them for off-screen culling + smoothing reset.
        sol_projector.screen_width_px = screen_w
        sol_projector.screen_height_px = screen_h
        sol_projector.set_gaze_2d_smoothing_factor(self.safe_get_float(self.sol_gaze_smooth_var, 0.15))
        sol_projector.reset_gaze_2d_smoothing()
        if preview_2d_offset_model and preview_2d_offset_model.is_trained:
            sol_projector.set_gaze_2d_offset_model(preview_2d_offset_model)
            print(f"[Sol Preview] Applied 2D offset model")
        if self.sol_cached_homography is not None:
            sol_projector.set_homography(self.sol_cached_homography, valid=False)  # seed CACHED

        detected_marker_ids = []  # updated from the child's IPC homography messages

        # Set flag to prevent queue flushing
        self.in_sol_offset_calibration = True

        # Hide settings window
        self.withdraw()

        # Set window position and init pygame
        import os
        os.environ['SDL_VIDEO_WINDOW_POS'] = f"{screen_x},{screen_y}"
        pygame.init()
        win = pygame.display.set_mode((screen_w, screen_h), pygame.NOFRAME)
        pygame.display.set_caption("Sol Gaze Preview")

        # Make window transparent using Windows API
        # Color key: this specific color will be transparent
        TRANSPARENT_COLOR = (1, 1, 1)  # Nearly black, used as transparent key
        try:
            import ctypes
            from ctypes import wintypes

            # Get the window handle
            hwnd = pygame.display.get_wm_info()['window']

            # Windows constants
            GWL_EXSTYLE = -20
            WS_EX_LAYERED = 0x00080000
            WS_EX_TRANSPARENT = 0x00000020
            LWA_COLORKEY = 0x00000001

            user32 = ctypes.windll.user32

            # Set extended window style to layered
            style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            user32.SetWindowLongW(hwnd, GWL_EXSTYLE, style | WS_EX_LAYERED)

            # Set color key for transparency (RGB as 0x00BBGGRR)
            color_key = TRANSPARENT_COLOR[0] | (TRANSPARENT_COLOR[1] << 8) | (TRANSPARENT_COLOR[2] << 16)
            user32.SetLayeredWindowAttributes(hwnd, color_key, 0, LWA_COLORKEY)

            # Bring window to top
            user32.SetWindowPos(hwnd, -1, 0, 0, 0, 0, 0x0001 | 0x0002)  # HWND_TOPMOST, SWP_NOMOVE | SWP_NOSIZE

            print("[Sol Preview] Transparent window enabled")
        except Exception as e:
            print(f"[Sol Preview] Could not enable transparency: {e}")
            TRANSPARENT_COLOR = (128, 128, 128)  # Fallback to grey

        clock = pygame.time.Clock()
        font = pygame.font.SysFont(None, 36)
        small_font = pygame.font.SysFont(None, 24)

        running = True
        latest_gaze = None
        current_gaze_pt = None
        frame_count = 0

        # Pre-compose the static marker background once (instead of re-blitting 22 images on a 4K
        # surface every frame) to keep the render light. Scene decode + ArUco (and their ~15Hz
        # throttle) now run in the isolated child, off this process entirely.
        static_bg = pygame.Surface((screen_w, screen_h))
        static_bg.fill(TRANSPARENT_COLOR)
        for _mid, _pos in aruco_markers_px.items():
            if _mid in aruco_imgs:
                _cv = aruco_imgs[_mid]
                if len(_cv.shape) == 2:
                    _cv = cv2.cvtColor(_cv, cv2.COLOR_GRAY2RGB)
                elif _cv.shape[2] == 4:
                    _cv = cv2.cvtColor(_cv, cv2.COLOR_BGRA2RGB)
                else:
                    _cv = cv2.cvtColor(_cv, cv2.COLOR_BGR2RGB)
                static_bg.blit(pygame.image.frombuffer(_cv.tobytes(), _cv.shape[1::-1], "RGB"), (_pos[0], _pos[1]))

        print("[Sol Preview] Entering main loop...")
        try:
            while running:
                # Check if pygame display is still valid
                try:
                    if not pygame.display.get_init():
                        print("[Sol Preview] pygame display lost, exiting")
                        break
                except:
                    print("[Sol Preview] pygame check failed, exiting")
                    break
                frame_count += 1
                if frame_count == 1:
                    print("[Sol Preview] First frame processing...")
                try:
                    # Handle events
                    for ev in pygame.event.get():
                        if ev.type == pygame.QUIT:
                            running = False
                        elif ev.type == pygame.KEYDOWN:
                            if ev.key in (pygame.K_q, pygame.K_ESCAPE):
                                running = False

                    # Pull gaze + homography/pose from the isolated child (no in-process decode).
                    _gl = sol_client.drain_gaze()
                    if _gl:
                        latest_gaze = _gl[-1]   # keep last; do NOT reset to None between frames
                    for _m in sol_client.drain_msgs():
                        _t = _m.get('type')
                        if _t == 'homography':
                            _H = _m.get('H')
                            if _H is not None:
                                sol_projector.set_homography(np.array(_H, dtype=float), valid=_m.get('valid', False))
                            else:
                                sol_projector.homography_valid = bool(_m.get('valid', False))
                            detected_marker_ids = _m.get('ids', [])
                        elif _t == 'pose':
                            _rv = _m.get('rvec'); _tv = _m.get('tvec')
                            sol_projector.set_pose(
                                np.array(_rv, dtype=float) if _rv is not None else None,
                                np.array(_tv, dtype=float) if _tv is not None else None,
                                bool(_m.get('valid', False)))
                        elif _t == 'connected':
                            sol_client.resume()   # start scene streaming for ArUco
                        elif _t == 'connect_failed':
                            print(f"[Sol Preview] child connect failed: {_m.get('error')}")

                    # Supervisor: a child crash kills only the child; keep mapping on the frozen
                    # homography and auto-respawn.
                    _ev = sol_client.poll_supervisor(time.time(), sol_projector.get_homography())
                    if _ev == 'crashed':
                        sol_projector.homography_valid = False   # -> CACHED in 2D
                        detected_marker_ids = []
                        print(f"[Sol Preview] scene worker crashed (exit {sol_client.last_exitcode}); "
                              f"respawning - gaze frozen on cached homography")
                    elif _ev == 'respawned':
                        print("[Sol Preview] scene worker respawned")
                    elif _ev == 'failed':
                        print("[Sol Preview] scene worker could not recover; exiting preview")
                        running = False

                    # Process gaze (2D homography mapping, the only gaze method)
                    debug_this_frame = (frame_count % 100 == 0)

                    if latest_gaze is not None:
                        try:
                            h_valid = sol_projector.is_homography_valid()
                            if not h_valid:
                                if debug_this_frame:
                                    print(f"[Sol Preview] Frame {frame_count}: method=2D, homography NOT valid")
                            else:
                                has_g2d = hasattr(latest_gaze.combined, 'gaze_2d')
                                if not has_g2d:
                                    if debug_this_frame:
                                        print(f"[Sol Preview] Frame {frame_count}: method=2D, homography OK, but gaze_2d attribute MISSING (attrs: {[a for a in dir(latest_gaze.combined) if not a.startswith('_')]})")
                                else:
                                    g2d = latest_gaze.combined.gaze_2d
                                    gaze_2d_pt = (g2d.x, g2d.y)
                                    screen_pt = sol_projector.project_gaze_2d_to_screen(gaze_2d_pt)
                                    if screen_pt:
                                        current_gaze_pt = screen_pt
                                    elif debug_this_frame:
                                        print(f"[Sol Preview] Frame {frame_count}: method=2D, gaze_2d=({g2d.x:.1f}, {g2d.y:.1f}), project returned None")
                        except Exception as e:
                            print(f"[Sol Preview] Gaze processing error: {e}")
                            traceback.print_exc()
                    elif debug_this_frame:
                        gaze_q_size = self.sol_gaze_queue.qsize() if hasattr(self.sol_gaze_queue, 'qsize') else '?'
                        print(f"[Sol Preview] Frame {frame_count}: NO gaze data from Sol glasses (queue size: {gaze_q_size})")

                    # Log progress every 100 frames
                    if debug_this_frame:
                        print(f"[Sol Preview] Frame {frame_count}, gaze_pt={current_gaze_pt}")

                    # Render - blit the pre-composed static marker background (includes the
                    # transparent color key). Re-blitting all markers on a 4K surface every frame
                    # was a major main-thread GIL hog that starved the Sol scene RTP reader.
                    win.blit(static_bg, (0, 0))

                    # Draw green dots on detected markers (from the child's IPC detection status)
                    for mid in detected_marker_ids:
                        if mid in aruco_markers_px:
                            pos = aruco_markers_px[mid]
                            # Center of the marker container
                            center_x = pos[0] + marker_container_size // 2
                            center_y = pos[1] + marker_container_size // 2
                            pygame.draw.circle(win, (0, 255, 0), (center_x, center_y), 10)

                    # Draw gaze point (only if within screen bounds)
                    if current_gaze_pt:
                        gx, gy = current_gaze_pt
                        # Skip rendering if gaze is outside screen (user looking away)
                        if 0 <= gx < screen_w and 0 <= gy < screen_h:
                            pygame.draw.circle(win, (0, 255, 0), current_gaze_pt, 20, 4)
                            pygame.draw.circle(win, (0, 200, 0), current_gaze_pt, 8)

                    # Status bar - show whether using live or cached homography
                    markers_active = sol_projector.is_homography_valid(strict=True)
                    has_homography = sol_projector.is_homography_valid()
                    if markers_active:
                        aruco_status = "LIVE"
                        aruco_color = (100, 255, 100)
                    elif has_homography:
                        aruco_status = "CACHED"
                        aruco_color = (255, 255, 100)  # Yellow for cached
                    else:
                        aruco_status = "WAITING"
                        aruco_color = (255, 100, 100)
                    status_text = f"Method: 2D | Homography: {aruco_status} | Gaze: {'OK' if current_gaze_pt else 'N/A'} | Press Q/ESC to exit"

                    pygame.draw.rect(win, (0, 0, 0), (0, screen_h - 50, screen_w, 50))
                    text_surf = font.render(status_text, True, (255, 255, 255))
                    win.blit(text_surf, (10, screen_h - 40))

                    pygame.display.flip()
                    clock.tick(30)  # 30fps is ample for the preview; frees CPU/GIL for the Sol RTP reader

                except Exception as loop_error:
                    print(f"[Sol Preview] Error in frame {frame_count}: {loop_error}")
                    traceback.print_exc()
                    # Continue running to allow graceful exit
                    time.sleep(0.1)

        except Exception as outer_error:
            print(f"[Sol Preview] FATAL ERROR: {outer_error}")
            traceback.print_exc()

        finally:
            # Save homography for use in calibration
            try:
                self.sol_cached_homography = sol_projector.get_homography()
                if self.sol_cached_homography is not None:
                    print(f"[Sol Preview] Cached homography for calibration")
            except Exception as e:
                print(f"[Sol Preview] Error caching homography: {e}")
            try:
                sol_client.stop()   # graceful stop of the isolated scene worker (closes device TCP)
            except Exception as e:
                print(f"[Sol Preview] Error stopping scene worker: {e}")
            try:
                pygame.quit()
            except Exception as e:
                print(f"[Sol Preview] Error quitting pygame: {e}")
            self.in_sol_offset_calibration = False
            # Restore the in-process Sol connection for VA/VF tests + calibration. Brief pause so
            # the device frees the session the child just released.
            time.sleep(0.5)
            self._connect_inprocess_sol()
            # Small delay to ensure cleanup is complete before showing main window
            time.sleep(0.1)
            self.deiconify()

    def preview_webcam_gaze(self):
        """Verify webcam gaze accuracy. Shows a gray screen with five fixation targets
        (center / left / right / up / down) plus a live GREEN dot from the calibrated webcam
        GazeFollower, so the tester can ask the subject to look at each target and confirm the
        webcam gaze lands on it. Requires an existing webcam calibration profile.
        Press Q or ESC to exit."""
        if not self.enable_webcam_var.get():
            messagebox.showwarning("Webcam disabled", "Enable the Webcam tracker first (General tab).")
            return

        # The webcam model: the operator chooses when the Calibration Folder has none, as at Start.
        calib_path = self._webcam_model_folder("webcam_preview")
        if not calib_path:
            return
        calib_path = Path(calib_path)

        # Release the settings camera preview so GazeFollower can open the webcam
        self.stop_preview()

        # Resolve target screen (the subject's test screen)
        monitors = get_monitor_info_windows()
        try:
            scr_idx = int(str(self.sol_offset_user_screen_var.get()).split(':')[0].strip())
        except Exception:
            scr_idx = 0
        if scr_idx < 0 or scr_idx >= len(monitors):
            scr_idx = 0
        scr = monitors[scr_idx]
        W, H = scr['width'], scr['height']
        screen_x, screen_y = scr.get('x', 0), scr.get('y', 0)

        gf = None
        # A short record of every verification (doc/session_bundle.md): when, which webcam
        # profile (copied), and on how many frames the gaze landed on the screen.
        username = self.user_var.get().strip() or "anonymous"
        self._note_identity_changes()
        bundle = session_bundle.start(
            APP_DIR / "verify_gaze" / f"{username}_{time.strftime('%Y%m%d_%H%M%S')}", "verify_gaze",
            user_name=username, operator_code=self.operator_code_var.get(),
            display={"screen_w_px": W, "screen_h_px": H, "subject_monitor_index": scr_idx},
            mapping={"gaze_method": "webcam"}, config=self._collect_gui_values())
        frames = [0, 0]             # frames drawn, frames with the gaze dot on the screen
        self.withdraw()
        try:
            dcfg = DefaultConfig()
            dcfg.screen_size = np.array([W, H])
            cid = self.safe_get_int(self.camera_idx_var, 0)
            webcam = WebCamCamera(webcam_id=cid)
            calib = SVRCalibration(model_save_path=str(calib_path))
            gf = GazeFollower(config=dcfg, calibration=calib, camera=webcam)
            bundle.profile("webcam", calib_path, gf.calibration.has_calibrated)
            if not gf.calibration.has_calibrated:
                bundle.finish("aborted", "profile_not_calibrated")
                messagebox.showerror("Calibration required", "The selected profile is not calibrated.")
                return
            gf.start_sampling()
            time.sleep(0.1)

            import os
            os.environ['SDL_VIDEO_WINDOW_POS'] = f"{screen_x},{screen_y}"
            pygame.init()
            win = pygame.display.set_mode((W, H), pygame.NOFRAME)
            pygame.display.set_caption("Webcam Gaze Verification")
            ensure_pygame_focus()

            # Five fixation targets: center, left, right, up, down
            targets = [
                ("Center", 0.50, 0.50),
                ("Left",   0.12, 0.50),
                ("Right",  0.88, 0.50),
                ("Up",     0.50, 0.12),
                ("Down",   0.50, 0.88),
            ]
            target_px = [(name, int(fx * W), int(fy * H)) for (name, fx, fy) in targets]

            gray_bg = (128, 128, 128)
            label_font = pygame.font.SysFont(None, 36)
            info_font = pygame.font.SysFont(None, 28)
            clock = pygame.time.Clock()

            running = True
            while running:
                for ev in pygame.event.get():
                    if ev.type == pygame.QUIT:
                        running = False
                    if ev.type == pygame.KEYDOWN and ev.key in (pygame.K_q, pygame.K_ESCAPE):
                        running = False

                win.fill(gray_bg)
                # Draw the five targets as bullseyes
                for name, tx, ty in target_px:
                    pygame.draw.circle(win, (255, 255, 255), (tx, ty), 26, 3)
                    pygame.draw.circle(win, (40, 40, 40), (tx, ty), 12)
                    pygame.draw.circle(win, (255, 255, 255), (tx, ty), 3)
                    lbl = info_font.render(name, True, (60, 60, 60))
                    win.blit(lbl, (tx - lbl.get_width() // 2, ty + 32))

                # Live webcam gaze (green dot)
                gaze_ok = False
                try:
                    gi = gf.get_gaze_info()
                    if gi and getattr(gi, 'status', False):
                        coords = getattr(gi, 'filtered_gaze_coordinates', None) or getattr(gi, 'gaze_coordinates', None)
                        if coords is not None:
                            gx, gy = int(coords[0]), int(coords[1])
                            if 0 <= gx < W and 0 <= gy < H:
                                pygame.draw.circle(win, (0, 255, 0), (gx, gy), 20, 4)
                                pygame.draw.circle(win, (0, 200, 0), (gx, gy), 8)
                                gaze_ok = True
                except Exception:
                    pass
                frames[0] += 1
                frames[1] += gaze_ok

                s_surf = label_font.render("Gaze: OK" if gaze_ok else "Gaze: --", True,
                                           (0, 180, 0) if gaze_ok else (200, 60, 60))
                win.blit(s_surf, (20, 20))
                hint = info_font.render("Ask the subject to look at each target. Press Q/ESC to exit.",
                                        True, (40, 40, 40))
                win.blit(hint, (20, H - 40))

                pygame.display.flip()
                clock.tick(60)

        except Exception as e:
            print(f"[Webcam Preview] Error: {e}")
            traceback.print_exc()
            bundle.crash(type(e), e, e.__traceback__, where="verify_gaze")
            messagebox.showerror("Webcam Preview Error", str(e))
        finally:
            try:
                if gf:
                    gf.stop_sampling()
                    gf.release()
            except Exception as e:
                print(f"[Webcam Preview] Error releasing GazeFollower: {e}")
            bundle.update(verify_result={"frames": frames[0], "frames_gaze_on_screen": frames[1]})
            bundle.finish("completed")      # a second finish (not calibrated) does nothing
            try:
                pygame.quit()
            except Exception:
                pass
            time.sleep(0.1)
            self.deiconify()

    def build_rec_tab(self, parent, l_font, e_font):
        pad = self.ui_pad  # Use dynamic padding

        grp_rec = ttk.LabelFrame(parent, text="Recording Options"); grp_rec.pack(fill="x", padx=10, pady=5)
        r = 0

        ttk.Label(grp_rec, text="Resolution:", font=l_font).grid(row=r, column=0, sticky="w", **pad)
        ttk.Combobox(grp_rec, textvariable=self.rec_resolution_var, values=["Original", "1920x1080", "1280x720"], state="readonly", font=e_font).grid(row=r, column=1, sticky="w", **pad); r += 1

        ttk.Checkbutton(grp_rec, text="Record Webcam Data (Video & Gaze)", variable=self.rec_webcam_var).grid(row=r, column=0, columnspan=2, sticky="w", **pad); r += 1

        def _on_sol_rec_change(*args):
             if not self.rec_sol_data_var.get():
                 self.rec_sol_raw_video_var.set(False)
                 self.chk_sol_raw.configure(state="disabled")
             else:
                 self.chk_sol_raw.configure(state="normal")

        self.rec_sol_data_var.trace_add("write", _on_sol_rec_change)

        ttk.Checkbutton(grp_rec, text="Record Sol Glasses Data (Gaze)", variable=self.rec_sol_data_var).grid(row=r, column=0, columnspan=2, sticky="w", **pad); r += 1

        f_indent = ttk.Frame(grp_rec); f_indent.grid(row=r, column=0, columnspan=2, sticky="w", padx=(30, 10))
        self.chk_sol_raw = ttk.Checkbutton(f_indent, text="Export Raw Sol Video", variable=self.rec_sol_raw_video_var)
        self.chk_sol_raw.pack(side="left")
        _on_sol_rec_change()  # Init state
        r += 1

        ttk.Label(grp_rec, text="* Screen Recording is enabled if Webcam or Sol is recorded.", font=self.f_hint_italic).grid(row=r, column=0, columnspan=2, sticky="w", **pad)


    def parse_rgb(self, s, default=(127,127,127)):
        try:
            parts = [int(x.strip()) for x in s.split(",")]
            if len(parts) == 3: return tuple(np.clip(parts, 0, 255))
        except: pass
        return default

    def safe_get_int(self, var, default):
        try: return int(var.get())
        except: return default
    
    def safe_get_float(self, var, default):
        try: return float(var.get())
        except: return default

    def check_start_button_state(self):
        # Enable Start if (Sol is Disabled OR (Sol is Enabled AND Connected))
        # And ensure at least one tracker enabled? (Optional, logic TBD)
        sol_ok = (not self.enable_sol_var.get()) or self.is_sol_connected
        if sol_ok:
            self.btn_start.configure(state="normal")
            self.btn_practice.configure(state="normal")
        else:
            self.btn_start.configure(state="disabled")
            self.btn_practice.configure(state="disabled")

    def _load_sol_2d_profile(self):
        """(profile, path, found) for this subject and condition. found: the summary of the file
        the selection rule picks (ntuh/sol/sol2d_profiles.py), None if none; profile: that file
        loaded, else a calibration from this run that could not be saved (see
        _run_sol_2d_offset_calibration), else None; path: the file, else where it was looked for."""
        username = self.user_var.get().strip() or "anonymous"
        found = sol2d_profiles.find(self.subject_code_var.get(), self._condition_code())
        path = (Path(found["path"]) if found
                else sol2d_profiles.profile_dir() / f"{identity.safe_code(username)}_*.json")
        data = (load_sol_2d_offset(None, None, filepath=path)
                if found and SOL_2D_OFFSET_AVAILABLE else None)
        if calib_gate.profile_usable(data):
            return data, path, found
        kept = getattr(self, '_unsaved_sol_2d', None)
        return (kept if kept and kept['username'] == username else None), path, found

    def _webcam_model_folder(self, where):
        """The webcam model folder to use, or None = do not start. A Calibration Folder without a
        model is never replaced silently: the operator chooses (sol2d_profiles.webcam_choice), the
        choice is logged and kept for the session record, and a new folder becomes the setting."""
        folder = self.calib_dir_var.get().strip()
        default = APP_DIR / "calibration_profiles" / "anonymous_9pt"
        answer = picked = None
        if not sol2d_profiles.has_webcam_model(folder):
            yes = messagebox.askyesnocancel(
                "網路攝影機模型 / Webcam model",
                f"Calibration Folder 裡沒有網路攝影機模型 / No webcam model in the Calibration Folder:\n"
                f"{folder or '(empty)'}\n\n"
                f"是 (Yes)：使用預設模型 / use the default model {default.name}\n"
                f"否 (No)：選擇模型資料夾 / pick a model folder\n"
                f"取消 (Cancel)：不開始，先做網路攝影機校正 / do not start: run the webcam calibration first",
                icon=messagebox.WARNING, parent=self)
            answer = None if yes is None else "default" if yes else "pick"
            if answer == "pick":
                picked = filedialog.askdirectory(parent=self, title="Webcam model folder",
                                                 initialdir=str(self.default_calib_dir))
        choice, use = sol2d_profiles.webcam_choice(folder, default, answer, picked)
        self._webcam_model_choice = choice
        if choice != "calibration_folder":
            session_bundle.app_event("webcam_model_choice", where=where, choice=choice,
                                     calib_dir=folder or None, used=use)
        if choice == "default_model_missing" or (choice == "picked_folder_without_model" and picked):
            messagebox.showerror("網路攝影機模型 / Webcam model",
                                 f"那裡沒有網路攝影機模型 (svr_x.xml) / no webcam model there:\n"
                                 f"{default if answer == 'default' else picked}", parent=self)
        if use and use != folder:
            self.calib_dir_var.set(use)
            self._note_identity_changes(reason=choice)
        return use

    def _ask_accuracy_condition(self, username, profile, profile_name):
        """Start dialog of the accuracy test: the operator must pick the condition (there is no
        default) and sees what it means for our calibration profile. Returns 'C1'..'C5' or None."""
        dlg = tk.Toplevel(self)
        dlg.withdraw()                      # shown once it is placed (see below), so it does not jump
        dlg.title("Accuracy Test - 測試條件 Condition")
        dlg.transient(self)
        dlg.resizable(False, False)
        pad = dict(padx=14, pady=7)
        ttk.Label(dlg, text=f"User Name: {username}", font=self.f_head).grid(
            row=0, column=0, columnspan=2, sticky="w", **pad)
        ttk.Label(dlg, text="測試條件 Condition:", font=self.f_body).grid(row=1, column=0, sticky="w", **pad)
        var = tk.StringVar()
        box = ttk.Combobox(dlg, textvariable=var, state="readonly", width=42, font=self.f_body,
                           values=[f"{c}  {d}" for c, d in calib_gate.CONDITIONS.items()])
        box.grid(row=1, column=1, sticky="w", **pad)
        # wraplength is in pixels: derive it from the font so it follows the Font setting and the DPI.
        status = tk.Label(dlg, text="請先選擇測試條件。\nChoose the condition first.", justify="left",
                          wraplength=self.f_body.measure("0" * 80), font=self.f_body, fg="#555555")
        status.grid(row=2, column=0, columnspan=2, sticky="w", **pad)
        chosen = [None]

        def mismatch():
            # Picked again on purpose: it must be the Condition of the General tab, which names
            # the folder and the profile (a test is never saved under another condition's name).
            return calib_gate.condition_mismatch(var.get().split()[0], self._condition_code())

        def start():
            if mismatch():          # Start is disabled then; this is the safety net
                return
            chosen[0] = var.get().split()[0]
            dlg.destroy()

        btns = ttk.Frame(dlg)
        btns.grid(row=3, column=0, columnspan=2, sticky="e", **pad)
        btn_start = ttk.Button(btns, text="Start", command=start, state="disabled")
        btn_start.pack(side="left", padx=6)
        ttk.Button(btns, text="Cancel", command=dlg.destroy).pack(side="left")

        def on_pick(_event=None):
            wrong = mismatch()
            if wrong:               # said as soon as it is picked, not only when Start is pressed
                status.config(text=wrong, fg="#c00000")
                btn_start.config(state="disabled")
                return
            gate = calib_gate.decide_gate(var.get().split()[0], profile)
            colour = {"green": "#0a7d0a", "grey": "#555555", "red": "#c00000"}[calib_gate.icon_state(gate.status)]
            status.config(text="\n".join(calib_gate.describe(gate, profile, profile_name)), fg=colour)
            btn_start.config(state="normal")

        box.bind("<<ComboboxSelected>>", on_pick)
        # Tk opens a Toplevel at the top-left corner. Centre it on the monitor the settings window
        # is on, which is the operator's screen and not necessarily the primary one.
        dlg.update_idletasks()
        x, y = centered_on_monitor_at(
            getattr(self, 'monitor_info_list', None) or get_monitor_info_windows(),
            self.winfo_rootx() + self.winfo_width() // 2, self.winfo_rooty() + self.winfo_height() // 2,
            dlg.winfo_reqwidth(), dlg.winfo_reqheight())
        dlg.geometry(f"+{x}+{y}")
        dlg.deiconify()
        dlg.wait_visibility()
        dlg.grab_set()
        dlg.lift()
        box.focus_set()
        self.wait_window(dlg)
        return chosen[0]

    def _accuracy_gate(self, username):
        """Ask for the condition and decide whether our calibration profile is applied.
        Returns (gate, profile, profile_path), or None when the test must not start."""
        profile, profile_path, found = self._load_sol_2d_profile()
        condition = self._ask_accuracy_condition(username, profile, profile_path.name)
        if condition is None:
            return None
        gate = calib_gate.decide_gate(condition, profile)
        if gate.apply and found and not offset_choice.made_today(found["calibration_timestamp"]):
            go = messagebox.askyesno(
                f"{condition}: 校正檔不是今天做的 / profile NOT made today",
                f"{profile_path.name}{'  (舊格式 / legacy)' if found['legacy_profile'] else ''}\n"
                f"{found['calibration_timestamp']}\n\n"
                f"仍要套用？按「否」返回，先重做 5 點校正。\n"
                f"Apply it anyway? No = go back and run the 5-point calibration first.",
                icon=messagebox.WARNING, default=messagebox.NO, parent=self)
            session_bundle.app_event("profile_not_today", path=str(profile_path),
                                     calibration_timestamp=found["calibration_timestamp"],
                                     legacy_profile=found["legacy_profile"], confirmed=go)
            if not go:
                return None
        if not gate.may_start:
            print(f"[Accuracy] BLOCKED - {gate.message} (looked for {profile_path})")
            if not messagebox.askyesno(f"{condition}: 找不到校正檔 / calibration profile missing",
                                       calib_gate.blocked_message(gate, username, profile_path),
                                       icon=messagebox.ERROR, default=messagebox.NO, parent=self):
                return None
            code = simpledialog.askstring(
                "不套用校正 / Continue WITHOUT our calibration",
                f"這次 {condition} 測驗將不套用我方校正，並會如實記錄。\n"
                f"請輸入操作者代碼確認（代碼，不是姓名）；按 Cancel 返回。\n\n"
                f"This {condition} test will run WITHOUT our calibration and be recorded as such.\n"
                f"Enter your operator code to confirm (a code, not a name).",
                initialvalue=getattr(self, '_operator_code', ''), parent=self)
            if not (code or "").strip():
                return None
            self._operator_code = code.strip()
            gate = calib_gate.continue_without_calibration(gate, code)
        print(f"[Accuracy] our calibration gate: {gate.status} - {gate.message}")
        return gate, profile, profile_path

    def run_sol_accuracy_test(self):
        """Interactive Sol gaze ACCURACY + PRECISION test. Shows concentric-ring + corner targets on
        the subject's screen; the subject fixates each target and the operator presses SPACE. When a
        separate tester monitor is configured, an operator-only monitoring window (a schematic of the
        subject's screen with the target and the live gaze dot + offset) is shown there, so the
        operator can confirm the subject is fixating BEFORE recording; it is kept off the subject's
        screen so the dot cannot be chased (which would bias the measurement). Measures error BEFORE
        and AFTER the loaded 2D offset, plus gaze precision (sample stability). Saves CSV/JSON +
        heatmap & by-angle PNGs under accuracy_test/. Uses the isolated (crash-safe) scene worker."""
        if not self.is_sol_connected:
            messagebox.showerror("Error", "Sol glasses not connected.")
            return
        if self.sol_cam_params is None:
            messagebox.showerror("Error", "Sol camera parameters not available.")
            return
        if not self._identity_ready(need_condition=True):
            return

        from datetime import datetime
        from ntuh.sol.preview_client import SolPreviewClient
        from ntuh.sol import accuracy_test as acc
        from ntuh.recording import replay_streams

        # ArUco assets (markers must be on screen for the homography)
        aruco_dict_map = {
            "DICT_4X4_50": cv2.aruco.DICT_4X4_50, "DICT_4X4_100": cv2.aruco.DICT_4X4_100,
            "DICT_4X4_250": cv2.aruco.DICT_4X4_250, "DICT_5X5_250": cv2.aruco.DICT_5X5_250,
            "DICT_6X6_250": cv2.aruco.DICT_6X6_250,
        }
        selected_dict_id = aruco_dict_map.get(self.sol_aruco_dict_var.get(), cv2.aruco.DICT_4X4_250)
        adict = cv2.aruco.getPredefinedDictionary(selected_dict_id)

        screen = self.test_screen_monitor()
        screen_w, screen_h = screen['width'], screen['height']
        screen_x, screen_y = screen.get('x', 0), screen.get('y', 0)

        # Examiner (operator) monitor: a monitoring window that mirrors the subject screen with
        # the live gaze dot, so the operator can tell whether the subject is fixating the target
        # BEFORE recording. Deliberately kept OFF the subject's screen so they cannot chase the
        # dot (which would bias the accuracy measurement) - hence no fallback to monitor 0.
        monitors = getattr(self, 'monitor_info_list', None) or get_monitor_info_windows()
        try:
            tester_idx = int(self.sol_offset_tester_screen_var.get().split(':')[0].strip())
        except Exception:
            tester_idx = 1
        dual_screen = (len(monitors) > 1 and 0 <= tester_idx < len(monitors)
                       and tester_idx != screen.get('index', 0))
        tester_mon = monitors[tester_idx] if dual_screen else None
        if not dual_screen:
            print("[Accuracy Test] No separate Examiner Screen - examiner view suppressed.")

        sol_cfg_for_assets = {
            'marker_k': self.safe_get_int(self.sol_marker_k_var, 6),
            'marker_n': self.safe_get_int(self.sol_marker_n_var, 4),
            'marker_pattern_size': self.safe_get_int(self.sol_marker_size_var, 80),
        }
        aruco_markers_px, aruco_imgs = create_calibration_assets(screen_w, screen_h, adict, sol_cfg_for_assets)
        marker_container_size = sol_cfg_for_assets['marker_pattern_size'] + 30
        screen_width_cm = self.safe_get_float(self.scr_width_cm_var, 53.0)
        screen_width_m = screen_width_cm / 100.0
        view_dist_cm = self.safe_get_float(self.view_dist_cm_var, 60.0)

        # Targets: center + rings(10,20 deg, 8 pts each) + 4 corners; off-screen ring pts skipped.
        targets = acc.compute_accuracy_targets(screen_w, screen_h, view_dist_cm, screen_width_cm,
                                               ring_eccentricities_deg=(10.0, 20.0), points_per_ring=8,
                                               include_corners=True)
        if not targets:
            messagebox.showerror("Error", "No on-screen accuracy targets could be computed.")
            return

        # Which condition is this, and does it run with our 2D offset profile? C3/C5 must, C1/C2/C4
        # must not (a profile found for the User Name is ignored); a missing profile blocks C3/C5
        # unless the operator explicitly continues without it. Nothing is started before this.
        username = self.user_var.get().strip() or 'anonymous'
        started = self._accuracy_gate(username)
        if started is None:
            return
        gate, profile, profile_path = started
        offset_model = profile['model'] if gate.apply else None
        calib_banner = calib_gate.describe(gate, profile, profile_path.name)[1]

        cam_matrix = self.sol_cam_params.get('cam_matrix')
        dist_coeffs = self.sol_cam_params.get('dist_coeffs')
        if cam_matrix is None:
            cam_matrix = np.array([[screen_w, 0, screen_w / 2], [0, screen_w, screen_h / 2], [0, 0, 1]], dtype=float)
            dist_coeffs = np.zeros(5)
        pose_smooth = self.safe_get_float(self.sol_pose_smooth_var, 0.1)
        sol_params = {
            'ip': self.sol_ip_var.get(), 'port': self.safe_get_int(self.sol_port_var, 8080),
            'aruco_dict_id': int(selected_dict_id),
            'screen_w': screen_w, 'screen_h': screen_h, 'screen_x': screen_x, 'screen_y': screen_y,
            'marker_k': sol_cfg_for_assets['marker_k'], 'marker_n': sol_cfg_for_assets['marker_n'],
            'marker_pattern_size': sol_cfg_for_assets['marker_pattern_size'],
            'marker_container_size': marker_container_size,
            'screen_width_m': screen_width_m, 'pose_smooth': pose_smooth,
            'seed_homography': (self.sol_cached_homography.tolist()
                                if self.sol_cached_homography is not None else None),
            # Live scene camera for the operator view - only worth the child's CPU when there is a
            # separate tester monitor to show it on.
            'stream_frames': bool(dual_screen),
        }

        # The session folder and its bundle exist from the START of the test (the folder used to
        # appear only with the report), so an aborted or crashed test leaves its evidence too.
        self._note_identity_changes()
        out_dir = str(identity.output_root("accuracy_test") / identity.session_folder_name(
            "accuracy_test", username, None, f"{datetime.now():%Y%m%d_%H%M%S}"))
        bundle = session_bundle.start(
            out_dir, "accuracy_test", user_name=username, operator_code=self.operator_code_var.get(),
            condition_code=gate.condition, identity=self._identity_fields("accuracy_test"),
            display={"screen_w_px": screen_w, "screen_h_px": screen_h, "screen_width_cm": screen_width_cm,
                     "view_dist_cm": view_dist_cm, "dpi_scale": monitor_dpi_scale(screen_x + 1, screen_y + 1),
                     "subject_monitor_index": screen.get('index'),
                     "tester_monitor_index": tester_idx if dual_screen else None,
                     "dual_screen": bool(dual_screen)},
            mapping={"gaze_method": "2D", "gaze_smooth": None, "pose_smooth": pose_smooth,
                     "eval_source": "Sol"},
            protocol_params={"n_targets_planned": len(targets), "ring_eccentricities_deg": [10.0, 20.0],
                             "points_per_ring": 8, "include_corners": True},
            config=self._collect_gui_values())
        if SOL_2D_OFFSET_AVAILABLE:      # the profile this test looked for, and whether it is applied
            bundle.profile("sol2d_offset", profile_path, offset_model is not None, applied=True)
        bundle.event("gate_check", **gate.to_dict(),
                     sol_builtin_calibration=bundle.meta.get("sol_builtin_calibration"))
        # Bundle v2: every SDK sample and homography, the targets and per-point results, so the
        # test can be mapped again from its folder (doc/session_bundle.md).
        streams = replay_streams.SolStreams(bundle.folder, offset_model)
        point_rows, trial_rows = [], []
        if bundle.folder:
            try:
                acc.write_csv(bundle.folder / "targets.csv", acc.TARGET_COLUMNS, acc.target_rows(targets))
            except Exception as e:
                bundle.event("exception", where="targets_csv", error=f"{type(e).__name__}: {e}")
        abort_reason = [None]

        def note_abort(key, reason):
            if abort_reason[0] is None:      # Q is seen by pygame and by the async poll: log it once
                abort_reason[0] = reason
                bundle.event("abort", key=key, target_idx=idx)

        # Hand the device session to the isolated worker (crash-safe), like the preview.
        self._stop_inprocess_sol()
        sol_client = SolPreviewClient(sol_params)
        sol_client.start()

        sol_projector = ScreenProjector3D(cam_matrix, dist_coeffs, adict, smoothing_factor=pose_smooth)
        sol_projector.screen_width_px = screen_w
        sol_projector.screen_height_px = screen_h
        if offset_model is not None:
            sol_projector.set_gaze_2d_offset_model(offset_model)
        if self.sol_cached_homography is not None:
            sol_projector.set_homography(self.sol_cached_homography, valid=False)
            streams.homography(sol_projector.get_homography(), False, source="cached_seed")

        self.in_sol_offset_calibration = True
        self.withdraw()

        import os as _os
        _os.environ['SDL_VIDEO_WINDOW_POS'] = f"{screen_x},{screen_y}"
        pygame.init()
        win = pygame.display.set_mode((screen_w, screen_h), pygame.NOFRAME)
        pygame.display.set_caption("Sol Accuracy Test")
        # Bring the window to the foreground so SPACE / Q / ESC register immediately.
        try:
            _u32 = ctypes.windll.user32
            _hwnd = pygame.display.get_wm_info()['window']
            _fg = _u32.GetWindowThreadProcessId(_u32.GetForegroundWindow(), None)
            _ours = _u32.GetCurrentThreadId()
            if _fg != _ours:
                _u32.AttachThreadInput(_fg, _ours, True)
            _u32.SetForegroundWindow(_hwnd)
            _u32.BringWindowToTop(_hwnd)
            if _fg != _ours:
                _u32.AttachThreadInput(_fg, _ours, False)
        except Exception as _e:
            print(f"[Accuracy] could not bring window to front: {_e}")

        # Operator monitoring window on the tester screen (OpenCV, like the 2D calib tester view).
        tester_win_name = "Examiner View - Sol Accuracy Test"
        latest_scene = [None]   # (frame, step) from the worker; held so the view never blinks
        # Freshness of the worker's scene camera, as (age_reported_by_child, when_we_heard_it).
        # The child republishes the last homography at 15 Hz even when the scene stream is dead,
        # so 'valid' alone cannot distinguish a live head pose from one frozen minutes ago; and if
        # the child dies outright no message arrives at all, hence the local ageing term.
        scene_age = [None]
        SCENE_STALE_S = 1.0     # older than this -> the homography is frozen, refuse to record
        if dual_screen:
            try:
                # KEEPRATIO: the canvas is now the scene camera (1328x1200), so plain WINDOW_NORMAL
                # would stretch it and skew where the operator sees the gaze sitting.
                cv2.namedWindow(tester_win_name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
                cv2.resizeWindow(tester_win_name, 900, 813)   # 1328:1200
                cv2.moveWindow(tester_win_name, int(tester_mon.get('x', 0)) + 50, int(tester_mon.get('y', 0)) + 50)
            except Exception as _e:
                print(f"[Accuracy] could not create tester window: {_e}")
                dual_screen = False

        clock = pygame.time.Clock()
        font = pygame.font.SysFont(None, 40)
        small = pygame.font.SysFont(None, 28)

        static_bg = pygame.Surface((screen_w, screen_h))
        static_bg.fill((60, 60, 60))
        for _mid, _pos in aruco_markers_px.items():
            if _mid in aruco_imgs:
                _cv = aruco_imgs[_mid]
                if len(_cv.shape) == 2:
                    _cv = cv2.cvtColor(_cv, cv2.COLOR_GRAY2RGB)
                elif _cv.shape[2] == 4:
                    _cv = cv2.cvtColor(_cv, cv2.COLOR_BGRA2RGB)
                else:
                    _cv = cv2.cvtColor(_cv, cv2.COLOR_BGR2RGB)
                static_bg.blit(pygame.image.frombuffer(_cv.tobytes(), _cv.shape[1::-1], "RGB"), (_pos[0], _pos[1]))

        records = []
        idx = 0
        collecting = False
        raw_samples, corr_samples = [], []
        SAMPLES = 30
        # Auto-advance (default): each point ends by stability.Dwell; "space": the operator, as before.
        auto = self.acc_point_advance_var.get() != "space"
        # Auto-advance: the previous point's stable gaze and its target (stability.moved_from).
        prev_point_gaze, prev_point_target = None, None
        dwell_cfg = {"threshold_deg": self.safe_get_float(self.point_threshold_deg_var, stability.THRESHOLD_DEG),
                     "stable_s": self.safe_get_float(self.point_stable_s_var, stability.STABLE_S),
                     "max_dwell_s": self.safe_get_float(self.point_max_dwell_s_var, stability.MAX_DWELL_S)}
        bundle.update(protocol_params={"samples_per_point_render_frames": SAMPLES,
                                       "point_advance": "auto" if auto else "space", **dwell_cfg})
        # The target: the ring by default, or a picture / GIF decoded now (target_sprite.py)
        target_deg = self.safe_get_float(self.sol_offset_target_deg_var, 2.5)
        target = target_sprite.load(self.acc_target_img_var.get(),
                                    target_sprite.size_px(target_deg, view_dist_cm, screen_w, screen_width_cm),
                                    self.target_center_dot_var.get())
        target.note(bundle, target_deg)
        dwell = None
        # Auto-advance collects only through a LIVE homography: a CACHED one is the last head pose
        # (markers out of view, camera covered) or the previous session's seed before the first
        # detection, and a point decided through it lands in the wrong place (1.19.2).
        USABLE = ("LIVE",) if auto else ("LIVE", "CACHED")
        detected_marker_ids = []
        latest_gaze = None
        # For the replay files: the collect window, its SDK samples, which sample and homography
        # each render-frame sample used (sample_idx, h_id), and the last h_state / target shown.
        collect_t0, window, picks, latest_pick, last_hom, shown_idx = None, [], [], None, None, None
        running = True
        aborted = False

        # Focus-independent SPACE/Q detection so the controls still work when the operator has
        # clicked the tester window (which then holds the OS keyboard focus, not the pygame window).
        _prev_space_async = _prev_q_async = _prev_r_async = _prev_s_async = False
        try:
            _u32_keys = ctypes.windll.user32
        except Exception:
            _u32_keys = None

        def build_tester_canvas(tgt, corr_pt, raw_pt, hom, collecting_now, n_collected, scene_age_s):
            """Operator monitoring view: the subject's LIVE scene camera with the measurement drawn
            on top in camera space - target (red), offset-corrected gaze (green), raw gaze (gray),
            and the live accuracy/precision readouts. Mirrors the 2D-calib tester view; the frames
            come from the isolated worker (see sol_child.scene_publish for the cost budget).

            corr_pt/raw_pt are SCREEN-space points, so they are back-projected through the inverse
            homography; the raw gaze is already camera-space and is used directly. Falls back to a
            status-only card until the first frame arrives.
            """
            got = latest_scene[0]
            if got is None:
                canvas = np.full((640, 900, 3), 30, dtype=np.uint8)
                cv2.putText(canvas, "waiting for scene frames from the Sol worker...",
                            (24, 320), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (150, 150, 150), 1, cv2.LINE_AA)
            else:
                frame, step = got
                canvas = frame.copy()          # overlays must not scribble on the shared buffer
                inv = 1.0 / float(step or 1)   # camera px -> this image's px, if the child downscaled

                def cam(pt):
                    """Screen-space point -> pixel in this image, or None."""
                    if pt is None or not (np.isfinite(pt[0]) and np.isfinite(pt[1])):
                        return None
                    q = sol_projector.project_screen_to_image((float(pt[0]), float(pt[1])))
                    if q is None or not (np.isfinite(q[0]) and np.isfinite(q[1])):
                        return None
                    return int(q[0] * inv), int(q[1] * inv)

                tgt_c = cam((tgt['x'], tgt['y']))
                corr_c = cam(corr_pt)
                raw_c = None                   # raw gaze is native camera space - no homography needed
                try:
                    g2d = latest_gaze.combined.gaze_2d
                    if np.isfinite(g2d.x) and np.isfinite(g2d.y):
                        raw_c = int(g2d.x * inv), int(g2d.y * inv)
                except Exception:
                    raw_c = None

                if raw_c is not None:
                    cv2.circle(canvas, raw_c, 9, (150, 150, 150), 2)
                    cv2.putText(canvas, "raw", (raw_c[0] + 12, raw_c[1] - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1, cv2.LINE_AA)
                # No target marker: the real target is already in the video, on the subject's
                # screen. tgt_c is still computed - it anchors the offset line below.
                if corr_c is not None:
                    cv2.circle(canvas, corr_c, 13, (0, 220, 0), 2)
                    cv2.circle(canvas, corr_c, 4, (0, 220, 0), -1)
                    cv2.putText(canvas, "gaze", (corr_c[0] + 16, corr_c[1] - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 0), 2, cv2.LINE_AA)
                if tgt_c is not None and corr_c is not None:
                    cv2.line(canvas, tgt_c, corr_c, (0, 220, 220), 2)
                elif tgt_c is None:
                    cv2.putText(canvas, "no homography yet - corrected gaze not placed",
                                (12, canvas.shape[0] - 16), cv2.FONT_HERSHEY_SIMPLEX,
                                0.55, (120, 120, 220), 1, cv2.LINE_AA)

            H_img, W_img = canvas.shape[:2]
            # ---- status bar (accuracy + precision, px and deg) ----
            cv2.rectangle(canvas, (0, 0), (W_img, 92), (40, 40, 40), -1)
            cv2.putText(canvas, f"Accuracy Test - point {idx + 1}/{len(targets)}  "
                                f"({tgt['name']}, {tgt['ecc_deg']:.0f}deg)",
                        (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.64, (255, 255, 255), 2, cv2.LINE_AA)
            hom_col = {"LIVE": (100, 255, 100), "CACHED": (100, 255, 255),
                       "STALE": (60, 60, 255)}.get(hom, (100, 100, 255))
            cv2.putText(canvas, f"Homography: {hom}", (12, 56),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.56, hom_col, 1, cv2.LINE_AA)
            if hom == "STALE":
                # "not started yet" and "was live, then froze" both block recording, but only the
                # second one is alarming - don't cry wolf during the worker's normal startup.
                s2 = ("SCENE VIDEO STALLED - recording blocked until it recovers" if got is not None
                      else "waiting for scene video - recording blocked")
                s2col = (60, 60, 255)
            elif collecting_now and auto:
                # Point progress: usable time of max, and the spread of the latest second vs the threshold
                _sp = "--" if dwell.spread_deg is None else f"{dwell.spread_deg:.2f}"
                s2 = (f"AUTO {dwell.dwell_ms / 1000.0:.1f}/{dwell_cfg['max_dwell_s']:.1f}s  spread {_sp}/"
                      f"{dwell_cfg['threshold_deg']:.2f}deg" + ("" if hom in USABLE else "  (paused)"))
                s2col = (0, 255, 255)
                _f = min(1.0, dwell.dwell_ms / (1000.0 * dwell_cfg['max_dwell_s'] or 1.0))
                _ok = dwell.spread_deg is not None and dwell.spread_deg <= dwell_cfg['threshold_deg']
                cv2.rectangle(canvas, (0, 86), (int(W_img * _f), 92), (0, 220, 0) if _ok else (0, 200, 255), -1)
            elif collecting_now:
                s2, s2col = f"COLLECTING {n_collected}/{SAMPLES} - subject must hold fixation", (0, 255, 255)
            elif hom in ("LIVE", "CACHED"):
                s2, s2col = "READY - when the subject fixates the target, press SPACE", (200, 255, 200)
            else:
                s2, s2col = "waiting for ArUco markers (LIVE/CACHED)...", (150, 150, 255)
            cv2.putText(canvas, s2, (210, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.54, s2col, 1, cv2.LINE_AA)

            # Stale-video banner. A held frame with live overlays painted on top looks completely
            # normal - the gaze dot still moves, the readouts still tick - which is exactly how a
            # 24 s freeze went unnoticed for a whole 21-point run. Say it, and say how old.
            if hom == "STALE" and got is not None:
                age_txt = f" {scene_age_s:.1f}s" if scene_age_s is not None else ""
                cv2.rectangle(canvas, (0, 92), (W_img, 128), (0, 0, 150), -1)
                cv2.putText(canvas, f"SCENE VIDEO STALLED{age_txt} - image, ArUco and head pose are frozen",
                            (12, 118), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.rectangle(canvas, (1, 1), (W_img - 2, H_img - 2), (0, 0, 220), 3)

            # accuracy = |gaze - target| now; precision = spread of what we have collected so far
            read = []
            if corr_pt is not None and np.isfinite(corr_pt[0]) and np.isfinite(corr_pt[1]):
                e_px = float(np.hypot(corr_pt[0] - tgt['x'], corr_pt[1] - tgt['y']))
                read.append(f"accuracy {e_px:.0f}px / "
                            f"{acc.px_to_deg(e_px, view_dist_cm, screen_w, screen_width_cm):.2f}deg")
            else:
                read.append("accuracy --  (no gaze on screen)")
            if len(corr_samples) > 1:
                # same definition as compute_point_record: RMS distance from the sample centroid
                a = np.asarray(corr_samples, dtype=float)
                p_px = float(np.sqrt(np.mean(np.sum((a - a.mean(axis=0)) ** 2, axis=1))))
                read.append(f"precision {p_px:.0f}px / "
                            f"{acc.px_to_deg(p_px, view_dist_cm, screen_w, screen_width_cm):.2f}deg "
                            f"(n={len(corr_samples)})")
            cv2.putText(canvas, "   ".join(read), (12, 82),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.54, (0, 220, 220), 1, cv2.LINE_AA)
            cv2.putText(canvas, "green = subject gaze   gray = raw   (target is visible in the video)",
                        (12, H_img - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
            cv2.putText(canvas, "R = redo  S = skip  Q/ESC = abort" if auto else "SPACE = record    Q/ESC = abort",
                        (W_img - 340, H_img - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
            # Always on screen: is our calibration applied to what is being measured right now?
            draw_calib_status(canvas, gate.status, calib_banner)
            return canvas

        print(f"[Accuracy] {len(targets)} targets. Subject fixates each target; operator presses "
              f"SPACE (watch the tester view). ESC/Q aborts.")
        try:
            while running and idx < len(targets):
                try:
                    if not pygame.display.get_init():
                        break
                except Exception:
                    break

                space_pressed = retry_pressed = skip_pressed = False
                for ev in pygame.event.get():
                    if ev.type == pygame.QUIT:
                        running = False; aborted = True
                        note_abort("window_close", "window_close")
                    elif ev.type == pygame.KEYDOWN:
                        if ev.key in (pygame.K_q, pygame.K_ESCAPE):
                            running = False; aborted = True
                            note_abort(*(("q", "operator_q") if ev.key == pygame.K_q
                                         else ("esc", "operator_esc")))
                        elif ev.key == pygame.K_SPACE:
                            space_pressed = True
                        elif _u32_keys is None:     # R / S once only: the async poll below has them
                            retry_pressed = retry_pressed or ev.key == pygame.K_r
                            skip_pressed = skip_pressed or ev.key == pygame.K_s

                # Focus-independent SPACE/Q (works even when the tester window has focus).
                if _u32_keys is not None:
                    _sd = bool(_u32_keys.GetAsyncKeyState(0x20) & 0x8000)
                    _qd = bool(_u32_keys.GetAsyncKeyState(0x51) & 0x8000)
                    if _sd and not _prev_space_async:
                        space_pressed = True
                    if _qd and not _prev_q_async:
                        running = False; aborted = True
                        note_abort("q", "operator_q")
                    _prev_space_async, _prev_q_async = _sd, _qd
                    _rd = bool(_u32_keys.GetAsyncKeyState(0x52) & 0x8000)
                    _kd = bool(_u32_keys.GetAsyncKeyState(0x53) & 0x8000)
                    retry_pressed, skip_pressed = _rd and not _prev_r_async, _kd and not _prev_s_async
                    _prev_r_async, _prev_s_async = _rd, _kd

                _gl = sol_client.drain_gaze()
                if _gl:
                    latest_gaze = _gl[-1]
                if dual_screen:
                    _sf = sol_client.drain_frames()
                    if _sf is not None:      # hold the last frame when none arrived, so it doesn't blink
                        latest_scene[0] = _sf
                for m in sol_client.drain_msgs():
                    t = m.get('type')
                    if t == 'homography':
                        _H = m.get('H')
                        if _H is not None:
                            sol_projector.set_homography(np.array(_H, dtype=float), valid=m.get('valid', False))
                        else:
                            sol_projector.homography_valid = bool(m.get('valid', False))
                        detected_marker_ids = m.get('ids', [])
                        _fa = m.get('frame_age')
                        scene_age[0] = (float(_fa), time.time()) if _fa is not None else None
                        streams.homography(sol_projector.get_homography(),
                                           sol_projector.is_homography_valid(strict=True),
                                           _fa, detected_marker_ids)
                    elif t == 'pose':
                        _rv, _tv = m.get('rvec'), m.get('tvec')
                        sol_projector.set_pose(np.array(_rv, dtype=float) if _rv is not None else None,
                                               np.array(_tv, dtype=float) if _tv is not None else None,
                                               bool(m.get('valid', False)))
                    elif t == 'connected':
                        sol_client.note_connected()   # recovered - don't count this crash forever
                        sol_client.resume()
                        bundle.event("worker_connected")
                    elif t in ('error', 'connect_failed'):
                        # The worker has no console of its own; without this its startup diagnostic
                        # and any streaming failure are dropped on the floor.
                        print(f"[Accuracy] worker {m.get('where', t)}: {m.get('error')}")
                        bundle.event("worker_message", type=t, where=m.get('where'), message=str(m.get('error')))
                _ev = sol_client.poll_supervisor(time.time(), sol_projector.get_homography())
                if _ev == 'crashed':
                    print(f"[Accuracy] scene worker crashed (exit {sol_client.last_exitcode}); "
                          f"respawning - expect several seconds with no scene video")
                    bundle.event("worker_crash", exit_code=sol_client.last_exitcode, target_idx=idx)
                    sol_projector.homography_valid = False; detected_marker_ids = []
                    scene_age[0] = None
                    streams.homography(sol_projector.get_homography(), False, source="crash")
                elif _ev == 'respawned':
                    print("[Accuracy] scene worker respawned; waiting for it to reconnect")
                    bundle.event("worker_respawn", target_idx=idx)
                elif _ev == 'failed':
                    print("[Accuracy] scene worker could not recover; aborting")
                    bundle.event("worker_failed", target_idx=idx)
                    running = False; aborted = True
                    note_abort(None, "worker_failed")

                # How old is the newest scene frame? The child reports its own age; add the time
                # since we heard from it so a dead child (no messages at all) also ages out.
                _sa = scene_age[0]
                scene_age_s = None if _sa is None else _sa[0] + (time.time() - _sa[1])
                scene_stale = (scene_age_s is None) or (scene_age_s > SCENE_STALE_S)

                tgt = targets[idx]
                if shown_idx != idx:
                    shown_idx = idx
                    bundle.event("target_show", target_idx=idx, target_name=tgt['name'], x=tgt['x'], y=tgt['y'])

                if space_pressed and running:
                    _rej = ("already_collecting" if collecting else "stale" if scene_stale
                            else None if sol_projector.is_homography_valid() else "no_homography")
                    bundle.event("space_pressed", target_idx=idx, target_name=tgt['name'],
                                 accepted=_rej is None, reject_reason=_rej)
                if space_pressed and not collecting and running and not auto:
                    if scene_stale:
                        _age_txt = "no data" if scene_age_s is None else f"{scene_age_s:.1f}s old"
                        print(f"[Accuracy] scene video stalled ({_age_txt}) - the homography is "
                              f"frozen, not recording; wait for it to recover")
                        bundle.event("scene_stall", target_idx=idx, target_name=tgt['name'],
                                     scene_age_s=None if scene_age_s is None else round(scene_age_s, 2))
                    elif sol_projector.is_homography_valid():
                        collecting = True; raw_samples, corr_samples = [], []
                        collect_t0, window, picks = int(time.time() * 1000), [], []
                        bundle.event("collect_start", target_idx=idx, target_name=tgt['name'],
                                     sdk_ts=streams.last_sdk_ts)
                    else:
                        print("[Accuracy] homography not ready; wait for LIVE/CACHED")

                # Samples are gaze mapped THROUGH the homography, so a frozen head pose silently
                # biases them while gaze keeps streaming and precision still looks healthy. Drop
                # the partial point rather than bank it.
                # (Auto-advance does not drop it: stale samples add no time and break the stable run.)
                if collecting and scene_stale and not auto:
                    print(f"[Accuracy] scene stalled mid-point ({tgt['name']}); discarding "
                          f"{len(corr_samples)} sample(s) - repeat this point")
                    bundle.event("collect_discard", target_idx=idx, target_name=tgt['name'],
                                 n_discarded=len(corr_samples))
                    trial_rows.append(acc.trial_event_row(idx, tgt, collect_t0, int(time.time() * 1000),
                                                          "DISCARDED"))
                    collecting = False; raw_samples, corr_samples = [], []
                # Auto-advance: a point collects from the moment its target shows (again after R).
                if auto and not collecting and running:
                    collecting = True; raw_samples, corr_samples = [], []
                    collect_t0, window, picks = int(time.time() * 1000), [], []
                    dwell = stability.Dwell(to_deg=lambda px: acc.px_to_deg(px, view_dist_cm, screen_w, screen_width_cm),
                                            accept=stability.moved_from(prev_point_gaze, prev_point_target,
                                                                        (tgt['x'], tgt['y'])),
                                            **dwell_cfg)
                    bundle.event("collect_start", target_idx=idx, target_name=tgt['name'],
                                 sdk_ts=streams.last_sdk_ts, mode="auto")

                # Every SDK sample drained this frame -> sol_gaze_data.csv, mapped through the
                # homography the test holds now (the same one live_raw below uses).
                hom = replay_streams.h_state(scene_stale, sol_projector.is_homography_valid(strict=True),
                                             sol_projector.is_homography_valid())
                if hom != last_hom:
                    bundle.event("h_state_change", target_idx=idx, **{"from": last_hom, "to": hom})
                    last_hom = hom
                _n0 = streams.n_samples                      # sample_idx of _gl[0]
                _logged = streams.samples(_gl, hom, scene_age_s, "collecting" if collecting else "idle", idx)
                if _gl:
                    latest_pick = streams.n_samples - 1      # the sample_idx of latest_gaze
                if collecting:
                    window += _logged
                if auto and collecting:     # every SDK sample once, by its device time, in raw_screen
                    for _s in _logged:
                        dwell.feed(_gl[_s[0] - _n0].timestamp, _s[1], _s[3], _s[4] in USABLE, _s)

                # Live gaze -> screen (raw + offset-corrected), computed every frame so the tester
                # view can show where the subject is looking right now (not only while recording).
                live_raw = live_corr = None
                if latest_gaze is not None:
                    try:
                        if hasattr(latest_gaze.combined, 'gaze_2d'):
                            g2d = latest_gaze.combined.gaze_2d
                            live_raw, live_corr = acc.map_raw_and_corrected(
                                sol_projector.get_homography(), (g2d.x, g2d.y), offset_model)
                    except Exception:
                        live_raw = live_corr = None

                if collecting:
                    if live_raw is not None and live_corr is not None and (not auto or hom in USABLE):
                        raw_samples.append(live_raw); corr_samples.append(live_corr)
                        picks.append([latest_pick, streams.h_id])
                    if auto and (retry_pressed or skip_pressed):
                        bundle.event("point_retry" if retry_pressed else "point_skip", target_idx=idx,
                                     target_name=tgt['name'], **dwell.columns())
                        trial_rows.append(acc.trial_event_row(idx, tgt, collect_t0, int(time.time() * 1000),
                                                              "DISCARDED"))
                        collecting = False                  # R: the point starts again next frame
                        if not retry_pressed:
                            idx += 1; latest_gaze = None
                            continue
                    elif auto and dwell.state:
                        # Headline = the legacy mean of the last 30 render frames; the result of the
                        # stable data = the medians over the Dwell window (acc.auto_point).
                        _t1 = int(time.time() * 1000)
                        rec, _row = acc.auto_point(idx, tgt, dwell, raw_samples, corr_samples, collect_t0, _t1,
                                                   view_dist_cm, screen_w, screen_width_cm, SAMPLES)
                        records.append(rec); point_rows.append(_row)
                        trial_rows.append(acc.trial_event_row(idx, tgt, collect_t0, _t1, "REC"))
                        bundle.event("point_auto_advance" if dwell.state == stability.ADVANCE
                                     else "point_insufficient", target_idx=idx, target_name=tgt['name'],
                                     spread_deg=dwell.spread_deg, not_moved=dwell.n_not_moved, **dwell.columns())
                        if dwell.window is not None:
                            prev_point_gaze, prev_point_target = (dwell.window["x"], dwell.window["y"]), (tgt['x'], tgt['y'])
                        bundle.event("collect_end", target_idx=idx, target_name=tgt['name'],
                                     sdk_ts=streams.last_sdk_ts, n_render_samples=rec["n_samples"],
                                     n_sdk_samples=_row["n_sdk_samples"], n_sdk_valid=_row["n_sdk_valid"],
                                     render_samples=picks[-SAMPLES:])
                        print(f"[Accuracy] {idx + 1}/{len(targets)} {tgt['name']}: {dwell.state} after "
                              f"{_row['dwell_s']:.1f} s, stable median err corr="
                              f"{_row['err_corr_valid_median_deg'] or float('nan'):.2f} deg")
                        collecting = False; idx += 1; latest_gaze = None
                        continue
                    elif not auto and len(corr_samples) >= SAMPLES:
                        rec = acc.compute_point_record(tgt, raw_samples, corr_samples,
                                                       view_dist_cm, screen_w, screen_width_cm)
                        records.append(rec)
                        _t1 = int(time.time() * 1000)
                        _ex = acc.point_extras(idx, tgt, window, len(corr_samples), collect_t0, _t1,
                                               view_dist_cm, screen_w, screen_width_cm)
                        point_rows.append({**rec, **_ex})
                        trial_rows.append(acc.trial_event_row(idx, tgt, collect_t0, _t1, "REC"))
                        bundle.event("collect_end", target_idx=idx, target_name=tgt['name'],
                                     sdk_ts=streams.last_sdk_ts, n_render_samples=len(corr_samples),
                                     n_sdk_samples=_ex["n_sdk_samples"], n_sdk_valid=_ex["n_sdk_valid"],
                                     render_samples=picks)
                        print(f"[Accuracy] {idx + 1}/{len(targets)} {tgt['name']}: "
                              f"acc raw={rec['err_raw_deg']:.2f} -> corr={rec['err_corr_deg']:.2f} deg, "
                              f"precision={rec['prec_corr_deg']:.3f} deg")
                        collecting = False; idx += 1; latest_gaze = None
                        continue

                # ---- render (user screen) ----
                win.blit(static_bg, (0, 0))
                for mid in detected_marker_ids:
                    if mid in aruco_markers_px:
                        pos = aruco_markers_px[mid]
                        pygame.draw.circle(win, (0, 180, 0),
                                           (pos[0] + marker_container_size // 2, pos[1] + marker_container_size // 2), 8)
                tx, ty = int(tgt['x']), int(tgt['y'])
                col = (255, 80, 80) if collecting and not auto else (255, 255, 0)   # auto: subject sees no change
                target.draw(win, (tx, ty), col)

                if collecting and not auto:
                    msg = f"Collecting {len(corr_samples)}/{SAMPLES} - hold still"
                elif dual_screen or auto:
                    # Subject screen: the operator presses SPACE from the tester monitor.
                    msg = f"Look at the target and hold still ({idx + 1}/{len(targets)})"
                else:
                    msg = (f"Point {idx + 1}/{len(targets)} ({tgt['name']}, {tgt['ecc_deg']:.0f} deg) "
                           f"- look at the target, press SPACE")
                pygame.draw.rect(win, (0, 0, 0), (0, screen_h - 50, screen_w, 50))
                win.blit(font.render(msg, True, (255, 255, 255)), (10, screen_h - 44))
                # "Our calib" is here too because a single-monitor setup has no examiner view.
                win.blit(small.render(f"Our calib: {'ON' if gate.apply else 'OFF'}   |   "
                                      f"Homography: {hom}   |   ESC/Q to abort", True, (200, 200, 200)),
                         (screen_w - 650, screen_h - 40))

                # ---- render (tester monitor) ----
                if dual_screen:
                    try:
                        cv2.imshow(tester_win_name,
                                   build_tester_canvas(tgt, live_corr, live_raw, hom, collecting,
                                                       len(corr_samples), scene_age_s))
                        cv2.waitKey(1)
                    except Exception as _e:
                        print(f"[Accuracy] tester view error: {_e}")

                pygame.display.flip()
                clock.tick(30)
        except Exception as e:
            print(f"[Accuracy] error: {e}")
            traceback.print_exc()
            bundle.crash(type(e), e, e.__traceback__, where="accuracy_test")
        finally:
            try:
                self.sol_cached_homography = sol_projector.get_homography()
            except Exception:
                pass
            try:
                sol_client.stop()
            except Exception:
                pass
            try:
                if dual_screen:
                    cv2.destroyWindow(tester_win_name)
                    cv2.waitKey(1)
            except Exception:
                pass
            try:
                pygame.quit()
            except Exception:
                pass
            self.in_sol_offset_calibration = False
            time.sleep(0.5)
            self._connect_inprocess_sol()
            time.sleep(0.1)
            self.deiconify()

        bundle.update(streams=streams.close())
        if bundle.folder:
            try:
                acc.write_csv(bundle.folder / "points.csv", acc.POINT_COLUMNS, point_rows)
                acc.write_csv(bundle.folder / "trial_events.csv", acc.TRIAL_EVENT_COLUMNS, trial_rows)
            except Exception as e:
                bundle.event("exception", where="replay_files", error=f"{type(e).__name__}: {e}")

        # ---- report ----
        def end_session():   # after the report files exist, before any dialog waits for a click
            bundle.finish("aborted" if aborted else "completed", abort_reason[0])

        if records:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            # Relative to the app folder when the profile lives under it (the normal layout), so the
            # report does not carry this PC's folder names around.
            try:
                profile_path_txt = profile_path.resolve().relative_to(APP_DIR.resolve()).as_posix()
            except ValueError:
                profile_path_txt = str(profile_path)
            # "timestamp" stays the END time, as it always was; the folder is named after the start.
            meta = acc.build_meta(username, ts, screen_w, screen_h, view_dist_cm, screen_width_cm,
                                  len(records), offset_model, aborted, gate, profile_path_txt,
                                  profile.get('calibration_timestamp') if gate.apply else None)
            meta["started_at"] = bundle.meta.get("started_at")
            meta["session_id"] = bundle.session_id
            meta["result"] = acc.result_block(records)       # what the dialog below shows
            try:
                acc.save_accuracy_report(out_dir, records, meta)
                end_session()
                ov = meta["result"]
                # Expected-but-not-applied, or applied-but-changed-nothing, is a warning, not news.
                warning = calib_gate.result_warning(gate, records)
                show = messagebox.showwarning if warning else messagebox.showinfo
                show("Accuracy Test Complete",
                    f"Recorded {len(records)} point(s).\n"
                    f"Mean accuracy: raw {ov.get('raw_mean_deg', 0):.2f} deg / {ov.get('raw_mean_px', 0):.0f} px "
                    f"-> corrected {ov.get('corr_mean_deg', 0):.2f} deg / {ov.get('corr_mean_px', 0):.0f} px\n"
                    f"Mean precision: {ov.get('prec_corr_deg', 0):.3f} deg / {ov.get('prec_corr_px', 0):.1f} px\n\n"
                    + "\n".join(calib_gate.describe(gate, profile, profile_path.name))
                    + (f"\n\n{warning}" if warning else "")
                    + f"\n\nSaved to:\n{out_dir}")
            except Exception as e:
                bundle.event("exception", where="report", error=f"{type(e).__name__}: {e}")
                end_session()
                messagebox.showerror("Report Error", f"Recorded data but report failed: {e}")
        else:
            end_session()
            messagebox.showinfo("Accuracy Test", "Aborted - no points recorded.")
        self._accuracy_test_ended(gate.condition, bundle.meta.get("status") == "completed")

    def _connect_inprocess_sol(self):
        """(Re)establish the in-process Sol connection used by VA/VF tests + calibration.
        Asynchronous: sol_connected_callback / sol_failed_callback fire from the worker thread.
        Used both by the Connect button and to restore the connection after the isolated preview."""
        if not SDK_AVAILABLE:
            return
        self.sol_gaze_queue = queue.Queue(maxsize=100)  # Limit to prevent memory issues
        self.sol_scene_queue = queue.Queue(maxsize=1)
        self.active_sol_connector = SolConnector(
            self.sol_ip_var.get(),
            self.safe_get_int(self.sol_port_var, 8080),
            self.sol_gaze_queue,
            self.sol_scene_queue
        )
        self.sol_thread = threading.Thread(
            target=run_sol_worker,
            args=(self.active_sol_connector, self.sol_connected_callback, self.sol_failed_callback),
            daemon=True
        )
        self.sol_thread.start()
        self.active_sol_connector._worker_thread = self.sol_thread

    def _stop_inprocess_sol(self):
        """Stop the in-process Sol connection so the isolated preview child can take the single
        device session. Keeps self.sol_cam_params (the parent-side projector still needs it)."""
        if self.active_sol_connector:
            try:
                self.active_sol_connector.stop()
            except Exception:
                pass
        self.active_sol_connector = None

    def toggle_sol_connection(self):
        if not self.is_sol_connected: # Connect
            if not SDK_AVAILABLE:
                messagebox.showerror("Error", "Sol SDK not available.")
                return

            # Check the installed Ganzin wheel before opening a socket. A 1.x wheel connects fine
            # and then fails on the first reply it cannot parse, with an error that mentions
            # neither the SDK nor the version - say it here instead.
            from ntuh.sol.connector import check_sdk_version
            _sdk_ok, _sdk_msg = check_sdk_version()
            if not _sdk_ok:
                print(f"[Sol] {_sdk_msg}")
                messagebox.showerror("Ganzin Sol SDK version", _sdk_msg)
                self.lbl_sol_status.configure(text="Wrong SDK version", foreground="red")
                return

            self.btn_connect_sol.configure(state="disabled", text="Connecting...")
            self.lbl_sol_status.configure(text="Connecting...", foreground="orange")
            self._connect_inprocess_sol()

        else: # Disconnect (Not fully implemented cleanup in logic, but UI wise)
            # For simplicity, we just mark disconnected and stop flush.
            # Real cleanup happens when stopping connector.
            if self.active_sol_connector:
                self.active_sol_connector.stop()
            self.is_sol_connected = False
            self.btn_connect_sol.configure(text="Connect")
            self.lbl_sol_status.configure(text="Disconnected", foreground="red")
            self.check_start_button_state()
            # Disable Sol offset calibration buttons
            if hasattr(self, 'btn_start_sol_offset_cal'):
                self.btn_start_sol_offset_cal.configure(state="disabled")
            if hasattr(self, 'btn_start_sol_2d_offset_cal'):
                self.btn_start_sol_2d_offset_cal.configure(state="disabled")
            if hasattr(self, 'lbl_sol_offset_connect_note'):
                self.lbl_sol_offset_connect_note.configure(text="(Connect Sol glasses first)")
            # Disable preview + accuracy buttons
            if hasattr(self, 'btn_preview_sol_gaze'):
                self.btn_preview_sol_gaze.configure(state="disabled")
            if hasattr(self, 'btn_sol_accuracy_test'):
                self.btn_sol_accuracy_test.configure(state="disabled")
            if hasattr(self, 'lbl_preview_note'):
                self.lbl_preview_note.configure(text="(Connect Sol glasses first)")

    def sol_connected_callback(self, msg, params, offset):
        self.after(0, lambda: self._on_sol_connected_main(msg, params))

    def _on_sol_connected_main(self, msg, params):
        self.is_sol_connected = True
        self.sol_cam_params = params
        session_bundle.note_software(chronus_remote_api_version=getattr(
            self.active_sol_connector, 'remote_api_version', None))
        self.btn_connect_sol.configure(state="normal", text="Disconnect")
        self.lbl_sol_status.configure(text=msg, foreground="green")
        self.check_start_button_state()
        self.flush_sol_queues()
        # Enable Sol offset calibration buttons
        if hasattr(self, 'btn_start_sol_offset_cal'):
            self.btn_start_sol_offset_cal.configure(state="normal")
        if hasattr(self, 'btn_start_sol_2d_offset_cal'):
            self.btn_start_sol_2d_offset_cal.configure(state="normal")
        if hasattr(self, 'lbl_sol_offset_connect_note'):
            self.lbl_sol_offset_connect_note.configure(text="")
        # Enable preview + accuracy buttons
        if hasattr(self, 'btn_preview_sol_gaze'):
            self.btn_preview_sol_gaze.configure(state="normal")
        if hasattr(self, 'btn_sol_accuracy_test'):
            self.btn_sol_accuracy_test.configure(state="normal")
        if hasattr(self, 'lbl_preview_note'):
            self.lbl_preview_note.configure(text="")

    def sol_failed_callback(self, err_msg):
        self.after(0, lambda: self._on_sol_failed_main(err_msg))

    def _on_sol_failed_main(self, err_msg):
        self.is_sol_connected = False
        self.btn_connect_sol.configure(state="normal", text="Connect")
        self.lbl_sol_status.configure(text=f"Error: {err_msg}", foreground="red")
        self.active_sol_connector = None
        self.check_start_button_state()
        # Disable Sol offset calibration buttons
        if hasattr(self, 'btn_start_sol_offset_cal'):
            self.btn_start_sol_offset_cal.configure(state="disabled")
        if hasattr(self, 'btn_start_sol_2d_offset_cal'):
            self.btn_start_sol_2d_offset_cal.configure(state="disabled")
        if hasattr(self, 'lbl_sol_offset_connect_note'):
            self.lbl_sol_offset_connect_note.configure(text="(Connect Sol glasses first)")
        # Disable preview + accuracy buttons
        if hasattr(self, 'btn_preview_sol_gaze'):
            self.btn_preview_sol_gaze.configure(state="disabled")
        if hasattr(self, 'btn_sol_accuracy_test'):
            self.btn_sol_accuracy_test.configure(state="disabled")
        if hasattr(self, 'lbl_preview_note'):
            self.lbl_sol_offset_connect_note.configure(text="(Connect Sol glasses first)")

    def flush_sol_queues(self):
        try:
            if not self.winfo_exists(): return
        except: return
        if not self.is_sol_connected: return
        # Skip flushing during calibration - calibrator needs the frames!
        if getattr(self, 'in_sol_offset_calibration', False):
            self._flush_sol_timer = self.after(100, self.flush_sol_queues)
            return
        # [OPT] Drain queues to prevent backpressure if we are just sitting in menu
        try:
            if self.sol_gaze_queue is not None:
                while True:
                    try: self.sol_gaze_queue.get_nowait()
                    except queue.Empty: break
            if self.sol_scene_queue is not None:
                while True:
                    try: self.sol_scene_queue.get_nowait()
                    except queue.Empty: break
        except Exception as e:
            print(f"[Flush] Error: {e}")
        try:
            self._flush_sol_timer = self.after(100, self.flush_sol_queues)
        except Exception:
            pass  # Window might be destroyed

    def on_start(self, practice_mode=False):
        # Stop webcam preview to release camera before test
        self.stop_preview()
        self._note_identity_changes()
        if not practice_mode and not self._identity_ready(need_condition=False):
            return
        # The run number: the computed one, unless the operator picked another (that is logged).
        computed = identity.next_run(self._run_kind(), self.user_var.get()) if self.user_var.get() else 1
        try:
            run = int(self.repeat_var.get())
        except ValueError:
            run = self._repeat_suggested
        if run == self._repeat_suggested:
            run = computed
        elif not practice_mode:
            session_bundle.app_event("repeat_index_manual", computed=computed, chosen=run)

        # The profile picked for VA/VF stays when the User Name changes: one made under another
        # name (the previous subject's) is applied only after a confirm (REQ-0031).
        picked = getattr(self, 'sol_offset_profile', "") if self.enable_sol_var.get() else ""
        other = offset_choice.other_user(picked, self.subject_code_var.get())
        if other is not None:
            go = messagebox.askyesno(
                "Sol offset for VA/VF",
                f"選的校正檔是「{other}」的，不是目前的受試者 / The picked profile was made "
                f"for '{other}', not the current subject:\n\n{Path(picked).name}\n\n"
                f"仍要套用並開始？ Apply it and start anyway?\n(No = 不開始 / do not start)")
            session_bundle.app_event("profile_selected", where="start_confirm", path=picked,
                                     username=other, other_user_confirmed=go)
            if not go:
                return

        # The webcam model: never replaced silently when the Calibration Folder has none.
        self._webcam_model_choice = None
        if self.enable_webcam_var.get() and not self._webcam_model_folder("start"):
            return

        sw_cm = float(self.scr_width_cm_var.get())
        dist_cm = float(self.view_dist_cm_var.get())
        sw_deg = screen_width_deg_from_cm(sw_cm, dist_cm)

        # Resolve user screen for test window (use real pixel dimensions from OS)
        monitors = get_monitor_info_windows()
        try:
            user_scr_idx = int(self.sol_offset_user_screen_var.get().split(':')[0].strip())
        except Exception:
            user_scr_idx = 0
        if user_scr_idx >= len(monitors):
            user_scr_idx = 0
        user_scr = monitors[user_scr_idx]

        self.cfg = {
            # General
            'user_name': self.user_var.get(),
            'subject_code': self.subject_code_var.get(),
            'condition_code': self._condition_code(),
            'repeat_index': run,
            'repeat_index_computed': computed,
            'collection_label': self.collection_label_var.get().strip(),
            'operator_code': self.operator_code_var.get().strip(),
            'calib_dir': self.calib_dir_var.get().strip(),
            'webcam_model_choice': self._webcam_model_choice,
            'stim_dur': self.safe_get_float(self.stim_var, 5.0),
            'pass_dur': self.safe_get_float(self.pass_dur_var, 2.0),
            'hold_max_sample_age_s': self.safe_get_float(self.hold_max_age_var, 0.2),
            'hold_blink_grace_s': self.safe_get_float(self.hold_blink_grace_var, 0.3),
            'blank_dur': self.safe_get_float(self.blank_var, 1.0),
            'radius': self.safe_get_int(self.rad_var, 400),
            'rotate': self.rotate_var.get(),
            'rot_speed': self.safe_get_float(self.rot_speed_var, 60.0),
            'rot_dir': (1 if self.rot_dir_var.get() == "CW" else -1),
            'color_light': self.parse_rgb(self.color_light_var.get(), (255,255,255)),
            'color_dark': self.parse_rgb(self.color_dark_var.get(), (0,0,0)),
            'bg_color': self.parse_rgb(self.bg_color_var.get(), (0,0,0)),
            'screen_width_cm': sw_cm,
            'view_distance_cm': dist_cm,
            'screen_width_deg': sw_deg,
            'gaze_marker_color': self.parse_rgb(self.gaze_color_var.get(), (0,255,0)),
            'gaze_marker_radius': self.safe_get_int(self.gaze_radius_var, 30),
            'gaze_marker_width': self.safe_get_int(self.gaze_width_var, 4),
            'inter_interval_img_path': self.interval_img_path_var.get().strip(),
            'inter_interval_img_dur': self.safe_get_float(self.interval_img_dur_var, 1.5),
            'bg_after_inter_dur': self.safe_get_float(self.bg_after_inter_dur_var, 1.0),

            # Dual Tracker
            'enable_webcam': self.enable_webcam_var.get(),
            'enable_sol': self.enable_sol_var.get(),
            'eval_source': self.eval_source_var.get(),
            'va_threshold_rule': self.va_threshold_rule_var.get(),
            'va_conversion': self.va_conversion_var.get(),

            # Sol
            'sol_ip': self.sol_ip_var.get(),
            'sol_port': self.safe_get_int(self.sol_port_var, 8080),
            'sol_marker_k': self.safe_get_int(self.sol_marker_k_var, 6),
            'sol_marker_n': self.safe_get_int(self.sol_marker_n_var, 4),
            'sol_marker_size': self.safe_get_int(self.sol_marker_size_var, 80),
            'sol_aruco_dict': self.sol_aruco_dict_var.get(),
            'sol_screen_phy_width_mm': self.safe_get_float(self.scr_width_cm_var, 53.0) * 10.0, # Convert cm to mm
            'sol_pose_smooth': self.safe_get_float(self.sol_pose_smooth_var, 0.1),
            'sol_gaze_smooth': self.safe_get_float(self.sol_gaze_smooth_var, 0.15),
            'sol_gaze_method': self.sol_gaze_method_var.get(),  # always "2D" (REQ-0034)
            'sol_offset_profile': getattr(self, 'sol_offset_profile', ""),  # "" = OFF (REQ-0031)
            'sol_quality_window': self.safe_get_float(self.sol_quality_window_var, 3.0),
            # Both screens: resolve_tester_rect compares them to decide whether any
            # examiner view may open at all.
            'sol_offset_tester_screen': self.sol_offset_tester_screen_var.get(),
            'sol_offset_user_screen': self.sol_offset_user_screen_var.get(),

            # Recording
            'rec_resolution': self.rec_resolution_var.get(),
            'rec_webcam': self.rec_webcam_var.get(),
            'rec_sol_data': self.rec_sol_data_var.get(),
            'rec_sol_raw_video': self.rec_sol_raw_video_var.get(),
            'camera_id': self.safe_get_int(self.camera_idx_var, 0),
            'show_gaze_marker': self.show_gaze_marker_var.get(),
            'webcam_oval_size': self.safe_get_float(self.webcam_oval_size_var, 0.30),
            'webcam_oval_bottom_x': self.safe_get_float(self.webcam_oval_bottom_x_var, 0.50),
            'webcam_oval_bottom_y': self.safe_get_float(self.webcam_oval_bottom_y_var, 0.84),
            'require_valid_start': self.require_valid_start_var.get(),
            'valid_start_threshold': self.safe_get_float(self.valid_start_threshold_var, 80.0),
            'catch_enabled': self.catch_enabled_var.get(),
            'catch_trials': self.safe_get_int(self.catch_trials_var, 3),

            # [NEW] Practice mode and Paper color
            'practice_mode': practice_mode,
            'paper_color': self.paper_color_var.get(),

            # Screen geometry (real pixel dimensions from OS, not DPI-scaled)
            'screen_x': user_scr.get('x', 0),
            'screen_y': user_scr.get('y', 0),
            'screen_w': user_scr['width'],
            'screen_h': user_scr['height'],
            'dpi_scale': monitor_dpi_scale(user_scr.get('x', 0) + 1, user_scr.get('y', 0) + 1),

            # Experiment type
            'experiment_type': self.experiment_type_var.get(),

            # VF-specific settings
            'vf_stim_path': self.vf_stim_path_var.get().strip(),
            'vf_goldmann': self.vf_goldmann_var.get(),
            'vf_stim_points': self.safe_get_int(self.vf_stim_points_var, 9),
            'vf_threshold': self.safe_get_int(self.vf_threshold_var, 500),
            'vf_timeout': self.safe_get_float(self.vf_timeout_var, 5.0),
            'vf_dwell': self.safe_get_float(self.vf_dwell_var, 2.0),
            'vf_rotate': self.vf_rotate_var.get(),
            'vf_rot_speed': self.safe_get_float(self.vf_rot_speed_var, 90.0),
            'vf_max_deg_h': self.safe_get_int(self.vf_max_deg_h_var, 15),
            'vf_max_deg_v': self.safe_get_int(self.vf_max_deg_v_var, 10),
            'vf_bg_color': self.parse_rgb(self.vf_bg_color_var.get(), (0,0,0)),
        }

        # Cancel pending timers while test runs
        if self._auto_save_timer is not None:
            self.after_cancel(self._auto_save_timer)
            self._auto_save_timer = None
        if self._flush_sol_timer is not None:
            self.after_cancel(self._flush_sol_timer)
            self._flush_sol_timer = None
        self._auto_save_settings()

        # Hide window and exit mainloop (like preview_sol_gaze pattern)
        # Window stays alive so Sol connection is preserved
        self.withdraw()
        self.quit()

    def on_start_practice(self):
        """Start practice mode - runs test without recording, returns to config after."""
        self.on_start(practice_mode=True)

    def _collect_gui_values(self):
        """Collect all GUI values for saving."""
        return {
            # General settings
            'user_name': self.user_var.get(),
            'subject_code': self.subject_code_var.get(),        # recorded, not restored
            'condition_code': self._condition_code(),           # recorded, not restored
            'collection_label': self.collection_label_var.get(),
            'collection_label_date': time.strftime('%Y%m%d'),
            'subject_code_regex': self.subject_code_regex,
            'operator_code': self.operator_code_var.get(),
            'chronus_participant': self.chronus_participant_var.get(),
            'calib_dir': self.calib_dir_var.get(),

            # Tracker settings
            'enable_webcam': self.enable_webcam_var.get(),
            'enable_sol': self.enable_sol_var.get(),
            'eval_source': self.eval_source_var.get(),
            'va_threshold_rule': self.va_threshold_rule_var.get(),
            'va_conversion': self.va_conversion_var.get(),

            # Sol settings
            'sol_ip': self.sol_ip_var.get(),
            'sol_port': self.sol_port_var.get(),
            'sol_marker_size': self.sol_marker_size_var.get(),
            'sol_marker_k': self.sol_marker_k_var.get(),
            'sol_marker_n': self.sol_marker_n_var.get(),
            'sol_aruco_dict': self.sol_aruco_dict_var.get(),
            'sol_pose_smooth': self.sol_pose_smooth_var.get(),
            'sol_gaze_smooth': self.sol_gaze_smooth_var.get(),
            'sol_gaze_method': self.sol_gaze_method_var.get(),

            # Sol offset calibration settings
            'sol_offset_target_img': self.sol_offset_target_img_var.get(),
            'sol_offset_target_deg': self.sol_offset_target_deg_var.get(),
            'target_center_dot': self.target_center_dot_var.get(),
            'acc_target_img': self.acc_target_img_var.get(),
            'sol_offset_num_points': self.sol_offset_num_points_var.get(),
            'sol_offset_mode': self.sol_offset_mode_var.get(),
            'sol_offset_user_screen': self.sol_offset_user_screen_var.get(),
            'sol_offset_tester_screen': self.sol_offset_tester_screen_var.get(),
            'calib_collect_s': self.calib_collect_s_var.get(),
            'calib_point_estimator': self.calib_point_estimator_var.get(),
            'calib_point_advance': self.calib_point_advance_var.get(),
            'acc_point_advance': self.acc_point_advance_var.get(),
            'point_stable_s': self.point_stable_s_var.get(),
            'point_max_dwell_s': self.point_max_dwell_s_var.get(),
            'point_threshold_deg': self.point_threshold_deg_var.get(),
            'sol_quality_window': self.sol_quality_window_var.get(),
            'webcam_oval_size': self.webcam_oval_size_var.get(),
            'webcam_oval_bottom_x': self.webcam_oval_bottom_x_var.get(),
            'webcam_oval_bottom_y': self.webcam_oval_bottom_y_var.get(),
            'require_valid_start': self.require_valid_start_var.get(),
            'valid_start_threshold': self.valid_start_threshold_var.get(),
            'catch_enabled': self.catch_enabled_var.get(),
            'catch_trials': self.catch_trials_var.get(),

            # Stimulus settings
            'gaze_color': self.gaze_color_var.get(),
            'gaze_radius': self.gaze_radius_var.get(),
            'gaze_width': self.gaze_width_var.get(),
            'stim_duration': self.stim_var.get(),
            'pass_duration': self.pass_dur_var.get(),
            'hold_max_sample_age_s': self.hold_max_age_var.get(),
            'hold_blink_grace_s': self.hold_blink_grace_var.get(),
            'blank_duration': self.blank_var.get(),
            'radius': self.rad_var.get(),
            'rotate': self.rotate_var.get(),
            'rot_speed': self.rot_speed_var.get(),
            'rot_dir': self.rot_dir_var.get(),
            'color_light': self.color_light_var.get(),
            'color_dark': self.color_dark_var.get(),
            'bg_color': self.bg_color_var.get(),
            'ui_font_size': self.ui_font_size_var.get(),
            'scr_width_cm': self.scr_width_cm_var.get(),
            'view_dist_cm': self.view_dist_cm_var.get(),
            'interval_img_path': self.interval_img_path_var.get(),
            'interval_img_dur': self.interval_img_dur_var.get(),
            'bg_after_inter_dur': self.bg_after_inter_dur_var.get(),

            # Recording settings
            'camera_id': self.camera_idx_var.get(),
            'rec_webcam': self.rec_webcam_var.get(),
            'rec_sol_data': self.rec_sol_data_var.get(),
            'rec_sol_raw_video': self.rec_sol_raw_video_var.get(),
            'show_gaze_marker': self.show_gaze_marker_var.get(),
            'paper_color': self.paper_color_var.get(),

            # Experiment type
            'experiment_type': self.experiment_type_var.get(),

            # VF-specific settings
            'vf_stim_path': self.vf_stim_path_var.get(),
            'vf_goldmann': self.vf_goldmann_var.get(),
            'vf_stim_points': self.vf_stim_points_var.get(),
            'vf_threshold': self.vf_threshold_var.get(),
            'vf_timeout': self.vf_timeout_var.get(),
            'vf_dwell': self.vf_dwell_var.get(),
            'vf_rotate': self.vf_rotate_var.get(),
            'vf_rot_speed': self.vf_rot_speed_var.get(),
            'vf_max_deg_h': self.vf_max_deg_h_var.get(),
            'vf_max_deg_v': self.vf_max_deg_v_var.get(),
            'vf_bg_color': self.vf_bg_color_var.get(),
        }

    def _note_identity_changes(self, reason="operator"):
        """Log a changed User Name or Calibration Folder as an event (session bundle). The two
        decide which calibration profile a test finds, so a change between calibration and test
        has to be visible afterwards. Called once a value has settled, not on every keystroke."""
        now = (self.user_var.get(), self.calib_dir_var.get().strip())
        was = getattr(self, '_logged_identity', None)
        if was is None:
            session_bundle.app_event("app_start", user_name=now[0], calib_dir=now[1])
        else:
            if now[0] != was[0]:
                session_bundle.app_event("user_name_changed", old=was[0], new=now[0])
            if now[1] != was[1]:
                session_bundle.app_event("calib_dir_changed", old=was[1], new=now[1], reason=reason)
        self._logged_identity = now
        self._note_sol_builtin()         # picks up an edited Chronus participant code as well

    # ---------- start-screen identity (B-D09; logic in ntuh/common/identity.py) ----------
    def _condition_code(self):
        return (self.condition_var.get().split() or [""])[0]

    def _run_kind(self):
        return "vf" if self.experiment_type_var.get() == "VF" else "va"

    def _on_identity_fields_changed(self, *_):
        """Subject code or condition changed: check the code, derive the User Name, suggest the run."""
        subject = self.subject_code_var.get()
        error = identity.subject_code_error(subject, self.subject_code_regex)
        self.user_var.set("" if error else identity.user_name(subject, self._condition_code()))
        self.lbl_subject_hint.config(text=error or "OK", foreground="#c00000" if error else "#0a7d0a")
        self._suggest_repeat_index()

    def _suggest_repeat_index(self):
        """Pre-select the computed run number of the selected test (VA / VF)."""
        n = identity.next_run(self._run_kind(), self.user_var.get()) if self.user_var.get() else 1
        self._repeat_suggested = n
        self.cmb_repeat.config(values=[str(i) for i in range(1, max(10, n) + 1)])
        self.repeat_var.set(str(n))

    def _identity_ready(self, need_condition):
        """A valid subject code, and a condition when need_condition; else say why and refuse."""
        error = identity.subject_code_error(self.subject_code_var.get(), self.subject_code_regex)
        if not error and need_condition and not self._condition_code():
            error = "請先在 General 頁選擇測試條件 / choose the Condition on the General tab first"
        if error:
            messagebox.showerror("受試者 / Subject", error, parent=self)
        return not error

    def _identity_fields(self, kind):
        """The start-screen fields for session_meta.json, with the run number computed for `kind`
        (call it before the session folder exists)."""
        n = identity.next_run(kind, self.user_var.get())
        return {"subject_code": self.subject_code_var.get(), "condition_code": self._condition_code(),
                "repeat_index": n, "repeat_index_computed": n,
                "collection_label": self.collection_label_var.get().strip()}

    def _show_identity_lock(self):
        held = self._identity_lock.held
        self.entry_user.config(state="disabled" if held else "normal")
        self.cmb_condition.config(state="disabled" if held else "readonly")
        self.btn_unlock_identity.config(state="normal" if held else "disabled")
        self.btn_clear_sol_offset.config(state="disabled" if held else "normal")  # B-D10
        self.lbl_identity_lock.config(text=(f"鎖定至 {held[1]} 準確度測驗完成 / locked until the {held[1]} "
                                            f"accuracy test is completed") if held else "")

    def _lock_identity_for_calibration(self):
        subject, condition = self.subject_code_var.get(), self._condition_code()
        self._identity_lock.calibration_started(subject, condition)
        session_bundle.app_event("identity_locked", subject_code=subject, condition_code=condition)
        self._show_identity_lock()

    def _accuracy_test_ended(self, condition, completed):
        if self._identity_lock.accuracy_test_ended(condition, completed):
            session_bundle.app_event("identity_unlocked", reason="accuracy_test_completed",
                                     condition_code=condition)
            self._show_identity_lock()

    def _unlock_identity(self):
        """The operator's explicit way out of the lock (wrong subject, test not run); logged."""
        held = self._identity_lock.held
        if not held or not messagebox.askyesno(
                "解除鎖定 / Unlock",
                f"受試者 {held[0]}、條件 {held[1]} 的準確度測驗還沒完成。確定要解除鎖定？\n"
                f"The {held[1]} accuracy test of {held[0]} is not completed. Unlock anyway?",
                parent=self):
            return
        self._identity_lock.unlock()
        session_bundle.app_event("identity_unlocked", reason="operator", subject_code=held[0],
                                 condition_code=held[1],
                                 operator_code=self.operator_code_var.get().strip() or None)
        self._show_identity_lock()

    def _note_sol_builtin(self):
        """Hand the operator's Sol built-in calibration confirmation to the session record."""
        session_bundle.note_sol_builtin(self.sol_builtin_done_var.get(), self.sol_builtin_done_at,
                                        self.chronus_participant_var.get())

    def _on_sol_builtin_toggled(self):
        """The "Sol built-in calibration done" checkbox: ticking it stamps the time."""
        done = self.sol_builtin_done_var.get()
        self.sol_builtin_done_at = session_bundle.now_iso() if done else None
        self.lbl_sol_builtin_at.configure(text=f"confirmed at {self.sol_builtin_done_at[11:19]}" if done else "")
        self._note_sol_builtin()
        session_bundle.app_event("sol_builtin_calib_confirmed", confirmed=done,
                                 performed_at=self.sol_builtin_done_at,
                                 chronus_participant=self.chronus_participant_var.get().strip() or None)

    def report_callback_exception(self, exc, val, tb):
        """Tk calls this for an exception in any callback. Print it as Tk does, and record it: in
        the open session (which then ends as "crashed"), else in the app event log."""
        traceback.print_exception(exc, val, tb)
        session_bundle.crash_current(exc, val, tb, where="tk_callback")

    def _auto_save_settings(self):
        """Silently save all settings to file."""
        self._note_identity_changes()
        try:
            LAST_SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
            # Written whole, then swapped in: a power cut during the write (it happens 1 s after
            # any change and at every Start) used to leave a half file, and the next launch then
            # fell back to every default (screen size, viewing distance, monitors, Sol IP).
            tmp = LAST_SETTINGS_FILE.with_name(LAST_SETTINGS_FILE.name + ".tmp")
            with open(tmp, 'w', encoding='utf-8') as f:
                json.dump(self._collect_gui_values(), f, ensure_ascii=False, indent=2)
            os.replace(tmp, LAST_SETTINGS_FILE)
        except Exception as e:
            print(f"[Settings] Failed to auto-save: {e}")

    def _schedule_auto_save(self, *args):
        """Debounced auto-save: waits 1 second after the last change before saving."""
        if self._suppress_auto_save:
            return
        if self._auto_save_timer is not None:
            self.after_cancel(self._auto_save_timer)
        self._auto_save_timer = self.after(1000, self._auto_save_settings)

    def _setup_auto_save_traces(self):
        """Attach trace callbacks to all settings variables for auto-save."""
        tracked_vars = [
            self.user_var, self.operator_code_var, self.chronus_participant_var, self.calib_dir_var,
            self.collection_label_var,
            self.gaze_color_var, self.gaze_radius_var, self.gaze_width_var,
            self.stim_var, self.pass_dur_var, self.blank_var, self.rad_var,
            self.hold_max_age_var, self.hold_blink_grace_var,
            self.rotate_var, self.rot_speed_var, self.rot_dir_var,
            self.color_light_var, self.color_dark_var, self.bg_color_var,
            self.scr_width_cm_var, self.view_dist_cm_var,
            self.interval_img_path_var, self.interval_img_dur_var, self.bg_after_inter_dur_var,
            self.enable_webcam_var, self.enable_sol_var, self.eval_source_var,
            self.va_threshold_rule_var, self.va_conversion_var,
            self.sol_ip_var, self.sol_port_var, self.sol_marker_k_var, self.sol_marker_n_var,
            self.sol_marker_size_var, self.sol_aruco_dict_var,
            self.sol_pose_smooth_var, self.sol_gaze_smooth_var, self.sol_gaze_method_var,
            self.sol_cal_show_gaze_var,
            self.sol_offset_target_img_var, self.sol_offset_target_deg_var,
            self.target_center_dot_var, self.acc_target_img_var,
            self.sol_offset_num_points_var, self.sol_offset_mode_var, self.sol_offset_user_screen_var,
            self.sol_offset_tester_screen_var,
            self.calib_collect_s_var, self.calib_point_estimator_var,
            self.calib_point_advance_var, self.acc_point_advance_var, self.point_stable_s_var,
            self.point_max_dwell_s_var, self.point_threshold_deg_var,
            self.sol_quality_window_var,
            self.webcam_oval_size_var,
            self.webcam_oval_bottom_x_var,
            self.webcam_oval_bottom_y_var,
            self.require_valid_start_var,
            self.valid_start_threshold_var,
            self.catch_enabled_var, self.catch_trials_var,
            self.rec_resolution_var, self.rec_webcam_var, self.rec_sol_data_var,
            self.rec_sol_raw_video_var,
            self.camera_idx_var, self.show_gaze_marker_var, self.paper_color_var,
            # Experiment type + VF settings
            self.experiment_type_var,
            self.vf_stim_path_var, self.vf_goldmann_var, self.vf_stim_points_var,
            self.vf_threshold_var, self.vf_timeout_var, self.vf_dwell_var,
            self.vf_rotate_var, self.vf_rot_speed_var,
            self.vf_max_deg_h_var, self.vf_max_deg_v_var,
        ]
        tracked_vars.append(self.ui_font_size_var)
        for var in tracked_vars:
            var.trace_add('write', self._schedule_auto_save)

    def _apply_ui_font(self):
        """Resize the window's fonts in place.

        Every ttk style and every per-widget `font=` here points at these objects, so Tk
        re-measures and redraws on its own - there is no restyling pass and no rebuild.
        The tabs are ScrollableFrames, so a larger font just scrolls rather than pushing
        content out of reach."""
        try:
            size = int(self.ui_font_size_var.get())
        except Exception:
            return          # mid-edit empty/garbage value
        if not 6 <= size <= 24:
            return
        self.ui_font_size = size
        for key, delta in (('body', 0), ('hint', -1), ('hint_italic', -1),
                           ('head', 1), ('big', 4)):
            self.ui_fonts[key].configure(size=size + delta)
        # About half the Entry/Spinbox/Combobox widgets here carry no explicit font and
        # fall back to Tk's named fonts - and the vista theme IGNORES a style-level -font
        # for exactly those three classes, so the style entries above cannot reach them.
        # Moving the named fonts is what actually resizes them.
        for name in ("TkDefaultFont", "TkTextFont"):
            tkfont.nametofont(name).configure(size=size)

    def _auto_load_settings(self):
        """Silently load settings from file on startup."""
        self._suppress_auto_save = True
        try:
            if not LAST_SETTINGS_FILE.exists():
                print("[Settings] No previous settings file found.")
                return

            with open(LAST_SETTINGS_FILE, 'r', encoding='utf-8') as f:
                data = json.load(f)

            # Apply all settings
            # The User Name is derived and subject / condition are chosen anew each run; the
            # collection label is kept for the day it was entered.
            if data.get('collection_label_date') == time.strftime('%Y%m%d'):
                self.collection_label_var.set(data.get('collection_label', ''))
            self.subject_code_regex = data.get('subject_code_regex') or self.subject_code_regex
            if 'calib_dir' in data: self.calib_dir_var.set(data['calib_dir'])
            if 'operator_code' in data: self.operator_code_var.set(data['operator_code'])
            if 'chronus_participant' in data: self.chronus_participant_var.set(data['chronus_participant'])

            if 'enable_webcam' in data: self.enable_webcam_var.set(data['enable_webcam'])
            if 'enable_sol' in data: self.enable_sol_var.set(data['enable_sol'])
            if 'eval_source' in data: self.eval_source_var.set(data['eval_source'])
            # Only values this version knows; anything else keeps the default.
            if data.get('va_threshold_rule') in va_scoring.THRESHOLD_RULES:
                self.va_threshold_rule_var.set(data['va_threshold_rule'])
            if data.get('va_conversion') in va_scoring.CONVERSIONS:
                self.va_conversion_var.set(data['va_conversion'])

            if 'sol_ip' in data: self.sol_ip_var.set(data['sol_ip'])
            if 'sol_port' in data: self.sol_port_var.set(str(data['sol_port']))
            if 'sol_marker_k' in data: self.sol_marker_k_var.set(str(data['sol_marker_k']))
            if 'sol_marker_n' in data: self.sol_marker_n_var.set(str(data['sol_marker_n']))
            if 'sol_marker_size' in data: self.sol_marker_size_var.set(str(data['sol_marker_size']))
            if 'sol_aruco_dict' in data: self.sol_aruco_dict_var.set(data['sol_aruco_dict'])
            if 'sol_pose_smooth' in data: self.sol_pose_smooth_var.set(str(data['sol_pose_smooth']))
            if 'sol_gaze_smooth' in data: self.sol_gaze_smooth_var.set(str(data['sol_gaze_smooth']))
            if 'sol_gaze_method' in data:
                method, notice = offset_choice.migrate_gaze_method(data['sol_gaze_method'])
                self.sol_gaze_method_var.set(method)
                if notice:
                    print(notice)

            if 'sol_offset_target_img' in data: self.sol_offset_target_img_var.set(data['sol_offset_target_img'])
            # 'sol_offset_target_size' (px, before 1.19.0) is ignored: the size is now in degrees.
            if 'sol_offset_target_deg' in data: self.sol_offset_target_deg_var.set(str(data['sol_offset_target_deg']))
            if 'target_center_dot' in data: self.target_center_dot_var.set(bool(data['target_center_dot']))
            if 'acc_target_img' in data: self.acc_target_img_var.set(data['acc_target_img'])
            if 'sol_offset_num_points' in data: self.sol_offset_num_points_var.set(str(data['sol_offset_num_points']))
            if 'sol_offset_mode' in data: self.sol_offset_mode_var.set(str(data['sol_offset_mode']))
            # Screens are re-resolved against the monitors connected RIGHT NOW: a saved label
            # can name a display that has since been unplugged, renamed or re-resolutioned,
            # and restoring it blindly left the picker showing a screen that no longer exists
            # while the tests silently ran on whatever monitor that index now points at.
            test_opts = screen_options(getattr(self, 'monitor_info_list', []))
            if 'sol_offset_user_screen' in data:
                self.sol_offset_user_screen_var.set(valid_screen_option(data['sol_offset_user_screen'], test_opts))
            if 'sol_offset_tester_screen' in data:
                self.sol_offset_tester_screen_var.set(valid_screen_option(data['sol_offset_tester_screen'], test_opts))
            if 'calib_collect_s' in data: self.calib_collect_s_var.set(str(data['calib_collect_s']))
            if data.get('calib_point_estimator') in stability.ESTIMATORS:
                self.calib_point_estimator_var.set(data['calib_point_estimator'])
            for _key, _var in (('calib_point_advance', self.calib_point_advance_var),
                               ('acc_point_advance', self.acc_point_advance_var)):
                if data.get(_key) in ("auto", "space"):
                    _var.set(data[_key])
            for _key, _var in (('point_stable_s', self.point_stable_s_var),
                               ('point_max_dwell_s', self.point_max_dwell_s_var),
                               ('point_threshold_deg', self.point_threshold_deg_var)):
                if _key in data:
                    _var.set(str(data[_key]))
            if 'sol_quality_window' in data: self.sol_quality_window_var.set(str(data['sol_quality_window']))
            if 'webcam_oval_size' in data: self.webcam_oval_size_var.set(str(data['webcam_oval_size']))
            if 'webcam_oval_bottom_x' in data: self.webcam_oval_bottom_x_var.set(str(data['webcam_oval_bottom_x']))
            if 'webcam_oval_bottom_y' in data: self.webcam_oval_bottom_y_var.set(str(data['webcam_oval_bottom_y']))
            if 'require_valid_start' in data: self.require_valid_start_var.set(bool(data['require_valid_start']))
            if 'valid_start_threshold' in data: self.valid_start_threshold_var.set(str(data['valid_start_threshold']))
            if 'catch_enabled' in data: self.catch_enabled_var.set(bool(data['catch_enabled']))
            if 'catch_trials' in data: self.catch_trials_var.set(str(data['catch_trials']))

            if 'gaze_color' in data: self.gaze_color_var.set(data['gaze_color'])
            if 'gaze_radius' in data: self.gaze_radius_var.set(str(data['gaze_radius']))
            if 'gaze_width' in data: self.gaze_width_var.set(str(data['gaze_width']))
            if 'stim_duration' in data: self.stim_var.set(str(data['stim_duration']))
            if 'pass_duration' in data: self.pass_dur_var.set(str(data['pass_duration']))
            if 'hold_max_sample_age_s' in data: self.hold_max_age_var.set(str(data['hold_max_sample_age_s']))
            if 'hold_blink_grace_s' in data: self.hold_blink_grace_var.set(str(data['hold_blink_grace_s']))
            if 'blank_duration' in data: self.blank_var.set(str(data['blank_duration']))
            if 'radius' in data: self.rad_var.set(str(data['radius']))
            if 'rotate' in data: self.rotate_var.set(data['rotate'])
            if 'rot_speed' in data: self.rot_speed_var.set(str(data['rot_speed']))
            if 'rot_dir' in data: self.rot_dir_var.set(data['rot_dir'])
            if 'color_light' in data: self.color_light_var.set(data['color_light'])
            if 'color_dark' in data: self.color_dark_var.set(data['color_dark'])
            if 'bg_color' in data: self.bg_color_var.set(data['bg_color'])
            if 'ui_font_size' in data:
                try: self.ui_font_size_var.set(int(data['ui_font_size']))   # trace applies it
                except Exception: pass
            if 'scr_width_cm' in data: self.scr_width_cm_var.set(str(data['scr_width_cm']))
            if 'view_dist_cm' in data: self.view_dist_cm_var.set(str(data['view_dist_cm']))
            if 'interval_img_path' in data: self.interval_img_path_var.set(data['interval_img_path'])
            if 'interval_img_dur' in data: self.interval_img_dur_var.set(str(data['interval_img_dur']))
            if 'bg_after_inter_dur' in data: self.bg_after_inter_dur_var.set(str(data['bg_after_inter_dur']))

            if 'camera_id' in data: self.camera_idx_var.set(str(data['camera_id']))
            if 'rec_webcam' in data: self.rec_webcam_var.set(data['rec_webcam'])
            if 'rec_sol_data' in data: self.rec_sol_data_var.set(data['rec_sol_data'])
            if 'rec_sol_raw_video' in data: self.rec_sol_raw_video_var.set(data['rec_sol_raw_video'])
            if 'show_gaze_marker' in data: self.show_gaze_marker_var.set(data['show_gaze_marker'])
            if 'paper_color' in data: self.paper_color_var.set(data['paper_color'])

            # Experiment type
            if 'experiment_type' in data: self.experiment_type_var.set(data['experiment_type'])

            # VF-specific settings
            if 'vf_stim_path' in data: self.vf_stim_path_var.set(data['vf_stim_path'])
            if 'vf_goldmann' in data: self.vf_goldmann_var.set(data['vf_goldmann'])
            if 'vf_stim_points' in data: self.vf_stim_points_var.set(str(data['vf_stim_points']))
            if 'vf_threshold' in data: self.vf_threshold_var.set(str(data['vf_threshold']))
            if 'vf_timeout' in data: self.vf_timeout_var.set(str(data['vf_timeout']))
            if 'vf_dwell' in data: self.vf_dwell_var.set(str(data['vf_dwell']))
            if 'vf_rotate' in data: self.vf_rotate_var.set(data['vf_rotate'])
            if 'vf_rot_speed' in data: self.vf_rot_speed_var.set(str(data['vf_rot_speed']))
            if 'vf_max_deg_h' in data: self.vf_max_deg_h_var.set(str(data['vf_max_deg_h']))
            if 'vf_max_deg_v' in data: self.vf_max_deg_v_var.set(str(data['vf_max_deg_v']))
            if 'vf_bg_color' in data: self.vf_bg_color_var.set(data['vf_bg_color'])

            print(f"[Settings] Auto-loaded from {LAST_SETTINGS_FILE}")
        except Exception as e:
            print(f"[Settings] Failed to auto-load: {e}")
        finally:
            self._suppress_auto_save = False

    def _on_username_changed(self, *args):
        """Called when username changes - update user-dependent displays."""
        # Update offset calibration status displays
        if hasattr(self, 'lbl_sol_2d_offset_status'):
            self.update_sol_2d_offset_display()

    def _clear_homography_cache(self):
        """Clear the cached homography for debugging."""
        self.sol_cached_homography = None
        print("[Debug] Homography cache cleared")
        messagebox.showinfo("Cleared", "Homography cache cleared. Next preview will compute a fresh homography.")
