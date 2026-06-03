#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
#
# Generic YOLO-World Camera Dataset Labeler
# Copyright (C) 2026 Locasus33 Dylhan Roman
#
# Author: Locasus33 Dylhan Roman
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program. If not, see <https://www.gnu.org/licenses/>.
"""
Generic YOLO-World Camera Dataset Labeler.

Modes:
  1. AUTO LABELING — detects objects with YOLOv8-World and saves only when
     the required target classes are detected.
  2. RAW CAPTURE — saves every requested frame without detection, using a
     customizable base filename.

Installation:
    pip install ultralytics opencv-python pillow

Usage:
    python Labelling.py
"""

import tkinter as tk
from tkinter import filedialog, messagebox
import cv2
import threading
import os
import sys
import time
from pathlib import Path
from PIL import Image, ImageTk
import queue

try:
    from ultralytics import YOLOWorld
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False


# ══════════════════════════════════════════════════════════════════
#  CAMERA ENUMERATION
# ══════════════════════════════════════════════════════════════════
def list_cameras():
    cameras = []
    if sys.platform == "win32":
        try:
            import win32com.client
            wmi  = win32com.client.GetObject("winmgmts:")
            devs = wmi.InstancesOf("Win32_PnPEntity")
            names = []
            for d in devs:
                name = getattr(d, "Name", "") or ""
                cls  = getattr(d, "PNPClass", "") or ""
                if cls.lower() in ("camera","image") or "camera" in name.lower() or "webcam" in name.lower():
                    names.append(name)
            for i, n in enumerate(names):
                cameras.append((i, n))
        except Exception:
            pass

        if not cameras:
            try:
                from pygrabber.dshow_graph import FilterGraph
                for i, n in enumerate(FilterGraph().get_input_devices()):
                    cameras.append((i, n))
            except Exception:
                pass

        if not cameras:
            for idx in range(8):
                for backend, bname in [(cv2.CAP_MSMF,"MSMF"),(cv2.CAP_DSHOW,"DSHOW"),(cv2.CAP_ANY,"ANY")]:
                    cap = cv2.VideoCapture(idx, backend)
                    if cap.isOpened():
                        ok, _ = cap.read()
                        cap.release()
                        if ok:
                            cameras.append((idx, f"Camera {idx}  [{bname}]"))
                            break
    else:
        for idx in range(8):
            cap = cv2.VideoCapture(idx)
            if cap.isOpened():
                ok, _ = cap.read()
                cap.release()
                if ok:
                    cameras.append((idx, f"Camera {idx}"))
    return cameras if cameras else [(0, "Camera 0 (default)")]


def open_camera_robust(cam_index):
    backends = ([(cv2.CAP_MSMF,"Media Foundation"),(cv2.CAP_DSHOW,"DirectShow"),(cv2.CAP_ANY,"Auto")]
                if sys.platform == "win32" else [(cv2.CAP_ANY,"Auto")])
    last_err = None
    for backend, bname in backends:
        try:
            cap = cv2.VideoCapture(cam_index, backend)
            if not cap.isOpened():
                cap.release(); continue
            ok, _ = cap.read()
            if not ok:
                cap.release(); continue
            return cap, bname
        except Exception as e:
            last_err = e
    raise RuntimeError(
        f"Could not open camera {cam_index}.\nLast error: {last_err}\n"
        "Check that no other program is using it and that the driver is installed.")


# ══════════════════════════════════════════════════════════════════
#  THEME
# ══════════════════════════════════════════════════════════════════
C = {
    "bg":       "#0d0d0d", "panel":  "#141414", "panel2": "#1a1a1a",
    "border":   "#1f1f1f", "accent": "#00e5a0", "accent2":"#00a870",
    "danger":   "#ff4560", "text":   "#e8e8e8", "muted":  "#555555",
    "ok_bg":    "#0d2e20", "err_bg": "#2e0d14", "warn":   "#f5a623",
}
FONT_MONO  = ("Courier New", 10)
FONT_LABEL = ("Courier New", 9)
FONT_SM    = ("Courier New", 8)


# ══════════════════════════════════════════════════════════════════
#  LOGIC — CAMERA + LABELING / RAW CAPTURE
# ══════════════════════════════════════════════════════════════════
class AutoLabeler:
    """Manages the model, camera, auto labeling, and raw capture."""

    def __init__(self, output_dir, conf=0.20):
        self.output_dir  = Path(output_dir)
        self.conf        = conf
        self.model       = None
        self.cap         = None
        self.frame_count  = 0   # images saved with labels
        self.label_count  = 0   # saved bounding boxes
        self.capture_count = 0  # images captured without labels
        self._cap_lock   = threading.Lock()
        self._setup_dirs()

    def _setup_dirs(self):
        for split in ("train", "val"):
            (self.output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
            (self.output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
        (self.output_dir / "previews").mkdir(parents=True, exist_ok=True)
        (self.output_dir / "unlabeled").mkdir(parents=True, exist_ok=True)
        self._write_yaml()

    def _write_yaml(self, classes=None):
        """Writes dataset.yaml with a class list (indices 0, 1, 2...)."""
        cls_list = classes if classes else ["target_object"]
        names_lines = "\n".join(f"  {i}: {c}" for i,c in enumerate(cls_list))
        content = (
            f"path: {self.output_dir.resolve()}\n"
            "train: images/train\nval:   images/val\n"
            f"nc: {len(cls_list)}\nnames:\n{names_lines}\n"
        )
        (self.output_dir / "dataset.yaml").write_text(content, encoding="utf-8")

    def _write_yaml_indexed(self, idx_to_name: dict):
        """Writes dataset.yaml with user-defined manual indices.
        idx_to_name: {0: 'target object', 2: 'person', ...}
        """
        if not idx_to_name:
            return
        max_idx = max(idx_to_name.keys())
        nc = max_idx + 1
        names_lines = "\n".join(
            f"  {i}: {idx_to_name.get(i, f'class_{i}')}"
            for i in range(nc))
        content = (
            f"path: {self.output_dir.resolve()}\n"
            "train: images/train\nval:   images/val\n"
            f"nc: {nc}\nnames:\n{names_lines}\n"
        )
        (self.output_dir / "dataset.yaml").write_text(content, encoding="utf-8")

    def load_model(self, status_cb=None, active_classes=None):
        """Loads YOLOv8-World and applies active_classes when provided."""
        if not YOLO_AVAILABLE:
            raise RuntimeError("pip install ultralytics")
        if status_cb: status_cb("Loading YOLOv8-World...")
        self.model = YOLOWorld("yolov8s-world.pt")
        initial = active_classes if active_classes else ["target object"]
        self.model.set_classes(initial)
        self.active_classes = list(initial)
        if status_cb: status_cb("Model ready")

    def update_classes(self, active_classes):
        """Applies new classes to the model in real time."""
        if self.model is not None and active_classes:
            self.model.set_classes(active_classes)
            self.active_classes = list(active_classes)

    def open_camera(self, cam_index=0):
        with self._cap_lock:
            if self.cap is not None:
                self.cap.release(); self.cap = None
        cap, backend = open_camera_robust(cam_index)
        with self._cap_lock:
            self.cap = cap
            self.active_backend = backend

    def read_frame(self):
        with self._cap_lock:
            if self.cap is None or not self.cap.isOpened():
                return None
            try:
                ok, frame = self.cap.read()
                return frame if (ok and frame is not None) else None
            except Exception:
                return None

    def release(self):
        with self._cap_lock:
            if self.cap is not None:
                self.cap.release(); self.cap = None

    # ── Mode 1: Capture with auto labeling (YOLOWorld) ────────────────

    # ── Mode 1: Capture with auto labeling (YOLOWorld) ────────────────
    def capture_and_label(self, split="train", required_classes=None,
                           conf_map=None, name_to_idx=None):
        """
        required_classes: classes that MUST be detected before saving.
        conf_map: {class_name: confidence} per-class confidence.
        name_to_idx: {class_name: label_index} manual indices for the YOLO .txt file.
                     If None, uses the position in active_classes.
        Returns (n_boxes, preview_rgb, detections_dict)
        """
        frame = self.read_frame()
        if frame is None:
            return 0, None, {}

        preview  = frame.copy()
        h, w     = frame.shape[:2]
        CLASS_COLORS = [
            (0,229,160),(255,100,60),(60,160,255),
            (200,60,255),(255,220,40),(60,220,200),
        ]
        active_cls = getattr(self, "active_classes", ["target object"])
        cls_to_idx = {cls: i for i, cls in enumerate(active_cls)}
        # Global minimum confidence (the lowest active per-class threshold for prediction)
        global_conf = min(conf_map.values()) if conf_map else self.conf

        all_detections = {}
        boxes_by_class = {}

        if self.model is not None:
            results = self.model.predict(frame, conf=global_conf, verbose=False)
            result  = results[0]
            if result.boxes and len(result.boxes) > 0:
                for box in result.boxes:
                    cid = int(box.cls[0])
                    if cid >= len(active_cls):
                        continue
                    cls_name = active_cls[cid]
                    box_conf = float(box.conf[0])
                    # Filter by this class-specific confidence threshold
                    cls_min_conf = (conf_map.get(cls_name, self.conf)
                                    if conf_map else self.conf)
                    if box_conf < cls_min_conf:
                        continue
                    cx, cy, bw, bh = box.xywhn[0].tolist()
                    all_detections[cls_name] = all_detections.get(cls_name, 0) + 1
                    # Use the manual index when provided; otherwise use the class position
                    label_idx = (name_to_idx.get(cls_name, cid)
                                 if name_to_idx else cls_to_idx.get(cls_name, cid))
                    line = f"{label_idx} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"
                    boxes_by_class.setdefault(cls_name, []).append(line)
                    # Dibujar siempre para visualizacion
                    color = CLASS_COLORS[label_idx % len(CLASS_COLORS)]
                    x1 = int((cx-bw/2)*w); y1 = int((cy-bh/2)*h)
                    x2 = int((cx+bw/2)*w); y2 = int((cy+bh/2)*h)
                    cv2.rectangle(preview, (x1,y1), (x2,y2), color, 2)
                    (tw,th),_ = cv2.getTextSize(cls_name, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
                    cv2.rectangle(preview, (x1,max(y1-th-6,0)), (x1+tw+4,y1), color, -1)
                    cv2.putText(preview, cls_name, (x1+2, max(y1-3,th)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,0,0), 1)

        # Check whether all required classes are present
        req = set(required_classes) if required_classes else set()
        detected_set = set(all_detections.keys())
        if req:
            should_save = req.issubset(detected_set)
        else:
            should_save = len(all_detections) > 0

        if not should_save:
            return 0, cv2.cvtColor(preview, cv2.COLOR_BGR2RGB), all_detections

        boxes_data = []
        for cls_name, lns in boxes_by_class.items():
            boxes_data.extend(lns)
            self.label_count += len(lns)

        self.frame_count += 1
        ts    = int(time.time() * 1000)
        fname = f"frame_{ts:015d}_labeled.jpg"
        cv2.imwrite(str(self.output_dir / "images" / split / fname), frame)
        cv2.imwrite(str(self.output_dir / "previews" / fname), preview)
        lbl = self.output_dir / "labels" / split / (Path(fname).stem + ".txt")
        lbl.write_text("\n".join(boxes_data), encoding="utf-8")
        return len(boxes_data), cv2.cvtColor(preview, cv2.COLOR_BGR2RGB), all_detections

    def capture_only(self, base_name="capture", counter=1):
        """
        Saves the current frame with a custom name.
        Returns (ok:bool, preview_rgb, nuevo_counter).
        Images are written to output_dir/unlabeled/
        """
        frame = self.read_frame()
        if frame is None:
            return False, None, counter

        self.capture_count += 1
        fname = f"{base_name}_{counter}.jpg"
        path  = self.output_dir / "unlabeled" / fname
        cv2.imwrite(str(path), frame)

        # Preview with text indicating that the image is not labeled
        preview = frame.copy()
        h, w    = preview.shape[:2]
        cv2.putText(preview, f"[UNLABELED]  {fname}",
                    (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100,180,255), 2)

        return True, cv2.cvtColor(preview, cv2.COLOR_BGR2RGB), counter + 1


# ══════════════════════════════════════════════════════════════════
#  GRAPHICAL USER INTERFACE
# ══════════════════════════════════════════════════════════════════
class App(tk.Tk):

    FEED_DELAY_MS = 40

    def __init__(self):
        super().__init__()
        self.title("GENERIC DATASET LABELER")
        self.configure(bg=C["bg"])
        self.geometry("1100x720")
        self.minsize(900, 600)

        self.labeler       = None
        self._live         = False
        self._capturing    = False
        self._auto_job     = None
        self._feed_job     = None
        self._status_q     = queue.Queue()
        self._frame_q      = queue.Queue(maxsize=2)
        self._cap_counter  = 1   # counter for raw capture mode

        # Camera variables
        self._out_var      = tk.StringVar(value=str(Path.home() / "generic_dataset"))
        self._cap_out_var  = tk.StringVar(value=str(Path.home() / "captures"))
        self._cam_var      = tk.StringVar(value="")
        self._cameras      = []

        # Labeling mode variables
        self._conf_var     = tk.DoubleVar(value=0.20)
        self._interval_var = tk.DoubleVar(value=2.0)
        self._split_var    = tk.StringVar(value="train")

        # Raw capture mode variables
        self._cap_name_var = tk.StringVar(value="image")
        self._cap_freq_var = tk.DoubleVar(value=1.0)   # seconds between captures

        # Active mode: "label" or "capture"
        self._mode_var     = tk.StringVar(value="label")
        self._model_loaded      = False
        self._pending_classes   = []
        self._cls_entries       = []   # {idx, idx_var, name, conf_var, row}
        self._auto_interval_ms  = 2000
        self._auto_next_t       = 0.0
        self._new_idx_var       = tk.IntVar(value=0)  # overwritten in the UI

        self._build_ui()
        self._poll_status()

    # ══════════════════════════════════════════════════════════════
    #  UI
    # ══════════════════════════════════════════════════════════════
    def _build_ui(self):
        # Top bar
        top = tk.Frame(self, bg=C["bg"], pady=10)
        top.pack(fill="x", padx=20)
        tk.Label(top, text="GENERIC DATASET LABELER",
                 font=("Courier New",13,"bold"), bg=C["bg"], fg=C["accent"]).pack(side="left")
        self._status_lbl = tk.Label(top, text="inactive", font=FONT_SM,
                                    bg=C["bg"], fg=C["muted"])
        self._status_lbl.pack(side="right")

        tk.Frame(self, bg=C["border"], height=1).pack(fill="x")

        center = tk.Frame(self, bg=C["bg"])
        center.pack(fill="both", expand=True, padx=18, pady=14)

        # Camera preview
        cam_wrap = tk.Frame(center, bg=C["panel"],
                            highlightbackground=C["border"], highlightthickness=1)
        cam_wrap.pack(side="left", fill="both", expand=True, padx=(0,14))

        btn_bar = tk.Frame(cam_wrap, bg=C["panel"], pady=8)
        btn_bar.pack(side="bottom", fill="x", padx=8)

        self._cap_btn = self._mkbtn(btn_bar, "CAPTURE", self._capture_once,
                                    C["accent"], C["bg"])
        self._cap_btn.pack(side="left", fill="x", expand=True, padx=(0,6), ipady=4)

        self._auto_btn = self._mkbtn(btn_bar, "AUTO", self._toggle_auto,
                                     C["panel"], C["accent"])
        self._auto_btn.config(highlightbackground=C["accent"], highlightthickness=1)
        self._auto_btn.pack(side="left", ipadx=16, ipady=4)

        self._cam_lbl = tk.Label(cam_wrap, bg="#000",
                                 text="NO SIGNAL\n\nConnect the camera --->",
                                 fg=C["muted"], font=FONT_LABEL)
        self._cam_lbl.pack(side="top", fill="both", expand=True)

        # Right panel
        right = tk.Frame(center, bg=C["bg"], width=290)
        right.pack(side="right", fill="y")
        right.pack_propagate(False)
        self._build_controls(right)

        tk.Frame(self, bg=C["border"], height=1).pack(fill="x")
        self._build_stats()
        self._on_mode_change()   # _mode_badge now exists

    def _build_controls(self, p):
        def sep(label):
            tk.Label(p, text=label, font=FONT_SM, bg=C["bg"],
                     fg=C["muted"]).pack(anchor="w", pady=(14,2))
            tk.Frame(p, bg=C["border"], height=1).pack(fill="x")

        # Camera
        sep("CAMERA")
        row2 = tk.Frame(p, bg=C["bg"])
        row2.pack(fill="x", pady=(4,0))
        self._cam_combo = tk.OptionMenu(row2, self._cam_var, "-- scan first --")
        self._cam_combo.config(bg=C["panel"], fg=C["text"], relief="flat",
                               activebackground=C["border"], activeforeground=C["text"],
                               font=FONT_LABEL, highlightthickness=0, bd=0)
        self._cam_combo["menu"].config(bg=C["panel"], fg=C["text"], font=FONT_SM)
        self._cam_combo.pack(side="left", fill="x", expand=True, padx=(0,4))
        self._scan_btn = self._mkbtn(row2, "SCAN", self._scan_cameras,
                                     C["panel"], C["accent"])
        self._scan_btn.pack(side="right", ipadx=4, ipady=2)
        row2b = tk.Frame(p, bg=C["bg"])
        row2b.pack(fill="x", pady=(4,0))
        self._conn_btn = self._mkbtn(row2b, "CONNECT", self._connect_camera,
                                     C["accent"], C["bg"], wide=True)
        self._conn_btn.pack(fill="x", ipady=4)

        # ── MODO ─────────────────────────────────────────────────
        sep("CAPTURE MODE")
        mode_frame = tk.Frame(p, bg=C["panel"],
                              highlightbackground=C["border"], highlightthickness=1)
        mode_frame.pack(fill="x", pady=(4,0))

        for val, title, sub in [
            ("label",   "AUTO LABELING",  "Detects with YOLO and saves labels"),
            ("capture", "RAW CAPTURE",     "Saves frames without detection"),
        ]:
            tk.Radiobutton(
                mode_frame, text=f"  {title}\n  {sub}",
                variable=self._mode_var, value=val,
                command=self._on_mode_change,
                bg=C["panel"], fg=C["text"], selectcolor=C["ok_bg"],
                activebackground=C["panel"], activeforeground=C["accent"],
                font=FONT_SM, justify="left",
            ).pack(anchor="w", padx=8, pady=(6,4))
            if val == "label":
                tk.Frame(mode_frame, bg=C["border"], height=1).pack(fill="x", padx=8)

        # ── LABELING section ────────────────────────────────────
        self._label_section = tk.Frame(p, bg=C["bg"])
        self._label_section.pack(fill="x")

        def sep_l(label):
            tk.Label(self._label_section, text=label, font=FONT_SM, bg=C["bg"],
                     fg=C["muted"]).pack(anchor="w", pady=(14,2))
            tk.Frame(self._label_section, bg=C["border"], height=1).pack(fill="x")

        sep_l("YOLO MODEL")
        self._load_btn = self._mkbtn(self._label_section, "LOAD YOLOv8-World",
                                     self._load_model, C["accent"], C["bg"], wide=True)
        self._load_btn.pack(fill="x", pady=(4,0), ipady=5)

        sep_l("MINIMUM CONFIDENCE")
        self._slider(self._label_section, self._conf_var, 0.05, 0.75, "%.2f")

        sep_l("TARGET CLASSES")
        # Table header
        hdr = tk.Frame(self._label_section, bg=C["panel2"])
        hdr.pack(fill="x", pady=(4,0))
        tk.Label(hdr, text="IDX", font=FONT_SM, bg=C["panel2"],
                 fg=C["muted"], width=4).pack(side="left", padx=(6,0))
        tk.Label(hdr, text="NAME (English)", font=FONT_SM,
                 bg=C["panel2"], fg=C["muted"]).pack(side="left", padx=6)
        tk.Label(hdr, text="CONF", font=FONT_SM, bg=C["panel2"],
                 fg=C["muted"], width=5).pack(side="right", padx=4)

        # Scrollable class list (manual idx + name + confidence)
        list_wrap2 = tk.Frame(self._label_section, bg=C["panel"],
                              highlightbackground=C["border"], highlightthickness=1)
        list_wrap2.pack(fill="x", pady=(0,0))
        cls_canvas2 = tk.Canvas(list_wrap2, bg=C["panel"],
                                highlightthickness=0, height=150)
        cls_sb2 = tk.Scrollbar(list_wrap2, orient="vertical",
                               command=cls_canvas2.yview,
                               bg=C["panel"], troughcolor=C["muted"],
                               relief="flat", width=7)
        cls_canvas2.configure(yscrollcommand=cls_sb2.set)
        cls_sb2.pack(side="right", fill="y")
        cls_canvas2.pack(side="left", fill="x", expand=True)
        self._cls_list_inner = tk.Frame(cls_canvas2, bg=C["panel"])
        cls_lwin = cls_canvas2.create_window((0,0), window=self._cls_list_inner, anchor="nw")
        self._cls_list_inner.bind("<Configure>", lambda e: cls_canvas2.configure(
            scrollregion=cls_canvas2.bbox("all")))
        cls_canvas2.bind("<Configure>", lambda e: cls_canvas2.itemconfig(
            cls_lwin, width=e.width))
        cls_canvas2.bind("<MouseWheel>",
            lambda e: cls_canvas2.yview_scroll(int(-1*(e.delta/120)), "units"))
        self._cls_empty_lbl = tk.Label(self._cls_list_inner,
            text="  Add classes below",
            font=FONT_SM, bg=C["panel"], fg=C["muted"])
        self._cls_empty_lbl.pack(anchor="w", padx=8, pady=6)

        # Input row: IDX + name + add button
        add_row = tk.Frame(self._label_section, bg=C["bg"])
        add_row.pack(fill="x", pady=(4,0))
        self._new_idx_var = tk.IntVar(value=0)
        tk.Spinbox(add_row, from_=0, to=99, textvariable=self._new_idx_var,
                   width=4, bg=C["panel"], fg=C["accent"], relief="flat",
                   font=FONT_MONO, buttonbackground=C["border"]
                   ).pack(side="left", padx=(0,4))
        self._cls_entry = tk.Entry(
            add_row, bg=C["panel"], fg=C["accent"], relief="flat",
            font=FONT_SM, insertbackground=C["accent"],
            highlightthickness=1, highlightbackground=C["border"])
        self._cls_entry.pack(side="left", fill="x", expand=True, ipady=4, padx=(0,4))
        self._cls_entry.bind("<Return>", lambda e: self._add_class())
        self._cls_entry.insert(0, "target object")
        self._mkbtn(add_row, "+ ADD", self._add_class,
                    C["accent"], C["bg"]).pack(side="right", ipadx=6, ipady=3)

        # Footer: counter + clear action
        cls_footer = tk.Frame(self._label_section, bg=C["bg"])
        cls_footer.pack(fill="x", pady=(2,0))
        self._req_lbl = tk.Label(cls_footer, text="0 class(es)",
                                 font=FONT_SM, bg=C["bg"], fg=C["muted"])
        self._req_lbl.pack(side="left")
        self._mkbtn(cls_footer, "CLEAR ALL", self._clear_all_classes,
                    C["panel"], C["muted"]).pack(side="right", ipadx=4, ipady=1)

        # Quick suggestions
        tk.Label(self._label_section, text="SUGGESTIONS:",
                 font=FONT_SM, bg=C["bg"], fg=C["muted"]).pack(anchor="w", pady=(8,2))
        sug_frame = tk.Frame(self._label_section, bg=C["bg"])
        sug_frame.pack(fill="x")
        for slabel, sclasses in [
            ("Objects",   [(0,"target object"),(1,"example object")]),
            ("People",    [(0,"person"),(1,"vehicle")]),
            ("Mixed", [(0,"target object"),(1,"person"),(2,"tool"),(3,"container")]),
        ]:
            self._mkbtn(sug_frame, slabel,
                lambda c=sclasses: self._apply_suggestion(c),
                C["panel2"], C["text"]
            ).pack(side="left", padx=(0,3), pady=2, ipadx=4, ipady=2)

        sep_l("AUTO INTERVAL (sec)")
        self._slider(self._label_section, self._interval_var, 0.5, 10.0, "%.1f")

        sep_l("OUTPUT FOLDER")
        row_lo = tk.Frame(self._label_section, bg=C["bg"])
        row_lo.pack(fill="x", pady=(4,0))
        tk.Entry(row_lo, textvariable=self._out_var, bg=C["panel"], fg=C["text"],
                 relief="flat", font=FONT_SM, insertbackground=C["accent"],
                 highlightthickness=1, highlightbackground=C["border"],
                 ).pack(side="left", fill="x", expand=True, ipady=4, padx=(0,4))
        self._mkbtn(row_lo, "...", self._browse_dir, C["panel"], C["text"]
                    ).pack(side="right", ipady=2)
        self._mkbtn(self._label_section, "OPEN FOLDER", self._open_folder,
                    C["panel"], C["text"], wide=True
                    ).pack(fill="x", pady=(4,0), ipady=3)

        sep_l("DATASET SPLIT")
        row3 = tk.Frame(self._label_section, bg=C["bg"])
        row3.pack(fill="x", pady=(4,0))
        for val, lbl in [("train","TRAIN"), ("val","VAL")]:
            tk.Radiobutton(row3, text=lbl, variable=self._split_var, value=val,
                           bg=C["bg"], fg=C["text"], selectcolor=C["panel"],
                           activebackground=C["bg"], activeforeground=C["accent"],
                           font=FONT_LABEL).pack(side="left", padx=(0,16))

        # ── RAW CAPTURE section ───────────────────────────────────────
        self._capture_section = tk.Frame(p, bg=C["bg"])
        # Not packed here; _on_mode_change controls visibility

        def sep_c(label):
            tk.Label(self._capture_section, text=label, font=FONT_SM, bg=C["bg"],
                     fg=C["muted"]).pack(anchor="w", pady=(14,2))
            tk.Frame(self._capture_section, bg=C["border"], height=1).pack(fill="x")

        sep_c("IMAGE BASE NAME")
        name_row = tk.Frame(self._capture_section, bg=C["bg"])
        name_row.pack(fill="x", pady=(4,0))
        tk.Entry(name_row, textvariable=self._cap_name_var,
                 bg=C["panel"], fg=C["accent"], relief="flat",
                 font=FONT_MONO, insertbackground=C["accent"],
                 highlightthickness=1, highlightbackground=C["border"],
                 ).pack(side="left", fill="x", expand=True, ipady=4)
        # Filename preview
        self._name_preview = tk.Label(self._capture_section,
                                      text="", font=FONT_SM,
                                      bg=C["bg"], fg=C["muted"])
        self._name_preview.pack(anchor="w", pady=(2,0))
        self._cap_name_var.trace_add("write", self._update_name_preview)
        self._update_name_preview()

        sep_c("AUTO FREQUENCY (sec)")
        self._slider(self._capture_section, self._cap_freq_var, 0.1, 10.0, "%.1f")

        sep_c("OUTPUT FOLDER")
        row_co = tk.Frame(self._capture_section, bg=C["bg"])
        row_co.pack(fill="x", pady=(4,0))
        tk.Entry(row_co, textvariable=self._cap_out_var, bg=C["panel"], fg=C["text"],
                 relief="flat", font=FONT_SM, insertbackground=C["accent"],
                 highlightthickness=1, highlightbackground=C["border"],
                 ).pack(side="left", fill="x", expand=True, ipady=4, padx=(0,4))
        self._mkbtn(row_co, "...", self._browse_cap_dir, C["panel"], C["text"]
                    ).pack(side="right", ipady=2)
        self._mkbtn(self._capture_section, "OPEN FOLDER",
                    self._open_cap_folder, C["panel"], C["text"], wide=True
                    ).pack(fill="x", pady=(4,0), ipady=3)
        tk.Label(self._capture_section,
                 text="Images are saved in: <folder>/unlabeled/",
                 font=FONT_SM, bg=C["bg"], fg=C["muted"], justify="left",
                 ).pack(anchor="w", pady=(4,0))

        # Initialize section state
        # Note: _on_mode_change() is called from _build_ui after _build_stats()

    def _update_name_preview(self, *_):
        base = self._cap_name_var.get() or "image"
        n    = self._cap_counter if hasattr(self, "_cap_counter") else 1
        self._name_preview.config(
            text=f"Example: {base}_{n}.jpg  |  {base}_{n+1}.jpg  ...")

    def _build_stats(self):
        bar = tk.Frame(self, bg=C["bg"], pady=7)
        bar.pack(fill="x", padx=20)
        self._stat_labeled = tk.Label(bar, text="LABELED  0",
                                      font=FONT_LABEL, bg=C["bg"], fg=C["muted"])
        self._stat_labeled.pack(side="left", padx=(0,20))
        self._stat_labels = tk.Label(bar, text="LABELS  0",
                                     font=FONT_LABEL, bg=C["bg"], fg=C["muted"])
        self._stat_labels.pack(side="left", padx=(0,20))
        self._stat_captured = tk.Label(bar, text="UNLABELED  0",
                                       font=FONT_LABEL, bg=C["bg"], fg=C["muted"])
        self._stat_captured.pack(side="left", padx=(0,20))
        # Visible countdown during auto capture
        self._countdown_lbl = tk.Label(bar, text="",
                                       font=FONT_LABEL, bg=C["bg"], fg=C["warn"])
        self._countdown_lbl.pack(side="left")
        self._badge = tk.Label(bar, text=" NO MODEL ", font=FONT_SM,
                               bg=C["err_bg"], fg=C["danger"], padx=6, pady=2)
        self._badge.pack(side="right")
        self._cam_badge = tk.Label(bar, text=" NO CAMERA ", font=FONT_SM,
                                   bg=C["err_bg"], fg=C["danger"], padx=6, pady=2)
        self._cam_badge.pack(side="right", padx=(0,8))
        self._mode_badge = tk.Label(bar, text=" LABELING ", font=FONT_SM,
                                    bg=C["ok_bg"], fg=C["accent"], padx=6, pady=2)
        self._mode_badge.pack(side="right", padx=(0,8))

    def _mkbtn(self, parent, text, cmd, bg, fg, wide=False):
        return tk.Button(parent, text=text, command=cmd,
                         bg=bg, fg=fg, relief="flat", cursor="hand2",
                         font=FONT_LABEL, activebackground=C["accent2"],
                         activeforeground=C["bg"], padx=0 if wide else 10)

    def _slider(self, parent, var, lo, hi, fmt):
        row = tk.Frame(parent, bg=C["bg"])
        row.pack(fill="x", pady=(4,0))
        lbl = tk.Label(row, text=fmt%var.get(), bg=C["bg"], fg=C["accent"],
                       font=FONT_MONO, width=5)
        lbl.pack(side="right")
        tk.Scale(row, variable=var, from_=lo, to=hi, orient="horizontal",
                 resolution=0.01, showvalue=False,
                 command=lambda v: lbl.config(text=fmt%float(v)),
                 bg=C["bg"], troughcolor=C["border"], highlightthickness=0,
                 activebackground=C["accent"], sliderlength=14,
                 sliderrelief="flat").pack(side="left", fill="x", expand=True)

    # ══════════════════════════════════════════════════════════════
    #  MODE CHANGE
    # ══════════════════════════════════════════════════════════════
    def _on_mode_change(self):
        mode = self._mode_var.get()
        if mode == "label":
            self._capture_section.pack_forget()
            self._label_section.pack(fill="x")
            self._cap_btn.config(text="CAPTURE")
            self._mode_badge.config(text=" LABELING ", bg=C["ok_bg"], fg=C["accent"])
            # Resetear contador al cambiar modo
            self._cap_counter = 1
        else:
            self._label_section.pack_forget()
            self._capture_section.pack(fill="x")
            self._cap_btn.config(text="CAPTURE")
            self._mode_badge.config(text=" RAW CAPTURE ", bg="#1a1a2e", fg="#6699ff")
            self._cap_counter = 1
        self._update_name_preview()
        # Stop auto mode if it was running
        if self._capturing:
            self._stop_auto()

    # ══════════════════════════════════════════════════════════════
    #  ACTIONS
    # ══════════════════════════════════════════════════════════════
    def _browse_dir(self):
        d = filedialog.askdirectory(title="Output folder (labeling)")
        if d: self._out_var.set(d)

    def _open_folder(self):
        self._open_path(self._out_var.get())

    def _browse_cap_dir(self):
        d = filedialog.askdirectory(title="Output folder (raw capture)")
        if d: self._cap_out_var.set(d)

    def _open_cap_folder(self):
        self._open_path(self._cap_out_var.get())

    def _open_path(self, path_str):
        path = Path(path_str)
        path.mkdir(parents=True, exist_ok=True)
        if sys.platform == "win32":
            os.startfile(str(path))
        elif sys.platform == "darwin":
            import subprocess; subprocess.Popen(["open", str(path)])
        else:
            import subprocess; subprocess.Popen(["xdg-open", str(path)])

    def _scan_cameras(self):
        self._scan_btn.config(state="disabled", text="Scanning...")
        self._set_status("Searching for cameras...", C["warn"])
        def _t():
            cams = list_cameras()
            self.after(0, lambda c=cams: self._on_scan_done(c))
        threading.Thread(target=_t, daemon=True).start()

    def _on_scan_done(self, cameras):
        self._cameras = cameras
        self._scan_btn.config(state="normal", text="SCAN")
        menu = self._cam_combo["menu"]
        menu.delete(0, "end")
        for idx, name in cameras:
            val = f"{idx}||{name}"
            menu.add_command(label=name, command=lambda v=val: self._cam_var.set(v))
        if cameras:
            self._cam_var.set(f"{cameras[0][0]}||{cameras[0][1]}")
            self._set_status(f"{len(cameras)} camera(s) encontrada(s)", C["accent"])
        else:
            self._set_status("No cameras detected", C["danger"])

    def _get_cam_index(self):
        val = self._cam_var.get()
        return int(val.split("||")[0]) if "||" in val else 0

    def _get_cam_name(self):
        val = self._cam_var.get()
        return val.split("||",1)[1] if "||" in val else val

    def _connect_camera(self):
        if not self._cameras and not self._cam_var.get():
            messagebox.showwarning("No cameras","Click SCAN first.")
            return
        self._stop_feed()
        self._conn_btn.config(state="disabled", text="Connecting...")
        self._set_status("Opening camera...", C["warn"])
        idx = self._get_cam_index()
        def _t():
            try:
                if self.labeler is None:
                    self.labeler = AutoLabeler(self._out_var.get(), self._conf_var.get())
                else:
                    self.labeler.conf = self._conf_var.get()
                self.labeler.open_camera(idx)
                self.after(0, self._on_camera_ok)
            except Exception as exc:
                self.after(0, lambda e=exc: self._on_camera_error(e))
        threading.Thread(target=_t, daemon=True).start()

    def _on_camera_ok(self):
        name    = self._get_cam_name()
        backend = getattr(self.labeler, "active_backend", "?")
        short   = (name[:22]+"...") if len(name)>25 else name
        self._conn_btn.config(state="normal", text="RECONNECT")
        self._cam_badge.config(text=f" {short} ", bg=C["ok_bg"], fg=C["accent"])
        self._set_status(f"Connected through {backend}", C["accent"])
        while not self._frame_q.empty():
            try: self._frame_q.get_nowait()
            except: pass
        self._live = True
        threading.Thread(target=self._frame_reader, daemon=True).start()
        self._schedule_feed()

    def _on_camera_error(self, exc):
        self._conn_btn.config(state="normal", text="CONNECT")
        self._set_status("Camera error", C["danger"])
        messagebox.showerror("Camera open error", str(exc))

    def _frame_reader(self):
        errors = 0
        while self._live:
            try:
                frame = self.labeler.read_frame() if self.labeler else None
                if frame is not None:
                    errors = 0
                    if self._frame_q.full():
                        try: self._frame_q.get_nowait()
                        except: pass
                    try: self._frame_q.put_nowait(frame)
                    except: pass
                else:
                    errors += 1
                    time.sleep(0.05 if errors>10 else 0.01)
            except Exception:
                errors += 1
                time.sleep(0.1)

    def _schedule_feed(self):
        if not self._live: return
        try:
            frame = self._frame_q.get_nowait()
            self._render_frame(frame)
        except queue.Empty:
            pass
        self._feed_job = self.after(self.FEED_DELAY_MS, self._schedule_feed)

    def _stop_feed(self):
        self._live = False
        if self._feed_job is not None:
            self.after_cancel(self._feed_job)
            self._feed_job = None

    def _render_frame(self, frame_bgr):
        try:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            cw  = self._cam_lbl.winfo_width()  or 640
            ch  = self._cam_lbl.winfo_height() or 480
            if cw < 10 or ch < 10: cw,ch = 640,480
            fh,fw = rgb.shape[:2]
            scale = min(cw/fw, ch/fh)
            nw = max(1,int(fw*scale)); nh = max(1,int(fh*scale))
            img   = Image.fromarray(rgb).resize((nw,nh), Image.LANCZOS)
            imgtk = ImageTk.PhotoImage(img)
            self._cam_lbl.config(image=imgtk, text="")
            self._cam_lbl._img = imgtk
        except Exception:
            pass

    def _load_model(self):
        if not YOLO_AVAILABLE:
            messagebox.showerror("Missing dependency","pip install ultralytics"); return
        self._load_btn.config(state="disabled", text="Loading...")
        self._set_status("Loading model...", C["warn"])
        def _t():
            try:
                if self.labeler is None:
                    self.labeler = AutoLabeler(self._out_var.get(), self._conf_var.get())
                self.labeler.load_model(status_cb=self._status_q.put)
                self.after(0, self._on_model_ok)
            except Exception as exc:
                self.after(0, lambda e=exc: self._on_model_error(e))
        threading.Thread(target=_t, daemon=True).start()

    def _on_model_ok(self):
        self._load_btn.config(state="normal", text="MODEL READY")
        self._badge.config(text=" MODEL ACTIVE ", bg=C["ok_bg"], fg=C["accent"])
        self._model_loaded = True
        if not self._cls_entries:
            # Add a default class if the list is empty
            self._add_class(idx=0, name="target object")
        else:
            self._push_classes_to_model()
        self._refresh_cls_counter()
        n = len(self._cls_entries)
        self._set_status(f"YOLOv8-World ready — {n} active class(es)", C["accent"])

    # _cls_entries: list of {"idx": int, "name": str, "conf_var": DoubleVar, "row": Frame}

    def _add_class(self, idx=None, name=None):
        """Adds a class with a manual index. If idx/name are None, reads them from the entry."""
        cls_name = (name or self._cls_entry.get()).strip()
        cls_idx  = idx if idx is not None else self._new_idx_var.get()
        if not cls_name:
            return
        # Do not duplicate class names
        if cls_name in [e["name"] for e in self._cls_entries]:
            self._cls_entry.delete(0, "end")
            self._set_status(f"'{cls_name}' already exists", C["warn"])
            return
        self._cls_entry.delete(0, "end")
        self._cls_empty_lbl.pack_forget()

        conf_var = tk.DoubleVar(value=0.25)
        conf_var.trace_add("write", lambda *_: self._push_classes_to_model())

        row = tk.Frame(self._cls_list_inner, bg=C["panel"])
        row.pack(fill="x", padx=2, pady=1)

        # Delete button
        def remove(r=row, n=cls_name):
            self._cls_entries = [e for e in self._cls_entries if e["name"] != n]
            r.destroy()
            self._refresh_cls_counter()
            self._push_classes_to_model()
            if not self._cls_entries:
                self._cls_empty_lbl.pack(anchor="w", padx=8, pady=6)
        tk.Button(row, text="x", command=remove,
                  bg=C["err_bg"], fg=C["danger"], relief="flat",
                  font=FONT_SM, cursor="hand2", padx=3
                  ).pack(side="left", padx=(2,0))

        # Index spinbox (editable at any time)
        idx_var = tk.IntVar(value=cls_idx)
        idx_var.trace_add("write", lambda *_: self._push_classes_to_model())
        tk.Spinbox(row, from_=0, to=99, textvariable=idx_var, width=4,
                   bg=C["panel2"], fg=C["warn"], relief="flat",
                   font=FONT_MONO, buttonbackground=C["border"]
                   ).pack(side="left", padx=(2,4))

        # Name
        tk.Label(row, text=cls_name, bg=C["panel"], fg=C["text"],
                 font=FONT_LABEL, anchor="w").pack(side="left", fill="x", expand=True)

        # Per-class confidence slider
        conf_lbl = tk.Label(row, text="%.2f" % conf_var.get(),
                            bg=C["panel"], fg=C["accent"], font=FONT_MONO, width=4)
        conf_lbl.pack(side="right", padx=(0,3))
        tk.Scale(row, variable=conf_var, from_=0.05, to=0.95,
                 resolution=0.01, orient="horizontal", showvalue=False,
                 command=lambda v, l=conf_lbl: l.config(text="%.2f" % float(v)),
                 bg=C["panel"], troughcolor=C["border"], highlightthickness=0,
                 activebackground=C["accent"], sliderlength=10, sliderrelief="flat",
                 length=70).pack(side="right")

        # Auto-increment idx for the next class
        self._new_idx_var.set(cls_idx + 1)
        self._cls_entries.append({"idx": cls_idx, "idx_var": idx_var,
                                   "name": cls_name, "conf_var": conf_var, "row": row})
        self._refresh_cls_counter()
        self._push_classes_to_model()

    def _clear_all_classes(self):
        for e in self._cls_entries:
            e["row"].destroy()
        self._cls_entries.clear()
        self._refresh_cls_counter()
        self._push_classes_to_model()
        self._cls_empty_lbl.pack(anchor="w", padx=8, pady=6)
        self._new_idx_var.set(0)

    def _refresh_cls_counter(self):
        n = len(self._cls_entries)
        color = C["accent"] if n > 0 and self._model_loaded else C["warn"] if n > 0 else C["muted"]
        self._req_lbl.config(text=f"{n} class(es)", fg=color)

    def _push_classes_to_model(self):
        """Builds an index-sorted class list and applies it to the model."""
        if not self._cls_entries:
            return
        # Sort by the user-defined index
        ordered = sorted(self._cls_entries, key=lambda e: e["idx_var"].get())
        classes  = [e["name"] for e in ordered]
        if self.labeler and self.labeler.model:
            self.labeler.update_classes(classes)
            self.labeler._write_yaml_indexed(
                {e["idx_var"].get(): e["name"] for e in self._cls_entries})

    def _apply_suggestion(self, classes_list):
        """classes_list: list of (idx, name)."""
        for idx, name in classes_list:
            if name not in [e["name"] for e in self._cls_entries]:
                self._new_idx_var.set(idx)
                self._add_class(idx=idx, name=name)

    def _parse_classes_from_text(self):
        """Compatibility: returns active class names sorted by index."""
        if not self._cls_entries:
            return []
        ordered = sorted(self._cls_entries, key=lambda e: e["idx_var"].get())
        return [e["name"] for e in ordered]

    def _get_required_classes(self):
        return self._parse_classes_from_text() or None

    def _apply_classes(self): pass   # no aplica en nuevo flujo
    def _select_all_classes(self): pass
    def _deselect_all_classes(self): pass

    def _on_model_error(self, exc):
        self._load_btn.config(state="normal", text="LOAD YOLOv8-World")
        self._set_status("Model load error", C["danger"])
        messagebox.showerror("Model load error", str(exc))

    # ── Single capture (manual) ────────────────────────────────────
    def _capture_once(self):
        if not self.labeler or not self._live:
            messagebox.showwarning("No camera","Connect the camera first."); return
        mode = self._mode_var.get()
        if mode == "label":
            if not self._validate_label_ready():
                return
            threading.Thread(target=self._do_label_capture, daemon=True).start()
        else:
            threading.Thread(target=self._do_raw_capture, daemon=True).start()

    def _validate_label_ready(self):
        if not self._model_loaded or not self.labeler or not self.labeler.model:
            messagebox.showwarning("No model","Load the YOLOv8-World model first.")
            return False
        if not self._parse_classes_from_text():
            messagebox.showwarning("No classes","Add at least one target class.")
            return False
        return True

    def _do_label_capture(self):
        try:
            req      = self._get_required_classes()
            conf_map = {e["name"]: e["conf_var"].get() for e in self._cls_entries}
            # Name-to-manual-index map for writing the correct label
            name_to_idx = {e["name"]: e["idx_var"].get() for e in self._cls_entries}
            self.labeler.conf = self._conf_var.get()
            n, preview, dets = self.labeler.capture_and_label(
                self._split_var.get(),
                required_classes=req,
                conf_map=conf_map,
                name_to_idx=name_to_idx)
            self.after(0, lambda: self._on_label_done(n, preview, dets))
        except Exception as exc:
            self.after(0, lambda e=exc: self._set_status(f"Error: {e}", C["danger"]))

    def _on_label_done(self, n_boxes, preview_rgb, dets=None):
        self._update_stats()
        if preview_rgb is not None:
            self._render_frame(cv2.cvtColor(preview_rgb, cv2.COLOR_RGB2BGR))
        if n_boxes > 0:
            det_str = "  ".join(f"{k}:{v}" for k,v in (dets or {}).items())
            self._set_status(f"Saved {n_boxes} bbox  [{det_str}]", C["accent"])
        else:
            if dets:
                det_str = "  ".join(f"{k}:{v}" for k,v in dets.items())
                self._set_status(f"Detected but not saved: {det_str}", C["warn"])
            else:
                self._set_status("No detection", C["danger"])

    def _do_raw_capture(self):
        try:
            # Use the dedicated raw-capture folder when defined
            cap_out = self._cap_out_var.get().strip()
            if cap_out and self.labeler:
                self.labeler.output_dir = Path(cap_out)
                (self.labeler.output_dir / "unlabeled").mkdir(parents=True, exist_ok=True)
            base = self._cap_name_var.get().strip() or "image"
            ok, preview, new_counter = self.labeler.capture_only(base, self._cap_counter)
            self.after(0, lambda: self._on_raw_done(ok, preview, new_counter))
        except Exception as exc:
            self.after(0, lambda e=exc: self._set_status(f"Error: {e}", C["danger"]))

    def _on_raw_done(self, ok, preview_rgb, new_counter):
        if ok:
            self._cap_counter = new_counter
            self._update_stats()
            self._update_name_preview()
            if preview_rgb is not None:
                self._render_frame(cv2.cvtColor(preview_rgb, cv2.COLOR_RGB2BGR))
            self._set_status(
                f"Saved: {self._cap_name_var.get()}_{new_counter-1}.jpg",
                C["accent"])
        else:
            self._set_status("Could not read frame", C["danger"])

    # ── Auto capture ──────────────────────────────────────────────
    def _toggle_auto(self):
        if not self._capturing:
            if not self.labeler or not self._live:
                messagebox.showwarning("No camera","Connect the camera first."); return
            if self._mode_var.get() == "label" and not self._validate_label_ready():
                return
            self._capturing = True
            self._auto_btn.config(text="STOP", bg=C["danger"], fg="#fff")
            self._run_auto()
        else:
            self._stop_auto()

    def _run_auto(self):
        """Triggers a capture and schedules the next cycle with a countdown."""
        if not self._capturing:
            return
        mode = self._mode_var.get()
        if mode == "label":
            threading.Thread(target=self._do_label_capture, daemon=True).start()
            self._auto_interval_ms = max(500, int(self._interval_var.get() * 1000))
        else:
            threading.Thread(target=self._do_raw_capture, daemon=True).start()
            self._auto_interval_ms = max(100, int(self._cap_freq_var.get() * 1000))
        import time as _time
        self._auto_next_t = _time.time() + self._auto_interval_ms / 1000.0
        self._auto_job = self.after(self._auto_interval_ms, self._run_auto)
        self._tick_countdown()

    def _tick_countdown(self):
        """Updates the countdown label every 100 ms."""
        if not self._capturing:
            self._countdown_lbl.config(text="")
            return
        import time as _time
        remaining = self._auto_next_t - _time.time()
        if remaining < 0:
            remaining = 0
        self._countdown_lbl.config(
            text=f"next capture: {remaining:.1f}s", fg=C["warn"])
        self.after(100, self._tick_countdown)

    def _stop_auto(self):
        self._capturing = False
        if self._auto_job:
            self.after_cancel(self._auto_job)
            self._auto_job = None
        self._countdown_lbl.config(text="")
        self._auto_btn.config(text="AUTO", bg=C["panel"], fg=C["accent"])
        self._set_status("Auto capture stopped")

    def _set_status(self, msg, color=None):
        self._status_lbl.config(text=msg, fg=color or C["muted"])

    def _update_stats(self):
        if self.labeler:
            self._stat_labeled.config(
                text=f"LABELED  {self.labeler.frame_count}", fg=C["text"])
            self._stat_labels.config(
                text=f"LABELS  {self.labeler.label_count}", fg=C["accent"])
            self._stat_captured.config(
                text=f"UNLABELED  {self.labeler.capture_count}", fg="#6699ff")

    def _poll_status(self):
        try:
            while True:
                self._set_status(self._status_q.get_nowait())
        except queue.Empty:
            pass
        self.after(150, self._poll_status)

    def on_close(self):
        self._stop_auto()
        self._stop_feed()
        if self.labeler:
            self.labeler.release()
        self.destroy()


# ══════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    app = App()
    app.protocol("WM_DELETE_WINDOW", app.on_close)
    app.mainloop()