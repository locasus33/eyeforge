#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""
Generic Detection Monitor UI — integrated camera with real-time configuration.

Copyright (C) 2026 Locasus33 Dylhan Roman
Author: Locasus33 Dylhan Roman

This program is free software: you can redistribute it and/or modify it under
 the terms of the GNU General Public License as published by the Free Software
 Foundation, either version 3 of the License, or (at your option) any later
 version.

This program is distributed in the hope that it will be useful, but WITHOUT ANY
 WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
 PARTICULAR PURPOSE. See the GNU General Public License for more details.

You should have received a copy of the GNU General Public License along with
 this program. If not, see <https://www.gnu.org/licenses/>.

Installation:
    pip install ultralytics opencv-python pillow

Usage:
    python Testing_Model_4.py
"""

import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext
import threading
import sys, io, json, time, queue, collections
from pathlib import Path
from PIL import Image, ImageTk

try:
    import cv2
    CV2_OK = True
except ImportError:
    CV2_OK = False

try:
    from ultralytics import YOLO
    YOLO_OK = True
except ImportError:
    YOLO_OK = False

# MediaPipe removed — YOLOv8n-pose is used to locate body zones
MP_OK = False   # kept for compatibility with existing UI references

# ══════════════════════════════════════════════════════════════════
#  THEME
# ══════════════════════════════════════════════════════════════════
C = {
    "bg":      "#0a0a0a",
    "panel":   "#111111",
    "panel2":  "#181818",
    "border":  "#222222",
    "accent":  "#00e5a0",
    "accent2": "#00a870",
    "danger":  "#ff4560",
    "text":    "#e0e0e0",
    "muted":   "#444444",
    "muted2":  "#2a2a2a",
    "ok_bg":   "#0d2e20",
    "err_bg":  "#2e0d14",
    "warn":    "#f5a623",
}
FONT_MONO  = ("Courier New", 10)
FONT_LABEL = ("Courier New", 9)
FONT_SM    = ("Courier New", 8)
FONT_TITLE = ("Courier New", 13, "bold")
FONT_LOG   = ("Courier New", 8)

APP_CACHE = Path.home() / ".generic_detection_monitor.json"

DEFAULT_CONFIG = {
    "person_model":         "models/yolov8n.pt",
    "pose_model":           "models/yolov8n-pose.pt",
    "target_model":            "runs/detect/train/weights/best.pt",
    "target_classes":          ["class_a", "class_b"],
    "person_conf":          0.50,
    "target_conf":             0.35,
    "camera_index":         0,
    "grace_buffer_sec":     1.5,
    "buffer_fps_samples":   10,
    "use_gpio":             False,
    "gpio_pin_red":         22,
    "gpio_pin_yellow":      27,
    "gpio_pin_green":       17,
    "show_fps":             True,
    "show_debug_info":      True,
    # Detection mode: "continuous" = every frame, "interval" = every N seconds
    "detection_mode":       "continuous",
    "detection_interval":   1.0,
    # In INTERVAL mode: how long the status light stays on after each check
    "light_duration":       3.0,
    # Seconds in RED before turning the status light off (0 = never)
    "red_timeout":          20.0,
    # Green status conditions: list of classes that MUST be present
    "green_requires":       [],
    # Mapping: target item class -> detection zone
    # Available zones: "face", "hands", "body_upper", "body_lower", "body"
    # If a class is not mapped, "body" is used (full subject crop)
    "zone_map":             {},
}

# Status-light states
ST_RED=0; ST_YELLOW=1; ST_GREEN=2
ST_COLORS_BGR  = {ST_RED:(0,0,220), ST_YELLOW:(0,200,255), ST_GREEN:(0,200,0)}
ST_COLORS_HEX  = {ST_RED:"#ff4560", ST_YELLOW:"#f5a623",   ST_GREEN:"#00e5a0"}
ST_LABELS      = {ST_RED:"Missing items / No subject",
                  ST_YELLOW:"Partial match",
                  ST_GREEN:"Complete match"}


# ══════════════════════════════════════════════════════════════════
#  PERSISTENCE
# ══════════════════════════════════════════════════════════════════
def load_cache():
    try:
        if APP_CACHE.exists():
            return json.loads(APP_CACHE.read_text(encoding="utf-8"))
    except Exception:
        pass
    return {}

def save_cache(data):
    try:
        APP_CACHE.write_text(json.dumps(data, indent=2), encoding="utf-8")
    except Exception:
        pass


# ══════════════════════════════════════════════════════════════════
#  LOG REDIRECTOR
# ══════════════════════════════════════════════════════════════════
class LogRedirector(io.TextIOBase):
    def __init__(self, widget, tag="normal"):
        self._w = widget; self._tag = tag
    def write(self, text):
        if text: self._w.after(0, self._append, text)
        return len(text)
    def _append(self, text):
        self._w.config(state="normal")
        self._w.insert("end", text, self._tag)
        self._w.see("end")
        self._w.config(state="disabled")
    def flush(self): pass


# ══════════════════════════════════════════════════════════════════
#  COLLAPSIBLE
# ══════════════════════════════════════════════════════════════════
class Collapsible(tk.Frame):
    def __init__(self, parent, title, start_open=False, **kw):
        super().__init__(parent, bg=C["bg"], **kw)
        self._open = start_open
        hdr = tk.Frame(self, bg=C["panel2"],
                       highlightbackground=C["border"], highlightthickness=1)
        hdr.pack(fill="x")
        self._arr = tk.Label(hdr, text="▼" if start_open else "▶",
                             bg=C["panel2"], fg=C["accent"], font=FONT_SM, width=2)
        self._arr.pack(side="left", padx=(6,0))
        tk.Label(hdr, text=title, bg=C["panel2"], fg=C["text"],
                 font=FONT_SM).pack(side="left", padx=4, pady=5)
        hdr.bind("<Button-1>", lambda e: self.toggle())
        self._arr.bind("<Button-1>", lambda e: self.toggle())
        self.body = tk.Frame(self, bg=C["bg"])
        if start_open: self.body.pack(fill="x", pady=(2,0))

    def toggle(self):
        if self._open:
            self.body.pack_forget(); self._arr.config(text="▶"); self._open=False
        else:
            self.body.pack(fill="x", pady=(2,0)); self._arr.config(text="▼"); self._open=True


# ══════════════════════════════════════════════════════════════════
#  DETECTION ENGINE (runs in a thread, no cv2.imshow)
# ══════════════════════════════════════════════════════════════════
class DetectionEngine:
    """
    Detection loop en separate thread.
    - Reads frames from the camera
    - Runs YOLO on them
    - Draws the overlay directly on numpy arrays
    - Puts the annotated frame en frame_q para que la UI lo muestre
    - Lee cfg_q para aplicar cambios de real-time configuration
    """

    def __init__(self, cfg: dict, frame_q: queue.Queue,
                 state_q: queue.Queue, log_q: queue.Queue):
        self._cfg     = dict(cfg)
        self._frame_q = frame_q   # frames BGR anotados -> UI
        self._state_q = state_q   # (state_int, message, fps) -> UI
        self._log_q   = log_q     # (text, tag) -> log widget
        self._stop    = threading.Event()
        self._reload  = threading.Event()   # signal para recargar modelos
        self._new_cfg = None                # pending new configuration

    def update_config(self, new_cfg: dict):
        """Called from the UI — applies changes in real time."""
        self._new_cfg = dict(new_cfg)
        self._reload.set()

    def stop(self):
        self._stop.set()

    def _log(self, text, tag="normal"):
        self._log_q.put((text, tag))

    # ── bucle principal ───────────────────────────────────────────
    # ── bucle principal ───────────────────────────────────────────
    # ── bucle principal ───────────────────────────────────────────
    def run(self):
        """
        Thread A (this one): detection + annotation + state.
        Thread B (_capture_loop): only cap.read() -> raw_q.
        Thread C (external UI): consumes frame_q and state_q.
        """

        # ── StateBuffer ───────────────────────────────────────────
        class StateBuffer:
            def __init__(self, grace, samples):
                self.grace = grace
                self.hist  = collections.deque(maxlen=samples)
                self.confirmed = ST_RED
                self.t = time.time()
                self._pend = ST_RED

            def update(self, raw):
                self.hist.append(raw)
                dom = collections.Counter(self.hist).most_common(1)[0][0]
                now = time.time()
                if dom != self.confirmed:
                    if dom != self._pend:
                        self._pend = dom
                        self.t = now
                    elif now - self.t >= self.grace:
                        self.confirmed = dom
                        self._pend = dom
                        self.t = now
                else:
                    self._pend = dom
                    self.t = now
                return self.confirmed

            def stability(self):
                if not self.hist:
                    return 0.0
                return collections.Counter(self.hist)[self.confirmed] / len(self.hist) * 100

        ST_OFF = -1   # status light fully off

        # Load models
        person_model, pose_model, target_model = self._load_models()
        if person_model is None:
            return

        # Leer classes reales del target item model
        if target_model is not None:
            try:
                model_classes = list(target_model.names.values())
            except Exception:
                model_classes = list(self._cfg.get("target_classes", []))
        else:
            model_classes = list(self._cfg.get("target_classes", []))

        # Open camera
        cap = self._open_camera(self._cfg["camera_index"])
        if cap is None:
            return

        # Internal queue Thread B -> Thread A
        raw_q   = queue.Queue(maxsize=2)
        cap_ref = [cap]

        def _capture_loop():
            """Thread B: only reads frames, nothing else."""
            while not self._stop.is_set():
                try:
                    ret, f = cap_ref[0].read()
                    if not ret or f is None:
                        time.sleep(0.01)
                        continue
                    if raw_q.full():
                        try:
                            raw_q.get_nowait()
                        except Exception:
                            pass
                    raw_q.put_nowait(f)
                except Exception:
                    time.sleep(0.01)

        threading.Thread(target=_capture_loop, daemon=True).start()

        # Estado inicial
        buf               = StateBuffer(
                                self._cfg["grace_buffer_sec"],
                                self._cfg["buffer_fps_samples"])
        target_cls           = list(self._cfg.get("target_classes", []))
        green_req         = list(self._cfg.get("green_requires", []))
        zone_map          = dict(self._cfg.get("zone_map", {}))

        # pose_model ya cargado — no se necesita init adicional
        if pose_model is not None:
            self._log("  Pose-skeleton zones enabled.\n", "ok")
        else:
            self._log("  No pose model — using geometric zone estimation.\n", "warn")
        fps_c             = 0
        fps_t             = time.time()
        cur_fps           = 0.0
        prev_state        = -1
        last_annot_frame  = None
        light_on_until    = 0.0
        red_since         = None
        red_timeout_logged= False
        next_check_at     = 0.0   # LOCAL (not self), timestamp of the next check

        self._log("  Monitor active. Separate capture thread.\n\n", "ok")

        while not self._stop.is_set():

            # ── Aplicar real-time configuration ─────────────────────
            if self._reload.is_set():
                self._reload.clear()
                new = self._new_cfg
                if new:
                    self._cfg["person_conf"]        = new.get("person_conf", self._cfg["person_conf"])
                    self._cfg["target_conf"]            = new.get("target_conf", self._cfg["target_conf"])
                    self._cfg["grace_buffer_sec"]    = new.get("grace_buffer_sec", self._cfg["grace_buffer_sec"])
                    self._cfg["buffer_fps_samples"]  = new.get("buffer_fps_samples", self._cfg["buffer_fps_samples"])
                    self._cfg["show_fps"]            = new.get("show_fps", True)
                    self._cfg["show_debug_info"]     = new.get("show_debug_info", True)
                    self._cfg["detection_mode"]      = new.get("detection_mode", "continuous")
                    self._cfg["detection_interval"]  = new.get("detection_interval", 1.0)
                    self._cfg["light_duration"]      = new.get("light_duration", 3.0)
                    self._cfg["red_timeout"]         = new.get("red_timeout", 20.0)
                    target_cls   = list(new.get("target_classes", target_cls))
                    green_req = list(new.get("green_requires", []))
                    zone_map  = dict(new.get("zone_map", {}))
                    buf.grace = self._cfg["grace_buffer_sec"]

                    # Reload the pose model if the path changed
                    if new.get("pose_model") and new["pose_model"] != self._cfg.get("pose_model"):
                        self._cfg["pose_model"] = new["pose_model"]
                        pp2 = Path(new["pose_model"])
                        if pp2.exists():
                            try:
                                pose_model = YOLO(str(pp2))
                                self._log("  Pose model reloaded.\n", "ok")
                            except Exception as exc:
                                self._log(f"  Error pose: {exc}\n", "err")

                    # Recargar target item model si cambio la ruta
                    if new.get("target_model") and new["target_model"] != self._cfg.get("target_model"):
                        self._cfg["target_model"] = new["target_model"]
                        self._log("  Reloading target item model...\n", "warn")
                        try:
                            ep = Path(new["target_model"])
                            if ep.exists():
                                target_model = YOLO(str(ep))
                                model_classes = list(target_model.names.values())
                                self._log("  Target item model recargado.\n", "ok")
                            else:
                                target_model = None
                                self._log("  Target item path not found.\n", "err")
                        except Exception as exc:
                            self._log(f"  Error Target items: {exc}\n", "err")

                    # Reload the subject model if the path changed
                    if new.get("person_model") and new["person_model"] != self._cfg.get("person_model"):
                        self._cfg["person_model"] = new["person_model"]
                        self._log("  Reloading subject model...\n", "warn")
                        try:
                            person_model = YOLO(new["person_model"])
                            self._log("  Subject model reloaded.\n", "ok")
                        except Exception as exc:
                            self._log(f"  Subject error: {exc}\n", "err")

                    # Reopen camera if the index changed
                    if new.get("camera_index") is not None and new["camera_index"] != self._cfg.get("camera_index"):
                        self._cfg["camera_index"] = new["camera_index"]
                        self._log(f"  Reopening camera {new['camera_index']}...\n", "warn")
                        new_cap = self._open_camera(new["camera_index"])
                        if new_cap is None:
                            self._log("  Could not open the new camera.\n", "err")
                            break
                        old_cap = cap_ref[0]
                        cap_ref[0] = new_cap
                        time.sleep(0.1)   # dar tiempo a Thread B de cambiar al nuevo cap
                        old_cap.release()

            # ── Read frame from Thread B ────────────────────────────
            try:
                frame = raw_q.get(timeout=0.1)
            except queue.Empty:
                continue

            h, w = frame.shape[:2]
            now  = time.time()

            # Leer parametros actuales de config
            det_mode     = self._cfg.get("detection_mode", "continuous")
            det_interval = float(self._cfg.get("detection_interval", 1.0))
            light_dur    = float(self._cfg.get("light_duration", 3.0))
            red_timeout  = float(self._cfg.get("red_timeout", 20.0))

            # ── INTERVAL MODE: skip until the next detection time ────────
            if det_mode == "interval" and now < next_check_at:
                if last_annot_frame is not None:
                    disp   = last_annot_frame.copy()
                    dh, dw = disp.shape[:2]

                    # State to show now (the light may expire)
                    d_state = buf.confirmed
                    if light_dur > 0 and now > light_on_until:
                        d_state = ST_OFF
                    if (red_timeout > 0 and red_since is not None
                            and (now - red_since) >= red_timeout):
                        d_state = ST_OFF

                    # Redibujar status light con d_state
                    px2 = dw - 130; py2 = 8
                    ov_s = disp.copy()
                    cv2.rectangle(ov_s, (px2-8,py2), (px2+122,py2+190), (15,15,15), -1)
                    cv2.addWeighted(ov_s, 0.7, disp, 0.3, 0, disp)
                    for i2, sc2 in enumerate([ST_COLORS_BGR[ST_RED],
                                              ST_COLORS_BGR[ST_YELLOW],
                                              ST_COLORS_BGR[ST_GREEN]]):
                        cy3 = py2 + 38 + i2 * 50
                        cv2.circle(disp, (px2+57, cy3), 18, (35,35,35), -1)
                        if d_state != ST_OFF and d_state == i2:
                            cv2.circle(disp, (px2+57, cy3), 18, sc2, -1)
                            bright2 = tuple(min(255, c+80) for c in sc2)
                            cv2.circle(disp, (px2+50, cy3-6), 5, bright2, -1)

                    # Redibujar barra inferior
                    bh2 = 52; by3 = dh - bh2
                    ov_b = disp.copy()
                    cv2.rectangle(ov_b, (0,by3), (dw,dh), (8,8,8), -1)
                    cv2.addWeighted(ov_b, 0.78, disp, 0.22, 0, disp)
                    remaining = max(0.0, next_check_at - now)
                    if d_state != ST_OFF:
                        cbgr = ST_COLORS_BGR[d_state]
                        cv2.rectangle(disp, (0,by3), (dw,by3+4), cbgr, -1)
                        cv2.putText(disp, ST_LABELS[d_state],
                                    (12, by3+26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, cbgr, 2)
                    else:
                        cv2.putText(disp, "-- LIGHT OFF --",
                                    (12, by3+26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (55,55,55), 1)
                    cv2.putText(disp, f"next check: {remaining:.1f}s",
                                (12, by3+46), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (90,90,90), 1)

                    # Pasar a UI
                    if self._frame_q.full():
                        try: self._frame_q.get_nowait()
                        except Exception: pass
                    try: self._frame_q.put_nowait(disp)
                    except Exception: pass
                    ui_st = d_state if d_state != ST_OFF else ST_RED
                    self._state_q.put((ui_st, "Waiting for next check...", cur_fps, buf.stability()))
                continue   # <-- no detectar este frame

            # ── DETECTION DE PERSONAS ─────────────────────────────
            try:
                p_res = person_model(frame,
                                     conf=self._cfg["person_conf"],
                                     classes=[0],
                                     verbose=False)
            except Exception as exc:
                self._log(f"  Subject detection error: {exc}\n", "err")
                time.sleep(0.05)
                continue

            persons = []
            for r in p_res:
                for box in r.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                    persons.append({
                        "bbox": (x1, y1, x2, y2),
                        "area": (x2-x1) * (y2-y1),
                        "conf": float(box.conf[0]),
                    })

            closest = max(persons, key=lambda p: p["area"]) if persons else None

            # ── TARGET ITEM DETECTION WITH ZONES ───────────────────────────
            tiene_map = {cls: False for cls in model_classes}
            target_dets  = []
            message   = "No subject"

            if closest and target_model:
                px1, py1, px2, py2 = closest["bbox"]
                pw, ph = px2-px1, py2-py1

                # ── Calculate zones using YOLOv8n-pose (skeleton) ─
                #
                # COCO 17 keypoints:
                #  0=nose  1=left_eye  2=right_eye  3=left_ear  4=right_ear
                #  5=left_shoulder  6=right_shoulder  7=left_elbow  8=right_elbow
                #  9=left_wrist  10=right_wrist  11=left_hip  12=right_hip
                #  13=left_knee  14=right_knee  15=left_ankle  16=right_ankle
                #
                # POSE is detected on the full frame — keypoints
                # already come in absolute frame coordinates.
                # The result is filtered to keep the closest subject
                # (same criterion as person_model: largest area).

                zones = {}

                # Body zone: full body crop (+15% margin)
                mx = int(pw * 0.15); my = int(ph * 0.15)
                body_x1 = max(0, px1-mx); body_y1 = max(0, py1-my)
                body_x2 = min(w, px2+mx); body_y2 = min(h, py2+my)
                zones["body"] = [(body_x1, body_y1, body_x2, body_y2)]

                # Zona body_upper / body_lower (geometrica, no pose)
                body_mid = py1 + ph // 2
                zones["body_upper"] = [(body_x1, body_y1,
                                        body_x2, body_mid + int(ph*0.1))]
                zones["body_lower"] = [(body_x1, body_mid - int(ph*0.1),
                                        body_x2, body_y2)]

                if pose_model is not None:
                    try:
                        pose_res = pose_model(frame,
                                             conf=self._cfg["person_conf"],
                                             verbose=False)

                        # ── Find keypoints for the closest subject ──
                        # Criterion: highest IOU with the person_model bounding box
                        best_kps      = None
                        best_kp_conf  = None
                        best_iou      = 0.0
                        best_pr_idx   = 0
                        best_ki       = 0

                        for pri, pr in enumerate(pose_res):
                            if pr.keypoints is None or pr.boxes is None:
                                continue
                            for ki in range(len(pr.boxes)):
                                bx1,by1,bx2,by2 = map(int,
                                    pr.boxes.xyxy[ki].cpu().numpy())
                                ix1=max(px1,bx1); iy1=max(py1,by1)
                                ix2=min(px2,bx2); iy2=min(py2,by2)
                                inter = max(0,ix2-ix1)*max(0,iy2-iy1)
                                union = ((px2-px1)*(py2-py1) +
                                         (bx2-bx1)*(by2-by1) - inter)
                                iou = inter/union if union > 0 else 0
                                if iou > best_iou:
                                    best_iou    = iou
                                    best_kps    = pr.keypoints.xy[ki].cpu().numpy()
                                    best_pr_idx = pri
                                    best_ki     = ki

                        # Extract confidences from the selected keypoints
                        if best_kps is not None and best_iou > 0.1:
                            try:
                                kc = pose_res[best_pr_idx].keypoints.conf
                                best_kp_conf = (kc[best_ki].cpu().numpy()
                                                if kc is not None else None)
                            except Exception:
                                best_kp_conf = None

                            # ── Padding proportional to subject size ──
                            # Base: 10% of the subject bbox height
                            # This scales correctly with camera distance
                            base_pad = max(20, int(ph * 0.10))

                            def kp_valid(idx):
                                x, y = best_kps[idx]
                                if x < 1 and y < 1:
                                    return False
                                if best_kp_conf is not None:
                                    if best_kp_conf[idx] < 0.25:
                                        return False
                                return True

                            def kp_box(indices, pad_factor=1.0):
                                """
                                BBox in FULL FRAME coordinates around
                                the selected keypoints.
                                pad_factor scales the base padding.
                                Guarantees a minimum 80x80 px size so
                                que el target item model tenga suficiente contexto.
                                """
                                pts = [best_kps[i] for i in indices
                                       if kp_valid(i)]
                                if not pts:
                                    return None
                                pad  = max(30, int(base_pad * pad_factor))
                                xs   = [p[0] for p in pts]
                                ys   = [p[1] for p in pts]
                                rx1  = max(0,   int(min(xs)) - pad)
                                ry1  = max(0,   int(min(ys)) - pad)
                                rx2  = min(w-1, int(max(xs)) + pad)
                                ry2  = min(h-1, int(max(ys)) + pad)
                                # Guarantee a minimum 80 px size for target item detection
                                if rx2-rx1 < 80:
                                    cx = (rx1+rx2)//2
                                    rx1 = max(0,   cx-40)
                                    rx2 = min(w-1, cx+40)
                                if ry2-ry1 < 80:
                                    cy = (ry1+ry2)//2
                                    ry1 = max(0,   cy-40)
                                    ry2 = min(h-1, cy+40)
                                return (rx1, ry1, rx2, ry2)

                            # FACE: nose + ojos + orejas (KP 0-4)
                            # pad_factor=1.5 to capture items near the edges
                            face_box = kp_box([0,1,2,3,4], pad_factor=1.5)
                            if face_box:
                                zones["face"] = [face_box]

                            # HANDS: left wrist (KP 9) + left elbow (KP 7)
                            #        right wrist (KP 10) + right elbow (KP 8)
                            #
                            # The wrist is the lowest keypoint of the visible arm.
                            # The hand/item may extend BEYOND the wrist
                            # in the wrist-to-fingers direction.
                            # To capture it correctly:
                            #   - Estimate the arm direction using elbow-to-wrist
                            #   - Extend the crop in that direction by an extra 1.5x
                            #   - Asymmetric crop: less toward the elbow, more toward fingers
                            hand_boxes = []
                            for wrist_idx, elbow_idx in [(9,7), (10,8)]:
                                if not kp_valid(wrist_idx):
                                    continue
                                wx, wy = best_kps[wrist_idx]
                                pad_base = max(40, int(base_pad * 1.5))

                                if kp_valid(elbow_idx):
                                    # Elbow known: estimate where the fingers are
                                    ex, ey = best_kps[elbow_idx]
                                    # Elbow-to-wrist vector toward the fingers
                                    dx = wx - ex
                                    dy = wy - ey
                                    length = max(1, (dx**2 + dy**2)**0.5)
                                    # Extend 1.5x beyond the wrist
                                    finger_x = wx + dx/length * pad_base * 1.5
                                    finger_y = wy + dy/length * pad_base * 1.5
                                    # BBox that includes wrist + finger area
                                    all_x = [wx, finger_x]
                                    all_y = [wy, finger_y]
                                    hx1 = max(0,   int(min(all_x)) - pad_base)
                                    hy1 = max(0,   int(min(all_y)) - pad_base)
                                    hx2 = min(w-1, int(max(all_x)) + pad_base)
                                    hy2 = min(h-1, int(max(all_y)) + pad_base)
                                else:
                                    # No elbow: large symmetric crop around wrist
                                    hx1 = max(0,   int(wx) - pad_base*2)
                                    hy1 = max(0,   int(wy) - pad_base)
                                    hx2 = min(w-1, int(wx) + pad_base*2)
                                    hy2 = min(h-1, int(wy) + pad_base*2)

                                # Garantizar minimo 120px para el target item model
                                if hx2-hx1 < 120:
                                    cx2=(hx1+hx2)//2
                                    hx1=max(0,cx2-60); hx2=min(w-1,cx2+60)
                                if hy2-hy1 < 120:
                                    cy2=(hy1+hy2)//2
                                    hy1=max(0,cy2-60); hy2=min(h-1,cy2+60)
                                hand_boxes.append((hx1, hy1, hx2, hy2))

                            if hand_boxes:
                                zones["hands"] = hand_boxes

                            # TORSO: hombros + caderas (KP 5,6,11,12)
                            torso_box = kp_box([5,6,11,12], pad_factor=0.8)
                            if torso_box:
                                zones["body_upper"] = [torso_box]

                            # FEET/ANKLES (KP 15,16)
                            feet_box = kp_box([15,16], pad_factor=1.2)
                            if feet_box:
                                zones["body_lower"] = [feet_box]

                    except Exception as exc:
                        self._log(f"  Error pose: {exc}\n", "err")

                # Geometric fallbacks if pose did not detect the zone
                if "face" not in zones:
                    zones["face"] = [(body_x1, body_y1,
                                      body_x2, body_y1 + ph//3)]
                if "hands" not in zones:
                    zones["hands"] = [(body_x1, body_y2 - ph//3,
                                       body_x2, body_y2)]

                # ── Group target item classes by zone ──────────────────────
                # Build: {zone: [cls_name, ...]}
                zone_to_classes = {}
                for cls_name in model_classes:
                    z = zone_map.get(cls_name, "body")  # default: full body
                    zone_to_classes.setdefault(z, []).append(cls_name)

                # ── Detect target items in each zone ──────────────────────
                for zone_name, cls_list in zone_to_classes.items():
                    crop_regions = zones.get(zone_name, zones["body"])
                    for (zx1, zy1, zx2, zy2) in crop_regions:
                        if zx2 <= zx1 or zy2 <= zy1:
                            continue
                        crop = frame[zy1:zy2, zx1:zx2]
                        if crop.size == 0 or crop.shape[0] < 32 or crop.shape[1] < 32:
                            continue
                        # Redimensionar a 320px minimo para que el target item model
                        # tenga suficiente resolucion (fue entrenado a 640)
                        ch_c, cw_c = crop.shape[:2]
                        if ch_c < 160 or cw_c < 160:
                            scale_up = max(160/ch_c, 160/cw_c)
                            crop = cv2.resize(crop,
                                (max(1,int(cw_c*scale_up)),
                                 max(1,int(ch_c*scale_up))),
                                interpolation=cv2.INTER_LINEAR)
                        try:
                            e_res = target_model(crop,
                                              conf=self._cfg["target_conf"],
                                              verbose=False)
                            for r in e_res:
                                for box in r.boxes:
                                    cid = int(box.cls[0])
                                    if cid >= len(model_classes):
                                        continue
                                    cls_name = model_classes[cid]
                                    if cls_name not in cls_list:
                                        continue  # this class does not belong to this zone
                                    bx1, by1, bx2, by2 = map(int, box.xyxy[0].cpu().numpy())
                                    target_dets.append({
                                        "class": cls_name,
                                        "conf":  float(box.conf[0]),
                                        "bbox":  (zx1+bx1, zy1+by1, zx1+bx2, zy1+by2),
                                        "cid":   cid,
                                        "zone":  zone_name,
                                    })
                                    tiene_map[cls_name] = True
                        except Exception as exc:
                            self._log(f"  Target item zone error {zone_name}: {exc}\n", "err")

                # ── Draw active zone outlines (debug) ────
                if self._cfg.get("show_debug_info"):
                    zone_colors = {
                        "face":        (180,220,255),
                        "hands":       (255,200,120),
                        "body_upper":  (180,255,180),
                        "body_lower":  (255,180,255),
                        "body":        (160,160,160),
                    }
                    drawn = set()
                    for zone_name in zone_to_classes:
                        if zone_name in drawn: continue
                        drawn.add(zone_name)
                        zc = zone_colors.get(zone_name, (160,160,160))
                        for (zx1,zy1,zx2,zy2) in zones.get(zone_name, []):
                            cv2.rectangle(frame,(zx1,zy1),(zx2,zy2),zc,1)
                            cv2.putText(frame, zone_name, (zx1+2, zy1+12),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, zc, 1)

                # Determine classes required for green status
                req_classes    = green_req if green_req else model_classes
                detected_names = {cls for cls, ok in tiene_map.items() if ok}
                falta_req      = [c for c in req_classes if c not in detected_names]
                req_ok         = len(falta_req) == 0 and len(req_classes) > 0
                any_ok         = len(detected_names) > 0

                # Message based on REAL model class names
                if req_ok:
                    message = "Complete match"
                elif any_ok:
                    message = "Missing: " + ", ".join(falta_req)
                else:
                    message = "No target itemss detected"

            elif closest:
                detected_names = set()
                req_ok  = False
                any_ok  = False
                message = "No target items model loaded"
            else:
                detected_names = set()
                req_ok  = False
                any_ok  = False
                # Mensaje "No subject" usa nombre descriptivo, no hardcodeado
                message = "No subject detectada"

            # ── CALCULATE RAW STATE ───────────────────────────────
            if not persons:
                raw = ST_RED
            elif req_ok:
                raw = ST_GREEN
            elif any_ok:
                raw = ST_YELLOW
            else:
                raw = ST_RED

            confirmed = buf.update(raw)
            stab      = buf.stability()
            now2      = time.time()

            # ── RED TIME TRACKING ───────────────────────────
            if confirmed == ST_RED:
                if red_since is None:
                    red_since = now2
                    red_timeout_logged = False
            else:
                red_since = None
                red_timeout_logged = False

            # ── CALCULATE display_state ────────────────────────────
            timed_out = (red_timeout > 0
                         and red_since is not None
                         and (now2 - red_since) >= red_timeout)
            if timed_out:
                display_state = ST_OFF
                if not red_timeout_logged:
                    red_timeout_logged = True
                    self._log(
                        f"  Light turned off: {int(now2-red_since)}s en RED\n", "warn")
            else:
                display_state = confirmed

            # En modo intervalo: respetar light_on_until
            if det_mode == "interval" and display_state != ST_OFF:
                if light_dur > 0 and now2 > light_on_until:
                    display_state = ST_OFF

            # ── INTERVAL MODE: schedule next check ─────────
            if det_mode == "interval":
                if display_state == ST_GREEN:
                    # Green status for light_dur, then run the next check
                    light_on_until = now2 + light_dur
                    next_check_at  = now2 + light_dur
                else:
                    # Red/yellow/off status for det_interval, then run the next check
                    light_on_until = now2 + det_interval
                    next_check_at  = now2 + det_interval

            # ── LOG STATE CHANGES ─────────────────────────────
            if confirmed != prev_state:
                prev_state = confirmed
                tag = ("ok" if confirmed == ST_GREEN
                       else "warn" if confirmed == ST_YELLOW else "err")
                self._log(f"  [{ST_LABELS[confirmed]}]  {message}\n", tag)

            # ── GPIO ──────────────────────────────────────────────
            # ST_OFF = all pins LOW (not even red)
            if self._cfg.get("use_gpio", False):
                try:
                    import RPi.GPIO as GPIO
                    for pin, active in [
                        (self._cfg.get("gpio_pin_red",   22), display_state == ST_RED),
                        (self._cfg.get("gpio_pin_yellow",27), display_state == ST_YELLOW),
                        (self._cfg.get("gpio_pin_green", 17), display_state == ST_GREEN),
                    ]:
                        GPIO.output(pin, GPIO.HIGH if active else GPIO.LOW)
                except Exception:
                    pass

            # ── DRAW OVERLAY ───────────────────────────────────
            color_bgr = ST_COLORS_BGR.get(display_state, (50, 50, 50))

            # Secondary subjects (gris)
            for per in persons:
                if closest and per["bbox"] == closest["bbox"]:
                    continue
                cv2.rectangle(frame, per["bbox"][:2], per["bbox"][2:], (160,160,160), 1)

            # Main subject
            if closest:
                x1, y1, x2, y2 = closest["bbox"]
                cv2.rectangle(frame, (x1,y1), (x2,y2), color_bgr, 3)
                (tw, th), _ = cv2.getTextSize("SUBJECT", cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(frame, (x1, y1-th-10), (x1+tw+8, y1), color_bgr, -1)
                cv2.putText(frame, "SUBJECT", (x1+4, y1-4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 2)

            # Detectiones target item con nombres reales
            TARGET_COLORS = [(255,220,0), (0,220,255), (180,100,255), (100,255,150)]
            for d in target_dets:
                ex1, ey1, ex2, ey2 = d["bbox"]
                ec = TARGET_COLORS[d["cid"] % len(TARGET_COLORS)]
                cv2.rectangle(frame, (ex1,ey1), (ex2,ey2), ec, 2)
                cv2.putText(frame, f"{d['class']} {d['conf']:.2f}",
                            (ex1, max(ey1-6, 14)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, ec, 1)

            # Traffic-light indicator in the top-right corner
            px = w - 130; py = 8
            ov = frame.copy()
            cv2.rectangle(ov, (px-8,py), (px+122,py+190), (15,15,15), -1)
            cv2.addWeighted(ov, 0.7, frame, 0.3, 0, frame)
            for i, sc in enumerate([ST_COLORS_BGR[ST_RED],
                                     ST_COLORS_BGR[ST_YELLOW],
                                     ST_COLORS_BGR[ST_GREEN]]):
                cy2 = py + 38 + i * 50
                cv2.circle(frame, (px+57, cy2), 18, (35,35,35), -1)
                if display_state != ST_OFF and display_state == i:
                    cv2.circle(frame, (px+57, cy2), 18, sc, -1)
                    bright = tuple(min(255, c+80) for c in sc)
                    cv2.circle(frame, (px+50, cy2-6), 5, bright, -1)

            # Bottom status bar
            bh = 52; by2 = h - bh
            ov2 = frame.copy()
            cv2.rectangle(ov2, (0,by2), (w,h), (8,8,8), -1)
            cv2.addWeighted(ov2, 0.78, frame, 0.22, 0, frame)
            if display_state != ST_OFF:
                cv2.rectangle(frame, (0,by2), (w,by2+4), color_bgr, -1)
                cv2.putText(frame, ST_LABELS[confirmed],
                            (12, by2+26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color_bgr, 2)
            else:
                cv2.putText(frame, "-- LIGHT OFF --",
                            (12, by2+26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (55,55,55), 1)
                if red_since is not None:
                    secs_red = int(now2 - red_since)
                    cv2.putText(frame, f"RED {secs_red}s",
                                (12, by2+46), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (70,70,70), 1)
            # Message below (only if the light is not off, to avoid overwriting the counter)
            if display_state != ST_OFF or not red_since:
                cv2.putText(frame, message,
                            (12, by2+46), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (170,170,170), 1)
            if self._cfg.get("show_fps") and cur_fps > 0:
                cv2.putText(frame, f"FPS:{cur_fps:.1f} Estab:{stab:.0f}%",
                            (w-220, by2+26), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (120,120,120), 1)
            if self._cfg.get("show_debug_info"):
                if raw != confirmed:
                    cv2.putText(frame, ">> cambiando...",
                                (w-180, by2+46), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180,180,50), 1)
                if det_mode == "interval":
                    age = now2 - (next_check_at - det_interval
                                  if display_state != ST_GREEN
                                  else next_check_at - light_dur)
                    age = max(0.0, age)
                    cv2.putText(frame, f"check age: {age:.1f}s",
                                (w-260, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100,100,100), 1)

            # Send annotated frame to the UI
            last_annot_frame = frame.copy()
            if self._frame_q.full():
                try: self._frame_q.get_nowait()
                except Exception: pass
            try: self._frame_q.put_nowait(frame.copy())
            except Exception: pass
            ui_state = display_state if display_state != ST_OFF else ST_RED
            self._state_q.put((ui_state, message, cur_fps, stab))

            # FPS
            fps_c += 1
            if time.time() - fps_t >= 1.0:
                cur_fps = fps_c / (time.time() - fps_t)
                fps_c = 0
                fps_t = time.time()

        cap_ref[0].release()

    def _load_models(self):
        # ── Subject model ────────────────────────────────────
        self._log("  Loading subject model...\n", "info")
        try:
            pm = YOLO(self._cfg["person_model"])
            try:
                p_classes = list(pm.names.values())
                self._log(f"  Subjects: {Path(self._cfg['person_model']).name} "
                          f"({len(p_classes)} classes)\n", "ok")
                self._log_q.put(("__person_classes__", p_classes))
            except Exception:
                pass
        except Exception as e:
            self._log(f"  Subject model error: {e}\n", "err")
            return None, None, None

        # ── Pose model (yolov8n-pose) ─────────────────────────
        pose_m = None
        pp = Path(self._cfg.get("pose_model", "models/yolov8n-pose.pt"))
        if pp.exists():
            self._log(f"  Loading pose model: {pp.name}\n", "info")
            try:
                pose_m = YOLO(str(pp))
                self._log("  Pose model ready (body keypoints).\n", "ok")
            except Exception as e:
                self._log(f"  Error pose model: {e}\n", "warn")
                pose_m = None
        else:
            self._log(f"  Pose model not found: {pp}\n  "
                      "  Download: yolo export model=yolov8n-pose.pt\n", "warn")

        # ── Target item model ────────────────────────────────────────────
        em = None
        ep = Path(self._cfg["target_model"])
        if ep.exists():
            self._log(f"  Loading target item model: {ep.name}\n", "info")
            try:
                em = YOLO(str(ep))
                target_classes = list(em.names.values())
                self._log(f"  Target items: {len(target_classes)} classes\n", "ok")
                self._log_q.put(("__target_classes__", target_classes))
            except Exception as e:
                self._log(f"  Error Target items: {e}\n", "err")
        else:
            self._log(f"  Target item model not found: {ep}\n", "warn")

        return pm, pose_m, em

    def _open_camera(self, idx):
        self._log(f"  Opening camera {idx}...\n", "info")
        # En Windows: try backends in order, checking that they provide real frames
        # DSHOW first — more stable than MSMF for most USB webcams
        backends = []
        if sys.platform == "win32":
            backends = [
                (cv2.CAP_DSHOW,  "DSHOW"),
                (cv2.CAP_ANY,    "AUTO"),
                (cv2.CAP_MSMF,   "MSMF"),
            ]
        else:
            backends = [(cv2.CAP_ANY, "AUTO")]

        for backend, bname in backends:
            try:
                cap = cv2.VideoCapture(idx, backend)
                if not cap.isOpened():
                    cap.release(); continue
                # Check that it actually returns frames (not only that it "opens")
                ok, frame = cap.read()
                if not ok or frame is None:
                    cap.release(); continue
                self._log(f"  Camera {idx} opened via {bname}.\n", "ok")
                return cap
            except Exception:
                continue

        self._log(f"  Could not open camera {idx}\n", "err")
        return None


# ══════════════════════════════════════════════════════════════════
#  APLICACION PRINCIPAL
# ══════════════════════════════════════════════════════════════════
class GenericDetectionMonitorApp(tk.Tk):

    FEED_MS = 33   # ~30fps refresh de la UI

    def __init__(self):
        super().__init__()
        self.title("GENERIC DETECTION MONITOR")
        self.configure(bg=C["bg"])
        self.geometry("1280x800")
        self.minsize(1060, 660)

        self._cache     = load_cache()
        self._cfg_data  = {**DEFAULT_CONFIG, **self._cache.get("config", {})}
        self._running   = False
        self._engine    = None
        self._feed_job  = None

        # Thread<->UI communication queues
        self._frame_q = queue.Queue(maxsize=2)
        self._state_q = queue.Queue(maxsize=30)
        self._log_q   = queue.Queue()

        self._init_vars()
        self._build_ui()
        self._poll_log()

    # ══════════════════════════════════════════════════════════════
    #  VARIABLES
    # ══════════════════════════════════════════════════════════════
    def _init_vars(self):
        c = self._cfg_data
        self._person_model  = tk.StringVar(value=c["person_model"])
        self._pose_model    = tk.StringVar(value=c.get("pose_model","models/yolov8n-pose.pt"))
        self._target_model     = tk.StringVar(value=c["target_model"])
        self._target_classes   = tk.StringVar(value=", ".join(c["target_classes"]))
        self._person_conf   = tk.DoubleVar(value=c["person_conf"])
        self._target_conf      = tk.DoubleVar(value=c["target_conf"])
        self._cam_index     = tk.IntVar(value=c["camera_index"])
        self._grace_sec     = tk.DoubleVar(value=c["grace_buffer_sec"])
        self._buf_samples   = tk.IntVar(value=c["buffer_fps_samples"])
        self._use_gpio      = tk.BooleanVar(value=c["use_gpio"])
        self._gpio_red      = tk.IntVar(value=c["gpio_pin_red"])
        self._gpio_yellow   = tk.IntVar(value=c["gpio_pin_yellow"])
        self._gpio_green    = tk.IntVar(value=c["gpio_pin_green"])
        self._show_fps      = tk.BooleanVar(value=c["show_fps"])
        self._show_debug    = tk.BooleanVar(value=c["show_debug_info"])

        self._det_mode       = tk.StringVar(value=c.get("detection_mode", "continuous"))
        self._det_interval   = tk.DoubleVar(value=c.get("detection_interval", 1.0))
        self._light_duration = tk.DoubleVar(value=c.get("light_duration", 3.0))
        self._red_timeout    = tk.DoubleVar(value=c.get("red_timeout", 20.0))
        # green_requires: dict checkbox_name -> BooleanVar
        self._green_req_vars = {}   # populated in _fill_config when inspecting the model
        # zone_map: dict cls_name -> StringVar (selected zone)
        self._zone_vars      = {}   # poblado al cargar target item classes

        # Trace: notify the engine in real time
        for var in [self._person_conf, self._target_conf, self._grace_sec,
                    self._show_fps, self._show_debug, self._target_classes,
                    self._det_mode, self._det_interval,
                    self._light_duration, self._red_timeout]:
            var.trace_add("write", self._on_config_change)

    # ══════════════════════════════════════════════════════════════
    #  UI
    # ══════════════════════════════════════════════════════════════
    def _build_ui(self):
        # top bar
        top = tk.Frame(self, bg=C["bg"], pady=8)
        top.pack(fill="x", padx=20)
        tk.Label(top, text="GENERIC DETECTION MONITOR", font=FONT_TITLE,
                 bg=C["bg"], fg=C["accent"]).pack(side="left")
        tk.Label(top, text="",
                 font=FONT_SM, bg=C["bg"], fg=C["muted"]).pack(side="left", padx=10)
        self._status_badge = tk.Label(top, text=" STOPPED ", font=FONT_SM,
                                      bg=C["err_bg"], fg=C["danger"], padx=6, pady=2)
        self._status_badge.pack(side="right")
        self._state_badge = tk.Label(top, text="", font=FONT_SM,
                                     bg=C["bg"], fg=C["muted"], padx=6)
        self._state_badge.pack(side="right")

        tk.Frame(self, bg=C["border"], height=1).pack(fill="x")

        # center area
        center = tk.Frame(self, bg=C["bg"])
        center.pack(fill="both", expand=True, padx=14, pady=10)

        # ── LEFT COLUMN: camera + status light + log ────────────
        left = tk.Frame(center, bg=C["bg"])
        left.pack(side="left", fill="both", expand=True, padx=(0,12))

        # Camera viewer
        cam_wrap = tk.Frame(left, bg=C["panel"],
                            highlightbackground=C["border"], highlightthickness=1)
        cam_wrap.pack(fill="both", expand=True)

        self._cam_canvas = tk.Canvas(cam_wrap, bg="#000", highlightthickness=0)
        self._cam_canvas.pack(fill="both", expand=True)
        self._cam_canvas.bind("<Configure>", lambda e: self._refresh_cam())

        # Visual traffic-light indicator below the viewer
        sem_bar = tk.Frame(left, bg=C["panel2"],
                           highlightbackground=C["border"], highlightthickness=1)
        sem_bar.pack(fill="x", pady=(6, 0))
        self._build_semaphore_bar(sem_bar)

        # Loaded model classes panel
        models_bar = tk.Frame(left, bg=C["panel2"],
                              highlightbackground=C["border"], highlightthickness=1)
        models_bar.pack(fill="x", pady=(6,0))
        # Subject model
        pm_col = tk.Frame(models_bar, bg=C["panel2"])
        pm_col.pack(side="left", fill="x", expand=True, padx=6, pady=4)
        tk.Label(pm_col, text="PERSONAS", font=FONT_SM,
                 bg=C["panel2"], fg=C["muted"]).pack(anchor="w")
        self._pm_classes_lbl = tk.Label(
            pm_col, text="(not loaded)",
            font=FONT_SM, bg=C["panel2"], fg=C["muted"],
            justify="left", wraplength=200, anchor="w")
        self._pm_classes_lbl.pack(anchor="w")
        # Separador
        tk.Frame(models_bar, bg=C["border"], width=1).pack(side="left", fill="y", padx=2)
        # Target item model
        target_col = tk.Frame(models_bar, bg=C["panel2"])
        target_col.pack(side="left", fill="x", expand=True, padx=6, pady=4)
        tk.Label(target_col, text="TARGET ITEMS", font=FONT_SM,
                 bg=C["panel2"], fg=C["muted"]).pack(anchor="w")
        self._target_classes_lbl = tk.Label(
            target_col, text="(not loaded)",
            font=FONT_SM, bg=C["panel2"], fg=C["accent"],
            justify="left", wraplength=200, anchor="w")
        self._target_classes_lbl.pack(anchor="w")

        # Log compacto
        log_hdr = tk.Frame(left, bg=C["bg"])
        log_hdr.pack(fill="x", pady=(8,2))
        tk.Label(log_hdr, text="LOG", font=FONT_SM,
                 bg=C["bg"], fg=C["muted"]).pack(side="left")
        self._btn(log_hdr, "CLEAR", self._clear_log,
                  C["panel2"], C["muted"]).pack(side="right")

        self._log_w = scrolledtext.ScrolledText(
            left, bg=C["panel2"], fg=C["text"], font=FONT_LOG,
            relief="flat", highlightthickness=0, state="disabled",
            wrap="none", height=7,
        )
        self._log_w.tag_config("ok",   foreground=C["accent"])
        self._log_w.tag_config("err",  foreground=C["danger"])
        self._log_w.tag_config("warn", foreground=C["warn"])
        self._log_w.tag_config("info", foreground="#88aaff")
        self._log_w.pack(fill="x")

        # Botones arranque
        act = tk.Frame(left, bg=C["bg"], pady=6)
        act.pack(fill="x")
        self._run_btn = self._btn(act, "START MONITOR",
                                  self._toggle_run, C["accent"], C["bg"], wide=True)
        self._run_btn.pack(side="left", fill="x", expand=True, ipady=6, padx=(0,6))
        self._inspect_btn = self._btn(act, "INSPECT MODEL",
                                      self._inspect_model, C["panel2"], C["accent"])
        self._inspect_btn.pack(side="right", ipadx=8, ipady=6)

        # ── RIGHT COLUMN: scrollable configuration ────────────────────
        right = tk.Frame(center, bg=C["bg"], width=295)
        right.pack(side="right", fill="y")
        right.pack_propagate(False)
        self._build_config_panel(right)

        # status bar
        tk.Frame(self, bg=C["border"], height=1).pack(fill="x")
        bar = tk.Frame(self, bg=C["bg"], pady=5)
        bar.pack(fill="x", padx=20)
        self._status_lbl = tk.Label(bar, text="Ready",
                                    font=FONT_SM, bg=C["bg"], fg=C["muted"])
        self._status_lbl.pack(side="left")
        self._fps_lbl = tk.Label(bar, text="", font=FONT_SM,
                                 bg=C["bg"], fg=C["muted"])
        self._fps_lbl.pack(side="right")

        sys.stdout = LogRedirector(self._log_w)
        sys.stderr = LogRedirector(self._log_w, tag="err")

    def _build_semaphore_bar(self, p):
        """Horizontal traffic-light indicator below the camera."""
        p.config(pady=6)
        for col, st, lbl in [
            (C["danger"],  ST_RED,    "MISSING ITEMS"),
            (C["warn"],    ST_YELLOW, "PARTIAL MATCH"),
            (C["accent"],  ST_GREEN,  "COMPLETE MATCH"),
        ]:
            cell = tk.Frame(p, bg=C["panel2"])
            cell.pack(side="left", expand=True, fill="x", padx=4)
            indicator = tk.Label(cell, text="●", font=("Courier New", 18),
                                 bg=C["panel2"], fg=C["muted2"])
            indicator.pack(side="left", padx=(6,4))
            tk.Label(cell, text=lbl, font=FONT_SM,
                     bg=C["panel2"], fg=C["muted"]).pack(side="left")
            # Save referencia
            if st == ST_RED:    self._sem_red    = indicator
            elif st == ST_YELLOW: self._sem_yellow = indicator
            else:               self._sem_green  = indicator

        self._sem_msg = tk.Label(p, text="", font=FONT_SM,
                                 bg=C["panel2"], fg=C["muted"])
        self._sem_msg.pack(side="right", padx=10)

    def _update_semaphore_bar(self, state, message):
        ST_OFF = -1
        # Todos apagados si ST_OFF
        off = (state == ST_OFF)
        self._sem_red.config(   fg=C["danger"]  if state==ST_RED    and not off else C["muted2"])
        self._sem_yellow.config(fg=C["warn"]    if state==ST_YELLOW and not off else C["muted2"])
        self._sem_green.config( fg=C["accent"]  if state==ST_GREEN  and not off else C["muted2"])
        if off:
            self._sem_msg.config(text="LIGHT OFF", fg=C["muted"])
            self._state_badge.config(text="LIGHT OFF", fg=C["muted"])
        else:
            color = ST_COLORS_HEX.get(state, C["muted"])
            self._sem_msg.config(text=message, fg=color)
            self._state_badge.config(text=ST_LABELS.get(state,"?"), fg=color)

    def _build_config_panel(self, p):
        canvas = tk.Canvas(p, bg=C["bg"], highlightthickness=0)
        sb = tk.Scrollbar(p, orient="vertical", command=canvas.yview,
                          bg=C["panel"], troughcolor=C["muted2"],
                          relief="flat", width=8)
        canvas.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        inner = tk.Frame(canvas, bg=C["bg"])
        win   = canvas.create_window((0,0), window=inner, anchor="nw")
        inner.bind("<Configure>", lambda e: canvas.configure(
            scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda e: canvas.itemconfig(win, width=e.width))
        canvas.bind_all("<MouseWheel>",
            lambda e: canvas.yview_scroll(int(-1*(e.delta/120)), "units"))
        self._fill_config(inner)

    def _fill_config(self, p):
        def sep(txt):
            tk.Label(p, text=txt, font=FONT_SM, bg=C["bg"], fg=C["muted"]
                     ).pack(anchor="w", pady=(12,2), padx=4)
            tk.Frame(p, bg=C["border"], height=1).pack(fill="x", padx=4)

        sep("MODELS")
        self._build_path_row(p, self._person_model,
                             lambda: self._browse_pt(self._person_model, reload="person"),
                             "Subject model (yolov8n.pt)")
        self._build_path_row(p, self._pose_model,
                             lambda: self._browse_pt(self._pose_model, reload="pose"),
                             "Pose model (yolov8n-pose.pt)")
        self._build_path_row(p, self._target_model,
                             lambda: self._browse_pt(self._target_model, reload="target"),
                             "Target item model (best.pt)")
        tk.Label(p, text="Target item classes (comma-separated):",
                 font=FONT_SM, bg=C["bg"], fg=C["muted"]).pack(
                     anchor="w", padx=4, pady=(6,2))
        tk.Entry(p, textvariable=self._target_classes,
                 bg=C["panel"], fg=C["accent"], relief="flat",
                 font=FONT_SM, insertbackground=C["accent"],
                 highlightthickness=1, highlightbackground=C["border"],
                 ).pack(fill="x", padx=4, ipady=4)

        # Badge real time
        self._rt_badge = tk.Label(p, text="changes are applied in real time",
                                  font=FONT_SM, bg=C["bg"], fg=C["muted"])
        self._rt_badge.pack(anchor="w", padx=4, pady=(4,0))

        sep("CONFIDENCE  (real time)")
        self._build_slider_row(p, "Personas", self._person_conf, 0.1, 1.0, 0.01, "%.2f")
        self._build_slider_row(p, "Target items",      self._target_conf,   0.1, 1.0, 0.01, "%.2f")

        sep("CAMERA")
        cam_row = tk.Frame(p, bg=C["bg"])
        cam_row.pack(fill="x", padx=4, pady=(4,0))
        tk.Label(cam_row, text="Index", bg=C["bg"], fg=C["text"],
                 font=FONT_LABEL, width=14, anchor="w").pack(side="left")
        tk.Spinbox(cam_row, from_=0, to=9, textvariable=self._cam_index,
                   command=self._on_config_change,
                   bg=C["panel"], fg=C["accent"], relief="flat",
                   font=FONT_MONO, buttonbackground=C["border"], width=5,
                   ).pack(side="right")

        sep("STABILIZATION  (real time)")
        self._build_slider_row(p, "Grace (sec)", self._grace_sec,   0.1, 5.0, 0.1, "%.1f")
        self._build_spinrow(   p, "Buffer samples", self._buf_samples, 3, 30, 1)

        sep("DISPLAY  (real time)")
        for var, txt in [
            (self._show_fps,   "Show FPS in video"),
            (self._show_debug, "Show debug info"),
        ]:
            tk.Checkbutton(p, text=txt, variable=var,
                           bg=C["bg"], fg=C["text"], selectcolor=C["panel"],
                           activebackground=C["bg"], activeforeground=C["accent"],
                           font=FONT_SM).pack(anchor="w", padx=6, pady=2)

        sep("DETECTION MODE  (real time)")
        mode_frame = tk.Frame(p, bg=C["panel"],
                              highlightbackground=C["border"], highlightthickness=1)
        mode_frame.pack(fill="x", padx=4, pady=(4,0))

        # Frame que se muestra/oculta segun el modo
        self._interval_opts = tk.Frame(p, bg=C["bg"])

        def _on_mode_radio():
            self._on_config_change()
            if self._det_mode.get() == "interval":
                self._interval_opts.pack(fill="x", after=mode_frame)
            else:
                self._interval_opts.pack_forget()

        for val, title, sub in [
            ("continuous", "CONTINUOUS",  "Detect on every possible frame"),
            ("interval",   "INTERVAL", "Detect every N seconds"),
        ]:
            tk.Radiobutton(
                mode_frame, text=f"  {title}\n  {sub}",
                variable=self._det_mode, value=val,
                command=_on_mode_radio,
                bg=C["panel"], fg=C["text"], selectcolor=C["ok_bg"],
                activebackground=C["panel"], activeforeground=C["accent"],
                font=FONT_SM, justify="left",
            ).pack(anchor="w", padx=8, pady=(6,4))
            if val == "continuous":
                tk.Frame(mode_frame, bg=C["border"], height=1).pack(fill="x", padx=8)

        # Opciones solo para INTERVAL (dentro de _interval_opts)
        self._build_slider_row(self._interval_opts, "Interval (sec)",
                               self._det_interval, 0.1, 30.0, 0.5, "%.1f")
        self._build_slider_row(self._interval_opts, "Light duration (s)",
                               self._light_duration, 0.0, 60.0, 0.5, "%.1f")
        tk.Label(self._interval_opts,
                 text="Interval: seconds between checks.\n"
                      "Duration: seconds the light remains\n"
                      "on after each check.",
                 font=FONT_SM, bg=C["bg"], fg=C["muted"], justify="left",
                 ).pack(anchor="w", padx=4, pady=(2,4))

        # Show or hide based on initial state
        if self._det_mode.get() == "interval":
            self._interval_opts.pack(fill="x")

        sep("RED TIMEOUT  (real time)")
        self._build_slider_row(p, "Turn off after (s)", self._red_timeout,
                               0.0, 60.0, 1.0, "%.0f")
        tk.Label(p,
                 text="If the light has been RED for this long,\n"
                      "it turns off. It reactivates when detecting\n"
                      "a subject. 0 = never turn off.",
                 font=FONT_SM, bg=C["bg"], fg=C["muted"], justify="left",
                 ).pack(anchor="w", padx=4, pady=(2,0))

        sep("TARGET ITEMS — CLASSES AND ZONES  (real time)")
        tk.Label(p, text="Select required classes for GREEN. Zone = where to search on the body.",
                 font=FONT_SM, bg=C["bg"], fg=C["muted"], justify="left",
                 wraplength=240).pack(anchor="w", padx=4, pady=(4,2))
        tk.Label(p,
                 text="  Zones via YOLOv8n-pose (skeleton).\n"
                      "  Works even if a target item covers the zone.",
                 font=FONT_SM, bg=C["bg"], fg=C["accent"],
                 justify="left").pack(anchor="w", padx=4)
        self._green_frame = tk.Frame(p, bg=C["bg"])
        self._green_frame.pack(fill="x", padx=4, pady=(4,0))
        # Populated with checkboxes after inspecting the model
        self._green_placeholder = tk.Label(
            self._green_frame,
            text="  Inspect the model to see\n  available classes",
            font=FONT_SM, bg=C["bg"], fg=C["muted"], justify="left",
        )
        self._green_placeholder.pack(anchor="w")

        # GPIO colapsable
        col = Collapsible(p, "  GPIO (Raspberry Pi)")
        col.pack(fill="x", padx=4, pady=(10,4))
        b = col.body
        tk.Checkbutton(b, text="Enable real GPIO", variable=self._use_gpio,
                       bg=C["bg"], fg=C["text"], selectcolor=C["panel"],
                       activebackground=C["bg"], activeforeground=C["accent"],
                       font=FONT_SM).pack(anchor="w", padx=6, pady=(6,2))
        for var, lbl in [(self._gpio_red,"RED pin"),
                         (self._gpio_yellow,"YELLOW pin"),
                         (self._gpio_green,"GREEN pin")]:
            self._build_spinrow(b, lbl, var, 1, 40, 1)

        tk.Frame(p, bg=C["bg"], height=8).pack()
        self._btn(p, "SAVE CONFIG", self._save_config,
                  C["accent"], C["bg"], wide=True).pack(fill="x", padx=4, ipady=5)
        self._btn(p, "RESTORE DEFAULTS", self._reset_config,
                  C["panel2"], C["muted"], wide=True).pack(fill="x", padx=4,
                                                           pady=(4,0), ipady=3)
        tk.Frame(p, bg=C["bg"], height=20).pack()

    # ══════════════════════════════════════════════════════════════
    #  WIDGET HELPERS
    # ══════════════════════════════════════════════════════════════
    def _btn(self, parent, text, cmd, bg, fg, wide=False):
        return tk.Button(parent, text=text, command=cmd,
                         bg=bg, fg=fg, relief="flat", cursor="hand2",
                         font=FONT_LABEL, activebackground=C["accent2"],
                         activeforeground=C["bg"], padx=0 if wide else 10)

    def _build_path_row(self, parent, var, cmd, label=None):
        if label:
            tk.Label(parent, text=label, font=FONT_SM,
                     bg=C["bg"], fg=C["muted"]).pack(anchor="w", padx=4, pady=(4,1))
        row = tk.Frame(parent, bg=C["bg"])
        row.pack(fill="x", padx=4)
        tk.Entry(row, textvariable=var, bg=C["panel"], fg=C["text"], relief="flat",
                 font=FONT_SM, insertbackground=C["accent"],
                 highlightthickness=1, highlightbackground=C["border"],
                 ).pack(side="left", fill="x", expand=True, ipady=4, padx=(0,4))
        self._btn(row, "...", cmd, C["panel"], C["text"]).pack(side="right", ipady=2)

    def _build_spinrow(self, parent, label, var, lo, hi, step):
        row = tk.Frame(parent, bg=C["bg"])
        row.pack(fill="x", padx=4, pady=(5,0))
        tk.Label(row, text=label, bg=C["bg"], fg=C["text"],
                 font=FONT_LABEL, width=14, anchor="w").pack(side="left")
        tk.Spinbox(row, from_=lo, to=hi, increment=step, textvariable=var,
                   command=self._on_config_change, bg=C["panel"], fg=C["accent"],
                   relief="flat", font=FONT_MONO, buttonbackground=C["border"],
                   insertbackground=C["accent"], width=6).pack(side="right")

    def _build_slider_row(self, parent, label, var, lo, hi, res, fmt):
        row = tk.Frame(parent, bg=C["bg"])
        row.pack(fill="x", padx=4, pady=(5,0))
        tk.Label(row, text=label, bg=C["bg"], fg=C["text"],
                 font=FONT_LABEL, width=14, anchor="w").pack(side="left")
        lbl = tk.Label(row, text=fmt%var.get(), bg=C["bg"],
                       fg=C["accent"], font=FONT_MONO, width=6)
        lbl.pack(side="right")
        tk.Scale(row, variable=var, from_=lo, to=hi, resolution=res,
                 orient="horizontal", showvalue=False,
                 command=lambda v: lbl.config(text=fmt%float(v)),
                 bg=C["bg"], troughcolor=C["border"], highlightthickness=0,
                 activebackground=C["accent"], sliderlength=12,
                 sliderrelief="flat").pack(side="left", fill="x", expand=True)

    # ══════════════════════════════════════════════════════════════
    #  REAL-TIME CONFIGURATION
    # ══════════════════════════════════════════════════════════════
    def _on_config_change(self, *_):
        if self._engine:
            self._engine.update_config(self._build_config())
            self._rt_badge.config(text="changes are applied in real time",
                                  fg=C["accent"])
        self._save_config()

    def _build_config(self):
        classes = [c.strip() for c in self._target_classes.get().split(",") if c.strip()]
        # green_requires: classes marked as required
        green_req = [cls for cls, var in self._green_req_vars.items() if var.get()]
        return {
            "person_model":        self._person_model.get().strip(),
            "pose_model":          self._pose_model.get().strip(),
            "target_model":           self._target_model.get().strip(),
            "target_classes":         classes,
            "person_conf":         self._person_conf.get(),
            "target_conf":            self._target_conf.get(),
            "camera_index":        self._cam_index.get(),
            "grace_buffer_sec":    self._grace_sec.get(),
            "buffer_fps_samples":  self._buf_samples.get(),
            "use_gpio":            self._use_gpio.get(),
            "gpio_pin_red":        self._gpio_red.get(),
            "gpio_pin_yellow":     self._gpio_yellow.get(),
            "gpio_pin_green":      self._gpio_green.get(),
            "show_fps":            self._show_fps.get(),
            "show_debug_info":     self._show_debug.get(),
            "detection_mode":      self._det_mode.get(),
            "detection_interval":  self._det_interval.get(),
            "light_duration":      self._light_duration.get(),
            "red_timeout":         self._red_timeout.get(),
            "green_requires":      green_req,
            "zone_map":            {cls: var.get()
                                    for cls, var in self._zone_vars.items()},
        }

    def _save_config(self, *_):
        save_cache({"config": self._build_config()})

    def _reset_config(self):
        if not messagebox.askyesno("Restore", "Restore all default values?"):
            return
        self._cfg_data = dict(DEFAULT_CONFIG)
        self._init_vars()
        self._save_config()

    # ══════════════════════════════════════════════════════════════
    #  BROWSING
    # ══════════════════════════════════════════════════════════════
    def _browse_pt(self, var, reload=None):
        f = filedialog.askopenfilename(
            title="Select model (.pt)",
            filetypes=[("PyTorch", "*.pt"), ("All", "*.*")])
        if f:
            var.set(f)
            self._on_config_change()

    # ══════════════════════════════════════════════════════════════
    #  INSPECT MODEL
    # ══════════════════════════════════════════════════════════════
    def _inspect_model(self):
        path = self._target_model.get().strip()
        if not path or not Path(path).exists():
            messagebox.showerror("Not found", f"Target item model not found:\n{path}")
            return
        self._inspect_btn.config(state="disabled", text="Loading...")

        def _t():
            try:
                model = YOLO(path)
                p     = Path(path)
                info  = {"filename": p.name,
                         "size_mb":  round(p.stat().st_size/1024/1024, 2)}
                try:    info["classes"] = list(model.names.values())
                except: info["classes"] = []
                try:
                    params = sum(x.numel() for x in model.model.parameters())
                    info["params_M"] = round(params/1e6, 2)
                except: info["params_M"] = "?"
                try:
                    ck = model.ckpt
                    ta = ck.get("train_args", {})
                    info.update({
                        "date":      str(ck.get("date","?")),
                        "imgsz":     ta.get("imgsz","?"),
                        "epochs":    ta.get("epochs","?"),
                        "batch":     ta.get("batch","?"),
                        "data":      ta.get("data","?"),
                        "lr0":       ta.get("lr0","?"),
                        "optimizer": ta.get("optimizer","?"),
                        "fitness":   round(float(ck["fitness"]),4) if "fitness" in ck else "?",
                    })
                except: pass
                self.after(0, lambda i=info: self._show_inspect(i))
            except Exception as e:
                self.after(0, lambda ex=e: self._log_msg(f"\n  Error: {ex}\n","err"))
                self.after(0, lambda: self._inspect_btn.config(
                    state="normal", text="INSPECT MODEL"))

        threading.Thread(target=_t, daemon=True).start()

    def _show_inspect(self, info):
        self._inspect_btn.config(state="normal", text="INSPECT MODEL")
        self._log_msg("\n"+"="*55+"\n", "ok")
        self._log_msg(f"  MODELO: {info['filename']}  ({info['size_mb']} MB)\n","ok")
        self._log_msg(f"  Params: {info.get('params_M','?')}M\n","info")
        self._log_msg(f"\n  CLASES QUE DETECTA:\n","ok")
        for i,c in enumerate(info.get("classes",[])):
            self._log_msg(f"    [{i}] {c}\n")
        self._log_msg(f"\n  ENTRENAMIENTO:\n","ok")
        for k,label in [("date","Fecha"),("data","Dataset"),("imgsz","imgsz px"),
                        ("epochs","Epocas"),("batch","Batch"),
                        ("lr0","LR inicial"),("optimizer","Optimizer"),
                        ("fitness","Fitness")]:
            self._log_msg(f"    {label:<14}: {info.get(k,'?')}\n")
        self._log_msg("="*55+"\n\n","ok")

        if info.get("classes"):
            self._target_classes.set(", ".join(info["classes"]))
            self._log_msg("  Classes updated in config.\n","warn")
            self._populate_green_checkboxes(info["classes"])

    def _populate_green_checkboxes(self, classes):
        """Rebuild target item class controls: green checkbox + zone selector."""
        for w in self._green_frame.winfo_children():
            w.destroy()
        self._green_req_vars.clear()
        self._zone_vars.clear()

        saved_req  = self._cfg_data.get("green_requires", [])
        saved_zone = self._cfg_data.get("zone_map", {})

        ZONES = ["body", "face", "hands", "body_upper", "body_lower"]
        ZONE_LABELS = {
            "body":        "Full body",
            "face":        "Cara",
            "hands":       "Manos",
            "body_upper":  "Upper body",
            "body_lower":  "Lower body",
        }
        mp_note = "" if MP_OK else "  (instala mediapipe para face/hands)"

        if not classes:
            tk.Label(self._green_frame, text="  No classes",
                     font=FONT_SM, bg=C["bg"], fg=C["muted"]).pack(anchor="w")
            return

        # Cabecera
        hdr = tk.Frame(self._green_frame, bg=C["bg"])
        hdr.pack(fill="x", pady=(0,2))
        tk.Label(hdr, text="GREEN", font=FONT_SM, bg=C["bg"],
                 fg=C["muted"], width=6).pack(side="left")
        tk.Label(hdr, text="CLASE", font=FONT_SM, bg=C["bg"],
                 fg=C["muted"]).pack(side="left", expand=True)
        tk.Label(hdr, text="ZONA DE BUSQUEDA", font=FONT_SM,
                 bg=C["bg"], fg=C["muted"]).pack(side="right")

        if not MP_OK:
            tk.Label(self._green_frame,
                     text="  MediaPipe no instalado. face/hands\n"
                          "  usan estimacion por posicion.\n"
                          "  pip install mediapipe",
                     font=FONT_SM, bg=C["bg"], fg=C["warn"],
                     justify="left").pack(anchor="w", pady=(0,4))

        for cls in classes:
            # Green-status checkbox
            req_var = tk.BooleanVar(value=(cls in saved_req) if saved_req else True)
            req_var.trace_add("write", self._on_config_change)
            self._green_req_vars[cls] = req_var

            # Zone selector
            default_zone = saved_zone.get(cls, "body")
            zone_var = tk.StringVar(value=default_zone)
            zone_var.trace_add("write", self._on_config_change)
            self._zone_vars[cls] = zone_var

            row = tk.Frame(self._green_frame, bg=C["bg"])
            row.pack(fill="x", pady=2)

            tk.Checkbutton(
                row, variable=req_var,
                bg=C["bg"], fg=C["accent"], selectcolor=C["panel"],
                activebackground=C["bg"], activeforeground=C["accent"],
            ).pack(side="left")
            tk.Label(row, text=cls, bg=C["bg"], fg=C["accent"],
                     font=FONT_LABEL, anchor="w").pack(side="left",
                                                        fill="x", expand=True)
            om = tk.OptionMenu(row, zone_var, *ZONES,
                               command=lambda v: self._on_config_change())
            om.config(bg=C["panel"], fg=C["text"], relief="flat",
                      activebackground=C["border"], activeforeground=C["accent"],
                      font=FONT_SM, highlightthickness=0, bd=0,
                      indicatoron=True, width=12)
            om["menu"].config(bg=C["panel"], fg=C["text"], font=FONT_SM)
            om.pack(side="right")

        self._on_config_change()

    # ══════════════════════════════════════════════════════════════
    #  ARRANQUE / PARADA
    # ══════════════════════════════════════════════════════════════
    def _toggle_run(self):
        if self._running: self._stop_monitor()
        else:             self._start_monitor()

    def _start_monitor(self):
        if not CV2_OK:
            messagebox.showerror("Falta OpenCV","pip install opencv-python"); return
        if not YOLO_OK:
            messagebox.showerror("Falta ultralytics","pip install ultralytics"); return

        self._save_config()
        cfg = self._build_config()

        # Vaciar colas
        for q in [self._frame_q, self._state_q, self._log_q]:
            while not q.empty():
                try: q.get_nowait()
                except: pass

        self._engine = DetectionEngine(cfg, self._frame_q,
                                       self._state_q, self._log_q)
        self._running = True
        self._run_btn.config(text="DETENER MONITOR", bg=C["danger"], fg="#fff")
        self._status_badge.config(text=" EN EJECUCION ", bg=C["ok_bg"], fg=C["accent"])

        threading.Thread(target=self._engine.run, daemon=True).start()
        self._schedule_feed()

    def _stop_monitor(self):
        self._running = False
        if self._engine: self._engine.stop()
        if self._feed_job:
            self.after_cancel(self._feed_job)
            self._feed_job = None
        self._run_btn.config(text="START MONITOR", bg=C["accent"], fg=C["bg"])
        self._status_badge.config(text=" STOPPED ", bg=C["err_bg"], fg=C["danger"])
        self._state_badge.config(text="", fg=C["muted"])
        self._cam_canvas.delete("all")
        self._cam_canvas.config(bg="#000")
        self._log_msg("\n  Monitor stopped.\n","warn")

    # ══════════════════════════════════════════════════════════════
    #  FEED DE CAMERA EN LA UI
    # ══════════════════════════════════════════════════════════════
    def _schedule_feed(self):
        if not self._running: return
        self._refresh_cam()
        self._drain_state_q()
        self._feed_job = self.after(self.FEED_MS, self._schedule_feed)

    def _refresh_cam(self):
        try:
            frame = self._frame_q.get_nowait()
        except queue.Empty:
            return
        try:
            rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            cw    = self._cam_canvas.winfo_width()  or 640
            ch    = self._cam_canvas.winfo_height() or 480
            if cw < 10 or ch < 10: return
            fh,fw = rgb.shape[:2]
            scale = min(cw/fw, ch/fh)
            nw    = max(1, int(fw*scale))
            nh    = max(1, int(fh*scale))
            img   = Image.fromarray(rgb).resize((nw,nh), Image.LANCZOS)
            imgtk = ImageTk.PhotoImage(img)
            self._cam_canvas.delete("all")
            self._cam_canvas.create_image(cw//2, ch//2, anchor="center", image=imgtk)
            self._cam_canvas._img = imgtk
        except Exception:
            pass

    def _drain_state_q(self):
        state = msg = fps = stab = None
        while True:
            try: state, msg, fps, stab = self._state_q.get_nowait()
            except queue.Empty: break
        if state is not None:
            self._update_semaphore_bar(state, msg)
            if fps:
                self._fps_lbl.config(text=f"FPS {fps:.1f}  |  Estab {stab:.0f}%")

    # ══════════════════════════════════════════════════════════════
    #  LOG
    # ══════════════════════════════════════════════════════════════
    def _log_msg(self, text, tag="normal"):
        self._log_w.config(state="normal")
        self._log_w.insert("end", text, tag)
        self._log_w.see("end")
        self._log_w.config(state="disabled")

    def _clear_log(self):
        self._log_w.config(state="normal")
        self._log_w.delete("1.0","end")
        self._log_w.config(state="disabled")

    def _poll_log(self):
        """Consume detection-thread messages into the log widget."""
        try:
            while True:
                item = self._log_q.get_nowait()
                text, tag = item[0], item[1]
                # Special class messages (tuple with payload)
                if text == "__person_classes__":
                    classes = tag  # here tag is the class list
                    txt = "  ".join(classes[:8])  # max 8 to avoid clutter
                    if len(classes) > 8: txt += f"  (+{len(classes)-8})"
                    self._pm_classes_lbl.config(
                        text=txt or "(no classes)", fg=C["muted"])
                elif text == "__target_classes__":
                    classes = tag
                    txt = "  ".join(classes)
                    self._target_classes_lbl.config(
                        text=txt or "(no classes)", fg=C["accent"])
                    # Also populate green-status checkboxes
                    self._populate_green_checkboxes(classes)
                else:
                    self._log_msg(text, tag)
        except queue.Empty:
            pass
        self.after(100, self._poll_log)

    def _set_status(self, msg, color=None):
        self._status_lbl.config(text=msg, fg=color or C["muted"])

    def on_close(self):
        self._running = False
        if self._engine: self._engine.stop()
        self._save_config()
        sys.stdout = sys.__stdout__
        sys.stderr = sys.__stderr__
        self.destroy()


# ══════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    app = GenericDetectionMonitorApp()
    app.protocol("WM_DELETE_WINDOW", app.on_close)
    app.mainloop()