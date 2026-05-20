"""
Etiquetador Automatico de Lentes de Seguridad — con Camara
Dos modos:
  1. ETIQUETADO   — detecta con YOLOv8-World y solo guarda si hay deteccion
  2. SOLO CAPTURA — guarda cada frame sin deteccion, nombre personalizable

Instalacion:
    pip install ultralytics opencv-python pillow

Uso:
    python etiquetador_camara.py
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
#  ENUMERACION DE CAMARAS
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
                            cameras.append((idx, f"Camara {idx}  [{bname}]"))
                            break
    else:
        for idx in range(8):
            cap = cv2.VideoCapture(idx)
            if cap.isOpened():
                ok, _ = cap.read()
                cap.release()
                if ok:
                    cameras.append((idx, f"Camara {idx}"))
    return cameras if cameras else [(0, "Camara 0 (default)")]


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
        f"No se pudo abrir la camara {cam_index}.\nUltimo error: {last_err}\n"
        "Verifica que ningun otro programa la use y que el driver este instalado.")


# ══════════════════════════════════════════════════════════════════
#  TEMA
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
#  LOGICA — CAMARA + LABELING / CAPTURA
# ══════════════════════════════════════════════════════════════════
class AutoLabeler:
    """Gestiona modelo, camara, etiquetado y captura simple."""

    def __init__(self, output_dir, conf=0.20):
        self.output_dir  = Path(output_dir)
        self.conf        = conf
        self.model       = None
        self.cap         = None
        self.frame_count  = 0   # imagenes guardadas con label
        self.label_count  = 0   # bboxes guardados
        self.capture_count = 0  # imagenes capturadas sin label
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
        """Genera dataset.yaml con lista de clases (indices 0,1,2...)."""
        cls_list = classes if classes else ["safety_glasses"]
        names_lines = "\n".join(f"  {i}: {c}" for i,c in enumerate(cls_list))
        content = (
            f"path: {self.output_dir.resolve()}\n"
            "train: images/train\nval:   images/val\n"
            f"nc: {len(cls_list)}\nnames:\n{names_lines}\n"
        )
        (self.output_dir / "dataset.yaml").write_text(content, encoding="utf-8")

    def _write_yaml_indexed(self, idx_to_name: dict):
        """Genera dataset.yaml con indices manuales definidos por el usuario.
        idx_to_name: {0: 'safety glasses', 2: 'hard hat', ...}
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
        """Carga YOLOv8-World. Aplica active_classes si se pasan."""
        if not YOLO_AVAILABLE:
            raise RuntimeError("pip install ultralytics")
        if status_cb: status_cb("Cargando YOLOv8-World...")
        self.model = YOLOWorld("yolov8s-world.pt")
        initial = active_classes if active_classes else ["safety glasses"]
        self.model.set_classes(initial)
        self.active_classes = list(initial)
        if status_cb: status_cb("Modelo listo")

    def update_classes(self, active_classes):
        """Aplica nuevas clases al modelo en tiempo real."""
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

    # ── Modo 1: Captura con etiquetado (YOLOWorld) ────────────────

    # ── Modo 1: Captura con etiquetado (YOLOWorld) ────────────────
    def capture_and_label(self, split="train", required_classes=None,
                           conf_map=None, name_to_idx=None):
        """
        required_classes: clases que DEBEN detectarse para guardar.
        conf_map: {clase: confianza} confianza individual.
        name_to_idx: {clase: indice_label} indices manuales para el .txt YOLO.
                     Si None usa la posicion en active_classes.
        Devuelve (n_boxes, preview_rgb, detections_dict)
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
        active_cls = getattr(self, "active_classes", ["safety glasses"])
        cls_to_idx = {cls: i for i, cls in enumerate(active_cls)}
        # Confianza minima global (la mas baja de las clases activas para el predict)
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
                    # Filtrar por confianza individual de esta clase
                    cls_min_conf = (conf_map.get(cls_name, self.conf)
                                    if conf_map else self.conf)
                    if box_conf < cls_min_conf:
                        continue
                    cx, cy, bw, bh = box.xywhn[0].tolist()
                    all_detections[cls_name] = all_detections.get(cls_name, 0) + 1
                    # Usar indice manual si se proporciono, si no por posicion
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

        # Verificar si se cumplen las clases requeridas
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
        Guarda el frame actual con nombre personalizado.
        Devuelve (ok:bool, preview_rgb, nuevo_counter).
        Las imagenes van a output_dir/unlabeled/
        """
        frame = self.read_frame()
        if frame is None:
            return False, None, counter

        self.capture_count += 1
        fname = f"{base_name}_{counter}.jpg"
        path  = self.output_dir / "unlabeled" / fname
        cv2.imwrite(str(path), frame)

        # Preview con texto indicando que NO esta etiquetado
        preview = frame.copy()
        h, w    = preview.shape[:2]
        cv2.putText(preview, f"[SIN LABEL]  {fname}",
                    (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100,180,255), 2)

        return True, cv2.cvtColor(preview, cv2.COLOR_BGR2RGB), counter + 1


# ══════════════════════════════════════════════════════════════════
#  INTERFAZ GRAFICA
# ══════════════════════════════════════════════════════════════════
class App(tk.Tk):

    FEED_DELAY_MS = 40

    def __init__(self):
        super().__init__()
        self.title("SAFETY GLASSES LABELER")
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
        self._cap_counter  = 1   # contador para modo captura

        # Vars de camara
        self._out_var      = tk.StringVar(value=str(Path.home() / "dataset_glasses"))
        self._cap_out_var  = tk.StringVar(value=str(Path.home() / "capturas"))
        self._cam_var      = tk.StringVar(value="")
        self._cameras      = []

        # Vars modo etiquetado
        self._conf_var     = tk.DoubleVar(value=0.20)
        self._interval_var = tk.DoubleVar(value=2.0)
        self._split_var    = tk.StringVar(value="train")

        # Vars modo captura
        self._cap_name_var = tk.StringVar(value="imagen")
        self._cap_freq_var = tk.DoubleVar(value=1.0)   # segundos entre capturas

        # Modo activo: "label" o "capture"
        self._mode_var     = tk.StringVar(value="label")
        self._model_loaded      = False
        self._pending_classes   = []
        self._cls_entries       = []   # {idx, idx_var, name, conf_var, row}
        self._auto_interval_ms  = 2000
        self._auto_next_t       = 0.0
        self._new_idx_var       = tk.IntVar(value=0)  # se sobreescribe en UI

        self._build_ui()
        self._poll_status()

    # ══════════════════════════════════════════════════════════════
    #  UI
    # ══════════════════════════════════════════════════════════════
    def _build_ui(self):
        # Top bar
        top = tk.Frame(self, bg=C["bg"], pady=10)
        top.pack(fill="x", padx=20)
        tk.Label(top, text="SAFETY GLASSES LABELER",
                 font=("Courier New",13,"bold"), bg=C["bg"], fg=C["accent"]).pack(side="left")
        self._status_lbl = tk.Label(top, text="inactivo", font=FONT_SM,
                                    bg=C["bg"], fg=C["muted"])
        self._status_lbl.pack(side="right")

        tk.Frame(self, bg=C["border"], height=1).pack(fill="x")

        center = tk.Frame(self, bg=C["bg"])
        center.pack(fill="both", expand=True, padx=18, pady=14)

        # Visor camara
        cam_wrap = tk.Frame(center, bg=C["panel"],
                            highlightbackground=C["border"], highlightthickness=1)
        cam_wrap.pack(side="left", fill="both", expand=True, padx=(0,14))

        btn_bar = tk.Frame(cam_wrap, bg=C["panel"], pady=8)
        btn_bar.pack(side="bottom", fill="x", padx=8)

        self._cap_btn = self._mkbtn(btn_bar, "CAPTURAR", self._capture_once,
                                    C["accent"], C["bg"])
        self._cap_btn.pack(side="left", fill="x", expand=True, padx=(0,6), ipady=4)

        self._auto_btn = self._mkbtn(btn_bar, "AUTO", self._toggle_auto,
                                     C["panel"], C["accent"])
        self._auto_btn.config(highlightbackground=C["accent"], highlightthickness=1)
        self._auto_btn.pack(side="left", ipadx=16, ipady=4)

        self._cam_lbl = tk.Label(cam_wrap, bg="#000",
                                 text="SIN SENAL\n\nConecta la camara --->",
                                 fg=C["muted"], font=FONT_LABEL)
        self._cam_lbl.pack(side="top", fill="both", expand=True)

        # Panel derecho
        right = tk.Frame(center, bg=C["bg"], width=290)
        right.pack(side="right", fill="y")
        right.pack_propagate(False)
        self._build_controls(right)

        tk.Frame(self, bg=C["border"], height=1).pack(fill="x")
        self._build_stats()
        self._on_mode_change()   # ahora _mode_badge ya existe

    def _build_controls(self, p):
        def sep(label):
            tk.Label(p, text=label, font=FONT_SM, bg=C["bg"],
                     fg=C["muted"]).pack(anchor="w", pady=(14,2))
            tk.Frame(p, bg=C["border"], height=1).pack(fill="x")

        # Camara
        sep("CAMARA")
        row2 = tk.Frame(p, bg=C["bg"])
        row2.pack(fill="x", pady=(4,0))
        self._cam_combo = tk.OptionMenu(row2, self._cam_var, "-- escanear primero --")
        self._cam_combo.config(bg=C["panel"], fg=C["text"], relief="flat",
                               activebackground=C["border"], activeforeground=C["text"],
                               font=FONT_LABEL, highlightthickness=0, bd=0)
        self._cam_combo["menu"].config(bg=C["panel"], fg=C["text"], font=FONT_SM)
        self._cam_combo.pack(side="left", fill="x", expand=True, padx=(0,4))
        self._scan_btn = self._mkbtn(row2, "ESCANEAR", self._scan_cameras,
                                     C["panel"], C["accent"])
        self._scan_btn.pack(side="right", ipadx=4, ipady=2)
        row2b = tk.Frame(p, bg=C["bg"])
        row2b.pack(fill="x", pady=(4,0))
        self._conn_btn = self._mkbtn(row2b, "CONECTAR", self._connect_camera,
                                     C["accent"], C["bg"], wide=True)
        self._conn_btn.pack(fill="x", ipady=4)

        # ── MODO ─────────────────────────────────────────────────
        sep("MODO DE CAPTURA")
        mode_frame = tk.Frame(p, bg=C["panel"],
                              highlightbackground=C["border"], highlightthickness=1)
        mode_frame.pack(fill="x", pady=(4,0))

        for val, title, sub in [
            ("label",   "ETIQUETADO AUTO",  "Detecta con YOLO y guarda con label"),
            ("capture", "SOLO CAPTURA",     "Guarda frames sin deteccion"),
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

        # ── Seccion ETIQUETADO ────────────────────────────────────
        self._label_section = tk.Frame(p, bg=C["bg"])
        self._label_section.pack(fill="x")

        def sep_l(label):
            tk.Label(self._label_section, text=label, font=FONT_SM, bg=C["bg"],
                     fg=C["muted"]).pack(anchor="w", pady=(14,2))
            tk.Frame(self._label_section, bg=C["border"], height=1).pack(fill="x")

        sep_l("MODELO YOLO")
        self._load_btn = self._mkbtn(self._label_section, "CARGAR YOLOv8-World",
                                     self._load_model, C["accent"], C["bg"], wide=True)
        self._load_btn.pack(fill="x", pady=(4,0), ipady=5)

        sep_l("CONFIANZA MINIMA")
        self._slider(self._label_section, self._conf_var, 0.05, 0.75, "%.2f")

        sep_l("CLASES A DETECTAR")
        # Cabecera de la tabla
        hdr = tk.Frame(self._label_section, bg=C["panel2"])
        hdr.pack(fill="x", pady=(4,0))
        tk.Label(hdr, text="IDX", font=FONT_SM, bg=C["panel2"],
                 fg=C["muted"], width=4).pack(side="left", padx=(6,0))
        tk.Label(hdr, text="NOMBRE (ingles)", font=FONT_SM,
                 bg=C["panel2"], fg=C["muted"]).pack(side="left", padx=6)
        tk.Label(hdr, text="CONF", font=FONT_SM, bg=C["panel2"],
                 fg=C["muted"], width=5).pack(side="right", padx=4)

        # Lista scrollable de clases (idx manual + nombre + conf)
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
            text="  Agrega clases abajo",
            font=FONT_SM, bg=C["panel"], fg=C["muted"])
        self._cls_empty_lbl.pack(anchor="w", padx=8, pady=6)

        # Fila de entrada: IDX + nombre + boton agregar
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
        self._cls_entry.insert(0, "safety glasses")
        self._mkbtn(add_row, "+ AGREGAR", self._add_class,
                    C["accent"], C["bg"]).pack(side="right", ipadx=6, ipady=3)

        # Footer: contador + limpiar
        cls_footer = tk.Frame(self._label_section, bg=C["bg"])
        cls_footer.pack(fill="x", pady=(2,0))
        self._req_lbl = tk.Label(cls_footer, text="0 clase(s)",
                                 font=FONT_SM, bg=C["bg"], fg=C["muted"])
        self._req_lbl.pack(side="left")
        self._mkbtn(cls_footer, "LIMPIAR TODO", self._clear_all_classes,
                    C["panel"], C["muted"]).pack(side="right", ipadx=4, ipady=1)

        # Sugerencias rapidas
        tk.Label(self._label_section, text="SUGERENCIAS:",
                 font=FONT_SM, bg=C["bg"], fg=C["muted"]).pack(anchor="w", pady=(8,2))
        sug_frame = tk.Frame(self._label_section, bg=C["bg"])
        sug_frame.pack(fill="x")
        for slabel, sclasses in [
            ("Lentes",   [(0,"safety glasses"),(1,"protective eyewear")]),
            ("Casco",    [(0,"hard hat"),(1,"safety helmet")]),
            ("Todo EPP", [(0,"safety glasses"),(1,"hard hat"),(2,"safety vest"),(3,"gloves")]),
        ]:
            self._mkbtn(sug_frame, slabel,
                lambda c=sclasses: self._apply_suggestion(c),
                C["panel2"], C["text"]
            ).pack(side="left", padx=(0,3), pady=2, ipadx=4, ipady=2)

        sep_l("INTERVALO AUTO  (seg)")
        self._slider(self._label_section, self._interval_var, 0.5, 10.0, "%.1f")

        sep_l("CARPETA DE SALIDA")
        row_lo = tk.Frame(self._label_section, bg=C["bg"])
        row_lo.pack(fill="x", pady=(4,0))
        tk.Entry(row_lo, textvariable=self._out_var, bg=C["panel"], fg=C["text"],
                 relief="flat", font=FONT_SM, insertbackground=C["accent"],
                 highlightthickness=1, highlightbackground=C["border"],
                 ).pack(side="left", fill="x", expand=True, ipady=4, padx=(0,4))
        self._mkbtn(row_lo, "...", self._browse_dir, C["panel"], C["text"]
                    ).pack(side="right", ipady=2)
        self._mkbtn(self._label_section, "ABRIR CARPETA", self._open_folder,
                    C["panel"], C["text"], wide=True
                    ).pack(fill="x", pady=(4,0), ipady=3)

        sep_l("DESTINO DEL DATASET")
        row3 = tk.Frame(self._label_section, bg=C["bg"])
        row3.pack(fill="x", pady=(4,0))
        for val, lbl in [("train","TRAIN"), ("val","VAL")]:
            tk.Radiobutton(row3, text=lbl, variable=self._split_var, value=val,
                           bg=C["bg"], fg=C["text"], selectcolor=C["panel"],
                           activebackground=C["bg"], activeforeground=C["accent"],
                           font=FONT_LABEL).pack(side="left", padx=(0,16))

        # ── Seccion CAPTURA ───────────────────────────────────────
        self._capture_section = tk.Frame(p, bg=C["bg"])
        # No se packea todavia — se gestiona en _on_mode_change

        def sep_c(label):
            tk.Label(self._capture_section, text=label, font=FONT_SM, bg=C["bg"],
                     fg=C["muted"]).pack(anchor="w", pady=(14,2))
            tk.Frame(self._capture_section, bg=C["border"], height=1).pack(fill="x")

        sep_c("NOMBRE BASE DE IMAGENES")
        name_row = tk.Frame(self._capture_section, bg=C["bg"])
        name_row.pack(fill="x", pady=(4,0))
        tk.Entry(name_row, textvariable=self._cap_name_var,
                 bg=C["panel"], fg=C["accent"], relief="flat",
                 font=FONT_MONO, insertbackground=C["accent"],
                 highlightthickness=1, highlightbackground=C["border"],
                 ).pack(side="left", fill="x", expand=True, ipady=4)
        # Preview del nombre
        self._name_preview = tk.Label(self._capture_section,
                                      text="", font=FONT_SM,
                                      bg=C["bg"], fg=C["muted"])
        self._name_preview.pack(anchor="w", pady=(2,0))
        self._cap_name_var.trace_add("write", self._update_name_preview)
        self._update_name_preview()

        sep_c("FRECUENCIA AUTO  (seg)")
        self._slider(self._capture_section, self._cap_freq_var, 0.1, 10.0, "%.1f")

        sep_c("CARPETA DE SALIDA")
        row_co = tk.Frame(self._capture_section, bg=C["bg"])
        row_co.pack(fill="x", pady=(4,0))
        tk.Entry(row_co, textvariable=self._cap_out_var, bg=C["panel"], fg=C["text"],
                 relief="flat", font=FONT_SM, insertbackground=C["accent"],
                 highlightthickness=1, highlightbackground=C["border"],
                 ).pack(side="left", fill="x", expand=True, ipady=4, padx=(0,4))
        self._mkbtn(row_co, "...", self._browse_cap_dir, C["panel"], C["text"]
                    ).pack(side="right", ipady=2)
        self._mkbtn(self._capture_section, "ABRIR CARPETA",
                    self._open_cap_folder, C["panel"], C["text"], wide=True
                    ).pack(fill="x", pady=(4,0), ipady=3)
        tk.Label(self._capture_section,
                 text="Las imagenes se guardan en: <carpeta>/unlabeled/",
                 font=FONT_SM, bg=C["bg"], fg=C["muted"], justify="left",
                 ).pack(anchor="w", pady=(4,0))

        # Inicializar estado de secciones
        # Nota: _on_mode_change() se llama desde _build_ui despues de _build_stats()

    def _update_name_preview(self, *_):
        base = self._cap_name_var.get() or "imagen"
        n    = self._cap_counter if hasattr(self, "_cap_counter") else 1
        self._name_preview.config(
            text=f"Ejemplo: {base}_{n}.jpg  |  {base}_{n+1}.jpg  ...")

    def _build_stats(self):
        bar = tk.Frame(self, bg=C["bg"], pady=7)
        bar.pack(fill="x", padx=20)
        self._stat_labeled = tk.Label(bar, text="ETIQUETADAS  0",
                                      font=FONT_LABEL, bg=C["bg"], fg=C["muted"])
        self._stat_labeled.pack(side="left", padx=(0,20))
        self._stat_labels = tk.Label(bar, text="LABELS  0",
                                     font=FONT_LABEL, bg=C["bg"], fg=C["muted"])
        self._stat_labels.pack(side="left", padx=(0,20))
        self._stat_captured = tk.Label(bar, text="SIN LABEL  0",
                                       font=FONT_LABEL, bg=C["bg"], fg=C["muted"])
        self._stat_captured.pack(side="left", padx=(0,20))
        # Countdown visible durante auto-captura
        self._countdown_lbl = tk.Label(bar, text="",
                                       font=FONT_LABEL, bg=C["bg"], fg=C["warn"])
        self._countdown_lbl.pack(side="left")
        self._badge = tk.Label(bar, text=" SIN MODELO ", font=FONT_SM,
                               bg=C["err_bg"], fg=C["danger"], padx=6, pady=2)
        self._badge.pack(side="right")
        self._cam_badge = tk.Label(bar, text=" SIN CAMARA ", font=FONT_SM,
                                   bg=C["err_bg"], fg=C["danger"], padx=6, pady=2)
        self._cam_badge.pack(side="right", padx=(0,8))
        self._mode_badge = tk.Label(bar, text=" ETIQUETADO ", font=FONT_SM,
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
    #  CAMBIO DE MODO
    # ══════════════════════════════════════════════════════════════
    def _on_mode_change(self):
        mode = self._mode_var.get()
        if mode == "label":
            self._capture_section.pack_forget()
            self._label_section.pack(fill="x")
            self._cap_btn.config(text="CAPTURAR")
            self._mode_badge.config(text=" ETIQUETADO ", bg=C["ok_bg"], fg=C["accent"])
            # Resetear contador al cambiar modo
            self._cap_counter = 1
        else:
            self._label_section.pack_forget()
            self._capture_section.pack(fill="x")
            self._cap_btn.config(text="CAPTURAR")
            self._mode_badge.config(text=" SOLO CAPTURA ", bg="#1a1a2e", fg="#6699ff")
            self._cap_counter = 1
        self._update_name_preview()
        # Detener auto si estaba corriendo
        if self._capturing:
            self._stop_auto()

    # ══════════════════════════════════════════════════════════════
    #  ACCIONES
    # ══════════════════════════════════════════════════════════════
    def _browse_dir(self):
        d = filedialog.askdirectory(title="Carpeta de salida (etiquetado)")
        if d: self._out_var.set(d)

    def _open_folder(self):
        self._open_path(self._out_var.get())

    def _browse_cap_dir(self):
        d = filedialog.askdirectory(title="Carpeta de salida (captura)")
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
        self._scan_btn.config(state="disabled", text="Escaneando...")
        self._set_status("Buscando camaras...", C["warn"])
        def _t():
            cams = list_cameras()
            self.after(0, lambda c=cams: self._on_scan_done(c))
        threading.Thread(target=_t, daemon=True).start()

    def _on_scan_done(self, cameras):
        self._cameras = cameras
        self._scan_btn.config(state="normal", text="ESCANEAR")
        menu = self._cam_combo["menu"]
        menu.delete(0, "end")
        for idx, name in cameras:
            val = f"{idx}||{name}"
            menu.add_command(label=name, command=lambda v=val: self._cam_var.set(v))
        if cameras:
            self._cam_var.set(f"{cameras[0][0]}||{cameras[0][1]}")
            self._set_status(f"{len(cameras)} camara(s) encontrada(s)", C["accent"])
        else:
            self._set_status("Sin camaras detectadas", C["danger"])

    def _get_cam_index(self):
        val = self._cam_var.get()
        return int(val.split("||")[0]) if "||" in val else 0

    def _get_cam_name(self):
        val = self._cam_var.get()
        return val.split("||",1)[1] if "||" in val else val

    def _connect_camera(self):
        if not self._cameras and not self._cam_var.get():
            messagebox.showwarning("Sin camaras","Pulsa ESCANEAR primero.")
            return
        self._stop_feed()
        self._conn_btn.config(state="disabled", text="Conectando...")
        self._set_status("Abriendo camara...", C["warn"])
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
        self._conn_btn.config(state="normal", text="RECONECTAR")
        self._cam_badge.config(text=f" {short} ", bg=C["ok_bg"], fg=C["accent"])
        self._set_status(f"Conectado via {backend}", C["accent"])
        while not self._frame_q.empty():
            try: self._frame_q.get_nowait()
            except: pass
        self._live = True
        threading.Thread(target=self._frame_reader, daemon=True).start()
        self._schedule_feed()

    def _on_camera_error(self, exc):
        self._conn_btn.config(state="normal", text="CONECTAR")
        self._set_status("Error de camara", C["danger"])
        messagebox.showerror("Error al abrir la camara", str(exc))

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
            messagebox.showerror("Falta dependencia","pip install ultralytics"); return
        self._load_btn.config(state="disabled", text="Cargando...")
        self._set_status("Cargando modelo...", C["warn"])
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
        self._load_btn.config(state="normal", text="MODELO LISTO")
        self._badge.config(text=" MODELO ACTIVO ", bg=C["ok_bg"], fg=C["accent"])
        self._model_loaded = True
        if not self._cls_entries:
            # Agregar clase por defecto si la lista esta vacia
            self._add_class(idx=0, name="safety glasses")
        else:
            self._push_classes_to_model()
        self._refresh_cls_counter()
        n = len(self._cls_entries)
        self._set_status(f"YOLOv8-World listo — {n} clase(s) activas", C["accent"])

    # _cls_entries: lista de {"idx":int, "name":str, "conf_var":DoubleVar, "row":Frame}

    def _add_class(self, idx=None, name=None):
        """Agrega clase con indice manual. Si idx/name son None lee del entry."""
        cls_name = (name or self._cls_entry.get()).strip()
        cls_idx  = idx if idx is not None else self._new_idx_var.get()
        if not cls_name:
            return
        # No duplicar nombre
        if cls_name in [e["name"] for e in self._cls_entries]:
            self._cls_entry.delete(0, "end")
            self._set_status(f"'{cls_name}' ya existe", C["warn"])
            return
        self._cls_entry.delete(0, "end")
        self._cls_empty_lbl.pack_forget()

        conf_var = tk.DoubleVar(value=0.25)
        conf_var.trace_add("write", lambda *_: self._push_classes_to_model())

        row = tk.Frame(self._cls_list_inner, bg=C["panel"])
        row.pack(fill="x", padx=2, pady=1)

        # Boton eliminar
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

        # Spinbox de indice (editable en cualquier momento)
        idx_var = tk.IntVar(value=cls_idx)
        idx_var.trace_add("write", lambda *_: self._push_classes_to_model())
        tk.Spinbox(row, from_=0, to=99, textvariable=idx_var, width=4,
                   bg=C["panel2"], fg=C["warn"], relief="flat",
                   font=FONT_MONO, buttonbackground=C["border"]
                   ).pack(side="left", padx=(2,4))

        # Nombre
        tk.Label(row, text=cls_name, bg=C["panel"], fg=C["text"],
                 font=FONT_LABEL, anchor="w").pack(side="left", fill="x", expand=True)

        # Slider de confianza individual
        conf_lbl = tk.Label(row, text="%.2f" % conf_var.get(),
                            bg=C["panel"], fg=C["accent"], font=FONT_MONO, width=4)
        conf_lbl.pack(side="right", padx=(0,3))
        tk.Scale(row, variable=conf_var, from_=0.05, to=0.95,
                 resolution=0.01, orient="horizontal", showvalue=False,
                 command=lambda v, l=conf_lbl: l.config(text="%.2f" % float(v)),
                 bg=C["panel"], troughcolor=C["border"], highlightthickness=0,
                 activebackground=C["accent"], sliderlength=10, sliderrelief="flat",
                 length=70).pack(side="right")

        # Auto-incrementar idx para la proxima clase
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
        self._req_lbl.config(text=f"{n} clase(s)", fg=color)

    def _push_classes_to_model(self):
        """Construye lista ordenada por indice y aplica al modelo."""
        if not self._cls_entries:
            return
        # Ordenar por indice definido por el usuario
        ordered = sorted(self._cls_entries, key=lambda e: e["idx_var"].get())
        classes  = [e["name"] for e in ordered]
        if self.labeler and self.labeler.model:
            self.labeler.update_classes(classes)
            self.labeler._write_yaml_indexed(
                {e["idx_var"].get(): e["name"] for e in self._cls_entries})

    def _apply_suggestion(self, classes_list):
        """classes_list: lista de (idx, nombre)."""
        for idx, name in classes_list:
            if name not in [e["name"] for e in self._cls_entries]:
                self._new_idx_var.set(idx)
                self._add_class(idx=idx, name=name)

    def _parse_classes_from_text(self):
        """Compat: devuelve nombres de clases activas ordenadas por indice."""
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
        self._load_btn.config(state="normal", text="CARGAR YOLOv8-World")
        self._set_status("Error al cargar modelo", C["danger"])
        messagebox.showerror("Error al cargar modelo", str(exc))

    # ── Captura unica (manual) ────────────────────────────────────
    def _capture_once(self):
        if not self.labeler or not self._live:
            messagebox.showwarning("Sin camara","Conecta la camara primero."); return
        mode = self._mode_var.get()
        if mode == "label":
            if not self._validate_label_ready():
                return
            threading.Thread(target=self._do_label_capture, daemon=True).start()
        else:
            threading.Thread(target=self._do_raw_capture, daemon=True).start()

    def _validate_label_ready(self):
        if not self._model_loaded or not self.labeler or not self.labeler.model:
            messagebox.showwarning("Sin modelo","Carga el modelo YOLOv8-World primero.")
            return False
        if not self._parse_classes_from_text():
            messagebox.showwarning("Sin clases","Escribe y aplica al menos una clase.")
            return False
        return True

    def _do_label_capture(self):
        try:
            req      = self._get_required_classes()
            conf_map = {e["name"]: e["conf_var"].get() for e in self._cls_entries}
            # Mapa nombre->indice manual para escribir el label correcto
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
            self._set_status(f"Guardado {n_boxes} bbox  [{det_str}]", C["accent"])
        else:
            if dets:
                det_str = "  ".join(f"{k}:{v}" for k,v in dets.items())
                self._set_status(f"Detectado pero no guardado: {det_str}", C["warn"])
            else:
                self._set_status("Sin deteccion", C["danger"])

    def _do_raw_capture(self):
        try:
            # Usar carpeta especifica de captura si esta definida
            cap_out = self._cap_out_var.get().strip()
            if cap_out and self.labeler:
                self.labeler.output_dir = Path(cap_out)
                (self.labeler.output_dir / "unlabeled").mkdir(parents=True, exist_ok=True)
            base = self._cap_name_var.get().strip() or "imagen"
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
                f"Guardada: {self._cap_name_var.get()}_{new_counter-1}.jpg",
                C["accent"])
        else:
            self._set_status("No se pudo leer frame", C["danger"])

    # ── Auto-captura ──────────────────────────────────────────────
    def _toggle_auto(self):
        if not self._capturing:
            if not self.labeler or not self._live:
                messagebox.showwarning("Sin camara","Conecta la camara primero."); return
            if self._mode_var.get() == "label" and not self._validate_label_ready():
                return
            self._capturing = True
            self._auto_btn.config(text="DETENER", bg=C["danger"], fg="#fff")
            self._run_auto()
        else:
            self._stop_auto()

    def _run_auto(self):
        """Dispara una captura y programa el proximo ciclo con countdown."""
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
        """Actualiza el label de countdown cada 100ms."""
        if not self._capturing:
            self._countdown_lbl.config(text="")
            return
        import time as _time
        remaining = self._auto_next_t - _time.time()
        if remaining < 0:
            remaining = 0
        self._countdown_lbl.config(
            text=f"proxima captura: {remaining:.1f}s", fg=C["warn"])
        self.after(100, self._tick_countdown)

    def _stop_auto(self):
        self._capturing = False
        if self._auto_job:
            self.after_cancel(self._auto_job)
            self._auto_job = None
        self._countdown_lbl.config(text="")
        self._auto_btn.config(text="AUTO", bg=C["panel"], fg=C["accent"])
        self._set_status("Auto-captura detenida")

    def _set_status(self, msg, color=None):
        self._status_lbl.config(text=msg, fg=color or C["muted"])

    def _update_stats(self):
        if self.labeler:
            self._stat_labeled.config(
                text=f"ETIQUETADAS  {self.labeler.frame_count}", fg=C["text"])
            self._stat_labels.config(
                text=f"LABELS  {self.labeler.label_count}", fg=C["accent"])
            self._stat_captured.config(
                text=f"SIN LABEL  {self.labeler.capture_count}", fg="#6699ff")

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