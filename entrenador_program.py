"""
Entrenador YOLO — Interfaz grafica para entrenar YOLOv8.

Instalacion:
    pip install ultralytics

Uso:
    python entrenador_yolo.py
"""

import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext
import threading
import sys, io, json, re, shutil
from pathlib import Path
from collections import defaultdict

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False

# ══════════════════════════════════════════════════════════════════
#  TEMA
# ══════════════════════════════════════════════════════════════════
C = {
    "bg":      "#0a0a0a", "panel":   "#111111", "panel2":  "#181818",
    "border":  "#222222", "accent":  "#00e5a0", "accent2": "#00a870",
    "danger":  "#ff4560", "text":    "#e0e0e0", "muted":   "#444444",
    "muted2":  "#2a2a2a", "ok_bg":   "#0d2e20", "err_bg":  "#2e0d14",
    "warn":    "#f5a623",
}
FONT_MONO  = ("Courier New", 10)
FONT_LABEL = ("Courier New", 9)
FONT_SM    = ("Courier New", 8)
FONT_TITLE = ("Courier New", 13, "bold")
FONT_LOG   = ("Courier New", 8)

BASE_MODELS = [
    ("yolov8n.pt", "YOLOv8n  Nano",   "6 MB",  "Mas rapido"),
    ("yolov8s.pt", "YOLOv8s  Small",  "22 MB", "Recomendado"),
    ("yolov8m.pt", "YOLOv8m  Medium", "52 MB", "Mas preciso"),
    ("yolov8l.pt", "YOLOv8l  Large",  "87 MB", "GPU fuerte"),
]

MODELS_DIR       = Path(__file__).parent / "yolo_models"
APP_CACHE_FILE   = Path.home() / ".yolo_trainer_cache.json"
ULTRALYTICS_CACHE= Path.home() / ".cache" / "ultralytics"


# ══════════════════════════════════════════════════════════════════
#  GESTION DE MODELOS
# ══════════════════════════════════════════════════════════════════
def ensure_models_dir():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

def is_model_downloaded(filename):
    for d in [MODELS_DIR, ULTRALYTICS_CACHE, Path(".")]:
        p = d / filename
        if p.exists():
            return str(p)
    return None

def copy_to_local_cache(filename):
    ensure_models_dir()
    local = MODELS_DIR / filename
    if local.exists():
        return str(local)
    for d in [ULTRALYTICS_CACHE, Path(".")]:
        src = d / filename
        if src.exists():
            try:
                shutil.copy2(str(src), str(local))
                return str(local)
            except Exception:
                pass
    return None

def model_path_for_training(filename):
    ensure_models_dir()
    local = MODELS_DIR / filename
    if local.exists():
        return str(local)
    return filename


# ══════════════════════════════════════════════════════════════════
#  CACHE
# ══════════════════════════════════════════════════════════════════
def load_app_cache():
    try:
        if APP_CACHE_FILE.exists():
            return json.loads(APP_CACHE_FILE.read_text(encoding="utf-8"))
    except Exception:
        pass
    return {}

def save_app_cache(data):
    try:
        APP_CACHE_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")
    except Exception:
        pass


# ══════════════════════════════════════════════════════════════════
#  LOG REDIRECTOR
# ══════════════════════════════════════════════════════════════════
class LogRedirector(io.TextIOBase):
    def __init__(self, widget, tag="normal", on_line=None):
        self._widget  = widget
        self._tag     = tag
        self._on_line = on_line   # callback(line:str) para parsear metricas

    def write(self, text):
        if text:
            self._widget.after(0, self._append, text)
            if self._on_line and "\n" in text:
                for line in text.splitlines():
                    if line.strip():
                        self._widget.after(0, self._on_line, line)
        return len(text)

    def _append(self, text):
        self._widget.config(state="normal")
        self._widget.insert("end", text, self._tag)
        self._widget.see("end")
        self._widget.config(state="disabled")

    def flush(self):
        pass


# ══════════════════════════════════════════════════════════════════
#  CHART CANVAS (dibuja curvas de metrica en tkinter)
# ══════════════════════════════════════════════════════════════════
class MetricChart(tk.Canvas):
    """
    Canvas que dibuja series de metricas en tiempo real.
    Soporta multiples series con colores distintos.
    """
    PAD = 36

    def __init__(self, parent, height=160, **kw):
        super().__init__(parent, bg=C["panel2"], highlightthickness=0,
                         height=height, **kw)
        self._series  = {}   # {label: [float, ...]}
        self._colors  = {}
        self._palette = [C["accent"], C["warn"], "#6699ff", "#ff99cc",
                         "#99ffcc", "#ffcc66"]
        self._color_idx = 0
        self.bind("<Configure>", lambda e: self._redraw())

    def add_point(self, label, value):
        if label not in self._series:
            self._series[label] = []
            self._colors[label] = self._palette[
                self._color_idx % len(self._palette)]
            self._color_idx += 1
        self._series[label].append(float(value))
        self._redraw()

    def clear(self):
        self._series.clear()
        self._colors.clear()
        self._color_idx = 0
        self.delete("all")

    def _redraw(self):
        self.delete("all")
        w = self.winfo_width()
        h = self.winfo_height()
        if w < 10 or h < 10:
            return
        if not self._series:
            self.create_text(w//2, h//2, text="Sin datos aun",
                             fill=C["muted"], font=FONT_SM)
            return

        pad = self.PAD
        cw  = w - pad*2
        ch  = h - pad - 10

        # Calcular rango global
        all_vals = [v for s in self._series.values() for v in s]
        vmin = min(0.0, min(all_vals))
        vmax = max(0.001, max(all_vals))
        vrange = vmax - vmin or 1
        max_pts = max(len(s) for s in self._series.values())

        # Grid horizontal
        for i in range(5):
            y = pad + ch - int(ch * i / 4)
            v = vmin + vrange * i / 4
            self.create_line(pad, y, w-pad, y, fill=C["muted2"], dash=(2,4))
            self.create_text(pad-4, y, text=f"{v:.2f}",
                             anchor="e", fill=C["muted"], font=FONT_SM)

        # Eje X
        self.create_line(pad, pad+ch, w-pad, pad+ch, fill=C["muted"])
        self.create_line(pad, pad, pad, pad+ch, fill=C["muted"])

        # Series
        for label, vals in self._series.items():
            if len(vals) < 2:
                continue
            color = self._colors[label]
            pts = []
            for i, v in enumerate(vals):
                x = pad + int(cw * i / max(max_pts-1, 1))
                y = pad + ch - int(ch * (v - vmin) / vrange)
                pts.extend([x, y])
            self.create_line(*pts, fill=color, width=2, smooth=True)
            # Ultimo valor
            x_last = pad + int(cw * (len(vals)-1) / max(max_pts-1, 1))
            y_last = pad + ch - int(ch * (vals[-1] - vmin) / vrange)
            self.create_oval(x_last-3, y_last-3, x_last+3, y_last+3,
                             fill=color, outline="")

        # Leyenda
        lx = pad + 4
        for label, color in self._colors.items():
            self.create_rectangle(lx, 4, lx+10, 14, fill=color, outline="")
            self.create_text(lx+13, 9, text=label, anchor="w",
                             fill=C["text"], font=FONT_SM)
            lx += len(label)*6 + 24


# ══════════════════════════════════════════════════════════════════
#  COLAPSABLE
# ══════════════════════════════════════════════════════════════════
class Collapsible(tk.Frame):
    def __init__(self, parent, title, **kw):
        super().__init__(parent, bg=C["bg"], **kw)
        self._expanded = False
        hdr = tk.Frame(self, bg=C["panel2"],
                       highlightbackground=C["border"], highlightthickness=1)
        hdr.pack(fill="x")
        self._arrow = tk.Label(hdr, text="▶", bg=C["panel2"],
                               fg=C["accent"], font=FONT_SM, width=2)
        self._arrow.pack(side="left", padx=(6,0))
        tk.Label(hdr, text=title, bg=C["panel2"], fg=C["text"],
                 font=FONT_SM).pack(side="left", padx=4, pady=5)
        hdr.bind("<Button-1>", lambda e: self.toggle())
        self._arrow.bind("<Button-1>", lambda e: self.toggle())
        self.body = tk.Frame(self, bg=C["bg"])

    def toggle(self):
        if self._expanded:
            self.body.pack_forget()
            self._arrow.config(text="▶")
            self._expanded = False
        else:
            self.body.pack(fill="x", pady=(2,0))
            self._arrow.config(text="▼")
            self._expanded = True


# ══════════════════════════════════════════════════════════════════
#  APLICACION
# ══════════════════════════════════════════════════════════════════
class TrainerApp(tk.Tk):

    def __init__(self):
        super().__init__()
        self.title("YOLO TRAINER")
        self.configure(bg=C["bg"])
        self.geometry("1250x800")
        self.minsize(1000, 660)

        self._cache = load_app_cache()

        # ── Variables basicas ─────────────────────────────────────
        self._mode_var      = tk.StringVar(value=self._cache.get("mode","scratch"))
        self._yaml_path     = tk.StringVar(value=self._cache.get("yaml_path",""))
        self._output_dir    = tk.StringVar(value=self._cache.get("output_dir",
                                           str(Path.home()/"yolo_runs")))
        self._run_name      = tk.StringVar(value=self._cache.get("run_name","mi_modelo"))
        self._model_var     = tk.StringVar(value=self._cache.get("model","yolov8s.pt"))
        self._finetune_ckpt = tk.StringVar(value=self._cache.get("finetune_ckpt",""))
        self._resume_ckpt   = tk.StringVar(value=self._cache.get("resume_ckpt",""))
        self._resume_var    = tk.BooleanVar(value=False)
        self._epochs_var    = tk.IntVar(value=self._cache.get("epochs",50))
        self._imgsz_var     = tk.IntVar(value=self._cache.get("imgsz",640))
        self._batch_var     = tk.IntVar(value=self._cache.get("batch",16))
        self._patience_var  = tk.IntVar(value=self._cache.get("patience",20))
        self._workers_var   = tk.IntVar(value=self._cache.get("workers",4))
        self._lr_var        = tk.DoubleVar(value=self._cache.get("lr",0.01))
        self._device_var    = tk.StringVar(value=self._cache.get("device","cpu"))
        self._amp_var       = tk.BooleanVar(value=self._cache.get("amp",True))
        self._cache_imgs    = tk.BooleanVar(value=self._cache.get("cache_imgs",False))
        self._freeze_var    = tk.IntVar(value=self._cache.get("freeze",0))
        # Avanzadas
        self._optimizer_var  = tk.StringVar(value=self._cache.get("optimizer","SGD"))
        self._lrf_var        = tk.DoubleVar(value=self._cache.get("lrf",0.01))
        self._momentum_var   = tk.DoubleVar(value=self._cache.get("momentum",0.937))
        self._decay_var      = tk.DoubleVar(value=self._cache.get("weight_decay",0.0005))
        self._warmup_ep_var  = tk.DoubleVar(value=self._cache.get("warmup_epochs",3.0))
        self._warmup_mom_var = tk.DoubleVar(value=self._cache.get("warmup_momentum",0.8))
        self._dropout_var    = tk.DoubleVar(value=self._cache.get("dropout",0.0))
        self._label_smooth   = tk.DoubleVar(value=self._cache.get("label_smoothing",0.0))
        self._overlap_mask   = tk.BooleanVar(value=self._cache.get("overlap_mask",True))
        self._cos_lr_var     = tk.BooleanVar(value=self._cache.get("cos_lr",False))
        self._close_mosaic   = tk.IntVar(value=self._cache.get("close_mosaic",10))
        self._mosaic_var     = tk.DoubleVar(value=self._cache.get("mosaic",1.0))
        self._mixup_var      = tk.DoubleVar(value=self._cache.get("mixup",0.0))
        self._degrees_var    = tk.DoubleVar(value=self._cache.get("degrees",0.0))
        self._translate_var  = tk.DoubleVar(value=self._cache.get("translate",0.1))
        self._scale_var      = tk.DoubleVar(value=self._cache.get("scale",0.5))
        self._flipud_var     = tk.DoubleVar(value=self._cache.get("flipud",0.0))
        self._fliplr_var     = tk.DoubleVar(value=self._cache.get("fliplr",0.5))
        self._hsv_h_var      = tk.DoubleVar(value=self._cache.get("hsv_h",0.015))
        self._hsv_s_var      = tk.DoubleVar(value=self._cache.get("hsv_s",0.7))
        self._hsv_v_var      = tk.DoubleVar(value=self._cache.get("hsv_v",0.4))
        self._copy_paste_var = tk.DoubleVar(value=self._cache.get("copy_paste",0.0))

        self._training    = False
        self._model_btns  = {}
        # Datos de metricas para el chart
        self._chart_data  = defaultdict(list)   # {serie: [val, ...]}

        ensure_models_dir()
        self._build_ui()
        self._detect_device()
        self._refresh_model_badges()
        self._on_mode_change()

    # ══════════════════════════════════════════════════════════════
    #  UI
    # ══════════════════════════════════════════════════════════════
    def _build_ui(self):
        top = tk.Frame(self, bg=C["bg"], pady=8)
        top.pack(fill="x", padx=20)
        tk.Label(top, text="YOLO TRAINER", font=FONT_TITLE,
                 bg=C["bg"], fg=C["accent"]).pack(side="left")
        self._device_lbl = tk.Label(top, text="detectando...",
                                    font=FONT_SM, bg=C["bg"], fg=C["muted"])
        self._device_lbl.pack(side="right")
        tk.Label(top, text=f"modelos: {MODELS_DIR}",
                 font=FONT_SM, bg=C["bg"], fg=C["muted"],
                 cursor="hand2").pack(side="right", padx=(0,16))

        tk.Frame(self, bg=C["border"], height=1).pack(fill="x")

        center = tk.Frame(self, bg=C["bg"])
        center.pack(fill="both", expand=True, padx=14, pady=10)

        # ── Panel izquierdo: log + chart ──────────────────────────
        left = tk.Frame(center, bg=C["panel"],
                        highlightbackground=C["border"], highlightthickness=1)
        left.pack(side="left", fill="both", expand=True, padx=(0,12))

        log_hdr = tk.Frame(left, bg=C["panel"])
        log_hdr.pack(fill="x", padx=8, pady=(8,4))
        tk.Label(log_hdr, text="LOG DE ENTRENAMIENTO", font=FONT_SM,
                 bg=C["panel"], fg=C["muted"]).pack(side="left")
        self._btn(log_hdr, "LIMPIAR", self._clear_log,
                  C["panel2"], C["muted"]).pack(side="right")

        # Chart de metricas encima del log
        chart_frame = tk.Frame(left, bg=C["panel2"],
                               highlightbackground=C["border"], highlightthickness=1)
        chart_frame.pack(fill="x", padx=8, pady=(0,4))
        chart_hdr = tk.Frame(chart_frame, bg=C["panel2"])
        chart_hdr.pack(fill="x", padx=6, pady=(4,0))
        tk.Label(chart_hdr, text="METRICAS EN TIEMPO REAL",
                 font=FONT_SM, bg=C["panel2"], fg=C["muted"]).pack(side="left")
        self._btn(chart_hdr, "LIMPIAR", self._clear_chart,
                  C["panel2"], C["muted"]).pack(side="right")
        self._chart = MetricChart(chart_frame, height=170)
        self._chart.pack(fill="x", padx=4, pady=(2,6))

        # Log (ocupa el resto del espacio)
        self._log_w = scrolledtext.ScrolledText(
            left, bg=C["panel2"], fg=C["text"], font=FONT_LOG,
            relief="flat", highlightthickness=0,
            state="disabled", wrap="none",
        )
        self._log_w.tag_config("ok",   foreground=C["accent"])
        self._log_w.tag_config("err",  foreground=C["danger"])
        self._log_w.tag_config("warn", foreground=C["warn"])
        self._log_w.pack(fill="both", expand=True, padx=8, pady=(0,4))

        # Botones
        bot = tk.Frame(left, bg=C["panel"], pady=6)
        bot.pack(side="bottom", fill="x", padx=8, pady=(0,6))
        self._train_btn = self._btn(bot, "INICIAR ENTRENAMIENTO",
                                    self._toggle_train, C["accent"], C["bg"], wide=True)
        self._train_btn.pack(fill="x", ipady=7)
        self._progress_lbl = tk.Label(bot, text="", font=FONT_SM,
                                      bg=C["panel"], fg=C["muted"])
        self._progress_lbl.pack(pady=(4,0))

        # ── Panel derecho: controles ──────────────────────────────
        right = tk.Frame(center, bg=C["bg"], width=310)
        right.pack(side="right", fill="y")
        right.pack_propagate(False)
        self._build_scrollable(right)

        tk.Frame(self, bg=C["border"], height=1).pack(fill="x")
        self._build_status_bar()

        sys.stdout = LogRedirector(self._log_w, on_line=self._parse_metric_line)
        sys.stderr = LogRedirector(self._log_w, tag="err")

    def _build_scrollable(self, p):
        canvas = tk.Canvas(p, bg=C["bg"], highlightthickness=0)
        sb = tk.Scrollbar(p, orient="vertical", command=canvas.yview,
                          bg=C["panel"], troughcolor=C["muted2"],
                          relief="flat", width=8)
        canvas.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        inner = tk.Frame(canvas, bg=C["bg"])
        win = canvas.create_window((0,0), window=inner, anchor="nw")
        inner.bind("<Configure>", lambda e: canvas.configure(
            scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda e: canvas.itemconfig(win, width=e.width))
        canvas.bind_all("<MouseWheel>",
            lambda e: canvas.yview_scroll(int(-1*(e.delta/120)), "units"))
        self._fill_controls(inner)

    # ══════════════════════════════════════════════════════════════
    #  CONTROLES
    # ══════════════════════════════════════════════════════════════
    def _fill_controls(self, p):
        def sep(txt):
            tk.Label(p, text=txt, font=FONT_SM, bg=C["bg"],
                     fg="#7eb8f7").pack(anchor="w", pady=(14,2), padx=4)
            tk.Frame(p, bg=C["border"], height=1).pack(fill="x", padx=4)

        # ── MODO ─────────────────────────────────────────────────
        sep("MODO DE ENTRENAMIENTO")
        mf = tk.Frame(p, bg=C["panel"],
                      highlightbackground=C["border"], highlightthickness=1)
        mf.pack(fill="x", padx=4, pady=(4,0))
        for val, txt, sub in [
            ("scratch",  "ENTRENAMIENTO NUEVO",  "Desde pesos COCO base"),
            ("finetune", "FINE-TUNING",           "Continuar tu propio modelo"),
        ]:
            tk.Radiobutton(
                mf, text=f"  {txt}\n  {sub}",
                variable=self._mode_var, value=val,
                command=self._on_mode_change,
                bg=C["panel"], fg=C["text"], selectcolor=C["ok_bg"],
                activebackground=C["panel"], activeforeground=C["accent"],
                font=FONT_SM, justify="left",
            ).pack(anchor="w", padx=8, pady=6)
            if val == "scratch":
                tk.Frame(mf, bg=C["border"], height=1).pack(fill="x", padx=8)

        # ── Seccion SCRATCH (solo visible en modo nuevo) ──────────
        self._scratch_section = tk.Frame(p, bg=C["bg"])
        self._scratch_section.pack(fill="x")

        def sep_s(txt):
            tk.Label(self._scratch_section, text=txt, font=FONT_SM,
                     bg=C["bg"], fg="#7eb8f7").pack(anchor="w", pady=(14,2), padx=4)
            tk.Frame(self._scratch_section, bg=C["border"], height=1).pack(fill="x", padx=4)

        sep_s("MODELO BASE")
        for filename, name, size, desc in BASE_MODELS:
            row = tk.Frame(self._scratch_section, bg=C["bg"])
            row.pack(fill="x", padx=4, pady=2)
            rb = tk.Radiobutton(row, text=name, variable=self._model_var,
                                value=filename, command=self._save_cache,
                                bg=C["bg"], fg=C["text"], selectcolor=C["panel"],
                                activebackground=C["bg"], activeforeground=C["accent"],
                                font=FONT_LABEL, width=14, anchor="w")
            rb.pack(side="left")
            badge = tk.Label(row, text="", font=FONT_SM, bg=C["bg"], padx=4)
            badge.pack(side="right")
            tk.Label(row, text=desc, font=FONT_SM,
                     bg=C["bg"], fg=C["muted"]).pack(side="left")
            self._model_btns[filename] = (rb, badge)

        sep_s("NOMBRE DEL MODELO")
        name_row = tk.Frame(self._scratch_section, bg=C["bg"])
        name_row.pack(fill="x", padx=4, pady=(4,0))
        tk.Entry(name_row, textvariable=self._run_name,
                 bg=C["panel"], fg=C["accent"], relief="flat",
                 font=FONT_MONO, insertbackground=C["accent"],
                 highlightthickness=1, highlightbackground=C["border"],
                 ).pack(fill="x", ipady=4)
        tk.Label(self._scratch_section,
                 text="El modelo se guardara en:\noutput/<nombre>/weights/best.pt",
                 font=FONT_SM, bg=C["bg"], fg=C["muted"],
                 justify="left").pack(anchor="w", padx=4, pady=(2,0))

        # ── Seccion FINETUNE (solo visible en modo finetune) ──────
        self._finetune_section = tk.Frame(p, bg=C["bg"])
        # No se packea todavia

        def sep_f(txt):
            tk.Label(self._finetune_section, text=txt, font=FONT_SM,
                     bg=C["bg"], fg="#7eb8f7").pack(anchor="w", pady=(14,2), padx=4)
            tk.Frame(self._finetune_section, bg=C["border"], height=1).pack(fill="x", padx=4)

        sep_f("MODELO A AFINAR")
        self._build_path_row(self._finetune_section, self._finetune_ckpt,
                             self._browse_finetune, "Tu best.pt / modelo entrenado")
        tk.Label(self._finetune_section,
                 text="Selecciona el .pt que quieres seguir entrenando.",
                 font=FONT_SM, bg=C["bg"], fg=C["muted"],
                 justify="left").pack(anchor="w", padx=4, pady=(4,0))
        self._build_spinrow(self._finetune_section, "Congelar capas",
                            self._freeze_var, 0, 24, 1)
        tk.Label(self._finetune_section,
                 text="0 = entrenar todas las capas.\nValores altos = solo reentrenar cabeza.",
                 font=FONT_SM, bg=C["bg"], fg=C["muted"],
                 justify="left").pack(anchor="w", padx=4, pady=(2,0))

        sep_f("REANUDAR INTERRUMPIDO")
        rr = tk.Frame(self._finetune_section, bg=C["bg"])
        rr.pack(fill="x", padx=4, pady=(4,0))
        tk.Checkbutton(rr, text="Reanudar desde ultimo checkpoint",
                       variable=self._resume_var,
                       bg=C["bg"], fg=C["text"], selectcolor=C["panel"],
                       activebackground=C["bg"], activeforeground=C["accent"],
                       font=FONT_LABEL).pack(anchor="w")
        self._build_path_row(self._finetune_section, self._resume_ckpt,
                             self._browse_checkpoint)

        # ── Comun a ambos modos ───────────────────────────────────
        sep("DATASET  (dataset.yaml)")
        self._build_path_row(p, self._yaml_path, self._browse_yaml)

        sep("CARPETA DE SALIDA")
        self._build_path_row(p, self._output_dir, self._browse_output)

        # ── HIPERPARAMETROS ───────────────────────────────────────
        sep("HIPERPARAMETROS")
        for label, var, lo, hi, step in [
            ("Epocas",      self._epochs_var,   1,  500, 1),
            ("Imagen (px)", self._imgsz_var,    32, 1280, 32),
            ("Batch size",  self._batch_var,    1,  128, 1),
            ("Patience",    self._patience_var, 1,  200, 1),
            ("Workers",     self._workers_var,  0,  16,  1),
        ]:
            self._build_spinrow(p, label, var, lo, hi, step)
        self._build_slider_row(p, "LR inicial",
                               self._lr_var, 0.0001, 0.1, 0.0001, "%.4f")

        sep("DISPOSITIVO")
        dr = tk.Frame(p, bg=C["bg"])
        dr.pack(fill="x", padx=4, pady=(4,0))
        for val, lbl in [("cpu","CPU"),("0","GPU 0"),("0,1","GPU 0+1")]:
            tk.Radiobutton(dr, text=lbl, variable=self._device_var, value=val,
                           command=self._save_cache,
                           bg=C["bg"], fg=C["text"], selectcolor=C["panel"],
                           activebackground=C["bg"], activeforeground=C["accent"],
                           font=FONT_LABEL).pack(side="left", padx=(0,10))

        sep("OPCIONES")
        for var, txt in [(self._amp_var,    "AMP — precision mixta (GPU)"),
                         (self._cache_imgs, "Cachear imagenes en RAM")]:
            tk.Checkbutton(p, text=txt, variable=var, command=self._save_cache,
                           bg=C["bg"], fg=C["text"], selectcolor=C["panel"],
                           activebackground=C["bg"], activeforeground=C["accent"],
                           font=FONT_SM).pack(anchor="w", padx=6, pady=2)

        # ── OPCIONES AVANZADAS colapsables ────────────────────────
        tk.Frame(p, bg=C["border"], height=1).pack(fill="x", padx=4, pady=(14,6))
        tk.Label(p, text="OPCIONES AVANZADAS", font=FONT_SM,
                 bg=C["bg"], fg=C["muted"]).pack(anchor="w", padx=4, pady=(0,4))

        col_opt = Collapsible(p, "  OPTIMIZER & LR SCHEDULER")
        col_opt.pack(fill="x", padx=4, pady=(0,4))
        b = col_opt.body
        or_ = tk.Frame(b, bg=C["bg"])
        or_.pack(fill="x", pady=(6,0))
        tk.Label(or_, text="Optimizer", bg=C["bg"], fg=C["text"],
                 font=FONT_LABEL, width=16, anchor="w").pack(side="left")
        om = tk.OptionMenu(or_, self._optimizer_var,
                           "SGD","Adam","AdamW","RMSProp","auto")
        om.config(bg=C["panel"], fg=C["text"], relief="flat",
                  activebackground=C["border"], font=FONT_SM,
                  highlightthickness=0)
        om["menu"].config(bg=C["panel"], fg=C["text"], font=FONT_SM)
        om.pack(side="right")
        self._build_slider_row(b,"LR final (lrf)", self._lrf_var,0.0001,0.1,0.0001,"%.4f")
        self._build_slider_row(b,"Momentum",self._momentum_var,0.5,0.999,0.001,"%.3f")
        self._build_slider_row(b,"Weight decay",self._decay_var,0.0,0.01,0.0001,"%.4f")
        self._build_slider_row(b,"Warmup epochs",self._warmup_ep_var,0.0,10.0,0.1,"%.1f")
        self._build_slider_row(b,"Warmup momentum",self._warmup_mom_var,0.0,1.0,0.01,"%.2f")
        self._build_spinrow(b,"Close mosaic ep",self._close_mosaic,0,100,1)
        cr = tk.Frame(b, bg=C["bg"])
        cr.pack(fill="x", padx=4, pady=(6,4))
        tk.Checkbutton(cr, text="Cosine LR scheduler",
                       variable=self._cos_lr_var, command=self._save_cache,
                       bg=C["bg"], fg=C["text"], selectcolor=C["panel"],
                       activebackground=C["bg"], activeforeground=C["accent"],
                       font=FONT_SM).pack(anchor="w")

        col_reg = Collapsible(p, "  REGULARIZACION")
        col_reg.pack(fill="x", padx=4, pady=(0,4))
        b2 = col_reg.body
        self._build_slider_row(b2,"Dropout",self._dropout_var,0.0,0.9,0.01,"%.2f")
        self._build_slider_row(b2,"Label smoothing",self._label_smooth,0.0,0.5,0.01,"%.2f")
        or2 = tk.Frame(b2, bg=C["bg"])
        or2.pack(fill="x", padx=4, pady=(6,4))
        tk.Checkbutton(or2, text="Overlap mask",
                       variable=self._overlap_mask, command=self._save_cache,
                       bg=C["bg"], fg=C["text"], selectcolor=C["panel"],
                       activebackground=C["bg"], activeforeground=C["accent"],
                       font=FONT_SM).pack(anchor="w")

        col_aug = Collapsible(p, "  AUGMENTATION")
        col_aug.pack(fill="x", padx=4, pady=(0,4))
        b3 = col_aug.body
        for lbl, var, lo, hi, res, fmt in [
            ("Mosaic",     self._mosaic_var,    0.0,1.0,0.01,"%.2f"),
            ("Mixup",      self._mixup_var,     0.0,1.0,0.01,"%.2f"),
            ("Copy-paste", self._copy_paste_var,0.0,1.0,0.01,"%.2f"),
            ("Degrees",    self._degrees_var,   0.0,180,0.5, "%.1f"),
            ("Translate",  self._translate_var, 0.0,0.9,0.01,"%.2f"),
            ("Scale",      self._scale_var,     0.0,0.9,0.01,"%.2f"),
            ("Flip UD",    self._flipud_var,    0.0,1.0,0.01,"%.2f"),
            ("Flip LR",    self._fliplr_var,    0.0,1.0,0.01,"%.2f"),
            ("HSV Hue",    self._hsv_h_var,     0.0,0.1,0.001,"%.3f"),
            ("HSV Sat",    self._hsv_s_var,     0.0,1.0,0.01,"%.2f"),
            ("HSV Val",    self._hsv_v_var,     0.0,1.0,0.01,"%.2f"),
        ]:
            self._build_slider_row(b3, lbl, var, lo, hi, res, fmt)

        tk.Frame(p, bg=C["bg"], height=20).pack()

    # ══════════════════════════════════════════════════════════════
    #  MODO: mostrar/ocultar secciones
    # ══════════════════════════════════════════════════════════════
    def _on_mode_change(self):
        mode = self._mode_var.get()
        if mode == "scratch":
            self._finetune_section.pack_forget()
            self._scratch_section.pack(fill="x", after=None)
            if self._lr_var.get() < 0.005:
                self._lr_var.set(0.01)
            self._train_btn.config(text="INICIAR ENTRENAMIENTO NUEVO")
        else:
            self._scratch_section.pack_forget()
            self._finetune_section.pack(fill="x", after=None)
            if self._lr_var.get() > 0.005:
                self._lr_var.set(0.001)
            self._train_btn.config(text="INICIAR FINE-TUNING")
        self._save_cache()

    # ══════════════════════════════════════════════════════════════
    #  WIDGETS HELPERS
    # ══════════════════════════════════════════════════════════════
    def _build_path_row(self, parent, var, cmd, show_label=None):
        if show_label:
            tk.Label(parent, text=show_label, font=FONT_SM,
                     bg=C["bg"], fg=C["muted"]).pack(anchor="w", pady=(2,0))
        row = tk.Frame(parent, bg=C["bg"])
        row.pack(fill="x", pady=(2,0))
        tk.Entry(row, textvariable=var, bg=C["panel"], fg=C["text"],
                 relief="flat", font=FONT_SM, insertbackground=C["accent"],
                 highlightthickness=1, highlightbackground=C["border"],
                 ).pack(side="left", fill="x", expand=True, ipady=4, padx=(0,4))
        self._btn(row, "...", cmd, C["panel"], C["text"]).pack(side="right", ipady=2)

    def _build_spinrow(self, parent, label, var, lo, hi, step):
        row = tk.Frame(parent, bg=C["bg"])
        row.pack(fill="x", padx=4, pady=(5,0))
        tk.Label(row, text=label, bg=C["bg"], fg=C["text"],
                 font=FONT_LABEL, width=16, anchor="w").pack(side="left")
        tk.Spinbox(row, from_=lo, to=hi, increment=step, textvariable=var,
                   command=self._save_cache, bg=C["panel"], fg=C["accent"],
                   relief="flat", font=FONT_MONO, buttonbackground=C["border"],
                   insertbackground=C["accent"], width=7).pack(side="right")

    def _build_slider_row(self, parent, label, var, lo, hi, res, fmt):
        row = tk.Frame(parent, bg=C["bg"])
        row.pack(fill="x", padx=4, pady=(5,0))
        tk.Label(row, text=label, bg=C["bg"], fg=C["text"],
                 font=FONT_LABEL, width=16, anchor="w").pack(side="left")
        lbl = tk.Label(row, text=fmt%var.get(), bg=C["bg"],
                       fg=C["accent"], font=FONT_MONO, width=7)
        lbl.pack(side="right")
        tk.Scale(row, variable=var, from_=lo, to=hi, resolution=res,
                 orient="horizontal", showvalue=False,
                 command=lambda v: lbl.config(text=fmt%float(v)),
                 bg=C["bg"], troughcolor=C["border"], highlightthickness=0,
                 activebackground=C["accent"], sliderlength=12,
                 sliderrelief="flat").pack(side="left", fill="x", expand=True)

    def _build_status_bar(self):
        bar = tk.Frame(self, bg=C["bg"], pady=6)
        bar.pack(fill="x", padx=20)
        self._status_lbl = tk.Label(bar, text="Configura el dataset y pulsa INICIAR",
                                    font=FONT_SM, bg=C["bg"], fg=C["muted"])
        self._status_lbl.pack(side="left")
        self._metric_lbl = tk.Label(bar, text="", font=FONT_SM,
                                    bg=C["bg"], fg=C["accent"])
        self._metric_lbl.pack(side="right")

    def _btn(self, parent, text, cmd, bg, fg, wide=False):
        return tk.Button(parent, text=text, command=cmd,
                         bg=bg, fg=fg, relief="flat", cursor="hand2",
                         font=FONT_LABEL, activebackground=C["accent2"],
                         activeforeground=C["bg"], padx=0 if wide else 10)

    # ══════════════════════════════════════════════════════════════
    #  BADGES
    # ══════════════════════════════════════════════════════════════
    def _refresh_model_badges(self):
        for filename, (rb, badge) in self._model_btns.items():
            _, name, size, _ = next(m for m in BASE_MODELS if m[0]==filename)
            if is_model_downloaded(filename):
                badge.config(text="DESCARGADO", fg=C["accent"], bg=C["ok_bg"])
            else:
                badge.config(text=f"descargar {size}", fg=C["warn"], bg=C["err_bg"])

    # ══════════════════════════════════════════════════════════════
    #  PARSEO DE METRICAS DESDE EL LOG
    # ══════════════════════════════════════════════════════════════
    def _parse_metric_line(self, line):
        """
        Parsea lineas del log de YOLO para extraer metricas.
        YOLO imprime lineas como:
          Epoch   1/50  ...  box_loss  cls_loss  dfl_loss  ...  mAP50  mAP50-95
          1/50    ...   0.123  0.456   0.789  ...  0.234  0.123
        """
        line = line.strip()

        # Patron: numero/total seguido de valores flotantes
        # Ejemplo: "      1/50      0.0  0.0  0.512   0.0   0.0    96    640  0.234  0.456   0.501  0.367"
        m = re.match(r'^\s*(\d+)/(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)', line)
        if m:
            epoch = int(m.group(1))
            # Buscar mAP50 — suele estar hacia el final de la linea
            nums = re.findall(r'[\d]+\.[\d]+', line)
            if len(nums) >= 2:
                # Los ultimos 2 flotantes suelen ser mAP50 y mAP50-95
                try:
                    map50   = float(nums[-2])
                    map5095 = float(nums[-1])
                    if 0 < map50 <= 1.0 and 0 < map5095 <= 1.0:
                        self._chart.add_point("mAP50",    map50)
                        self._chart.add_point("mAP50-95", map5095)
                        self._metric_lbl.config(
                            text=f"Epoch {epoch}  |  mAP50: {map50:.3f}  |  mAP50-95: {map5095:.3f}")
                except Exception:
                    pass
            # Losses: box, cls, dfl (primeros 3 flotantes despues de epoch)
            if len(nums) >= 5:
                try:
                    self._chart.add_point("box_loss", float(nums[0]))
                    self._chart.add_point("cls_loss", float(nums[1]))
                except Exception:
                    pass

    def _clear_chart(self):
        self._chart.clear()
        self._metric_lbl.config(text="")

    # ══════════════════════════════════════════════════════════════
    #  CACHE
    # ══════════════════════════════════════════════════════════════
    def _save_cache(self, *_):
        save_app_cache({
            "mode": self._mode_var.get(),
            "yaml_path": self._yaml_path.get(),
            "output_dir": self._output_dir.get(),
            "run_name": self._run_name.get(),
            "model": self._model_var.get(),
            "finetune_ckpt": self._finetune_ckpt.get(),
            "resume_ckpt": self._resume_ckpt.get(),
            "epochs": self._epochs_var.get(),
            "imgsz": self._imgsz_var.get(),
            "batch": self._batch_var.get(),
            "patience": self._patience_var.get(),
            "workers": self._workers_var.get(),
            "lr": self._lr_var.get(),
            "device": self._device_var.get(),
            "amp": self._amp_var.get(),
            "cache_imgs": self._cache_imgs.get(),
            "freeze": self._freeze_var.get(),
            "optimizer": self._optimizer_var.get(),
            "lrf": self._lrf_var.get(),
            "momentum": self._momentum_var.get(),
            "weight_decay": self._decay_var.get(),
            "warmup_epochs": self._warmup_ep_var.get(),
            "warmup_momentum": self._warmup_mom_var.get(),
            "dropout": self._dropout_var.get(),
            "label_smoothing": self._label_smooth.get(),
            "overlap_mask": self._overlap_mask.get(),
            "cos_lr": self._cos_lr_var.get(),
            "close_mosaic": self._close_mosaic.get(),
            "mosaic": self._mosaic_var.get(),
            "mixup": self._mixup_var.get(),
            "copy_paste": self._copy_paste_var.get(),
            "degrees": self._degrees_var.get(),
            "translate": self._translate_var.get(),
            "scale": self._scale_var.get(),
            "flipud": self._flipud_var.get(),
            "fliplr": self._fliplr_var.get(),
            "hsv_h": self._hsv_h_var.get(),
            "hsv_s": self._hsv_s_var.get(),
            "hsv_v": self._hsv_v_var.get(),
        })

    # ══════════════════════════════════════════════════════════════
    #  BROWSING
    # ══════════════════════════════════════════════════════════════
    def _browse_yaml(self):
        f = filedialog.askopenfilename(
            title="Selecciona dataset.yaml",
            filetypes=[("YAML","*.yaml *.yml"),("All","*.*")])
        if f:
            self._yaml_path.set(f)
            self._output_dir.set(str(Path(f).parent/"runs"))
            self._log_msg(f"Dataset: {f}\n","ok")
            self._save_cache()

    def _browse_output(self):
        d = filedialog.askdirectory(title="Carpeta de salida")
        if d: self._output_dir.set(d); self._save_cache()

    def _browse_finetune(self):
        f = filedialog.askopenfilename(
            title="Modelo a afinar (.pt)",
            filetypes=[("PyTorch","*.pt"),("All","*.*")])
        if f:
            self._finetune_ckpt.set(f)
            self._log_msg(f"Fine-tuning desde: {f}\n","ok")
            self._save_cache()

    def _browse_checkpoint(self):
        f = filedialog.askopenfilename(
            title="Checkpoint para reanudar (.pt)",
            filetypes=[("PyTorch","*.pt"),("All","*.*")])
        if f:
            self._resume_ckpt.set(f); self._resume_var.set(True); self._save_cache()

    # ══════════════════════════════════════════════════════════════
    #  DISPOSITIVO
    # ══════════════════════════════════════════════════════════════
    def _detect_device(self):
        def _check():
            try:
                import torch
                if torch.cuda.is_available():
                    gpu = torch.cuda.get_device_name(0)
                    n   = torch.cuda.device_count()
                    self._device_var.set("0")
                    self.after(0, lambda: self._device_lbl.config(
                        text=f"GPU: {gpu} ({n})", fg=C["accent"]))
                else:
                    self.after(0, lambda: self._device_lbl.config(
                        text="Solo CPU", fg=C["warn"]))
            except Exception:
                self.after(0, lambda: self._device_lbl.config(
                    text="torch no detectado", fg=C["danger"]))
        threading.Thread(target=_check, daemon=True).start()

    # ══════════════════════════════════════════════════════════════
    #  ENTRENAMIENTO
    # ══════════════════════════════════════════════════════════════
    def _toggle_train(self):
        if self._training: self._stop_train()
        else:              self._start_train()

    def _start_train(self):
        if not YOLO_AVAILABLE:
            messagebox.showerror("Falta dependencia","pip install ultralytics"); return

        yaml = self._yaml_path.get().strip()
        if not yaml or not Path(yaml).exists():
            messagebox.showerror("Sin dataset","Selecciona un dataset.yaml valido."); return

        mode = self._mode_var.get()
        if mode == "finetune":
            ckpt = self._finetune_ckpt.get().strip()
            if not ckpt or not Path(ckpt).exists():
                messagebox.showerror("Sin modelo",
                    "Selecciona un modelo .pt para fine-tuning."); return

        if mode == "scratch" and not self._resume_var.get():
            fn = self._model_var.get()
            if not is_model_downloaded(fn):
                _, name, size, _ = next(m for m in BASE_MODELS if m[0]==fn)
                if not messagebox.askyesno("Descarga requerida",
                    f"{name} ({size}) no esta descargado.\n"
                    f"Se descargara ahora. Requiere internet.\n\nContinuar?"): return

        run_name = self._run_name.get().strip() or "mi_modelo"
        self._save_cache()
        self._training = True
        self._clear_chart()
        self._train_btn.config(text="DETENER", bg=C["danger"], fg="#fff")
        mode_txt = "ENTRENAMIENTO NUEVO" if mode == "scratch" else "FINE-TUNING"
        self._set_status(f"{mode_txt} en progreso...", C["warn"])
        self._log_msg(f"\n{'='*60}\n  {mode_txt}  —  {run_name}\n{'='*60}\n\n","ok")
        threading.Thread(target=self._train_fn, args=(run_name,), daemon=True).start()

    def _train_fn(self, run_name):
        try:
            mode   = self._mode_var.get()
            resume = self._resume_var.get()

            if resume and self._resume_ckpt.get().strip():
                model_path = self._resume_ckpt.get().strip()
            elif mode == "finetune":
                model_path = self._finetune_ckpt.get().strip()
            else:
                model_path = model_path_for_training(self._model_var.get())

            model = YOLO(model_path)

            fn = self._model_var.get()
            if mode == "scratch" and not is_model_downloaded(fn):
                self.after(1000, lambda: copy_to_local_cache(fn))
            self.after(500, self._refresh_model_badges)

            out_dir = Path(self._output_dir.get())
            out_dir.mkdir(parents=True, exist_ok=True)
            freeze = self._freeze_var.get() if mode == "finetune" else 0

            results = model.train(
                data            = self._yaml_path.get().strip(),
                epochs          = self._epochs_var.get(),
                imgsz           = self._imgsz_var.get(),
                batch           = self._batch_var.get(),
                patience        = self._patience_var.get(),
                workers         = self._workers_var.get(),
                device          = self._device_var.get(),
                amp             = self._amp_var.get(),
                cache           = self._cache_imgs.get(),
                resume          = resume,
                lr0             = self._lr_var.get(),
                lrf             = self._lrf_var.get(),
                momentum        = self._momentum_var.get(),
                weight_decay    = self._decay_var.get(),
                warmup_epochs   = self._warmup_ep_var.get(),
                warmup_momentum = self._warmup_mom_var.get(),
                optimizer       = self._optimizer_var.get(),
                cos_lr          = self._cos_lr_var.get(),
                dropout         = self._dropout_var.get(),
                label_smoothing = self._label_smooth.get(),
                overlap_mask    = self._overlap_mask.get(),
                close_mosaic    = self._close_mosaic.get(),
                mosaic          = self._mosaic_var.get(),
                mixup           = self._mixup_var.get(),
                copy_paste      = self._copy_paste_var.get(),
                degrees         = self._degrees_var.get(),
                translate       = self._translate_var.get(),
                scale           = self._scale_var.get(),
                flipud          = self._flipud_var.get(),
                fliplr          = self._fliplr_var.get(),
                hsv_h           = self._hsv_h_var.get(),
                hsv_s           = self._hsv_s_var.get(),
                hsv_v           = self._hsv_v_var.get(),
                freeze          = freeze if freeze > 0 else None,
                project         = str(out_dir),
                name            = run_name,
                exist_ok        = True,
            )

            self.after(0, lambda: copy_to_local_cache(self._model_var.get()))
            self.after(0, self._on_train_done, results, run_name)

        except Exception as exc:
            self.after(0, self._on_train_error, exc)

    def _stop_train(self):
        self._training = False
        mode = self._mode_var.get()
        self._train_btn.config(
            text="INICIAR ENTRENAMIENTO NUEVO" if mode=="scratch" else "INICIAR FINE-TUNING",
            bg=C["accent"], fg=C["bg"])
        self._log_msg("\n  Interrumpido. last.pt guardado en carpeta de salida.\n","warn")
        self._set_status("Interrumpido — last.pt guardado", C["warn"])

    def _on_train_done(self, results, run_name="train"):
        self._training = False
        mode = self._mode_var.get()
        self._train_btn.config(
            text="INICIAR ENTRENAMIENTO NUEVO" if mode=="scratch" else "INICIAR FINE-TUNING",
            bg=C["accent"], fg=C["bg"])
        try:
            d       = results.results_dict
            map50   = d.get("metrics/mAP50(B)", 0)
            map5095 = d.get("metrics/mAP50-95(B)", 0)
            self._log_msg(
                f"\n{'='*60}\n  COMPLETADO  —  {run_name}\n"
                f"  mAP50    : {map50:.4f}\n"
                f"  mAP50-95 : {map5095:.4f}\n{'='*60}\n","ok")
            self._metric_lbl.config(
                text=f"mAP50: {map50:.3f}  |  mAP50-95: {map5095:.3f}")
        except Exception:
            self._log_msg("\n  Entrenamiento completado.\n","ok")

        best = Path(self._output_dir.get()) / run_name / "weights" / "best.pt"
        if best.exists():
            self._log_msg(f"  Mejor modelo: {best}\n","ok")
        self._set_status("Completado", C["accent"])
        self._refresh_model_badges()

    def _on_train_error(self, exc):
        self._training = False
        mode = self._mode_var.get()
        self._train_btn.config(
            text="INICIAR ENTRENAMIENTO NUEVO" if mode=="scratch" else "INICIAR FINE-TUNING",
            bg=C["accent"], fg=C["bg"])
        self._log_msg(f"\n  Error: {exc}\n","err")
        self._set_status("Error en el entrenamiento", C["danger"])

    # ══════════════════════════════════════════════════════════════
    #  HELPERS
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

    def _set_status(self, msg, color=None):
        self._status_lbl.config(text=msg, fg=color or C["muted"])

    def on_close(self):
        self._save_cache()
        sys.stdout = sys.__stdout__
        sys.stderr = sys.__stderr__
        self.destroy()


# ══════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    app = TrainerApp()
    app.protocol("WM_DELETE_WINDOW", app.on_close)
    app.mainloop()