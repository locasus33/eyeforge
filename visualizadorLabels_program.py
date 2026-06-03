"""
Visualizador + Editor de Labels YOLO
- Ver imagenes con bounding boxes
- Editar, mover, redimensionar y borrar boxes
- Agregar nuevas boxes
- Guardado automatico al cambiar de imagen

Instalacion:
    pip install opencv-python pillow

Controles:
    Clic en box     -> seleccionar
    Arrastrar box   -> mover
    Arrastrar esquina/borde -> redimensionar
    Clic en canvas  -> deseleccionar / nueva box (modo ADD)
    Delete          -> borrar box seleccionada
    Ctrl+Z          -> deshacer
    <- / ->         -> imagen anterior / siguiente
    Espacio         -> siguiente imagen
"""

import tkinter as tk
from tkinter import filedialog, messagebox
import cv2
import os
import shutil
import threading
from pathlib import Path
from PIL import Image, ImageTk
import copy

# ══════════════════════════════════════════════════════════════════
#  TEMA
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
    "select":  "#ffffff",
}
FONT_MONO  = ("Courier New", 10)
FONT_LABEL = ("Courier New", 9)
FONT_SM    = ("Courier New", 8)
FONT_TITLE = ("Courier New", 13, "bold")

CLASS_COLORS_BGR = [
    (0, 229, 160), (255, 100, 60), (60, 160, 255),
    (200, 60, 255), (255, 220, 40), (60, 220, 200),
    (255, 60, 120), (120, 255, 60),
]
CLASS_COLORS_HEX = [
    "#00e5a0", "#ff6432", "#3ca0ff",
    "#c83cff", "#ffdc28", "#3cdcc8",
    "#ff3c78", "#78ff3c",
]

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
HANDLE_R  = 6   # radio de handles de redimension en pixels de pantalla


# ══════════════════════════════════════════════════════════════════
#  MODELO DE DATOS — Box
# ══════════════════════════════════════════════════════════════════
class Box:
    """
    Representa un bounding box en coordenadas NORMALIZADAS (0-1).
    cx, cy, bw, bh son el centro y tamaño normalizados (formato YOLO).
    """
    def __init__(self, cls_id, cx, cy, bw, bh):
        self.cls_id = int(cls_id)
        self.cx     = float(cx)
        self.cy     = float(cy)
        self.bw     = float(bw)
        self.bh     = float(bh)

    def to_pixel(self, W, H):
        """Devuelve (x1,y1,x2,y2) en pixels dado tamaño de imagen W x H."""
        x1 = int((self.cx - self.bw/2) * W)
        y1 = int((self.cy - self.bh/2) * H)
        x2 = int((self.cx + self.bw/2) * W)
        y2 = int((self.cy + self.bh/2) * H)
        return x1, y1, x2, y2

    def from_pixel(self, x1, y1, x2, y2, W, H):
        """Actualiza desde coordenadas pixel."""
        x1, x2 = min(x1,x2), max(x1,x2)
        y1, y2 = min(y1,y2), max(y1,y2)
        self.cx = ((x1+x2)/2) / W
        self.cy = ((y1+y2)/2) / H
        self.bw = (x2-x1) / W
        self.bh = (y2-y1) / H

    def clamp(self):
        """Mantiene el box dentro de [0,1]."""
        hw, hh = self.bw/2, self.bh/2
        self.cx = max(hw, min(1-hw, self.cx))
        self.cy = max(hh, min(1-hh, self.cy))
        self.bw = max(0.005, min(1.0, self.bw))
        self.bh = max(0.005, min(1.0, self.bh))

    def to_yolo_line(self):
        return f"{self.cls_id} {self.cx:.6f} {self.cy:.6f} {self.bw:.6f} {self.bh:.6f}"

    def copy(self):
        return Box(self.cls_id, self.cx, self.cy, self.bw, self.bh)


def load_boxes(label_path):
    """Lee .txt YOLO y devuelve lista de Box."""
    boxes = []
    if not label_path or not Path(label_path).exists():
        return boxes
    with open(label_path, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            try:
                boxes.append(Box(int(parts[0]), *map(float, parts[1:5])))
            except ValueError:
                continue
    return boxes


def save_boxes(label_path, boxes):
    """Guarda lista de Box a .txt YOLO."""
    Path(label_path).parent.mkdir(parents=True, exist_ok=True)
    Path(label_path).write_text(
        "\n".join(b.to_yolo_line() for b in boxes), encoding="utf-8")


# ══════════════════════════════════════════════════════════════════
#  APLICACION
# ══════════════════════════════════════════════════════════════════
class Viewer(tk.Tk):

    def __init__(self):
        super().__init__()
        self.title("LABEL VIEWER + EDITOR")
        self.configure(bg=C["bg"])
        self.geometry("1200x760")
        self.minsize(900, 580)

        # Directorios
        self._img_dir  = tk.StringVar(value="")
        self._lbl_dir  = tk.StringVar(value="")

        # Opciones UI
        self._show_box  = tk.BooleanVar(value=True)
        self._zoom_var  = tk.DoubleVar(value=1.0)
        self._mode_var  = tk.StringVar(value="select")  # "select" | "add"
        self._new_cls   = tk.IntVar(value=0)
        self._crop_dir  = tk.StringVar(value="")   # carpeta de salida de crops
        self._move_dir  = tk.StringVar(value="")   # carpeta destino para mover

        # Datos de imagen actual
        self._images      = []
        self._idx         = 0
        self._cur_img     = None   # numpy BGR original
        self._img_W       = 1
        self._img_H       = 1
        self._boxes       = []     # lista de Box (estado actual)
        self._undo_stack  = []     # lista de snapshots para deshacer
        self._dirty       = False  # hay cambios sin guardar

        # Clases
        self._class_names = ["safety_glasses"]

        # Estado de interaccion en canvas
        self._sel_idx     = None   # indice de box seleccionada
        self._drag_mode   = None   # "move" | "resize_TL/TR/BL/BR/T/B/L/R"
        self._drag_start  = None   # (cx, cy) inicio drag pantalla
        self._drag_box_orig = None # copia de Box antes del drag
        self._new_box_start = None # (x,y) pantalla inicio nueva box
        self._new_box_rect  = None # canvas item id de rect temporal

        # Offset de imagen en canvas (para centrado)
        self._img_offset_x = 0
        self._img_offset_y = 0
        self._disp_scale   = 1.0   # escala de imagen en pantalla

        self._build_ui()
        self._bind_keys()

    # ══════════════════════════════════════════════════════════════
    #  UI
    # ══════════════════════════════════════════════════════════════
    def _build_ui(self):
        top = tk.Frame(self, bg=C["bg"], pady=8)
        top.pack(fill="x", padx=20)
        tk.Label(top, text="LABEL VIEWER + EDITOR", font=FONT_TITLE,
                 bg=C["bg"], fg=C["accent"]).pack(side="left")
        self._info_lbl = tk.Label(top, text="", font=FONT_SM,
                                  bg=C["bg"], fg=C["muted"])
        self._info_lbl.pack(side="right")

        tk.Frame(self, bg=C["border"], height=1).pack(fill="x")

        # PanedWindow: divisor arrastrable entre imagen y controles
        paned = tk.PanedWindow(self, orient="horizontal",
                               bg=C["border"], sashwidth=5,
                               sashrelief="flat", opaqueresize=True)
        paned.pack(fill="both", expand=True, padx=14, pady=10)

        # Panel izquierdo: canvas + toolbar + nav
        left = tk.Frame(paned, bg=C["panel"],
                        highlightbackground=C["border"], highlightthickness=1)
        paned.add(left, stretch="always", minsize=400)

        # Toolbar de edicion
        toolbar = tk.Frame(left, bg=C["panel2"], pady=5)
        toolbar.pack(fill="x", padx=6, pady=(6,0))
        self._build_toolbar(toolbar)

        # Canvas
        self._canvas = tk.Canvas(left, bg="#000", highlightthickness=0,
                                 cursor="crosshair")
        self._canvas.pack(fill="both", expand=True, padx=4, pady=4)
        self._canvas.bind("<Configure>",      lambda e: self._redraw())
        self._canvas.bind("<ButtonPress-1>",   self._on_mouse_down)
        self._canvas.bind("<B1-Motion>",       self._on_mouse_drag)
        self._canvas.bind("<ButtonRelease-1>", self._on_mouse_up)
        self._canvas.bind("<Motion>",          self._on_mouse_move)

        # Navegacion
        nav = tk.Frame(left, bg=C["panel"], pady=5)
        nav.pack(side="bottom", fill="x", padx=8, pady=(0,4))
        self._prev_btn = self._btn(nav, "◀  ANTERIOR", self._prev, C["panel"], C["text"])
        self._prev_btn.pack(side="left", ipadx=10, ipady=3)
        self._counter_lbl = tk.Label(nav, text="— / —", font=FONT_MONO,
                                     bg=C["panel"], fg=C["accent"])
        self._counter_lbl.pack(side="left", expand=True)
        self._next_btn = self._btn(nav, "SIGUIENTE  ▶", self._next, C["panel"], C["text"])
        self._next_btn.pack(side="right", ipadx=10, ipady=3)

        # Panel derecho: controles CON SCROLL y arrastrable
        right_outer = tk.Frame(paned, bg=C["bg"])
        paned.add(right_outer, stretch="never", minsize=240)

        r_canvas = tk.Canvas(right_outer, bg=C["bg"], highlightthickness=0)
        r_sb = tk.Scrollbar(right_outer, orient="vertical",
                            command=r_canvas.yview,
                            bg=C["panel"], troughcolor=C["muted2"],
                            relief="flat", width=8)
        r_canvas.configure(yscrollcommand=r_sb.set)
        r_sb.pack(side="right", fill="y")
        r_canvas.pack(side="left", fill="both", expand=True)

        r_inner = tk.Frame(r_canvas, bg=C["bg"])
        r_win = r_canvas.create_window((0, 0), window=r_inner, anchor="nw")

        r_inner.bind("<Configure>", lambda e: r_canvas.configure(
            scrollregion=r_canvas.bbox("all")))
        r_canvas.bind("<Configure>", lambda e: r_canvas.itemconfig(
            r_win, width=e.width))
        # Scroll en canvas Y en todos los widgets hijo recursivamente
        def _on_scroll(e):
            r_canvas.yview_scroll(int(-1*(e.delta/120)), "units")

        def _bind_scroll(widget):
            widget.bind("<MouseWheel>", _on_scroll)
            for child in widget.winfo_children():
                _bind_scroll(child)

        r_canvas.bind("<MouseWheel>", _on_scroll)
        r_inner.bind("<Configure>", lambda e: (
            r_canvas.configure(scrollregion=r_canvas.bbox("all")),
            _bind_scroll(r_inner)
        ))

        self._build_controls(r_inner)
        # Rebind despues de construir todos los widgets
        self.after(200, lambda: _bind_scroll(r_inner))
        self._bind_scroll_fn = _bind_scroll
        self._right_canvas   = r_canvas

        tk.Frame(self, bg=C["border"], height=1).pack(fill="x")
        self._build_status_bar()

    def _build_toolbar(self, p):
        # Modo select
        self._sel_btn = tk.Button(
            p, text="▣  SELECCIONAR", command=lambda: self._set_mode("select"),
            bg=C["accent"], fg=C["bg"], relief="flat", font=FONT_SM,
            cursor="hand2", padx=10, pady=2,
            activebackground=C["accent2"], activeforeground=C["bg"])
        self._sel_btn.pack(side="left", padx=(0,4))

        # Modo add
        self._add_btn = tk.Button(
            p, text="+ NUEVA BOX", command=lambda: self._set_mode("add"),
            bg=C["panel"], fg=C["text"], relief="flat", font=FONT_SM,
            cursor="hand2", padx=10, pady=2,
            activebackground=C["accent2"], activeforeground=C["bg"])
        self._add_btn.pack(side="left", padx=(0,8))

        # Clase para nueva box
        tk.Label(p, text="clase:", bg=C["panel2"], fg=C["muted"],
                 font=FONT_SM).pack(side="left")
        self._cls_spin = tk.Spinbox(
            p, from_=0, to=99, textvariable=self._new_cls, width=4,
            bg=C["panel"], fg=C["accent"], relief="flat",
            font=FONT_MONO, buttonbackground=C["border"])
        self._cls_spin.pack(side="left", padx=(2,8))

        # Separador
        tk.Frame(p, bg=C["border"], width=1).pack(side="left", fill="y", padx=4)

        # Deshacer
        self._btn(p, "↩  DESHACER", self._undo, C["panel"], C["warn"]
                  ).pack(side="left", padx=(0,4), ipadx=6, ipady=2)

        # Borrar seleccionada
        self._del_btn = self._btn(p, "✕  BORRAR", self._delete_selected,
                                   C["err_bg"], C["danger"])
        self._del_btn.pack(side="left", padx=(0,4), ipadx=6, ipady=2)

        # Guardar
        self._save_btn = self._btn(p, "💾  GUARDAR", self._save_current,
                                    C["ok_bg"], C["accent"])
        self._save_btn.pack(side="left", ipadx=6, ipady=2)

        # Badge dirty
        self._dirty_lbl = tk.Label(p, text="", font=FONT_SM,
                                   bg=C["panel2"], fg=C["warn"], padx=6)
        self._dirty_lbl.pack(side="right")

    def _build_controls(self, p):
        def sep(txt):
            tk.Label(p, text=txt, font=FONT_SM, bg=C["bg"], fg=C["muted"]
                     ).pack(anchor="w", pady=(12,2))
            tk.Frame(p, bg=C["border"], height=1).pack(fill="x")

        sep("CARPETA DE IMAGENES")
        self._build_dir_row(p, self._img_dir, self._browse_images)

        sep("CARPETA DE LABELS")
        self._build_dir_row(p, self._lbl_dir, self._browse_labels)

        self._btn(p, "CARGAR", self._load_dataset,
                  C["accent"], C["bg"], wide=True
                  ).pack(fill="x", pady=(8,0), ipady=5)

        sep("OPCIONES")
        tk.Checkbutton(p, text="Mostrar bounding boxes",
                       variable=self._show_box, command=self._redraw,
                       bg=C["bg"], fg=C["text"], selectcolor=C["panel"],
                       activebackground=C["bg"], activeforeground=C["accent"],
                       font=FONT_LABEL).pack(anchor="w", pady=(4,0))

        sep("ZOOM")
        self._build_zoom(p)

        # Panel de edicion de box seleccionada
        sep("BOX SELECCIONADA")
        self._box_edit_frame = tk.Frame(p, bg=C["bg"])
        self._box_edit_frame.pack(fill="x", pady=(4,0))
        self._no_sel_lbl = tk.Label(self._box_edit_frame,
            text="  Clic en una box para editarla",
            font=FONT_SM, bg=C["bg"], fg=C["muted"])
        self._no_sel_lbl.pack(anchor="w")
        # Panel de edicion (oculto hasta seleccion)
        self._sel_panel = tk.Frame(self._box_edit_frame, bg=C["bg"])
        # clase
        cls_row = tk.Frame(self._sel_panel, bg=C["bg"])
        cls_row.pack(fill="x", pady=(0,4))
        tk.Label(cls_row, text="Clase ID:", bg=C["bg"], fg=C["text"],
                 font=FONT_LABEL).pack(side="left")
        self._sel_cls_var = tk.IntVar(value=0)
        self._sel_cls_spin = tk.Spinbox(
            cls_row, from_=0, to=99, textvariable=self._sel_cls_var,
            width=5, bg=C["panel"], fg=C["accent"], relief="flat",
            font=FONT_MONO, buttonbackground=C["border"],
            command=self._on_sel_cls_change)
        self._sel_cls_spin.pack(side="left", padx=6)
        self._sel_cls_lbl = tk.Label(cls_row, text="", font=FONT_SM,
                                     bg=C["bg"], fg=C["accent"])
        self._sel_cls_lbl.pack(side="left")

        # coords display
        self._coords_lbl = tk.Label(self._sel_panel, text="",
                                    font=FONT_SM, bg=C["bg"], fg=C["muted"],
                                    justify="left")
        self._coords_lbl.pack(anchor="w")



        # Lista de boxes
        sep("BOXES EN ESTA IMAGEN")
        box_frame = tk.Frame(p, bg=C["bg"])
        box_frame.pack(fill="both", expand=True, pady=(4,0))
        sb = tk.Scrollbar(box_frame, bg=C["panel"], troughcolor=C["muted2"],
                          relief="flat", width=7)
        sb.pack(side="right", fill="y")
        self._box_listbox = tk.Listbox(
            box_frame, bg=C["panel2"], fg=C["text"],
            selectbackground=C["ok_bg"], selectforeground=C["accent"],
            relief="flat", font=FONT_SM, highlightthickness=0,
            activestyle="none", yscrollcommand=sb.set)
        self._box_listbox.pack(side="left", fill="both", expand=True)
        sb.config(command=self._box_listbox.yview)
        self._box_listbox.bind("<<ListboxSelect>>", self._on_box_list_select)

        sep("ARCHIVOS")
        file_frame = tk.Frame(p, bg=C["bg"])
        file_frame.pack(fill="both", expand=True, pady=(4,0))
        sb2 = tk.Scrollbar(file_frame, bg=C["panel"], troughcolor=C["muted2"],
                           relief="flat", width=7)
        sb2.pack(side="right", fill="y")
        self._file_list = tk.Listbox(
            file_frame, bg=C["panel2"], fg=C["text"],
            selectbackground=C["ok_bg"], selectforeground=C["accent"],
            relief="flat", font=FONT_SM, highlightthickness=0,
            activestyle="none", yscrollcommand=sb2.set)
        self._file_list.pack(side="left", fill="both", expand=True)
        sb2.config(command=self._file_list.yview)
        self._file_list.bind("<<ListboxSelect>>", self._on_file_select)

        # ── EXPORTAR CROPS ────────────────────────────────────────
        sep("EXPORTAR CROPS")
        tk.Label(p,
                 text="Guarda cada bounding box como imagen recortada.\n"
                      "Util para entrenar modelos con crops directos.",
                 font=FONT_SM, bg=C["bg"], fg=C["muted"],
                 justify="left", wraplength=230).pack(anchor="w", padx=4, pady=(2,4))
        self._build_dir_row(p, self._crop_dir, self._browse_crop_dir)
        tk.Label(p, text="Carpeta de salida para crops",
                 font=FONT_SM, bg=C["bg"], fg=C["muted"]).pack(anchor="w", padx=4)

        crop_btns = tk.Frame(p, bg=C["bg"])
        crop_btns.pack(fill="x", padx=4, pady=(6,0))
        self._btn(crop_btns, "CROP IMAGEN ACTUAL", self._crop_current,
                  C["panel"], C["accent"]).pack(side="left", ipadx=4, ipady=3)
        self._btn(crop_btns, "CROP TODAS", self._crop_all,
                  C["panel"], C["warn"]).pack(side="right", ipadx=4, ipady=3)

        # Padding + split
        pad_row = tk.Frame(p, bg=C["bg"])
        pad_row.pack(fill="x", padx=4, pady=(4,0))
        tk.Label(pad_row, text="Padding px:", bg=C["bg"], fg=C["text"],
                 font=FONT_LABEL).pack(side="left")
        self._crop_pad = tk.IntVar(value=8)
        tk.Spinbox(pad_row, from_=0, to=100, textvariable=self._crop_pad,
                   bg=C["panel"], fg=C["accent"], relief="flat",
                   font=FONT_MONO, buttonbackground=C["border"],
                   width=5).pack(side="right")

        split_row = tk.Frame(p, bg=C["bg"])
        split_row.pack(fill="x", padx=4, pady=(4,0))
        tk.Label(split_row, text="Destino:", bg=C["bg"], fg=C["text"],
                 font=FONT_LABEL).pack(side="left")
        self._crop_split = tk.StringVar(value="train")
        for val, lbl in [("train","train"), ("val","val")]:
            tk.Radiobutton(split_row, text=lbl, variable=self._crop_split,
                           value=val,
                           bg=C["bg"], fg=C["text"], selectcolor=C["panel"],
                           activebackground=C["bg"], activeforeground=C["accent"],
                           font=FONT_LABEL).pack(side="left", padx=(6,0))

        # Filtro de clases para crop — indices detectados del dataset
        sep("FILTRAR CLASES AL CORTAR")
        tk.Label(p,
                 text="Indices detectados en el dataset.\n"
                      "Solo se cortaran los marcados.",
                 font=FONT_SM, bg=C["bg"], fg=C["muted"],
                 justify="left", wraplength=230).pack(anchor="w", padx=4, pady=(2,4))

        self._crop_cls_frame = tk.Frame(p, bg=C["panel"],
                                        highlightbackground=C["border"],
                                        highlightthickness=1)
        self._crop_cls_frame.pack(fill="x", padx=4)
        self._crop_cls_vars = {}   # {cls_id: BooleanVar}
        tk.Label(self._crop_cls_frame,
                 text="  (carga un dataset para ver los indices)",
                 font=FONT_SM, bg=C["panel"], fg=C["muted"],
                 justify="left").pack(anchor="w", padx=6, pady=5)

        self._crop_progress = tk.Label(p, text="", font=FONT_SM,
                                       bg=C["bg"], fg=C["muted"])
        self._crop_progress.pack(anchor="w", padx=4)

        # ── MOVER / COPIAR ARCHIVOS ───────────────────────────────
        sep("MOVER / COPIAR ARCHIVOS")
        tk.Label(p,
                 text="Mueve o copia imagen + label a otra carpeta.\n"
                      "Util para organizar datasets por modelo.",
                 font=FONT_SM, bg=C["bg"], fg=C["muted"],
                 justify="left", wraplength=230).pack(anchor="w", padx=4, pady=(2,4))
        self._build_dir_row(p, self._move_dir, self._browse_move_dir)
        tk.Label(p, text="Carpeta destino",
                 font=FONT_SM, bg=C["bg"], fg=C["muted"]).pack(anchor="w", padx=4)

        move_btns = tk.Frame(p, bg=C["bg"])
        move_btns.pack(fill="x", padx=4, pady=(6,0))
        self._btn(move_btns, "MOVER ACTUAL", self._move_current,
                  C["panel"], C["accent"]).pack(side="left", ipadx=4, ipady=3)
        self._btn(move_btns, "COPIAR ACTUAL", self._copy_current,
                  C["panel"], C["text"]).pack(side="left", padx=(4,0), ipadx=4, ipady=3)

        move_btns2 = tk.Frame(p, bg=C["bg"])
        move_btns2.pack(fill="x", padx=4, pady=(4,0))
        self._btn(move_btns2, "MOVER TODAS", self._move_all,
                  C["panel"], C["warn"]).pack(side="left", ipadx=4, ipady=3)
        self._btn(move_btns2, "COPIAR TODAS", self._copy_all,
                  C["panel"], C["muted"]).pack(side="left", padx=(4,0), ipadx=4, ipady=3)

        self._move_progress = tk.Label(p, text="", font=FONT_SM,
                                       bg=C["bg"], fg=C["muted"])
        self._move_progress.pack(anchor="w", padx=4)

    def _build_dir_row(self, parent, var, cmd):
        row = tk.Frame(parent, bg=C["bg"])
        row.pack(fill="x", pady=(4,0))
        tk.Entry(row, textvariable=var, bg=C["panel"], fg=C["text"],
                 relief="flat", font=FONT_SM, insertbackground=C["accent"],
                 highlightthickness=1, highlightbackground=C["border"],
                 ).pack(side="left", fill="x", expand=True, ipady=4, padx=(0,4))
        self._btn(row, "...", cmd, C["panel"], C["text"]).pack(side="right", ipady=2)

    def _build_zoom(self, parent):
        row = tk.Frame(parent, bg=C["bg"])
        row.pack(fill="x", pady=(4,0))
        lbl = tk.Label(row, text="1.0x", bg=C["bg"], fg=C["accent"],
                       font=FONT_MONO, width=5)
        lbl.pack(side="right")
        tk.Scale(row, variable=self._zoom_var, from_=0.2, to=4.0,
                 resolution=0.1, orient="horizontal", showvalue=False,
                 command=lambda v: (lbl.config(text=f"{float(v):.1f}x"), self._redraw()),
                 bg=C["bg"], troughcolor=C["border"], highlightthickness=0,
                 activebackground=C["accent"], sliderlength=14,
                 sliderrelief="flat").pack(side="left", fill="x", expand=True)

    def _build_status_bar(self):
        bar = tk.Frame(self, bg=C["bg"], pady=5)
        bar.pack(fill="x", padx=20)
        self._status_lbl = tk.Label(bar, text="Selecciona carpetas y pulsa CARGAR",
                                    font=FONT_SM, bg=C["bg"], fg=C["muted"])
        self._status_lbl.pack(side="left")
        self._box_count_lbl = tk.Label(bar, text="", font=FONT_SM,
                                       bg=C["bg"], fg=C["accent"])
        self._box_count_lbl.pack(side="right")

    def _btn(self, parent, text, cmd, bg, fg, wide=False):
        return tk.Button(parent, text=text, command=cmd,
                         bg=bg, fg=fg, relief="flat", cursor="hand2",
                         font=FONT_LABEL, activebackground=C["accent2"],
                         activeforeground=C["bg"], padx=0 if wide else 8)

    def _bind_keys(self):
        self.bind("<Left>",       lambda e: self._prev())
        self.bind("<Right>",      lambda e: self._next())
        self.bind("<space>",      lambda e: self._next())
        self.bind("<Delete>",     lambda e: self._delete_selected())
        self.bind("<Control-z>",  lambda e: self._undo())
        self.bind("<Control-s>",  lambda e: self._save_current())

    # ══════════════════════════════════════════════════════════════
    #  MODO
    # ══════════════════════════════════════════════════════════════
    def _set_mode(self, mode):
        self._mode_var.set(mode)
        if mode == "select":
            self._sel_btn.config(bg=C["accent"], fg=C["bg"])
            self._add_btn.config(bg=C["panel"], fg=C["text"])
            self._canvas.config(cursor="arrow")
        else:
            self._sel_btn.config(bg=C["panel"], fg=C["text"])
            self._add_btn.config(bg=C["accent"], fg=C["bg"])
            self._canvas.config(cursor="crosshair")
            self._sel_idx = None
            self._redraw()

    # ══════════════════════════════════════════════════════════════
    #  CARGA DE DATOS
    # ══════════════════════════════════════════════════════════════
    def _browse_images(self):
        d = filedialog.askdirectory(title="Carpeta de imagenes")
        if d:
            self._img_dir.set(d)
            self._auto_detect_labels(Path(d))

    def _auto_detect_labels(self, selected: Path):
        """
        El usuario puede seleccionar cualquier nivel del dataset:
          - La raiz:           dataset/              -> busca images/ y labels/ dentro
          - La carpeta images: dataset/images/       -> busca labels/ hermana
          - El split:          dataset/images/train  -> busca labels/train hermana
          - Cualquier carpeta  -> busca labels/ hermana o dentro
        """
        p = selected

        # Caso 1: usuario selecciono la RAIZ del dataset
        # dataset/ contiene images/ y labels/ dentro
        if (p / "images").exists():
            # Buscar si hay splits dentro de images/
            for split in ("train", "val", "test"):
                if (p / "images" / split).exists():
                    # Apuntar images a images/train (o val) y labels a labels/train
                    self._img_dir.set(str(p / "images" / split))
                    self._lbl_dir.set(str(p / "labels" / split))
                    return
            # Sin splits — apuntar directo a images/ y labels/
            self._img_dir.set(str(p / "images"))
            self._lbl_dir.set(str(p / "labels"))
            return

        # Caso 2: usuario selecciono .../images/train  o  .../images/val
        if p.parent.name.lower() == "images" and p.name.lower() in ("train","val","test"):
            self._lbl_dir.set(str(p.parent.parent / "labels" / p.name))
            return

        # Caso 3: usuario selecciono .../images
        if p.name.lower() == "images":
            self._lbl_dir.set(str(p.parent / "labels"))
            return

        # Caso 4: carpeta arbitraria — buscar labels/ hermana
        for cand in [p.parent / "labels" / p.name,
                     p.parent / "labels",
                     p.with_name("labels")]:
            if cand.exists():
                self._lbl_dir.set(str(cand))
                return

        self._lbl_dir.set("")

    def _browse_labels(self):
        d = filedialog.askdirectory(title="Carpeta de labels")
        if d:
            self._lbl_dir.set(d)

    def _load_dataset(self):
        img_dir = Path(self._img_dir.get())
        if not img_dir.exists():
            messagebox.showerror("Error", f"Carpeta no encontrada:\n{img_dir}"); return
        imgs = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS])
        if not imgs:
            messagebox.showwarning("Sin imagenes", f"No hay imagenes en:\n{img_dir}"); return
        if self._dirty:
            self._save_current()
        self._images = imgs
        self._idx    = 0
        self._file_list.delete(0, "end")
        for p in imgs:
            self._file_list.insert("end", p.name)
        self._set_status(f"{len(imgs)} imagenes cargadas")
        self._load_current()
        self._scan_cls_from_dataset()

    def _find_label_path(self, img_path):
        lbl_dir = self._lbl_dir.get().strip()
        stem    = img_path.stem
        candidates = []
        if lbl_dir:
            candidates.append(Path(lbl_dir) / f"{stem}.txt")
        candidates += [
            img_path.parent.parent / "labels" / img_path.parent.name / f"{stem}.txt",
            img_path.parent / f"{stem}.txt",
        ]
        for c in candidates:
            if c.exists():
                return c
        # Si no existe, devolver ruta donde se guardaria
        if lbl_dir:
            return Path(lbl_dir) / f"{stem}.txt"
        return img_path.parent / f"{stem}.txt"

    def _load_current(self):
        if not self._images:
            return
        img_path = self._images[self._idx]
        img_bgr  = cv2.imread(str(img_path))
        if img_bgr is None:
            self._set_status(f"No se pudo leer: {img_path.name}", error=True); return

        self._cur_img = img_bgr
        self._img_H, self._img_W = img_bgr.shape[:2]

        lbl_path    = self._find_label_path(img_path)
        self._boxes = load_boxes(lbl_path)
        self._undo_stack.clear()
        self._sel_idx = None
        self._dirty   = False
        self._dirty_lbl.config(text="")

        # UI updates
        total = len(self._images)
        self._counter_lbl.config(text=f"{self._idx+1} / {total}")
        self._info_lbl.config(text=img_path.name)
        self._file_list.selection_clear(0, "end")
        self._file_list.selection_set(self._idx)
        self._file_list.see(self._idx)

        self._update_box_count()
        self._update_box_listbox()
        self._update_sel_panel()
        self._redraw()

    def _apply_classes(self):
        pass  # mantenido por compatibilidad — ya no se usa

    def _rebuild_crop_cls_filter(self, cls_ids=None):
        """Recrea checkboxes con los indices detectados en el dataset."""
        for w in self._crop_cls_frame.winfo_children():
            w.destroy()
        self._crop_cls_vars.clear()

        if not cls_ids:
            tk.Label(self._crop_cls_frame,
                     text="  (sin indices detectados)",
                     font=FONT_SM, bg=C["panel"], fg=C["muted"]
                     ).pack(anchor="w", padx=6, pady=4)
            return

        # Botones Todas / Ninguna
        hdr = tk.Frame(self._crop_cls_frame, bg=C["panel"])
        hdr.pack(fill="x", padx=4, pady=(4,2))
        tk.Button(hdr, text="Todas", font=FONT_SM, bg=C["panel2"],
                  fg=C["accent"], relief="flat", cursor="hand2",
                  command=lambda: [v.set(True)
                                   for v in self._crop_cls_vars.values()]
                  ).pack(side="left", padx=(0,4))
        tk.Button(hdr, text="Ninguna", font=FONT_SM, bg=C["panel2"],
                  fg=C["muted"], relief="flat", cursor="hand2",
                  command=lambda: [v.set(False)
                                   for v in self._crop_cls_vars.values()]
                  ).pack(side="left")

        # Un checkbox por indice detectado
        for cls_id in cls_ids:
            var = tk.BooleanVar(value=True)
            self._crop_cls_vars[cls_id] = var
            tk.Checkbutton(
                self._crop_cls_frame,
                text=f"Clase {cls_id}",
                variable=var,
                bg=C["panel"], fg=C["text"],
                selectcolor=C["panel2"],
                activebackground=C["panel"],
                activeforeground=C["accent"],
                font=FONT_SM,
            ).pack(anchor="w", padx=8, pady=1)

        tk.Frame(self._crop_cls_frame, bg=C["panel"], height=4).pack()
        if hasattr(self, "_bind_scroll_fn"):
            self.after(50, lambda: self._bind_scroll_fn(self._crop_cls_frame))

    # ══════════════════════════════════════════════════════════════
    #  DIBUJADO
    # ══════════════════════════════════════════════════════════════
    def _canvas_to_img(self, cx, cy):
        """Convierte coordenadas de pantalla a coordenadas de imagen (pixels)."""
        ix = (cx - self._img_offset_x) / self._disp_scale
        iy = (cy - self._img_offset_y) / self._disp_scale
        return ix, iy

    def _img_to_canvas(self, ix, iy):
        cx = ix * self._disp_scale + self._img_offset_x
        cy = iy * self._disp_scale + self._img_offset_y
        return cx, cy

    def _redraw(self):
        if self._cur_img is None:
            return
        self._canvas.delete("all")

        cw = self._canvas.winfo_width()  or 800
        ch = self._canvas.winfo_height() or 600
        zoom = self._zoom_var.get()

        # Calcular escala para ajustar imagen al canvas con zoom
        base_scale = min(cw / self._img_W, ch / self._img_H)
        self._disp_scale = base_scale * zoom

        dw = int(self._img_W * self._disp_scale)
        dh = int(self._img_H * self._disp_scale)
        self._img_offset_x = (cw - dw) // 2
        self._img_offset_y = (ch - dh) // 2

        # Redimensionar imagen
        img_disp = cv2.resize(self._cur_img, (dw, dh), interpolation=cv2.INTER_AREA)
        rgb      = cv2.cvtColor(img_disp, cv2.COLOR_BGR2RGB)
        pil      = Image.fromarray(rgb)
        imgtk    = ImageTk.PhotoImage(pil)
        self._canvas.create_image(self._img_offset_x, self._img_offset_y,
                                  anchor="nw", image=imgtk)
        self._canvas.imgtk = imgtk

        if not self._show_box.get():
            return

        # Dibujar boxes
        for i, box in enumerate(self._boxes):
            selected = (i == self._sel_idx)
            self._draw_box(box, i, selected)

    def _draw_box(self, box, idx, selected):
        x1, y1, x2, y2 = box.to_pixel(self._img_W, self._img_H)
        cx1, cy1 = self._img_to_canvas(x1, y1)
        cx2, cy2 = self._img_to_canvas(x2, y2)

        hex_color = CLASS_COLORS_HEX[box.cls_id % len(CLASS_COLORS_HEX)]
        line_w    = 3 if selected else 2

        # Rectangulo
        self._canvas.create_rectangle(cx1, cy1, cx2, cy2,
                                      outline=hex_color, width=line_w,
                                      tags=f"box_{idx}")

        # Etiqueta con clase
        cls_name = (self._class_names[box.cls_id]
                    if box.cls_id < len(self._class_names)
                    else f"cls {box.cls_id}")
        label_txt = f"{box.cls_id}: {cls_name}"
        lx = cx1 + 3
        ly = max(cy1 - 16, 2)
        self._canvas.create_rectangle(lx-2, ly-1, lx+len(label_txt)*6+2, ly+13,
                                      fill=hex_color, outline="")
        self._canvas.create_text(lx, ly+6, text=label_txt, anchor="w",
                                 fill="#000000", font=FONT_SM)

        # Handles de redimension si seleccionada
        if selected:
            for hx, hy in self._get_handles(cx1, cy1, cx2, cy2):
                self._canvas.create_rectangle(
                    hx-HANDLE_R, hy-HANDLE_R, hx+HANDLE_R, hy+HANDLE_R,
                    fill=C["select"], outline=hex_color, width=2)

    def _get_handles(self, cx1, cy1, cx2, cy2):
        """Devuelve posiciones (canvas) de los 8 handles."""
        mx, my = (cx1+cx2)/2, (cy1+cy2)/2
        return [
            (cx1,cy1), (mx,cy1), (cx2,cy1),
            (cx1,my),            (cx2,my),
            (cx1,cy2), (mx,cy2), (cx2,cy2),
        ]

    def _handle_names(self):
        return ["TL","T","TR","L","R","BL","B","BR"]

    # ══════════════════════════════════════════════════════════════
    #  INTERACCION MOUSE
    # ══════════════════════════════════════════════════════════════
    def _hit_test(self, cx, cy):
        """
        Devuelve (box_idx, drag_mode) para la posicion de canvas (cx,cy).
        drag_mode: "move" | "resize_XX" | None
        """
        # Revisar handles de box seleccionada primero
        if self._sel_idx is not None:
            box = self._boxes[self._sel_idx]
            x1,y1,x2,y2 = box.to_pixel(self._img_W, self._img_H)
            bx1,by1 = self._img_to_canvas(x1,y1)
            bx2,by2 = self._img_to_canvas(x2,y2)
            handles  = self._get_handles(bx1,by1,bx2,by2)
            names    = self._handle_names()
            for (hx,hy), name in zip(handles, names):
                if abs(cx-hx) <= HANDLE_R+2 and abs(cy-hy) <= HANDLE_R+2:
                    return self._sel_idx, f"resize_{name}"

        # Revisar boxes (de atras hacia adelante)
        for i in range(len(self._boxes)-1, -1, -1):
            box = self._boxes[i]
            x1,y1,x2,y2 = box.to_pixel(self._img_W, self._img_H)
            bx1,by1 = self._img_to_canvas(x1,y1)
            bx2,by2 = self._img_to_canvas(x2,y2)
            if bx1 <= cx <= bx2 and by1 <= cy <= by2:
                return i, "move"
        return None, None

    def _on_mouse_down(self, event):
        cx, cy = event.x, event.y
        mode   = self._mode_var.get()

        if mode == "add":
            # Iniciar dibujo de nueva box
            self._new_box_start = (cx, cy)
            self._new_box_rect  = self._canvas.create_rectangle(
                cx, cy, cx, cy,
                outline=CLASS_COLORS_HEX[self._new_cls.get() % len(CLASS_COLORS_HEX)],
                width=2, dash=(4,4))
            return

        # Modo select
        hit_idx, hit_mode = self._hit_test(cx, cy)
        if hit_idx is not None:
            self._push_undo()
            self._sel_idx         = hit_idx
            self._drag_mode       = hit_mode
            self._drag_start      = (cx, cy)
            self._drag_box_orig   = self._boxes[hit_idx].copy()
        else:
            self._sel_idx   = None
            self._drag_mode = None
        self._update_sel_panel()
        self._redraw()

    def _on_mouse_drag(self, event):
        cx, cy = event.x, event.y

        # Modo add: actualizar rect temporal
        if self._mode_var.get() == "add" and self._new_box_start:
            sx, sy = self._new_box_start
            self._canvas.coords(self._new_box_rect, sx, sy, cx, cy)
            return

        if self._drag_mode is None or self._sel_idx is None:
            return

        dx = (cx - self._drag_start[0]) / self._disp_scale
        dy = (cy - self._drag_start[1]) / self._disp_scale
        orig = self._drag_box_orig
        box  = self._boxes[self._sel_idx]

        ox1 = (orig.cx - orig.bw/2) * self._img_W
        oy1 = (orig.cy - orig.bh/2) * self._img_H
        ox2 = (orig.cx + orig.bw/2) * self._img_W
        oy2 = (orig.cy + orig.bh/2) * self._img_H

        m = self._drag_mode
        if m == "move":
            nx1, ny1 = ox1+dx, oy1+dy
            nx2, ny2 = ox2+dx, oy2+dy
            box.from_pixel(nx1, ny1, nx2, ny2, self._img_W, self._img_H)
        elif m == "resize_TL": box.from_pixel(ox1+dx, oy1+dy, ox2, oy2, self._img_W, self._img_H)
        elif m == "resize_TR": box.from_pixel(ox1, oy1+dy, ox2+dx, oy2, self._img_W, self._img_H)
        elif m == "resize_BL": box.from_pixel(ox1+dx, oy1, ox2, oy2+dy, self._img_W, self._img_H)
        elif m == "resize_BR": box.from_pixel(ox1, oy1, ox2+dx, oy2+dy, self._img_W, self._img_H)
        elif m == "resize_T":  box.from_pixel(ox1, oy1+dy, ox2, oy2, self._img_W, self._img_H)
        elif m == "resize_B":  box.from_pixel(ox1, oy1, ox2, oy2+dy, self._img_W, self._img_H)
        elif m == "resize_L":  box.from_pixel(ox1+dx, oy1, ox2, oy2, self._img_W, self._img_H)
        elif m == "resize_R":  box.from_pixel(ox1, oy1, ox2+dx, oy2, self._img_W, self._img_H)

        box.clamp()
        self._dirty = True
        self._dirty_lbl.config(text=" ● modificado ", fg=C["warn"])
        self._update_sel_panel()
        self._redraw()

    def _on_mouse_up(self, event):
        if self._mode_var.get() == "add" and self._new_box_start:
            cx, cy = event.x, event.y
            sx, sy = self._new_box_start
            if abs(cx-sx) > 5 and abs(cy-sy) > 5:
                # Crear nueva box
                self._push_undo()
                ix1, iy1 = self._canvas_to_img(min(sx,cx), min(sy,cy))
                ix2, iy2 = self._canvas_to_img(max(sx,cx), max(sy,cy))
                b = Box(self._new_cls.get(), 0, 0, 0, 0)
                b.from_pixel(ix1, iy1, ix2, iy2, self._img_W, self._img_H)
                b.clamp()
                self._boxes.append(b)
                self._sel_idx = len(self._boxes) - 1
                self._dirty   = True
                self._dirty_lbl.config(text=" ● modificado ", fg=C["warn"])
                self._update_box_listbox()
                self._update_box_count()
                self._update_sel_panel()
                self._redraw()
                self._auto_save()
            if self._new_box_rect:
                self._canvas.delete(self._new_box_rect)
            self._new_box_start = None
            self._new_box_rect  = None

        self._drag_mode = None
        if self._dirty:
            self._auto_save()

    def _on_mouse_move(self, event):
        """Cambiar cursor segun lo que haya debajo."""
        if self._mode_var.get() == "add":
            return
        _, hit_mode = self._hit_test(event.x, event.y)
        cursors = {
            "move":       "fleur",
            "resize_TL":  "size_nw_se",
            "resize_BR":  "size_nw_se",
            "resize_TR":  "size_ne_sw",
            "resize_BL":  "size_ne_sw",
            "resize_T":   "sb_v_double_arrow",
            "resize_B":   "sb_v_double_arrow",
            "resize_L":   "sb_h_double_arrow",
            "resize_R":   "sb_h_double_arrow",
        }
        self._canvas.config(cursor=cursors.get(hit_mode, "arrow"))

    # ══════════════════════════════════════════════════════════════
    #  EDICION
    # ══════════════════════════════════════════════════════════════
    def _delete_selected(self):
        if self._sel_idx is None or not self._boxes:
            return
        self._push_undo()
        self._boxes.pop(self._sel_idx)
        self._sel_idx = None
        self._dirty   = True
        self._dirty_lbl.config(text=" ● modificado ", fg=C["warn"])
        self._update_box_listbox()
        self._update_box_count()
        self._update_sel_panel()
        self._redraw()
        self._auto_save()

    def _on_sel_cls_change(self):
        if self._sel_idx is None:
            return
        self._push_undo()
        self._boxes[self._sel_idx].cls_id = self._sel_cls_var.get()
        self._dirty = True
        self._dirty_lbl.config(text=" ● modificado ", fg=C["warn"])
        self._update_box_listbox()
        self._update_sel_panel()
        self._redraw()
        self._auto_save()

    def _push_undo(self):
        self._undo_stack.append([b.copy() for b in self._boxes])
        if len(self._undo_stack) > 50:
            self._undo_stack.pop(0)

    def _undo(self):
        if not self._undo_stack:
            self._set_status("Nada que deshacer")
            return
        self._boxes   = self._undo_stack.pop()
        self._sel_idx = None
        self._dirty   = True
        self._dirty_lbl.config(text=" ● modificado ", fg=C["warn"])
        self._update_box_listbox()
        self._update_box_count()
        self._update_sel_panel()
        self._redraw()
        self._auto_save()

    # ══════════════════════════════════════════════════════════════
    #  GUARDADO
    # ══════════════════════════════════════════════════════════════
    def _auto_save(self):
        """Guarda silenciosamente al hacer cualquier cambio."""
        self._save_current(silent=True)

    def _save_current(self, silent=False):
        if not self._images:
            return
        lbl_path = self._find_label_path(self._images[self._idx])
        save_boxes(lbl_path, self._boxes)
        self._dirty = False
        self._dirty_lbl.config(text=" ✓ guardado ", fg=C["accent"])
        if not silent:
            self._set_status(f"Guardado: {lbl_path.name}")

    # ══════════════════════════════════════════════════════════════
    #  NAVEGACION
    # ══════════════════════════════════════════════════════════════
    def _prev(self):
        if not self._images:
            return
        if self._dirty:
            self._save_current(silent=True)
        self._idx = (self._idx - 1) % len(self._images)
        self._load_current()

    def _next(self):
        if not self._images:
            return
        if self._dirty:
            self._save_current(silent=True)
        self._idx = (self._idx + 1) % len(self._images)
        self._load_current()

    def _on_file_select(self, event):
        sel = self._file_list.curselection()
        if sel:
            if self._dirty:
                self._save_current(silent=True)
            self._idx = sel[0]
            self._load_current()

    def _on_box_list_select(self, event):
        sel = self._box_listbox.curselection()
        if sel:
            self._sel_idx = sel[0]
            self._update_sel_panel()
            self._redraw()

    # ══════════════════════════════════════════════════════════════
    #  ACTUALIZACIONES UI
    # ══════════════════════════════════════════════════════════════
    def _update_box_listbox(self):
        self._box_listbox.delete(0, "end")
        for i, box in enumerate(self._boxes):
            cls_name = (self._class_names[box.cls_id]
                        if box.cls_id < len(self._class_names)
                        else f"cls {box.cls_id}")
            self._box_listbox.insert("end", f"[{i}] {box.cls_id}: {cls_name}")
        if self._sel_idx is not None and self._sel_idx < len(self._boxes):
            self._box_listbox.selection_set(self._sel_idx)
            self._box_listbox.see(self._sel_idx)

    def _update_box_count(self):
        n = len(self._boxes)
        color = C["accent"] if n > 0 else C["muted"]
        self._box_count_lbl.config(text=f"{n} box(es)", fg=color)

    def _update_sel_panel(self):
        for w in self._sel_panel.winfo_children():
            pass  # ya construido
        if self._sel_idx is None or self._sel_idx >= len(self._boxes):
            self._sel_panel.pack_forget()
            self._no_sel_lbl.pack(anchor="w")
            return
        self._no_sel_lbl.pack_forget()
        self._sel_panel.pack(fill="x")
        box = self._boxes[self._sel_idx]
        self._sel_cls_var.set(box.cls_id)
        cls_name = (self._class_names[box.cls_id]
                    if box.cls_id < len(self._class_names)
                    else "")
        self._sel_cls_lbl.config(text=f"({cls_name})")
        self._coords_lbl.config(
            text=f"cx={box.cx:.3f}  cy={box.cy:.3f}\nbw={box.bw:.3f}  bh={box.bh:.3f}")

    # ══════════════════════════════════════════════════════════════
    #  BROWSE HELPERS
    # ══════════════════════════════════════════════════════════════
    def _scan_cls_from_dataset(self):
        """Escanea todos los labels del dataset y detecta los indices usados."""
        found = set()
        for img_path in self._images:
            lbl = self._find_label_path(img_path)
            if lbl and lbl.exists():
                for line in lbl.read_text(encoding="utf-8").splitlines():
                    parts = line.strip().split()
                    if parts:
                        try: found.add(int(parts[0]))
                        except ValueError: pass
        self._rebuild_crop_cls_filter(sorted(found))

    def _get_allowed_cls(self):
        """Devuelve set de cls_id permitidos, o None si todos estan marcados."""
        if not self._crop_cls_vars:
            return None  # sin filtro definido = todos
        allowed = {i for i, v in self._crop_cls_vars.items() if v.get()}
        # Si todos marcados devolver None (sin filtro)
        if len(allowed) == len(self._crop_cls_vars):
            return None
        return allowed

    def _browse_crop_dir(self):
        d = filedialog.askdirectory(title="Carpeta de salida para crops")
        if d: self._crop_dir.set(d)

    def _browse_move_dir(self):
        d = filedialog.askdirectory(title="Carpeta destino")
        if d: self._move_dir.set(d)

    # ══════════════════════════════════════════════════════════════
    #  EXPORTAR CROPS
    # ══════════════════════════════════════════════════════════════
    def _do_crop_image(self, img_path, boxes, out_dir, pad,
                       split="train", allowed_cls=None):
        """
        Recorta cada bounding box de una imagen y los guarda con su label YOLO.
        allowed_cls: set de cls_id permitidos. None = todos.
        Estructura de salida:
            out_dir/images/<split>/<stem>_cls<id>_<n>.jpg
            out_dir/labels/<split>/<stem>_cls<id>_<n>.txt
        """
        img = cv2.imread(str(img_path))
        if img is None:
            return 0
        h, w = img.shape[:2]

        img_out = out_dir / "images" / split
        lbl_out = out_dir / "labels" / split
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        n = 0
        for i, box in enumerate(boxes):
            if allowed_cls is not None and box.cls_id not in allowed_cls:
                continue
            # Coordenadas del crop en pixels (con padding)
            x1, y1, x2, y2 = box.to_pixel(w, h)
            cx1 = max(0, x1 - pad); cy1 = max(0, y1 - pad)
            cx2 = min(w, x2 + pad); cy2 = min(h, y2 + pad)
            if cx2 <= cx1 or cy2 <= cy1:
                continue
            crop = img[cy1:cy2, cx1:cx2]
            cw = cx2 - cx1
            ch = cy2 - cy1
            if cw < 4 or ch < 4:
                continue

            fname_stem = f"{img_path.stem}_cls{box.cls_id}_{i}"
            cv2.imwrite(str(img_out / f"{fname_stem}.jpg"), crop)

            # Calcular posicion del objeto dentro del crop (normalizada)
            # El objeto original ocupa [x1,y1,x2,y2], el crop empieza en [cx1,cy1]
            obj_x1 = x1 - cx1; obj_y1 = y1 - cy1
            obj_x2 = x2 - cx1; obj_y2 = y2 - cy1
            # Clamp por si acaso
            obj_x1 = max(0, obj_x1); obj_y1 = max(0, obj_y1)
            obj_x2 = min(cw, obj_x2); obj_y2 = min(ch, obj_y2)
            # Normalizar
            ncx = ((obj_x1 + obj_x2) / 2) / cw
            ncy = ((obj_y1 + obj_y2) / 2) / ch
            nbw = (obj_x2 - obj_x1) / cw
            nbh = (obj_y2 - obj_y1) / ch
            # Guardar label
            label_line = f"{box.cls_id} {ncx:.6f} {ncy:.6f} {nbw:.6f} {nbh:.6f}"
            (lbl_out / f"{fname_stem}.txt").write_text(label_line, encoding="utf-8")
            n += 1
        return n

    def _crop_current(self):
        if not self._images:
            self._set_status("No hay imagenes cargadas", error=True); return
        out = self._crop_dir.get().strip()
        if not out:
            messagebox.showwarning("Sin carpeta",
                "Selecciona una carpeta de salida para los crops."); return
        if not self._boxes:
            self._set_status("La imagen actual no tiene boxes"); return
        pad   = self._crop_pad.get()
        split = self._crop_split.get()
        allowed = self._get_allowed_cls()
        n = self._do_crop_image(
            self._images[self._idx], self._boxes, Path(out), pad, split, allowed)
        self._set_status(f"Guardados {n} crop(s) en {out}/images/{split}/")
        self._crop_progress.config(
            text=f"{n} crop(s) + labels en images/{split}/", fg=C["accent"])

    def _crop_all(self):
        if not self._images:
            self._set_status("No hay imagenes cargadas", error=True); return
        out = self._crop_dir.get().strip()
        if not out:
            messagebox.showwarning("Sin carpeta",
                "Selecciona una carpeta de salida para los crops."); return
        if not messagebox.askyesno("Confirmar",
            f"Exportar crops de TODAS las {len(self._images)} imagenes?\n"
            f"Destino: {out}"):
            return
        self._crop_progress.config(text="Exportando...", fg=C["warn"])
        self.update()

        def _thread():
            pad     = self._crop_pad.get()
            split   = self._crop_split.get()
            allowed = self._get_allowed_cls()
            total   = 0
            imgs    = list(self._images)
            for i, img_path in enumerate(imgs):
                lbl_path = self._find_label_path(img_path)
                boxes    = load_boxes(lbl_path)
                total   += self._do_crop_image(img_path, boxes, Path(out),
                                               pad, split, allowed)
                if (i+1) % 10 == 0:
                    self.after(0, lambda n=i+1, t=total:
                        self._crop_progress.config(
                            text=f"{n}/{len(imgs)} imgs — {t} crops",
                            fg=C["warn"]))
            self.after(0, lambda t=total: (
                self._crop_progress.config(
                    text=f"Listo: {t} crops + labels en images/{split}/",
                    fg=C["accent"]),
                self._set_status(f"Crops exportados: {t}")))

        threading.Thread(target=_thread, daemon=True).start()

    # ══════════════════════════════════════════════════════════════
    #  MOVER / COPIAR ARCHIVOS
    # ══════════════════════════════════════════════════════════════
    def _do_transfer(self, img_path, dest_dir, move=True):
        """
        Mueve o copia imagen + label a dest_dir.
        Mantiene la misma estructura: imagen en dest_dir/images/,
        label en dest_dir/labels/ (si existe).
        Si dest_dir no tiene subcarpetas, pone todo plano en dest_dir.
        Devuelve True si ok.
        """
        dest_dir.mkdir(parents=True, exist_ok=True)
        lbl_path = self._find_label_path(img_path)
        op = shutil.move if move else shutil.copy2

        try:
            op(str(img_path), str(dest_dir / img_path.name))
        except Exception as e:
            self._set_status(f"Error al transferir imagen: {e}", error=True)
            return False

        if lbl_path and lbl_path.exists():
            try:
                op(str(lbl_path), str(dest_dir / lbl_path.name))
            except Exception:
                pass  # label opcional

        return True

    def _move_current(self):
        if not self._images: return
        dest = self._move_dir.get().strip()
        if not dest:
            messagebox.showwarning("Sin destino","Selecciona una carpeta destino."); return
        img_path = self._images[self._idx]
        if self._do_transfer(img_path, Path(dest), move=True):
            # Eliminar de la lista y avanzar
            self._images.pop(self._idx)
            self._file_list.delete(self._idx)
            if self._images:
                self._idx = min(self._idx, len(self._images)-1)
                self._load_current()
            else:
                self._cur_img = None
                self._boxes   = []
                self._canvas.delete("all")
                self._counter_lbl.config(text="— / —")
            self._set_status(f"Movida: {img_path.name} → {dest}")
            self._move_progress.config(text=f"Movida: {img_path.name}", fg=C["accent"])

    def _copy_current(self):
        if not self._images: return
        dest = self._move_dir.get().strip()
        if not dest:
            messagebox.showwarning("Sin destino","Selecciona una carpeta destino."); return
        img_path = self._images[self._idx]
        if self._do_transfer(img_path, Path(dest), move=False):
            self._set_status(f"Copiada: {img_path.name} → {dest}")
            self._move_progress.config(text=f"Copiada: {img_path.name}", fg=C["accent"])

    def _move_all(self):
        self._transfer_all(move=True)

    def _copy_all(self):
        self._transfer_all(move=False)

    def _transfer_all(self, move=True):
        if not self._images: return
        dest = self._move_dir.get().strip()
        if not dest:
            messagebox.showwarning("Sin destino","Selecciona una carpeta destino."); return
        verb = "Mover" if move else "Copiar"
        if not messagebox.askyesno("Confirmar",
            f"{verb} TODAS las {len(self._images)} imagenes (+ labels) a:\n{dest}"):
            return
        self._move_progress.config(text=f"{verb.lower()}ndo...", fg=C["warn"])
        self.update()

        def _thread():
            ok = 0
            images_copy = list(self._images)
            for i, img_path in enumerate(images_copy):
                if self._do_transfer(img_path, Path(dest), move=move):
                    ok += 1
                if (i+1) % 10 == 0:
                    self.after(0, lambda n=i+1, o=ok:
                        self._move_progress.config(
                            text=f"{n}/{len(images_copy)} — {o} ok",
                            fg=C["warn"]))
            if move:
                # Recargar lista (las movidas ya no existen)
                self.after(0, self._reload_after_move)
            self.after(0, lambda o=ok: (
                self._move_progress.config(
                    text=f"Listo: {o}/{len(images_copy)} transferidas",
                    fg=C["accent"]),
                self._set_status(f"{o} archivos transferidos a {dest}")))

        threading.Thread(target=_thread, daemon=True).start()

    def _reload_after_move(self):
        """Recarga el dataset filtrando solo las imagenes que siguen existiendo."""
        self._images = [p for p in self._images if p.exists()]
        self._file_list.delete(0, "end")
        for p in self._images:
            self._file_list.insert("end", p.name)
        if self._images:
            self._idx = 0
            self._load_current()
        else:
            self._cur_img = None
            self._boxes   = []
            self._canvas.delete("all")
            self._counter_lbl.config(text="— / —")
            self._set_status("Sin imagenes restantes")

    def _set_status(self, msg, error=False):
        self._status_lbl.config(text=msg, fg=C["danger"] if error else C["muted"])


# ══════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    app = Viewer()
    app.mainloop()