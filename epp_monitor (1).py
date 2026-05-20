"""
===============================================================
  PSA-Erkennungssystem - Arbeitsschutz Projekt
  v5.0 - Hailo-8L / HEF-Unterstuetzung fuer EPP-Modell
===============================================================

SYSTEMLOGIK:
  - Erkennt die NAECHSTE Person (groesste Bounding Box via yolov8n)
  - Alle EPP-Erkennungen erfolgen INNERHALB des Personenkoerpers
  - PSA-Modell laeuft auf dem Hailo-KI-Prozessor (.hef-Format)
  - Prueft PSA: schutzbrille + handschuhe (Paar)
  - Ampelzustaende:
      ROT     (state=0) - Keine Person ODER kein PSA
      GELB    (state=1) - Person erkannt mit teilweise PSA
      GRUEN   (state=2) - Person mit VOLLSTAENDIGEM PSA

HAILO-INTEGRATION:
  - Erfordert hailo_platform (Hailo SDK) auf dem Raspberry Pi + Hailo-8L
  - Auf Entwicklungsrechner (ohne Hailo): automatischer Fallback auf
    CPU-Inferenz mit einem .pt / .onnx Modell (epp_model_fallback)

HARDWARE:
  - Raspberry Pi 5 + Hailo-8L (26 TOPS)
  - GPIO: 3 separate Pins fuer Ampel

Autor: Arbeitsschutz Projekt
"""

from __future__ import annotations

import cv2
import numpy as np
import time
import collections
import threading
import platform
import tkinter as tk
from tkinter import ttk
from pathlib import Path
from ultralytics import YOLO


# ======================================================================
#  ZENTRALE KONFIGURATION
# ======================================================================
CONFIG = {
    # -- Modelle --------------------------------------------------------
    # Personenerkennung: yolov8n ueber Ultralytics (COCO, Klasse 0)
    "person_model":          "models/yolov8n.pt",

    # PSA-Hauptmodell: Hailo HEF (laeuft auf dem KI-Koprozessor)
    "epp_model_hef":         "models/ModeloDefinitvoYoloS.hef",

    # PSA-Fallback-Modell: CPU/GPU (genutzt wenn kein Hailo vorhanden)
    "epp_model_fallback":    "models/Detector_Eyeglasses_Gloves_best.pt",

    # -- Klassen im EPP-Modell (Reihenfolge gemaess data.yaml) ----------
    "epp_classes":           ["schutzbrille", "handschuhe"],

    # -- Konfidenzschwellen ---------------------------------------------
    "person_conf":           0.50,
    "epp_conf":              0.35,

    # -- Kamera ---------------------------------------------------------
    "camera_index":          0,
    "frame_width":           640,
    "frame_height":          480,

    # -- Stabilisierungspuffer (Sekunden) -------------------------------
    "grace_buffer_sec":      1.5,
    "buffer_fps_samples":    10,

    # -- GPIO (nur auf Raspberry Pi / SBC) ------------------------------
    "use_gpio":              False,
    "gpio_pin_red":          22,
    "gpio_pin_yellow":       27,
    "gpio_pin_green":        17,

    # -- Visualisierung -------------------------------------------------
    "show_window":           True,
    "window_name":           "PSA-Monitor - Arbeitsschutz",

    # -- Hailo-Eingabegroesse (muss mit dem HEF kompiliert worden sein) -
    # Uebliche Werte: 640 fuer YOLOv8s, 416 fuer kleinere Varianten
    "hailo_input_size":      640,

    # -- Koerper-Crop-Erweiterung (Anteil, z.B. 0.10 = 10%) ------------
    "body_expand_pct":       0.10,
}


# ======================================================================
#  AMPELZUSTAENDE
# ======================================================================
class AmpelZustand:
    ROT   = 0
    GELB  = 1
    GRUEN = 2

    FARBEN_BGR = {
        ROT:   (0,   0,   220),
        GELB:  (0,   200, 255),
        GRUEN: (0,   200, 0),
    }
    FARBEN_HEX = {
        ROT:   "#dc0000",
        GELB:  "#ffc800",
        GRUEN: "#00c800",
    }
    BESCHRIFTUNGEN = {
        ROT:   "ROT   - Kein PSA / Keine Person",
        GELB:  "GELB  - Teilweises PSA",
        GRUEN: "GRUEN - Vollstaendiges PSA",
    }
    SYMBOLE = {
        ROT:   "[ROT]",
        GELB:  "[GELB]",
        GRUEN: "[GRUEN]",
    }


# ======================================================================
#  HAILO-INFERENZ-WRAPPER
#  Kapselt die gesamte Hailo-SDK-Logik.
#  Auf Nicht-Hailo-Systemen wird automatisch der Fallback genutzt.
# ======================================================================
class HailoEPPInferenz:
    """
    Fuehrt Inferenz mit einem .hef-Modell auf dem Hailo-8L durch.

    KORREKTER AKTIVIERUNGSABLAUF (Hailo SDK):
      1. VDevice erstellen
      2. HEF konfigurieren  -> NetworkGroup
      3. NetworkGroup AKTIVIEREN mit activate()  ← war vorher fehlend!
      4. VStreamParams aus der AKTIVIERTEN Gruppe erstellen
      5. InferVStreams als Context-Manager pro Inferenz-Aufruf

    Die aktivierte Gruppe (_aktive_gruppe) bleibt fuer die gesamte
    Lebensdauer des Objekts offen. freigeben() schliesst sie sauber.

    Ausgabeformate (auto-detect):
      A) Post-NMS flat:  (N, 6+)  -> [y_min,x_min,y_max,x_max, conf, cls]
                                     oder [x1,y1,x2,y2, conf, cls]
      B) Raw YOLO:       (N, 4+K) -> cx,cy,w,h + Klassenscores
      C) Transponiert:   (4+K, N) -> wird automatisch transponiert
      D) Hailo-Dict:     Ausgabe enthaelt mehrere Tensoren (YOLO-Heads)
                         -> werden zusammengefuehrt
    """

    def __init__(self, hef_pfad: str, input_size: int,
                 epp_klassen: list, epp_conf: float):
        self.hef_pfad      = hef_pfad
        self.input_size    = input_size
        self.epp_klassen   = epp_klassen
        self.epp_conf      = epp_conf
        self.bereit        = False
        self._aktive_gruppe = None   # haelt die aktivierte NetworkGroup offen
        self._debug_einmal  = True   # Ausgabeform einmal drucken

        # -- Hailo-SDK importieren ---------------------------------------
        try:
            from hailo_platform import (
                VDevice, HailoStreamInterface,
                InferVStreams, ConfigureParams,
                InputVStreamParams, OutputVStreamParams,
                FormatType, HEF
            )
            self._VDevice              = VDevice
            self._HailoStreamInterface = HailoStreamInterface
            self._InferVStreams         = InferVStreams
            self._ConfigureParams      = ConfigureParams
            self._InputVStreamParams   = InputVStreamParams
            self._OutputVStreamParams  = OutputVStreamParams
            self._FormatType           = FormatType
            self._HEF                  = HEF
        except ImportError:
            print("  [HAILO] hailo_platform nicht gefunden -> Fallback-Modus")
            return

        # -- HEF laden, konfigurieren, AKTIVIEREN ------------------------
        try:
            self._hef    = HEF(hef_pfad)
            self._target = VDevice()

            cfg_params = ConfigureParams.create_from_hef(
                hef=self._hef,
                interface=HailoStreamInterface.PCIe
            )
            netzwerk_gruppen  = self._target.configure(self._hef, cfg_params)
            self._ng          = netzwerk_gruppen[0]   # NetworkGroup (inaktiv)

            # ── KRITISCH: NetworkGroup aktivieren ──────────────────────
            # Ohne diesen Schritt schlaegt jede Inferenz mit
            # HAILO_NETWORK_GROUP_NOT_ACTIVATED fehl.
            self._aktive_gruppe = self._ng.activate()
            print("  [HAILO] NetworkGroup aktiviert.")

            # VStreamParams aus der AKTIVIERTEN Gruppe
            self._input_params = InputVStreamParams.make(
                self._ng,
                quantized=False,
                format_type=FormatType.FLOAT32
            )
            self._output_params = OutputVStreamParams.make(
                self._ng,
                quantized=False,
                format_type=FormatType.FLOAT32
            )

            # Eingabe- und Ausgabeinfo drucken (zur Diagnose)
            eingabe_infos = self._hef.get_input_vstream_infos()
            ausgabe_infos = self._hef.get_output_vstream_infos()

            self._eingabe_name = eingabe_infos[0].name if eingabe_infos else None

            if eingabe_infos:
                shape = eingabe_infos[0].shape   # (H, W, C)
                self.input_size = int(shape[1])
                print(f"  [HAILO] Eingabe  : {self._eingabe_name}  shape={shape}")

            print(f"  [HAILO] Ausgabe-Streams ({len(ausgabe_infos)}):")
            for info in ausgabe_infos:
                print(f"           -> {info.name}  shape={info.shape}")

            if self._eingabe_name is None:
                raise RuntimeError("Kein Eingabe-VStream gefunden.")

            self.bereit = True
            print(f"  [HAILO] Bereit: {Path(hef_pfad).name}")

        except Exception as fehler:
            print(f"  [HAILO] Initialisierungsfehler: {fehler}")
            # Aktive Gruppe sauber schliessen falls teilweise geoeffnet
            if self._aktive_gruppe is not None:
                try:
                    self._aktive_gruppe.__exit__(None, None, None)
                except Exception:
                    pass
                self._aktive_gruppe = None

    # ------------------------------------------------------------------
    def inferieren(self, crop_bgr: np.ndarray) -> list:
        """
        Fuehrt Hailo-Inferenz auf dem Crop durch.
        Gibt eine Liste normierter Erkennungen zurueck.

        Die NetworkGroup muss bereits aktiviert sein (geschieht in __init__).
        InferVStreams wird pro Aufruf als Context-Manager geoeffnet/geschlossen.
        """
        if not self.bereit:
            return []

        s = self.input_size

        # Vorbereitung: skalieren, RGB, float32 normiert, Batch-Dim
        eingabe = cv2.resize(crop_bgr, (s, s), interpolation=cv2.INTER_LINEAR)
        eingabe = cv2.cvtColor(eingabe, cv2.COLOR_BGR2RGB)
        eingabe = eingabe.astype(np.float32) / 255.0
        eingabe = np.expand_dims(eingabe, axis=0)   # (1, H, W, C)

        try:
            # InferVStreams benoetigt eine bereits aktivierte NetworkGroup
            with self._InferVStreams(
                self._ng,
                self._input_params,
                self._output_params
            ) as pipeline:
                eingabe_dict = {self._eingabe_name: eingabe}
                ausgabe_dict = pipeline.infer(eingabe_dict)

        except Exception as fehler:
            print(f"  [HAILO] Inferenzfehler: {fehler}")
            return []

        # Einmal Ausgabeform drucken (Diagnose)
        if self._debug_einmal:
            self._debug_einmal = False
            print("  [HAILO] Ausgabe-Tensor-Formen (erste Inferenz):")
            for k, v in ausgabe_dict.items():
                arr = np.array(v)
                print(f"           {k}: shape={arr.shape}  dtype={arr.dtype}")

        return self._ausgabe_parsen(ausgabe_dict)

    # ------------------------------------------------------------------
    def _bbox_normieren(self, coords: tuple, s: int) -> tuple:
        """
        Normiert Koordinaten auf [0,1].
        Falls die Werte > 1 sind, werden sie als Pixel-Koordinaten
        relativ zur Eingabegroesse (s x s) interpretiert.
        """
        x1, y1, x2, y2 = coords
        if max(abs(x1), abs(y1), abs(x2), abs(y2)) > 1.5:
            # Absolute Pixel-Koordinaten -> normieren
            x1 /= s;  x2 /= s
            y1 /= s;  y2 /= s
        return (
            float(np.clip(x1, 0.0, 1.0)),
            float(np.clip(y1, 0.0, 1.0)),
            float(np.clip(x2, 0.0, 1.0)),
            float(np.clip(y2, 0.0, 1.0)),
        )

    # ------------------------------------------------------------------
    def _ausgabe_parsen(self, ausgabe_dict: dict) -> list:
        """
        Wandelt die rohe Hailo-Ausgabe in normierte Erkennungs-Dicts um.

        Unterstuetzt vier Ausgabeformate (auto-detect per Shape):

          A) Post-NMS flat  (N, >=6):
               Spalten: [x1, y1, x2, y2, konf, cls_id]
               Hailo liefert hier oft Pixel-Koordinaten (0..input_size),
               daher wird _bbox_normieren() eingesetzt.

          B) Post-NMS Hailo-Spezial (N, >=6) mit y_min,x_min,y_max,x_max:
               Hailo-NMS-Ausgabe ist manchmal in y,x-Reihenfolge.
               Wird automatisch erkannt (x1>y1 heuristik nicht noetig,
               da wir immer normieren).

          C) Raw YOLO cx/cy/w/h  (N, 4+K):
               Spalten: [cx, cy, w, h, kl0, kl1, ...]

          D) Transponiert  (4+K, N): wird zu (N, 4+K) transponiert.

        Koordinaten werden immer auf [0,1] normiert.
        """
        erkennungen = []
        n_klassen   = len(self.epp_klassen)
        s           = float(self.input_size)

        for _name, tensor in ausgabe_dict.items():
            arr = np.array(tensor).squeeze()

            if arr.ndim == 0 or arr.size == 0:
                continue

            # -- Variante D: Transponiert (4+K, N) -> normalisieren ----
            if arr.ndim == 2 and arr.shape[0] == (4 + n_klassen):
                arr = arr.T   # -> (N, 4+K)

            # -- Variante A/B: Post-NMS  (N, >=6) ----------------------
            if arr.ndim == 2 and arr.shape[-1] >= 6:
                for zeile in arr:
                    # Hailo-NMS kann [y_min, x_min, y_max, x_max, konf, cls]
                    # ODER [x1, y1, x2, y2, konf, cls] liefern.
                    # Wir lesen immer als (a,b,c,d) und normieren dann.
                    a, b, c, d = (float(zeile[0]), float(zeile[1]),
                                  float(zeile[2]), float(zeile[3]))
                    konf   = float(zeile[4])
                    cls_id = int(round(float(zeile[5])))

                    if konf < self.epp_conf:
                        continue
                    if cls_id < 0 or cls_id >= n_klassen:
                        continue

                    erkennungen.append({
                        "klasse":   self.epp_klassen[cls_id],
                        "konf":     konf,
                        "bbox_rel": self._bbox_normieren((a, b, c, d), s),
                    })

            # -- Variante C: Raw cx/cy/w/h  (N, 4+K) -------------------
            elif arr.ndim == 2 and arr.shape[-1] == (4 + n_klassen):
                for zeile in arr:
                    cx, cy, w, h = (float(zeile[0]), float(zeile[1]),
                                    float(zeile[2]), float(zeile[3]))
                    klassen_konf = zeile[4:]
                    cls_id       = int(np.argmax(klassen_konf))
                    konf         = float(klassen_konf[cls_id])

                    if konf < self.epp_conf:
                        continue
                    if cls_id >= n_klassen:
                        continue

                    hx, hy = w / 2.0, h / 2.0
                    erkennungen.append({
                        "klasse":   self.epp_klassen[cls_id],
                        "konf":     konf,
                        "bbox_rel": self._bbox_normieren(
                            (cx - hx, cy - hy, cx + hx, cy + hy), s),
                    })

        return erkennungen

    # ------------------------------------------------------------------
    def freigeben(self):
        """
        Hailo-Ressourcen sauber freigeben.
        Reihenfolge: aktive Gruppe deaktivieren -> VDevice freigeben.
        """
        self.bereit = False

        # 1. Aktive NetworkGroup deaktivieren (Context-Manager __exit__)
        if self._aktive_gruppe is not None:
            try:
                self._aktive_gruppe.__exit__(None, None, None)
                print("  [HAILO] NetworkGroup deaktiviert.")
            except Exception as e:
                print(f"  [HAILO] Warnung beim Deaktivieren: {e}")
            self._aktive_gruppe = None

        # 2. VDevice freigeben
        try:
            self._target.release()
            print("  [HAILO] VDevice freigegeben.")
        except Exception as e:
            print(f"  [HAILO] Warnung beim VDevice-Release: {e}")


# ======================================================================
#  GPIO-CONTROLLER
# ======================================================================
class GPIOController:
    def __init__(self, use_gpio, pin_red, pin_yellow, pin_green):
        self.use_gpio      = use_gpio
        self.pin_red       = pin_red
        self.pin_yellow    = pin_yellow
        self.pin_green     = pin_green
        self.aktuell_state = None
        self.GPIO          = None

        if use_gpio:
            try:
                import RPi.GPIO as GPIO
                self.GPIO = GPIO
                GPIO.setmode(GPIO.BCM)
                GPIO.setwarnings(False)
                GPIO.setup(pin_red,    GPIO.OUT, initial=GPIO.LOW)
                GPIO.setup(pin_yellow, GPIO.OUT, initial=GPIO.LOW)
                GPIO.setup(pin_green,  GPIO.OUT, initial=GPIO.LOW)
                print(f"GPIO gestartet | Rot={pin_red}  "
                      f"Gelb={pin_yellow}  Gruen={pin_green}")
            except ImportError:
                print("RPi.GPIO nicht verfuegbar -> Simulationsmodus.")
                self.use_gpio = False
        else:
            print("GPIO im SIMULATIONSMODUS")

    def set_state(self, zustand: int):
        if zustand == self.aktuell_state:
            return
        self.aktuell_state = zustand
        print(f"  GPIO: {AmpelZustand.SYMBOLE[zustand]}  "
              f"{AmpelZustand.BESCHRIFTUNGEN[zustand]}")
        if self.use_gpio and self.GPIO is not None:
            G = self.GPIO
            G.output(self.pin_red,
                     G.HIGH if zustand == AmpelZustand.ROT   else G.LOW)
            G.output(self.pin_yellow,
                     G.HIGH if zustand == AmpelZustand.GELB  else G.LOW)
            G.output(self.pin_green,
                     G.HIGH if zustand == AmpelZustand.GRUEN else G.LOW)

    def cleanup(self):
        if self.use_gpio and self.GPIO is not None:
            self.GPIO.cleanup()
            print("GPIO freigegeben.")


# ======================================================================
#  STABILISIERUNGSPUFFER
# ======================================================================
class Stabilisierungspuffer:
    def __init__(self, grace_sec: float, max_samples: int = 10):
        self.grace_sec       = grace_sec
        self.verlauf         = collections.deque(maxlen=max_samples)
        self.bestaetigt      = AmpelZustand.ROT
        self.letzter_wechsel = time.time()
        self._ausstehend     = AmpelZustand.ROT

    def aktualisieren(self, roh: int) -> int:
        self.verlauf.append(roh)
        zaehler   = collections.Counter(self.verlauf)
        dominiert = zaehler.most_common(1)[0][0]
        jetzt     = time.time()

        if dominiert != self.bestaetigt:
            if dominiert != self._ausstehend:
                self._ausstehend     = dominiert
                self.letzter_wechsel = jetzt
            elif jetzt - self.letzter_wechsel >= self.grace_sec:
                self.bestaetigt      = dominiert
                self._ausstehend     = dominiert
                self.letzter_wechsel = jetzt
        else:
            self._ausstehend     = dominiert
            self.letzter_wechsel = jetzt

        return self.bestaetigt

    def stabilitaet_pct(self) -> float:
        if not self.verlauf:
            return 0.0
        z = collections.Counter(self.verlauf)
        return z[self.bestaetigt] / len(self.verlauf) * 100.0


# ======================================================================
#  PSA-ERKENNUNGSMOTOR
# ======================================================================
class PSADetektor:
    """
    Personenerkennung  -> yolov8n (Ultralytics, CPU/GPU)
    PSA-Erkennung      -> Hailo HEF (KI-Prozessor) mit CPU-Fallback
    EPP-Erkennung erfolgt AUSSCHLIESSLICH innerhalb des erkannten Koerpers.
    """

    def __init__(self, cfg: dict):
        self.cfg         = cfg
        self.epp_klassen = cfg["epp_classes"]

        print("\n" + "=" * 62)
        print("  PSA-Erkennungssystem wird geladen...")
        print("=" * 62)

        # 1. Personenmodell (yolov8n, Ultralytics)
        self.person_model = YOLO(cfg["person_model"])
        print(f"  Personenmodell      : {cfg['person_model']}")

        # 2. PSA-Modell: Hailo HEF bevorzugt
        hef_pfad  = Path(cfg["epp_model_hef"])
        fall_pfad = Path(cfg["epp_model_fallback"])

        self._hailo_infer    = None
        self._fallback_model = None
        self._modus          = "keins"

        if hef_pfad.exists():
            print(f"  PSA-Modell (Hailo)  : {hef_pfad.name}")
            self._hailo_infer = HailoEPPInferenz(
                hef_pfad    = str(hef_pfad),
                input_size  = cfg["hailo_input_size"],
                epp_klassen = self.epp_klassen,
                epp_conf    = cfg["epp_conf"],
            )
            if self._hailo_infer.bereit:
                self._modus = "hailo"
                print("  PSA-Inferenz-Modus  : HAILO (KI-Prozessor)")
            else:
                print("  Hailo nicht bereit -> Fallback wird versucht.")
        else:
            print(f"  HEF nicht gefunden ({hef_pfad}) -> Fallback wird versucht.")

        if self._modus != "hailo":
            if fall_pfad.exists():
                self._fallback_model = YOLO(str(fall_pfad))
                self._modus = "fallback"
                print(f"  PSA-Modell (Fallb.) : {fall_pfad.name}")
                print("  PSA-Inferenz-Modus  : CPU/GPU (Fallback)")
            else:
                self._modus = "keins"
                print("  WARNUNG: Kein PSA-Modell verfuegbar!")
                print("    System laeuft NUR mit Personenerkennung.")

        print(f"  PSA-Klassen         : {self.epp_klassen}")
        print("=" * 62 + "\n")

    # ------------------------------------------------------------------
    def _personen_erkennen(self, frame: np.ndarray) -> list:
        ergebnisse = self.person_model(
            frame,
            conf    = self.cfg["person_conf"],
            classes = [0],
            verbose = False
        )
        personen = []
        for r in ergebnisse:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                conf    = float(box.conf[0])
                flaeche = (x2 - x1) * (y2 - y1)
                personen.append({
                    "bbox":    (x1, y1, x2, y2),
                    "conf":    conf,
                    "flaeche": flaeche,
                })
        return personen

    # ------------------------------------------------------------------
    def _naechste_person(self, personen: list):
        if not personen:
            return None
        return max(personen, key=lambda p: p["flaeche"])

    # ------------------------------------------------------------------
    def _crop_person(self, frame: np.ndarray, person: dict) -> tuple:
        """
        Gibt den Crop + Offset (rx1, ry1) fuer die Rueckprojektion zurueck.
        Expandiert den Koerperbereich um body_expand_pct (bleibt im Frame).
        """
        h_f, w_f    = frame.shape[:2]
        x1, y1, x2, y2 = person["bbox"]

        pct = self.cfg.get("body_expand_pct", 0.10)
        dx  = int((x2 - x1) * pct)
        dy  = int((y2 - y1) * pct)

        rx1 = max(0, x1 - dx)
        ry1 = max(0, y1 - dy)
        rx2 = min(w_f, x2 + dx)
        ry2 = min(h_f, y2 + dy)

        crop = frame[ry1:ry2, rx1:rx2]
        return crop, rx1, ry1

    # ------------------------------------------------------------------
    def _leer_ergebnis(self) -> dict:
        return {"schutzbrille": False, "handschuhe": False, "erkennungen": []}

    # ------------------------------------------------------------------
    def _psa_erkennen_hailo(self, frame: np.ndarray, person: dict) -> dict:
        """PSA-Erkennung ueber Hailo-Inferenz."""
        crop, rx1, ry1 = self._crop_person(frame, person)

        if crop.size == 0 or crop.shape[0] < 10 or crop.shape[1] < 10:
            return self._leer_ergebnis()

        crop_h, crop_w  = crop.shape[:2]
        roh_erkennungen = self._hailo_infer.inferieren(crop)

        schutzbrille = False
        handschuhe   = False
        erkennungen  = []

        for det in roh_erkennungen:
            # Normierte Koordinaten -> absolute Pixel im Crop
            rx1_r, ry1_r, rx2_r, ry2_r = det["bbox_rel"]
            bx1 = int(rx1_r * crop_w)
            by1 = int(ry1_r * crop_h)
            bx2 = int(rx2_r * crop_w)
            by2 = int(ry2_r * crop_h)

            # Rueckprojektion auf Original-Frame
            abs_bbox = (rx1 + bx1, ry1 + by1, rx1 + bx2, ry1 + by2)

            erkennungen.append({
                "klasse": det["klasse"],
                "konf":   det["konf"],
                "bbox":   abs_bbox,
            })

            if det["klasse"] == "schutzbrille":
                schutzbrille = True
            elif det["klasse"] == "handschuhe":
                handschuhe = True

        return {
            "schutzbrille": schutzbrille,
            "handschuhe":   handschuhe,
            "erkennungen":  erkennungen,
        }

    # ------------------------------------------------------------------
    def _psa_erkennen_fallback(self, frame: np.ndarray, person: dict) -> dict:
        """PSA-Erkennung ueber Ultralytics (CPU-Fallback)."""
        crop, rx1, ry1 = self._crop_person(frame, person)

        if crop.size == 0 or crop.shape[0] < 10 or crop.shape[1] < 10:
            return self._leer_ergebnis()

        ergebnisse   = self._fallback_model(
            crop, conf=self.cfg["epp_conf"], verbose=False
        )
        schutzbrille = False
        handschuhe   = False
        erkennungen  = []

        for r in ergebnisse:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                if cls_id >= len(self.epp_klassen):
                    continue
                cls_name = self.epp_klassen[cls_id]
                konf_val = float(box.conf[0])
                bx1, by1, bx2, by2 = map(int, box.xyxy[0].cpu().numpy())
                abs_bbox = (rx1 + bx1, ry1 + by1, rx1 + bx2, ry1 + by2)

                erkennungen.append({
                    "klasse": cls_name,
                    "konf":   konf_val,
                    "bbox":   abs_bbox,
                })
                if cls_name == "schutzbrille":
                    schutzbrille = True
                elif cls_name == "handschuhe":
                    handschuhe = True

        return {
            "schutzbrille": schutzbrille,
            "handschuhe":   handschuhe,
            "erkennungen":  erkennungen,
        }

    # ------------------------------------------------------------------
    def _psa_erkennen(self, frame: np.ndarray, person: dict) -> dict:
        """Waehlt automatisch den richtigen Inferenz-Pfad."""
        if self._modus == "hailo":
            return self._psa_erkennen_hailo(frame, person)
        if self._modus == "fallback":
            return self._psa_erkennen_fallback(frame, person)
        return self._leer_ergebnis()

    # ------------------------------------------------------------------
    def roh_zustand_berechnen(self, frame: np.ndarray) -> tuple:
        personen = self._personen_erkennen(frame)
        naechste = self._naechste_person(personen)

        if naechste is None:
            return AmpelZustand.ROT, {
                "alle_personen": [],
                "naechste":      None,
                "psa":           None,
                "meldung":       "Keine Person erkannt",
            }

        psa     = self._psa_erkennen(frame, naechste)
        brille  = psa["schutzbrille"]
        handsch = psa["handschuhe"]

        if brille and handsch:
            zustand = AmpelZustand.GRUEN
            meldung = "PSA vollstaendig"
        elif brille or handsch:
            zustand  = AmpelZustand.GELB
            fehlend  = []
            if not brille:  fehlend.append("Schutzbrille")
            if not handsch: fehlend.append("Handschuhe")
            meldung = f"Fehlend: {', '.join(fehlend)}"
        else:
            zustand = AmpelZustand.ROT
            meldung = "Kein PSA erkannt"

        return zustand, {
            "alle_personen": personen,
            "naechste":      naechste,
            "psa":           psa,
            "meldung":       meldung,
        }

    # ------------------------------------------------------------------
    def freigeben(self):
        if self._hailo_infer is not None:
            self._hailo_infer.freigeben()


# ======================================================================
#  OVERLAY-VISUALISIERER (OpenCV)
# ======================================================================
class Visualisierer:
    F_CYAN = (255, 220,   0)
    F_GELB = (0,   220, 255)

    @staticmethod
    def person_box_zeichnen(frame, person, ist_naechste: bool, zustand: int):
        x1, y1, x2, y2 = person["bbox"]
        farbe = AmpelZustand.FARBEN_BGR[zustand] if ist_naechste else (180, 180, 180)
        dicke = 3 if ist_naechste else 1
        cv2.rectangle(frame, (x1, y1), (x2, y2), farbe, dicke)
        if ist_naechste:
            label = "BEDIENER"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
            cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw + 8, y1), farbe, -1)
            cv2.putText(frame, label, (x1 + 4, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    @staticmethod
    def psa_erkennungen_zeichnen(frame, erkennungen):
        for d in erkennungen:
            ex1, ey1, ex2, ey2 = d["bbox"]
            farbe = (Visualisierer.F_CYAN if d["klasse"] == "schutzbrille"
                     else Visualisierer.F_GELB)
            cv2.rectangle(frame, (ex1, ey1), (ex2, ey2), farbe, 2)
            txt = f"{d['klasse']} {d['konf']:.2f}"
            cv2.putText(frame, txt, (ex1, max(ey1 - 6, 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, farbe, 2)

    @staticmethod
    def ampel_panel_zeichnen(frame, best: int, roh: int,
                              meldung: str, fps: float, stab: float,
                              modus: str = ""):
        h, w = frame.shape[:2]

        # -- Rechtes Panel --
        px, py, pw, ph = w - 165, 10, 155, 245
        overlay = frame.copy()
        cv2.rectangle(overlay, (px - 5, py), (px + pw, py + ph), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

        cv2.putText(frame, "AMPELSTATUS", (px + 5, py + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, (200, 200, 200), 1)

        # Modus-Anzeige
        modus_farbe = ((0, 220, 0)   if modus == "hailo"
                       else (0, 200, 255) if modus == "fallback"
                       else (100, 100, 100))
        cv2.putText(frame, f"[{modus.upper()}]", (px + 5, py + 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, modus_farbe, 1)

        # Ampelkreise
        cx = px + 77
        for i, (z_val, farbe) in enumerate([
            (AmpelZustand.ROT,   AmpelZustand.FARBEN_BGR[AmpelZustand.ROT]),
            (AmpelZustand.GELB,  AmpelZustand.FARBEN_BGR[AmpelZustand.GELB]),
            (AmpelZustand.GRUEN, AmpelZustand.FARBEN_BGR[AmpelZustand.GRUEN]),
        ]):
            cy = py + 68 + i * 58
            cv2.circle(frame, (cx, cy), 23, (40, 40, 40), -1)
            if best == z_val:
                cv2.circle(frame, (cx, cy), 23, farbe, -1)
                hell = tuple(min(255, c + 80) for c in farbe)
                cv2.circle(frame, (cx - 6, cy - 7), 6, hell, -1)

        # -- Statusleiste unten --
        bar_h = 62
        bar_y = h - bar_h
        f_akt = AmpelZustand.FARBEN_BGR[best]

        overlay2 = frame.copy()
        cv2.rectangle(overlay2, (0, bar_y), (w, h), (10, 10, 10), -1)
        cv2.addWeighted(overlay2, 0.75, frame, 0.25, 0, frame)
        cv2.rectangle(frame, (0, bar_y), (w, bar_y + 5), f_akt, -1)

        status_txt = AmpelZustand.BESCHRIFTUNGEN[best].split(" - ")[-1]
        cv2.putText(frame, status_txt, (15, bar_y + 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.78, f_akt, 2)
        cv2.putText(frame, meldung, (15, bar_y + 52),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)

        if fps > 0:
            cv2.putText(frame, f"FPS: {fps:.1f}  |  Stab: {stab:.0f}%",
                        (w - 310, bar_y + 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (150, 150, 150), 1)

        if roh != best:
            cv2.putText(frame, ">> Zustand wechselt...",
                        (w - 280, bar_y + 52),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 200, 50), 1)


# ======================================================================
#  TKINTER-OBERFLAECHE (Dunkelgruen-Theme)
# ======================================================================
TK_BG        = "#0d1f0d"
TK_BG2       = "#142814"
TK_BORDER    = "#2d7a2d"
TK_FG        = "#c8f0c8"
TK_FG_DIM    = "#6aaa6a"
TK_HIGHLIGHT = "#00e600"


class TkMonitorFenster:
    def __init__(self, cfg: dict):
        self.cfg     = cfg
        self.root    = None
        self._lock   = threading.Lock()
        self._laueft = False
        self._info   = {
            "zustand":      AmpelZustand.ROT,
            "meldung":      "Initialisierung...",
            "fps":          0.0,
            "stabilitaet":  0.0,
            "schutzbrille": False,
            "handschuhe":   False,
            "personen":     0,
            "modus":        "keins",
        }

    # ------------------------------------------------------------------
    def zustand_aktualisieren(self, zustand: int, meldung: str,
                               fps: float, stabilitaet: float,
                               psa, anzahl_personen: int, modus: str = ""):
        with self._lock:
            self._info.update({
                "zustand":      zustand,
                "meldung":      meldung,
                "fps":          fps,
                "stabilitaet":  stabilitaet,
                "schutzbrille": psa["schutzbrille"] if psa else False,
                "handschuhe":   psa["handschuhe"]   if psa else False,
                "personen":     anzahl_personen,
                "modus":        modus,
            })

    # ------------------------------------------------------------------
    def _tk_loop(self):
        self.root = tk.Tk()
        self.root.title("PSA-Monitor - Arbeitsschutz")
        self.root.configure(bg=TK_BG)
        self.root.resizable(False, False)
        self.root.geometry("345x490")

        s = ttk.Style(self.root)
        s.theme_use("clam")

        def stilconf(name, **opts):
            s.configure(name, **opts)

        stilconf("Dark.TFrame",   background=TK_BG)
        stilconf("Panel.TFrame",  background=TK_BG2)
        stilconf("Dark.TLabel",   background=TK_BG,  foreground=TK_FG,
                 font=("Consolas", 10))
        stilconf("Panel.TLabel",  background=TK_BG2, foreground=TK_FG,
                 font=("Consolas", 10))
        stilconf("Titel.TLabel",  background=TK_BG,  foreground=TK_HIGHLIGHT,
                 font=("Consolas", 13, "bold"))
        stilconf("Status.TLabel", background=TK_BG,  foreground=TK_FG,
                 font=("Consolas", 11, "bold"))
        stilconf("Dim.TLabel",    background=TK_BG2, foreground=TK_FG_DIM,
                 font=("Consolas", 9))
        stilconf("Green.Horizontal.TProgressbar",
                 background=TK_HIGHLIGHT, troughcolor=TK_BG2,
                 bordercolor=TK_BORDER, lightcolor=TK_HIGHLIGHT,
                 darkcolor=TK_HIGHLIGHT)

        # -- Kopfzeile --
        kopf = ttk.Frame(self.root, style="Dark.TFrame", padding=(10, 8))
        kopf.pack(fill="x")
        ttk.Label(kopf, text="PSA-MONITOR", style="Titel.TLabel").pack(side="left")
        self._fps_var = tk.StringVar(value="FPS: --")
        ttk.Label(kopf, textvariable=self._fps_var,
                  style="Dim.TLabel").pack(side="right")

        tk.Frame(self.root, bg=TK_BORDER, height=2).pack(fill="x")

        # -- Ampelbereich --
        ampel_f = ttk.Frame(self.root, style="Dark.TFrame", padding=(10, 10))
        ampel_f.pack(fill="x")

        self._canvas = tk.Canvas(
            ampel_f, width=80, height=210, bg=TK_BG2,
            highlightthickness=1, highlightbackground=TK_BORDER
        )
        self._canvas.pack(side="left", padx=(0, 12))

        self._kreis_ids = {}
        dunkel = {
            AmpelZustand.ROT:   "#3a0000",
            AmpelZustand.GELB:  "#3a3000",
            AmpelZustand.GRUEN: "#003a00",
        }
        for i, z in enumerate([AmpelZustand.ROT,
                                AmpelZustand.GELB,
                                AmpelZustand.GRUEN]):
            cy  = 32 + i * 62
            oid = self._canvas.create_oval(
                12, cy - 22, 68, cy + 22,
                fill=dunkel[z], outline=TK_BORDER, width=2
            )
            self._kreis_ids[z] = oid

        rechts = ttk.Frame(ampel_f, style="Dark.TFrame")
        rechts.pack(side="left", fill="both", expand=True)

        ttk.Label(rechts, text="AKTUELLER STATUS",
                  style="Dim.TLabel").pack(anchor="w")

        self._zustand_var = tk.StringVar(value="Initialisierung...")
        self._zustand_lbl = ttk.Label(
            rechts, textvariable=self._zustand_var,
            style="Status.TLabel", wraplength=210
        )
        self._zustand_lbl.pack(anchor="w", pady=(4, 0))

        self._meldung_var = tk.StringVar(value="")
        ttk.Label(rechts, textvariable=self._meldung_var,
                  style="Panel.TLabel", wraplength=210).pack(anchor="w", pady=(2, 0))

        self._modus_var = tk.StringVar(value="Modus: --")
        ttk.Label(rechts, textvariable=self._modus_var,
                  style="Dim.TLabel").pack(anchor="w", pady=(6, 0))

        tk.Frame(self.root, bg=TK_BORDER, height=1).pack(
            fill="x", padx=10, pady=(4, 0))

        # -- PSA-Details --
        psa_f = ttk.Frame(self.root, style="Panel.TFrame", padding=(14, 10))
        psa_f.pack(fill="x", padx=10, pady=(6, 0))

        ttk.Label(psa_f, text="PSA-AUSRUESTUNG",
                  style="Dim.TLabel").grid(row=0, column=0, columnspan=2,
                                            sticky="w", pady=(0, 6))

        ttk.Label(psa_f, text="Schutzbrille:",
                  style="Panel.TLabel").grid(row=1, column=0, sticky="w")
        self._brille_var = tk.StringVar(value="--")
        self._brille_lbl = ttk.Label(psa_f, textvariable=self._brille_var,
                                      style="Panel.TLabel")
        self._brille_lbl.grid(row=1, column=1, sticky="w", padx=(8, 0))

        ttk.Label(psa_f, text="Handschuhe:",
                  style="Panel.TLabel").grid(row=2, column=0, sticky="w",
                                              pady=(4, 0))
        self._handsch_var = tk.StringVar(value="--")
        self._handsch_lbl = ttk.Label(psa_f, textvariable=self._handsch_var,
                                       style="Panel.TLabel")
        self._handsch_lbl.grid(row=2, column=1, sticky="w",
                                padx=(8, 0), pady=(4, 0))

        tk.Frame(self.root, bg=TK_BORDER, height=1).pack(
            fill="x", padx=10, pady=(8, 0))

        # -- Stabilitaet / Personen --
        info_f = ttk.Frame(self.root, style="Dark.TFrame", padding=(14, 8))
        info_f.pack(fill="x")

        ttk.Label(info_f, text="Stabilitaet:",
                  style="Dark.TLabel").grid(row=0, column=0, sticky="w")
        self._stab_bar = ttk.Progressbar(
            info_f, orient="horizontal", length=155,
            mode="determinate", style="Green.Horizontal.TProgressbar"
        )
        self._stab_bar.grid(row=0, column=1, padx=(8, 0))
        self._stab_var = tk.StringVar(value="0%")
        ttk.Label(info_f, textvariable=self._stab_var,
                  style="Dark.TLabel").grid(row=0, column=2, padx=(6, 0))

        ttk.Label(info_f, text="Personen:",
                  style="Dark.TLabel").grid(row=1, column=0, sticky="w",
                                             pady=(4, 0))
        self._personen_var = tk.StringVar(value="0")
        ttk.Label(info_f, textvariable=self._personen_var,
                  style="Dark.TLabel").grid(row=1, column=1, sticky="w",
                                             padx=(8, 0), pady=(4, 0))

        # -- Fusszeile --
        tk.Frame(self.root, bg=TK_BORDER, height=1).pack(
            fill="x", padx=10, pady=(4, 0))
        fuss = ttk.Frame(self.root, style="Dark.TFrame", padding=(10, 6))
        fuss.pack(fill="x", side="bottom")
        ttk.Label(fuss, text="[Q] Beenden  [S] Screenshot",
                  style="Dim.TLabel").pack(side="left")
        ttk.Label(fuss, text="Arbeitsschutz Projekt",
                  style="Dim.TLabel").pack(side="right")

        self._laueft = True
        self._tk_aktualisieren()
        self.root.protocol("WM_DELETE_WINDOW", self._beim_schliessen)
        self.root.mainloop()

    # ------------------------------------------------------------------
    def _tk_aktualisieren(self):
        if not self._laueft:
            return

        with self._lock:
            info = dict(self._info)

        z = info["zustand"]

        farb_dunkel = {
            AmpelZustand.ROT:   "#3a0000",
            AmpelZustand.GELB:  "#3a3000",
            AmpelZustand.GRUEN: "#003a00",
        }
        farb_hell = {
            AmpelZustand.ROT:   "#dc0000",
            AmpelZustand.GELB:  "#ffc800",
            AmpelZustand.GRUEN: "#00e600",
        }
        for z_val, oid in self._kreis_ids.items():
            self._canvas.itemconfig(
                oid,
                fill=farb_hell[z_val] if z == z_val else farb_dunkel[z_val]
            )

        self._zustand_var.set(
            AmpelZustand.BESCHRIFTUNGEN[z].split(" - ")[-1]
        )
        self._meldung_var.set(info["meldung"])
        self._zustand_lbl.configure(foreground=AmpelZustand.FARBEN_HEX[z])

        modus = info["modus"]
        self._modus_var.set(f"Inferenz: {modus.upper() if modus else '--'}")

        def psa_txt(ok: bool) -> str:
            return "[ OK ] Erkannt" if ok else "[WARN] Nicht erkannt"

        br = info["schutzbrille"]
        ha = info["handschuhe"]
        self._brille_var.set(psa_txt(br))
        self._handsch_var.set(psa_txt(ha))
        self._brille_lbl.configure(foreground="#00e600" if br else "#ff4444")
        self._handsch_lbl.configure(foreground="#00e600" if ha else "#ff4444")

        stab = info["stabilitaet"]
        self._stab_bar["value"] = stab
        self._stab_var.set(f"{stab:.0f}%")

        fps = info["fps"]
        self._fps_var.set(f"FPS: {fps:.1f}" if fps > 0 else "FPS: --")
        self._personen_var.set(str(info["personen"]))

        self.root.after(100, self._tk_aktualisieren)

    # ------------------------------------------------------------------
    def _beim_schliessen(self):
        self._laueft = False
        if self.root:
            self.root.destroy()

    def starten(self):
        t = threading.Thread(target=self._tk_loop, daemon=True)
        t.start()

    def laeuft(self) -> bool:
        return self._laueft or self.root is None


# ======================================================================
#  HAUPTLOOP
# ======================================================================
def starten():
    cfg = CONFIG

    gpio = GPIOController(
        use_gpio   = cfg["use_gpio"],
        pin_red    = cfg["gpio_pin_red"],
        pin_yellow = cfg["gpio_pin_yellow"],
        pin_green  = cfg["gpio_pin_green"],
    )

    detektor = PSADetektor(cfg)
    puffer   = Stabilisierungspuffer(
        grace_sec   = cfg["grace_buffer_sec"],
        max_samples = cfg["buffer_fps_samples"],
    )

    tk_fenster = TkMonitorFenster(cfg)
    tk_fenster.starten()
    time.sleep(0.6)

    print(f"Kamera wird geoeffnet (Index {cfg['camera_index']})...")
    backend = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_V4L2
    cap     = cv2.VideoCapture(cfg["camera_index"], backend)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  cfg["frame_width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg["frame_height"])

    if not cap.isOpened():
        print("FEHLER: Kamera konnte nicht geoeffnet werden.")
        detektor.freigeben()
        return

    print(f"Kamera geoeffnet: "
          f"{int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
          f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")
    print("\n  [Q] Beenden  |  [S] Screenshot\n")

    fps_zaehler  = 0
    fps_start    = time.time()
    aktuell_fps  = 0.0
    screenshot_n = 0
    vis          = Visualisierer()
    modus        = detektor._modus

    try:
        while True:
            if not tk_fenster.laeuft():
                print("\n  Tkinter-Fenster geschlossen. Beende...")
                break

            ret, frame = cap.read()
            if not ret or frame is None:
                print("Kein Frame verfuegbar.")
                time.sleep(0.05)
                continue

            roh_zustand, info = detektor.roh_zustand_berechnen(frame)
            best_zustand      = puffer.aktualisieren(roh_zustand)
            stabilitaet       = puffer.stabilitaet_pct()

            gpio.set_state(best_zustand)

            tk_fenster.zustand_aktualisieren(
                zustand         = best_zustand,
                meldung         = info["meldung"],
                fps             = aktuell_fps,
                stabilitaet     = stabilitaet,
                psa             = info["psa"],
                anzahl_personen = len(info["alle_personen"]),
                modus           = modus,
            )

            if cfg["show_window"]:
                for p in info["alle_personen"]:
                    ist_naechste = (
                        info["naechste"] is not None and
                        p["bbox"] == info["naechste"]["bbox"]
                    )
                    if not ist_naechste:
                        vis.person_box_zeichnen(frame, p, False, best_zustand)

                if info["naechste"] is not None:
                    vis.person_box_zeichnen(
                        frame, info["naechste"], True, best_zustand)
                    if info["psa"] and info["psa"]["erkennungen"]:
                        vis.psa_erkennungen_zeichnen(
                            frame, info["psa"]["erkennungen"])

                vis.ampel_panel_zeichnen(
                    frame   = frame,
                    best    = best_zustand,
                    roh     = roh_zustand,
                    meldung = info["meldung"],
                    fps     = aktuell_fps,
                    stab    = stabilitaet,
                    modus   = modus,
                )
                cv2.imshow(cfg["window_name"], frame)

            fps_zaehler += 1
            abgelaufen   = time.time() - fps_start
            if abgelaufen >= 1.0:
                aktuell_fps = fps_zaehler / abgelaufen
                fps_zaehler = 0
                fps_start   = time.time()

            taste = cv2.waitKey(1) & 0xFF
            if taste == ord('q'):
                print("\n  Wird beendet...")
                break
            elif taste == ord('s'):
                screenshot_n += 1
                datei = f"screenshot_{screenshot_n:03d}.jpg"
                cv2.imwrite(datei, frame)
                print(f"  Screenshot gespeichert: {datei}")

            if cfg["show_window"]:
                try:
                    if cv2.getWindowProperty(
                            cfg["window_name"], cv2.WND_PROP_VISIBLE) < 1:
                        print("\n  Fenster geschlossen.")
                        break
                except cv2.error:
                    break

    except KeyboardInterrupt:
        print("\n  Durch Benutzer unterbrochen.")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        detektor.freigeben()
        gpio.cleanup()
        print("System ordnungsgemaess beendet.")


# ======================================================================
#  TESTMODUS (Einzelbild)
# ======================================================================
def test_mit_bild(bildpfad: str):
    cfg      = CONFIG
    detektor = PSADetektor(cfg)

    frame = cv2.imread(bildpfad)
    if frame is None:
        print(f"Bild nicht geladen: {bildpfad}")
        detektor.freigeben()
        return

    roh_zustand, info = detektor.roh_zustand_berechnen(frame)

    print(f"\n  Bild              : {bildpfad}")
    print(f"  Erkannte Personen : {len(info['alle_personen'])}")
    print(f"  Inferenz-Modus    : {detektor._modus}")
    print(f"  Roh-Zustand       : {AmpelZustand.BESCHRIFTUNGEN[roh_zustand]}")
    print(f"  Meldung           : {info['meldung']}")
    if info["psa"]:
        print(f"  Schutzbrille      : {info['psa']['schutzbrille']}")
        print(f"  Handschuhe        : {info['psa']['handschuhe']}")
        print(f"  PSA-Erkennungen   : {len(info['psa']['erkennungen'])}")

    vis = Visualisierer()
    if info["naechste"]:
        vis.person_box_zeichnen(frame, info["naechste"], True, roh_zustand)
        if info["psa"] and info["psa"]["erkennungen"]:
            vis.psa_erkennungen_zeichnen(frame, info["psa"]["erkennungen"])

    vis.ampel_panel_zeichnen(frame, roh_zustand, roh_zustand,
                              info["meldung"], 0, 100,
                              modus=detektor._modus)

    ergebnis = "testergebnis.jpg"
    cv2.imwrite(ergebnis, frame)
    print(f"\n  Ergebnis gespeichert: {ergebnis}")

    cv2.imshow("PSA-Erkennung - Test", frame)
    while True:
        taste = cv2.waitKey(100) & 0xFF
        if taste == 27:
            break
        try:
            if cv2.getWindowProperty("PSA-Erkennung - Test",
                                      cv2.WND_PROP_VISIBLE) < 1:
                break
        except cv2.error:
            break

    cv2.destroyAllWindows()
    detektor.freigeben()


# ======================================================================
if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        test_mit_bild(sys.argv[1])
    else:
        starten()
