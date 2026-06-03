import os
import json
import time
import threading
import logging
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------

REGISTRY_FILE = Path("_registry.json")
OUTPUT_DIR    = Path("output")
LOG_FILE      = Path("generator.log")

# ---------------------------------------------------------------------------
# DARK THEME COLORS
# ---------------------------------------------------------------------------

BG          = "#1e1e2e"
BG_CARD     = "#2a2a3e"
BG_INPUT    = "#313145"
ACCENT      = "#7965AF"
ACCENT_DARK = "#5a4a8a"
TEXT        = "#e0e0f0"
TEXT_MUTED  = "#888aaa"
SUCCESS     = "#4caf78"
WARNING     = "#f0a030"
ERROR       = "#e05555"
PENDING     = "#5588cc"
BORDER      = "#3a3a55"

STATUS_COLORS = {
    "completed":   SUCCESS,
    "pending":     PENDING,
    "in_progress": WARNING,
    "error":       ERROR,
}

STATUS_ICONS = {
    "completed":   "OK",
    "pending":     "..",
    "in_progress": ">>",
    "error":       "!!",
}

TIER_COLORS = {
    1: "#e05555",
    2: "#f0a030",
    3: "#4caf78",
}

# ---------------------------------------------------------------------------
# MAIN APP
# ---------------------------------------------------------------------------

class LibraryApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Librionary — Doc Generator")
        self.geometry("1100x720")
        self.minsize(900, 600)
        self.configure(bg=BG)

        self._generator_thread = None
        self._stop_flag        = threading.Event()
        self._registry         = {}
        self._filter_status    = tk.StringVar(value="all")
        self._filter_ecosystem = tk.StringVar(value="all")
        self._search_var       = tk.StringVar()
        self._search_var.trace_add("write", lambda *_: self._refresh_table())

        self._build_ui()
        self._load_registry()
        self._start_log_tail()

    # -----------------------------------------------------------------------
    # UI BUILD
    # -----------------------------------------------------------------------

    def _build_ui(self):
        self._style()

        # Top bar
        topbar = tk.Frame(self, bg=BG_CARD, height=52)
        topbar.pack(fill="x", side="top")
        topbar.pack_propagate(False)

        tk.Label(topbar, text="Librionary", font=("Segoe UI", 15, "bold"),
                 bg=BG_CARD, fg=ACCENT).pack(side="left", padx=18, pady=12)
        tk.Label(topbar, text="Documentation Generator",
                 font=("Segoe UI", 10), bg=BG_CARD, fg=TEXT_MUTED).pack(side="left", pady=12)

        self._lbl_stats = tk.Label(topbar, text="", font=("Segoe UI", 10),
                                   bg=BG_CARD, fg=TEXT_MUTED)
        self._lbl_stats.pack(side="right", padx=18)

        # Main pane
        pane = tk.PanedWindow(self, orient="horizontal", bg=BG,
                              sashwidth=4, sashrelief="flat")
        pane.pack(fill="both", expand=True, padx=0, pady=0)

        # LEFT — library list
        left = tk.Frame(pane, bg=BG)
        pane.add(left, minsize=520)

        self._build_toolbar(left)
        self._build_table(left)

        # RIGHT — detail + log
        right = tk.Frame(pane, bg=BG)
        pane.add(right, minsize=320)

        self._build_detail(right)
        self._build_log(right)

        # Bottom bar
        self._build_bottom()

    def _style(self):
        s = ttk.Style(self)
        s.theme_use("clam")
        s.configure("Treeview",
                    background=BG_CARD, foreground=TEXT,
                    fieldbackground=BG_CARD, rowheight=28,
                    font=("Segoe UI", 10), borderwidth=0)
        s.configure("Treeview.Heading",
                    background=BG, foreground=TEXT_MUTED,
                    font=("Segoe UI", 9, "bold"), relief="flat")
        s.map("Treeview",
              background=[("selected", ACCENT_DARK)],
              foreground=[("selected", TEXT)])
        s.configure("Vertical.TScrollbar",
                    background=BG_CARD, troughcolor=BG,
                    arrowcolor=TEXT_MUTED, borderwidth=0)
        s.configure("TCombobox",
                    fieldbackground=BG_INPUT, background=BG_INPUT,
                    foreground=TEXT, selectbackground=ACCENT,
                    arrowcolor=TEXT_MUTED)
        s.map("TCombobox", fieldbackground=[("readonly", BG_INPUT)])

    def _build_toolbar(self, parent):
        bar = tk.Frame(parent, bg=BG, pady=8)
        bar.pack(fill="x", padx=12)

        # Search
        tk.Label(bar, text="Search", bg=BG, fg=TEXT_MUTED,
                 font=("Segoe UI", 9)).pack(side="left")
        entry = tk.Entry(bar, textvariable=self._search_var,
                         bg=BG_INPUT, fg=TEXT, insertbackground=TEXT,
                         relief="flat", font=("Segoe UI", 10), width=18)
        entry.pack(side="left", padx=(4, 14), ipady=4)

        # Status filter
        tk.Label(bar, text="Status", bg=BG, fg=TEXT_MUTED,
                 font=("Segoe UI", 9)).pack(side="left")
        cb_status = ttk.Combobox(bar, textvariable=self._filter_status,
                                 values=["all", "pending", "completed",
                                         "in_progress", "error"],
                                 state="readonly", width=11,
                                 font=("Segoe UI", 10))
        cb_status.pack(side="left", padx=(4, 14), ipady=2)
        cb_status.bind("<<ComboboxSelected>>", lambda _: self._refresh_table())

        # Ecosystem filter
        tk.Label(bar, text="Ecosystem", bg=BG, fg=TEXT_MUTED,
                 font=("Segoe UI", 9)).pack(side="left")
        cb_eco = ttk.Combobox(bar, textvariable=self._filter_ecosystem,
                              values=["all", "javascript", "python",
                                      "kotlin", "java", "swift",
                                      "dart", "rust", "go"],
                              state="readonly", width=12,
                              font=("Segoe UI", 10))
        cb_eco.pack(side="left", padx=(4, 0), ipady=2)
        cb_eco.bind("<<ComboboxSelected>>", lambda _: self._refresh_table())

        # Reload button
        tk.Button(bar, text="Reload", command=self._load_registry,
                  bg=BG_INPUT, fg=TEXT_MUTED, relief="flat",
                  font=("Segoe UI", 9), cursor="hand2",
                  activebackground=BORDER, activeforeground=TEXT,
                  padx=10, pady=3).pack(side="right")

    def _build_table(self, parent):
        frame = tk.Frame(parent, bg=BG)
        frame.pack(fill="both", expand=True, padx=12, pady=(0, 8))

        cols = ("st", "tier", "name", "ecosystem", "registry", "updated")
        self._tree = ttk.Treeview(frame, columns=cols, show="headings",
                                  selectmode="browse")

        self._tree.heading("st",        text="")
        self._tree.heading("tier",      text="T")
        self._tree.heading("name",      text="Library")
        self._tree.heading("ecosystem", text="Ecosystem")
        self._tree.heading("registry",  text="Registry")
        self._tree.heading("updated",   text="Generated")

        self._tree.column("st",        width=34,  stretch=False, anchor="center")
        self._tree.column("tier",      width=28,  stretch=False, anchor="center")
        self._tree.column("name",      width=180, stretch=True)
        self._tree.column("ecosystem", width=100, stretch=False)
        self._tree.column("registry",  width=80,  stretch=False)
        self._tree.column("updated",   width=130, stretch=False)

        vsb = ttk.Scrollbar(frame, orient="vertical",
                            command=self._tree.yview)
        self._tree.configure(yscrollcommand=vsb.set)

        self._tree.pack(side="left", fill="both", expand=True)
        vsb.pack(side="right", fill="y")

        self._tree.bind("<<TreeviewSelect>>", self._on_select)

        # Row tags for colors
        for status, color in STATUS_COLORS.items():
            self._tree.tag_configure(status, foreground=color)

    def _build_detail(self, parent):
        frame = tk.Frame(parent, bg=BG_CARD,
                         highlightbackground=BORDER, highlightthickness=1)
        frame.pack(fill="x", padx=12, pady=(12, 6))

        tk.Label(frame, text="Library detail", font=("Segoe UI", 9, "bold"),
                 bg=BG_CARD, fg=TEXT_MUTED).pack(anchor="w", padx=12, pady=(8, 4))

        self._detail_text = tk.Text(frame, height=9, bg=BG_CARD, fg=TEXT,
                                    font=("Segoe UI", 9), relief="flat",
                                    state="disabled", wrap="word",
                                    insertbackground=TEXT)
        self._detail_text.pack(fill="x", padx=12, pady=(0, 10))

        # Action buttons
        btn_frame = tk.Frame(frame, bg=BG_CARD)
        btn_frame.pack(fill="x", padx=12, pady=(0, 10))

        self._btn_run_one = tk.Button(btn_frame, text="Run this library",
                                      command=self._run_selected,
                                      bg=ACCENT, fg="white", relief="flat",
                                      font=("Segoe UI", 9, "bold"),
                                      cursor="hand2", padx=12, pady=5,
                                      activebackground=ACCENT_DARK,
                                      activeforeground="white",
                                      state="disabled")
        self._btn_run_one.pack(side="left", padx=(0, 8))

        self._btn_reset_one = tk.Button(btn_frame, text="Reset to pending",
                                        command=self._reset_selected,
                                        bg=BG_INPUT, fg=TEXT_MUTED, relief="flat",
                                        font=("Segoe UI", 9), cursor="hand2",
                                        padx=12, pady=5,
                                        activebackground=BORDER,
                                        activeforeground=TEXT,
                                        state="disabled")
        self._btn_reset_one.pack(side="left")

        self._btn_open_file = tk.Button(btn_frame, text="Open JSON",
                                        command=self._open_output_file,
                                        bg=BG_INPUT, fg=TEXT_MUTED, relief="flat",
                                        font=("Segoe UI", 9), cursor="hand2",
                                        padx=12, pady=5,
                                        activebackground=BORDER,
                                        activeforeground=TEXT,
                                        state="disabled")
        self._btn_open_file.pack(side="left", padx=(8, 0))

    def _build_log(self, parent):
        frame = tk.Frame(parent, bg=BG)
        frame.pack(fill="both", expand=True, padx=12, pady=(0, 6))

        tk.Label(frame, text="Log", font=("Segoe UI", 9, "bold"),
                 bg=BG, fg=TEXT_MUTED).pack(anchor="w", pady=(4, 4))

        self._log_box = scrolledtext.ScrolledText(
            frame, bg=BG_CARD, fg=TEXT_MUTED,
            font=("Consolas", 8), relief="flat",
            state="disabled", wrap="none",
            highlightbackground=BORDER, highlightthickness=1)
        self._log_box.pack(fill="both", expand=True)

        self._log_box.tag_configure("error",   foreground=ERROR)
        self._log_box.tag_configure("success", foreground=SUCCESS)
        self._log_box.tag_configure("warn",    foreground=WARNING)
        self._log_box.tag_configure("info",    foreground=TEXT_MUTED)

    def _build_bottom(self):
        bar = tk.Frame(self, bg=BG_CARD, height=48)
        bar.pack(fill="x", side="bottom")
        bar.pack_propagate(False)

        self._btn_run_tier1 = self._bottom_btn(bar, "Run Tier 1",
                                                lambda: self._run_tier(1))
        self._btn_run_tier2 = self._bottom_btn(bar, "Run Tier 2",
                                                lambda: self._run_tier(2))
        self._btn_run_tier3 = self._bottom_btn(bar, "Run Tier 3",
                                                lambda: self._run_tier(3))
        self._btn_run_all   = self._bottom_btn(bar, "Run All Pending",
                                                self._run_all,
                                                accent=True)
        self._btn_stop      = self._bottom_btn(bar, "Stop",
                                                self._stop_generator,
                                                color=ERROR,
                                                state="disabled")

        self._lbl_progress = tk.Label(bar, text="", font=("Segoe UI", 9),
                                      bg=BG_CARD, fg=TEXT_MUTED)
        self._lbl_progress.pack(side="right", padx=16)

    def _bottom_btn(self, parent, text, cmd,
                    accent=False, color=None, state="normal"):
        bg = color or (ACCENT if accent else BG_INPUT)
        fg = "white" if accent or color else TEXT_MUTED
        btn = tk.Button(parent, text=text, command=cmd,
                        bg=bg, fg=fg, relief="flat",
                        font=("Segoe UI", 9, "bold" if accent else "normal"),
                        cursor="hand2", padx=14, pady=6,
                        activebackground=ACCENT_DARK if accent else BORDER,
                        activeforeground="white", state=state)
        btn.pack(side="left", padx=(10, 0), pady=8)
        return btn

    # -----------------------------------------------------------------------
    # REGISTRY
    # -----------------------------------------------------------------------

    def _load_registry(self):
        if not REGISTRY_FILE.exists():
            self._log_append("Registry file not found: _registry.json", "error")
            return
        try:
            with open(REGISTRY_FILE, "r", encoding="utf-8") as f:
                self._registry = json.load(f)
            self._refresh_table()
            self._update_stats()
        except Exception as e:
            self._log_append(f"Error loading registry: {e}", "error")

    def _save_registry(self):
        self._registry["meta"]["last_updated"] = \
            datetime.now(timezone.utc).isoformat()
        with open(REGISTRY_FILE, "w", encoding="utf-8") as f:
            json.dump(self._registry, f, indent=2, ensure_ascii=False)

    def _refresh_table(self):
        self._tree.delete(*self._tree.get_children())
        if not self._registry:
            return

        status_f = self._filter_status.get()
        eco_f    = self._filter_ecosystem.get()
        search   = self._search_var.get().lower().strip()

        for lib in self._registry.get("libraries", []):
            if status_f != "all" and lib["status"] != status_f:
                continue
            if eco_f != "all" and lib["ecosystem"] != eco_f:
                continue
            if search and search not in lib["name"].lower():
                continue

            icon    = STATUS_ICONS.get(lib["status"], "??")
            updated = lib.get("last_generated") or ""
            if updated:
                updated = updated[:10]

            self._tree.insert("", "end", iid=lib["id"],
                              values=(
                                  icon,
                                  lib.get("tier", ""),
                                  lib["name"],
                                  lib["ecosystem"],
                                  lib["registry"],
                                  updated,
                              ),
                              tags=(lib["status"],))

        self._update_stats()

    def _update_stats(self):
        meta = self._registry.get("meta", {})
        total     = meta.get("total", 0)
        completed = meta.get("completed", 0)
        pending   = meta.get("pending", 0)
        errors    = sum(1 for l in self._registry.get("libraries", [])
                        if l["status"] == "error")
        pct = int(completed / total * 100) if total else 0
        self._lbl_stats.config(
            text=f"Completed: {completed}/{total} ({pct}%)  "
                 f"Pending: {pending}  Errors: {errors}")

    # -----------------------------------------------------------------------
    # TABLE SELECTION
    # -----------------------------------------------------------------------

    def _on_select(self, _event=None):
        sel = self._tree.selection()
        if not sel:
            return
        lib_id = sel[0]
        lib = next((l for l in self._registry.get("libraries", [])
                    if l["id"] == lib_id), None)
        if not lib:
            return

        self._selected_lib = lib
        self._show_detail(lib)
        self._btn_run_one.config(state="normal")
        self._btn_reset_one.config(state="normal")

        output_path = OUTPUT_DIR / lib["output_file"].replace("output/", "")
        self._btn_open_file.config(
            state="normal" if output_path.exists() else "disabled")

    def _show_detail(self, lib):
        status  = lib.get("status", "")
        error   = lib.get("error") or ""
        updated = lib.get("last_generated") or "Never"
        if updated != "Never":
            updated = updated[:19].replace("T", " ")

        lines = [
            f"Name       : {lib['name']}",
            f"ID         : {lib['id']}",
            f"Ecosystem  : {lib['ecosystem']}",
            f"Registry   : {lib['registry']}",
            f"Tier       : {lib.get('tier', '?')}",
            f"Status     : {status.upper()}",
            f"Generated  : {updated}",
            f"Output     : {lib.get('output_file', '')}",
            f"Docs URL   : {lib.get('docs_url', '')}",
        ]
        if error:
            lines.append(f"Error      : {error}")

        self._detail_text.config(state="normal")
        self._detail_text.delete("1.0", "end")
        self._detail_text.insert("end", "\n".join(lines))
        self._detail_text.config(state="disabled")

    # -----------------------------------------------------------------------
    # GENERATOR CONTROL
    # -----------------------------------------------------------------------

    def _run_tier(self, tier: int):
        pending = [l for l in self._registry.get("libraries", [])
                   if l["tier"] == tier and l["status"] in ("pending", "error")]
        if not pending:
            messagebox.showinfo("Info", f"No pending libraries for Tier {tier}")
            return
        self._start_generator(pending)

    def _run_all(self):
        pending = [l for l in self._registry.get("libraries", [])
                   if l["status"] in ("pending", "error")]
        if not pending:
            messagebox.showinfo("Info", "No pending libraries to process")
            return
        self._start_generator(pending)

    def _run_selected(self):
        lib = getattr(self, "_selected_lib", None)
        if not lib:
            return
        self._start_generator([lib])

    def _start_generator(self, libraries: list):
        if self._generator_thread and self._generator_thread.is_alive():
            messagebox.showwarning("Warning", "Generator is already running")
            return

        api_key = os.environ.get("GROQ_API_KEY", "")
        if not api_key:
            messagebox.showerror("Error",
                "GROQ_API_KEY not set.\n\n"
                "Set it before launching:\n"
                "  Windows: set GROQ_API_KEY=your_key\n"
                "  Mac/Linux: export GROQ_API_KEY=your_key")
            return

        self._stop_flag.clear()
        self._set_buttons_running(True)
        self._log_append(
            f"Starting generator for {len(libraries)} libraries...", "info")

        self._generator_thread = threading.Thread(
            target=self._generator_worker,
            args=(libraries, api_key),
            daemon=True,
        )
        self._generator_thread.start()

    def _stop_generator(self):
        self._stop_flag.set()
        self._log_append("Stop requested — finishing current library...", "warn")

    def _set_buttons_running(self, running: bool):
        state_run  = "disabled" if running else "normal"
        state_stop = "normal"   if running else "disabled"
        for btn in (self._btn_run_tier1, self._btn_run_tier2,
                    self._btn_run_tier3, self._btn_run_all,
                    self._btn_run_one):
            btn.config(state=state_run)
        self._btn_stop.config(state=state_stop)

    # -----------------------------------------------------------------------
    # GENERATOR WORKER (runs in thread)
    # -----------------------------------------------------------------------

    def _generator_worker(self, libraries: list, api_key: str):
        try:
            from groq import Groq
        except ImportError:
            self._ui_log("groq package not installed. Run: pip install groq", "error")
            self._ui_done()
            return

        client = Groq(api_key=api_key)
        total  = len(libraries)

        for i, lib in enumerate(libraries, 1):
            if self._stop_flag.is_set():
                self._ui_log("Generator stopped by user.", "warn")
                break

            self._ui_log(f"[{i}/{total}] Processing: {lib['name']} ...", "info")
            self._ui_progress(f"Processing {lib['name']} ({i}/{total})")
            self._update_lib_status(lib["id"], "in_progress")

            try:
                doc = self._call_groq(client, lib)
                self._save_output(lib, doc)
                self._update_lib_status(lib["id"], "completed")
                self._ui_log(f"  OK  {lib['name']} saved", "success")

            except json.JSONDecodeError as e:
                msg = f"JSON parse error: {e}"
                self._ui_log(f"  !!  {lib['name']}: {msg}", "error")
                self._update_lib_status(lib["id"], "error", msg)

            except Exception as e:
                msg = str(e)
                self._ui_log(f"  !!  {lib['name']}: {msg}", "error")
                self._update_lib_status(lib["id"], "error", msg)

            if i < total and not self._stop_flag.is_set():
                delay = 32
                self._ui_log(f"  Waiting {delay}s (rate limit)...", "info")
                for _ in range(delay):
                    if self._stop_flag.is_set():
                        break
                    time.sleep(1)

        self._ui_log("Generator finished.", "success")
        self._ui_progress("")
        self._ui_done()

    def _call_groq(self, client, lib: dict) -> dict:
        from generator import SYSTEM_PROMPT, build_user_prompt, parse_json_response
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": build_user_prompt(lib)},
            ],
            temperature=0.2,
            max_tokens=8000,
        )
        return parse_json_response(response.choices[0].message.content)

    def _save_output(self, lib: dict, data: dict):
        output_path = OUTPUT_DIR / lib["output_file"].replace("output/", "")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def _update_lib_status(self, lib_id: str, status: str, error=None):
        for lib in self._registry.get("libraries", []):
            if lib["id"] == lib_id:
                lib["status"] = status
                lib["error"]  = error
                if status == "completed":
                    lib["last_generated"] = datetime.now(timezone.utc).isoformat()

        statuses = [l["status"] for l in self._registry.get("libraries", [])]
        meta = self._registry.setdefault("meta", {})
        meta["completed"]   = statuses.count("completed")
        meta["in_progress"] = statuses.count("in_progress")
        meta["pending"]     = statuses.count("pending")
        meta["last_run"]    = datetime.now(timezone.utc).isoformat()

        self._save_registry()
        self.after(0, self._refresh_table)

    # -----------------------------------------------------------------------
    # ACTIONS
    # -----------------------------------------------------------------------

    def _reset_selected(self):
        lib = getattr(self, "_selected_lib", None)
        if not lib:
            return
        if not messagebox.askyesno("Confirm",
                f"Reset '{lib['name']}' to pending?"):
            return
        self._update_lib_status(lib["id"], "pending")
        self._log_append(f"Reset {lib['name']} to pending", "warn")

    def _open_output_file(self):
        lib = getattr(self, "_selected_lib", None)
        if not lib:
            return
        output_path = OUTPUT_DIR / lib["output_file"].replace("output/", "")
        if output_path.exists():
            if sys.platform == "win32":
                os.startfile(output_path)
            elif sys.platform == "darwin":
                subprocess.run(["open", output_path])
            else:
                subprocess.run(["xdg-open", output_path])

    # -----------------------------------------------------------------------
    # LOG
    # -----------------------------------------------------------------------

    def _log_append(self, msg: str, level: str = "info"):
        ts  = datetime.now().strftime("%H:%M:%S")
        self._log_box.config(state="normal")
        self._log_box.insert("end", f"{ts}  {msg}\n", level)
        self._log_box.see("end")
        self._log_box.config(state="disabled")

    def _start_log_tail(self):
        self._log_pos = 0
        self._tail_log()

    def _tail_log(self):
        if LOG_FILE.exists():
            try:
                with open(LOG_FILE, "r", encoding="utf-8", errors="replace") as f:
                    f.seek(self._log_pos)
                    new = f.read()
                    if new:
                        self._log_pos = f.tell()
                        for line in new.splitlines():
                            lvl = ("error"   if "[ERROR]" in line else
                                   "success" if "Completed" in line or "OK" in line else
                                   "warn"    if "[WARNING]" in line or "Waiting" in line else
                                   "info")
                            self._log_box.config(state="normal")
                            self._log_box.insert("end", line + "\n", lvl)
                            self._log_box.see("end")
                            self._log_box.config(state="disabled")
            except Exception:
                pass
        self.after(1500, self._tail_log)

    # -----------------------------------------------------------------------
    # THREAD-SAFE UI HELPERS
    # -----------------------------------------------------------------------

    def _ui_log(self, msg: str, level: str = "info"):
        self.after(0, lambda: self._log_append(msg, level))

    def _ui_progress(self, msg: str):
        self.after(0, lambda: self._lbl_progress.config(text=msg))

    def _ui_done(self):
        self.after(0, lambda: self._set_buttons_running(False))
        self.after(0, self._refresh_table)


# ---------------------------------------------------------------------------
# ENTRY POINT
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app = LibraryApp()
    app.mainloop()
