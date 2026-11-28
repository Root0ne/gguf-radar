import io
import json
import os
import queue
import re
import subprocess
import sys
import threading
import tkinter as tk
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from tkinter import filedialog, messagebox, ttk

try:
    import winreg
except ImportError:
    winreg = None


APP_TITLE = "GGUF Radar UI"
UI_DIRECTORY = os.path.dirname(os.path.abspath(__file__))
DEV_RADAR_EXE = os.path.join(
    UI_DIRECTORY, "..", "venv", "Scripts", "gguf-radar.exe"
)
APP_DIRECTORY = (
    os.path.dirname(os.path.abspath(sys.executable))
    if hasattr(sys, "_MEIPASS")
    else UI_DIRECTORY
)
HISTORY_FILE = os.path.join(APP_DIRECTORY, "history.json")
SETTINGS_FILE = os.path.join(APP_DIRECTORY, "settings.json")
HISTORY_LIMIT = 100
PREVIEW_LIMIT = 500


def get_radar_exe() -> str | None:
    if hasattr(sys, "_MEIPASS"):
        return None
    return os.path.abspath(DEV_RADAR_EXE)


def get_asset_path(filename: str = "logo.png") -> str:
    base_directory = getattr(sys, "_MEIPASS", UI_DIRECTORY)
    return os.path.join(base_directory, "assets", filename)


THEMES = {
    "Dark": {
        "background": "#1e1e1e",
        "panel": "#252526",
        "text": "#eeeeee",
        "muted": "#b9b9b9",
        "input": "#151515",
        "accent": "#3a78c2",
        "scan": "#15803d",
        "secondary": "#3a3a3a",
        "secondary_text": "#eeeeee",
        "selection": "#365d93",
        "verdict": {
            "CLEAN": "#2e9d62",
            "SUSPICIOUS": "#c28b22",
            "MALICIOUS": "#c74646",
            "ERROR": "#626b78",
        },
        "verdict_text": {
            "CLEAN": "#ffffff",
            "SUSPICIOUS": "#171717",
            "MALICIOUS": "#ffffff",
            "ERROR": "#ffffff",
        },
    },
    "Light": {
        "background": "#ffffff",
        "panel": "#f3f4f6",
        "text": "#202124",
        "muted": "#5f6368",
        "input": "#ffffff",
        "accent": "#2767ad",
        "scan": "#15803d",
        "secondary": "#e2e5e9",
        "secondary_text": "#202124",
        "selection": "#c5dcf5",
        "verdict": {
            "CLEAN": "#21834f",
            "SUSPICIOUS": "#f0c64b",
            "MALICIOUS": "#c83d42",
            "ERROR": "#737d89",
        },
        "verdict_text": {
            "CLEAN": "#ffffff",
            "SUSPICIOUS": "#202124",
            "MALICIOUS": "#ffffff",
            "ERROR": "#ffffff",
        },
    },
}


class RadarApp:
    def __init__(self, root):
        self.root = root
        self.root.title(APP_TITLE)
        self.root.geometry("900x600")
        self.root.minsize(760, 500)
        self.window_icon = None
        self.logo_image = self._load_logo()
        self.settings = self._load_settings()
        self.palette = THEMES["Dark"]

        self.selected_file = None
        self.current_history_entry = None
        self.busy = False
        self.result_queue = queue.Queue()
        self.history = self._load_history()

        self.theme_widgets = {}
        self.theme_button_choices = {}
        self._build_ui()
        self.apply_theme()
        self._refresh_history()

    def _load_logo(self):
        try:
            image = tk.PhotoImage(file=get_asset_path())
        except (OSError, tk.TclError):
            return None
        self.window_icon = image
        self.root.iconphoto(True, image)
        scale = max(1, (max(image.width(), image.height()) + 63) // 64)
        return image.subsample(scale, scale)

    def _track_theme(self, widget, role):
        self.theme_widgets[widget] = role
        return widget

    def _configure_styles(self):
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(
            "Radar.Horizontal.TProgressbar",
            troughcolor=self.palette["input"],
            background=self.palette["accent"],
            bordercolor=self.palette["panel"],
            lightcolor=self.palette["accent"],
            darkcolor=self.palette["accent"],
        )
        style.configure(
            "Radar.Treeview",
            background=self.palette["input"],
            fieldbackground=self.palette["input"],
            foreground=self.palette["text"],
            borderwidth=0,
            rowheight=25,
        )
        style.configure(
            "Radar.Treeview.Heading",
            background=self.palette["panel"],
            foreground=self.palette["text"],
            relief="flat",
        )
        style.map(
            "Radar.Treeview",
            background=[("selected", self.palette["selection"])],
            foreground=[("selected", self.palette["text"])],
        )
        style.configure(
            "Vertical.TScrollbar",
            background=self.palette["secondary"],
            troughcolor=self.palette["panel"],
            bordercolor=self.palette["panel"],
            arrowcolor=self.palette["text"],
        )

    def apply_theme(self):
        effective_theme = self.settings["theme"]
        if effective_theme == "System":
            effective_theme = self._detect_system_theme()
        self.palette = THEMES[effective_theme]
        self.root.configure(bg=self.palette["background"])
        self._configure_styles()

        for widget, role in self.theme_widgets.items():
            if role == "background":
                widget.configure(bg=self.palette["background"])
            elif role == "panel":
                widget.configure(bg=self.palette["panel"])
            elif role == "label":
                widget.configure(bg=self.palette["panel"], fg=self.palette["text"])
            elif role == "muted_label":
                widget.configure(bg=self.palette["panel"], fg=self.palette["muted"])
            elif role == "background_label":
                widget.configure(
                    bg=self.palette["background"], fg=self.palette["muted"]
                )
            elif role == "primary_button":
                widget.configure(
                    bg=self.palette["accent"],
                    fg="#ffffff",
                    activebackground=self.palette["accent"],
                    activeforeground="#ffffff",
                    disabledforeground="#ffffff",
                )
            elif role == "scan_button":
                widget.configure(
                    bg=self.palette["scan"],
                    fg="#ffffff",
                    activebackground=self.palette["scan"],
                    activeforeground="#ffffff",
                    disabledforeground="#ffffff",
                )
            elif role == "secondary_button":
                widget.configure(
                    bg=self.palette["secondary"],
                    fg=self.palette["secondary_text"],
                    activebackground=self.palette["selection"],
                    activeforeground=self.palette["text"],
                    disabledforeground=self.palette["secondary_text"],
                )
            elif role == "text":
                widget.configure(
                    bg=self.palette["input"],
                    fg=self.palette["text"],
                    insertbackground=self.palette["text"],
                    selectbackground=self.palette["selection"],
                )
            elif role == "theme_button":
                chosen = (
                    self.theme_button_choices.get(widget) == self.settings["theme"]
                )
                bg = self.palette["accent"] if chosen else self.palette["secondary"]
                fg = "#ffffff" if chosen else self.palette["secondary_text"]
                widget.configure(
                    bg=bg,
                    fg=fg,
                    activebackground=bg,
                    activeforeground=fg,
                    disabledforeground=fg,
                )

        self._set_result(self.result_card.cget("text"))
        self._refresh_history()

    def _detect_system_theme(self):
        if winreg is None:
            return "Dark"
        try:
            key = winreg.OpenKey(
                winreg.HKEY_CURRENT_USER,
                r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize",
            )
            try:
                use_light, _ = winreg.QueryValueEx(key, "AppsUseLightTheme")
            finally:
                winreg.CloseKey(key)
        except OSError:
            return "Dark"
        return "Light" if use_light == 1 else "Dark"

    def _load_settings(self):
        settings = {"theme": "Dark", "last_used_folder": ""}
        try:
            with open(SETTINGS_FILE, "r", encoding="utf-8") as settings_file:
                saved = json.load(settings_file)
        except FileNotFoundError:
            return settings
        except (OSError, json.JSONDecodeError) as exc:
            messagebox.showerror(
                "Settings could not be loaded",
                "Unable to read {}:\n{}".format(SETTINGS_FILE, exc),
            )
            return settings

        if not isinstance(saved, dict):
            messagebox.showerror(
                "Settings could not be loaded",
                "The settings file does not contain a valid object.",
            )
            return settings
        if "theme" in saved:
            if saved["theme"] in ("Dark", "Light", "System"):
                settings["theme"] = saved["theme"]
            else:
                messagebox.showerror(
                    "Settings could not be loaded",
                    "Unknown theme in {}. Using Dark.".format(SETTINGS_FILE),
                )
        folder = saved.get("last_used_folder")
        if isinstance(folder, str):
            settings["last_used_folder"] = folder
        elif "last_used_folder" in saved:
            messagebox.showerror(
                "Settings could not be loaded",
                "Invalid last_used_folder in {}.".format(SETTINGS_FILE),
            )
        return settings

    def _save_settings(self):
        try:
            with open(SETTINGS_FILE, "w", encoding="utf-8") as settings_file:
                json.dump(self.settings, settings_file, indent=2, ensure_ascii=False)
                settings_file.write("\n")
        except OSError as exc:
            messagebox.showerror(
                "Settings could not be saved",
                "Unable to write {}:\n{}".format(SETTINGS_FILE, exc),
            )

    def _set_theme(self, choice):
        if choice not in ("Dark", "Light", "System"):
            return
        self.settings["theme"] = choice
        self._save_settings()
        self.apply_theme()

    def _initial_directory(self):
        last_folder = self.settings.get("last_used_folder", "")
        if last_folder and os.path.isdir(last_folder):
            return last_folder
        documents = os.path.join(os.path.expanduser("~"), "Documents")
        if os.path.isdir(documents):
            return documents
        return ""

    def _build_ui(self):
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(5, weight=1)

        header = self._track_theme(tk.Frame(self.root, padx=14), "background")
        header.grid(row=0, column=0, sticky="ew", padx=14, pady=(10, 4))
        if self.logo_image is not None:
            self._track_theme(
                tk.Label(header, image=self.logo_image), "background_label"
            ).pack(side="left", padx=(0, 10))
        self._track_theme(
            tk.Label(header, text=APP_TITLE, font=("Segoe UI", 17, "bold")),
            "background_label",
        ).pack(side="left")

        file_panel = self._track_theme(
            tk.Frame(self.root, padx=14, pady=12), "panel"
        )
        file_panel.grid(row=1, column=0, sticky="ew", padx=14, pady=(4, 8))
        file_panel.columnconfigure(1, weight=1)

        self.select_button = self._track_theme(
            tk.Button(
                file_panel,
                text="Select GGUF file...",
                command=self._select_file,
                font=("Segoe UI", 11, "bold"),
                relief="flat",
                padx=14,
                pady=8,
            ),
            "primary_button",
        )
        self.select_button.grid(row=0, column=0, rowspan=2, sticky="ns", padx=(0, 14))

        self.file_name_label = self._track_theme(
            tk.Label(
                file_panel,
                text="No file selected",
                font=("Segoe UI", 12, "bold"),
                anchor="w",
            ),
            "label",
        )
        self.file_name_label.grid(row=0, column=1, sticky="ew", padx=(0, 8))

        theme_controls = self._track_theme(tk.Frame(file_panel), "panel")
        theme_controls.grid(row=0, column=2, sticky="e")
        for choice in ("Dark", "Light", "System"):
            button = self._track_theme(
                tk.Button(
                    theme_controls,
                    text=choice,
                    command=lambda value=choice: self._set_theme(value),
                    font=("Segoe UI", 9, "bold"),
                    relief="flat",
                    padx=8,
                    pady=5,
                ),
                "theme_button",
            )
            button.pack(side="left", padx=(3, 0))
            self.theme_button_choices[button] = choice

        self.file_details_label = self._track_theme(
            tk.Label(
                file_panel,
                text="Choose a GGUF file to scan.",
                font=("Segoe UI", 10),
                anchor="w",
                justify="left",
                wraplength=680,
            ),
            "muted_label",
        )
        self.file_details_label.grid(
            row=1, column=1, columnspan=2, sticky="ew", pady=(3, 0)
        )
        self.last_folder_label = self._track_theme(
            tk.Label(
                file_panel,
                text="Last folder: {}".format(
                    self.settings.get("last_used_folder") or "(not set)"
                ),
                font=("Segoe UI", 9),
                anchor="w",
                justify="left",
                wraplength=780,
            ),
            "muted_label",
        )
        self.last_folder_label.grid(
            row=2, column=1, columnspan=2, sticky="ew", pady=(5, 0)
        )

        actions = self._track_theme(tk.Frame(self.root), "background")
        actions.grid(row=2, column=0, sticky="ew", padx=14, pady=(0, 8))
        self.scan_button = self._track_theme(
            tk.Button(
                actions,
                text="Scan file",
                command=self._scan_file,
                font=("Segoe UI", 12, "bold"),
                relief="flat",
                padx=22,
                pady=9,
                state="disabled",
            ),
            "scan_button",
        )
        self.scan_button.pack(side="left")
        self.sanitize_button = self._track_theme(
            tk.Button(
                actions,
                text="Make clean copy (Sanitize)",
                command=self._sanitize_file,
                font=("Segoe UI", 11, "bold"),
                relief="flat",
                padx=16,
                pady=9,
                state="disabled",
            ),
            "secondary_button",
        )
        self.sanitize_button.pack(side="left", padx=(8, 0))
        self.clear_button = self._track_theme(
            tk.Button(
                actions,
                text="Clear",
                command=self._clear,
                font=("Segoe UI", 11),
                relief="flat",
                padx=16,
                pady=9,
            ),
            "secondary_button",
        )
        self.clear_button.pack(side="right")

        status_row = self._track_theme(tk.Frame(self.root), "background")
        status_row.grid(row=3, column=0, sticky="ew", padx=16, pady=(0, 7))
        status_row.columnconfigure(1, weight=1)
        self.status_label = self._track_theme(
            tk.Label(status_row, text="Ready", font=("Segoe UI", 10)),
            "background_label",
        )
        self.status_label.grid(row=0, column=0, sticky="w")
        self.progress = ttk.Progressbar(
            status_row,
            mode="indeterminate",
            style="Radar.Horizontal.TProgressbar",
            length=220,
        )
        self.progress.grid(row=0, column=2, sticky="e")

        self.result_card = self._track_theme(
            tk.Label(
                self.root,
                text="READY",
                font=("Segoe UI", 17, "bold"),
                padx=14,
                pady=8,
                anchor="w",
            ),
            "result",
        )
        self.result_card.grid(row=4, column=0, sticky="ew", padx=14, pady=(0, 8))

        content = self._track_theme(
            tk.PanedWindow(
                self.root,
                orient=tk.HORIZONTAL,
                sashwidth=5,
                bd=0,
                relief="flat",
            ),
            "background",
        )
        content.grid(row=5, column=0, sticky="nsew", padx=14, pady=(0, 14))

        output_panel = self._track_theme(tk.Frame(content), "panel")
        output_panel.rowconfigure(1, weight=1)
        output_panel.columnconfigure(0, weight=1)
        self._track_theme(
            tk.Label(
                output_panel,
                text="Raw output",
                font=("Segoe UI", 10, "bold"),
                anchor="w",
                padx=10,
                pady=7,
            ),
            "label",
        ).grid(row=0, column=0, sticky="ew")
        output_body = self._track_theme(tk.Frame(output_panel), "panel")
        output_body.grid(row=1, column=0, sticky="nsew", padx=8, pady=(0, 8))
        output_body.rowconfigure(0, weight=1)
        output_body.columnconfigure(0, weight=1)
        self.output_text = self._track_theme(
            tk.Text(
                output_body,
                wrap="word",
                state="disabled",
                relief="flat",
                font=("Consolas", 10),
                padx=8,
                pady=8,
            ),
            "text",
        )
        self.output_text.grid(row=0, column=0, sticky="nsew")
        output_scrollbar = ttk.Scrollbar(
            output_body, orient="vertical", command=self.output_text.yview
        )
        output_scrollbar.grid(row=0, column=1, sticky="ns")
        self.output_text.configure(yscrollcommand=output_scrollbar.set)
        content.add(output_panel, minsize=400, stretch="always")

        history_panel = self._track_theme(tk.Frame(content, width=320), "panel")
        history_panel.rowconfigure(1, weight=1)
        history_panel.columnconfigure(0, weight=1)
        self._track_theme(
            tk.Label(
                history_panel,
                text="Scan history",
                font=("Segoe UI", 10, "bold"),
                anchor="w",
                padx=10,
                pady=7,
            ),
            "label",
        ).grid(row=0, column=0, sticky="ew")
        history_body = self._track_theme(tk.Frame(history_panel), "panel")
        history_body.grid(row=1, column=0, sticky="nsew", padx=8, pady=(0, 8))
        history_body.rowconfigure(0, weight=1)
        history_body.columnconfigure(0, weight=1)
        self.history_tree = ttk.Treeview(
            history_body,
            columns=("date", "file_name", "verdict", "size"),
            show="headings",
            selectmode="browse",
            style="Radar.Treeview",
        )
        self.history_tree.heading("date", text="Date")
        self.history_tree.heading("file_name", text="File Name")
        self.history_tree.heading("verdict", text="Verdict")
        self.history_tree.heading("size", text="Size")
        self.history_tree.column("date", width=90, minwidth=80, stretch=False)
        self.history_tree.column("file_name", width=110, minwidth=65, stretch=True)
        self.history_tree.column("verdict", width=74, minwidth=65, stretch=False)
        self.history_tree.column("size", width=66, minwidth=55, stretch=False)
        self.history_tree.grid(row=0, column=0, sticky="nsew")
        self.history_tree.bind("<<TreeviewSelect>>", self._show_selected_history)
        history_scrollbar = ttk.Scrollbar(
            history_body, orient="vertical", command=self.history_tree.yview
        )
        history_scrollbar.grid(row=0, column=1, sticky="ns")
        self.history_tree.configure(yscrollcommand=history_scrollbar.set)

        history_actions = self._track_theme(tk.Frame(history_panel), "panel")
        history_actions.grid(row=2, column=0, sticky="ew", padx=8, pady=(0, 8))
        self.remove_history_button = self._track_theme(
            tk.Button(
                history_actions,
                text="Remove selected",
                command=self._remove_selected_history,
                font=("Segoe UI", 9),
                relief="flat",
                padx=8,
                pady=6,
                state="disabled",
            ),
            "secondary_button",
        )
        self.remove_history_button.pack(side="left")
        self.clear_history_button = self._track_theme(
            tk.Button(
                history_actions,
                text="Clear History",
                command=self._clear_history,
                font=("Segoe UI", 9),
                relief="flat",
                padx=8,
                pady=6,
            ),
            "secondary_button",
        )
        self.clear_history_button.pack(side="right")
        content.add(history_panel, minsize=280, width=330)

    def _select_file(self):
        selected = filedialog.askopenfilename(
            parent=self.root,
            title="Select GGUF file",
            initialdir=self._initial_directory(),
            filetypes=[("GGUF files", "*.gguf"), ("All files", "*.*")],
        )
        if not selected:
            return

        self.selected_file = os.path.abspath(selected)
        folder = os.path.dirname(self.selected_file)
        self.settings["last_used_folder"] = folder
        self._save_settings()
        self.last_folder_label.configure(text="Last folder: {}".format(folder))
        size_gb = self._file_size_gb(self.selected_file)
        self.file_name_label.configure(text=os.path.basename(self.selected_file))
        self.file_details_label.configure(
            text="{}\n{}".format(
                self.selected_file, self._format_size(size_gb)
            )
        )
        self.scan_button.configure(state="normal")
        self.sanitize_button.configure(state="normal")
        self.current_history_entry = None
        self._set_output("")
        self._set_result("READY")
        self.status_label.configure(text="Ready")

    def _scan_file(self):
        if not self.selected_file:
            return
        self._start_command("scan", ["scan", "--no-color", self.selected_file])

    def _sanitize_file(self):
        if not self.selected_file:
            return
        original_name = os.path.basename(self.selected_file)
        stem, extension = os.path.splitext(original_name)
        default_name = stem + "-clean" + (extension or ".gguf")
        output_file = filedialog.asksaveasfilename(
            parent=self.root,
            title="Save sanitized GGUF file",
            initialfile=default_name,
            defaultextension=".gguf",
            filetypes=[("GGUF files", "*.gguf"), ("All files", "*.*")],
        )
        if not output_file:
            return
        self._start_command(
            "sanitize",
            ["sanitize", self.selected_file, "-o", output_file],
        )

    def _start_command(self, operation, command):
        if self.busy:
            return
        self.busy = True
        self._set_controls_enabled(False)
        self.status_label.configure(text="Scanning... please wait")
        self._set_result("READY")
        self.progress.start(12)

        worker = threading.Thread(
            target=self._run_command, args=(operation, command), daemon=True
        )
        worker.start()
        self.root.after(100, self._check_command_result)

    def _run_command(self, operation, command):
        if hasattr(sys, "_MEIPASS"):
            self._run_bundled_command(operation, command)
            return

        radar_exe = get_radar_exe()
        if radar_exe is None:
            error = "The bundled scanner is not available in this execution mode."
            self.result_queue.put((operation, None, error, error))
            return
        try:
            completed = subprocess.run(
                [radar_exe] + command,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                shell=False,
                check=False,
            )
            output = completed.stdout
            if completed.stderr:
                if output and not output.endswith("\n"):
                    output += "\n"
                output += completed.stderr
            self.result_queue.put((operation, completed.returncode, output, None))
        except FileNotFoundError:
            error = "gguf-radar not found at {}".format(radar_exe)
            self.result_queue.put((operation, None, error, error))
        except OSError as exc:
            error = "Unable to run gguf-radar: {}".format(exc)
            self.result_queue.put((operation, None, error, error))

    def _run_bundled_command(self, operation, command):
        stdout = io.StringIO()
        stderr = io.StringIO()
        try:
            from gguf_radar.cli import main as radar_main

            with redirect_stdout(stdout), redirect_stderr(stderr):
                returncode = radar_main(command)
        except Exception as exc:
            error = "Unable to run bundled gguf-radar: {}".format(exc)
            details = stderr.getvalue()
            if details:
                error = "{}\n{}".format(error, details)
            self.result_queue.put((operation, None, error, error))
            return

        output = stdout.getvalue()
        error_output = stderr.getvalue()
        if error_output:
            if output and not output.endswith("\n"):
                output += "\n"
            output += error_output
        self.result_queue.put((operation, returncode, output, None))

    def _check_command_result(self):
        try:
            operation, returncode, output, error = self.result_queue.get_nowait()
        except queue.Empty:
            self.root.after(100, self._check_command_result)
            return

        self.progress.stop()
        self.busy = False
        self._set_controls_enabled(True)
        self._set_output(output)
        valid_return_codes = (0, 2) if operation == "scan" else (0,)
        if error or returncode not in valid_return_codes:
            verdict = "ERROR"
        elif operation == "sanitize":
            verdict = self._parse_verdict(output) or "SANITIZE COMPLETE"
        else:
            verdict = self._parse_verdict(output) or "ERROR"
        self._set_result(verdict)
        self.status_label.configure(text="Done")

        if operation == "scan":
            self._add_history(verdict, output)

    @staticmethod
    def _parse_verdict(output):
        match = re.search(r"\[(CLEAN|SUSPICIOUS|MALICIOUS|ERROR)\]", output, re.IGNORECASE)
        return match.group(1).upper() if match else None

    def _set_controls_enabled(self, enabled):
        if enabled:
            self.select_button.configure(state="normal")
            self.clear_button.configure(state="normal")
            file_state = "normal" if self.selected_file else "disabled"
            self.scan_button.configure(state=file_state)
            self.sanitize_button.configure(state=file_state)
            self.history_tree.state(["!disabled"])
        else:
            self.select_button.configure(state="disabled")
            self.scan_button.configure(state="disabled")
            self.sanitize_button.configure(state="disabled")
            self.clear_button.configure(state="disabled")
            self.history_tree.state(["disabled"])
        self._update_history_actions()

    def _set_result(self, verdict):
        palette_verdict = verdict
        if verdict == "SANITIZE COMPLETE":
            palette_verdict = "CLEAN"
        elif verdict == "READY":
            self.result_card.configure(
                text=verdict,
                bg=self.palette["secondary"],
                fg=self.palette["secondary_text"],
            )
            return
        if palette_verdict not in self.palette["verdict"]:
            palette_verdict = "ERROR"
        self.result_card.configure(
            text=verdict,
            bg=self.palette["verdict"][palette_verdict],
            fg=self.palette["verdict_text"][palette_verdict],
        )

    def _set_output(self, output):
        self.output_text.configure(state="normal")
        self.output_text.delete("1.0", "end")
        if output:
            self.output_text.insert("1.0", output)
        self.output_text.configure(state="disabled")

    def _clear(self):
        if self.busy:
            return
        self.selected_file = None
        self.current_history_entry = None
        self.file_name_label.configure(text="No file selected")
        self.file_details_label.configure(text="Choose a GGUF file to scan.")
        self.scan_button.configure(state="disabled")
        self.sanitize_button.configure(state="disabled")
        self._set_result("READY")
        self._set_output("")
        self.status_label.configure(text="Ready")

    @staticmethod
    def _file_size_gb(file_path):
        try:
            return os.path.getsize(file_path) / (1024 ** 3)
        except OSError:
            return None

    @staticmethod
    def _format_size(size_gb):
        if size_gb is None:
            return "Size unavailable"
        return "{:.2f} GB".format(size_gb)

    def _load_history(self):
        if not os.path.exists(HISTORY_FILE):
            return []
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as history_file:
                data = json.load(history_file)
        except (OSError, json.JSONDecodeError) as exc:
            messagebox.showerror(
                "History could not be loaded",
                "Unable to read {}:\n{}".format(HISTORY_FILE, exc),
            )
            return []
        if not isinstance(data, list):
            messagebox.showerror(
                "History could not be loaded",
                "The history file does not contain a valid list.",
            )
            return []
        history = []
        needs_migration = False
        invalid_entries = 0
        for item in data:
            if not isinstance(item, dict):
                needs_migration = True
                invalid_entries += 1
                continue
            file_path = item.get("file_path", "")
            file_name = item.get("file_name") or item.get("file") or ""
            verdict = item.get("verdict", "ERROR")
            timestamp = item.get("timestamp") or item.get("time") or ""
            size_gb = item.get("file_size_gb")
            if not isinstance(file_path, str) or not isinstance(file_name, str):
                needs_migration = True
                invalid_entries += 1
                continue
            if not isinstance(verdict, str) or not isinstance(timestamp, str):
                needs_migration = True
                invalid_entries += 1
                continue
            if not isinstance(size_gb, (int, float)) or isinstance(size_gb, bool):
                size_gb = None
            raw_output = item.get("raw_output", "")
            if not isinstance(raw_output, str):
                raw_output = ""
                needs_migration = True
            preview = item.get("raw_output_preview")
            if not isinstance(preview, str):
                preview = raw_output[:PREVIEW_LIMIT]
                needs_migration = True
            record = {
                "file_path": file_path,
                "file_name": file_name,
                "file_size_gb": size_gb,
                "verdict": verdict.upper(),
                "timestamp": timestamp,
                "raw_output_preview": preview,
                "raw_output": raw_output,
            }
            if any(
                key not in item
                for key in (
                    "file_path",
                    "file_name",
                    "file_size_gb",
                    "timestamp",
                    "raw_output_preview",
                    "raw_output",
                )
            ):
                needs_migration = True
            history.append(record)

        if invalid_entries:
            messagebox.showerror(
                "Invalid history entries",
                "{} invalid entr{} in {} {} skipped.".format(
                    invalid_entries,
                    "y was" if invalid_entries == 1 else "ies were",
                    HISTORY_FILE,
                    "was" if invalid_entries == 1 else "were",
                ),
            )
        if len(history) > HISTORY_LIMIT:
            history = history[:HISTORY_LIMIT]
            needs_migration = True
        if needs_migration:
            self.history = history
            self._save_history()
        return history

    def _save_history(self):
        try:
            with open(HISTORY_FILE, "w", encoding="utf-8") as history_file:
                json.dump(self.history, history_file, indent=2, ensure_ascii=False)
                history_file.write("\n")
        except OSError as exc:
            messagebox.showerror(
                "History could not be saved",
                "Unable to write {}:\n{}".format(HISTORY_FILE, exc),
            )

    def _add_history(self, verdict, raw_output):
        size_gb = self._file_size_gb(self.selected_file)
        self.history.insert(
            0,
            {
                "file_path": os.path.abspath(self.selected_file),
                "file_name": os.path.basename(self.selected_file),
                "file_size_gb": size_gb,
                "verdict": verdict,
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "raw_output_preview": raw_output[:PREVIEW_LIMIT],
                "raw_output": raw_output,
            },
        )
        self.history = self.history[:HISTORY_LIMIT]
        self.current_history_entry = None
        self._save_history()
        self._refresh_history()

    def _refresh_history(self):
        if not hasattr(self, "history_tree"):
            return
        for item_id in self.history_tree.get_children():
            self.history_tree.delete(item_id)
        for index, item in enumerate(self.history):
            verdict = item["verdict"]
            color = self.palette["verdict"].get(verdict, self.palette["verdict"]["ERROR"])
            foreground = self.palette["verdict_text"].get(
                verdict, self.palette["verdict_text"]["ERROR"]
            )
            tag = "verdict_{}".format(verdict)
            self.history_tree.tag_configure(tag, background=color, foreground=foreground)
            self.history_tree.insert(
                "",
                "end",
                iid=str(index),
                values=(
                    item["timestamp"][:10],
                    item["file_name"],
                    verdict,
                    self._format_size(item["file_size_gb"]),
                ),
                tags=(tag,),
            )
        self._update_history_actions()

    def _update_history_actions(self):
        if not hasattr(self, "remove_history_button"):
            return
        selected = bool(self.history_tree.selection())
        state = "normal" if selected and not self.busy else "disabled"
        self.remove_history_button.configure(state=state)
        self.clear_history_button.configure(
            state="disabled" if self.busy else "normal"
        )

    def _show_selected_history(self, _event=None):
        selection = self.history_tree.selection()
        if not selection:
            self._update_history_actions()
            return
        try:
            record = self.history[int(selection[0])]
        except (ValueError, IndexError):
            return

        self.current_history_entry = record
        path = record["file_path"]
        self.selected_file = path if path and os.path.isfile(path) else None
        self.file_name_label.configure(text=record["file_name"])
        if path:
            details = "{}\n{}".format(
                path, self._format_size(record["file_size_gb"])
            )
        else:
            details = "Original file path was not saved in this older history entry."
        self.file_details_label.configure(text=details)
        self.scan_button.configure(
            state="normal" if self.selected_file and not self.busy else "disabled"
        )
        self.sanitize_button.configure(
            state="normal" if self.selected_file and not self.busy else "disabled"
        )
        self._set_result(record["verdict"])
        self._set_output(
            record["raw_output"]
            or record["raw_output_preview"]
            or "No raw output was saved for this history entry."
        )
        self.status_label.configure(text="History entry - {}".format(record["timestamp"]))
        self._update_history_actions()

    def _remove_selected_history(self):
        selection = self.history_tree.selection()
        if not selection:
            return
        try:
            index = int(selection[0])
            removed = self.history.pop(index)
        except (ValueError, IndexError):
            return
        if removed is self.current_history_entry:
            self._clear()
        self._save_history()
        self._refresh_history()

    def _clear_history(self):
        if not self.history:
            return
        if not messagebox.askyesno(
            "Clear History",
            "Remove all saved scan history?",
            parent=self.root,
        ):
            return
        self.history = []
        self._save_history()
        self._refresh_history()
        if self.current_history_entry is not None:
            self._clear()


def main():
    root = tk.Tk()
    RadarApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
