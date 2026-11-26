"""Smart Offline Image Sorter V1.1 -- Tkinter desktop interface.

Run ``python app.py`` from your existing virtual environment. The model loads
only when scanning starts. All Tk calls stay on the main thread; workers pass
plain data through a queue. See README_V1_1.md for behavior and tested limitations.
"""

from __future__ import annotations

import logging
from pathlib import Path
import queue
import threading
import time
import traceback
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

IMPORT_ERROR = None
try:
    from PIL import Image, ImageOps, ImageTk
    from engine import ImageSorterEngine, ScanCancelled, VALID_EXTENSIONS
except Exception as exc:
    # Keep a usable startup dialog when a binary dependency cannot import.
    IMPORT_ERROR = exc

LOG = logging.getLogger("smart_sorter")
PAGE_SIZE = 60
DEVICE_CHOICES = {"Automatic": "auto", "CPU": "cpu", "NVIDIA CUDA": "cuda"}


def _duration(seconds):
    seconds = max(0, int(seconds))
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:d}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes:d}:{seconds:02d}"


class SmartImageSorterApp:
    def __init__(self, root: tk.Tk, engine=None):
        if IMPORT_ERROR is not None:
            raise RuntimeError(f"An application dependency could not load: {IMPORT_ERROR}") from IMPORT_ERROR
        self.root = root
        self.engine = engine if engine is not None else ImageSorterEngine()
        self.logger = getattr(self.engine, "logger", LOG)
        self.root.title("Smart Offline Image Sorter V1.1")
        self.root.geometry("1280x800")
        self.root.minsize(1080, 700)
        self.selected_files = []
        self.source_folder = None
        self.output_folder = str(Path(__file__).resolve().parent / "sorted_output")
        self.discovered_clusters = {}
        self.last_stats = None
        self._details = "No scan has run yet."
        self._events = queue.Queue()
        self._cancel_event = threading.Event()
        self._worker = None
        self._busy = False
        self._closing = False
        self._destroyed = False
        self._job_finished = False
        self._job_started = 0.0
        self._controls = []
        self._saved_states = []
        self._galleries = {}
        self._poll_id = None
        self._last_progress = (0, 0)
        self._rate_started = None
        self._build_ui()
        self._refresh_category_list()
        self._refresh_all_views()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.report_callback_exception = self._report_callback_exception
        self._poll_id = self.root.after(75, self._poll_queue)
        if self.engine.startup_warnings:
            self._details = "Startup notices:\n\n" + "\n".join(self.engine.startup_warnings)
            self.progress_text.set("Ready. See Details for startup notices.")

    @property
    def busy(self):
        return self._busy

    def _control(self, widget):
        self._controls.append(widget)
        return widget

    def _button(self, parent, text, command, **pack):
        button = self._control(ttk.Button(parent, text=text, command=command))
        button.pack(**pack)
        return button

    def _build_ui(self):
        pane = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        pane.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        left = ttk.LabelFrame(pane, text="1. Main Categories", padding=10)
        center = ttk.LabelFrame(pane, text="2. Select Images & Scan", padding=10)
        notebook = ttk.Notebook(pane)
        pane.add(left, weight=1)
        pane.add(center, weight=1)
        pane.add(notebook, weight=2)
        self._build_categories(left)
        self._build_scan_controls(center)
        others = ttk.Frame(notebook, padding=8)
        browse = ttk.Frame(notebook, padding=8)
        notebook.add(others, text="3. Others & Clusters")
        notebook.add(browse, text="4. Browse Sorted Categories")

        row = ttk.Frame(others)
        row.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(row, text="Group:").pack(side=tk.LEFT)
        self.cluster_combo = self._control(ttk.Combobox(row, state="readonly", width=24))
        self.cluster_combo.pack(side=tk.LEFT, padx=6)
        self.cluster_combo.bind("<<ComboboxSelected>>", self._on_cluster_selected)
        self.cluster_count_var = tk.StringVar(value="No items yet")
        ttk.Label(row, textvariable=self.cluster_count_var).pack(side=tk.LEFT)
        self._create_gallery(others, "others")
        move = ttk.LabelFrame(others, text="Move checked images to a category", padding=6)
        move.pack(fill=tk.X, pady=6)
        self.others_target_cat_combo = self._control(ttk.Combobox(move, state="readonly", width=22))
        self.others_target_cat_combo.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))
        self._button(move, "Move Checked", self._move_checked_others_to_category, side=tk.LEFT)

        self.promote_frame = ttk.LabelFrame(others, text="Promote entire cluster", padding=6)
        self.promote_frame.pack(fill=tk.X)
        ttk.Label(self.promote_frame, text="New category:").grid(row=0, column=0, sticky="w")
        self.promote_name_entry = self._control(ttk.Entry(self.promote_frame))
        self.promote_name_entry.grid(row=0, column=1, sticky="ew", padx=6, pady=2)
        ttk.Label(self.promote_frame, text="Visual hint:").grid(row=1, column=0, sticky="w")
        self.promote_desc_entry = self._control(ttk.Entry(self.promote_frame))
        self.promote_desc_entry.grid(row=1, column=1, sticky="ew", padx=6, pady=2)
        self.promote_frame.columnconfigure(1, weight=1)
        promote = self._control(ttk.Button(self.promote_frame, text="Rename Cluster & Add Category",
                                          command=self._promote_selected_cluster))
        promote.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(4, 0))

        row = ttk.Frame(browse)
        row.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(row, text="Folder:").pack(side=tk.LEFT)
        self.browse_cat_combo = self._control(ttk.Combobox(row, state="readonly", width=23))
        self.browse_cat_combo.pack(side=tk.LEFT, padx=6)
        self.browse_cat_combo.bind("<<ComboboxSelected>>", self._on_browse_category_selected)
        self._button(row, "Refresh", self._refresh_all_views, side=tk.LEFT)
        self.browse_count_var = tk.StringVar(value="0 images")
        ttk.Label(browse, textvariable=self.browse_count_var).pack(anchor="w", pady=(0, 4))
        self._create_gallery(browse, "browse")
        move = ttk.LabelFrame(browse, text="Reassign checked images", padding=6)
        move.pack(fill=tk.X, pady=(6, 0))
        self.browse_target_cat_combo = self._control(ttk.Combobox(move, state="readonly", width=22))
        self.browse_target_cat_combo.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))
        self._button(move, "Move Checked", self._move_checked_browse_to_category, side=tk.LEFT)

    def _build_categories(self, parent):
        ttk.Label(parent, text="Saved categories:").pack(anchor="w")
        frame = ttk.Frame(parent)
        frame.pack(fill=tk.BOTH, expand=True, pady=(4, 8))
        self.cat_listbox = self._control(tk.Listbox(frame, height=13, exportselection=False))
        self.cat_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        bar = ttk.Scrollbar(frame, orient=tk.VERTICAL, command=self.cat_listbox.yview)
        bar.pack(side=tk.RIGHT, fill=tk.Y)
        self.cat_listbox.configure(yscrollcommand=bar.set)
        self._button(parent, "Remove Selected Category", self._remove_category, fill=tk.X)
        ttk.Separator(parent).pack(fill=tk.X, pady=10)
        ttk.Label(parent, text="Add or update a category").pack(anchor="w")
        ttk.Label(parent, text="Folder name:").pack(anchor="w", pady=(6, 0))
        self.new_cat_name = self._control(ttk.Entry(parent))
        self.new_cat_name.pack(fill=tk.X, pady=(2, 6))
        ttk.Label(parent, text="Visual hint (optional):").pack(anchor="w")
        self.new_cat_desc = self._control(ttk.Entry(parent))
        self.new_cat_desc.pack(fill=tk.X, pady=(2, 6))
        self._button(parent, "Save Category", self._add_category, fill=tk.X)
        ttk.Label(parent, text="Removing a category preserves its existing images.\n"
                               "Manual moves affect output copies only.",
                  wraplength=210, foreground="#555555").pack(anchor="w", pady=12)

    def _build_scan_controls(self, parent):
        row = ttk.Frame(parent)
        row.pack(fill=tk.X, pady=(0, 6))
        self._button(row, "Select Folder", self._select_folder, side=tk.LEFT, fill=tk.X, expand=True)
        self._button(row, "Select Files", self._select_files, side=tk.LEFT, fill=tk.X, expand=True, padx=(4, 0))
        self.input_status_var = tk.StringVar(value="No images selected. Folders include subfolders.")
        ttk.Label(parent, textvariable=self.input_status_var, wraplength=285,
                  foreground="#1f4e78").pack(anchor="w", pady=(0, 10))
        ttk.Label(parent, text="Output folder (existing files are preserved):").pack(anchor="w")
        row = ttk.Frame(parent)
        row.pack(fill=tk.X, pady=(2, 8))
        self.output_var = tk.StringVar(value=self.output_folder)
        self._control(ttk.Entry(row, textvariable=self.output_var)).pack(side=tk.LEFT, fill=tk.X, expand=True)
        self._button(row, "Browse", self._select_output_folder, side=tk.LEFT, padx=(4, 0))
        ttk.Label(parent, text="Match strictness (higher sends more to Others):").pack(anchor="w")
        row = ttk.Frame(parent)
        row.pack(fill=tk.X, pady=(2, 8))
        self.threshold_var = tk.DoubleVar(value=0.25)
        self._control(ttk.Scale(row, from_=0.18, to=0.34, variable=self.threshold_var,
                                orient=tk.HORIZONTAL)).pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.thresh_label = ttk.Label(row, text="0.25", width=5)
        self.thresh_label.pack(side=tk.RIGHT)
        self.threshold_var.trace_add("write", self._threshold_changed)
        row = ttk.Frame(parent)
        row.pack(fill=tk.X, pady=(0, 8))
        ttk.Label(row, text="Device:").pack(side=tk.LEFT)
        self.device_choice = tk.StringVar(value="Automatic")
        self._control(ttk.Combobox(row, values=list(DEVICE_CHOICES), state="readonly", width=15,
                                   textvariable=self.device_choice)).pack(side=tk.LEFT, padx=4)
        ttk.Label(row, text="Batch:").pack(side=tk.LEFT)
        self.batch_var = tk.StringVar(value="16")
        self._control(ttk.Spinbox(row, from_=1, to=128, width=5,
                                  textvariable=self.batch_var)).pack(side=tk.LEFT, padx=4)
        self.skip_similar_var = tk.BooleanVar(value=False)
        self._control(ttk.Checkbutton(parent, text="Also skip very similar images (optional)",
                                      variable=self.skip_similar_var)).pack(anchor="w")
        ttk.Label(parent, text="Similarity can confuse different photos. Originals are kept.",
                  wraplength=285, foreground="#555555").pack(anchor="w", pady=(0, 7))
        self.scan_btn = self._button(parent, "START SCAN & SORT", self._start_scan_thread,
                                     fill=tk.X, pady=(2, 4))
        self.cancel_btn = ttk.Button(parent, text="Cancel", command=self._cancel_scan, state=tk.DISABLED)
        self.cancel_btn.pack(fill=tk.X, pady=(0, 8))
        self.progress = ttk.Progressbar(parent, mode="determinate")
        self.progress.pack(fill=tk.X)
        self.progress_text = tk.StringVar(value="Ready. AI model loads when a scan starts.")
        ttk.Label(parent, textvariable=self.progress_text, wraplength=285).pack(anchor="w", pady=4)
        self.timing_var = tk.StringVar(value="")
        ttk.Label(parent, textvariable=self.timing_var, wraplength=285).pack(anchor="w")
        self.hardware_var = tk.StringVar(value="Device: not initialized")
        ttk.Label(parent, textvariable=self.hardware_var, wraplength=285).pack(anchor="w", pady=4)
        report = ttk.LabelFrame(parent, text="Latest Scan", padding=7)
        report.pack(fill=tk.BOTH, expand=True, pady=(6, 0))
        self.report_var = tk.StringVar(value="Run a scan to see the results.")
        ttk.Label(report, textvariable=self.report_var, justify=tk.LEFT,
                  wraplength=285).pack(anchor="nw")
        ttk.Button(report, text="Details / Errors / Log", command=self._show_details).pack(
            side=tk.BOTTOM, fill=tk.X, pady=(6, 0))

    def _threshold_changed(self, *_):
        try:
            self.thresh_label.configure(text=f"{self.threshold_var.get():.2f}")
        except tk.TclError:
            pass  # A temporarily empty variable should not interrupt editing.

    def _create_gallery(self, parent, name):
        container = ttk.Frame(parent, relief=tk.SUNKEN, borderwidth=1)
        container.pack(fill=tk.BOTH, expand=True)
        canvas = tk.Canvas(container, background="#f4f4f4", highlightthickness=0)
        bar = ttk.Scrollbar(container, orient=tk.VERTICAL, command=canvas.yview)
        inner = ttk.Frame(canvas)
        canvas.create_window((0, 0), window=inner, anchor="nw")
        inner.bind("<Configure>", lambda _event: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.configure(yscrollcommand=bar.set)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        bar.pack(side=tk.RIGHT, fill=tk.Y)
        nav = ttk.Frame(parent)
        nav.pack(fill=tk.X, pady=(4, 0))
        self._button(nav, "Previous", lambda: self._change_page(name, -1), side=tk.LEFT)
        page_var = tk.StringVar(value="Page 1 / 1")
        ttk.Label(nav, textvariable=page_var).pack(side=tk.LEFT, padx=8)
        self._button(nav, "Next", lambda: self._change_page(name, 1), side=tk.LEFT)
        self._button(nav, "Select page", lambda: self._select_page(name, True), side=tk.RIGHT)
        self._button(nav, "Clear", lambda: self._select_page(name, False), side=tk.RIGHT)
        refs, selected = [], {}
        self._galleries[name] = dict(canvas=canvas, inner=inner, page=0, paths=[],
                                    refs=refs, selected=selected, page_var=page_var)
        setattr(self, f"{name}_canvas", canvas)
        setattr(self, f"{name}_inner", inner)
        setattr(self, f"{name}_thumb_refs", refs)
        setattr(self, f"{name}_selected_vars", selected)

    @staticmethod
    def _set_combo(combo, values):
        old = combo.get()
        combo["values"] = values
        combo.set(old if old in values else (values[0] if values else ""))

    def _refresh_category_list(self):
        names = list(self.engine.categories)
        previous = self.cat_listbox.cget("state")
        self.cat_listbox.configure(state=tk.NORMAL)
        self.cat_listbox.delete(0, tk.END)
        for name in names:
            self.cat_listbox.insert(tk.END, name)
        self.cat_listbox.configure(state=previous)
        self._set_combo(self.others_target_cat_combo, names)
        self._set_combo(self.browse_target_cat_combo, names)
        folders = self.engine.get_output_categories(self.output_folder)
        self._set_combo(self.browse_cat_combo, list(dict.fromkeys(names + folders + ["Others"])))

    def _add_category(self):
        if self._busy:
            return
        try:
            name = self.engine.add_category(self.new_cat_name.get(), self.new_cat_desc.get())
            self.new_cat_name.delete(0, tk.END)
            self.new_cat_desc.delete(0, tk.END)
            self._refresh_category_list()
            self.progress_text.set(f"Saved category: {name}")
        except Exception as exc:
            self._show_error("Could not save category", exc)

    def _remove_category(self):
        if self._busy or not self.cat_listbox.curselection():
            return
        name = self.cat_listbox.get(self.cat_listbox.curselection()[0])
        if not messagebox.askyesno("Remove Category", f"Remove '{name}' from future scans?\n"
                                  "Existing output images will remain.", parent=self.root):
            return
        try:
            self.engine.remove_category(name)
            self._refresh_category_list()
        except Exception as exc:
            self._show_error("Could not remove category", exc)

    def _select_folder(self):
        if self._busy:
            return
        folder = filedialog.askdirectory(title="Select folder (subfolders included)", parent=self.root)
        if folder:
            self._start_discovery(folder)

    def _start_discovery(self, folder):
        output = self._output_value()
        def discover():
            paths = self.engine.discover_images(folder, output_folder=output, recursive=True,
                                                cancel_event=self._cancel_event)
            return {"folder": folder, "paths": paths, "cancelled": self._cancel_event.is_set()}
        self._start_job("discover", discover)
        self.progress_text.set("Finding images in folder and subfolders...")

    def _select_files(self):
        if self._busy:
            return
        patterns = " ".join("*" + extension for extension in VALID_EXTENSIONS)
        files = filedialog.askopenfilenames(title="Select images", parent=self.root,
                                            filetypes=[("Image files", patterns), ("All files", "*.*")])
        if files:
            self.selected_files = list(files)
            self.source_folder = None
            self.input_status_var.set(f"Selected {len(files)} individual images.")

    def _select_output_folder(self):
        if self._busy:
            return
        folder = filedialog.askdirectory(title="Select output folder", parent=self.root)
        if folder:
            self.output_var.set(folder)
            self.output_folder = folder
            self._refresh_all_views()

    def _output_value(self):
        raw = self.output_var.get().strip()
        return str(Path(raw).expanduser().resolve()) if raw else str(Path(__file__).resolve().parent / "sorted_output")

    def _start_scan_thread(self):
        if self._busy:
            return
        if not self.selected_files and not self.source_folder:
            messagebox.showwarning("No Images", "Select a folder or image files first.", parent=self.root)
            return
        try:
            batch = int(self.batch_var.get())
            if not 1 <= batch <= 128:
                raise ValueError("Batch size must be a whole number between 1 and 128.")
            snapshot = dict(paths=tuple(self.selected_files), folder=self.source_folder,
                            output=self._output_value(), threshold=float(self.threshold_var.get()),
                            batch=batch, device=DEVICE_CHOICES[self.device_choice.get()],
                            skip_similar=bool(self.skip_similar_var.get()))
        except (ValueError, KeyError, tk.TclError) as exc:
            self._show_error("Invalid scan settings", exc)
            return
        self.output_folder = snapshot["output"]
        self.output_var.set(self.output_folder)
        self._start_job("scan", lambda: self._run_scan(snapshot))

    def _run_scan(self, snapshot):
        # Worker: do not read Tk variables or call root.after here.
        paths = list(snapshot["paths"])
        if snapshot["folder"]:
            self._events.put(("progress", 0, 0, "Refreshing the folder's image list...", ""))
            paths = self.engine.discover_images(snapshot["folder"], output_folder=snapshot["output"],
                                                recursive=True, cancel_event=self._cancel_event)
            self._events.put(("input", paths, snapshot["folder"]))
        last_post = [0.0]
        def on_progress(current, total, message):
            now = time.monotonic()
            if now - last_post[0] >= 0.10 or current == total:
                self._events.put(("progress", current, total, message, self.engine.device_label))
                last_post[0] = now
        return self.engine.process_images(
            paths, snapshot["output"], confidence_threshold=snapshot["threshold"],
            progress_callback=on_progress, cancel_event=self._cancel_event,
            batch_size=snapshot["batch"], source_roots=[snapshot["folder"]] if snapshot["folder"] else [],
            skip_similar=snapshot["skip_similar"], device=snapshot["device"])

    def _start_job(self, kind, work):
        if self._busy or self._closing:
            return
        self._cancel_event = threading.Event()
        self._job_finished = False
        self._job_started = time.monotonic()
        self._rate_started = None
        self._last_progress = (0, 0)
        self.progress["value"] = 0
        self.progress_text.set("Starting...")
        self.timing_var.set("Elapsed 0:00")
        if kind == "scan":
            self.last_stats = None
            self._details = "Scan in progress."
            self.report_var.set("Scan in progress...")
        self._set_busy(True)
        def worker():
            try:
                self._events.put(("done", kind, work()))
            except ScanCancelled:
                self._events.put(("cancelled", kind))
            except Exception as exc:
                self.logger.exception("%s failed", kind)
                self._events.put(("error", kind, str(exc), traceback.format_exc()))
            finally:
                self._events.put(("finished",))
        self._worker = threading.Thread(target=worker, name=f"sorter-{kind}", daemon=True)
        try:
            self._worker.start()
        except Exception as exc:
            self._worker = None
            self._set_busy(False)
            self._show_error("Could not start background work", exc)

    def _set_busy(self, busy):
        self._busy = busy
        if busy:
            self._saved_states = []
            for widget in self._controls:
                if widget.winfo_exists():
                    self._saved_states.append((widget, widget.cget("state")))
                    widget.configure(state=tk.DISABLED)
        else:
            for widget, state in self._saved_states:
                if widget.winfo_exists():
                    widget.configure(state=state)
            self._saved_states.clear()
        self.cancel_btn.configure(state=tk.NORMAL if busy else tk.DISABLED)
        for gallery in self._galleries.values():
            for cell in gallery["inner"].winfo_children():
                for widget in cell.winfo_children():
                    if isinstance(widget, ttk.Checkbutton):
                        widget.configure(state=tk.DISABLED if busy else tk.NORMAL)

    def _poll_queue(self):
        if self._destroyed:
            return
        try:
            for _ in range(200):
                try:
                    event = self._events.get_nowait()
                except queue.Empty:
                    break
                kind = event[0]
                if kind == "progress":
                    self._update_progress(*event[1:])
                elif kind == "input":
                    self.selected_files = event[1]
                    self.input_status_var.set(f"{Path(event[2]).name}: {len(event[1])} images (including subfolders).")
                elif kind == "done":
                    self._on_job_done(event[1], event[2])
                elif kind == "cancelled":
                    self.progress_text.set("Operation cancelled. Previous selection and completed files preserved.")
                    if event[1] == "scan":
                        self.report_var.set("Scan cancelled before image processing began.")
                    if event[1] in ("move", "promote"):
                        self._refresh_all_views()
                elif kind == "error":
                    self._details = event[3]
                    self.progress_text.set(f"{event[1].capitalize()} stopped: {event[2]}")
                    if event[1] == "scan":
                        self.report_var.set("Scan stopped before completion.\nCompleted copies are retained.\nSee Details for diagnostics.")
                    self._refresh_all_views()
                    if not self._closing:
                        self._show_error("Operation stopped", event[2])
                elif kind == "finished":
                    self._job_finished = True
            if self._busy:
                elapsed = time.monotonic() - self._job_started
                current, total = self._last_progress
                timing = f"Elapsed {_duration(elapsed)}"
                if self._rate_started and current > self._rate_started[1] and current < total:
                    rate = (current - self._rate_started[1]) / max(time.monotonic() - self._rate_started[0], .001)
                    timing += f" | Scan ETA ~{_duration((total - current) / rate)}"
                self.timing_var.set(timing)
            if self._job_finished and self._worker and not self._worker.is_alive():
                self._worker = None
                self._job_finished = False
                self._set_busy(False)
                if self._closing:
                    self._destroy()
                    return
        except Exception as exc:
            # A display failure must not stop queue polling or strand the Cancel button.
            self.logger.exception("UI event handling failed")
            self._details += "\n\nUI error:\n" + traceback.format_exc()
            self.progress_text.set(f"Display error: {exc}. See Details.")
        finally:
            if not self._destroyed:
                self._poll_id = self.root.after(75, self._poll_queue)

    def _update_progress(self, current, total, message, device=""):
        self.progress["maximum"] = max(1, total)
        self.progress["value"] = max(0, min(current, total))
        self.progress_text.set(message)
        self._last_progress = (current, total)
        if current > 0 and self._rate_started is None:
            self._rate_started = (time.monotonic(), current)
        if device:
            self.hardware_var.set("Device: " + device)

    def _on_job_done(self, kind, result):
        if kind == "discover":
            if result["cancelled"]:
                self.progress_text.set("Folder discovery cancelled. Previous selection preserved.")
            else:
                self.source_folder = result["folder"]
                self.selected_files = result["paths"]
                self.input_status_var.set(f"{Path(self.source_folder).name}: {len(self.selected_files)} images "
                                          "(including subfolders).")
                self.progress_text.set("Folder selected. Ready to scan.")
        elif kind == "scan":
            self._on_scan_complete(result)
        elif kind == "move":
            self._details = self._format_errors(result["errors"])
            self._refresh_all_views()
            self.progress_text.set(f"Moved {len(result['paths'])} image(s). {len(result['errors'])} error(s).")
            if result["errors"] and not self._closing:
                messagebox.showwarning("Some images were not moved", "See Details for the affected files.",
                                       parent=self.root)
        elif kind == "promote":
            for entry in (self.promote_name_entry, self.promote_desc_entry):
                previous = entry.cget("state")
                entry.configure(state=tk.NORMAL)
                entry.delete(0, tk.END)
                entry.configure(state=previous)
            self._refresh_all_views()
            self.progress_text.set(f"Cluster promoted to '{result}'. Category saved.")

    def _on_scan_complete(self, stats):
        self.last_stats = stats
        title = "Scan cancelled; completed work preserved." if stats["cancelled"] else "Scan complete."
        self.progress_text.set(title)
        self.report_var.set(
            f"Processed: {stats['processed']} / {stats['total_scanned']}\n"
            f"New category copies: {stats['main_sorted']}\n"
            f"New Others copies: {stats['others_count']}\n"
            f"Already in output: {stats['already_sorted']}\n"
            f"Exact duplicates skipped: {stats['duplicates_skipped']}\n"
            f"Similar images skipped: {stats['similar_skipped']}\n"
            f"Cached embeddings: {stats['cache_hits']}\n"
            f"New embeddings: {stats['embeddings_computed']}\n"
            f"Failed files: {stats['failed']}\n"
            f"Duration: {_duration(stats['elapsed_seconds'])}"
            + (f"\nNotices: {len(stats['warnings'])} (see Details)" if stats["warnings"] else ""))
        self._details = title + "\n\n" + self._format_errors(stats["errors"])
        if stats["warnings"]:
            self._details += "\n\nWarnings:\n" + "\n".join(stats["warnings"])
        self.hardware_var.set("Device: " + self.engine.device_label)
        self._refresh_all_views()

    def _cancel_scan(self):
        if self._busy:
            self._cancel_event.set()
            self.cancel_btn.configure(state=tk.DISABLED)
            self.progress_text.set("Cancelling safely after the current operation...")

    def _refresh_all_views(self):
        try:
            self.output_folder = self._output_value()
            self._refresh_category_list()
            self.discovered_clusters = self.engine.get_discovered_clusters(self.output_folder)
            self._set_combo(self.cluster_combo, list(self.discovered_clusters))
            self._on_cluster_selected()
            self._refresh_browse_view()
        except Exception as exc:
            self.logger.exception("Could not refresh output folders")
            self.progress_text.set(f"Could not browse output: {exc}")

    def _on_cluster_selected(self, _event=None):
        paths = self.discovered_clusters.get(self.cluster_combo.get(), [])
        self.cluster_count_var.set(f"{len(paths)} image(s)")
        self._show_gallery("others", paths)

    def _on_browse_category_selected(self, _event=None):
        self._refresh_browse_view()

    def _refresh_browse_view(self):
        name = self.browse_cat_combo.get()
        paths = self.engine.get_category_images(self.output_folder, name) if name else []
        self.browse_count_var.set(f"{len(paths)} images in '{name}' (direct children)")
        self._show_gallery("browse", paths)

    def _show_gallery(self, name, paths):
        gallery = self._galleries[name]
        if gallery["paths"] != paths:
            gallery["page"] = 0
        gallery["paths"] = list(paths)
        self._render_gallery(name)

    def _render_gallery(self, name):
        gallery = self._galleries[name]
        for widget in gallery["inner"].winfo_children():
            widget.destroy()
        gallery["refs"].clear()
        gallery["selected"].clear()
        pages = max(1, (len(gallery["paths"]) + PAGE_SIZE - 1) // PAGE_SIZE)
        gallery["page"] = min(max(0, gallery["page"]), pages - 1)
        first = gallery["page"] * PAGE_SIZE
        gallery["page_var"].set(f"Page {gallery['page'] + 1} / {pages}")
        for index, path in enumerate(gallery["paths"][first:first + PAGE_SIZE]):
            cell = ttk.Frame(gallery["inner"], padding=4, relief=tk.RIDGE, borderwidth=1)
            cell.grid(row=index // 3, column=index % 3, padx=3, pady=3, sticky="n")
            var = tk.BooleanVar(value=False)
            gallery["selected"][path] = var
            try:
                with Image.open(path) as source:
                    picture = ImageOps.exif_transpose(source)
                    try:
                        picture.thumbnail((125, 115), getattr(Image, "Resampling", Image).LANCZOS)
                        thumbnail = ImageTk.PhotoImage(picture, master=self.root)
                    finally:
                        picture.close()
                gallery["refs"].append(thumbnail)
                label = ttk.Label(cell, image=thumbnail, cursor="hand2")
            except Exception:
                label = ttk.Label(cell, text="Preview unavailable", width=18, anchor=tk.CENTER)
            label.pack()
            label.bind("<Button-1>", lambda _event, value=var: self._toggle_selection(value))
            label.bind("<Double-Button-1>", lambda _event, filename=path: self._preview_image(filename))
            ttk.Checkbutton(cell, text=Path(path).name[:19], variable=var,
                            state=tk.DISABLED if self._busy else tk.NORMAL).pack(pady=(2, 0))
        gallery["canvas"].yview_moveto(0)

    def _toggle_selection(self, value):
        if not self._busy:
            value.set(not value.get())

    def _change_page(self, name, step):
        if not self._busy:
            self._galleries[name]["page"] += step
            self._render_gallery(name)

    def _select_page(self, name, value):
        if not self._busy:
            for variable in self._galleries[name]["selected"].values():
                variable.set(value)

    def _preview_image(self, path):
        if self._busy:
            return
        try:
            with Image.open(path) as source:
                picture = ImageOps.exif_transpose(source)
                try:
                    picture.thumbnail((max(300, self.root.winfo_screenwidth() - 140),
                                       max(250, self.root.winfo_screenheight() - 180)))
                    thumbnail = ImageTk.PhotoImage(picture, master=self.root)
                finally:
                    picture.close()
            window = tk.Toplevel(self.root)
            window.title(Path(path).name)
            label = ttk.Label(window, image=thumbnail)
            label.image = thumbnail
            label.pack(padx=8, pady=8)
            ttk.Label(window, text=str(path), wraplength=800).pack(padx=8, pady=(0, 8))
        except Exception as exc:
            self._show_error("Cannot preview this image", exc)

    def _move_checked_others_to_category(self):
        self._move_checked("others", self.others_target_cat_combo.get())

    def _move_checked_browse_to_category(self):
        self._move_checked("browse", self.browse_target_cat_combo.get())

    def _move_checked(self, name, target):
        if self._busy:
            return
        paths = [path for path, value in self._galleries[name]["selected"].items() if value.get()]
        if not target or not paths:
            messagebox.showwarning("Select images and a category", "Check images on this page and choose a target category.",
                                   parent=self.root)
            return
        output = self.output_folder
        def move():
            moved = self.engine.move_images_to_category(paths, output, target, cancel_event=self._cancel_event)
            return {"paths": moved, "errors": list(self.engine.last_move_errors)}
        self._start_job("move", move)

    def _promote_selected_cluster(self):
        if self._busy:
            return
        cluster = self.cluster_combo.get()
        name, description = self.promote_name_entry.get().strip(), self.promote_desc_entry.get().strip()
        if not cluster or cluster == "Uncategorized (Others)" or not name:
            messagebox.showwarning("Select a cluster and name", "Choose a numbered cluster and enter a new category name.",
                                   parent=self.root)
            return
        output = self.output_folder
        self._start_job("promote", lambda: self.engine.promote_cluster(
            output, cluster, name, description, cancel_event=self._cancel_event))

    @staticmethod
    def _format_errors(errors):
        if not errors:
            return "No file errors reported."
        return "File errors:\n" + "\n\n".join(
            f"{item.get('path', '(unknown file)')}\n[{item.get('stage', 'operation')}] {item.get('error', '')}"
            for item in errors)

    def _show_details(self):
        window = tk.Toplevel(self.root)
        window.title("Scan details and application log")
        window.geometry("850x550")
        text = tk.Text(window, wrap=tk.WORD)
        bar = ttk.Scrollbar(window, command=text.yview)
        text.configure(yscrollcommand=bar.set)
        bar.pack(side=tk.RIGHT, fill=tk.Y)
        text.pack(fill=tk.BOTH, expand=True)
        content = self._details + f"\n\nLog: {self.engine.log_path}\nCache: {self.engine.cache_path}\n"
        try:
            log = Path(self.engine.log_path)
            if log.is_file():
                # Bound log reads so a long session cannot freeze the details window.
                with log.open("rb") as handle:
                    handle.seek(max(0, log.stat().st_size - 128_000))
                    content += "\nRecent log:\n" + handle.read().decode("utf-8", errors="replace")
        except OSError as exc:
            content += f"\nCould not read log: {exc}"
        text.insert("1.0", content)
        text.configure(state=tk.DISABLED)

    def _show_error(self, title, error):
        self._details += f"\n\n{title}: {error}"
        self.logger.error("%s: %s", title, error)
        messagebox.showerror(title, f"{error}\n\nSee Details for diagnostics.\nLog: {self.engine.log_path}",
                             parent=self.root)

    def _report_callback_exception(self, kind, value, tb):
        self.logger.error("UI callback failed", exc_info=(kind, value, tb))
        self._details = "".join(traceback.format_exception(kind, value, tb))
        if not self._closing:
            self._show_error("Interface operation failed", value)

    def _on_close(self):
        if self._closing:
            return
        if self._busy:
            if not messagebox.askyesno("Close after stopping?", "Cancel the current operation and close when it stops?\n"
                                      "An active model download or clustering call may take time to finish.",
                                      parent=self.root):
                return
            self._closing = True
            self._cancel_scan()
        else:
            self._destroy()

    def _destroy(self):
        if self._destroyed:
            return
        self._destroyed = True
        if self._poll_id:
            self.root.after_cancel(self._poll_id)
        try:
            self.engine.close()
        except Exception:
            self.logger.exception("Could not close engine resources")
        self.root.destroy()


def main():
    root = None
    try:
        root = tk.Tk()
        SmartImageSorterApp(root)
        root.mainloop()
        return 0
    except Exception as exc:
        message = (f"Smart Image Sorter could not start:\n{exc}\n\n"
                   "Run app.py from your existing virtual environment, with engine.py beside it. "
                   "The project folder must be writable. The original requirements are still needed.")
        print(message)
        traceback.print_exc()
        if root is not None:
            try:
                root.withdraw()
                messagebox.showerror("Startup error", message, parent=root)
                root.destroy()
            except tk.TclError:
                pass
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
