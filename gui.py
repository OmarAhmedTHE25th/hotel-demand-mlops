"""Simple Tkinter GUI wrapper around the main.py CLI commands."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, scrolledtext, ttk
from typing import List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent
MAIN_SCRIPT = PROJECT_ROOT / "main.py"


class HotelDemandGUI:
    """Basic button-driven GUI that executes main.py CLI commands."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("CSE382 — City Hotel ML Runner")
        self.root.geometry("920x600")
        self.root.minsize(780, 500)

        self.process: Optional[subprocess.Popen[str]] = None
        self.action_buttons: List[ttk.Button] = []

        self._build_ui()

    def _build_ui(self) -> None:
        """Initializes UI layout, control panels, and command output stream"""
        container = ttk.Frame(self.root, padding=10)
        container.pack(fill=tk.BOTH, expand=True)

        # Left column: scrollable controls
        left = ttk.Frame(container, width=310)
        left.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        left.pack_propagate(False)

        controls_canvas = tk.Canvas(left, highlightthickness=0, width=290)
        controls_scrollbar = ttk.Scrollbar(
            left, orient=tk.VERTICAL, command=controls_canvas.yview
        )
        controls_canvas.configure(yscrollcommand=controls_scrollbar.set)
        controls_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        controls_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        controls = ttk.Frame(controls_canvas)
        controls_window = controls_canvas.create_window(
            (0, 0), window=controls, anchor=tk.NW
        )
        controls.bind(
            "<Configure>",
            lambda _event: controls_canvas.configure(
                scrollregion=controls_canvas.bbox("all")
            ),
        )
        controls_canvas.bind(
            "<Configure>",
            lambda event: controls_canvas.itemconfigure(
                controls_window, width=event.width
            ),
        )

        # 1. Data & EDA
        data_frame = ttk.LabelFrame(controls, text="1. Data & EDA", padding=8)
        data_frame.pack(fill=tk.X, pady=(0, 8))
        self._add_cmd_button(data_frame, "Analyze Dataset", ["analyze"])
        self._add_cmd_button(data_frame, "Run EDA", ["eda"])
        self._add_cmd_button(data_frame, "Clean Dataset", ["clean"])
        self._add_cmd_button(data_frame, "Show Feature Report", ["features"])

        # 2. Supervised Tasks (Classification / Regression)
        sup_frame = ttk.LabelFrame(controls, text="2. Supervised Tasks", padding=8)
        sup_frame.pack(fill=tk.X, pady=(0, 8))

        task_row = ttk.Frame(sup_frame)
        task_row.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(task_row, text="Task:").pack(side=tk.LEFT)
        self.task_var = tk.StringVar(value="classification")
        task_combo = ttk.Combobox(
            task_row,
            textvariable=self.task_var,
            values=("classification", "regression"),
            state="readonly",
            width=18,
        )
        task_combo.pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(8, 0))

        self._add_cmd_button(
            sup_frame, "Create Splits", lambda: ["split", "--task", self.task_var.get()]
        )
        self._add_cmd_button(
            sup_frame, "Preprocess", lambda: ["preprocess", "--task", self.task_var.get()]
        )
        self._add_cmd_button(
            sup_frame, "Train Baselines", lambda: ["train", "--task", self.task_var.get()]
        )
        self._add_cmd_button(
            sup_frame, "Tune Models", lambda: ["tune", "--task", self.task_var.get()]
        )
        self._add_cmd_button(
            sup_frame, "Evaluate & Test", lambda: ["evaluate", "--task", self.task_var.get()]
        )

        # 3. Clustering
        cluster_frame = ttk.LabelFrame(controls, text="3. Clustering", padding=8)
        cluster_frame.pack(fill=tk.X, pady=(0, 8))

        algorithm_row = ttk.Frame(cluster_frame)
        algorithm_row.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(algorithm_row, text="Algorithm:").pack(side=tk.LEFT)
        self.cluster_algorithm_var = tk.StringVar(value="kmeans")
        ttk.Combobox(
            algorithm_row,
            textvariable=self.cluster_algorithm_var,
            values=("kmeans", "agglomerative", "gmm"),
            state="readonly",
            width=16,
        ).pack(side=tk.RIGHT)

        k_row = ttk.Frame(cluster_frame)
        k_row.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(k_row, text="Clusters (k):").pack(side=tk.LEFT)
        self.clusters_var = tk.IntVar(value=5)
        ttk.Spinbox(
            k_row, from_=2, to=15, textvariable=self.clusters_var, width=8
        ).pack(side=tk.RIGHT)

        self._add_cmd_button(
            cluster_frame, "Preprocess Clustering", ["preprocess", "--task", "clustering"]
        )
        self.optimize_clustering_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            cluster_frame,
            text="Optimize configuration",
            variable=self.optimize_clustering_var,
        ).pack(anchor=tk.W, pady=(0, 4))

        self._add_cmd_button(
            cluster_frame,
            "Run Clustering",
            lambda: [
                "cluster",
                "--algorithm",
                self.cluster_algorithm_var.get(),
                "--clusters",
                str(self.clusters_var.get()),
            ]
            + (["--optimize"] if self.optimize_clustering_var.get() else []),
        )

        # 4. Live inference
        inference_frame = ttk.LabelFrame(controls, text="4. Live Inference", padding=8)
        inference_frame.pack(fill=tk.X, pady=(0, 8))

        inference_task_row = ttk.Frame(inference_frame)
        inference_task_row.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(inference_task_row, text="Task:").pack(side=tk.LEFT)
        self.inference_task_var = tk.StringVar(value="regression")
        ttk.Combobox(
            inference_task_row,
            textvariable=self.inference_task_var,
            values=("regression", "classification", "clustering"),
            state="readonly",
            width=16,
        ).pack(side=tk.RIGHT)

        booking_row = ttk.Frame(inference_frame)
        booking_row.pack(fill=tk.X, pady=(0, 6))
        self.booking_path_var = tk.StringVar(
            value=str(PROJECT_ROOT / "sample_booking.json")
        )
        ttk.Entry(booking_row, textvariable=self.booking_path_var).pack(
            side=tk.LEFT, fill=tk.X, expand=True
        )
        ttk.Button(
            booking_row, text="Browse", command=self._browse_booking
        ).pack(side=tk.RIGHT, padx=(4, 0))
        self._add_cmd_button(
            inference_frame,
            "Predict Booking",
            lambda: [
                "predict",
                "--task",
                self.inference_task_var.get(),
                "--json",
                self.booking_path_var.get(),
            ],
        )

        # Right column: live CLI output
        right = ttk.Frame(container)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        header = ttk.Frame(right)
        header.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(header, text="Command Output", font=("TkDefaultFont", 10, "bold")).pack(
            side=tk.LEFT
        )
        ttk.Button(header, text="Clear Log", command=self._clear_log).pack(side=tk.RIGHT)
        self.stop_btn = ttk.Button(
            header, text="Stop", command=self._stop_command, state=tk.DISABLED
        )
        self.stop_btn.pack(side=tk.RIGHT, padx=(0, 6))

        self.output_box = scrolledtext.ScrolledText(
            right,
            wrap=tk.WORD,
            font=("Consolas", 9),
            state=tk.DISABLED,
        )
        self.output_box.pack(fill=tk.BOTH, expand=True)

        # Status bar
        self.status_var = tk.StringVar(value="Ready")
        status_bar = ttk.Label(
            self.root, textvariable=self.status_var, relief=tk.SUNKEN, anchor=tk.W, padding=(8, 3)
        )
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)

    def _add_cmd_button(self, parent: ttk.Widget, label: str, args_or_fn) -> ttk.Button:
        """Creates command button; registers click handler for execution"""
        def on_click() -> None:
            cli_args = args_or_fn() if callable(args_or_fn) else list(args_or_fn)
            self.run_cli_command(cli_args)

        btn = ttk.Button(parent, text=label, command=on_click)
        btn.pack(fill=tk.X, pady=2)
        self.action_buttons.append(btn)
        return btn

    def _append_log(self, text: str) -> None:
        self.output_box.configure(state=tk.NORMAL)
        self.output_box.insert(tk.END, text)
        self.output_box.see(tk.END)
        self.output_box.configure(state=tk.DISABLED)

    def _clear_log(self) -> None:
        self.output_box.configure(state=tk.NORMAL)
        self.output_box.delete("1.0", tk.END)
        self.output_box.configure(state=tk.DISABLED)

    def _browse_booking(self) -> None:
        selected_path = filedialog.askopenfilename(
            title="Select booking JSON",
            initialdir=str(PROJECT_ROOT),
            filetypes=(("JSON files", "*.json"), ("All files", "*.*")),
        )
        if selected_path:
            self.booking_path_var.set(selected_path)

    def _set_running(self, running: bool, status_text: str) -> None:
        btn_state = tk.DISABLED if running else tk.NORMAL
        for btn in self.action_buttons:
            btn.configure(state=btn_state)
        self.stop_btn.configure(state=tk.NORMAL if running else tk.DISABLED)
        self.status_var.set(status_text)

    def _stop_command(self) -> None:
        if self.process and self.process.poll() is None:
            self.process.terminate()
            self._append_log("\n[Stopped by user]\n")

    def run_cli_command(self, cli_args: List[str]) -> None:
        """Run `python main.py <cli_args>` in a background thread and stream output."""
        if self.process and self.process.poll() is None:
            return

        cmd = [sys.executable, str(MAIN_SCRIPT), *cli_args]
        display_cmd = "python main.py " + " ".join(cli_args)
        self._append_log(f"\n$ {display_cmd}\n" + "-" * 60 + "\n")
        self._set_running(True, f"Running: {display_cmd}")

        def worker() -> None:
            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            try:
                self.process = subprocess.Popen(
                    cmd,
                    cwd=str(PROJECT_ROOT),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    env=env,
                )
                assert self.process.stdout is not None
                for line in self.process.stdout:
                    self.root.after(0, self._append_log, line)
                code = self.process.wait()
                status = "Ready (last command succeeded)" if code == 0 else f"Failed (exit code {code})"
                self.root.after(0, self._append_log, f"\n[Exited with code {code}]\n")
                self.root.after(0, self._set_running, False, status)
            except Exception as exc:
                self.root.after(0, self._append_log, f"\n[Error: {exc}]\n")
                self.root.after(0, self._set_running, False, "Error")
            finally:
                self.process = None

        threading.Thread(target=worker, daemon=True).start()


def launch_gui() -> None:
    """Start the Tkinter GUI application."""
    root = tk.Tk()
    HotelDemandGUI(root)
    root.mainloop()


if __name__ == "__main__":
    launch_gui()
