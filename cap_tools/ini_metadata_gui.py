"""Shared modal metadata panel. Apply returns values; Cancel changes nothing."""

import tkinter as tk
from tkinter import ttk, messagebox

from cap_tools.ini_metadata import EDITABLE, read_metadata, update_metadata

LABELS = {"instrument_id": "Instrument ID", "instrument_name": "Instrument name",
          "profile_name": "Configuration name", "voltage_kv": "Acceleration voltage (kV)",
          "instrument_notes": "Instrument notes", "profile_notes": "Configuration notes"}


class MetadataDialog:
    def __init__(self, parent, document, fields=EDITABLE, *, title="INI metadata", show_identity=True):
        self.document = document
        self.result = None
        self.root = tk.Toplevel(parent)
        self.root.title(title)
        self.root.geometry("660x650")
        self.root.minsize(500, 480)
        self.root.transient(parent)
        self.root.columnconfigure(1, weight=1)
        metadata = read_metadata(document)
        self.widgets = {}
        for row, field in enumerate(fields):
            ttk.Label(self.root, text=LABELS[field]).grid(row=row, column=0, sticky="nw", padx=10, pady=6)
            if field.endswith("notes"):
                widget = tk.Text(self.root, height=5, wrap="word", undo=True)
                widget.insert("1.0", metadata.get(field, ""))
                self.root.rowconfigure(row, weight=1)
            else:
                widget = ttk.Entry(self.root)
                widget.insert(0, str(metadata.get(field, "")))
            widget.grid(row=row, column=1, sticky="nsew", padx=10, pady=6)
            self.widgets[field] = widget
        row = len(fields)
        info_fields = ("profile_id", "captured_at", "applied_at", "saved_at") if show_identity else ("captured_at", "applied_at", "saved_at")
        info = "\n".join(f"{key.replace('_', ' ').capitalize()}: {metadata.get(key, '')}" for key in info_fields)
        self.info_label = ttk.Label(self.root, text=info, wraplength=600)
        self.info_label.grid(row=row, column=0, columnspan=2, sticky="w", padx=10, pady=8)
        buttons = ttk.Frame(self.root)
        buttons.grid(row=row + 1, column=0, columnspan=2, sticky="e", padx=10, pady=10)
        ttk.Button(buttons, text="Apply", command=self.accept).pack(side="left", padx=6)
        ttk.Button(buttons, text="Cancel", command=self.root.destroy).pack(side="left")
        self.root.bind("<Escape>", lambda event: self.root.destroy())

    def accept(self):
        try:
            values = {key: widget.get("1.0", "end-1c") if isinstance(widget, tk.Text) else widget.get().strip()
                      for key, widget in self.widgets.items()}
            if values.get("voltage_kv", "") != "":
                values["voltage_kv"] = float(values["voltage_kv"])
            update_metadata(self.document, **values)
        except (ValueError, OSError) as exc:
            messagebox.showerror("Metadata", str(exc), parent=self.root)
            return
        self.result = values
        self.root.destroy()

    def show(self):
        previous = self.root.grab_current()
        self.root.wait_visibility()
        self.root.grab_set()
        self.root.wait_window()
        if previous is not None and previous.winfo_exists():
            previous.grab_set()
        return self.result
