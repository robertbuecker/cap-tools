"""Single-instrument Configuration Switcher and protected service setup."""

import argparse
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

from cap_tools.configuration_switcher import DEFAULT_DIRECTORY, Workspace, normalize_selection
from cap_tools.ini_metadata import SECTION, read_metadata
from cap_tools.ini_metadata_gui import LABELS, MetadataDialog
from cap_tools.ini_wrangler import DocumentDiff, _tokens, WranglerError, loads_ini
from cap_tools.ini_wrangler_gui import ActiveIniSaveDialog
from cap_tools import ini_wrangler_view_model as vm
from cap_tools.window_icons import set_application_icon

SERVICE_WARNING = ("Instrument setup should be performed by qualified service personnel only.\n\n"
                   "It controls which settings are replaced or removed and allows saved configurations "
                   "and current INI metadata to be changed. Continue?")
CONFIG_FIELDS = ("profile_name", "voltage_kv", "profile_notes")


def guarded_ui(function):
    def call(self, *args, **kwargs):
        try:
            return function(self, *args, **kwargs)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            messagebox.showerror("Configuration Switcher", str(exc), parent=self.root)
    return call


def configuration_names(workspace):
    ids = list(workspace.manifest["profiles"])
    return ids, [read_metadata(workspace.read_profile(p)).get("profile_name", "Unnamed configuration") for p in ids]


class ApplyConfigurationDialog(ActiveIniSaveDialog):
    def __init__(self, parent, preview, name):
        settings = DocumentDiff([s for s in preview.diff.added_sections if s != SECTION],
                                [s for s in preview.diff.removed_sections if s != SECTION],
                                [c for c in preview.diff.changes if c.section != SECTION])
        super().__init__(parent, vm.ACTIVE_INI_PATH, settings)
        before = read_metadata(loads_ini(preview.expected[vm.ACTIVE_INI_PATH].decode("utf-8-sig")))
        after = read_metadata(loads_ini(preview.result_text))
        for field in CONFIG_FIELDS:
            if before.get(field, "") != after.get(field, ""):
                self.changes_tree.insert("", "end", values=("Details", LABELS[field],
                    str(before.get(field, "")).replace("\n", "\\n"), str(after.get(field, "")).replace("\n", "\\n")))
        self.change_summary.configure(text=f"{len(settings.changes)} setting changes. Configuration details are shown alongside settings; "
            "instrument labels, internal IDs, and timestamps are updated automatically.")
        self.root.title(f"Apply {name}?")
        self.save_button.configure(text="Apply")
        self.changes_tree.heading("old", text="Current INI")
        self.changes_tree.heading("new", text="After applying")
        self.info_label.configure(text=f"Apply saved configuration: {name}\n\n"
            "The current configuration's latest selected settings will be saved before applying. "
            "A full INI backup will also be created. Selected entries missing from the saved configuration "
            "will be removed; other settings are preserved.\n\n"
            "Hardware voltage must be changed separately according to the instrument procedure.")


class ConfigurationSwitcherApp:
    def __init__(self, root=None, workspace=None, directory=None):
        self.root = root if root is not None else tk.Tk()
        self.root.title("Configuration Switcher")
        set_application_icon(self.root, "configuration_switcher")
        self.root.geometry("580x210")
        self.root.minsize(480, 190)
        self.workspace = workspace
        self.directory = workspace.directory if workspace else Path(directory or DEFAULT_DIRECTORY)
        self.ids = []
        self.current_id = None
        self._closed = False
        self._setup_dialog = None
        self._opening_setup = False
        self._startup_after = None
        self._poll_after = None
        self._report_exception = self.root._root().report_callback_exception
        if isinstance(self.root, tk.Tk):
            self.root.report_callback_exception = self.report_callback_exception
        self.root.columnconfigure(1, weight=1)
        self.identity = ttk.Label(self.root, text="Current configuration: loading…", wraplength=540, padding=12)
        self.identity.grid(row=0, column=0, columnspan=3, sticky="ew")
        ttk.Label(self.root, text="Configuration to apply").grid(row=1, column=0, padx=12, pady=8)
        self.incoming = ttk.Combobox(self.root, state="readonly")
        self.incoming.grid(row=1, column=1, sticky="ew", pady=8)
        self.incoming.bind("<<ComboboxSelected>>", lambda event: self.sync_apply())
        self.apply_button = ttk.Button(self.root, text="Apply", command=self.apply_configuration, state="disabled")
        self.apply_button.grid(row=1, column=2, padx=12, pady=8)
        self.setup_button = ttk.Button(self.root, text="Instrument setup", command=self.setup)
        self.setup_button.grid(row=2, column=0, columnspan=3, sticky="e", padx=12, pady=15)
        self.root.bind("<Configure>", self.resize)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        if workspace:
            self.reload()
        else:
            self._startup_after = self.root.after(25, self.start_when_visible)
        self.schedule_poll()

    def start_when_visible(self):
        self._startup_after = None
        if self._closed:
            return
        # A transient setup window cannot map until its main window has mapped.
        # Do not enter a modal wait from the main window's initial idle handler.
        if not self.root.winfo_viewable():
            self._startup_after = self.root.after(25, self.start_when_visible)
            return
        self.startup()

    def report_callback_exception(self, exception_type, exception, traceback):
        if issubclass(exception_type, KeyboardInterrupt):
            self.close()
        else:
            self._report_exception(exception_type, exception, traceback)

    def resize(self, event):
        if event.widget is self.root:
            self.identity.configure(wraplength=max(250, event.width - 30))

    @guarded_ui
    def startup(self):
        try:
            self.directory.stat()
        except FileNotFoundError:
            if not messagebox.askyesno("Create configuration folder?", f"Create the configuration folder?\n{self.directory}", parent=self.root):
                self.close()
                return
            self.directory.mkdir(parents=True, exist_ok=True)
        if not self.directory.is_dir():
            raise NotADirectoryError(f"The configuration path is not a folder: {self.directory}")
        if (self.directory / "switcher.json").exists():
            self.workspace = Workspace(self.directory)
        if self.workspace is None or not self.workspace.manifest["profiles"]:
            self.setup()
        self.reload()

    def schedule_poll(self):
        if not self._closed and self._poll_after is None:
            self._poll_after = self.root.after(1500, self.poll)

    def poll(self):
        self._poll_after = None
        if self.root.grab_current() is None:
            try:
                self.reload()
            except (OSError, ValueError, KeyError, TypeError) as exc:
                self.identity.configure(text=f"Current configuration unavailable: {exc}")
                self.current_id = None
                self.sync_apply()
        self.schedule_poll()

    def reload(self):
        previous = self.ids[self.incoming.current()] if self.incoming.current() >= 0 else None
        self.ids, labels, self.current_id = [], [], None
        if self.workspace:
            self.workspace = Workspace(self.directory)
            self.ids, labels = configuration_names(self.workspace)
        self.incoming.configure(values=labels)
        self.incoming.set("")
        if previous in self.ids:
            self.incoming.current(self.ids.index(previous))
        meta = read_metadata(vm.load_document(vm.ACTIVE_INI_PATH)) if vm.ACTIVE_INI_PATH.exists() else {}
        if meta.get("profile_id") in self.ids:
            self.current_id = meta["profile_id"]
            self.identity.configure(text=f"Current configuration: {meta.get('profile_name') or labels[self.ids.index(self.current_id)]}")
        else:
            self.identity.configure(text="Current configuration: unknown. Identify it in Instrument setup > Current INI details.")
        if len({name.strip().casefold() for name in labels}) != len(labels):
            self.current_id = None
            self.identity.configure(text="Duplicate configuration names. Rename them in Instrument setup.")
        self.sync_apply()

    def sync_apply(self):
        index = self.incoming.current()
        enabled = self.current_id is not None and index >= 0 and self.ids[index] != self.current_id
        self.apply_button.configure(state="normal" if enabled else "disabled")

    @guarded_ui
    def setup(self):
        if self._setup_dialog is not None:
            self._setup_dialog.root.lift()
            return
        if self._opening_setup:
            return
        self._opening_setup = True
        try:
            if not messagebox.askokcancel("Qualified service personnel only", SERVICE_WARNING, default="cancel", parent=self.root):
                return
            if self.workspace is None:
                meta = read_metadata(vm.load_document(vm.ACTIVE_INI_PATH)) if vm.ACTIVE_INI_PATH.exists() else {}
                self.workspace = Workspace.create(self.directory, meta.get("instrument_name") or "Instrument")
            dialog = SetupDialog(self.root, self.workspace)
            self._setup_dialog = dialog

            def activate(event=None):
                if (event is None or event.widget is dialog.root) and not self._closed:
                    dialog.root.grab_set()
                    dialog.root.lift()
                    dialog.root.focus_set()

            def finished(event):
                if event.widget is dialog.root:
                    self._setup_dialog = None
                    if not self._closed:
                        self.reload()

            dialog.root.bind("<Map>", activate, add="+")
            dialog.root.bind("<Destroy>", finished, add="+")
            if dialog.root.winfo_viewable():
                activate()
            dialog.root.lift()
        finally:
            self._opening_setup = False

    @guarded_ui
    def apply_configuration(self):
        self.reload()
        if self.current_id is None:
            raise WranglerError("Identify the current configuration in Instrument setup > Current INI details first")
        if self.incoming.current() < 0:
            raise WranglerError("Choose a saved configuration to apply")
        config_id = self.ids[self.incoming.current()]
        preview = self.workspace.preview(config_id)
        name = read_metadata(self.workspace.read_profile(config_id))["profile_name"]
        if ApplyConfigurationDialog(self.root, preview, name).show():
            self.workspace.apply(preview)
        self.reload()

    def close(self):
        if self._closed:
            return
        self._closed = True
        if self._startup_after is not None:
            self.root.after_cancel(self._startup_after)
        if self._poll_after is not None:
            self.root.after_cancel(self._poll_after)
        self.root.destroy()


class CurrentMetadataDialog(MetadataDialog):
    """Metadata-only identification of the current INI from a saved configuration."""
    def __init__(self, parent, document, workspace):
        self.workspace = workspace
        self.copied = None
        super().__init__(parent, document, fields=(*CONFIG_FIELDS, "instrument_notes"),
                         title="Current INI details and notes", show_identity=False)
        for child in self.root.winfo_children():
            info = child.grid_info()
            if info:
                child.grid_configure(row=int(info["row"]) + 2)
        self.root.geometry("720x760")
        self.root.minsize(650, 650)
        for row in range(len(self.widgets) + 5):
            self.root.rowconfigure(row, weight=0)
        for field, widget in self.widgets.items():
            if field.endswith("notes"):
                self.root.rowconfigure(int(widget.grid_info()["row"]), weight=1)
        loader = ttk.Frame(self.root)
        loader.grid(row=0, column=0, columnspan=2, sticky="ew", padx=10, pady=8)
        loader.columnconfigure(0, weight=1)
        self.config_ids, names = configuration_names(workspace)
        self.source = ttk.Combobox(loader, state="readonly", values=names)
        self.source.grid(row=0, column=0, sticky="ew")
        ttk.Button(loader, text="Copy metadata from configuration", command=self.copy_metadata).grid(row=0, column=1, padx=8)
        ttk.Label(self.root, text="Choose the configuration already in use. Copying metadata identifies it without changing alignment settings.",
                  wraplength=650).grid(row=1, column=0, columnspan=2, sticky="ew", padx=10, pady=4)

    @guarded_ui
    def copy_metadata(self):
        if self.source.current() < 0:
            raise WranglerError("Choose the saved configuration that matches the current settings")
        self.document = self.workspace.current_metadata_from(self.document, self.config_ids[self.source.current()])
        meta = read_metadata(self.document)
        self.copied = {key: meta[key] for key in ("profile_id", "captured_at", "instrument_id", "instrument_name")}
        for field, widget in self.widgets.items():
            if isinstance(widget, tk.Text):
                widget.delete("1.0", "end")
                widget.insert("1.0", meta.get(field, ""))
            else:
                widget.delete(0, "end")
                widget.insert(0, str(meta.get(field, "")))
        self.info_label.configure(text="Metadata copied. Apply and confirm the INI save to store the identification.")

    def accept(self):
        name = self.widgets["profile_name"].get().strip()
        if not name:
            messagebox.showerror("Current INI details", "Enter a configuration name", parent=self.root)
            return
        try:
            collision = self.workspace.named_configuration(name)
            identity = read_metadata(self.document).get("profile_id")
            if collision and identity in self.workspace.manifest["profiles"] and collision != identity:
                raise WranglerError("This name belongs to another saved configuration. Copy its metadata only if it is the configuration already in use.")
        except ValueError as exc:
            messagebox.showerror("Current INI details", str(exc), parent=self.root)
            return
        super().accept()
        if self.result is not None and self.copied:
            self.result.update(self.copied)


class SetupDialog:
    def __init__(self, parent, workspace):
        self.workspace = workspace
        self.root = tk.Toplevel(parent)
        self.root.title("Instrument setup")
        self.root.geometry("1100x800")
        self.root.minsize(850, 650)
        self.root.transient(parent)
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(4, weight=1)
        self.sources = []
        self.selected = {(i["section"], tuple(_tokens(i["path"])) if i["path"] else ()) for i in workspace.selection}
        self.keys = {}
        self.instructions = ttk.Label(self.root, text="Select the settings to switch, then create named configurations from the current INI or a reference INI.\n"
            "Selected entries absent from a saved configuration are removed when applying it. Hardware voltage is changed separately.",
            padding=10, wraplength=1000)
        self.instructions.grid(row=0, column=0, sticky="ew")
        instrument = ttk.Frame(self.root, padding=(10, 0))
        instrument.grid(row=1, column=0, sticky="ew")
        instrument.columnconfigure(1, weight=1)
        ttk.Label(instrument, text="Instrument name").grid(row=0, column=0, padx=(0, 8))
        self.instrument_name = ttk.Entry(instrument)
        self.instrument_name.insert(0, workspace.manifest["instrument_name"])
        self.instrument_name.grid(row=0, column=1, sticky="ew")
        ttk.Button(instrument, text="Save instrument name", command=self.save_instrument).grid(row=0, column=2, padx=8)
        ttk.Button(instrument, text="Current INI details", command=self.edit_current_metadata).grid(row=0, column=3)
        toolbar = ttk.Frame(self.root, padding=10)
        toolbar.grid(row=2, column=0, sticky="ew")
        for text, command in (("Open reference INIs", self.add_sources), ("Save selection", self.save_selection),
                              ("Create from current INI", self.create_from_current), ("Create from reference INI", self.create_from_reference)):
            ttk.Button(toolbar, text=text, command=command).pack(side="left", padx=4)
        choices = ttk.Frame(self.root, padding=(10, 0))
        choices.grid(row=3, column=0, sticky="ew")
        choices.columnconfigure(1, weight=1)
        choices.columnconfigure(3, weight=1)
        ttk.Label(choices, text="Reference INI").grid(row=0, column=0, padx=5)
        self.source_box = ttk.Combobox(choices, state="readonly")
        self.source_box.grid(row=0, column=1, sticky="ew")
        ttk.Label(choices, text="Saved configuration").grid(row=0, column=2, padx=5)
        self.config_box = ttk.Combobox(choices, state="readonly")
        self.config_box.grid(row=0, column=3, sticky="ew")
        ttk.Button(choices, text="Edit details", command=self.edit_saved_details).grid(row=0, column=4, padx=8)
        panel = ttk.Frame(self.root, padding=10)
        panel.grid(row=4, column=0, sticky="nsew")
        panel.columnconfigure(0, weight=1)
        panel.rowconfigure(0, weight=1)
        self.tree = ttk.Treeview(panel, columns=("values",), selectmode="browse")
        self.tree.heading("#0", text="Settings to switch (double-click or Space to select)")
        self.tree.column("#0", width=620)
        self.tree.heading("values", text="Values across current, saved, and reference INIs")
        self.tree.column("values", width=400)
        self.tree.tag_configure("different", foreground="#a33b00")
        self.tree.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(panel, command=self.tree.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        horizontal = ttk.Scrollbar(panel, orient="horizontal", command=self.tree.xview)
        horizontal.grid(row=1, column=0, sticky="ew")
        self.tree.configure(yscrollcommand=scroll.set, xscrollcommand=horizontal.set)
        self.tree.bind("<Double-1>", self.toggle)
        self.tree.bind("<space>", self.toggle)
        self.status = ttk.Label(self.root, padding=10, wraplength=1000)
        self.status.grid(row=5, column=0, sticky="ew")
        ttk.Button(self.root, text="Close", command=self.close).grid(row=6, column=0, sticky="e", padx=10, pady=10)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.bind("<Configure>", self.resize)
        self.render()

    def resize(self, event):
        if event.widget is self.root:
            for label in (self.instructions, self.status):
                label.configure(wraplength=max(300, event.width - 30))

    def selection(self):
        return normalize_selection([dict(section=s, path=vm.member_path(t)) for s, t in self.selected])

    def close(self):
        if (self.selection() != self.workspace.selection or self.instrument_name.get().strip() != self.workspace.manifest["instrument_name"]):
            if not messagebox.askyesno("Unsaved setup changes", "Discard unsaved selection or instrument-name changes?", parent=self.root):
                return
        self.root.destroy()

    @guarded_ui
    def save_instrument(self):
        name = self.instrument_name.get().strip()
        if not name:
            raise WranglerError("Enter an instrument name")
        self.workspace.manifest["instrument_name"] = name
        self.workspace.save_manifest()
        self.status.configure(text="Instrument name saved. It will be recorded silently when applying a configuration.")

    @guarded_ui
    def edit_current_metadata(self):
        original = vm.ACTIVE_INI_PATH.read_bytes()
        model = vm.WranglerModel()
        model.set_current(loads_ini(original.decode("utf-8-sig")), vm.ACTIVE_INI_PATH)
        values = CurrentMetadataDialog(self.root, model.current, self.workspace).show()
        if values is None:
            return
        if vm.ACTIVE_INI_PATH.read_bytes() != original:
            raise WranglerError("The current INI changed while editing metadata. Open its details again.")
        model.edit_metadata(**values)
        vm.require_cap_online_closed()
        preview = model.active_save_preview(vm.ACTIVE_INI_PATH)
        if ActiveIniSaveDialog(self.root, vm.ACTIVE_INI_PATH, preview.diff).show():
            model.save(confirm_active=True, expected_active_bytes=preview.original_bytes)
        self.render()

    @guarded_ui
    def add_sources(self):
        paths = filedialog.askopenfilenames(parent=self.root, title="Open reference configurations", filetypes=[("INI or JSON", "*.ini *.json")])
        for path in paths:
            self.sources.append((path, vm.load_document(path)))
        self.source_box.configure(values=[p for p, _ in self.sources])
        if self.sources:
            self.source_box.current(len(self.sources) - 1)
        self.render()

    def render(self):
        self.config_ids, names = configuration_names(self.workspace)
        previous = self.config_box.current()
        self.config_box.configure(values=names)
        if self.config_ids:
            self.config_box.current(max(0, min(previous, len(self.config_ids) - 1)))
        docs = [d for _, d in self.sources] + [self.workspace.read_profile(p) for p in self.config_ids]
        if vm.ACTIVE_INI_PATH.exists():
            docs.append(vm.load_document(vm.ACTIVE_INI_PATH))
        entries = [d.entries() for d in docs]
        keys = set(self.selected)
        for document in docs:
            for section, path in document.entries():
                if section != SECTION:
                    tokens = tuple(_tokens(path))
                    keys.update((section, tokens[:n]) for n in range(len(tokens) + 1))
        self.tree.delete(*self.tree.get_children())
        self.keys, ids = {}, {}
        for section, tokens in sorted(keys, key=lambda x: (x[0], len(x[1]), vm.member_path(x[1]))):
            parent = ids.get((section, tokens[:-1]), "") if tokens else ""
            selected = any(section == s and tokens[:len(t)] == t for s, t in self.selected)
            partial = any(section == s and t[:len(tokens)] == tokens for s, t in self.selected)
            mark = "[x]" if selected else "[~]" if partial else "[ ]"
            path = vm.member_path(tokens)
            values = [repr(e.get((section, path), "(missing)")) for e in entries]
            iid = self.tree.insert(parent, "end", text=f"{mark} {tokens[-1] if tokens else '[' + section + ']'}",
                values=(" | ".join(dict.fromkeys(values)) if tokens else "",), tags=("different",) if len(set(values)) > 1 else ())
            ids[section, tokens] = iid
            self.keys[iid] = (section, tokens)
        self.status.configure(text=f"{len(self.selected)} selection roots. Current and reference INIs provide values for creating configurations. "
            "Use Current INI details to identify the current configuration by copying saved metadata.")

    def toggle(self, event=None):
        if not self.tree.selection():
            return "break"
        key = self.keys[self.tree.selection()[0]]
        section, tokens = key
        if key in self.selected:
            self.selected.remove(key)
        elif any(section == s and tokens[:len(t)] == t for s, t in self.selected):
            self.status.configure(text="Uncheck the selected parent first to choose individual descendants.")
            return "break"
        else:
            self.selected = {(s, t) for s, t in self.selected if not (s == section and t[:len(tokens)] == tokens)}
            self.selected.add(key)
        for iid, (s, t) in self.keys.items():
            full = any(s == a and t[:len(b)] == b for a, b in self.selected)
            partial = any(s == a and b[:len(t)] == t for a, b in self.selected)
            self.tree.item(iid, text=f"{'[x]' if full else '[~]' if partial else '[ ]'} {t[-1] if t else '[' + s + ']'}")
        return "break"

    @guarded_ui
    def save_selection(self):
        self.workspace.set_selection(self.selection())
        self.status.configure(text="Selection saved. Narrowed configurations are updated automatically. After expanding the selection, "
            "recreate affected configurations from the appropriate INIs using their existing names.")

    def create_configuration(self, source):
        if self.selection() != self.workspace.selection:
            raise WranglerError("Save the selection before creating a configuration")
        values = MetadataDialog(self.root, source, fields=CONFIG_FIELDS, title="Create saved configuration", show_identity=False).show()
        if values is None:
            return
        name = values["profile_name"]
        overwrite = False
        if self.workspace.named_configuration(name):
            overwrite = messagebox.askyesno("Overwrite saved configuration?",
                f"A configuration named {name.strip()!r} already exists. Replace its selected settings and details?\n"
                "Its previous version will be archived.", default="no", parent=self.root)
            if not overwrite:
                return
        config_id = self.workspace.save_configuration(source, name, values["voltage_kv"], values["profile_notes"], overwrite=overwrite)
        self.render()
        self.config_box.current(self.config_ids.index(config_id))
        self.status.configure(text="Configuration saved. To identify the current INI, use Current INI details and copy metadata from this configuration.")

    @guarded_ui
    def create_from_current(self):
        self.create_configuration(vm.load_document(vm.ACTIVE_INI_PATH))

    @guarded_ui
    def create_from_reference(self):
        if self.source_box.current() < 0:
            raise WranglerError("Open and choose a reference INI first")
        self.create_configuration(self.sources[self.source_box.current()][1])

    @guarded_ui
    def edit_saved_details(self):
        if self.config_box.current() < 0:
            raise WranglerError("Choose a saved configuration")
        config_id = self.config_ids[self.config_box.current()]
        current = read_metadata(vm.load_document(vm.ACTIVE_INI_PATH)) if vm.ACTIVE_INI_PATH.exists() else {}
        if current.get("profile_id") == config_id:
            # Current details travel with its live settings at the next capture.
            self.edit_current_metadata()
            return
        values = MetadataDialog(self.root, self.workspace.read_profile(config_id), fields=CONFIG_FIELDS,
                                title="Saved configuration details", show_identity=False).show()
        if values is not None:
            self.workspace.edit_configuration_details(config_id, **values)
            self.render()


def main_cli(argv=None):
    parser = argparse.ArgumentParser(description="Apply saved instrument configurations")
    parser.add_argument("configuration_folder", nargs="?", type=Path, default=DEFAULT_DIRECTORY,
                        help=f"Configuration folder (default: {DEFAULT_DIRECTORY}); may only be changed here")
    args = parser.parse_args(argv)
    app = ConfigurationSwitcherApp(directory=args.configuration_folder)
    try:
        app.root.mainloop()
    except KeyboardInterrupt:
        app.close()


if __name__ == "__main__":
    main_cli()
