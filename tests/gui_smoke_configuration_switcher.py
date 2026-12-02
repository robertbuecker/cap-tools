"""Live Tk operator/setup checks against temporary INIs only."""

import argparse
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch, Mock

from cap_tools.configuration_switcher import Workspace, DEFAULT_SECTIONS
from cap_tools import configuration_switcher_gui as gui
from cap_tools.ini_metadata import read_metadata
from cap_tools.ini_metadata_gui import MetadataDialog
from cap_tools.ini_wrangler import dumps_ini, loads_ini, read_ini
from cap_tools.ini_wrangler_gui import IniWranglerApp
from cap_tools.ini_wrangler_view_model import WranglerModel
from cap_tools import ini_wrangler_view_model as vm


def run(screenshots=None):
    def check_controls(window, size):
        previous = window.geometry()
        window.geometry(size)
        window.update()
        def check(widget):
            for child in widget.winfo_children():
                if child.winfo_toplevel() is not window:
                    continue
                if child.winfo_class() in ("TButton", "TCombobox", "TEntry") and child.winfo_ismapped():
                    x = child.winfo_rootx() - window.winfo_rootx()
                    y = child.winfo_rooty() - window.winfo_rooty()
                    assert x >= 0 and y >= 0, (child, x, y)
                    assert x + child.winfo_width() <= window.winfo_width(), (child, x, child.winfo_width(), window.winfo_width())
                    assert y + child.winfo_height() <= window.winfo_height(), (child, y, child.winfo_height(), window.winfo_height())
                check(child)
        check(window)
        window.geometry(previous)
        window.update()

    def screenshot(window, name):
        window.update()
        if screenshots:
            from PIL import ImageGrab
            screenshots.mkdir(parents=True, exist_ok=True)
            previous = window.attributes("-topmost")
            try:
                window.attributes("-topmost", True)
                window.lift()
                window.update()
                time.sleep(0.2)
                box = (window.winfo_rootx(), window.winfo_rooty(),
                       window.winfo_rootx() + window.winfo_width(), window.winfo_rooty() + window.winfo_height())
                ImageGrab.grab(bbox=box).save(screenshots / name)
            finally:
                window.attributes("-topmost", previous)

    with TemporaryDirectory() as directory:
        folder = Path(directory)
        active = folder / "active.ini"
        a = loads_ini("[Optics]\nsalignment.ix=120\nsalignment.iy=5\n[Display]\ni=7\n")
        b = loads_ini("[Optics]\nsalignment.ix=200\n[Display]\ni=99\n")
        active.write_text(dumps_ini(a), encoding="utf-8")
        ws = Workspace.create(folder / "workspace", "Smoke instrument")
        ws.set_selection([dict(section="Optics", path="salignment")])
        aid = ws.save_configuration(a, "120 kV", 120)
        bid = ws.save_configuration(b, "200 kV", 200)
        with patch.object(vm, "ACTIVE_INI_PATH", active), patch.object(vm, "require_cap_online_closed"), \
                patch.object(gui.messagebox, "showerror") as errors:
            app = gui.ConfigurationSwitcherApp(workspace=ws)
            def wait_until(condition, timeout=5):
                deadline = time.monotonic() + timeout
                while not condition():
                    app.root.update()
                    if time.monotonic() >= deadline:
                        raise AssertionError("GUI operation timed out")
                    time.sleep(0.01)
            try:
                app.root.update()
                app.incoming.current(app.ids.index(bid))
                app.sync_apply()
                assert str(app.apply_button.cget("state")) == "disabled"
                assert not hasattr(app, "outgoing") and not hasattr(app, "changes")
                check_controls(app.root, "480x190")
                with patch.object(gui, "ApplyConfigurationDialog") as confirmation:
                    app.apply_configuration()
                    confirmation.assert_not_called()
                    assert "Identify the current" in errors.call_args.args[1]
                    errors.reset_mock()
                with patch.object(gui.messagebox, "askokcancel", return_value=False) as warning, \
                        patch.object(gui, "SetupDialog") as setup_factory:
                    app.setup()
                    assert "qualified service personnel" in warning.call_args.args[1]
                    setup_factory.assert_not_called()

                setup = gui.SetupDialog(app.root, app.workspace)
                try:
                    check_controls(setup.root, "850x650")
                    assert not setup.sources
                    # Creating from the active INI needs no reference file.
                    values = dict(profile_name="Current capture", voltage_kv=120, profile_notes="Notes")
                    with patch.object(MetadataDialog, "show", return_value=values):
                        setup.create_from_current()
                    capture_id = setup.workspace.named_configuration("Current capture")
                    assert capture_id and "Display" not in setup.workspace.read_profile(capture_id).sections
                    before_profile = setup.workspace.profile_path(capture_id).read_bytes()
                    with patch.object(MetadataDialog, "show", return_value=values), \
                            patch.object(gui.messagebox, "askyesno", return_value=False) as overwrite:
                        setup.create_from_current()
                        overwrite.assert_called_once()
                    assert setup.workspace.profile_path(capture_id).read_bytes() == before_profile
                    with patch.object(MetadataDialog, "show", return_value=values), \
                            patch.object(gui.messagebox, "askyesno", return_value=True):
                        setup.create_from_current()
                    assert len(setup.workspace.manifest["profiles"]) == 3

                    details = gui.CurrentMetadataDialog(setup.root, read_ini(active), setup.workspace)
                    details.source.current(details.config_ids.index(capture_id))
                    details.copy_metadata()
                    check_controls(details.root, "650x650")
                    screenshot(details.root, "current-ini-details.png")
                    details.widgets["profile_name"].delete(0, "end")
                    details.widgets["profile_name"].insert(0, "200 kV")
                    details.accept()
                    assert details.result is None and errors.called
                    errors.reset_mock()
                    details.widgets["profile_name"].delete(0, "end")
                    details.widgets["profile_name"].insert(0, "Current capture")
                    details.accept()
                    before_active = active.read_bytes()
                    with patch.object(gui, "CurrentMetadataDialog", return_value=Mock(show=Mock(return_value=details.result))), \
                            patch.object(gui, "ActiveIniSaveDialog", return_value=Mock(show=Mock(return_value=False))):
                        setup.edit_current_metadata()
                    assert active.read_bytes() == before_active
                    with patch.object(gui, "CurrentMetadataDialog", return_value=Mock(show=Mock(return_value=details.result))), \
                            patch.object(gui, "ActiveIniSaveDialog", return_value=Mock(show=Mock(return_value=True))):
                        setup.edit_current_metadata()
                    assert read_ini(active).sections["Optics"] == a.sections["Optics"]
                    assert read_ini(active).sections["Display"] == a.sections["Display"]
                    assert read_metadata(read_ini(active))["profile_id"] == capture_id
                    setup.config_box.current(setup.config_ids.index(capture_id))
                    with patch.object(setup, "edit_current_metadata") as current_details:
                        setup.edit_saved_details()
                        current_details.assert_called_once()
                    screenshot(setup.root, "instrument-setup.png")
                finally:
                    setup.root.destroy()

                app.reload()
                app.incoming.current(app.ids.index(bid))
                app.sync_apply()
                assert str(app.apply_button.cget("state")) == "normal"
                screenshot(app.root, "switcher-main.png")
                original = active.read_bytes()
                def cancel(dialog):
                    dialog.finish(False)
                    return False
                with patch.object(gui.ApplyConfigurationDialog, "show", cancel):
                    app.apply_configuration()
                assert active.read_bytes() == original

                def accept(dialog):
                    dialog.root.update()
                    rows = [dialog.changes_tree.item(i, "values") for i in dialog.changes_tree.get_children()]
                    assert any(row[0] == "removed" and "salignment.iy" in row[1] for row in rows)
                    assert all("cap_tools." not in row[1] for row in rows)
                    assert any(row[1] == "Configuration name" for row in rows)
                    check_controls(dialog.root, "760x540")
                    screenshot(dialog.root, "apply-confirmation.png")
                    dialog.finish(True)
                    return True
                with patch.object(gui.ApplyConfigurationDialog, "show", accept):
                    app.apply_configuration()
                assert read_metadata(read_ini(active))["profile_id"] == bid
                assert "iy" not in read_ini(active).sections["Optics"]["salignment"]
                errors.assert_not_called()

                with patch.object(gui.messagebox, "askokcancel") as warning:
                    existing = gui.ConfigurationSwitcherApp(root=gui.tk.Toplevel(app.root), directory=ws.directory)
                    wait_until(lambda: existing.workspace is not None)
                    assert existing.current_id == bid
                    warning.assert_not_called()
                    existing.close()

                # Service warning is also mandatory on first startup.
                fresh_dir = folder / "first-start"
                with patch.object(gui.messagebox, "askyesno", return_value=True) as create_folder, \
                        patch.object(gui.messagebox, "askokcancel", return_value=False) as service_warning:
                    fresh = gui.ConfigurationSwitcherApp(root=gui.tk.Toplevel(app.root), directory=fresh_dir)
                    wait_until(lambda: service_warning.called)
                    assert fresh_dir.exists() and not (fresh_dir / "switcher.json").exists()
                    create_folder.assert_called_once()
                    service_warning.assert_called_once()
                with patch.object(gui.messagebox, "askokcancel", return_value=True):
                    fresh.setup()
                wait_until(lambda: fresh._setup_dialog.root.winfo_viewable())
                assert [i["section"] for i in fresh.workspace.selection] == list(DEFAULT_SECTIONS)
                fresh._setup_dialog.close()
                fresh.close()

                model = WranglerModel()
                model.set_current(read_ini(active), active)
                wrangler = IniWranglerApp(root=gui.tk.Toplevel(app.root), model=model)
                try:
                    wrangler.root.update()
                    assert "Metadata" in wrangler._buttons
                finally:
                    wrangler.close()
            finally:
                app.close()
    print("Configuration Switcher operator/setup and metadata GUI smoke passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--screenshots", type=Path)
    args = parser.parse_args()
    run(args.screenshots)
