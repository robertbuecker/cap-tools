"""Exercise first startup with a real Tk root and bounded event-loop checks.

The operator smoke test uses Toplevel children of an already mapped root, which
cannot catch a transient window waiting on its own unmapped main window.
"""

import _thread
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import os
from unittest.mock import patch

from cap_tools import configuration_switcher_gui as gui
from cap_tools import ini_wrangler_view_model as vm
from cap_tools.configuration_switcher import Workspace


def run():
    # Protect the invoking shell even if a regression blocks native Tk waits.
    watchdog = threading.Timer(45, lambda: os._exit(9))
    watchdog.daemon = True
    watchdog.start()
    try:
        with TemporaryDirectory() as temporary:
            base = Path(temporary)
            active = base / "active.ini"
            example = Path(__file__).resolve().parents[1] / "ini_files" / "CrysAlisMicroEDConfig_ver3_120kV-RC_261021.ini"
            active.write_bytes(example.read_bytes())
            scenarios = ("existing-empty", "missing", "existing-configured", "incomplete", "cancel-setup", "cancel-folder", "interrupt")
            for scenario in scenarios:
                directory = base / scenario
                if scenario != "cancel-folder" and scenario != "missing":
                    directory.mkdir()
                if scenario in ("existing-configured", "incomplete"):
                    workspace = Workspace.create(directory)
                    if scenario == "existing-configured":
                        workspace.save_configuration(vm.load_document(active), "Current", 120)
                root = gui.tk.Tk()
                failures = []
                checked = []
                def warning(*args, **kwargs):
                    # Service warnings must be parented to a visible main window.
                    assert root.winfo_viewable(), "Startup warned before mapping the main window"
                    return scenario != "cancel-setup"
                with patch.object(vm, "ACTIVE_INI_PATH", active), \
                        patch.object(gui.messagebox, "askyesno", return_value=scenario != "cancel-folder") as folder_prompt, \
                        patch.object(gui.messagebox, "askokcancel", side_effect=warning) as service_warning, \
                        patch.object(gui.messagebox, "showerror") as errors:
                    app = gui.ConfigurationSwitcherApp(root=root, directory=directory)
                    def cancel_timers(event):
                        if event.widget is root:
                            for timer in root.tk.call("after", "info"):
                                root.after_cancel(timer)
                    root.bind("<Destroy>", cancel_timers, add="+")
                    def report(exception_type, exception, traceback):
                        if issubclass(exception_type, KeyboardInterrupt):
                            app.report_callback_exception(exception_type, exception, traceback)
                        else:
                            failures.append(exception)
                            app.close()
                    root.report_callback_exception = report
                    def check():
                        if app._closed:
                            return
                        try:
                            if scenario == "cancel-folder":
                                raise AssertionError("Declining folder creation did not close the application")
                            assert root.winfo_viewable()
                            assert errors.call_count == 0, errors.call_args
                            expected_setup = scenario not in ("existing-configured", "cancel-setup")
                            if expected_setup:
                                dialog = app._setup_dialog
                                assert dialog is not None, "Setup was not created"
                                if not dialog.root.winfo_viewable():
                                    root.after(25, check)
                                    return
                                assert root.grab_current() is dialog.root
                                # Repeated Setup calls must reuse the existing window.
                                app.setup()
                                assert app._setup_dialog is dialog
                                assert service_warning.call_count == 1
                                # Tk timers still run and the main window can close.
                            else:
                                assert app._setup_dialog is None
                                assert service_warning.call_count == (0 if scenario == "existing-configured" else 1)
                            assert folder_prompt.call_count == (1 if scenario == "missing" else 0)
                            checked.append(True)
                            if scenario == "interrupt":
                                root.after(10, _thread.interrupt_main)
                            else:
                                app.close()
                        except BaseException as exc:
                            failures.append(exc)
                            app.close()
                    root.after(600, check)
                    def timeout():
                        failures.append(AssertionError(f"Startup timed out: {scenario}"))
                        app.close()
                    root.after(6000, timeout)
                    root.mainloop()
                    if scenario == "cancel-folder":
                        assert folder_prompt.call_count == 1 and service_warning.call_count == 0
                        assert not directory.exists()
                    else:
                        assert checked, (scenario, failures)
                    assert not failures, (scenario, failures)
                    app.close()  # Idempotent after normal close or Ctrl-C.
                print(f"Startup passed: {scenario}", flush=True)
    finally:
        watchdog.cancel()


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()
