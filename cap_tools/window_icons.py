"""Lightweight Tk icon setup for source and cx_Freeze applications."""

from pathlib import Path
import sys
import tkinter as tk


def set_application_icon(window, name: str) -> None:
    base = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).parent
    try:
        # Native ICO loading selects the proper size and supplies child windows.
        window.iconbitmap(default=str(base / f"{name}.ico"))
        return
    except (OSError, tk.TclError):
        pass
    try:
        window._window_icon_image = tk.PhotoImage(master=window, file=str(base / f"{name}_icon.png"))
        window.iconphoto(True, window._window_icon_image)
    except (OSError, tk.TclError):
        window._window_icon_image = None
