import ctypes
import sys
from unittest.mock import Mock

import pytest

from cap_tools import utils


@pytest.mark.skipif(sys.platform != "win32", reason="Win32 mutex API")
@pytest.mark.parametrize("handle, error, expected", [(123, 0, True), (0, 2, False)])
def test_online_probe_opens_existing_mutex_and_closes_handle(monkeypatch, handle, error, expected):
    kernel = Mock()
    kernel.OpenMutexW.return_value = handle
    kernel.CloseHandle.return_value = 1
    monkeypatch.setattr(ctypes, "WinDLL", Mock(return_value=kernel))
    monkeypatch.setattr(ctypes, "get_last_error", lambda: error)
    assert utils.is_cap_online_running() is expected
    kernel.OpenMutexW.assert_called_once_with(0x00100000, False, "OD_CCD_MUTEX")
    if handle:
        kernel.CloseHandle.assert_called_once_with(handle)
    else:
        kernel.CloseHandle.assert_not_called()


@pytest.mark.skipif(sys.platform != "win32", reason="Win32 mutex API")
def test_online_probe_propagates_access_denied(monkeypatch):
    kernel = Mock()
    kernel.OpenMutexW.return_value = 0
    monkeypatch.setattr(ctypes, "WinDLL", Mock(return_value=kernel))
    monkeypatch.setattr(ctypes, "get_last_error", lambda: 5)
    with pytest.raises(OSError) as exc:
        utils.is_cap_online_running()
    assert exc.value.winerror == 5
