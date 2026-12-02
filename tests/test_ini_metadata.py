import pytest

from cap_tools.ini_metadata import read_metadata, update_metadata
from cap_tools.ini_wrangler import loads_ini, dumps_ini, WranglerError
from cap_tools.ini_wrangler_view_model import WranglerModel


def test_metadata_roundtrip_preserves_external_entries_and_notes():
    source = loads_ini("[External Use]\nsmicroedspec.i=123\ncap_tools.cunknown=preserved\n")
    result = update_metadata(source, instrument_name="München", instrument_notes="  First\n\nSecond  ",
                             profile_notes='Unicode α; = [text] \\ "quotes"', voltage_kv=120)
    reread = loads_ini(dumps_ini(result))
    assert read_metadata(reread)["instrument_notes"] == "  First\n\nSecond  "
    assert read_metadata(reread)["instrument_name"] == "München"
    assert reread.sections["External Use"]["smicroedspec"] == source.sections["External Use"]["smicroedspec"]
    assert reread.sections["External Use"]["cap_tools"]["cunknown"] == "preserved"


@pytest.mark.parametrize("voltage", [-1, 0, True, float("inf"), "120"])
def test_invalid_voltage(voltage):
    with pytest.raises((ValueError, WranglerError)):
        update_metadata(loads_ini(""), voltage_kv=voltage)


def test_model_metadata_undo_save_timestamps_and_identity(tmp_path):
    model = WranglerModel()
    model.set_current(loads_ini("[S]\ni=1\n"))
    model.edit_metadata(instrument_name="Example", profile_notes="Notes")
    assert model.dirty and model.can_undo
    model.undo()
    assert not read_metadata(model.current)
    model.redo()
    path = tmp_path / "copy.ini"
    model.save(path)
    saved = read_metadata(loads_ini(path.read_text(encoding="utf-8")))
    assert saved["saved_at"] and "profile_id" not in saved
    assert "captured_at" not in saved and "applied_at" not in saved
    assert not model.dirty


def test_failed_save_does_not_commit_timestamp(tmp_path, monkeypatch):
    from cap_tools import ini_wrangler_view_model as vm
    model = WranglerModel()
    model.set_current(update_metadata(loads_ini(""), instrument_name="Example"))
    monkeypatch.setattr(vm, "_write", lambda *args, **kwargs: (_ for _ in ()).throw(OSError("failed")))
    with pytest.raises(OSError):
        model.save(tmp_path / "failed.ini")
    assert "saved_at" not in read_metadata(model.current)
