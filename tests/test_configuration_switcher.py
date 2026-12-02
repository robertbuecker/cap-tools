from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock

import pytest

from cap_tools import configuration_switcher as switcher
from cap_tools import ini_wrangler_view_model as vm
from cap_tools.ini_metadata import read_metadata, update_metadata
from cap_tools.ini_wrangler import dumps_ini, loads_ini, read_ini, WranglerError


@pytest.fixture
def instrument(tmp_path, monkeypatch):
    active = tmp_path / "active.ini"
    monkeypatch.setattr(vm, "ACTIVE_INI_PATH", active)
    monkeypatch.setattr(vm, "require_cap_online_closed", lambda: None)
    a = loads_ini("[Optics]\nsalignment.ix=120\nsalignment.ionly_a=1\n[Display]\ni=7\n[Autocenter]\ni=9\n")
    b = loads_ini("[Optics]\nsalignment.ix=200\nsalignment.inew=2\n[Display]\ni=99\n")
    active.write_text(dumps_ini(a), encoding="utf-8")
    ws = switcher.Workspace.create(tmp_path / "workspace", "Test instrument")
    ws.set_selection([dict(section="Optics", path="salignment")])
    aid = ws.import_profile(a, "120 kV", 120, notes="A notes")
    bid = ws.import_profile(b, "200 kV", 200, notes="B notes")
    active.write_text(dumps_ini(ws.current_metadata_from(a, aid)), encoding="utf-8")
    return ws, active, aid, bid


def test_projection_tokens_arrays_and_normalization():
    doc = loads_ini("[S]\nsa[1].ix=1\nsa[10].ix=10\nsa[1].iy=2\nother.ix=3\n[T]\ni=4\n")
    selection = [dict(section="S", path="sa[1]"), dict(section="S", path="sa[1].ix")]
    assert switcher.normalize_selection(selection) == selection[:1]
    result = switcher.project(doc, selection)
    assert result.entries() == {("S", "sa[1].ix"): 1, ("S", "sa[1].iy"): 2}
    assert switcher.project(doc, [dict(section="T")]).entries() == {("T", "i"): 4}
    with pytest.raises(WranglerError, match="External Use"):
        switcher.normalize_selection([dict(section="External Use")])


def test_selected_shape_can_be_replaced_without_mutating_inputs():
    current = loads_ini("[S]\nsvalue.ix=1\n")
    incoming = loads_ini("[S]\nsvalue=two\n")
    before = deepcopy(current)
    result = switcher.apply_profile(current, incoming, [dict(section="S")])
    assert result.entries() == incoming.entries()
    assert current == before


def test_conflict_with_unselected_parent_is_transactional():
    current = loads_ini("[S]\nsvalue=one\n")
    incoming = loads_ini("[S]\nsvalue.ix=2\n")
    before = deepcopy(current)
    with pytest.raises(WranglerError, match="Conflicting"):
        switcher.apply_profile(current, incoming, [dict(section="S", path="svalue.ix")])
    assert current == before


@pytest.mark.parametrize("current,incoming,selection,expected", [
    ("[S]\nsalign.ix=1\nsalign.iy=2\nsother.ix=3\n", "[S]\nsalign.ix=4\n",
     [dict(section="S", path="salign")], "[S]\nsalign.ix=4\nsother.ix=3\n"),
    ("[S]\nsalign.ix=1\nsother.ix=3\n", "",
     [dict(section="S", path="salign")], "[S]\nsother.ix=3\n"),
    ("[S]\nix=1\niy=2\n", "[S]\niy=99\n",
     [dict(section="S", path="ix")], "[S]\niy=2\n"),
    ("[S]\nsa[1].ix=1\nsa[10].ix=10\n", "[S]\nsa[10].ix=99\n",
     [dict(section="S", path="sa[1]")], "[S]\nsa[10].ix=10\n"),
    ("[S]\nsa[1].ix=1\nsa[1].iy=2\nsa[10].ix=10\n", "[S]\nsa[1].ix=9\n",
     [dict(section="S", path="sa")], "[S]\nsa[1].ix=9\n"),
    ("[S]\ni=1\n[T]\ni=2\n", "[T]\ni=99\n",
     [dict(section="S")], "[T]\ni=2\n"),
    ("[S]\ni=1\n[T]\ni=2\n", "[S]\n",
     [dict(section="S")], "[S]\n[T]\ni=2\n"),
    ("[S]\n[T]\ni=2\n", "",
     [dict(section="S")], "[T]\ni=2\n"),
])
def test_exact_selection_removes_missing_entries_only_within_selection(current, incoming, selection, expected):
    result = switcher.apply_profile(loads_ini(current), loads_ini(incoming), selection)
    assert result.sections == loads_ini(expected).sections


def test_round_trip_captures_live_edits_and_preserves_unrelated_settings(instrument):
    ws, active, aid, bid = instrument
    live = read_ini(active)
    live.sections["Optics"]["salignment"]["ix"] = 123
    live.sections["Display"]["i"] = 8
    active.write_text(dumps_ini(update_metadata(live, instrument_notes="Keep these", profile_notes="Updated A")), encoding="utf-8")
    original = active.read_bytes()
    preview = ws.preview(bid)
    assert any(c.kind == "removed" and c.path == "salignment.ionly_a" for c in preview.diff.changes)
    assert loads_ini(preview.capture_text).sections["Optics"]["salignment"]["ionly_a"] == 1
    backup = ws.apply(preview)
    assert backup.read_bytes() == original
    current = read_ini(active)
    assert current.sections["Optics"]["salignment"] == dict(ix=200, inew=2)
    assert current.sections["Display"]["i"] == 8
    assert current.sections["Autocenter"]["i"] == 9
    assert read_metadata(current)["instrument_notes"] == "Keep these"
    assert read_metadata(current)["profile_notes"] == "B notes"
    assert read_metadata(current)["profile_id"] == bid
    assert "Display" not in ws.read_profile(aid).sections
    ws.apply(ws.preview(aid))
    current = read_ini(active)
    assert current.sections["Optics"]["salignment"]["ix"] == 123
    assert current.sections["Optics"]["salignment"] == dict(ix=123, ionly_a=1)
    assert current.sections["Display"]["i"] == 8
    assert read_metadata(current)["profile_notes"] == "Updated A"
    # Missing values do not leak between profiles through later captures.
    assert ws.read_profile(bid).sections["Optics"]["salignment"] == dict(ix=200, inew=2)
    assert len(list((ws.directory / "history").glob("*.ini"))) == 2


def test_unknown_current_identity_blocks_until_metadata_is_copied(instrument):
    ws, active, aid, bid = instrument
    unknown = read_ini(active)
    del unknown.sections["External Use"]
    active.write_text(dumps_ini(unknown), encoding="utf-8")
    with pytest.raises(WranglerError, match="Current configuration is unknown"):
        ws.preview(bid)
    active.write_text(dumps_ini(update_metadata(read_ini(active), profile_id="unknown")), encoding="utf-8")
    with pytest.raises(WranglerError, match="Current configuration is unknown"):
        ws.preview(bid)
    identified = ws.current_metadata_from(read_ini(active), aid)
    assert identified.sections["Optics"] == unknown.sections["Optics"]
    assert identified.sections["Display"] == unknown.sections["Display"]
    active.write_text(dumps_ini(identified), encoding="utf-8")
    ws.preview(bid)


def test_instrument_labels_are_silently_replaced_on_apply(instrument):
    ws, active, aid, bid = instrument
    active.write_text(dumps_ini(update_metadata(read_ini(active), instrument_id="another")), encoding="utf-8")
    target = update_metadata(ws.read_profile(bid), instrument_name="Another instrument", instrument_id="elsewhere")
    ws.profile_path(bid).write_text(dumps_ini(target), encoding="utf-8")
    ws.apply(ws.preview(bid))
    assert read_metadata(read_ini(active))["instrument_name"] == ws.manifest["instrument_name"]
    assert read_metadata(read_ini(active))["instrument_id"] == ws.manifest["instrument_id"]


@pytest.mark.parametrize("which", ["active", "manifest", "incoming", "outgoing"])
def test_stale_preview_blocks_all_writes(instrument, which):
    ws, active, aid, bid = instrument
    preview = ws.preview(bid)
    changed = dict(active=active, manifest=ws.path, incoming=ws.profile_path(bid), outgoing=ws.profile_path(aid))[which]
    changed.write_bytes(changed.read_bytes() + b"\n")
    original = active.read_bytes()
    with pytest.raises(WranglerError, match="stale"):
        ws.apply(preview)
    assert active.read_bytes() == original
    assert not (ws.directory / "history").exists()


def test_selection_changes_require_refreshing_profiles(instrument):
    ws, active, aid, bid = instrument
    ws.set_selection([dict(section="Optics")])
    with pytest.raises(WranglerError, match="recreate each"):
        ws.preview(bid)
    ws.import_profile(read_ini(active), "A", 120, aid)
    with pytest.raises(WranglerError, match="recreate each"):
        ws.preview(bid)
    ws.import_profile(read_ini(active), "B", 200, bid)
    ws.preview(bid)


@pytest.mark.parametrize("failure", ["capture", "archive", "backup", "write", "cap"])
def test_failure_keeps_active_and_recoverable_capture(instrument, monkeypatch, failure):
    ws, active, aid, bid = instrument
    preview = ws.preview(bid)
    original, old_profile = active.read_bytes(), ws.profile_path(aid).read_bytes()
    fail = Mock(side_effect=OSError("denied"))
    if failure == "capture":
        monkeypatch.setattr(switcher, "atomic_write", fail)
    elif failure == "archive":
        monkeypatch.setattr(ws, "archive", fail)
    elif failure == "backup":
        monkeypatch.setattr(vm, "backup_active_ini", fail)
    elif failure == "write":
        monkeypatch.setattr(vm, "_write", fail)
    else:
        monkeypatch.setattr(vm, "require_cap_online_closed", fail)
    with pytest.raises((OSError, WranglerError), match="denied"):
        ws.apply(preview)
    assert active.read_bytes() == original
    if failure in ("backup", "write"):
        assert ws.profile_path(aid).read_bytes() == preview.capture_text.encode()
        assert next((ws.directory / "history").glob("*.ini")).read_bytes() == old_profile


def test_change_during_backup_is_detected(instrument, monkeypatch):
    ws, active, aid, bid = instrument
    preview = ws.preview(bid)
    real_backup = vm.backup_active_ini
    external = b"[S]\ni=999\n"
    def backup(path):
        result = real_backup(path)
        active.write_bytes(external)
        return result
    monkeypatch.setattr(vm, "backup_active_ini", backup)
    with pytest.raises(WranglerError, match="stale"):
        ws.apply(preview)
    assert active.read_bytes() == external


def test_profiles_cannot_alias_active_ini(instrument):
    ws, active, aid, bid = instrument
    import os
    alias = ws.directory / "alias.ini"
    os.link(active, alias)
    ws.manifest["profiles"][aid] = alias.name
    ws.save_manifest()
    with pytest.raises(WranglerError, match="must not be the active"):
        switcher.Workspace(ws.directory)


def test_profile_identity_cannot_escape_history_folder(instrument):
    ws, active, aid, bid = instrument
    ws.manifest["profiles"]["../escape"] = ws.manifest["profiles"].pop(aid)
    ws.save_manifest()
    with pytest.raises(WranglerError, match="Profile IDs"):
        switcher.Workspace(ws.directory)


def test_current_identity_is_taken_from_active_metadata(instrument):
    ws, active, aid, bid = instrument
    ws.apply(ws.preview(bid))
    assert ws.preview(aid).outgoing == bid


def test_default_selection_matches_the_service_starting_selection(tmp_path):
    ws = switcher.Workspace.create(tmp_path / "configurations")
    assert ws.selection == [dict(section=s, path="") for s in (
        "Camera Calib", "Jeol Calibration Beam Shift Real Space", "Jeol Calibration Focused Beam CL3",
        "Jeol Calibration Gun Shift Real Space", "Jeol Calibration PLA Real Space", "Jeol Calibration Tables",
        "Jeol Calibration Tables Aperture", "Jeol Calibration Tables PLA", "Jeol Optics Presets")]
    assert str(switcher.DEFAULT_DIRECTORY) == r"C:\Xcalibur\CrysAlisINI\config_switcher"


@pytest.mark.parametrize("arguments,expected", [([], switcher.DEFAULT_DIRECTORY), (["alternate-folder"], Path("alternate-folder"))])
def test_cli_uses_default_or_explicit_folder_only(monkeypatch, arguments, expected):
    from cap_tools import configuration_switcher_gui as gui
    app = Mock()
    constructor = Mock(return_value=app)
    monkeypatch.setattr(gui, "ConfigurationSwitcherApp", constructor)
    gui.main_cli(arguments)
    constructor.assert_called_once_with(directory=expected)
    app.root.mainloop.assert_called_once()


def test_startup_existing_empty_folder_does_not_ask_to_create_it(tmp_path, monkeypatch):
    from cap_tools import configuration_switcher_gui as gui
    app = object.__new__(gui.ConfigurationSwitcherApp)
    app.directory = tmp_path
    app.root = Mock()
    app.workspace = None
    app.setup = Mock()
    app.reload = Mock()
    prompt = Mock()
    monkeypatch.setattr(gui.messagebox, "askyesno", prompt)
    app.startup()
    prompt.assert_not_called()
    app.setup.assert_called_once()
    app.reload.assert_called_once()


def test_startup_access_error_is_not_reported_as_a_missing_folder(monkeypatch):
    from cap_tools import configuration_switcher_gui as gui
    app = object.__new__(gui.ConfigurationSwitcherApp)
    app.directory = Mock()
    app.directory.stat.side_effect = PermissionError("access denied")
    app.root = Mock()
    prompt, error = Mock(), Mock()
    monkeypatch.setattr(gui.messagebox, "askyesno", prompt)
    monkeypatch.setattr(gui.messagebox, "showerror", error)
    app.startup()
    prompt.assert_not_called()
    assert "access denied" in error.call_args.args[1]


def test_create_from_current_and_same_name_overwrite(instrument):
    ws, active, aid, bid = instrument
    source = read_ini(active)
    original = ws.profile_path(aid).read_bytes()
    source.sections["Optics"]["salignment"]["ix"] = 125
    with pytest.raises(switcher.ConfigurationExists):
        ws.save_configuration(source, " 120 KV ", 120)
    assert ws.profile_path(aid).read_bytes() == original
    result = ws.save_configuration(source, "120 kV", 120, "New notes", overwrite=True)
    assert result == aid and len(ws.manifest["profiles"]) == 2
    assert ws.read_profile(aid).sections["Optics"]["salignment"]["ix"] == 125
    assert next((ws.directory / "history").glob("*.ini")).read_bytes() == original
    assert read_ini(active).sections["Optics"]["salignment"]["ix"] == 120


def test_saved_details_edit_keeps_alignments_and_identity(instrument):
    ws, active, aid, bid = instrument
    original = ws.read_profile(aid)
    ws.edit_configuration_details(aid, profile_name="Low voltage", profile_notes="Notes", voltage_kv=120)
    edited = ws.read_profile(aid)
    assert edited.sections["Optics"] == original.sections["Optics"]
    assert read_metadata(edited)["profile_id"] == aid
    assert read_metadata(edited)["profile_notes"] == "Notes"
    with pytest.raises(switcher.ConfigurationExists):
        ws.edit_configuration_details(aid, profile_name="200 kV")


def test_narrow_selection_updates_profiles_without_reference_files(instrument):
    ws, active, aid, bid = instrument
    ws.set_selection([dict(section="Optics", path="salignment.ix")])
    assert ws.read_profile(aid).sections["Optics"] == {"salignment": {"ix": 120}}
    assert ws.read_profile(bid).sections["Optics"] == {"salignment": {"ix": 200}}
    assert len(list((ws.directory / "history").glob("*.ini"))) == 2
    ws.preview(bid)


def test_readback_mismatch_never_reports_success(instrument, monkeypatch):
    ws, active, aid, bid = instrument
    preview = ws.preview(bid)
    original = active.read_bytes()
    monkeypatch.setattr(vm, "_write", lambda *args, **kwargs: None)
    with pytest.raises(WranglerError, match="verification failed"):
        ws.apply(preview)
    assert active.read_bytes() == original
    assert ws.profile_path(aid).read_bytes() == preview.capture_text.encode("utf-8")


def test_real_voltage_examples_project_only_reviewed_test_selection(tmp_path):
    folder = Path(__file__).resolve().parents[1] / "ini_files"
    a = vm.load_document(folder / "CrysAlisMicroEDConfig_ver3_120kV-RC_261021.ini")
    b = vm.load_document(folder / "CrysAlisMicroEDConfig_ver3_200kV-RC_261023.ini")
    # A test selection, not an assertion of scientific suitability for deployment.
    selection = [dict(section="Jeol Optics Presets", path="smicroedspec.sopticspreset_visualmode")]
    result = switcher.apply_profile(a, b, selection)
    selected = switcher.project(b, selection).entries()
    assert selected
    assert all(result.entries()[key] == value for key, value in selected.items())
    previous_selected = switcher.project(a, selection).entries()
    assert all(result.entries()[key] == value for key, value in a.entries().items() if key not in previous_selected)
    assert switcher.project(result, selection).entries() == selected
