"""Profile projection and recoverable INI switching, independent of Tk."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import uuid

from cap_tools.ini_wrangler import DocumentDiff, IniDocument, WranglerError, _insert, _tokens, dumps_ini, loads_ini, diff_documents
from cap_tools.ini_metadata import SECTION, read_metadata, update_metadata, timestamp
from cap_tools.ini_storage import atomic_write
from cap_tools import ini_wrangler_view_model as vm

DEFAULT_DIRECTORY = Path(r"C:\Xcalibur\CrysAlisINI\config_switcher")
# Exact selection from preset_switcher/switcher.json, captured 2026-11-30.
DEFAULT_SECTIONS = (
    "Camera Calib", "Jeol Calibration Beam Shift Real Space",
    "Jeol Calibration Focused Beam CL3", "Jeol Calibration Gun Shift Real Space",
    "Jeol Calibration PLA Real Space", "Jeol Calibration Tables",
    "Jeol Calibration Tables Aperture", "Jeol Calibration Tables PLA", "Jeol Optics Presets",
)


class ConfigurationExists(WranglerError):
    """Saving by name would replace an existing configuration."""


def normalize_selection(selection):
    result = []
    for item in selection:
        section, path = item["section"], item.get("path", "")
        if not isinstance(section, str) or not section.strip() or any(c in section for c in "[]\r\n"):
            raise WranglerError("Invalid selection section")
        if section == SECTION:
            raise WranglerError("External Use cannot be selected for switching")
        tokens = tuple(_tokens(path)) if path else ()
        result.append((section, tokens, path))
    selected = []
    for section, tokens, path in sorted(result, key=lambda x: (len(x[1]), x[0], x[2])):
        if not any(s == section and tokens[:len(t)] == t for s, t, _ in selected):
            selected.append((section, tokens, path))
    return [{"section": s, "path": p} for s, _, p in sorted(selected, key=lambda x: (x[0], x[2]))]


def selection_digest(selection):
    return hashlib.sha256(json.dumps(normalize_selection(selection), sort_keys=True).encode()).hexdigest()


def project(document, selection):
    selectors = [(i["section"], tuple(_tokens(i["path"])) if i["path"] else ())
                 for i in normalize_selection(selection)]
    result = IniDocument({section: {} for section, tokens in selectors
                          if not tokens and section in document.sections})
    for (section, path), value in document.entries().items():
        tokens = tuple(_tokens(path))
        if any(section == s and tokens[:len(t)] == t for s, t in selectors):
            _insert(result.sections.setdefault(section, {}), path, value)
    dumps_ini(result)
    return result


def apply_profile(current, incoming, selection):
    """Restore selected settings exactly, preserving everything outside selection."""
    selection = normalize_selection(selection)
    entries = current.entries()
    for key in project(current, selection).entries():
        del entries[key]
    replacement = project(incoming, selection)
    entries.update(replacement.entries())
    whole_sections = {item["section"] for item in selection if not item["path"]}
    sections = (current.sections.keys() - whole_sections) | replacement.sections.keys()
    result = IniDocument({s: {} for s in sorted(sections)})
    for (section, path), value in sorted(entries.items()):
        _insert(result.sections.setdefault(section, {}), path, value)
    # Shapes must be representable; never partially mutate an input document.
    return loads_ini(dumps_ini(result))


@dataclass(frozen=True)
class SwitchPreview:
    outgoing: str
    incoming: str
    expected: dict[Path, bytes]
    capture_text: str
    result_text: str
    diff: DocumentDiff


class Workspace:
    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        self.path = self.directory / "switcher.json"
        self.manifest = json.loads(self.path.read_text(encoding="utf-8"))
        m = self.manifest
        if m.get("format_version") != 1 or not m.get("instrument_id") or not m.get("instrument_name"):
            raise WranglerError("Invalid switcher workspace")
        self.selection = normalize_selection(m["selection"])
        if not isinstance(m["profiles"], dict):
            raise WranglerError("Profiles must be an object")
        paths = [self.profile_path(profile_id) for profile_id in m["profiles"]]
        if len(set(paths)) != len(paths):
            raise WranglerError("Profiles must use distinct files")

    @classmethod
    def create(cls, directory, instrument_name="Instrument", instrument_id=None):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        name = instrument_name.strip()
        if not name:
            raise WranglerError("An instrument name is required")
        manifest = dict(format_version=1, instrument_id=instrument_id or uuid.uuid4().hex,
                        instrument_name=name,
                        selection=[dict(section=s, path="") for s in DEFAULT_SECTIONS], profiles={})
        atomic_write(directory / "switcher.json", json.dumps(manifest, indent=2))
        return cls(directory)

    def profile_path(self, profile_id):
        if not isinstance(profile_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", profile_id):
            raise WranglerError("Profile IDs must contain only letters, digits, underscores, or hyphens")
        if profile_id not in self.manifest["profiles"]:
            raise WranglerError("Unknown profile")
        path = (self.directory / self.manifest["profiles"][profile_id]).resolve()
        if not path.is_relative_to(self.directory) or path == self.path or path.suffix.lower() != ".ini":
            raise WranglerError("Profile path must be an INI within the workspace")
        if vm.is_active_ini(path):
            raise WranglerError("A profile must not be the active instrument INI")
        return path

    def save_manifest(self):
        atomic_write(self.path, json.dumps(self.manifest, indent=2, ensure_ascii=False), overwrite=True)

    def set_selection(self, selection):
        selection = normalize_selection(selection)
        if not selection:
            raise WranglerError("Select at least one setting")
        old = [(i["section"], tuple(_tokens(i["path"])) if i["path"] else ()) for i in self.selection]
        narrower = all(any(i["section"] == s and (tuple(_tokens(i["path"])) if i["path"] else ())[:len(t)] == t
                           for s, t in old) for i in selection)
        if narrower and selection != self.selection:
            old_digest = selection_digest(self.selection)
            for config_id in self.manifest["profiles"]:
                doc = self.read_profile(config_id)
                if read_metadata(doc).get("selection_digest") == old_digest:
                    projected = project(doc, selection)
                    projected.sections[SECTION] = doc.sections[SECTION]
                    projected = update_metadata(projected, selection_digest=selection_digest(selection), saved_at=timestamp())
                    self.archive(config_id)
                    atomic_write(self.profile_path(config_id), dumps_ini(projected), overwrite=True)
        self.selection = selection
        self.manifest["selection"] = self.selection
        self.save_manifest()

    def named_configuration(self, name):
        matches = [p for p in self.manifest["profiles"]
                   if read_metadata(self.read_profile(p)).get("profile_name", "").strip().casefold() == name.strip().casefold()]
        if len(matches) > 1:
            raise WranglerError("Several saved configurations have this name. Rename them in Instrument setup first.")
        return matches[0] if matches else None

    def save_configuration(self, source, name, voltage="", notes="", *, overwrite=False):
        existing = self.named_configuration(name)
        if existing and not overwrite:
            raise ConfigurationExists(f"A saved configuration named {name.strip()!r} already exists")
        return self.import_profile(source, name, voltage, existing, notes)

    def edit_configuration_details(self, config_id, *, profile_name, voltage_kv="", profile_notes=""):
        if not profile_name.strip():
            raise WranglerError("A configuration name is required")
        collision = self.named_configuration(profile_name)
        if collision and collision != config_id:
            raise ConfigurationExists("Another saved configuration already has this name")
        doc = update_metadata(self.read_profile(config_id), profile_name=profile_name.strip(),
                              voltage_kv=voltage_kv, profile_notes=profile_notes, saved_at=timestamp())
        self.archive(config_id)
        atomic_write(self.profile_path(config_id), dumps_ini(doc), overwrite=True)

    def current_metadata_from(self, document, config_id):
        """Identify current settings by copying details only, never alignment values."""
        meta = read_metadata(self.read_profile(config_id))
        return update_metadata(document, profile_id=config_id, profile_name=meta["profile_name"],
            voltage_kv=meta.get("voltage_kv", ""), profile_notes=meta.get("profile_notes", ""),
            captured_at=meta.get("captured_at", ""), instrument_name=self.manifest["instrument_name"],
            instrument_id=self.manifest["instrument_id"])

    def read_profile(self, profile_id):
        return vm.load_document(self.profile_path(profile_id))

    def archive(self, profile_id):
        path = self.profile_path(profile_id)
        if path.exists():
            folder = self.directory / "history"
            folder.mkdir(exist_ok=True)
            # Exclusive, immutable previous versions, including imported metadata.
            data = path.read_bytes()
            with (folder / f"{profile_id}-{uuid.uuid4().hex}.ini").open("xb") as stream:
                stream.write(data)

    def import_profile(self, source, name, voltage="", profile_id=None, notes=None):
        if not self.selection:
            raise WranglerError("Choose the switchable settings before creating saved configurations")
        if not name.strip():
            raise WranglerError("A configuration name is required")
        profile_id = profile_id or uuid.uuid4().hex
        if profile_id not in self.manifest["profiles"]:
            # Generated filenames do not depend on operator-supplied labels or IDs.
            self.manifest["profiles"][profile_id] = f"profile-{uuid.uuid4().hex}.ini"
        source_meta = read_metadata(source)
        profile = update_metadata(project(source, self.selection),
            instrument_id=self.manifest["instrument_id"], instrument_name=self.manifest["instrument_name"],
            profile_id=profile_id, profile_name=name.strip(), voltage_kv=voltage,
            profile_notes=source_meta.get("profile_notes", "") if notes is None else notes,
            captured_at=timestamp(), selection_digest=selection_digest(self.selection))
        self.archive(profile_id)
        atomic_write(self.profile_path(profile_id), dumps_ini(profile), overwrite=True)
        self.save_manifest()
        return profile_id

    def preview(self, incoming):
        # Refresh the manifest instead of trusting a long-lived UI instance.
        fresh = Workspace(self.directory)
        self.manifest, self.selection = fresh.manifest, fresh.selection
        if not self.selection:
            raise WranglerError("Choose switchable settings first")
        vm.require_cap_online_closed()
        active = vm.ACTIVE_INI_PATH
        paths = [self.path, active, *(self.profile_path(p) for p in self.manifest["profiles"])]
        expected = {p: p.read_bytes() for p in paths}
        current = loads_ini(expected[active].decode("utf-8-sig"))
        metadata = read_metadata(current)
        known = metadata.get("profile_id")
        if known not in self.manifest["profiles"]:
            raise WranglerError("Current configuration is unknown. In Instrument setup, open Current INI details "
                                "and copy metadata from the matching saved configuration before applying.")
        outgoing = known
        if outgoing == incoming:
            raise WranglerError("Choose a different incoming profile")
        self.profile_path(outgoing)
        self.profile_path(incoming)
        profiles = {p: loads_ini(expected[self.profile_path(p)].decode("utf-8-sig"))
                    for p in self.manifest["profiles"]}
        digest = selection_digest(self.selection)
        for p, doc in profiles.items():
            meta = read_metadata(doc)
            if meta.get("selection_digest") != digest or meta.get("profile_id") != p:
                raise WranglerError("Selection changed: recreate each affected saved configuration in Instrument setup")
        old_meta, new_meta = read_metadata(profiles[outgoing]), read_metadata(profiles[incoming])
        stamp = timestamp()
        capture = update_metadata(project(current, self.selection),
            instrument_id=self.manifest["instrument_id"], instrument_name=self.manifest["instrument_name"],
            profile_id=outgoing, profile_name=metadata.get("profile_name", old_meta["profile_name"]),
            voltage_kv=metadata.get("voltage_kv", old_meta.get("voltage_kv", "")),
            profile_notes=metadata.get("profile_notes", old_meta.get("profile_notes", "")),
            captured_at=stamp, saved_at=stamp, applied_at=metadata.get("applied_at", ""), selection_digest=digest)
        result = update_metadata(apply_profile(current, profiles[incoming], self.selection),
            instrument_id=self.manifest["instrument_id"], instrument_name=self.manifest["instrument_name"],
            profile_id=incoming, profile_name=new_meta["profile_name"], voltage_kv=new_meta.get("voltage_kv", ""),
            profile_notes=new_meta.get("profile_notes", ""), captured_at=new_meta["captured_at"],
            applied_at=stamp, saved_at=stamp, selection_digest=digest)
        return SwitchPreview(outgoing, incoming, expected, dumps_ini(capture), dumps_ini(result),
                             diff_documents(current, result))

    def apply(self, preview):
        expected = dict(preview.expected)

        def check():
            for path, data in expected.items():
                if path.read_bytes() != data:
                    raise WranglerError(f"Preview is stale: {path.name} changed. Preview again.")
        check()
        vm.require_cap_online_closed()
        outgoing = self.profile_path(preview.outgoing)
        self.archive(preview.outgoing)
        check()
        atomic_write(outgoing, preview.capture_text, overwrite=True)
        if outgoing.read_bytes() != preview.capture_text.encode("utf-8"):
            raise WranglerError("Outgoing capture verification failed; active INI was not changed")
        expected[outgoing] = preview.capture_text.encode("utf-8")
        try:
            return vm.guarded_save(vm.ACTIVE_INI_PATH, preview.result_text, confirm_active=True,
                                   expected_bytes=expected[vm.ACTIVE_INI_PATH], before_write=check)
        except (OSError, ValueError) as exc:
            raise WranglerError(f"Switch failed. Outgoing capture retained at {outgoing}. {exc}") from exc
