"""CAP-preserved bookkeeping shared by Wrangler and Configuration Switcher."""

from copy import deepcopy
from datetime import datetime
import json
import math

from cap_tools.ini_wrangler import IniDocument, WranglerError, dumps_ini

SECTION = "External Use"
NAMESPACE = "cap_tools"
FIELDS = ("instrument_id", "instrument_name", "profile_id", "profile_name", "voltage_kv",
          "captured_at", "applied_at", "saved_at", "instrument_notes", "profile_notes", "selection_digest")
EDITABLE = ("instrument_id", "instrument_name", "profile_name", "voltage_kv",
            "instrument_notes", "profile_notes")


def timestamp():
    return datetime.now().astimezone().isoformat(timespec="microseconds")


def read_metadata(document):
    raw = document.sections.get(SECTION, {}).get(NAMESPACE, {})
    if not isinstance(raw, dict):
        raise WranglerError("External Use/cap_tools is reserved for tool metadata")
    result = {}
    for field in ("schema_version", *FIELDS):
        value = raw.get("c" + field)
        if value is not None:
            try:
                result[field] = json.loads(value)
            except (ValueError, TypeError) as exc:
                raise WranglerError(f"Invalid metadata field: {field}") from exc
    if result and result.get("schema_version") != 1:
        raise WranglerError("Unsupported cap_tools metadata schema")
    for field, value in result.items():
        if field not in ("schema_version", "voltage_kv") and not isinstance(value, str):
            raise WranglerError(f"Metadata {field} must be text")
    voltage = result.get("voltage_kv", "")
    if voltage != "" and (type(voltage) not in (int, float) or not math.isfinite(voltage) or voltage <= 0):
        raise WranglerError("Voltage must be a positive number in kV, or blank")
    return result


def update_metadata(document: IniDocument, **values):
    unknown = values.keys() - set(FIELDS)
    if unknown:
        raise WranglerError(f"Unknown metadata fields: {sorted(unknown)}")
    read_metadata(document)
    result = deepcopy(document)
    raw = result.sections.setdefault(SECTION, {}).setdefault(NAMESPACE, {})
    for key, value in {"schema_version": 1, **values}.items():
        raw["c" + key] = json.dumps(value, ensure_ascii=False, allow_nan=False)
    read_metadata(result)
    dumps_ini(result)
    return result


def stamp_saved(document, stamp=None):
    return update_metadata(document, saved_at=stamp or timestamp()) if read_metadata(document) else document
