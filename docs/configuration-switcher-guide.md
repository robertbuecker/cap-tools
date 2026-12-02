# Configuration Switcher user guide

Configuration Switcher saves and restores the instrument settings that belong to
named configurations such as **120 kV** and **200 kV**. Before leaving the current
configuration, it saves the latest alignment values. Unselected settings stay as
they are. Selected entries missing from the configuration being applied are removed.

## Everyday use

The main screen contains the **current configuration**, a **Configuration to
apply** selector, **Apply**, and **Instrument setup**.

1. Close CrysAlisPro Online. Change hardware voltage separately according to the
   instrument's operating procedure; this application changes INI settings only.
2. Check the current configuration name and select the configuration you need.
3. Click **Apply**. A confirmation window compares the current INI with the
   proposed result, including entries that will be removed. Configuration details
   use readable labels; internal IDs and automatic bookkeeping are kept out of
   the setting list.
4. Review the comparison and click **Apply** in that window, or **Cancel**.

The main screen updates the current name after successful application. There is
no separate preview or save step. The application rereads the files periodically
and checks them again when applying. Changes after confirmation was prepared
invalidate the comparison and require a new review.

If the current configuration is unknown, **Apply is disabled**. Qualified service
personnel must identify it in **Instrument setup > Current INI details** as
described below. The application does not infer identity from voltage or similar
alignment values.

## Current INI and saved configurations

| Term | Meaning |
| --- | --- |
| Current INI | The full CAP configuration at `C:\Xcalibur\CrysAlisINI\CrysAlisMicroEDConfig_ver3.ini`. This is the file changed when applying. |
| Saved configuration | A named set of the selected settings, with voltage and configuration notes. It is stored in a compact INI file, internally called a profile. |
| Reference INI | An existing INI opened in setup as a source of values. Opening it does not activate it or create a saved configuration. |
| Configuration folder | The folder holding saved configurations, switching rules, and previous versions. Internally it is called a workspace. |

A saved configuration contains only the selected settings. **Do not copy its
compact INI over the full CAP INI.** The application restores its selected values
into the full current file while preserving everything outside the selection.

For example, switching from 120 kV to 200 kV first captures the latest 120 kV
alignments. It then restores the saved 200 kV settings. An alignment present only
at 120 kV is removed if it lies within the selection; switching back restores it
from the capture. Unselected display and autocentering settings remain current.

## Instrument setup

**Instrument setup** displays a warning that setup should be performed by
qualified service personnel only. Cancel leaves setup closed. The warning also
appears when setup opens automatically on first use. It is a service warning,
not a Windows administrator login.

All configuration creation, settings selection, instrument naming, and metadata
editing are inside setup. The instrument name is descriptive bookkeeping. Applying
a configuration silently writes the local setup's instrument name and legacy
instrument identifier into its metadata; different instrument labels do not block
application.

### First use on an instrument

1. Start the application. If its configuration folder does not exist, approve
   creating it. If `switcher.json` is missing, the application opens the protected
   setup workflow. It also reopens setup if an interrupted first run left records
   with no saved configurations.
2. Review the preselected switching sections. They reproduce exactly the selection
   from the existing `preset_switcher\switcher.json` captured during development:
   **Camera Calib**, **Jeol Calibration Beam Shift Real Space**, **Jeol Calibration
   Focused Beam CL3**, **Jeol Calibration Gun Shift Real Space**, **Jeol Calibration
   PLA Real Space**, **Jeol Calibration Tables**, **Jeol Calibration Tables
   Aperture**, **Jeol Calibration Tables PLA**, and **Jeol Optics Presets**.
   Each is selected as a whole section. The old file is not read at startup.
3. Adjust the selection if necessary and click **Save selection**. A selected
   parent includes its entire subtree. Uncheck a parent before choosing individual
   descendants. Enter and save the descriptive instrument name if desired.
4. Click **Create from current INI**. Enter a configuration name, voltage, and
   notes. This saves the selected values already on the instrument; no reference
   file is required. It does not change the current INI or identify it automatically.
5. Open **Current INI details**, select that saved configuration, and click
   **Copy metadata from configuration**. Review the details, click **Apply**, and
   confirm the active-INI save. This establishes identity without applying alignment
   values.
6. Add other configurations from suitable reference files as described below.
   Close setup to return to the operator screen.

Only choose the configuration that actually represents the current instrument
settings when copying metadata. The action records your identification; it does
not verify hardware state or compare alignment values.

### Create a configuration from a reference INI

Click **Open reference INIs**, choose one or more full reference files, and select
the desired file under **Reference INI**. Click **Create from reference INI** and
enter the configuration's name, voltage, and notes. Only selected settings are
copied into the saved configuration. The reference file and current INI are unchanged.

References are read-only snapshots loaded into this setup window. They are not
automatically copied into the configuration folder or linked for future updates.
If a reference changes, open it again. The current INI may always be used directly
through **Create from current INI**.

### Reuse an existing name to replace saved settings

There is no Refresh action. If the name being created already exists, the
application asks whether to **overwrite** that saved configuration. Names are
compared without regard to surrounding spaces or capitalization. Declining leaves
the saved configuration untouched. Confirming archives its previous version and
replaces its selected settings and details, preserving its internal identity.

Use replacement deliberately: values in an old reference file may be older than
alignments captured during operation. Routine alignment changes require no manual
replacement; they are captured automatically when applying another configuration.

To edit only a saved configuration's name, voltage, or notes, select it under
**Saved configuration** and click **Edit details**. This preserves its alignments
and does not require a reference file. If it is the configuration currently in use,
this opens **Current INI details** instead, so its edits remain with the live
settings and are captured together when applying another configuration.

### Change which settings switch together

Double-click tree rows or press Space to change the selection, then **Save
selection**. Whole sections, subtrees, array elements, and individual values can
be selected. `[External Use]` is handled separately and cannot be selected.

Narrowing the selection automatically retains only the remaining selected values
in compatible saved configurations and archives their previous versions. Expanding
it requires recreating affected saved configurations from suitable INIs using their
existing names. Applying remains blocked until their selections match. Do not fill
all configurations from the current INI: it contains only the current alignments.

## Current INI details and notes

This editor is inside **Instrument setup** and always edits bookkeeping in the
full current CAP INI. Its **Apply** button opens the active-file save comparison;
the file changes only after that save is confirmed. Canceling the comparison
leaves the INI unchanged. CAP Online must be closed for the write.

**Copy metadata from configuration** fills configuration name, voltage, notes,
and internal identity from the chosen saved configuration. It copies no alignment
values. This is the first-use way to identify the current configuration and enable
normal application. Internal IDs are managed by the application rather than edited
as ordinary text.

| Detail | Where it belongs |
| --- | --- |
| Instrument name | Saved in Instrument setup and written silently when applying configurations. It has no auditing or cross-instrument gating role. |
| Configuration name and voltage | Describe the current configuration. Editing them does not change hardware voltage or alignment values. |
| Configuration notes | Travel with the configuration and are captured when switching away. Incoming configuration notes replace them when applying. |
| Instrument notes | Stay in the current INI across configuration changes. Full INI backups include them. |
| Captured at | Time recorded for saving the selected configuration values. After applying, it refers to the incoming saved configuration's capture. |
| Applied at | Time recorded for applying a configuration. Copying metadata or saving notes alone does not claim a hardware or alignment change. |
| Saved at | The tool-save timestamp. CAP's own edits do not automatically update it. |

Metadata uses `cap_tools` entries in `[External Use]`. Other entries in that
section are preserved. Notes support multiple lines and Unicode.

In general **INI Wrangler**, **Metadata** continues to edit whichever document
is open as **Current**, with Undo/Redo and a separate **Save**. Wrangler remains
a general editor; it is not restricted to this switcher's single-instrument workflow.

## Storage and recovery

The default configuration folder is:

```text
C:\Xcalibur\CrysAlisINI\config_switcher
    switcher.json
    profile-<generated name>.ini
    history\
        <previous configuration versions>.ini
```

`switcher.json` stores the descriptive instrument name, legacy internal ID,
switching selection, and configuration file mappings. Compact INIs contain selected
values and metadata. `history` contains previous versions archived before capture,
replacement, or supported selection changes. Back up the whole folder together.

The full active INI is backed up before application or metadata saves under
`C:\Xcalibur\CrysAlisINI\MicroED_ini_backup`. These full backups are separate
from the saved configurations and include unselected values and instrument notes.

If application fails after capture, the current configuration's latest capture
may already have been saved. Keep the reported files and backups and inspect any
verification error before retrying. A stale comparison requires a new Apply review.
Restoring a full backup is a separate recovery operation that also restores the
unselected settings from that backup.

## Launching and permissions

Launch the packaged `configuration_switcher.exe`, or run from source with
`python configuration_switcher.py` or
`python -m cap_tools.configuration_switcher_gui`. To use another configuration
folder, supply it on the command line:

```powershell
python -m cap_tools.configuration_switcher_gui "D:\Instrument records\config_switcher"
configuration_switcher.exe "D:\Instrument records\config_switcher"
```

There is no folder chooser in the application. Existing configuration folders
remain readable. The application does not request Windows administrator elevation;
the operator account needs permission to write the configuration folder, replace
the active INI, and create temporary files and backups beside it. Provision those
permissions when the instrument is set up.
