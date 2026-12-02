# Configuration Switcher operator workflow

The operator interface exposes the current configuration, a target selector,
**Apply**, and the protected **Instrument setup** entry. The comparison appears
inside the Apply confirmation window. Configuration creation and all metadata
editing are part of setup. See the [user guide](configuration-switcher-guide.md)
for the complete operating procedure.

## Terms used in the interface

| Earlier term or action | Current interface |
| --- | --- |
| Workspace | Fixed configuration folder; override only by command line. |
| Profile | Saved configuration. The internal file format remains compatible. |
| Import new profile | Create from current INI, or Create from reference INI. |
| Refresh profile | Create using an existing name, with explicit overwrite confirmation. |
| Outgoing selection | Current configuration is determined from metadata; unknown identity blocks Apply. |
| Main-screen preview | Apply opens a comparison and confirmation dialog. |
| Active metadata | Current INI details, inside Instrument setup. |

## Service setup and first use

Entering setup requires acknowledging that it should be performed by qualified
service personnel only. This is a warning, not an account or password system.
The same warning protects automatic setup on first startup.

The default folder is `C:\Xcalibur\CrysAlisINI\config_switcher`. Startup asks
before creating a missing folder, then enters setup if `switcher.json` is absent.
The initial selection is the exact nine-section selection captured from
`preset_switcher\switcher.json` on 2026-11-30; startup does not read or modify
the old directory.

An initial saved configuration can be created directly from the active INI's
selected settings and entered metadata. A separate metadata-only copy identifies
the current INI as that configuration. This avoids applying alignment values just
to establish identity. Unknown identity blocks application in the service as well
as disabling the main-screen button.

Instrument naming is descriptive. It is managed in setup and silently written
when applying configurations. Different names or legacy instrument IDs do not
block switching. Configuration IDs still associate current settings with their
saved record so the application knows where to capture alignment edits.

## Configuration management

Creation from a current or reference INI uses the same naming and overwrite
workflow. A matching name triggers a warning before replacement; matching ignores
case and surrounding spaces. Replacement archives the previous record and keeps
its configuration ID. Reference files are read-only inputs, with no automatic
resynchronization that could overwrite newer captured alignments.

Saved names, voltages, and notes can be edited without loading a reference INI or
replacing alignment values. Narrowing the switching selection updates compatible
saved records automatically, with history copies. Expanding the selection still
requires suitable values for each affected configuration.

## Preserved behavior

Application captures the current configuration before restoring the selected
settings exactly. Missing selected entries are removed; unselected values and
instrument notes remain. CAP Online checks, comparisons that reject changed
inputs, full INI backups, atomic replacement, and readback verification remain in
effect. General INI Wrangler keeps its broader editing workflow.

## Validation

The focused tests exercise exact restoration, metadata-only identification,
descriptive instrument labels, duplicate-name replacement, saved-detail edits,
selection changes, and preservation of recovery files. The GUI smoke workflow
uses temporary instrument files to check the compact screen, service warning,
first startup, current-INI creation, overwrite refusal and acceptance, metadata
identification, confirmation cancellation, actual application, and control bounds.
