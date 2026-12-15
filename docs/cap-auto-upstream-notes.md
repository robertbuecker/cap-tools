# cap-auto Upstream Notes

`cap-tools` now treats `cap_auto.cap_files` as the target home for CAP file parsing and CAP command-generation helpers. These notes track gaps found while moving cap-tools toward that boundary without changing the sibling `cap-auto` repository in this cleanup pass.

## Results Viewer CSV

- `cap_auto.cap_files.parse_cap_csv` returns `(experiments, cells, centrings)`. The old cap-tools helper returned an additional all-ones `weights` array for cell clustering. The clustering surface has been removed from cap-tools, so no upstream change is currently required.

## Finalization XML and Summary Parsing

- `cap_auto.cap_files.FinalizationXML` overlaps with `cap_tools.finalization.FinalizationXML`, but the active finalization viewer also needs parsing of `*_red.sum` summary tables and collection-level comparison helpers. Those viewer-specific models remain in cap-tools for now.
