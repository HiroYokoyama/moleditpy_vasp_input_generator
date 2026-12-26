# CLAUDE.md

Guidance for Claude Code working in this repository.

## What this is

`moleditpy_vasp_input_generator` — a MoleditPy plugin that writes POSCAR,
INCAR, KPOINTS and a POTCAR assembly note from the molecule open in the editor,
a CIF file, or the CIF Viewer panel. Entry point
`vasp_input_generator/__init__.py`, dialog in `main_dialog.py`, all text
generation in `writer.py` (POTCAR naming in `potentials.py`).

Other modules: `kpath.py` (Setyawan–Curtarolo high-symmetry paths for
line-mode KPOINTS), `modes.py` (second structures and vibrational modes that
seed dimer, IRC and NEB runs, written as the POSCAR velocity block),
`workflow.py` (multi-step workflows and NEB bands: every input written flat
beside one run script) and `cluster_link.py` (optional hand-off to the Job Manager plugin, found through the
host's plugin list rather than imported; without it the button is not shown).

## Shared modules — do NOT edit them here

`cell_model.py`, `elements.py`, `cell_preview.py`, `structure_panel.py` in
`vasp_input_generator/` are **not committed to this repo**. They are
materialized at test/build time from the `_periodic_shared` git submodule,
which pins one commit of
[`moleditpy-periodic-shared`](https://github.com/HiroYokoyama/moleditpy-periodic-shared).
A plugin is installed as a self-contained folder and cannot import from
another plugin, so CI (and local dev) flattens the submodule's files into the
package directory before anything runs:

```bash
git submodule update --init
python scripts/materialize_shared.py
```

`tests/test_shared_materialized.py` fails loudly if this step was skipped.
`.gitignore` excludes the materialized copies — editing them in place is
pointless, `materialize_shared.py` overwrites them from the submodule on the
next run.

**To pick up new shared code:**

```bash
cd _periodic_shared && git pull origin main && cd ..
git add _periodic_shared
git commit -m "chore: pull in the latest moleditpy-periodic-shared"
python scripts/materialize_shared.py
python -m pytest tests/ -v
```

Editing the shared modules themselves happens in that repository, not here —
see its own `CLAUDE.md`. Their tests live there too, written once rather than
in every consumer.

## Testing

```bash
python -m pytest tests/ -v
```

Headless; PySide6 and RDKit are stubbed where needed. `tests/test_api.py` runs
`plugin_api_checker.py` against the main app when
`../python_molecular_editor/` exists, and skips otherwise.

`.coveragerc` omits the vendored shared modules, so the coverage figure here is
this plugin's own code. The shared modules are covered in their own repository.

## Conventions

- No module-level `run()`. The host adds its own Plugins-menu entry for any
  module exposing `run`, which would duplicate the entry registered in
  `initialize()`; the dialog opens through `_open_dialog()` instead.
- Only hard dependency beyond the host is numpy. pymatgen is optional and
  imported inside a `try` (space-group expansion for CIFs with no symop loop).
- Files are written with `newline="\n"`.

## Shared release version and plugin releases

The shared repository uses one version for all modules, starting at `1.0.0`,
with tags such as `v1.0.0`. Advance the submodule to a verified release commit;
do not create module-specific tags or change materialized version declarations.
When the pin advances, bump this plugin's version: a patch bump for a pin-only
update, a minor bump when the update adds a feature to this plugin. Run the plugin suite,
commit with an attribution trailer (see "Commit attribution"), push main and
wait for CI before pushing this plugin's `v<version>` tag. Shared tests remain in the canonical repository.

## Commit attribution

End every commit message with an `Assisted-by:` or `Co-Authored-By:` trailer
that names the model which did the work, with its version, for example
`Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>` or
`Assisted-by: <model name and version>`. Name the model actually in use: never
copy a model name from an earlier commit or from an example.

## Copied maintenance scripts

See [scripts/COMMON_TOOLS.md](scripts/COMMON_TOOLS.md) for canonical ownership, pinned versions and update instructions. Common script unit tests stay in the canonical repository; retain this repository's own integration checks.
