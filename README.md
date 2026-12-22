# MoleditPy VASP Input Generator

[![Python CI](https://github.com/HiroYokoyama/moleditpy_vasp_input_generator/actions/workflows/test.yml/badge.svg)](https://github.com/HiroYokoyama/moleditpy_vasp_input_generator/actions/workflows/test.yml)
![Test Coverage](https://img.shields.io/badge/coverage->90%25-green)
[![GitHub tag](https://img.shields.io/github/v/tag/HiroYokoyama/moleditpy_vasp_input_generator?label=version)](https://github.com/HiroYokoyama/moleditpy_vasp_input_generator/tags)
[![GitHub Downloads](https://img.shields.io/github/downloads/HiroYokoyama/moleditpy_vasp_input_generator/total)](https://github.com/HiroYokoyama/moleditpy_vasp_input_generator/releases)

A [MoleditPy](https://github.com/HiroYokoyama/python_molecular_editor) plugin that
writes **POSCAR / INCAR / KPOINTS** for VASP from a molecule or a crystal
structure, with a live preview of every file before you save.

## What it does

- **Three structure sources**
  - the molecule currently open in MoleditPy, wrapped in an orthorhombic vacuum box
  - a `.cif` file loaded from disk (asymmetric unit expanded with the CIF's own
    symmetry operations)
  - the structure already open in the **CIF Viewer** plugin panel, copied across
    without re-reading the file
- **Supercells** — independent a/b/c repeats applied to any source
- **Vacuum per axis** — pad one axis only (the usual slab setup) instead of a
  uniform box
- Slabs are built by the separate [Slab Builder](https://github.com/HiroYokoyama/moleditpy_slab_builder) plugin,
  which writes a CIF this plugin reads back
- **Task presets** — single point, ionic relaxation, ionic + cell relaxation,
  DOS, non-SCF band structure, NVT / NVE / NPT (Langevin) molecular dynamics,
  Gamma-point phonons (finite differences or DFPT with the dielectric tensor),
  optical properties (LOPTICS), improved-dimer transition-state search, IRC and
  NEB. Dimer and IRC runs take their starting direction from an end structure
  or from the imaginary mode in a frequency run's OUTCAR
- **INCAR control** — functional (PBE / PBEsol / RPBE / LDA, HSE06 / PBE0 hybrids,
  SCAN / r2SCAN meta-GGAs; a hybrid runs with ALGO = Damped unless All is chosen), ENCUT, EDIFF/EDIFFG, smearing, dispersion
  (D2 / D3 / D3-BJ / TS, with the published D3 parameters written for HSE06 and
  r2SCAN, which VASP does not hold), PREC / ALGO / LREAL / NELM / NCORE, plus a free-text
  block for anything else
- **Spin** — collinear, noncollinear or spin-orbit coupling, with initial moments
  typed per species (or a guess); noncollinear MAGMOM is written with three
  components per atom. Spin runs write LORBIT = 11 for the moments per atom, and
  a drawn radical without spin polarisation is flagged
- **Corrections** — DFT+U (Dudarev) with per-species U values, a dipole
  correction for slabs (IDIPOL=3) or molecules (IDIPOL=4), and the net charge
  that sets NELECT. In a charged cell that is not cubic only the energy
  correction is written, because VASP stops with LDIPOL there
- **K-points** — Gamma-only, Gamma-centred or Monkhorst-Pack meshes with shifts,
  an automatic mesh from a target reciprocal-space spacing, a line-mode band path
  chosen from the cell (Setyawan-Curtarolo), or, for a hybrid or meta-GGA band structure,
  the mesh followed by the path at zero weight
- **Workflows** — relax, then SCF, then band structure and DOS, written as one
  `run_vasp.sh` that runs each step in its own directory and carries the relaxed
  structure and the SCF charge density forward. Submit it to a cluster through
  Job Manager
- **Selective dynamics** — freeze the atoms currently selected in MoleditPy, for
  the molecule in a box or in its typed-in or recorded cell (not for a CIF)
- **POTCAR** — point it at your own licensed POTCAR library and it assembles
  POTCAR in POSCAR order, checks ENCUT against ENMAX and writes NELECT from ZVAL;
  without a library it writes a ready-to-run `cat` command using the VASP
  *recommended* PAW set (no POTCAR data ships with the plugin). For Pr to Lu that
  is the `_3` potential with the 4f electrons in the core: untick the set for 4f
  magnetism or a U on 4f

- **Checks** — a warning strip flags the classic mistakes: a molecule sampled
  with a dense k-mesh, k-points across a slab's vacuum, too little vacuum,
  cut-offs that are too low, a relaxation with zero steps, a cell relaxation that
  would close the vacuum, folded bands of a cell that is not primitive, the
  tetrahedron method where VASP stops or gives poor forces, and charged cells

- **Charged systems** take their charge from the molecule (or a typed value); NELECT
  is written when the POTCAR library is set

## Install

Plugin Manager → install from the MoleditPy plugin registry, or drop the
`vasp_input_generator` folder into your MoleditPy plugins directory.

Requires `numpy` (already a MoleditPy dependency). `pymatgen` is optional and is
used only to expand a CIF Viewer structure that holds nothing but the asymmetric
unit; reading a `.cif` file directly never needs it.

## Use

**File → Export → VASP Input (POSCAR/INCAR)...**

Pick a structure source on the *Structure* tab, set up the run on *Calculation*,
*Corrections* and *K-points*, optionally chain steps on *Workflow*, check the
*Preview* tab, then **Save Files...** to write `POSCAR`, `INCAR`, `KPOINTS`,
`POTCAR` (with a library) and `POTCAR.readme` into a directory of your choice.
A workflow or NEB run writes `run_vasp.sh` with its input files: one INCAR and
KPOINTS per step for a workflow, one POSCAR per image for an NEB band.

About the run script:

- It stops at a run that fails or does not converge, because the next step would
  build on it. `ALLOW_UNCONVERGED=1 bash run_vasp.sh` goes on with a warning.
- Running it again starts every step from the files beside the script. To
  continue a relaxation, copy `01_relax/CONTCAR` to `POSCAR` first.
- An NEB run first computes the two end points as single points
  (`INCAR.endpoint`), because VASP does not and the barrier needs their energies.
  `ENDPOINTS=0 bash run_vasp.sh` skips them when their finished runs are in the
  first and the last image folder already.
- Hybrid and meta-GGA bands are self-consistent runs with the path as
  zero-weight points: their density cannot be read from the SCF with ICHARG = 11.

## Shared modules

`cell_model.py`, `elements.py`, `cell_preview.py` and `structure_panel.py` are
owned by
[`moleditpy-periodic-shared`](https://github.com/HiroYokoyama/moleditpy-periodic-shared)
and vendored into each plugin via a `_periodic_shared` git submodule. They are
**not committed directly** — `scripts/materialize_shared.py` copies them into
the package directory at test/build time. To pick up upstream changes:

```bash
cd _periodic_shared && git pull origin main && cd ..
git add _periodic_shared && git commit -m "chore: pull latest moleditpy-periodic-shared"
python scripts/materialize_shared.py
```

The CIF reader, lattice construction and symmetry de-duplication are derived from
the [MoleditPy CIF Viewer](https://github.com/HiroYokoyama/moleditpy_cif_viewer)
plugin's parser.

## Tests

```bash
python -m pytest tests/ -v
```

## Licence

GNU Lesser General Public License v3.0 — see [LICENSE](LICENSE).

## Licensing scope

First-party code in this migration is LGPL-3.0-or-later. See [LICENSE](LICENSE), [COPYING](COPYING) and [dependency/provenance terms](LICENSING.md). Third-party components and historical releases retain their own terms.
