# Input keyword validation — 2026-10-12

Version 0.8.0 fixes DOS smearing selection, tetrahedron mesh validation,
numeric precision, title delimiters and conflicting additional INCAR tags.
Imports in the plugin entry point, dialog and writer are at module scope.

## Official references

- [ISMEAR](https://vasp.at/wiki/ISMEAR): Gaussian 0, MP 1, Fermi -1,
  tetrahedron -5; tetrahedron methods use a Gamma-centred mesh.
- [Smearing technique](https://vasp.at/wiki/Smearing_technique): tetrahedron
  interpolation requires at least four k-points. DOS keeps the user's selected
  smearing rather than forcing tetrahedron for an isolated molecule.
- [INCAR format](https://vasp.at/wiki/INCAR): semicolon-separated assignments,
  comments, backslash continuations, quoted multiline values and nested tags.
  Additional outer assignments replace generated tags without duplicates;
  repeated additional outer tags and unclosed quotes/braces are rejected.
- [GGA](https://vasp.at/wiki/GGA): PE, PS, RP and CA are valid existing mappings.

The tests exercise text generation, additional-tag parsing, invalid input
rejection, real Qt preview recovery and saving. The four-point check is a
necessary minimum, not a proof that a mesh is converged or suitable for a
particular structure. No VASP executable or licensed POTCAR data is available
in this environment, so these checks do not validate a calculation in VASP.

## Run types and workflows — 2026-12-18

Version 0.14.0 adds the run types below. Their tags were compared with inputs
that ran with VASP 6.5.1 (the VASP Result Analyzer's `tests/sample_outputs`):
built from each run's own POSCAR, the generated INCAR agrees on every tag the
generator decides for si_relax, si_vcrelax, h2o_d3_relax, fe_scf,
fe_noncolin_scf, au_soc_scf, si_hse_scf, si_bands, si_md, si_md_nve,
si_phonon_fd, sic_phonon_gamma, sio2_quartz_dfpt, si_optics, nh3_dimer and
nh3_irc. Two differences are choices rather than errors: o2_spinflip set
ISYM = 0 by hand, and fe_dos ran its DOS from CHGCAR, which the workflow's DOS
step does while the single DOS task stays self-consistent.

- [LSORBIT](https://vasp.at/wiki/LSORBIT) / [LNONCOLLINEAR](https://vasp.at/wiki/LNONCOLLINEAR):
  MAGMOM has three components per atom; GGA_COMPAT = .FALSE.; vasp_ncl.
- [LDAUTYPE](https://vasp.at/wiki/LDAUTYPE) = 2 (Dudarev; only U - J matters),
  [LDAUL](https://vasp.at/wiki/LDAUL) = -1 switches a species off;
  [LMAXMIX](https://vasp.at/wiki/LMAXMIX) 4 (d) / 6 (f) for DFT+U, noncollinear
  runs and ICHARG = 11, and set in the SCF that writes CHGCAR.
- [Hybrid band structures](https://vasp.at/wiki/Band-structure_calculation_using_hybrid_functionals):
  never ICHARG = 11; the path is added at zero weight after the SCF mesh
  (IBZKPT in the workflow).
- [IDIPOL](https://vasp.at/wiki/IDIPOL) / [DIPOL](https://vasp.at/wiki/DIPOL):
  DIPOL is the atoms' centre, averaged around each periodic axis.
- [NpT ensemble](https://vasp.at/wiki/NpT_ensemble): MDALGO = 3, ISIF = 3,
  LANGEVIN_GAMMA per species and LANGEVIN_GAMMA_L both set, PMASS.
- [MDALGO](https://vasp.at/wiki/MDALGO): NVE as MDALGO = 1 with ANDERSEN_PROB = 0.
- [Nudged elastic bands](https://vasp.at/wiki/Nudged_elastic_bands) /
  [IMAGES](https://vasp.at/wiki/IMAGES): folders 00 .. N+1, INCAR, KPOINTS and
  POTCAR in the parent, MPI processes a multiple of IMAGES; no VTST tags.

The generated run scripts are executed in the tests with a stub in place of
VASP, which checks the step folders and the files handed between them, not
VASP itself. POTCAR tests use synthetic headers; no licensed data is used.

## Corrections after a check against the documentation — 2026-12-22

Read on the VASP wiki and in answers of VASP staff in its forum; nothing here
was run in VASP.

- Phonon runs: no NCORE ([forum](https://vasp.at/forum/viewtopic.php?p=29792): not
  supported with IBRION = 5 or 6, nor with LEPSILON) and LREAL = .FALSE.
- [Meta-GGA bands](https://vasp.at/wiki/Band-structure_calculation_using_meta-GGA_functionals)
  follow the hybrid recipe: no ICHARG = 11, the path at zero weight.
  [DFPT](https://vasp.at/wiki/Phonons_from_density-functional-perturbation_theory)
  is refused with a hybrid or meta-GGA.
- [DFT-D3](https://vasp.at/wiki/DFT-D3): VASP holds parameters for PBE, RPBE,
  PBEsol, PBE0 and SCAN; those of HSE06
  ([BJ](https://vasp.at/forum/viewtopic.php?p=25741),
  [zero damping](https://vasp.at/forum/viewtopic.php?p=26467)) and r2SCAN
  ([BJ](https://vasp.at/forum/viewtopic.php?p=33726)) are written. Other pairs warn.
- [LASPH](https://vasp.at/wiki/LASPH) = .TRUE. for DFT+U, hybrids and noncollinear
  runs (the sample runs of these kinds had it off); [ISYM](https://vasp.at/wiki/ISYM) is left to VASP (3) for hybrids;
  LORBIT = 11 for spin runs other than MD, as in fe_scf and au_soc_scf.
- [LMAXMIX](https://vasp.at/wiki/LMAXMIX) counts every species for ICHARG = 11 and
  noncollinear runs, and only those with a U for an SCF.
- [LDIPOL](https://vasp.at/wiki/LDIPOL) is left out for a charged cell that is not
  cubic; [IDIPOL](https://vasp.at/wiki/IDIPOL) and DIPOL keep the energy correction,
  whose quadrupole part is
  [right for cubic cells only](https://vasp.at/wiki/Electrostatic_corrections).
- [Tetrahedron method](https://vasp.at/wiki/Smearing_technique): refused with a
  zero-weight path; warnings for forces in metals, for hybrids from scratch, and
  when the lattice symmetry can leave fewer than four k-points (up to 10x10x10).
- [Recommended potentials](https://vasp.at/wiki/Choosing_pseudopotentials): the
  table of potpaw.64, H to Cm.
- Machine-learned force fields: VASP 6.5.1 stops ML_MODE = train with ISIF = 0, the
  default of an MD run, so ISIF = 2 is written with ML_LMLFF.
- A GW algorithm typed in the additional tags: no NCORE
  ([forum](https://vasp.at/forum/viewtopic.php?p=26204)), and no NELM, which counts the
  GW iterations [up to VASP 6.2](https://vasp.at/wiki/Practical_guide_to_GW_calculations).
  ISYM is left to VASP (3), as for hybrids. CHI and ACFDT/RPA runs get no NCORE either.
