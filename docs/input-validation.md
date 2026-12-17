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
