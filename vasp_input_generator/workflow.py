"""Multi-step VASP workflows and NEB bands: every input plus one run script.

VASP reads fixed file names (INCAR, KPOINTS, POSCAR, POTCAR) from its working
directory and overwrites its outputs there, so each step of a workflow runs in
its own directory. The inputs are written flat beside the script, one INCAR
and KPOINTS per step (``INCAR.scf``, ``KPOINTS.bands``, ...), because that is
what Job Manager uploads; the script makes the step directories and copies
what each step needs into them:

    [01_relax] -> 02_scf -> [03_bands] [04_dos]

- after a relaxation, its CONTCAR is the POSCAR of every later step;
- bands and DOS read the SCF's CHGCAR (ICHARG = 11) and the bands run walks
  the line-mode path; DOS uses a denser mesh with the tetrahedron method;
- with a hybrid functional or a meta-GGA the density cannot be held fixed, so
  bands and DOS are self-consistent runs of their own (started from scratch, as
  the Si HSE06 band run this was checked against). The bands run's KPOINTS is
  rebuilt from the SCF's IBZKPT plus the path at weight 0.

Each step's outputs stay in its directory under VASP's own names, which is
what the VASP Result Analyzer reads.

An NEB band (``IMAGES``) is one VASP run over directories 00 .. N+1 with
INCAR, KPOINTS and POTCAR in the parent; the images are written as
``POSCAR.00`` ... and the script moves each into its directory. VASP does not
compute the two end points itself, so the script runs them first, as single
points with ``INCAR.endpoint``: without them the band has no barrier.
"""

from __future__ import annotations

import os
from dataclasses import replace
from typing import Dict, List, Optional

import numpy as np

from . import kpath, modes, potentials, writer
from .cell_model import Cell, looks_like_slab, sorted_by_species

OPTIMIZE_CHOICES = ("None", "Relax ions", "Relax ions + cell")
NEB_TASK = writer.NEB_TASK
SCRIPT = "run_vasp.sh"
#: INCAR tags that differ from step to step, so one typed for all of them breaks a step.
STEP_TAGS = ("ICHARG", "IBRION", "NSW", "ISIF", "LCHARG", "IMAGES")
#: INCAR tags of the band that the single points of its two ends must not have.
BAND_TAGS = ("IMAGES", "SPRING", "IBRION", "NSW", "LCLIMB", "ICHAIN", "IOPT")

WORKFLOW_DEFAULTS: Dict[str, object] = {
    "wf_optimize": "None",
    "wf_bands": False,
    "wf_dos": False,
    "wf_dos_factor": 2,
    "wf_np": 4,
    "neb_images": 5,
}


def options(settings: Optional[Dict]) -> Dict:
    merged = dict(WORKFLOW_DEFAULTS)
    merged.update({k: v for k, v in (settings or {}).items() if k in WORKFLOW_DEFAULTS})
    if merged["wf_optimize"] not in OPTIMIZE_CHOICES:
        merged["wf_optimize"] = "None"
    return merged


def is_workflow(settings: Optional[Dict]) -> bool:
    """True when more than one VASP run is asked for."""
    opts = options(settings)
    return opts["wf_optimize"] != "None" or bool(opts["wf_bands"]) or bool(opts["wf_dos"])


def is_neb(settings: Optional[Dict]) -> bool:
    return (settings or {}).get("task") == NEB_TASK


def needs_script(settings: Optional[Dict]) -> bool:
    return is_workflow(settings) or is_neb(settings)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def _mesh_mode(settings: Dict) -> str:
    """The SCF's k-point mode: the dialog's, unless that is a band path."""
    mode = settings.get("kpoint_mode", writer.KPOINT_MODES[1])
    return writer.KPOINT_MODES[1] if mode in (writer.LINE_MODE, writer.ZERO_WEIGHT) else mode


def _dos_mesh(cell: Cell, settings: Dict, factor: int) -> List[int]:
    mesh = writer._effective_mesh(cell, {**settings, "kpoint_mode": _mesh_mode(settings)})
    slab = looks_like_slab(cell)
    return [1 if slab and axis == 2 else max(1, int(v)) * max(1, int(factor)) for axis, v in enumerate(mesh)]


def _executable(settings: Dict, gamma_only: bool) -> str:
    if writer.is_noncollinear(settings):
        return "$VASP_NCL"
    return "$VASP_GAM" if gamma_only else "$VASP_STD"


def _step_settings(settings: Dict, **changes) -> Dict:
    step = dict(settings)
    step.update(changes)
    return step


def _neb_processes(opts: Dict, count: int) -> int:
    """The default number of MPI processes: the largest multiple of the images it holds."""
    return max(1, int(opts["wf_np"]) // count) * count


def _endpoint_extras(text: str) -> str:
    """The additional tags without those of the band, for the single points of its ends."""
    tags = writer._extra_tags(text)
    if not any(key in tags for key in BAND_TAGS):
        return text
    return "\n".join(f"{key} = {value}" for key, value in tags.items() if key not in BAND_TAGS)


# --------------------------------------------------------------------------
# multi-step workflow
# --------------------------------------------------------------------------


def warnings(cell: Cell, settings: Optional[Dict]) -> List[str]:
    settings = {**writer.default_settings(), **(settings or {})}
    if not needs_script(settings):
        return []
    opts = options(settings)
    notes: List[str] = []
    if is_neb(settings):
        count = max(1, int(opts["neb_images"]))
        notes.append(
            f"The NEB run uses {count} images: start it with a multiple of {count} MPI processes "
            f"(the script checks; it takes {_neb_processes(opts, count)} when neither NP nor the "
            "scheduler sets them)."
        )
        notes.append(
            "Relax both end structures first: they stay fixed, and the barrier is measured from "
            "them. The script computes their energies (INCAR.endpoint) before the band."
        )
        if not str(settings.get("mode_source") or "").strip():
            notes.append("Choose the NEB end structure (mode source) on the Calculation tab.")
        return notes
    notes.append(
        f"Workflow: the Task setting is replaced by the steps in {SCRIPT}; each step runs in "
        "its own directory."
    )
    if opts["wf_optimize"] != "None":
        # The dialog checks the SCF step's settings; add what only the relaxation gets wrong.
        # The dialog also checks the structure itself, comparing every pair of atoms; that takes
        # a second in a large cell and is skipped above 500 atoms, hence the repeated ones.
        many = replace(cell, atoms=tuple(cell.atoms) * (500 // max(1, len(cell.atoms)) + 1))
        checked = validation_settings(settings)
        known = set(writer.validate(many, checked))
        relax = {**checked, "task": opts["wf_optimize"]}
        notes += [
            f"Relaxation step: {message}"
            for message in writer.validate(many, relax)
            if message not in known
        ]
    if opts["wf_bands"]:
        cells = writer.folded_cells(cell)
        if cells > 1:
            notes.append(
                f"This cell holds {cells} primitive cells, so the bands are folded {cells} times "
                "and the k-point labels are those of this cell, not of the crystal. Tick "
                "'Reduce to the primitive cell' on the Structure tab for the usual band structure."
            )
        path = kpath.path_for(cell)
        if not path.standard:
            notes.append(
                f"No standard k path is known for this {path.lattice} cell; the generic path "
                f"{path.text(ascii=True)} is written."
            )
    if opts["wf_optimize"] != "None":
        notes.append(
            "The relaxed CONTCAR becomes the POSCAR of every later step; k paths and meshes "
            "keep the starting cell's fractional coordinates."
        )
    if (opts["wf_bands"] or opts["wf_dos"]) and writer.needs_scf_bands(settings):
        notes.append(
            "Hybrid and meta-GGA bands and DOS are self-consistent runs of their own (the density "
            "cannot be fixed), so each costs about as much as the SCF."
        )
    typed = writer._extra_tags(str(settings.get("extra_incar") or ""))
    if opts["wf_bands"] and settings["functional"] == writer.PBE0 and "HFRCUT" not in typed:
        notes.append(writer.PBE0_BANDS_NOTE + ", which every step then uses.")
    if opts["wf_dos"] and writer.is_hybrid(settings) and "ISMEAR" not in typed:
        notes.append(
            f"The hybrid DOS is written with Gaussian smearing (SIGMA = {float(settings['sigma']):g} "
            "eV broadens the peaks): the tetrahedron method tends not to converge with the algorithms "
            "used for hybrids."
        )
    return notes


def _check(cell: Cell, settings: Dict, opts: Dict) -> None:
    if opts["wf_dos"] and _mesh_mode(settings) == "Gamma-only":
        raise ValueError("A DOS needs a k-point mesh; choose a mesh on the K-points tab.")
    typed = writer._extra_tags(str(settings.get("extra_incar") or ""))
    owned = [key for key in STEP_TAGS if key in typed]
    if owned:
        raise ValueError(
            f"Remove {', '.join(owned)} from the additional INCAR tags: the workflow sets "
            f"{'it' if len(owned) == 1 else 'them'} for each step, and one value for every step "
            "would give wrong bands or DOS."
        )


def build_workflow(cell: Cell, settings: Optional[Dict] = None) -> Dict[str, str]:
    """The run script (first) and every file it uses, by name."""
    settings = {**writer.default_settings(), **(settings or {})}
    opts = options(settings)
    _check(cell, settings, opts)
    _, counts = sorted_by_species(cell)
    found, missing = writer.potcar_set(cell, settings)
    potcars = found if found and not missing else []
    own_scf = writer.needs_scf_bands(settings)
    mesh_mode = _mesh_mode(settings)
    scf_gamma = mesh_mode == "Gamma-only"

    base = _step_settings(settings, kpoint_mode=mesh_mode, mode_source="")
    steps: List[Dict] = []  # name, dir, settings, exe, note

    if opts["wf_optimize"] != "None":
        steps.append(
            {
                "name": "relax",
                "dir": "01_relax",
                "settings": _step_settings(base, task=opts["wf_optimize"], lcharg=False, lwave=False),
                "gamma": scf_gamma,
                "note": opts["wf_optimize"].lower(),
            }
        )
    steps.append(
        {
            "name": "scf",
            "dir": "02_scf",
            "settings": _step_settings(base, task="Single point (SCF)", lcharg=True),
            "gamma": scf_gamma,
            "note": "self-consistent density",
        }
    )
    points = int(settings.get("kpath_points", 40) or 40)
    if opts["wf_bands"]:
        band = _step_settings(
            base,
            task="Band structure (non-SCF)",
            kpoint_mode=writer.ZERO_WEIGHT if own_scf else writer.LINE_MODE,
            lcharg=False,
            lwave=False,
            kpath_points=points,
        )
        if own_scf:
            band["kmesh"] = list(writer._effective_mesh(cell, base))
        if writer._effective_ismear(band) < -1:
            band["smearing"] = writer.SMEARING[0]
        steps.append(
            {
                "name": "bands",
                "dir": "03_bands",
                "settings": band,
                "gamma": False,
                "note": "bands along " + kpath.path_for(cell).text(ascii=True),
            }
        )
    if opts["wf_dos"]:
        dos = _step_settings(
            base,
            task="Density of states",
            kpoint_mode="Gamma-centred mesh",
            kmesh=_dos_mesh(cell, settings, int(opts["wf_dos_factor"])),
            kshift=[0.0, 0.0, 0.0],
            # Damped minimisation (hybrids) needs a variational smearing: VASP warns
            # that it tends to fail with the tetrahedron method.
            smearing=writer.SMEARING[0] if writer.is_hybrid(settings) else writer.SMEARING[3],
            lcharg=False,
            lwave=False,
        )
        if not own_scf:
            dos["_overrides"] = [("ICHARG", 11)]
        steps.append(
            {
                "name": "dos",
                "dir": "04_dos",
                "settings": dos,
                "gamma": False,
                "note": "DOS on a {}x{}x{} mesh ({})".format(
                    *dos["kmesh"], "tetrahedron" if writer._effective_ismear(dos) < -1 else "smearing"
                ),
            }
        )

    # CHGCAR keeps only the on-site density up to the SCF's LMAXMIX, so a run
    # reading it with a higher LMAXMIX needs the SCF to have written that much.
    readers = [s["settings"] for s in steps if s["name"] in ("bands", "dos") and not own_scf]
    level = max([writer._lmaxmix({**r, "task": "Band structure (non-SCF)"}, counts) for r in readers] or [2])
    if level > 2:
        for step in steps:
            if step["name"] in ("scf", "bands", "dos"):
                step["settings"]["_overrides"] = list(step["settings"].get("_overrides") or []) + [
                    ("LMAXMIX", level)
                ]

    files: Dict[str, str] = {SCRIPT: ""}
    for step in steps:
        errors = writer.input_errors(cell, step["settings"])
        if errors:
            raise ValueError(f"{step['dir']}: " + " ".join(errors))
        files[f"INCAR.{step['name']}"] = writer.build_incar(step["settings"], counts, cell, potcars)
        files[f"KPOINTS.{step['name']}"] = writer.build_kpoints(cell, step["settings"])
    files["POSCAR"] = writer.build_poscar(cell, base)
    if potcars:
        files["POTCAR"] = potentials.assemble_potcar(potcars)
    files["POTCAR.readme"] = writer.build_potcar_notes(cell, settings, found, missing)
    files[SCRIPT] = _workflow_script(opts, steps, own_scf)
    return files


def _common_header(np_default: int, title: str, lines_after: List[str]) -> List[str]:
    return [
        "#!/bin/bash",
        f"# {title}, written by the MoleditPy VASP Input Generator.",
        *lines_after,
        "",
        "set -eu",
        'cd "$(dirname "$0")"',
        "",
        f"# MPI processes: NP if set, else the scheduler's task count, else {np_default}.",
        f"NP=${{NP:-${{SLURM_NTASKS:-${{PBS_NP:-{np_default}}}}}}}",
        "# How VASP is started. Edit to match the machine (srun, full paths, modules, ...).",
        'MPI="mpirun -np $NP"',
        "VASP_STD=${VASP_STD:-vasp_std}",
        "VASP_GAM=${VASP_GAM:-vasp_gam}",
        "VASP_NCL=${VASP_NCL:-vasp_ncl}",
        "# ALLOW_UNCONVERGED=1 goes on after a run that did not converge.",
        "ALLOW_UNCONVERGED=${ALLOW_UNCONVERGED:-0}",
        "",
        'if [ ! -s POTCAR ]; then',
        '    echo "Stopped: POTCAR is missing; see POTCAR.readme for how to assemble it." >&2',
        "    exit 1",
        "fi",
    ]


#: Shell functions of both scripts.
_FUNCTIONS = [
    "",
    "# clean <directory>: put away what an earlier run left there, so that VASP cannot",
    "# start from it and a run that fails cannot be taken for a finished one.",
    "clean() {",
    '    rm -f "$1/WAVECAR" "$1/CHGCAR"',
    "    for f in OUTCAR CONTCAR; do",
    '        if [ -f "$1/$f" ]; then mv -f "$1/$f" "$1/$f.old"; fi',
    "    done",
    "}",
    "",
    "# unconverged <message>: stop, unless ALLOW_UNCONVERGED=1.",
    "unconverged() {",
    '    if [ "$ALLOW_UNCONVERGED" = 1 ]; then',
    '        echo "Warning: $1" >&2',
    "    else",
    '        echo "Stopped: $1 (ALLOW_UNCONVERGED=1 goes on anyway)" >&2',
    "        exit 1",
    "    fi",
    "}",
    "",
    "# finished <directory>: stop unless OUTCAR reports the run finished.",
    "finished() {",
    '    if ! grep -q "General timing" "$1/OUTCAR" 2>/dev/null; then',
    '        echo "Stopped: $1/OUTCAR does not report a finished run" >&2',
    "        exit 1",
    "    fi",
    "}",
    "",
    "# scf_converged <directory>: VASP also ends normally when the electronic loop gives up",
    "# at NELM steps; the last loop is the one whose energy and density are used.",
    "scf_converged() {",
    "    awk '/aborting loop/ { last = $0 }",
    "         END { exit (last ~ /EDIFF was not reached|hard stop/) }' \"$1/OUTCAR\"",
    "}",
]


def _workflow_script(opts: Dict, steps: List[Dict], own_scf: bool) -> str:
    width = max(len(step["dir"]) for step in steps)
    plan = ["# Every step runs in its own directory, in order; the script stops at the", "# first step that fails or does not converge.", "#"]
    plan += [f"#   bash {SCRIPT}        (or submit it with Job Manager as a Bash script)", "#"]
    for step in steps:
        plan.append(f"#   {step['dir']:<{width}}  {step['note']}")
    plan += [
        "#",
        "# Running it again starts every step from the beginning, with the POSCAR, POTCAR,",
        "# INCAR.* and KPOINTS.* of this directory: edit those, not the copies in the step",
        "# directories. There WAVECAR and CHGCAR of the earlier run are removed, OUTCAR and",
        "# CONTCAR are kept as OUTCAR.old and CONTCAR.old, and the rest is overwritten.",
    ]
    if any(step["name"] == "relax" for step in steps):
        plan += [
            "# To continue a relaxation that ran out of steps or time, first copy where it got to:",
            "#   cp 01_relax/CONTCAR POSCAR",
        ]
    lines = _common_header(max(1, int(opts["wf_np"])), "VASP workflow", plan)
    lines += _FUNCTIONS
    lines += [
        "",
        "# new_step <directory> <step name>: its directory with this run's POSCAR and KPOINTS.",
        "new_step() {",
        '    mkdir -p "$1"',
        '    clean "$1"',
        '    cp "$GEOMETRY" "$1/POSCAR"',
        '    cp "KPOINTS.$2" "$1/KPOINTS"',
        "}",
        "",
        "# run_step <directory> <step name> <executable>: copy INCAR and POTCAR in, run VASP,",
        "# and stop unless OUTCAR reports a finished, converged run.",
        "run_step() {",
        "    local dir=$1 name=$2 exe=$3",
        '    cp "INCAR.$name" "$dir/INCAR"',
        '    cp POTCAR "$dir/POTCAR"',
        "    echo \"$(date '+%Y-%m-%d %H:%M:%S')  $dir: $exe\"",
        '    if ! (cd "$dir" && $MPI $exe > vasp.out 2>&1); then',
        '        echo "Stopped: VASP failed in $dir; see $dir/vasp.out" >&2',
        "        exit 1",
        "    fi",
        '    finished "$dir"',
        '    if ! scf_converged "$dir"; then',
        '        if [ "$name" = bands ] || [ "$name" = dos ]; then',
        '            LATE="$LATE $dir"  # no later step reads it: finish the others, then report',
        "        else",
        '            unconverged "the electronic loop in $dir ended without reaching EDIFF"',
        "        fi",
        "    fi",
        "}",
    ]
    if own_scf and any(step["name"] == "bands" for step in steps):
        lines += [
            "",
            "# hybrid_kpoints <IBZKPT> <template>: the SCF's irreducible points with their",
            "# weights, followed by the template's zero-weight path points.",
            "hybrid_kpoints() {",
            "    awk 'NR == FNR { if (FNR == 2) n = $1; if (FNR > 3 && FNR <= 3 + n) mesh[++m] = $0; next }",
            '         FNR > 3 && $4 == "0" { path[++p] = $0 }',
            '         END { print "IBZKPT of the SCF + zero-weight band path"; print m + p; print "Reciprocal"',
            "               for (i = 1; i <= m; i++) print mesh[i]; for (i = 1; i <= p; i++) print path[i] }' \"$1\" \"$2\"",
            "}",
        ]
    lines += ["", 'echo "Workflow started on $(hostname), $NP MPI processes"', "GEOMETRY=POSCAR", 'LATE=""']
    for step in steps:
        exe = _executable(step["settings"], step["gamma"])
        name, directory = step["name"], step["dir"]
        lines += ["", f"new_step {directory} {name}"]
        if name in ("bands", "dos"):
            if own_scf:
                if name == "bands":
                    lines.append(f"hybrid_kpoints 02_scf/IBZKPT KPOINTS.bands > {directory}/KPOINTS")
            else:
                lines.append(f"cp 02_scf/CHGCAR {directory}/CHGCAR")
        lines.append(f"run_step {directory} {name} {exe}")
        if name == "relax":
            lines += [
                'if ! grep -q "reached required accuracy" 01_relax/OUTCAR; then',
                '    unconverged "the relaxation in 01_relax did not converge within NSW steps; to continue it, cp 01_relax/CONTCAR POSCAR and run again"',
                "fi",
                "GEOMETRY=01_relax/CONTCAR",
            ]
    lines += [
        "",
        'if [ -n "$LATE" ]; then',
        '    unconverged "every step ran, but the electronic loop ended without reaching EDIFF in$LATE"',
        "fi",
        "echo \"$(date '+%Y-%m-%d %H:%M:%S')  Workflow finished\"",
        "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# NEB
# --------------------------------------------------------------------------


def build_neb(cell: Cell, settings: Optional[Dict] = None) -> Dict[str, str]:
    settings = {**writer.default_settings(), **(settings or {})}
    opts = options(settings)
    count = max(1, int(opts["neb_images"]))
    source = str(settings.get("mode_source") or "").strip()
    if not source:
        raise ValueError("An NEB run needs an end structure: choose it as the mode source.")
    if "OUTCAR" in os.path.basename(source).upper():
        raise ValueError("The NEB end must be a structure (POSCAR, CONTCAR or CIF), not an OUTCAR.")
    if "IMAGES" in writer._extra_tags(str(settings.get("extra_incar") or "")):
        raise ValueError(
            "Remove IMAGES from the additional INCAR tags: set the number of NEB images on the "
            "Workflow tab, which also makes the image folders."
        )
    end = modes.read_end_structure(source)
    frames = modes.images(cell, end, count)
    _, counts = sorted_by_species(cell)
    found, missing = writer.potcar_set(cell, settings)
    potcars = found if found and not missing else []

    base = _step_settings(settings, mode_source="")
    # The same settings as the band, so that the energies compare.
    endpoint = _step_settings(
        base,
        task="Single point (SCF)",
        extra_incar=_endpoint_extras(str(settings.get("extra_incar") or "")),
        _overrides=[("ISYM", 0)],
    )
    errors = writer.input_errors(cell, base)
    if errors:
        raise ValueError(" ".join(errors))
    files: Dict[str, str] = {SCRIPT: ""}
    files["INCAR"] = writer.build_incar(base, counts, cell, potcars)
    files["INCAR.endpoint"] = writer.build_incar(endpoint, counts, cell, potcars)
    files["KPOINTS"] = writer.build_kpoints(cell, base)
    for index, fract in enumerate(frames):
        files[f"POSCAR.{index:02d}"] = writer.build_poscar(_with_fract(cell, fract), base)
    if potcars:
        files["POTCAR"] = potentials.assemble_potcar(potcars)
    files["POTCAR.readme"] = writer.build_potcar_notes(cell, settings, found, missing)
    files[SCRIPT] = _neb_script(settings, opts, count, writer.KPOINT_MODES[0] == base.get("kpoint_mode"))
    return files


def _with_fract(cell: Cell, fract) -> Cell:
    """The cell with its atoms (POSCAR order) moved to ``fract``."""
    atoms, _ = sorted_by_species(cell)
    lattice = np.asarray(cell.lattice, dtype=float)
    moved = tuple(
        replace(atom, fract=np.asarray(f, float), cart=np.asarray(f, float) @ lattice)
        for atom, f in zip(atoms, fract)
    )
    return replace(cell, lattice=lattice, atoms=moved)


def _neb_script(settings: Dict, opts: Dict, count: int, gamma_only: bool) -> str:
    last = count + 1
    exe = _executable(settings, gamma_only)
    plan = [
        f"# One NEB run over {count} images: directories 00 (start) to {last:02d} (end),",
        "# with INCAR, KPOINTS and POTCAR in this directory. The two ends are computed",
        f"# first, as single points in 00 and {last:02d} (INCAR.endpoint): VASP keeps them fixed",
        "# and does not compute them itself, and the barrier needs their energies. Relax",
        "# both structures before you make the band.",
        "#",
        f"#   bash {SCRIPT}        (or submit it with Job Manager as a Bash script)",
        "#",
        "# ENDPOINTS=0 skips the two ends, for example when their finished runs are in",
        f"# 00 and {last:02d} already; the files there are then left alone.",
        "#",
        "# Running it again starts from the POSCAR.* of this directory. In the image",
        "# directories WAVECAR and CHGCAR of the earlier run are removed, and OUTCAR and",
        "# CONTCAR are kept as OUTCAR.old and CONTCAR.old. To continue a band that ran out",
        "# of steps or time, first copy where it got to, for each image between the ends:",
        "#   cp 01/CONTCAR POSCAR.01",
    ]
    lines = _common_header(_neb_processes(opts, count), "VASP NEB run", plan)
    lines += ["ENDPOINTS=${ENDPOINTS:-1}", *_FUNCTIONS]
    lines += [
        "",
        f"if [ $((NP % {count})) -ne 0 ]; then",
        f'    echo "Stopped: NP=$NP is not a multiple of IMAGES={count}" >&2',
        "    exit 1",
        "fi",
        f"for n in $(seq 0 {last}); do",
        "    i=$(printf '%02d' \"$n\")",
        '    mkdir -p "$i"',
        f'    if [ "$ENDPOINTS" != 0 ] || {{ [ "$n" -ne 0 ] && [ "$n" -ne {last} ]; }}; then',
        '        clean "$i"',
        "    fi",
        '    cp "POSCAR.$i" "$i/POSCAR"',
        "done",
        "",
        'if [ "$ENDPOINTS" != 0 ]; then',
        f"    for i in 00 {last:02d}; do",
        '        cp INCAR.endpoint "$i/INCAR"',
        '        cp KPOINTS POTCAR "$i/"',
        "        echo \"$(date '+%Y-%m-%d %H:%M:%S')  end point $i\"",
        f'        if ! (cd "$i" && $MPI {exe} > vasp.out 2>&1); then',
        '            echo "Stopped: VASP failed in $i; see $i/vasp.out" >&2',
        "            exit 1",
        "        fi",
        '        finished "$i"',
        '        if ! scf_converged "$i"; then',
        '            unconverged "the electronic loop of end point $i ended without reaching EDIFF"',
        "        fi",
        "    done",
        "fi",
        "",
        "echo \"$(date '+%Y-%m-%d %H:%M:%S')  NEB started on $(hostname), $NP MPI processes\"",
        f"if ! $MPI {exe} > vasp.out 2>&1; then",
        '    echo "Stopped: VASP failed; see vasp.out" >&2',
        "    exit 1",
        "fi",
        "finished 01",
        'if ! grep -q "reached required accuracy" 01/OUTCAR; then',
        '    unconverged "the band did not converge within NSW steps, so its barrier is not final; the head of this script says how to continue it"',
        "fi",
        "echo \"$(date '+%Y-%m-%d %H:%M:%S')  NEB finished\"",
        "",
    ]
    return "\n".join(lines)


def build_files(cell: Cell, settings: Optional[Dict] = None) -> Dict[str, str]:
    """Whatever the settings ask for: a single run, a workflow or an NEB band."""
    settings = {**writer.default_settings(), **(settings or {})}
    if is_neb(settings):
        return build_neb(cell, settings)
    if is_workflow(settings):
        return build_workflow(cell, settings)
    return writer.build_all(cell, settings)


def validation_settings(settings: Dict) -> Dict:
    """Settings to check a workflow against: its SCF step, since the steps replace the task."""
    if not is_workflow(settings) or is_neb(settings):
        return settings
    return {**settings, "task": "Single point (SCF)", "kpoint_mode": _mesh_mode(settings)}


def preview(files: Dict[str, str]) -> str:
    chunks = []
    for name, text in files.items():
        if name == "POTCAR":
            text = "(assembled from your library; see POTCAR.readme for what it holds)\n"
        chunks.append(f"{'=' * 28} {name} {'=' * 28}\n{text}")
    return "\n".join(chunks)
