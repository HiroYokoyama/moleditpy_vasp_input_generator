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
- with a hybrid functional the density cannot be held fixed, so bands and DOS
  are self-consistent runs of their own (started from scratch, as the Si HSE06
  band run this was checked against). The bands run's KPOINTS is rebuilt from
  the SCF's IBZKPT plus the path at weight 0.

Each step's outputs stay in its directory under VASP's own names, which is
what the VASP Result Analyzer reads.

An NEB band (``IMAGES``) is one VASP run over directories 00 .. N+1 with
INCAR, KPOINTS and POTCAR in the parent; the images are written as
``POSCAR.00`` ... and the script moves each into its directory.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from . import kpath, modes, potentials, writer
from .cell_model import Cell, CellAtom, looks_like_slab, sorted_by_species

OPTIMIZE_CHOICES = ("None", "Relax ions", "Relax ions + cell")
NEB_TASK = writer.NEB_TASK
SCRIPT = "run_vasp.sh"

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
        notes.append(
            f"The NEB run uses {int(opts['neb_images'])} images: start it with a multiple of "
            f"{int(opts['neb_images'])} MPI processes (the script checks)."
        )
        if not str(settings.get("mode_source") or "").strip():
            notes.append("Choose the NEB end structure (mode source) on the Calculation tab.")
        return notes
    notes.append(
        f"Workflow: the Task setting is replaced by the steps in {SCRIPT}; each step runs in "
        "its own directory."
    )
    if opts["wf_bands"]:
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
    if (opts["wf_bands"] or opts["wf_dos"]) and writer.is_hybrid(settings):
        notes.append(
            "Hybrid bands and DOS are self-consistent runs of their own (the density cannot "
            "be fixed), so each costs about as much as the SCF."
        )
    return notes


def _check(cell: Cell, settings: Dict, opts: Dict) -> None:
    if opts["wf_dos"] and _mesh_mode(settings) == "Gamma-only":
        raise ValueError("A DOS needs a k-point mesh; choose a mesh on the K-points tab.")


def build_workflow(cell: Cell, settings: Optional[Dict] = None) -> Dict[str, str]:
    """The run script (first) and every file it uses, by name."""
    settings = {**writer.default_settings(), **(settings or {})}
    opts = options(settings)
    _check(cell, settings, opts)
    _, counts = sorted_by_species(cell)
    found, missing = writer.potcar_set(cell, settings)
    potcars = found if found and not missing else []
    hybrid = writer.is_hybrid(settings)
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
            kpoint_mode=writer.ZERO_WEIGHT if hybrid else writer.LINE_MODE,
            lcharg=False,
            lwave=False,
            kpath_points=points,
        )
        if hybrid:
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
            smearing="Tetrahedron + Blochl (ISMEAR=-5)",
            lcharg=False,
            lwave=False,
        )
        if not hybrid:
            dos["_overrides"] = [("ICHARG", 11)]
        steps.append(
            {
                "name": "dos",
                "dir": "04_dos",
                "settings": dos,
                "gamma": False,
                "note": "DOS on a {}x{}x{} mesh (tetrahedron)".format(*dos["kmesh"]),
            }
        )

    # CHGCAR keeps only the on-site density up to the SCF's LMAXMIX, so a run
    # reading it with a higher LMAXMIX needs the SCF to have written that much.
    readers = [s["settings"] for s in steps if s["name"] in ("bands", "dos") and not hybrid]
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
    files[SCRIPT] = _workflow_script(settings, opts, steps, hybrid)
    return files


def _common_header(settings: Dict, opts: Dict, title: str, lines_after: List[str]) -> List[str]:
    np_default = max(1, int(opts["wf_np"]))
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
        "",
        'if [ ! -s POTCAR ]; then',
        '    echo "Stopped: POTCAR is missing; see POTCAR.readme for how to assemble it." >&2',
        "    exit 1",
        "fi",
    ]


def _workflow_script(settings: Dict, opts: Dict, steps: List[Dict], hybrid: bool) -> str:
    width = max(len(step["dir"]) for step in steps)
    plan = ["# Every step runs in its own directory, in order; the script stops at the", "# first step that fails.", "#"]
    plan += [f"#   bash {SCRIPT}        (or submit it with Job Manager as a Bash script)", "#"]
    for step in steps:
        plan.append(f"#   {step['dir']:<{width}}  {step['note']}")
    lines = _common_header(settings, opts, "VASP workflow", plan)
    lines += [
        "",
        "# run_step <directory> <step name> <executable>: copy the inputs in, run VASP,",
        "# and stop unless OUTCAR reports the run finished.",
        "run_step() {",
        "    local dir=$1 name=$2 exe=$3",
        '    mkdir -p "$dir"',
        '    cp "INCAR.$name" "$dir/INCAR"',
        '    [ -f "$dir/KPOINTS" ] || cp "KPOINTS.$name" "$dir/KPOINTS"',
        '    [ -f "$dir/POSCAR" ] || cp "$GEOMETRY" "$dir/POSCAR"',
        '    cp POTCAR "$dir/POTCAR"',
        "    echo \"$(date '+%Y-%m-%d %H:%M:%S')  $dir: $exe\"",
        '    if ! (cd "$dir" && $MPI $exe > vasp.out 2>&1); then',
        '        echo "Stopped: VASP failed in $dir; see $dir/vasp.out" >&2',
        "        exit 1",
        "    fi",
        '    if ! grep -q "General timing" "$dir/OUTCAR" 2>/dev/null; then',
        '        echo "Stopped: $dir/OUTCAR does not report a finished run" >&2',
        "        exit 1",
        "    fi",
        "}",
    ]
    if hybrid and any(step["name"] == "bands" for step in steps):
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
    lines += ["", 'echo "Workflow started on $(hostname), $NP MPI processes"', "GEOMETRY=POSCAR"]
    for step in steps:
        exe = _executable(step["settings"], step["gamma"])
        name, directory = step["name"], step["dir"]
        if name in ("bands", "dos"):
            lines.append(f"mkdir -p {directory}")
            if hybrid:
                if name == "bands":
                    lines.append(f"hybrid_kpoints 02_scf/IBZKPT KPOINTS.bands > {directory}/KPOINTS")
            else:
                lines.append(f"cp 02_scf/CHGCAR {directory}/CHGCAR")
        lines.append(f"run_step {directory} {name} {exe}")
        if name == "relax":
            lines += [
                'if ! grep -q "reached required accuracy" 01_relax/OUTCAR; then',
                '    echo "Stopped: the relaxation did not converge within NSW steps; see 01_relax" >&2',
                "    exit 1",
                "fi",
                "GEOMETRY=01_relax/CONTCAR",
            ]
    lines += ["echo \"$(date '+%Y-%m-%d %H:%M:%S')  Workflow finished\"", ""]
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
    if "OUTCAR" in source.upper():
        raise ValueError("The NEB end must be a structure (POSCAR, CONTCAR or CIF), not an OUTCAR.")
    end = modes.read_end_structure(source)
    frames = modes.images(cell, end, count)
    _, counts = sorted_by_species(cell)
    found, missing = writer.potcar_set(cell, settings)
    potcars = found if found and not missing else []

    base = _step_settings(settings, mode_source="")
    files: Dict[str, str] = {SCRIPT: ""}
    files["INCAR"] = writer.build_incar(base, counts, cell, potcars)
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
        CellAtom(atom.label, atom.element, np.asarray(f, float), np.asarray(f, float) @ lattice, atom.occupancy, atom.source_index)
        for atom, f in zip(atoms, fract)
    )
    return Cell(cell.name, cell.lengths, cell.angles, lattice, moved, cell.space_group, cell.source)


def _neb_script(settings: Dict, opts: Dict, count: int, gamma_only: bool) -> str:
    last = count + 1
    plan = [
        f"# One NEB run over {count} images: directories 00 (start) to {last:02d} (end),",
        "# with INCAR, KPOINTS and POTCAR in this directory.",
        "#",
        f"#   bash {SCRIPT}        (or submit it with Job Manager as a Bash script)",
    ]
    lines = _common_header(settings, opts, "VASP NEB run", plan)
    lines += [
        "",
        f"if [ $((NP % {count})) -ne 0 ]; then",
        f'    echo "Stopped: NP=$NP is not a multiple of IMAGES={count}" >&2',
        "    exit 1",
        "fi",
        f"for n in $(seq 0 {last}); do",
        "    i=$(printf '%02d' \"$n\")",
        '    mkdir -p "$i"',
        '    cp "POSCAR.$i" "$i/POSCAR"',
        "done",
        "echo \"$(date '+%Y-%m-%d %H:%M:%S')  NEB started on $(hostname), $NP MPI processes\"",
        f"if ! $MPI {_executable(settings, gamma_only)} > vasp.out 2>&1; then",
        '    echo "Stopped: VASP failed; see vasp.out" >&2',
        "    exit 1",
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
