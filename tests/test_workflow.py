"""Multi-step workflows and NEB bands, including a run of the generated script.

The script test replaces VASP with a stub that writes the files a real run
leaves behind (OUTCAR with its closing timing line, CONTCAR, CHGCAR, IBZKPT),
so the copying between step directories is exercised without VASP.
"""

import os
import shutil
import stat
import subprocess
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vasp_input_generator import cell_model as cm  # noqa: E402
from vasp_input_generator import workflow, writer  # noqa: E402

from test_kpath import _si  # noqa: E402
from test_potcar_library import _fake_potcar  # noqa: E402
from test_writer import incar_tags  # noqa: E402

FULL = {"wf_optimize": "Relax ions + cell", "wf_bands": True, "wf_dos": True, "kmesh": [6, 6, 6]}


def _fe():
    lattice = np.eye(3) * 2.87
    atoms = tuple(
        cm.CellAtom("Fe", "Fe", np.asarray(f, float), np.asarray(f, float) @ lattice)
        for f in ([0, 0, 0], [0.5, 0.5, 0.5])
    )
    return cm.Cell("fe", (2.87,) * 3, (90.0,) * 3, lattice, atoms)


def test_plain_settings_are_not_a_workflow():
    assert not workflow.needs_script(writer.default_settings())
    files = workflow.build_files(_si(), {})
    assert list(files)[0] == "INCAR" and workflow.SCRIPT not in files


def test_full_workflow_files_and_steps():
    files = workflow.build_files(_si(), FULL)
    assert list(files)[0] == workflow.SCRIPT
    for step in ("relax", "scf", "bands", "dos"):
        assert f"INCAR.{step}" in files and f"KPOINTS.{step}" in files
    relax = incar_tags(files["INCAR.relax"])
    assert (relax["IBRION"], relax["ISIF"]) == ("2", "3")
    scf = incar_tags(files["INCAR.scf"])
    assert (scf["NSW"], scf["LCHARG"]) == ("0", ".TRUE.")
    bands = incar_tags(files["INCAR.bands"])
    assert bands["ICHARG"] == "11"
    assert "Line-mode" in files["KPOINTS.bands"]
    dos = incar_tags(files["INCAR.dos"])
    assert (dos["ICHARG"], dos["ISMEAR"]) == ("11", "-5")
    assert files["KPOINTS.dos"].splitlines()[3].split() == ["12", "12", "12"]
    script = files[workflow.SCRIPT]
    for directory in ("01_relax", "02_scf", "03_bands", "04_dos"):
        assert f"run_step {directory}" in script
    assert "GEOMETRY=01_relax/CONTCAR" in script
    assert "cp 02_scf/CHGCAR 03_bands/CHGCAR" in script


def test_every_incar_holds_each_tag_once():
    files = workflow.build_files(_fe(), {**FULL, "spin_mode": writer.SPIN_MODES[1], "magmom_species": "Fe=3"})
    for name, text in files.items():
        if name.startswith("INCAR"):
            keys = [line.split("=")[0].strip() for line in text.splitlines() if "=" in line]
            assert len(keys) == len(set(keys)), name


def test_scf_writes_chgcar_with_the_lmaxmix_its_readers_need():
    files = workflow.build_files(_fe(), {"wf_bands": True, "kmesh": [8, 8, 8]})
    assert incar_tags(files["INCAR.scf"])["LMAXMIX"] == "4"
    assert incar_tags(files["INCAR.bands"])["LMAXMIX"] == "4"


def test_hybrid_workflow_is_self_consistent_throughout():
    files = workflow.build_files(_si(), {"functional": writer.HSE06, "wf_bands": True, "wf_dos": True, "kmesh": [4, 4, 4]})
    for step in ("bands", "dos"):
        assert "ICHARG" not in incar_tags(files[f"INCAR.{step}"])
    assert "zero-weight" in files["KPOINTS.bands"]
    script = files[workflow.SCRIPT]
    assert "hybrid_kpoints 02_scf/IBZKPT KPOINTS.bands > 03_bands/KPOINTS" in script
    assert "cp 02_scf/CHGCAR" not in script


def test_dos_on_gamma_only_is_refused():
    with pytest.raises(ValueError, match="DOS needs a k-point mesh"):
        workflow.build_files(_si(), {"wf_dos": True, "kpoint_mode": "Gamma-only"})


def test_executables_follow_the_spin_and_mesh():
    molecule = cm.cell_from_molecule(["H", "H"], [[0, 0, 0], [0.74, 0, 0]], padding=6.0)
    gamma = workflow.build_files(molecule, {"wf_optimize": "Relax ions", "kpoint_mode": "Gamma-only"})
    assert "run_step 02_scf scf $VASP_GAM" in gamma[workflow.SCRIPT]
    soc = workflow.build_files(_si(), {"wf_bands": True, "spin_mode": writer.SPIN_MODES[3]})
    assert "run_step 03_bands bands $VASP_NCL" in soc[workflow.SCRIPT]


def test_workflow_is_validated_as_its_scf_step():
    settings = {"task": "Band structure (non-SCF)", "wf_bands": True, "kpoint_mode": writer.LINE_MODE}
    checked = workflow.validation_settings(settings)
    assert checked["task"] == "Single point (SCF)"
    assert checked["kpoint_mode"] == writer.KPOINT_MODES[1]


def _nh3_end(tmp_path):
    from test_tasks import _write_end  # noqa: PLC0415

    return _write_end(tmp_path, [0.4, -0.1, -0.1, -0.1])


def test_neb_writes_interpolated_images(tmp_path):
    from test_tasks import _nh3_cell  # noqa: PLC0415

    settings = {"task": workflow.NEB_TASK, "neb_images": 3, "mode_source": _nh3_end(tmp_path), "kpoint_mode": "Gamma-only"}
    files = workflow.build_files(_nh3_cell(), settings)
    images = [name for name in files if name.startswith("POSCAR.")]
    assert images == ["POSCAR.00", "POSCAR.01", "POSCAR.02", "POSCAR.03", "POSCAR.04"]
    tags = incar_tags(files["INCAR"])
    assert (tags["IMAGES"], tags["SPRING"], tags["IBRION"]) == ("3", "-5", "1")

    def n_z(name):
        return float(files[name].splitlines()[8].split()[2])

    start, mid, end = n_z("POSCAR.00"), n_z("POSCAR.02"), n_z("POSCAR.04")
    assert mid == pytest.approx((start + end) / 2, abs=1e-9)
    assert (end - start) * 10.0 == pytest.approx(0.4, abs=1e-6)  # fractional along c = 10 A
    assert "NP % 3" in files[workflow.SCRIPT]


def test_neb_needs_a_structure_as_its_end(tmp_path):
    from test_tasks import _nh3_cell  # noqa: PLC0415

    with pytest.raises(ValueError, match="end structure"):
        workflow.build_files(_nh3_cell(), {"task": workflow.NEB_TASK})
    outcar = tmp_path / "OUTCAR"
    outcar.write_text("x\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not an OUTCAR"):
        workflow.build_files(_nh3_cell(), {"task": workflow.NEB_TASK, "mode_source": str(outcar)})


# --------------------------------------------------------------------------
# running the script with a stub VASP
# --------------------------------------------------------------------------

FAKE_VASP = r"""#!/bin/bash
# Stub VASP: records what it was given and writes what a finished run leaves.
pwd >> "$LOG"
[ -f INCAR ] && [ -f KPOINTS ] && [ -f POTCAR ] || { echo missing input; exit 1; }
if grep -q IMAGES INCAR; then
    # an NEB run: every image from 01 on writes its own OUTCAR
    for n in $(seq 0 $((IMAGES_EXPECTED + 1))); do [ -f "$(printf '%02d' "$n")/POSCAR" ] || exit 1; done
    for n in $(seq 1 "$IMAGES_EXPECTED"); do
        i=$(printf '%02d' "$n")
        [ -n "${NEB_UNCONVERGED:-}" ] || echo " reached required accuracy - stopping structural energy minimisation" > "$i/OUTCAR"
        echo " General timing and accounting informations for this job:" >> "$i/OUTCAR"
    done
    exit 0
else
    [ -f POSCAR ] || exit 1
    cp POSCAR CONTCAR
    if grep -q "ICHARG  = 11" INCAR; then [ -f CHGCAR ] || { echo no CHGCAR; exit 1; }; fi
    echo charge > CHGCAR
    printf 'Automatically generated mesh\n       2\nReciprocal lattice\n 0 0 0 1\n 0.5 0 0 7\n' > IBZKPT
fi
echo "------------------------ aborting loop because EDIFF is reached ----------------------------------------" > OUTCAR
case "$(pwd)" in
    */"${SCF_UNCONVERGED:-none}") echo "------------------------ aborting loop EDIFF was not reached (unconverged)  ----------------------------" >> OUTCAR ;;
esac
echo " reached required accuracy - stopping structural energy minimisation" >> OUTCAR
echo " General timing and accounting informations for this job:" >> OUTCAR
"""

# On Windows a bare "bash" is usually WSL's launcher; point TEST_BASH at Git Bash
# (e.g. C:/Program Files/Git/bin/bash.exe) to run these there.
BASH = os.environ.get("TEST_BASH") or ("bash" if sys.platform != "win32" else "")
needs_bash = pytest.mark.skipif(
    not BASH or shutil.which(BASH) is None,
    reason="runs the generated script with bash (set TEST_BASH on Windows)",
)


def _run(tmp_path, files, extra_env=None):
    for name, text in files.items():
        (tmp_path / name).write_text(text, encoding="utf-8", newline="\n")
    (tmp_path / "POTCAR").write_text("stub\n", encoding="utf-8")
    stub = tmp_path / "fake_vasp"
    stub.write_text(FAKE_VASP, encoding="utf-8", newline="\n")
    stub.chmod(stub.stat().st_mode | stat.S_IEXEC)
    env = dict(os.environ)
    exe = stub.as_posix()
    env.update({"VASP_STD": exe, "VASP_GAM": exe, "VASP_NCL": exe, "NP": "3", "LOG": (tmp_path / "log").as_posix()})
    env.pop("SLURM_NTASKS", None)
    env.update(extra_env or {})
    # mpirun is not needed: an empty MPI prefix runs the stub directly.
    script = (tmp_path / workflow.SCRIPT).read_text(encoding="utf-8").replace('MPI="mpirun -np $NP"', 'MPI=""')
    (tmp_path / workflow.SCRIPT).write_text(script, encoding="utf-8", newline="\n")
    return subprocess.run([BASH, workflow.SCRIPT], cwd=tmp_path, env=env, capture_output=True, text=True)


@needs_bash
def test_generated_workflow_script_runs_every_step(tmp_path):
    result = _run(tmp_path, workflow.build_files(_si(), FULL))
    assert result.returncode == 0, result.stderr
    for directory in ("01_relax", "02_scf", "03_bands", "04_dos"):
        assert (tmp_path / directory / "OUTCAR").is_file()
        assert (tmp_path / directory / "INCAR").read_text() == (tmp_path / f"INCAR.{directory[3:]}").read_text()
    assert (tmp_path / "03_bands" / "CHGCAR").is_file()
    assert "Workflow finished" in result.stdout


@needs_bash
def test_generated_hybrid_script_rebuilds_kpoints_from_ibzkpt(tmp_path):
    files = workflow.build_files(_si(), {"functional": writer.HSE06, "wf_bands": True, "kmesh": [4, 4, 4], "kpath_points": 3})
    result = _run(tmp_path, files)
    assert result.returncode == 0, result.stderr
    lines = (tmp_path / "03_bands" / "KPOINTS").read_text().splitlines()
    assert lines[2] == "Reciprocal"
    rows = lines[3:]
    assert int(lines[1]) == len(rows)
    assert rows[:2] == [" 0 0 0 1", " 0.5 0 0 7"]
    assert all(row.split()[3] == "0" for row in rows[2:])


@needs_bash
def test_generated_script_stops_without_potcar(tmp_path):
    files = workflow.build_files(_si(), FULL)
    for name, text in files.items():
        (tmp_path / name).write_text(text, encoding="utf-8", newline="\n")
    result = subprocess.run([BASH, workflow.SCRIPT], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode != 0 and "POTCAR is missing" in result.stderr


@needs_bash
def test_generated_neb_script_checks_ranks_and_makes_image_folders(tmp_path):
    from test_tasks import _nh3_cell  # noqa: PLC0415

    end = _nh3_end(tmp_path / "..")
    settings = {"task": workflow.NEB_TASK, "neb_images": 3, "mode_source": end, "kpoint_mode": "Gamma-only"}
    files = workflow.build_files(_nh3_cell(), settings)
    work = tmp_path / "neb"
    work.mkdir()
    ok = _run(work, files, {"IMAGES_EXPECTED": "3"})
    assert ok.returncode == 0, ok.stderr
    assert sorted(p.name for p in work.iterdir() if p.is_dir()) == ["00", "01", "02", "03", "04"]
    bad = _run(work, files, {"NP": "4", "IMAGES_EXPECTED": "3"})
    assert bad.returncode != 0 and "not a multiple of IMAGES=3" in bad.stderr


def test_workflow_with_library_ships_potcar(tmp_path):
    _fake_potcar(str(tmp_path / "potpaw_PBE"), "Si", "Si", 245.3, 4.0)
    files = workflow.build_files(_si(), {**FULL, "potcar_library": str(tmp_path)})
    assert "POTCAR" in files and "PAW_PBE Si" in files["POTCAR"]
