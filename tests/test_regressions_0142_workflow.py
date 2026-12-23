"""Regressions fixed in 0.14.2: workflows, NEB bands and starting directions.

The scripts run for real with a stub in place of VASP (see test_workflow).
OUTCAR excerpts are synthetic, in the layout VASP 6.5.1 and its forum show.
"""

import os
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vasp_input_generator import cell_model as cm  # noqa: E402
from vasp_input_generator import modes, workflow, writer  # noqa: E402

from test_kpath import _si  # noqa: E402
from test_tasks import NH3, REAL, _nh3_cell, _write_end  # noqa: E402
from test_workflow import BASH, FULL, _run, needs_bash  # noqa: E402
from test_writer import incar_tags  # noqa: E402

DIMER = "Transition state (improved dimer)"
real_samples = pytest.mark.skipif(
    not os.path.isdir(REAL), reason="VASP Result Analyzer checkout not beside this one"
)


def _cell(lattice, atoms, source="cif"):
    """``atoms``: (element, fractional position) pairs."""
    lattice = np.asarray(lattice, dtype=float)
    lengths, angles = cm.lattice_parameters(lattice)
    sites = tuple(
        cm.CellAtom(element, element, np.asarray(fract, float), np.asarray(fract, float) @ lattice)
        for element, fract in atoms
    )
    return cm.Cell("test", lengths, angles, lattice, sites, source=source)


def _write_poscar(path, lattice, species, rows, scale="1.0", mode="Direct", tail=()):
    names = list(dict.fromkeys(species))
    lines = ["test", scale]
    lines += [" ".join(f"{v:.10f}" for v in vector) for vector in np.asarray(lattice, float)]
    lines += [" ".join(names), " ".join(str(list(species).count(name)) for name in names), mode]
    lines += [" ".join(f"{v:.10f}" for v in row) for row in rows]
    path.write_text("\n".join([*lines, *tail]) + "\n", encoding="utf-8")
    return str(path)


def _neb(tmp_path, **extra):
    end = _write_end(tmp_path, [0.4, -0.1, -0.1, -0.1])
    settings = {
        "task": workflow.NEB_TASK, "neb_images": 3, "mode_source": end, "kpoint_mode": "Gamma-only", **extra,
    }
    return workflow.build_files(_nh3_cell(), settings)


# --------------------------------------------------------------------------
# the workflow script
# --------------------------------------------------------------------------


@needs_bash
def test_a_second_run_takes_the_new_structure_and_mesh(tmp_path):
    assert _run(tmp_path, workflow.build_files(_si(), FULL)).returncode == 0
    (tmp_path / "02_scf" / "WAVECAR").write_text("old\n", encoding="utf-8")
    (tmp_path / "03_bands" / "WAVECAR").write_text("old\n", encoding="utf-8")

    lattice = np.asarray(_si().lattice) * 1.05
    other = _cell(lattice, [("Ge", (0, 0, 0)), ("Ge", (0.25, 0.25, 0.25))])
    files = workflow.build_files(other, {**FULL, "kmesh": [8, 8, 8]})
    result = _run(tmp_path, files)
    assert result.returncode == 0, result.stderr
    for directory in ("01_relax", "02_scf", "03_bands", "04_dos"):
        step = directory[3:]
        assert (tmp_path / directory / "POSCAR").read_text(encoding="utf-8") == files["POSCAR"]
        assert (tmp_path / directory / "KPOINTS").read_text(encoding="utf-8") == files[f"KPOINTS.{step}"]
        assert not (tmp_path / directory / "WAVECAR").exists()
        assert (tmp_path / directory / "OUTCAR.old").is_file()
    # the SCF's density is copied in after the clean-up (the stub refuses to run without it)
    assert (tmp_path / "03_bands" / "CHGCAR").is_file()


@needs_bash
def test_a_second_hybrid_run_keeps_the_merged_kpoints(tmp_path):
    settings = {"functional": writer.HSE06, "wf_bands": True, "kmesh": [4, 4, 4], "kpath_points": 3}
    for _ in range(2):
        assert _run(tmp_path, workflow.build_files(_si(), settings)).returncode == 0
        text = (tmp_path / "03_bands" / "KPOINTS").read_text(encoding="utf-8")
        assert text.startswith("IBZKPT of the SCF + zero-weight band path")


def test_the_script_says_what_running_it_again_does():
    script = workflow.build_files(_si(), FULL)[workflow.SCRIPT]
    assert "Running it again starts every step from the beginning" in script
    assert "cp 01_relax/CONTCAR POSCAR" in script
    assert "ALLOW_UNCONVERGED=1" in script


@needs_bash
@pytest.mark.parametrize("step", ["01_relax", "02_scf"])
def test_an_scf_that_did_not_converge_stops_the_workflow(tmp_path, step):
    files = workflow.build_files(_si(), FULL)
    result = _run(tmp_path, files, {"SCF_UNCONVERGED": step})
    assert result.returncode != 0
    assert f"the electronic loop in {step} ended without reaching EDIFF" in result.stderr
    assert not (tmp_path / "03_bands").exists()
    allowed = _run(tmp_path, files, {"SCF_UNCONVERGED": step, "ALLOW_UNCONVERGED": "1"})
    assert allowed.returncode == 0 and "Warning:" in allowed.stderr


@needs_bash
@pytest.mark.parametrize(
    "lines,converged",
    [
        (["aborting loop because EDIFF is reached"], True),
        (["aborting loop EDIFF was not reached (unconverged)", "aborting loop because EDIFF is reached"], True),
        (["aborting loop because EDIFF is reached", "aborting loop EDIFF was not reached (unconverged)"], False),
        (["aborting loop because hard stop was set"], False),
        # grep takes a file with a NUL byte for a binary one and prints no line of it
        (["\0", "aborting loop EDIFF was not reached (unconverged)"], False),
    ],
)
def test_the_last_electronic_loop_decides(tmp_path, lines, converged):
    text = "".join(f"-------- {line}  --------\n" for line in lines) + " General timing\n"
    (tmp_path / "OUTCAR").write_text(text, encoding="utf-8", newline="\n")
    script = workflow.build_files(_si(), FULL)[workflow.SCRIPT]
    start = script.index("scf_converged() {")
    function = script[start:script.index("\n}", start) + 2]
    (tmp_path / "check.sh").write_text(f"set -eu\n{function}\nscf_converged .\n", encoding="utf-8", newline="\n")
    result = subprocess.run([BASH, "check.sh"], cwd=tmp_path, capture_output=True, text=True)
    assert (result.returncode == 0) is converged, result.stderr


@needs_bash
def test_unconverged_bands_do_not_cost_the_dos_but_are_reported(tmp_path):
    result = _run(tmp_path, workflow.build_files(_si(), FULL), {"SCF_UNCONVERGED": "03_bands"})
    assert result.returncode != 0
    assert "without reaching EDIFF in 03_bands" in result.stderr
    assert (tmp_path / "04_dos" / "OUTCAR").is_file()


@pytest.mark.parametrize("functional", [writer.SCAN, writer.R2SCAN])
def test_meta_gga_bands_and_dos_are_self_consistent(functional):
    settings = {"functional": functional, "wf_bands": True, "wf_dos": True, "kmesh": [4, 4, 4]}
    files = workflow.build_files(_si(), settings)
    for step in ("bands", "dos"):
        assert "ICHARG" not in incar_tags(files[f"INCAR.{step}"])
    assert "Line-mode" not in files["KPOINTS.bands"] and "zero-weight" in files["KPOINTS.bands"]
    assert "cp 02_scf/CHGCAR" not in files[workflow.SCRIPT]
    # no Damped minimisation here, so the tetrahedron method stays
    assert incar_tags(files["INCAR.dos"])["ISMEAR"] == "-5"
    assert any("meta-GGA bands and DOS are self-consistent" in m for m in workflow.warnings(_si(), settings))


def test_hybrid_dos_uses_gaussian_smearing():
    settings = {"functional": writer.HSE06, "wf_dos": True, "kmesh": [4, 4, 4], "sigma": 0.03}
    files = workflow.build_files(_si(), settings)
    tags = incar_tags(files["INCAR.dos"])
    assert (tags["ALGO"], tags["ISMEAR"], tags["SIGMA"]) == ("Damped", "0", "0.03")
    assert "8x8x8 mesh (smearing)" in files[workflow.SCRIPT]
    assert any("Gaussian smearing (SIGMA = 0.03" in m for m in workflow.warnings(_si(), settings))
    plain = workflow.build_files(_si(), {"wf_dos": True})
    assert "mesh (tetrahedron)" in plain[workflow.SCRIPT]


@pytest.mark.parametrize("tag", ["ICHARG = 2", "IBRION = 1", "NSW = 5", "ISIF = 2", "LCHARG = .FALSE.", "IMAGES = 3"])
def test_tags_the_steps_own_are_refused_in_a_workflow(tag):
    name = tag.split()[0]
    with pytest.raises(ValueError, match=f"Remove {name} from the additional INCAR tags"):
        workflow.build_files(_si(), {"wf_bands": True, "extra_incar": f"ISTART = 0\n{tag}"})


def test_istart_and_single_runs_keep_their_extra_tags():
    files = workflow.build_files(_si(), {"wf_bands": True, "extra_incar": "ISTART = 0"})
    assert incar_tags(files["INCAR.bands"])["ISTART"] == "0"
    assert incar_tags(workflow.build_files(_si(), {"extra_incar": "ICHARG = 2"})["INCAR"])["ICHARG"] == "2"


@pytest.mark.parametrize("functional", [writer.FUNCTIONALS[0], writer.HSE06, writer.R2SCAN])
def test_tetrahedron_typed_for_a_band_step_is_refused(functional):
    settings = {"functional": functional, "wf_bands": True, "extra_incar": "ISMEAR = -5"}
    with pytest.raises(ValueError, match="03_bands: .*tetrahedron"):
        workflow.build_files(_si(), settings)


def test_the_relaxation_step_brings_its_own_warnings_once():
    settings = {**writer.default_settings(), "wf_optimize": "Relax ions + cell", "encut": 500.0}
    notes = workflow.warnings(_si(), settings)
    assert sum("Pulay" in note for note in notes) == 1
    everything = notes + writer.validate(_si(), workflow.validation_settings(settings))
    assert len(everything) == len(set(everything))
    assert sum("Pulay" in note for note in everything) == 1
    ions = workflow.warnings(_si(), {**settings, "wf_optimize": "Relax ions", "nsw": 0})
    assert any("NSW=0" in note for note in ions) and not any("Pulay" in note for note in ions)


def test_pbe0_bands_step_names_hfrcut():
    def noted(**settings):
        return any("HFRCUT = -1" in note for note in workflow.warnings(_si(), settings))

    assert noted(functional=writer.PBE0, wf_bands=True)
    assert not noted(functional=writer.PBE0, wf_dos=True)
    assert not noted(functional=writer.HSE06, wf_bands=True)
    assert not noted(functional=writer.PBE0, wf_bands=True, extra_incar="HFRCUT = -1")


def test_folded_bands_are_pointed_out():
    centred = _cell(np.eye(3) * 2.87, [("Fe", (0, 0, 0)), ("Fe", (0.5, 0.5, 0.5))])
    notes = workflow.warnings(centred, {"wf_bands": True})
    assert any("holds 2 primitive cells" in note for note in notes)
    assert not any("primitive cells" in note for note in workflow.warnings(_si(), {"wf_bands": True}))
    assert not any("primitive cells" in note for note in workflow.warnings(centred, {"wf_dos": True}))


# --------------------------------------------------------------------------
# NEB
# --------------------------------------------------------------------------


@needs_bash
def test_neb_computes_its_end_points_first(tmp_path):
    files = _neb(tmp_path)
    work = tmp_path / "neb"
    work.mkdir()
    result = _run(work, files, {"IMAGES_EXPECTED": "3"})
    assert result.returncode == 0, result.stderr
    order = [line.replace("\\", "/").rsplit("/", 1)[-1] for line in (work / "log").read_text(encoding="utf-8").split()]
    assert order == ["00", "04", "neb"]
    assert (work / "00" / "OUTCAR").is_file() and (work / "04" / "OUTCAR").is_file()
    assert (work / "04" / "INCAR").read_text(encoding="utf-8") == files["INCAR.endpoint"]


@needs_bash
def test_neb_end_points_can_be_left_alone(tmp_path):
    files = _neb(tmp_path)
    work = tmp_path / "neb"
    (work / "00").mkdir(parents=True)
    (work / "00" / "OUTCAR").write_text("mine\n", encoding="utf-8")
    result = _run(work, files, {"IMAGES_EXPECTED": "3", "ENDPOINTS": "0"})
    assert result.returncode == 0, result.stderr
    assert len((work / "log").read_text(encoding="utf-8").split()) == 1
    assert (work / "00" / "OUTCAR").read_text(encoding="utf-8") == "mine\n"


@needs_bash
def test_an_unconverged_band_is_not_reported_as_finished(tmp_path):
    files = _neb(tmp_path)
    work = tmp_path / "neb"
    work.mkdir()
    # a converged run first: its OUTCAR must not vouch for the next one
    assert _run(work, files, {"IMAGES_EXPECTED": "3"}).returncode == 0
    result = _run(work, files, {"IMAGES_EXPECTED": "3", "NEB_UNCONVERGED": "1"})
    assert result.returncode != 0
    assert "the band did not converge within NSW steps" in result.stderr
    assert "NEB finished" not in result.stdout


@needs_bash
def test_an_unconverged_end_point_stops_the_band(tmp_path):
    files = _neb(tmp_path)
    work = tmp_path / "neb"
    work.mkdir()
    result = _run(work, files, {"IMAGES_EXPECTED": "3", "SCF_UNCONVERGED": "04"})
    assert result.returncode != 0 and "end point 04" in result.stderr


def test_images_keep_every_other_field_of_the_cell():
    cell = _nh3_cell()
    atoms = tuple(replace(atom, occupancy=0.5, source_index=i) for i, atom in enumerate(cell.atoms))
    cell = replace(cell, atoms=atoms, space_group="P 1", source="manual")
    fract = [np.asarray(atom.fract) + 0.01 for atom in cm.sorted_by_species(cell)[0]]
    moved = workflow._with_fract(cell, fract)
    for name in cell.__dataclass_fields__:
        if name not in ("lattice", "atoms"):
            assert getattr(moved, name) == getattr(cell, name)
    assert [atom.source_index for atom in moved.atoms] == [a.source_index for a in cm.sorted_by_species(cell)[0]]
    assert {atom.occupancy for atom in moved.atoms} == {0.5}
    assert moved.atoms[0].cart == pytest.approx(fract[0] @ np.asarray(cell.lattice))


def test_the_end_point_incar_is_the_band_without_its_images(tmp_path):
    extra = "LCLIMB = .TRUE.; IBRION = 3 ! VTST\nNSW = 200\nIOPT = 1\nNBANDS = 12"
    files = _neb(tmp_path, extra_incar=extra)
    band, end = incar_tags(files["INCAR"]), incar_tags(files["INCAR.endpoint"])
    assert (end["IBRION"], end["NSW"], end["ISYM"], end["NBANDS"]) == ("-1", "0", "0", "12")
    assert not {"IMAGES", "SPRING", "LCLIMB", "IOPT"} & set(end)
    for tag in ("ENCUT", "EDIFF", "ISMEAR", "SIGMA", "PREC", "ISYM"):
        assert end[tag] == band[tag]
    assert incar_tags(_neb(tmp_path)["INCAR.endpoint"])["NSW"] == "0"


@pytest.mark.parametrize("processes,images,default", [(4, 5, 5), (4, 3, 3), (8, 4, 8), (32, 5, 30)])
def test_neb_default_processes_fit_the_images(tmp_path, processes, images, default):
    script = _neb(tmp_path, wf_np=processes, neb_images=images)[workflow.SCRIPT]
    assert f"${{PBS_NP:-{default}}}" in script


def test_neb_warns_about_its_end_points(tmp_path):
    settings = {"task": workflow.NEB_TASK, "mode_source": "x"}
    assert any("Relax both end structures first" in m for m in workflow.warnings(_nh3_cell(), settings))


def test_neb_refuses_what_a_single_run_refuses(tmp_path):
    with pytest.raises(ValueError, match="tetrahedron"):
        _neb(tmp_path, smearing=writer.SMEARING[3])
    with pytest.raises(ValueError, match="Remove IMAGES"):
        _neb(tmp_path, extra_incar="IMAGES = 7")


def test_a_folder_named_after_outcars_is_no_outcar(tmp_path):
    folder = tmp_path / "outcars"
    folder.mkdir()
    assert "POSCAR.04" in _neb(folder)


# --------------------------------------------------------------------------
# second structures
# --------------------------------------------------------------------------


@pytest.mark.parametrize("task", [DIMER, "Reaction path (IRC)", workflow.NEB_TASK])
def test_an_end_structure_in_another_box_is_refused(tmp_path, task):
    lattice = np.diag([9.0, 9.5, 12.0])
    rows = [np.array(xyz) + [0, 0, 0.3 if el == "N" else 0.0] for el, xyz in NH3]
    end = _write_poscar(tmp_path / "CONTCAR", lattice, "NHHH", rows, mode="Cartesian")
    settings = {"task": task, "mode_source": end, "kpoint_mode": "Gamma-only"}
    with pytest.raises(ValueError, match="another cell .*12.000.*'Manual cell' source"):
        workflow.build_files(_nh3_cell(), settings)


def test_the_same_cell_in_another_orientation_is_accepted(tmp_path):
    here = _si()
    turn = cm.cell_vectors(*cm.lattice_parameters(here.lattice))  # the CIF convention
    assert np.abs(turn - np.asarray(here.lattice)).max() > 0.1
    rows = [(0.0, 0.0, 0.0), (0.27, 0.25, 0.25)]
    end = modes.read_poscar(_write_poscar(tmp_path / "POSCAR", turn, ("Si", "Si"), rows))
    delta = modes.displacement(here, end)
    assert delta[1] == pytest.approx([0.02, 0.0, 0.0], abs=1e-8)


def test_rounded_lattice_constants_are_the_same_cell(tmp_path):
    lattice = np.asarray(_si().lattice) + 0.004
    end = modes.read_poscar(_write_poscar(tmp_path / "POSCAR", lattice, ("Si", "Si"), [(0, 0, 0), (0.27, 0.25, 0.25)]))
    modes.displacement(_si(), end)


def _swapped_end(tmp_path):
    sites = [NH3[0][1], NH3[2][1], NH3[1][1], NH3[3][1]]  # the first two H change places
    return _write_poscar(tmp_path / "POSCAR", np.diag([9.0, 9.5, 10.0]), "NHHH", sites, mode="Cartesian")


@pytest.mark.parametrize("count", [1, 2, 5])
def test_atoms_that_trade_places_are_refused(tmp_path, count):
    end = modes.read_end_structure(_swapped_end(tmp_path))
    with pytest.raises(ValueError, match=r"atoms 2 \(H\) and 3 \(H\).*another order"):
        modes.images(_nh3_cell(), end, count)


def test_a_dimer_direction_that_trades_atoms_is_refused(tmp_path):
    with pytest.raises(ValueError, match="another order"):
        modes.mode_for(_nh3_cell(), _swapped_end(tmp_path))


def test_atoms_meeting_across_the_cell_border_are_noticed(tmp_path):
    lattice = np.diag([10.0, 10.0, 10.0])
    cell = _cell(lattice, [("H", (0.05, 0.5, 0.5)), ("H", (0.85, 0.5, 0.5))])
    end = _write_poscar(tmp_path / "POSCAR", lattice, "HH", [(0.05, 0.5, 0.5), (0.03, 0.5, 0.5)])
    with pytest.raises(ValueError, match="come within 0.20 A"):
        modes.images(cell, modes.read_poscar(end), 1)


def test_a_hop_takes_the_shortest_image_in_a_skewed_cell(tmp_path):
    lattice = cm.cell_vectors((3.0, 3.0, 10.0), (90.0, 90.0, 120.0))
    cell = _cell(lattice, [("H", (0.0, 0.0, 0.5))])
    end = modes.read_poscar(_write_poscar(tmp_path / "POSCAR", lattice, "H", [(0.45, -0.45, 0.5)]))
    path = modes.images(cell, end, 1)
    assert np.linalg.norm((path[-1] - path[0]) @ lattice) == pytest.approx(1.522, abs=1e-3)
    # half a cell is a tie: the way the file gives stays
    half = modes.EndStructure(np.asarray(lattice), ("H",), np.array([[0.5, 0.0, 0.5]]))
    assert modes.displacement(cell, half)[0] == pytest.approx([0.5, 0.0, 0.0])


def test_three_scale_factors_scale_x_y_and_z(tmp_path):
    lattice = np.diag([4.0, 5.0, 10.0])
    path = _write_poscar(tmp_path / "POSCAR", lattice, "H", [(1.0, 1.0, 2.5)], scale="1.0 2.0 3.0 a comment", mode="Cartesian")
    end = modes.read_poscar(path)
    assert end.lattice == pytest.approx(np.diag([4.0, 10.0, 30.0]))
    assert end.fract[0] == pytest.approx([0.25, 0.2, 0.25])
    one = modes.read_poscar(_write_poscar(tmp_path / "ONE", lattice, "H", [(1.0, 1.0, 2.5)], scale="2.0", mode="Cartesian"))
    assert one.lattice == pytest.approx(np.diag([8.0, 10.0, 20.0]))
    volume = modes.read_poscar(_write_poscar(tmp_path / "VOLUME", lattice, "H", [(0, 0, 0)], scale="-1600"))
    assert np.linalg.det(volume.lattice) == pytest.approx(1600.0)
    with pytest.raises(ValueError, match="unreadable scale"):
        modes.read_poscar(_write_poscar(tmp_path / "BAD", lattice, "H", [(0, 0, 0)], scale="1.0 -1.0 1.0"))


# --------------------------------------------------------------------------
# the direction a dimer leaves in its CONTCAR
# --------------------------------------------------------------------------

AXIS = ["-0.23413006E-03  0.19390849E-08  0.86602090E+00", "0.0 0.0 -0.28897217E+00",
        "0.0 0.0 -0.28852437E+00", "0.0 0.0 -0.28852436E+00"]
PREDICTOR = ["", "           1", "   2.0", " 0.1 0.2 0.3 0.4"]
LATTICE_BLOCK = ["Lattice velocities and vectors", "  1", *["0 0 0"] * 3, "9 0 0", "0 9.5 0", "0 0 10"]


def _dimer_contcar(tmp_path, tail):
    fract = [np.array(xyz) / [9.0, 9.5, 10.0] + 3e-5 for _, xyz in NH3]  # other rounding only
    return _write_poscar(tmp_path / "CONTCAR", np.diag([9.0, 9.5, 10.0]), "NHHH", fract, tail=tail)


@pytest.mark.parametrize("head", [[""], [" "], ["Cartesian"], [*LATTICE_BLOCK, ""]])
@pytest.mark.parametrize("rest", [[], PREDICTOR])
def test_a_dimer_contcar_gives_the_axis_it_holds(tmp_path, head, rest):
    path = _dimer_contcar(tmp_path, [*head, *AXIS, *rest])
    mode = modes.mode_for(_nh3_cell(), path)
    assert "velocity block of CONTCAR" in mode.source
    assert mode.vectors[:, 2] == pytest.approx([0.3, -0.1, -0.1, -0.1], abs=2e-3)
    messages = writer.validate(_nh3_cell(), {"task": "Reaction path (IRC)", "mode_source": path, "kpoint_mode": "Gamma-only"})
    assert any("velocity block of CONTCAR" in message for message in messages)


def test_direct_velocities_are_in_lattice_vectors(tmp_path):
    direct = ["0 0 0.03", "0 0 -0.01", "0 0 -0.01", "0.01 0 0"]
    mode = modes.mode_for(_nh3_cell(), _dimer_contcar(tmp_path, ["Direct", *direct]))
    assert mode.vectors[0] == pytest.approx([0, 0, 0.3], abs=1e-9)
    assert mode.vectors[3] == pytest.approx([0.09, 0, 0], abs=1e-9)


@pytest.mark.parametrize("tail", [[], ["", *["0.0 0.0 0.0"] * 4], ["", *AXIS[:2]]])
def test_a_structure_that_coincides_without_an_axis_is_refused(tmp_path, tail):
    with pytest.raises(ValueError, match="the two structures coincide"):
        modes.mode_for(_nh3_cell(), _dimer_contcar(tmp_path, tail))


@real_samples
def test_the_real_dimer_contcar_gives_its_axis():
    path = os.path.join(REAL, "nh3_dimer", "CONTCAR")
    end = modes.read_poscar(path)
    cell = _cell(end.lattice, [(el, np.round(f, 4)) for el, f in zip(end.species, end.fract)])
    vectors = modes.mode_for(cell, path).vectors
    cosine = np.sum(vectors * end.velocities) / np.linalg.norm(vectors) / np.linalg.norm(end.velocities)
    assert cosine == pytest.approx(1.0, abs=1e-9)


# --------------------------------------------------------------------------
# modes of an OUTCAR
# --------------------------------------------------------------------------

MASSES = "   ions per type =               1   3\n  POMASS =   14.001; ZVAL   =    5.000    mass and valenz\n   POMASS =  14.00  1.00\n"
TITLE = " Eigenvectors and eigenvalues of the dynamical matrix\n ----------------------------------------------------\n\n\n"
DIVIDED = " Eigenvectors after division by SQRT(mass)\n\n" + TITLE
MODE = "   1 f/i=    25.000000 THz   157.079633 2PiTHz  833.910238 cm-1   103.391693 meV\n             X         Y         Z           dx          dy          dz\n"


def _mode_text(dz):
    rows = ["  {:10.6f}{:10.6f}{:10.6f}  {:10.6f}{:10.6f}{:10.6f}".format(*xyz, 0, 0, z) for (_, xyz), z in zip(NH3, dz)]
    return MODE + "\n".join(rows) + "\n\n"


def _outcar_direction(tmp_path, text):
    path = tmp_path / "OUTCAR"
    path.write_text(text, encoding="utf-8")
    return modes.mode_for(_nh3_cell(), str(path)).vectors[:, 2]


def test_eigenvectors_are_divided_by_the_root_of_the_masses(tmp_path):
    # all four atoms moving together, as an eigenvector: 1 x sqrt(m)
    rigid = _mode_text([0.1 * 14.0**0.5, 0.1, 0.1, 0.1])
    assert _outcar_direction(tmp_path, MASSES + TITLE + rigid) == pytest.approx([0.3] * 4, abs=1e-5)
    # without the masses the standard ones are used
    assert _outcar_direction(tmp_path, TITLE + rigid) == pytest.approx([0.3] * 4, abs=2e-3)


def test_the_block_vasp_divided_itself_is_used_as_it_is(tmp_path):
    raw, own = _mode_text([0.9, -0.3, -0.3, -0.3]), _mode_text([0.06, -0.2, -0.2, -0.2])
    vectors = _outcar_direction(tmp_path, MASSES + TITLE + raw + DIVIDED + own)
    assert vectors == pytest.approx([0.09, -0.3, -0.3, -0.3], abs=1e-6)


def test_masses_printed_without_a_space_between_them():
    lines = ["   ions per type =   2   1", "   POMASS = 196.97207.20"]
    assert modes._outcar_masses(lines, 3) == pytest.approx([196.97, 196.97, 207.20])
    assert modes._outcar_masses(lines, 4) is None


@real_samples
def test_the_real_acoustic_modes_are_rigid_translations():
    with open(os.path.join(REAL, "sic_phonon_gamma", "OUTCAR"), encoding="utf-8") as handle:
        lines = handle.read().splitlines()
    found, divided = modes._read_modes(lines, "OUTCAR")
    assert not divided
    for _, _, _, vectors in found[3:]:
        moved = vectors / np.sqrt(modes._outcar_masses(lines, 2))[:, None]
        assert moved[0] == pytest.approx(moved[1], abs=2e-4)
