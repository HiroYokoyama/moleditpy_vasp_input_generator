"""Run types beyond SCF/relax/NVT, checked against inputs that ran with VASP 6.5.1.

The expected tags are those of the VASP Result Analyzer's sample_outputs
(si_md_nve, si_phonon_fd, sic_phonon_gamma, si_optics, nh3_dimer, nh3_irc);
NPT follows the VASP wiki's NpT example.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vasp_input_generator import cell_model as cm  # noqa: E402
from vasp_input_generator import modes, writer  # noqa: E402

from test_kpath import _si  # noqa: E402
from test_writer import incar_tags  # noqa: E402

NH3 = [
    ("N", [4.5, 4.75, 5.0]),
    ("H", [5.5, 4.75, 5.0]),
    ("H", [4.0, 5.616025, 5.0]),
    ("H", [4.0, 3.883975, 5.0]),
]


def _tags(task, counts=(("Si", 2),), **extra):
    return incar_tags(writer.build_incar({"task": task, **extra}, list(counts)))


def test_nve_like_si_md_nve():
    tags = _tags("Molecular dynamics (NVE)", nsw=30, potim=2.0, temperature=300.0)
    assert {k: tags[k] for k in ("IBRION", "MDALGO", "ANDERSEN_PROB", "NSW", "POTIM", "TEBEG", "ISYM")} == {
        "IBRION": "0",
        "MDALGO": "1",
        "ANDERSEN_PROB": "0",
        "NSW": "30",
        "POTIM": "2",
        "TEBEG": "300",
        "ISYM": "0",
    }


def test_npt_langevin_like_the_wiki_example():
    tags = _tags("Molecular dynamics (NPT)", counts=[("Si", 8), ("O", 16), ("H", 2)], pressure=10.0)
    assert tags["MDALGO"] == "3"
    assert tags["ISIF"] == "3"
    assert tags["LANGEVIN_GAMMA"] == "10.0 10.0 10.0"
    assert tags["LANGEVIN_GAMMA_L"] == "10"
    assert tags["PMASS"] == "1000"
    assert tags["PSTRESS"] == "10"


def test_finite_difference_phonons_like_si_phonon_fd():
    tags = _tags("Phonons (finite differences)")
    assert (tags["IBRION"], tags["POTIM"], tags["NFREE"], tags["NSW"]) == ("5", "0.015", "2", "1")
    assert float(tags["EDIFF"]) == pytest.approx(1e-8)


def test_dfpt_like_sic_phonon_gamma():
    tags = _tags("Phonons + dielectric (DFPT)")
    assert (tags["IBRION"], tags["LEPSILON"], tags["LREAL"]) == ("8", ".TRUE.", ".FALSE.")
    assert float(tags["EDIFF"]) == pytest.approx(1e-8)
    text = writer.build_incar({"task": "Phonons + dielectric (DFPT)"}, [("Si", 1)])
    assert [line.split("=")[0].strip() for line in text.splitlines()].count("LREAL") == 1


def test_a_tighter_ediff_is_kept_for_phonons():
    assert float(_tags("Phonons (finite differences)", ediff=1e-9)["EDIFF"]) == pytest.approx(1e-9)


def test_optics_like_si_optics_and_asks_for_nbands():
    tags = _tags("Optical properties (LOPTICS)")
    assert (tags["LOPTICS"], tags["CSHIFT"], tags["NEDOS"]) == (".TRUE.", "0.1", "2000")
    messages = writer.validate(_si(), {"task": "Optical properties (LOPTICS)"})
    assert any("NBANDS" in message for message in messages)
    quiet = writer.validate(_si(), {"task": "Optical properties (LOPTICS)", "extra_incar": "NBANDS = 24"})
    assert not any("NBANDS" in message for message in quiet)


@pytest.mark.parametrize(
    "task,ibrion", [("Transition state (improved dimer)", "44"), ("Reaction path (IRC)", "40")]
)
def test_dimer_and_irc_tags_like_the_nh3_runs(task, ibrion):
    tags = _tags(task, counts=[("N", 1), ("H", 3)], nsw=60)
    assert (tags["IBRION"], tags["NSW"], tags["ISYM"]) == (ibrion, "60", "0")
    assert float(tags["EDIFF"]) == pytest.approx(1e-7)


def _nh3_cell():
    lattice = np.diag([9.0, 9.5, 10.0])
    sites = tuple(
        cm.CellAtom(el, el, np.asarray(xyz) @ np.linalg.inv(lattice), np.asarray(xyz, float))
        for el, xyz in NH3
    )
    return cm.Cell("nh3", (9.0, 9.5, 10.0), (90.0, 90.0, 90.0), lattice, sites, source="cif")


def _write_end(tmp_path, dz):
    lines = ["NH3 displaced", "1.0", "9.0 0 0", "0 9.5 0", "0 0 10.0", "N H", "1 3", "Cartesian"]
    for (el, (x, y, z)), shift in zip(NH3, dz):
        lines.append(f"{x} {y} {z + shift}")
    path = tmp_path / "CONTCAR"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(path)


def test_dimer_direction_from_an_end_structure_goes_into_poscar(tmp_path):
    source = _write_end(tmp_path, [0.3, -0.1, -0.1, -0.1])
    settings = {"task": "Transition state (improved dimer)", "mode_source": source, "coord_mode": "Cartesian"}
    lines = writer.build_poscar(_nh3_cell(), settings).splitlines()
    block = lines[-4:]
    assert lines[-5] == ""
    vectors = np.array([[float(v) for v in line.split()] for line in block])
    # the same direction as the nh3_dimer POSCAR: N up 0.3, each H down 0.1
    assert vectors[:, 2] == pytest.approx([0.3, -0.1, -0.1, -0.1], abs=1e-6)
    assert vectors[:, :2] == pytest.approx(np.zeros((4, 2)), abs=1e-6)


def test_end_structure_with_other_atoms_is_an_input_error(tmp_path):
    path = tmp_path / "POSCAR"
    path.write_text("x\n1.0\n9 0 0\n0 9.5 0\n0 0 10\nN\n1\nCartesian\n0 0 0\n", encoding="utf-8")
    settings = {"task": "Reaction path (IRC)", "mode_source": str(path), "kpoint_mode": "Gamma-only"}
    with pytest.raises(ValueError, match="same atoms"):
        writer.build_all(_nh3_cell(), settings)


OUTCAR_TEMPLATE = """ Eigenvectors and eigenvalues of the dynamical matrix
 ----------------------------------------------------


   1 f  =   100.000000 THz   628.318531 2PiTHz 3335.640952 cm-1   413.566770 meV
             X         Y         Z           dx          dy          dz
{rows_a}

   2 f/i=    25.000000 THz   157.079633 2PiTHz  833.910238 cm-1   103.391693 meV
             X         Y         Z           dx          dy          dz
{rows_b}

   3 f/i=     0.100000 THz     0.628319 2PiTHz    3.335641 cm-1     0.413567 meV
             X         Y         Z           dx          dy          dz
{rows_a}

 Finite differences POTIM=  1.500000000000000E-002
"""


def test_largest_imaginary_mode_is_read_and_matched_by_position(tmp_path):
    # rows listed H, H, H, N: the reader must put N's vector first again
    order = [1, 2, 3, 0]
    # an eigenvector of the dynamical matrix: the displacement times sqrt(mass)
    z = [0.09 * 14.007**0.5, -0.03 * 1.008**0.5, -0.03 * 1.008**0.5, -0.03 * 1.008**0.5]

    def rows(values):
        return "\n".join(
            "  {:10.6f}{:10.6f}{:10.6f}  {:10.6f}{:10.6f}{:10.6f}".format(*NH3[i][1], 0.0, 0.0, values[i])
            for i in order
        )

    path = tmp_path / "OUTCAR"
    path.write_text(OUTCAR_TEMPLATE.format(rows_a=rows([0.5, 0.5, 0.5, 0.5]), rows_b=rows(z)), encoding="utf-8")
    mode = modes.mode_for(_nh3_cell(), str(path))
    assert "833.9i" in mode.source
    assert mode.vectors[:, 2] == pytest.approx([0.3, -0.1, -0.1, -0.1], abs=1e-4)


def test_outcar_without_a_real_imaginary_mode_is_refused(tmp_path):
    rows = "\n".join("  {:10.6f}{:10.6f}{:10.6f}  0 0 1".format(*xyz) for _, xyz in NH3)
    text = OUTCAR_TEMPLATE.replace("f/i=    25.000000", "f  =    25.000000").format(rows_a=rows, rows_b=rows)
    path = tmp_path / "OUTCAR"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="no imaginary mode"):
        modes.mode_for(_nh3_cell(), str(path))


def test_npt_on_a_molecule_is_flagged():
    cell = cm.cell_from_molecule(["H", "H"], [[0, 0, 0], [0.74, 0, 0]], padding=6.0)
    messages = writer.validate(cell, {"task": "Molecular dynamics (NPT)", "kpoint_mode": "Gamma-only"})
    assert any("Use NVT or NVE" in message for message in messages)


def test_dimer_without_a_mode_source_asks_for_one():
    messages = writer.validate(_nh3_cell(), {"task": "Transition state (improved dimer)", "kpoint_mode": "Gamma-only"})
    assert any("mode source" in message for message in messages)


REAL = os.path.join(
    os.path.dirname(__file__), "..", "..", "moleditpy_vasp_result_analyzer", "tests", "sample_outputs"
)


@pytest.mark.skipif(not os.path.isdir(REAL), reason="VASP Result Analyzer checkout not beside this one")
def test_real_nh3_dimer_poscar_reads_as_an_end_structure():
    end = modes.read_poscar(os.path.join(REAL, "nh3_dimer", "POSCAR"))
    assert end.species == ("N", "H", "H", "H")
    mode = modes.mode_for(_nh3_cell(), os.path.join(REAL, "nh3_dimer", "POSCAR"))
    assert np.argmax(np.abs(mode.vectors[:, 2])) == 0


@pytest.mark.skipif(not os.path.isdir(REAL), reason="VASP Result Analyzer checkout not beside this one")
def test_real_frequency_outcars_parse():
    si = modes.read_outcar_modes(os.path.join(REAL, "si_phonon_fd", "OUTCAR"))
    assert len(si) == 6 and si[0][0] == pytest.approx(515.135047)
    quartz = modes.read_outcar_modes(os.path.join(REAL, "sio2_quartz_dfpt", "OUTCAR"))
    assert len(quartz) == 27 and all(len(m[3]) == 9 for m in quartz)


MD_NVT = "Molecular dynamics (NVT)"


@pytest.mark.parametrize("task", [MD_NVT, "Molecular dynamics (NVE)"])
@pytest.mark.parametrize("mode", ["train", "refit", "run"])
def test_a_machine_learned_force_field_gets_the_stress(task, mode):
    """VASP stops ML_MODE = train with ISIF = 0, the default of an MD run."""
    assert _tags(task, extra_incar=f"ML_LMLFF = .TRUE.\nML_MODE = {mode}")["ISIF"] == "2"


def test_isif_of_other_md_runs_stays_as_it_was():
    assert "ISIF" not in _tags(MD_NVT)
    assert "ISIF" not in _tags(MD_NVT, extra_incar="ML_LMLFF = .FALSE.")
    npt = writer.build_incar(
        {"task": "Molecular dynamics (NPT)", "extra_incar": "ML_LMLFF = T\nML_MODE = train"}, [("Si", 2)]
    )
    assert npt.count("ISIF") == 1 and incar_tags(npt)["ISIF"] == "3"


def test_training_with_a_typed_isif_of_0_is_refused():
    settings = {"task": MD_NVT, "extra_incar": "ML_LMLFF = .TRUE.\nML_MODE = train\nISIF = 0"}
    with pytest.raises(ValueError, match="needs the stress"):
        writer.build_all(_si(), settings)
    settings["extra_incar"] = settings["extra_incar"].replace("train", "run")
    assert incar_tags(writer.build_all(_si(), settings)["INCAR"])["ISIF"] == "0"


@pytest.mark.parametrize("algo", ["EVGW0", "QPGW", "G0W0R", "evgw0r"])
def test_a_typed_gw_algorithm_leaves_out_what_gw_does_not_take(algo):
    """No NCORE; NELM would count GW iterations up to VASP 6.2; the default ISYM is 3."""
    settings = {"extra_incar": f"ALGO = {algo}\nNBANDS = 48"}
    tags = _tags("Single point (SCF)", **settings)
    assert tags["ALGO"] == algo
    assert not {"NCORE", "NELM", "ISYM"} & set(tags)
    assert any("NCORE is left out" in message for message in writer.validate(_si(), settings))
    typed = _tags("Single point (SCF)", extra_incar=f"ALGO = {algo}\nNELM = 1\nISYM = 0\nNCORE = 1")
    assert (typed["NELM"], typed["ISYM"], typed["NCORE"]) == ("1", "0", "1")


def test_exact_diagonalisation_keeps_ncore_and_isym():
    tags = _tags("Single point (SCF)", extra_incar="ALGO = Exact\nNELM = 1")
    assert (tags["NCORE"], tags["ISYM"], tags["NELM"]) == ("4", "2", "1")


def test_typed_exact_exchange_leaves_isym_to_vasp():
    assert "ISYM" not in _tags("Single point (SCF)", extra_incar="LHFCALC = .TRUE.")


@pytest.mark.parametrize("line", ["IBRION = 6", "ALGO = CHI", "ALGO = ACFDTR"])
def test_ncore_is_left_out_of_typed_phonon_and_response_runs(line):
    assert "NCORE" not in _tags("Single point (SCF)", extra_incar=line)
