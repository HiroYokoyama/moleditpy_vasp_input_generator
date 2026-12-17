"""DFT+U and LMAXMIX."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vasp_input_generator import cell_model as cm  # noqa: E402
from vasp_input_generator import potentials, writer  # noqa: E402

from test_writer import incar_tags  # noqa: E402

FEO = [("Fe", 2), ("O", 2)]


def test_ldau_writes_dudarev_arrays_in_poscar_order():
    tags = incar_tags(writer.build_incar({"ldau": True, "ldau_values": "Fe=4.0"}, FEO))
    assert tags["LDAU"] == ".TRUE."
    assert tags["LDAUTYPE"] == "2"
    assert tags["LDAUL"] == "2 -1"
    assert tags["LDAUU"] == "4.0 0.0"
    assert tags["LDAUJ"] == "0.0 0.0"
    assert tags["LMAXMIX"] == "4"


def test_ldau_shell_follows_the_element():
    assert potentials.hubbard_l("Ce") == 3
    assert potentials.hubbard_l("Ni") == 2
    assert potentials.hubbard_l("O") == 1
    tags = incar_tags(
        writer.build_incar({"ldau": True, "ldau_values": "Ce=5 O=6"}, [("Ce", 1), ("O", 2)])
    )
    assert tags["LDAUL"] == "3 1"
    assert tags["LMAXMIX"] == "6"


def test_ldau_off_writes_nothing_even_with_values():
    tags = incar_tags(writer.build_incar({"ldau": False, "ldau_values": "Fe=4"}, FEO))
    assert not any(key.startswith("LDAU") for key in tags)
    assert "LMAXMIX" not in tags


def test_band_run_from_chgcar_raises_lmaxmix_for_d_metals():
    tags = incar_tags(writer.build_incar({"task": "Band structure (non-SCF)"}, [("Au", 1)]))
    assert tags["LMAXMIX"] == "4"
    tags = incar_tags(writer.build_incar({"task": "Band structure (non-SCF)"}, [("Si", 2)]))
    assert "LMAXMIX" not in tags


def test_ldau_warnings():
    cell = cm.cell_from_molecule(["Fe", "O"], [[0, 0, 0], [1.6, 0, 0]], padding=6.0)
    empty = writer.validate(cell, {"ldau": True, "ldau_values": "", "kpoint_mode": "Gamma-only"})
    assert any("no species has a U" in message for message in empty)
    stray = writer.validate(cell, {"ldau": True, "ldau_values": "Ni=6", "kpoint_mode": "Gamma-only"})
    assert any("Ni, which is not in the structure" in message for message in stray)
