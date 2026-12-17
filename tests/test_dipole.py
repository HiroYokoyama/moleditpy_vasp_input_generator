"""Dipole correction for slabs and molecules."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vasp_input_generator import cell_model as cm  # noqa: E402
from vasp_input_generator import writer  # noqa: E402

from test_kpath import _cell  # noqa: E402
from test_writer import incar_tags  # noqa: E402

SLAB, MOLECULE = writer.DIPOLE_MODES[1:]


def _slab(heights):
    lattice = np.diag([3.0, 3.0, 25.0])
    return _cell(lattice, [("Pt", (0.0, 0.0, h)) for h in heights], source="slab")


def test_slab_dipole_tags_and_centre():
    cell = _slab([0.10, 0.18, 0.26])
    tags = incar_tags(writer.build_all(cell, {"dipole": SLAB})["INCAR"])
    assert tags["LDIPOL"] == ".TRUE."
    assert tags["IDIPOL"] == "3"
    assert float(tags["DIPOL"].split()[2]) == pytest.approx(0.18, abs=1e-3)


def test_centre_of_a_slab_straddling_c_zero_is_inside_the_slab():
    centre = writer.dipole_centre(_slab([0.95, 0.03, 0.11]))
    assert centre[2] == pytest.approx(0.03, abs=0.01)


def test_molecule_dipole_uses_idipol_4():
    cell = cm.cell_from_molecule(["O", "H", "H"], [[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]], padding=6.0)
    tags = incar_tags(writer.build_all(cell, {"dipole": MOLECULE, "kpoint_mode": "Gamma-only"})["INCAR"])
    assert tags["IDIPOL"] == "4"
    assert len(tags["DIPOL"].split()) == 3


def test_no_dipole_by_default():
    tags = incar_tags(writer.build_all(_slab([0.1, 0.2]), {"kmesh": [4, 4, 1]})["INCAR"])
    assert "IDIPOL" not in tags and "LDIPOL" not in tags


def test_mode_mismatches_are_flagged():
    molecule = cm.cell_from_molecule(["H", "H"], [[0, 0, 0], [0.74, 0, 0]], padding=6.0)
    messages = writer.validate(molecule, {"dipole": SLAB, "kpoint_mode": "Gamma-only"})
    assert any("no vacuum layer along c" in message for message in messages)
    slab_messages = writer.validate(_slab([0.1, 0.2]), {"dipole": MOLECULE, "kmesh": [4, 4, 1]})
    assert any("IDIPOL=4" in message for message in slab_messages)
