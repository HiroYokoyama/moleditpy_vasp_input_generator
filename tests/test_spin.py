"""Spin treatment and initial moments.

The expected tags follow inputs that ran with VASP 6.5.1 (the VASP Result
Analyzer's sample_outputs: o2_spinflip, fe_noncolin_scf, au_soc_scf).
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vasp_input_generator import cell_model as cm  # noqa: E402
from vasp_input_generator import writer  # noqa: E402

from test_writer import incar_tags  # noqa: E402

COLLINEAR, NONCOLLINEAR, SOC = writer.SPIN_MODES[1:]


def test_legacy_ispin_switch_still_means_collinear():
    assert writer.spin_mode({"ispin": True}) == COLLINEAR
    assert writer.spin_mode({"ispin": False}) == writer.SPIN_MODES[0]
    assert writer.spin_mode({"ispin": False, "spin_mode": SOC}) == SOC


def test_collinear_moments_typed_per_species_like_o2_triplet():
    tags = incar_tags(
        writer.build_incar({"spin_mode": COLLINEAR, "magmom_species": "O=1"}, [("O", 2)])
    )
    assert tags["ISPIN"] == "2"
    assert tags["MAGMOM"] == "2*1.0"


def test_typed_moment_overrides_guess_for_that_species_only():
    tags = incar_tags(
        writer.build_incar(
            {"spin_mode": COLLINEAR, "magmom_species": "Fe=3"}, [("Fe", 2), ("O", 3)]
        )
    )
    assert tags["MAGMOM"] == "2*3.0 3*0.6"


def test_unlisted_species_are_zero_without_guess():
    tags = incar_tags(
        writer.build_incar(
            {"spin_mode": COLLINEAR, "magmom_species": "Fe=3", "magmom_auto": False},
            [("Fe", 1), ("O", 1)],
        )
    )
    assert tags["MAGMOM"] == "1*3.0 1*0.0"


def test_collinear_without_guess_or_moments_leaves_magmom_to_vasp():
    tags = incar_tags(writer.build_incar({"spin_mode": COLLINEAR, "magmom_auto": False}, [("Fe", 1)]))
    assert "MAGMOM" not in tags


def test_noncollinear_like_fe_noncolin_scf():
    tags = incar_tags(
        writer.build_incar({"spin_mode": NONCOLLINEAR, "magmom_species": "Fe=3"}, [("Fe", 1)])
    )
    assert tags["LNONCOLLINEAR"] == ".TRUE."
    assert tags["GGA_COMPAT"] == ".FALSE."
    assert tags["MAGMOM"].split() == ["0", "0", "3.0"]
    assert "ISPIN" not in tags


def test_soc_like_au_soc_scf_writes_three_zeros_per_atom():
    tags = incar_tags(
        writer.build_incar({"spin_mode": SOC, "magmom_species": "Au=0"}, [("Au", 1)])
    )
    assert tags["LSORBIT"] == ".TRUE."
    assert tags["GGA_COMPAT"] == ".FALSE."
    assert tags["MAGMOM"] == "3*0"


def test_noncollinear_magmom_has_three_values_per_atom_even_without_guess():
    tags = incar_tags(
        writer.build_incar({"spin_mode": SOC, "magmom_auto": False}, [("Si", 2), ("O", 4)])
    )
    total = 0
    for chunk in tags["MAGMOM"].split():
        count, star, _value = chunk.partition("*")
        total += int(count) if star else 1
    assert total == 3 * 6


def test_bad_moment_text_is_an_input_error():
    with pytest.raises(ValueError, match="Element=number"):
        writer.build_incar({"spin_mode": COLLINEAR, "magmom_species": "Fe:3"}, [("Fe", 1)])


def test_noncollinear_warns_about_vasp_ncl():
    cell = cm.cell_from_molecule(["O", "O"], [[0, 0, 0], [1.21, 0, 0]], padding=6.0)
    messages = writer.validate(cell, {"spin_mode": SOC, "kpoint_mode": "Gamma-only"})
    assert any("vasp_ncl" in message for message in messages)
