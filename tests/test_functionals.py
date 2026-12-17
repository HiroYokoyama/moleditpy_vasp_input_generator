"""Hybrid and meta-GGA functionals, and the hybrid band-structure KPOINTS.

The hybrid tags follow the Si HSE06 runs in the VASP Result Analyzer's
sample_outputs (si_hse_scf, si_hse_bands), which ran with VASP 6.5.1.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vasp_input_generator import kpath, writer  # noqa: E402

from test_kpath import _si  # noqa: E402
from test_writer import incar_tags  # noqa: E402

BAND = "Band structure (non-SCF)"


def test_hse06_matches_the_si_hse_scf_run():
    tags = incar_tags(writer.build_incar({"functional": writer.HSE06, "algo": "Normal"}))
    assert tags["LHFCALC"] == ".TRUE."
    assert tags["HFSCREEN"] == "0.2"
    assert tags["ALGO"] == "Damped"
    assert tags["TIME"] == "0.4"
    assert "GGA" not in tags


def test_incar_never_repeats_a_tag_the_functional_replaces():
    text = writer.build_incar({"functional": writer.PBE0})
    keys = [line.split("=")[0].strip() for line in text.splitlines() if "=" in line]
    assert keys.count("ALGO") == 1
    assert "HFSCREEN" not in keys


@pytest.mark.parametrize("functional,metagga", [(writer.SCAN, "SCAN"), (writer.R2SCAN, "R2SCAN")])
def test_meta_gga_tags(functional, metagga):
    tags = incar_tags(writer.build_incar({"functional": functional}))
    assert tags["METAGGA"] == metagga
    assert tags["LASPH"] == ".TRUE."
    assert "GGA" not in tags


def test_hybrid_band_run_never_fixes_the_density():
    tags = incar_tags(writer.build_incar({"functional": writer.HSE06, "task": BAND}))
    assert "ICHARG" not in tags
    assert incar_tags(writer.build_incar({"task": BAND}))["ICHARG"] == "11"


def test_hybrid_with_line_mode_is_refused():
    settings = {"functional": writer.HSE06, "task": BAND, "kpoint_mode": writer.LINE_MODE}
    with pytest.raises(ValueError, match="zero-weight"):
        writer.build_all(_si(), settings)


def test_full_mesh_pairs_k_with_minus_k_and_keeps_total_weight():
    points = kpath.full_mesh((4, 4, 4))
    assert sum(weight for _, weight in points) == 64
    assert len(points) < 64
    assert all(-0.5 < c <= 0.5 for point, _ in points for c in point)
    plain = kpath.full_mesh((3, 3, 3), time_reversal=False)
    assert len(plain) == 27 and {weight for _, weight in plain} == {1}


def test_zero_weight_kpoints_layout_like_si_hse_bands():
    settings = {
        "functional": writer.HSE06,
        "task": BAND,
        "kpoint_mode": writer.ZERO_WEIGHT,
        "kmesh": [4, 4, 4],
        "kpath_points": 5,
    }
    text = writer.build_kpoints(_si(), settings)
    lines = text.splitlines()
    assert lines[2] == "Reciprocal"
    rows = [line.split("!")[0].split() for line in lines[3:]]
    assert int(lines[1]) == len(rows)
    weights = [int(row[3]) for row in rows]
    assert sum(weights) == 64
    zero = [w for w in weights if w == 0]
    assert zero and weights[-len(zero):] == zero  # the path comes after the mesh
    assert "! \\Gamma" in text


def test_path_points_share_corners_within_a_run():
    path = kpath.path_for(_si())
    points = kpath.path_points(path, 5)
    labelled = [label for _, label in points if label]
    expected = sum(len(run) for run in path.segments)
    assert len(labelled) == expected


def test_hybrid_band_without_zero_weight_mode_is_flagged():
    messages = writer.validate(
        _si(), {"functional": writer.HSE06, "task": BAND, "kpoint_mode": "Gamma-centred mesh"}
    )
    assert any("zero-weight" in message for message in messages)


def test_dialog_picks_the_band_path_for_the_functional(qapp):
    from test_dialog import _FakeMol  # noqa: PLC0415
    from vasp_input_generator.main_dialog import VaspInputDialog  # noqa: PLC0415

    mol = _FakeMol(["O", "H", "H"], [[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]])
    dlg = VaspInputDialog(persistent_settings=writer.default_settings(), get_molecule=lambda: mol)
    try:
        dlg.task_combo.setCurrentText(BAND)
        dlg._task_picked()
        assert dlg.kmode_combo.currentText() == writer.LINE_MODE
        dlg.functional_combo.setCurrentText(writer.HSE06)
        dlg._task_picked()
        assert dlg.kmode_combo.currentText() == writer.ZERO_WEIGHT
        dlg.task_combo.setCurrentText("Single point (SCF)")
        dlg._task_picked()
        assert dlg.kmode_combo.currentText() == writer.KPOINT_MODES[1]
    finally:
        dlg.deleteLater()
