"""The user's own POTCAR library: assembly, ENMAX check and NELECT.

The POTCAR files here are synthetic headers written by the test; real POTCARs
are licensed VASP data and never belong in this repository.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vasp_input_generator import cell_model as cm  # noqa: E402
from vasp_input_generator import potentials, writer  # noqa: E402

from test_writer import incar_tags  # noqa: E402


def _fake_potcar(folder, name, element, enmax, zval, functional="PBE"):
    os.makedirs(os.path.join(folder, name), exist_ok=True)
    path = os.path.join(folder, name, "POTCAR")
    with open(path, "w", encoding="ascii", newline="\n") as handle:
        handle.write(
            f"  PAW_{functional} {name} 01Jan2000\n"
            f"  {zval:.10f}\n"
            " parameters from PSCTR are:\n"
            f"   VRHFIN ={element}: synthetic test header\n"
            f"   TITEL  = PAW_{functional} {name} 01Jan2000\n"
            f"   POMASS =   10.000; ZVAL   =    {zval:.3f}    mass and valenz\n"
            f"   ENMAX  =  {enmax:.3f}; ENMIN  =  {enmax * 0.75:.3f} eV\n"
            " END of PSCTR-controll parameters\n"
            " End of Dataset\n"
        )
    return path


@pytest.fixture
def library(tmp_path):
    pbe = tmp_path / "potpaw_PBE.64"
    lda = tmp_path / "potpaw_LDA.64"
    _fake_potcar(str(pbe), "Fe_pv", "Fe", 293.238, 14.0)
    _fake_potcar(str(pbe), "O", "O", 400.0, 6.0)
    _fake_potcar(str(pbe), "H", "H", 250.0, 1.0)
    _fake_potcar(str(lda), "O", "O", 410.0, 6.0, functional="LDA")
    return str(tmp_path)


@pytest.fixture
def water():
    return cm.cell_from_molecule(
        ["O", "H", "H"], [[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]], padding=6.0
    )


def _settings(library, **extra):
    return {"potcar_library": library, "kpoint_mode": "Gamma-only", **extra}


def test_header_values_are_read(library):
    info = potentials.read_potcar_header(os.path.join(library, "potpaw_PBE.64", "Fe_pv", "POTCAR"))
    assert info.name == "Fe_pv"
    assert info.titel == "PAW_PBE Fe_pv 01Jan2000"
    assert info.enmax == pytest.approx(293.238)
    assert info.zval == pytest.approx(14.0)


def test_functional_picks_the_matching_set(library):
    assert "potpaw_PBE" in potentials.find_potcar(library, "O", "PBE (POTCAR default)")
    assert "potpaw_LDA" in potentials.find_potcar(library, "O", "LDA (CA)")
    assert potentials.find_potcar(library, "Xx", "PBE") is None


def test_potcar_is_assembled_in_poscar_order(library, water):
    files = writer.build_all(water, _settings(library, encut=500.0))
    assert list(files) == ["INCAR", "KPOINTS", "POSCAR", "POTCAR", "POTCAR.readme"]
    titles = [line.split("=")[1].strip() for line in files["POTCAR"].splitlines() if "TITEL" in line]
    assert titles == ["PAW_PBE O 01Jan2000", "PAW_PBE H 01Jan2000"]
    assert "ENMAX =   400.0 eV" in files["POTCAR.readme"]
    assert "POTCAR" in writer.build_preview(water, _settings(library))


def test_no_library_keeps_the_notes_only(water):
    files = writer.build_all(water, {"kpoint_mode": "Gamma-only"})
    assert "POTCAR" not in files
    assert "cat " in files["POTCAR.readme"]


def test_a_missing_potential_writes_no_partial_potcar(library):
    cell = cm.cell_from_molecule(["C", "O"], [[0, 0, 0], [1.13, 0, 0]], padding=6.0)
    files = writer.build_all(cell, _settings(library))
    assert "POTCAR" not in files
    assert "Not found in the POTCAR library" in files["POTCAR.readme"]
    messages = writer.validate(cell, _settings(library))
    assert any("Not in the POTCAR library: C" in message for message in messages)


def test_nelect_for_a_charged_cell(library, water):
    tags = incar_tags(writer.build_all(water, _settings(library, net_charge=1))["INCAR"])
    assert float(tags["NELECT"]) == pytest.approx(6 + 2 * 1 - 1)
    neutral = incar_tags(writer.build_all(water, _settings(library))["INCAR"])
    assert "NELECT" not in neutral


def test_charge_without_library_asks_for_nelect(water):
    messages = writer.validate(water, {"kpoint_mode": "Gamma-only", "net_charge": -1})
    assert any("set NELECT" in message for message in messages)


def test_encut_checked_against_the_largest_enmax(library, water):
    low = writer.validate(water, _settings(library, encut=350.0))
    assert any("below the largest ENMAX" in message and "O)" in message for message in low)
    ok = writer.validate(water, _settings(library, encut=450.0))
    assert not any("ENMAX" in message for message in ok)
    cell_relax = writer.validate(water, _settings(library, encut=450.0, task="Relax ions + cell"))
    assert any("1.3 x ENMAX (520 eV)" in message for message in cell_relax)


def test_dialog_charge_follows_the_molecule_unless_typed(qapp, library):
    from shared_fixtures import _FakeMol  # noqa: PLC0415
    from vasp_input_generator.main_dialog import VaspInputDialog  # noqa: PLC0415

    mol = _FakeMol(["O", "H", "H"], [[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]])
    settings = {**writer.default_settings(), "potcar_library": library, "kpoint_mode": "Gamma-only"}
    dlg = VaspInputDialog(persistent_settings=settings, get_molecule=lambda: mol)
    try:
        assert dlg.persistent_settings["net_charge"] == 0
        assert not dlg.charge_spin.isEnabled()
        dlg.charge_from_molecule_check.setChecked(False)
        dlg.charge_spin.setValue(-1)
        assert dlg.persistent_settings["net_charge"] == -1
        assert "NELECT  = 9" in dlg.preview.toPlainText()
        assert "POTCAR.readme" in dlg._files() and "POTCAR" in dlg._files()
    finally:
        dlg.deleteLater()
