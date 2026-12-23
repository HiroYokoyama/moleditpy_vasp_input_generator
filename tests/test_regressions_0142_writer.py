"""Regressions fixed after 0.14.1 in writer, potentials and kpath.

The VASP side is taken from its wiki and forum (docs/input-validation.md); no
VASP run and no licensed POTCAR data is involved.
"""

import os
import sys
import time
from dataclasses import replace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vasp_input_generator import cell_model as cm  # noqa: E402
from vasp_input_generator import kpath, potentials, writer  # noqa: E402

from shared_fixtures import CUBIC_CIF  # noqa: E402
from test_kpath import _cell, _si  # noqa: E402
from test_potcar_library import _fake_potcar  # noqa: E402
from test_writer import incar_tags  # noqa: E402

COLLINEAR, NONCOLLINEAR, SOC = writer.SPIN_MODES[1:]
TETRA = writer.SMEARING[3]
D3, D3BJ = "DFT-D3 (IVDW=11)", "DFT-D3(BJ) (IVDW=12)"
BAND, DFPT, FD = writer.TASKS[4], "Phonons + dielectric (DFPT)", "Phonons (finite differences)"
RELAX_CELL = "Relax ions + cell"


def _tags(counts=(("Si", 2),), cell=None, **settings):
    return incar_tags(writer.build_incar(settings, list(counts), cell))


def _said(cell, *parts, **settings):
    """True when one message holds every part."""
    return any(all(part in message for part in parts) for message in writer.validate(cell, settings))


def _molecule(padding=8.0, cubic=False):
    return cm.cell_from_molecule(
        ["O", "H", "H"], [[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]], padding=padding, cubic=cubic
    )


def _slab():
    return _cell(np.diag([3.0, 3.0, 25.0]), [("Pt", (0, 0, 0.4)), ("Pt", (0.5, 0.5, 0.5))])


def _iron():
    """bcc, conventional: two primitive cells."""
    return _cell(np.eye(3) * 2.87, [("Fe", (0, 0, 0)), ("Fe", (0.5, 0.5, 0.5))])


def _graphene():
    lattice = cm.cell_vectors((2.46, 2.46, 16.0), (90, 90, 120))
    return _cell(lattice, [("C", (1 / 3, 2 / 3, 0.5)), ("C", (2 / 3, 1 / 3, 0.5))])


# -- phonons ----------------------------------------------------------------


@pytest.mark.parametrize("task", writer.PHONON_TASKS)
def test_phonon_runs_leave_ncore_out_and_say_so(task):
    tags = _tags(task=task, ncore=4)
    assert "NCORE" not in tags
    assert tags["LREAL"] == ".FALSE."
    assert _said(_si(), "NCORE", task=task, ncore=4)
    assert not _said(_si(), "NCORE", task=task, ncore=1)
    assert _tags(ncore=4)["NCORE"] == "4"


@pytest.mark.parametrize("functional", writer.HYBRIDS + writer.META_GGAS)
def test_dfpt_refuses_hybrids_and_meta_ggas(functional):
    with pytest.raises(ValueError, match="finite differences"):
        writer.build_all(_si(), {"task": DFPT, "functional": functional})
    assert writer.input_errors(_si(), {"task": FD, "functional": functional}) == []


def test_dfpt_with_dispersion_is_flagged():
    assert _said(_si(), "no dispersion correction", task=DFPT, vdw=D3BJ)
    assert not _said(_si(), "dispersion correction", task=FD, vdw=D3BJ)


# -- functionals ------------------------------------------------------------


def test_needs_scf_bands():
    needing = [f for f in writer.FUNCTIONALS if writer.needs_scf_bands({"functional": f})]
    assert needing == [writer.HSE06, writer.PBE0, writer.SCAN, writer.R2SCAN]
    assert not writer.needs_scf_bands({})


@pytest.mark.parametrize("functional", writer.META_GGAS)
def test_meta_gga_bands_never_fix_the_density(functional):
    settings = {"functional": functional, "task": BAND}
    assert "ICHARG" not in _tags(**settings)
    with pytest.raises(ValueError, match="meta-GGA.*zero-weight"):
        writer.build_all(_si(), {**settings, "kpoint_mode": writer.LINE_MODE})
    writer.build_all(_si(), {**settings, "kpoint_mode": writer.ZERO_WEIGHT})
    assert _said(_si(), "meta-GGA band structure needs", **settings)
    assert not _said(_si(), "CHGCAR", **settings)


@pytest.mark.parametrize(
    "functional,vdw,expected",
    [
        (writer.HSE06, D3, {"VDW_SR": 1.129, "VDW_S8": 0.109}),
        (writer.HSE06, D3BJ, {"VDW_A1": 0.383, "VDW_S8": 2.310, "VDW_A2": 5.685}),
        (writer.R2SCAN, D3BJ, {"VDW_A1": 0.49484001, "VDW_S8": 0.78981345, "VDW_A2": 5.73083694}),
        ("PBE (POTCAR default)", D3BJ, {}),
        (writer.SCAN, D3, {}),
    ],
)
def test_published_d3_parameters(functional, vdw, expected):
    tags = _tags(functional=functional, vdw=vdw)
    written = {key: float(value) for key, value in tags.items() if key.startswith("VDW_")}
    assert written == pytest.approx(expected)
    assert not _said(_si(), "VASP has no", functional=functional, vdw=vdw)
    assert not _said(_si(), "rVV10", functional=functional, vdw=vdw)


@pytest.mark.parametrize(
    "functional,vdw,tag",
    [
        ("PBEsol", "TS (IVDW=2)", "VDW_SR"),
        ("RPBE", "DFT-D2 (IVDW=1)", "VDW_S6"),
        ("LDA (CA)", D3BJ, "VDW_A1"),
        (writer.HSE06, "DFT-D2 (IVDW=1)", "VDW_S6"),
        (writer.R2SCAN, D3, "VDW_SR"),
    ],
)
def test_dispersion_without_parameters_is_flagged(functional, vdw, tag):
    assert _said(_si(), "VASP has no", tag, functional=functional, vdw=vdw)
    typed = "\n".join(f"{name} = 1.0" for name in ("VDW_S6", "VDW_SR", "VDW_S8", "VDW_A1", "VDW_A2"))
    assert not _said(_si(), "VASP has no", functional=functional, vdw=vdw, extra_incar=typed)


def test_typed_damping_parameters_win():
    text = writer.build_incar({"functional": writer.HSE06, "vdw": D3, "extra_incar": "VDW_SR = 1.2"})
    assert text.count("VDW_SR") == 1 and "VDW_SR = 1.2" in text


@pytest.mark.parametrize(
    "algo,written", [("Normal", "Damped"), ("VeryFast", "Damped"), ("Damped", "Damped"), ("All", "All")]
)
def test_hybrid_keeps_an_algo_made_for_it(algo, written):
    tags = _tags(functional=writer.HSE06, algo=algo)
    assert tags["ALGO"] == written
    assert ("TIME" in tags) == (written == "Damped")


def test_hybrid_leaves_isym_to_vasp_unless_changed():
    assert "ISYM" not in _tags(functional=writer.HSE06)
    assert _tags(functional=writer.HSE06, isym=0)["ISYM"] == "0"
    assert _tags(functional=writer.HSE06, task="Relax ions").get("ISYM") is None
    assert _tags(functional=writer.HSE06, task="Molecular dynamics (NVT)")["ISYM"] == "0"


def test_lasph_for_hybrids_hubbard_and_noncollinear_runs():
    assert _tags(functional=writer.PBE0)["LASPH"] == ".TRUE."
    assert _tags([("Fe", 1)], ldau=True, ldau_values="Fe=4")["LASPH"] == ".TRUE."
    assert _tags([("Fe", 1)], spin_mode=SOC)["LASPH"] == ".TRUE."
    assert "LASPH" not in _tags([("Fe", 1)], spin_mode=COLLINEAR)
    text = writer.build_incar({"functional": writer.SCAN, "spin_mode": SOC}, [("Fe", 1)])
    assert text.count("LASPH") == 1


def test_pbe0_bands_name_hfrcut():
    settings = {"task": BAND, "kpoint_mode": writer.ZERO_WEIGHT}
    assert _said(_si(), "HFRCUT = -1", functional=writer.PBE0, **settings)
    assert not _said(_si(), "HFRCUT", functional=writer.HSE06, **settings)
    assert not _said(_si(), "HFRCUT", functional=writer.PBE0, extra_incar="HFRCUT = -1", **settings)


# -- spin, moments, U -------------------------------------------------------


def test_a_radical_without_spin_is_flagged():
    settings = {"kpoint_mode": "Gamma-only"}
    assert _said(_molecule(), "1 unpaired electron,", "ISPIN=2", molecule_multiplicity=2, **settings)
    assert _said(_molecule(), "2 unpaired electrons", molecule_multiplicity=3, **settings)
    for quiet in (
        {"molecule_multiplicity": 1},
        {"molecule_multiplicity": 2, "spin_mode": COLLINEAR},
        {"molecule_multiplicity": 2, "extra_incar": "ISPIN = 2"},
    ):
        assert not _said(_molecule(), "unpaired", **quiet, **settings)
    assert "ISPIN" not in _tags(molecule_multiplicity=2)
    assert writer.default_settings()["molecule_multiplicity"] == 1


def test_the_bare_atoms_of_a_recorded_crystal_are_no_radicals():
    """RDKit gives unbonded atoms radical electrons when a host sanitises the molecule."""
    crystal = replace(_si(), source="molecule_cell")
    assert not _said(crystal, "unpaired", molecule_multiplicity=9)
    assert _said(replace(_molecule(), source="manual"), "unpaired", molecule_multiplicity=2)


def test_no_message_has_an_em_dash():
    for cell in (_molecule(), _slab(), _iron(), cm.parse_cif(CUBIC_CIF)):
        for task in writer.TASKS:
            for mode in writer.KPOINT_MODES:
                settings = {"task": task, "kpoint_mode": mode, "encut": 250.0, "net_charge": 1,
                            "smearing": writer.SMEARING[1], "selective_dynamics": True, "frozen_indices": [0]}
                assert not _said(cell, "\u2014", **settings)


def test_spin_runs_ask_for_the_moments_per_atom():
    for mode in (COLLINEAR, NONCOLLINEAR, SOC):
        assert _tags([("Fe", 1)], spin_mode=mode)["LORBIT"] == "11"
    assert "LORBIT" not in _tags([("Fe", 1)])
    assert "LORBIT" not in _tags([("Fe", 1)], spin_mode=COLLINEAR, task="Molecular dynamics (NVT)")
    dos = writer.build_incar({"spin_mode": COLLINEAR, "task": "Density of states"}, [("Fe", 1)])
    assert dos.count("LORBIT") == 1


def test_lmaxmix_counts_every_species_where_the_density_is_read():
    ceria = [("Ce", 1), ("Fe", 1), ("O", 3)]
    on_iron = {"ldau": True, "ldau_values": "Fe=4"}
    assert _tags(ceria, **on_iron)["LMAXMIX"] == "4"
    assert _tags(ceria, task=BAND, **on_iron)["LMAXMIX"] == "6"
    assert _tags(ceria, spin_mode=NONCOLLINEAR, **on_iron)["LMAXMIX"] == "6"
    assert _tags(ceria, extra_incar="ICHARG = 11", **on_iron)["LMAXMIX"] == "6"


@pytest.mark.parametrize("values", ["", "Fe=0", "Ni=5"])
def test_hubbard_without_a_value_behaves_like_off(values):
    assert _tags([("Fe", 1)], ldau=True, ldau_values=values) == _tags([("Fe", 1)])
    assert _tags([("Fe", 1)], ldau=True, ldau_values=values, task=BAND)["LMAXMIX"] == "4"


@pytest.mark.parametrize("key,switch", [("magmom_species", {"spin_mode": COLLINEAR}), ("ldau_values", {"ldau": True})])
def test_an_element_given_twice_is_refused(key, switch):
    with pytest.raises(ValueError, match="Fe is given twice"):
        _tags([("Fe", 2)], **{key: "Fe=3 Fe=-3"}, **switch)


# -- structure and corrections ------------------------------------------------


def test_cell_relaxation_with_vacuum_is_flagged():
    assert _said(_molecule(), "shrinks the vacuum", task=RELAX_CELL, kpoint_mode="Gamma-only")
    assert _said(_slab(), "shrinks the vacuum", task=RELAX_CELL, kmesh=[8, 8, 1])
    assert not _said(_si(), "shrinks the vacuum", task=RELAX_CELL)
    assert not _said(_slab(), "shrinks the vacuum", task="Relax ions", kmesh=[8, 8, 1])


def test_ldipol_is_left_out_of_a_charged_cell_that_is_not_cubic():
    settings = {"dipole": writer.DIPOLE_MODES[2], "kpoint_mode": "Gamma-only", "net_charge": 1}
    box, cube = _molecule(), _molecule(cubic=True)
    tags = incar_tags(writer.build_all(box, settings)["INCAR"])
    assert "LDIPOL" not in tags
    assert tags["IDIPOL"] == "4" and len(tags["DIPOL"].split()) == 3
    assert _said(box, "LDIPOL", "Force a cubic box", **settings)
    assert incar_tags(writer.build_all(cube, settings)["INCAR"])["LDIPOL"] == ".TRUE."
    assert not _said(cube, "LDIPOL", **settings)
    neutral = {**settings, "net_charge": 0}
    assert incar_tags(writer.build_all(box, neutral)["INCAR"])["LDIPOL"] == ".TRUE."
    # the correction is only recommended together with the cubic box it needs
    assert _said(box, "NELECT", "cubic box", kpoint_mode="Gamma-only", net_charge=1)
    slab = {"dipole": writer.DIPOLE_MODES[1], "kmesh": [8, 8, 1], "net_charge": -1}
    assert "LDIPOL" not in incar_tags(writer.build_all(_slab(), slab)["INCAR"])
    assert not _said(_slab(), "cubic box", **slab)


@pytest.mark.parametrize("source", ["manual", "molecule_cell"])
def test_selection_freezes_atoms_of_a_typed_in_or_recorded_cell(source):
    lattice = np.diag([4.0, 4.0, 15.0])
    atoms = tuple(
        cm.CellAtom("Cu", "Cu", np.array([0, 0, z / 15]), np.array([0, 0, z]), 1.0, index)
        for index, z in enumerate((0.0, 2.0, 4.0))
    )
    cell = cm.Cell("slab", (4.0, 4.0, 15.0), (90.0, 90.0, 90.0), lattice, atoms, source=source)
    settings = {"selective_dynamics": True, "frozen_indices": [0, 2], "kmesh": [6, 6, 1]}
    assert writer.frozen_cell_indices(cell, settings) == {0, 2}
    assert writer.build_poscar(cell, settings).count("F   F   F") == 2
    assert not _said(cell, "CIF", **settings)
    assert _said(cm.parse_cif(CUBIC_CIF), "CIF", "nothing is frozen", **settings)


# -- k-points -----------------------------------------------------------------


def test_folded_cells():
    assert writer.folded_cells(_si()) == 1
    assert writer.folded_cells(_iron()) == 2
    assert writer.folded_cells(cm.make_supercell(_si(), (2, 2, 1))) == 4
    # 0.05 A off the centring is a distortion, not a translation
    bent = _cell(np.eye(3) * 2.87, [("Fe", (0, 0, 0)), ("Fe", (0.5, 0.5, 0.5 + 0.05 / 2.87))])
    assert writer.folded_cells(bent) == 1
    ordered = _cell(np.eye(3) * 2.9, [("Fe", (0, 0, 0)), ("Al", (0.5, 0.5, 0.5))])
    assert writer.folded_cells(ordered) == 1


def test_folded_cells_agrees_with_the_shared_module_and_is_cached():
    cell = cm.make_supercell(_iron(), (2, 1, 1))
    assert writer.folded_cells(cell) == 1 + len(cm.translation_symmetries(cell, tolerance=0.02))
    big = cm.make_supercell(_si(), (4, 4, 4))
    assert writer.folded_cells(big) == 64
    start = time.perf_counter()
    for _ in range(20):
        writer.folded_cells(big)
    assert time.perf_counter() - start < 1.0


def test_folded_bands_are_flagged():
    settings = {"task": BAND, "kpoint_mode": writer.LINE_MODE}
    assert _said(_iron(), "2 primitive cells", "Reduce to the primitive cell", **settings)
    assert not _said(cm.primitive_cell(_iron()), "primitive cells", **settings)
    assert not _said(_iron(), "primitive cells", kmesh=[8, 8, 8])


def test_nearly_cubic_cells_get_no_cubic_path():
    for angle, wrong in ((89.6, "simple cubic"), (59.6, "fcc")):
        cell = _cell(cm.cell_vectors((4.0, 4.0, 4.0), (angle,) * 3), [("Bi", (0, 0, 0))])
        assert kpath.path_for(cell).lattice != wrong
    rounded = _cell(cm.cell_vectors((4.0, 4.0, 4.0), (60.02,) * 3), [("Cu", (0, 0, 0))])
    assert kpath.path_for(rounded).lattice == "fcc"


def test_even_monkhorst_pack_mesh_on_hexagonal_and_fcc_cells():
    mp = "Monkhorst-Pack mesh"
    assert _said(_si(), "Gamma-centred", kpoint_mode=mp, kmesh=[4, 4, 4])
    assert _said(_graphene(), "Gamma-centred", kpoint_mode=mp, kmesh=[6, 6, 1])
    assert not _said(_graphene(), "Gamma-centred", kpoint_mode=mp, kmesh=[5, 5, 1])
    assert not _said(_iron(), "Gamma-centred", kpoint_mode=mp, kmesh=[4, 4, 4])
    assert not _said(_si(), "Gamma-centred", kmesh=[4, 4, 4])


def test_tetrahedron_with_a_zero_weight_path_is_refused():
    settings = {"functional": writer.HSE06, "task": BAND, "kpoint_mode": writer.ZERO_WEIGHT}
    with pytest.raises(ValueError, match="zero-weight"):
        writer.build_all(_si(), {**settings, "smearing": TETRA})
    with pytest.raises(ValueError, match="zero-weight"):
        writer.build_all(_si(), {**settings, "extra_incar": "ISMEAR = -5"})


def test_smallest_irreducible_count():
    # spglib gives the same numbers for these structures
    for cell, mesh, expected in (
        (_si(), (2, 2, 2), 3),
        (_si(), (4, 4, 4), 8),
        (_si(), (10, 10, 10), 47),
        (_graphene(), (3, 3, 1), 3),
        (_graphene(), (4, 4, 4), 12),
    ):
        assert kpath.smallest_irreducible_count(cell, mesh) == expected
    assert kpath.smallest_irreducible_count(_si(), (4, 4, 4), monkhorst=True) == 10
    assert kpath.smallest_irreducible_count(_si(), (2, 2, 2), symmetry=False) == 8
    assert kpath.smallest_irreducible_count(_si(), (11, 2, 2)) is None


def test_tetrahedron_mesh_that_symmetry_reduces_below_four_points():
    assert _said(_si(), "to 3 k-points", smearing=TETRA, kmesh=[2, 2, 2])
    assert not _said(_si(), "Symmetry can reduce", smearing=TETRA, kmesh=[4, 4, 4])
    assert not _said(_si(), "Symmetry can reduce", smearing=TETRA, kmesh=[2, 2, 2], extra_incar="ISYM = 0")
    assert not _said(_si(), "Symmetry can reduce", kmesh=[2, 2, 2])


@pytest.mark.parametrize("task", ["Relax ions", RELAX_CELL, FD, writer.NEB_TASK, *writer.MD_TASKS])
def test_tetrahedron_forces_are_flagged(task):
    assert _said(_si(), "forces", "metals", task=task, smearing=TETRA)
    assert not _said(_si(), "forces", "metals", task=task)


def test_tetrahedron_dos_is_quiet_about_forces():
    assert not _said(_si(), "metals", task="Density of states", smearing=TETRA)


def test_hybrid_with_the_tetrahedron_method_is_flagged():
    assert _said(_si(), "hybrid", "WAVECAR", functional=writer.HSE06, smearing=TETRA)
    assert not _said(_si(), "WAVECAR", functional=writer.HSE06, smearing=TETRA, extra_incar="ALGO = Normal")
    assert not _said(_si(), "WAVECAR", smearing=TETRA)


# -- additional tags -----------------------------------------------------------


def test_extra_tags_replace_the_other_name_of_the_same_choice():
    assert "NCORE" not in _tags(extra_incar="NPAR = 2")
    tags = _tags(functional=writer.HSE06, extra_incar="IALGO = 58")
    assert "ALGO" not in tags and "TIME" not in tags
    assert "TIME" not in _tags(functional=writer.HSE06, extra_incar="ALGO = Normal")
    assert _tags(functional=writer.HSE06, extra_incar="ALGO = D")["TIME"] == "0.4"


def test_encut_checks_read_the_additional_tags():
    assert not _said(_si(), "is low", encut=250.0, extra_incar="ENCUT = 600")
    assert _said(_si(), "ENCUT=200 eV is low", encut=520.0, extra_incar="ENCUT = 2.0D2")


# -- POTCAR ----------------------------------------------------------------------


def test_recommended_table_of_potpaw_64():
    changed = "Be_sv Mg_pv Fe_pv Co_pv Ni_pv Cu_pv Re_pv Os_pv".split()
    changed += [f"{el}_3" for el in "Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu".split()]
    for name in changed:
        assert potentials.potcar_name(name.split("_")[0]) == name
    assert potentials.potcar_names(["La", "Ce", "Zn", "U"]) == ["La", "Ce", "Zn", "U"]


def _neodymium():
    return _cell(np.eye(3) * 4.0, [("Nd", (0, 0, 0)), ("O", (0.5, 0.5, 0.5))])


def test_frozen_4f_electrons_are_named():
    cell = _neodymium()
    assert "4f" in writer.build_potcar_notes(cell)
    assert "4f" not in writer.build_potcar_notes(cell, {"recommended_potcar": False})
    for chosen in (
        {"ldau": True, "ldau_values": "Nd=6"},
        {"spin_mode": COLLINEAR, "magmom_species": "Nd=3"},
    ):
        assert _said(cell, "Nd_3", "4f", **chosen)
        assert not _said(cell, "4f", recommended_potcar=False, **chosen)
    assert not _said(cell, "4f", ldau=True, ldau_values="O=6")
    assert not _said(cell, "4f", spin_mode=COLLINEAR)


def test_elements_outside_the_table_are_named_with_a_library_too(tmp_path):
    _fake_potcar(str(tmp_path), "Bk", "Bk", 250.0, 19.0)
    cell = _cell(np.eye(3) * 4.0, [("Bk", (0, 0, 0))])
    settings = {"potcar_library": str(tmp_path)}
    files = writer.build_all(cell, settings)
    assert "POTCAR" in files
    assert "No recommended-set entry for: Bk" in files["POTCAR.readme"]
    assert _said(cell, "No recommended potential", "Bk", **settings)
    assert not _said(cell, "No recommended potential", recommended_potcar=False, **settings)


@pytest.mark.parametrize(
    "functional,right,wrong", [("LDA (CA)", "PAW", "PAW_PBE"), ("PBE (POTCAR default)", "PAW_PBE", "PAW")]
)
def test_a_potential_of_the_other_functional_counts_as_missing(tmp_path, functional, right, wrong):
    path = _fake_potcar(str(tmp_path), "Si", "Si", 245.0, 4.0)

    def retitle(old, new):
        with open(path, encoding="ascii") as handle:
            text = handle.read()
        with open(path, "w", encoding="ascii", newline="\n") as handle:
            handle.write(text.replace(f"{old} Si", f"{new} Si"))

    settings = {"potcar_library": str(tmp_path), "functional": functional}
    retitle("PAW_PBE", wrong)
    files = writer.build_all(_si(), settings)
    assert "POTCAR" not in files and "Not found" in files["POTCAR.readme"]
    assert _said(_si(), "Not in the POTCAR library: Si", **settings)
    retitle(wrong, right)
    assert "POTCAR" in writer.build_all(_si(), settings)
