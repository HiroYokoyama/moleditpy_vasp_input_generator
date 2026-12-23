"""Complete inputs of common runs, set up in the dialog: settings in, expected files out."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vasp_input_generator import cell_model as cm  # noqa: E402
from vasp_input_generator import modes, writer  # noqa: E402
from vasp_input_generator.main_dialog import VaspInputDialog  # noqa: E402
from vasp_input_generator.structure_panel import SOURCE_CIF  # noqa: E402

FCC = [[0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]]
STRUCTURES = {
    "fe": (2.83, [[-0.5, 0.5, 0.5], [0.5, -0.5, 0.5], [0.5, 0.5, -0.5]], [("Fe", (0, 0, 0))]),
    "si2": (5.43, FCC, [("Si", (0, 0, 0)), ("Si", (0.25, 0.25, 0.25))]),
    "si8": (
        5.43,
        np.eye(3),
        [("Si", np.add(site, shift)) for site in [(0, 0, 0), *FCC] for shift in (0, 0.25)],
    ),
    "nio": (
        4.17,
        [[1, 0.5, 0.5], [0.5, 1, 0.5], [0.5, 0.5, 1]],
        [("Ni", (0, 0, 0)), ("Ni", (0.5,) * 3), ("O", (0.25,) * 3), ("O", (0.75,) * 3)],
    ),
}

NVT, NPT = "Molecular dynamics (NVT)", "Molecular dynamics (NPT)"
MD = {"ediff": 1e-5, "potim": 2.0, "temperature": 300.0}
MD_TAGS = "ISYM=0 IBRION=0 POTIM=2 TEBEG=300 TEEND=300 ENCUT=300 RANDOM_SEED=12345_0_0"
SEED = "RANDOM_SEED = 12345 0 0\n"
IRON = {"encut": 350.0, "spin_mode": "Collinear (ISPIN=2)", "sigma": 0.1,
        "smearing": "Methfessel-Paxton 1 (ISMEAR=1)"}
GW = {"encut": 250.0, "ediff": 1e-8, "lwave": True}


def _ml(mode, more=""):
    return {**MD, "task": NVT, "extra_incar": f"{SEED}ML_LMLFF = .TRUE.\nML_MODE = {mode}\n{more}"}


# name: structure, mesh, settings, expected tags (_ for a blank), tags that must be absent
CASES = {
    "fixed moment": (
        "fe", 8,
        {**IRON, "magmom_species": "Fe=2.5", "extra_incar": "NUPDOWN = 2.5\nLORBIT = 10"},
        "ISPIN=2 MAGMOM=1*2.5 NUPDOWN=2.5 LORBIT=10 ISMEAR=1 SIGMA=0.1 ENCUT=350", "",
    ),
    "spin-polarised SCF": (
        "fe", 8, {**IRON, "magmom_species": "Fe=3"},
        "ISPIN=2 MAGMOM=1*3.0 LORBIT=11 ISMEAR=1 SIGMA=0.1", "ICHARG",
    ),
    "force field training": (
        "si8", 2, {**_ml("train"), "nsw": 60},
        MD_TAGS + " MDALGO=2 SMASS=0 NSW=60 ISIF=2 ML_LMLFF=.TRUE. ML_MODE=train", "",
    ),
    "force field refit": (
        "si8", 2, {**_ml("refit"), "nsw": 1}, MD_TAGS + " MDALGO=2 NSW=1 ISIF=2 ML_MODE=refit", "",
    ),
    "force field run": (
        "si8", 2, {**_ml("run", "ML_OUTBLOCK = 5"), "nsw": 100},
        MD_TAGS + " MDALGO=2 NSW=100 ISIF=2 ML_MODE=run ML_OUTBLOCK=5", "",
    ),
    "NpT dynamics": (
        "si8", 2, {**MD, "task": NPT, "nsw": 20, "extra_incar": SEED},
        MD_TAGS + " MDALGO=3 ISIF=3 NSW=20 LANGEVIN_GAMMA=10.0 LANGEVIN_GAMMA_L=10 PMASS=1000 PSTRESS=0",
        "SMASS",
    ),
    "antiferromagnetic DFT+U": (
        "nio", 4,
        {"encut": 400.0, "spin_mode": "Collinear (ISPIN=2)", "ldau": True, "ldau_values": "Ni=5",
         "extra_incar": "MAGMOM = 2 -2 2*0"},
        "ISPIN=2 MAGMOM=2_-2_2*0 LDAU=.TRUE. LDAUTYPE=2 LDAUL=2_-1 LDAUU=5.0_0.0 LDAUJ=0.0_0.0 "
        "LMAXMIX=4 LORBIT=11 LASPH=.TRUE.", "",
    ),
    "phonons without symmetry": (
        "si2", 6, {"task": "Phonons (finite differences)", "extra_incar": "ISYM = 0"},
        "IBRION=5 NFREE=2 POTIM=0.015 NSW=1 ISYM=0 LREAL=.FALSE. EDIFF=1.0E-08", "NCORE",
    ),
    "relaxation under pressure": (
        "si2", 6,
        {"task": "Relax ions + cell", "nsw": 20, "ediffg": 1e-4, "extra_incar": "PSTRESS = 100"},
        "IBRION=2 ISIF=3 NSW=20 EDIFFG=1.0E-04 PSTRESS=100", "",
    ),
    "SCF before GW": ("si2", 4, GW, "ENCUT=250 EDIFF=1.0E-08 LWAVE=.TRUE. ISMEAR=0", "ISTART"),
    "empty bands before GW": (
        "si2", 4,
        {**GW, "extra_incar": "ISTART = 1\nALGO = Exact\nNELM = 1\nNBANDS = 48\nLOPTICS = .TRUE.\nCSHIFT = 0.1"},
        "ISTART=1 ALGO=Exact NELM=1 NBANDS=48 LOPTICS=.TRUE. CSHIFT=0.1 LWAVE=.TRUE.", "",
    ),
    "G0W0": (
        "si2", 4,
        {"encut": 250.0,
         "extra_incar": "ISTART = 1\nALGO = EVGW0\nNELMGW = 1\nNBANDS = 48\nNOMEGA = 50\nENCUTGW = 100"},
        "ISTART=1 ALGO=EVGW0 NELMGW=1 NBANDS=48 NOMEGA=50 ENCUTGW=100 LWAVE=.FALSE.",
        "NCORE NELM ISYM",
    ),
}


def _cell(name):
    length, vectors, sites = STRUCTURES[name]
    lattice = length * np.asarray(vectors, dtype=float)
    atoms = tuple(
        cm.CellAtom(element, element, np.asarray(fract, float), np.asarray(fract, float) @ lattice)
        for element, fract in sites
    )
    return cm.Cell(name, *cm.lattice_parameters(lattice), lattice, atoms, source="cif")


@pytest.mark.parametrize("name", CASES)
def test_the_dialog_writes_the_input_of(name, qapp, tmp_path):
    structure, mesh, settings, expected, absent = CASES[name]
    cell = _cell(structure)
    cif = tmp_path / "cell.cif"
    cif.write_text(cm.write_cif(cell), encoding="utf-8")
    common = {"structure_source": SOURCE_CIF, "cif_path": str(cif), "prec": "Normal", "encut": 300.0,
              "lcharg": False, "kmesh": [mesh] * 3}
    dialog = VaspInputDialog(persistent_settings={**common, **settings})
    files = dialog._files()
    dialog.deleteLater()

    tags = writer._extra_tags(files["INCAR"])  # raises for a tag written twice
    wanted = dict(item.split("=", 1) for item in f"PREC=Normal LCHARG=.FALSE. {expected}".split())
    assert {key: tags.get(key) for key in wanted} == {k: v.replace("_", " ") for k, v in wanted.items()}
    assert not set(absent.split()) & set(tags)

    assert [line.split() for line in files["KPOINTS"].splitlines()[1:]] == [
        ["0"], ["Gamma"], [str(mesh)] * 3, ["0"] * 3
    ]
    poscar = tmp_path / "POSCAR"
    poscar.write_text(files["POSCAR"], encoding="utf-8")
    written = modes.read_poscar(str(poscar))
    assert written.species == tuple(atom.element for atom in cell.atoms)
    delta = written.fract - [atom.fract for atom in cell.atoms]
    assert np.abs(delta - np.round(delta)).max() < 1e-6
    metric = written.lattice @ written.lattice.T
    assert np.allclose(metric, cell.lattice @ cell.lattice.T, atol=1e-4)
