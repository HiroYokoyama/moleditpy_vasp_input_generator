"""High-symmetry k paths and the line-mode KPOINTS file."""

import itertools
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vasp_input_generator import cell_model as cm  # noqa: E402
from vasp_input_generator import kpath, writer  # noqa: E402


def _cell(lattice, atoms, source="cif"):
    lattice = np.asarray(lattice, dtype=float)
    lengths = np.linalg.norm(lattice, axis=1)
    angles = [
        float(np.degrees(np.arccos(lattice[i] @ lattice[j] / lengths[i] / lengths[j])))
        for i, j in ((1, 2), (0, 2), (0, 1))
    ]
    sites = tuple(
        cm.CellAtom(el, el, np.asarray(f, float), np.asarray(f, float) @ lattice) for el, f in atoms
    )
    return cm.Cell("test", tuple(lengths), tuple(angles), lattice, sites, source=source)


def _si():
    a = 5.431
    return _cell(
        np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]]) * a / 2,
        [("Si", (0, 0, 0)), ("Si", (0.25, 0.25, 0.25))],
    )


def _distances(cell):
    path = kpath.path_for(cell)
    recip = 2 * np.pi * np.linalg.inv(cell.lattice).T
    return path.lattice, {
        label: round(float(np.linalg.norm(np.asarray(point) @ recip)), 6)
        for label, point in path.points.items()
    }


# -- k paths ----------------------------------------------------------------


def test_fcc_points_sit_where_they_belong():
    a = 5.431
    lattice, d = _distances(_si())
    t = 2 * np.pi / a
    assert lattice == "fcc"
    assert d["X"] == pytest.approx(t, abs=1e-5)
    assert d["L"] == pytest.approx(t * np.sqrt(3) / 2, abs=1e-5)
    assert d["W"] == pytest.approx(t * np.sqrt(1.25), abs=1e-5)
    assert d["K"] == pytest.approx(t * 0.75 * np.sqrt(2), abs=1e-5)


@pytest.mark.parametrize(
    "base, name",
    [
        (np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]]) * 1.8, "fcc"),
        (np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]]) * 1.435, "bcc"),
    ],
)
def test_cubic_primitive_cells_in_any_vector_order_and_sign(base, name):
    reference = _distances(_cell(base, [("Fe", (0, 0, 0))]))
    assert reference[0] == name
    for signs in itertools.product((1, -1), repeat=3):
        for order in itertools.permutations(range(3)):
            lattice = (base * np.asarray(signs)[:, None])[list(order)]
            assert _distances(_cell(lattice, [("Fe", (0, 0, 0))])) == reference


def test_bcc_from_the_plugins_own_primitive_cell():
    iron = _cell(np.eye(3) * 2.87, [("Fe", (0, 0, 0)), ("Fe", (0.5, 0.5, 0.5))])
    assert kpath.path_for(cm.primitive_cell(iron)).lattice == "bcc"


@pytest.mark.parametrize("gamma", [120, 60])
def test_hexagonal_k_is_the_zone_corner(gamma):
    atoms = [("Mg", (0, 0, 0)), ("Mg", (1 / 3, 2 / 3, 0.5)), ("Mg", (0, 0, 0.5))]
    cell = _cell(cm.cell_vectors((3.2, 3.2, 3.2), (90, 90, gamma)), atoms)
    lattice, d = _distances(cell)
    assert lattice == "hexagonal"
    assert d["K"] == pytest.approx(4 * np.pi / 3 / 3.2, abs=1e-5)
    assert d["M"] == pytest.approx(2 * np.pi / 3.2 / np.sqrt(3), abs=1e-5)


def test_tetragonal_orthorhombic_slab_and_generic():
    tet = _cell(np.diag([4.0, 6.0, 4.0]), [("Ti", (0, 0, 0)), ("O", (0.3, 0.3, 0.0))])
    path = kpath.path_for(tet)
    assert path.lattice == "tetragonal" and path.points["Z"] == (0, 0.5, 0)
    orc = _cell(np.diag([4.0, 5.0, 3.0]), [("Ti", (0, 0, 0)), ("O", (0.3, 0.3, 0.3))])
    assert kpath.path_for(orc).lattice == "orthorhombic"
    slab = _cell(np.diag([3.0, 3.0, 25.0]), [("Pt", (0, 0, 0.4)), ("Pt", (0.5, 0.5, 0.5))])
    assert kpath.path_for(slab).lattice == "2D square"
    tri = _cell(cm.cell_vectors((4.0, 5.0, 6.0), (80, 85, 95)), [("C", (0, 0, 0)), ("C", (0.4, 0.4, 0.4))])
    generic = kpath.path_for(tri)
    assert not generic.standard and generic.lattice == "generic"




# -- line-mode KPOINTS -------------------------------------------------------


def _corners(text):
    rows = [line for line in text.splitlines()[4:] if line.strip()]
    return [
        (tuple(float(v) for v in line.split("!")[0].split()), line.split("!")[1].strip())
        for line in rows
    ]


def test_line_mode_file_layout_for_silicon():
    text = kpath.line_mode_kpoints(_si(), kpath.path_for(_si()), 25)
    lines = text.splitlines()
    assert lines[1] == "25"
    assert lines[2] == "Line-mode"
    assert lines[3] == "Reciprocal"
    corners = _corners(text)
    # every leg is a pair of corners: G-X, X-W, ... then the U-X jump
    assert len(corners) % 2 == 0
    path = kpath.path_for(_si())
    legs = sum(len(run) - 1 for run in path.segments)
    assert len(corners) == 2 * legs
    assert corners[0] == ((0.0, 0.0, 0.0), "\\Gamma")
    assert corners[1][1] == "X"
    assert corners[1][0] == pytest.approx(path.points["X"])
    assert corners[-2][1] == "U" and corners[-1][1] == "X"
    assert text.isascii()


def test_line_mode_at_least_two_points_per_leg():
    text = kpath.line_mode_kpoints(_si(), kpath.path_for(_si()), 0)
    assert text.splitlines()[1] == "2"


def test_generic_path_is_marked_in_the_title():
    tri = _cell(
        [[4.0, 0, 0], [0.7, 4.3, 0], [0.4, 0.9, 5.1]], [("Si", (0, 0, 0))]
    )
    path = kpath.path_for(tri)
    assert not path.standard
    assert "generic" in kpath.line_mode_kpoints(tri, path).splitlines()[0]


def test_writer_emits_the_line_mode_file():
    settings = {"kpoint_mode": writer.LINE_MODE, "kpath_points": 30, "task": "Band structure (non-SCF)"}
    text = writer.build_kpoints(_si(), settings)
    assert text.splitlines()[1:4] == ["30", "Line-mode", "Reciprocal"]
    files = writer.build_all(_si(), settings)
    assert files["KPOINTS"] == text


def test_tetrahedron_with_a_path_is_refused():
    settings = {"kpoint_mode": writer.LINE_MODE, "smearing": "Tetrahedron + Blochl (ISMEAR=-5)"}
    assert writer.input_errors(_si(), settings)
    with pytest.raises(ValueError):
        writer.build_all(_si(), settings)


def test_band_task_warnings_follow_the_kpoint_mode():
    band = {"task": "Band structure (non-SCF)"}
    mesh = " ".join(writer.validate(_si(), band))
    assert "line-mode k-path" in mesh
    path = " ".join(writer.validate(_si(), {**band, "kpoint_mode": writer.LINE_MODE}))
    assert "CHGCAR" in path and "line-mode k-path on the K-points tab" not in path


def test_a_path_on_an_scf_run_is_flagged():
    messages = " ".join(writer.validate(_si(), {"kpoint_mode": writer.LINE_MODE}))
    assert "only samples the band path" in messages
