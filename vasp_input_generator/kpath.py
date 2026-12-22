"""High-symmetry k paths for band structures (line-mode KPOINTS).

The lattice is recognised from the cell as written (lengths and angles), and
the path is the one of Setyawan and Curtarolo, Comput. Mater. Sci. 49, 299
(2010), in crystal coordinates of that cell's reciprocal vectors:

- cubic (all 90 degrees), fcc primitive (all 60), bcc primitive (all 109.47);
- hexagonal (a = b, gamma = 120 or 60), tetragonal and orthorhombic;
- a slab (vacuum along c) gets the 2D path of its in-plane lattice.

Anything else gets a generic path through the zone-face centres, marked as
such, so a band structure is always written but never passed off as the
textbook path of a low-symmetry crystal.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .cell_model import Cell, looks_like_slab

_LENGTH_TOL = 1e-3  # relative
# As tight as the lengths: at 0.5 a rhombohedral cell of 89.6 degrees passed as cubic.
_ANGLE_TOL = 0.1  # degrees
_BCC_ANGLE = float(np.degrees(np.arccos(-1.0 / 3.0)))  # 109.47


@dataclass(frozen=True)
class KPath:
    lattice: str  # "fcc", "hexagonal", ... or "generic"
    points: Dict[str, Tuple[float, float, float]]
    segments: Tuple[Tuple[str, ...], ...]  # continuous runs; a break between runs
    standard: bool = True

    def text(self, ascii: bool = False) -> str:
        """Human-readable path, e.g. ``Γ-X-W-K-Γ-L | U-X`` (``G`` for Gamma when ascii)."""
        show = (lambda p: p) if ascii else _display
        return " | ".join("-".join(show(p) for p in run) for run in self.segments)


def _display(label: str) -> str:
    return "Γ" if label == "G" else label


def _close(x: float, y: float) -> bool:
    return abs(x - y) <= _LENGTH_TOL * max(abs(x), abs(y))


def _angle(x: float, y: float) -> bool:
    return abs(x - y) <= _ANGLE_TOL


_CUBIC = KPath(
    "simple cubic",
    {"G": (0, 0, 0), "X": (0, 0.5, 0), "M": (0.5, 0.5, 0), "R": (0.5, 0.5, 0.5)},
    (("G", "X", "M", "G", "R", "X"), ("M", "R")),
)
_FCC = KPath(
    "fcc",
    {
        "G": (0, 0, 0),
        "X": (0.5, 0, 0.5),
        "W": (0.5, 0.25, 0.75),
        "K": (0.375, 0.375, 0.75),
        "L": (0.5, 0.5, 0.5),
        "U": (0.625, 0.25, 0.625),
    },
    (("G", "X", "W", "K", "G", "L", "U", "W", "L", "K"), ("U", "X")),
)
_BCC = KPath(
    "bcc",
    {"G": (0, 0, 0), "H": (0.5, -0.5, 0.5), "N": (0, 0, 0.5), "P": (0.25, 0.25, 0.25)},
    (("G", "H", "N", "G", "P", "H"), ("P", "N")),
)


def _hexagonal(gamma: float) -> KPath:
    # gamma = 120: K = (1/3, 1/3); gamma = 60 puts the reciprocal vectors at
    # 120 degrees, where the zone corner is (2/3, 1/3).
    k = (1 / 3, 1 / 3) if gamma > 90 else (2 / 3, 1 / 3)
    return KPath(
        "hexagonal",
        {
            "G": (0, 0, 0),
            "M": (0.5, 0, 0),
            "K": (k[0], k[1], 0),
            "A": (0, 0, 0.5),
            "L": (0.5, 0, 0.5),
            "H": (k[0], k[1], 0.5),
        },
        (("G", "M", "K", "G", "A", "L", "H", "A"), ("L", "M"), ("K", "H")),
    )


def _tetragonal(unique: int) -> KPath:
    """Tetragonal with the unique (c) axis at index ``unique``."""

    def put(x, y, z):  # (in-plane, in-plane, unique) -> cell axes
        out = [0.0, 0.0, 0.0]
        plane = [i for i in range(3) if i != unique]
        out[plane[0]], out[plane[1]], out[unique] = x, y, z
        return tuple(out)

    return KPath(
        "tetragonal",
        {
            "G": (0, 0, 0),
            "X": put(0, 0.5, 0),
            "M": put(0.5, 0.5, 0),
            "Z": put(0, 0, 0.5),
            "R": put(0, 0.5, 0.5),
            "A": put(0.5, 0.5, 0.5),
        },
        (("G", "X", "M", "G", "Z", "R", "A", "Z"), ("X", "R"), ("M", "A")),
    )


_ORTHORHOMBIC = KPath(
    "orthorhombic",
    {
        "G": (0, 0, 0),
        "X": (0.5, 0, 0),
        "Y": (0, 0.5, 0),
        "Z": (0, 0, 0.5),
        "S": (0.5, 0.5, 0),
        "U": (0.5, 0, 0.5),
        "T": (0, 0.5, 0.5),
        "R": (0.5, 0.5, 0.5),
    },
    (("G", "X", "S", "Y", "G", "Z", "U", "R", "T", "Z"), ("Y", "T"), ("U", "X"), ("S", "R")),
)
_GENERIC = KPath(
    "generic",
    {
        "G": (0, 0, 0),
        "X": (0.5, 0, 0),
        "Y": (0, 0.5, 0),
        "Z": (0, 0, 0.5),
        "R": (0.5, 0.5, 0.5),
    },
    (("X", "G", "Y"), ("Z", "G", "R")),
    standard=False,
)


def _slab_path(a: float, b: float, gamma: float) -> KPath:
    if _close(a, b) and (_angle(gamma, 120) or _angle(gamma, 60)):
        k = (1 / 3, 1 / 3) if gamma > 90 else (2 / 3, 1 / 3)
        return KPath(
            "2D hexagonal",
            {"G": (0, 0, 0), "M": (0.5, 0, 0), "K": (k[0], k[1], 0)},
            (("G", "M", "K", "G"),),
        )
    if _angle(gamma, 90):
        if _close(a, b):
            return KPath(
                "2D square",
                {"G": (0, 0, 0), "X": (0.5, 0, 0), "M": (0.5, 0.5, 0)},
                (("G", "X", "M", "G"),),
            )
        return KPath(
            "2D rectangular",
            {"G": (0, 0, 0), "X": (0.5, 0, 0), "S": (0.5, 0.5, 0), "Y": (0, 0.5, 0)},
            (("G", "X", "S", "Y", "G", "S"),),
        )
    return KPath(
        "2D oblique",
        {"G": (0, 0, 0), "X": (0.5, 0, 0), "Y": (0, 0.5, 0), "S": (0.5, 0.5, 0)},
        (("X", "G", "Y"), ("G", "S")),
        standard=False,
    )


def _signed(path: KPath, signs) -> KPath:
    if tuple(signs) == (1, 1, 1):
        return path
    points = {
        label: tuple(float(v) * sign for v, sign in zip(point, signs))
        for label, point in path.points.items()
    }
    return KPath(path.lattice, points, path.segments, path.standard)


def path_for(cell: Cell) -> KPath:
    """The high-symmetry path for this cell."""
    a, b, c = (float(v) for v in cell.lengths)
    alpha, beta, gamma = (float(v) for v in cell.angles)
    if looks_like_slab(cell):
        return _slab_path(a, b, gamma)
    if _close(a, b) and _close(b, c):
        if all(_angle(x, 90) for x in (alpha, beta, gamma)):
            return _CUBIC
        # A primitive cell may come with some vectors pointing the "other" way
        # (angles of 120 for fcc, or a mix of 70.5 and 109.5 for bcc). Reversing
        # a vector reverses that crystal coordinate, so the path follows.
        for signs in ((1, 1, 1), (1, 1, -1), (1, -1, 1), (-1, 1, 1)):
            flipped = [
                angle if signs[j] * signs[k] > 0 else 180.0 - angle
                for angle, (j, k) in zip((alpha, beta, gamma), ((1, 2), (0, 2), (0, 1)))
            ]
            if all(_angle(x, 60) for x in flipped):
                return _signed(_FCC, signs)
            if all(_angle(x, _BCC_ANGLE) for x in flipped):
                return _signed(_BCC, signs)
    if _angle(alpha, 90) and _angle(beta, 90) and _close(a, b):
        if _angle(gamma, 120) or _angle(gamma, 60):
            return _hexagonal(gamma)
    if all(_angle(x, 90) for x in (alpha, beta, gamma)):
        if _close(a, b):
            return _tetragonal(2)
        if _close(a, c):
            return _tetragonal(1)
        if _close(b, c):
            return _tetragonal(0)
        return _ORTHORHOMBIC
    return _GENERIC


def _reciprocal(cell: Cell) -> np.ndarray:
    """Reciprocal vectors as rows, in 1/Angstrom with the 2 pi."""
    return 2.0 * np.pi * np.linalg.inv(np.asarray(cell.lattice, dtype=float)).T


def _label(label: str) -> str:
    return "\\Gamma" if label == "G" else label


def line_mode_kpoints(cell: Cell, path: KPath, points_per_segment: int = 40) -> str:
    """A VASP line-mode KPOINTS file for ``path``, in reciprocal (fractional) coordinates.

    Every leg is written as its own pair of corners; a break between runs is
    simply the next pair starting somewhere else. Labels follow ``!`` so band
    plotters (and the VASP Result Analyzer) can name the corners.
    """
    count = max(2, int(points_per_segment))
    title = f"k-path: {path.lattice} {path.text(ascii=True)}"
    if not path.standard:
        title += " (generic, not a textbook path)"
    lines = [title, f"{count:d}", "Line-mode", "Reciprocal"]
    for run in path.segments:
        for start, end in zip(run, run[1:]):
            for label in (start, end):
                x, y, z = (0.0 if abs(v) < 1e-12 else float(v) for v in path.points[label])
                lines.append(f"  {x:.6f} {y:.6f} {z:.6f}   ! {_label(label)}")
            lines.append("")
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines) + "\n"


def path_points(path: KPath, points_per_segment: int = 40) -> List[Tuple[Tuple[float, float, float], str]]:
    """Points along ``path`` (crystal coordinates), each leg sampled evenly.

    A corner shared by two legs of one run appears once; corners carry their
    label, the points between them an empty one.
    """
    count = max(2, int(points_per_segment))
    out: List[Tuple[Tuple[float, float, float], str]] = []
    for run in path.segments:
        for leg, (start, end) in enumerate(zip(run, run[1:])):
            a = np.asarray(path.points[start], dtype=float)
            b = np.asarray(path.points[end], dtype=float)
            for i in range(0 if leg == 0 else 1, count):
                t = i / (count - 1)
                point = tuple(float(v) for v in a + (b - a) * t)
                label = start if i == 0 else end if i == count - 1 else ""
                out.append((point, label))
    return out


def full_mesh(mesh: Sequence[int], time_reversal: bool = True) -> List[Tuple[Tuple[float, float, float], int]]:
    """A Gamma-centred mesh as an explicit list with integer weights.

    With time reversal, k and -k are the same point for the energies and one of
    each pair is kept with weight 2. No other symmetry is used, so the list
    stays correct for any cell; the IBZKPT of an SCF run is shorter.
    """
    n1, n2, n3 = (max(1, int(v)) for v in mesh)
    seen = {}
    order = []
    for i in range(n1):
        for j in range(n2):
            for k in range(n3):
                key = (i, j, k)
                if time_reversal:
                    partner = ((-i) % n1, (-j) % n2, (-k) % n3)
                    if partner in seen:
                        seen[partner] += 1
                        continue
                seen[key] = 1
                order.append(key)

    def fold(index: int, n: int) -> float:
        value = index / n
        return value - 1.0 if value > 0.5 + 1e-12 else value

    return [((fold(i, n1), fold(j, n2), fold(k, n3)), seen[(i, j, k)]) for i, j, k in order]


@lru_cache(maxsize=16)
def _lattice_rotations(lattice: Tuple[float, ...]) -> Tuple[np.ndarray, ...]:
    """Integer matrices R (rows: the new cell vectors) that keep every length and angle.

    Entries are limited to -1, 0 and 1, which covers a reduced cell; for a very
    skewed one some rotations are missed, never invented.
    """
    vectors = np.array(np.meshgrid(*[(-1, 0, 1)] * 3, indexing="ij")).reshape(3, -1).T
    basis = np.asarray(lattice, dtype=float).reshape(3, 3)
    metric = basis @ basis.T
    products = vectors @ metric @ vectors.T
    tolerance = 1e-4 * float(metric.diagonal().max())
    rows = [np.flatnonzero(abs(products.diagonal() - metric[i, i]) < tolerance) for i in range(3)]
    found = []
    for i in rows[0]:
        for j in rows[1][abs(products[i, rows[1]] - metric[0, 1]) < tolerance]:
            fits = (abs(products[i, rows[2]] - metric[0, 2]) < tolerance) & (
                abs(products[j, rows[2]] - metric[1, 2]) < tolerance
            )
            found.extend(vectors[[i, j, k]] for k in rows[2][fits])
    return tuple(found)


def smallest_irreducible_count(
    cell: Cell, mesh: Sequence[int], monkhorst: bool = False, symmetry: bool = True
) -> Optional[int]:
    """The fewest k-points an unshifted mesh can reduce to; None for a mesh above 10x10x10.

    Counts the orbits under the rotations of the empty lattice and k -> -k. The
    atoms can only lower that symmetry, so the real count is this or larger.
    """
    size = np.array([max(1, int(v)) for v in mesh])
    if size.max() > 10:
        return None
    # Half steps keep the points whole numbers: k = (2 i + offset) / (2 n).
    offset = np.array([1 if monkhorst and n % 2 == 0 else 0 for n in size])
    index = np.array(np.meshgrid(*[np.arange(n) for n in size], indexing="ij")).reshape(3, -1).T
    points = (2 * index + offset) / (2.0 * size)
    lattice = tuple(float(v) for v in np.asarray(cell.lattice, dtype=float).flat)
    rotations = _lattice_rotations(lattice) if symmetry else (np.eye(3), -np.eye(3))
    orbit = np.arange(len(points))
    for rotation in rotations:
        steps = (points @ np.asarray(rotation).T * 2 * size - offset) / 2.0
        whole = np.round(steps)
        if abs(steps - whole).max() > 1e-6:
            continue  # this rotation does not map the mesh onto itself
        i, j, k = (whole.astype(int) % size).T
        orbit = np.minimum(orbit, (i * size[1] + j) * size[2] + k)
    return len(np.unique(orbit))


def zero_weight_kpoints(
    cell: Cell,
    path: KPath,
    points_per_segment: int,
    mesh: Sequence[int],
    time_reversal: bool = True,
) -> str:
    """Explicit KPOINTS for a hybrid or meta-GGA band structure: the SCF mesh, then the path at weight 0.

    The weighted points carry the self-consistent density; the zero-weight ones
    only get their eigenvalues computed. This is the layout of the VASP wiki's
    hybrid band-structure recipe, with the full mesh in place of IBZKPT.
    """
    weighted = full_mesh(mesh, time_reversal)
    zero = path_points(path, points_per_segment)
    n1, n2, n3 = (max(1, int(v)) for v in mesh)
    title = f"{n1}x{n2}x{n3} mesh + zero-weight path: {path.lattice} {path.text(ascii=True)}"
    if not path.standard:
        title += " (generic)"
    lines = [title, f"{len(weighted) + len(zero):d}", "Reciprocal"]
    for (x, y, z), weight in weighted:
        lines.append(f"  {x:.10f} {y:.10f} {z:.10f}  {weight:d}")
    for point, label in zero:
        x, y, z = (0.0 if abs(v) < 1e-12 else v for v in point)
        row = f"  {x:.10f} {y:.10f} {z:.10f}  0"
        if label:
            row += f"   ! {_label(label)}"
        lines.append(row)
    return "\n".join(lines) + "\n"
