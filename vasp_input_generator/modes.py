"""Second structures and vibrational modes, for dimer, IRC and NEB runs.

An improved-dimer (IBRION=44) or IRC (IBRION=40) run starts from a guess of
the reaction direction, given to VASP as the velocity block of POSCAR (one
Cartesian vector per atom after a blank line). It is read here from either

- a second structure (POSCAR / CONTCAR / CIF): the direction is that structure
  minus the current one, taken through the nearest periodic image; or
- the OUTCAR of a frequency run (IBRION=5-8): its largest imaginary mode.

The same end-structure reader gives the far end of an NEB band.

Atoms are matched to the current cell in POSCAR order (sorted by species, as
this plugin writes it). An OUTCAR also lists each atom's position, so its rows
are matched by position first and fall back to order only when that fails.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .cell_model import Cell, parse_cif_file, sorted_by_species

#: Modes below this are translations or numerical noise, not a reaction coordinate.
MIN_IMAGINARY_CM = 20.0


@dataclass(frozen=True)
class EndStructure:
    lattice: np.ndarray
    species: Tuple[str, ...]  # one per atom, file order
    fract: np.ndarray  # (n, 3)


@dataclass(frozen=True)
class Mode:
    vectors: np.ndarray  # (n, 3) Cartesian, POSCAR order of the current cell
    source: str  # what the user is told, e.g. "imaginary mode 412.3i cm-1"


def read_poscar(path: str) -> EndStructure:
    """A VASP 5+ POSCAR or CONTCAR (species names on line 6)."""
    with open(path, encoding="utf-8", errors="replace") as handle:
        lines = [line.rstrip("\n") for line in handle]
    if len(lines) < 8:
        raise ValueError(f"{os.path.basename(path)} is too short to be a POSCAR.")
    try:
        scale = float(lines[1].split()[0])
        lattice = np.array([[float(v) for v in lines[2 + i].split()[:3]] for i in range(3)])
    except (ValueError, IndexError):
        raise ValueError(f"{os.path.basename(path)}: unreadable scale or lattice.") from None
    if scale < 0:  # a negative scale is the cell volume
        scale = (-scale / abs(np.linalg.det(lattice))) ** (1.0 / 3.0)
    lattice = lattice * scale

    names = lines[5].split()
    if not names or not names[0][0].isalpha():
        raise ValueError(
            f"{os.path.basename(path)} has no species line; write it in VASP 5 format."
        )
    try:
        counts = [int(v) for v in lines[6].split()[: len(names)]]
    except ValueError:
        raise ValueError(f"{os.path.basename(path)}: unreadable atom counts.") from None
    row = 7
    if lines[row].strip()[:1] in "sS":
        row += 1
    cartesian = lines[row].strip()[:1] in "cCkK"
    row += 1
    total = sum(counts)
    try:
        coords = np.array(
            [[float(v) for v in lines[row + i].split()[:3]] for i in range(total)]
        )
    except (ValueError, IndexError):
        raise ValueError(f"{os.path.basename(path)}: fewer positions than atoms.") from None
    if cartesian:
        coords = coords * scale @ np.linalg.inv(lattice)
    species = tuple(name.split("/")[0].split("_")[0] for name, count in zip(names, counts) for _ in range(count))
    return EndStructure(lattice, species, coords)


def read_end_structure(path: str) -> EndStructure:
    if path.lower().endswith(".cif"):
        cell = parse_cif_file(path)
        atoms, _ = sorted_by_species(cell)
        return EndStructure(
            np.asarray(cell.lattice, dtype=float),
            tuple(atom.element for atom in atoms),
            np.array([np.asarray(atom.fract, dtype=float) for atom in atoms]),
        )
    return read_poscar(path)


def _start(cell: Cell) -> Tuple[Tuple[str, ...], np.ndarray]:
    atoms, _ = sorted_by_species(cell)
    return (
        tuple(atom.element for atom in atoms),
        np.array([np.asarray(atom.fract, dtype=float) for atom in atoms]),
    )


def displacement(cell: Cell, end: EndStructure) -> np.ndarray:
    """Fractional displacement start -> end per atom, each through its nearest image."""
    species, fract = _start(cell)
    if tuple(end.species) != species:
        raise ValueError(
            "The second structure does not have the same atoms in the same order "
            f"({len(end.species)} atoms; this cell has {len(species)}, sorted by species)."
        )
    delta = end.fract - fract
    return delta - np.round(delta)


def images(cell: Cell, end: EndStructure, count: int) -> List[np.ndarray]:
    """Fractional coordinates of the 00 .. count+1 NEB structures, linearly interpolated.

    The start cell's lattice is kept for every image.
    """
    _, fract = _start(cell)
    delta = displacement(cell, end)
    total = max(1, int(count)) + 1
    return [fract + delta * (step / total) for step in range(total + 1)]


_MODE_HEADER = re.compile(
    r"^\s*(\d+)\s+f(/i)?\s*=\s*([-0-9.Ee+]+)\s*THz.*?([-0-9.Ee+]+)\s*cm-1", re.IGNORECASE
)


def read_outcar_modes(path: str) -> List[Tuple[float, bool, np.ndarray, np.ndarray]]:
    """(frequency cm-1, imaginary, positions, vectors) for each mode of the last
    eigenvector block in an OUTCAR. Mass-weighted eigenvectors are preferred
    when VASP printed both."""
    with open(path, encoding="utf-8", errors="replace") as handle:
        lines = handle.read().splitlines()
    starts = [
        i
        for i, line in enumerate(lines)
        if "Eigenvectors and eigenvalues of the dynamical matrix" in line
        or "Eigenvectors after division by SQRT(mass)" in line
    ]
    if not starts:
        raise ValueError(f"{os.path.basename(path)} has no vibrational modes (run IBRION=5-8 first).")
    modes = []
    i = starts[-1] + 1
    while i < len(lines):
        match = _MODE_HEADER.match(lines[i])
        if match:
            frequency = float(match.group(4))
            imaginary = bool(match.group(2))
            rows = []
            j = i + 2  # skip the X Y Z dx dy dz header
            while j < len(lines):
                parts = lines[j].split()
                if len(parts) != 6:
                    break
                try:
                    rows.append([float(v) for v in parts])
                except ValueError:
                    break
                j += 1
            data = np.array(rows) if rows else np.zeros((0, 6))
            modes.append((frequency, imaginary, data[:, :3], data[:, 3:]))
            i = j
            continue
        if modes and lines[i].strip():
            break  # the first line that is neither blank nor a mode ends the block
        i += 1
    return modes


def _match_rows(cell: Cell, positions: np.ndarray) -> Optional[List[int]]:
    """OUTCAR row for each atom in POSCAR order, by nearest position; None if ambiguous."""
    atoms, _ = sorted_by_species(cell)
    lattice = np.asarray(cell.lattice, dtype=float)
    inverse = np.linalg.inv(lattice)
    rows: List[int] = []
    for atom in atoms:
        delta = (positions @ inverse) - np.asarray(atom.fract, dtype=float)
        delta -= np.round(delta)
        distance = np.linalg.norm(delta @ lattice, axis=1)
        best = int(np.argmin(distance))
        if distance[best] > 0.3 or best in rows:
            return None
        rows.append(best)
    return rows


def imaginary_mode(cell: Cell, path: str) -> Mode:
    modes = [m for m in read_outcar_modes(path) if m[1] and m[0] >= MIN_IMAGINARY_CM]
    if not modes:
        raise ValueError(
            f"{os.path.basename(path)} has no imaginary mode above {MIN_IMAGINARY_CM:g} cm-1; "
            "a transition-state guess should have exactly one."
        )
    frequency, _imaginary, positions, vectors = max(modes, key=lambda m: m[0])
    count = len(cell.atoms)
    if len(vectors) != count:
        raise ValueError(
            f"The mode in {os.path.basename(path)} has {len(vectors)} atoms; this cell has {count}."
        )
    order = _match_rows(cell, positions)
    if order is not None:
        vectors = vectors[order]
    note = f"imaginary mode {frequency:.1f}i cm-1"
    if order is None:
        note += " (atoms matched by order, not position)"
    return Mode(np.asarray(vectors, dtype=float), note)


def mode_for(cell: Cell, path: str, largest: float = 0.3) -> Mode:
    """The direction for a dimer or IRC run, scaled so the largest atom moves ``largest`` A."""
    if not path:
        raise ValueError("No mode source is set.")
    if not os.path.isfile(path):
        raise ValueError(f"The mode source {path} does not exist.")
    if "OUTCAR" in os.path.basename(path).upper():
        mode = imaginary_mode(cell, path)
        vectors = mode.vectors
        source = mode.source
    else:
        end = read_end_structure(path)
        vectors = displacement(cell, end) @ np.asarray(cell.lattice, dtype=float)
        source = f"direction to {os.path.basename(path)}"
    norms = np.linalg.norm(vectors, axis=1)
    peak = float(norms.max()) if len(norms) else 0.0
    if peak < 1e-8:
        raise ValueError("The mode source gives no displacement: the two structures coincide.")
    return Mode(vectors * (largest / peak), source)


def velocity_block(vectors: Sequence[Sequence[float]]) -> List[str]:
    """POSCAR lines for the direction: a blank line, then one Cartesian vector per atom."""
    return [""] + [
        "  {: >12.6f} {: >12.6f} {: >12.6f}".format(*[float(v) for v in vector]) for vector in vectors
    ]
