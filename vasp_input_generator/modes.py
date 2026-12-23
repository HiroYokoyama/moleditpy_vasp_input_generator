"""Second structures and vibrational modes, for dimer, IRC and NEB runs.

An improved-dimer (IBRION=44) or IRC (IBRION=40) run starts from a guess of
the reaction direction, given to VASP as the velocity block of POSCAR (one
Cartesian vector per atom after a blank line). It is read here from either

- a second structure (POSCAR / CONTCAR / CIF): the direction is that structure
  minus the current one, taken through the nearest periodic image. A CONTCAR
  that coincides with the current structure gives the direction in its velocity
  block instead, where a dimer run leaves its axis; or
- the OUTCAR of a frequency run (IBRION=5-8): its largest imaginary mode, as a
  displacement (divided by the square root of the masses).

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
from .elements import atomic_mass

#: Modes below this are translations or numerical noise, not a reaction coordinate.
MIN_IMAGINARY_CM = 20.0
#: Structures closer than this (A, largest atom) are the same one written with other rounding.
MIN_DISPLACEMENT = 0.01
#: Cells that differ by more than this (A, any vector component) are different cells.
CELL_TOLERANCE = 0.01
#: No two atoms come this close (A) on a sensible path.
MIN_DISTANCE = 0.5


@dataclass(frozen=True)
class EndStructure:
    lattice: np.ndarray
    species: Tuple[str, ...]  # one per atom, file order
    fract: np.ndarray  # (n, 3)
    velocities: Optional[np.ndarray] = None  # (n, 3) Cartesian, None when the file has none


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
        # One factor for everything, or one each for the x, y and z components.
        scale = np.array(_leading_numbers(lines[1])[:3])
        scale = scale if len(scale) == 3 else scale[:1]
        lattice = np.array([[float(v) for v in lines[2 + i].split()[:3]] for i in range(3)])
    except (ValueError, IndexError):
        raise ValueError(f"{os.path.basename(path)}: unreadable scale or lattice.") from None
    if not len(scale) or (len(scale) == 3 and scale.min() <= 0):
        raise ValueError(f"{os.path.basename(path)}: unreadable scale or lattice.")
    if scale[0] < 0:  # a single negative scale is the cell volume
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
    return EndStructure(lattice, species, coords, _velocities(lines[row + total:], total, lattice))


def _leading_numbers(line: str) -> List[float]:
    values = []
    for word in line.split():
        try:
            values.append(float(word))
        except ValueError:
            break  # a comment after the numbers
    return values


def _velocities(lines: Sequence[str], total: int, lattice: np.ndarray) -> Optional[np.ndarray]:
    """The velocity block after the positions (Cartesian), or None.

    Its first line names the coordinates and an empty one means Cartesian, which
    is what VASP writes. What follows the vectors (predictor-corrector data of an
    MD run) is not read.
    """
    if lines and "lattice velocities" in lines[0].lower():
        lines = lines[8:]  # this title, a state line, three velocities, three vectors
    if len(lines) <= total or lines[0].strip()[:1] not in ("", "c", "C", "k", "K", "d", "D"):
        return None
    try:
        vectors = np.array([[float(v) for v in line.split()[:3]] for line in lines[1:total + 1]])
    except ValueError:
        return None
    if vectors.shape != (total, 3):
        return None
    return vectors @ lattice if lines[0].strip()[:1] in ("d", "D") else vectors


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


def _standard(lattice: np.ndarray) -> np.ndarray:
    """The lattice turned so that a lies along x and b in the xy plane."""
    return np.linalg.cholesky(lattice @ lattice.T)


def _check_same_cell(cell: Cell, end: EndStructure) -> None:
    """Fractional coordinates only mean the same positions in the same cell.

    A cell of the same shape in another orientation (CIF and POSCAR conventions
    differ) is the same cell for this purpose.
    """
    here, there = np.asarray(cell.lattice, dtype=float), np.asarray(end.lattice, dtype=float)
    if np.abs(here - there).max() <= CELL_TOLERANCE:
        return
    try:
        if np.abs(_standard(here) - _standard(there)).max() <= CELL_TOLERANCE:
            return
    except np.linalg.LinAlgError:
        pass  # a flat cell, reported below as another one

    def shape(lattice):
        lengths = np.linalg.norm(lattice, axis=1)
        unit = lattice / np.where(lengths > 0, lengths, 1.0)[:, None]
        cosines = [float(np.dot(unit[i], unit[j])) for i, j in ((1, 2), (0, 2), (0, 1))]
        angles = np.degrees(np.arccos(np.clip(cosines, -1.0, 1.0)))
        return "{:.3f} {:.3f} {:.3f} A, {:.2f} {:.2f} {:.2f} deg".format(*lengths, *angles)

    raise ValueError(
        f"The second structure has another cell ({shape(there)}) than the current one "
        f"({shape(here)}), so its positions would be stretched. Use the same cell for both: "
        "for a molecule, choose the 'Manual cell' source with the same lengths and angles "
        "when you write each of the two (the automatic vacuum box follows each geometry)."
    )


_NEIGHBOURS = np.array(
    # the unshifted image first, so that it wins a tie
    sorted(np.ndindex(3, 3, 3), key=lambda n: n != (1, 1, 1)), dtype=float
) - 1.0


def _nearest_image(delta: np.ndarray, lattice: np.ndarray) -> np.ndarray:
    """Each fractional displacement through its shortest periodic image.

    Rounding every axis by itself misses the shortest one in a skewed cell, so
    the 27 images around it are compared.
    """
    delta = delta - np.round(delta)
    choices = delta[:, None, :] + _NEIGHBOURS[None, :, :]
    lengths = np.linalg.norm(choices @ lattice, axis=2)
    lengths[:, 0] -= 1e-6
    return choices[np.arange(len(delta)), np.argmin(lengths, axis=1)]


def displacement(cell: Cell, end: EndStructure) -> np.ndarray:
    """Fractional displacement start -> end per atom, each through its nearest image."""
    species, fract = _start(cell)
    if tuple(end.species) != species:
        raise ValueError(
            "The second structure does not have the same atoms in the same order "
            f"({len(end.species)} atoms; this cell has {len(species)}, sorted by species)."
        )
    _check_same_cell(cell, end)
    return _nearest_image(end.fract - fract, np.asarray(cell.lattice, dtype=float))


def _check_path(cell: Cell, delta: np.ndarray, steps: Sequence[float]) -> None:
    """Refuse a straight path on which two atoms run into each other.

    That is what happens when atoms of one element are listed in another order
    in the second file: they trade places.
    """
    species, fract = _start(cell)
    lattice = np.asarray(cell.lattice, dtype=float)
    first, second = np.triu_indices(len(species), k=1)
    if not len(first):
        return

    def distances(step):
        # Rounding each axis is enough here: it finds every image this close
        # unless the lattice planes are themselves about 1 A apart.
        moved = fract + delta * step
        gap = moved[first] - moved[second]
        return np.linalg.norm((gap - np.round(gap)) @ lattice, axis=1)

    apart = distances(0.0) >= MIN_DISTANCE  # overlaps of the current cell have their own warning
    for step in steps:
        gaps = np.where(apart, distances(step), np.inf)
        pair = int(np.argmin(gaps))
        if gaps[pair] < MIN_DISTANCE:
            i, j = int(first[pair]), int(second[pair])
            raise ValueError(
                f"On the way to the second structure atoms {i + 1} ({species[i]}) and {j + 1} "
                f"({species[j]}) come within {gaps[pair]:.2f} A of each other. Atoms of the same "
                "element may be in another order in the two files: list them in the same order."
            )


def images(cell: Cell, end: EndStructure, count: int) -> List[np.ndarray]:
    """Fractional coordinates of the 00 .. count+1 NEB structures, linearly interpolated.

    The start cell's lattice is kept for every image.
    """
    _, fract = _start(cell)
    delta = displacement(cell, end)
    total = max(1, int(count)) + 1
    # The middle too: with an even number of images it is not one of them.
    _check_path(cell, delta, [step / total for step in range(1, total + 1)] + [0.5])
    return [fract + delta * (step / total) for step in range(total + 1)]


_MODE_HEADER = re.compile(
    r"^\s*(\d+)\s+f(/i)?\s*=\s*([-0-9.Ee+]+)\s*THz.*?([-0-9.Ee+]+)\s*cm-1", re.IGNORECASE
)


def read_outcar_modes(path: str) -> List[Tuple[float, bool, np.ndarray, np.ndarray]]:
    """(frequency cm-1, imaginary, positions, vectors) for each mode in an OUTCAR,
    the vectors as VASP printed them (see ``_read_modes``)."""
    with open(path, encoding="utf-8", errors="replace") as handle:
        return _read_modes(handle.read().splitlines(), os.path.basename(path))[0]


def _read_modes(lines: Sequence[str], name: str):
    """The modes of an OUTCAR and whether their vectors are displacements.

    VASP prints the eigenvectors of the dynamical matrix, which are the
    displacements times sqrt(mass). With NWRITE=3 it repeats them "after division
    by SQRT(mass)", under a second copy of the same heading; that block is
    preferred. The last block of its kind is read.
    """
    starts = {False: [], True: []}
    title = -10
    for i, line in enumerate(lines):
        if "Eigenvectors after division by SQRT(mass)" in line:
            title = i
            starts[True].append(i)
        elif "Eigenvectors and eigenvalues of the dynamical matrix" in line and i - title > 5:
            starts[False].append(i)
    divided = bool(starts[True])
    if not divided and not starts[False]:
        raise ValueError(f"{name} has no vibrational modes (run IBRION=5-8 first).")
    return _mode_block(lines, starts[divided][-1] + 1), divided


def _mode_block(lines: Sequence[str], i: int) -> List[Tuple[float, bool, np.ndarray, np.ndarray]]:
    """The modes listed from line ``i`` on."""
    modes = []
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


def _outcar_masses(lines: Sequence[str], count: int) -> Optional[np.ndarray]:
    """The mass of each of ``count`` atoms as the run used it, or None if not listed."""
    masses: List[str] = []
    numbers: List[int] = []
    for line in lines:
        if "POMASS =" in line and "ZVAL" not in line:
            # two decimals each, without a space between masses above 100
            masses = re.findall(r"\d+\.\d\d", line)
        elif "ions per type =" in line:
            numbers = [int(v) for v in re.findall(r"\d+", line.split("=", 1)[1])]
    if not masses or len(masses) != len(numbers) or sum(numbers) != count:
        return None
    values = np.repeat([float(mass) for mass in masses], numbers)
    return values if values.min() > 0 else None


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
    with open(path, encoding="utf-8", errors="replace") as handle:
        lines = handle.read().splitlines()
    modes, divided = _read_modes(lines, os.path.basename(path))
    modes = [m for m in modes if m[1] and m[0] >= MIN_IMAGINARY_CM]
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
    masses = None
    if not divided:
        masses = _outcar_masses(lines, count)
        if masses is not None:
            vectors = vectors / np.sqrt(masses)[:, None]
    order = _match_rows(cell, positions)
    if order is not None:
        vectors = vectors[order]
    if not divided and masses is None:
        # e.g. only the end of an OUTCAR was kept: standard atomic masses
        elements = [atom.element for atom in sorted_by_species(cell)[0]]
        vectors = vectors / np.sqrt([atomic_mass(element) for element in elements])[:, None]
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
        lattice = np.asarray(cell.lattice, dtype=float)
        delta = displacement(cell, end)
        vectors = delta @ lattice
        source = f"direction to {os.path.basename(path)}"
        if float(np.linalg.norm(vectors, axis=1).max(initial=0.0)) < MIN_DISPLACEMENT:
            # The CONTCAR of a dimer run on the structure it found: what is left
            # is rounding, and the direction is in the velocity block.
            if end.velocities is None or np.abs(end.velocities).max(initial=0.0) < 1e-8:
                raise ValueError(
                    "The mode source gives no displacement: the two structures coincide "
                    f"(within {MIN_DISPLACEMENT:g} A) and the file has no velocity block to "
                    "take a direction from."
                )
            # through fractional coordinates, in case the file's axes are turned
            vectors = end.velocities @ np.linalg.inv(end.lattice) @ lattice
            source = (
                f"velocity block of {os.path.basename(path)}, whose structure is the current one"
            )
        else:
            _check_path(cell, delta, (0.5, 1.0))
    norms = np.linalg.norm(vectors, axis=1)
    peak = float(norms.max()) if len(norms) else 0.0
    if peak < 1e-8:
        raise ValueError(f"The mode in {os.path.basename(path)} moves no atom.")
    return Mode(vectors * (largest / peak), source)


def velocity_block(vectors: Sequence[Sequence[float]]) -> List[str]:
    """POSCAR lines for the direction: a blank line, then one Cartesian vector per atom."""
    return [""] + [
        "  {: >12.6f} {: >12.6f} {: >12.6f}".format(*[float(v) for v in vector]) for vector in vectors
    ]
