"""Recommended VASP PAW POTCAR names.

Source: VASP wiki, "Choosing pseudopotentials", the standard potentials of the
potpaw.64 PBE distribution (H to Cm, verified 2026-12-22).  Elements absent from
the table fall back to the plain element symbol.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

RECOMMENDED_PAW: Dict[str, str] = {
    "H": "H", "He": "He", "Li": "Li_sv", "Be": "Be_sv", "B": "B", "C": "C",
    "N": "N", "O": "O", "F": "F", "Ne": "Ne", "Na": "Na_pv", "Mg": "Mg_pv",
    "Al": "Al", "Si": "Si", "P": "P", "S": "S", "Cl": "Cl", "Ar": "Ar",
    "K": "K_sv", "Ca": "Ca_sv", "Sc": "Sc_sv", "Ti": "Ti_sv", "V": "V_sv",
    "Cr": "Cr_pv", "Mn": "Mn_pv", "Fe": "Fe_pv", "Co": "Co_pv", "Ni": "Ni_pv",
    "Cu": "Cu_pv", "Zn": "Zn", "Ga": "Ga_d", "Ge": "Ge_d", "As": "As",
    "Se": "Se", "Br": "Br", "Kr": "Kr", "Rb": "Rb_sv", "Sr": "Sr_sv",
    "Y": "Y_sv", "Zr": "Zr_sv", "Nb": "Nb_sv", "Mo": "Mo_sv", "Tc": "Tc_pv",
    "Ru": "Ru_pv", "Rh": "Rh_pv", "Pd": "Pd", "Ag": "Ag", "Cd": "Cd",
    "In": "In_d", "Sn": "Sn_d", "Sb": "Sb", "Te": "Te", "I": "I", "Xe": "Xe",
    "Cs": "Cs_sv", "Ba": "Ba_sv", "La": "La", "Ce": "Ce", "Pr": "Pr_3",
    "Nd": "Nd_3", "Pm": "Pm_3", "Sm": "Sm_3", "Eu": "Eu_3", "Gd": "Gd_3",
    "Tb": "Tb_3", "Dy": "Dy_3", "Ho": "Ho_3", "Er": "Er_3", "Tm": "Tm_3",
    "Yb": "Yb_3", "Lu": "Lu_3", "Hf": "Hf_pv",
    "Ta": "Ta_pv", "W": "W_sv", "Re": "Re_pv", "Os": "Os_pv", "Ir": "Ir",
    "Pt": "Pt", "Au": "Au", "Hg": "Hg", "Tl": "Tl_d", "Pb": "Pb_d",
    "Bi": "Bi_d", "Po": "Po_d", "At": "At", "Rn": "Rn", "Fr": "Fr_sv",
    "Ra": "Ra_sv", "Ac": "Ac", "Th": "Th", "Pa": "Pa", "U": "U",
    "Np": "Np", "Pu": "Pu", "Am": "Am", "Cm": "Cm",
}


def potcar_name(element: str, recommended: bool = True) -> str:
    element = str(element).strip().capitalize()
    if not recommended:
        return element
    return RECOMMENDED_PAW.get(element, element)


def potcar_names(elements: Sequence[str], recommended: bool = True) -> List[str]:
    return [potcar_name(element, recommended) for element in elements]


def unmapped_elements(elements: Sequence[str]) -> List[str]:
    """Elements with no entry in the recommended table (caller should warn)."""
    return [
        element
        for element in elements
        if str(element).strip().capitalize() not in RECOMMENDED_PAW
    ]


def frozen_f_elements(elements: Sequence[str]) -> List[str]:
    """Elements whose recommended potential (Nd_3, ...) keeps the 4f electrons in the core."""
    return [element for element in elements if potcar_name(element).endswith("_3")]


def potcar_directory(functional: str) -> str:
    """POTCAR set matching the functional.

    GGA = CA asks for LDA, which needs the LDA potentials; pointing it at the
    PBE set mixes two functionals in one run without any error from VASP.
    """
    if str(functional).upper().startswith("LDA"):
        return "$VASP_PP_PATH/potpaw_LDA"
    return "$VASP_PP_PATH/potpaw_PBE"


def concat_command(names: Sequence[str], potcar_dir: str = "$VASP_PP_PATH/potpaw_PBE") -> str:
    parts = " ".join(f'"{potcar_dir}/{name}/POTCAR"' for name in names)
    return f"cat {parts} > POTCAR"


_MAGNETIC = frozenset(
    "Sc Ti V Cr Mn Fe Co Ni Cu Y Zr Nb Mo Tc Ru Rh Pd Ag "
    "Hf Ta W Re Os Ir Pt Au".split()
)


def default_moment(element: str) -> float:
    """A conservative starting moment: 5 µB for 3d/4d/5d metals, 0.6 otherwise."""
    return 5.0 if element in _MAGNETIC else 0.6


def magmom_defaults(counts: Sequence[Tuple[str, int]]) -> str:
    """A conservative MAGMOM guess: 5 µB for 3d/4d/5d metals, 0.6 otherwise."""
    return " ".join(f"{count}*{default_moment(element)}" for element, count in counts)


_D_BLOCK = frozenset(
    "Sc Ti V Cr Mn Fe Co Ni Cu Zn Y Zr Nb Mo Tc Ru Rh Pd Ag Cd "
    "Hf Ta W Re Os Ir Pt Au Hg".split()
)
_F_BLOCK = frozenset(
    "La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu "
    "Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr".split()
)


def hubbard_l(element: str) -> int:
    """The shell a Hubbard U acts on: f (3) for lanthanides and actinides,
    d (2) for transition metals, p (1) for everything else."""
    if element in _F_BLOCK:
        return 3
    if element in _D_BLOCK:
        return 2
    return 1


def lmaxmix_for(elements: Sequence[str]) -> int:
    """LMAXMIX that keeps the on-site density of these elements: 6 with f, 4 with d, else 2."""
    if any(element in _F_BLOCK for element in elements):
        return 6
    if any(element in _D_BLOCK for element in elements):
        return 4
    return 2


# --------------------------------------------------------------------------
# the user's own POTCAR library
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class PotcarInfo:
    """One potential found in the user's library, with the header values we use."""

    name: str  # e.g. "Fe_pv"
    path: str
    titel: str  # e.g. "PAW_PBE Fe_pv 02Aug2007"
    enmax: float  # eV
    zval: float  # valence electrons


_TITEL = re.compile(r"^\s*TITEL\s*=\s*(.+?)\s*$", re.MULTILINE)
_ENMAX = re.compile(r"\bENMAX\s*=\s*([-+0-9.Ee]+)")
_LEXCH = re.compile(r"^\s*LEXCH\s*=\s*(\S+)", re.MULTILINE)
_ZVAL = re.compile(r"\bZVAL\s*=\s*([-+0-9.Ee]+)")


def read_potcar_header(path: str, name: str = "") -> PotcarInfo:
    """TITEL, ENMAX and ZVAL from the first header of a POTCAR file."""
    with open(path, encoding="ascii", errors="replace") as handle:
        head = "".join(line for _, line in zip(range(400), handle))
    titel, enmax, zval = _TITEL.search(head), _ENMAX.search(head), _ZVAL.search(head)
    if not (titel and enmax and zval):
        raise ValueError(f"{path} does not look like a POTCAR (no TITEL, ENMAX or ZVAL).")
    return PotcarInfo(
        name or os.path.basename(os.path.dirname(path)),
        path,
        titel.group(1),
        float(enmax.group(1)),
        float(zval.group(1)),
    )


def _set_folders(library: str, lda: bool) -> List[str]:
    """Sub-folders that hold a potential set of the right functional, best first.

    Accepts the layouts VASP ships (potpaw_PBE, potpaw_PBE.64, potpaw_LDA.54, ...)
    and plain PBE/LDA folders; the library may also be such a folder itself.
    """
    folders = [library]
    try:
        entries = sorted(os.listdir(library), reverse=True)  # .64 before .54 before plain
    except OSError:
        return folders
    for entry in entries:
        upper = entry.upper()
        full = os.path.join(library, entry)
        if not os.path.isdir(full):
            continue
        if lda and "LDA" in upper or not lda and "PBE" in upper and "LDA" not in upper:
            folders.append(full)
    return folders


def _other_functional(path: str, lda: bool) -> bool:
    """True when the header names the other functional: PAW_PBE for LDA, a plain PAW for PBE.

    The library may itself be one of the sets, so the folder name alone does not
    keep PBE potentials out of an LDA run.
    """
    try:
        with open(path, encoding="ascii", errors="replace") as handle:
            head = "".join(line for _, line in zip(range(400), handle))
    except OSError:
        return False
    titel, lexch = _TITEL.search(head), _LEXCH.search(head)
    kind = titel.group(1).split()[0].upper() if titel else ""
    if lda:
        return kind in ("PAW_PBE", "PAW_GGA")
    return kind in ("PAW", "PAW_LDA") and not (lexch and lexch.group(1).upper() == "PE")


def find_potcar(library: str, name: str, functional: str = "PBE") -> Optional[str]:
    lda = str(functional).upper().startswith("LDA")
    for folder in _set_folders(library, lda):
        path = os.path.join(folder, name, "POTCAR")
        if os.path.isfile(path) and not _other_functional(path, lda):
            return path
    return None


def resolve_library(
    library: str, names: Sequence[str], functional: str = "PBE"
) -> Tuple[List[PotcarInfo], List[str]]:
    """The potentials for ``names`` in order, and the names that were not found.

    A potential made for the other functional (PBE or LDA) counts as not found.
    """
    found: List[PotcarInfo] = []
    missing: List[str] = []
    for name in names:
        path = find_potcar(library, name, functional)
        if path is None:
            missing.append(name)
            continue
        try:
            found.append(read_potcar_header(path, name))
        except (OSError, ValueError):
            missing.append(name)
    return found, missing


def assemble_potcar(potcars: Sequence[PotcarInfo]) -> str:
    """The POTCAR file: each potential's file, in order, as VASP expects."""
    parts = []
    for info in potcars:
        with open(info.path, encoding="ascii", errors="strict", newline="") as handle:
            text = handle.read()
        parts.append(text if text.endswith("\n") else text + "\n")
    return "".join(parts)
