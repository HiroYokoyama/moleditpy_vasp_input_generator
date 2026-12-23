"""VASP input generator dialog."""

from __future__ import annotations

import logging
import math
import os
import re
from typing import List, Optional, Tuple

from PySide6.QtCore import QEvent, Qt, QTimer
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from . import PLUGIN_NAME, PLUGIN_VERSION
from . import cluster_link, kpath, workflow, writer
from .cell_model import CELL_PROPERTY, molecule_charge_and_multiplicity, sorted_by_species
from .structure_panel import (
    SOURCE_MANUAL,
    SOURCE_MOLECULE,
    StructurePanel,
    accept_drop_as_copy,
    dropped_cif_path,
)

#: Cells whose atoms are the ones of the molecule open in MoleditPy.
_MOLECULE_CELLS = ("molecule", "manual", "molecule_cell")

_NUMBER = re.compile(r"\+?(?:\d+\.?\d*|\.\d+)(?:[eEdD][+-]?\d+)?", re.ASCII)
_TITEL_ELEMENT = re.compile(r"\s*TITEL\s*=\s*\S+\s+([A-Z][a-z]?)")
_ICHARG_11 = re.compile(r"(?:^|;)\s*ICHARG\s*=\s*11\b", re.IGNORECASE | re.MULTILINE)


def parse_ediff(text: str) -> Optional[float]:
    """EDIFF as typed, Fortran exponents (1D-6) included; None when VASP could not use it."""
    text = str(text).strip()
    if not _NUMBER.fullmatch(text):
        return None
    value = float(re.sub("[dD]", "e", text))
    return value if math.isfinite(value) and value > 0 else None


def potcar_species(path: str) -> List[str]:
    """The elements of a POTCAR file in order, one for each of its TITEL lines."""
    species = []
    with open(path, encoding="ascii", errors="replace") as handle:
        for line in handle:
            match = _TITEL_ELEMENT.match(line)
            if match:
                species.append(match.group(1))
    return species


def _scrolled(widget: QWidget) -> QScrollArea:
    """A tab page that scrolls instead of forcing the dialog taller than the screen."""
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setFrameShape(QFrame.Shape.NoFrame)
    area.setWidget(widget)
    return area


class _AtomList:
    """The atoms of a cell, read like a molecule."""

    def __init__(self, atoms):
        self._atoms = atoms

    def GetNumAtoms(self):  # noqa: N802 - RDKit naming
        return len(self._atoms)

    def GetAtomWithIdx(self, index):  # noqa: N802 - RDKit naming
        return self._atoms[index]


class VaspInputDialog(QDialog):
    _saved_directory: Optional[str] = None  # the last directory written
    _saved_files: Optional[dict] = None  # what was written there

    def __init__(
        self,
        parent=None,
        persistent_settings=None,
        get_molecule=None,
        get_selected_indices=None,
        mark_modified=None,
        get_cif_viewer=None,
        context=None,
    ):
        super().__init__(parent)
        self.setWindowTitle(f"{PLUGIN_NAME} v{PLUGIN_VERSION}")
        self.resize(940, 720)

        self.persistent_settings = persistent_settings if persistent_settings is not None else {}
        self.get_selected_indices = get_selected_indices
        self.mark_modified = mark_modified
        self.context = context
        self.setAcceptDrops(True)
        self._updating = False
        self._cell = None
        self._net_charge = 0
        self._multiplicity = 1
        self._error = ""  # why there is nothing to write, or "" when there is
        self._built_files: dict = {}  # what the preview shows and Save writes
        self._built_molecule = None  # the molecule's state when they were built
        self._frozen: List[int] = []  # atoms to freeze, numbered in the source molecule
        self._frozen_atom_count: Optional[int] = None  # the atoms that molecule had
        self._get_molecule = get_molecule

        layout = QVBoxLayout(self)
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs, 1)

        self.structure_panel = StructurePanel(
            get_molecule=get_molecule, get_cif_viewer=get_cif_viewer, context=context
        )
        structure_tab = QWidget()
        structure_layout = QVBoxLayout(structure_tab)
        structure_layout.addWidget(self.structure_panel)
        structure_layout.addWidget(self._build_poscar_box())
        structure_layout.addStretch(1)
        self.tabs.addTab(structure_tab, "Structure")

        self.tabs.addTab(_scrolled(self._build_calculation_tab()), "Calculation")
        self.tabs.addTab(_scrolled(self._build_corrections_tab()), "Corrections")
        self.tabs.addTab(self._build_kpoints_tab(), "K-points")
        self.tabs.addTab(_scrolled(self._build_workflow_tab()), "Workflow")

        self.preview = QPlainTextEdit()
        self.preview.setReadOnly(True)
        self.preview.setFont(QFont("Courier New", 9))
        self.tabs.addTab(self.preview, "Preview")

        self.warning_label = QLabel()
        self.warning_label.setWordWrap(True)
        self.warning_label.setTextFormat(Qt.TextFormat.RichText)
        self.warning_label.setStyleSheet("QLabel { color: #b36b00; }")
        self.warning_label.setVisible(False)
        layout.addWidget(self.warning_label)

        buttons = QDialogButtonBox()
        self.save_button = buttons.addButton("Save Files...", QDialogButtonBox.ButtonRole.AcceptRole)
        self.copy_button = buttons.addButton("Copy Preview", QDialogButtonBox.ButtonRole.ActionRole)
        self.submit_button = buttons.addButton(
            "Submit to Cluster...", QDialogButtonBox.ButtonRole.ActionRole
        )
        self.submit_button.setToolTip(
            "Save the files and hand them to the Job Manager plugin, which uploads "
            "and submits them to a remote cluster."
        )
        # Only meaningful with Job Manager installed; otherwise it is not shown.
        self.submit_button.setVisible(cluster_link.is_available(self.parent()))
        buttons.addButton(QDialogButtonBox.StandardButton.Close)
        self.save_button.clicked.connect(self.save_files)
        self.copy_button.clicked.connect(self.copy_preview)
        self.submit_button.clicked.connect(self.submit_to_cluster)
        buttons.rejected.connect(self.close)
        layout.addWidget(buttons)

        self.apply_settings(self.persistent_settings)
        self.structure_panel.changed.connect(self.update_preview)

    # -- tab construction -------------------------------------------------

    def _build_poscar_box(self) -> QGroupBox:
        box = QGroupBox("POSCAR")
        form = QFormLayout(box)
        self.coord_combo = QComboBox()
        self.coord_combo.addItems(writer.COORD_MODES)
        form.addRow("Coordinates:", self.coord_combo)
        self.selective_check = QCheckBox("Selective dynamics (freeze the atoms selected in MoleditPy)")
        self.selective_check.setToolTip(
            "The atoms selected in MoleditPy are written as F F F, in every copy of a "
            "supercell.\n"
            "They stay frozen when the selection is cleared and when the project is opened "
            "again.\n"
            "Select other atoms to replace them; untick this box to free them all. They are "
            "also forgotten\n"
            "when the molecule gets another number of atoms or another document is opened."
        )
        self.frozen_label = QLabel("")
        selective_row = QHBoxLayout()
        selective_row.addWidget(self.selective_check)
        selective_row.addWidget(self.frozen_label)
        selective_row.addStretch(1)
        form.addRow("", selective_row)
        self.title_edit = QLineEdit()
        form.addRow("Title:", self.title_edit)

        self.coord_combo.currentTextChanged.connect(self.update_preview)
        self.selective_check.toggled.connect(self.update_preview)
        self.title_edit.textChanged.connect(self.update_preview)
        return box

    def _build_calculation_tab(self) -> QWidget:
        tab = QWidget()
        outer = QVBoxLayout(tab)

        main_box = QGroupBox("Calculation")
        form = QFormLayout(main_box)
        self.task_combo = QComboBox()
        self.task_combo.addItems(writer.TASKS)
        form.addRow("Task:", self.task_combo)
        self.functional_combo = QComboBox()
        self.functional_combo.addItems(writer.FUNCTIONALS)
        form.addRow("Functional:", self.functional_combo)
        self.encut_spin = QDoubleSpinBox()
        self.encut_spin.setRange(100.0, 2000.0)
        self.encut_spin.setSingleStep(10.0)
        self.encut_spin.setSuffix(" eV")
        form.addRow("ENCUT:", self.encut_spin)
        self.ediff_edit = QLineEdit()
        self.ediff_edit.setToolTip("Energy convergence of the SCF in eV, e.g. 1e-6 (1D-6 works too).")
        form.addRow("EDIFF:", self.ediff_edit)
        self.ediffg_spin = QDoubleSpinBox()
        self.ediffg_spin.setRange(-10.0, 10.0)
        self.ediffg_spin.setDecimals(6)
        self.ediffg_spin.setSingleStep(0.01)
        form.addRow("EDIFFG:", self.ediffg_spin)
        self.nsw_spin = QSpinBox()
        self.nsw_spin.setRange(0, 100000)
        form.addRow("NSW:", self.nsw_spin)
        self.vdw_combo = QComboBox()
        self.vdw_combo.addItems(writer.VDW_OPTIONS)
        form.addRow("Dispersion:", self.vdw_combo)
        outer.addWidget(main_box)

        elec_box = QGroupBox("Electronic structure")
        elec_form = QFormLayout(elec_box)
        self.smearing_combo = QComboBox()
        self.smearing_combo.addItems(writer.SMEARING)
        elec_form.addRow("Smearing:", self.smearing_combo)
        self.sigma_spin = QDoubleSpinBox()
        self.sigma_spin.setRange(0.001, 2.0)
        self.sigma_spin.setDecimals(3)
        self.sigma_spin.setSingleStep(0.01)
        elec_form.addRow("SIGMA:", self.sigma_spin)
        self.spin_combo = QComboBox()
        self.spin_combo.addItems(writer.SPIN_MODES)
        self.spin_combo.setToolTip(
            "Noncollinear and spin-orbit runs write three MAGMOM components per atom "
            "and need the vasp_ncl executable."
        )
        elec_form.addRow("Spin:", self.spin_combo)
        self.magmom_check = QCheckBox("Guess initial moments (5 \u00b5B for d metals, 0.6 otherwise)")
        elec_form.addRow("", self.magmom_check)
        self.magmom_edit = QLineEdit()
        self.magmom_edit.setPlaceholderText("Fe=3 O=0   (per species; overrides the guess)")
        self.magmom_edit.setToolTip(
            "Initial magnetic moment per species in \u00b5B, written into MAGMOM in POSCAR "
            "order. Species not listed take the guess, or 0 when the guess is off."
        )
        elec_form.addRow("Moments:", self.magmom_edit)
        self.prec_combo = QComboBox()
        self.prec_combo.addItems(["Normal", "Accurate", "Single", "Low"])
        elec_form.addRow("PREC:", self.prec_combo)
        self.algo_combo = QComboBox()
        self.algo_combo.addItems(["Normal", "Fast", "VeryFast", "All", "Damped"])
        elec_form.addRow("ALGO:", self.algo_combo)
        self.lreal_combo = QComboBox()
        self.lreal_combo.addItems(["Auto", ".FALSE.", "On"])
        elec_form.addRow("LREAL:", self.lreal_combo)
        self.nelm_spin = QSpinBox()
        self.nelm_spin.setRange(1, 10000)
        elec_form.addRow("NELM:", self.nelm_spin)
        self.ncore_spin = QSpinBox()
        self.ncore_spin.setRange(0, 1024)
        self.ncore_spin.setSpecialValueText("off")
        elec_form.addRow("NCORE:", self.ncore_spin)
        self.lwave_check = QCheckBox("LWAVE")
        self.lcharg_check = QCheckBox("LCHARG")
        flags = QHBoxLayout()
        flags.addWidget(self.lwave_check)
        flags.addWidget(self.lcharg_check)
        flags.addStretch(1)
        elec_form.addRow("Write:", flags)
        outer.addWidget(elec_box)

        md_box = QGroupBox("Molecular dynamics")
        md_form = QFormLayout(md_box)
        self.temp_spin = QDoubleSpinBox()
        self.temp_spin.setRange(0.0, 10000.0)
        self.temp_spin.setSuffix(" K")
        md_form.addRow("Temperature:", self.temp_spin)
        self.potim_spin = QDoubleSpinBox()
        self.potim_spin.setRange(0.01, 100.0)
        self.potim_spin.setSingleStep(0.1)
        self.potim_spin.setSuffix(" fs")
        md_form.addRow("POTIM:", self.potim_spin)
        self.pressure_spin = QDoubleSpinBox()
        self.pressure_spin.setRange(-1e6, 1e6)
        self.pressure_spin.setDecimals(1)
        self.pressure_spin.setSuffix(" kB")
        self.pressure_spin.setToolTip("External pressure for NPT (PSTRESS); 1 kB = 0.1 GPa.")
        md_form.addRow("Pressure (NPT):", self.pressure_spin)
        self.gamma_spin = QDoubleSpinBox()
        self.gamma_spin.setRange(0.0, 1000.0)
        self.gamma_spin.setSuffix(" 1/ps")
        self.gamma_spin.setToolTip("Langevin friction on the atoms (LANGEVIN_GAMMA, every species).")
        md_form.addRow("Atom friction (NPT):", self.gamma_spin)
        self.gamma_l_spin = QDoubleSpinBox()
        self.gamma_l_spin.setRange(0.0, 1000.0)
        self.gamma_l_spin.setSuffix(" 1/ps")
        self.gamma_l_spin.setToolTip("Langevin friction on the lattice (LANGEVIN_GAMMA_L).")
        md_form.addRow("Lattice friction (NPT):", self.gamma_l_spin)
        self.pmass_spin = QDoubleSpinBox()
        self.pmass_spin.setRange(1.0, 1e7)
        self.pmass_spin.setDecimals(0)
        self.pmass_spin.setSuffix(" amu")
        self.pmass_spin.setToolTip(
            "Fictitious lattice mass (PMASS). System-dependent: the VASP wiki advises testing it."
        )
        md_form.addRow("Lattice mass (NPT):", self.pmass_spin)
        outer.addWidget(md_box)

        ts_box = QGroupBox("Transition state / IRC")
        ts_form = QFormLayout(ts_box)
        mode_row = QHBoxLayout()
        self.mode_edit = QLineEdit()
        self.mode_edit.setPlaceholderText("End structure (POSCAR, CONTCAR, CIF) or OUTCAR of a frequency run")
        self.mode_edit.setToolTip(
            "The starting direction of a dimer or IRC run, written as POSCAR's velocity "
            "block: towards an end structure (same atoms, POSCAR order), or along the "
            "largest imaginary mode of an IBRION=5-8 OUTCAR."
        )
        mode_button = QPushButton("Browse...")
        mode_button.clicked.connect(self._choose_mode_source)
        mode_row.addWidget(self.mode_edit, 1)
        mode_row.addWidget(mode_button)
        ts_form.addRow("Mode source:", mode_row)
        outer.addWidget(ts_box)

        extra_box = QGroupBox("Additional INCAR tags")
        extra_layout = QVBoxLayout(extra_box)
        self.extra_edit = QPlainTextEdit()
        self.extra_edit.setPlaceholderText("NBANDS = 48\nLASPH = .TRUE.")
        self.extra_edit.setMaximumHeight(110)
        extra_layout.addWidget(self.extra_edit)
        outer.addWidget(extra_box)

        potcar_box = QGroupBox("POTCAR")
        potcar_form = QFormLayout(potcar_box)
        self.potcar_check = QCheckBox("Use the VASP recommended PAW set (Fe_pv, Ti_sv, ...)")
        potcar_form.addRow("", self.potcar_check)
        library_row = QHBoxLayout()
        self.potcar_library_edit = QLineEdit()
        self.potcar_library_edit.setPlaceholderText("Folder of your licensed potentials (optional)")
        self.potcar_library_edit.setToolTip(
            "Point at a folder holding <name>/POTCAR, or potpaw_PBE.64 / potpaw_LDA.64 sets "
            "inside it. POTCAR is then assembled in POSCAR order, ENCUT is checked against "
            "ENMAX and NELECT is written for a charged cell. Without it only a note on "
            "assembling POTCAR is written."
        )
        library_button = QPushButton("Browse...")
        library_button.clicked.connect(self._choose_potcar_library)
        library_row.addWidget(self.potcar_library_edit, 1)
        library_row.addWidget(library_button)
        potcar_form.addRow("Library:", library_row)
        outer.addWidget(potcar_box)
        outer.addStretch(1)

        for widget in (
            self.task_combo,
            self.functional_combo,
            self.vdw_combo,
            self.smearing_combo,
            self.spin_combo,
            self.prec_combo,
            self.algo_combo,
            self.lreal_combo,
        ):
            widget.currentTextChanged.connect(self.update_preview)
        for widget in (
            self.encut_spin,
            self.ediffg_spin,
            self.sigma_spin,
            self.temp_spin,
            self.potim_spin,
            self.pressure_spin,
            self.gamma_spin,
            self.gamma_l_spin,
            self.pmass_spin,
        ):
            widget.valueChanged.connect(self.update_preview)
        for widget in (self.nsw_spin, self.nelm_spin, self.ncore_spin):
            widget.valueChanged.connect(self.update_preview)
        for widget in (
            self.magmom_check,
            self.lwave_check,
            self.lcharg_check,
            self.potcar_check,
        ):
            widget.toggled.connect(self.update_preview)
        self.ediff_edit.textChanged.connect(self.update_preview)
        self.potcar_library_edit.editingFinished.connect(self.update_preview)
        self.mode_edit.editingFinished.connect(self.update_preview)
        self.magmom_edit.textChanged.connect(self.update_preview)
        self.extra_edit.textChanged.connect(self.update_preview)
        self.task_combo.textActivated.connect(self._task_picked)
        self.functional_combo.textActivated.connect(self._task_picked)
        return tab

    def _build_corrections_tab(self) -> QWidget:
        tab = QWidget()
        self._corrections_layout = outer = QVBoxLayout(tab)

        ldau_box = QGroupBox("DFT+U (Dudarev, LDAUTYPE = 2)")
        ldau_form = QFormLayout(ldau_box)
        self.ldau_check = QCheckBox("Add a Hubbard U")
        ldau_form.addRow("", self.ldau_check)
        self.ldau_edit = QLineEdit()
        self.ldau_edit.setPlaceholderText("Fe=4.0 Ni=6.2   (U - J in eV, per species)")
        self.ldau_edit.setToolTip(
            "Effective U per species. The shell follows the element: f for lanthanides "
            "and actinides, d for transition metals, p otherwise. Species not listed "
            "get no on-site term (LDAUL = -1). LMAXMIX is raised to 4 (d) or 6 (f)."
        )
        ldau_form.addRow("U values:", self.ldau_edit)
        outer.addWidget(ldau_box)

        dipole_box = QGroupBox("Dipole correction")
        dipole_form = QFormLayout(dipole_box)
        self.dipole_combo = QComboBox()
        self.dipole_combo.addItems(writer.DIPOLE_MODES)
        self.dipole_combo.setToolTip(
            "Corrects the energy, potential and forces for the dipole of an asymmetric "
            "slab or a polar molecule. DIPOL is set to the atoms' centre."
        )
        dipole_form.addRow("Mode:", self.dipole_combo)
        outer.addWidget(dipole_box)

        charge_box = QGroupBox("Charge")
        charge_form = QFormLayout(charge_box)
        self.charge_from_molecule_check = QCheckBox("Use the molecule's formal charge")
        self.charge_from_molecule_check.setToolTip(
            "The sum of the formal charges of the cell's atoms: a supercell carries one charge "
            "per copy. A cell read from a CIF counts as neutral."
        )
        charge_form.addRow("", self.charge_from_molecule_check)
        self.charge_spin = QSpinBox()
        self.charge_spin.setRange(-1000, 1000)
        self.charge_spin.setToolTip(
            "Net charge of the cell. NELECT = POTCAR valence electrons - charge is written "
            "when a POTCAR library is set."
        )
        charge_form.addRow("Net charge:", self.charge_spin)
        outer.addWidget(charge_box)
        outer.addStretch(1)

        self.charge_from_molecule_check.toggled.connect(self._charge_source_changed)
        self.charge_spin.valueChanged.connect(self.update_preview)

        self.dipole_combo.currentTextChanged.connect(self.update_preview)

        self.ldau_check.toggled.connect(self.update_preview)
        self.ldau_edit.textChanged.connect(self.update_preview)
        return tab

    def _build_workflow_tab(self) -> QWidget:
        tab = QWidget()
        outer = QVBoxLayout(tab)
        box = QGroupBox("Multi-step workflow (one run script)")
        form = QFormLayout(box)
        self.wf_optimize_combo = QComboBox()
        self.wf_optimize_combo.addItems(workflow.OPTIMIZE_CHOICES)
        form.addRow("Relax first:", self.wf_optimize_combo)
        self.wf_bands_check = QCheckBox("Band structure along the high-symmetry path")
        form.addRow("After the SCF:", self.wf_bands_check)
        self.wf_dos_check = QCheckBox("Density of states (tetrahedron)")
        form.addRow("", self.wf_dos_check)
        self.wf_dos_factor_spin = QSpinBox()
        self.wf_dos_factor_spin.setRange(1, 8)
        self.wf_dos_factor_spin.setPrefix("x")
        self.wf_dos_factor_spin.setToolTip("The DOS mesh is the SCF mesh times this (c stays 1 for a slab).")
        form.addRow("DOS mesh:", self.wf_dos_factor_spin)
        outer.addWidget(box)

        run_box = QGroupBox("Run script")
        run_form = QFormLayout(run_box)
        self.wf_np_spin = QSpinBox()
        self.wf_np_spin.setRange(1, 100000)
        self.wf_np_spin.setToolTip(
            "MPI processes when neither NP nor the scheduler (SLURM_NTASKS, PBS_NP) sets them."
        )
        run_form.addRow("Default MPI processes:", self.wf_np_spin)
        self.neb_images_spin = QSpinBox()
        self.neb_images_spin.setRange(1, 64)
        self.neb_images_spin.setToolTip(
            "Images between the start and the end structure (mode source) for the NEB task; "
            "the MPI process count must be a multiple of it."
        )
        run_form.addRow("NEB images:", self.neb_images_spin)
        outer.addWidget(run_box)

        hint = QLabel(
            f"With any workflow step ticked, Save writes {workflow.SCRIPT}, one INCAR and "
            "KPOINTS per step (INCAR.scf, KPOINTS.bands, ...), POSCAR and POTCAR. The script "
            "runs each step in its own directory (01_relax, 02_scf, 03_bands, 04_dos), carrying "
            "the relaxed structure and the SCF density forward. Submit it with Job Manager as "
            "a Bash script, or run it with bash."
        )
        hint.setWordWrap(True)
        outer.addWidget(hint)
        outer.addStretch(1)

        self.wf_optimize_combo.currentTextChanged.connect(self.update_preview)
        for check in (self.wf_bands_check, self.wf_dos_check):
            check.toggled.connect(self.update_preview)
        for spin in (self.wf_dos_factor_spin, self.wf_np_spin, self.neb_images_spin):
            spin.valueChanged.connect(self.update_preview)
        return tab

    def _choose_potcar_library(self) -> None:
        start = self.potcar_library_edit.text() or ""
        directory = QFileDialog.getExistingDirectory(self, "Choose the POTCAR library", start)
        if directory:
            self.potcar_library_edit.setText(directory)
            self.update_preview()

    def _choose_mode_source(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Choose the end structure or OUTCAR", self.mode_edit.text() or ""
        )
        if path:
            self.mode_edit.setText(path)
            self.update_preview()

    def _charge_source_changed(self, from_molecule: bool) -> None:
        self.charge_spin.setEnabled(not from_molecule)
        self.update_preview()

    def _task_picked(self, *_args) -> None:
        """Pick the band path the task and functional need.

        A band structure gets the line-mode path, or for a hybrid or meta-GGA the
        mesh with zero-weight path points; leaving the band task drops either.
        """
        band = self.task_combo.currentText() == "Band structure (non-SCF)"
        paths = (writer.LINE_MODE, writer.ZERO_WEIGHT)
        if band:
            own_scf = writer.needs_scf_bands({"functional": self.functional_combo.currentText()})
            self.kmode_combo.setCurrentText(writer.ZERO_WEIGHT if own_scf else writer.LINE_MODE)
        elif self.kmode_combo.currentText() in paths:
            self.kmode_combo.setCurrentText(writer.KPOINT_MODES[1])

    def _build_kpoints_tab(self) -> QWidget:
        tab = QWidget()
        outer = QVBoxLayout(tab)
        box = QGroupBox("K-point sampling")
        form = QFormLayout(box)
        self.kmode_combo = QComboBox()
        self.kmode_combo.addItems(writer.KPOINT_MODES)
        form.addRow("Mode:", self.kmode_combo)

        mesh_widget = QWidget()
        mesh_grid = QGridLayout(mesh_widget)
        mesh_grid.setContentsMargins(0, 0, 0, 0)
        self.kmesh_spins = []
        self.kshift_spins = []
        for column, axis in enumerate("123"):
            spin = QSpinBox()
            spin.setRange(1, 200)
            mesh_grid.addWidget(QLabel(f"n{axis}:"), 0, column * 2)
            mesh_grid.addWidget(spin, 0, column * 2 + 1)
            self.kmesh_spins.append(spin)
            shift = QDoubleSpinBox()
            shift.setRange(-1.0, 1.0)
            shift.setSingleStep(0.5)
            shift.setDecimals(6)
            mesh_grid.addWidget(QLabel(f"s{axis}:"), 1, column * 2)
            mesh_grid.addWidget(shift, 1, column * 2 + 1)
            self.kshift_spins.append(shift)
        form.addRow("Mesh / shift:", mesh_widget)

        self.kspacing_spin = QDoubleSpinBox()
        self.kspacing_spin.setRange(0.001, 1.0)
        self.kspacing_spin.setDecimals(4)
        self.kspacing_spin.setSingleStep(0.005)
        self.kspacing_spin.setSuffix(" 1/A (no 2\u03c0)")
        self.kspacing_spin.setToolTip(
            "Largest distance between k-points along each reciprocal lattice vector, "
            "without the 2\u03c0 factor: n = ceil(|b| / spacing).\n"
            "VASP's KSPACING and pymatgen include 2\u03c0, so their 0.2 is about 0.032 here."
        )
        form.addRow("Automatic spacing:", self.kspacing_spin)

        self.kpath_spin = QSpinBox()
        self.kpath_spin.setRange(2, 1000)
        self.kpath_spin.setToolTip(
            "Points per leg of the high-symmetry path (line-mode KPOINTS). The path is "
            "chosen from the cell's lattice (Setyawan-Curtarolo)."
        )
        form.addRow("Points per path leg:", self.kpath_spin)
        self.kpath_label = QLabel("")
        self.kpath_label.setWordWrap(True)
        form.addRow("Band path:", self.kpath_label)
        outer.addWidget(box)

        hint = QLabel(
            "Gamma-only suits a molecule in a large box. For metals use a dense "
            "Gamma-centred mesh with Methfessel-Paxton smearing. The Density of states task "
            "keeps the smearing chosen on the Calculation tab: for a crystal choose the "
            "tetrahedron method there. Only the DOS step of a workflow switches to it by itself."
        )
        hint.setWordWrap(True)
        outer.addWidget(hint)
        outer.addStretch(1)

        self.kmode_combo.currentTextChanged.connect(self.update_preview)
        for spin in self.kmesh_spins + self.kshift_spins:
            spin.valueChanged.connect(self.update_preview)
        self.kspacing_spin.valueChanged.connect(self.update_preview)
        self.kpath_spin.valueChanged.connect(self.update_preview)
        return tab

    # -- drag and drop ----------------------------------------------------

    def dragEnterEvent(self, event) -> None:  # noqa: N802 - Qt naming
        """Accept a CIF dropped anywhere on the dialog, not only on the panel."""
        if dropped_cif_path(event.mimeData()):
            accept_drop_as_copy(event)
        else:
            event.ignore()

    def dragMoveEvent(self, event) -> None:  # noqa: N802 - Qt naming
        self.dragEnterEvent(event)

    def dropEvent(self, event) -> None:  # noqa: N802 - Qt naming
        path = dropped_cif_path(event.mimeData())
        if not path:
            event.ignore()
            return
        if accept_drop_as_copy(event):
            self.structure_panel.load_cif_path(path)

    # -- settings ---------------------------------------------------------

    def apply_settings(self, settings) -> None:
        """Show these settings: the saved ones on opening, or those of a project being loaded."""
        settings = {
            "structure_source": SOURCE_MOLECULE,
            **writer.default_settings(),
            **(settings or {}),
        }
        self._forget_source_molecule()
        self._updating = True
        try:
            self.title_edit.setText(str(settings.get("title", "")))
            self.coord_combo.setCurrentText(settings.get("coord_mode", writer.COORD_MODES[0]))
            self.selective_check.setChecked(bool(settings.get("selective_dynamics")))
            self.task_combo.setCurrentText(settings.get("task", writer.TASKS[0]))
            self.functional_combo.setCurrentText(settings.get("functional", writer.FUNCTIONALS[0]))
            self.encut_spin.setValue(float(settings.get("encut", 520.0)))
            self.ediff_edit.setText(str(settings.get("ediff", 1e-6)))
            self.ediffg_spin.setValue(float(settings.get("ediffg", -0.02)))
            self.nsw_spin.setValue(int(settings.get("nsw", 100)))
            self.vdw_combo.setCurrentText(settings.get("vdw", writer.VDW_OPTIONS[0]))
            self.smearing_combo.setCurrentText(settings.get("smearing", writer.SMEARING[0]))
            self.sigma_spin.setValue(float(settings.get("sigma", 0.05)))
            self.spin_combo.setCurrentText(writer.spin_mode(settings))
            self.magmom_edit.setText(str(settings.get("magmom_species", "") or ""))
            self.ldau_check.setChecked(bool(settings.get("ldau")))
            self.dipole_combo.setCurrentText(settings.get("dipole", writer.DIPOLE_MODES[0]))
            self.potcar_library_edit.setText(str(settings.get("potcar_library", "") or ""))
            from_molecule = bool(settings.get("charge_from_molecule", True))
            self.charge_from_molecule_check.setChecked(from_molecule)
            self.charge_spin.setEnabled(not from_molecule)
            self.charge_spin.setValue(int(settings.get("net_charge", 0) or 0))
            self.ldau_edit.setText(str(settings.get("ldau_values", "") or ""))
            self.magmom_check.setChecked(bool(settings.get("magmom_auto", True)))
            self.prec_combo.setCurrentText(settings.get("prec", "Accurate"))
            self.algo_combo.setCurrentText(settings.get("algo", "Normal"))
            self.lreal_combo.setCurrentText(settings.get("lreal", "Auto"))
            self.nelm_spin.setValue(int(settings.get("nelm", 120)))
            self.ncore_spin.setValue(int(settings.get("ncore", 4)))
            self.lwave_check.setChecked(bool(settings.get("lwave")))
            self.lcharg_check.setChecked(bool(settings.get("lcharg", True)))
            self.temp_spin.setValue(float(settings.get("temperature", 300.0)))
            self.potim_spin.setValue(float(settings.get("potim", 1.0)))
            self.pressure_spin.setValue(float(settings.get("pressure", 0.0)))
            self.gamma_spin.setValue(float(settings.get("langevin_gamma", 10.0)))
            self.gamma_l_spin.setValue(float(settings.get("langevin_gamma_l", 10.0)))
            self.pmass_spin.setValue(float(settings.get("pmass", 1000.0)))
            self.mode_edit.setText(str(settings.get("mode_source", "") or ""))
            wf = workflow.options(settings)
            self.wf_optimize_combo.setCurrentText(wf["wf_optimize"])
            self.wf_bands_check.setChecked(bool(wf["wf_bands"]))
            self.wf_dos_check.setChecked(bool(wf["wf_dos"]))
            self.wf_dos_factor_spin.setValue(int(wf["wf_dos_factor"]))
            self.wf_np_spin.setValue(int(wf["wf_np"]))
            self.neb_images_spin.setValue(int(wf["neb_images"]))
            self.extra_edit.setPlainText(str(settings.get("extra_incar", "") or ""))
            self.potcar_check.setChecked(bool(settings.get("recommended_potcar", True)))
            self.kmode_combo.setCurrentText(settings.get("kpoint_mode", writer.KPOINT_MODES[1]))
            for spin, value in zip(self.kmesh_spins, settings.get("kmesh", [4, 4, 4])):
                spin.setValue(max(1, int(value)))
            for spin, value in zip(self.kshift_spins, settings.get("kshift", [0.0, 0.0, 0.0])):
                spin.setValue(float(value))
            self.kspacing_spin.setValue(float(settings.get("kspacing", 0.03)))
            self.kpath_spin.setValue(int(settings.get("kpath_points", 40) or 40))
            self.structure_panel.apply_settings(settings)
            self._frozen = [int(index) for index in settings.get("frozen_indices") or []]
            self._frozen_atom_count = settings.get("frozen_atom_count")
        finally:
            self._updating = False
        self._refresh()
        self._refresh_later()

    def document_changed(self) -> None:
        """The host cleared its document: drop everything that belongs to the old molecule."""
        self._forget_source_molecule()
        self._forget_frozen_atoms()
        self._refresh_later()

    def _refresh_later(self) -> None:
        """Refresh once the host is done: it calls the plugins before it sets the new molecule."""
        if self.isVisible():
            QTimer.singleShot(0, self._refresh_if_open)

    def _refresh_if_open(self) -> None:
        try:
            if not self.isVisible():
                return
        except RuntimeError:  # the dialog was deleted meanwhile
            return
        self._refresh()

    def read_settings(self) -> dict:
        ediff = parse_ediff(self.ediff_edit.text())
        if ediff is None:  # _refresh reports it; keep the last usable value in the project
            ediff = self.persistent_settings.get("ediff", 1e-6)
        settings = {
            "title": self.title_edit.text(),
            "coord_mode": self.coord_combo.currentText(),
            "selective_dynamics": self.selective_check.isChecked(),
            "frozen_indices": self._frozen_indices(),
            "frozen_atom_count": self._frozen_atom_count,
            "task": self.task_combo.currentText(),
            "functional": self.functional_combo.currentText(),
            "encut": self.encut_spin.value(),
            "ediff": ediff,
            "ediffg": self.ediffg_spin.value(),
            "nsw": self.nsw_spin.value(),
            "vdw": self.vdw_combo.currentText(),
            "smearing": self.smearing_combo.currentText(),
            "sigma": self.sigma_spin.value(),
            "spin_mode": self.spin_combo.currentText(),
            # Kept for older readers of the saved settings.
            "ispin": self.spin_combo.currentText() != writer.SPIN_MODES[0],
            "magmom_species": self.magmom_edit.text(),
            "ldau": self.ldau_check.isChecked(),
            "dipole": self.dipole_combo.currentText(),
            "potcar_library": self.potcar_library_edit.text().strip(),
            "charge_from_molecule": self.charge_from_molecule_check.isChecked(),
            "net_charge": self.charge_spin.value(),
            "ldau_values": self.ldau_edit.text(),
            "magmom_auto": self.magmom_check.isChecked(),
            "prec": self.prec_combo.currentText(),
            "algo": self.algo_combo.currentText(),
            "lreal": self.lreal_combo.currentText(),
            "nelm": self.nelm_spin.value(),
            "ncore": self.ncore_spin.value(),
            "lwave": self.lwave_check.isChecked(),
            "lcharg": self.lcharg_check.isChecked(),
            "temperature": self.temp_spin.value(),
            "potim": self.potim_spin.value(),
            "pressure": self.pressure_spin.value(),
            "langevin_gamma": self.gamma_spin.value(),
            "langevin_gamma_l": self.gamma_l_spin.value(),
            "pmass": self.pmass_spin.value(),
            "mode_source": self.mode_edit.text().strip(),
            "wf_optimize": self.wf_optimize_combo.currentText(),
            "wf_bands": self.wf_bands_check.isChecked(),
            "wf_dos": self.wf_dos_check.isChecked(),
            "wf_dos_factor": self.wf_dos_factor_spin.value(),
            "wf_np": self.wf_np_spin.value(),
            "neb_images": self.neb_images_spin.value(),
            "extra_incar": self.extra_edit.toPlainText(),
            "recommended_potcar": self.potcar_check.isChecked(),
            "kpoint_mode": self.kmode_combo.currentText(),
            "kmesh": [spin.value() for spin in self.kmesh_spins],
            "kshift": [spin.value() for spin in self.kshift_spins],
            "kspacing": self.kspacing_spin.value(),
            "kpath_points": self.kpath_spin.value(),
        }
        settings.update(self.structure_panel.read_settings())
        return settings

    # -- the molecule behind the cell -------------------------------------

    def _source_molecule(self):
        """The molecule the cell is built from: not always the host's live one, which may be
        the preview (of a supercell, or without the ghost atoms) this dialog put there."""
        for name in ("source_molecule", "_source_molecule"):
            getter = getattr(self.structure_panel, name, None)
            if callable(getter):
                return getter()
        return self._live_molecule()

    def _live_molecule(self):
        return self._get_molecule() if self._get_molecule is not None else None

    def _forget_source_molecule(self) -> None:
        """Make the panel drop the molecule it remembers, which another document replaces."""
        forget = getattr(self.structure_panel, "forget_source_molecule", None)
        if callable(forget):
            forget()
        elif hasattr(self.structure_panel, "_source_molecule_snapshot"):
            self.structure_panel._source_molecule_snapshot = None

    def _forget_frozen_atoms(self) -> None:
        self._frozen = []
        self._frozen_atom_count = None

    def _frozen_indices(self) -> List[int]:
        """The atoms to freeze, numbered in the source molecule.

        A selection replaces the remembered atoms; an empty one keeps them, because a click
        elsewhere in the editor clears it, and a reopened project starts without one.
        """
        if not self.selective_check.isChecked():
            self._forget_frozen_atoms()
            return []
        molecule = self._source_molecule()
        count = molecule.GetNumAtoms() if molecule is not None else None
        selected = self._selected_atoms(molecule)
        if selected:
            self._frozen, self._frozen_atom_count = selected, count
        elif self._frozen and count is not None:
            if self._frozen_atom_count is None and max(self._frozen) < count:
                self._frozen_atom_count = count  # a project of a version that saved no count
            elif self._frozen_atom_count != count:
                self._forget_frozen_atoms()
        return list(self._frozen)

    def _selected_atoms(self, molecule) -> List[int]:
        """The host's selection as atom numbers of ``molecule``."""
        if self.get_selected_indices is None:
            return []
        try:
            selected = sorted({int(index) for index in self.get_selected_indices()})
        except Exception as exc:  # pragma: no cover - host API guard
            logging.warning("VASP plugin: could not read the selection: %s", exc)
            return []
        live = self._live_molecule()
        if (
            not selected
            or molecule is None
            or live is None
            or live is molecule
            or live.GetNumAtoms() == molecule.GetNumAtoms()
        ):
            return selected
        # The live molecule is the preview without the ghost atoms, which shifts the numbers:
        # go by the editor's atom ids, which the host makes the selection from.
        editor_id = "_original_atom_id"
        wanted = set()
        for index in selected:
            atom = live.GetAtomWithIdx(index)
            if atom.HasProp(editor_id):
                wanted.add(atom.GetIntProp(editor_id))
        return [
            index
            for index in range(molecule.GetNumAtoms())
            if molecule.GetAtomWithIdx(index).HasProp(editor_id)
            and molecule.GetAtomWithIdx(index).GetIntProp(editor_id) in wanted
        ]

    def _molecule_charge_and_multiplicity(self) -> Tuple[int, int]:
        """Net formal charge and spin multiplicity of the cell's atoms; (0, 1) for a crystal file.

        Summed over the cell, so each copy in a supercell counts and a primitive cell has
        only its share.
        """
        if self._cell is None or self._cell.source not in _MOLECULE_CELLS:
            return 0, 1
        molecule = self._source_molecule()
        if molecule is None:
            return 0, 1
        count = molecule.GetNumAtoms()
        indices = [atom.source_index for atom in self._cell.atoms]
        if not all(isinstance(index, int) and 0 <= index < count for index in indices):
            return molecule_charge_and_multiplicity(molecule)
        return molecule_charge_and_multiplicity(
            _AtomList([molecule.GetAtomWithIdx(index) for index in indices])
        )

    def _molecule_state(self):
        """What the cell takes from the molecule, to tell whether it changed since."""
        molecule = self._source_molecule()
        if molecule is None:
            return None
        conformer = molecule.GetConformer()
        atoms = []
        for index in range(molecule.GetNumAtoms()):
            position = conformer.GetAtomPosition(index)
            symbol = molecule.GetAtomWithIdx(index).GetSymbol()
            atoms.append((symbol, position.x, position.y, position.z))
        has_property = getattr(molecule, "HasProp", None)
        recorded = has_property is not None and has_property(CELL_PROPERTY)
        cell = molecule.GetProp(CELL_PROPERTY) if recorded else ""
        return atoms, cell, molecule_charge_and_multiplicity(molecule)

    def _is_outdated(self) -> bool:
        """True when the molecule or the atoms selected in it changed since the last refresh."""
        if self.structure_panel.source_combo.currentText() not in (SOURCE_MOLECULE, SOURCE_MANUAL):
            return False
        try:
            if self._molecule_state() != self._built_molecule:
                return True
            if not self.selective_check.isChecked():
                return False
            selected = self._selected_atoms(self._source_molecule())
        except (AttributeError, RuntimeError, TypeError, ValueError):
            return False
        return bool(selected) and selected != self._frozen

    def event(self, event) -> bool:
        """Coming back from the main window: show the molecule as it is now."""
        handled = super().event(event)
        if (
            event.type() == QEvent.Type.WindowActivate
            and not getattr(self, "_updating", True)
            and self.isVisible()  # a closed dialog must not draw into the host
            and self._is_outdated()
        ):
            self.update_preview()
        return handled

    # -- preview / output -------------------------------------------------

    def update_preview(self, *_args) -> None:
        """Refresh after an edit; the project counts as modified when a setting changed."""
        if self._updating:
            return
        before = dict(self.persistent_settings)
        self._refresh()
        if self.mark_modified is not None and self.persistent_settings != before:
            try:
                self.mark_modified()
            except Exception:  # pragma: no cover - host API guard
                pass

    def _refresh(self) -> None:
        """Build the cell and every file from the current settings and molecule, and show them."""
        self._updating = True  # drawing the preview can activate this window again
        try:
            self._rebuild()
            try:
                self._built_molecule = self._molecule_state()
            except (AttributeError, RuntimeError, TypeError, ValueError):
                self._built_molecule = None
        finally:
            self._updating = False

    def _rebuild(self) -> None:
        settings = self.read_settings()
        self.persistent_settings.update(settings)
        self._built_files = {}
        self._error = "There is no valid structure to write."

        try:
            self._cell = self.structure_panel.build_cell()
        except (ValueError, OSError) as exc:
            self._cell = None
            self.structure_panel.refresh_summary(error=str(exc))
            self._show_error(str(exc), f"! {exc}")
            return

        self._net_charge, self._multiplicity = self._molecule_charge_and_multiplicity()
        settings = self._build_settings(settings)
        self.persistent_settings.update(settings)
        # Belongs to the molecule, not to the project's settings.
        settings["molecule_multiplicity"] = (
            self._multiplicity if settings["net_charge"] == self._net_charge else 1
        )
        self.structure_panel.refresh_summary(self._cell)
        self._refresh_kpath_label()
        self._refresh_frozen_label(settings)
        neb = workflow.is_neb(settings)
        # NEB is a task: with the box disabled there would be no way back from it.
        self.task_combo.setEnabled(neb or not workflow.is_workflow(settings))
        notes = []
        if neb and workflow.is_workflow(settings):
            notes.append(
                "The NEB task is written alone: the steps ticked on the Workflow tab are left "
                "out. Choose another task to get the workflow."
            )
        try:
            if parse_ediff(self.ediff_edit.text()) is None:
                raise ValueError(
                    f"EDIFF must be a positive number such as 1e-6, not '{self.ediff_edit.text()}'."
                )
            files = workflow.build_files(self._cell, settings)
            messages = (
                notes
                + workflow.warnings(self._cell, settings)
                + writer.validate(self._cell, workflow.validation_settings(settings))
            )
        except (ValueError, OSError) as exc:
            self._show_error(str(exc), f"! Invalid input: {exc}", notes)
            return
        self._error = ""
        self._built_files = files
        self._set_preview_text(workflow.preview(files))
        self._show_warnings(messages)
        self.save_button.setEnabled(True)

    def _show_error(self, error: str, text: str, messages=()) -> None:
        self._error = error or self._error
        self._set_preview_text(text)
        self._show_warnings(messages)
        self.save_button.setEnabled(False)
        if self._cell is None:
            self.frozen_label.setText("")

    def _set_preview_text(self, text: str) -> None:
        if self.preview.toPlainText() != text:  # else keep the scroll position and selection
            self.preview.setPlainText(text)

    def _build_settings(self, settings: dict) -> dict:
        """The settings to write with: the molecule's charge filled in when asked for."""
        settings = dict(settings)
        if settings.get("charge_from_molecule", True):
            settings["net_charge"] = self._net_charge
            if self.charge_spin.value() != self._net_charge:
                self.charge_spin.blockSignals(True)
                self.charge_spin.setValue(self._net_charge)
                self.charge_spin.blockSignals(False)
        return settings

    def _files(self) -> dict:
        """Every file of the current preview, in writing order (ValueError when invalid)."""
        if self._error:
            raise ValueError(self._error)
        return dict(self._built_files)

    def _refresh_frozen_label(self, settings: dict) -> None:
        """Say how many atoms POSCAR freezes; the selection itself is in another window."""
        text = ""
        if settings.get("selective_dynamics"):
            frozen = len(writer.frozen_cell_indices(self._cell, settings))
            text = f"{frozen} of {len(self._cell.atoms)} atoms frozen"
        self.frozen_label.setText(text)

    def _refresh_kpath_label(self) -> None:
        if self._cell is None:
            self.kpath_label.setText("")
            return
        path = kpath.path_for(self._cell)
        text = f"{path.lattice}: {path.text()}"
        if not path.standard:
            text += " (generic)"
        self.kpath_label.setText(text)

    def _show_warnings(self, messages) -> None:
        if not messages:
            self.warning_label.setVisible(False)
            self.warning_label.clear()
            return
        items = "".join(f"<li>{message}</li>" for message in messages)
        self.warning_label.setText(f"<b>Check:</b><ul>{items}</ul>")
        self.warning_label.setVisible(True)

    def copy_preview(self) -> None:
        self.update_preview()  # the molecule may have changed since the last setting
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(self.preview.toPlainText())

    def save_files(self) -> None:
        self._write_files(announce=True)

    def _saved_is_current(self) -> bool:
        """True when the last written files still hold what the dialog would write."""
        if not self._saved_directory or self._cell is None:
            return False
        saved = self._saved_files or {}
        if not all(os.path.isfile(os.path.join(self._saved_directory, n)) for n in saved):
            return False
        try:
            return self._files() == saved
        except (ValueError, OSError):
            return False

    def submit_to_cluster(self) -> None:
        """Hand the written files to Job Manager. Writes them first when needed."""
        self.update_preview()  # the saved files may hold an older molecule
        if self._saved_is_current():
            directory = self._saved_directory
            if not self._accept_potcar(directory, self._saved_files or {}):
                return
        else:
            directory = self._write_files(announce=False)
        if directory is None:
            return  # nothing valid to write, or the save was cancelled
        extra = self._files_to_add(directory)
        if extra is None:
            return
        # INCAR goes first for a single run; for a workflow or NEB the run script
        # does, so Job Manager offers to run it with bash.
        paths = [os.path.join(directory, name) for name in [*(self._saved_files or {}), *extra]]
        name = os.path.basename(os.path.normpath(directory))
        if not cluster_link.submit_to_cluster(self.parent(), paths, name=name):
            QMessageBox.warning(
                self,
                PLUGIN_NAME,
                "Job Manager could not accept the files. Check that the plugin is "
                "installed and enabled.",
            )
            return
        self.close()

    def _files_to_add(self, directory: str) -> Optional[List[str]]:
        """Files the run needs that the user put into the folder; None to stop the submission."""
        files = self._saved_files or {}
        needed = [] if "POTCAR" in files else ["POTCAR"]
        if _ICHARG_11.search(files.get("INCAR", "")):
            needed.append("CHGCAR")
        present = [name for name in needed if os.path.isfile(os.path.join(directory, name))]
        missing = [name for name in needed if name not in present]
        if missing:
            answer = QMessageBox.question(
                self,
                "Submit without them?" if len(missing) > 1 else "Submit without it?",
                f"VASP needs {' and '.join(missing)}, which the folder does not hold:\n{directory}\n\n"
                "Submit anyway? Choose No to put what is missing there first, then submit again.",
            )
            if answer != QMessageBox.StandardButton.Yes:
                return None
        return present

    def _accept_potcar(self, directory: str, files: dict) -> bool:
        """Ask when a POTCAR already in the folder is not the one this POSCAR needs."""
        path = os.path.join(directory, "POTCAR")
        if "POTCAR" in files or self._cell is None or not os.path.isfile(path):
            return True
        wanted = [element for element, _ in sorted_by_species(self._cell)[1]]
        try:
            found = potcar_species(path)
        except OSError:
            found = []
        if found == wanted:
            return True
        holds = f"is for {' '.join(found)}" if found else "names no element (no TITEL line)"
        answer = QMessageBox.question(
            self,
            "POTCAR does not match",
            f"The POTCAR in this folder {holds}, but POSCAR lists {' '.join(wanted)}. VASP takes "
            "the elements from POTCAR, so the run would stop or compute the wrong elements. "
            "The plugin does not replace that file: see POTCAR.readme for how to assemble the "
            "right one.\n\nContinue anyway?",
        )
        return answer == QMessageBox.StandardButton.Yes

    def _write_files(self, announce: bool) -> Optional[str]:
        """Ask for a directory and write the inputs. The directory, or None if nothing was written."""
        self.update_preview()  # write the molecule as it is now, not as it was at the last setting
        try:
            files = self._files()
        except (ValueError, OSError) as exc:
            QMessageBox.warning(self, PLUGIN_NAME, str(exc))
            return None
        directory = QFileDialog.getExistingDirectory(self, "Choose an output directory")
        if not directory:
            return None

        existing = [name for name in files if os.path.exists(os.path.join(directory, name))]
        if existing:
            answer = QMessageBox.question(
                self,
                "Overwrite?",
                "These files already exist and will be overwritten:\n  " + "\n  ".join(existing),
            )
            if answer != QMessageBox.StandardButton.Yes:
                return None
        if not self._accept_potcar(directory, files):
            return None

        try:
            for name, text in files.items():
                # POTCAR is copied as it is: its own line endings, not rewritten.
                newline = "" if name == "POTCAR" else "\n"
                with open(os.path.join(directory, name), "w", encoding="utf-8", newline=newline) as handle:
                    handle.write(text)
        except OSError as exc:
            QMessageBox.critical(self, "VASP Input Generator", f"Could not write the files:\n{exc}")
            return None

        self._saved_directory = directory
        self._saved_files = dict(files)
        if announce:
            QMessageBox.information(
                self, "VASP Input Generator", f"Wrote {', '.join(files)} to\n{directory}"
            )
        return directory
