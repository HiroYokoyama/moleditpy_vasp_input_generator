"""VASP input generator dialog."""

from __future__ import annotations

import logging
import os
from typing import Optional

from PySide6.QtCore import Qt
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
from .cell_model import molecule_charge_and_multiplicity
from .structure_panel import accept_drop_as_copy, StructurePanel, dropped_cif_path


def _scrolled(widget: QWidget) -> QScrollArea:
    """A tab page that scrolls instead of forcing the dialog taller than the screen."""
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setFrameShape(QFrame.Shape.NoFrame)
    area.setWidget(widget)
    return area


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
        self.update_preview()

    # -- tab construction -------------------------------------------------

    def _build_poscar_box(self) -> QGroupBox:
        box = QGroupBox("POSCAR")
        form = QFormLayout(box)
        self.coord_combo = QComboBox()
        self.coord_combo.addItems(writer.COORD_MODES)
        form.addRow("Coordinates:", self.coord_combo)
        self.selective_check = QCheckBox("Selective dynamics (freeze the atoms selected in MoleditPy)")
        form.addRow("", self.selective_check)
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
        form.addRow("EDIFF:", self.ediff_edit)
        self.ediffg_spin = QDoubleSpinBox()
        self.ediffg_spin.setRange(-10.0, 10.0)
        self.ediffg_spin.setDecimals(4)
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
        charge_form.addRow("", self.charge_from_molecule_check)
        self.charge_spin = QSpinBox()
        self.charge_spin.setRange(-50, 50)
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

        A band structure gets the line-mode path, or for a hybrid functional the
        mesh with zero-weight path points; leaving the band task drops either.
        """
        band = self.task_combo.currentText() == "Band structure (non-SCF)"
        paths = (writer.LINE_MODE, writer.ZERO_WEIGHT)
        if band:
            hybrid = self.functional_combo.currentText() in writer.HYBRIDS
            self.kmode_combo.setCurrentText(writer.ZERO_WEIGHT if hybrid else writer.LINE_MODE)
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
            shift.setDecimals(2)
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
            "Gamma-centred mesh with Methfessel-Paxton smearing; for a DOS run the "
            "tetrahedron method is forced."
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
        settings = {**writer.default_settings(), **(settings or {})}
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
        finally:
            self._updating = False
        self.update_preview()

    def read_settings(self) -> dict:
        try:
            ediff = float(self.ediff_edit.text())
        except (TypeError, ValueError):
            ediff = 1e-6
        settings = {
            "title": self.title_edit.text(),
            "coord_mode": self.coord_combo.currentText(),
            "selective_dynamics": self.selective_check.isChecked(),
            "frozen_indices": self._frozen_indices(),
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

    def _frozen_indices(self):
        if not self.selective_check.isChecked() or self.get_selected_indices is None:
            return []
        try:
            return list(self.get_selected_indices())
        except Exception as exc:  # pragma: no cover - host API guard
            logging.warning("VASP plugin: could not read the selection: %s", exc)
            return []

    # -- preview / output -------------------------------------------------

    def update_preview(self, *_args) -> None:
        if self._updating:
            return
        settings = self.read_settings()
        self.persistent_settings.update(settings)
        if self.mark_modified is not None:
            try:
                self.mark_modified()
            except Exception:  # pragma: no cover - host API guard
                pass

        try:
            self._cell = self.structure_panel.build_cell()
        except (ValueError, OSError) as exc:
            self._cell = None
            self.structure_panel.refresh_summary(error=str(exc))
            self.preview.setPlainText(f"! {exc}")
            self._show_warnings([])
            self.save_button.setEnabled(False)
            return

        self._net_charge = self._molecule_charge()
        settings = self._build_settings(settings)
        self.persistent_settings.update(settings)
        self.structure_panel.refresh_summary(self._cell)
        self._refresh_kpath_label()
        self.task_combo.setEnabled(not workflow.is_workflow(settings))
        try:
            preview = workflow.preview(workflow.build_files(self._cell, settings))
        except (ValueError, OSError) as exc:
            self.preview.setPlainText(f"! Invalid input: {exc}")
            self._show_warnings([])
            self.save_button.setEnabled(False)
            return
        self.preview.setPlainText(preview)
        self._show_warnings(
            workflow.warnings(self._cell, settings)
            + writer.validate(self._cell, workflow.validation_settings(settings))
        )
        self.save_button.setEnabled(True)

    def _build_settings(self, settings: Optional[dict] = None) -> dict:
        """The settings to write with: the molecule's charge filled in when asked for."""
        settings = dict(settings if settings is not None else self.read_settings())
        if settings.get("charge_from_molecule", True):
            settings["net_charge"] = self._net_charge
            if self.charge_spin.value() != self._net_charge:
                self.charge_spin.blockSignals(True)
                self.charge_spin.setValue(self._net_charge)
                self.charge_spin.blockSignals(False)
        return settings

    def _files(self) -> dict:
        """Every file the dialog would write now, in writing order (ValueError when invalid)."""
        return workflow.build_files(self._cell, self._build_settings())

    def _refresh_kpath_label(self) -> None:
        if self._cell is None:
            self.kpath_label.setText("")
            return
        path = kpath.path_for(self._cell)
        text = f"{path.lattice}: {path.text()}"
        if not path.standard:
            text += " (generic)"
        self.kpath_label.setText(text)

    def _molecule_charge(self) -> int:
        """Net formal charge of the molecule, for the charged-cell warning."""
        if self._cell is None or self._cell.source != "molecule" or self._get_molecule is None:
            return 0
        try:
            return molecule_charge_and_multiplicity(self._get_molecule())[0]
        except (ValueError, AttributeError, TypeError):
            return 0

    def _show_warnings(self, messages) -> None:
        if not messages:
            self.warning_label.setVisible(False)
            self.warning_label.clear()
            return
        items = "".join(f"<li>{message}</li>" for message in messages)
        self.warning_label.setText(f"<b>Check:</b><ul>{items}</ul>")
        self.warning_label.setVisible(True)

    def copy_preview(self) -> None:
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
        if self._saved_is_current():
            directory = self._saved_directory
        else:
            directory = self._write_files(announce=False)
        if directory is None:
            return  # nothing valid to write, or the save was cancelled
        # INCAR goes first for a single run; for a workflow or NEB the run script
        # does, so Job Manager offers to run it with bash.
        paths = [os.path.join(directory, name) for name in self._saved_files or {}]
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

    def _write_files(self, announce: bool) -> Optional[str]:
        """Ask for a directory and write the inputs. The directory, or None if nothing was written."""
        if self._cell is None:
            QMessageBox.warning(self, "VASP Input Generator", "There is no valid structure to write.")
            return None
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
