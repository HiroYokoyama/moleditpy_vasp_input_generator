"""Regressions of the dialog fixed in 0.14.2; each test fails on 0.14.1."""

import json
import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PySide6.QtCore import QEvent  # noqa: E402
from PySide6.QtWidgets import QApplication, QFileDialog, QLabel, QMessageBox  # noqa: E402

import vasp_input_generator as plugin  # noqa: E402
from vasp_input_generator import cell_preview, main_dialog, workflow, writer  # noqa: E402
from vasp_input_generator.main_dialog import VaspInputDialog  # noqa: E402
from vasp_input_generator.structure_panel import SOURCE_CIF, SOURCE_MANUAL, SOURCE_MOLECULE  # noqa: E402

from shared_fixtures import CUBIC_CIF, _FakeAtom, _FakeMol  # noqa: E402
from test_cluster_submit import _job_manager, _main_window  # noqa: E402
from test_lifecycle import _HostWindow, _LifecycleContext  # noqa: E402

WATER = (["O", "H", "H"], [[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]])
RECORD = json.dumps(
    {"version": 1, "lattice": [[10, 0, 0], [0, 10, 0], [0, 0, 10]], "origin": [0, 0, 0], "pbc": [True] * 3}
)


class _Atom(_FakeAtom):
    """An atom with a charge, unpaired electrons and the editor's atom id."""

    def __init__(self, symbol, custom, charge, radicals, editor_id):
        super().__init__(symbol, custom)
        self._charge, self._radicals, self._id = charge, radicals, editor_id

    def GetFormalCharge(self):
        return self._charge

    def GetNumRadicalElectrons(self):
        return self._radicals

    def HasProp(self, name):
        return name == "_original_atom_id" or super().HasProp(name)

    def GetIntProp(self, name):
        assert name == "_original_atom_id"
        return self._id


class _Mol(_FakeMol):
    def __init__(self, symbols, coords, charges=(), radicals=(), customs=None, ids=None, props=None):
        super().__init__(symbols, coords, customs)
        count = len(symbols)
        self._atoms = [
            _Atom(symbol, custom, charge, radical, editor_id)
            for symbol, custom, charge, radical, editor_id in zip(
                symbols, customs or [None] * count, charges or [0] * count,
                radicals or [0] * count, ids or range(count),
            )
        ]
        self._props = dict(props or {})

    def HasProp(self, name):
        return name in self._props

    def GetProp(self, name):
        return self._props[name]


def _preview_of(mol_args, **kwargs):
    """What the 3D preview hands the host: a copy that carries the mark."""
    return _Mol(*mol_args, props={cell_preview.PREVIEW_MOLECULE_PROP: "1"}, **kwargs)


def _build_from(monkeypatch, dlg, molecule):
    """Let the panel build from ``molecule`` whatever the host's live one is.

    The panel decides that itself, in ways that depend on its version."""
    for name in ("source_molecule", "_source_molecule"):
        monkeypatch.setattr(dlg.structure_panel, name, lambda: molecule, raising=False)


class _Editor:
    """The host as far as the dialog asks: a molecule, a selection, the modified mark."""

    def __init__(self, molecule=None):
        self.molecule = molecule if molecule is not None else _Mol(*WATER)
        self.selected = []
        self.modified = 0

    def mark(self):
        self.modified += 1


@pytest.fixture
def editor():
    return _Editor()


@pytest.fixture
def open_dialog(qapp):
    dialogs, parents = [], []

    def build(editor, settings=None, parent=None):
        dlg = VaspInputDialog(
            parent=parent,
            persistent_settings=settings if settings is not None else writer.default_settings(),
            get_molecule=lambda: editor.molecule,
            get_selected_indices=lambda: list(editor.selected),
            mark_modified=editor.mark,
        )
        parents.append(parent)  # a dropped parent would delete the dialog with it
        dialogs.append(dlg)
        return dlg

    yield build
    for dlg in dialogs:
        dlg.close()
        dlg.deleteLater()


@pytest.fixture
def boxes(monkeypatch):
    """Every message box, by kind; questions are answered with ``boxes.answer`` (Yes)."""
    seen = SimpleNamespace(information=[], warning=[], question=[], answer=True)
    for kind in ("information", "warning"):
        monkeypatch.setattr(
            QMessageBox, kind, lambda *a, _seen=getattr(seen, kind), **k: _seen.append(a[-1])
        )

    def ask(*args, **_kwargs):
        seen.question.append(args[-1])
        buttons = QMessageBox.StandardButton
        return buttons.Yes if seen.answer else buttons.No

    monkeypatch.setattr(QMessageBox, "question", ask)
    return seen


def _folder(monkeypatch, path):
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **k: str(path))


def _read(path):
    return path.read_text(encoding="utf-8")


def _species(poscar):
    return poscar.splitlines()[5].split()


def _counts(poscar):
    return [int(value) for value in poscar.splitlines()[6].split()]


def _frozen_rows(poscar):
    """The row numbers of the atoms with F F F."""
    rows = poscar[poscar.index("Selective dynamics"):].splitlines()[2:]
    return [number for number, row in enumerate(rows) if row.split()[3:6] == ["F", "F", "F"]]


def _settle(qapp):
    """Let the refresh that waits for the host's own work run."""
    for _ in range(5):
        qapp.processEvents()


def _activate(dlg):
    dlg.show()
    QApplication.sendEvent(dlg, QEvent(QEvent.Type.WindowActivate))


# -- the written files hold the current molecule ------------------------------


def test_save_writes_the_molecule_of_now(open_dialog, editor, tmp_path, monkeypatch, boxes):
    dlg = open_dialog(editor)
    editor.molecule = _Mol(["N", "N"], [[0, 0, 0], [1.1, 0, 0]])
    _folder(monkeypatch, tmp_path)
    dlg.save_files()
    assert _species(_read(tmp_path / "POSCAR")) == ["N"]
    assert _read(tmp_path / "POSCAR") in dlg.preview.toPlainText()


def test_save_stops_when_the_molecule_is_gone(open_dialog, editor, monkeypatch, boxes):
    dlg = open_dialog(editor)
    dlg._forget_source_molecule()
    editor.molecule = None
    monkeypatch.setattr(
        QFileDialog, "getExistingDirectory", lambda *a, **k: pytest.fail("nothing to write")
    )
    dlg.save_files()
    assert len(boxes.warning) == 1
    assert not dlg.save_button.isEnabled()


def test_copy_takes_the_molecule_of_now(open_dialog, editor, qapp):
    dlg = open_dialog(editor)
    editor.molecule = _Mol(["N", "N"], [[0, 0, 0], [1.1, 0, 0]])
    dlg.copy_preview()
    assert "! N1" in qapp.clipboard().text()


def test_submit_writes_again_after_the_molecule_changed(
    open_dialog, editor, tmp_path, monkeypatch, boxes
):
    module, calls = _job_manager()
    dlg = open_dialog(editor, parent=_main_window(module))
    _folder(monkeypatch, tmp_path)
    dlg.save_files()
    editor.molecule = _Mol(["N", "N"], [[0, 0, 0], [1.1, 0, 0]])
    dlg.submit_to_cluster()
    assert calls
    assert _species(_read(tmp_path / "POSCAR")) == ["N"]


def test_save_uses_a_repeat_that_was_not_committed(open_dialog, editor, tmp_path, monkeypatch, boxes):
    """On macOS a click on Save does not take the focus from the spin box."""
    dlg = open_dialog(editor)
    dlg.structure_panel.repeat_spins[2].setValue(2)  # emits no editingFinished
    _folder(monkeypatch, tmp_path)
    dlg.save_files()
    assert sum(_counts(_read(tmp_path / "POSCAR"))) == 6


def test_coming_back_to_the_window_shows_the_molecule_of_now(open_dialog, editor):
    dlg = open_dialog(editor)
    editor.molecule = _Mol(["N", "N"], [[0, 0, 0], [1.1, 0, 0]])
    _activate(dlg)
    assert "! N1" in dlg.preview.toPlainText()


def test_coming_back_to_an_unchanged_molecule_does_nothing(open_dialog, editor, monkeypatch):
    dlg = open_dialog(editor)
    rebuilt = []
    monkeypatch.setattr(dlg, "_refresh", lambda: rebuilt.append(1))
    _activate(dlg)
    assert rebuilt == [] and editor.modified == 0


# -- the modified mark --------------------------------------------------------


def test_only_a_change_marks_the_project_modified(open_dialog, editor, tmp_path, monkeypatch, boxes):
    dlg = open_dialog(editor)
    assert editor.modified == 0
    _folder(monkeypatch, tmp_path)
    dlg.save_files()
    assert editor.modified == 0
    dlg.encut_spin.setValue(430.0)
    assert editor.modified == 1


# -- projects -----------------------------------------------------------------


@pytest.fixture
def host(qapp):
    """The plugin initialised in a host, its module state restored afterwards."""
    context, opened = plugin._context, plugin._dialog_opened
    settings = dict(plugin.current_settings)
    plugin._dialog_opened = False
    plugin.current_settings.clear()
    plugin.current_settings.update(plugin.get_default_settings())
    ctx = _LifecycleContext(main_window=_HostWindow(), molecule=_Mol(*WATER))
    plugin.initialize(ctx)
    yield ctx
    dlg = ctx.windows.get(plugin.WINDOW_ID)
    if dlg is not None:
        dlg.close()
        dlg.deleteLater()
    plugin._context, plugin._dialog_opened = context, opened
    plugin.current_settings.clear()
    plugin.current_settings.update(settings)


def _open(host):
    plugin._open_dialog(None)
    return host.windows[plugin.WINDOW_ID]


def _load_project(host, settings, molecule):
    """The host's order: clear, reset handlers, load handlers, and only then the molecule."""
    host.current_molecule = None
    host.reset_handlers[0]()
    host.load_handlers[0]({"settings": settings})
    host.current_molecule = molecule


def test_another_project_replaces_the_molecule_of_an_open_dialog(host, qapp):
    dlg = _open(host)
    before = host.modified
    # Saved after a preview, so its molecule carries the preview's mark.
    nitrogen = _preview_of((["N", "N"], [[0, 0, 0], [1.1, 0, 0]]))
    _load_project(host, {"title": "project B"}, nitrogen)
    _settle(qapp)
    assert "project B" in dlg.preview.toPlainText()
    assert "! N1" in dlg.preview.toPlainText()
    assert host.modified == before


def test_a_cleared_document_leaves_no_molecule_to_write(host, qapp):
    dlg = _open(host)
    dlg.encut_spin.setValue(430.0)
    host.current_molecule = None
    host.reset_handlers[0]()
    _settle(qapp)
    assert not dlg.save_button.isEnabled()
    assert dlg.encut_spin.value() == 430.0


def test_a_project_starts_from_the_defaults(host):
    """An older project saved fewer keys: the rest must not stay from the previous one."""
    dlg = _open(host)
    dlg.ldau_check.setChecked(True)
    dlg.ldau_edit.setText("O=5")
    dlg.spin_combo.setCurrentText(writer.SPIN_MODES[2])
    dlg.structure_panel.source_combo.setCurrentText(SOURCE_CIF)
    _load_project(host, {"encut": 400.0, "ispin": True}, _Mol(*WATER))
    assert not dlg.ldau_check.isChecked()
    assert dlg.ldau_edit.text() == ""
    assert dlg.spin_combo.currentText() == writer.SPIN_MODES[1]
    assert dlg.structure_panel.source_combo.currentText() == SOURCE_MOLECULE


def test_a_closed_dialog_stays_out_of_a_project_being_loaded(host, monkeypatch):
    dlg = _open(host)
    dlg.close()
    applied = []
    monkeypatch.setattr(dlg, "apply_settings", applied.append)
    _load_project(host, {"padding": 10.0}, None)
    assert applied == []
    assert plugin.current_settings["padding"] == 10.0


def test_closing_right_after_a_load_is_safe(host, qapp, monkeypatch):
    dlg = _open(host)
    _load_project(host, {"encut": 400.0}, _Mol(*WATER))
    dlg.close()
    rebuilt = []
    monkeypatch.setattr(dlg, "_refresh", lambda: rebuilt.append(1))
    _settle(qapp)
    assert rebuilt == []


def test_a_loaded_project_keeps_its_settings_without_opening_the_dialog(host):
    host.load_handlers[0]({"settings": {"encut": 700.0}})
    assert host.save_handlers[0]()["settings"]["encut"] == 700.0


# -- the molecule's charge ----------------------------------------------------


def _hydroxide(**kwargs):
    return _Mol(["O", "H"], [[0, 0, 0], [0.96, 0, 0]], charges=[-1, 0], **kwargs)


def test_a_typed_in_cell_keeps_the_charge(open_dialog):
    dlg = open_dialog(_Editor(_hydroxide()))
    dlg.structure_panel.source_combo.setCurrentText(SOURCE_MANUAL)
    assert dlg._cell.source == "manual"
    assert dlg.persistent_settings["net_charge"] == -1


def test_a_recorded_cell_keeps_the_charge(open_dialog):
    dlg = open_dialog(_Editor(_hydroxide(props={"moleditpy_cell": RECORD})))
    assert dlg._cell.source == "molecule_cell"
    assert dlg.persistent_settings["net_charge"] == -1


def test_a_supercell_carries_the_charge_of_every_copy(open_dialog, monkeypatch):
    seen = []
    monkeypatch.setattr(writer, "validate", lambda cell, settings: seen.append(settings) or [])
    molecule = _Mol(["O", "H"], [[0, 0, 0], [0.96, 0, 0]], charges=[1, 0], radicals=[2, 0])
    dlg = open_dialog(_Editor(molecule))
    assert (seen[-1]["net_charge"], seen[-1]["molecule_multiplicity"]) == (1, 3)
    dlg.structure_panel.repeat_spins[0].setValue(3)
    dlg.update_preview()
    assert (seen[-1]["net_charge"], seen[-1]["molecule_multiplicity"]) == (3, 7)
    assert dlg.charge_spin.value() == 3


def test_the_charge_is_that_of_the_molecule_in_the_cell(open_dialog, monkeypatch):
    """The host's live molecule may be a drawn crystal or a supercell without charges."""
    editor = _Editor(_hydroxide())
    dlg = open_dialog(editor)
    _build_from(monkeypatch, dlg, editor.molecule)
    editor.molecule = _preview_of((["Fe"], [[0, 0, 0]]))
    dlg.update_preview()
    assert dlg._cell.elements == ("O", "H")
    assert dlg.persistent_settings["net_charge"] == -1


def test_a_cif_counts_as_neutral(open_dialog, tmp_path):
    path = tmp_path / "fe.cif"
    path.write_text(CUBIC_CIF, encoding="utf-8")
    dlg = open_dialog(_Editor(_hydroxide()))
    dlg.structure_panel.load_cif_path(str(path))
    assert dlg._cell.elements[0] == "Fe"
    assert dlg.persistent_settings["net_charge"] == 0


# -- frozen atoms -------------------------------------------------------------


def test_clearing_the_selection_keeps_the_frozen_atoms(
    open_dialog, editor, tmp_path, monkeypatch, boxes
):
    dlg = open_dialog(editor)
    editor.selected = [0]
    dlg.selective_check.setChecked(True)
    assert dlg.frozen_label.text() == "1 of 3 atoms frozen"
    editor.selected = []
    _folder(monkeypatch, tmp_path)
    dlg.save_files()
    assert _frozen_rows(_read(tmp_path / "POSCAR")) == [0]
    editor.selected = [1, 2]
    _activate(dlg)
    assert dlg.read_settings()["frozen_indices"] == [1, 2]
    dlg.selective_check.setChecked(False)
    assert dlg.frozen_label.text() == ""
    editor.selected = []
    dlg.selective_check.setChecked(True)
    assert dlg.read_settings()["frozen_indices"] == []


def test_a_molecule_with_other_atoms_has_none_frozen(open_dialog, editor):
    dlg = open_dialog(editor)
    editor.selected = [0]
    dlg.selective_check.setChecked(True)
    editor.selected = []
    editor.molecule = _Mol(["N", "N"], [[0, 0, 0], [1.1, 0, 0]])
    dlg.update_preview()
    assert dlg.persistent_settings["frozen_indices"] == []


@pytest.mark.parametrize("count", (3, None))
def test_a_reopened_project_keeps_its_frozen_atoms(open_dialog, editor, count):
    settings = {**writer.default_settings(), "selective_dynamics": True, "frozen_indices": [1]}
    if count is not None:  # projects of 0.14.1 and older did not save it
        settings["frozen_atom_count"] = count
    dlg = open_dialog(editor, json.loads(json.dumps(settings)))
    assert dlg.persistent_settings["frozen_indices"] == [1]
    assert dlg.frozen_label.text() == "1 of 3 atoms frozen"


def test_frozen_atoms_survive_a_load_into_an_open_dialog(host, qapp):
    dlg = _open(host)
    host.get_selected_atom_indices = lambda: []
    _load_project(host, {"selective_dynamics": True, "frozen_indices": [1]}, _Mol(*WATER))
    _settle(qapp)
    assert dlg.persistent_settings["frozen_indices"] == [1]


def test_a_ghost_atom_does_not_shift_the_frozen_atoms(open_dialog, monkeypatch):
    """The preview leaves the ghost out, so the host counts the atoms without it."""
    symbols, coords = ["O", "O", "H", "H"], [[3, 0, 0], *WATER[1]]
    editor = _Editor(_Mol(symbols, coords, customs=["Bq", None, None, None], ids=[7, 8, 9, 10]))
    dlg = open_dialog(editor)
    _build_from(monkeypatch, dlg, editor.molecule)
    editor.molecule = _preview_of(WATER, ids=[8, 9, 10])
    editor.selected = [0]
    dlg.selective_check.setChecked(True)
    assert dlg.persistent_settings["frozen_indices"] == [1]
    assert _frozen_rows(dlg._files()["POSCAR"]) == [0]


# -- POTCAR and CHGCAR in the output folder -----------------------------------


def _potcar(path, *titles):
    text = "".join(f"  {t}\n 1.0\n   TITEL  = {t}\n   ZVAL = 1.0\n End of Dataset\n" for t in titles)
    path.write_text(text, encoding="ascii")


def test_every_potential_of_a_potcar_is_read(tmp_path):
    _potcar(tmp_path / "POTCAR", "PAW_PBE Fe_pv 02Aug2007", "PAW O_s 07Sep2000", "PAW_PBE H1.25 07Sep2000")
    assert main_dialog.potcar_species(str(tmp_path / "POTCAR")) == ["Fe", "O", "H"]


def test_a_potcar_of_another_structure_is_reported(open_dialog, editor, tmp_path, monkeypatch, boxes):
    _potcar(tmp_path / "POTCAR", "PAW_PBE H 15Jun2001", "PAW_PBE O 08Apr2002")
    _folder(monkeypatch, tmp_path)
    dlg = open_dialog(editor)
    boxes.answer = False
    dlg.save_files()
    assert len(boxes.question) == 1
    assert "for H O" in boxes.question[0] and "lists O H" in boxes.question[0]
    assert not (tmp_path / "POSCAR").exists()


def test_a_matching_potcar_is_submitted_without_a_question(
    open_dialog, editor, tmp_path, monkeypatch, boxes
):
    _potcar(tmp_path / "POTCAR", "PAW_PBE O 08Apr2002", "PAW_PBE H 15Jun2001")
    module, calls = _job_manager()
    _folder(monkeypatch, tmp_path)
    open_dialog(editor, parent=_main_window(module)).submit_to_cluster()
    assert boxes.question == []
    names = [os.path.basename(path) for path in calls[0][0]]
    assert names[0] == "INCAR" and names.count("POTCAR") == 1


def test_a_missing_potcar_is_asked_about_before_submitting(
    open_dialog, editor, tmp_path, monkeypatch, boxes
):
    module, calls = _job_manager()
    _folder(monkeypatch, tmp_path)
    dlg = open_dialog(editor, parent=_main_window(module))
    boxes.answer = False
    dlg.submit_to_cluster()
    assert len(boxes.question) == 1 and "POTCAR" in boxes.question[0]
    assert calls == []
    _potcar(tmp_path / "POTCAR", "PAW_PBE O 08Apr2002", "PAW_PBE H 15Jun2001")
    dlg.submit_to_cluster()
    assert len(boxes.question) == 1 and len(calls) == 1


def test_a_band_run_is_submitted_with_its_chgcar(open_dialog, editor, tmp_path, monkeypatch, boxes):
    _potcar(tmp_path / "POTCAR", "PAW_PBE O 08Apr2002", "PAW_PBE H 15Jun2001")
    module, calls = _job_manager()
    _folder(monkeypatch, tmp_path)
    dlg = open_dialog(editor, parent=_main_window(module))
    dlg.kmode_combo.setCurrentText(writer.LINE_MODE)
    dlg.task_combo.setCurrentText("Band structure (non-SCF)")
    boxes.answer = False
    dlg.submit_to_cluster()
    assert calls == [] and "CHGCAR" in boxes.question[0]
    (tmp_path / "CHGCAR").write_text("density", encoding="ascii")
    dlg.submit_to_cluster()
    assert "CHGCAR" in [os.path.basename(path) for path in calls[0][0]]


# -- values typed into the dialog ---------------------------------------------


@pytest.mark.parametrize("functional", writer.META_GGAS)
def test_a_meta_gga_band_task_picks_the_zero_weight_path(open_dialog, editor, functional):
    dlg = open_dialog(editor)
    dlg.functional_combo.setCurrentText(functional)
    dlg.task_combo.setCurrentText("Band structure (non-SCF)")
    dlg._task_picked()
    assert dlg.kmode_combo.currentText() == writer.ZERO_WEIGHT
    assert dlg.save_button.isEnabled()


@pytest.mark.parametrize("text, value", (("1D-5", 1e-5), ("1.0d-07", 1e-7), (" 1E-4 ", 1e-4), (".00001", 1e-5)))
def test_ediff_accepts_fortran_exponents(open_dialog, editor, text, value):
    dlg = open_dialog(editor)
    dlg.ediff_edit.setText(text)
    assert dlg.read_settings()["ediff"] == pytest.approx(value)
    assert dlg.save_button.isEnabled()


@pytest.mark.parametrize("text", ("", "1e-", "1e-4 eV", "0", "-1e-6", "nan", "inf", "1e999"))
def test_an_unusable_ediff_is_an_error(open_dialog, editor, monkeypatch, boxes, text):
    dlg = open_dialog(editor)
    dlg.ediff_edit.setText(text)
    assert "EDIFF must be a positive number" in dlg.preview.toPlainText()
    assert not dlg.save_button.isEnabled()
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **k: pytest.fail("invalid"))
    dlg.save_files()
    assert len(boxes.warning) == 1
    dlg.ediff_edit.setText("1e-5")
    assert dlg.save_button.isEnabled()


def test_a_value_the_checks_cannot_read_is_an_error(open_dialog, editor, monkeypatch):
    def validate(*_args):
        raise ValueError("invalid literal for int()")

    dlg = open_dialog(editor)
    monkeypatch.setattr(writer, "validate", validate)
    dlg.encut_spin.setValue(430.0)
    assert "invalid literal" in dlg.preview.toPlainText()
    assert not dlg.save_button.isEnabled()


def test_small_values_are_not_rounded_away(open_dialog, editor):
    dlg = open_dialog(editor)
    dlg.kshift_spins[0].setValue(0.333333)
    dlg.kshift_spins[1].setValue(0.125)
    dlg.ediffg_spin.setValue(1e-5)
    settings = dlg.read_settings()
    assert settings["kshift"][:2] == pytest.approx([0.333333, 0.125])
    assert settings["ediffg"] == pytest.approx(1e-5)


def test_the_k_point_hint_does_not_promise_tetrahedron_for_a_dos(open_dialog, editor, monkeypatch):
    texts = []

    class _Label(QLabel):
        def __init__(self, text="", *args):
            super().__init__(text, *args)
            texts.append(text)

    monkeypatch.setattr(main_dialog, "QLabel", _Label)
    open_dialog(editor)
    hint = next(text for text in texts if text.startswith("Gamma-only suits"))
    assert "is forced" not in hint
    assert "keeps the smearing" in hint


def test_neb_with_a_ticked_workflow_says_so_and_can_be_left(
    open_dialog, editor, tmp_path, monkeypatch, boxes
):
    dlg = open_dialog(editor)
    dlg.structure_panel.source_combo.setCurrentText(SOURCE_MANUAL)
    _folder(monkeypatch, tmp_path)
    dlg.save_files()
    editor.molecule = _Mol(WATER[0], [[0, 0, 0], [0.96, 0, 0], [-0.24, 0.66, 0.66]])
    dlg.mode_edit.setText(str(tmp_path / "POSCAR"))
    dlg.wf_optimize_combo.setCurrentText("Relax ions")
    dlg.task_combo.setCurrentText(writer.NEB_TASK)
    assert "POSCAR.00" in dlg._files()
    assert dlg.task_combo.isEnabled()
    assert "Workflow tab are left out" in dlg.warning_label.text()
    dlg.task_combo.setCurrentText("Relax ions")
    assert "INCAR.relax" in dlg._files() and workflow.SCRIPT in dlg._files()
    assert not dlg.task_combo.isEnabled()
