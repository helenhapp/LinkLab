"""Сторінка "Оптимізація": вхідні дані, запуск у фоні та відображення результатів."""

import re
import math
from pathlib import Path
from typing import Any, Optional

import numpy as np

from PySide6.QtCore import QPoint, Qt, Signal, QThread, QTimer
from PySide6.QtGui import QResizeEvent, QShowEvent
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLayout,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
    QFileDialog,
    QMenu,
    QDialog,
    QStyledItemDelegate,
)

from kinematics import compute_poly_coeffs
from models import (
    BoundaryAngles,
    ExperimentResult,
    ExperimentSetup,
    OperationConfig,
    PassiveDrive,
    PassiveDriveSetup,
    PhaseHarmonics,
    TrajectoryLimits,
)
from dynamics import compute_diagnostics, compute_potential_energy_bounds
from optimization import (
    HARMONIC_SCALING_LABELS,
    OptimizerOptions,
    VALID_HARMONIC_SCALINGS,
    build_baseline_result,
    evaluate_fixed_operation,
)
from reporting import format_limit_violations
from storage.database import ManipulatorDatabase, ManipulatorRecord, PresetRecord

from ui.icons import icon_size, load_icon
from ui.tokens import GREY, TEAL
from ui.widgets.controls import (
    CleanComboBox,
    CollapsibleSection,
    DotAlphaLabel,
    SegmentedControl,
    StyledCheckBox,
    StyledRadioButton,
    ToggleSwitch,
)
from ui.widgets.dialogs import ProgressDialog, WarningRetryDialog
from ui.widgets.inputs import (
    IntInput,
    RangeInput,
    UnitNumberInput,
    format_clean_float,
    parse_optional_float,
)
from ui.worker import OptimizationRunPayload, OptimizationWorker

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from storage.io_exchange import (
    export_run_json,
    export_run_txt,
    export_trajectory_csv,
    load_import_config,
)
from ui.plotting_gui import (
    build_angles_card_figure,
    build_kinogram_figures,
    build_torques_card_figure,
    build_trajectory_figures,
)
from ui.widgets.plot_card import PlotCard

from ui.angle_units import (
    ANGLE_DEG,
    ANGLE_RAD,
    angle_symbol,
    convert_angle,
    display_to_rad,
    format_angle_value,
    normalize_angle_unit,
    rad_to_display,
    round_angle_for_input,
    velocity_symbol,
)

def _fmt_tol(value: Optional[float]) -> str:
    if value is None or value <= 0:
        return "1e-4"
    if value <= 1e-3:
        mant, exp = f"{value:.6e}".split("e")
        mant = mant.rstrip("0").rstrip(".")
        return f"{mant}e{int(exp)}"
    return f"{value:g}"


def _h_rule(parent: QWidget) -> QFrame:
    line = QFrame(parent)
    line.setObjectName("TableRule")
    line.setFixedHeight(1)
    return line


def _v_rule(parent: QWidget) -> QFrame:
    line = QFrame(parent)
    line.setObjectName("TableRule")
    line.setFixedWidth(1)
    return line


def _fmt_duration(seconds: float) -> str:
    if seconds < 60.0:
        return f"{seconds:.1f} с" if seconds < 10.0 else f"{int(round(seconds))} с"
    mins, secs = divmod(int(round(seconds)), 60)
    return f"{mins} хв {secs} с"


def _fmt_num(value: float, decimals: int = 2) -> str:
    rounded = round(float(value), decimals)
    if rounded == 0.0:
        rounded = 0.0
    return f"{rounded:.{decimals}f}"


def _fmt_int(value: int) -> str:
    return f"{int(value):,}".replace(",", "\u00a0")


def _fmt_change_pct(before: float, after: float) -> str:
    if before <= 1e-12:
        return "—"
    pct = (after - before) / before * 100.0
    rounded = int(round(pct))
    if rounded == 0:
        return "0%"
    if rounded < 0:
        return f"\u2212{abs(rounded)}%"
    return f"+{rounded}%"


class _StatusDot(QLabel):
    """Індикатор стану параметра пасивного приводу (● оптимізовано / ○ зафіксовано)."""

    def __init__(self, optimized: bool, enabled: bool = True, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setFixedSize(10, 10)
        if not enabled:
            self.setStyleSheet("background: transparent;")
        elif optimized:
            self.setStyleSheet(f"background-color: {TEAL['solid1']}; border-radius: 5px;")
        else:
            self.setStyleSheet(
                f"background-color: #FFFFFF; border: 1.5px solid {GREY['borders3']}; border-radius: 5px;"
            )


class _TableScrollWrap(QScrollArea):
    """Горизонтальний скрол лише для окремої таблиці, якщо вона не вміщується по ширині."""

    def __init__(self, table_widget: QWidget, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._inner = table_widget
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setWidgetResizable(False)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        self.setWidget(table_widget)
        self._sync_size()

    def _sync_size(self) -> None:
        vp = self.viewport()
        avail_w = vp.width() if vp is not None else self.width()
        hint = self._inner.sizeHint()
        target_w = max(avail_w, hint.width())
        self._inner.resize(target_w, hint.height())
        self._inner.setFixedHeight(hint.height())
        need_hbar = target_w > avail_w + 1
        hbar = self.horizontalScrollBar()
        extra_h = (hbar.sizeHint().height() + 4) if (need_hbar and hbar is not None) else 0
        self.setFixedHeight(hint.height() + extra_h)

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._sync_size()

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        self._sync_size()


class _SavePresetDialog(QDialog):
    """Діалог збереження поточних параметрів як сценарію."""

    def __init__(
        self,
        existing_names: set[str],
        initial_name: str = "",
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self._existing_low = {n.strip().lower() for n in existing_names}
        self.setWindowTitle("Зберегти сценарій")
        self.setModal(True)
        self.setMinimumWidth(420)
        self.setStyleSheet("QDialog { background-color: #FFFFFF; }")

        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 22, 24, 20)
        lay.setSpacing(12)

        title = QLabel("Зберегти поточні параметри", self)
        title.setObjectName("SectionTitle")
        lay.addWidget(title)

        sub = QLabel(
            "Будуть збережені: обраний метод, маніпулятор, кути, фази, приводи й додаткові налаштування.",
            self,
        )
        sub.setObjectName("SubText")
        sub.setWordWrap(True)
        lay.addWidget(sub)

        self._name_edit = QLineEdit(self)
        self._name_edit.setPlaceholderText("Наприклад: Цикл з приводами n=3")
        self._name_edit.setFixedHeight(40)
        self._name_edit.setText(initial_name)
        self._name_edit.selectAll()
        self._name_edit.setStyleSheet(
            "QLineEdit { background: #FFFFFF; border: 1.5px solid #D8D9E0; border-radius: 8px; "
            "padding: 0 12px; font-size: 14px; color: #1E1F24; }"
            f"QLineEdit:focus {{ border-color: {TEAL['solid1']}; }}"
        )
        self._name_edit.textChanged.connect(self._on_text_changed)
        lay.addWidget(self._name_edit)

        self._warn_lbl = QLabel(
            "Сценарій із такою назвою вже існує — його буде перезаписано.",
            self,
        )
        self._warn_lbl.setStyleSheet("font-size: 12.5px; color: #B45309;")
        self._warn_lbl.setWordWrap(True)
        self._warn_lbl.hide()
        lay.addWidget(self._warn_lbl)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)
        btn_row.addStretch(1)

        cancel_btn = QPushButton("Скасувати", self)
        cancel_btn.setObjectName("SecondaryButton")
        cancel_btn.setFixedHeight(38)
        cancel_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(cancel_btn)

        self._save_btn = QPushButton("Зберегти", self)
        self._save_btn.setObjectName("PrimaryButton")
        self._save_btn.setFixedHeight(38)
        self._save_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._save_btn.setDefault(True)
        self._save_btn.clicked.connect(self.accept)
        btn_row.addWidget(self._save_btn)

        lay.addLayout(btn_row)
        self._on_text_changed(initial_name)

    def _on_text_changed(self, text: str) -> None:
        clean = text.strip()
        self._save_btn.setEnabled(bool(clean))
        exists = clean.lower() in self._existing_low
        self._warn_lbl.setVisible(exists)
        self._save_btn.setText("Перезаписати" if exists else "Зберегти")

    def preset_name(self) -> str:
        return self._name_edit.text().strip()


class _ConfirmPresetDeleteDialog(QDialog):
    """Підтвердження видалення збереженого сценарію."""

    def __init__(self, preset_name: str, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setWindowTitle("Видалити сценарій")
        self.setModal(True)
        self.setMinimumWidth(380)
        self.setStyleSheet("QDialog { background-color: #FFFFFF; }")

        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 22, 24, 20)
        lay.setSpacing(14)

        title = QLabel("Видалити сценарій?", self)
        title.setObjectName("SectionTitle")
        lay.addWidget(title)

        msg = QLabel(f"Сценарій \"{preset_name}\" буде видалено без можливості відновлення.", self)
        msg.setObjectName("SubText")
        msg.setWordWrap(True)
        lay.addWidget(msg)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)
        btn_row.addStretch(1)

        cancel_btn = QPushButton("Скасувати", self)
        cancel_btn.setObjectName("SecondaryButton")
        cancel_btn.setFixedHeight(38)
        cancel_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(cancel_btn)

        del_btn = QPushButton("Видалити", self)
        del_btn.setObjectName("DangerOutlineButton")
        del_btn.setFixedHeight(38)
        del_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        del_btn.clicked.connect(self.accept)
        btn_row.addWidget(del_btn)

        lay.addLayout(btn_row)
 

class _ImportSolutionDialog(QDialog):
    """Запит при імпорті JSON зі збереженим розв'язком (z та параметри приводів)."""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setWindowTitle("Імпорт збереженого розв'язку")
        self.setModal(True)
        self.setFixedWidth(430)
        self.setStyleSheet("QDialog { background-color: #FFFFFF; }")

        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 22, 24, 20)
        lay.setSpacing(12)

        title = QLabel("У файлі збережено знайдений розв'язок", self)
        title.setObjectName("SectionTitle")
        lay.addWidget(title)

        body = QLabel(
            "JSON-файл містить знайдені коефіцієнти вектора z і/або параметри пасивних приводів.\n\n"
            "Підставити їх у форму та увімкнути режим розрахунку без оптимізації, щоб можна було "
            "змінити, наприклад, масу вантажу m і одразу перерахувати енергію?",
            self,
        )
        body.setObjectName("SubText")
        body.setWordWrap(True)
        lay.addWidget(body)

        btn_row = QHBoxLayout()
        btn_row.setContentsMargins(0, 8, 0, 0)
        btn_row.setSpacing(10)
        btn_row.addStretch(1)

        inputs_only_btn = QPushButton("Лише вхідні умови", self)
        inputs_only_btn.setObjectName("SecondaryButton")
        inputs_only_btn.setFixedHeight(38)
        inputs_only_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        inputs_only_btn.clicked.connect(self.reject)
        btn_row.addWidget(inputs_only_btn)

        apply_btn = QPushButton("Підставити розв'язок", self)
        apply_btn.setObjectName("PrimaryButton")
        apply_btn.setFixedHeight(38)
        apply_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        apply_btn.setDefault(True)
        apply_btn.clicked.connect(self.accept)
        btn_row.addWidget(apply_btn)

        lay.addLayout(btn_row)


class _ManualZCellDelegate(QStyledItemDelegate):
    """Редактор клітинок ManualZTable на всю ширину клітинки з вирівнюванням праворуч."""

    def createEditor(self, parent, option, index):
        editor = super().createEditor(parent, option, index)
        if isinstance(editor, QLineEdit):
            editor.setFrame(False)
            editor.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        return editor

    def updateEditorGeometry(self, editor, option, index):
        editor.setGeometry(option.rect)
                     
        
class OptimizationPage(QWidget):
    """Екран "Оптимізація": ліворуч — вхідні дані, праворуч — результати, графіки, кінограми."""

    openManipulatorsRequested = Signal()
    openInResearchRequested = Signal()
    toastRequested = Signal(str, str)
    presetsChanged = Signal()

    def __init__(
        self,
        db: ManipulatorDatabase,
        assets_dir: Path,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self.db = db
        self.assets_dir = assets_dir

        self._records: list[ManipulatorRecord] = []
        self._current_record: Optional[ManipulatorRecord] = None
        self._last_payload: Optional[OptimizationRunPayload] = None
        self._worker: Optional[OptimizationWorker] = None
        self._progress_dialog: Optional[ProgressDialog] = None
        self._manual_z_cache: dict[tuple[int, int, int], str] = {}
        self._kinogram_step: float = 0.5
        self._trajectory_figures: list[tuple[str, str, Figure]] = []
        self._kinogram_figures: list[tuple[str, str, Figure]] = []
        self._angles_card: Optional[PlotCard] = None
        self._torques_card: Optional[PlotCard] = None
        self._angles_variant: str = "after"
        self._torque_chk_after: Optional[StyledCheckBox] = None
        self._torque_chk_before: Optional[StyledCheckBox] = None
        self._torque_chk_no_drives: Optional[StyledCheckBox] = None
        self._suppress_stale = False
        self._angle_unit: str = ANGLE_DEG
        self._res_theta_unit_lbl: Optional[QLabel] = None
        self._res_theta1_lbl: Optional[QLabel] = None
        self._res_theta2_lbl: Optional[QLabel] = None

        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(8)

        self._left_panel = self._build_left_panel()
        root.addWidget(self._left_panel, 1)
        root.addWidget(self._build_right_panel(), 1)

        self.refresh_manipulators()
        self._refresh_presets_combo()
        self._apply_mode_ui("cycle", auto_toggle_drives=True)
        self._update_z_ui()
        self._sync_multistart_fields()
        self._connect_stale_signals()


    # ------------------------------------------------------------------
    # Ліва панель: верхній тулбар + форма вхідних даних
    # ------------------------------------------------------------------
    def _build_left_panel(self) -> QFrame:
        card = QFrame(self)
        card.setObjectName("LeftPanelCard")
        card.setMinimumWidth(465)

        layout = QVBoxLayout(card)
        layout.setContentsMargins(0, 0, 0, 10)
        layout.setSpacing(0)

        header = QFrame(card)
        header.setObjectName("PanelHeader")
        header.setFixedHeight(58)
        h_layout = QHBoxLayout(header)
        h_layout.setContentsMargins(16, 10, 16, 10)
        h_layout.setSpacing(10)

        self._method_combo = CleanComboBox(self.assets_dir, header)
        self._method_combo.setFixedHeight(38)
        self._method_combo.addItem("Метод Розенброка", "rosenbrock")
        self._method_combo.addItem("Метод Хука-Дживса", "hooke_jeeves")
        self._method_combo.addItem("Метод Пауелла", "powell")
        h_layout.addWidget(self._method_combo, 1)

        self._eval_hdr_lbl = QLabel("Розрахунок (без оптимізації)", header)
        self._eval_hdr_lbl.setStyleSheet(
            f"font-size: 14px; font-weight: 600; color: {TEAL['links']}; background: transparent;"
        )
        self._eval_hdr_lbl.hide()
        h_layout.addWidget(self._eval_hdr_lbl, 1)

        self._run_btn = QPushButton("Оптимізувати", header)
        self._run_btn.setObjectName("PrimaryButton")
        self._run_btn.setFixedHeight(38)
        self._run_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._run_btn.clicked.connect(self._on_optimize_clicked)
        self._run_btn.ensurePolished()
        self._run_btn.setFixedWidth(self._run_btn.sizeHint().width())
        h_layout.addWidget(self._run_btn)

        layout.addWidget(header)

        scroll = QScrollArea(card)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        body = QWidget()
        body_layout = QVBoxLayout(body)
        body_layout.setContentsMargins(18, 20, 18, 28)
        body_layout.setSpacing(16)

        title = QLabel("Вхідні дані", body)
        title.setObjectName("PageTitle")
        body_layout.addWidget(title)

        self._error_banner = QLabel("", body)
        self._error_banner.setObjectName("ErrorBanner")
        self._error_banner.setWordWrap(True)
        self._error_banner.hide()
        body_layout.addWidget(self._error_banner)

        self._calc_mode_seg = SegmentedControl(
            [
                ("optimize", "Оптимізація"),
                ("evaluate", "Розрахунок"),
            ],
            parent=body,
        )
        self._calc_mode_seg.set_current("optimize", emit=False)
        self._calc_mode_seg.changed.connect(self._on_calc_mode_changed)
        body_layout.addWidget(self._calc_mode_seg)

        body_layout.addLayout(self._build_presets_section(body))
        body_layout.addWidget(_h_rule(body))
        body_layout.addLayout(self._build_manipulator_section(body))
        body_layout.addWidget(_h_rule(body))
        body_layout.addLayout(self._build_operation_section(body))
        body_layout.addWidget(_h_rule(body))
        body_layout.addLayout(self._build_z_section(body))
        body_layout.addWidget(_h_rule(body))
        body_layout.addLayout(self._build_drives_section(body))
        body_layout.addWidget(_h_rule(body))
        body_layout.addWidget(self._build_advanced_section(body))
        body_layout.addStretch(1)

        scroll.setWidget(body)
        layout.addWidget(scroll, 1)
        return card

    def _build_presets_section(self, parent: QWidget) -> QVBoxLayout:
        sec = QVBoxLayout()
        sec.setSpacing(10)

        title_row = QHBoxLayout()
        title_row.setContentsMargins(0, 0, 0, 2)
        title_row.setSpacing(8)

        lbl = QLabel("Сценарій", parent)
        lbl.setObjectName("SectionTitle")
        title_row.addWidget(lbl)
        title_row.addStretch(1)

        self._clear_form_btn = QPushButton("Очистити", parent)
        self._clear_form_btn.setObjectName("SecondaryButton")
        self._clear_form_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._clear_form_btn.setFixedHeight(28)
        self._clear_form_btn.setStyleSheet("font-size: 12px; padding: 0 10px;")
        self._clear_form_btn.setToolTip("Повернути форму вхідних даних до порожнього стану")
        self._clear_form_btn.clicked.connect(self._reset_inputs_to_empty)
        title_row.addWidget(self._clear_form_btn)

        self._import_btn = QPushButton(" Імпорт JSON", parent)
        self._import_btn.setObjectName("OutlineTealButton")
        self._import_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._import_btn.setFixedHeight(28)
        self._import_btn.setStyleSheet("font-size: 12px; padding: 0 10px;")
        self._import_btn.setIcon(load_icon(self.assets_dir, "upload.svg", 14, TEAL["links"]))
        self._import_btn.setIconSize(icon_size(14))
        self._import_btn.setToolTip("Завантажити параметри з JSON-файлу")
        self._import_btn.clicked.connect(self._on_import_clicked)
        title_row.addWidget(self._import_btn)
        sec.addLayout(title_row)

        ctrl_row = QHBoxLayout()
        ctrl_row.setContentsMargins(0, 0, 0, 0)
        ctrl_row.setSpacing(6)

        self._preset_combo = CleanComboBox(self.assets_dir, parent)
        self._preset_combo.setFixedHeight(38)
        self._preset_combo.activated.connect(self._on_preset_activated)
        self._preset_combo.currentIndexChanged.connect(self._sync_preset_buttons)
        ctrl_row.addWidget(self._preset_combo, 1)

        self._save_preset_btn = QPushButton("Зберегти", parent)
        self._save_preset_btn.setObjectName("OutlineTealButton")
        self._save_preset_btn.setFixedHeight(38)
        self._save_preset_btn.setStyleSheet("font-size: 13px; padding: 0 11px;")
        self._save_preset_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._save_preset_btn.setToolTip("Зберегти поточні параметри як власний сценарій")
        self._save_preset_btn.clicked.connect(self._on_save_preset_clicked)
        ctrl_row.addWidget(self._save_preset_btn)

        self._delete_preset_btn = QPushButton("Видалити", parent)
        self._delete_preset_btn.setObjectName("DangerOutlineButton")
        self._delete_preset_btn.setFixedHeight(38)
        self._delete_preset_btn.setStyleSheet("font-size: 13px; padding: 0 10px;")
        self._delete_preset_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._delete_preset_btn.setToolTip("Видалити обраний власний сценарій")
        self._delete_preset_btn.clicked.connect(self._on_delete_preset_clicked)
        ctrl_row.addWidget(self._delete_preset_btn)

        sec.addLayout(ctrl_row)

        hint = QLabel(
            "Збережені набори вхідних даних для швидкого заповнення форми та повторних запусків.",
            parent,
        )
        hint.setObjectName("SubText")
        hint.setWordWrap(True)
        sec.addWidget(hint)

        return sec

    def _refresh_presets_combo(self, select_key: Optional[str] = None) -> None:
        self._preset_lookup: dict[str, PresetRecord] = {}
        self._preset_combo.blockSignals(True)
        try:
            self._preset_combo.clear()
            self._preset_combo.addItem("Без сценарію", "")

            for rec in self.db.list_presets():
                if rec.id is None:
                    continue
                key = f"user:{rec.id}"
                self._preset_lookup[key] = rec
                self._preset_combo.addItem(rec.name, key)

            if select_key:
                found = self._preset_combo.findData(select_key)
                self._preset_combo.setCurrentIndex(found if found >= 0 else 0)
            else:
                self._preset_combo.setCurrentIndex(0)
        finally:
            self._preset_combo.blockSignals(False)
        self._sync_preset_buttons()

    def _sync_preset_buttons(self) -> None:
        key = str(self._preset_combo.currentData() or "")
        rec = self._preset_lookup.get(key)
        can_delete = rec is not None and rec.id is not None
        self._delete_preset_btn.setEnabled(can_delete)
        self._delete_preset_btn.setToolTip(
            "Видалити обраний сценарій" if can_delete else "Оберіть сценарій для видалення"
        )

    def _reset_inputs_to_empty(self) -> None:
        """Повертає форму вхідних даних до початкового порожнього стану."""
        self._clear_validation()
        self._suppress_stale = True
        try:
            self._mode_seg.set_current("cycle", emit=False)
            self._apply_mode_ui("cycle", auto_toggle_drives=True)
            self._plane_radio_vert.setChecked(True)

            self._alpha1_input.set_values(None, None)
            self._alpha2_input.set_values(None, None)
            self._t1_input.set_value(None)
            self._t2_input.set_value(None)
            self._mass_input.set_value(None)
            self._n_input.set_int_value(None)

            self._manual_z_cache.clear()
            self._calc_mode_seg.set_current("optimize", emit=False)
            self._z_radio_zero.setChecked(True)
            self._apply_eval_only_ui(False)

            for key in ("c1", "theta1", "k1", "c2", "theta2", "k2"):
                self._drive_inputs[key].set_value(None)
                self._drive_checks[key].setChecked(True)
            self._compare_drives_chk.setChecked(False)
            self._sync_drive_enabled_state(1)
            self._sync_drive_enabled_state(2)

            self._num_points_input.set_int_value(200)
            self._max_iter_input.set_int_value(200)
            self._tol_input.set_text("1e-4")
            self._harmonic_scaling_combo.setCurrentIndex(0)
            self._restarts_input.set_int_value(0)
            self._seed_input.set_int_value(None)
            self._start_scale_input.set_value(0.1)
            self._sync_multistart_fields()

            self._lim_a1.set_values(None, None)
            self._lim_a2.set_values(None, None)
            self._lim_da1.set_value(None)
            self._lim_da2.set_value(None)
            self._lim_u1.set_value(None)
            self._lim_u2.set_value(None)

            self._preset_combo.blockSignals(True)
            try:
                self._preset_combo.setCurrentIndex(0)
            finally:
                self._preset_combo.blockSignals(False)
            self._sync_preset_buttons()
        finally:
            self._suppress_stale = False

        if self._last_payload is not None:
            self._mark_results_stale()

    def _on_preset_activated(self, index: int) -> None:
        key = str(self._preset_combo.itemData(index) or "")
        if not key:
            self._reset_inputs_to_empty()
            return
        rec = self._preset_lookup.get(key)
        if rec is None:
            self._sync_preset_buttons()
            return
        warnings = self._apply_imported_config(rec.config)
        self._sync_preset_buttons()
        if warnings:
            self.toastRequested.emit("Сценарій застосовано з примітками", warnings[0])
        else:
            self.toastRequested.emit("Сценарій застосовано", rec.name)

    def _capture_current_config_dict(self) -> dict[str, Any]:
        def _ui_to_deg(v: Optional[float]) -> Optional[float]:
            if v is None:
                return None
            # Без округлення: пресет/«З Розрахунку» мають давати той самий старт, що й форма
            return convert_angle(v, self._angle_unit, ANGLE_DEG)

        def _ui_to_rad(v: Optional[float]) -> Optional[float]:
            if v is None:
                return None
            # Без округлення: навіть похибка 1e-7 рад у θ змінює результат Warm Start
            return display_to_rad(v, self._angle_unit)

        a1_s, a1_e = self._alpha1_input.values()
        a2_s, a2_e = self._alpha2_input.values()
        la1_lo, la1_hi = self._lim_a1.values()
        la2_lo, la2_hi = self._lim_a2.values()

        def _capture_drive(joint: int) -> dict[str, Any]:
            keys = ("c1", "theta1", "k1") if joint == 1 else ("c2", "theta2", "k2")
            return {
                "c": self._drive_inputs[keys[0]].value(),
                "theta": _ui_to_rad(self._drive_inputs[keys[1]].value()),
                "k": self._drive_inputs[keys[2]].value(),
                "optimize_c": self._drive_checks[keys[0]].isChecked(),
                "optimize_theta": self._drive_checks[keys[1]].isChecked(),
                "optimize_k": self._drive_checks[keys[2]].isChecked(),
            }

        return {
            "method_key": str(self._method_combo.currentData() or "rosenbrock"),
            "method": self._method_combo.currentText(),
            "manipulator_id": self._current_record.id if self._current_record is not None else None,
            "manipulator_name": self._current_record.name if self._current_record is not None else None,
            "mode": self._mode_seg.current_key(),
            "g": 0.0 if self._plane_radio_horiz.isChecked() else 9.81,
            "angles_deg": {
                "alpha_1_start": _ui_to_deg(a1_s),
                "alpha_1_end": _ui_to_deg(a1_e),
                "alpha_2_start": _ui_to_deg(a2_s),
                "alpha_2_end": _ui_to_deg(a2_e),
            },
            "angles_rad": {
                "alpha_1_start": display_to_rad(a1_s, self._angle_unit) if a1_s is not None else None,
                "alpha_1_end": display_to_rad(a1_e, self._angle_unit) if a1_e is not None else None,
                "alpha_2_start": display_to_rad(a2_s, self._angle_unit) if a2_s is not None else None,
                "alpha_2_end": display_to_rad(a2_e, self._angle_unit) if a2_e is not None else None,
            },
            "T_1": self._t1_input.value(),
            "T_2": self._t2_input.value(),
            "payload_mass": self._mass_input.value(),
            "n_harmonics": self._n_input.int_value(),
            "warm_start": self._z_radio_warm.isChecked(),
            "use_drive_1": self._toggle_d1.isChecked(),
            "use_drive_2": self._toggle_d2.isChecked(),
            "drive_1": _capture_drive(1),
            "drive_2": _capture_drive(2),
            "compare_without_drives": self._compare_drives_chk.isChecked(),
            "num_points": self._num_points_input.int_value() or 200,
            "max_iter": self._max_iter_input.int_value() or 200,
            "tol": self._tol_input.value() or 1e-4,
            "harmonic_scaling": str(self._harmonic_scaling_combo.currentData() or "none"),
            "restarts": self._restarts_input.int_value() or 0,
            "seed": self._seed_input.int_value(),
            "start_scale": self._start_scale_input.value() or 0.1,
            "kinogram_step": self._kinogram_step,
            "limits": {
                "alpha_1_min_deg": _ui_to_deg(la1_lo),
                "alpha_1_max_deg": _ui_to_deg(la1_hi),
                "alpha_2_min_deg": _ui_to_deg(la2_lo),
                "alpha_2_max_deg": _ui_to_deg(la2_hi),
                "max_d_alpha_1": _ui_to_rad(self._lim_da1.value()),
                "max_d_alpha_2": _ui_to_rad(self._lim_da2.value()),
                "max_u_1": self._lim_u1.value(),
                "max_u_2": self._lim_u2.value(),
            },
        }

    def _on_save_preset_clicked(self) -> None:
        existing_names = {p.name for p in self.db.list_presets()}
        cur_key = str(self._preset_combo.currentData() or "")
        cur_rec = self._preset_lookup.get(cur_key)
        initial_name = cur_rec.name if cur_rec is not None else ""

        dialog = _SavePresetDialog(existing_names, initial_name=initial_name, parent=self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return

        name = dialog.preset_name()
        if not name:
            return
        try:
            saved = self.db.save_preset(name, self._capture_current_config_dict(), overwrite=True)
            select_key = f"user:{saved.id}" if saved.id is not None else None
            self._refresh_presets_combo(select_key=select_key)
            self.presetsChanged.emit()
            self.toastRequested.emit("Сценарій збережено", saved.name)
        except Exception as exc:
            self._show_error(f"Не вдалося зберегти сценарій: {exc}")

    def _on_delete_preset_clicked(self) -> None:
        cur_key = str(self._preset_combo.currentData() or "")
        rec = self._preset_lookup.get(cur_key)
        if rec is None or rec.id is None:
            return

        dialog = _ConfirmPresetDeleteDialog(rec.name, parent=self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return

        try:
            self.db.delete_preset(rec.id)
            self._refresh_presets_combo()
            self.presetsChanged.emit()
            self.toastRequested.emit("Сценарій видалено", rec.name)
        except Exception as exc:
            self._show_error(f"Не вдалося видалити сценарій: {exc}")
            
    def _build_manipulator_section(self, parent: QWidget) -> QVBoxLayout:
        sec = QVBoxLayout()
        sec.setSpacing(10)

        lbl = QLabel("Маніпулятор", parent)
        lbl.setObjectName("SectionTitle")
        sec.addWidget(lbl)

        self._manip_combo = CleanComboBox(self.assets_dir, parent)
        self._manip_combo.currentIndexChanged.connect(self._on_manipulator_selected)
        sec.addWidget(self._manip_combo)

        self._manip_specs_lbl = QLabel("", parent)
        self._manip_specs_lbl.setObjectName("SubText")
        self._manip_specs_lbl.setWordWrap(True)
        self._manip_specs_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        sec.addWidget(self._manip_specs_lbl)

        self._no_manip_banner = QFrame(parent)
        self._no_manip_banner.setObjectName("InfoBanner")
        nb_layout = QHBoxLayout(self._no_manip_banner)
        nb_layout.setContentsMargins(10, 8, 10, 8)
        nb_layout.setSpacing(10)
        nb_text = QLabel("У базі ще немає жодного маніпулятора.", self._no_manip_banner)
        nb_text.setWordWrap(True)
        nb_text.setStyleSheet("font-size: 14px; color: #113C38; background: transparent;")
        nb_btn = QPushButton("Створити", self._no_manip_banner)
        nb_btn.setObjectName("OutlineTealButton")
        nb_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        nb_btn.clicked.connect(self.openManipulatorsRequested.emit)
        nb_layout.addWidget(nb_text, 1)
        nb_layout.addWidget(nb_btn)
        self._no_manip_banner.hide()
        sec.addWidget(self._no_manip_banner)

        return sec

    def _build_operation_section(self, parent: QWidget) -> QVBoxLayout:
        sec = QVBoxLayout()
        sec.setSpacing(12)

        lbl = QLabel("Транспортна операція", parent)
        lbl.setObjectName("SectionTitle")
        sec.addWidget(lbl)

        mode_lbl = QLabel("Тип руху", parent)
        mode_lbl.setObjectName("FieldLabel")
        sec.addWidget(mode_lbl)

        self._mode_seg = SegmentedControl(
            [
                ("cycle", "Повний цикл"),
                ("phase1", "Лише фаза 1"),
                ("phase2", "Лише фаза 2"),
            ],
            parent=parent,
        )
        self._mode_seg.changed.connect(self._on_mode_changed)
        sec.addWidget(self._mode_seg)

        plane_lbl = QLabel("Площина руху", parent)
        plane_lbl.setObjectName("FieldLabel")
        sec.addWidget(plane_lbl)

        plane_row = QHBoxLayout()
        plane_row.setContentsMargins(0, 0, 0, 0)
        plane_row.setSpacing(20)
        self._plane_radio_vert = StyledRadioButton("Вертикальна (g = 9.81)", parent)
        self._plane_radio_horiz = StyledRadioButton("Горизонтальна (g = 0)", parent)
        self._plane_radio_vert.setChecked(True)

        self._plane_radio_group = QButtonGroup(parent)
        self._plane_radio_group.addButton(self._plane_radio_vert)
        self._plane_radio_group.addButton(self._plane_radio_horiz)

        plane_row.addWidget(self._plane_radio_vert)
        plane_row.addWidget(self._plane_radio_horiz)
        plane_row.addStretch(1)
        sec.addLayout(plane_row)

        # Порожні поля крайових кутів на старті
        angles_row = QHBoxLayout()
        angles_row.setSpacing(12)

        col_a1 = QVBoxLayout()
        col_a1.setSpacing(6)
        a1_lbl = QLabel("α₁ поч. → α₁ кін.", parent)
        a1_lbl.setObjectName("FieldLabel")
        self._alpha1_input = RangeInput("°", "", "", parent=parent)
        col_a1.addWidget(a1_lbl)
        col_a1.addWidget(self._alpha1_input)

        col_a2 = QVBoxLayout()
        col_a2.setSpacing(6)
        a2_lbl = QLabel("α₂ поч. → α₂ кін.", parent)
        a2_lbl.setObjectName("FieldLabel")
        self._alpha2_input = RangeInput("°", "", "", parent=parent)
        col_a2.addWidget(a2_lbl)
        col_a2.addWidget(self._alpha2_input)

        angles_row.addLayout(col_a1, 1)
        angles_row.addLayout(col_a2, 1)
        sec.addLayout(angles_row)

        self._phase2_angle_hint = QLabel(
            "У фазі 2 рух виконується у зворотному напрямку (α кін. → α поч.) без вантажу (m = 0).",
            parent,
        )
        self._phase2_angle_hint.setObjectName("SubText")
        self._phase2_angle_hint.setWordWrap(True)
        self._phase2_angle_hint.hide()
        sec.addWidget(self._phase2_angle_hint)

        # Порожні поля тривалостей і маси на старті
        times_row = QHBoxLayout()
        times_row.setSpacing(10)

        self._t1_input = UnitNumberInput("с", "", parent=parent)
        self._t2_input = UnitNumberInput("с", "", parent=parent)
        self._mass_input = UnitNumberInput("кг", "", parent=parent)

        for caption, widget in (
            ("Фаза 1 (T₁)", self._t1_input),
            ("Фаза 2 (T₂)", self._t2_input),
            ("Маса вантажу m", self._mass_input),
        ):
            col = QVBoxLayout()
            col.setSpacing(6)
            cap = QLabel(caption, parent)
            cap.setObjectName("FieldLabel")
            col.addWidget(cap)
            col.addWidget(widget)
            times_row.addLayout(col, 1)

        sec.addLayout(times_row)
        return sec

    def _make_link_group_header(self, parent: QWidget) -> QWidget:
        row_w = QWidget(parent)
        lay = QHBoxLayout(row_w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        lay.addSpacing(40)  # ширина фіксованого стовпця k

        lbl_1 = QLabel("Ланка 1", row_w)
        lbl_1.setObjectName("TealHeader")
        lbl_1.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(lbl_1, 1)

        sep = QFrame(row_w)
        sep.setFixedSize(1, 16)
        sep.setStyleSheet("background-color: #D8D9E0;")
        lay.addWidget(sep, 0, Qt.AlignmentFlag.AlignVCenter)

        lbl_2 = QLabel("Ланка 2", row_w)
        lbl_2.setObjectName("TealHeader")
        lbl_2.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(lbl_2, 1)
        return row_w

    def _make_phase_z_table(self, phase_num: int, parent: QWidget) -> QTableWidget:
        table = QTableWidget(parent)
        table.setObjectName("ManualZTable")
        table.setItemDelegate(_ManualZCellDelegate(table))
        table.setColumnCount(5)
        table.setHorizontalHeaderLabels(["k", "aₖ", "bₖ", "aₖ", "bₖ"])
        
        v_header = table.verticalHeader()
        if v_header is not None:
            v_header.setVisible(False)
            v_header.setDefaultSectionSize(32)
            v_header.setMinimumSectionSize(32)
        h_header = table.horizontalHeader()
        if h_header is not None:
            h_header.setFixedHeight(34)
            h_header.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
            table.setColumnWidth(0, 40)
            for col in range(1, 5):
                h_header.setSectionResizeMode(col, QHeaderView.ResizeMode.Stretch)
        table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        table.setMaximumHeight(196)
        table.itemChanged.connect(lambda item, p=phase_num, t=table: self._on_manual_z_item_changed(p, t, item))
        return table

    def _build_z_section(self, parent: QWidget) -> QVBoxLayout:
        sec = QVBoxLayout()
        sec.setSpacing(10)

        lbl = QLabel("Вектор z", parent)
        lbl.setObjectName("SectionTitle")
        sec.addWidget(lbl)

        n_cap = QLabel("n (кількість гармонік в параметризації)", parent)
        n_cap.setObjectName("FieldLabel")
        sec.addWidget(n_cap)

        n_row = QHBoxLayout()
        n_row.setSpacing(12)

        self._n_input = IntInput(
            min_val=0,
            max_val=20,
            placeholder="",
            alignment=Qt.AlignmentFlag.AlignLeft,
            parent=parent,
        )
        self._n_input.setFixedWidth(104)
        self._n_input.valueChanged.connect(self._update_z_ui)
        n_row.addWidget(self._n_input)

        self._z_size_lbl = QLabel("", parent)
        self._z_size_lbl.setStyleSheet("font-size: 15px; color: #62636C;")
        n_row.addWidget(self._z_size_lbl)
        n_row.addStretch(1)
        sec.addLayout(n_row)

        self._z_start_cap = QLabel("Стартові коефіцієнти тригонометричного ряду", parent)
        self._z_start_cap.setObjectName("FieldLabel")
        sec.addWidget(self._z_start_cap)

        radio_col = QVBoxLayout()
        radio_col.setContentsMargins(0, 0, 0, 0)
        radio_col.setSpacing(8)

        self._z_radio_zero = StyledRadioButton("Нульові (z̃ = 0)", parent)
        self._z_radio_warm = StyledRadioButton("Послідовно 1 → n (Warm Start)", parent)
        self._z_radio_manual = StyledRadioButton("Задати вручну", parent)
        self._z_radio_zero.setChecked(True)

        self._z_radio_group = QButtonGroup(parent)
        self._z_radio_group.addButton(self._z_radio_zero)
        self._z_radio_group.addButton(self._z_radio_warm)
        self._z_radio_group.addButton(self._z_radio_manual)
        self._z_radio_group.buttonToggled.connect(lambda _btn, _chk: self._update_z_ui())

        self._warm_z_hint = QLabel("", parent)
        self._warm_z_hint.setObjectName("SubText")
        self._warm_z_hint.setWordWrap(True)
        self._warm_z_hint.setContentsMargins(28, 0, 0, 2)
        self._warm_z_hint.hide()

        radio_col.addWidget(self._z_radio_zero)
        radio_col.addWidget(self._z_radio_warm)
        radio_col.addWidget(self._warm_z_hint)
        radio_col.addWidget(self._z_radio_manual)
        sec.addLayout(radio_col)

        self._manual_z_wrap = QWidget(parent)
        mz_layout = QVBoxLayout(self._manual_z_wrap)
        mz_layout.setContentsMargins(0, 4, 0, 0)
        mz_layout.setSpacing(10)

        self._manual_z_need_n = QLabel(
            "Спочатку введіть кількість гармонік n, щоб заповнити стартові коефіцієнти.",
            self._manual_z_wrap,
        )
        self._manual_z_need_n.setObjectName("SubText")
        self._manual_z_need_n.setWordWrap(True)
        mz_layout.addWidget(self._manual_z_need_n)

        self._manual_z_hint = QLabel(
            "Порожня клітинка = 0; кома автоматично замінюється на крапку.",
            self._manual_z_wrap,
        )
        self._manual_z_hint.setObjectName("SubText")
        self._manual_z_hint.setWordWrap(True)
        mz_layout.addWidget(self._manual_z_hint)

        self._manual_z_p1_block = QWidget(self._manual_z_wrap)
        p1_lay = QVBoxLayout(self._manual_z_p1_block)
        p1_lay.setContentsMargins(0, 0, 0, 0)
        p1_lay.setSpacing(4)
        self._manual_z_p1_title = QLabel("Фаза 1 — t ∈ [0, T₁]", self._manual_z_p1_block)
        self._manual_z_p1_title.setObjectName("TealHeader")
        self._manual_z_table_1 = self._make_phase_z_table(1, self._manual_z_p1_block)
        p1_lay.addWidget(self._manual_z_p1_title)
        p1_lay.addWidget(self._make_link_group_header(self._manual_z_p1_block))
        p1_lay.addWidget(self._manual_z_table_1)
        mz_layout.addWidget(self._manual_z_p1_block)

        self._manual_z_p2_block = QWidget(self._manual_z_wrap)
        p2_lay = QVBoxLayout(self._manual_z_p2_block)
        p2_lay.setContentsMargins(0, 0, 0, 0)
        p2_lay.setSpacing(4)
        self._manual_z_p2_title = QLabel("Фаза 2 — t ∈ [T₁, T]", self._manual_z_p2_block)
        self._manual_z_p2_title.setObjectName("TealHeader")
        self._manual_z_table_2 = self._make_phase_z_table(2, self._manual_z_p2_block)
        p2_lay.addWidget(self._manual_z_p2_title)
        p2_lay.addWidget(self._make_link_group_header(self._manual_z_p2_block))
        p2_lay.addWidget(self._manual_z_table_2)
        mz_layout.addWidget(self._manual_z_p2_block)

        self._manual_z_wrap.hide()
        sec.addWidget(self._manual_z_wrap)
        return sec
    
    def _build_drives_section(self, parent: QWidget) -> QVBoxLayout:
        sec = QVBoxLayout()
        sec.setSpacing(10)

        title_row = QHBoxLayout()
        title_row.setContentsMargins(0, 0, 0, 8)
        title_row.setSpacing(8)

        lbl = QLabel("Пасивні приводи", parent)
        lbl.setObjectName("SectionTitle")
        title_row.addWidget(lbl)
        title_row.addStretch(1)

        self._fill_midpoints_btn = QPushButton("Середини проміжків", parent)
        self._fill_midpoints_btn.setObjectName("OutlineTealButton")
        self._fill_midpoints_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._fill_midpoints_btn.setFixedHeight(28)
        self._fill_midpoints_btn.setStyleSheet("font-size: 12px; padding: 0 10px;")
        self._fill_midpoints_btn.setToolTip(
            "Заповнити поля увімкнених приводів серединами допустимих проміжків"
        )
        self._fill_midpoints_btn.clicked.connect(self._fill_drive_midpoints)
        title_row.addWidget(self._fill_midpoints_btn)

        sec.addLayout(title_row)

        self._single_phase_drive_banner = QLabel(
            "Для однієї фази пасивні приводи вимкнено за замовчуванням."
            "За потреби ви можете увімкнути їх вручну.",
            parent,
        )
        self._single_phase_drive_banner.setObjectName("InfoBanner")
        self._single_phase_drive_banner.setWordWrap(True)
        self._single_phase_drive_banner.hide()
        sec.addWidget(self._single_phase_drive_banner)

        grid = QGridLayout()
        grid.setHorizontalSpacing(5)
        grid.setVerticalSpacing(10)

        self._toggle_d1 = ToggleSwitch(True, parent)
        self._toggle_d2 = ToggleSwitch(True, parent)
        self._toggle_d1.toggled.connect(lambda: self._sync_drive_enabled_state(1))
        self._toggle_d2.toggled.connect(lambda: self._sync_drive_enabled_state(2))

        for col_start, toggle, text in (
            (1, self._toggle_d1, "Шарнір O₁"),
            (6, self._toggle_d2, "Шарнір O₂"),
        ):
            hdr = QHBoxLayout()
            hdr.setSpacing(8)
            hdr.addStretch(1)
            hdr.addWidget(toggle)
            t_lbl = QLabel(text, parent)
            t_lbl.setObjectName("TealHeader")
            hdr.addWidget(t_lbl)
            hdr.addStretch(1)
            grid.addLayout(hdr, 0, col_start, 1, 4)

        grid.addWidget(_h_rule(parent), 1, 0, 1, 10)

        self._drive_checks: dict[str, StyledCheckBox] = {}
        self._drive_inputs: dict[str, UnitNumberInput] = {}
        self._drive_bounds_labels: dict[str, QLabel] = {}

        rows_spec = [
            ("Н·м/рад", "c₁", "c1", "c₂", "c2"),
            ("рад", "θ₁", "theta1", "θ₂", "theta2"),
            ("Н·м·с/рад", "k₁", "k1", "k₂", "k2"),
        ]

        row_idx = 2
        for idx, (unit, sym1, key1, sym2, key2) in enumerate(rows_spec):
            if idx > 0:
                grid.addWidget(_h_rule(parent), row_idx, 0, 1, 10)
                row_idx += 1

            u_lbl = QLabel(unit, parent)
            u_lbl.setStyleSheet("font-size: 13px; color: #62636C;")
            grid.addWidget(u_lbl, row_idx, 0)
            
            if idx == 1:
                self._theta_unit_lbl = u_lbl

            for base_col, sym, key in ((1, sym1, key1), (6, sym2, key2)):
                chk = StyledCheckBox("", parent=parent)
                chk.setChecked(True)
                self._drive_checks[key] = chk
                grid.addWidget(chk, row_idx, base_col)

                p_lbl = QLabel(sym, parent)
                p_lbl.setObjectName("TealParam")
                grid.addWidget(p_lbl, row_idx, base_col + 1)

                inp = UnitNumberInput("", "", parent=parent)
                inp.setMinimumWidth(74)
                self._drive_inputs[key] = inp
                grid.addWidget(inp, row_idx, base_col + 2)

                b_lbl = QLabel("[—; —]", parent)
                b_lbl.setStyleSheet("font-size: 13px; color: #62636C;")
                self._drive_bounds_labels[key] = b_lbl
                grid.addWidget(b_lbl, row_idx, base_col + 3)

            row_idx += 1

        grid.addWidget(_v_rule(parent), 0, 5, row_idx, 1)
        grid.setColumnMinimumWidth(0, 66)
        grid.setColumnStretch(3, 1)
        grid.setColumnStretch(8, 1)
        sec.addLayout(grid)

        # Легенда під таблицею приводів
        # Візуально відокремлена плашка-підказка (неінтерактивна)
        legend_box = QFrame(parent)
        legend_box.setObjectName("LegendBox")
        legend = QHBoxLayout(legend_box)
        legend.setContentsMargins(10, 6, 10, 6)
        legend.setSpacing(10)

        leg_title = QLabel("Позначення:", legend_box)
        leg_title.setStyleSheet("font-size: 12px; font-weight: 600; color: #80828D; background: transparent;")
        legend.addWidget(leg_title)

        leg_chk_on = StyledCheckBox("оптимізувати", text_color=GREY["solid2"], parent=legend_box)
        leg_chk_on.setChecked(True)
        leg_chk_on.setStyleSheet("font-size: 12px;")
        leg_chk_on.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        leg_chk_on.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        leg_chk_off = StyledCheckBox("зафіксувати", text_color=GREY["solid2"], parent=legend_box)
        leg_chk_off.setChecked(False)
        leg_chk_off.setStyleSheet("font-size: 12px;")
        leg_chk_off.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        leg_chk_off.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        leg_toggle = ToggleSwitch(True, legend_box)
        leg_toggle.setFixedSize(30, 17)
        leg_toggle.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        leg_toggle.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        leg_toggle_lbl = QLabel("є привід", legend_box)
        leg_toggle_lbl.setStyleSheet("color: #80828D; font-size: 12px; background: transparent;")

        legend.addWidget(leg_chk_on)
        legend.addWidget(leg_chk_off)
        legend.addWidget(leg_toggle)
        legend.addWidget(leg_toggle_lbl)
        legend.addStretch(1)
        sec.addWidget(legend_box)

        sec.addSpacing(4)
        self._compare_drives_chk = StyledCheckBox(
            "Порівняти з оптимізацією без пасивних приводів",
            parent=parent,
        )
        self._compare_drives_chk.setChecked(False)
        sec.addWidget(self._compare_drives_chk)
        
        return sec

    def _build_advanced_section(self, parent: QWidget) -> CollapsibleSection:
        section = CollapsibleSection("Додаткові налаштування", self.assets_dir, expanded=False, parent=parent)
        content = section.content
        lay = section.content_layout

        # Основні параметри чисельного розрахунку (зі значеннями за замовчуванням)
        row1 = QHBoxLayout()
        row1.setSpacing(10)

        self._num_points_input = IntInput(min_val=20, max_val=2000, placeholder="200", parent=content)
        self._num_points_input.set_int_value(200)

        self._max_iter_input = IntInput(min_val=10, max_val=5000, placeholder="200", parent=content)
        self._max_iter_input.set_int_value(200)

        self._tol_input = UnitNumberInput("", "1e-4", parent=content)
        self._tol_input.set_text("1e-4")

        for cap_text, widget in (
            ("Точок дискретизації", self._num_points_input),
            ("Максимум ітерацій", self._max_iter_input),
            ("tol — точність", self._tol_input),
        ):
            col = QVBoxLayout()
            col.setSpacing(6)
            c_lbl = QLabel(cap_text, content)
            c_lbl.setObjectName("FieldLabel")
            col.addWidget(c_lbl)
            col.addWidget(widget)
            row1.addLayout(col, 1)
        lay.addLayout(row1)

        scale_col = QVBoxLayout()
        scale_col.setSpacing(6)
        scale_lbl = QLabel("Масштабування гармонік", content)
        scale_lbl.setObjectName("FieldLabel")
        scale_col.addWidget(scale_lbl)

        self._harmonic_scaling_combo = CleanComboBox(self.assets_dir, content)
        for key in VALID_HARMONIC_SCALINGS:
            self._harmonic_scaling_combo.addItem(HARMONIC_SCALING_LABELS[key], key)
        self._harmonic_scaling_combo.setToolTip(
            "Зменшує крок оптимізатора для вищих гармонік (1/k або 1/k²), "
            "вирівнюючи чутливість швидкостей і прискорень при великих n."
        )
        scale_col.addWidget(self._harmonic_scaling_combo)
        lay.addLayout(scale_col)

        # Мультистарт
        ms_title = QLabel("Мультистарт (вихід із локальних мінімумів)", content)
        ms_title.setObjectName("TealHeader")
        lay.addWidget(ms_title)

        row_ms = QHBoxLayout()
        row_ms.setSpacing(10)

        self._restarts_input = IntInput(min_val=0, max_val=50, placeholder="0", parent=content)
        self._restarts_input.set_int_value(0)
        self._restarts_input.valueChanged.connect(self._sync_multistart_fields)

        self._seed_input = IntInput(min_val=0, max_val=2147483647, placeholder="авто", parent=content)
        self._start_scale_input = UnitNumberInput("рад", "0.1", parent=content)
        self._start_scale_input.set_value(0.1)
        self._start_scale_input.setToolTip(
            "Стандартне відхилення σ для генерації випадкових стартових гармонік (для k-ї гармоніки ділиться на k)."
        )

        for cap_text, widget in (
            ("Випадкових стартів", self._restarts_input),
            ("Seed (ціле ≥ 0)", self._seed_input),
            ("Розкид старту σ", self._start_scale_input),
        ):
            col = QVBoxLayout()
            col.setSpacing(6)
            c_lbl = QLabel(cap_text, content)
            c_lbl.setObjectName("FieldLabel")
            col.addWidget(c_lbl)
            col.addWidget(widget)
            row_ms.addLayout(col, 1)
        lay.addLayout(row_ms)
        ms_note = QLabel(
            "Розкид старту σ задає амплітуду випадкового відхилення стартових гармонік "
            "(для k-ї гармоніки зменшується в k разів, щоб траєкторія лишалася плавною).",
            content,
        )
        ms_note.setObjectName("SubText")
        ms_note.setWordWrap(True)
        lay.addWidget(ms_note)

        # Обмеження на рух (необов'язкові, порожні за замовчуванням)
        lim_title = QLabel("Обмеження на рух (необов'язкові)", content)
        lim_title.setObjectName("TealHeader")
        lay.addWidget(lim_title)

        lim_grid = QGridLayout()
        lim_grid.setHorizontalSpacing(10)
        lim_grid.setVerticalSpacing(10)

        self._lim_a1 = RangeInput("°", "мін", "макс", parent=content)
        self._lim_a2 = RangeInput("°", "мін", "макс", parent=content)
        self._lim_da1 = UnitNumberInput("рад/с", "без обмежень", parent=content)
        self._lim_da2 = UnitNumberInput("рад/с", "без обмежень", parent=content)
        self._lim_u1 = UnitNumberInput("Н·м", "без обмежень", parent=content)
        self._lim_u2 = UnitNumberInput("Н·м", "без обмежень", parent=content)

        lim_items: list[tuple[int, int, str, QWidget]] = [
            (0, 0, "Діапазон α₁", self._lim_a1),
            (0, 1, "Діапазон α₂", self._lim_a2),
            (1, 0, "Макс. швидкість |α̇₁|", self._lim_da1),
            (1, 1, "Макс. швидкість |α̇₂|", self._lim_da2),
            (2, 0, "Макс. момент |u₁|", self._lim_u1),
            (2, 1, "Макс. момент |u₂|", self._lim_u2),
        ]
        for r_i, c_i, caption, widget in lim_items:
            cell = QVBoxLayout()
            cell.setSpacing(5)
            c_lbl = DotAlphaLabel(caption, content) if "\u0307" in caption else QLabel(caption, content)
            c_lbl.setObjectName("FieldLabel")
            cell.addWidget(c_lbl)
            cell.addWidget(widget)
            lim_grid.addLayout(cell, r_i, c_i)
            lim_grid.setColumnStretch(c_i, 1)
        lay.addLayout(lim_grid)

        return section

    # ------------------------------------------------------------------
    # Права панель: вкладки ("Результати", "Графіки αᵢ, uᵢ", "Кінограми")
    # ------------------------------------------------------------------
    def _build_right_panel(self) -> QFrame:
        card = QFrame(self)
        card.setObjectName("RightPanelCard")
        card.setMinimumWidth(450)

        layout = QVBoxLayout(card)
        layout.setContentsMargins(0, 0, 0, 10)
        layout.setSpacing(0)

        header = QFrame(card)
        header.setObjectName("PanelHeader")
        header.setFixedHeight(58)
        h_layout = QHBoxLayout(header)
        h_layout.setContentsMargins(16, 10, 16, 10)
        h_layout.setSpacing(6)

        self._tab_buttons: dict[str, QPushButton] = {}
        for key, label in (
            ("results", "Результати"),
            ("plots", "Графіки αᵢ, uᵢ"),
            ("kinograms", "Кінограми"),
        ):
            btn = QPushButton(label, header)
            btn.setObjectName("ResultTab")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setFixedHeight(36)
            btn.clicked.connect(lambda _checked=False, k=key: self._set_right_tab(k))
            self._tab_buttons[key] = btn
            h_layout.addWidget(btn)

        h_layout.addStretch(1)

        self._to_research_btn = QPushButton(header)
        self._to_research_btn.setObjectName("IconButton")
        self._to_research_btn.setFixedSize(40, 38)
        self._to_research_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._to_research_btn.setIcon(
            load_icon(self.assets_dir, "bar-chart.svg", 17, TEAL["links"])
        )
        self._to_research_btn.setIconSize(icon_size(17))
        self._to_research_btn.setToolTip(
            'Перенести поточну задачу у вкладку "Дослідження"'
        )
        self._to_research_btn.clicked.connect(self.openInResearchRequested.emit)
        h_layout.addWidget(self._to_research_btn)

        self._export_btn = QPushButton(header)
        
        self._export_btn.setObjectName("IconButton")
        self._export_btn.setFixedSize(40, 38)
        self._export_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._export_btn.setIcon(load_icon(self.assets_dir, "download.svg", 17, TEAL["links"]))
        self._export_btn.setIconSize(icon_size(17))
        self._export_btn.setToolTip("Експорт результатів (TXT, JSON, PNG)")
        self._export_btn.setEnabled(False)
        self._export_btn.clicked.connect(self._on_export_clicked)
        h_layout.addWidget(self._export_btn)

        layout.addWidget(header)

        self._right_outer_stack = QStackedWidget(card)

        empty_widget = QWidget()
        e_layout = QVBoxLayout(empty_widget)
        e_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        e_lbl = QLabel("Запустіть оптимізацію, щоб побачити результати.", empty_widget)
        e_lbl.setStyleSheet("font-size: 16px; color: #62636C;")
        e_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        e_layout.addWidget(e_lbl)
        self._right_outer_stack.addWidget(empty_widget)

        results_page = QWidget()
        rp_layout = QVBoxLayout(results_page)
        rp_layout.setContentsMargins(0, 0, 0, 0)
        rp_layout.setSpacing(0)

        self._stale_banner = self._build_stale_banner(results_page)
        self._stale_banner.hide()
        stale_wrap = QWidget(results_page)
        stale_wrap_lay = QVBoxLayout(stale_wrap)
        stale_wrap_lay.setContentsMargins(16, 12, 16, 0)
        stale_wrap_lay.setSpacing(0)
        stale_wrap_lay.addWidget(self._stale_banner)
        self._stale_banner_wrap = stale_wrap
        self._stale_banner_wrap.hide()
        rp_layout.addWidget(self._stale_banner_wrap)

        self._tabs_stack = QStackedWidget(results_page)

        self._results_scroll = QScrollArea()
        self._results_scroll.setWidgetResizable(True)
        self._results_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._results_container = QWidget()
        self._results_container.setMinimumWidth(0)
        self._results_layout = QVBoxLayout(self._results_container)
        self._results_layout.setContentsMargins(24, 22, 24, 28)
        self._results_layout.setSpacing(18)
        self._results_scroll.setWidget(self._results_container)
        self._tabs_stack.addWidget(self._results_scroll)

        # Вкладка 2: Графіки αᵢ(t), α̇ᵢ(t), uᵢ(t)
        self._plots_scroll = QScrollArea()
        self._plots_scroll.setWidgetResizable(True)
        self._plots_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._plots_container = QWidget()
        self._plots_container.setMinimumWidth(0)
        self._plots_layout = QVBoxLayout(self._plots_container)
        self._plots_layout.setContentsMargins(20, 20, 20, 28)
        self._plots_layout.setSpacing(18)
        self._plots_scroll.setWidget(self._plots_container)
        self._tabs_stack.addWidget(self._plots_scroll)

        # Вкладка 3: Кінограми + перемикач кроку за часом
        self._kinograms_tab = QWidget()
        kino_outer = QVBoxLayout(self._kinograms_tab)
        kino_outer.setContentsMargins(0, 0, 0, 0)
        kino_outer.setSpacing(0)

        kino_bar = QFrame(self._kinograms_tab)
        kino_bar.setStyleSheet("QFrame { background: #FCFCFD; border-bottom: 1px solid #E0E1E6; }")
        kb_lay = QHBoxLayout(kino_bar)
        kb_lay.setContentsMargins(20, 10, 20, 10)
        kb_lay.setSpacing(12)

        step_lbl = QLabel("Крок за часом Δt:", kino_bar)
        step_lbl.setObjectName("FieldLabel")
        step_lbl.setStyleSheet("border: none; background: transparent;")
        kb_lay.addWidget(step_lbl)

        self._kino_step_seg = SegmentedControl(
            [("0.25", "0.25 с"), ("0.5", "0.5 с"), ("1", "1 с")],
            parent=kino_bar,
        )
        self._kino_step_seg.setFixedWidth(240)
        self._kino_step_seg.set_current("0.5", emit=False)
        self._kino_step_seg.changed.connect(self._on_kinogram_step_changed)
        kb_lay.addWidget(self._kino_step_seg)
        kb_lay.addStretch(1)
        kino_outer.addWidget(kino_bar)

        self._kinograms_scroll = QScrollArea(self._kinograms_tab)
        self._kinograms_scroll.setWidgetResizable(True)
        self._kinograms_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._kinograms_container = QWidget()
        self._kinograms_container.setMinimumWidth(0)
        self._kinograms_layout = QVBoxLayout(self._kinograms_container)
        self._kinograms_layout.setContentsMargins(20, 18, 20, 28)
        self._kinograms_layout.setSpacing(18)
        self._kinograms_scroll.setWidget(self._kinograms_container)
        kino_outer.addWidget(self._kinograms_scroll, 1)

        self._tabs_stack.addWidget(self._kinograms_tab)

        rp_layout.addWidget(self._tabs_stack, 1)
        self._right_outer_stack.addWidget(results_page)
        layout.addWidget(self._right_outer_stack, 1)

        self._set_right_tab("results")
        self._right_outer_stack.setCurrentIndex(0)
        return card

    def _set_right_tab(self, key: str) -> None:
        idx_map = {"results": 0, "plots": 1, "kinograms": 2}
        if key not in idx_map:
            return
        self._tabs_stack.setCurrentIndex(idx_map[key])
        for tab_key, btn in self._tab_buttons.items():
            btn.setProperty("active", tab_key == key)
            btn.style().unpolish(btn)
            btn.style().polish(btn)
    def _build_stale_banner(self, parent: QWidget) -> QFrame:
        banner = QFrame(parent)
        banner.setStyleSheet(
            "QFrame {"
            "  background-color: #FFF1E6;"
            "  border: 1.5px solid #F0A87A;"
            "  border-radius: 10px;"
            "}"
        )
        lay = QHBoxLayout(banner)
        lay.setContentsMargins(16, 10, 14, 10)
        lay.setSpacing(14)

        lbl = QLabel(
            "<b>Вхідні дані змінено.</b> Результати відповідають попередньому запуску.",
            banner,
        )
        lbl.setWordWrap(True)
        lbl.setStyleSheet("font-size: 14px; color: #1E1F24; background: transparent; border: none;")
        lay.addWidget(lbl, 1)

        self._stale_run_btn = QPushButton("Оптимізувати", banner)
        self._stale_run_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._stale_run_btn.setFixedHeight(36)
        self._stale_run_btn.setStyleSheet(
            f"QPushButton {{"
            f"  background-color: #FFFFFF;"
            f"  color: {TEAL['text']};"
            f"  border: 1.5px solid {TEAL['borders3']};"
            f"  border-radius: 8px;"
            f"  padding: 0 16px;"
            f"  font-size: 14px;"
            f"  font-weight: 600;"
            f"}}"
            f"QPushButton:hover {{ background-color: {TEAL['interactive1']}; }}"
        )
        self._stale_run_btn.ensurePolished()
        self._stale_run_btn.setFixedWidth(self._stale_run_btn.sizeHint().width())
        self._stale_run_btn.clicked.connect(self._on_optimize_clicked)
        lay.addWidget(self._stale_run_btn)
        return banner

    def _connect_stale_signals(self) -> None:
        for w in self._left_panel.findChildren(QLineEdit):
            w.textChanged.connect(self._mark_results_stale)
        for w in self._left_panel.findChildren(CleanComboBox):
            w.currentIndexChanged.connect(self._mark_results_stale)
        for w in self._left_panel.findChildren(SegmentedControl):
            w.changed.connect(self._mark_results_stale)
        for w in self._left_panel.findChildren(StyledCheckBox):
            w.toggled.connect(self._mark_results_stale)
        for w in self._left_panel.findChildren(StyledRadioButton):
            w.toggled.connect(self._mark_results_stale)
        for w in self._left_panel.findChildren(ToggleSwitch):
            w.toggled.connect(self._mark_results_stale)
        for w in self._left_panel.findChildren(QTableWidget):
            w.itemChanged.connect(self._mark_results_stale)

    def _mark_results_stale(self, *_args: object) -> None:
        if self._suppress_stale or self._last_payload is None:
            return
        self._stale_banner.show()
        self._stale_banner_wrap.show()

    # ------------------------------------------------------------------
    # Синхронізація списку маніпуляторів та стану UI
    # ------------------------------------------------------------------
    def set_angle_unit(self, unit: str) -> None:
        new_unit = normalize_angle_unit(unit)
        old_unit = self._angle_unit
        self._angle_unit = new_unit

        a_sym = angle_symbol(new_unit)
        v_sym = velocity_symbol(new_unit)

        self._alpha1_input.set_unit(a_sym)
        self._alpha2_input.set_unit(a_sym)
        self._theta_unit_lbl.setText(a_sym)
        self._lim_a1.set_unit(a_sym)
        self._lim_a2.set_unit(a_sym)
        self._lim_da1.set_unit(v_sym)
        self._lim_da2.set_unit(v_sym)

        if old_unit != new_unit:
            self._suppress_stale = True
            try:
                for rng in (self._alpha1_input, self._alpha2_input, self._lim_a1, self._lim_a2):
                    lo, hi = rng.values()
                    new_lo = round_angle_for_input(convert_angle(lo, old_unit, new_unit), new_unit) if lo is not None else None
                    new_hi = round_angle_for_input(convert_angle(hi, old_unit, new_unit), new_unit) if hi is not None else None
                    rng.set_values(new_lo, new_hi)

                for inp in (
                    self._drive_inputs["theta1"],
                    self._drive_inputs["theta2"],
                    self._lim_da1,
                    self._lim_da2,
                ):
                    val = inp.value()
                    if val is not None:
                        inp.set_value(round_angle_for_input(convert_angle(val, old_unit, new_unit), new_unit))
            finally:
                self._suppress_stale = False

        self._update_drive_bounds_display(self._current_record)

        if self._last_payload is not None and old_unit != new_unit:
            self._update_results_angle_unit()
            if self._angles_card is not None:
                fn, _ = build_angles_card_figure(
                    self._last_payload,
                    self._angles_variant,
                    fig=self._angles_card.figure,
                    angle_unit=self._angle_unit,
                )
                stem = self._default_export_stem(self._last_payload)
                self._angles_card.redraw(default_filename=f"{stem}_{fn}")
                
    def refresh_manipulators(self) -> None:
        self._suppress_stale = True
        try:
            prev_id = self._current_record.id if self._current_record is not None else None
            self._records = self.db.list_all()

            self._manip_combo.blockSignals(True)
            self._manip_combo.clear()
            for rec in self._records:
                self._manip_combo.addItem(rec.name, rec.id)
            self._manip_combo.blockSignals(False)

            has_items = len(self._records) > 0
            self._manip_combo.setVisible(has_items)
            self._manip_specs_lbl.setVisible(has_items)
            self._no_manip_banner.setVisible(not has_items)
            self._run_btn.setEnabled(has_items)

            if not has_items:
                self._current_record = None
                self._update_drive_bounds_display(None)
                return

            target_index = 0
            if prev_id is not None:
                for idx, rec in enumerate(self._records):
                    if rec.id == prev_id:
                        target_index = idx
                        break

            self._manip_combo.setCurrentIndex(target_index)
            self._on_manipulator_selected(target_index)
        finally:
            self._suppress_stale = False

        if self._last_payload is not None and (
            self._current_record is None
            or self._current_record.id != self._last_payload.manipulator_record.id
        ):
            self._stale_banner.show()
            self._stale_banner_wrap.show()
            
    def _on_manipulator_selected(self, index: int) -> None:
        if index < 0 or index >= len(self._records):
            self._current_record = None
            return
        rec = self._records[index]
        self._current_record = rec

        self._manip_specs_lbl.setText(
            f"D = {format_clean_float(rec.diameter_outer)} м; "
            f"d = {format_clean_float(rec.diameter_inner)} м; "
            f"l₁ = {format_clean_float(rec.link_1_length)} м; "
            f"l₂ = {format_clean_float(rec.link_2_length)} м; "
            f"ρ = {format_clean_float(rec.material_density)} кг/м³."
        )
        self._update_drive_bounds_display(rec)

    def _update_drive_bounds_display(self, rec: Optional[ManipulatorRecord]) -> None:
        if rec is None:
            for lbl in self._drive_bounds_labels.values():
                lbl.setText("[—; —]")
            self._sync_fill_midpoints_button()
            return

        bounds_map = {
            "c1": (rec.c1_min, rec.c1_max),
            "theta1": (rec.theta1_min, rec.theta1_max),
            "k1": (rec.k1_min, rec.k1_max),
            "c2": (rec.c2_min, rec.c2_max),
            "theta2": (rec.theta2_min, rec.theta2_max),
            "k2": (rec.k2_min, rec.k2_max),
        }
        for key, (lo, hi) in bounds_map.items():
            if key.startswith("theta"):
                lo_s = format_angle_value(lo, self._angle_unit, decimals_deg=1, decimals_rad=2)
                hi_s = format_angle_value(hi, self._angle_unit, decimals_deg=1, decimals_rad=2)
                self._drive_bounds_labels[key].setText(f"[{lo_s}; {hi_s}]")
            else:
                self._drive_bounds_labels[key].setText(
                    f"[{format_clean_float(lo, 3)}; {format_clean_float(hi, 3)}]"
                )
        self._sync_fill_midpoints_button()

    def _on_mode_changed(self, mode: str) -> None:
        self._apply_mode_ui(mode, auto_toggle_drives=True)
        self._update_z_ui()

    def _apply_mode_ui(self, mode: str, auto_toggle_drives: bool) -> None:
        is_cycle = mode == "cycle"
        is_p1 = mode == "phase1"
        is_p2 = mode == "phase2"

        self._t1_input.setEnabled(is_cycle or is_p1)
        self._t2_input.setEnabled(is_cycle or is_p2)
        self._mass_input.setEnabled(is_cycle or is_p1)
        self._phase2_angle_hint.setVisible(is_p2)
        self._single_phase_drive_banner.setVisible(not is_cycle)

        if auto_toggle_drives:
            self._toggle_d1.setChecked(is_cycle)
            self._toggle_d2.setChecked(is_cycle)
        self._sync_drive_enabled_state(1)
        self._sync_drive_enabled_state(2)

    def _sync_drive_enabled_state(self, joint: int) -> None:
        enabled = self._toggle_d1.isChecked() if joint == 1 else self._toggle_d2.isChecked()
        keys = ("c1", "theta1", "k1") if joint == 1 else ("c2", "theta2", "k2")
        eval_only = self._is_eval_only()
        for key in keys:
            self._drive_checks[key].setEnabled(enabled and not eval_only)
            self._drive_inputs[key].setEnabled(enabled)
            if not enabled:
                self._drive_inputs[key].set_invalid(False)
        any_drive = self._toggle_d1.isChecked() or self._toggle_d2.isChecked()
        self._compare_drives_chk.setEnabled(any_drive)
        if not any_drive:
            self._compare_drives_chk.setChecked(False)
        self._sync_fill_midpoints_button()
    
    def _sync_fill_midpoints_button(self) -> None:
        any_drive = self._toggle_d1.isChecked() or self._toggle_d2.isChecked()
        self._fill_midpoints_btn.setEnabled(
            self._current_record is not None and any_drive
        )

    def _fill_drive_midpoints(self) -> None:
        rec = self._current_record
        if rec is None:
            return

        joint_specs = (
            (
                self._toggle_d1.isChecked(),
                (
                    ("c1", rec.c1_min, rec.c1_max),
                    ("theta1", rec.theta1_min, rec.theta1_max),
                    ("k1", rec.k1_min, rec.k1_max),
                ),
            ),
            (
                self._toggle_d2.isChecked(),
                (
                    ("c2", rec.c2_min, rec.c2_max),
                    ("theta2", rec.theta2_min, rec.theta2_max),
                    ("k2", rec.k2_min, rec.k2_max),
                ),
            ),
        )

        for enabled, items in joint_specs:
            if not enabled:
                continue
            for key, lo, hi in items:
                mid = (lo + hi) / 2.0
                if key.startswith("theta"):
                    mid = round_angle_for_input(rad_to_display(mid, self._angle_unit), self._angle_unit)
                else:
                    mid = round(mid, 4)
                self._drive_inputs[key].set_value(mid)
                self._drive_inputs[key].set_invalid(False)

    def _sync_multistart_fields(self) -> None:
        if self._is_eval_only():
            self._seed_input.setEnabled(False)
            self._start_scale_input.setEnabled(False)
            self._seed_input.set_invalid(False)
            self._start_scale_input.set_invalid(False)
            return
        restarts = self._restarts_input.int_value()
        active = restarts is not None and restarts > 0
        self._seed_input.setEnabled(active)
        self._start_scale_input.setEnabled(active)
        if not active:
            self._seed_input.set_invalid(False)
            self._start_scale_input.set_invalid(False)

    def _active_phase_indices(self) -> list[int]:
        mode = self._mode_seg.current_key()
        if mode == "phase1":
            return [1]
        if mode == "phase2":
            return [2]
        return [1, 2]
    
    def _is_eval_only(self) -> bool:
        return self._calc_mode_seg.current_key() == "evaluate"

    def _on_calc_mode_changed(self, mode: str) -> None:
        self._apply_eval_only_ui(mode == "evaluate")

    def _apply_eval_only_ui(self, eval_only: bool) -> None:
        btn_text = "Обчислити" if eval_only else "Оптимізувати"
        self._run_btn.setText(btn_text)
        if hasattr(self, "_stale_run_btn"):
            self._stale_run_btn.setText(btn_text)

        self._method_combo.setVisible(not eval_only)
        self._eval_hdr_lbl.setVisible(eval_only)

        self._z_start_cap.setText(
            "Коефіцієнти тригонометричного ряду"
            if eval_only
            else "Стартові коефіцієнти тригонометричного ряду"
        )
        self._z_radio_warm.setEnabled(not eval_only)
        if eval_only and self._z_radio_warm.isChecked():
            self._z_radio_zero.setChecked(True)

        self._max_iter_input.setEnabled(not eval_only)
        self._tol_input.setEnabled(not eval_only)
        self._harmonic_scaling_combo.setEnabled(not eval_only)
        self._restarts_input.setEnabled(not eval_only)
        if eval_only:
            self._max_iter_input.set_invalid(False)
            self._tol_input.set_invalid(False)
            self._restarts_input.set_invalid(False)

        self._sync_multistart_fields()
        self._sync_drive_enabled_state(1)
        self._sync_drive_enabled_state(2)
        self._update_z_ui()

    def _update_z_ui(self) -> None:
        mode = self._mode_seg.current_key()
        mult = 8 if mode == "cycle" else 4
        n = self._n_input.int_value()
        if n is None:
            self._z_size_lbl.setText(f"розмір z = {mult}n")
        elif n == 0:
            self._z_size_lbl.setText("розмір z = 0 (кубічний поліном)")
        else:
            self._z_size_lbl.setText(f"розмір z = {mult}n = {mult * n}")

        warm = self._z_radio_warm.isChecked() and not self._is_eval_only()
        self._warm_z_hint.setVisible(warm)
        if warm:
            if n is not None and n >= 2:
                self._warm_z_hint.setText(
                    f"Послідовно виконає кроки n = 1 … {n} із тією самою точністю tol, "
                    "передаючи знайдений розв'язок на наступний крок (нові гармоніки = 0)."
                )
            else:
                self._warm_z_hint.setText(
                    "Для послідовного уточнення потрібне n ≥ 2 (при n = 1 розрахунок стартує з z̃ = 0)."
                )

        manual = self._z_radio_manual.isChecked()
        self._manual_z_wrap.setVisible(manual)
        if manual:
            self._rebuild_manual_z_tables(n, mode)
                 
    def _fill_phase_table(self, phase_num: int, table: QTableWidget, n: int) -> None:
        table.blockSignals(True)
        table.setRowCount(n)
        for row_idx in range(n):
            k = row_idx + 1
            k_item = QTableWidgetItem(str(k))
            k_item.setFlags(Qt.ItemFlag.ItemIsEnabled)
            k_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            k_item.setForeground(Qt.GlobalColor.darkCyan)
            table.setItem(row_idx, 0, k_item)

            for col in range(1, 5):
                cached = self._manual_z_cache.get((phase_num, k, col), "")
                item = QTableWidgetItem(cached)
                item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                table.setItem(row_idx, col, item)
        table.blockSignals(False)

        h_header = table.horizontalHeader()
        header_h = h_header.height() if h_header is not None else 34
        rows_h = sum(table.rowHeight(r) for r in range(table.rowCount()))
        table.setFixedHeight(min(196, header_h + rows_h + table.frameWidth() * 2))

    def _rebuild_manual_z_tables(self, n: Optional[int], mode: str) -> None:
        has_n = n is not None and n >= 1
        self._manual_z_need_n.setVisible(not has_n)
        self._manual_z_hint.setVisible(has_n)

        if not has_n:
            self._manual_z_p1_block.hide()
            self._manual_z_p2_block.hide()
            return

        assert n is not None
        show_p1 = mode in ("cycle", "phase1")
        show_p2 = mode in ("cycle", "phase2")

        self._manual_z_p1_block.setVisible(show_p1)
        self._manual_z_p2_block.setVisible(show_p2)
        self._manual_z_p2_title.setText(
            "Фаза 2 — t ∈ [T₁, T]" if mode == "cycle" else "Фаза 2 — t ∈ [0, T₂]"
        )

        if show_p1:
            self._fill_phase_table(1, self._manual_z_table_1, n)
        if show_p2:
            self._fill_phase_table(2, self._manual_z_table_2, n)

    def _on_manual_z_item_changed(self, phase_num: int, table: QTableWidget, item: QTableWidgetItem) -> None:
        if item.column() == 0:
            return
        text = item.text()
        if "," in text:
            table.blockSignals(True)
            text = text.replace(",", ".")
            item.setText(text)
            table.blockSignals(False)
        k = item.row() + 1
        self._manual_z_cache[(phase_num, k, item.column())] = text.strip()

    # ------------------------------------------------------------------
    # Зчитування та валідація форми
    # ------------------------------------------------------------------
    def _clear_validation(self) -> None:
        self._error_banner.hide()
        self._error_banner.clear()
        for w in (
            self._alpha1_input,
            self._alpha2_input,
            self._t1_input,
            self._t2_input,
            self._mass_input,
            self._n_input,
            self._num_points_input,
            self._max_iter_input,
            self._tol_input,
            self._restarts_input,
            self._seed_input,
            self._start_scale_input,
            self._lim_a1,
            self._lim_a2,
            self._lim_da1,
            self._lim_da2,
            self._lim_u1,
            self._lim_u2,
            *self._drive_inputs.values(),
        ):
            w.set_invalid(False)

    def _show_error(self, message: str) -> None:
        self._error_banner.setText(message)
        self._error_banner.show()

    def _collect_inputs(
        self,
    ) -> Optional[
        tuple[
            ManipulatorRecord,
            ExperimentSetup,
            int,
            OptimizerOptions,
            Optional[list[PhaseHarmonics]],
        ]
    ]:
        self._clear_validation()
        if self._current_record is None:
            self._show_error("Спочатку створіть і оберіть маніпулятор.")
            return None

        rec = self._current_record
        mode = self._mode_seg.current_key()
        errors: list[str] = []

        # 1. Крайові кути (градуси -> радіани)
        a1_s, a1_e = self._alpha1_input.values()
        a2_s, a2_e = self._alpha2_input.values()
        if a1_s is None or a1_e is None:
            self._alpha1_input.set_invalid(True, "Вкажіть початковий і кінцевий кут α₁.")
            errors.append("Вкажіть початковий і кінцевий кут α₁.")
        if a2_s is None or a2_e is None:
            self._alpha2_input.set_invalid(True, "Вкажіть початковий і кінцевий кут α₂.")
            errors.append("Вкажіть початковий і кінцевий кут α₂.")

        # 2. Тривалості фаз і маса вантажу
        t1_val = 1.0
        t2_val = 1.0
        mass_val = 0.0

        if mode in ("cycle", "phase1"):
            v = self._t1_input.value()
            if v is None or v <= 0:
                self._t1_input.set_invalid(True, "Тривалість T₁ має бути додатним числом.")
                errors.append("Тривалість фази 1 (T₁) має бути додатною.")
            else:
                t1_val = v

            m = self._mass_input.value()
            if m is None or m < 0:
                self._mass_input.set_invalid(True, "Маса вантажу має бути невід'ємним числом.")
                errors.append("Маса вантажу m має бути невід'ємною.")
            else:
                mass_val = m

        if mode in ("cycle", "phase2"):
            v = self._t2_input.value()
            if v is None or v <= 0:
                self._t2_input.set_invalid(True, "Тривалість T₂ має бути додатним числом.")
                errors.append("Тривалість фази 2 (T₂) має бути додатною.")
            else:
                t2_val = v

        # 3. Кількість гармонік n (при прямому розрахунку допускається n = 0)
        eval_only = self._is_eval_only()
        min_n = 0 if eval_only else 1
        n_harmonics = self._n_input.int_value()
        if n_harmonics is None or n_harmonics < min_n:
            msg_n = (
                "Кількість гармонік n має бути цілим числом ≥ 0."
                if eval_only
                else "Кількість гармонік n має бути цілим числом ≥ 1."
            )
            self._n_input.set_invalid(True, msg_n)
            errors.append(msg_n)
            n_harmonics = min_n

        # 4. Пасивні приводи (усі θ в радіанах; стартове значення має бути в [min; max])
        def read_drive(joint: int) -> Optional[PassiveDriveSetup]:
            toggle = self._toggle_d1 if joint == 1 else self._toggle_d2
            if not toggle.isChecked():
                return None
            keys = ("c1", "theta1", "k1") if joint == 1 else ("c2", "theta2", "k2")
            bounds = (
                ((rec.c1_min, rec.c1_max), (rec.theta1_min, rec.theta1_max), (rec.k1_min, rec.k1_max))
                if joint == 1
                else ((rec.c2_min, rec.c2_max), (rec.theta2_min, rec.theta2_max), (rec.k2_min, rec.k2_max))
            )
            labels = (f"c{joint}", f"θ{joint}", f"k{joint}")
            parsed: list[float] = []
            for key, (lo, hi), sym in zip(keys, bounds, labels):
                inp = self._drive_inputs[key]
                val = inp.value()
                if val is None:
                    inp.set_invalid(True, f'Введіть стартове значення для "{sym}".')
                    errors.append(f'Введіть стартове значення для "{sym}".')
                    parsed.append(lo)
                    continue

                is_theta = key.startswith("theta")
                val_si = display_to_rad(val, self._angle_unit) if is_theta else val
                # Поля вводу округлюють радіани до 4 знаків (град — до 2), тому на межі
                # можлива похибка до ~1e-4 рад (напр. π/2 → 1.5708); її підтискаємо до [lo, hi]
                bound_tol = 1e-4 if is_theta else 1e-9
                if val_si < lo - bound_tol or val_si > hi + bound_tol:
                    if is_theta:
                        lo_s = format_angle_value(lo, self._angle_unit)
                        hi_s = format_angle_value(hi, self._angle_unit)
                    else:
                        lo_s = format_clean_float(lo, 3)
                        hi_s = format_clean_float(hi, 3)
                    inp.set_invalid(True, f"Значення має бути в межах [{lo_s}; {hi_s}].")
                    errors.append(f'Стартове значення "{sym}" виходить за межі [{lo_s}; {hi_s}].')
                    parsed.append(val_si)
                else:
                    parsed.append(min(max(val_si, lo), hi))

            return rec.make_drive_setup(
                joint,
                PassiveDrive(parsed[0], parsed[1], parsed[2]),
                optimize_c=self._drive_checks[keys[0]].isChecked(),
                optimize_theta=self._drive_checks[keys[1]].isChecked(),
                optimize_k=self._drive_checks[keys[2]].isChecked(),
            )
              
        d1_setup = read_drive(1)
        d2_setup = read_drive(2)

        # 5. Ручний стартовий вектор z (із двох окремих таблиць по фазах)
        manual_harmonics: Optional[list[PhaseHarmonics]] = None
        if self._z_radio_manual.isChecked() and n_harmonics >= 1:
            manual_harmonics = []
            for p_num in self._active_phase_indices():
                table = self._manual_z_table_1 if p_num == 1 else self._manual_z_table_2
                a1 = np.zeros(n_harmonics, dtype=float)
                b1 = np.zeros(n_harmonics, dtype=float)
                a2 = np.zeros(n_harmonics, dtype=float)
                b2 = np.zeros(n_harmonics, dtype=float)
                for k_idx in range(n_harmonics):
                    for col_i, arr in ((1, a1), (2, b1), (3, a2), (4, b2)):
                        cell = table.item(k_idx, col_i)
                        raw = cell.text().strip() if cell is not None else ""
                        if not raw:
                            arr[k_idx] = 0.0
                        else:
                            num = parse_optional_float(raw)
                            if num is None:
                                errors.append(
                                    f"Некоректне число у таблиці Фази {p_num} (k = {k_idx + 1}, колонка {col_i})."
                                )
                            else:
                                arr[k_idx] = num
                manual_harmonics.append(PhaseHarmonics(a1, b1, a2, b2))
                
        # 6. Додаткові налаштування
        num_points = self._num_points_input.int_value()
        if num_points is None or num_points < 20:
            self._num_points_input.set_invalid(True, "Кількість точок має бути цілим числом ≥ 20.")
            errors.append("Кількість точок дискретизації має бути ≥ 20.")
            num_points = 200

        max_iter = self._max_iter_input.int_value()
        if max_iter is None or max_iter < 10:
            self._max_iter_input.set_invalid(True, "Максимум ітерацій має бути цілим числом ≥ 10.")
            errors.append("Максимум ітерацій має бути ≥ 10.")
            max_iter = 200

        tol_val = self._tol_input.value()
        if tol_val is None or tol_val <= 0:
            self._tol_input.set_invalid(True, "Точність tol має бути додатним числом (напр. 1e-4).")
            errors.append("Точність tol має бути додатним числом.")
            tol_val = 1e-4

        restarts = self._restarts_input.int_value()
        if restarts is None or restarts < 0:
            self._restarts_input.set_invalid(True, "Кількість випадкових стартів має бути ≥ 0.")
            errors.append("Кількість випадкових стартів має бути ≥ 0.")
            restarts = 0

        seed_val: Optional[int] = None
        scale_val = 0.1
        if restarts > 0:
            if self._seed_input.text():
                parsed_seed = self._seed_input.int_value()
                if parsed_seed is None or parsed_seed < 0:
                    self._seed_input.set_invalid(True, "Seed має бути цілим невід'ємним числом або порожнім.")
                    errors.append("Seed має бути цілим невід'ємним числом.")
                else:
                    seed_val = parsed_seed

            sv = self._start_scale_input.value()
            if sv is None or sv <= 0:
                self._start_scale_input.set_invalid(True, "Розкид старту σ має бути додатним числом.")
                errors.append("Розкид старту σ має бути додатним числом.")
            else:
                scale_val = sv

        # 7. Обмеження на рух (TrajectoryLimits)
        def read_angle_limit(rng_inp: RangeInput, name: str) -> Optional[tuple[float, float]]:
            lo, hi = rng_inp.values()
            if lo is None and hi is None:
                return None
            if lo is None or hi is None:
                rng_inp.set_invalid(True, f"Вкажіть обидві межі для {name} або залиште обидві порожніми.")
                errors.append(f"Для обмеження {name} потрібно задати обидві межі (мін і макс).")
                return None
            if lo >= hi:
                rng_inp.set_invalid(True, f"Мінімум {name} має бути строго меншим за максимум.")
                errors.append(f"Для обмеження {name} мінімум має бути меншим за максимум.")
                return None
            return (display_to_rad(lo, self._angle_unit), display_to_rad(hi, self._angle_unit))

        def read_cap_limit(inp: UnitNumberInput, name: str) -> Optional[float]:
            if not inp.text():
                return None
            val = inp.value()
            if val is None or val <= 0:
                inp.set_invalid(True, f"Обмеження {name} має бути додатним числом.")
                errors.append(f"Обмеження {name} має бути додатним числом.")
                return None
            return val

        lim_a1 = read_angle_limit(self._lim_a1, "α₁")
        lim_a2 = read_angle_limit(self._lim_a2, "α₂")
        lim_da1 = read_cap_limit(self._lim_da1, "|α̇₁|")
        lim_da2 = read_cap_limit(self._lim_da2, "|α̇₂|")
        lim_u1 = read_cap_limit(self._lim_u1, "|u₁|")
        lim_u2 = read_cap_limit(self._lim_u2, "|u₂|")
        
        lim_da1 = display_to_rad(lim_da1, self._angle_unit) if lim_da1 is not None else None
        lim_da2 = display_to_rad(lim_da2, self._angle_unit) if lim_da2 is not None else None

        if errors:
            self._show_error(errors[0])
            return None

        assert a1_s is not None and a1_e is not None and a2_s is not None and a2_e is not None
        limits: Optional[TrajectoryLimits] = None
        if any(v is not None for v in (lim_a1, lim_a2, lim_da1, lim_da2, lim_u1, lim_u2)):
            limits = TrajectoryLimits(
                alpha_1_range=lim_a1,
                alpha_2_range=lim_a2,
                max_d_alpha_1=lim_da1,
                max_d_alpha_2=lim_da2,
                max_u_1=lim_u1,
                max_u_2=lim_u2,
            )

        angles = BoundaryAngles(
            alpha_1_start=display_to_rad(a1_s, self._angle_unit),
            alpha_1_end=display_to_rad(a1_e, self._angle_unit),
            alpha_2_start=display_to_rad(a2_s, self._angle_unit),
            alpha_2_end=display_to_rad(a2_e, self._angle_unit),
        )
        g_val = 0.0 if self._plane_radio_horiz.isChecked() else 9.81
        operation = OperationConfig(angles=angles, T_1=t1_val, T_2=t2_val, payload_mass=mass_val, g=g_val)
        setup = ExperimentSetup(
            manipulator=rec.to_manipulator_params(),
            operation=operation,
            mode=mode,
            angle_label="custom",
            drive_1=d1_setup,
            drive_2=d2_setup,
            num_points=num_points,
            limits=limits,
        )
        options = OptimizerOptions(
            epsilon=tol_val,
            max_iter=max_iter,
            restarts=restarts,
            seed=seed_val,
            start_scale=scale_val,
            method=str(self._method_combo.currentData() or "rosenbrock"),
            harmonic_scaling=str(self._harmonic_scaling_combo.currentData() or "none"),
        )
        return rec, setup, n_harmonics, options, manual_harmonics

    # ------------------------------------------------------------------
    # Запуск, зупинка та обробка завершення оптимізації
    # ------------------------------------------------------------------
    def _on_optimize_clicked(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return

        collected = self._collect_inputs()
        if collected is None:
            return
        rec, setup, n_harmonics, options, manual_harmonics = collected

        if self._is_eval_only():
            self._run_fixed_evaluation(rec, setup, n_harmonics, options, manual_harmonics)
            return

        self._run_btn.setEnabled(False)
        self._progress_dialog = ProgressDialog(self.window())
        self._worker = OptimizationWorker(
            manipulator_record=rec,
            setup=setup,
            n_harmonics=n_harmonics,
            options=options,
            method_name=self._method_combo.currentText(),
            start_harmonics_override=manual_harmonics,
            compare_without_drives=self._compare_drives_chk.isChecked(),
            warm_start=self._z_radio_warm.isChecked(),
            parent=self,
        )
        self._progress_dialog.stopRequested.connect(self._worker.request_stop)
        self._worker.completed.connect(self._on_worker_completed)
        self._worker.progress.connect(self._progress_dialog.set_status)
        self._worker.cancelled.connect(self._on_worker_cancelled)
        self._worker.failed.connect(self._on_worker_failed)

        self._progress_dialog.start()
        self._progress_dialog.show()
        worker = self._worker
        QTimer.singleShot(25, lambda: self._start_worker_if_active(worker))

    def _run_fixed_evaluation(
        self,
        rec: ManipulatorRecord,
        setup: ExperimentSetup,
        n_harmonics: int,
        options: OptimizerOptions,
        manual_harmonics: Optional[list[PhaseHarmonics]],
    ) -> None:
        try:
            phases = setup.get_phases()
            g_val = setup.get_g()
            baseline = build_baseline_result(setup)
            diag_before = compute_diagnostics(
                setup.manipulator, phases, baseline, g=g_val, num_points=setup.num_points
            )
            result = evaluate_fixed_operation(
                setup, n_harmonics=n_harmonics, harmonics_override=manual_harmonics
            )
            diag_after = compute_diagnostics(
                setup.manipulator, phases, result, g=g_val, num_points=setup.num_points
            )

            active_only_result: Optional[ExperimentResult] = None
            diag_active_only = None
            if self._compare_drives_chk.isChecked() and setup.has_drives():
                setup_no_drives = setup.without_drives()
                active_only_result = evaluate_fixed_operation(
                    setup_no_drives, n_harmonics=n_harmonics, harmonics_override=manual_harmonics
                )
                diag_active_only = compute_diagnostics(
                    setup_no_drives.manipulator,
                    phases,
                    active_only_result,
                    g=g_val,
                    num_points=setup_no_drives.num_points,
                )

            payload = OptimizationRunPayload(
                manipulator_record=rec,
                setup=setup,
                n_harmonics=n_harmonics,
                options=options,
                method_name="Розрахунок (без оптимізації)",
                baseline=baseline,
                result=result,
                diag_before=diag_before,
                diag_after=diag_after,
                active_only_result=active_only_result,
                diag_active_only=diag_active_only,
                warm_start=False,
            )
        except Exception as exc:
            self._show_error(f"Помилка розрахунку: {exc}")
            return

        self._last_payload = payload
        self._stale_banner.hide()
        self._stale_banner_wrap.hide()
        self._render_results(payload)
        self._render_plots(payload)
        self._render_kinograms(payload)
        self._right_outer_stack.setCurrentIndex(1)
        self._set_right_tab("results")
        self._export_btn.setEnabled(True)

        change_str = _fmt_change_pct(payload.baseline.optimal_energy, payload.result.optimal_energy)
        self.toastRequested.emit(
            "Розрахунок завершено",
            f"E = {_fmt_num(payload.result.optimal_energy, 2)} Дж ({change_str})",
        )

    @staticmethod
    def _round_drive_param(value: Optional[float], decimals: int = 4) -> Optional[float]:
        if value is None:
            return None
        rounded = round(float(value), decimals)
        return 0.0 if abs(rounded) < 10 ** (-decimals) else rounded

    def _apply_last_result_to_form(self) -> None:
        if self._last_payload is None:
            return
        payload = self._last_payload
        setup = payload.setup
        res = payload.result

        self._clear_validation()
        self._suppress_stale = True
        try:
            self._n_input.set_int_value(payload.n_harmonics)
            self._manual_z_cache.clear()
            phase_nums = [1] if setup.mode == "phase1" else ([2] if setup.mode == "phase2" else [1, 2])
            for p_num, harm in zip(phase_nums, res.harmonics):
                for k_idx in range(harm.n):
                    k = k_idx + 1
                    for col_i, val in (
                        (1, float(harm.a_1[k_idx])),
                        (2, float(harm.b_1[k_idx])),
                        (3, float(harm.a_2[k_idx])),
                        (4, float(harm.b_2[k_idx])),
                    ):
                        txt = f"{val:.6f}".rstrip("0").rstrip(".")
                        if txt in ("", "-0"):
                            txt = "0"
                        self._manual_z_cache[(p_num, k, col_i)] = txt

            if payload.n_harmonics > 0:
                self._z_radio_manual.setChecked(True)
            else:
                self._z_radio_zero.setChecked(True)

            for joint, d_setup, d_res in (
                (1, setup.drive_1, res.drive_1),
                (2, setup.drive_2, res.drive_2),
            ):
                toggle = self._toggle_d1 if joint == 1 else self._toggle_d2
                keys = ("c1", "theta1", "k1") if joint == 1 else ("c2", "theta2", "k2")
                if d_setup is not None and d_res is not None:
                    toggle.setChecked(True)
                    self._drive_inputs[keys[0]].set_value(self._round_drive_param(d_res.c))
                    theta_ui = round_angle_for_input(
                        rad_to_display(float(d_res.theta), self._angle_unit),
                        self._angle_unit,
                    )
                    self._drive_inputs[keys[1]].set_value(theta_ui)
                    self._drive_inputs[keys[2]].set_value(self._round_drive_param(d_res.k))
                    for k_name in keys:
                        self._drive_checks[k_name].setChecked(False)
                else:
                    toggle.setChecked(False)

            self._calc_mode_seg.set_current("evaluate", emit=False)
            self._apply_eval_only_ui(True)
        finally:
            self._suppress_stale = False

        self.toastRequested.emit(
            "Параметри підставлено у форму",
            'Змініть умови й натисніть "Обчислити".',
        )

    def _start_worker_if_active(self, worker: OptimizationWorker) -> None:
        if self._worker is worker and not worker.isRunning():
            worker.start(QThread.Priority.LowPriority)
            
    def _cleanup_worker(self) -> None:
        if self._progress_dialog is not None:
            self._progress_dialog.finish()
            self._progress_dialog.deleteLater()
            self._progress_dialog = None
        if self._worker is not None:
            self._worker.wait(1000)
            self._worker.deleteLater()
            self._worker = None
        self._run_btn.setEnabled(len(self._records) > 0)
    
    def stop_active_worker(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.request_stop()
            self._worker.wait(3000)

    def _on_worker_completed(self, payload: OptimizationRunPayload) -> None:
        self._cleanup_worker()
        self._last_payload = payload
        self._stale_banner.hide()
        self._stale_banner_wrap.hide()
        self._render_results(payload)
        self._render_plots(payload)
        self._render_kinograms(payload)
        self._right_outer_stack.setCurrentIndex(1)
        self._set_right_tab("results")
        self._export_btn.setEnabled(True)

        change_str = _fmt_change_pct(payload.baseline.optimal_energy, payload.result.optimal_energy)
        total_time = payload.result.elapsed_time + (
            payload.active_only_result.elapsed_time if payload.active_only_result is not None else 0.0
        )
        subtitle = (
            f"{_fmt_num(payload.result.optimal_energy, 2)} Дж ({change_str}) "
            f"за {_fmt_duration(total_time)}"
        )
        self.toastRequested.emit("Оптимізацію завершено", subtitle)

        violations = format_limit_violations(payload.setup.limits, payload.diag_after)
        if not payload.result.converged and violations:
            dlg = WarningRetryDialog(
                "Обмеження на рух не виконано",
                "Оптимізація завершилася, але знайдена траєкторія порушує задані обмеження. "
                "Спробуйте збільшити кількість ітерацій, додати випадкові старти або пом'якшити межі.",
                self.assets_dir,
                show_retry=True,
                parent=self,
            )
            if dlg.exec() == dlg.DialogCode.Accepted:
                self._on_optimize_clicked()
     
    def _on_worker_cancelled(self) -> None:
        self._cleanup_worker()

    def _on_worker_failed(self, error_msg: str) -> None:
        self._cleanup_worker()
        dlg = WarningRetryDialog(
            "Помилка під час оптимізації",
            error_msg,
            self.assets_dir,
            show_retry=True,
            parent=self,
        )
        if dlg.exec() == dlg.DialogCode.Accepted:
            self._on_optimize_clicked()

    # ------------------------------------------------------------------
    # Рендеринг вкладки "Результати"
    # ------------------------------------------------------------------
    def _clear_layout(self, layout: QLayout) -> None:
        while layout.count():
            item = layout.takeAt(0)
            if item is None:
                continue
            widget = item.widget()
            if widget is not None:
                widget.hide()
                widget.setParent(None)
                widget.deleteLater()
            else:
                sub_layout = item.layout()
                if sub_layout is not None:
                    self._clear_layout(sub_layout)

    def _update_results_angle_unit(self) -> None:
        if self._last_payload is None:
            return
        res = self._last_payload.result
        if self._res_theta_unit_lbl is not None:
            self._res_theta_unit_lbl.setText(angle_symbol(self._angle_unit))
        if self._res_theta1_lbl is not None:
            self._res_theta1_lbl.setText(format_angle_value(res.drive_1.theta, self._angle_unit))
        if self._res_theta2_lbl is not None:
            self._res_theta2_lbl.setText(format_angle_value(res.drive_2.theta, self._angle_unit))

    def _render_results(self, payload: OptimizationRunPayload) -> None:
        self._res_theta_unit_lbl = None
        self._res_theta1_lbl = None
        self._res_theta2_lbl = None
        self._clear_layout(self._results_layout)
        host = self._results_container
        lay = self._results_layout

        res = payload.result
        base = payload.baseline
        setup = payload.setup
        phases = setup.get_phases()

        is_eval_only = (
            res.iterations == 0 and payload.method_name.startswith("Розрахунок")
        )
        title = QLabel("Результати розрахунку" if is_eval_only else "Результати оптимізації", host)
        title.setObjectName("PageTitle")
        title.setWordWrap(True)
        lay.addWidget(title)

        if not is_eval_only:
            reuse_row = QHBoxLayout()
            reuse_row.setContentsMargins(0, 0, 0, 2)
            reuse_row.setSpacing(10)

            reuse_hint = QLabel(
                "Перенести знайдені z і приводи у форму для тестування інших умов без оптимізації.",
                host,
            )
            reuse_hint.setObjectName("SubText")
            reuse_hint.setWordWrap(True)
            reuse_row.addWidget(reuse_hint, 1)

            reuse_btn = QPushButton("Підставити у форму", host)
            reuse_btn.setObjectName("OutlineTealButton")
            reuse_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            reuse_btn.setFixedHeight(32)
            reuse_btn.setStyleSheet("font-size: 12.5px; padding: 0 12px;")
            reuse_btn.clicked.connect(self._apply_last_result_to_form)
            reuse_row.addWidget(reuse_btn)
            lay.addLayout(reuse_row)

        violations = format_limit_violations(setup.limits, payload.diag_after)
        if violations:
            warn = QLabel("Увага — порушення обмежень на рух:\n• " + "\n• ".join(violations), host)
            warn.setObjectName("ErrorBanner")
            warn.setWordWrap(True)
            lay.addWidget(warn)

        sec_e = QLabel("Витрати енергії активних приводів", host)
        sec_e.setObjectName("SectionTitle")
        sec_e.setWordWrap(True)
        lay.addWidget(sec_e)

        metric_wrap = QWidget(host)
        metric_row = QHBoxLayout(metric_wrap)
        metric_row.setContentsMargins(0, 0, 0, 0)
        metric_row.setSpacing(12)

        metric_lbl = QLabel(
            f"<span style='font-family: Poppins, Inter 18pt; font-size: 20px; font-weight: 600; color: #62636C;'>"
            f"{_fmt_num(base.optimal_energy, 2)}</span>"
            f"<span style='font-family: Poppins, Inter 18pt; font-size: 14px; font-weight: 600; color: #62636C;'>"
            f"&nbsp;Дж</span>"
            f"<span style='font-size: 18px; color: #9A9CA6;'>&nbsp;&nbsp;\u2192&nbsp;&nbsp;</span>"
            f"<span style='font-family: Poppins, Inter 18pt; font-size: 36px; font-weight: 700; color: {TEAL['links']};'>"
            f"{_fmt_num(res.optimal_energy, 2)}</span>"
            f"<span style='font-family: Poppins, Inter 18pt; font-size: 18px; font-weight: 700; color: {TEAL['links']};'>"
            f"&nbsp;Дж</span>",
            metric_wrap,
        )
        badge = QLabel(_fmt_change_pct(base.optimal_energy, res.optimal_energy), metric_wrap)
        badge.setObjectName("EnergyBadge")
        badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        badge.setFixedHeight(26)

        metric_row.addWidget(metric_lbl, 0, Qt.AlignmentFlag.AlignVCenter)
        metric_row.addWidget(badge, 0, Qt.AlignmentFlag.AlignVCenter)
        metric_row.addStretch(1)
        lay.addWidget(metric_wrap)

        time_text = _fmt_duration(res.elapsed_time)
        if payload.active_only_result is not None:
            total_time = res.elapsed_time + payload.active_only_result.elapsed_time
            time_text += f"\u00a0(разом\u00a0{_fmt_duration(total_time)})"
        
        line1_parts = [
            payload.method_name,
            time_text,
            f"n\u00a0=\u00a0{payload.n_harmonics}",
        ]
        if payload.warm_start:
            line1_parts.append("Warm\u00a0Start")
        if not is_eval_only and payload.options.harmonic_scaling != "none":
            sc_short = "1/k" if payload.options.harmonic_scaling == "inv_k" else "1/k²"
            line1_parts.append(f"масштаб\u00a0{sc_short}")
        if setup.get_g() == 0:
            line1_parts.append("горизонтальна\u00a0(g\u00a0=\u00a00)")
        if res.starts > 1:
            line1_parts.append(f"кращий\u00a0старт\u00a0{res.best_start + 1}/{res.starts}")

        if is_eval_only:
            base_note = (
                "Базове значення (зліва): при z = 0, без пасивних приводів"
                if setup.has_drives()
                else "Базове значення (зліва): при z = 0 (кубічний поліном без приводів)"
            )
            meta_text = " · ".join(line1_parts) + "\n" + base_note
        else:
            line2_parts = [
                f"Ітерацій:\u00a0{_fmt_int(res.iterations)}",
                f"Обчислень\u00a0цільової\u00a0функції:\u00a0{_fmt_int(res.func_evals)}",
            ]
            meta_text = " · ".join(line1_parts) + "\n" + " · ".join(line2_parts)

        meta_lbl = QLabel(meta_text, host)
        meta_lbl.setObjectName("SubText")
        meta_lbl.setWordWrap(True)
        lay.addWidget(meta_lbl)
        if not res.converged and not violations:
            if res.starts > 1:
                prefix = f"Найкращий старт досяг ліміту ітерацій ({payload.options.max_iter} на старт)"
            else:
                prefix = f"Оптимізація досягла ліміту ітерацій ({payload.options.max_iter})"
            iter_note = QLabel(
                f"{prefix} до виконання критерію точності tol = {payload.options.epsilon:g}. "
                "Знайдений результат збережено — за потреби його можна додатково уточнити, "
                "збільшивши максимум ітерацій або значення tol.",
                host,
            )
            iter_note.setObjectName("InfoBanner")
            iter_note.setWordWrap(True)
            lay.addWidget(iter_note)

        # Одна таблиця енергії по фазах (зі стовпцем порівняння, якщо ввімкнено галочку)
        lay.addWidget(
            _TableScrollWrap(
                self._build_energy_table(host, setup, base, res, payload.active_only_result, is_eval_only=is_eval_only),
                host,
            )
        )

        if setup.get_g() > 0.0:
            dv_total, dv_phases = compute_potential_energy_bounds(
                setup.manipulator, setup.get_phases(), g=setup.get_g()
            )
            dv_parts = [f"Межа без приводів |ΔV| = {_fmt_num(dv_total, 2)} Дж"]
            if len(dv_phases) > 1:
                dv_parts[0] += (
                    f" (фаза 1: {_fmt_num(dv_phases[0], 2)} · "
                    f"фаза 2: {_fmt_num(dv_phases[1], 2)} Дж)"
                )
            if dv_total > 1e-6:
                e_sym = "E" if is_eval_only else "E*"
                dv_parts.append(f"{e_sym} / |ΔV| = {res.optimal_energy / dv_total:.2f}")
            dv_lbl = QLabel(" · ".join(dv_parts), host)
            dv_lbl.setObjectName("SubText")
            dv_lbl.setWordWrap(True)
            dv_lbl.setToolTip(
                "Теоретична нижня межа витрат енергії без пасивних приводів і тертя "
                "(сума |ΔV| за активними фазами)."
            )
            lay.addWidget(dv_lbl)

        if payload.active_only_result is not None:
            act = payload.active_only_result
            diff_j = res.optimal_energy - act.optimal_energy
            diff_pct = _fmt_change_pct(act.optimal_energy, res.optimal_energy)
            if is_eval_only:
                cmp_text = (
                    f"Внесок пасивних приводів для цієї траєкторії: "
                    f"{_fmt_num(act.optimal_energy, 2)} → {_fmt_num(res.optimal_energy, 2)} Дж "
                    f"({diff_j:+.2f} Дж, {diff_pct})."
                )
            else:
                cmp_text = (
                    f"Внесок пасивних приводів відносно оптимізації без них: "
                    f"{_fmt_num(act.optimal_energy, 2)} → {_fmt_num(res.optimal_energy, 2)} Дж "
                    f"({diff_j:+.2f} Дж, {diff_pct}). "
                    f"Без приводів: {_fmt_duration(act.elapsed_time)}, "
                    f"ітерацій: {_fmt_int(act.iterations)}, "
                    f"обчислень цільової функції: {_fmt_int(act.func_evals)}."
                )
            cmp_banner = QLabel(cmp_text, host)
            cmp_banner.setObjectName("InfoBanner")
            cmp_banner.setWordWrap(True)
            lay.addWidget(cmp_banner)

        # Блок результатів мультистарту (якщо було більше 1 старту)
        if len(res.start_energies) > 1:
            lay.addWidget(_h_rule(host))
            ms_sec = CollapsibleSection(
                f"Мультистарт (стартів: {len(res.start_energies)})",
                self.assets_dir,
                expanded=False,
                parent=host,
            )
            ms_sec.content_layout.addWidget(
                _TableScrollWrap(self._build_multistart_table(ms_sec.content, res), ms_sec.content)
            )
            lay.addWidget(ms_sec)

        lay.addWidget(_h_rule(host))

        drives_sec = CollapsibleSection("Пасивні приводи", self.assets_dir, expanded=True, parent=host)
        drives_sec.content_layout.addWidget(
            _TableScrollWrap(self._build_result_drives_table(drives_sec.content, setup, res), drives_sec.content)
        )
        lay.addWidget(drives_sec)
        lay.addWidget(_h_rule(host))

        z_sec_title = "Заданий вектор z" if is_eval_only else "Оптимізований вектор z"
        z_sec = CollapsibleSection(z_sec_title, self.assets_dir, expanded=True, parent=host)
        if payload.n_harmonics > 0:
            z_sec.content_layout.addWidget(
                _TableScrollWrap(self._build_result_z_table(z_sec.content, setup, res), z_sec.content)
            )
        else:
            no_z_lbl = QLabel(
                "Гармоніки не використовуються (n = 0 — чистий кубічний поліном).",
                z_sec.content,
            )
            no_z_lbl.setObjectName("SubText")
            no_z_lbl.setWordWrap(True)
            z_sec.content_layout.addWidget(no_z_lbl)
        lay.addWidget(z_sec)
        lay.addWidget(_h_rule(host))

        poly_sec = CollapsibleSection(
            "Коефіцієнти кубічних поліномів", self.assets_dir, expanded=True, parent=host
        )
        poly_sub = QLabel("dⱼ – коефіцієнт при tʲ", poly_sec.content)
        poly_sub.setObjectName("SubText")
        poly_sec.content_layout.addWidget(poly_sub)
        poly_sec.content_layout.addWidget(
            _TableScrollWrap(self._build_result_poly_table(poly_sec.content, setup, phases, res), poly_sec.content)
        )
        lay.addWidget(poly_sec)

        # Дозволяємо виділяти й копіювати всі числа й тексти результатів (окрім клікабельних заголовків акордеонів)
        for lbl in host.findChildren(QLabel):
            if isinstance(lbl, _StatusDot) or isinstance(lbl.parentWidget(), QPushButton):
                continue
            if lbl.text():
                lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

        lay.addStretch(1)

    def _build_multistart_table(self, parent: QWidget, res: ExperimentResult) -> QWidget:
        box = QWidget(parent)
        grid = QGridLayout(box)
        grid.setContentsMargins(0, 4, 0, 4)
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(6)

        for col, text, align in (
            (0, "Старт", Qt.AlignmentFlag.AlignLeft),
            (1, "Тип", Qt.AlignmentFlag.AlignLeft),
            (2, "Енергія E, Дж", Qt.AlignmentFlag.AlignRight),
        ):
            lbl = QLabel(text, box)
            lbl.setStyleSheet("font-size: 13px; font-weight: 600; color: #62636C;")
            lbl.setAlignment(align)
            grid.addWidget(lbl, 0, col)

        grid.addWidget(_h_rule(box), 1, 0, 1, 3)

        for idx, energy in enumerate(res.start_energies):
            is_best = idx == res.best_start
            row_i = idx + 2
            weight = "700" if is_best else "400"
            color = TEAL["links"] if is_best else "#1E1F24"
            tag = "Детермінований" if idx == 0 else "Випадковий"
            if is_best:
                tag += " (найкращий)"

            l_num = QLabel(f"#{idx + 1}", box)
            l_num.setStyleSheet(f"font-size: 14px; font-weight: {weight}; color: {color};")
            l_type = QLabel(tag, box)
            l_type.setStyleSheet(f"font-size: 14px; font-weight: {weight}; color: {color};")
            l_val = QLabel(_fmt_num(energy, 3), box)
            l_val.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            l_val.setStyleSheet(f"font-size: 14px; font-weight: {weight}; color: {color};")

            grid.addWidget(l_num, row_i, 0)
            grid.addWidget(l_type, row_i, 1)
            grid.addWidget(l_val, row_i, 2)

        grid.setColumnStretch(1, 1)
        return box

    def _build_energy_table(
        self,
        parent: QWidget,
        setup: ExperimentSetup,
        base: ExperimentResult,
        res: ExperimentResult,
        active_only: Optional[ExperimentResult] = None,
        is_eval_only: bool = False,
    ) -> QWidget:
        box = QWidget(parent)
        grid = QGridLayout(box)
        grid.setContentsMargins(0, 6, 0, 4)
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(8)

        base_hdr = "z = 0, Дж" if is_eval_only else "До, Дж"
        res_hdr = "Розрахунок, Дж" if is_eval_only else "Після, Дж"

        has_cmp = active_only is not None
        if has_cmp:
            headers = [
                ("Фаза", Qt.AlignmentFlag.AlignLeft),
                (base_hdr, Qt.AlignmentFlag.AlignRight),
                ("Без прив., Дж", Qt.AlignmentFlag.AlignRight),
                ("З прив., Дж", Qt.AlignmentFlag.AlignRight),
                ("Зміна", Qt.AlignmentFlag.AlignRight),
            ]
        else:
            headers = [
                ("Фаза", Qt.AlignmentFlag.AlignLeft),
                (base_hdr, Qt.AlignmentFlag.AlignRight),
                (res_hdr, Qt.AlignmentFlag.AlignRight),
                ("Зміна", Qt.AlignmentFlag.AlignRight),
            ]
        ncols = len(headers)

        for col, (text, align) in enumerate(headers):
            lbl = QLabel(text, box)
            lbl.setStyleSheet("font-size: 14px; font-weight: 600; color: #62636C;")
            lbl.setAlignment(align)
            grid.addWidget(lbl, 0, col)

        grid.addWidget(_h_rule(box), 1, 0, 1, ncols)

        if setup.mode == "phase1":
            phase_meta = [("Фаза 1", f"T₁ = {format_clean_float(setup.operation.T_1)} с, з вантажем")]
        elif setup.mode == "phase2":
            phase_meta = [("Фаза 2", f"T₂ = {format_clean_float(setup.operation.T_2)} с, без вантажу")]
        else:
            phase_meta = [
                ("Фаза 1", f"T₁ = {format_clean_float(setup.operation.T_1)} с, з вантажем"),
                ("Фаза 2", f"T₂ = {format_clean_float(setup.operation.T_2)} с, без вантажу"),
            ]

        row_i = 2
        for idx, (p_title, p_desc) in enumerate(phase_meta):
            e_before = base.phase_energies[idx]
            e_after = res.phase_energies[idx]
            lbl_phase = QLabel(
                f"<b>{p_title}</b><br><span style='font-size: 12px; color: {GREY['links']};'>{p_desc}</span>",
                box,
            )
            lbl_phase.setStyleSheet("font-size: 14px;")
            grid.addWidget(lbl_phase, row_i, 0)

            cells: list[tuple[str, str]] = [(_fmt_num(e_before, 2), "font-size: 15px; color: #1E1F24;")]
            if active_only is not None:
                cells.append((_fmt_num(active_only.phase_energies[idx], 2), "font-size: 15px; color: #62636C;"))
            cells.append((_fmt_num(e_after, 2), "font-size: 15px; color: #1E1F24;"))
            cells.append((_fmt_change_pct(e_before, e_after), f"font-size: 15px; font-weight: 600; color: {TEAL['links']};"))

            for col_offset, (text, style) in enumerate(cells, start=1):
                val_lbl = QLabel(text, box)
                val_lbl.setStyleSheet(style)
                val_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                grid.addWidget(val_lbl, row_i, col_offset)
            row_i += 1

        if len(phase_meta) > 1:
            grid.addWidget(_h_rule(box), row_i, 0, 1, ncols)
            row_i += 1
            tot_lbl = QLabel("Разом", box)
            tot_lbl.setStyleSheet("font-size: 15px; font-weight: 700; color: #1E1F24;")
            grid.addWidget(tot_lbl, row_i, 0)

            tot_cells: list[tuple[str, str]] = [(_fmt_num(base.optimal_energy, 2), "#1E1F24")]
            if active_only is not None:
                tot_cells.append((_fmt_num(active_only.optimal_energy, 2), "#62636C"))
            tot_cells.append((_fmt_num(res.optimal_energy, 2), "#1E1F24"))
            tot_cells.append((_fmt_change_pct(base.optimal_energy, res.optimal_energy), TEAL["links"]))

            for col_offset, (text, color) in enumerate(tot_cells, start=1):
                val_lbl = QLabel(text, box)
                val_lbl.setStyleSheet(f"font-size: 15px; font-weight: 700; color: {color};")
                val_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                grid.addWidget(val_lbl, row_i, col_offset)

        grid.setColumnStretch(0, 1)
        return box

    def _build_result_drives_table(
        self,
        parent: QWidget,
        setup: ExperimentSetup,
        res: ExperimentResult,
    ) -> QWidget:
        box = QWidget(parent)
        v_lay = QVBoxLayout(box)
        v_lay.setContentsMargins(0, 4, 0, 0)
        v_lay.setSpacing(10)

        if not setup.has_drives():
            note = QLabel("Пасивні приводи не використовувалися у цьому запуску.", box)
            note.setObjectName("SubText")
            v_lay.addWidget(note)
            return box

        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(10)

        h1 = QLabel("Шарнір O₁", box)
        h1.setObjectName("TealHeader")
        h1.setAlignment(Qt.AlignmentFlag.AlignCenter)
        h2 = QLabel("Шарнір O₂", box)
        h2.setObjectName("TealHeader")
        h2.setAlignment(Qt.AlignmentFlag.AlignCenter)
        grid.addWidget(h1, 0, 1, 1, 3)
        grid.addWidget(h2, 0, 5, 1, 3)
        grid.addWidget(_h_rule(box), 1, 1, 1, 7)

        d1_on = setup.drive_1 is not None
        d2_on = setup.drive_2 is not None
        d1_flags = setup.drive_1.optimize_flags() if setup.drive_1 is not None else [False, False, False]
        d2_flags = setup.drive_2.optimize_flags() if setup.drive_2 is not None else [False, False, False]

        rows = [
            ("Н·м/рад", "c₁", res.drive_1.c, d1_on, d1_flags[0], "c₂", res.drive_2.c, d2_on, d2_flags[0]),
            (angle_symbol(self._angle_unit), "θ₁", res.drive_1.theta, d1_on, d1_flags[1], "θ₂", res.drive_2.theta, d2_on, d2_flags[1]),
            ("Н·м·с/рад", "k₁", res.drive_1.k, d1_on, d1_flags[2], "k₂", res.drive_2.k, d2_on, d2_flags[2]),
        ]

        r_idx = 2
        for idx, (unit, s1, v1, on1, opt1, s2, v2, on2, opt2) in enumerate(rows):
            if idx > 0:
                grid.addWidget(_h_rule(box), r_idx, 0, 1, 8)
                r_idx += 1

            u_lbl = QLabel(unit, box)
            u_lbl.setStyleSheet("font-size: 14px; color: #62636C;")
            grid.addWidget(u_lbl, r_idx, 0)
            if idx == 1:
                self._res_theta_unit_lbl = u_lbl

            for base_col, sym, val, is_on, is_opt in ((1, s1, v1, on1, opt1), (5, s2, v2, on2, opt2)):
                grid.addWidget(_StatusDot(is_opt, enabled=is_on, parent=box), r_idx, base_col)
                p_lbl = QLabel(sym, box)
                p_lbl.setObjectName("TealParam")
                grid.addWidget(p_lbl, r_idx, base_col + 1)

                if not is_on:
                    val_text = "вимк."
                elif idx == 1:
                    val_text = format_angle_value(val, self._angle_unit)
                else:
                    val_text = _fmt_num(val, 3)
                val_lbl = QLabel(val_text, box)
                val_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                color = "#1E1F24" if is_on else GREY["solid1"]
                val_lbl.setStyleSheet(f"font-size: 15px; font-weight: 500; color: {color};")
                grid.addWidget(val_lbl, r_idx, base_col + 2)
                if idx == 1 and is_on:
                    if base_col == 1:
                        self._res_theta1_lbl = val_lbl
                    else:
                        self._res_theta2_lbl = val_lbl
                        
            r_idx += 1

        grid.addWidget(_v_rule(box), 0, 4, r_idx, 1)
        grid.setColumnStretch(3, 1)
        grid.setColumnStretch(7, 1)
        v_lay.addLayout(grid)

        legend = QHBoxLayout()
        legend.setSpacing(6)
        legend.addWidget(_StatusDot(True, True, box))
        l1 = QLabel("– оптимізовано", box)
        l1.setObjectName("SubText")
        legend.addWidget(l1)
        legend.addSpacing(12)
        legend.addWidget(_StatusDot(False, True, box))
        l2 = QLabel("– зафіксовано", box)
        l2.setObjectName("SubText")
        legend.addWidget(l2)
        legend.addStretch(1)
        v_lay.addLayout(legend)
        return box

    def _phase_band_labels(self, mode: str) -> list[str]:
        if mode == "phase1":
            return ["t ∈ [0, T₁]"]
        if mode == "phase2":
            return ["t ∈ [0, T₂]"]
        return ["t ∈ [0, T₁]", "t ∈ [T₁, T]"]

    def _build_result_z_table(
        self,
        parent: QWidget,
        setup: ExperimentSetup,
        res: ExperimentResult,
    ) -> QWidget:
        box = QWidget(parent)
        grid = QGridLayout(box)
        grid.setContentsMargins(0, 4, 0, 0)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(6)

        h_l1 = QLabel("Ланка 1", box)
        h_l1.setObjectName("TealHeader")
        h_l1.setAlignment(Qt.AlignmentFlag.AlignCenter)
        h_l2 = QLabel("Ланка 2", box)
        h_l2.setObjectName("TealHeader")
        h_l2.setAlignment(Qt.AlignmentFlag.AlignCenter)
        grid.addWidget(h_l1, 0, 1, 1, 2)
        grid.addWidget(h_l2, 0, 4, 1, 2)
        grid.addWidget(_h_rule(box), 1, 0, 1, 6)

        for col, text, align in (
            (0, "k", Qt.AlignmentFlag.AlignLeft),
            (1, "aₖ", Qt.AlignmentFlag.AlignRight),
            (2, "bₖ", Qt.AlignmentFlag.AlignRight),
            (4, "aₖ", Qt.AlignmentFlag.AlignRight),
            (5, "bₖ", Qt.AlignmentFlag.AlignRight),
        ):
            lbl = QLabel(text, box)
            lbl.setStyleSheet("font-size: 14px; font-weight: 600; color: #62636C;")
            lbl.setAlignment(align)
            grid.addWidget(lbl, 2, col)

        grid.addWidget(_h_rule(box), 3, 0, 1, 6)

        row_i = 4
        band_labels = self._phase_band_labels(setup.mode)
        for p_label, harm in zip(band_labels, res.harmonics):
            band = QFrame(box)
            band.setObjectName("PhaseBand")
            b_lay = QHBoxLayout(band)
            b_lay.setContentsMargins(8, 4, 8, 4)
            b_lbl = QLabel(p_label, band)
            b_lbl.setObjectName("TealHeader")
            b_lay.addWidget(b_lbl)
            grid.addWidget(band, row_i, 0, 1, 6)
            row_i += 1

            for k_idx in range(harm.n):
                k_lbl = QLabel(str(k_idx + 1), box)
                k_lbl.setStyleSheet("font-size: 14px; color: #62636C;")
                grid.addWidget(k_lbl, row_i, 0)

                for col, val in (
                    (1, harm.a_1[k_idx]),
                    (2, harm.b_1[k_idx]),
                    (4, harm.a_2[k_idx]),
                    (5, harm.b_2[k_idx]),
                ):
                    v_lbl = QLabel(_fmt_num(val, 5), box)
                    v_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                    v_lbl.setStyleSheet("font-size: 14px; color: #1E1F24;")
                    grid.addWidget(v_lbl, row_i, col)
                row_i += 1

        grid.addWidget(_v_rule(box), 0, 3, row_i, 1)
        for c in (1, 2, 4, 5):
            grid.setColumnStretch(c, 1)
        return box

    def _build_result_poly_table(
        self,
        parent: QWidget,
        setup: ExperimentSetup,
        phases: list,
        res: ExperimentResult,
    ) -> QWidget:
        box = QWidget(parent)
        grid = QGridLayout(box)
        grid.setContentsMargins(0, 4, 0, 0)
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(6)

        h_l1 = QLabel("Ланка 1", box)
        h_l1.setObjectName("TealHeader")
        h_l1.setAlignment(Qt.AlignmentFlag.AlignCenter)
        h_l2 = QLabel("Ланка 2", box)
        h_l2.setObjectName("TealHeader")
        h_l2.setAlignment(Qt.AlignmentFlag.AlignCenter)
        grid.addWidget(h_l1, 0, 1)
        grid.addWidget(h_l2, 0, 3)
        grid.addWidget(_h_rule(box), 1, 0, 1, 4)

        for col, text, align in (
            (0, "j", Qt.AlignmentFlag.AlignLeft),
            (1, "d₁ⱼ", Qt.AlignmentFlag.AlignRight),
            (3, "d₂ⱼ", Qt.AlignmentFlag.AlignRight),
        ):
            lbl = QLabel(text, box)
            lbl.setStyleSheet("font-size: 14px; font-weight: 600; color: #62636C;")
            lbl.setAlignment(align)
            grid.addWidget(lbl, 2, col)

        grid.addWidget(_h_rule(box), 3, 0, 1, 4)

        row_i = 4
        band_labels = self._phase_band_labels(setup.mode)
        for p_label, phase, harm in zip(band_labels, phases, res.harmonics):
            band = QFrame(box)
            band.setObjectName("PhaseBand")
            b_lay = QHBoxLayout(band)
            b_lay.setContentsMargins(8, 4, 8, 4)
            b_lbl = QLabel(p_label, band)
            b_lbl.setObjectName("TealHeader")
            b_lay.addWidget(b_lbl)
            grid.addWidget(band, row_i, 0, 1, 4)
            row_i += 1

            ang = phase.angles
            c1 = compute_poly_coeffs(ang.alpha_1_start, ang.alpha_1_end, phase.duration, harm.a_1, harm.b_1)
            c2 = compute_poly_coeffs(ang.alpha_2_start, ang.alpha_2_end, phase.duration, harm.a_2, harm.b_2)

            for j in range(4):
                j_lbl = QLabel(str(j), box)
                j_lbl.setStyleSheet("font-size: 14px; color: #62636C;")
                grid.addWidget(j_lbl, row_i, 0)

                v1 = QLabel(_fmt_num(c1[j], 5), box)
                v1.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                v1.setStyleSheet("font-size: 14px; color: #1E1F24;")
                grid.addWidget(v1, row_i, 1)

                v2 = QLabel(_fmt_num(c2[j], 5), box)
                v2.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                v2.setStyleSheet("font-size: 14px; color: #1E1F24;")
                grid.addWidget(v2, row_i, 3)
                row_i += 1

        grid.addWidget(_v_rule(box), 0, 2, row_i, 1)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(3, 1)
        return box

    # ------------------------------------------------------------------
    # Рендеринг графіків і кінограм
    # ------------------------------------------------------------------
    @staticmethod
    def _close_figures(items: list[tuple[str, str, Figure]]) -> None:
        for _, _, fig in items:
            plt.close(fig)
        items.clear()

    def _render_plots(self, payload: OptimizationRunPayload) -> None:
        if self._angles_card is not None:
            self._angles_card.close_figure()
            self._angles_card = None
        if self._torques_card is not None:
            self._torques_card.close_figure()
            self._torques_card = None

        self._clear_layout(self._plots_layout)
        self._close_figures(self._trajectory_figures)

        stem = self._default_export_stem(payload)
        has_compare = payload.active_only_result is not None

        # --- Картка 1: Кути та швидкості з перемикачем режиму ---
        self._angles_variant = "after"
        angles_ctrl = QWidget(self._plots_container)
        ac_lay = QHBoxLayout(angles_ctrl)
        ac_lay.setContentsMargins(0, 0, 0, 2)
        ac_lay.setSpacing(8)

        angles_opts = [("after", "Після оптимізації"), ("before", "До оптимізації")]
        if has_compare:
            angles_opts.append(("no_drives", "Без приводів"))
        angles_seg = SegmentedControl(angles_opts, parent=angles_ctrl)
        angles_seg.set_current("after", emit=False)
        angles_seg.changed.connect(self._on_angles_variant_changed)
        ac_lay.addWidget(angles_seg)
        ac_lay.addStretch(1)

        fn_a, fig_a = build_angles_card_figure(payload, "after", angle_unit=self._angle_unit)
        self._angles_card = PlotCard(
            title="Кути та швидкості αᵢ(t), α̇ᵢ(t)",
            figure=fig_a,
            assets_dir=self.assets_dir,
            default_filename=f"{stem}_{fn_a}",
            emphasized=True,
            controls_widget=angles_ctrl,
            parent=self._plots_container,
        )
        self._plots_layout.addWidget(self._angles_card)

        # --- Картка 2: Активні моменти з чекбоксами кривих ---
        torques_ctrl = QWidget(self._plots_container)
        tc_lay = QGridLayout(torques_ctrl)
        tc_lay.setContentsMargins(0, 0, 0, 2)
        tc_lay.setHorizontalSpacing(14)
        tc_lay.setVerticalSpacing(6)

        self._torque_chk_after = StyledCheckBox("Після оптимізації", parent=torques_ctrl)
        self._torque_chk_after.setChecked(True)
        self._torque_chk_after.toggled.connect(self._on_torque_toggles_changed)
        tc_lay.addWidget(self._torque_chk_after, 0, 0)

        self._torque_chk_before = StyledCheckBox("До оптимізації", parent=torques_ctrl)
        self._torque_chk_before.setChecked(True)
        self._torque_chk_before.toggled.connect(self._on_torque_toggles_changed)
        tc_lay.addWidget(self._torque_chk_before, 0, 1)

        self._torque_chk_no_drives = None
        if has_compare:
            self._torque_chk_no_drives = StyledCheckBox("Без пасивних приводів", parent=torques_ctrl)
            self._torque_chk_no_drives.setChecked(False)
            self._torque_chk_no_drives.toggled.connect(self._on_torque_toggles_changed)
            tc_lay.addWidget(self._torque_chk_no_drives, 1, 0, 1, 2)

        tc_lay.setColumnStretch(2, 1)

        fn_u, fig_u = build_torques_card_figure(
            payload, show_after=True, show_before=True, show_no_drives=False
        )
        self._torques_card = PlotCard(
            title="Активні моменти u₁(t), u₂(t)",
            figure=fig_u,
            assets_dir=self.assets_dir,
            default_filename=f"{stem}_{fn_u}",
            emphasized=True,
            controls_widget=torques_ctrl,
            parent=self._plots_container,
        )
        self._plots_layout.addWidget(self._torques_card)
        self._plots_layout.addStretch(1)

    def _on_angles_variant_changed(self, variant: str) -> None:
        if self._last_payload is None or self._angles_card is None:
            return
        self._angles_variant = variant
        fn, _ = build_angles_card_figure(self._last_payload, variant, fig=self._angles_card.figure, angle_unit=self._angle_unit)
        stem = self._default_export_stem(self._last_payload)
        self._angles_card.redraw(default_filename=f"{stem}_{fn}")

    def _on_torque_toggles_changed(self, _checked: bool = False) -> None:
        if self._last_payload is None or self._torques_card is None:
            return
        chk_after = self._torque_chk_after
        chk_before = self._torque_chk_before
        chk_nd = self._torque_chk_no_drives

        show_after = chk_after.isChecked() if chk_after is not None else True
        show_before = chk_before.isChecked() if chk_before is not None else False
        show_nd = chk_nd.isChecked() if chk_nd is not None else False

        # Не дозволяємо залишити графік порожнім — повертаємо знятий прапорець
        if not (show_after or show_before or show_nd):
            sender = self.sender()
            if isinstance(sender, StyledCheckBox):
                sender.blockSignals(True)
                sender.setChecked(True)
                sender.blockSignals(False)
            elif chk_after is not None:
                chk_after.blockSignals(True)
                chk_after.setChecked(True)
                chk_after.blockSignals(False)
            return

        fn, _ = build_torques_card_figure(
            self._last_payload,
            show_after=show_after,
            show_before=show_before,
            show_no_drives=show_nd,
            fig=self._torques_card.figure,
        )
        stem = self._default_export_stem(self._last_payload)
        self._torques_card.redraw(default_filename=f"{stem}_{fn}")
        
    def _render_kinograms(self, payload: OptimizationRunPayload) -> None:
        self._clear_layout(self._kinograms_layout)
        self._close_figures(self._kinogram_figures)

        figures = build_kinogram_figures(payload, step_s=self._kinogram_step)
        self._kinogram_figures = figures

        for title, filename, fig in figures:
            safe_name = filename if filename.endswith(".png") else f"{filename}.png"
            card = PlotCard(
                title=title,
                figure=fig,
                assets_dir=self.assets_dir,
                default_filename=f"{self._default_export_stem(payload)}_{safe_name}",
                parent=self._kinograms_container,
            )
            self._kinograms_layout.addWidget(card)
        self._kinograms_layout.addStretch(1)

    def _on_kinogram_step_changed(self, step_key: str) -> None:
        try:
            self._kinogram_step = float(step_key)
        except ValueError:
            return
        if self._last_payload is not None:
            self._render_kinograms(self._last_payload)

    # ------------------------------------------------------------------
    # Імпорт JSON (linklab_run_v1 та CLI configs/*.json)
    # ------------------------------------------------------------------
    def _on_import_clicked(self) -> None:
        path_str, _ = QFileDialog.getOpenFileName(
            self,
            "Імпорт параметрів оптимізації",
            "",
            "JSON-файли (*.json);;Усі файли (*)",
        )
        if not path_str:
            return

        try:
            cfg = load_import_config(Path(path_str))
        except Exception as exc:
            self._show_error(f"Не вдалося прочитати JSON-файл: {exc}")
            return

        has_solved = bool(
            cfg.get("solved_harmonics")
            or cfg.get("solved_drive_1") is not None
            or cfg.get("solved_drive_2") is not None
        )
        apply_solved = False
        if has_solved:
            dlg = _ImportSolutionDialog(parent=self)
            apply_solved = dlg.exec() == QDialog.DialogCode.Accepted
            if apply_solved:
                cfg["apply_solved"] = True

        warnings = self._apply_imported_config(cfg)
        self._preset_combo.setCurrentIndex(0)
        if warnings:
            self.toastRequested.emit("Параметри імпортовано з примітками", warnings[0])
        elif apply_solved:
            self.toastRequested.emit(
                "Розв'язок імпортовано",
                "Коефіцієнти z і приводи підставлено (режим без оптимізації).",
            )
        else:
            self.toastRequested.emit("Параметри імпортовано", Path(path_str).name)

    def _apply_imported_config(self, cfg: dict[str, Any]) -> list[str]:
        warnings: list[str] = list(cfg.get("warnings", []))
        self._clear_validation()
        self._suppress_stale = True
        try:
            # 0. Метод оптимізації (якщо вказано у файлі)
            m_key = cfg.get("method_key")
            m_label = cfg.get("method")
            if m_key:
                idx_m = self._method_combo.findData(str(m_key))
                if idx_m >= 0:
                    self._method_combo.setCurrentIndex(idx_m)
            elif m_label:
                idx_m = self._method_combo.findText(str(m_label))
                if idx_m >= 0:
                    self._method_combo.setCurrentIndex(idx_m)
            # 1. Маніпулятор (спочатку за id, потім за назвою)
            target_idx: Optional[int] = None
            m_id = cfg.get("manipulator_id")
            m_name = cfg.get("manipulator_name")
            if m_id is not None:
                for idx, rec in enumerate(self._records):
                    if rec.id == m_id:
                        target_idx = idx
                        break
            if target_idx is None and m_name:
                low = str(m_name).lower()
                for idx, rec in enumerate(self._records):
                    if rec.name.lower() == low:
                        target_idx = idx
                        break
                if target_idx is None:
                    warnings.append(f'Маніпулятор "{m_name}" не знайдено у базі — залишено поточний.')
            if target_idx is not None:
                self._manip_combo.setCurrentIndex(target_idx)
                self._on_manipulator_selected(target_idx)

            # 2. Тип руху
            mode = str(cfg.get("mode", "cycle"))
            if mode not in ("cycle", "phase1", "phase2"):
                mode = "cycle"
            self._mode_seg.set_current(mode, emit=False)
            self._apply_mode_ui(mode, auto_toggle_drives=False)

            g_v = cfg.get("g")
            is_horiz = g_v is not None and float(g_v) == 0.0
            self._plane_radio_horiz.setChecked(is_horiz)
            self._plane_radio_vert.setChecked(not is_horiz)

            def _deg_to_ui(v: Any) -> Optional[float]:
                return (
                    round_angle_for_input(convert_angle(float(v), ANGLE_DEG, self._angle_unit), self._angle_unit)
                    if v is not None
                    else None
                )

            def _rad_to_ui(v: Any) -> Optional[float]:
                return (
                    round_angle_for_input(rad_to_display(float(v), self._angle_unit), self._angle_unit)
                    if v is not None
                    else None
                )

            # 3. Кути, тривалості, маса, n
            raw_ang = cfg.get("angles_deg")
            ang: dict[str, Any] = raw_ang if isinstance(raw_ang, dict) else {}
            self._alpha1_input.set_values(_deg_to_ui(ang.get("alpha_1_start")), _deg_to_ui(ang.get("alpha_1_end")))
            self._alpha2_input.set_values(_deg_to_ui(ang.get("alpha_2_start")), _deg_to_ui(ang.get("alpha_2_end")))
            self._t1_input.set_value(cfg.get("T_1"))
            self._t2_input.set_value(cfg.get("T_2"))
            self._mass_input.set_value(cfg.get("payload_mass"))
            self._n_input.set_int_value(cfg.get("n_harmonics"))

            apply_solved = bool(cfg.get("apply_solved", False))
            self._manual_z_cache.clear()
            if apply_solved:
                solved_harms = cfg.get("solved_harmonics") or []
                phase_nums = [1] if mode == "phase1" else ([2] if mode == "phase2" else [1, 2])
                for p_num, h_dict in zip(phase_nums, solved_harms):
                    if not isinstance(h_dict, dict):
                        continue
                    a1_vals = h_dict.get("a_1") or []
                    b1_vals = h_dict.get("b_1") or []
                    a2_vals = h_dict.get("a_2") or []
                    b2_vals = h_dict.get("b_2") or []
                    n_len = max(len(a1_vals), len(b1_vals), len(a2_vals), len(b2_vals))
                    for k_idx in range(n_len):
                        k = k_idx + 1
                        for col_i, arr in ((1, a1_vals), (2, b1_vals), (3, a2_vals), (4, b2_vals)):
                            val = float(arr[k_idx]) if k_idx < len(arr) else 0.0
                            txt = f"{val:.6f}".rstrip("0").rstrip(".")
                            if txt in ("", "-0"):
                                txt = "0"
                            self._manual_z_cache[(p_num, k, col_i)] = txt
                n_now = self._n_input.int_value()
                if n_now is not None and n_now > 0 and solved_harms:
                    self._z_radio_manual.setChecked(True)
                else:
                    self._z_radio_zero.setChecked(True)
                self._calc_mode_seg.set_current("evaluate", emit=False)
            else:
                self._calc_mode_seg.set_current("optimize", emit=False)
                if cfg.get("warm_start"):
                    self._z_radio_warm.setChecked(True)
                else:
                    self._z_radio_zero.setChecked(True)
            self._apply_eval_only_ui(apply_solved)

            # 4. Пасивні приводи
            d1 = (
                cfg.get("solved_drive_1")
                if (apply_solved and cfg.get("solved_drive_1") is not None)
                else cfg.get("drive_1")
            )
            d2 = (
                cfg.get("solved_drive_2")
                if (apply_solved and cfg.get("solved_drive_2") is not None)
                else cfg.get("drive_2")
            )
            use_d1 = cfg.get("use_drive_1")
            use_d2 = cfg.get("use_drive_2")
            if use_d1 is None:
                use_d1 = d1 is not None if mode == "cycle" else False
            if use_d2 is None:
                use_d2 = d2 is not None if mode == "cycle" else False

            self._toggle_d1.setChecked(bool(use_d1))
            self._toggle_d2.setChecked(bool(use_d2))

            for joint, d_cfg in ((1, d1), (2, d2)):
                keys = ("c1", "theta1", "k1") if joint == 1 else ("c2", "theta2", "k2")
                if isinstance(d_cfg, dict):
                    self._drive_inputs[keys[0]].set_value(self._round_drive_param(d_cfg.get("c")))
                    self._drive_inputs[keys[1]].set_value(_rad_to_ui(d_cfg.get("theta")))
                    self._drive_inputs[keys[2]].set_value(self._round_drive_param(d_cfg.get("k")))
                    self._drive_checks[keys[0]].setChecked(
                        False if apply_solved else bool(d_cfg.get("optimize_c", True))
                    )
                    self._drive_checks[keys[1]].setChecked(
                        False if apply_solved else bool(d_cfg.get("optimize_theta", True))
                    )
                    self._drive_checks[keys[2]].setChecked(
                        False if apply_solved else bool(d_cfg.get("optimize_k", True))
                    )
                else:
                    for k in keys:
                        self._drive_inputs[k].set_value(None)
                        self._drive_checks[k].setChecked(not apply_solved)

            self._sync_drive_enabled_state(1)
            self._sync_drive_enabled_state(2)
            if cfg.get("use_drive_midpoints"):
                self._fill_drive_midpoints()
            any_drive = self._toggle_d1.isChecked() or self._toggle_d2.isChecked()
            self._compare_drives_chk.setChecked(bool(cfg.get("compare_without_drives", False)) and any_drive)

            # 5. Додаткові налаштування
            self._num_points_input.set_int_value(cfg.get("num_points") or 200)
            self._max_iter_input.set_int_value(cfg.get("max_iter") or 200)
            tol_v = cfg.get("tol")
            self._tol_input.set_text(_fmt_tol(tol_v))
            hs_key = str(cfg.get("harmonic_scaling") or "none")
            hs_idx = self._harmonic_scaling_combo.findData(hs_key)
            self._harmonic_scaling_combo.setCurrentIndex(hs_idx if hs_idx >= 0 else 0)
            
            restarts = cfg.get("restarts")
            self._restarts_input.set_int_value(restarts if restarts is not None else 0)
            self._seed_input.set_int_value(cfg.get("seed"))
            scale_v = cfg.get("start_scale")
            self._start_scale_input.set_value(scale_v if scale_v is not None else 0.1)
            self._sync_multistart_fields()

            # 6. Обмеження на рух
            raw_lim = cfg.get("limits")
            lim: dict[str, Any] = raw_lim if isinstance(raw_lim, dict) else {}
            self._lim_a1.set_values(_deg_to_ui(lim.get("alpha_1_min_deg")), _deg_to_ui(lim.get("alpha_1_max_deg")))
            self._lim_a2.set_values(_deg_to_ui(lim.get("alpha_2_min_deg")), _deg_to_ui(lim.get("alpha_2_max_deg")))
            self._lim_da1.set_value(_rad_to_ui(lim.get("max_d_alpha_1")))
            self._lim_da2.set_value(_rad_to_ui(lim.get("max_d_alpha_2")))
            self._lim_u1.set_value(lim.get("max_u_1"))
            self._lim_u2.set_value(lim.get("max_u_2"))

            # 7. Крок кінограми (якщо заданий у файлі)
            k_step = cfg.get("kinogram_step")
            if k_step is not None:
                best_key = min(("0.25", "0.5", "1"), key=lambda k: abs(float(k) - float(k_step)))
                self._kinogram_step = float(best_key)
                self._kino_step_seg.set_current(best_key, emit=False)
        finally:
            self._suppress_stale = False

        if self._last_payload is not None:
            self._mark_results_stale()
        return warnings

    # ------------------------------------------------------------------
    # Експорт результатів (TXT, JSON, усі PNG)
    # ------------------------------------------------------------------
    def _default_export_stem(self, payload: OptimizationRunPayload) -> str:
        raw_name = payload.manipulator_record.name.strip() or "manipulator"
        safe = re.sub(r"[^\w\-]+", "_", raw_name, flags=re.UNICODE).strip("_")
        return f"{safe}_{payload.setup.mode}_n{payload.n_harmonics}"

    def _on_export_clicked(self) -> None:
        if self._last_payload is None:
            return
        menu = QMenu(self)
        menu.setObjectName("ExportMenu")
        menu.setWindowFlags(
            menu.windowFlags()
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.NoDropShadowWindowHint
        )
        menu.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        
        act_txt = menu.addAction("Зберегти текстовий звіт (.txt)")
        act_json = menu.addAction("Зберегти параметри й результати (.json)")
        menu.addSeparator()
        act_png = menu.addAction("Зберегти всі графіки та кінограми (.png)")
        act_csv = menu.addAction("Зберегти дані графіків (.csv)")

        if act_txt is not None:
            act_txt.triggered.connect(self._export_txt)
        if act_json is not None:
            act_json.triggered.connect(self._export_json)
        if act_png is not None:
            act_png.triggered.connect(self._export_all_png)
        if act_csv is not None:
            act_csv.triggered.connect(self._export_csv)

        menu.adjustSize()
        menu_w = menu.sizeHint().width()
        bottom_right = self._export_btn.mapToGlobal(self._export_btn.rect().bottomRight())
        menu.exec(QPoint(bottom_right.x() - menu_w, bottom_right.y() + 6))

    def _export_txt(self) -> None:
        if self._last_payload is None:
            return
        default_name = f"{self._default_export_stem(self._last_payload)}_report.txt"
        path_str, _ = QFileDialog.getSaveFileName(
            self,
            "Зберегти текстовий звіт",
            default_name,
            "Текстові файли (*.txt)",
        )
        if not path_str:
            return
        try:
            export_run_txt(Path(path_str), self._last_payload, angle_unit=self._angle_unit)
            self.toastRequested.emit("Звіт збережено", Path(path_str).name)
        except Exception as exc:
            self._show_error(f"Помилка збереження TXT: {exc}")

    def _export_json(self) -> None:
        if self._last_payload is None:
            return
        default_name = f"{self._default_export_stem(self._last_payload)}.json"
        path_str, _ = QFileDialog.getSaveFileName(
            self,
            "Зберегти параметри й результати",
            default_name,
            "JSON-файли (*.json)",
        )
        if not path_str:
            return
        try:
            export_run_json(Path(path_str), self._last_payload, kinogram_step=self._kinogram_step)
            self.toastRequested.emit("JSON збережено", Path(path_str).name)
        except Exception as exc:
            self._show_error(f"Помилка збереження JSON: {exc}")

    def _export_all_png(self) -> None:
        if self._last_payload is None:
            return
        folder_str = QFileDialog.getExistingDirectory(self, "Оберіть папку для збереження графіків")
        if not folder_str:
            return
        folder = Path(folder_str)
        stem = self._default_export_stem(self._last_payload)
        saved = 0
        try:
            traj_figs = build_trajectory_figures(self._last_payload, angle_unit=self._angle_unit)
            try:
                for _, filename, fig in traj_figs:
                    safe_name = filename if filename.endswith(".png") else f"{filename}.png"
                    fig.savefig(folder / f"{stem}_{safe_name}", dpi=180, bbox_inches="tight", facecolor="white")
                    saved += 1
            finally:
                for _, _, fig in traj_figs:
                    plt.close(fig)

            for _, filename, fig in self._kinogram_figures:
                safe_name = filename if filename.endswith(".png") else f"{filename}.png"
                fig.savefig(folder / f"{stem}_{safe_name}", dpi=180, bbox_inches="tight", facecolor="white")
                saved += 1

            self.toastRequested.emit("Графіки збережено", f"Збережено файлів PNG: {saved}")
        except Exception as exc:
            self._show_error(f"Помилка збереження PNG: {exc}")

    def _export_csv(self) -> None:
        if self._last_payload is None:
            return
        stem = self._default_export_stem(self._last_payload)
        filepath, _ = QFileDialog.getSaveFileName(
            self,
            "Зберегти дані графіків у CSV",
            f"{stem}_trajectories.csv",
            "CSV файли (*.csv)",
        )
        if not filepath:
            return
        if not filepath.lower().endswith(".csv"):
            filepath += ".csv"
        try:
            export_trajectory_csv(self._last_payload, filepath, angle_unit=self._angle_unit)
            self.toastRequested.emit(
                "CSV збережено",
                f"Дані графіків збережено у {Path(filepath).name}",
            )
        except Exception as exc:
            self._show_error(f"Помилка збереження CSV: {exc}")

    def capture_config(self) -> dict[str, Any]:
        """Повертає поточні значення форми для повторного використання на вкладці \"Дослідження\"."""
        return self._capture_current_config_dict()

    def load_external_payload(self, payload: OptimizationRunPayload) -> None:
        """Завантажує готовий результат (наприклад, із серії за n) без повторного розрахунку."""
        setup = payload.setup
        op = setup.operation
        ang = op.angles
        lim = setup.limits

        def _drive_dict(d_setup: Optional[PassiveDriveSetup]) -> Optional[dict[str, Any]]:
            if d_setup is None:
                return None
            return {
                "c": d_setup.initial.c,
                "theta": d_setup.initial.theta,
                "k": d_setup.initial.k,
                "optimize_c": d_setup.optimize_c,
                "optimize_theta": d_setup.optimize_theta,
                "optimize_k": d_setup.optimize_k,
            }

        cfg: dict[str, Any] = {
            "method_key": payload.options.method,
            "method": payload.method_name,
            "manipulator_id": payload.manipulator_record.id,
            "manipulator_name": payload.manipulator_record.name,
            "mode": setup.mode,
            "g": op.g,
            "angles_deg": {
                "alpha_1_start": math.degrees(ang.alpha_1_start),
                "alpha_1_end": math.degrees(ang.alpha_1_end),
                "alpha_2_start": math.degrees(ang.alpha_2_start),
                "alpha_2_end": math.degrees(ang.alpha_2_end),
            },
            "T_1": op.T_1,
            "T_2": op.T_2,
            "payload_mass": op.payload_mass,
            "n_harmonics": payload.n_harmonics,
            "warm_start": payload.warm_start,
            "use_drive_1": setup.drive_1 is not None,
            "use_drive_2": setup.drive_2 is not None,
            "drive_1": _drive_dict(setup.drive_1),
            "drive_2": _drive_dict(setup.drive_2),
            "compare_without_drives": payload.active_only_result is not None,
            "num_points": setup.num_points,
            "max_iter": payload.options.max_iter,
            "tol": payload.options.epsilon,
            "harmonic_scaling": payload.options.harmonic_scaling,
            "restarts": payload.options.restarts,
            "seed": payload.options.seed,
            "start_scale": payload.options.start_scale,
            "limits": {
                "alpha_1_min_deg": math.degrees(lim.alpha_1_range[0]) if lim and lim.alpha_1_range else None,
                "alpha_1_max_deg": math.degrees(lim.alpha_1_range[1]) if lim and lim.alpha_1_range else None,
                "alpha_2_min_deg": math.degrees(lim.alpha_2_range[0]) if lim and lim.alpha_2_range else None,
                "alpha_2_max_deg": math.degrees(lim.alpha_2_range[1]) if lim and lim.alpha_2_range else None,
                "max_d_alpha_1": lim.max_d_alpha_1 if lim else None,
                "max_d_alpha_2": lim.max_d_alpha_2 if lim else None,
                "max_u_1": lim.max_u_1 if lim else None,
                "max_u_2": lim.max_u_2 if lim else None,
            },
        }

        self._apply_imported_config(cfg)
        self._preset_combo.blockSignals(True)
        self._preset_combo.setCurrentIndex(0)
        self._preset_combo.blockSignals(False)
        self._sync_preset_buttons()

        self._last_payload = payload
        self._stale_banner.hide()
        self._stale_banner_wrap.hide()
        self._render_results(payload)
        self._render_plots(payload)
        self._render_kinograms(payload)
        self._right_outer_stack.setCurrentIndex(1)
        self._set_right_tab("results")
        self._export_btn.setEnabled(True)
        