"""Сторінка "Дослідження": серія за n та порівняння методів оптимізації."""

import json
import math
import re
from pathlib import Path
from typing import Any, Callable, Optional, Union

from PySide6.QtCore import QPoint, QRectF, QSettings, QSize, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QFontMetrics, QPainter, QPainterPath
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLayout,
    QLineEdit,
    QMenu,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QStyle,
    QStyledItemDelegate,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from models import (
    BoundaryAngles,
    ExperimentSetup,
    OperationConfig,
    PassiveDrive,
    PassiveDriveSetup,
    TrajectoryLimits,
)
from optimization import (
    HARMONIC_SCALING_LABELS,
    OptimizerOptions,
    VALID_HARMONIC_SCALINGS,
)
from storage.database import ManipulatorDatabase, ManipulatorRecord, PresetRecord
from storage.io_exchange import (
    export_angle_series_csv,
    export_angle_series_txt,
    export_methods_compare_csv,
    export_methods_compare_txt,
    export_series_n_csv,
    export_series_n_txt,
    load_import_config,
)
from ui.angle_units import (
    ANGLE_DEG,
    angle_symbol,
    convert_angle,
    display_to_rad,
    format_angle_value,
    normalize_angle_unit,
    rad_to_display,
    round_angle_for_input,
    velocity_symbol,
)
from ui.icons import icon_size, load_icon
from ui.plotting_gui import (
    build_angle_series_efficiency_figure,
    build_angle_series_figure,
    build_methods_compare_figure,
    build_methods_convergence_figure,
    build_methods_cost_figure,
    build_series_n_cost_figure,
    build_series_n_figure,
    find_series_n_best_index,
    find_series_n_plateau_index,
    series_n_effective_costs,
)
from ui.tokens import TEAL
from ui.widgets.controls import (
    CleanComboBox,
    CollapsibleSection,
    DotAlphaLabel,
    SegmentedControl,
    StyledCheckBox,
)
from ui.widgets.dialogs import ConfirmDeleteDialog, ProgressDialog, WarningRetryDialog
from ui.widgets.inputs import IntInput, RangeInput, UnitNumberInput, format_clean_float
from ui.widgets.plot_card import PlotCard
from ui.worker import (
    AngleSeriesRunPayload,
    AngleSeriesWorker,
    AngleSetSpec,
    MethodsComparePayload,
    MethodsCompareWorker,
    OptimizationRunPayload,
    SeriesNRunPayload,
    SeriesNWorker,
)

_ALL_METHODS: list[tuple[str, str]] = [
    ("rosenbrock", "Метод Розенброка"),
    ("hooke_jeeves", "Метод Хука-Дживса"),
    ("powell", "Метод Пауелла"),
]

_TABLE_METHOD_NAMES: dict[str, str] = {
    "rosenbrock": "Розенброка",
    "hooke_jeeves": "Хука-Дживса",
    "powell": "Пауелла",
}

_DEFAULT_ANGLE_SETS_DEG: list[tuple[str, float, float, float, float]] = [
    ("Приклад 1", -45.0, 45.0, 0.0, 100.0),
    ("Приклад 2", 0.0, 60.0, 0.0, 120.0),
]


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


def parse_n_series(text: str) -> tuple[list[int], Optional[str]]:
    """Парсить рядок значень n (напр. '1, 2, 3, 5' або '1-5, 8') у відсортований список."""
    cleaned = text.strip().replace(";", ",").replace("–", "-").replace("—", "-")
    if not cleaned:
        return [], "Вкажіть щонайменше два значення n (наприклад: 1, 2, 3, 5 або 1-5)."

    tokens = [tok for tok in re.split(r"[\s,]+", cleaned) if tok]
    values: set[int] = set()
    for tok in tokens:
        if "-" in tok:
            parts = tok.split("-")
            if len(parts) != 2 or not parts[0].isdigit() or not parts[1].isdigit():
                return [], f'Некоректний діапазон "{tok}". Використовуйте формат на кшталт 1-5.'
            lo, hi = int(parts[0]), int(parts[1])
            if lo > hi:
                return [], f'У діапазоні "{tok}" початок має бути меншим або рівним кінцю.'
            if lo < 1 or hi > 20:
                return [], "Значення n мають бути в межах від 1 до 20."
            values.update(range(lo, hi + 1))
        else:
            if not tok.isdigit():
                return [], f'Некоректне значення "{tok}". Введіть цілі числа від 1 до 20.'
            val = int(tok)
            if val < 1 or val > 20:
                return [], "Значення n мають бути в межах від 1 до 20."
            values.add(val)

    result = sorted(values)
    if len(result) < 2:
        return result, "Для серії вкажіть щонайменше 2 різні значення n."
    return result, None


class _SummaryTableDelegate(QStyledItemDelegate):
    """Акуратне малювання рядків таблиці з круглими нижніми кутами для останнього рядка."""

    def __init__(self, pad_x: int = 8, radius: float = 7.0, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._pad_x = pad_x
        self._radius = radius

    @staticmethod
    def _make_sub_font(base_font: QFont) -> QFont:
        sub_font = QFont(base_font)
        sub_font.setBold(False)
        px = base_font.pixelSize()
        if px > 0:
            sub_font.setPixelSize(max(10, px - 2))
        else:
            pt = base_font.pointSizeF()
            sub_font.setPointSizeF(max(8.5, (pt if pt > 0 else 10.5) - 1.5))
        return sub_font

    def sizeHint(self, option, index) -> QSize:
        sh = super().sizeHint(option, index)
        width = sh.width()
        sub_text = index.data(Qt.ItemDataRole.UserRole)
        if sub_text:
            sub_w = QFontMetrics(self._make_sub_font(option.font)).horizontalAdvance(str(sub_text))
            width = max(width, sub_w)
        return QSize(width + self._pad_x * 2 + 4, sh.height())

    def paint(self, painter: QPainter, option, index) -> None:
        painter.save()
        rect = QRectF(option.rect)
        model = index.model()
        last_row = (model.rowCount() - 1) if model is not None else -1
        last_col = (model.columnCount() - 1) if model is not None else -1
        is_last_row = index.row() == last_row
        is_first_col = index.column() == 0
        is_last_col = index.column() == last_col
        is_selected = bool(option.state & QStyle.StateFlag.State_Selected)

        if is_selected:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            if is_last_row and (is_first_col or is_last_col):
                r = min(self._radius, rect.width() / 2.0, rect.height() / 2.0)
                path = QPainterPath()
                path.moveTo(rect.left(), rect.top())
                path.lineTo(rect.right(), rect.top())
                if is_last_col:
                    path.lineTo(rect.right(), rect.bottom() - r)
                    path.arcTo(rect.right() - 2.0 * r, rect.bottom() - 2.0 * r, 2.0 * r, 2.0 * r, 0.0, -90.0)
                else:
                    path.lineTo(rect.right(), rect.bottom())
                if is_first_col:
                    path.lineTo(rect.left() + r, rect.bottom())
                    path.arcTo(rect.left(), rect.bottom() - 2.0 * r, 2.0 * r, 2.0 * r, -90.0, -90.0)
                else:
                    path.lineTo(rect.left(), rect.bottom())
                path.closeSubpath()
                painter.fillPath(path, QColor(TEAL["interactive1"]))
            else:
                painter.fillRect(rect, QColor(TEAL["interactive1"]))

        if not is_last_row:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
            painter.setPen(QColor("#F0F1F4"))
            painter.drawLine(option.rect.bottomLeft(), option.rect.bottomRight())

        text = str(index.data(Qt.ItemDataRole.DisplayRole) or "")
        align_raw = index.data(Qt.ItemDataRole.TextAlignmentRole)
        align_int = (
            int(align_raw)
            if align_raw is not None
            else int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        )

        font = QFont(option.font)
        if is_selected:
            font.setBold(True)
            text_color = QColor(TEAL["links"])
        else:
            fg = index.data(Qt.ItemDataRole.ForegroundRole)
            if isinstance(fg, QBrush):
                text_color = fg.color()
            elif isinstance(fg, QColor):
                text_color = fg
            else:
                text_color = QColor("#1E1F24")

        inner = option.rect.adjusted(self._pad_x, 0, -self._pad_x, 0)
        sub_text = index.data(Qt.ItemDataRole.UserRole)
        if sub_text:
            h = inner.height()
            top_h = int(h * 0.54)
            top_rect = inner.adjusted(0, 3, 0, -(h - top_h))
            bot_rect = inner.adjusted(0, top_h, 0, -3)

            painter.setFont(font)
            painter.setPen(text_color)
            painter.drawText(top_rect, align_int, text)

            sub_color = QColor(TEAL["links"]) if is_selected else QColor("#787B86")
            if is_selected:
                sub_color.setAlpha(190)
            painter.setFont(self._make_sub_font(option.font))
            painter.setPen(sub_color)
            painter.drawText(bot_rect, align_int, str(sub_text))
        else:
            painter.setFont(font)
            painter.setPen(text_color)
            painter.drawText(inner, align_int, text)
        painter.restore()
        

class _AngleSetDialog(QDialog):
    """Діалог додавання або редагування набору крайових кутів."""

    def __init__(
        self,
        angle_unit: str,
        initial_label: str = "",
        initial_angles: Optional[BoundaryAngles] = None,
        title: str = "Новий набір кутів",
        confirm_text: str = "Додати",
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self._angle_unit = normalize_angle_unit(angle_unit)
        self._result_spec: Optional[AngleSetSpec] = None

        self.setWindowTitle(title)
        self.setModal(True)
        self.setMinimumWidth(400)
        self.setStyleSheet("QDialog { background-color: #FFFFFF; }")

        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 22, 24, 20)
        lay.setSpacing(12)

        hdr = QLabel(title, self)
        hdr.setObjectName("SectionTitle")
        lay.addWidget(hdr)

        name_cap = QLabel("Назва набору (для графіків та звіту)", self)
        name_cap.setObjectName("FieldLabel")
        lay.addWidget(name_cap)

        self._name_edit = QLineEdit(self)
        self._name_edit.setFixedHeight(40)
        self._name_edit.setPlaceholderText("Наприклад: Приклад 3")
        self._name_edit.setText(initial_label)
        self._name_edit.setStyleSheet(
            "QLineEdit { background: #FFFFFF; border: 1.5px solid #D8D9E0; border-radius: 8px; "
            "padding: 0 12px; font-size: 14px; color: #1E1F24; }"
            f"QLineEdit:focus {{ border-color: {TEAL['solid1']}; }}"
        )
        lay.addWidget(self._name_edit)

        a_sym = angle_symbol(self._angle_unit)

        a1_cap = QLabel("α₁ поч. → α₁ кін.", self)
        a1_cap.setObjectName("FieldLabel")
        lay.addWidget(a1_cap)

        self._a1_input = RangeInput(a_sym, "поч.", "кін.", parent=self)
        lay.addWidget(self._a1_input)

        a2_cap = QLabel("α₂ поч. → α₂ кін.", self)
        a2_cap.setObjectName("FieldLabel")
        lay.addWidget(a2_cap)

        self._a2_input = RangeInput(a_sym, "поч.", "кін.", parent=self)
        lay.addWidget(self._a2_input)

        if initial_angles is not None:
            self._a1_input.set_values(
                round_angle_for_input(rad_to_display(initial_angles.alpha_1_start, self._angle_unit), self._angle_unit),
                round_angle_for_input(rad_to_display(initial_angles.alpha_1_end, self._angle_unit), self._angle_unit),
            )
            self._a2_input.set_values(
                round_angle_for_input(rad_to_display(initial_angles.alpha_2_start, self._angle_unit), self._angle_unit),
                round_angle_for_input(rad_to_display(initial_angles.alpha_2_end, self._angle_unit), self._angle_unit),
            )

        self._err_lbl = QLabel("", self)
        self._err_lbl.setStyleSheet("font-size: 12.5px; color: #DC2626;")
        self._err_lbl.setWordWrap(True)
        self._err_lbl.hide()
        lay.addWidget(self._err_lbl)

        btn_row = QHBoxLayout()
        btn_row.setContentsMargins(0, 6, 0, 0)
        btn_row.setSpacing(10)
        btn_row.addStretch(1)

        cancel_btn = QPushButton("Скасувати", self)
        cancel_btn.setObjectName("SecondaryButton")
        cancel_btn.setFixedHeight(38)
        cancel_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(cancel_btn)

        ok_btn = QPushButton(confirm_text, self)
        ok_btn.setObjectName("PrimaryButton")
        ok_btn.setFixedHeight(38)
        ok_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        ok_btn.setDefault(True)
        ok_btn.clicked.connect(self._on_confirm)
        btn_row.addWidget(ok_btn)

        lay.addLayout(btn_row)

    def _on_confirm(self) -> None:
        self._a1_input.set_invalid(False)
        self._a2_input.set_invalid(False)
        self._err_lbl.hide()

        a1_s, a1_e = self._a1_input.values()
        a2_s, a2_e = self._a2_input.values()

        if a1_s is None or a1_e is None:
            self._a1_input.set_invalid(True, "Вкажіть початковий і кінцевий кут α₁.")
            self._err_lbl.setText("Вкажіть початковий і кінцевий кут α₁.")
            self._err_lbl.show()
            return
        if a2_s is None or a2_e is None:
            self._a2_input.set_invalid(True, "Вкажіть початковий і кінцевий кут α₂.")
            self._err_lbl.setText("Вкажіть початковий і кінцевий кут α₂.")
            self._err_lbl.show()
            return

        label = self._name_edit.text().strip()
        self._result_spec = AngleSetSpec(
            label=label,
            angles=BoundaryAngles(
                alpha_1_start=display_to_rad(a1_s, self._angle_unit),
                alpha_1_end=display_to_rad(a1_e, self._angle_unit),
                alpha_2_start=display_to_rad(a2_s, self._angle_unit),
                alpha_2_end=display_to_rad(a2_e, self._angle_unit),
            ),
        )
        self.accept()

    def result_spec(self) -> Optional[AngleSetSpec]:
        return self._result_spec


class ResearchPage(QWidget):
    """Екран "Дослідження": серія за n та порівняння методів оптимізації."""

    toastRequested = Signal(str, str)
    openInCalculationRequested = Signal(object)  # OptimizationRunPayload

    def __init__(
        self,
        db: ManipulatorDatabase,
        assets_dir: Path,
        get_calculation_config: Optional[Callable[[], dict[str, Any]]] = None,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self.db = db
        self.assets_dir = assets_dir
        self._get_calculation_config = get_calculation_config

        self._records: list[ManipulatorRecord] = []
        self._preset_lookup: dict[str, PresetRecord] = {}
        self._base_config: Optional[dict[str, Any]] = None
        self._base_source_label: str = ""
        self._angle_unit: str = ANGLE_DEG

        self._active_mode: str = "series_n"
        self._active_right_tab: str = "results"

        self._last_series: Optional[SeriesNRunPayload] = None
        self._selected_series_row: int = -1
        self._series_stale: bool = False

        self._last_compare: Optional[MethodsComparePayload] = None
        self._selected_compare_row: int = -1
        self._compare_stale: bool = False

        self._last_angles: Optional[AngleSeriesRunPayload] = None
        self._selected_angle_row: int = -1
        self._angles_stale: bool = False
        self._angle_sets_data: list[AngleSetSpec] = []

        self._active_plot_cards: list[PlotCard] = []
        self._open_calc_btn: Optional[QPushButton] = None
        self._selected_hint_lbl: Optional[QLabel] = None

        self._suppress_stale: bool = False
        self._worker: Optional[Union[SeriesNWorker, MethodsCompareWorker, AngleSeriesWorker]] = None
        self._progress_dialog: Optional[ProgressDialog] = None

        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(8)

        root.addWidget(self._build_left_panel(), 1)
        root.addWidget(self._build_right_panel(), 1)

        self.refresh_data()
        self._apply_research_mode("series_n")
        self._update_n_series_preview()
        self._update_compare_n_preview()
        self._update_angle_n_preview()
        self._sync_multistart_fields()
        self._connect_stale_signals()

    # ------------------------------------------------------------------
    # Ліва панель: базова задача → тип експерименту → параметри → додаткові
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
        h_lay = QHBoxLayout(header)
        h_lay.setContentsMargins(16, 10, 16, 10)
        h_lay.setSpacing(10)

        self._method_combo = CleanComboBox(self.assets_dir, header)
        self._method_combo.setFixedHeight(38)
        for m_key, m_label in _ALL_METHODS:
            self._method_combo.addItem(m_label, m_key)
        h_lay.addWidget(self._method_combo, 1)

        self._compare_hdr_lbl = QLabel("Порівняння обраних методів", header)
        self._compare_hdr_lbl.setStyleSheet(
            f"font-size: 14px; font-weight: 600; color: {TEAL['links']}; background: transparent;"
        )
        self._compare_hdr_lbl.hide()
        h_lay.addWidget(self._compare_hdr_lbl, 1)

        self._run_btn = QPushButton("Запустити", header)
        self._run_btn.setObjectName("PrimaryButton")
        self._run_btn.setFixedHeight(38)
        self._run_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._run_btn.clicked.connect(self._on_run_clicked)
        h_lay.addWidget(self._run_btn)

        layout.addWidget(header)

        self._error_banner_wrap = QWidget(card)
        err_wrap_lay = QVBoxLayout(self._error_banner_wrap)
        err_wrap_lay.setContentsMargins(16, 10, 16, 0)
        err_wrap_lay.setSpacing(0)

        self._error_banner = QLabel("", self._error_banner_wrap)
        self._error_banner.setObjectName("ErrorBanner")
        self._error_banner.setWordWrap(True)
        err_wrap_lay.addWidget(self._error_banner)
        self._error_banner_wrap.hide()
        layout.addWidget(self._error_banner_wrap)

        scroll = QScrollArea(card)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        body = QWidget()
        body_lay = QVBoxLayout(body)
        body_lay.setContentsMargins(18, 20, 18, 28)
        body_lay.setSpacing(16)

        title = QLabel("Дослідження", body)
        title.setObjectName("PageTitle")
        body_lay.addWidget(title)

        sub = QLabel(
            'Автоматичні серії розрахунків для аналізу збіжності за кількістю гармонік n та '
            'порівняння методів оптимізації. Оберіть базову задачу зі сценарію, JSON або вкладки "Розрахунок".',
            body,
        )
        sub.setObjectName("SubText")
        sub.setWordWrap(True)
        body_lay.addWidget(sub)

        # 1. Базова задача
        body_lay.addLayout(self._build_base_task_section(body))
        body_lay.addWidget(_h_rule(body))

        # 2. Тип експерименту + його налаштування
        exp_lbl = QLabel("Тип експерименту", body)
        exp_lbl.setObjectName("SectionTitle")
        body_lay.addWidget(exp_lbl)

        self._mode_seg = SegmentedControl(
            [
                ("series_n", "Серія за n"),
                ("compare_methods", "Методи"),
                ("angle_sets", "Набори кутів"),
            ],
            parent=body,
        )
        self._mode_seg.set_current("series_n", emit=False)
        self._mode_seg.changed.connect(self._on_research_mode_changed)
        body_lay.addWidget(self._mode_seg)

        self._series_n_wrap = self._build_series_n_section(body)
        body_lay.addWidget(self._series_n_wrap)

        self._compare_methods_wrap = self._build_compare_methods_section(body)
        self._compare_methods_wrap.hide()
        body_lay.addWidget(self._compare_methods_wrap)

        self._angle_sets_wrap = self._build_angle_sets_section(body)
        self._angle_sets_wrap.hide()
        body_lay.addWidget(self._angle_sets_wrap)

        body_lay.addWidget(_h_rule(body))

        # 3. Додаткові налаштування (як у "Розрахунку")
        self._advanced_section = self._build_advanced_section(body)
        body_lay.addWidget(self._advanced_section)
        body_lay.addStretch(1)

        scroll.setWidget(body)
        layout.addWidget(scroll, 1)
        return card

    def _build_base_task_section(self, parent: QWidget) -> QVBoxLayout:
        sec = QVBoxLayout()
        sec.setSpacing(10)

        hdr_row = QHBoxLayout()
        hdr_row.setContentsMargins(0, 0, 0, 2)
        hdr_row.setSpacing(6)

        lbl = QLabel("Базова задача", parent)
        lbl.setObjectName("SectionTitle")
        hdr_row.addWidget(lbl)
        hdr_row.addStretch(1)

        self._pull_calc_btn = QPushButton('З "Розрахунку"', parent)
        self._pull_calc_btn.setObjectName("OutlineTealButton")
        self._pull_calc_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._pull_calc_btn.setFixedHeight(28)
        self._pull_calc_btn.setStyleSheet("font-size: 12px; padding: 0 10px;")
        self._pull_calc_btn.setToolTip('Скопіювати поточні параметри форми з вкладки "Розрахунок"')
        self._pull_calc_btn.clicked.connect(self.pull_from_calculation)
        hdr_row.addWidget(self._pull_calc_btn)

        self._import_btn = QPushButton(" Імпорт JSON", parent)
        self._import_btn.setObjectName("OutlineTealButton")
        self._import_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._import_btn.setFixedHeight(28)
        self._import_btn.setStyleSheet("font-size: 12px; padding: 0 10px;")
        self._import_btn.setIcon(load_icon(self.assets_dir, "upload.svg", 14, TEAL["links"]))
        self._import_btn.setIconSize(icon_size(14))
        self._import_btn.setToolTip("Завантажити параметри базової задачі з JSON-файлу")
        self._import_btn.clicked.connect(self._on_import_clicked)
        hdr_row.addWidget(self._import_btn)
        sec.addLayout(hdr_row)

        self._preset_combo = CleanComboBox(self.assets_dir, parent)
        self._preset_combo.setFixedHeight(38)
        self._preset_combo.activated.connect(self._on_preset_activated)
        sec.addWidget(self._preset_combo)

        summary_card = QFrame(parent)
        summary_card.setObjectName("BaseSummaryCard")
        summary_card.setStyleSheet(
            "QFrame#BaseSummaryCard { background-color: #F8FAFA; border: 1px solid #E0E1E6; border-radius: 10px; }"
        )
        sc_lay = QVBoxLayout(summary_card)
        sc_lay.setContentsMargins(14, 12, 14, 12)
        sc_lay.setSpacing(10)

        # Порожній стан картки
        self._base_empty_lbl = QLabel(
            'Базову задачу не обрано. Оберіть сценарій вище, імпортуйте JSON або натисніть З "Розрахунку".',
            summary_card,
        )
        self._base_empty_lbl.setStyleSheet(
            "font-size: 13px; color: #62636C; border: none; background: transparent;"
        )
        self._base_empty_lbl.setWordWrap(True)
        sc_lay.addWidget(self._base_empty_lbl)

        # Заповнений структурований стан картки
        self._base_filled_wrap = QWidget(summary_card)
        self._base_filled_wrap.setStyleSheet("background: transparent; border: none;")
        bf_lay = QVBoxLayout(self._base_filled_wrap)
        bf_lay.setContentsMargins(0, 0, 0, 0)
        bf_lay.setSpacing(10)

        top_row = QHBoxLayout()
        top_row.setContentsMargins(0, 0, 0, 0)
        top_row.setSpacing(8)

        self._sum_manip_lbl = QLabel("", self._base_filled_wrap)
        self._sum_manip_lbl.setStyleSheet(
            "font-size: 14px; font-weight: 600; color: #1E1F24; background: transparent; border: none;"
        )
        self._sum_manip_lbl.setWordWrap(True)
        top_row.addWidget(self._sum_manip_lbl, 1)

        self._sum_source_chip = QLabel("", self._base_filled_wrap)
        self._sum_source_chip.setStyleSheet(
            f"font-size: 11.5px; font-weight: 600; color: {TEAL['links']}; "
            f"background: {TEAL['interactive1']}; border: none; border-radius: 6px; padding: 3px 8px;"
        )
        top_row.addWidget(self._sum_source_chip, 0, Qt.AlignmentFlag.AlignTop)
        bf_lay.addLayout(top_row)

        div = QFrame(self._base_filled_wrap)
        div.setFixedHeight(1)
        div.setStyleSheet("background-color: #E5E8EC; border: none;")
        bf_lay.addWidget(div)

        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(9)

        def make_kv(caption: str) -> tuple[QWidget, QLabel]:
            wrap = QWidget(self._base_filled_wrap)
            wrap.setStyleSheet("background: transparent; border: none;")
            box = QVBoxLayout(wrap)
            box.setContentsMargins(0, 0, 0, 0)
            box.setSpacing(2)
            k_lbl = QLabel(caption, wrap)
            k_lbl.setStyleSheet(
                "font-size: 11.5px; font-weight: 500; color: #6B6E78; background: transparent; border: none;"
            )
            v_lbl = QLabel("—", wrap)
            v_lbl.setStyleSheet(
                "font-size: 13px; font-weight: 600; color: #1E1F24; background: transparent; border: none;"
            )
            v_lbl.setWordWrap(True)
            box.addWidget(k_lbl)
            box.addWidget(v_lbl)
            return wrap, v_lbl

        c_mode, self._sum_mode_val = make_kv("Тип руху")
        c_plane, self._sum_plane_val = make_kv("Площина руху")
        self._sum_a1_box, self._sum_a1_val = make_kv("Кути α₁")
        self._sum_a2_box, self._sum_a2_val = make_kv("Кути α₂")
        c_time, self._sum_time_val = make_kv("Час і вантаж")
        c_drives, self._sum_drives_val = make_kv("Пасивні приводи")

        grid.addWidget(c_mode, 0, 0)
        grid.addWidget(c_plane, 0, 1)
        grid.addWidget(self._sum_a1_box, 1, 0)
        grid.addWidget(self._sum_a2_box, 1, 1)
        grid.addWidget(c_time, 2, 0)
        grid.addWidget(c_drives, 2, 1)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        bf_lay.addLayout(grid)

        self._base_filled_wrap.hide()
        sc_lay.addWidget(self._base_filled_wrap)

        sec.addWidget(summary_card)
        return sec
    
    def _build_series_n_section(self, parent: QWidget) -> QWidget:
        wrap = QWidget(parent)
        sec = QVBoxLayout(wrap)
        sec.setContentsMargins(0, 0, 0, 0)
        sec.setSpacing(10)

        cap = QLabel("Значення n (через кому або діапазон)", wrap)
        cap.setObjectName("FieldLabel")
        sec.addWidget(cap)

        self._n_series_input = QLineEdit(wrap)
        self._n_series_input.setFixedHeight(42)
        self._n_series_input.setPlaceholderText("Напр.: 1, 2, 3, 5 або 1-6")
        self._n_series_input.setText("1-5")
        self._n_series_input.setProperty("invalid", False)
        self._n_series_input.textChanged.connect(self._on_n_series_text_changed)
        sec.addWidget(self._n_series_input)

        self._n_series_preview_lbl = QLabel("", wrap)
        self._n_series_preview_lbl.setObjectName("SubText")
        self._n_series_preview_lbl.setWordWrap(True)
        sec.addWidget(self._n_series_preview_lbl)

        ws_box = QVBoxLayout()
        ws_box.setContentsMargins(0, 4, 0, 0)
        ws_box.setSpacing(3)

        self._warm_start_chk = StyledCheckBox("Warm Start (послідовне уточнення)", parent=wrap)
        self._warm_start_chk.setChecked(True)
        ws_box.addWidget(self._warm_start_chk)

        ws_hint = QLabel(
            "Якщо увімкнено: кожне наступне n стартує з оптимального розв'язку попереднього n "
            "(нові гармоніки = 0). Інакше кожне n рахується незалежно з нуля (z̃ = 0).",
            wrap,
        )
        ws_hint.setObjectName("SubText")
        ws_hint.setWordWrap(True)
        ws_hint.setContentsMargins(28, 0, 0, 0)
        ws_box.addWidget(ws_hint)
        sec.addLayout(ws_box)

        self._compare_drives_chk = StyledCheckBox(
            "Порівняти з оптимізацією без пасивних приводів",
            parent=wrap,
        )
        self._compare_drives_chk.setChecked(False)
        self._compare_drives_chk.setEnabled(False)
        sec.addWidget(self._compare_drives_chk)
        return wrap

    def _build_compare_methods_section(self, parent: QWidget) -> QWidget:
        wrap = QWidget(parent)
        sec = QVBoxLayout(wrap)
        sec.setContentsMargins(0, 0, 0, 0)
        sec.setSpacing(10)

        methods_cap = QLabel("Методи для порівняння (щонайменше 2)", wrap)
        methods_cap.setObjectName("FieldLabel")
        sec.addWidget(methods_cap)

        self._method_checks: dict[str, StyledCheckBox] = {}
        m_col = QVBoxLayout()
        m_col.setContentsMargins(0, 0, 0, 0)
        m_col.setSpacing(6)
        for m_key, m_label in _ALL_METHODS:
            chk = StyledCheckBox(m_label, parent=wrap)
            chk.setChecked(True)
            self._method_checks[m_key] = chk
            m_col.addWidget(chk)
        sec.addLayout(m_col)

        n_cap = QLabel("Кількість гармонік n", wrap)
        n_cap.setObjectName("FieldLabel")
        sec.addWidget(n_cap)

        n_row = QHBoxLayout()
        n_row.setSpacing(12)
        self._compare_n_input = IntInput(
            min_val=1,
            max_val=20,
            placeholder="3",
            alignment=Qt.AlignmentFlag.AlignLeft,
            parent=wrap,
        )
        self._compare_n_input.setFixedWidth(104)
        self._compare_n_input.set_int_value(3)
        self._compare_n_input.valueChanged.connect(self._update_compare_n_preview)
        n_row.addWidget(self._compare_n_input)

        self._compare_z_size_lbl = QLabel("", wrap)
        self._compare_z_size_lbl.setStyleSheet("font-size: 14px; color: #62636C;")
        n_row.addWidget(self._compare_z_size_lbl)
        n_row.addStretch(1)
        sec.addLayout(n_row)

        ws_box = QVBoxLayout()
        ws_box.setContentsMargins(0, 4, 0, 0)
        ws_box.setSpacing(3)

        self._cmp_warm_start_chk = StyledCheckBox("Послідовно 1 → n (Warm Start)", parent=wrap)
        self._cmp_warm_start_chk.setChecked(False)
        ws_box.addWidget(self._cmp_warm_start_chk)

        ws_hint = QLabel(
            "Кожен метод окремо пройде кроки 1 … n із передачею розв'язку (інакше всі стартують із z̃ = 0).",
            wrap,
        )
        ws_hint.setObjectName("SubText")
        ws_hint.setWordWrap(True)
        ws_hint.setContentsMargins(28, 0, 0, 0)
        ws_box.addWidget(ws_hint)
        sec.addLayout(ws_box)
        return wrap

    def _format_angle_pair(self, start_rad: float, end_rad: float, compact: bool = False) -> str:
        s_txt = format_angle_value(start_rad, self._angle_unit, decimals_deg=1, decimals_rad=2)
        e_txt = format_angle_value(end_rad, self._angle_unit, decimals_deg=1, decimals_rad=2)
        sym = "°" if self._angle_unit == ANGLE_DEG else ""
        arrow = "\u2009→\u2009" if compact else " → "
        return f"{s_txt}{sym}{arrow}{e_txt}{sym}"

    def _angle_col_headers(self) -> tuple[str, str]:
        if self._angle_unit == ANGLE_DEG:
            return "α₁", "α₂"
        return "α₁ (рад)", "α₂ (рад)"

    def _build_angle_sets_section(self, parent: QWidget) -> QWidget:
        wrap = QWidget(parent)
        sec = QVBoxLayout(wrap)
        sec.setContentsMargins(0, 0, 0, 0)
        sec.setSpacing(10)

        hdr_row = QHBoxLayout()
        hdr_row.setContentsMargins(0, 0, 0, 0)
        hdr_row.setSpacing(6)

        self._angle_sets_cap_lbl = QLabel(
            f"Набори кутів ({angle_symbol(self._angle_unit)})",
            wrap,
        )
        self._angle_sets_cap_lbl.setObjectName("FieldLabel")
        hdr_row.addWidget(self._angle_sets_cap_lbl)
        hdr_row.addStretch(1)

        add_btn = QPushButton("+ Додати", wrap)
        add_btn.setObjectName("OutlineTealButton")
        add_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        add_btn.setFixedHeight(26)
        add_btn.setStyleSheet("font-size: 12px; padding: 0 9px;")
        add_btn.clicked.connect(self._on_add_angle_set_clicked)
        hdr_row.addWidget(add_btn)

        self._edit_angle_set_btn = QPushButton("Змінити", wrap)
        self._edit_angle_set_btn.setObjectName("SecondaryButton")
        self._edit_angle_set_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._edit_angle_set_btn.setFixedHeight(26)
        self._edit_angle_set_btn.setStyleSheet("font-size: 12px; padding: 0 9px;")
        self._edit_angle_set_btn.clicked.connect(self._on_edit_angle_set_clicked)
        hdr_row.addWidget(self._edit_angle_set_btn)

        self._remove_angle_set_btn = QPushButton("Видалити", wrap)
        self._remove_angle_set_btn.setObjectName("SecondaryButton")
        self._remove_angle_set_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._remove_angle_set_btn.setFixedHeight(26)
        self._remove_angle_set_btn.setStyleSheet("font-size: 12px; padding: 0 9px;")
        self._remove_angle_set_btn.clicked.connect(self._on_remove_angle_set_clicked)
        hdr_row.addWidget(self._remove_angle_set_btn)
        sec.addLayout(hdr_row)

        self._angle_sets_table = QTableWidget(0, 3, wrap)
        self._style_summary_table(self._angle_sets_table, compact=True, selectable=True)

        av_hdr = self._angle_sets_table.verticalHeader()
        if av_hdr is not None:
            av_hdr.setVisible(False)
            av_hdr.setDefaultSectionSize(34)
            av_hdr.setMinimumSectionSize(34)
        ah_hdr = self._angle_sets_table.horizontalHeader()
        if ah_hdr is not None:
            ah_hdr.setFixedHeight(32)
            ah_hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
            ah_hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
            ah_hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)

        self._angle_sets_table.cellDoubleClicked.connect(self._on_edit_angle_set_clicked)
        self._populate_default_angle_sets()
        sec.addWidget(self._angle_sets_table)

        note_lbl = QLabel(
            "Двічі клікніть рядок або натисніть \"Змінити\" для редагування. Інші параметри "
            "(маніпулятор, T₁, T₂, m, приводи) беруться з базової задачі.",
            wrap,
        )
        note_lbl.setObjectName("SubText")
        note_lbl.setWordWrap(True)
        sec.addWidget(note_lbl)

        n_cap = QLabel("Кількість гармонік n", wrap)
        n_cap.setObjectName("FieldLabel")
        sec.addWidget(n_cap)

        n_row = QHBoxLayout()
        n_row.setSpacing(12)
        self._angle_n_input = IntInput(
            min_val=1,
            max_val=20,
            placeholder="3",
            alignment=Qt.AlignmentFlag.AlignLeft,
            parent=wrap,
        )
        self._angle_n_input.setFixedWidth(104)
        self._angle_n_input.set_int_value(3)
        self._angle_n_input.valueChanged.connect(self._update_angle_n_preview)
        n_row.addWidget(self._angle_n_input)

        self._angle_z_size_lbl = QLabel("", wrap)
        self._angle_z_size_lbl.setStyleSheet("font-size: 14px; color: #62636C;")
        n_row.addWidget(self._angle_z_size_lbl)
        n_row.addStretch(1)
        sec.addLayout(n_row)

        ws_box = QVBoxLayout()
        ws_box.setContentsMargins(0, 4, 0, 0)
        ws_box.setSpacing(3)

        self._angle_warm_start_chk = StyledCheckBox("Послідовно 1 → n (Warm Start)", parent=wrap)
        self._angle_warm_start_chk.setChecked(False)
        ws_box.addWidget(self._angle_warm_start_chk)

        ws_hint = QLabel(
            "Кожен набір кутів пройде кроки 1 … n із передачею розв'язку (інакше старт із z̃ = 0).",
            wrap,
        )
        ws_hint.setObjectName("SubText")
        ws_hint.setWordWrap(True)
        ws_hint.setContentsMargins(28, 0, 0, 0)
        ws_box.addWidget(ws_hint)
        sec.addLayout(ws_box)

        self._angle_compare_drives_chk = StyledCheckBox(
            "Порівняти з оптимізацією без пасивних приводів",
            parent=wrap,
        )
        self._angle_compare_drives_chk.setChecked(False)
        self._angle_compare_drives_chk.setEnabled(False)
        sec.addWidget(self._angle_compare_drives_chk)
        return wrap

    def _save_angle_sets(self) -> None:
        payload = [
            {
                "label": spec.label,
                "alpha_1_start": spec.angles.alpha_1_start,
                "alpha_1_end": spec.angles.alpha_1_end,
                "alpha_2_start": spec.angles.alpha_2_start,
                "alpha_2_end": spec.angles.alpha_2_end,
            }
            for spec in self._angle_sets_data
        ]
        settings = QSettings("LinkLab", "LinkLab")
        settings.setValue("research/angle_sets_json", json.dumps(payload, ensure_ascii=False))
        settings.sync()

    def _load_saved_angle_sets(self) -> Optional[list[AngleSetSpec]]:
        settings = QSettings("LinkLab", "LinkLab")
        raw = settings.value("research/angle_sets_json", None)
        if not isinstance(raw, str):
            return None
        try:
            items = json.loads(raw)
            if not isinstance(items, list):
                return None
            loaded: list[AngleSetSpec] = []
            for item in items:
                if not isinstance(item, dict):
                    continue
                loaded.append(
                    AngleSetSpec(
                        label=str(item.get("label", "")).strip() or f"Набір {len(loaded) + 1}",
                        angles=BoundaryAngles(
                            alpha_1_start=float(item["alpha_1_start"]),
                            alpha_1_end=float(item["alpha_1_end"]),
                            alpha_2_start=float(item["alpha_2_start"]),
                            alpha_2_end=float(item["alpha_2_end"]),
                        ),
                    )
                )
            return loaded
        except (ValueError, KeyError, TypeError):
            return None

    def _populate_default_angle_sets(self) -> None:
        saved = self._load_saved_angle_sets()
        if saved is not None:
            self._angle_sets_data = saved
        else:
            self._angle_sets_data = [
                AngleSetSpec(
                    label=label,
                    angles=BoundaryAngles(
                        alpha_1_start=math.radians(a1_s),
                        alpha_1_end=math.radians(a1_e),
                        alpha_2_start=math.radians(a2_s),
                        alpha_2_end=math.radians(a2_e),
                    ),
                )
                for label, a1_s, a1_e, a2_s, a2_e in _DEFAULT_ANGLE_SETS_DEG
            ]
        self._refresh_angle_sets_table(select_row=0 if self._angle_sets_data else None)

    def _refresh_angle_sets_table(self, select_row: Optional[int] = None) -> None:
        tbl = self._angle_sets_table
        prev_row = tbl.currentRow() if select_row is None else select_row
        a1_h, a2_h = self._angle_col_headers()

        tbl.blockSignals(True)
        try:
            tbl.setHorizontalHeaderLabels(["Назва", a1_h, a2_h])
            self._align_table_headers(tbl, left_cols=(0, 1, 2))
            tbl.setRowCount(len(self._angle_sets_data))
            for row_i, spec in enumerate(self._angle_sets_data):
                ang = spec.angles
                vals = (
                    spec.label,
                    self._format_angle_pair(ang.alpha_1_start, ang.alpha_1_end),
                    self._format_angle_pair(ang.alpha_2_start, ang.alpha_2_end),
                )
                for col_i, txt in enumerate(vals):
                    item = QTableWidgetItem(txt)
                    item.setTextAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
                    tbl.setItem(row_i, col_i, item)
        finally:
            tbl.blockSignals(False)

        hh = tbl.horizontalHeader()
        header_h = hh.height() if hh is not None else 32
        rows_h = sum(tbl.rowHeight(r) for r in range(tbl.rowCount()))
        min_body_h = 34 if tbl.rowCount() == 0 else rows_h
        tbl.setFixedHeight(min(240, header_h + min_body_h + 2))

        has_rows = len(self._angle_sets_data) > 0
        self._edit_angle_set_btn.setEnabled(has_rows)
        self._remove_angle_set_btn.setEnabled(has_rows)
        if has_rows:
            target = prev_row if 0 <= prev_row < len(self._angle_sets_data) else len(self._angle_sets_data) - 1
            tbl.selectRow(target)

    def _next_angle_set_label(self) -> str:
        used = {s.label for s in self._angle_sets_data}
        idx = len(self._angle_sets_data) + 1
        while f"Набір {idx}" in used:
            idx += 1
        return f"Набір {idx}"

    def _on_add_angle_set_clicked(self) -> None:
        default_name = self._next_angle_set_label()
        dlg = _AngleSetDialog(
            angle_unit=self._angle_unit,
            initial_label=default_name,
            initial_angles=None,
            title="Новий набір кутів",
            confirm_text="Додати",
            parent=self,
        )
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        spec = dlg.result_spec()
        if spec is None:
            return
        if not spec.label:
            spec = AngleSetSpec(label=default_name, angles=spec.angles)
        self._angle_sets_data.append(spec)
        self._save_angle_sets()
        self._clear_validation()
        self._refresh_angle_sets_table(select_row=len(self._angle_sets_data) - 1)
        self._mark_stale("angle_sets")

    def _on_edit_angle_set_clicked(self, *_args: object) -> None:
        if not self._angle_sets_data:
            return
        row = self._angle_sets_table.currentRow()
        if not (0 <= row < len(self._angle_sets_data)):
            row = 0
        cur = self._angle_sets_data[row]
        dlg = _AngleSetDialog(
            angle_unit=self._angle_unit,
            initial_label=cur.label,
            initial_angles=cur.angles,
            title="Редагувати набір кутів",
            confirm_text="Зберегти",
            parent=self,
        )
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        spec = dlg.result_spec()
        if spec is None:
            return
        if not spec.label:
            spec = AngleSetSpec(label=cur.label, angles=spec.angles)
        self._angle_sets_data[row] = spec
        self._save_angle_sets()
        self._clear_validation()
        self._refresh_angle_sets_table(select_row=row)
        self._mark_stale("angle_sets")

    def _on_remove_angle_set_clicked(self) -> None:
        if not self._angle_sets_data:
            return
        row = self._angle_sets_table.currentRow()
        if not (0 <= row < len(self._angle_sets_data)):
            row = len(self._angle_sets_data) - 1

        spec = self._angle_sets_data[row]
        ang = spec.angles
        a1_txt = self._format_angle_pair(ang.alpha_1_start, ang.alpha_1_end)
        a2_txt = self._format_angle_pair(ang.alpha_2_start, ang.alpha_2_end)
        dlg = ConfirmDeleteDialog(
            spec.label,
            self.assets_dir,
            parent=self,
            subtitle=f"α₁: {a1_txt} · α₂: {a2_txt}\nНабір буде видалено зі списку.",
        )
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return

        del self._angle_sets_data[row]
        self._save_angle_sets()
        self._refresh_angle_sets_table(select_row=min(row, len(self._angle_sets_data) - 1))
        self._mark_stale("angle_sets")

    def _collect_angle_sets(self) -> Optional[list[AngleSetSpec]]:
        if len(self._angle_sets_data) < 2:
            self._show_error("Для дослідження за кутами додайте щонайменше 2 набори крайових кутів.")
            return None

        specs: list[AngleSetSpec] = []
        used_labels: set[str] = set()
        for row_i, raw_spec in enumerate(self._angle_sets_data):
            label = raw_spec.label.strip() or f"Набір {row_i + 1}"
            if label in used_labels:
                label = f"{label} ({row_i + 1})"
            used_labels.add(label)
            specs.append(AngleSetSpec(label=label, angles=raw_spec.angles))
        return specs
    
    def _build_advanced_section(self, parent: QWidget) -> CollapsibleSection:
        section = CollapsibleSection(
            "Додаткові налаштування",
            self.assets_dir,
            expanded=False,
            parent=parent,
        )
        content = section.content
        lay = section.content_layout

        # Основні параметри чисельного розрахунку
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
            "(для k-ї гармоніки зменшується в k разів). Задайте фіксований Seed, щоб усі методи "
            "під час порівняння отримували однакові випадкові стартові точки.",
            content,
        )
        ms_note.setObjectName("SubText")
        ms_note.setWordWrap(True)
        lay.addWidget(ms_note)

        # Обмеження на рух (необов'язкові)
        lim_title = QLabel("Обмеження на рух (необов'язкові)", content)
        lim_title.setObjectName("TealHeader")
        lay.addWidget(lim_title)

        lim_grid = QGridLayout()
        lim_grid.setHorizontalSpacing(10)
        lim_grid.setVerticalSpacing(10)

        a_sym = angle_symbol(self._angle_unit)
        v_sym = velocity_symbol(self._angle_unit)
        self._lim_a1 = RangeInput(a_sym, "мін", "макс", parent=content)
        self._lim_a2 = RangeInput(a_sym, "мін", "макс", parent=content)
        self._lim_da1 = UnitNumberInput(v_sym, "без обмежень", parent=content)
        self._lim_da2 = UnitNumberInput(v_sym, "без обмежень", parent=content)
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
    # Права панель: вкладки результатів + банер застарілості
    # ------------------------------------------------------------------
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

        btn = QPushButton("Запустити", banner)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setFixedHeight(36)
        btn.setStyleSheet(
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
        btn.clicked.connect(self._on_run_clicked)
        lay.addWidget(btn)
        return banner

    def _connect_stale_signals(self) -> None:
        # Метод оптимізації впливає на "Серію за n" та "Набори кутів"
        self._method_combo.currentIndexChanged.connect(lambda _idx: self._mark_stale("single_method"))

        # Параметри лише для "Серії за n"
        for w in self._series_n_wrap.findChildren(QLineEdit):
            w.textChanged.connect(lambda _txt: self._mark_stale("series_n"))
        for w in self._series_n_wrap.findChildren(StyledCheckBox):
            w.toggled.connect(lambda _chk: self._mark_stale("series_n"))

        # Параметри лише для "Порівняння методів"
        for w in self._compare_methods_wrap.findChildren(QLineEdit):
            w.textChanged.connect(lambda _txt: self._mark_stale("compare_methods"))
        for w in self._compare_methods_wrap.findChildren(StyledCheckBox):
            w.toggled.connect(lambda _chk: self._mark_stale("compare_methods"))

        # Параметри лише для "Наборів кутів"
        for w in self._angle_sets_wrap.findChildren(QLineEdit):
            w.textChanged.connect(lambda _txt: self._mark_stale("angle_sets"))
        for w in self._angle_sets_wrap.findChildren(StyledCheckBox):
            w.toggled.connect(lambda _chk: self._mark_stale("angle_sets"))

        # Спільні додаткові налаштування
        for w in self._advanced_section.findChildren(QLineEdit):
            w.textChanged.connect(lambda _txt: self._mark_stale("all"))
        for w in self._advanced_section.findChildren(CleanComboBox):
            w.currentIndexChanged.connect(lambda _idx: self._mark_stale("all"))

    def _mark_stale(self, scope: str) -> None:
        if self._suppress_stale:
            return
        if scope in ("series_n", "single_method", "both", "all") and self._last_series is not None:
            self._series_stale = True
        if scope in ("compare_methods", "both", "all") and self._last_compare is not None:
            self._compare_stale = True
        if scope in ("angle_sets", "single_method", "both", "all") and self._last_angles is not None:
            self._angles_stale = True
        self._sync_stale_banner()

    def _apply_research_mode(self, mode: str) -> None:
        self._active_mode = mode
        is_series = mode == "series_n"
        is_compare = mode == "compare_methods"
        is_angles = mode == "angle_sets"
        self._method_combo.setVisible(not is_compare)
        self._compare_hdr_lbl.setVisible(is_compare)
        self._series_n_wrap.setVisible(is_series)
        self._compare_methods_wrap.setVisible(is_compare)
        self._angle_sets_wrap.setVisible(is_angles)
        self._sum_a1_box.setVisible(not is_angles)
        self._sum_a2_box.setVisible(not is_angles)
        self._clear_validation()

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
        h_lay = QHBoxLayout(header)
        h_lay.setContentsMargins(16, 10, 16, 10)
        h_lay.setSpacing(6)

        self._right_tab_btns: dict[str, QPushButton] = {}
        for key, label in (
            ("results", "Результати"),
            ("plots", "Графіки"),
        ):
            btn = QPushButton(label, header)
            btn.setObjectName("ResultTab")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setFixedHeight(36)
            btn.clicked.connect(lambda _checked=False, k=key: self._set_right_tab(k))
            self._right_tab_btns[key] = btn
            h_lay.addWidget(btn)

        h_lay.addStretch(1)

        self._export_btn = QPushButton(header)
        self._export_btn.setObjectName("IconButton")
        self._export_btn.setFixedSize(40, 38)
        self._export_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._export_btn.setIcon(load_icon(self.assets_dir, "download.svg", 17, TEAL["links"]))
        self._export_btn.setIconSize(icon_size(17))
        self._export_btn.setToolTip("Експорт результатів дослідження (TXT, CSV)")
        self._export_btn.setEnabled(False)
        self._export_btn.clicked.connect(self._on_export_clicked)
        h_lay.addWidget(self._export_btn)

        layout.addWidget(header)

        self._stale_banner = self._build_stale_banner(card)
        stale_wrap = QWidget(card)
        stale_wrap_lay = QVBoxLayout(stale_wrap)
        stale_wrap_lay.setContentsMargins(16, 12, 16, 0)
        stale_wrap_lay.setSpacing(0)
        stale_wrap_lay.addWidget(self._stale_banner)
        self._stale_banner_wrap = stale_wrap
        self._stale_banner_wrap.hide()
        layout.addWidget(self._stale_banner_wrap)

        self._right_stack = QStackedWidget(card)

        # Індекс 0: порожній стан
        empty = QWidget()
        e_lay = QVBoxLayout(empty)
        e_lay.setContentsMargins(28, 24, 28, 24)
        e_lay.addStretch(1)
        self._empty_lbl = QLabel("Оберіть базову задачу та запустіть дослідження.", empty)
        self._empty_lbl.setStyleSheet("font-size: 15px; color: #62636C;")
        self._empty_lbl.setWordWrap(True)
        self._empty_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        e_lay.addWidget(self._empty_lbl)
        e_lay.addStretch(1)
        self._right_stack.addWidget(empty)

        # Індекс 1: вкладка "Результати" (метрики + таблиця активного експерименту)
        self._results_scroll = QScrollArea()
        self._results_scroll.setWidgetResizable(True)
        self._results_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._results_container = QWidget()
        self._results_container.setMinimumWidth(0)
        self._results_layout = QVBoxLayout(self._results_container)
        self._results_layout.setContentsMargins(20, 18, 20, 24)
        self._results_layout.setSpacing(14)
        self._results_scroll.setWidget(self._results_container)
        self._right_stack.addWidget(self._results_scroll)

        # Індекс 2: вкладка "Графіки" (графік активного експерименту)
        self._plots_scroll = QScrollArea()
        self._plots_scroll.setWidgetResizable(True)
        self._plots_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._plots_container = QWidget()
        self._plots_container.setMinimumWidth(0)
        self._plots_layout = QVBoxLayout(self._plots_container)
        self._plots_layout.setContentsMargins(20, 20, 20, 28)
        self._plots_layout.setSpacing(16)
        self._plots_scroll.setWidget(self._plots_container)
        self._right_stack.addWidget(self._plots_scroll)

        layout.addWidget(self._right_stack, 1)
        self._set_right_tab("results")
        return card

    def _has_active_data(self) -> bool:
        if self._active_mode == "series_n":
            return self._last_series is not None
        if self._active_mode == "compare_methods":
            return self._last_compare is not None
        return self._last_angles is not None

    def _sync_stale_banner(self) -> None:
        if self._active_mode == "series_n":
            show = self._last_series is not None and self._series_stale
        elif self._active_mode == "compare_methods":
            show = self._last_compare is not None and self._compare_stale
        else:
            show = self._last_angles is not None and self._angles_stale
        self._stale_banner_wrap.setVisible(show)

    def _on_research_mode_changed(self, mode: str) -> None:
        self._apply_research_mode(mode)
        self._render_active_mode_output()

    def _set_right_tab(self, key: str) -> None:
        self._active_right_tab = key
        for tab_key, btn in self._right_tab_btns.items():
            btn.setProperty("active", tab_key == key)
            btn.style().unpolish(btn)
            btn.style().polish(btn)

        has_data = self._has_active_data()
        self._export_btn.setEnabled(has_data)
        if not has_data:
            self._right_stack.setCurrentIndex(0)
            if self._active_mode == "series_n":
                self._empty_lbl.setText("Оберіть базову задачу та запустіть серію за n.")
            elif self._active_mode == "compare_methods":
                self._empty_lbl.setText("Оберіть базову задачу та запустіть порівняння методів.")
            else:
                self._empty_lbl.setText("Оберіть базову задачу та запустіть дослідження за наборами кутів.")
        else:
            self._right_stack.setCurrentIndex(1 if key == "results" else 2)
        self._sync_stale_banner()

    def _render_active_mode_output(self) -> None:
        """Відображає результати та графіки для поточного обраного типу експерименту."""
        for card in self._active_plot_cards:
            card.close_figure()
        self._active_plot_cards.clear()
        self._clear_layout(self._results_layout)
        self._clear_layout(self._plots_layout)
        self._open_calc_btn = None
        self._selected_hint_lbl = None

        if self._active_mode == "series_n" and self._last_series is not None:
            self._render_series_views(self._last_series)
        elif self._active_mode == "compare_methods" and self._last_compare is not None:
            self._render_compare_views(self._last_compare)
        elif self._active_mode == "angle_sets" and self._last_angles is not None:
            self._render_angle_series_views(self._last_angles)

        self._set_right_tab(self._active_right_tab)
        
    # ------------------------------------------------------------------
    # Синхронізація даних, одиниць кутів і базової задачі
    # ------------------------------------------------------------------
    def refresh_data(self) -> None:
        self._records = self.db.list_all()
        self.refresh_presets()
        self._run_btn.setEnabled(len(self._records) > 0)
        self._render_base_summary()

    def refresh_presets(self) -> None:
        prev_key = str(self._preset_combo.currentData() or "")
        self._preset_lookup = {}
        self._preset_combo.blockSignals(True)
        try:
            self._preset_combo.clear()
            self._preset_combo.addItem("Оберіть збережений сценарій…", "")
            for rec in self.db.list_presets():
                if rec.id is None:
                    continue
                key = f"user:{rec.id}"
                self._preset_lookup[key] = rec
                self._preset_combo.addItem(rec.name, key)
            found = self._preset_combo.findData(prev_key) if prev_key else -1
            self._preset_combo.setCurrentIndex(found if found >= 0 else 0)
        finally:
            self._preset_combo.blockSignals(False)

    def set_angle_unit(self, unit: str) -> None:
        new_unit = normalize_angle_unit(unit)
        old_unit = self._angle_unit
        self._angle_unit = new_unit

        a_sym = angle_symbol(new_unit)
        v_sym = velocity_symbol(new_unit)
        
        self._lim_a1.set_unit(a_sym)
        self._lim_a2.set_unit(a_sym)
        self._lim_da1.set_unit(v_sym)
        self._lim_da2.set_unit(v_sym)
        self._angle_sets_cap_lbl.setText(f"Набори кутів ({a_sym})")
        
        if old_unit != new_unit:
            self._suppress_stale = True
            try:
                for rng in (self._lim_a1, self._lim_a2):
                    lo, hi = rng.values()
                    new_lo = (
                        round_angle_for_input(convert_angle(lo, old_unit, new_unit), new_unit)
                        if lo is not None
                        else None
                    )
                    new_hi = (
                        round_angle_for_input(convert_angle(hi, old_unit, new_unit), new_unit)
                        if hi is not None
                        else None
                    )
                    rng.set_values(new_lo, new_hi)
                for inp in (self._lim_da1, self._lim_da2):
                    val = inp.value()
                    if val is not None:
                        inp.set_value(round_angle_for_input(convert_angle(val, old_unit, new_unit), new_unit))
            finally:
                self._suppress_stale = False
            self._refresh_angle_sets_table()

        self._render_base_summary()

        if (
            (
                self._active_mode == "compare_methods"
                and self._last_compare is not None
                and self._last_compare.setup.has_drives()
            )
            or (self._active_mode == "angle_sets" and self._last_angles is not None)
        ):
            self._render_active_mode_output()

    def sync_initial_from_calculation(self) -> None:
        """Автоматично підтягує заповнену форму з "Розрахунку", якщо базову задачу ще не обрано."""
        if self._base_config is not None or self._get_calculation_config is None:
            return
        cfg = self._get_calculation_config()
        ang = cfg.get("angles_deg") or {}
        if all(ang.get(k) is not None for k in ("alpha_1_start", "alpha_1_end", "alpha_2_start", "alpha_2_end")):
            self._apply_base_config(cfg, 'З "Розрахунку"', reset_preset_combo=True)

    def pull_from_calculation(self) -> None:
        if self._get_calculation_config is None:
            return
        cfg = self._get_calculation_config()
        self._apply_base_config(cfg, 'З "Розрахунку"', reset_preset_combo=True)
        self.toastRequested.emit("Базову задачу оновлено", 'Скопійовано з вкладки "Розрахунок"')

    def _on_preset_activated(self, index: int) -> None:
        key = str(self._preset_combo.itemData(index) or "")
        rec = self._preset_lookup.get(key)
        if rec is None:
            return
        self._apply_base_config(dict(rec.config), "Сценарій", reset_preset_combo=False)
        self.toastRequested.emit("Базову задачу обрано", rec.name)

    def _on_import_clicked(self) -> None:
        path_str, _ = QFileDialog.getOpenFileName(
            self,
            "Імпорт базової задачі",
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
        fname = Path(path_str).name
        self._apply_base_config(cfg, f"JSON: {fname}", reset_preset_combo=True)
        self.toastRequested.emit("Базову задачу імпортовано", fname)

    def _apply_base_config(
        self,
        cfg: dict[str, Any],
        source_label: str,
        reset_preset_combo: bool,
    ) -> None:
        self._clear_validation()
        self._base_config = dict(cfg)
        self._base_source_label = source_label

        self._suppress_stale = True
        try:
            if reset_preset_combo:
                self._preset_combo.blockSignals(True)
                self._preset_combo.setCurrentIndex(0)
                self._preset_combo.blockSignals(False)

            m_key = cfg.get("method_key")
            if m_key:
                idx = self._method_combo.findData(str(m_key))
                if idx >= 0:
                    self._method_combo.setCurrentIndex(idx)

            n_cfg = cfg.get("n_harmonics")
            if n_cfg is not None and 1 <= int(n_cfg) <= 20:
                self._compare_n_input.set_int_value(int(n_cfg))
                self._angle_n_input.set_int_value(int(n_cfg))

            self._num_points_input.set_int_value(int(cfg.get("num_points") or 200))
            self._max_iter_input.set_int_value(int(cfg.get("max_iter") or 200))
            tol_v = cfg.get("tol")
            self._tol_input.set_text(_fmt_tol(float(tol_v) if tol_v is not None else None))
            hs_key = str(cfg.get("harmonic_scaling") or "none")
            hs_idx = self._harmonic_scaling_combo.findData(hs_key)
            self._harmonic_scaling_combo.setCurrentIndex(hs_idx if hs_idx >= 0 else 0)

            restarts = cfg.get("restarts")
            self._restarts_input.set_int_value(int(restarts) if restarts is not None else 0)
            self._seed_input.set_int_value(cfg.get("seed"))
            scale_v = cfg.get("start_scale")
            self._start_scale_input.set_value(float(scale_v) if scale_v is not None else 0.1)
            self._sync_multistart_fields()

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

            raw_lim = cfg.get("limits")
            lim: dict[str, Any] = raw_lim if isinstance(raw_lim, dict) else {}
            self._lim_a1.set_values(_deg_to_ui(lim.get("alpha_1_min_deg")), _deg_to_ui(lim.get("alpha_1_max_deg")))
            self._lim_a2.set_values(_deg_to_ui(lim.get("alpha_2_min_deg")), _deg_to_ui(lim.get("alpha_2_max_deg")))
            self._lim_da1.set_value(_rad_to_ui(lim.get("max_d_alpha_1")))
            self._lim_da2.set_value(_rad_to_ui(lim.get("max_d_alpha_2")))
            self._lim_u1.set_value(lim.get("max_u_1"))
            self._lim_u2.set_value(lim.get("max_u_2"))

            has_drives = self._config_has_drives(cfg)
            self._compare_drives_chk.setEnabled(has_drives)
            self._compare_drives_chk.setChecked(bool(cfg.get("compare_without_drives", False)) and has_drives)
            self._angle_compare_drives_chk.setEnabled(has_drives)
            self._angle_compare_drives_chk.setChecked(bool(cfg.get("compare_without_drives", False)) and has_drives)
        finally:
            self._suppress_stale = False

        self._render_base_summary()
        self._update_n_series_preview()
        self._update_compare_n_preview()
        self._update_angle_n_preview()
        self._mark_stale("all")

    def _sync_multistart_fields(self) -> None:
        restarts = self._restarts_input.int_value()
        active = restarts is not None and restarts > 0
        self._seed_input.setEnabled(active)
        self._start_scale_input.setEnabled(active)
        if not active:
            self._seed_input.set_invalid(False)
            self._start_scale_input.set_invalid(False)

    @staticmethod
    def _config_has_drives(cfg: dict[str, Any]) -> bool:
        mode = str(cfg.get("mode", "cycle"))
        u1 = cfg.get("use_drive_1")
        u2 = cfg.get("use_drive_2")
        if u1 is None:
            u1 = cfg.get("drive_1") is not None if mode == "cycle" else False
        if u2 is None:
            u2 = cfg.get("drive_2") is not None if mode == "cycle" else False
        return bool(u1 or u2)

    @staticmethod
    def _config_g(cfg: dict[str, Any]) -> float:
        g_v = cfg.get("g")
        if g_v is not None and float(g_v) == 0.0:
            return 0.0
        return 9.81

    def _resolve_manipulator(self, cfg: dict[str, Any]) -> Optional[ManipulatorRecord]:
        if not self._records:
            return None
        m_id = cfg.get("manipulator_id")
        if m_id is not None:
            for rec in self._records:
                if rec.id == m_id:
                    return rec
        m_name = cfg.get("manipulator_name")
        if m_name:
            low = str(m_name).lower()
            for rec in self._records:
                if rec.name.lower() == low:
                    return rec
        return self._records[0]

    def _render_base_summary(self) -> None:
        if self._base_config is None:
            self._base_empty_lbl.show()
            self._base_filled_wrap.hide()
            return

        self._base_empty_lbl.hide()
        self._base_filled_wrap.show()

        cfg = self._base_config
        rec = self._resolve_manipulator(cfg)
        self._sum_manip_lbl.setText(rec.name if rec is not None else "Маніпулятор не знайдено")

        badge = self._base_source_label or "Базова задача"
        self._sum_source_chip.setToolTip(badge)
        if badge.startswith("JSON: ") and len(badge) > 22:
            self._sum_source_chip.setText(badge[:19] + "…")
        else:
            self._sum_source_chip.setText(badge)

        mode_names = {"cycle": "Повний цикл", "phase1": "Лише фаза 1", "phase2": "Лише фаза 2"}
        mode = str(cfg.get("mode", "cycle"))
        self._sum_mode_val.setText(mode_names.get(mode, mode))

        is_horiz = self._config_g(cfg) == 0.0
        self._sum_plane_val.setText("Горизонтальна (g = 0)" if is_horiz else "Вертикальна (g = 9.81)")

        ang = cfg.get("angles_deg") or {}
        a_sym = angle_symbol(self._angle_unit)

        def fmt_deg(val: Any) -> str:
            if val is None:
                return "—"
            return format_angle_value(math.radians(float(val)), self._angle_unit, decimals_deg=1, decimals_rad=2)

        self._sum_a1_val.setText(f"{fmt_deg(ang.get('alpha_1_start'))} → {fmt_deg(ang.get('alpha_1_end'))} {a_sym}")
        self._sum_a2_val.setText(f"{fmt_deg(ang.get('alpha_2_start'))} → {fmt_deg(ang.get('alpha_2_end'))} {a_sym}")

        phase_parts: list[str] = []
        if mode in ("cycle", "phase1"):
            t1 = cfg.get("T_1")
            phase_parts.append(f"T₁ = {format_clean_float(float(t1))} с" if t1 is not None else "T₁ = —")
        if mode in ("cycle", "phase2"):
            t2 = cfg.get("T_2")
            phase_parts.append(f"T₂ = {format_clean_float(float(t2))} с" if t2 is not None else "T₂ = —")
        if mode in ("cycle", "phase1"):
            m = cfg.get("payload_mass")
            phase_parts.append(f"m = {format_clean_float(float(m))} кг" if m is not None else "m = —")
        elif mode == "phase2":
            phase_parts.append("без вантажу")
        self._sum_time_val.setText(" · ".join(phase_parts) if phase_parts else "—")

        u1 = cfg.get("use_drive_1")
        u2 = cfg.get("use_drive_2")
        if u1 is None:
            u1 = cfg.get("drive_1") is not None if mode == "cycle" else False
        if u2 is None:
            u2 = cfg.get("drive_2") is not None if mode == "cycle" else False
        if u1 or u2:
            d_list = [name for flag, name in ((u1, "O₁"), (u2, "O₂")) if flag]
            self._sum_drives_val.setText(", ".join(d_list))
            self._sum_drives_val.setStyleSheet(
                f"font-size: 13px; font-weight: 600; color: {TEAL['links']}; background: transparent; border: none;"
            )
        else:
            self._sum_drives_val.setText("Вимкнено")
            self._sum_drives_val.setStyleSheet(
                "font-size: 13px; font-weight: 500; color: #6B6E78; background: transparent; border: none;"
            )

    # ------------------------------------------------------------------
    # Валідація та збір ExperimentSetup
    # ------------------------------------------------------------------
    def _on_n_series_text_changed(self) -> None:
        if self._n_series_input.property("invalid"):
            self._n_series_input.setProperty("invalid", False)
            self._n_series_input.setToolTip("")
            self._n_series_input.style().unpolish(self._n_series_input)
            self._n_series_input.style().polish(self._n_series_input)
        self._update_n_series_preview()

    def _update_n_series_preview(self) -> None:
        raw = self._n_series_input.text().strip()
        if not raw:
            self._n_series_preview_lbl.setText("Введіть список або діапазон цілих чисел від 1 до 20.")
            return
        vals, err = parse_n_series(raw)
        if err:
            self._n_series_preview_lbl.setText(err)
            return
        mode = str((self._base_config or {}).get("mode", "cycle"))
        mult = 8 if mode == "cycle" else 4
        sizes = ", ".join(str(v) for v in vals)
        self._n_series_preview_lbl.setText(
            f"Запусків: {len(vals)} (n = {sizes}; розмір z від {mult * vals[0]} до {mult * vals[-1]})"
        )

    def _update_compare_n_preview(self) -> None:
        mode = str((self._base_config or {}).get("mode", "cycle"))
        mult = 8 if mode == "cycle" else 4
        n_val = self._compare_n_input.int_value()
        if n_val is None or n_val < 1:
            self._compare_z_size_lbl.setText(f"розмір z = {mult}n")
        else:
            self._compare_z_size_lbl.setText(f"розмір z = {mult}n = {mult * n_val}")

    def _update_angle_n_preview(self) -> None:
        mode = str((self._base_config or {}).get("mode", "cycle"))
        mult = 8 if mode == "cycle" else 4
        n_val = self._angle_n_input.int_value()
        if n_val is None or n_val < 1:
            self._angle_z_size_lbl.setText(f"розмір z = {mult}n")
        else:
            self._angle_z_size_lbl.setText(f"розмір z = {mult}n = {mult * n_val}")

    def _clear_validation(self) -> None:
        self._error_banner.hide()
        self._error_banner.clear()
        self._error_banner_wrap.hide()
        if self._n_series_input.property("invalid"):
            self._n_series_input.setProperty("invalid", False)
            self._n_series_input.setToolTip("")
            self._n_series_input.style().unpolish(self._n_series_input)
            self._n_series_input.style().polish(self._n_series_input)
        for w in (
            self._compare_n_input,
            self._angle_n_input,           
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
        ):
            w.set_invalid(False)

    def _show_error(self, message: str) -> None:
        self._error_banner.setText(message)
        self._error_banner.show()
        self._error_banner_wrap.show()

    def _collect_base_and_solver_inputs(
        self,
    ) -> Optional[tuple[ManipulatorRecord, ExperimentSetup, OptimizerOptions]]:
        if self._base_config is None:
            self._show_error(
                'Спочатку оберіть базову задачу (сценарій, JSON або кнопку З "Розрахунку").'
            )
            return None

        cfg = self._base_config
        rec = self._resolve_manipulator(cfg)
        if rec is None:
            self._show_error('У базі немає жодного маніпулятора. Створіть його на вкладці "Маніпулятори".')
            return None

        mode = str(cfg.get("mode", "cycle"))
        if mode not in ("cycle", "phase1", "phase2"):
            mode = "cycle"

        ang = cfg.get("angles_deg") or {}
        if any(ang.get(k) is None for k in ("alpha_1_start", "alpha_1_end", "alpha_2_start", "alpha_2_end")):
            self._show_error("У базовій задачі не задано всі крайові кути α₁ та α₂.")
            return None

        t1_val = 1.0
        t2_val = 1.0
        mass_val = 0.0
        if mode in ("cycle", "phase1"):
            if cfg.get("T_1") is None or float(cfg["T_1"]) <= 0:
                self._show_error("У базовій задачі не задано додатну тривалість фази 1 (T₁).")
                return None
            t1_val = float(cfg["T_1"])
            if cfg.get("payload_mass") is None or float(cfg["payload_mass"]) < 0:
                self._show_error("У базовій задачі не задано коректну масу вантажу m.")
                return None
            mass_val = float(cfg["payload_mass"])
        if mode in ("cycle", "phase2"):
            if cfg.get("T_2") is None or float(cfg["T_2"]) <= 0:
                self._show_error("У базовій задачі не задано додатну тривалість фази 2 (T₂).")
                return None
            t2_val = float(cfg["T_2"])

        def build_drive(joint: int) -> Optional[PassiveDriveSetup]:
            flag = cfg.get(f"use_drive_{joint}")
            d_cfg = cfg.get(f"drive_{joint}")
            if flag is None:
                flag = d_cfg is not None if mode == "cycle" else False
            if not flag:
                return None

            bounds = (
                ((rec.c1_min, rec.c1_max), (rec.theta1_min, rec.theta1_max), (rec.k1_min, rec.k1_max))
                if joint == 1
                else ((rec.c2_min, rec.c2_max), (rec.theta2_min, rec.theta2_max), (rec.k2_min, rec.k2_max))
            )
            d_dict = d_cfg if isinstance(d_cfg, dict) else {}
            use_mid = bool(cfg.get("use_drive_midpoints", False))
            vals: list[float] = []
            for key, (lo, hi) in zip(("c", "theta", "k"), bounds):
                raw_v = d_dict.get(key)
                if raw_v is None:
                    if use_mid:
                        vals.append((lo + hi) / 2.0)
                    else:
                        raise ValueError(
                            f"У базовій задачі не заповнено стартове значення {key}{joint} для пасивного приводу."
                        )
                else:
                    fv = float(raw_v)
                    bound_tol = 1e-4 if key == "theta" else 1e-6
                    if fv < lo - bound_tol or fv > hi + bound_tol:
                        raise ValueError(
                            f"Стартове значення {key}{joint} у базовій задачі виходить за межі маніпулятора."
                        )
                    vals.append(min(max(fv, lo), hi))

            return rec.make_drive_setup(
                joint,
                PassiveDrive(vals[0], vals[1], vals[2]),
                optimize_c=bool(d_dict.get("optimize_c", True)),
                optimize_theta=bool(d_dict.get("optimize_theta", True)),
                optimize_k=bool(d_dict.get("optimize_k", True)),
            )

        try:
            d1_setup = build_drive(1)
            d2_setup = build_drive(2)
        except ValueError as exc:
            self._show_error(str(exc))
            return None

        errors: list[str] = []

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

        ang_rad = cfg.get("angles_rad")
        if (
            isinstance(ang_rad, dict)
            and all(
                ang_rad.get(k) is not None
                for k in ("alpha_1_start", "alpha_1_end", "alpha_2_start", "alpha_2_end")
            )
        ):
            angles = BoundaryAngles(
                alpha_1_start=float(ang_rad["alpha_1_start"]),
                alpha_1_end=float(ang_rad["alpha_1_end"]),
                alpha_2_start=float(ang_rad["alpha_2_start"]),
                alpha_2_end=float(ang_rad["alpha_2_end"]),
            )
        else:
            angles = BoundaryAngles(
                alpha_1_start=math.radians(float(ang["alpha_1_start"])),
                alpha_1_end=math.radians(float(ang["alpha_1_end"])),
                alpha_2_start=math.radians(float(ang["alpha_2_start"])),
                alpha_2_end=math.radians(float(ang["alpha_2_end"])),
            )

        g_val = self._config_g(cfg)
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
        return rec, setup, options

    # ------------------------------------------------------------------
    # Запуск і завершення фонових воркерів
    # ------------------------------------------------------------------
    def _on_run_clicked(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return

        self._clear_validation()
        common = self._collect_base_and_solver_inputs()
        if common is None:
            return
        rec, setup, options = common

        if self._active_mode == "series_n":
            n_values, n_err = parse_n_series(self._n_series_input.text())
            if n_err:
                self._n_series_input.setProperty("invalid", True)
                self._n_series_input.setToolTip(n_err)
                self._n_series_input.style().unpolish(self._n_series_input)
                self._n_series_input.style().polish(self._n_series_input)
                self._show_error(n_err)
                return

            worker: Union[SeriesNWorker, MethodsCompareWorker, AngleSeriesWorker] = SeriesNWorker(
                manipulator_record=rec,
                setup=setup,
                n_values=n_values,
                warm_start=self._warm_start_chk.isChecked(),
                options=options,
                method_name=self._method_combo.currentText(),
                compare_without_drives=self._compare_drives_chk.isChecked(),
                parent=self,
            )
            worker.completed.connect(self._on_series_completed)
        elif self._active_mode == "compare_methods":
            selected_methods = [
                (m_key, m_label)
                for m_key, m_label in _ALL_METHODS
                if self._method_checks[m_key].isChecked()
            ]
            if len(selected_methods) < 2:
                self._show_error("Для порівняння оберіть щонайменше 2 методи оптимізації.")
                return

            n_val = self._compare_n_input.int_value()
            if n_val is None or n_val < 1 or n_val > 20:
                self._compare_n_input.set_invalid(True, "Кількість гармонік n має бути від 1 до 20.")
                self._show_error("Вкажіть кількість гармонік n (ціле число від 1 до 20).")
                return

            worker = MethodsCompareWorker(
                manipulator_record=rec,
                setup=setup,
                n_harmonics=n_val,
                methods=selected_methods,
                options=options,
                warm_start=self._cmp_warm_start_chk.isChecked(),
                parent=self,
            )
            worker.completed.connect(self._on_compare_completed)
        else:
            angle_specs = self._collect_angle_sets()
            if angle_specs is None:
                return

            n_val = self._angle_n_input.int_value()
            if n_val is None or n_val < 1 or n_val > 20:
                self._angle_n_input.set_invalid(True, "Кількість гармонік n має бути від 1 до 20.")
                self._show_error("Вкажіть кількість гармонік n (ціле число від 1 до 20).")
                return

            worker = AngleSeriesWorker(
                manipulator_record=rec,
                base_setup=setup,
                angle_sets=angle_specs,
                n_harmonics=n_val,
                options=options,
                method_name=self._method_combo.currentText(),
                warm_start=self._angle_warm_start_chk.isChecked(),
                compare_without_drives=self._angle_compare_drives_chk.isChecked(),
                parent=self,
            )
            worker.completed.connect(self._on_angles_completed)
            
        self._run_btn.setEnabled(False)
        self._progress_dialog = ProgressDialog(self.window())
        self._worker = worker
        self._progress_dialog.stopRequested.connect(worker.request_stop)
        worker.progress.connect(self._progress_dialog.set_status)
        worker.cancelled.connect(self._on_worker_cancelled)
        worker.failed.connect(self._on_worker_failed)

        self._progress_dialog.start()
        self._progress_dialog.show()
        QTimer.singleShot(25, lambda: self._start_worker_if_active(worker))

    def _start_worker_if_active(self, worker: QThread) -> None:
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
            self._worker.wait(5000)

    def _on_series_completed(self, series: SeriesNRunPayload) -> None:
        self._cleanup_worker()
        self._last_series = series
        self._series_stale = False
        self._selected_series_row = find_series_n_best_index(series)
        self._active_right_tab = "results"
        self._render_active_mode_output()

        best_run = series.runs[self._selected_series_row]
        change_str = _fmt_change_pct(series.baseline.optimal_energy, best_run.result.optimal_energy)
        self.toastRequested.emit(
            "Дослідження завершено",
            f"краще n = {best_run.n_harmonics}: {_fmt_num(best_run.result.optimal_energy, 2)} Дж "
            f"({change_str}) за {_fmt_duration(series.total_elapsed_time)}",
        )

    def _on_compare_completed(self, cmp_payload: MethodsComparePayload) -> None:
        self._cleanup_worker()
        self._last_compare = cmp_payload
        self._compare_stale = False
        self._selected_compare_row = min(
            range(len(cmp_payload.runs)), key=lambda i: cmp_payload.runs[i].result.optimal_energy
        )
        self._active_right_tab = "results"
        self._render_active_mode_output()

        best_run = cmp_payload.runs[self._selected_compare_row]
        change_str = _fmt_change_pct(cmp_payload.baseline.optimal_energy, best_run.result.optimal_energy)
        self.toastRequested.emit(
            "Порівняння завершено",
            f"найкращий: {best_run.method_name} ({_fmt_num(best_run.result.optimal_energy, 2)} Дж, "
            f"{change_str}) за {_fmt_duration(cmp_payload.total_elapsed_time)}",
        )

    def _on_angles_completed(self, angle_series: AngleSeriesRunPayload) -> None:
        self._cleanup_worker()
        self._last_angles = angle_series
        self._angles_stale = False
        self._selected_angle_row = 0 if angle_series.entries else -1
        self._active_right_tab = "results"
        self._render_active_mode_output()

        if angle_series.entries:
            self.toastRequested.emit(
                "Дослідження за кутами завершено",
                f"наборів: {len(angle_series.entries)} · n = {angle_series.n_harmonics} · "
                f"за {_fmt_duration(angle_series.total_elapsed_time)}",
            )

    def _on_worker_cancelled(self) -> None:
        self._cleanup_worker()

    def _on_worker_failed(self, error_msg: str) -> None:
        self._cleanup_worker()
        dlg = WarningRetryDialog(
            "Помилка під час дослідження",
            error_msg,
            self.assets_dir,
            show_retry=True,
            parent=self,
        )
        if dlg.exec() == dlg.DialogCode.Accepted:
            self._on_run_clicked()

    # ------------------------------------------------------------------
    # Спільні хелпери рендерингу результатів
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
                sub = item.layout()
                if sub is not None:
                    self._clear_layout(sub)

    @staticmethod
    def _build_metric_header(
        host: QWidget,
        base_e: float,
        best_e: float,
        chip_text: str,
        secondary_chip: Optional[tuple[str, str]] = None,
    ) -> QWidget:
        wrap = QWidget(host)
        outer = QVBoxLayout(wrap)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(8)

        metric_row = QHBoxLayout()
        metric_row.setContentsMargins(0, 0, 0, 0)
        metric_row.setSpacing(8)

        metric_lbl = QLabel(
            f"<span style='font-family: Poppins, Inter 18pt; font-size: 17px; font-weight: 600; color: #62636C;'>"
            f"{_fmt_num(base_e, 2)}</span>"
            f"<span style='font-family: Poppins, Inter 18pt; font-size: 12px; font-weight: 600; color: #62636C;'>"
            f"&nbsp;Дж</span>"
            f"<span style='font-size: 15px; color: #9A9CA6;'>&nbsp;\u2192&nbsp;</span>"
            f"<span style='font-family: Poppins, Inter 18pt; font-size: 28px; font-weight: 700; color: {TEAL['links']};'>"
            f"{_fmt_num(best_e, 2)}</span>"
            f"<span style='font-family: Poppins, Inter 18pt; font-size: 15px; font-weight: 700; color: {TEAL['links']};'>"
            f"&nbsp;Дж</span>",
            wrap,
        )
        badge = QLabel(_fmt_change_pct(base_e, best_e), wrap)
        badge.setObjectName("EnergyBadge")
        badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        badge.setFixedHeight(26)

        best_chip = QLabel(chip_text, wrap)
        best_chip.setStyleSheet(
            "font-size: 12px; font-weight: 600; color: #62636C; "
            "background: #F4F5F7; border: 1px solid #E0E1E6; border-radius: 13px; padding: 2px 10px;"
        )
        best_chip.setFixedHeight(26)

        metric_row.addWidget(metric_lbl, 0, Qt.AlignmentFlag.AlignVCenter)
        metric_row.addWidget(badge, 0, Qt.AlignmentFlag.AlignVCenter)
        if secondary_chip is None:
            metric_row.addWidget(best_chip, 0, Qt.AlignmentFlag.AlignVCenter)
            metric_row.addStretch(1)
            outer.addLayout(metric_row)
        else:
            metric_row.addStretch(1)
            outer.addLayout(metric_row)

            chips_row = QHBoxLayout()
            chips_row.setContentsMargins(0, 0, 0, 0)
            chips_row.setSpacing(8)
            chips_row.addWidget(best_chip)

            sec_text, sec_tip = secondary_chip
            sec_chip = QLabel(sec_text, wrap)
            sec_chip.setStyleSheet(
                "font-size: 12.5px; font-weight: 600; color: #9A5B13; "
                "background: #FFF7ED; border: 1px solid #F6C89F; border-radius: 12px; padding: 2px 10px;"
            )
            sec_chip.setFixedHeight(26)
            sec_chip.setToolTip(sec_tip)
            chips_row.addWidget(sec_chip)
            chips_row.addStretch(1)
            outer.addLayout(chips_row)

        return wrap
    
    @staticmethod
    def _align_table_headers(
        table: QTableWidget,
        left_cols: tuple[int, ...] = (0,),
    ) -> None:
        for c_i in range(table.columnCount()):
            hdr_item = table.horizontalHeaderItem(c_i)
            if hdr_item is not None:
                align = (
                    Qt.AlignmentFlag.AlignLeft
                    if c_i in left_cols
                    else Qt.AlignmentFlag.AlignRight
                )
                hdr_item.setTextAlignment(align | Qt.AlignmentFlag.AlignVCenter)

    @staticmethod
    def _style_summary_table(
        table: QTableWidget,
        compact: bool = False,
        selectable: bool = True,
    ) -> None:
        if selectable:
            table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
            table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
            table.setCursor(Qt.CursorShape.PointingHandCursor)
        else:
            table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
            table.setCursor(Qt.CursorShape.ArrowCursor)
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        table.setShowGrid(False)
        table.setWordWrap(False)
        table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        table.setMinimumWidth(0)
        table.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        hh = table.horizontalHeader()
        if hh is not None:
            hh.setMinimumSectionSize(28)

        pad_x = 6 if compact else 8
        font_sz = "13px" if compact else "13.5px"
        table.setItemDelegate(_SummaryTableDelegate(pad_x=pad_x, radius=7.0, parent=table))
        vp = table.viewport()
        if vp is not None:
            vp.setAutoFillBackground(False)
            vp.setStyleSheet("background: transparent;")

        table.setStyleSheet(
            f"QTableWidget {{ background: #FFFFFF; border: 1px solid #E0E1E6; border-radius: 8px; "
            f"font-size: {font_sz}; color: #1E1F24; }}"
            "QHeaderView { background: transparent; border: none; }"
            f"QHeaderView::section {{ background: #F8FAFA; color: #62636C; font-weight: 600; "
            f"font-size: 12.5px; border: none; border-bottom: 1px solid #E0E1E6; padding: 0 {pad_x}px; }}"
            "QHeaderView::section:first { border-top-left-radius: 7px; }"
            "QHeaderView::section:last { border-top-right-radius: 7px; }"
            "QTableWidget::item { background: transparent; border: none; padding: 0px; }"
            "QTableWidget::item:selected { background: transparent; border: none; }"
        )

    def _build_action_row(
        self,
        host: QWidget,
        selected_text: str,
        on_open: Callable[[], None],
    ) -> QHBoxLayout:
        action_row = QHBoxLayout()
        action_row.setContentsMargins(2, 0, 0, 2)
        action_row.setSpacing(12)

        self._selected_hint_lbl = QLabel(
            f"Обрано: <b>{selected_text}</b> · подвійний клік – деталі",
            host,
        )
        self._selected_hint_lbl.setObjectName("SubText")
        self._selected_hint_lbl.setWordWrap(True)
        action_row.addWidget(self._selected_hint_lbl, 1)

        self._open_calc_btn = QPushButton('Відкрити у "Розрахунку"', host)
        self._open_calc_btn.setObjectName("OutlineTealButton")
        self._open_calc_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._open_calc_btn.setFixedHeight(32)
        self._open_calc_btn.setStyleSheet("font-size: 12.5px; padding: 0 12px;")
        self._open_calc_btn.clicked.connect(on_open)
        action_row.addWidget(self._open_calc_btn)
        return action_row

    def _render_series_views(self, series: SeriesNRunPayload) -> None:
        host = self._results_container
        lay = self._results_layout

        title = QLabel("Серія оптимізацій за n", host)
        title.setObjectName("PageTitle")
        title.setWordWrap(True)
        lay.addWidget(title)

        best_idx = find_series_n_best_index(series)
        best_run = series.runs[best_idx]
        eff_iters, eff_evals, eff_times = series_n_effective_costs(series)
        base_e = series.baseline.optimal_energy
        best_e = best_run.result.optimal_energy

        plateau_idx = find_series_n_plateau_index(series)
        secondary_chip: Optional[tuple[str, str]] = None
        plateau_tip = ""
        if plateau_idx is not None:
            p_run = series.runs[plateau_idx]
            p_e = p_run.result.optimal_energy
            total_gain = max(base_e - best_e, 1e-12)
            achieved_pct = (base_e - p_e) / total_gain * 100.0
            diff_j = p_e - best_e
            plateau_tip = (
                f"При n = {p_run.n_harmonics} уже досягнуто {achieved_pct:.1f}% загального зниження енергії "
                f"({_fmt_num(p_e, 2)} Дж проти {_fmt_num(best_e, 2)} Дж при n = {best_run.n_harmonics}, "
                f"різниця +{_fmt_num(diff_j, 2)} Дж). Подальше збільшення n дає мінімальний ефект."
            )
            secondary_chip = (f"◆ насичення: n = {p_run.n_harmonics}", plateau_tip)

        lay.addWidget(
            self._build_metric_header(
                host,
                base_e,
                best_e,
                f"★ найкраще: n = {best_run.n_harmonics}" if secondary_chip else f"найкраще: n = {best_run.n_harmonics}",
                secondary_chip=secondary_chip,
            )
        )

        mode_names = {"cycle": "Повний цикл", "phase1": "Лише фаза 1", "phase2": "Лише фаза 2"}
        line1 = [
            series.manipulator_record.name,
            mode_names.get(series.setup.mode, series.setup.mode),
        ]
        if series.setup.get_g() == 0:
            line1.append("горизонтальна (g = 0)")

        line2 = [
            series.method_name,
            "Warm Start" if series.warm_start else "незалежні старти (z̃ = 0)",
        ]
        if series.options.harmonic_scaling != "none":
            sc_short = "1/k" if series.options.harmonic_scaling == "inv_k" else "1/k²"
            line2.append(f"масштаб {sc_short}")
        if series.options.restarts > 0:
            line2.append(f"мультистарт +{series.options.restarts}")
        line2.append(f"разом {_fmt_duration(series.total_elapsed_time)}")

        meta = QLabel(" · ".join(line1) + "\n" + " · ".join(line2), host)
        meta.setObjectName("SubText")
        meta.setWordWrap(True)
        lay.addWidget(meta)

        has_nd = all(r.active_only_result is not None for r in series.runs)
        headers = ["n", "E*, Дж"]
        if has_nd:
            headers.append("Без пр.")
        if series.warm_start:
            headers.extend(["Зміна", "Ітер. Σ", "Обчисл. Σ", "Час Σ"])
        else:
            headers.extend(["Зміна", "Ітер.", "Обчисл.", "Час"])
        cost_start_col = len(headers) - 3

        table = QTableWidget(len(series.runs), len(headers), host)
        table.setHorizontalHeaderLabels(headers)
        
        self._align_table_headers(table, left_cols=(0,))
        self._style_summary_table(table, compact=has_nd)

        row_h = 48 if series.warm_start else 38
        v_hdr = table.verticalHeader()
        if v_hdr is not None:
            v_hdr.setVisible(False)
            v_hdr.setDefaultSectionSize(row_h)
            v_hdr.setMinimumSectionSize(row_h)

        h_hdr = table.horizontalHeader()
        if h_hdr is not None:
            h_hdr.setFixedHeight(36)
            stretch_cols = {1, 2, 5} if has_nd else {1, 4}
            for c_i in range(len(headers)):
                mode = (
                    QHeaderView.ResizeMode.Stretch
                    if c_i in stretch_cols
                    else QHeaderView.ResizeMode.ResizeToContents
                )
                h_hdr.setSectionResizeMode(c_i, mode)

        for row_i, run in enumerate(series.runs):
            res = run.result
            suffix = ""
            if row_i == best_idx:
                suffix = " ★"
            elif row_i == plateau_idx:
                suffix = " ◆"
            n_label = f"n = {run.n_harmonics}{suffix}"
            vals = [n_label, _fmt_num(res.optimal_energy, 2)]
            if has_nd and run.active_only_result is not None:
                vals.append(_fmt_num(run.active_only_result.optimal_energy, 2))
            
            vals.extend(
                [
                    _fmt_change_pct(base_e, res.optimal_energy),
                    _fmt_int(eff_iters[row_i]),
                    _fmt_int(eff_evals[row_i]),
                    _fmt_duration(eff_times[row_i]),
                ]
            )
            step_deltas = (
                f"(+{_fmt_int(res.iterations)})",
                f"(+{_fmt_int(res.func_evals)})",
                f"(+{_fmt_duration(res.elapsed_time)})",
            )
            
            for col_i, text in enumerate(vals):
                item = QTableWidgetItem(text)
                align = Qt.AlignmentFlag.AlignLeft if col_i == 0 else Qt.AlignmentFlag.AlignRight
                item.setTextAlignment(align | Qt.AlignmentFlag.AlignVCenter)
                if series.warm_start and row_i > 0 and col_i >= cost_start_col:
                    delta_idx = col_i - cost_start_col
                    item.setData(Qt.ItemDataRole.UserRole, step_deltas[delta_idx])
                    
                elif row_i == plateau_idx:
                    item.setToolTip(plateau_tip)
                    if col_i == 0:
                        item.setForeground(QBrush(QColor("#9A5B13")))
                elif row_i == best_idx and col_i == 0:
                    item.setToolTip("Найменше n із мінімальною енергією в серії")
                table.setItem(row_i, col_i, item)

        header_h = h_hdr.height() if h_hdr is not None else 34
        rows_h = sum(table.rowHeight(r) for r in range(table.rowCount()))
        table.setFixedHeight(header_h + rows_h + 2)
        table.selectRow(self._selected_series_row)
        table.cellClicked.connect(self._on_series_row_clicked)
        table.cellDoubleClicked.connect(self._on_series_row_double_clicked)
        lay.addWidget(table)

        cur_n = series.runs[self._selected_series_row].n_harmonics
        lay.addLayout(self._build_action_row(host, f"n = {cur_n}", self._open_selected_series_in_calculation))
        lay.addStretch(1)

        # Вкладка "Графіки"
        stem = self._default_series_stem(series)
        fn_e, fig_e = build_series_n_figure(series)
        card_e = PlotCard(
            title="Залежність витрат енергії E*(n)",
            figure=fig_e,
            assets_dir=self.assets_dir,
            default_filename=f"{stem}_{fn_e}",
            emphasized=True,
            parent=self._plots_container,
        )
        self._active_plot_cards.append(card_e)
        self._plots_layout.addWidget(card_e)

        fn_cost, fig_cost = build_series_n_cost_figure(series)
        card_cost = PlotCard(
            title="Обчислювальні витрати від n (накопичені)" if series.warm_start else "Обчислювальні витрати від n",
            figure=fig_cost,
            assets_dir=self.assets_dir,
            default_filename=f"{stem}_{fn_cost}",
            emphasized=False,
            parent=self._plots_container,
        )
        self._active_plot_cards.append(card_cost)
        self._plots_layout.addWidget(card_cost)
        self._plots_layout.addStretch(1)

    def _on_series_row_clicked(self, row: int, _col: int) -> None:
        if self._last_series is None or not (0 <= row < len(self._last_series.runs)):
            return
        self._selected_series_row = row
        if self._selected_hint_lbl is not None:
            n_val = self._last_series.runs[row].n_harmonics
            self._selected_hint_lbl.setText(
                f"Обрано: <b>n = {n_val}</b> · подвійний клік – деталі"
            )

    def _build_compare_details_section(
        self,
        host: QWidget,
        cmp_payload: MethodsComparePayload,
        best_idx: int,
    ) -> QWidget:
        wrap = QWidget(host)
        lay = QVBoxLayout(wrap)
        lay.setContentsMargins(0, 6, 0, 0)
        lay.setSpacing(10)

        best_e = cmp_payload.runs[best_idx].result.optimal_energy

        det_title = QLabel("Збіжність і кроки методів", wrap)
        det_title.setObjectName("SectionTitle")
        lay.addWidget(det_title)

        headers = ["Метод", "Статус", "Обч./ітер.", "ΔE* від лідера"]
        det_table = QTableWidget(len(cmp_payload.runs), len(headers), wrap)
        det_table.setHorizontalHeaderLabels(headers)

        self._align_table_headers(det_table, left_cols=(0, 1))
        self._style_summary_table(det_table, compact=True, selectable=False)

        v_hdr = det_table.verticalHeader()
        if v_hdr is not None:
            v_hdr.setVisible(False)
            v_hdr.setDefaultSectionSize(36)
            v_hdr.setMinimumSectionSize(36)
        h_hdr = det_table.horizontalHeader()
        if h_hdr is not None:
            h_hdr.setFixedHeight(34)
            for c_i in range(len(headers)):
                mode = (
                    QHeaderView.ResizeMode.Stretch
                    if c_i in (1, 3)
                    else QHeaderView.ResizeMode.ResizeToContents
                )
                h_hdr.setSectionResizeMode(c_i, mode)

        for row_i, run in enumerate(cmp_payload.runs):
            res = run.result
            status_txt = "Зійшовся" if res.converged else "Ліміт max_iter"
            evals_per_iter = (
                f"{res.func_evals / res.iterations:.0f}"
                if res.iterations > 0
                else "—"
            )
            diff_e = res.optimal_energy - best_e
            if row_i == best_idx or abs(diff_e) < 1e-6:
                delta_txt = "лідер"
            else:
                pct = (diff_e / best_e * 100.0) if best_e > 1e-12 else 0.0
                delta_txt = f"+{_fmt_num(diff_e, 2)} Дж (+{pct:.1f}%)"

            vals = [
                _TABLE_METHOD_NAMES.get(run.options.method, run.method_name),
                status_txt,
                evals_per_iter,
                delta_txt,
            ]
            for col_i, text in enumerate(vals):
                item = QTableWidgetItem(text)
                align = (
                    Qt.AlignmentFlag.AlignLeft
                    if col_i in (0, 1)
                    else Qt.AlignmentFlag.AlignRight
                )
                item.setTextAlignment(align | Qt.AlignmentFlag.AlignVCenter)
                if col_i == 1:
                    item.setForeground(
                        QColor(TEAL["links"] if res.converged else "#D95D2E")
                    )
                elif col_i == 3 and delta_txt == "лідер":
                    item.setForeground(QColor(TEAL["links"]))
                det_table.setItem(row_i, col_i, item)

        header_h = h_hdr.height() if h_hdr is not None else 34
        rows_h = sum(det_table.rowHeight(r) for r in range(det_table.rowCount()))
        det_table.setFixedHeight(header_h + rows_h + 2)
        lay.addWidget(det_table)

        # Якщо увімкнені пасивні приводи — показуємо, які (c, θ, k) знайшов кожен метод
        has_d1 = cmp_payload.setup.drive_1 is not None
        has_d2 = cmp_payload.setup.drive_2 is not None
        if has_d1 or has_d2:
            lay.addSpacing(4)
            drv_title = QLabel("Знайдені параметри пасивних приводів", wrap)
            drv_title.setObjectName("SectionTitle")
            lay.addWidget(drv_title)

            a_sym = angle_symbol(self._angle_unit)
            drv_headers = ["Метод"]
            if has_d1:
                drv_headers.extend(["c₁", f"θ₁ ({a_sym})", "k₁"])
            if has_d2:
                drv_headers.extend(["c₂", f"θ₂ ({a_sym})", "k₂"])

            drv_table = QTableWidget(len(cmp_payload.runs), len(drv_headers), wrap)
            drv_table.setHorizontalHeaderLabels(drv_headers)

            self._align_table_headers(drv_table, left_cols=(0,))
            self._style_summary_table(drv_table, compact=True, selectable=False)

            dv_hdr = drv_table.verticalHeader()
            if dv_hdr is not None:
                dv_hdr.setVisible(False)
                dv_hdr.setDefaultSectionSize(36)
                dv_hdr.setMinimumSectionSize(36)
            dh_hdr = drv_table.horizontalHeader()
            if dh_hdr is not None:
                dh_hdr.setFixedHeight(34)
                for c_i in range(len(drv_headers)):
                    mode = (
                        QHeaderView.ResizeMode.ResizeToContents
                        if c_i == 0
                        else QHeaderView.ResizeMode.Stretch
                    )
                    dh_hdr.setSectionResizeMode(c_i, mode)

            for row_i, run in enumerate(cmp_payload.runs):
                d1, d2 = run.result.drive_1, run.result.drive_2
                row_vals = [_TABLE_METHOD_NAMES.get(run.options.method, run.method_name)]
                if has_d1:
                    row_vals.extend(
                        [
                            _fmt_num(d1.c, 2),
                            format_angle_value(d1.theta, self._angle_unit, decimals_deg=1, decimals_rad=2),
                            _fmt_num(d1.k, 2),
                        ]
                    )
                if has_d2:
                    row_vals.extend(
                        [
                            _fmt_num(d2.c, 2),
                            format_angle_value(d2.theta, self._angle_unit, decimals_deg=1, decimals_rad=2),
                            _fmt_num(d2.k, 2),
                        ]
                    )
                for col_i, text in enumerate(row_vals):
                    item = QTableWidgetItem(text)
                    align = (
                        Qt.AlignmentFlag.AlignLeft
                        if col_i == 0
                        else Qt.AlignmentFlag.AlignRight
                    )
                    item.setTextAlignment(align | Qt.AlignmentFlag.AlignVCenter)
                    drv_table.setItem(row_i, col_i, item)

            d_hh = dh_hdr.height() if dh_hdr is not None else 34
            d_rh = sum(drv_table.rowHeight(r) for r in range(drv_table.rowCount()))
            drv_table.setFixedHeight(d_hh + d_rh + 2)
            lay.addWidget(drv_table)

        return wrap
    
    def _render_compare_views(self, cmp_payload: MethodsComparePayload) -> None:
        host = self._results_container
        lay = self._results_layout

        title = QLabel("Порівняння методів оптимізації", host)
        title.setObjectName("PageTitle")
        title.setWordWrap(True)
        lay.addWidget(title)

        best_idx = min(
            range(len(cmp_payload.runs)), key=lambda i: cmp_payload.runs[i].result.optimal_energy
        )
        best_run = cmp_payload.runs[best_idx]
        base_e = cmp_payload.baseline.optimal_energy
        best_e = best_run.result.optimal_energy

        lay.addWidget(self._build_metric_header(host, base_e, best_e, best_run.method_name))

        mode_names = {"cycle": "Повний цикл", "phase1": "Лише фаза 1", "phase2": "Лише фаза 2"}
        line1 = [
            cmp_payload.manipulator_record.name,
            mode_names.get(cmp_payload.setup.mode, cmp_payload.setup.mode),
        ]
        if cmp_payload.setup.get_g() == 0:
            line1.append("горизонтальна (g = 0)")

        line2 = [
            f"n = {cmp_payload.n_harmonics}",
            "Warm Start (1 → n)" if cmp_payload.warm_start else "старт із нуля (z̃ = 0)",
        ]
        if cmp_payload.options.harmonic_scaling != "none":
            sc_short = "1/k" if cmp_payload.options.harmonic_scaling == "inv_k" else "1/k²"
            line2.append(f"масштаб {sc_short}")
        if cmp_payload.options.restarts > 0:
            seed_s = f", seed={cmp_payload.options.seed}" if cmp_payload.options.seed is not None else ""
            line2.append(f"мультистарт +{cmp_payload.options.restarts}{seed_s}")
        line2.append(f"разом {_fmt_duration(cmp_payload.total_elapsed_time)}")

        meta = QLabel(" · ".join(line1) + "\n" + " · ".join(line2), host)
        meta.setObjectName("SubText")
        meta.setWordWrap(True)
        lay.addWidget(meta)

        headers = ["Метод", "E*, Дж", "Зміна", "Ітер.", "Обчисл.", "Час"]
        table = QTableWidget(len(cmp_payload.runs), len(headers), host)
        table.setHorizontalHeaderLabels(headers)
        self._align_table_headers(table, left_cols=(0,))
        iter_hdr = table.horizontalHeaderItem(3)
        if iter_hdr is not None:
            iter_hdr.setToolTip(
                "Сума ітерацій за кроками Warm Start (1 → n). Наведіть на число для розбивки."
                if cmp_payload.warm_start
                else "Загальна кількість ітерацій (включно з попереднім підбором приводів). Наведіть на число для розбивки."
            )
        self._style_summary_table(table, compact=True)

        v_hdr = table.verticalHeader()
        if v_hdr is not None:
            v_hdr.setVisible(False)
            v_hdr.setDefaultSectionSize(38)
            v_hdr.setMinimumSectionSize(38)
        h_hdr = table.horizontalHeader()
        if h_hdr is not None:
            h_hdr.setFixedHeight(36)
            for c_i in range(len(headers)):
                mode = (
                    QHeaderView.ResizeMode.Stretch
                    if c_i in (1, 4)
                    else QHeaderView.ResizeMode.ResizeToContents
                )
                h_hdr.setSectionResizeMode(c_i, mode)

        for row_i, run in enumerate(cmp_payload.runs):
            res = run.result
            m_short = _TABLE_METHOD_NAMES.get(run.options.method, run.method_name)
            m_label = m_short + (" ★" if row_i == best_idx else "")
            iter_txt = _fmt_int(res.iterations) + ("" if res.converged else "*")
            vals = [
                m_label,
                _fmt_num(res.optimal_energy, 2),
                _fmt_change_pct(base_e, res.optimal_energy),
                iter_txt,
                _fmt_int(res.func_evals),
                _fmt_duration(res.elapsed_time),
            ]
            for col_i, text in enumerate(vals):
                item = QTableWidgetItem(text)
                align = Qt.AlignmentFlag.AlignLeft if col_i == 0 else Qt.AlignmentFlag.AlignRight
                item.setTextAlignment(align | Qt.AlignmentFlag.AlignVCenter)
                table.setItem(row_i, col_i, item)

        header_h = h_hdr.height() if h_hdr is not None else 36
        rows_h = sum(table.rowHeight(r) for r in range(table.rowCount()))
        table.setFixedHeight(header_h + rows_h + 2)
        table.selectRow(self._selected_compare_row)
        table.cellClicked.connect(self._on_compare_row_clicked)
        table.cellDoubleClicked.connect(self._on_compare_row_double_clicked)
        lay.addWidget(table)

        has_limit = any(not r.result.converged for r in cmp_payload.runs)
        has_warm_drives = any(
            getattr(r.result, "warm_iterations", 0) > 0 for r in cmp_payload.runs
        )
        has_multistart = cmp_payload.options.restarts > 0
        max_it = cmp_payload.options.max_iter
        n_h = cmp_payload.n_harmonics
        steps_range = f"1\u00a0→\u00a0{n_h}"

        note_parts: list[str] = []
        if cmp_payload.warm_start and n_h > 1:
            if has_limit:
                note_parts.append(
                    f"* На кроці n\u00a0=\u00a0{n_h} досягнуто ліміт max_iter = {max_it} "
                    "(діє на кожен крок окремо)."
                )
            extra = " та всіма стартами" if has_multistart else ""
            note_parts.append(
                f'"Ітер.", "Обчисл." і "Час" — сума за кроками Warm Start '
                f"({steps_range}){extra}."
            )
        else:
            if has_limit:
                if has_multistart:
                    tail = " та підбором приводів" if has_warm_drives else ""
                    note_parts.append(
                        f"* Досягнуто ліміт max_iter = {max_it} на одному зі стартів "
                        f'(у "Ітер." показано суму за всіма стартами{tail}).'
                    )
                elif has_warm_drives:
                    note_parts.append(
                        f"* Досягнуто ліміт max_iter = {max_it} на основному етапі "
                        '(у "Ітер." також враховано попередній підбір приводів).'
                    )
                else:
                    note_parts.append(f"* Досягнуто ліміт max_iter = {max_it}.")
            elif has_multistart:
                note_parts.append(
                    '"Ітер.", "Обчисл." і "Час" — сума за всіма стартами мультистарту.'
                )

        if note_parts:
            note_lbl = QLabel(" ".join(note_parts), host)
            note_lbl.setObjectName("SubText")
            note_lbl.setWordWrap(True)
            lay.addWidget(note_lbl)

        cur_run = cmp_payload.runs[self._selected_compare_row]
        
        lay.addLayout(
            self._build_action_row(host, cur_run.method_name, self._open_selected_compare_in_calculation)
        )
        lay.addWidget(self._build_compare_details_section(host, cmp_payload, best_idx))
        lay.addStretch(1)

        # Вкладка "Графіки"
        stem = self._default_compare_stem(cmp_payload)
        fn_c, fig_c = build_methods_compare_figure(cmp_payload)
        card_c = PlotCard(
            title="Порівняння витрат енергії за методами",
            figure=fig_c,
            assets_dir=self.assets_dir,
            default_filename=f"{stem}_{fn_c}",
            emphasized=True,
            parent=self._plots_container,
        )
        self._active_plot_cards.append(card_c)
        self._plots_layout.addWidget(card_c)

        fn_cost, fig_cost = build_methods_cost_figure(cmp_payload)
        card_cost = PlotCard(
            title="Обчислювальні витрати методів",
            figure=fig_cost,
            assets_dir=self.assets_dir,
            default_filename=f"{stem}_{fn_cost}",
            emphasized=False,
            parent=self._plots_container,
        )
        self._active_plot_cards.append(card_cost)
        self._plots_layout.addWidget(card_cost)

        if any(r.result.convergence_history for r in cmp_payload.runs):
            fn_conv, fig_conv = build_methods_convergence_figure(cmp_payload)
            card_conv = PlotCard(
                title="Криві збіжності методів",
                figure=fig_conv,
                assets_dir=self.assets_dir,
                default_filename=f"{stem}_{fn_conv}",
                emphasized=False,
                parent=self._plots_container,
            )
            self._active_plot_cards.append(card_conv)
            self._plots_layout.addWidget(card_conv)

        self._plots_layout.addStretch(1)

    def _on_compare_row_clicked(self, row: int, _col: int) -> None:
        if self._last_compare is None or not (0 <= row < len(self._last_compare.runs)):
            return
        self._selected_compare_row = row
        if self._selected_hint_lbl is not None:
            run = self._last_compare.runs[row]
            self._selected_hint_lbl.setText(
                f"Обрано: <b>{run.method_name}</b> · подвійний клік – деталі"
            )
            
    def _on_series_row_double_clicked(self, row: int, _col: int) -> None:
        self._on_series_row_clicked(row, _col)
        self._open_selected_series_in_calculation()

    def _open_selected_series_in_calculation(self) -> None:
        if self._last_series is None or not (0 <= self._selected_series_row < len(self._last_series.runs)):
            return
        self.openInCalculationRequested.emit(self._last_series.runs[self._selected_series_row])

    def _on_compare_row_double_clicked(self, row: int, _col: int) -> None:
        self._on_compare_row_clicked(row, _col)
        self._open_selected_compare_in_calculation()

    def _open_selected_compare_in_calculation(self) -> None:
        if self._last_compare is None or not (0 <= self._selected_compare_row < len(self._last_compare.runs)):
            return
        self.openInCalculationRequested.emit(self._last_compare.runs[self._selected_compare_row])

    # ------------------------------------------------------------------
    # Рендеринг режиму "Набори кутів" (вкладка Результати + вкладка Графіки)
    # ------------------------------------------------------------------
    def _render_angle_series_views(self, angle_series: AngleSeriesRunPayload) -> None:
        host = self._results_container
        lay = self._results_layout
        entries = angle_series.entries
        if not entries:
            return

        title = QLabel("Дослідження за наборами кутів", host)
        title.setObjectName("PageTitle")
        title.setWordWrap(True)
        lay.addWidget(title)

        setup = angle_series.base_setup
        is_vertical = setup.get_g() > 0.0
        has_nd = all(e.run.active_only_result is not None for e in entries)
        mode_names = {"cycle": "Повний цикл", "phase1": "Лише фаза 1", "phase2": "Лише фаза 2"}
        line1 = [
            angle_series.manipulator_record.name,
            mode_names.get(setup.mode, setup.mode),
        ]
        if not is_vertical:
            line1.append("горизонтальна (g = 0)")
        elif setup.has_drives():
            d_names = [nm for flg, nm in ((setup.drive_1 is not None, "O₁"), (setup.drive_2 is not None, "O₂")) if flg]
            line1.append(f"приводи: {', '.join(d_names)}")

        line2 = [
            angle_series.method_name,
            f"n = {angle_series.n_harmonics}",
            "Warm Start (1 → n)" if angle_series.warm_start else "старт із нуля (z̃ = 0)",
        ]
        if angle_series.options.harmonic_scaling != "none":
            sc_short = "1/k" if angle_series.options.harmonic_scaling == "inv_k" else "1/k²"
            line2.append(f"масштаб {sc_short}")
        if angle_series.options.restarts > 0:
            line2.append(f"мультистарт +{angle_series.options.restarts}")
        line2.append(f"разом {_fmt_duration(angle_series.total_elapsed_time)}")

        meta = QLabel(" · ".join(line1) + "\n" + " · ".join(line2), host)
        meta.setObjectName("SubText")
        meta.setWordWrap(True)
        lay.addWidget(meta)

        # Головна таблиця результатів (із колонками α₁ та α₂ замість назви)
        a_sym = angle_symbol(self._angle_unit)
        a1_hdr, a2_hdr = self._angle_col_headers()
        if has_nd:
            headers = [a1_hdr, a2_hdr, "E₀", "E*", "Без пр."]
            if is_vertical:
                headers.append("|ΔV|")
        else:
            headers = [a1_hdr, a2_hdr, "E₀, Дж", "E*, Дж"]
            if is_vertical:
                headers.append("|ΔV|, Дж")
        headers.extend(["Зміна", "Час"])

        table = QTableWidget(len(entries), len(headers), host)
        table.setHorizontalHeaderLabels(headers)
        self._align_table_headers(table, left_cols=(0, 1))
        self._style_summary_table(table, compact=True)

        v_hdr = table.verticalHeader()
        if v_hdr is not None:
            v_hdr.setVisible(False)
            v_hdr.setDefaultSectionSize(38)
            v_hdr.setMinimumSectionSize(38)
        h_hdr = table.horizontalHeader()
        if h_hdr is not None:
            h_hdr.setFixedHeight(34)
            for c_i in range(len(headers)):
                mode = (
                    QHeaderView.ResizeMode.Stretch
                    if c_i in (0, 1)
                    else QHeaderView.ResizeMode.ResizeToContents
                )
                h_hdr.setSectionResizeMode(c_i, mode)

        for row_i, entry in enumerate(entries):
            ang = entry.angles
            e0 = entry.run.baseline.optimal_energy
            res = entry.run.result
            e1 = res.optimal_energy

            vals = [
                self._format_angle_pair(ang.alpha_1_start, ang.alpha_1_end, compact=True),
                self._format_angle_pair(ang.alpha_2_start, ang.alpha_2_end, compact=True),
                _fmt_num(e0, 2),
                _fmt_num(e1, 2),
            ]
            if has_nd and entry.run.active_only_result is not None:
                vals.append(_fmt_num(entry.run.active_only_result.optimal_energy, 2))
            if is_vertical:
                vals.append(_fmt_num(entry.delta_v_bound, 2))
            vals.extend(
                [
                    _fmt_change_pct(e0, e1),
                    _fmt_duration(res.elapsed_time),
                ]
            )

            for col_i, text in enumerate(vals):
                item = QTableWidgetItem(text)
                align = Qt.AlignmentFlag.AlignLeft if col_i in (0, 1) else Qt.AlignmentFlag.AlignRight
                item.setTextAlignment(align | Qt.AlignmentFlag.AlignVCenter)
                table.setItem(row_i, col_i, item)

        header_h = h_hdr.height() if h_hdr is not None else 34
        rows_h = sum(table.rowHeight(r) for r in range(table.rowCount()))
        table.setFixedHeight(header_h + rows_h + 2)
        if not (0 <= self._selected_angle_row < len(entries)):
            self._selected_angle_row = 0
        table.selectRow(self._selected_angle_row)
        table.cellClicked.connect(self._on_angle_row_clicked)
        table.cellDoubleClicked.connect(self._on_angle_row_double_clicked)
        lay.addWidget(table)

        cur_entry = entries[self._selected_angle_row]
        lay.addLayout(
            self._build_action_row(host, cur_entry.label, self._open_selected_angle_in_calculation)
        )

        # Пояснення межі |ΔV|
        if is_vertical:
            if setup.has_drives():
                dv_note = (
                    "|ΔV| — теоретична нижня межа витрат енергії без пасивних приводів "
                    "(сума |ΔV| за активними фазами). Із пасивними приводами можливе E* < |ΔV|."
                )
            else:
                dv_note = (
                    "|ΔV| — теоретична нижня межа витрат енергії без пасивних приводів "
                    "(сума |ΔV| за активними фазами). Наближення E* до |ΔV| означає вихід на фізичну межу."
                )
        else:
            dv_note = "У горизонтальній площині (g = 0) потенціальна енергія не змінюється (|ΔV| = 0)."
        dv_lbl = QLabel(dv_note, host)
        dv_lbl.setObjectName("SubText")
        dv_lbl.setWordWrap(True)
        lay.addWidget(dv_lbl)

        # Якщо активні пасивні приводи — показуємо знайдені (c, θ, k) для кожного набору кутів
        has_d1 = setup.drive_1 is not None
        has_d2 = setup.drive_2 is not None
        if has_d1 or has_d2:
            lay.addSpacing(4)
            drv_title = QLabel("Знайдені параметри пасивних приводів", host)
            drv_title.setObjectName("SectionTitle")
            lay.addWidget(drv_title)

            drv_headers = ["Набір"]
            if has_d1:
                drv_headers.extend(["c₁", f"θ₁ ({a_sym})", "k₁"])
            if has_d2:
                drv_headers.extend(["c₂", f"θ₂ ({a_sym})", "k₂"])

            drv_table = QTableWidget(len(entries), len(drv_headers), host)
            drv_table.setHorizontalHeaderLabels(drv_headers)
            self._align_table_headers(drv_table, left_cols=(0,))
            self._style_summary_table(drv_table, compact=True, selectable=False)

            pv_hdr = drv_table.verticalHeader()
            if pv_hdr is not None:
                pv_hdr.setVisible(False)
                pv_hdr.setDefaultSectionSize(34)
                pv_hdr.setMinimumSectionSize(34)
            ph_hdr = drv_table.horizontalHeader()
            if ph_hdr is not None:
                ph_hdr.setFixedHeight(32)
                for c_i in range(len(drv_headers)):
                    mode = (
                        QHeaderView.ResizeMode.ResizeToContents
                        if c_i == 0
                        else QHeaderView.ResizeMode.Stretch
                    )
                    ph_hdr.setSectionResizeMode(c_i, mode)

            for row_i, entry in enumerate(entries):
                d1, d2 = entry.run.result.drive_1, entry.run.result.drive_2
                row_vals = [entry.label]
                if has_d1:
                    row_vals.extend(
                        [
                            _fmt_num(d1.c, 2),
                            format_angle_value(d1.theta, self._angle_unit, decimals_deg=1, decimals_rad=2),
                            _fmt_num(d1.k, 2),
                        ]
                    )
                if has_d2:
                    row_vals.extend(
                        [
                            _fmt_num(d2.c, 2),
                            format_angle_value(d2.theta, self._angle_unit, decimals_deg=1, decimals_rad=2),
                            _fmt_num(d2.k, 2),
                        ]
                    )
                for col_i, text in enumerate(row_vals):
                    item = QTableWidgetItem(text)
                    align = Qt.AlignmentFlag.AlignLeft if col_i == 0 else Qt.AlignmentFlag.AlignRight
                    item.setTextAlignment(align | Qt.AlignmentFlag.AlignVCenter)
                    drv_table.setItem(row_i, col_i, item)

            p_hh = ph_hdr.height() if ph_hdr is not None else 32
            p_rh = sum(drv_table.rowHeight(r) for r in range(drv_table.rowCount()))
            drv_table.setFixedHeight(p_hh + p_rh + 2)
            lay.addWidget(drv_table)

        lay.addStretch(1)

        # Вкладка "Графіки"
        stem = self._default_angles_stem(angle_series)
        fn_e, fig_e = build_angle_series_figure(angle_series)
        card_e = PlotCard(
            title="Енерговитрати та |ΔV|" if is_vertical else "Енерговитрати за наборами кутів",
            figure=fig_e,
            assets_dir=self.assets_dir,
            default_filename=f"{stem}_{fn_e}",
            emphasized=True,
            parent=self._plots_container,
        )
        self._active_plot_cards.append(card_e)
        self._plots_layout.addWidget(card_e)

        fn_eff, fig_eff = build_angle_series_efficiency_figure(angle_series)
        card_eff = PlotCard(
            title="Економія та наближення до |ΔV|" if is_vertical else "Економія та час оптимізації",
            figure=fig_eff,
            assets_dir=self.assets_dir,
            default_filename=f"{stem}_{fn_eff}",
            emphasized=False,
            parent=self._plots_container,
        )
        self._active_plot_cards.append(card_eff)
        self._plots_layout.addWidget(card_eff)
        self._plots_layout.addStretch(1)

    def _on_angle_row_clicked(self, row: int, _col: int) -> None:
        if self._last_angles is None or not (0 <= row < len(self._last_angles.entries)):
            return
        self._selected_angle_row = row
        if self._selected_hint_lbl is not None:
            entry = self._last_angles.entries[row]
            self._selected_hint_lbl.setText(
                f"Обрано: <b>{entry.label}</b> · подвійний клік — деталі"
            )

    def _on_angle_row_double_clicked(self, row: int, _col: int) -> None:
        self._on_angle_row_clicked(row, _col)
        self._open_selected_angle_in_calculation()

    def _open_selected_angle_in_calculation(self) -> None:
        if self._last_angles is None or not (0 <= self._selected_angle_row < len(self._last_angles.entries)):
            return
        self.openInCalculationRequested.emit(self._last_angles.entries[self._selected_angle_row].run)

    # ------------------------------------------------------------------
    # Експорт результатів дослідження
    # ------------------------------------------------------------------
    def _default_series_stem(self, series: SeriesNRunPayload) -> str:
        raw_name = series.manipulator_record.name.strip() or "manipulator"
        safe = re.sub(r"[^\w\-]+", "_", raw_name, flags=re.UNICODE).strip("_")
        return f"{safe}_{series.setup.mode}_n{series.n_values[0]}-{series.n_values[-1]}"

    def _default_compare_stem(self, cmp_payload: MethodsComparePayload) -> str:
        raw_name = cmp_payload.manipulator_record.name.strip() or "manipulator"
        safe = re.sub(r"[^\w\-]+", "_", raw_name, flags=re.UNICODE).strip("_")
        return f"{safe}_{cmp_payload.setup.mode}_n{cmp_payload.n_harmonics}_methods"

    def _default_angles_stem(self, angle_series: AngleSeriesRunPayload) -> str:
        raw_name = angle_series.manipulator_record.name.strip() or "manipulator"
        safe = re.sub(r"[^\w\-]+", "_", raw_name, flags=re.UNICODE).strip("_")
        return f"{safe}_{angle_series.base_setup.mode}_n{angle_series.n_harmonics}_angles"

    def _on_export_clicked(self) -> None:
        if not self._has_active_data():
            return

        menu = QMenu(self)
        menu.setObjectName("ExportMenu")
        menu.setWindowFlags(
            menu.windowFlags()
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.NoDropShadowWindowHint
        )
        menu.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)

        if self._active_mode == "series_n":
            act_txt = menu.addAction("Зберегти зведення серії n (.txt)")
            act_csv = menu.addAction("Зберегти таблицю серії n (.csv)")
            if act_txt is not None:
                act_txt.triggered.connect(self._export_series_txt)
            if act_csv is not None:
                act_csv.triggered.connect(self._export_series_csv)
        elif self._active_mode == "compare_methods":
            act_txt = menu.addAction("Зберегти звіт порівняння методів (.txt)")
            act_csv = menu.addAction("Зберегти таблицю порівняння (.csv)")
            if act_txt is not None:
                act_txt.triggered.connect(self._export_compare_txt)
            if act_csv is not None:
                act_csv.triggered.connect(self._export_compare_csv)
        else:
            act_txt = menu.addAction("Зберегти звіт за наборами кутів (.txt)")
            act_csv = menu.addAction("Зберегти таблицю наборів кутів (.csv)")
            if act_txt is not None:
                act_txt.triggered.connect(self._export_angles_txt)
            if act_csv is not None:
                act_csv.triggered.connect(self._export_angles_csv)
                
        menu.adjustSize()
        menu_w = menu.sizeHint().width()
        bottom_right = self._export_btn.mapToGlobal(self._export_btn.rect().bottomRight())
        menu.exec(QPoint(bottom_right.x() - menu_w, bottom_right.y() + 6))
        
    def _export_series_txt(self) -> None:
        if self._last_series is None:
            return
        default_name = f"{self._default_series_stem(self._last_series)}_summary.txt"
        path_str, _ = QFileDialog.getSaveFileName(
            self, "Зберегти зведення серії n", default_name, "Текстові файли (*.txt)"
        )
        if not path_str:
            return
        try:
            export_series_n_txt(Path(path_str), self._last_series, angle_unit=self._angle_unit)
            self.toastRequested.emit("Зведення серії збережено", Path(path_str).name)
        except Exception as exc:
            self._show_error(f"Помилка збереження TXT: {exc}")

    def _export_series_csv(self) -> None:
        if self._last_series is None:
            return
        default_name = f"{self._default_series_stem(self._last_series)}_summary.csv"
        filepath, _ = QFileDialog.getSaveFileName(
            self, "Зберегти таблицю серії n у CSV", default_name, "CSV файли (*.csv)"
        )
        if not filepath:
            return
        if not filepath.lower().endswith(".csv"):
            filepath += ".csv"
        try:
            export_series_n_csv(self._last_series, filepath, angle_unit=self._angle_unit)
            self.toastRequested.emit("Таблицю серії збережено", Path(filepath).name)
        except Exception as exc:
            self._show_error(f"Помилка збереження CSV: {exc}")

    def _export_compare_txt(self) -> None:
        if self._last_compare is None:
            return
        default_name = f"{self._default_compare_stem(self._last_compare)}_summary.txt"
        path_str, _ = QFileDialog.getSaveFileName(
            self, "Зберегти звіт порівняння методів", default_name, "Текстові файли (*.txt)"
        )
        if not path_str:
            return
        try:
            export_methods_compare_txt(Path(path_str), self._last_compare, angle_unit=self._angle_unit)
            self.toastRequested.emit("Звіт порівняння збережено", Path(path_str).name)
        except Exception as exc:
            self._show_error(f"Помилка збереження TXT: {exc}")

    def _export_compare_csv(self) -> None:
        if self._last_compare is None:
            return
        default_name = f"{self._default_compare_stem(self._last_compare)}_summary.csv"
        filepath, _ = QFileDialog.getSaveFileName(
            self, "Зберегти таблицю порівняння у CSV", default_name, "CSV файли (*.csv)"
        )
        if not filepath:
            return
        if not filepath.lower().endswith(".csv"):
            filepath += ".csv"
        try:
            export_methods_compare_csv(self._last_compare, Path(filepath), angle_unit=self._angle_unit)
            self.toastRequested.emit("Таблицю порівняння збережено", Path(filepath).name)
        except Exception as exc:
            self._show_error(f"Помилка збереження CSV: {exc}")
    
    def _export_angles_txt(self) -> None:
        if self._last_angles is None:
            return
        default_name = f"{self._default_angles_stem(self._last_angles)}_summary.txt"
        path_str, _ = QFileDialog.getSaveFileName(
            self, "Зберегти звіт за наборами кутів", default_name, "Текстові файли (*.txt)"
        )
        if not path_str:
            return
        try:
            export_angle_series_txt(Path(path_str), self._last_angles, angle_unit=self._angle_unit)
            self.toastRequested.emit("Звіт за кутами збережено", Path(path_str).name)
        except Exception as exc:
            self._show_error(f"Помилка збереження TXT: {exc}")

    def _export_angles_csv(self) -> None:
        if self._last_angles is None:
            return
        default_name = f"{self._default_angles_stem(self._last_angles)}_summary.csv"
        filepath, _ = QFileDialog.getSaveFileName(
            self, "Зберегти таблицю наборів кутів у CSV", default_name, "CSV файли (*.csv)"
        )
        if not filepath:
            return
        if not filepath.lower().endswith(".csv"):
            filepath += ".csv"
        try:
            export_angle_series_csv(self._last_angles, Path(filepath), angle_unit=self._angle_unit)
            self.toastRequested.emit("Таблицю наборів кутів збережено", Path(filepath).name)
        except Exception as exc:
            self._show_error(f"Помилка збереження CSV: {exc}")
            