"""Сторінка "Дослідження": серійні експерименти, порівняння та аналіз стійкості."""

import math
import re
from pathlib import Path
from typing import Any, Callable, Optional

from PySide6.QtCore import QPoint, Qt, QThread, QTimer, Signal
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLayout,
    QLineEdit,
    QMenu,
    QPushButton,
    QScrollArea,
    QStackedWidget,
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
from optimization import OptimizerOptions
from storage.database import ManipulatorDatabase, ManipulatorRecord, PresetRecord
from storage.io_exchange import (
    export_series_n_csv,
    export_series_n_txt,
    load_import_config,
)
from ui.angle_units import (
    ANGLE_DEG,
    angle_symbol,
    format_angle_value,
    normalize_angle_unit,
    velocity_symbol,
)
from ui.icons import icon_size, load_icon
from ui.plotting_gui import build_series_n_figure
from ui.tokens import GREY, TEAL
from ui.widgets.controls import CleanComboBox, StyledCheckBox
from ui.widgets.dialogs import ProgressDialog, WarningRetryDialog
from ui.widgets.inputs import IntInput, UnitNumberInput, format_clean_float
from ui.widgets.plot_card import PlotCard
from ui.worker import OptimizationRunPayload, SeriesNRunPayload, SeriesNWorker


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


class ResearchPage(QWidget):
    """Екран "Дослідження": серія за n (та подальші режими порівнянь і аналізу)."""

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

        self._last_series: Optional[SeriesNRunPayload] = None
        self._selected_row: int = -1
        self._series_plot_card: Optional[PlotCard] = None
        self._open_calc_btn: Optional[QPushButton] = None
        self._worker: Optional[SeriesNWorker] = None
        self._progress_dialog: Optional[ProgressDialog] = None

        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(8)

        root.addWidget(self._build_left_panel(), 1)
        root.addWidget(self._build_right_panel(), 1)

        self.refresh_data()
        self._update_n_series_preview()

    # ------------------------------------------------------------------
    # Ліва панель: вибір базової задачі та параметрів серії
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
        self._method_combo.addItem("Метод Розенброка", "rosenbrock")
        self._method_combo.addItem("Метод Хука-Дживса", "hooke_jeeves")
        self._method_combo.addItem("Метод Пауелла", "powell")
        h_lay.addWidget(self._method_combo, 1)

        self._run_btn = QPushButton("Запустити", header)
        self._run_btn.setObjectName("PrimaryButton")
        self._run_btn.setFixedHeight(38)
        self._run_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._run_btn.clicked.connect(self._on_run_clicked)
        h_lay.addWidget(self._run_btn)

        layout.addWidget(header)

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
            "Пакетний режим для аналізу збіжності за кількістю гармонік n. "
            "Задайте базову задачу зі сценарію, JSON або вкладки \"Розрахунок\".",
            body,
        )
        sub.setObjectName("SubText")
        sub.setWordWrap(True)
        body_lay.addWidget(sub)

        self._error_banner = QLabel("", body)
        self._error_banner.setObjectName("ErrorBanner")
        self._error_banner.setWordWrap(True)
        self._error_banner.hide()
        body_lay.addWidget(self._error_banner)

        body_lay.addLayout(self._build_base_task_section(body))
        body_lay.addWidget(_h_rule(body))
        body_lay.addLayout(self._build_series_n_section(body))
        body_lay.addWidget(_h_rule(body))
        body_lay.addLayout(self._build_solver_override_section(body))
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

        self._pull_calc_btn = QPushButton("З \"Розрахунку\"", parent)
        self._pull_calc_btn.setObjectName("OutlineTealButton")
        self._pull_calc_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._pull_calc_btn.setFixedHeight(28)
        self._pull_calc_btn.setStyleSheet("font-size: 12px; padding: 0 10px;")
        self._pull_calc_btn.setToolTip("Скопіювати поточні параметри форми з вкладки \"Розрахунок\"")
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
        summary_card.setStyleSheet(
            "QFrame { background-color: #F8FAFA; border: 1px solid #E0E1E6; border-radius: 10px; }"
        )
        sc_lay = QVBoxLayout(summary_card)
        sc_lay.setContentsMargins(14, 12, 14, 12)
        sc_lay.setSpacing(6)

        self._base_source_lbl = QLabel("Базову задачу не обрано", summary_card)
        self._base_source_lbl.setStyleSheet(
            f"font-size: 13px; font-weight: 600; color: {TEAL['links']}; border: none; background: transparent;"
        )
        self._base_source_lbl.setWordWrap(True)
        sc_lay.addWidget(self._base_source_lbl)

        self._base_summary_lbl = QLabel(
            "Оберіть збережений сценарій зі списку вище, імпортуйте JSON або натисніть \"З \"Розрахунку\"\".",
            summary_card,
        )
        self._base_summary_lbl.setStyleSheet(
            "font-size: 13px; color: #4A4C55; border: none; background: transparent;"
        )
        self._base_summary_lbl.setWordWrap(True)
        sc_lay.addWidget(self._base_summary_lbl)

        sec.addWidget(summary_card)
        return sec

    def _build_series_n_section(self, parent: QWidget) -> QVBoxLayout:
        sec = QVBoxLayout()
        sec.setSpacing(10)

        lbl = QLabel("Серія за кількістю гармонік n", parent)
        lbl.setObjectName("SectionTitle")
        sec.addWidget(lbl)

        cap = QLabel("Значення n (через кому або діапазон)", parent)
        cap.setObjectName("FieldLabel")
        sec.addWidget(cap)

        self._n_series_input = QLineEdit(parent)
        self._n_series_input.setFixedHeight(42)
        self._n_series_input.setPlaceholderText("Напр.: 1, 2, 3, 5 або 1-6")
        self._n_series_input.setText("1-5")
        self._n_series_input.setProperty("invalid", False)
        self._n_series_input.textChanged.connect(self._on_n_series_text_changed)
        sec.addWidget(self._n_series_input)

        self._n_series_preview_lbl = QLabel("", parent)
        self._n_series_preview_lbl.setObjectName("SubText")
        self._n_series_preview_lbl.setWordWrap(True)
        sec.addWidget(self._n_series_preview_lbl)

        ws_box = QVBoxLayout()
        ws_box.setContentsMargins(0, 4, 0, 0)
        ws_box.setSpacing(3)

        self._warm_start_chk = StyledCheckBox("Warm Start (послідовне уточнення)", parent=parent)
        self._warm_start_chk.setChecked(True)
        ws_box.addWidget(self._warm_start_chk)

        ws_hint = QLabel(
            "Якщо увімкнено: кожне наступне n стартує з оптимального розв'язку попереднього n "
            "(нові гармоніки = 0). Інакше кожне n рахується незалежно з нуля (z̃ = 0).",
            parent,
        )
        ws_hint.setObjectName("SubText")
        ws_hint.setWordWrap(True)
        ws_hint.setContentsMargins(28, 0, 0, 0)
        ws_box.addWidget(ws_hint)
        sec.addLayout(ws_box)

        self._compare_drives_chk = StyledCheckBox(
            "Порівняти з оптимізацією без пасивних приводів",
            parent=parent,
        )
        self._compare_drives_chk.setChecked(False)
        self._compare_drives_chk.setEnabled(False)
        sec.addWidget(self._compare_drives_chk)
        return sec

    def _build_solver_override_section(self, parent: QWidget) -> QVBoxLayout:
        sec = QVBoxLayout()
        sec.setSpacing(10)

        lbl = QLabel("Параметри чисельного розрахунку", parent)
        lbl.setObjectName("SectionTitle")
        sec.addWidget(lbl)

        row = QHBoxLayout()
        row.setSpacing(10)

        self._num_points_input = IntInput(min_val=20, max_val=2000, placeholder="200", parent=parent)
        self._num_points_input.set_int_value(200)

        self._max_iter_input = IntInput(min_val=10, max_val=5000, placeholder="200", parent=parent)
        self._max_iter_input.set_int_value(200)

        self._tol_input = UnitNumberInput("", "1e-4", parent=parent)
        self._tol_input.set_text("1e-4")

        for cap_text, widget in (
            ("Точок сітки", self._num_points_input),
            ("Макс. ітерацій", self._max_iter_input),
            ("tol — точність", self._tol_input),
        ):
            col = QVBoxLayout()
            col.setSpacing(6)
            c_lbl = QLabel(cap_text, parent)
            c_lbl.setObjectName("FieldLabel")
            col.addWidget(c_lbl)
            col.addWidget(widget)
            row.addLayout(col, 1)

        sec.addLayout(row)
        return sec

    # ------------------------------------------------------------------
    # Права панель: зведена таблиця серії та графік E*(n)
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
        h_lay = QHBoxLayout(header)
        h_lay.setContentsMargins(16, 10, 16, 10)
        h_lay.setSpacing(8)

        tab_lbl = QPushButton("Серія за n", header)
        tab_lbl.setObjectName("ResultTab")
        tab_lbl.setProperty("active", True)
        tab_lbl.setFixedHeight(36)
        tab_lbl.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        h_lay.addWidget(tab_lbl)
        h_lay.addStretch(1)

        self._export_btn = QPushButton(header)
        self._export_btn.setObjectName("IconButton")
        self._export_btn.setFixedSize(40, 38)
        self._export_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._export_btn.setIcon(load_icon(self.assets_dir, "download.svg", 17, TEAL["links"]))
        self._export_btn.setIconSize(icon_size(17))
        self._export_btn.setToolTip("Експорт результатів серії (TXT, CSV)")
        self._export_btn.setEnabled(False)
        self._export_btn.clicked.connect(self._on_export_clicked)
        h_lay.addWidget(self._export_btn)

        layout.addWidget(header)

        self._right_stack = QStackedWidget(card)

        empty = QWidget()
        e_lay = QVBoxLayout(empty)
        e_lay.setAlignment(Qt.AlignmentFlag.AlignCenter)
        e_lbl = QLabel("Оберіть базову задачу та запустіть дослідження.", empty)
        e_lbl.setStyleSheet("font-size: 16px; color: #62636C;")
        e_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        e_lay.addWidget(e_lbl)
        self._right_stack.addWidget(empty)

        self._results_scroll = QScrollArea()
        self._results_scroll.setWidgetResizable(True)
        self._results_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._results_container = QWidget()
        self._results_container.setMinimumWidth(0)
        self._results_layout = QVBoxLayout(self._results_container)
        self._results_layout.setContentsMargins(24, 22, 24, 28)
        self._results_layout.setSpacing(16)
        self._results_scroll.setWidget(self._results_container)
        self._right_stack.addWidget(self._results_scroll)

        layout.addWidget(self._right_stack, 1)
        self._right_stack.setCurrentIndex(0)
        return card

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
        self._angle_unit = normalize_angle_unit(unit)
        self._render_base_summary()

    def sync_initial_from_calculation(self) -> None:
        """Автоматично підтягує заповнену форму з \"Розрахунку\", якщо базову задачу ще не обрано."""
        if self._base_config is not None or self._get_calculation_config is None:
            return
        cfg = self._get_calculation_config()
        ang = cfg.get("angles_deg") or {}
        if all(ang.get(k) is not None for k in ("alpha_1_start", "alpha_1_end", "alpha_2_start", "alpha_2_end")):
            self._apply_base_config(cfg, "Параметри з вкладки \"Розрахунок\"", reset_preset_combo=True)

    def pull_from_calculation(self) -> None:
        if self._get_calculation_config is None:
            return
        cfg = self._get_calculation_config()
        self._apply_base_config(cfg, "Параметри з вкладки \"Розрахунок\"", reset_preset_combo=True)
        self.toastRequested.emit("Базову задачу оновлено", "Скопійовано з вкладки \"Розрахунок\"")

    def _on_preset_activated(self, index: int) -> None:
        key = str(self._preset_combo.itemData(index) or "")
        rec = self._preset_lookup.get(key)
        if rec is None:
            return
        self._apply_base_config(dict(rec.config), f"Сценарій: {rec.name}", reset_preset_combo=False)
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
        self._apply_base_config(cfg, f"Файл: {Path(path_str).name}", reset_preset_combo=True)
        self.toastRequested.emit("Базову задачу імпортовано", Path(path_str).name)

    def _apply_base_config(
        self,
        cfg: dict[str, Any],
        source_label: str,
        reset_preset_combo: bool,
    ) -> None:
        self._clear_validation()
        self._base_config = dict(cfg)
        self._base_source_label = source_label

        if reset_preset_combo:
            self._preset_combo.blockSignals(True)
            self._preset_combo.setCurrentIndex(0)
            self._preset_combo.blockSignals(False)

        m_key = cfg.get("method_key")
        if m_key:
            idx = self._method_combo.findData(str(m_key))
            if idx >= 0:
                self._method_combo.setCurrentIndex(idx)

        self._num_points_input.set_int_value(int(cfg.get("num_points") or 200))
        self._max_iter_input.set_int_value(int(cfg.get("max_iter") or 200))
        tol_v = cfg.get("tol")
        self._tol_input.set_text(_fmt_tol(float(tol_v) if tol_v is not None else None))
        has_drives = self._config_has_drives(cfg)
        self._compare_drives_chk.setEnabled(has_drives)
        self._compare_drives_chk.setChecked(bool(cfg.get("compare_without_drives", False)) and has_drives)

        self._render_base_summary()
        self._update_n_series_preview()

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
            self._base_source_lbl.setText("Базову задачу не обрано")
            self._base_summary_lbl.setText(
                "Оберіть збережений сценарій зі списку вище, імпортуйте JSON або натисніть \"З \"Розрахунку\"\"."
            )
            return

        cfg = self._base_config
        rec = self._resolve_manipulator(cfg)
        self._base_source_lbl.setText(self._base_source_label or "Базова задача")

        mode_names = {"cycle": "Повний цикл", "phase1": "Лише фаза 1", "phase2": "Лише фаза 2"}
        mode = str(cfg.get("mode", "cycle"))
        ang = cfg.get("angles_deg") or {}
        a_sym = angle_symbol(self._angle_unit)

        def fmt_deg(val: Any) -> str:
            if val is None:
                return "—"
            return format_angle_value(math.radians(float(val)), self._angle_unit, decimals_deg=1, decimals_rad=2)

        lines = [
            f"Маніпулятор: {rec.name if rec is not None else 'немає у базі'}",
            f"Режим: {mode_names.get(mode, mode)} · "
            f"α₁: {fmt_deg(ang.get('alpha_1_start'))} → {fmt_deg(ang.get('alpha_1_end'))} {a_sym} · "
            f"α₂: {fmt_deg(ang.get('alpha_2_start'))} → {fmt_deg(ang.get('alpha_2_end'))} {a_sym}",
        ]

        phase_parts: list[str] = []
        if mode in ("cycle", "phase1"):
            t1 = cfg.get("T_1")
            m = cfg.get("payload_mass")
            phase_parts.append(f"T₁ = {format_clean_float(float(t1))} с" if t1 is not None else "T₁ = —")
            phase_parts.append(f"m = {format_clean_float(float(m))} кг" if m is not None else "m = —")
        if mode in ("cycle", "phase2"):
            t2 = cfg.get("T_2")
            phase_parts.append(f"T₂ = {format_clean_float(float(t2))} с" if t2 is not None else "T₂ = —")
        lines.append(" · ".join(phase_parts))

        u1 = cfg.get("use_drive_1")
        u2 = cfg.get("use_drive_2")
        if u1 is None:
            u1 = cfg.get("drive_1") is not None if mode == "cycle" else False
        if u2 is None:
            u2 = cfg.get("drive_2") is not None if mode == "cycle" else False
        if u1 or u2:
            d_list = [name for flag, name in ((u1, "O₁"), (u2, "O₂")) if flag]
            lines.append(f"Пасивні приводи: {', '.join(d_list)}")
        else:
            lines.append("Пасивні приводи: вимкнено")

        restarts = int(cfg.get("restarts") or 0)
        lim = cfg.get("limits") or {}
        has_lim = any(lim.get(k) is not None for k in (
            "alpha_1_min_deg", "alpha_1_max_deg", "alpha_2_min_deg", "alpha_2_max_deg",
            "max_d_alpha_1", "max_d_alpha_2", "max_u_1", "max_u_2",
        ))
        extras: list[str] = []
        if restarts > 0:
            extras.append(f"мультистарт: +{restarts}")
        if has_lim:
            extras.append("обмеження на рух: увімкнено")
        if extras:
            lines.append(" · ".join(extras))

        self._base_summary_lbl.setText("\n".join(lines))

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

    def _clear_validation(self) -> None:
        self._error_banner.hide()
        self._error_banner.clear()
        if self._n_series_input.property("invalid"):
            self._n_series_input.setProperty("invalid", False)
            self._n_series_input.setToolTip("")
            self._n_series_input.style().unpolish(self._n_series_input)
            self._n_series_input.style().polish(self._n_series_input)
        for w in (self._num_points_input, self._max_iter_input, self._tol_input):
            w.set_invalid(False)

    def _show_error(self, message: str) -> None:
        self._error_banner.setText(message)
        self._error_banner.show()

    def _collect_run_inputs(
        self,
    ) -> Optional[tuple[ManipulatorRecord, ExperimentSetup, list[int], OptimizerOptions]]:
        self._clear_validation()
        if self._base_config is None:
            self._show_error(
                "Спочатку оберіть базову задачу (сценарій, JSON або кнопку \"З \"Розрахунку\"\")."
            )
            return None

        cfg = self._base_config
        rec = self._resolve_manipulator(cfg)
        if rec is None:
            self._show_error("У базі немає жодного маніпулятора. Створіть його на вкладці \"Маніпулятори\".")
            return None

        n_values, n_err = parse_n_series(self._n_series_input.text())
        if n_err:
            self._n_series_input.setProperty("invalid", True)
            self._n_series_input.setToolTip(n_err)
            self._n_series_input.style().unpolish(self._n_series_input)
            self._n_series_input.style().polish(self._n_series_input)
            self._show_error(n_err)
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
                    if fv < lo - 1e-6 or fv > hi + 1e-6:
                        raise ValueError(
                            f"Стартове значення {key}{joint} у базовій задачі виходить за межі маніпулятора."
                        )
                    vals.append(fv)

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

        num_points = self._num_points_input.int_value()
        if num_points is None or num_points < 20:
            self._num_points_input.set_invalid(True, "Кількість точок має бути ≥ 20.")
            self._show_error("Кількість точок сітки має бути ≥ 20.")
            return None

        max_iter = self._max_iter_input.int_value()
        if max_iter is None or max_iter < 10:
            self._max_iter_input.set_invalid(True, "Максимум ітерацій має бути ≥ 10.")
            self._show_error("Максимум ітерацій має бути ≥ 10.")
            return None

        tol_val = self._tol_input.value()
        if tol_val is None or tol_val <= 0:
            self._tol_input.set_invalid(True, "Точність tol має бути додатною.")
            self._show_error("Точність tol має бути додатним числом.")
            return None

        raw_lim = cfg.get("limits") or {}
        lim_a1 = (
            (math.radians(float(raw_lim["alpha_1_min_deg"])), math.radians(float(raw_lim["alpha_1_max_deg"])))
            if raw_lim.get("alpha_1_min_deg") is not None and raw_lim.get("alpha_1_max_deg") is not None
            else None
        )
        lim_a2 = (
            (math.radians(float(raw_lim["alpha_2_min_deg"])), math.radians(float(raw_lim["alpha_2_max_deg"])))
            if raw_lim.get("alpha_2_min_deg") is not None and raw_lim.get("alpha_2_max_deg") is not None
            else None
        )
        lim_da1 = float(raw_lim["max_d_alpha_1"]) if raw_lim.get("max_d_alpha_1") is not None else None
        lim_da2 = float(raw_lim["max_d_alpha_2"]) if raw_lim.get("max_d_alpha_2") is not None else None
        lim_u1 = float(raw_lim["max_u_1"]) if raw_lim.get("max_u_1") is not None else None
        lim_u2 = float(raw_lim["max_u_2"]) if raw_lim.get("max_u_2") is not None else None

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
        operation = OperationConfig(angles=angles, T_1=t1_val, T_2=t2_val, payload_mass=mass_val)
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
            restarts=int(cfg.get("restarts") or 0),
            seed=cfg.get("seed"),
            start_scale=float(cfg.get("start_scale") or 0.1),
            method=str(self._method_combo.currentData() or "rosenbrock"),
        )
        return rec, setup, n_values, options

    # ------------------------------------------------------------------
    # Запуск і завершення воркера серії
    # ------------------------------------------------------------------
    def _on_run_clicked(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return

        collected = self._collect_run_inputs()
        if collected is None:
            return
        rec, setup, n_values, options = collected

        self._run_btn.setEnabled(False)
        self._progress_dialog = ProgressDialog(self.window())
        self._worker = SeriesNWorker(
            manipulator_record=rec,
            setup=setup,
            n_values=n_values,
            warm_start=self._warm_start_chk.isChecked(),
            options=options,
            method_name=self._method_combo.currentText(),
            compare_without_drives=self._compare_drives_chk.isChecked(),
            parent=self,
        )
        self._progress_dialog.stopRequested.connect(self._worker.request_stop)
        self._worker.completed.connect(self._on_series_completed)
        self._worker.progress.connect(self._progress_dialog.set_status)
        self._worker.cancelled.connect(self._on_worker_cancelled)
        self._worker.failed.connect(self._on_worker_failed)

        self._progress_dialog.start()
        self._progress_dialog.show()
        worker = self._worker
        QTimer.singleShot(25, lambda: self._start_worker_if_active(worker))

    def _start_worker_if_active(self, worker: SeriesNWorker) -> None:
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

    def _on_series_completed(self, series: SeriesNRunPayload) -> None:
        self._cleanup_worker()
        self._last_series = series
        self._selected_row = min(range(len(series.runs)), key=lambda i: series.runs[i].result.optimal_energy)
        self._render_series_results(series)
        self._right_stack.setCurrentIndex(1)
        self._export_btn.setEnabled(True)

        best_run = series.runs[self._selected_row]
        change_str = _fmt_change_pct(series.baseline.optimal_energy, best_run.result.optimal_energy)
        self.toastRequested.emit(
            "Дослідження завершено",
            f"краще n = {best_run.n_harmonics}: {_fmt_num(best_run.result.optimal_energy, 2)} Дж "
            f"({change_str}) за {_fmt_duration(series.total_elapsed_time)}",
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
    # Рендеринг результатів серії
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

    def _render_series_results(self, series: SeriesNRunPayload) -> None:
        if self._series_plot_card is not None:
            self._series_plot_card.close_figure()
            self._series_plot_card = None

        self._clear_layout(self._results_layout)
        host = self._results_container
        lay = self._results_layout

        title = QLabel("Серія оптимізацій за n", host)
        title.setObjectName("PageTitle")
        title.setWordWrap(True)
        lay.addWidget(title)

        best_idx = min(range(len(series.runs)), key=lambda i: series.runs[i].result.optimal_energy)
        best_run = series.runs[best_idx]
        base_e = series.baseline.optimal_energy
        best_e = best_run.result.optimal_energy

        metric_wrap = QWidget(host)
        metric_row = QHBoxLayout(metric_wrap)
        metric_row.setContentsMargins(0, 0, 0, 0)
        metric_row.setSpacing(10)

        metric_lbl = QLabel(
            f"<span style='font-family: Poppins, Inter 18pt; font-size: 19px; font-weight: 600; color: #62636C;'>"
            f"{_fmt_num(base_e, 2)}</span>"
            f"<span style='font-family: Poppins, Inter 18pt; font-size: 13px; font-weight: 600; color: #62636C;'>"
            f"&nbsp;Дж</span>"
            f"<span style='font-size: 17px; color: #9A9CA6;'>&nbsp;&nbsp;\u2192&nbsp;&nbsp;</span>"
            f"<span style='font-family: Poppins, Inter 18pt; font-size: 32px; font-weight: 700; color: {TEAL['links']};'>"
            f"{_fmt_num(best_e, 2)}</span>"
            f"<span style='font-family: Poppins, Inter 18pt; font-size: 16px; font-weight: 700; color: {TEAL['links']};'>"
            f"&nbsp;Дж</span>",
            metric_wrap,
        )
        badge = QLabel(_fmt_change_pct(base_e, best_e), metric_wrap)
        badge.setObjectName("EnergyBadge")
        badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        badge.setFixedHeight(26)

        best_chip = QLabel(f"найкраще: n = {best_run.n_harmonics}", metric_wrap)
        best_chip.setStyleSheet(
            "font-size: 12.5px; font-weight: 600; color: #62636C; "
            "background: #F4F5F7; border: 1px solid #E0E1E6; border-radius: 12px; padding: 2px 10px;"
        )
        best_chip.setFixedHeight(26)

        metric_row.addWidget(metric_lbl, 0, Qt.AlignmentFlag.AlignVCenter)
        metric_row.addWidget(badge, 0, Qt.AlignmentFlag.AlignVCenter)
        metric_row.addWidget(best_chip, 0, Qt.AlignmentFlag.AlignVCenter)
        metric_row.addStretch(1)
        lay.addWidget(metric_wrap)

        ws_text = "Warm Start" if series.warm_start else "незалежні старти (z̃ = 0)"
        meta = QLabel(
            f"{series.method_name} · {ws_text} · разом {_fmt_duration(series.total_elapsed_time)}",
            host,
        )
        meta.setObjectName("SubText")
        meta.setWordWrap(True)
        lay.addWidget(meta)

        has_nd = all(r.active_only_result is not None for r in series.runs)
        headers = ["n", "E*, Дж"]
        if has_nd:
            headers.append("Без пр.")
        headers.extend(["Зміна", "Ітер.", "Обчисл.", "Час"])

        table = QTableWidget(len(series.runs), len(headers), host)
        table.setHorizontalHeaderLabels(headers)
        if has_nd:
            nd_hdr = table.horizontalHeaderItem(2)
            if nd_hdr is not None:
                nd_hdr.setToolTip("Енергія без пасивних приводів, Дж")
        table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        table.setCursor(Qt.CursorShape.PointingHandCursor)

        table.setShowGrid(False)
        table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        pad_x = 5 if has_nd else 8
        font_sz = "13px" if has_nd else "13.5px"
        table.setStyleSheet(
            f"QTableWidget {{ background: #FFFFFF; border: 1px solid #E0E1E6; border-radius: 8px; "
            f"font-size: {font_sz}; color: #1E1F24; }}"
            "QHeaderView { background: transparent; border: none; }"
            f"QHeaderView::section {{ background: #F8FAFA; color: #62636C; font-weight: 600; "
            f"font-size: 12.5px; border: none; border-bottom: 1px solid #E0E1E6; padding: 0 {pad_x}px; }}"
            "QHeaderView::section:first { border-top-left-radius: 7px; }"
            "QHeaderView::section:last { border-top-right-radius: 7px; }"
            f"QTableWidget::item {{ padding: 0 {pad_x}px; border-bottom: 1px solid #F0F1F4; }}"
            f"QTableWidget::item:selected {{ background: {TEAL['interactive1']}; color: {TEAL['links']}; font-weight: 700; }}"
        )
        v_hdr = table.verticalHeader()
        if v_hdr is not None:
            v_hdr.setVisible(False)
            v_hdr.setDefaultSectionSize(34)
            v_hdr.setMinimumSectionSize(34)
        h_hdr = table.horizontalHeader()
        if h_hdr is not None:
            h_hdr.setFixedHeight(34)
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
            n_label = f"n = {run.n_harmonics}" + (" ★" if row_i == best_idx else "")
            vals = [n_label, _fmt_num(res.optimal_energy, 2)]
            if has_nd and run.active_only_result is not None:
                vals.append(_fmt_num(run.active_only_result.optimal_energy, 2))
            vals.extend(
                [
                    _fmt_change_pct(base_e, res.optimal_energy),
                    _fmt_int(res.iterations),
                    _fmt_int(res.func_evals),
                    _fmt_duration(res.elapsed_time),
                ]
            )
            for col_i, text in enumerate(vals):
                item = QTableWidgetItem(text)
                align = Qt.AlignmentFlag.AlignLeft if col_i == 0 else Qt.AlignmentFlag.AlignRight
                item.setTextAlignment(align | Qt.AlignmentFlag.AlignVCenter)
                table.setItem(row_i, col_i, item)

        header_h = h_hdr.height() if h_hdr is not None else 34
        rows_h = sum(table.rowHeight(r) for r in range(table.rowCount()))
        table.setFixedHeight(min(300, header_h + rows_h + table.frameWidth() * 2))
        table.selectRow(self._selected_row)
        table.cellClicked.connect(self._on_table_row_clicked)
        table.cellDoubleClicked.connect(self._on_table_row_double_clicked)
        lay.addWidget(table)

        action_row = QHBoxLayout()
        action_row.setContentsMargins(2, 0, 0, 2)
        action_row.setSpacing(10)

        hint_lbl = QLabel("Двічі клікніть рядок для перегляду графіків і кінограм.", host)
        hint_lbl.setObjectName("SubText")
        hint_lbl.setWordWrap(True)
        action_row.addWidget(hint_lbl, 1)

        cur_n = series.runs[self._selected_row].n_harmonics
        self._open_calc_btn = QPushButton(f'Відкрити n = {cur_n} у "Розрахунку"', host)
        self._open_calc_btn.setObjectName("OutlineTealButton")
        self._open_calc_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._open_calc_btn.setFixedHeight(32)
        self._open_calc_btn.setStyleSheet("font-size: 12.5px; padding: 0 12px;")
        self._open_calc_btn.clicked.connect(self._open_selected_in_calculation)
        action_row.addWidget(self._open_calc_btn)
        lay.addLayout(action_row)

        stem = self._default_series_stem(series)
        fn_e, fig_e = build_series_n_figure(series)
        self._series_plot_card = PlotCard(
            title="Залежність витрат енергії E*(n)",
            figure=fig_e,
            assets_dir=self.assets_dir,
            default_filename=f"{stem}_{fn_e}",
            emphasized=True,
            parent=host,
        )
        lay.addWidget(self._series_plot_card)
        lay.addStretch(1)

    def _on_table_row_clicked(self, row: int, _col: int) -> None:
        if self._last_series is None or not (0 <= row < len(self._last_series.runs)):
            return
        self._selected_row = row
        if self._open_calc_btn is not None:
            n_val = self._last_series.runs[row].n_harmonics
            self._open_calc_btn.setText(f"Відкрити n = {n_val} у \"Розрахунку\"")

    def _on_table_row_double_clicked(self, row: int, _col: int) -> None:
        self._on_table_row_clicked(row, _col)
        self._open_selected_in_calculation()

    def _open_selected_in_calculation(self) -> None:
        if self._last_series is None or not (0 <= self._selected_row < len(self._last_series.runs)):
            return
        payload = self._last_series.runs[self._selected_row]
        self.openInCalculationRequested.emit(payload)

    # ------------------------------------------------------------------
    # Експорт результатів серії
    # ------------------------------------------------------------------
    def _default_series_stem(self, series: SeriesNRunPayload) -> str:
        raw_name = series.manipulator_record.name.strip() or "manipulator"
        safe = re.sub(r"[^\w\-]+", "_", raw_name, flags=re.UNICODE).strip("_")
        return f"{safe}_{series.setup.mode}_n{series.n_values[0]}-{series.n_values[-1]}"

    def _on_export_clicked(self) -> None:
        if self._last_series is None:
            return
        menu = QMenu(self)
        menu.setObjectName("ExportMenu")
        menu.setWindowFlags(
            menu.windowFlags()
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.NoDropShadowWindowHint
        )
        menu.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)

        act_txt = menu.addAction("Зберегти зведення серії n (.txt)")
        act_csv = menu.addAction("Зберегти таблицю серії n (.csv)")
        if act_txt is not None:
            act_txt.triggered.connect(self._export_series_txt)
        if act_csv is not None:
            act_csv.triggered.connect(self._export_series_csv)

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
            