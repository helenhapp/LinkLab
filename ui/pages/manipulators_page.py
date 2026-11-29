"""Сторінка "Маніпулятори": пошук, перегляд, створення, копіювання та видалення у SQLite3."""

from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from storage.database import ManipulatorDatabase, ManipulatorRecord
from ui.tokens import GREY, TEAL
from ui.widgets.dialogs import ConfirmDeleteDialog
from ui.widgets.inputs import UnitNumberInput, format_clean_float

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
)


def _repolish(widget: QWidget) -> None:
    widget.style().unpolish(widget)
    widget.style().polish(widget)
    widget.update()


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


def _set_input_placeholder(inp: UnitNumberInput, text: str) -> None:
    line_edit = inp.findChild(QLineEdit)
    if line_edit is not None:
        line_edit.setPlaceholderText(text)


class ManipulatorsPage(QWidget):
    """Двоколонковий екран керування маніпуляторами."""

    manipulatorsChanged = Signal()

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
        self._selected_id: Optional[int] = None
        self._previous_id: Optional[int] = None
        self._mode: str = "create"  # "create" | "view"
        self._angle_unit: str = ANGLE_DEG

        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(8)

        root.addWidget(self._build_list_column())
        root.addWidget(self._build_detail_column(), 1)

        self.set_angle_unit(self._angle_unit)
        self.refresh_list(select_first_if_needed=True)

    # ------------------------------------------------------------------
    # Ліва колонка: пошук + список + "+ Додати"
    # ------------------------------------------------------------------
    def _build_list_column(self) -> QFrame:
        card = QFrame(self)
        card.setObjectName("ListCard")
        card.setFixedWidth(250)

        layout = QVBoxLayout(card)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        header = QFrame(card)
        header.setObjectName("PanelHeader")
        header.setFixedHeight(58)
        h_layout = QHBoxLayout(header)
        h_layout.setContentsMargins(14, 10, 14, 10)

        self._search_input = QLineEdit(header)
        self._search_input.setPlaceholderText("Пошук...")
        self._search_input.setFixedHeight(40)
        self._search_input.textChanged.connect(lambda: self.refresh_list(select_first_if_needed=False))
        h_layout.addWidget(self._search_input)
        layout.addWidget(header)

        scroll = QScrollArea(card)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        scroll_body = QWidget()
        scroll_layout = QVBoxLayout(scroll_body)
        scroll_layout.setContentsMargins(14, 16, 14, 16)
        scroll_layout.setSpacing(10)

        self._items_container = QWidget(scroll_body)
        self._items_layout = QVBoxLayout(self._items_container)
        self._items_layout.setContentsMargins(0, 0, 0, 0)
        self._items_layout.setSpacing(6)
        scroll_layout.addWidget(self._items_container)

        self._empty_search_lbl = QLabel("Нічого не знайдено", scroll_body)
        self._empty_search_lbl.setObjectName("SubText")
        self._empty_search_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._empty_search_lbl.hide()
        scroll_layout.addWidget(self._empty_search_lbl)

        self._add_btn = QPushButton("+ Додати", scroll_body)
        self._add_btn.setObjectName("AddListButton")
        self._add_btn.setFixedHeight(42)
        self._add_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._add_btn.clicked.connect(lambda: self.open_create_mode())
        scroll_layout.addWidget(self._add_btn)

        scroll_layout.addStretch(1)
        scroll.setWidget(scroll_body)
        layout.addWidget(scroll, 1)
        return card

    # ------------------------------------------------------------------
    # Права колонка: шапка дій + стек (створення / перегляд)
    # ------------------------------------------------------------------
    def _build_detail_column(self) -> QFrame:
        card = QFrame(self)
        card.setObjectName("ContentCard")

        layout = QVBoxLayout(card)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # Верхня панель дій
        header = QFrame(card)
        header.setObjectName("PanelHeader")
        header.setFixedHeight(58)
        h_layout = QHBoxLayout(header)
        h_layout.setContentsMargins(24, 10, 24, 10)
        h_layout.addStretch(1)

        self._header_stack = QStackedWidget(header)
        self._header_stack.setMaximumHeight(40)

        # Кнопки для режиму створення
        create_actions = QWidget()
        ca_layout = QHBoxLayout(create_actions)
        ca_layout.setContentsMargins(0, 0, 0, 0)
        ca_layout.setSpacing(10)

        self._cancel_btn = QPushButton("Скасувати", create_actions)
        self._cancel_btn.setObjectName("SecondaryButton")
        self._cancel_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._cancel_btn.clicked.connect(self._on_cancel_create)

        self._create_btn = QPushButton("Створити", create_actions)
        self._create_btn.setObjectName("PrimaryButton")
        self._create_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._create_btn.clicked.connect(self._on_submit_create)

        ca_layout.addWidget(self._cancel_btn)
        ca_layout.addWidget(self._create_btn)
        self._header_stack.addWidget(create_actions)

        # Кнопки для режиму перегляду
        view_actions = QWidget()
        va_layout = QHBoxLayout(view_actions)
        va_layout.setContentsMargins(0, 0, 0, 0)
        va_layout.setSpacing(10)

        self._delete_btn = QPushButton("Видалити", view_actions)
        self._delete_btn.setObjectName("DangerOutlineButton")
        self._delete_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._delete_btn.clicked.connect(self._on_delete_selected)

        self._copy_btn = QPushButton("Створити копію", view_actions)
        self._copy_btn.setObjectName("OutlineTealButton")
        self._copy_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._copy_btn.clicked.connect(self._on_copy_selected)

        va_layout.addWidget(self._delete_btn)
        va_layout.addWidget(self._copy_btn)
        self._header_stack.addWidget(view_actions)

        h_layout.addWidget(self._header_stack)
        layout.addWidget(header)

        # Прокручувана робоча область
        scroll = QScrollArea(card)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        self._body_stack = QStackedWidget()
        self._body_stack.addWidget(self._build_create_form())
        self._body_stack.addWidget(self._build_view_panel())

        scroll.setWidget(self._body_stack)
        layout.addWidget(scroll, 1)
        return card

    # ------------------------------------------------------------------
    # Форма "Новий маніпулятор"
    # ------------------------------------------------------------------
    def _build_create_form(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(28, 24, 28, 28)
        layout.setSpacing(18)

        # Заголовок і пояснення
        title_box = QVBoxLayout()
        title_box.setSpacing(4)
        title = QLabel("Новий маніпулятор", page)
        title.setObjectName("PageTitle")
        sub = QLabel(
            "Створений маніпулятор не можна змінити, бо від його параметрів залежать результати оптимізації.",
            page,
        )
        sub.setObjectName("SubText")
        sub.setWordWrap(True)
        title_box.addWidget(title)
        title_box.addWidget(sub)
        layout.addLayout(title_box)

        self._error_banner = QLabel("", page)
        self._error_banner.setObjectName("ErrorBanner")
        self._error_banner.setWordWrap(True)
        self._error_banner.hide()
        layout.addWidget(self._error_banner)

        # Геометрія та матеріал (сітка 2×3)
        geom_grid = QGridLayout()
        geom_grid.setHorizontalSpacing(14)
        geom_grid.setVerticalSpacing(14)

        self._name_input = QLineEdit(page)
        self._name_input.setFixedHeight(42)
        self._name_input.setPlaceholderText("Напр. Стандартна модель")
        self._name_input.setProperty("invalid", False)
        self._name_input.textChanged.connect(self._clear_name_invalid)

        self._l1_input = UnitNumberInput("м", "0.8", parent=page)
        self._l2_input = UnitNumberInput("м", "0.5", parent=page)
        self._d_out_input = UnitNumberInput("м", "0.1", parent=page)
        self._d_in_input = UnitNumberInput("м", "0.094", parent=page)
        self._rho_input = UnitNumberInput("кг/м³", "7850", parent=page)

        fields_spec: list[tuple[int, int, str, QWidget]] = [
            (0, 0, "Назва маніпулятора", self._name_input),
            (0, 1, "Довжина ланки l₁", self._l1_input),
            (0, 2, "Довжина ланки l₂", self._l2_input),
            (1, 0, "Зовнішній діаметр D", self._d_out_input),
            (1, 1, "Внутрішній діаметр d", self._d_in_input),
            (1, 2, "Густина матеріалу ρ", self._rho_input),
        ]
        for row_idx, col_idx, label_text, widget in fields_spec:
            cell = QVBoxLayout()
            cell.setSpacing(6)
            lbl = QLabel(label_text, page)
            lbl.setObjectName("FieldLabel")
            cell.addWidget(lbl)
            cell.addWidget(widget)
            geom_grid.addLayout(cell, row_idx, col_idx)
            geom_grid.setColumnStretch(col_idx, 1)

        layout.addLayout(geom_grid)
        layout.addSpacing(6)

        # Секція "Пасивні приводи"
        drives_title = QLabel("Пасивні приводи", page)
        drives_title.setObjectName("SectionTitle")
        layout.addWidget(drives_title)

        table_grid = QGridLayout()
        table_grid.setHorizontalSpacing(10)
        table_grid.setVerticalSpacing(10)

        h_o1 = QLabel("Шарнір O₁", page)
        h_o1.setObjectName("TealHeader")
        h_o1.setAlignment(Qt.AlignmentFlag.AlignCenter)
        h_o2 = QLabel("Шарнір O₂", page)
        h_o2.setObjectName("TealHeader")
        h_o2.setAlignment(Qt.AlignmentFlag.AlignCenter)

        table_grid.addWidget(h_o1, 0, 1, 1, 3)
        table_grid.addWidget(h_o2, 0, 5, 1, 3)
        table_grid.addWidget(_h_rule(page), 1, 1, 1, 7)

        for col_idx, text in ((2, "Min"), (3, "Max"), (6, "Min"), (7, "Max")):
            lbl = QLabel(text, page)
            lbl.setObjectName("FieldLabel")
            lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            table_grid.addWidget(lbl, 2, col_idx)

        table_grid.addWidget(_h_rule(page), 3, 1, 1, 7)

        self._drive_inputs: dict[str, UnitNumberInput] = {}
        rows_spec = [
            ("Н·м/рад", "c₁", "c1_min", "0", "c1_max", "50", "c₂", "c2_min", "0", "c2_max", "25"),
            ("рад", "θ₁", "theta1_min", "0", "theta1_max", "1.57", "θ₂", "theta2_min", "0", "theta2_max", "3.14"),
            ("Н·м·с/рад", "k₁", "k1_min", "0", "k1_max", "10", "k₂", "k2_min", "0", "k2_max", "5"),
        ]

        grid_row = 4
        for idx, (unit, p1, k1_lo, ph1_lo, k1_hi, ph1_hi, p2, k2_lo, ph2_lo, k2_hi, ph2_hi) in enumerate(rows_spec):
            if idx > 0:
                table_grid.addWidget(_h_rule(page), grid_row, 0, 1, 8)
                grid_row += 1

            unit_lbl = QLabel(unit, page)
            unit_lbl.setStyleSheet("font-size: 14px; color: #1E1F24;")
            table_grid.addWidget(unit_lbl, grid_row, 0)
            
            if idx == 1:
                self._create_theta_unit_lbl = unit_lbl

            p1_lbl = QLabel(p1, page)
            p1_lbl.setObjectName("TealParam")
            p1_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            table_grid.addWidget(p1_lbl, grid_row, 1)

            in_1_lo = UnitNumberInput("", ph1_lo, parent=page)
            in_1_hi = UnitNumberInput("", ph1_hi, parent=page)
            self._drive_inputs[k1_lo] = in_1_lo
            self._drive_inputs[k1_hi] = in_1_hi
            table_grid.addWidget(in_1_lo, grid_row, 2)
            table_grid.addWidget(in_1_hi, grid_row, 3)

            p2_lbl = QLabel(p2, page)
            p2_lbl.setObjectName("TealParam")
            p2_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            table_grid.addWidget(p2_lbl, grid_row, 5)

            in_2_lo = UnitNumberInput("", ph2_lo, parent=page)
            in_2_hi = UnitNumberInput("", ph2_hi, parent=page)
            self._drive_inputs[k2_lo] = in_2_lo
            self._drive_inputs[k2_hi] = in_2_hi
            table_grid.addWidget(in_2_lo, grid_row, 6)
            table_grid.addWidget(in_2_hi, grid_row, 7)

            grid_row += 1

        # Вертикальний розділювач між Шарнір O₁ і Шарнір O₂
        table_grid.addWidget(_v_rule(page), 0, 4, grid_row, 1)

        table_grid.setColumnMinimumWidth(0, 74)
        table_grid.setColumnMinimumWidth(1, 24)
        table_grid.setColumnMinimumWidth(5, 24)
        for c in (2, 3, 6, 7):
            table_grid.setColumnStretch(c, 1)

        layout.addLayout(table_grid)

        self._create_hint_lbl = QLabel(
            "Підказка: для дробових чисел використовуйте крапку (кома замінюється автоматично); кути θ₁, θ₂ задаються в радіанах.",
            page,
        )
        self._create_hint_lbl.setObjectName("SubText")
        self._create_hint_lbl.setWordWrap(True)
        layout.addWidget(self._create_hint_lbl)

        layout.addStretch(1)
        return page

    # ------------------------------------------------------------------
    # Панель перегляду "Параметри маніпулятора" (read-only)
    # ------------------------------------------------------------------
    def _build_view_panel(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(28, 24, 28, 28)
        layout.setSpacing(18)

        title_box = QVBoxLayout()
        title_box.setSpacing(4)
        title = QLabel("Параметри маніпулятора", page)
        title.setObjectName("PageTitle")
        sub = QLabel(
            "Створений маніпулятор не можна змінити, бо від його параметрів залежать результати оптимізації.",
            page,
        )
        sub.setObjectName("SubText")
        sub.setWordWrap(True)
        title_box.addWidget(title)
        title_box.addWidget(sub)
        layout.addLayout(title_box)

        geom_grid = QGridLayout()
        geom_grid.setHorizontalSpacing(14)
        geom_grid.setVerticalSpacing(16)

        self._view_labels: dict[str, QLabel] = {}
        view_spec = [
            (0, 0, "Назва маніпулятора", "name", True),
            (0, 1, "Довжина ланки l₁", "l1", False),
            (0, 2, "Довжина ланки l₂", "l2", False),
            (1, 0, "Зовнішній діаметр D", "d_out", False),
            (1, 1, "Внутрішній діаметр d", "d_in", False),
            (1, 2, "Густина матеріалу ρ", "rho", False),
        ]
        for row_idx, col_idx, caption, key, is_name in view_spec:
            cell = QVBoxLayout()
            cell.setSpacing(6)
            lbl = QLabel(caption, page)
            lbl.setObjectName("FieldLabel")
            val_lbl = QLabel("—", page)
            if is_name:
                val_lbl.setStyleSheet(
                    f"font-size: 18px; font-weight: 700; color: {TEAL['links']};"
                )
                val_lbl.setWordWrap(True)
            else:
                val_lbl.setStyleSheet("font-size: 16px; font-weight: 500; color: #1E1F24;")
            val_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            self._view_labels[key] = val_lbl
            cell.addWidget(lbl)
            cell.addWidget(val_lbl)
            geom_grid.addLayout(cell, row_idx, col_idx)
            geom_grid.setColumnStretch(col_idx, 1)

        layout.addLayout(geom_grid)
        layout.addSpacing(8)

        drives_title = QLabel("Пасивні приводи", page)
        drives_title.setObjectName("SectionTitle")
        layout.addWidget(drives_title)

        table_grid = QGridLayout()
        table_grid.setHorizontalSpacing(12)
        table_grid.setVerticalSpacing(12)

        h_o1 = QLabel("Шарнір O₁", page)
        h_o1.setObjectName("TealHeader")
        h_o1.setAlignment(Qt.AlignmentFlag.AlignCenter)
        h_o2 = QLabel("Шарнір O₂", page)
        h_o2.setObjectName("TealHeader")
        h_o2.setAlignment(Qt.AlignmentFlag.AlignCenter)

        table_grid.addWidget(h_o1, 0, 1, 1, 3)
        table_grid.addWidget(h_o2, 0, 5, 1, 3)
        table_grid.addWidget(_h_rule(page), 1, 1, 1, 7)

        for col_idx, text in ((2, "Min"), (3, "Max"), (6, "Min"), (7, "Max")):
            lbl = QLabel(text, page)
            lbl.setObjectName("FieldLabel")
            lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            table_grid.addWidget(lbl, 2, col_idx)

        table_grid.addWidget(_h_rule(page), 3, 1, 1, 7)

        self._view_drive_labels: dict[str, QLabel] = {}
        rows_spec = [
            ("Н·м/рад", "c₁", "c1_min", "c1_max", "c₂", "c2_min", "c2_max"),
            ("рад", "θ₁", "theta1_min", "theta1_max", "θ₂", "theta2_min", "theta2_max"),
            ("Н·м·с/рад", "k₁", "k1_min", "k1_max", "k₂", "k2_min", "k2_max"),
        ]

        grid_row = 4
        for idx, (unit, p1, k1_lo, k1_hi, p2, k2_lo, k2_hi) in enumerate(rows_spec):
            if idx > 0:
                table_grid.addWidget(_h_rule(page), grid_row, 0, 1, 8)
                grid_row += 1

            unit_lbl = QLabel(unit, page)
            unit_lbl.setStyleSheet("font-size: 14px; color: #1E1F24;")
            table_grid.addWidget(unit_lbl, grid_row, 0)
            
            if idx == 1:
                self._view_theta_unit_lbl = unit_lbl

            p1_lbl = QLabel(p1, page)
            p1_lbl.setObjectName("TealParam")
            p1_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            table_grid.addWidget(p1_lbl, grid_row, 1)

            for col_idx, key in ((2, k1_lo), (3, k1_hi), (6, k2_lo), (7, k2_hi)):
                val_lbl = QLabel("—", page)
                val_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                val_lbl.setStyleSheet("font-size: 16px; font-weight: 500; color: #1E1F24;")
                val_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
                self._view_drive_labels[key] = val_lbl
                table_grid.addWidget(val_lbl, grid_row, col_idx)

            p2_lbl = QLabel(p2, page)
            p2_lbl.setObjectName("TealParam")
            p2_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            table_grid.addWidget(p2_lbl, grid_row, 5)

            grid_row += 1

        table_grid.addWidget(_v_rule(page), 0, 4, grid_row, 1)

        table_grid.setColumnMinimumWidth(0, 74)
        table_grid.setColumnMinimumWidth(1, 24)
        table_grid.setColumnMinimumWidth(5, 24)
        for c in (2, 3, 6, 7):
            table_grid.setColumnStretch(c, 1)

        layout.addLayout(table_grid)
        layout.addStretch(1)
        return page

    # ------------------------------------------------------------------
    # Робота зі списком і режимами
    # ------------------------------------------------------------------
    def set_angle_unit(self, unit: str) -> None:
        new_unit = normalize_angle_unit(unit)
        old_unit = self._angle_unit
        self._angle_unit = new_unit

        sym = angle_symbol(new_unit)
        self._create_theta_unit_lbl.setText(sym)
        self._view_theta_unit_lbl.setText(sym)

        if new_unit == ANGLE_RAD:
            placeholders = {"theta1_min": "0", "theta1_max": "1.57", "theta2_min": "0", "theta2_max": "3.14"}
            hint_units = "в радіанах"
        else:
            placeholders = {"theta1_min": "0", "theta1_max": "90", "theta2_min": "0", "theta2_max": "180"}
            hint_units = "в градусах"

        for key, ph in placeholders.items():
            _set_input_placeholder(self._drive_inputs[key], ph)

        self._create_hint_lbl.setText(
            f"Підказка: для дробових чисел використовуйте крапку (кома замінюється автоматично); "
            f"кути θ₁, θ₂ задаються {hint_units}."
        )

        if old_unit != new_unit:
            for key in ("theta1_min", "theta1_max", "theta2_min", "theta2_max"):
                inp = self._drive_inputs[key]
                val = inp.value()
                if val is not None:
                    converted = round_angle_for_input(convert_angle(val, old_unit, new_unit), new_unit)
                    inp.set_value(converted)

        if self._mode == "view" and self._selected_id is not None:
            rec = self.db.get_by_id(self._selected_id)
            if rec is not None:
                self._populate_view(rec)
                
    def refresh_list(self, select_first_if_needed: bool = False) -> None:
        query = self._search_input.text()
        self._records = self.db.list_all(query)
        self._rebuild_list_buttons()

        if self._mode == "view":
            existing = next((r for r in self._records if r.id == self._selected_id), None)
            if existing is not None:
                self._populate_view(existing)
                return

        if select_first_if_needed:
            if self._records:
                self.select_manipulator(self._records[0].id)
            else:
                self.open_create_mode()

    def _rebuild_list_buttons(self) -> None:
        while self._items_layout.count():
            item = self._items_layout.takeAt(0)
            if item is None:
                continue
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

        has_query = bool(self._search_input.text().strip())
        self._empty_search_lbl.setVisible(has_query and len(self._records) == 0)

        for record in self._records:
            btn = QPushButton(record.name, self._items_container)
            btn.setObjectName("ManipListItem")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            is_selected = self._mode == "view" and record.id == self._selected_id
            btn.setProperty("selected", is_selected)
            btn.clicked.connect(lambda _checked=False, rid=record.id: self.select_manipulator(rid))
            self._items_layout.addWidget(btn)

    def select_manipulator(self, record_id: int) -> None:
        record = self.db.get_by_id(record_id)
        if record is None:
            return
        self._selected_id = record.id
        self._previous_id = record.id
        self._mode = "view"
        self._header_stack.setCurrentIndex(1)
        self._body_stack.setCurrentIndex(1)
        self._populate_view(record)
        self._rebuild_list_buttons()

    def _populate_view(self, rec: ManipulatorRecord) -> None:
        unit_span = lambda val, unit: (
            f"<span>{format_clean_float(val)}</span> "
            f"<span style='color: {GREY['links']}; font-weight: 400;'>{unit}</span>"
        )
        self._view_labels["name"].setText(rec.name)
        self._view_labels["l1"].setText(unit_span(rec.link_1_length, "м"))
        self._view_labels["l2"].setText(unit_span(rec.link_2_length, "м"))
        self._view_labels["d_out"].setText(unit_span(rec.diameter_outer, "м"))
        self._view_labels["d_in"].setText(unit_span(rec.diameter_inner, "м"))
        self._view_labels["rho"].setText(unit_span(rec.material_density, "кг/м³"))

        drive_values = {
            "c1_min": rec.c1_min,
            "c1_max": rec.c1_max,
            "theta1_min": rec.theta1_min,
            "theta1_max": rec.theta1_max,
            "k1_min": rec.k1_min,
            "k1_max": rec.k1_max,
            "c2_min": rec.c2_min,
            "c2_max": rec.c2_max,
            "theta2_min": rec.theta2_min,
            "theta2_max": rec.theta2_max,
            "k2_min": rec.k2_min,
            "k2_max": rec.k2_max,
        }
        for key, val in drive_values.items():
            if key.startswith("theta"):
                self._view_drive_labels[key].setText(format_angle_value(val, self._angle_unit))
            else:
                self._view_drive_labels[key].setText(format_clean_float(val))

    def open_create_mode(self, template: Optional[ManipulatorRecord] = None) -> None:
        if self._mode == "view" and self._selected_id is not None:
            self._previous_id = self._selected_id
        self._mode = "create"
        self._selected_id = None
        self._header_stack.setCurrentIndex(0)
        self._body_stack.setCurrentIndex(0)
        self._clear_validation()

        if template is None:
            self._clear_form_fields()
        else:
            self._name_input.setText(self.db.suggest_copy_name(template.name))
            self._l1_input.set_value(template.link_1_length)
            self._l2_input.set_value(template.link_2_length)
            self._d_out_input.set_value(template.diameter_outer)
            self._d_in_input.set_value(template.diameter_inner)
            self._rho_input.set_value(template.material_density)
            for key in self._drive_inputs:
                raw_val = float(getattr(template, key))
                if key.startswith("theta"):
                    raw_val = round_angle_for_input(
                        rad_to_display(raw_val, self._angle_unit), self._angle_unit
                    )
                self._drive_inputs[key].set_value(raw_val)

        self._rebuild_list_buttons()
        self._name_input.setFocus()
        if template is not None:
            self._name_input.selectAll()

    def _clear_form_fields(self) -> None:
        self._name_input.clear()
        for inp in (
            self._l1_input,
            self._l2_input,
            self._d_out_input,
            self._d_in_input,
            self._rho_input,
            *self._drive_inputs.values(),
        ):
            inp.set_value(None)

    def _clear_name_invalid(self) -> None:
        if self._name_input.property("invalid"):
            self._name_input.setProperty("invalid", False)
            self._name_input.setToolTip("")
            _repolish(self._name_input)

    def _clear_validation(self) -> None:
        self._error_banner.hide()
        self._error_banner.clear()
        self._clear_name_invalid()
        for inp in (
            self._l1_input,
            self._l2_input,
            self._d_out_input,
            self._d_in_input,
            self._rho_input,
            *self._drive_inputs.values(),
        ):
            inp.set_invalid(False)

    def _show_error(self, message: str) -> None:
        self._error_banner.setText(message)
        self._error_banner.show()

    # ------------------------------------------------------------------
    # Дії кнопок
    # ------------------------------------------------------------------
    def _on_cancel_create(self) -> None:
        self._clear_validation()
        all_records = self.db.list_all()
        if not all_records:
            self._clear_form_fields()
            return
        target_id = self._previous_id if self._previous_id is not None else all_records[0].id
        if self.db.get_by_id(target_id) is None:
            target_id = all_records[0].id
        self.select_manipulator(target_id)

    def _on_submit_create(self) -> None:
        self._clear_validation()
        errors: list[str] = []

        name = self._name_input.text().strip()
        if not name:
            self._name_input.setProperty("invalid", True)
            self._name_input.setToolTip("Вкажіть назву маніпулятора.")
            _repolish(self._name_input)
            errors.append("Вкажіть назву маніпулятора.")

        # Зчитування та перевірка числових полів
        def require_number(inp: UnitNumberInput, label: str) -> Optional[float]:
            val = inp.value()
            if val is None:
                inp.set_invalid(True, f"Введіть число для поля \"{label}\".")
                errors.append(f"Поле \"{label}\" має містити число.")
                return None
            return val

        l1 = require_number(self._l1_input, "Довжина ланки l₁")
        l2 = require_number(self._l2_input, "Довжина ланки l₂")
        d_out = require_number(self._d_out_input, "Зовнішній діаметр D")
        d_in = require_number(self._d_in_input, "Внутрішній діаметр d")
        rho = require_number(self._rho_input, "Густина матеріалу ρ")

        if l1 is not None and l1 <= 0:
            self._l1_input.set_invalid(True, "Довжина має бути додатною.")
            errors.append("Довжина ланки l₁ має бути додатною.")
        if l2 is not None and l2 <= 0:
            self._l2_input.set_invalid(True, "Довжина має бути додатною.")
            errors.append("Довжина ланки l₂ має бути додатною.")
        if d_out is not None and d_out <= 0:
            self._d_out_input.set_invalid(True, "Діаметр D має бути додатним.")
            errors.append("Зовнішній діаметр D має бути додатним.")
        if d_in is not None and d_in < 0:
            self._d_in_input.set_invalid(True, "Діаметр d має бути невід'ємним.")
            errors.append("Внутрішній діаметр d має бути невід'ємним.")
        if d_out is not None and d_in is not None and d_in >= d_out:
            self._d_in_input.set_invalid(True, "Внутрішній діаметр d має бути меншим за зовнішній D.")
            self._d_out_input.set_invalid(True, "Зовнішній діаметр D має бути більшим за внутрішній d.")
            errors.append("Внутрішній діаметр d має бути меншим за зовнішній D.")
        if rho is not None and rho <= 0:
            self._rho_input.set_invalid(True, "Густина має бути додатною.")
            errors.append("Густина матеріалу ρ має бути додатною.")

        drive_vals: dict[str, Optional[float]] = {}
        bound_pairs = [
            ("c₁", "c1_min", "c1_max", True),
            ("θ₁", "theta1_min", "theta1_max", False),
            ("k₁", "k1_min", "k1_max", True),
            ("c₂", "c2_min", "c2_max", True),
            ("θ₂", "theta2_min", "theta2_max", False),
            ("k₂", "k2_min", "k2_max", True),
        ]
        for label, lo_key, hi_key, non_neg in bound_pairs:
            lo_inp = self._drive_inputs[lo_key]
            hi_inp = self._drive_inputs[hi_key]
            lo_val = require_number(lo_inp, f"{label} Min")
            hi_val = require_number(hi_inp, f"{label} Max")
            drive_vals[lo_key] = lo_val
            drive_vals[hi_key] = hi_val

            if non_neg and lo_val is not None and lo_val < 0:
                lo_inp.set_invalid(True, f"Мінімум {label} має бути ≥ 0.")
                errors.append(f"Мінімум для {label} має бути невід'ємним.")
            if lo_val is not None and hi_val is not None and lo_val > hi_val:
                lo_inp.set_invalid(True, "Min не може перевищувати Max.")
                hi_inp.set_invalid(True, "Max не може бути меншим за Min.")
                errors.append(f"Для {label} мінімум не може перевищувати максимум.")

        if errors:
            self._show_error(errors[0])
            return
        
        for key in ("theta1_min", "theta1_max", "theta2_min", "theta2_max"):
            val = drive_vals[key]
            if val is not None:
                drive_vals[key] = display_to_rad(val, self._angle_unit)

        payload = {
            "name": name,
            "link_1_length": l1,
            "link_2_length": l2,
            "diameter_outer": d_out,
            "diameter_inner": d_in,
            "material_density": rho,
            **drive_vals,
        }

        try:
            created = self.db.create(payload)
        except ValueError as exc:
            msg = str(exc)
            if "назвою" in msg:
                self._name_input.setProperty("invalid", True)
                self._name_input.setToolTip(msg)
                _repolish(self._name_input)
            self._show_error(msg)
            return

        # Якщо активний пошук ховає щойно створений запис — очищаємо пошук
        if self._search_input.text().strip() and self._search_input.text().strip().lower() not in created.name.lower():
            self._search_input.clear()

        self._records = self.db.list_all(self._search_input.text())
        self.select_manipulator(created.id)
        self.manipulatorsChanged.emit()

    def _on_copy_selected(self) -> None:
        if self._selected_id is None:
            return
        record = self.db.get_by_id(self._selected_id)
        if record is not None:
            self.open_create_mode(template=record)

    def _on_delete_selected(self) -> None:
        if self._selected_id is None:
            return
        record = self.db.get_by_id(self._selected_id)
        if record is None:
            return

        dialog = ConfirmDeleteDialog(record.name, self.assets_dir, self)
        if dialog.exec() != dialog.DialogCode.Accepted:
            return

        self.db.delete(record.id)
        self._selected_id = None
        self._previous_id = None
        self.manipulatorsChanged.emit()

        remaining = self.db.list_all(self._search_input.text())
        self._records = remaining
        if remaining:
            self.select_manipulator(remaining[0].id)
        else:
            all_remaining = self.db.list_all()
            if all_remaining:
                self._search_input.clear()
                self._records = all_remaining
                self.select_manipulator(all_remaining[0].id)
            else:
                self.open_create_mode()
                