"""Кастомні поля чисельного вводу з одиницями виміру та автозаміною коми на крапку."""

from typing import Optional

from PySide6.QtGui import QIntValidator
from PySide6.QtCore import QEvent, QObject, Qt, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QLineEdit, QWidget


def _replace_comma_with_dot(edit: QLineEdit) -> None:
    """Автоматично замінює кому на крапку прямо під час набору (зручно на укр. розкладці)."""
    text = edit.text()
    if "," in text:
        pos = edit.cursorPosition()
        edit.blockSignals(True)
        edit.setText(text.replace(",", "."))
        edit.setCursorPosition(pos)
        edit.blockSignals(False)


def _refresh_style(widget: QWidget) -> None:
    widget.style().unpolish(widget)
    widget.style().polish(widget)
    widget.update()


def parse_optional_float(text: str) -> Optional[float]:
    cleaned = text.strip().replace(",", ".")
    if not cleaned:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def format_clean_float(val: float, max_decimals: int = 6) -> str:
    """Охайне форматування числа без зайвих нулів наприкінці."""
    if val == 0:
        return "0"
    if abs(val) < 1e-4 or abs(val) >= 1e6:
        return f"{val:g}"
    rounded = round(float(val), max_decimals)
    if rounded == int(rounded):
        return str(int(rounded))
    return f"{rounded:.{max_decimals}f}".rstrip("0").rstrip(".")


class UnitNumberInput(QFrame):
    """Поле чисельного вводу з одиницею виміру всередині справа (напр. 0.8 м, 7850 кг/м³)."""

    valueChanged = Signal()

    def __init__(
        self,
        unit: str = "",
        placeholder: str = "",
        alignment: Qt.AlignmentFlag = Qt.AlignmentFlag.AlignRight,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self.setObjectName("UnitInputBox")
        self.setProperty("focused", False)
        self.setProperty("invalid", False)
        self.setProperty("disabled", False)
        self.setFixedHeight(42)

        layout = QHBoxLayout(self)
        pad_x = 10 if unit else 6
        layout.setContentsMargins(pad_x, 0, pad_x, 0)
        layout.setSpacing(4)

        self.edit = QLineEdit(self)
        self.edit.setAlignment(alignment)
        self.edit.setPlaceholderText(placeholder)
        self.edit.installEventFilter(self)
        self.edit.textChanged.connect(self._on_text_changed)
        layout.addWidget(self.edit, 1)

        self.unit_label: Optional[QLabel] = None
        if unit:
            self.unit_label = QLabel(unit, self)
            self.unit_label.setStyleSheet("color: #62636C; font-size: 14px; background: transparent;")
            layout.addWidget(self.unit_label)

    def _on_text_changed(self) -> None:
        _replace_comma_with_dot(self.edit)
        if self.property("invalid"):
            self.set_invalid(False)
        self.valueChanged.emit()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if watched is self.edit:
            if event.type() == QEvent.Type.FocusIn:
                self.setProperty("focused", True)
                _refresh_style(self)
            elif event.type() == QEvent.Type.FocusOut:
                self.setProperty("focused", False)
                _refresh_style(self)
        return super().eventFilter(watched, event)

    def text(self) -> str:
        return self.edit.text().strip()

    def set_text(self, text: str) -> None:
        self.edit.setText(text)

    def value(self) -> Optional[float]:
        return parse_optional_float(self.edit.text())

    def set_value(self, val: Optional[float]) -> None:
        if val is None:
            self.edit.clear()
        else:
            self.edit.setText(format_clean_float(val))
    
    def set_unit(self, unit: str) -> None:
        if self.unit_label is not None:
            self.unit_label.setText(unit)

    def set_invalid(self, invalid: bool, tooltip: str = "") -> None:
        self.setProperty("invalid", invalid)
        self.setToolTip(tooltip if invalid else "")
        _refresh_style(self)

    def setEnabled(self, enabled: bool) -> None:
        super().setEnabled(enabled)
        self.edit.setEnabled(enabled)
        self.setProperty("disabled", not enabled)
        if self.unit_label is not None:
            color = "#62636C" if enabled else "#8B8D98"
            self.unit_label.setStyleSheet(f"color: {color}; font-size: 14px; background: transparent;")
        _refresh_style(self)


class RangeInput(QFrame):
    """Здвоєне поле вводу з вертикальним розділювачем (для пар кутів α поч. → α кін.)."""

    valuesChanged = Signal()

    def __init__(
        self,
        unit: str = "°",
        placeholder_left: str = "",
        placeholder_right: str = "",
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self.setObjectName("RangeInputBox")
        self.setProperty("focused", False)
        self.setProperty("invalid", False)
        self.setProperty("disabled", False)
        self.setFixedHeight(42)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 0, 8, 0)
        layout.setSpacing(4)

        self.left_edit = QLineEdit(self)
        self.left_edit.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.left_edit.setPlaceholderText(placeholder_left)
        self.left_edit.installEventFilter(self)
        self.left_edit.textChanged.connect(lambda: self._on_changed(self.left_edit))
        layout.addWidget(self.left_edit, 1)

        self._left_unit_label: Optional[QLabel] = None
        if unit:
            self._left_unit_label = QLabel(unit, self)
            self._left_unit_label.setStyleSheet("color: #62636C; font-size: 14px; background: transparent;")
            layout.addWidget(self._left_unit_label)

        divider = QFrame(self)
        divider.setFixedWidth(1)
        divider.setFixedHeight(22)
        divider.setStyleSheet("background-color: #D8D9E0;")
        layout.addWidget(divider)

        self.right_edit = QLineEdit(self)
        self.right_edit.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.right_edit.setPlaceholderText(placeholder_right)
        self.right_edit.installEventFilter(self)
        self.right_edit.textChanged.connect(lambda: self._on_changed(self.right_edit))
        layout.addWidget(self.right_edit, 1)

        self._right_unit_label: Optional[QLabel] = None
        if unit:
            self._right_unit_label = QLabel(unit, self)
            self._right_unit_label.setStyleSheet("color: #62636C; font-size: 14px; background: transparent;")
            layout.addWidget(self._right_unit_label)

    def _on_changed(self, edit: QLineEdit) -> None:
        _replace_comma_with_dot(edit)
        if self.property("invalid"):
            self.set_invalid(False)
        self.valuesChanged.emit()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if watched in (self.left_edit, self.right_edit):
            if event.type() == QEvent.Type.FocusIn:
                self.setProperty("focused", True)
                _refresh_style(self)
            elif event.type() == QEvent.Type.FocusOut:
                self.setProperty("focused", False)
                _refresh_style(self)
        return super().eventFilter(watched, event)

    def values(self) -> tuple[Optional[float], Optional[float]]:
        return (
            parse_optional_float(self.left_edit.text()),
            parse_optional_float(self.right_edit.text()),
        )

    def set_values(self, left: Optional[float], right: Optional[float]) -> None:
        self.left_edit.setText("" if left is None else format_clean_float(left))
        self.right_edit.setText("" if right is None else format_clean_float(right))

    def set_invalid(self, invalid: bool, tooltip: str = "") -> None:
        self.setProperty("invalid", invalid)
        self.setToolTip(tooltip if invalid else "")
        _refresh_style(self)
        
    def set_unit(self, unit: str) -> None:
        if self._left_unit_label is not None:
            self._left_unit_label.setText(unit)
        if self._right_unit_label is not None:
            self._right_unit_label.setText(unit)

    def setEnabled(self, enabled: bool) -> None:
        super().setEnabled(enabled)
        self.left_edit.setEnabled(enabled)
        self.right_edit.setEnabled(enabled)
        self.setProperty("disabled", not enabled)
        _refresh_style(self)


class IntInput(QFrame):
    """Охайне поле для введення цілого числа (підтримує порожній стан)."""

    valueChanged = Signal()

    def __init__(
        self,
        min_val: int = 0,
        max_val: int = 999999,
        placeholder: str = "",
        alignment: Qt.AlignmentFlag = Qt.AlignmentFlag.AlignRight,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self.setObjectName("UnitInputBox")
        self.setProperty("focused", False)
        self.setProperty("invalid", False)
        self.setProperty("disabled", False)
        self.setFixedHeight(42)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 0, 10, 0)
        layout.setSpacing(4)

        self.edit = QLineEdit(self)
        self.edit.setAlignment(alignment)
        self.edit.setPlaceholderText(placeholder)
        self.edit.setValidator(QIntValidator(min_val, max_val, self))
        self.edit.installEventFilter(self)
        self.edit.textChanged.connect(self._on_text_changed)
        layout.addWidget(self.edit, 1)

    def _on_text_changed(self) -> None:
        if self.property("invalid"):
            self.set_invalid(False)
        self.valueChanged.emit()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if watched is self.edit:
            if event.type() == QEvent.Type.FocusIn:
                self.setProperty("focused", True)
                _refresh_style(self)
            elif event.type() == QEvent.Type.FocusOut:
                self.setProperty("focused", False)
                _refresh_style(self)
        return super().eventFilter(watched, event)

    def text(self) -> str:
        return self.edit.text().strip()

    def int_value(self) -> Optional[int]:
        raw = self.edit.text().strip()
        if not raw:
            return None
        try:
            return int(raw)
        except ValueError:
            return None

    def set_int_value(self, val: Optional[int]) -> None:
        if val is None:
            self.edit.clear()
        else:
            self.edit.setText(str(int(val)))

    def set_invalid(self, invalid: bool, tooltip: str = "") -> None:
        self.setProperty("invalid", invalid)
        self.setToolTip(tooltip if invalid else "")
        _refresh_style(self)

    def setEnabled(self, enabled: bool) -> None:
        super().setEnabled(enabled)
        self.edit.setEnabled(enabled)
        self.setProperty("disabled", not enabled)
        _refresh_style(self)
        