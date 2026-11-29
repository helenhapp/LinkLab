"""Перевикористовувані елементи керування: сегментований перемикач, toggle і акордеон."""

from pathlib import Path
from typing import Optional

from PySide6.QtCore import QPoint, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPaintEvent, QPen, QFontMetricsF, QWheelEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListView,
    QPushButton,
    QRadioButton,
    QVBoxLayout,
    QWidget,
)

from ui.icons import icon_size, load_icon, render_svg_pixmap
from ui.tokens import GREY, TEAL


class SegmentedControl(QFrame):
    """Сегментований перемикач (напр. "Повний цикл / Лише фаза 1 / Лише фаза 2" або крок "0.5 с / 1 с")."""

    changed = Signal(str)

    def __init__(self, options: list[tuple[str, str]], parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setObjectName("SegmentedControl")
        self._buttons: dict[str, QPushButton] = {}
        self._current_key: str = options[0][0] if options else ""

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        for idx, (key, label) in enumerate(options):
            if idx > 0:
                sep = QFrame(self)
                sep.setFixedWidth(1)
                sep.setStyleSheet("background-color: #86CDC3;")
                layout.addWidget(sep)

            btn = QPushButton(label, self)
            btn.setObjectName("SegmentBtn")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setProperty("active", key == self._current_key)
            btn.clicked.connect(lambda _checked=False, k=key: self.set_current(k, emit=True))
            self._buttons[key] = btn
            layout.addWidget(btn, 1)

        self._update_radii(options)

    def _update_radii(self, options: list[tuple[str, str]]) -> None:
        if not options:
            return
        first_key = options[0][0]
        last_key = options[-1][0]
        for key, btn in self._buttons.items():
            left_r = "6px" if key == first_key else "0px"
            right_r = "6px" if key == last_key else "0px"
            btn.setStyleSheet(
                f"border-top-left-radius: {left_r}; border-bottom-left-radius: {left_r};"
                f"border-top-right-radius: {right_r}; border-bottom-right-radius: {right_r};"
            )

    def current_key(self) -> str:
        return self._current_key

    def set_current(self, key: str, emit: bool = False) -> None:
        if key not in self._buttons:
            return
        changed = key != self._current_key
        self._current_key = key
        for k, btn in self._buttons.items():
            btn.setProperty("active", k == key)
            btn.style().unpolish(btn)
            btn.style().polish(btn)
        if emit and changed:
            self.changed.emit(key)


class ToggleSwitch(QCheckBox):
    """Кастомний бірюзовий перемикач (для шарнірів O₁ і O₂)."""

    def __init__(self, checked: bool = True, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setChecked(checked)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedSize(36, 20)

    def sizeHint(self) -> QSize:
        return QSize(36, 20)

    def hitButton(self, pos: QPoint) -> bool:
        return self.rect().contains(pos)

    def paintEvent(self, _event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        rect = QRectF(0, 0, self.width(), self.height())
        if not self.isEnabled():
            track_color = QColor(GREY["borders1"])
        elif self.isChecked():
            track_color = QColor(TEAL["solid1"])
        else:
            track_color = QColor(GREY["borders2"])

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(track_color)
        painter.drawRoundedRect(rect, self.height() / 2.0, self.height() / 2.0)

        margin = 2.5
        diam = self.height() - 2 * margin
        knob_x = self.width() - diam - margin if self.isChecked() else margin
        painter.setBrush(QColor("#FFFFFF"))
        painter.drawEllipse(QRectF(knob_x, margin, diam, diam))
        painter.end()


class CollapsibleSection(QWidget):
    """Згортана секція із заголовком і стрілкою вгору/вниз."""

    def __init__(
        self,
        title: str,
        assets_dir: Path,
        expanded: bool = False,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self._assets_dir = assets_dir
        self._expanded = expanded

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(10)

        self._header_btn = QPushButton(self)
        self._header_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._header_btn.setStyleSheet(
            "QPushButton { background: transparent; border: none; padding: 4px 0; text-align: left; }"
        )
        header_layout = QHBoxLayout(self._header_btn)
        header_layout.setContentsMargins(0, 0, 0, 0)

        self._title_label = QLabel(title, self._header_btn)
        self._title_label.setObjectName("SectionTitle")
        header_layout.addWidget(self._title_label)
        header_layout.addStretch(1)

        self._chevron = QLabel(self._header_btn)
        header_layout.addWidget(self._chevron)

        self._header_btn.clicked.connect(self.toggle)
        root.addWidget(self._header_btn)

        self.content = QWidget(self)
        self.content_layout = QVBoxLayout(self.content)
        self.content_layout.setContentsMargins(0, 2, 0, 4)
        self.content_layout.setSpacing(10)
        root.addWidget(self.content)

        self.set_expanded(expanded)

    def toggle(self) -> None:
        self.set_expanded(not self._expanded)

    def set_expanded(self, expanded: bool) -> None:
        self._expanded = expanded
        self.content.setVisible(expanded)
        icon_name = "chevron-up.svg" if expanded else "chevron-down.svg"
        pix = load_icon(self._assets_dir, icon_name, size=16, color=GREY["text"]).pixmap(icon_size(16))
        self._chevron.setPixmap(pix)


class StyledCheckBox(QCheckBox):
    """Чекбокс на QPainter із чіткою білою галочкою у бірюзовому квадраті."""

    def __init__(
        self,
        text: str = "",
        text_color: str = GREY["text"],
        parent: Optional[QWidget] = None,
    ):
        super().__init__(text, parent)
        self._text_color = text_color
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def sizeHint(self) -> QSize:
        box = 18
        if not self.text():
            return QSize(box + 2, box + 2)
        fm = self.fontMetrics()
        w = box + 8 + fm.horizontalAdvance(self.text()) + 6
        h = max(24, fm.height() + 4)
        return QSize(w, h)

    def hitButton(self, pos: QPoint) -> bool:
        return self.rect().contains(pos)

    def paintEvent(self, _event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        box = 18.0
        x = 1.0
        y = (self.height() - box) / 2.0
        rect = QRectF(x, y, box, box)

        checked = self.isChecked()
        enabled = self.isEnabled()

        if checked:
            fill = QColor(TEAL["solid1"]) if enabled else QColor(TEAL["borders1"])
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(fill)
            painter.drawRoundedRect(rect, 4.5, 4.5)

            pen = QPen(QColor("#FFFFFF"), 2.1)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            path = QPainterPath()
            path.moveTo(QPointF(x + 4.3, y + 9.4))
            path.lineTo(QPointF(x + 7.6, y + 12.7))
            path.lineTo(QPointF(x + 13.8, y + 5.7))
            painter.drawPath(path)
        else:
            bg = QColor("#FFFFFF") if enabled else QColor(GREY["interactive1"])
            border = (
                QColor(TEAL["borders3"])
                if (enabled and self.underMouse())
                else QColor(GREY["borders2"] if enabled else GREY["borders1"])
            )
            painter.setBrush(bg)
            painter.setPen(QPen(border, 1.5))
            painter.drawRoundedRect(rect, 4.5, 4.5)

        if self.text():
            color = QColor(self._text_color if enabled else GREY["solid1"])
            painter.setPen(color)
            text_rect = QRectF(x + box + 8.0, 0.0, self.width() - (x + box + 8.0), self.height())
            painter.drawText(
                text_rect,
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                self.text(),
            )
        painter.end()


class StyledRadioButton(QRadioButton):
    """Радіокнопка на QPainter з ідеальним колом і без обрізання тексту."""

    def __init__(self, text: str = "", parent: Optional[QWidget] = None):
        super().__init__(text, parent)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def sizeHint(self) -> QSize:
        diam = 18
        fm = self.fontMetrics()
        w = diam + 8 + fm.horizontalAdvance(self.text()) + 10
        h = max(26, fm.height() + 6)
        return QSize(w, h)

    def hitButton(self, pos: QPoint) -> bool:
        return self.rect().contains(pos)

    def paintEvent(self, _event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        diam = 18.0
        x = 1.5
        y = (self.height() - diam) / 2.0
        outer = QRectF(x, y, diam, diam)

        checked = self.isChecked()
        enabled = self.isEnabled()

        if checked:
            ring_color = QColor(TEAL["solid1"] if enabled else TEAL["borders1"])
            painter.setBrush(QColor("#FFFFFF"))
            painter.setPen(QPen(ring_color, 2.0))
            painter.drawEllipse(outer)

            inner_d = 9.0
            inner_off = (diam - inner_d) / 2.0
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(ring_color)
            painter.drawEllipse(QRectF(x + inner_off, y + inner_off, inner_d, inner_d))
        else:
            bg = QColor("#FFFFFF") if enabled else QColor(GREY["interactive1"])
            border = (
                QColor(TEAL["borders3"])
                if (enabled and self.underMouse())
                else QColor(GREY["borders2"] if enabled else GREY["borders1"])
            )
            painter.setBrush(bg)
            painter.setPen(QPen(border, 1.5))
            painter.drawEllipse(outer)

        if self.text():
            painter.setPen(QColor(GREY["text"] if enabled else GREY["solid1"]))
            text_rect = QRectF(x + diam + 8.0, 0.0, self.width() - (x + diam + 8.0), self.height())
            painter.drawText(
                text_rect,
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                self.text(),
            )
        painter.end()


class CleanComboBox(QComboBox):
    """Охайний випадаючий список у стилі Figma без подвійної рамки й зайвих кутиків."""

    def __init__(self, assets_dir: Path, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._assets_dir = assets_dir
        self._popup_open = False
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedHeight(42)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        list_view = QListView(self)
        list_view.setObjectName("CleanComboView")
        list_view.setFrameShape(QFrame.Shape.NoFrame)
        list_view.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        list_view.setSpacing(2)
        vp = list_view.viewport()
        if vp is not None:
            vp.setAutoFillBackground(False)
        self.setView(list_view)
        
    def wheelEvent(self, event: QWheelEvent) -> None:
        event.ignore()

    def showPopup(self) -> None:
        self._popup_open = True
        self.update()
        super().showPopup()
        view = self.view()
        if view is not None:
            popup = view.window()
            if popup is not None:
                popup.setObjectName("CleanComboPopup")
                popup.setWindowFlags(
                    popup.windowFlags()
                    | Qt.WindowType.FramelessWindowHint
                    | Qt.WindowType.NoDropShadowWindowHint
                )
                popup.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
                popup.setStyleSheet("#CleanComboPopup { background: transparent; border: none; }")
                popup.show()

    def hidePopup(self) -> None:
        super().hidePopup()
        self._popup_open = False
        self.update()

    def paintEvent(self, _event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        rect = QRectF(0.75, 0.75, self.width() - 1.5, self.height() - 1.5)
        if not self.isEnabled():
            bg = QColor(GREY["interactive1"])
            border = QColor(GREY["borders1"])
            border_w = 1.0
            text_color = QColor(GREY["solid1"])
        elif self._popup_open or self.hasFocus():
            bg = QColor("#FFFFFF")
            border = QColor(TEAL["solid1"])
            border_w = 1.5
            text_color = QColor(GREY["text"])
        elif self.underMouse():
            bg = QColor("#FFFFFF")
            border = QColor(TEAL["borders2"])
            border_w = 1.2
            text_color = QColor(GREY["text"])
        else:
            bg = QColor("#FFFFFF")
            border = QColor(GREY["borders2"])
            border_w = 1.0
            text_color = QColor(GREY["text"])

        painter.setBrush(bg)
        painter.setPen(QPen(border, border_w))
        painter.drawRoundedRect(rect, 7.0, 7.0)

        text_rect = QRectF(12.0, 0.0, self.width() - 38.0, self.height())
        painter.setPen(text_color)
        elided = self.fontMetrics().elidedText(
            self.currentText(), Qt.TextElideMode.ElideRight, int(text_rect.width())
        )
        painter.drawText(text_rect, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, elided)

        icon_name = "chevron-up.svg" if self._popup_open else "chevron-down.svg"
        arrow_color = GREY["solid1"] if not self.isEnabled() else GREY["links"]
        pix = render_svg_pixmap(self._assets_dir / "icons" / icon_name, 16, arrow_color)
        ax = self.width() - 26
        ay = (self.height() - 16) // 2
        painter.drawPixmap(ax, ay, pix)
        painter.end()
    
class DotAlphaLabel(QLabel):
    """QLabel із точним малюванням крапки похідної рівно по центру над символом (напр. α̇₁)."""

    def __init__(self, text: str, parent: Optional[QWidget] = None):
        super().__init__(text, parent)
        self._segments: list[tuple[str, bool]] = self._parse_segments(text)

    @staticmethod
    def _parse_segments(text: str) -> list[tuple[str, bool]]:
        segments: list[tuple[str, bool]] = []
        buf: list[str] = []
        i = 0
        n = len(text)
        while i < n:
            if i + 1 < n and text[i + 1] == "\u0307":
                if buf:
                    segments.append(("".join(buf), False))
                    buf.clear()
                segments.append((text[i], True))
                i += 2
            else:
                buf.append(text[i])
                i += 1
        if buf:
            segments.append(("".join(buf), False))
        return segments

    def setText(self, text: str) -> None:
        self._segments = self._parse_segments(text)
        super().setText(text)
        self.updateGeometry()
        self.update()

    def sizeHint(self) -> QSize:
        fm = QFontMetricsF(self.font())
        w = sum(fm.horizontalAdvance(seg) for seg, _ in self._segments)
        return QSize(int(w) + 4, int(fm.height()) + 6)

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint()

    def paintEvent(self, _event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        painter.setFont(self.font())

        color = self.palette().color(self.foregroundRole())
        painter.setPen(color)

        fm = QFontMetricsF(self.font())
        baseline = (self.height() + fm.ascent() - fm.descent()) / 2.0 + 1.5
        x = 0.0
        for seg, has_dot in self._segments:
            painter.drawText(QPointF(x, baseline), seg)
            if has_dot:
                tight = fm.tightBoundingRect(seg)
                cx = x + tight.x() + tight.width() / 2.0
                top_y = baseline + tight.y()
                r = max(1.15, fm.height() * 0.068)
                painter.save()
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(color)
                painter.drawEllipse(QPointF(cx, top_y - r - 1.6), r, r)
                painter.restore()
            x += fm.horizontalAdvance(seg)
        painter.end()
        