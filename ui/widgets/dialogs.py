"""Модальні вікна (прогрес оптимізації, помилка, видалення) та спливаючий тост."""

import time
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QEvent, QObject, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPaintEvent, QPen
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ui.icons import icon_size, load_icon, render_svg_pixmap
from ui.tokens import DANGER, GREY, TEAL


class SpinnerWidget(QWidget):
    """Анімоване бірюзове кільце завантаження."""

    def __init__(self, size: int = 34, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setFixedSize(size, size)
        self._angle = 0
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)

    def start(self) -> None:
        self._timer.start(30)

    def stop(self) -> None:
        self._timer.stop()

    def _tick(self) -> None:
        self._angle = (self._angle - 10) % 360
        self.update()

    def paintEvent(self, _event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        pen = QPen(QColor(TEAL["solid1"]), 3.2)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        margin = 4.0
        rect = QRectF(margin, margin, self.width() - 2 * margin, self.height() - 2 * margin)
        painter.drawArc(rect, self._angle * 16, 260 * 16)
        painter.end()


class _CardDialog(QDialog):
    """Базова безрамкова модалка у вигляді закругленої картки."""

    def __init__(self, danger: bool = False, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setModal(True)
        self.setWindowFlags(Qt.WindowType.Dialog | Qt.WindowType.FramelessWindowHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(12, 12, 12, 12)

        self.card = QFrame(self)
        self.card.setObjectName("ModalCardDanger" if danger else "ModalCard")
        self.card.setFixedWidth(430)
        outer.addWidget(self.card)

        self.card_layout = QVBoxLayout(self.card)
        self.card_layout.setContentsMargins(28, 24, 28, 24)
        self.card_layout.setSpacing(10)
        self.card_layout.setAlignment(Qt.AlignmentFlag.AlignHCenter)


class ProgressDialog(QWidget):
    """Вбудований оверлей "Оптимізація триває..." поверх вікна (дозволяє згортати програму)."""

    stopRequested = Signal()

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self._start_time = 0.0
        self.setObjectName("ProgressOverlay")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setStyleSheet("#ProgressOverlay { background-color: rgba(17, 60, 56, 42); }")
        self.hide()

        outer = QVBoxLayout(self)
        outer.setContentsMargins(24, 24, 24, 24)
        outer.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.card = QFrame(self)
        self.card.setObjectName("ModalCard")
        self.card.setFixedWidth(430)
        outer.addWidget(self.card, 0, Qt.AlignmentFlag.AlignCenter)

        card_layout = QVBoxLayout(self.card)
        card_layout.setContentsMargins(28, 24, 28, 24)
        card_layout.setSpacing(10)
        card_layout.setAlignment(Qt.AlignmentFlag.AlignHCenter)

        self.spinner = SpinnerWidget(36, self.card)
        card_layout.addWidget(self.spinner, 0, Qt.AlignmentFlag.AlignHCenter)

        title = QLabel("Оптимізація триває...", self.card)
        title.setObjectName("SectionTitle")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        card_layout.addWidget(title)

        self.timer_label = QLabel("00:00", self.card)
        self.timer_label.setStyleSheet(
            "font-family: 'Poppins', 'Inter 18pt'; font-size: 24px; font-weight: 700; color: #1E1F24;"
        )
        self.timer_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        card_layout.addWidget(self.timer_label)

        self.status_label = QLabel("", self.card)
        self.status_label.setStyleSheet(f"font-size: 13px; font-weight: 500; color: {TEAL['links']};")
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status_label.setWordWrap(True)
        self.status_label.hide()
        card_layout.addWidget(self.status_label)

        sub = QLabel("Зупинений запуск не збережеться.", self.card)
        sub.setObjectName("SubText")
        sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        card_layout.addWidget(sub)

        card_layout.addSpacing(6)
        self.stop_btn = QPushButton("Зупинити", self.card)
        self.stop_btn.setObjectName("SecondaryButton")
        self.stop_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.stop_btn.setMinimumWidth(120)
        self.stop_btn.clicked.connect(self._on_stop)
        card_layout.addWidget(self.stop_btn, 0, Qt.AlignmentFlag.AlignHCenter)

        self._clock = QTimer(self)
        self._clock.timeout.connect(self._tick_clock)

        parent.installEventFilter(self)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        parent = self.parentWidget()
        if parent is not None and watched is parent and event.type() == QEvent.Type.Resize:
            self.setGeometry(parent.rect())
        return super().eventFilter(watched, event)

    def start(self) -> None:
        self._start_time = time.monotonic()
        self.timer_label.setText("00:00")
        self.status_label.clear()
        self.status_label.hide()
        self.stop_btn.setEnabled(True)
        self.stop_btn.setText("Зупинити")
        parent = self.parentWidget()
        if parent is not None:
            self.setGeometry(parent.rect())
        self.spinner.start()
        self._clock.start(100)
        self.show()
        self.raise_()

    def set_status(self, text: str) -> None:
        self.status_label.setText(text)
        self.status_label.setVisible(bool(text))

    def finish(self) -> None:
        self.spinner.stop()
        self._clock.stop()
        parent = self.parentWidget()
        if parent is not None:
            parent.removeEventFilter(self)
        self.hide()

    def _tick_clock(self) -> None:
        elapsed = int(time.monotonic() - self._start_time)
        mins, secs = divmod(elapsed, 60)
        self.timer_label.setText(f"{mins:02d}:{secs:02d}")

    def _on_stop(self) -> None:
        self.stop_btn.setEnabled(False)
        self.stop_btn.setText("Зупиняємо...")
        self.stopRequested.emit()
        
        
class ConfirmDeleteDialog(_CardDialog):
    """Оранжеве підтвердження видалення елемента."""

    def __init__(
        self,
        manipulator_name: str,
        assets_dir: Path,
        parent: Optional[QWidget] = None,
        subtitle: str = "Маніпулятор буде видалено.\nЦю дію не можна скасувати.",
    ):
        super().__init__(danger=True, parent=parent)

        icon_lbl = QLabel(self.card)
        icon_lbl.setPixmap(render_svg_pixmap(assets_dir / "icons" / "alert-triangle.svg", 38, DANGER["solid"]))
        self.card_layout.addWidget(icon_lbl, 0, Qt.AlignmentFlag.AlignHCenter)

        title = QLabel(f'Видалити "{manipulator_name}"?', self.card)
        title.setObjectName("SectionTitle")
        title.setWordWrap(True)
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.card_layout.addWidget(title)

        sub = QLabel(subtitle, self.card)
        sub.setObjectName("SubText")
        sub.setWordWrap(True)
        sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.card_layout.addWidget(sub)

        self.card_layout.addSpacing(8)
        row = QHBoxLayout()
        row.setSpacing(10)

        cancel_btn = QPushButton("Скасувати", self.card)
        cancel_btn.setObjectName("SecondaryButton")
        cancel_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        cancel_btn.setMinimumWidth(116)
        cancel_btn.clicked.connect(self.reject)

        delete_btn = QPushButton("Видалити", self.card)
        delete_btn.setObjectName("DangerSolidButton")
        delete_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        delete_btn.setMinimumWidth(116)
        delete_btn.clicked.connect(self.accept)

        row.addStretch(1)
        row.addWidget(cancel_btn)
        row.addWidget(delete_btn)
        row.addStretch(1)
        self.card_layout.addLayout(row)


class WarningRetryDialog(_CardDialog):
    """Оранжеве вікно помилки або незбіжності оптимізації з кнопкою "Повторити"."""

    def __init__(
        self,
        title_text: str,
        body_text: str,
        assets_dir: Path,
        show_retry: bool = True,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(danger=True, parent=parent)

        icon_lbl = QLabel(self.card)
        icon_lbl.setPixmap(render_svg_pixmap(assets_dir / "icons" / "alert-triangle.svg", 38, DANGER["solid"]))
        self.card_layout.addWidget(icon_lbl, 0, Qt.AlignmentFlag.AlignHCenter)

        title = QLabel(title_text, self.card)
        title.setObjectName("SectionTitle")
        title.setWordWrap(True)
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.card_layout.addWidget(title)

        sub = QLabel(body_text, self.card)
        sub.setObjectName("SubText")
        sub.setWordWrap(True)
        sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.card_layout.addWidget(sub)

        self.card_layout.addSpacing(8)
        row = QHBoxLayout()
        row.setSpacing(10)

        close_btn = QPushButton("Закрити", self.card)
        close_btn.setObjectName("SecondaryButton")
        close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        close_btn.setMinimumWidth(116)
        close_btn.clicked.connect(self.reject)
        row.addStretch(1)
        row.addWidget(close_btn)

        if show_retry:
            retry_btn = QPushButton("Повторити", self.card)
            retry_btn.setObjectName("PrimaryButton")
            retry_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            retry_btn.setMinimumWidth(116)
            retry_btn.clicked.connect(self.accept)
            row.addWidget(retry_btn)

        row.addStretch(1)
        self.card_layout.addLayout(row)


class ToastNotification(QFrame):
    """Спливаючий тост "Оптимізацію завершено"."""

    def __init__(self, assets_dir: Path, parent: QWidget):
        super().__init__(parent)
        self.setObjectName("ToastCard")
        self.setFixedWidth(380)
        self.setStyleSheet("#ToastCard { background: transparent; border: none; }")
        self.hide()

        self._duration_ms = 6000
        self._remaining_ms = 0
        self._progress_ratio = 1.0

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 5)
        root.setSpacing(0)

        body = QWidget(self)
        body.setStyleSheet("background: transparent;")
        body_layout = QHBoxLayout(body)
        body_layout.setContentsMargins(14, 12, 12, 12)
        body_layout.setSpacing(10)

        check_lbl = QLabel(body)
        check_lbl.setPixmap(render_svg_pixmap(assets_dir / "icons" / "check-circle.svg", 22, TEAL["solid1"]))
        body_layout.addWidget(check_lbl, 0, Qt.AlignmentFlag.AlignTop)

        text_col = QVBoxLayout()
        text_col.setSpacing(2)
        self._title_lbl = QLabel("Оптимізацію завершено", body)
        self._title_lbl.setStyleSheet("font-size: 15px; font-weight: 600; color: #1E1F24;")
        self._title_lbl.setWordWrap(True)
        self._title_lbl.setFixedWidth(292)
        self._sub_lbl = QLabel("", body)
        self._sub_lbl.setObjectName("SubText")
        self._sub_lbl.setWordWrap(True)
        self._sub_lbl.setFixedWidth(292)
        text_col.addWidget(self._title_lbl)
        text_col.addWidget(self._sub_lbl)
        body_layout.addLayout(text_col, 1)

        close_btn = QPushButton(body)
        close_btn.setIcon(load_icon(assets_dir, "close.svg", 14, TEAL["links"]))
        close_btn.setIconSize(icon_size(14))
        close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        close_btn.setStyleSheet("border: none; background: transparent; padding: 2px;")
        close_btn.clicked.connect(self.dismiss)
        body_layout.addWidget(close_btn, 0, Qt.AlignmentFlag.AlignTop)

        root.addWidget(body)

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)

    def paintEvent(self, _event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        rect = QRectF(0.75, 0.75, self.width() - 1.5, self.height() - 1.5)
        radius = 10.0
        card_path = QPainterPath()
        card_path.addRoundedRect(rect, radius, radius)

        # Фон картки
        painter.fillPath(card_path, QColor("#FFFFFF"))

        # Нижня смужка прогресу, строго обрізана по заокругленому контуру картки
        bar_h = 4.5
        bar_y = self.height() - bar_h - 0.75
        painter.save()
        painter.setClipPath(card_path)
        painter.fillRect(QRectF(0.0, bar_y, float(self.width()), bar_h + 1.0), QColor("#E0F8F4"))
        fill_w = max(0.0, float(self.width()) * self._progress_ratio)
        painter.fillRect(QRectF(0.0, bar_y, fill_w, bar_h + 1.0), QColor(TEAL["solid1"]))
        painter.restore()

        # Рамка поверх усього
        painter.setPen(QPen(QColor(TEAL["solid1"]), 1.3))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(card_path)
        painter.end()

    def show_message(self, title: str, subtitle: str, duration_ms: int = 6000) -> None:
        self._title_lbl.setText(title)
        self._sub_lbl.setText(subtitle)
        self._duration_ms = duration_ms
        self._remaining_ms = duration_ms
        self._progress_ratio = 1.0
        
        self.setMinimumHeight(0)
        self.setMaximumHeight(16777215)
        lay = self.layout()
        if lay is not None:
            lay.invalidate()
            lay.activate()
        self.adjustSize()
        self.reposition()
        self.show()
        self.raise_()
        self.update()
        self._timer.start(40)

    def reposition(self) -> None:
        parent = self.parentWidget()
        if parent is None:
            return
        x = parent.width() - self.width() - 20
        y = parent.height() - self.height() - 40
        self.move(max(16, x), max(16, y))

    def dismiss(self) -> None:
        self._timer.stop()
        self.hide()

    def _tick(self) -> None:
        self._remaining_ms -= 40
        if self._remaining_ms <= 0:
            self.dismiss()
            return
        self._progress_ratio = self._remaining_ms / float(self._duration_ms)
        self.update()
        