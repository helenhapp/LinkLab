"""Головна сторінка LinkLab: опис, швидкі переходи, схема маніпулятора та коротка інструкція."""

from pathlib import Path
from typing import Optional

from PySide6.QtCore import QRect, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QMouseEvent, QPainter, QPaintEvent, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from storage.database import ManipulatorDatabase
from ui.icons import render_svg_pixmap
from ui.tokens import GREY, TEAL


def _plural_models(count: int) -> str:
    """Повертає правильну форму слова 'модель' для української мови."""
    n = abs(count) % 100
    n1 = n % 10
    if 11 <= n <= 19:
        word = "моделей"
    elif n1 == 1:
        word = "модель"
    elif 2 <= n1 <= 4:
        word = "моделі"
    else:
        word = "моделей"
    return f"{count} {word}"


class _ScaledSchemeWidget(QWidget):
    """Векторно (SVG) або з Retina-масштабом (PNG) малює схему без розмиття."""

    def __init__(
        self,
        svg_path: Path,
        png_path: Path,
        max_side: int = 520,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self._max_side = max_side
        self._svg: Optional[QSvgRenderer] = None
        self._pixmap = QPixmap()

        if svg_path.exists():
            renderer = QSvgRenderer(str(svg_path))
            if renderer.isValid():
                self._svg = renderer
        if self._svg is None and png_path.exists():
            self._pixmap = QPixmap(str(png_path))

        self.setMinimumSize(260, 260)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def sizeHint(self) -> QSize:
        return QSize(440, 450)

    def paintEvent(self, _event: QPaintEvent) -> None:
        avail_w = min(float(self.width()), float(self._max_side))
        avail_h = min(float(self.height()), float(self._max_side))
        if avail_w <= 0 or avail_h <= 0:
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)

        if self._svg is not None:
            default_sz = self._svg.defaultSize()
            if default_sz.width() > 0 and default_sz.height() > 0:
                ratio = default_sz.width() / default_sz.height()
            else:
                ratio = 1.0

            draw_h = avail_h
            draw_w = draw_h * ratio
            if draw_w > avail_w:
                draw_w = avail_w
                draw_h = draw_w / ratio

            self._svg.render(painter, QRectF(0.0, 0.0, draw_w, draw_h))
        elif not self._pixmap.isNull():
            dpr = self.devicePixelRatioF()
            scaled = self._pixmap.scaled(
                int(avail_w * dpr),
                int(avail_h * dpr),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            scaled.setDevicePixelRatio(dpr)
            w = int(scaled.width() / dpr)
            h = int(scaled.height() / dpr)
            painter.drawPixmap(QRect(0, 0, w, h), scaled)

        painter.end()


class _ActionCard(QFrame):
    """Клікабельна картка навігації ("Маніпулятори" / "Розрахунок" / "Дослідження")."""

    clicked = Signal()

    def __init__(
        self,
        title: str,
        subtitle: str,
        icon_name: str,
        assets_dir: Path,
        badge_text: Optional[str] = None,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self.setObjectName("HomeActionCard")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMinimumHeight(70)
        self.setMaximumHeight(92)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(16, 10, 18, 10)
        layout.setSpacing(14)

        icon_box = QLabel(self)
        icon_box.setFixedSize(40, 40)
        icon_box.setAlignment(Qt.AlignmentFlag.AlignCenter)
        icon_box.setStyleSheet(f"background-color: {TEAL['interactive2']}; border-radius: 10px;")
        icon_path = assets_dir / "icons" / icon_name
        if icon_path.exists():
            icon_box.setPixmap(render_svg_pixmap(icon_path, 20, TEAL["links"]))
        layout.addWidget(icon_box, 0, Qt.AlignmentFlag.AlignVCenter)

        text_col = QVBoxLayout()
        text_col.setContentsMargins(0, 0, 0, 0)
        text_col.setSpacing(3)

        title_row = QHBoxLayout()
        title_row.setContentsMargins(0, 0, 0, 0)
        title_row.setSpacing(8)

        title_lbl = QLabel(title, self)
        title_lbl.setStyleSheet(
            "font-family: 'Poppins', 'Inter 18pt'; "
            "font-size: 17px; font-weight: 700; color: #1E1F24; background: transparent;"
        )
        title_row.addWidget(title_lbl)

        self._pill_lbl = QLabel(badge_text or "", self)
        self._pill_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._pill_lbl.setFixedHeight(22)
        self._pill_lbl.setStyleSheet(
            f"background-color: {TEAL['interactive1']}; color: {TEAL['links']}; "
            "border: 1px solid #A7E3DA; border-radius: 11px; "
            "padding: 0px 8px; font-size: 12px; font-weight: 600;"
        )
        self._pill_lbl.setVisible(bool(badge_text))
        title_row.addWidget(self._pill_lbl)
        title_row.addStretch(1)

        self._sub_lbl = QLabel(subtitle, self)
        self._sub_lbl.setWordWrap(True)
        self._sub_lbl.setMinimumWidth(0)
        self._sub_lbl.setStyleSheet("font-size: 13px; color: #62636C; background: transparent;")

        text_col.addStretch(1)
        text_col.addLayout(title_row)
        text_col.addWidget(self._sub_lbl)
        text_col.addStretch(1)
        layout.addLayout(text_col, 1)

        arrow = QLabel(self)
        arrow.setPixmap(render_svg_pixmap(assets_dir / "icons" / "chevron-right.svg", 18, GREY["links"]))
        arrow.setStyleSheet("background: transparent;")
        layout.addWidget(arrow, 0, Qt.AlignmentFlag.AlignVCenter)

    def set_badge(self, text: str) -> None:
        self._pill_lbl.setText(text)
        self._pill_lbl.setVisible(bool(text))

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()):
            self.clicked.emit()
        super().mouseReleaseEvent(event)


class HomePage(QFrame):
    """Екран "Головна"."""

    openManipulators = Signal()
    openOptimization = Signal()
    openResearch = Signal()

    def __init__(
        self,
        assets_dir: Path,
        parent: Optional[QWidget] = None,
        db: Optional[ManipulatorDatabase] = None,
    ):
        super().__init__(parent)
        self.setObjectName("ContentCard")
        self._db = db

        root = QVBoxLayout(self)
        root.setContentsMargins(44, 28, 40, 24)
        root.setSpacing(0)

        hero = QLabel("LinkLab", self)
        hero.setObjectName("HeroTitle")
        hero.setStyleSheet("font-size: 56px; font-weight: 800;")
        root.addWidget(hero)
        root.addSpacing(10)

        # Середній блок обмежений по висоті (500 px), щоб на повному екрані схема масштабувалась,
        # а блок інструкцій лишався одразу під нею без розриву
        mid_wrap = QWidget(self)
        mid_wrap.setMaximumHeight(520)
        mid_wrap.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        mid_row = QHBoxLayout(mid_wrap)
        mid_row.setContentsMargins(0, 0, 0, 0)
        mid_row.setSpacing(40)

        left_wrap = QWidget(mid_wrap)
        left_wrap.setMinimumWidth(400)
        left_wrap.setMaximumWidth(530)
        left = QVBoxLayout(left_wrap)
        left.setContentsMargins(0, 0, 0, 0)
        left.setSpacing(0)

        desc = QLabel(
            '<p style="line-height: 146%; margin: 0;">'
            "Застосунок для параметричної оптимізації закону руху "
            "та конструктивних параметрів дволанкового маніпулятора "
            "з активними та пасивними пружинно-демпферними приводами, "
            "який виконує транспортну операцію у вертикальній площині."
            "</p>",
            left_wrap,
        )
        desc.setWordWrap(True)
        desc.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        desc.setStyleSheet("font-size: 15px; font-weight: 500; color: #62636C;")
        left.addWidget(desc)
        left.addSpacing(16)

        self._card_manip = _ActionCard(
            "Маніпулятори",
            "Перегляд, редагування та створення моделей маніпуляторів",
            "gear.svg",
            assets_dir,
            parent=left_wrap,
        )
        self._card_manip.clicked.connect(self.openManipulators.emit)
        left.addWidget(self._card_manip, 2)
        left.addSpacing(10)

        card_calc = _ActionCard(
            "Розрахунок",
            "Оптимізація однієї операції з детальними графіками та кінограмами",
            "mixer-horizontal.svg",
            assets_dir,
            parent=left_wrap,
        )
        card_calc.clicked.connect(self.openOptimization.emit)
        left.addWidget(card_calc, 2)
        left.addSpacing(10)

        card_research = _ActionCard(
            "Дослідження",
            "Серійні запуски за n (Warm Start), зведені таблиці та збіжність",
            "bar-chart.svg",
            assets_dir,
            parent=left_wrap,
        )
        card_research.clicked.connect(self.openResearch.emit)
        left.addWidget(card_research, 2)
        left.addStretch(1)
        
        mid_row.addWidget(left_wrap, 5)

        scheme = _ScaledSchemeWidget(
            assets_dir / "manip_scheme.svg",
            assets_dir / "manip_scheme.png",
            max_side=520,
            parent=mid_wrap,
        )
        mid_row.addWidget(scheme, 6)

        root.addWidget(mid_wrap, 1)
        root.addSpacing(18)

        # Блок інструкцій тримається одразу під середнім блоком, а зайвий простір іде вниз
        root.addWidget(self._build_steps_strip(self), 0)
        root.addStretch(0)

        self.refresh_stats()

    def _build_steps_strip(self, parent: QWidget) -> QFrame:
        strip = QFrame(parent)
        strip.setStyleSheet(
            "QFrame { background-color: #F8FAFA; border: 1px solid #E2ECEA; border-radius: 12px; }"
        )
        row = QHBoxLayout(strip)
        row.setContentsMargins(18, 14, 18, 14)
        row.setSpacing(16)

        steps = (
            ("1", "Маніпулятори", "Оберіть наявну або створіть модель із геометрією ланок та межами приводів."),
            ("2", "Розрахунок", "Задайте умови операції для одного прогону, перегляньте графіки та кінограми."),
            ("3", "Дослідження", "Запустіть серію за кількістю гармонік n із Warm Start та оцініть збіжність."),
            ("4", "Експорт даних", "Збережіть текстовий звіт, конфігурацію JSON, таблиці CSV або графіки PNG."),
        )

        for idx, (num, title, text) in enumerate(steps):
            if idx > 0:
                sep = QFrame(strip)
                sep.setFixedWidth(1)
                sep.setStyleSheet("background-color: #E2ECEA; border: none;")
                row.addWidget(sep)

            col_widget = QWidget(strip)
            col_widget.setStyleSheet("background: transparent; border: none;")
            col = QVBoxLayout(col_widget)
            col.setContentsMargins(0, 0, 0, 0)
            col.setSpacing(6)

            hdr_row = QHBoxLayout()
            hdr_row.setContentsMargins(0, 0, 0, 0)
            hdr_row.setSpacing(8)

            dot = QLabel(num, col_widget)
            dot.setFixedSize(22, 22)
            dot.setAlignment(Qt.AlignmentFlag.AlignCenter)
            dot.setStyleSheet(
                f"background-color: {TEAL['interactive2']}; color: {TEAL['links']}; "
                "border: none; border-radius: 11px; font-size: 12px; font-weight: 700;"
            )
            hdr_row.addWidget(dot)

            title_lbl = QLabel(title, col_widget)
            title_lbl.setStyleSheet(
                "font-family: 'Poppins', 'Inter 18pt'; "
                "font-size: 14px; font-weight: 700; color: #1E1F24; border: none; background: transparent;"
            )
            hdr_row.addWidget(title_lbl, 1)
            col.addLayout(hdr_row)

            body_lbl = QLabel(text, col_widget)
            body_lbl.setWordWrap(True)
            body_lbl.setStyleSheet("font-size: 13px; color: #5A5C66; border: none; background: transparent;")
            col.addWidget(body_lbl)
            col.addStretch(1)

            row.addWidget(col_widget, 1)

        return strip

    def refresh_stats(self) -> None:
        """Оновлює лічильник збережених моделей на картці "Маніпулятори"."""
        if self._db is None:
            self._card_manip.set_badge("")
            return
        count = len(self._db.list_all())
        self._card_manip.set_badge(_plural_models(count))
        