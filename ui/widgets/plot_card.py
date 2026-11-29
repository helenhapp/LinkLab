"""Картка вбудованого графіка Matplotlib із плавним скролом трекпадом та адаптивною шириною."""

from pathlib import Path
from typing import Optional

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ui.icons import icon_size, load_icon
from ui.tokens import TEAL
from ui.widgets.controls import DotAlphaLabel


class _ScrollFriendlyCanvas(FigureCanvasQTAgg):
    """Canvas, що не перехоплює прокручування трекпадом і вільно стискається по ширині."""

    def __init__(self, figure: Figure, target_height: int):
        super().__init__(figure)
        self._target_height = target_height
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMinimumWidth(0)
        self.setFixedHeight(target_height)

    def minimumSizeHint(self) -> QSize:
        return QSize(0, self._target_height)

    def sizeHint(self) -> QSize:
        return QSize(420, self._target_height)

    def wheelEvent(self, event: QWheelEvent) -> None:
        # Віддаємо подію прокручування батьківському QScrollArea (щоб працював трекпад macOS)
        event.ignore()


class PlotCard(QFrame):
    """Заголовок графіка + кнопка PNG + опційна панель перемикачів + адаптивний Canvas."""

    def __init__(
        self,
        title: str,
        figure: Figure,
        assets_dir: Path,
        default_filename: str = "plot.png",
        min_height: Optional[int] = None,
        emphasized: bool = True,
        controls_widget: Optional[QWidget] = None,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self._figure = figure
        self._default_filename = default_filename

        self.setMinimumWidth(0)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        if min_height is None:
            min_height = max(280, int(round(figure.get_figheight() * figure.get_dpi())))

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 14)
        layout.setSpacing(8)

        header = QHBoxLayout()
        header.setSpacing(10)
        if "\u0307" in title:
            title_lbl: QLabel = DotAlphaLabel(title, self)
        else:
            title_lbl = QLabel(title, self)
            title_lbl.setWordWrap(True)
        title_lbl.setMinimumWidth(0)
        title_color = TEAL["links"] if emphasized else "#52545E"
        title_lbl.setStyleSheet(
            f"font-family: 'Poppins', 'Inter 18pt'; "
            f"font-size: 16px; font-weight: 700; color: {title_color};"
        )
        header.addWidget(title_lbl, 1)

        save_btn = QPushButton(" Зберегти графік", self)
        save_btn.setObjectName("OutlineTealButton")
        save_btn.setIcon(load_icon(assets_dir, "download.svg", 15, TEAL["links"]))
        save_btn.setIconSize(icon_size(15))
        save_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        save_btn.clicked.connect(self._save_png)
        header.addWidget(save_btn, 0, Qt.AlignmentFlag.AlignTop)
        layout.addLayout(header)

        if controls_widget is not None:
            layout.addWidget(controls_widget)

        canvas_frame = QFrame(self)
        canvas_frame.setMinimumWidth(0)
        border_css = "1.5px solid #9AD6CD" if emphasized else "1px solid #E7E8EC"
        canvas_frame.setStyleSheet(
            f"QFrame {{ background-color: #FFFFFF; border: {border_css}; border-radius: 10px; }}"
        )
        self._canvas_layout = QVBoxLayout(canvas_frame)
        self._canvas_layout.setContentsMargins(6, 6, 6, 6)

        self.canvas = _ScrollFriendlyCanvas(figure, target_height=min_height)
        self._canvas_layout.addWidget(self.canvas)
        layout.addWidget(canvas_frame)

    @property
    def figure(self) -> Figure:
        return self._figure

    def redraw(self, default_filename: Optional[str] = None) -> None:
        """Перемальовує вже наявний Canvas на місці — без видалення віджета й блимання."""
        if default_filename is not None:
            self._default_filename = default_filename
        self.canvas.draw()

    def close_figure(self) -> None:
        import matplotlib.pyplot as plt

        plt.close(self._figure)

    def _save_png(self) -> None:
        filepath, _ = QFileDialog.getSaveFileName(
            self,
            "Зберегти графік у PNG",
            self._default_filename,
            "PNG зображення (*.png)",
        )
        if filepath:
            if not filepath.lower().endswith(".png"):
                filepath += ".png"
            self._figure.savefig(filepath, dpi=200, bbox_inches="tight", facecolor="white")
            