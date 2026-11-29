"""Точка входу десктопного застосунку LinkLab (PySide6 + SQLite3)."""

from pathlib import Path
import sys

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication

from storage.database import ManipulatorDatabase
from ui.main_window import MainWindow
from ui.tokens import GREY, TEAL, load_app_fonts


def _force_light_theme(app: QApplication) -> None:
    """Примусово фіксує світлу палітру, щоб системна темна тема ОС не ламала інтерфейс."""
    hints = app.styleHints()
    if hints is not None and hasattr(hints, "setColorScheme"):
        hints.setColorScheme(Qt.ColorScheme.Light)

    pal = QPalette()
    pal.setColor(QPalette.ColorRole.Window, QColor(GREY["bg1"]))
    pal.setColor(QPalette.ColorRole.WindowText, QColor(GREY["text"]))
    pal.setColor(QPalette.ColorRole.Base, QColor("#FFFFFF"))
    pal.setColor(QPalette.ColorRole.AlternateBase, QColor(TEAL["bg2"]))
    pal.setColor(QPalette.ColorRole.ToolTipBase, QColor("#FFFFFF"))
    pal.setColor(QPalette.ColorRole.ToolTipText, QColor(GREY["text"]))
    pal.setColor(QPalette.ColorRole.Text, QColor(GREY["text"]))
    pal.setColor(QPalette.ColorRole.PlaceholderText, QColor(GREY["solid1"]))
    pal.setColor(QPalette.ColorRole.Button, QColor("#FFFFFF"))
    pal.setColor(QPalette.ColorRole.ButtonText, QColor(GREY["text"]))
    pal.setColor(QPalette.ColorRole.Highlight, QColor(TEAL["interactive3"]))
    pal.setColor(QPalette.ColorRole.HighlightedText, QColor(TEAL["text"]))
    app.setPalette(pal)


def main() -> int:
    root = Path(__file__).resolve().parent
    assets_dir = root / "assets"

    app = QApplication(sys.argv)
    app.setApplicationName("LinkLab")
    app.setStyle("Fusion")
    _force_light_theme(app)
    load_app_fonts(assets_dir)

    qss_path = root / "ui" / "theme.qss"
    if qss_path.exists():
        app.setStyleSheet(qss_path.read_text(encoding="utf-8"))

    db = ManipulatorDatabase(root / "linklab.db")
    window = MainWindow(db=db, assets_dir=assets_dir)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
