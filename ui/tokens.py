"""Кольорова палітра (Radix Teal + Grey), типографіка та константи інтерфейсу LinkLab."""

from pathlib import Path
from PySide6.QtGui import QFontDatabase

TEAL = {
    "bg1": "#FAFEFD",
    "bg2": "#F3FBF9",
    "interactive1": "#E0F8F4",
    "interactive2": "#CDF3ED",
    "interactive3": "#B9EAE2",
    "borders1": "#A3DDD4",
    "borders2": "#86CDC3",
    "borders3": "#59B8AC",
    "solid1": "#0D9488",
    "solid2": "#00897C",
    "links": "#007E73",
    "text": "#113C38",
}

GREY = {
    "bg1": "#FCFCFD",
    "bg2": "#F9F9FB",
    "interactive1": "#EFF0F3",
    "interactive2": "#E7E8EC",
    "interactive3": "#E0E1E6",
    "borders1": "#D8D9E0",
    "borders2": "#CDCED7",
    "borders3": "#B9BBC6",
    "solid1": "#8B8D98",
    "solid2": "#80828D",
    "links": "#62636C",
    "text": "#1E1F24",
}

DANGER = {
    "bg": "#FFF7F2",
    "border": "#F0A87A",
    "solid": "#CC4E00",
    "solid_hover": "#B54400",
    "text": "#CC4E00",
}

FONT_BODY = "Inter 18pt"
FONT_HEADING = "Poppins"

MIN_WINDOW_WIDTH = 1180
MIN_WINDOW_HEIGHT = 700
DEFAULT_WINDOW_WIDTH = 1280
DEFAULT_WINDOW_HEIGHT = 780


def load_app_fonts(assets_dir):
    """Підвантажує локальні шрифти Inter/Poppins з assets/fonts/, якщо вони є."""
    fonts_dir = Path(assets_dir) / "fonts"
    if not fonts_dir.exists():
        return
    for pattern in ("*.ttf", "*.otf"):
        for font_file in sorted(fonts_dir.glob(pattern)):
            QFontDatabase.addApplicationFont(str(font_file))
            