"""Завантаження та HiDPI-рендеринг SVG-іконок інтерфейсу LinkLab."""

from pathlib import Path
from typing import Optional

from PySide6.QtCore import QByteArray, QRectF, QSize, Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap, QColor
from PySide6.QtSvg import QSvgRenderer

DEFAULT_SVGS: dict[str, str] = {
    "home.svg": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 15 15" fill="none">'
        '<path d="M7.08 1.3a.6.6 0 0 1 .84 0l5.5 5.2a.6.6 0 0 1-.82.87L12 6.81V12.5a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1V6.81l-.6.56a.6.6 0 0 1-.82-.87l5.5-5.2ZM4.2 5.68V12.3h2.2V9.2a.6.6 0 0 1 .6-.6h1a.6.6 0 0 1 .6.6v3.1h2.2V5.68L7.5 2.56 4.2 5.68Z" fill="currentColor"/>'
        "</svg>"
    ),
    "gear.svg": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.3" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="8" cy="8" r="2.2"/>'
        '<path d="M12.9 9.8a1.1 1.1 0 0 0 .22 1.21l.04.04a1.33 1.33 0 1 1-1.88 1.88l-.04-.04a1.1 1.1 0 0 0-1.21-.22 1.1 1.1 0 0 0-.67 1.01v.12a1.33 1.33 0 0 1-2.66 0v-.06a1.1 1.1 0 0 0-.72-1.01 1.1 1.1 0 0 0-1.21.22l-.04.04a1.33 1.33 0 1 1-1.88-1.88l.04-.04a1.1 1.1 0 0 0 .22-1.21 1.1 1.1 0 0 0-1.01-.67H2a1.33 1.33 0 0 1 0-2.66h.06a1.1 1.1 0 0 0 1.01-.72 1.1 1.1 0 0 0-.22-1.21l-.04-.04a1.33 1.33 0 1 1 1.88-1.88l.04.04a1.1 1.1 0 0 0 1.21.22h.05a1.1 1.1 0 0 0 .67-1.01V2a1.33 1.33 0 0 1 2.66 0v.06a1.1 1.1 0 0 0 .67 1.01 1.1 1.1 0 0 0 1.21-.22l.04-.04a1.33 1.33 0 1 1 1.88 1.88l-.04.04a1.1 1.1 0 0 0-.22 1.21v.05a1.1 1.1 0 0 0 1.01.67H14a1.33 1.33 0 0 1 0 2.66h-.06a1.1 1.1 0 0 0-1.04.72Z"/>'
        "</svg>"
    ),
    "rocket.svg": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.3" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M9.6 6.4 6.4 9.6"/>'
        '<path d="M3.2 12.8c1-.3 1.8-.9 2.2-1.8l-.4-.4c-.9.4-1.5 1.2-1.8 2.2Z"/>'
        '<path d="M8.4 11.4 4.6 7.6c1.5-2.6 4.4-4.7 8.5-5.1-.4 4.1-2.5 7-5.1 8.5Z"/>'
        '<path d="M5.1 7.1 2.9 7.5 1.8 9.2l2.1.6"/>'
        '<path d="M8.9 10.9 8.5 13.1 6.8 14.2l-.6-2.1"/>'
        '<circle cx="10.2" cy="5.8" r="0.9"/>'
        "</svg>"
    ),
    "chevron-right.svg": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M6 3.5 10.5 8 6 12.5"/>'
        "</svg>"
    ),
    "chevron-down.svg": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M3.5 6 8 10.5 12.5 6"/>'
        "</svg>"
    ),
    "chevron-up.svg": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M3.5 10 8 5.5 12.5 10"/>'
        "</svg>"
    ),
    "upload.svg": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M8 10.5V2.8"/>'
        '<path d="M4.8 5.8 8 2.6l3.2 3.2"/>'
        '<path d="M2.5 11.2v1.3A1.2 1.2 0 0 0 3.7 13.7h8.6a1.2 1.2 0 0 0 1.2-1.2v-1.3"/>'
        "</svg>"
    ),
    "download.svg": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M8 2.5v7.7"/>'
        '<path d="M4.8 7.2 8 10.4l3.2-3.2"/>'
        '<path d="M2.5 11.2v1.3A1.2 1.2 0 0 0 3.7 13.7h8.6a1.2 1.2 0 0 0 1.2-1.2v-1.3"/>'
        "</svg>"
    ),
    "check-circle.svg": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="12" r="9.5"/>'
        '<path d="m8.2 12.3 2.5 2.5 5.2-5.4"/>'
        "</svg>"
    ),
    "alert-triangle.svg": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M10.3 3.9 2.3 18a1.9 1.9 0 0 0 1.7 2.9h16a1.9 1.9 0 0 0 1.7-2.9L13.7 3.9a1.9 1.9 0 0 0-3.4 0Z"/>'
        '<path d="M12 9v4.5"/>'
        '<circle cx="12" cy="17" r="0.6" fill="currentColor"/>'
        "</svg>"
    ),
    "close.svg": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round">'
        '<path d="M4 4l8 8M12 4l-8 8"/>'
        "</svg>"
    ),
}


def ensure_default_icons(assets_dir: Path) -> Path:
    """Створює базові SVG-іконки в assets/icons/, якщо їх іще немає."""
    icons_dir = assets_dir / "icons"
    icons_dir.mkdir(parents=True, exist_ok=True)
    for filename, content in DEFAULT_SVGS.items():
        target = icons_dir / filename
        if not target.exists():
            target.write_text(content, encoding="utf-8")
    return icons_dir


def render_svg_pixmap(svg_path: Path, size: int = 18, color: Optional[str] = None) -> QPixmap:
    """Рендерить SVG у QPixmap з 2x-щільністю (чітко на Retina / HiDPI)."""
    raw = svg_path.read_text(encoding="utf-8")
    if color is not None:
        raw = raw.replace("currentColor", color)
    renderer = QSvgRenderer(QByteArray(raw.encode("utf-8")))

    scale = 2
    px = QPixmap(size * scale, size * scale)
    px.fill(Qt.GlobalColor.transparent)
    painter = QPainter(px)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    renderer.render(painter, QRectF(0, 0, size * scale, size * scale))
    if color is not None:
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceIn)
        painter.fillRect(px.rect(), QColor(color))
    painter.end()
    px.setDevicePixelRatio(scale)
    return px


def load_icon(assets_dir: Path, name: str, size: int = 18, color: Optional[str] = None) -> QIcon:
    """Повертає QIcon для SVG з assets/icons/ (або напряму з assets/)."""
    # icons_dir = ensure_default_icons(assets_dir)
    icons_dir = assets_dir / "icons"
    path = icons_dir / name
    if not path.exists():
        path = assets_dir / name
    if not path.exists():
        return QIcon()
    icon = QIcon()
    icon.addPixmap(render_svg_pixmap(path, size=size, color=color))
    return icon


def icon_size(px: int = 18) -> QSize:
    return QSize(px, px)
