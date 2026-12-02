"""Головне вікно застосунку LinkLab (верхня/нижня панелі, сайдбар, стек сторінок)."""

from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtGui import QResizeEvent, QCloseEvent
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from storage.database import ManipulatorDatabase
from ui.angle_units import ANGLE_DEG, ANGLE_RAD, normalize_angle_unit
from ui.widgets.controls import SegmentedControl

from ui.icons import ensure_default_icons, icon_size, load_icon, render_svg_pixmap
from ui.pages.help_page import HelpPage
from ui.pages.home_page import HomePage
from ui.pages.manipulators_page import ManipulatorsPage
from ui.pages.optimization_page import OptimizationPage
from ui.pages.research_page import ResearchPage
from ui.worker import OptimizationRunPayload
from ui.tokens import (
    DEFAULT_WINDOW_HEIGHT,
    DEFAULT_WINDOW_WIDTH,
    GREY,
    MIN_WINDOW_HEIGHT,
    MIN_WINDOW_WIDTH,
    TEAL,
)
from ui.widgets.dialogs import ToastNotification


class MainWindow(QMainWindow):
    """Головне вікно LinkLab."""

    def __init__(self, db: ManipulatorDatabase, assets_dir: Path):
        super().__init__()
        self.db = db
        self.assets_dir = assets_dir
        # ensure_default_icons(assets_dir)
        self._angle_unit = normalize_angle_unit(self.db.get_setting("angle_unit", ANGLE_DEG))

        self.setWindowTitle("LinkLab")
        self.setMinimumSize(MIN_WINDOW_WIDTH, MIN_WINDOW_HEIGHT)
        self._apply_initial_geometry()

        shell = QWidget(self)
        shell.setObjectName("AppShell")
        self.setCentralWidget(shell)

        shell_layout = QVBoxLayout(shell)
        shell_layout.setContentsMargins(0, 0, 0, 0)
        shell_layout.setSpacing(0)

        shell_layout.addWidget(self._build_top_bar())

        # Середня робоча область: сайдбар + активна сторінка
        body = QWidget(shell)
        body_layout = QHBoxLayout(body)
        body_layout.setContentsMargins(8, 0, 8, 8)
        body_layout.setSpacing(8)

        body_layout.addWidget(self._build_sidebar())

        self.stack = QStackedWidget(body)
        self.home_page = HomePage(assets_dir, self.stack, db=self.db)
        self.manipulators_page = ManipulatorsPage(db, assets_dir, self.stack)
        
        self.optimization_page = OptimizationPage(db, assets_dir, self.stack)
        self.research_page = ResearchPage(
            db,
            assets_dir,
            get_calculation_config=self.optimization_page.capture_config,
            parent=self.stack,
        )
        self.help_page = HelpPage(assets_dir, self.stack)

        self.manipulators_page.manipulatorsChanged.connect(self.optimization_page.refresh_manipulators)
        self.manipulators_page.manipulatorsChanged.connect(self.research_page.refresh_data)
        self.manipulators_page.manipulatorsChanged.connect(self.home_page.refresh_stats)
        self.optimization_page.openManipulatorsRequested.connect(lambda: self.navigate("manipulators"))
        self.optimization_page.openInResearchRequested.connect(self._open_current_in_research)
        self.optimization_page.toastRequested.connect(self.show_toast)
        self.optimization_page.presetsChanged.connect(self.research_page.refresh_presets)
        self.research_page.toastRequested.connect(self.show_toast)
        self.research_page.openInCalculationRequested.connect(self._open_payload_in_calculation)

        self.stack.addWidget(self.home_page)
        self.stack.addWidget(self.manipulators_page)
        self.stack.addWidget(self.optimization_page)
        self.stack.addWidget(self.research_page)
        self.stack.addWidget(self.help_page)
        
        body_layout.addWidget(self.stack, 1)

        shell_layout.addWidget(body, 1)
        shell_layout.addWidget(self._build_bottom_bar())

        self.home_page.openManipulators.connect(lambda: self.navigate("manipulators"))
        self.home_page.openOptimization.connect(lambda: self.navigate("optimization"))
        self.home_page.openResearch.connect(lambda: self.navigate("research"))

        self.toast = ToastNotification(assets_dir, self)
        self._apply_angle_unit(self._angle_unit)
        self.navigate("home")

    def _apply_initial_geometry(self) -> None:
        screen = self.screen()
        if screen is None:
            self.resize(DEFAULT_WINDOW_WIDTH, DEFAULT_WINDOW_HEIGHT)
            return
        avail = screen.availableGeometry()
        w = min(DEFAULT_WINDOW_WIDTH, max(MIN_WINDOW_WIDTH, avail.width() - 40))
        h = min(DEFAULT_WINDOW_HEIGHT, max(MIN_WINDOW_HEIGHT, avail.height() - 40))
        self.resize(w, h)

    def _build_top_bar(self) -> QWidget:
        bar = QWidget(self)
        bar.setObjectName("TopBar")
        bar.setFixedHeight(46)

        layout = QHBoxLayout(bar)
        layout.setContentsMargins(14, 4, 14, 4)
        layout.setSpacing(8)

        logo_lbl = QLabel(bar)
        logo_path = self.assets_dir / "industrial-robot-robot-svgrepo-com.svg"
        if logo_path.exists():
            logo_lbl.setPixmap(render_svg_pixmap(logo_path, size=26))
        layout.addWidget(logo_lbl)

        brand = QLabel("LinkLab", bar)
        brand.setObjectName("BrandTitle")
        layout.addWidget(brand)
        layout.addStretch(1)
        return bar

    def _build_bottom_bar(self) -> QWidget:
        bar = QWidget(self)
        bar.setObjectName("BottomBar")
        bar.setFixedHeight(26)
        return bar

    def _build_sidebar(self) -> QFrame:
        sidebar = QFrame(self)
        sidebar.setObjectName("SidebarCard")
        sidebar.setFixedWidth(225)

        layout = QVBoxLayout(sidebar)
        layout.setContentsMargins(14, 22, 14, 18)
        layout.setSpacing(14)

        self._nav_buttons: dict[str, tuple[QPushButton, str]] = {}
        nav_items = [
            ("home", "Головна", "home.svg"),
            ("manipulators", "Маніпулятори", "gear.svg"),
            ("optimization", "Розрахунок", "mixer-horizontal.svg"),
            ("research", "Дослідження", "bar-chart.svg"),
            ("help", "Довідка", "reader.svg"),
        ]
        for key, label, icon_name in nav_items:
            btn = QPushButton(f"  {label}", sidebar)
            btn.setObjectName("NavButton")
            btn.setFixedHeight(44)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setIconSize(icon_size(19))
            btn.clicked.connect(lambda _checked=False, k=key: self.navigate(k))
            self._nav_buttons[key] = (btn, icon_name)
            layout.addWidget(btn)

        layout.addStretch(1)

        sep = QFrame(sidebar)
        sep.setObjectName("TableRule")
        sep.setFixedHeight(1)
        layout.addWidget(sep)

        unit_box = QVBoxLayout()
        unit_box.setContentsMargins(2, 0, 2, 0)
        unit_box.setSpacing(6)

        unit_lbl = QLabel("Одиниці кутів", sidebar)
        unit_lbl.setStyleSheet(f"font-size: 12px; font-weight: 600; color: {GREY['links']};")
        unit_box.addWidget(unit_lbl)

        self._angle_unit_seg = SegmentedControl(
            [(ANGLE_DEG, "град (°)"), (ANGLE_RAD, "рад")],
            parent=sidebar,
        )
        self._angle_unit_seg.setFixedHeight(34)
        self._angle_unit_seg.set_current(self._angle_unit, emit=False)
        self._angle_unit_seg.changed.connect(self._on_angle_unit_changed)
        unit_box.addWidget(self._angle_unit_seg)

        layout.addLayout(unit_box)
        return sidebar

    def _on_angle_unit_changed(self, unit: str) -> None:
        normalized = normalize_angle_unit(unit)
        self._angle_unit = normalized
        self.db.set_setting("angle_unit", normalized)
        self._apply_angle_unit(normalized)

    def _apply_angle_unit(self, unit: str) -> None:
        self.manipulators_page.set_angle_unit(unit)
        self.optimization_page.set_angle_unit(unit)
        self.research_page.set_angle_unit(unit)

    def _open_payload_in_calculation(self, payload: OptimizationRunPayload) -> None:
        self.optimization_page.load_external_payload(payload)
        self.navigate("optimization")
    
    def _open_current_in_research(self) -> None:
        self.research_page.pull_from_calculation()
        self.navigate("research")

    def navigate(self, key: str) -> None:
        index_map = {"home": 0, "manipulators": 1, "optimization": 2, "research": 3, "help": 4}
        if key not in index_map:
            return
        if key == "research":
            self.research_page.sync_initial_from_calculation()
        self.stack.setCurrentIndex(index_map[key])

        for item_key, (btn, icon_name) in self._nav_buttons.items():
            is_active = item_key == key
            btn.setProperty("active", is_active)
            color = TEAL["links"] if is_active else GREY["links"]
            btn.setIcon(load_icon(self.assets_dir, icon_name, size=18, color=color))
            btn.style().unpolish(btn)
            btn.style().polish(btn)
        
    def show_toast(self, title: str, subtitle: str) -> None:
        self.toast.show_message(title, subtitle)

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        if hasattr(self, "toast"):
            self.toast.reposition()
            
    def closeEvent(self, event: QCloseEvent) -> None:
        if hasattr(self, "optimization_page") and hasattr(self.optimization_page, "stop_active_worker"):
            self.optimization_page.stop_active_worker()
        if hasattr(self, "research_page") and hasattr(self.research_page, "stop_active_worker"):
            self.research_page.stop_active_worker()
        super().closeEvent(event)
            