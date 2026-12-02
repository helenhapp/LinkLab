"""Сторінка "Довідка" — структурований посібник користувача LinkLab."""

from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ui.tokens import GREY, TEAL
from ui.widgets.controls import CollapsibleSection


def _h_rule(parent: QWidget) -> QFrame:
    line = QFrame(parent)
    line.setObjectName("TableRule")
    line.setFixedHeight(1)
    return line


def _make_paragraph(text: str, parent: QWidget, muted: bool = False) -> QLabel:
    lbl = QLabel(f"<p style='line-height: 145%; margin: 0;'>{text}</p>", parent)
    lbl.setWordWrap(True)
    lbl.setTextFormat(Qt.TextFormat.RichText)
    lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    if muted:
        lbl.setStyleSheet(f"font-size: 13.5px; color: {GREY['links']}; background: transparent;")
    else:
        lbl.setStyleSheet(f"font-size: 14px; color: {GREY['text']}; background: transparent;")
    return lbl


def _make_bullet_list(items: list[tuple[str, str]], parent: QWidget) -> QWidget:
    wrap = QWidget(parent)
    wrap.setStyleSheet("background: transparent;")
    lay = QVBoxLayout(wrap)
    lay.setContentsMargins(2, 0, 0, 0)
    lay.setSpacing(8)

    for lead, body in items:
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)

        dot = QLabel("•", wrap)
        dot.setFixedWidth(12)
        dot.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter)
        dot.setStyleSheet(
            f"font-size: 15px; font-weight: 700; color: {TEAL['solid1']}; background: transparent;"
        )
        row.addWidget(dot)

        if lead:
            html = f"<b>{lead}</b> — {body}" if body else f"<b>{lead}</b>"
        else:
            html = body
        lbl = _make_paragraph(html, wrap)
        row.addWidget(lbl, 1)
        lay.addLayout(row)

    return wrap


def _make_formula_box(formula_html: str, caption: str, parent: QWidget) -> QFrame:
    box = QFrame(parent)
    box.setStyleSheet(
        f"QFrame {{ background-color: {TEAL['bg2']}; border: 1px solid {TEAL['borders1']}; "
        "border-radius: 8px; }"
    )
    lay = QVBoxLayout(box)
    lay.setContentsMargins(14, 10, 14, 10)
    lay.setSpacing(4)

    f_lbl = QLabel(formula_html, box)
    f_lbl.setWordWrap(True)
    f_lbl.setTextFormat(Qt.TextFormat.RichText)
    f_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    f_lbl.setStyleSheet(
        f"font-size: 14.5px; font-weight: 600; color: {TEAL['text']}; background: transparent; border: none;"
    )
    lay.addWidget(f_lbl)

    if caption:
        c_lbl = QLabel(f"<p style='line-height: 140%; margin: 0;'>{caption}</p>", box)
        c_lbl.setWordWrap(True)
        c_lbl.setTextFormat(Qt.TextFormat.RichText)
        c_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        c_lbl.setStyleSheet(
            f"font-size: 13px; color: {GREY['links']}; background: transparent; border: none;"
        )
        lay.addWidget(c_lbl)

    return box


def _make_info_banner(text: str, parent: QWidget) -> QLabel:
    lbl = QLabel(f"<p style='line-height: 145%; margin: 0;'>{text}</p>", parent)
    lbl.setObjectName("InfoBanner")
    lbl.setWordWrap(True)
    lbl.setTextFormat(Qt.TextFormat.RichText)
    lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return lbl


def _make_kv_table(
    headers: list[str],
    rows: list[list[str]],
    parent: QWidget,
    col_stretches: Optional[list[int]] = None,
) -> QFrame:
    card = QFrame(parent)
    card.setStyleSheet(
        f"QFrame {{ background-color: #FFFFFF; border: 1px solid {GREY['interactive3']}; "
        "border-radius: 8px; }"
    )
    grid = QGridLayout(card)
    grid.setContentsMargins(14, 10, 14, 10)
    grid.setHorizontalSpacing(16)
    grid.setVerticalSpacing(8)

    ncols = len(headers)
    for col_i, h_text in enumerate(headers):
        h_lbl = QLabel(h_text, card)
        h_lbl.setStyleSheet(
            f"font-size: 13px; font-weight: 600; color: {GREY['links']}; background: transparent; border: none;"
        )
        grid.addWidget(h_lbl, 0, col_i)

    grid.addWidget(_h_rule(card), 1, 0, 1, ncols)

    grid_row = 2
    for idx, row_vals in enumerate(rows):
        if idx > 0:
            grid.addWidget(_h_rule(card), grid_row, 0, 1, ncols)
            grid_row += 1
        for col_i, val in enumerate(row_vals):
            cell = QLabel(f"<p style='line-height: 140%; margin: 0;'>{val}</p>", card)
            cell.setWordWrap(True)
            cell.setTextFormat(Qt.TextFormat.RichText)
            cell.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            if col_i == 0:
                cell.setStyleSheet(
                    f"font-size: 13.5px; font-weight: 600; color: {TEAL['text']}; "
                    "background: transparent; border: none;"
                )
            else:
                cell.setStyleSheet(
                    f"font-size: 13.5px; color: {GREY['text']}; background: transparent; border: none;"
                )
            grid.addWidget(cell, grid_row, col_i, Qt.AlignmentFlag.AlignTop)
        grid_row += 1

    if col_stretches:
        for col_i, st in enumerate(col_stretches):
            grid.setColumnStretch(col_i, st)
    elif ncols >= 2:
        grid.setColumnStretch(0, 1)
        for col_i in range(1, ncols):
            grid.setColumnStretch(col_i, 3)

    return card


def _make_step_card(step_num: str, title: str, desc: str, parent: QWidget) -> QFrame:
    card = QFrame(parent)
    card.setStyleSheet(
        f"QFrame {{ background-color: #FFFFFF; border: 1px solid {GREY['interactive3']}; "
        "border-radius: 10px; }"
    )
    lay = QVBoxLayout(card)
    lay.setContentsMargins(14, 12, 14, 12)
    lay.setSpacing(6)

    top_row = QHBoxLayout()
    top_row.setContentsMargins(0, 0, 0, 0)
    top_row.setSpacing(8)

    badge = QLabel(step_num, card)
    badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
    badge.setFixedSize(24, 24)
    badge.setStyleSheet(
        f"background-color: {TEAL['interactive1']}; color: {TEAL['links']}; "
        f"border: 1px solid {TEAL['borders1']}; border-radius: 12px; "
        "font-size: 12.5px; font-weight: 700;"
    )
    top_row.addWidget(badge)

    t_lbl = QLabel(title, card)
    t_lbl.setStyleSheet(
        f"font-size: 15px; font-weight: 700; color: {GREY['text']}; background: transparent; border: none;"
    )
    top_row.addWidget(t_lbl, 1)
    lay.addLayout(top_row)

    d_lbl = _make_paragraph(desc, card, muted=True)
    d_lbl.setStyleSheet(
        f"font-size: 13px; color: {GREY['links']}; background: transparent; border: none;"
    )
    lay.addWidget(d_lbl)
    lay.addStretch(1)
    return card


class HelpPage(QWidget):
    """Сторінка довідки з 4 вкладками-розділами."""

    def __init__(self, assets_dir: Path, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.assets_dir = assets_dir
        self._active_tab = "overview"
        self._tab_btns: dict[str, QPushButton] = {}

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        card = QFrame(self)
        card.setObjectName("ContentCard")
        card_lay = QVBoxLayout(card)
        card_lay.setContentsMargins(0, 0, 0, 10)
        card_lay.setSpacing(0)

        # Верхня шапка з вкладками (у стилі сторінок "Розрахунок" та "Дослідження")
        header = QFrame(card)
        header.setObjectName("PanelHeader")
        header.setFixedHeight(58)
        h_lay = QHBoxLayout(header)
        h_lay.setContentsMargins(16, 10, 16, 10)
        h_lay.setSpacing(8)

        tabs_spec = [
            ("overview", "Огляд і навігація"),
            ("math", "Математична модель"),
            ("methods", "Методи та параметри"),
            ("io", "Імпорт та експорт"),
        ]
        for key, label in tabs_spec:
            btn = QPushButton(label, header)
            btn.setObjectName("ResultTab")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _checked=False, k=key: self._set_tab(k))
            self._tab_btns[key] = btn
            h_lay.addWidget(btn)

        h_lay.addStretch(1)
        card_lay.addWidget(header)

        self._stack = QStackedWidget(card)
        self._stack.addWidget(self._wrap_scroll(self._build_overview_tab()))
        self._stack.addWidget(self._wrap_scroll(self._build_math_tab()))
        self._stack.addWidget(self._wrap_scroll(self._build_methods_tab()))
        self._stack.addWidget(self._wrap_scroll(self._build_io_tab()))
        card_lay.addWidget(self._stack, 1)

        root.addWidget(card)
        self._set_tab("overview")

    def _wrap_scroll(self, content: QWidget) -> QScrollArea:
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(content)
        return scroll

    def _set_tab(self, key: str) -> None:
        index_map = {"overview": 0, "math": 1, "methods": 2, "io": 3}
        if key not in index_map:
            return
        self._active_tab = key
        self._stack.setCurrentIndex(index_map[key])

        for tab_key, btn in self._tab_btns.items():
            btn.setProperty("active", tab_key == key)
            btn.style().unpolish(btn)
            btn.style().polish(btn)

    def _make_tab_container(self, title_text: str, subtitle_text: str) -> tuple[QWidget, QVBoxLayout]:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(28, 22, 28, 28)
        lay.setSpacing(14)

        title = QLabel(title_text, page)
        title.setObjectName("PageTitle")
        title.setWordWrap(True)
        lay.addWidget(title)

        sub = _make_paragraph(subtitle_text, page, muted=True)
        lay.addWidget(sub)
        return page, lay

    # ------------------------------------------------------------------
    # Вкладка 1: Огляд і навігація
    # ------------------------------------------------------------------
    def _build_overview_tab(self) -> QWidget:
        page, lay = self._make_tab_container(
            "Огляд і навігація",
            "LinkLab — інструмент для чисельного моделювання та параметричної оптимізації "
            "руху дволанкового маніпулятора з пасивними пружинно-демпферними приводами.",
        )

        # 1. Типовий маршрут роботи
        route_title = QLabel("Порядок роботи", page)
        route_title.setObjectName("SectionTitle")
        lay.addWidget(route_title)

        steps_row = QHBoxLayout()
        steps_row.setSpacing(12)
        steps_row.addWidget(
            _make_step_card(
                "1",
                "Маніпулятори",
                "Оберіть готову модель або створіть власну: геометрію трубчастих ланок, "
                "матеріал і допустимі межі параметрів пасивних приводів (c, θ, k).",
                page,
            ),
            1,
        )
        steps_row.addWidget(
            _make_step_card(
                "2",
                "Розрахунок",
                "Задайте транспортну операцію, кількість гармонік n та метод оптимізації "
                "(або прямий розрахунок) і проаналізуйте графіки й кінограми.",
                page,
            ),
            1,
        )
        steps_row.addWidget(
            _make_step_card(
                "3",
                "Дослідження",
                "Проведіть пакетні експерименти: серію за n, порівняння трьох методів "
                "оптимізації або оцінку наборів крайових кутів із межею |ΔV|.",
                page,
            ),
            1,
        )
        lay.addLayout(steps_row)
        lay.addWidget(_h_rule(page))

        # 2. Розмежування "Розрахунок" vs "Дослідження"
        diff_sec = CollapsibleSection(
            'Чим відрізняються "Розрахунок" та "Дослідження"',
            self.assets_dir,
            expanded=True,
            parent=page,
        )
        diff_sec.content_layout.addWidget(
            _make_kv_table(
                ["Розділ", "Призначення та основні можливості"],
                [
                    [
                        "Розрахунок",
                        "Один детальний запуск для конкретної транспортної операції. "
                        "Підтримує два режими: <b>Оптимізація</b> (пошук оптимальних z і приводів) "
                        "та <b>Прямий розрахунок</b> (миттєве обчислення для заданих z і приводів без оптимізації). "
                        'Кнопка <b>"Підставити у форму"</b> на вкладці результатів переносить знайдені параметри '
                        "у форму — зручно для перевірки чутливості при зміні маси вантажу m або тривалостей T₁, T₂.",
                    ],
                    [
                        "Дослідження",
                        "Автоматизовані серії розрахунків на базі обраної задачі (зі сценарію, JSON або поточної "
                        'форми "Розрахунку"). Містить три режими: <b>Серія за n</b> (збіжність і точка насичення), '
                        "<b>Методи</b> (порівняння Розенброка, Хука-Дживса і Пауелла з кривими збіжності) та "
                        "<b>Набори кутів</b> (порівняння з теоретичною межею |ΔV|). Подвійний клік по будь-якому "
                        'рядку зведеної таблиці відкриває запуск у "Розрахунку" з усіма графіками й кінограмами.',
                    ],
                ],
                diff_sec.content,
                col_stretches=[1, 4],
            )
        )
        lay.addWidget(diff_sec)
        lay.addWidget(_h_rule(page))

        # 3. Загальні елементи інтерфейсу
        ui_sec = CollapsibleSection(
            "Загальні елементи інтерфейсу",
            self.assets_dir,
            expanded=True,
            parent=page,
        )
        ui_sec.content_layout.addWidget(
            _make_bullet_list(
                [
                    (
                        "Одиниці кутів (град (°) ↔ рад)",
                        "перемикач унизу лівої навігації миттєво конвертує кути та кутові швидкості у всіх "
                        "полях вводу, таблицях результатів, графіках і експорті. Вибір зберігається між запусками.",
                    ),
                    (
                        "Сценарії (пресети)",
                        "дозволяють зберігати типові набори вхідних даних у локальній базі SQLite й швидко "
                        'повторно використовувати їх як у "Розрахунку", так і в "Дослідженні".',
                    ),
                    (
                        "Помаранчевий банер застарілих результатів",
                        "з'являється автоматично, якщо ви змінили будь-який параметр у формі після останнього "
                        "розрахунку, щоб результати праворуч не вводили в оману.",
                    ),
                    (
                        "Зупинка довгих обчислень",
                        'у вікні прогресу завжди доступна кнопка "Зупинити", яка коректно перериває фоновий потік '
                        "без зависання інтерфейсу.",
                    ),
                ],
                ui_sec.content,
            )
        )
        lay.addWidget(ui_sec)
        lay.addStretch(1)
        return page

    # ------------------------------------------------------------------
    # Вкладка 2: Математична модель
    # ------------------------------------------------------------------
    def _build_math_tab(self) -> QWidget:
        page, lay = self._make_tab_container(
            "Математична модель",
            "Короткий довідник щодо системи координат, параметризації траєкторії, "
            "моделі пасивних приводів та енергетичних оцінок.",
        )

        # 1. Геометрія та фази руху
        geom_sec = CollapsibleSection(
            "Система координат і фази руху",
            self.assets_dir,
            expanded=True,
            parent=page,
        )
        geom_sec.content_layout.addWidget(
            _make_bullet_list(
                [
                    (
                        "Узагальнені координати α₁, α₂",
                        "абсолютні кути відхилення першої та другої ланок від вертикалі донизу "
                        "(α₁ = α₂ = 0 відповідає вертикальному положенню ланок униз).",
                    ),
                    (
                        "Площина руху",
                        "у вертикальній площині враховується сила тяжіння (g = 9.81 м/с²); "
                        "у горизонтальній (g = 0) гравітаційна складова відсутня.",
                    ),
                    (
                        "Трубчасті ланки та вантаж",
                        "маса й момент інерції кожної ланки обчислюються автоматично з довжин l₁, l₂, "
                        "зовнішнього D і внутрішнього d діаметрів та густини матеріалу ρ; "
                        "вантаж масою m закріплений на кінці другої ланки.",
                    ),
                    (
                        "Режими операції",
                        "<b>Фаза 1</b> — перенесення вантажу масою m за час T₁ (αᵢ₀ → αᵢT); "
                        "<b>Фаза 2</b> — зворотний хід без вантажу (m = 0) за час T₂ (αᵢT → αᵢ₀); "
                        "<b>Повний цикл</b> — обидві фази послідовно зі спільними пасивними приводами.",
                    ),
                ],
                geom_sec.content,
            )
        )
        lay.addWidget(geom_sec)
        lay.addWidget(_h_rule(page))

        # 2. Параметризація траєкторії
        traj_sec = CollapsibleSection(
            "Параметризація траєкторії (вектор z)",
            self.assets_dir,
            expanded=True,
            parent=page,
        )
        traj_sec.content_layout.addWidget(
            _make_formula_box(
                "αᵢ(t) = dᵢ₀ + dᵢ₁·t + dᵢ₂·t² + dᵢ₃·t³ + Σ<sub>k=1..n</sub> [ aᵢₖ·cos(kωt) + bᵢₖ·sin(kωt) ],   ω = 2π / T",
                "Коефіцієнти кубічного полінома dᵢ₀…dᵢ₃ обчислюються аналітично за заданими гармоніками "
                "aᵢₖ, bᵢₖ так, щоб на кінцях фази точно виконувалися крайові кути й нульові швидкості "
                "α̇ᵢ(0) = α̇ᵢ(T) = 0.",
                traj_sec.content,
            )
        )
        traj_sec.content_layout.addWidget(
            _make_bullet_list(
                [
                    (
                        "Розмірність вектора z",
                        "4n змінних для однієї фази (a₁ₖ, b₁ₖ, a₂ₖ, b₂ₖ) та 8n змінних для повного циклу.",
                    ),
                    (
                        "Базова траєкторія (z = 0 або n = 0)",
                        "чистий кубічний поліном без гармонік і без пасивних приводів. "
                        "Саме з її енергією E₀ порівнюється досягнутий результат E*.",
                    ),
                ],
                traj_sec.content,
            )
        )
        lay.addWidget(traj_sec)
        lay.addWidget(_h_rule(page))

        # 3. Пасивні приводи та межі Ω
        drv_sec = CollapsibleSection(
            "Пасивні приводи та область допустимих параметрів Ω",
            self.assets_dir,
            expanded=True,
            parent=page,
        )
        drv_sec.content_layout.addWidget(
            _make_formula_box(
                "p₁ = c₁·(θ₁ − α₁) − k₁·α̇₁<br>"
                "p₂ = c₂·(θ₂ − (α₂ − α₁)) − k₂·(α̇₂ − α̇₁)",
                "Моменти пасивних пружинно-демпферних приводів у шарнірах O₁ та O₂: "
                "c — жорсткість пружини (Н·м/рад), θ — кут рівноваги, k — коефіцієнт демпфування (Н·м·с/рад).",
                drv_sec.content,
            )
        )
        drv_sec.content_layout.addWidget(
            _make_formula_box(
                "xⱼ(uⱼ) = loⱼ + 0.5 · (hiⱼ − loⱼ) · (1 + sin uⱼ)",
                "Точне синусоїдальне відображення (BoxTransform) гарантує належність c, θ, k межам [loⱼ; hiⱼ] "
                "на кожній ітерації без зовнішніх штрафів. Кожен параметр можна оптимізувати або зафіксувати галочкою.",
                drv_sec.content,
            )
        )
        lay.addWidget(drv_sec)
        lay.addWidget(_h_rule(page))

        # 4. Цільова функція та межа |ΔV|
        eng_sec = CollapsibleSection(
            "Цільова функція E та теоретична нижня межа |ΔV|",
            self.assets_dir,
            expanded=True,
            parent=page,
        )
        eng_sec.content_layout.addWidget(
            _make_formula_box(
                "E = ∫<sub>0</sub><sup>T</sup> ( |u₁·α̇₁| + |u₂·(α̇₂ − α̇₁)| ) dt",
                "Сумарні витрати енергії активних приводів (інтегрування за складеною формулою Сімпсона; "
                "керуючі моменти u₁, u₂ обчислюються з рівнянь Лагранжа II роду).",
                eng_sec.content,
            )
        )
        eng_sec.content_layout.addWidget(
            _make_formula_box(
                "V(α₁, α₂) = −g·F·cos(α₁) − g·K·cos(α₂),    E ≥ Σ |ΔVᵢ|  (без пасивних приводів)",
                "Оскільки на початку й у кінці фази швидкості нульові, без пружин активні двигуни не можуть "
                "витратити менше, ніж сума модулів змін потенціальної енергії за фазами.",
                eng_sec.content,
            )
        )
        eng_sec.content_layout.addWidget(
            _make_info_banner(
                '<b>Як читати відношення E* / |ΔV| у розділі "Дослідження → Набори кутів":</b> '
                "без пасивних приводів значення <b>≈ 1.00×</b> означає вихід на абсолютну фізичну межу "
                "(подальше зменшення енергії без пружин неможливе). Із пасивними приводами пружини "
                "акумулюють гравітаційну енергію, тому можливі значення <b>E* / |ΔV| &lt; 1.00×</b>. "
                "У горизонтальній площині (g = 0) потенціальна межа |ΔV| = 0.",
                eng_sec.content,
            )
        )
        lay.addWidget(eng_sec)
        lay.addStretch(1)
        return page

    # ------------------------------------------------------------------
    # Вкладка 3: Методи та параметри
    # ------------------------------------------------------------------
    def _build_methods_tab(self) -> QWidget:
        page, lay = self._make_tab_container(
            "Методи оптимізації та чисельні параметри",
            "Через модулі потужності |u·α̇| цільова функція є негладкою, тому в LinkLab "
            "застосовуються методи безумовної оптимізації без похідних.",
        )

        # 1. Порівняння трьох методів
        meth_sec = CollapsibleSection(
            "Методи оптимізації",
            self.assets_dir,
            expanded=True,
            parent=page,
        )
        meth_sec.content_layout.addWidget(
            _make_kv_table(
                ["Метод", "Принцип роботи та практичні особливості"],
                [
                    [
                        "Метод Розенброка",
                        "Послідовний пошук уздовж ортогональних напрямків із періодичною QR-ортогоналізацією "
                        'базису. Стійко працює на витягнутих "ярах" цільової функції, помірна кількість '
                        "обчислень на ітерацію — базовий вибір для більшості задач.",
                    ],
                    [
                        "Метод Хука-Дживса",
                        "Досліджуючий пошук по координатах і прискорений крок за зразком. Має найдешевші "
                        "ітерації й швидко знижує енергію на початку пошуку; при великій розмірності (n ≥ 5 "
                        "із приводами) може потребувати збільшення максимуму ітерацій (наприклад, 400–500).",
                    ],
                    [
                        "Метод Пауелла",
                        "Метод спряжених напрямків (SciPy) із повноцінним одномірним пошуком на кожному "
                        "напрямку. Одна ітерація коштує найбільше обчислень, але метод часто забезпечує "
                        "високу точність і добре знаходить глибокі мінімуми.",
                    ],
                ],
                meth_sec.content,
                col_stretches=[1, 3],
            )
        )
        meth_sec.content_layout.addWidget(
            _make_info_banner(
                "<b>Чому на кривих збіжності по осі X відкладено кількість обчислень функції?</b> "
                "Одна ітерація Пауелла може містити в 5–9 разів більше обчислень моделі, ніж ітерація "
                "Хука-Дживса, а час у секундах залежить від навантаження комп'ютера. Кількість звернень "
                "до цільової функції — об'єктивна, апаратно-незалежна міра обчислювальної складності.",
                meth_sec.content,
            )
        )
        lay.addWidget(meth_sec)
        lay.addWidget(_h_rule(page))

        # 2. Стратегії старту та особливості збіжності
        strat_sec = CollapsibleSection(
            "Warm Start, підбір приводів і мультистарт",
            self.assets_dir,
            expanded=True,
            parent=page,
        )
        strat_sec.content_layout.addWidget(
            _make_bullet_list(
                [
                    (
                        "Попередній підбір приводів",
                        "при старті з z̃ = 0 та активних вільних приводах спочатку швидко налаштовуються "
                        "лише параметри приводів (до 60 ітерацій при нульових гармоніках), а потім виконується "
                        "спільна оптимізація всіх змінних із лімітом max_iter. Через це загальна сума ітерацій "
                        "може бути трохи більшою за max_iter, а початкова точка кривої збіжності з ненастроєними "
                        "пружинами може стартувати вище базової лінії без приводів.",
                    ),
                    (
                        "Послідовно 1 → n (Warm Start)",
                        "розв'язок, знайдений для k − 1 гармонік, передається як стартова точка для k гармонік "
                        "(нова гармоніка стартує з нуля). Це часто дає стабільнішу збіжність для високих n. "
                        'У "Серії за n" у дужках (+x) показано витрати саме поточного кроку.',
                    ),
                    (
                        "Точка насичення (◆)",
                        'у "Серії за n" автоматично позначає найменше n, після якого додавання нових гармонік '
                        "уже майже не зменшує енергію (типово n ≈ 5–8; подальше збільшення n збільшує "
                        "обчислювальні витрати й ризик високочастотних коливань прискорень і моментів).",
                    ),
                    (
                        "Мультистарт (restarts, seed, σ)",
                        "окрім детермінованого старту запускає додаткові випадкові старти для виходу з локальних "
                        "мінімумів. Амплітуда випадкової k-ї гармоніки масштабується як σ / k; фіксований seed "
                        "забезпечує відтворюваність і чесне порівняння методів з однакових точок.",
                    ),
                ],
                strat_sec.content,
            )
        )
        lay.addWidget(strat_sec)
        lay.addWidget(_h_rule(page))

        # 3. Чисельні налаштування та обмеження
        num_sec = CollapsibleSection(
            "Додаткові чисельні налаштування та обмеження на рух",
            self.assets_dir,
            expanded=True,
            parent=page,
        )
        num_sec.content_layout.addWidget(
            _make_kv_table(
                ["Параметр", "Типове", "Пояснення"],
                [
                    [
                        "Точок дискретизації",
                        "200",
                        "Кількість точок часової сітки на фазу для формули Сімпсона (≥ 20; парне число "
                        "автоматично доповнюється до непарного).",
                    ],
                    [
                        "Максимум ітерацій",
                        "200",
                        "Обмеження ітерацій основного етапу оптимізації (у Warm Start діє на кожен крок k, "
                        "у мультистарті — на кожен старт). Позначка * означає досягнення ліміту.",
                    ],
                    [
                        "tol — точність",
                        "1e-4",
                        "Критерій зупинки оптимізатора за кроком / зміною цільової функції.",
                    ],
                    [
                        "Обмеження на рух",
                        "порожньо",
                        "Необов'язкові межі кутів α₁, α₂, кутових швидкостей |α̇₁|, |α̇₂| та активних "
                        "моментів |u₁|, |u₂|. Реалізовано методом зовнішніх штрафних функцій (м'які обмеження); "
                        "у разі порушення виводиться попередження з точними величинами.",
                    ],
                ],
                num_sec.content,
                col_stretches=[2, 1, 5],
            )
        )
        lay.addWidget(num_sec)
        lay.addStretch(1)
        return page

    # ------------------------------------------------------------------
    # Вкладка 4: Імпорт та експорт
    # ------------------------------------------------------------------
    def _build_io_tab(self) -> QWidget:
        page, lay = self._make_tab_container(
            "Імпорт, експорт та повторне використання даних",
            "Огляд форматів збереження звітів, графіків і таблиць для аналізу та оформлення робіт.",
        )

        # 1. Експорт із "Розрахунку"
        exp_calc_sec = CollapsibleSection(
            'Експорт зі сторінки "Розрахунок"',
            self.assets_dir,
            expanded=True,
            parent=page,
        )
        exp_calc_sec.content_layout.addWidget(
            _make_kv_table(
                ["Формат", "Вміст файлу"],
                [
                    [
                        "TXT (звіт)",
                        "Повний текстовий протокол запуску: параметри моделі й операції, витрати енергії "
                        "по фазах, знайдені (c, θ, k), таблиці гармонік z і поліномів dⱼ, діагностика обмежень.",
                    ],
                    [
                        "JSON (linklab_run_v1)",
                        "Структурований знімок запуску: вхідні умови, параметри маніпулятора, обмеження "
                        "та блок results зі знайденими коефіцієнтами z і параметрами приводів.",
                    ],
                    [
                        "CSV (траєкторії)",
                        "Таблиця часових рядів t, α₁, α₂, α̇₁, α̇₂, u₁, u₂, P по точках сітки (у поточних "
                        "одиницях кутів) — зручно для подальшої обробки в Excel, Python або BI-інструментах.",
                    ],
                    [
                        "PNG (графіки)",
                        'Кожен графік можна зберегти кнопкою "Зберегти графік" на його картці або вивантажити '
                        "всі графіки й кінограми одночасно через меню експорту.",
                    ],
                ],
                exp_calc_sec.content,
                col_stretches=[2, 5],
            )
        )
        lay.addWidget(exp_calc_sec)
        lay.addWidget(_h_rule(page))

        # 2. Експорт із "Дослідження"
        exp_res_sec = CollapsibleSection(
            'Експорт зі сторінки "Дослідження"',
            self.assets_dir,
            expanded=True,
            parent=page,
        )
        exp_res_sec.content_layout.addWidget(
            _make_bullet_list(
                [
                    (
                        "Зведені таблиці (.txt та .csv)",
                        'формуються окремо для активного режиму ("Серія за n", "Методи" або "Набори кутів") '
                        "і містять енергії E₀, E*, економію у %, ітерації, кількість обчислень, час, "
                        "знайдені параметри приводів, а для наборів кутів — теоретичну межу |ΔV| і E* / |ΔV|.",
                    ),
                    (
                        "Графіки досліджень (.png)",
                        'зберігаються напряму з кожної картки у вкладці "Графіки" (включно з кривими '
                        "збіжності методів та діаграмами |ΔV|).",
                    ),
                ],
                exp_res_sec.content,
            )
        )
        lay.addWidget(exp_res_sec)
        lay.addWidget(_h_rule(page))

        # 3. Імпорт JSON і чутливість
        imp_sec = CollapsibleSection(
            "Імпорт JSON та перевірка чутливості розв'язку",
            self.assets_dir,
            expanded=True,
            parent=page,
        )
        imp_sec.content_layout.addWidget(
            _make_bullet_list(
                [
                    (
                        "Підтримувані формати",
                        "повні звіти GUI (<b>linklab_run_v1</b>) та конфігураційні файли консольної версії "
                        "(<b>configs/*.json</b>).",
                    ),
                    (
                        "Вибір при імпорті збереженого розв'язку",
                        'якщо JSON містить знайдені гармоніки z або параметри приводів, у "Розрахунку" '
                        "відкриється діалог: завантажити <b>лише вхідні умови</b> (для нового пошуку) або "
                        '<b>підставити розв\'язок</b> у режим "Прямий розрахунок". Це дозволяє одразу змінити '
                        "масу вантажу m, тривалості фаз чи обмеження й перевірити, як зміняться енергія та моменти.",
                    ),
                    (
                        "Підбір моделі маніпулятора",
                        "під час імпорту LinkLab шукає модель у локальній базі спочатку за id, а потім за "
                        "назвою; якщо точну модель не знайдено, з'явиться повідомлення з підказкою.",
                    ),
                ],
                imp_sec.content,
            )
        )
        lay.addWidget(imp_sec)
        lay.addStretch(1)
        return page
    