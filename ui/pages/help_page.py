"""Сторінка "Довідка" — короткі практичні інструкції користувача LinkLab."""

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


def _h_rule(parent: QWidget) -> QFrame:
    line = QFrame(parent)
    line.setObjectName("TableRule")
    line.setFixedHeight(1)
    return line


def _make_paragraph(text: str, parent: QWidget, muted: bool = False) -> QLabel:
    lbl = QLabel(f"<p style='line-height: 140%; margin: 0;'>{text}</p>", parent)
    lbl.setWordWrap(True)
    lbl.setTextFormat(Qt.TextFormat.RichText)
    lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    color = GREY["links"] if muted else GREY["text"]
    size = "13.5px" if muted else "14px"
    lbl.setStyleSheet(f"font-size: {size}; color: {color}; background: transparent;")
    return lbl


def _make_bullet_list(items: list[tuple[str, str]], parent: QWidget) -> QWidget:
    wrap = QWidget(parent)
    wrap.setStyleSheet("background: transparent;")
    lay = QVBoxLayout(wrap)
    lay.setContentsMargins(2, 0, 0, 0)
    lay.setSpacing(6)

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

        html = f"<b>{lead}</b> — {body}" if lead else body
        row.addWidget(_make_paragraph(html, wrap), 1)
        lay.addLayout(row)

    return wrap


def _make_kv_table(
    rows: list[tuple[str, str]],
    parent: QWidget,
    left_stretch: int = 1,
    right_stretch: int = 3,
) -> QFrame:
    card = QFrame(parent)
    card.setStyleSheet(
        f"QFrame {{ background-color: #FFFFFF; border: 1px solid {GREY['interactive3']}; border-radius: 8px; }}"
    )
    grid = QGridLayout(card)
    grid.setContentsMargins(14, 10, 14, 10)
    grid.setHorizontalSpacing(16)
    grid.setVerticalSpacing(8)

    grid_row = 0
    for idx, (key_txt, val_txt) in enumerate(rows):
        if idx > 0:
            grid.addWidget(_h_rule(card), grid_row, 0, 1, 2)
            grid_row += 1

        k_lbl = QLabel(key_txt, card)
        k_lbl.setWordWrap(True)
        k_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        k_lbl.setStyleSheet(
            f"font-size: 13.5px; font-weight: 600; color: {TEAL['text']}; "
            "background: transparent; border: none;"
        )
        v_lbl = _make_paragraph(val_txt, card)
        v_lbl.setStyleSheet(
            f"font-size: 13.5px; color: {GREY['text']}; background: transparent; border: none;"
        )
        grid.addWidget(k_lbl, grid_row, 0, Qt.AlignmentFlag.AlignTop)
        grid.addWidget(v_lbl, grid_row, 1, Qt.AlignmentFlag.AlignTop)
        grid_row += 1

    grid.setColumnStretch(0, left_stretch)
    grid.setColumnStretch(1, right_stretch)
    return card


class HelpPage(QWidget):
    """Сторінка довідки з короткими інструкціями у 2 вкладках."""

    def __init__(self, assets_dir: Path, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.assets_dir = assets_dir
        self._tab_btns: dict[str, QPushButton] = {}

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        card = QFrame(self)
        card.setObjectName("ContentCard")
        card_lay = QVBoxLayout(card)
        card_lay.setContentsMargins(0, 0, 0, 10)
        card_lay.setSpacing(0)

        header = QFrame(card)
        header.setObjectName("PanelHeader")
        header.setFixedHeight(58)
        h_lay = QHBoxLayout(header)
        h_lay.setContentsMargins(16, 10, 16, 10)
        h_lay.setSpacing(8)

        tabs_spec = [
            ("modes", "Режими та позначки"),
            ("params", "Параметри та файли"),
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
        self._stack.addWidget(self._wrap_scroll(self._build_modes_tab()))
        self._stack.addWidget(self._wrap_scroll(self._build_params_tab()))
        card_lay.addWidget(self._stack, 1)

        root.addWidget(card)
        self._set_tab("modes")

    def _wrap_scroll(self, content: QWidget) -> QScrollArea:
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(content)
        return scroll

    def _set_tab(self, key: str) -> None:
        index_map = {"modes": 0, "params": 1}
        if key not in index_map:
            return
        self._stack.setCurrentIndex(index_map[key])

        for tab_key, btn in self._tab_btns.items():
            btn.setProperty("active", tab_key == key)
            btn.style().unpolish(btn)
            btn.style().polish(btn)

    def _make_tab_container(self, title_text: str, subtitle_text: str) -> tuple[QWidget, QVBoxLayout]:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(28, 22, 28, 24)
        lay.setSpacing(14)

        title = QLabel(title_text, page)
        title.setObjectName("PageTitle")
        title.setWordWrap(True)
        lay.addWidget(title)

        lay.addWidget(_make_paragraph(subtitle_text, page, muted=True))
        return page, lay

    def _add_section_title(self, lay: QVBoxLayout, text: str, parent: QWidget) -> None:
        lbl = QLabel(text, parent)
        lbl.setObjectName("SectionTitle")
        lay.addWidget(lbl)

    # ------------------------------------------------------------------
    # Вкладка 1: Режими та позначки
    # ------------------------------------------------------------------
    def _build_modes_tab(self) -> QWidget:
        page, lay = self._make_tab_container(
            "Режими роботи та позначки",
            'Коли відкривати "Розрахунок", а коли — "Дослідження", і що означають символи в таблицях.',
        )

        self._add_section_title(lay, 'Вкладка "Розрахунок" — один детальний запуск', page)
        lay.addWidget(
            _make_kv_table(
                [
                    (
                        "Оптимізація",
                        "Шукає коефіцієнти гармонік z і параметри пасивних приводів (c, θ, k) для мінімальної енергії.",
                    ),
                    (
                        "Прямий розрахунок",
                        "Миттєво рахує енергію, графіки й кінограми для заданих z і приводів без оптимізації.",
                    ),
                    (
                        '"Підставити у форму"',
                        "Переносить знайдені z і приводи у форму в режим прямого розрахунку — зручно змінити масу m "
                        "або тривалості фаз і перевірити поведінку траєкторії.",
                    ),
                ],
                page,
            )
        )

        self._add_section_title(lay, 'Вкладка "Дослідження" — автоматичні серії', page)
        lay.addWidget(
            _make_kv_table(
                [
                    (
                        "Серія за n",
                        "Запускає кілька значень n підряд і показує, де економія енергії виходить на плато.",
                    ),
                    (
                        "Методи",
                        "Порівнює Розенброка, Хука-Дживса і Пауелла на одній задачі (таблиця + криві збіжності).",
                    ),
                    (
                        "Набори кутів",
                        "Запускає список крайових кутів і порівнює результат із нижньою межею |ΔV|.",
                    ),
                ],
                page,
            )
        )
        lay.addWidget(
            _make_paragraph(
                'Порада: подвійний клік по рядку в будь-якій таблиці "Досліджень" відкриває цей запуск '
                'у "Розрахунку" з усіма графіками й кінограмами.',
                page,
                muted=True,
            )
        )

        self._add_section_title(lay, "Позначки та елементи інтерфейсу", page)
        lay.addWidget(
            _make_bullet_list(
                [
                    ("★", "найкращий результат за енергією в таблиці."),
                    ("◆", 'точка насичення в "Серії за n" (далі збільшення n майже не дає економії).'),
                    ("*", "метод досяг ліміту ітерацій max_iter до виконання критерію точності."),
                    (
                        "|ΔV|",
                        "мінімальна можлива енергія без пружин; із пасивними приводами можливе E* &lt; |ΔV|.",
                    ),
                    (
                        "Одиниці кутів (град (°) / рад)",
                        "перемикач унизу лівої панелі одразу конвертує кути у всіх полях, таблицях і графіках.",
                    ),
                    (
                        "Помаранчевий банер",
                        "з'являється після зміни параметрів у формі та нагадує, що результати праворуч застаріли.",
                    ),
                    (
                        'Кнопка "Зупинити"',
                        "перериває довгий розрахунок у вікні прогресу без зависання програми.",
                    ),
                ],
                page,
            )
        )

        lay.addStretch(1)
        return page

    # ------------------------------------------------------------------
    # Вкладка 2: Параметри та файли
    # ------------------------------------------------------------------
    def _build_params_tab(self) -> QWidget:
        page, lay = self._make_tab_container(
            "Параметри та файли",
            "Основні налаштування, сценарії, імпорт та експорт.",
        )

        self._add_section_title(lay, "Основні налаштування", page)
        lay.addWidget(
            _make_kv_table(
                [
                    (
                        "Кількість гармонік n",
                        "Задає гнучкість траєкторії. Зазвичай достатньо n = 3…6 "
                        "(у прямому розрахунку допускається n = 0 — чистий поліном).",
                    ),
                    (
                        "Warm Start (1 → n)",
                        "Передає розв'язок із попереднього n як старт для наступного; допомагає при великих n.",
                    ),
                    (
                        "Пасивні приводи",
                        "<b>Вимкнений перемикач</b> — приводу в шарнірі немає (момент = 0), навіть якщо в полях "
                        "залишилися числа. <b>Увімкнений перемикач</b> — привід діє: галочка біля c, θ, k дозволяє "
                        "оптимізувати параметр, знята — фіксує введене значення.",
                    ),
                    (
                        "Методи оптимізації",
                        "<b>Розенброка</b> — універсальний базовий; <b>Хука-Дживса</b> — швидкі кроки "
                        "(інколи потребує більше max_iter); <b>Пауелла</b> — точний, але повільніший.",
                    ),
                    (
                        "Масштабування гармонік",
                        "Задає ваговий множник для коефіцієнтів Фур'є a<sub>k</sub>, b<sub>k</sub> під час пошуку: "
                        "<b>Вимкнено (1)</b> — однакова вага всіх гармонік; <b>1/k</b> — помірне зменшення ваги вищих гармонік; "
                        "<b>1/k²</b> — компенсує множник (kω)² у прискореннях і покращує збіжність при великих n "
                        "(особливо без Warm Start та з приводами).",
                    ),
                    (
                        "Мультистарт",
                        "Запускає додаткові випадкові старти для виходу з локальних мінімумів. "
                        "Задайте seed, щоб отримувати однаковий результат при повторному запуску.",
                    ),
                    (
                        "Обмеження на рух",
                        "Необов'язкові межі кутів, швидкостей і моментів. Під час оптимізації враховуються "
                        "через штрафи; якщо в результаті межу все ж перевищено — виводиться попередження.",
                    ),
                ],
                page,
            )
        )

        self._add_section_title(lay, "Сценарії, імпорт та експорт", page)
        lay.addWidget(
            _make_kv_table(
                [
                    (
                        "Сценарії",
                        "Зберігають вхідні параметри в локальній базі, щоб швидко заповнювати форму одним кліком.",
                    ),
                    ("TXT / CSV", "Текстовий звіт або таблиця даних (траєкторії / зведення) для Excel чи Python."),
                    ("PNG", 'Окремий графік кнопкою "Зберегти графік" на картці або всі графіки одразу через експорт.'),
                    (
                        "JSON",
                        "Збереження й імпорт задачі. Якщо файл містить знайдений розв'язок, програма "
                        'запропонує завантажити лише умови або підставити z і приводи в "Прямий розрахунок".',
                    ),
                ],
                page,
            )
        )

        lay.addStretch(1)
        return page
    