"""Збереження та керування маніпуляторами в локальній базі даних SQLite3."""

from contextlib import contextmanager
from dataclasses import dataclass
import json
from pathlib import Path
import sqlite3
from typing import Any, Optional, Union

from models import ManipulatorParams, PassiveDrive, PassiveDriveSetup


@dataclass
class ManipulatorRecord:
    """Повний запис маніпулятора з БД (геометрія + допустимі межі пасивних приводів)."""

    id: int
    name: str
    link_1_length: float
    link_2_length: float
    diameter_outer: float
    diameter_inner: float
    material_density: float
    c1_min: float
    c1_max: float
    theta1_min: float  # рад
    theta1_max: float  # рад
    k1_min: float
    k1_max: float
    c2_min: float
    c2_max: float
    theta2_min: float  # рад
    theta2_max: float  # рад
    k2_min: float
    k2_max: float
    created_at: str = ""

    def to_manipulator_params(self):
        return ManipulatorParams(
            link_1_length=self.link_1_length,
            link_2_length=self.link_2_length,
            diameter_outer=self.diameter_outer,
            diameter_inner=self.diameter_inner,
            material_density=self.material_density,
            name=self.name,
        )

    def make_drive_setup(self, joint_index, initial_drive, optimize_c=True,
                         optimize_theta=True, optimize_k=True):
        """Формує PassiveDriveSetup для шарніра 1 або 2 із межами цього маніпулятора."""
        if joint_index == 1:
            return PassiveDriveSetup(
                initial=initial_drive,
                c_bounds=(self.c1_min, self.c1_max),
                theta_bounds=(self.theta1_min, self.theta1_max),
                k_bounds=(self.k1_min, self.k1_max),
                optimize_c=optimize_c,
                optimize_theta=optimize_theta,
                optimize_k=optimize_k,
            )
        return PassiveDriveSetup(
            initial=initial_drive,
            c_bounds=(self.c2_min, self.c2_max),
            theta_bounds=(self.theta2_min, self.theta2_max),
            k_bounds=(self.k2_min, self.k2_max),
            optimize_c=optimize_c,
            optimize_theta=optimize_theta,
            optimize_k=optimize_k,
        )

    def default_drive_values(self, joint_index):
        """Середина допустимих меж як стартове значення за замовчуванням."""
        if joint_index == 1:
            return PassiveDrive(
                c=(self.c1_min + self.c1_max) / 2.0,
                theta=(self.theta1_min + self.theta1_max) / 2.0,
                k=(self.k1_min + self.k1_max) / 2.0,
            )
        return PassiveDrive(
            c=(self.c2_min + self.c2_max) / 2.0,
            theta=(self.theta2_min + self.theta2_max) / 2.0,
            k=(self.k2_min + self.k2_max) / 2.0,
        )


@dataclass
class PresetRecord:
    """Збережена заготовка сценарію оптимізації."""

    id: Optional[int]
    name: str
    config: dict[str, Any]
    created_at: str = ""


DEFAULT_PRESETS: list[tuple[str, dict[str, Any]]] = [
    (
        "Приклад: цикл із приводами",
        {
            "mode": "cycle",
            "angles_deg": {"alpha_1_start": -45.0, "alpha_1_end": 45.0, "alpha_2_start": 0.0, "alpha_2_end": 60.0},
            "T_1": 4.0,
            "T_2": 2.0,
            "payload_mass": 4.0,
            "n_harmonics": 3,
            "use_drive_1": True,
            "use_drive_2": True,
            "use_drive_midpoints": True,
            "compare_without_drives": True,
            "num_points": 200,
            "max_iter": 200,
            "tol": 1e-4,
            "restarts": 0,
            "start_scale": 0.1,
        },
    ),
    (
        "Приклад: фаза 1 (мультистарт)",
        {
            "mode": "phase1",
            "angles_deg": {"alpha_1_start": -45.0, "alpha_1_end": 45.0, "alpha_2_start": 0.0, "alpha_2_end": 100.0},
            "T_1": 4.0,
            "T_2": 2.0,
            "payload_mass": 4.0,
            "n_harmonics": 3,
            "use_drive_1": False,
            "use_drive_2": False,
            "compare_without_drives": False,
            "num_points": 200,
            "max_iter": 200,
            "tol": 1e-4,
            "restarts": 3,
            "seed": 42,
            "start_scale": 0.1,
        },
    ),
]


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS manipulators (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    link_1_length REAL NOT NULL,
    link_2_length REAL NOT NULL,
    diameter_outer REAL NOT NULL,
    diameter_inner REAL NOT NULL,
    material_density REAL NOT NULL,
    c1_min REAL NOT NULL,
    c1_max REAL NOT NULL,
    theta1_min REAL NOT NULL,
    theta1_max REAL NOT NULL,
    k1_min REAL NOT NULL,
    k1_max REAL NOT NULL,
    c2_min REAL NOT NULL,
    c2_max REAL NOT NULL,
    theta2_min REAL NOT NULL,
    theta2_max REAL NOT NULL,
    k2_min REAL NOT NULL,
    k2_max REAL NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS app_settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS presets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    config_json TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
"""


def validate_manipulator_data(data):
    """Перевіряє коректність параметрів нового маніпулятора перед збереженням."""
    name = str(data.get("name", "")).strip()
    if not name:
        raise ValueError("Вкажіть назву маніпулятора.")

    # Перевірка геометрії та матеріалу через модель ядра
    ManipulatorParams(
        link_1_length=float(data["link_1_length"]),
        link_2_length=float(data["link_2_length"]),
        diameter_outer=float(data["diameter_outer"]),
        diameter_inner=float(data["diameter_inner"]),
        material_density=float(data["material_density"]),
        name=name,
    )

    bounds_checks = [
        ("c₁", data["c1_min"], data["c1_max"], True),
        ("θ₁", data["theta1_min"], data["theta1_max"], False),
        ("k₁", data["k1_min"], data["k1_max"], True),
        ("c₂", data["c2_min"], data["c2_max"], True),
        ("θ₂", data["theta2_min"], data["theta2_max"], False),
        ("k₂", data["k2_min"], data["k2_max"], True),
    ]
    for label, lo, hi, non_negative in bounds_checks:
        lo_f, hi_f = float(lo), float(hi)
        if non_negative and lo_f < 0:
            raise ValueError(f"Мінімум для {label} має бути невід'ємним.")
        if lo_f > hi_f:
            raise ValueError(f"Для {label} мінімум ({lo_f}) не може перевищувати максимум ({hi_f}).")


class ManipulatorDatabase:
    """Клас доступу до SQLite3-бази маніпуляторів."""

    def __init__(self, db_path: Union[str, Path] = "linklab.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self):
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)
        self._seed_default_presets()

    def _seed_default_presets(self) -> None:
        if self.get_setting("default_presets_seeded", "") == "1":
            return
        with self._connect() as conn:
            for name, cfg in DEFAULT_PRESETS:
                conn.execute(
                    "INSERT OR IGNORE INTO presets (name, config_json) VALUES (?, ?)",
                    (name, json.dumps(cfg, ensure_ascii=False)),
                )
        self.set_setting("default_presets_seeded", "1")

    def _row_to_record(self, row):
        return ManipulatorRecord(
            id=int(row["id"]),
            name=str(row["name"]),
            link_1_length=float(row["link_1_length"]),
            link_2_length=float(row["link_2_length"]),
            diameter_outer=float(row["diameter_outer"]),
            diameter_inner=float(row["diameter_inner"]),
            material_density=float(row["material_density"]),
            c1_min=float(row["c1_min"]),
            c1_max=float(row["c1_max"]),
            theta1_min=float(row["theta1_min"]),
            theta1_max=float(row["theta1_max"]),
            k1_min=float(row["k1_min"]),
            k1_max=float(row["k1_max"]),
            c2_min=float(row["c2_min"]),
            c2_max=float(row["c2_max"]),
            theta2_min=float(row["theta2_min"]),
            theta2_max=float(row["theta2_max"]),
            k2_min=float(row["k2_min"]),
            k2_max=float(row["k2_max"]),
            created_at=str(row["created_at"]),
        )

    def list_all(self, search_query=""):
        """Повертає список маніпуляторів (опціонально відфільтрований за назвою)."""
        query = search_query.strip()
        with self._connect() as conn:
            if query:
                rows = conn.execute(
                    "SELECT * FROM manipulators WHERE LOWER(name) LIKE LOWER(?) ORDER BY id ASC",
                    (f"%{query}%",),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM manipulators ORDER BY id ASC"
                ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def get_by_id(self, record_id):
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM manipulators WHERE id = ?", (int(record_id),)
            ).fetchone()
        return self._row_to_record(row) if row is not None else None

    def name_exists(self, name):
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM manipulators WHERE LOWER(name) = LOWER(?)",
                (name.strip(),),
            ).fetchone()
        return row is not None

    def suggest_copy_name(self, base_name):
        """Генерує вільну назву для копії (наприклад, 'Model (копія)' або 'Model (копія 2)')."""
        candidate = f"{base_name} (копія)"
        if not self.name_exists(candidate):
            return candidate
        idx = 2
        while self.name_exists(f"{base_name} (копія {idx})"):
            idx += 1
        return f"{base_name} (копія {idx})"

    def create(self, data):
        """Валідує та зберігає новий маніпулятор; повертає створений ManipulatorRecord."""
        validate_manipulator_data(data)
        name = str(data["name"]).strip()
        if self.name_exists(name):
            raise ValueError(f"Маніпулятор із назвою \"{name}\" уже існує.")

        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO manipulators (
                    name, link_1_length, link_2_length, diameter_outer, diameter_inner,
                    material_density, c1_min, c1_max, theta1_min, theta1_max, k1_min, k1_max,
                    c2_min, c2_max, theta2_min, theta2_max, k2_min, k2_max
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    name,
                    float(data["link_1_length"]),
                    float(data["link_2_length"]),
                    float(data["diameter_outer"]),
                    float(data["diameter_inner"]),
                    float(data["material_density"]),
                    float(data["c1_min"]),
                    float(data["c1_max"]),
                    float(data["theta1_min"]),
                    float(data["theta1_max"]),
                    float(data["k1_min"]),
                    float(data["k1_max"]),
                    float(data["c2_min"]),
                    float(data["c2_max"]),
                    float(data["theta2_min"]),
                    float(data["theta2_max"]),
                    float(data["k2_min"]),
                    float(data["k2_max"]),
                ),
            )
            new_id = cursor.lastrowid
        created = self.get_by_id(new_id)
        if created is None:
            raise RuntimeError("Не вдалося прочитати щойно створений маніпулятор із БД.")
        return created

    def delete(self, record_id):
        with self._connect() as conn:
            conn.execute("DELETE FROM manipulators WHERE id = ?", (int(record_id),))
            
    
    def get_setting(self, key: str, default: str = "") -> str:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT value FROM app_settings WHERE key = ?",
                (str(key),),
            ).fetchone()
        return str(row["value"]) if row is not None else default

    def set_setting(self, key: str, value: str) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO app_settings (key, value) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (str(key), str(value)),
            )
    
    def _row_to_preset(self, row) -> PresetRecord:
        try:
            cfg = json.loads(str(row["config_json"]))
            if not isinstance(cfg, dict):
                cfg = {}
        except Exception:
            cfg = {}
        return PresetRecord(
            id=int(row["id"]),
            name=str(row["name"]),
            config=cfg,
            created_at=str(row["created_at"]),
        )

    def list_presets(self) -> list[PresetRecord]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM presets ORDER BY id DESC").fetchall()
        return [self._row_to_preset(r) for r in rows]

    def get_preset_by_id(self, preset_id: int) -> Optional[PresetRecord]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM presets WHERE id = ?",
                (int(preset_id),),
            ).fetchone()
        return self._row_to_preset(row) if row is not None else None

    def find_preset_by_name(self, name: str) -> Optional[PresetRecord]:
        clean = name.strip().lower()
        if not clean:
            return None
        for item in self.list_presets():
            if item.name.strip().lower() == clean:
                return item
        return None

    def save_preset(self, name: str, config: dict[str, Any], overwrite: bool = False) -> PresetRecord:
        clean = name.strip()
        if not clean:
            raise ValueError("Вкажіть назву сценарію.")
        payload_json = json.dumps(config, ensure_ascii=False)
        existing = self.find_preset_by_name(clean)
        if existing is not None and existing.id is not None:
            if not overwrite:
                raise ValueError(f'Сценарій із назвою "{clean}" уже існує.')
            with self._connect() as conn:
                conn.execute(
                    "UPDATE presets SET name = ?, config_json = ? WHERE id = ?",
                    (clean, payload_json, existing.id),
                )
            updated = self.get_preset_by_id(existing.id)
            if updated is None:
                raise RuntimeError("Не вдалося прочитати оновлений сценарій із БД.")
            return updated

        with self._connect() as conn:
            cursor = conn.execute(
                "INSERT INTO presets (name, config_json) VALUES (?, ?)",
                (clean, payload_json),
            )
            new_id = cursor.lastrowid
        if new_id is None:
            raise RuntimeError("Не вдалося отримати ID нового сценарію.")
        created = self.get_preset_by_id(int(new_id))
        if created is None:
            raise RuntimeError("Не вдалося прочитати збережений сценарій із БД.")
        return created

    def delete_preset(self, preset_id: int) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM presets WHERE id = ?", (int(preset_id),))
            