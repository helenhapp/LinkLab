"""Фоновий потік QThread для запуску оптимізації без зависання інтерфейсу."""

from dataclasses import dataclass, replace
import threading
import copy
import time
import traceback
from typing import Optional, Callable

from PySide6.QtCore import QObject, QThread, Signal

from dynamics import RunDiagnostics, compute_diagnostics, compute_potential_energy_bounds
from models import BoundaryAngles, ExperimentResult, ExperimentSetup, OperationConfig, PhaseHarmonics
from optimization import OptimizerOptions, build_baseline_result, optimize_operation
from rosenbrock import OptimizationCancelled
from storage.database import ManipulatorRecord


@dataclass
class OptimizationRunPayload:
    """Повний пакет даних одного завершеного запуску (для вкладок, графіків і експорту)."""

    manipulator_record: ManipulatorRecord
    setup: ExperimentSetup
    n_harmonics: int
    options: OptimizerOptions
    method_name: str
    baseline: ExperimentResult
    result: ExperimentResult
    diag_before: RunDiagnostics
    diag_after: RunDiagnostics
    start_harmonics_override: Optional[list[PhaseHarmonics]] = None
    active_only_result: Optional[ExperimentResult] = None
    diag_active_only: Optional[RunDiagnostics] = None
    warm_start: bool = False


class OptimizationWorker(QThread):
    """Виконує базовий розрахунок, оптимізацію (і за бажання порівняння без приводів) у фоні."""

    completed = Signal(object)  # OptimizationRunPayload
    progress = Signal(str)      # рядок поточного статусу для ProgressDialog
    cancelled = Signal()
    failed = Signal(str)

    def __init__(
        self,
        manipulator_record: ManipulatorRecord,
        setup: ExperimentSetup,
        n_harmonics: int,
        options: OptimizerOptions,
        method_name: str = "Метод Розенброка",
        start_harmonics_override: Optional[list[PhaseHarmonics]] = None,
        compare_without_drives: bool = False,
        warm_start: bool = False,
        parent: Optional[QObject] = None,
    ):
        super().__init__(parent)
        self._manipulator_record = manipulator_record
        self._setup = setup
        self._n_harmonics = n_harmonics
        self._options = options
        self._method_name = method_name
        self._start_harmonics_override = start_harmonics_override
        self._compare_without_drives = compare_without_drives and setup.has_drives()
        self._warm_start = bool(warm_start) and n_harmonics > 1 and start_harmonics_override is None
        self._stop_event = threading.Event()
        self._yield_counter = 0
        self._last_yield_ts = time.monotonic()
        self._options.should_stop = self._check_stop

    def request_stop(self) -> None:
        self._stop_event.set()
    
    def _check_stop(self) -> bool:
        if self._stop_event.is_set():
            return True
        self._yield_counter += 1
        if self._yield_counter >= 32:
            self._yield_counter = 0
            now = time.monotonic()
            if now - self._last_yield_ts >= 0.035:
                self._last_yield_ts = now
                time.sleep(0.0015)
        return self._stop_event.is_set()

    def run(self) -> None:
        def make_progress_cb(stage_prefix: str):
            best_e: list[Optional[float]] = [None]

            def _cb(idx: int, total: int, energy: Optional[float]) -> None:
                if total <= 1 or (energy is not None and idx >= total):
                    return
                if energy is not None:
                    if best_e[0] is None or energy < best_e[0]:
                        best_e[0] = energy
                parts: list[str] = []
                if stage_prefix:
                    parts.append(stage_prefix)
                parts.append(f"старт {idx}/{total}")
                if best_e[0] is not None:
                    parts.append(f"мін. енергія: {best_e[0]:.2f} Дж")
                self.progress.emit(" · ".join(parts))

            return _cb

        try:
            if self._stop_event.is_set():
                self.cancelled.emit()
                return
            phases = self._setup.get_phases()
            baseline = build_baseline_result(self._setup)
            if self._stop_event.is_set():
                self.cancelled.emit()
                return

            def run_stage(target_setup: ExperimentSetup, stage_prefix: str) -> Optional[ExperimentResult]:
                if not self._warm_start:
                    if stage_prefix:
                        self.progress.emit(stage_prefix)
                    self._options.on_progress = make_progress_cb(stage_prefix)
                    res = optimize_operation(
                        target_setup,
                        n_harmonics=self._n_harmonics,
                        options=self._options,
                        start_harmonics_override=self._start_harmonics_override,
                    )
                    if self._stop_event.is_set():
                        return None
                    return res

                t_stage = time.perf_counter()
                prev_res: Optional[ExperimentResult] = None
                total_iters = 0
                total_warm_iters = 0
                total_evals = 0
                for k in range(1, self._n_harmonics + 1):
                    if self._stop_event.is_set():
                        return None
                    step_tag = f"Warm Start: n = {k} ({k}/{self._n_harmonics})"
                    full_prefix = f"{stage_prefix} · {step_tag}" if stage_prefix else step_tag
                    self.progress.emit(full_prefix)
                    self._options.on_progress = make_progress_cb(full_prefix)
                    step_res = optimize_operation(
                        target_setup,
                        n_harmonics=k,
                        initial_guess=prev_res,
                        options=self._options,
                    )
                    if self._stop_event.is_set():
                        return None
                    total_iters += step_res.iterations
                    total_warm_iters += step_res.warm_iterations
                    total_evals += step_res.func_evals
                    prev_res = step_res

                assert prev_res is not None
                return ExperimentResult(
                    initial_energy=prev_res.initial_energy,
                    optimal_energy=prev_res.optimal_energy,
                    phase_energies=prev_res.phase_energies,
                    harmonics=prev_res.harmonics,
                    drive_1=prev_res.drive_1,
                    drive_2=prev_res.drive_2,
                    iterations=total_iters,
                    func_evals=total_evals,
                    elapsed_time=time.perf_counter() - t_stage,
                    starts=prev_res.starts,
                    best_start=prev_res.best_start,
                    converged=prev_res.converged,
                    start_energies=prev_res.start_energies,
                    warm_iterations=total_warm_iters,
                )

            active_only_result: Optional[ExperimentResult] = None
            diag_active_only: Optional[RunDiagnostics] = None
            if self._compare_without_drives:
                setup_no_drives = self._setup.without_drives()
                active_only_result = run_stage(setup_no_drives, "Етап 1/2 (без приводів)")
                if active_only_result is None or self._stop_event.is_set():
                    self.cancelled.emit()
                    return
                diag_active_only = compute_diagnostics(
                    setup_no_drives.manipulator,
                    phases,
                    active_only_result,
                    g=setup_no_drives.get_g(),
                    num_points=setup_no_drives.num_points,
                )

            main_prefix = "Етап 2/2 (з приводами)" if self._compare_without_drives else ""
            result = run_stage(self._setup, main_prefix)
            if result is None or self._stop_event.is_set():
                self.cancelled.emit()
                return

            diag_before = compute_diagnostics(
                self._setup.manipulator,
                phases,
                baseline,
                g=self._setup.get_g(),
                num_points=self._setup.num_points,
            )
            diag_after = compute_diagnostics(
                self._setup.manipulator,
                phases,
                result,
                g=self._setup.get_g(),
                num_points=self._setup.num_points,
            )

            payload = OptimizationRunPayload(
                manipulator_record=self._manipulator_record,
                setup=self._setup,
                n_harmonics=self._n_harmonics,
                options=self._options,
                method_name=self._method_name,
                baseline=baseline,
                result=result,
                diag_before=diag_before,
                diag_after=diag_after,
                start_harmonics_override=self._start_harmonics_override,
                active_only_result=active_only_result,
                diag_active_only=diag_active_only,
                warm_start=self._warm_start,
            )
            self.completed.emit(payload)
        except OptimizationCancelled:
            self.cancelled.emit()
        except Exception as exc: 
            traceback.print_exc()
            self.failed.emit(str(exc))
        finally:
            self._options.on_progress = None


@dataclass
class SeriesNRunPayload:
    """Повний пакет даних серійної оптимізації для кількох значень n."""

    manipulator_record: ManipulatorRecord
    setup: ExperimentSetup
    n_values: list[int]
    warm_start: bool
    options: OptimizerOptions
    method_name: str
    baseline: ExperimentResult
    runs: list[OptimizationRunPayload]
    total_elapsed_time: float


class SeriesNWorker(QThread):
    """Послідовно виконує оптимізацію для серії значень n (із опціональним Warm Start)."""

    completed = Signal(object)  # SeriesNRunPayload
    progress = Signal(str)
    cancelled = Signal()
    failed = Signal(str)

    def __init__(
        self,
        manipulator_record: ManipulatorRecord,
        setup: ExperimentSetup,
        n_values: list[int],
        warm_start: bool,
        options: OptimizerOptions,
        method_name: str = "Метод Розенброка",
        compare_without_drives: bool = False,
        parent: Optional[QObject] = None,
    ):
        super().__init__(parent)
        self._manipulator_record = manipulator_record
        self._setup = setup
        self._n_values = list(n_values)
        self._warm_start = bool(warm_start)
        self._options = options
        self._method_name = method_name
        self._compare_without_drives = compare_without_drives and setup.has_drives()
        self._stop_event = threading.Event()
        self._yield_counter = 0
        self._last_yield_ts = time.monotonic()
        self._options.should_stop = self._check_stop

    def request_stop(self) -> None:
        self._stop_event.set()

    def _check_stop(self) -> bool:
        if self._stop_event.is_set():
            return True
        self._yield_counter += 1
        if self._yield_counter >= 32:
            self._yield_counter = 0
            now = time.monotonic()
            if now - self._last_yield_ts >= 0.035:
                self._last_yield_ts = now
                time.sleep(0.0015)
        return self._stop_event.is_set()

    def run(self) -> None:
        t0 = time.perf_counter()

        def make_progress_cb(stage_prefix: str):
            best_e: list[Optional[float]] = [None]

            def _cb(idx: int, total: int, energy: Optional[float]) -> None:
                if total <= 1 or (energy is not None and idx >= total):
                    return
                if energy is not None:
                    if best_e[0] is None or energy < best_e[0]:
                        best_e[0] = energy
                parts = [stage_prefix, f"старт {idx}/{total}"]
                if best_e[0] is not None:
                    parts.append(f"мін. енергія: {best_e[0]:.2f} Дж")
                self.progress.emit(" · ".join(parts))

            return _cb

        try:
            if self._stop_event.is_set():
                self.cancelled.emit()
                return

            phases = self._setup.get_phases()
            baseline = build_baseline_result(self._setup)
            diag_before = compute_diagnostics(
                self._setup.manipulator,
                phases,
                baseline,
                g=self._setup.get_g(),
                num_points=self._setup.num_points,
            )

            runs: list[OptimizationRunPayload] = []
            prev_result: Optional[ExperimentResult] = None
            prev_active_only: Optional[ExperimentResult] = None
            total_n = len(self._n_values)

            for step_idx, n_val in enumerate(self._n_values, start=1):
                if self._stop_event.is_set():
                    self.cancelled.emit()
                    return

                n_tag = f"n = {n_val} ({step_idx}/{total_n})"
                active_only_result: Optional[ExperimentResult] = None
                diag_active_only: Optional[RunDiagnostics] = None

                if self._compare_without_drives:
                    prefix = f"{n_tag} · без приводів"
                    self.progress.emit(prefix)
                    self._options.on_progress = make_progress_cb(prefix)
                    setup_no_drives = self._setup.without_drives()
                    active_only_result = optimize_operation(
                        setup_no_drives,
                        n_harmonics=n_val,
                        initial_guess=prev_active_only if self._warm_start else None,
                        options=self._options,
                    )
                    if self._stop_event.is_set():
                        self.cancelled.emit()
                        return
                    diag_active_only = compute_diagnostics(
                        setup_no_drives.manipulator,
                        phases,
                        active_only_result,
                        g=setup_no_drives.get_g(),
                        num_points=setup_no_drives.num_points,
                    )

                prefix_main = f"{n_tag} · з приводами" if self._compare_without_drives else n_tag
                self.progress.emit(prefix_main)
                self._options.on_progress = make_progress_cb(prefix_main)

                result = optimize_operation(
                    self._setup,
                    n_harmonics=n_val,
                    initial_guess=prev_result if self._warm_start else None,
                    options=self._options,
                )
                if self._stop_event.is_set():
                    self.cancelled.emit()
                    return

                diag_after = compute_diagnostics(
                    self._setup.manipulator,
                    phases,
                    result,
                    g=self._setup.get_g(),
                    num_points=self._setup.num_points,
                )

                runs.append(
                    OptimizationRunPayload(
                        manipulator_record=self._manipulator_record,
                        setup=self._setup,
                        n_harmonics=n_val,
                        options=self._options,
                        method_name=self._method_name,
                        baseline=baseline,
                        result=result,
                        diag_before=diag_before,
                        diag_after=diag_after,
                        active_only_result=active_only_result,
                        diag_active_only=diag_active_only,
                        warm_start=self._warm_start and step_idx > 1,
                    )
                )
                prev_result = result
                prev_active_only = active_only_result

            series_payload = SeriesNRunPayload(
                manipulator_record=self._manipulator_record,
                setup=self._setup,
                n_values=self._n_values,
                warm_start=self._warm_start,
                options=self._options,
                method_name=self._method_name,
                baseline=baseline,
                runs=runs,
                total_elapsed_time=time.perf_counter() - t0,
            )
            self.completed.emit(series_payload)
        except OptimizationCancelled:
            self.cancelled.emit()
        except Exception as exc:
            traceback.print_exc()
            self.failed.emit(str(exc))
        finally:
            self._options.on_progress = None

@dataclass
class MethodsComparePayload:
    """Результат порівняння кількох методів оптимізації на одній задачі."""

    manipulator_record: ManipulatorRecord
    setup: ExperimentSetup
    n_harmonics: int
    warm_start: bool
    options: OptimizerOptions
    baseline: ExperimentResult
    runs: list[OptimizationRunPayload]
    total_elapsed_time: float


class MethodsCompareWorker(QThread):
    """Запускає обрані методи оптимізації (Розенброк, Хук–Дживс, Пауелл) на одній задачі."""

    completed = Signal(object)  # MethodsComparePayload
    failed = Signal(str)
    cancelled = Signal()
    progress = Signal(str)

    def __init__(
        self,
        manipulator_record: ManipulatorRecord,
        setup: ExperimentSetup,
        n_harmonics: int,
        methods: list[tuple[str, str]],  # [(method_key, method_display_name), ...]
        options: OptimizerOptions,
        warm_start: bool = False,
        parent: Optional[QObject] = None,
    ):
        super().__init__(parent)
        self._manipulator_record = manipulator_record
        self._setup = setup
        self._n_harmonics = max(1, int(n_harmonics))
        self._methods = list(methods)
        
        self._options = copy.copy(options)
        self._warm_start = bool(warm_start)
        self._stop_event = threading.Event()
        self._yield_counter = 0
        self._last_yield_ts = time.monotonic()
        self._options.should_stop = self._check_stop

    def request_stop(self) -> None:
        self._stop_event.set()

    def _check_stop(self) -> bool:
        if self._stop_event.is_set():
            return True
        self._yield_counter += 1
        if self._yield_counter >= 32:
            self._yield_counter = 0
            now = time.monotonic()
            if now - self._last_yield_ts >= 0.035:
                self._last_yield_ts = now
                time.sleep(0.0015)
        return self._stop_event.is_set()

    def run(self) -> None:
        t0 = time.perf_counter()

        def make_progress_cb(stage_prefix: str):
            best_e: list[Optional[float]] = [None]

            def _cb(idx: int, total: int, energy: Optional[float]) -> None:
                if total <= 1 or (energy is not None and idx >= total):
                    return
                if energy is not None:
                    if best_e[0] is None or energy < best_e[0]:
                        best_e[0] = energy
                parts = [stage_prefix, f"старт {idx}/{total}"]
                if best_e[0] is not None:
                    parts.append(f"мін. енергія: {best_e[0]:.2f} Дж")
                self.progress.emit(" · ".join(parts))

            return _cb

        try:
            if self._stop_event.is_set():
                self.cancelled.emit()
                return

            phases = self._setup.get_phases()
            baseline = build_baseline_result(self._setup)
            diag_before = compute_diagnostics(
                self._setup.manipulator,
                phases,
                baseline,
                g=self._setup.get_g(),
                num_points=self._setup.num_points,
            )

            runs: list[OptimizationRunPayload] = []
            total_m = len(self._methods)

            for m_idx, (m_key, m_name) in enumerate(self._methods, start=1):
                if self._stop_event.is_set():
                    self.cancelled.emit()
                    return

                m_opts = copy.copy(self._options)
                m_opts.method = m_key
                m_opts.should_stop = self._check_stop
                m_tag = f"{m_name} ({m_idx}/{total_m})"

                if self._warm_start and self._n_harmonics > 1:
                    prev_res: Optional[ExperimentResult] = None
                    total_iter = 0
                    total_warm_iter = 0
                    total_evals = 0
                    total_time = 0.0
                    merged_history: list[tuple[int, float]] = []
                    for k_n in range(1, self._n_harmonics + 1):
                        if self._stop_event.is_set():
                            self.cancelled.emit()
                            return
                        prefix = f"{m_tag} · n = {k_n}/{self._n_harmonics}"
                        self.progress.emit(prefix)
                        m_opts.on_progress = make_progress_cb(prefix)
                        step_res = optimize_operation(
                            self._setup,
                            n_harmonics=k_n,
                            initial_guess=prev_res,
                            options=m_opts,
                        )
                        if self._stop_event.is_set():
                            self.cancelled.emit()
                            return
                        eval_offset = total_evals
                        for ev, val in step_res.convergence_history:
                            shifted_ev = eval_offset + int(ev)
                            best_val = float(val)
                            if merged_history:
                                best_val = min(merged_history[-1][1], best_val)
                                if shifted_ev <= merged_history[-1][0]:
                                    merged_history[-1] = (merged_history[-1][0], best_val)
                                    continue
                            merged_history.append((shifted_ev, best_val))
                            
                        total_iter += step_res.iterations
                        total_warm_iter += step_res.warm_iterations
                        total_evals += step_res.func_evals
                        total_time += step_res.elapsed_time
                        prev_res = step_res
                    assert prev_res is not None
                    if merged_history and merged_history[-1][0] < total_evals:
                        merged_history.append(
                            (total_evals, min(merged_history[-1][1], float(prev_res.optimal_energy)))
                        )
                    result = replace(
                        prev_res,
                        iterations=total_iter,
                        warm_iterations=total_warm_iter,
                        func_evals=total_evals,
                        elapsed_time=total_time,
                        convergence_history=merged_history,
                    )
                else:
                    self.progress.emit(m_tag)
                    m_opts.on_progress = make_progress_cb(m_tag)
                    result = optimize_operation(
                        self._setup,
                        n_harmonics=self._n_harmonics,
                        initial_guess=None,
                        options=m_opts,
                    )
                    if self._stop_event.is_set():
                        self.cancelled.emit()
                        return

                diag_after = compute_diagnostics(
                    self._setup.manipulator,
                    phases,
                    result,
                    g=self._setup.get_g(),
                    num_points=self._setup.num_points,
                )

                m_opts.on_progress = None
                runs.append(
                    OptimizationRunPayload(
                        manipulator_record=self._manipulator_record,
                        setup=self._setup,
                        n_harmonics=self._n_harmonics,
                        options=copy.copy(m_opts),
                        method_name=m_name,
                        baseline=baseline,
                        result=result,
                        diag_before=diag_before,
                        diag_after=diag_after,
                        warm_start=self._warm_start and self._n_harmonics > 1,
                    )
                )

            payload = MethodsComparePayload(
                manipulator_record=self._manipulator_record,
                setup=self._setup,
                n_harmonics=self._n_harmonics,
                warm_start=self._warm_start and self._n_harmonics > 1,
                options=copy.copy(self._options),
                baseline=baseline,
                runs=runs,
                total_elapsed_time=time.perf_counter() - t0,
            )
            self.completed.emit(payload)
        except OptimizationCancelled:
            self.cancelled.emit()
        except Exception as exc:
            traceback.print_exc()
            self.failed.emit(str(exc))
        finally:
            self._options.on_progress = None


@dataclass
class AngleSetSpec:
    """Опис одного набору крайових кутів для серійного дослідження (кути в радіанах)."""

    label: str
    angles: BoundaryAngles


@dataclass
class AngleSeriesEntry:
    """Результат оптимізації для одного набору крайових кутів разом із межею |ΔV|."""

    label: str
    angles: BoundaryAngles
    run: OptimizationRunPayload
    delta_v_bound: float
    phase_delta_v_bounds: list[float]


@dataclass
class AngleSeriesRunPayload:
    """Повний пакет даних серії запусків для кількох наборів крайових кутів."""

    manipulator_record: ManipulatorRecord
    base_setup: ExperimentSetup
    n_harmonics: int
    warm_start: bool
    options: OptimizerOptions
    method_name: str
    entries: list[AngleSeriesEntry]
    total_elapsed_time: float


class AngleSeriesWorker(QThread):
    """Послідовно виконує оптимізацію для кількох наборів крайових кутів."""

    completed = Signal(object)  # AngleSeriesRunPayload
    progress = Signal(str)
    cancelled = Signal()
    failed = Signal(str)

    def __init__(
        self,
        manipulator_record: ManipulatorRecord,
        base_setup: ExperimentSetup,
        angle_sets: list[AngleSetSpec],
        n_harmonics: int,
        options: OptimizerOptions,
        method_name: str = "Метод Розенброка",
        warm_start: bool = False,
        compare_without_drives: bool = False,
        parent: Optional[QObject] = None,
    ):
        super().__init__(parent)
        self._manipulator_record = manipulator_record
        self._base_setup = base_setup
        self._angle_sets = list(angle_sets)
        self._n_harmonics = max(1, int(n_harmonics))
        self._options = copy.copy(options)
        self._method_name = method_name
        self._warm_start = bool(warm_start) and self._n_harmonics > 1
        self._compare_without_drives = bool(compare_without_drives) and base_setup.has_drives()
        self._stop_event = threading.Event()
        self._yield_counter = 0
        self._last_yield_ts = time.monotonic()
        self._options.should_stop = self._check_stop

    def request_stop(self) -> None:
        self._stop_event.set()

    def _check_stop(self) -> bool:
        if self._stop_event.is_set():
            return True
        self._yield_counter += 1
        if self._yield_counter >= 32:
            self._yield_counter = 0
            now = time.monotonic()
            if now - self._last_yield_ts >= 0.035:
                self._last_yield_ts = now
                time.sleep(0.0015)
        return self._stop_event.is_set()

    def _build_entry_setup(self, spec: AngleSetSpec) -> ExperimentSetup:
        base_op = self._base_setup.operation
        entry_op = OperationConfig(
            angles=spec.angles,
            T_1=base_op.T_1,
            T_2=base_op.T_2,
            payload_mass=base_op.payload_mass,
            g=base_op.g,
        )
        return ExperimentSetup(
            manipulator=self._base_setup.manipulator,
            operation=entry_op,
            mode=self._base_setup.mode,
            angle_label=spec.label,
            drive_1=self._base_setup.drive_1,
            drive_2=self._base_setup.drive_2,
            num_points=self._base_setup.num_points,
            limits=self._base_setup.limits,
        )

    def run(self) -> None:
        t0 = time.perf_counter()

        def make_progress_cb(stage_prefix: str):
            best_e: list[Optional[float]] = [None]

            def _cb(idx: int, total: int, energy: Optional[float]) -> None:
                if total <= 1 or (energy is not None and idx >= total):
                    return
                if energy is not None:
                    if best_e[0] is None or energy < best_e[0]:
                        best_e[0] = energy
                parts = [stage_prefix, f"старт {idx}/{total}"]
                if best_e[0] is not None:
                    parts.append(f"мін. енергія: {best_e[0]:.2f} Дж")
                self.progress.emit(" · ".join(parts))

            return _cb

        def run_single(
            target_setup: ExperimentSetup,
            run_opts: OptimizerOptions,
            stage_prefix: str,
        ) -> Optional[ExperimentResult]:
            if not self._warm_start:
                self.progress.emit(stage_prefix)
                run_opts.on_progress = make_progress_cb(stage_prefix)
                res = optimize_operation(
                    target_setup,
                    n_harmonics=self._n_harmonics,
                    initial_guess=None,
                    options=run_opts,
                )
                if self._stop_event.is_set():
                    return None
                return res

            prev_res: Optional[ExperimentResult] = None
            total_iter = 0
            total_warm_iter = 0
            total_evals = 0
            total_time = 0.0
            for k_n in range(1, self._n_harmonics + 1):
                if self._stop_event.is_set():
                    return None
                prefix = f"{stage_prefix} · n = {k_n}/{self._n_harmonics}"
                self.progress.emit(prefix)
                run_opts.on_progress = make_progress_cb(prefix)
                step_res = optimize_operation(
                    target_setup,
                    n_harmonics=k_n,
                    initial_guess=prev_res,
                    options=run_opts,
                )
                if self._stop_event.is_set():
                    return None
                total_iter += step_res.iterations
                total_warm_iter += step_res.warm_iterations
                total_evals += step_res.func_evals
                total_time += step_res.elapsed_time
                prev_res = step_res

            assert prev_res is not None
            return replace(
                prev_res,
                iterations=total_iter,
                warm_iterations=total_warm_iter,
                func_evals=total_evals,
                elapsed_time=total_time,
            )

        try:
            if self._stop_event.is_set():
                self.cancelled.emit()
                return

            entries: list[AngleSeriesEntry] = []
            total_sets = len(self._angle_sets)

            for idx, spec in enumerate(self._angle_sets, start=1):
                if self._stop_event.is_set():
                    self.cancelled.emit()
                    return

                entry_setup = self._build_entry_setup(spec)
                phases = entry_setup.get_phases()
                g_val = entry_setup.get_g()
                delta_v_total, phase_delta_v = compute_potential_energy_bounds(
                    entry_setup.manipulator, phases, g=g_val
                )

                baseline = build_baseline_result(entry_setup)
                diag_before = compute_diagnostics(
                    entry_setup.manipulator,
                    phases,
                    baseline,
                    g=g_val,
                    num_points=entry_setup.num_points,
                )

                set_tag = f"{spec.label} ({idx}/{total_sets})"
                run_opts = copy.copy(self._options)
                run_opts.should_stop = self._check_stop

                active_only_result: Optional[ExperimentResult] = None
                diag_active_only: Optional[RunDiagnostics] = None
                if self._compare_without_drives:
                    setup_no_drives = entry_setup.without_drives()
                    active_only_result = run_single(
                        setup_no_drives,
                        run_opts,
                        f"{set_tag} · без приводів",
                    )
                    if active_only_result is None or self._stop_event.is_set():
                        self.cancelled.emit()
                        return
                    diag_active_only = compute_diagnostics(
                        setup_no_drives.manipulator,
                        phases,
                        active_only_result,
                        g=g_val,
                        num_points=setup_no_drives.num_points,
                    )

                main_prefix = f"{set_tag} · з приводами" if self._compare_without_drives else set_tag
                result = run_single(entry_setup, run_opts, main_prefix)
                if result is None or self._stop_event.is_set():
                    self.cancelled.emit()
                    return

                diag_after = compute_diagnostics(
                    entry_setup.manipulator,
                    phases,
                    result,
                    g=g_val,
                    num_points=entry_setup.num_points,
                )
                run_opts.on_progress = None

                run_payload = OptimizationRunPayload(
                    manipulator_record=self._manipulator_record,
                    setup=entry_setup,
                    n_harmonics=self._n_harmonics,
                    options=copy.copy(run_opts),
                    method_name=self._method_name,
                    baseline=baseline,
                    result=result,
                    diag_before=diag_before,
                    diag_after=diag_after,
                    active_only_result=active_only_result,
                    diag_active_only=diag_active_only,
                    warm_start=self._warm_start,
                )
                entries.append(
                    AngleSeriesEntry(
                        label=spec.label,
                        angles=spec.angles,
                        run=run_payload,
                        delta_v_bound=delta_v_total,
                        phase_delta_v_bounds=phase_delta_v,
                    )
                )

            payload = AngleSeriesRunPayload(
                manipulator_record=self._manipulator_record,
                base_setup=self._base_setup,
                n_harmonics=self._n_harmonics,
                warm_start=self._warm_start,
                options=copy.copy(self._options),
                method_name=self._method_name,
                entries=entries,
                total_elapsed_time=time.perf_counter() - t0,
            )
            self.completed.emit(payload)
        except OptimizationCancelled:
            self.cancelled.emit()
        except Exception as exc:
            traceback.print_exc()
            self.failed.emit(str(exc))
        finally:
            self._options.on_progress = None
                       