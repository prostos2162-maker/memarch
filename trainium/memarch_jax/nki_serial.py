"""Послідовний виклик NKI-ядер верхнього рівня з паралельних потоків.

Фронтенд NKI (nki 0.10: nki._backends._backend, mlir_tracer.context._current_context, _current_ir_ctx) тримає стан
трасування ядра в глобальних змінних процесу. Коли два потоки (trn/meshstep2.run_jobs — паралельна перша компіляція)
одночасно трасують ядра, Kernel.__call__ другого потоку бачить активний бекенд першого (has_active_backend()) і йде
шляхом «вкладеного ядра»: виконує тіло ядра прямо з трасерами JAX (AttributeError: DynamicJaxprTracer has no attribute
buffer), а потік, що закрив свій контекст, лишає сусіда без MLIR Context (RuntimeError: An MLIR function requires a
Context …) або з чужим модулем/BIR. Блокування робить трасування+lowering кожного ядра атомарним; результат — той самий
NIR/BIR, що й при послідовному виклику (кеш _nki_compile_cache спільний), математика не змінюється."""
import threading

LOCK = threading.RLock()
# лічильники (лише після stats_reset() — trn/perf_diag; інакше вимкнено, поведінка та сама)
_ST = {"on": False, "calls": 0, "wait_s": 0.0, "held_s": 0.0, "by": {}}


def stats_reset():
    _ST.update(on=True, calls=0, wait_s=0.0, held_s=0.0, by={})


def stats():
    return dict(calls=_ST["calls"], wait_ms=round(_ST["wait_s"] * 1e3, 3), held_ms=round(_ST["held_s"] * 1e3, 3),
                by=dict(_ST["by"]), on=_ST["on"])


class _Serial:
    """Обгортка над @nki.jit-ядром: увесь виклик (трасування NKI → BIR → nki_call_p.bind) під LOCK;
    kernel[grid] (LNC-сітка) повертає таку саму обгортку над kernel[grid]."""
    def __init__(self, kernel):
        self.kernel = kernel
        self.__name__ = getattr(kernel, "__name__", "nki_kernel")

    def __call__(self, *args, **kwargs):
        if not _ST["on"]:
            with LOCK:
                return self.kernel(*args, **kwargs)
        import time
        t0 = time.perf_counter()
        with LOCK:
            t1 = time.perf_counter()
            try:
                return self.kernel(*args, **kwargs)
            finally:
                t2 = time.perf_counter()
                _ST["calls"] += 1
                _ST["wait_s"] += t1 - t0
                _ST["held_s"] += t2 - t1
                _ST["by"][self.__name__] = _ST["by"].get(self.__name__, 0) + 1

    def __getitem__(self, grid):
        return _Serial(self.kernel[grid])


def serial(kernel):
    return _Serial(kernel)
