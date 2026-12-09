"""NKIF=1 (05.12): NKI не тримає Python-кадри місця виклику → живі тензори HBM не «прилипають».

Причина (доведено на ПК, _tmp/hbm_report.md): nki 2.28 `Kernel.__call__` на КОЖЕН виклик ядра створює
JaxKernel з полем `_invocation_frame=sys._getframe(2)` (кадр місця виклику — лише для діагностики трасера).
Цей JaxKernel іде в параметри примітиву `nki_call_p.bind(..., _kernel=self)` → живе в jaxpr, які JAX кешує
назавжди. Кадр тримає весь ланцюжок f_back з усіма локальними змінними: нульові буфери прогріву, стан і
активації кроку, на якому трасувалося. На trn2 це ~15 ГіБ/ядро після прогріву + ріст ~1 ГіБ на кожне
перетрасування → OOM HBM trn_1205_1844 / trn_1205_1945.

Латка: після того як JaxKernel.__call__ відпрацював (кадр уже використано для діагностики компіляції NKI),
обнуляємо `_invocation_frame` (поле compare=False — на хеш/рівність і кеші не впливає). Математика,
NEFF і швидкість кроку незмінні (це хостовий Python під час трасування)."""
import functools
import os

_DONE = False


def install():
    global _DONE
    if _DONE or os.environ.get("NKIF", "0") != "1":
        return False
    try:
        from nki.framework.jax import JaxKernel
    except Exception:  # noqa: BLE001
        return False
    orig = JaxKernel.__call__

    @functools.wraps(orig)
    def _call(self, *a, **k):
        try:
            return orig(self, *a, **k)
        finally:
            if getattr(self, "_invocation_frame", None) is not None:
                object.__setattr__(self, "_invocation_frame", None)

    JaxKernel.__call__ = _call
    _DONE = True
    return True
