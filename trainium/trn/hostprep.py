"""Підготовка батча на хості без втрати швидкості кроку (сесія 7: induct_raw — 211 мс на 64 рядки в один потік).

1. induct_parallel: «замки» рахуються по рядках у пулі потоків (numpy-сортування відпускає GIL; на хості trn2 192 vCPU);
   результат побітово той самий, що induct.induct_raw на всьому батчі (рядки незалежні).
2. Prefetch: наступні батчі готуються у фоні, поки чип рахує поточний крок (черга глибиною depth) — на крок
   лишається тільки взяти готовий батч із черги.
Це закриває питання часу; справжній завантажувач даних (читання токенів зі сховища) — окремий компонент (Rust)."""
import queue
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from memarch_jax import induct

_POOL = None


def _pool(n):
    global _POOL
    if _POOL is None:
        _POOL = ThreadPoolExecutor(n)
    return _POOL


def induct_parallel(x, V, bucket, threads=32, rows_per_task=1):
    """x (N,T) int → dict prep (cand, on, bk, src) як model.make_prep, але numpy і паралельно по рядках."""
    x = np.asarray(x)
    N = x.shape[0]
    if N <= rows_per_task or threads <= 1:
        c, on, bk, src = induct.induct_raw(x, V, bucket)
    else:
        parts = [x[i:i + rows_per_task] for i in range(0, N, rows_per_task)]
        res = list(_pool(threads).map(lambda p: induct.induct_raw(p, V, bucket), parts))
        c, on, bk, src = (np.concatenate([r[j] for r in res]) for j in range(4))
    return dict(cand=c.astype(np.int32), on=np.asarray(on), bk=bk.astype(np.int32), src=src.astype(np.int32))


def needles(xy, rng, p=0.5, n=16, tok0=1000, dist=2048):
    """Нагадування («голки») у спрощеному вигляді для заміру швидкості: з імовірністю p рядок отримує блок фактів
    [M k1 v1 … kn vn M] і далі, не ближче ніж dist слів, блок питань [M kq ? …]; ключі різні з 512, значення з 64
    (токени tok0…tok0+576, як у головному прогоні). --remind_blank: на місці відповіді в тексті стоїть мітка M,
    справжнє значення — лише в цілі rem_y. → xy (змінений на місці), rem (N,T) int8 — 1 на ключі-питанні, rem_y (N,T).
    Справжній генератор з розкладами/драбиною — memarch_jax.data.Reminders (для тренування береться він)."""
    N, T1 = xy.shape
    T = T1 - 1
    rem = np.zeros((N, T), np.int8)
    rem_y = np.zeros((N, T), np.int32)
    mark = tok0 + 576
    L = 2 * n + 2
    dist = min(dist, max(8, (T - 2 * L - 8) // 2))
    for b in range(N):
        if rng.random() >= p or T < 2 * L + dist + 8:
            continue
        ks = tok0 + rng.permutation(512)[:n]
        vs = tok0 + 512 + rng.integers(0, 64, n)
        p0 = int(rng.integers(1, T - 2 * L - dist - 2))
        blk = np.empty(L, np.int64)
        blk[0] = blk[-1] = mark
        blk[1:-1:2], blk[2:-1:2] = ks, vs
        xy[b, p0:p0 + L] = blk
        q0 = int(rng.integers(p0 + L + dist, T - L))
        order = rng.permutation(n)
        xy[b, q0] = mark
        for j, o in enumerate(order):
            t = q0 + 1 + 2 * j
            xy[b, t] = ks[o]            # ключ-питання на позиції x[t]; ціль y[t] = xy[t+1] — значення
            xy[b, t + 1] = mark         # у тексті на місці відповіді — мітка (--remind_blank)
            rem[b, t] = 1
            rem_y[b, t] = vs[o]
    return xy, rem, rem_y


class Prefetch:
    """make(i) → батч (будь-що); готує наперед у фоновому потоці. get() — наступний батч (чекає, якщо ще не готовий)."""

    def __init__(self, make, depth=3):
        self.q = queue.Queue(depth)
        self.make = make
        self.stop = False
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self):
        i = 0
        while not self.stop:
            item = self.make(i)
            i += 1
            while not self.stop:
                try:
                    self.q.put(item, timeout=0.2)
                    break
                except queue.Full:
                    pass

    def get(self):
        return self.q.get()

    def close(self):
        self.stop = True
