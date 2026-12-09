"""TAIL_DIAG=1 (агент хвоста, 24.11): одноразова діагностика хвоста v6 на чипі, одразу після першої компіляції.

На реальному батчі (вихід стовбура trunk_h, а не нулі):
  1) час tail_fast v6: REPS синхронних викликів (мін/медіана, мс);
  2) той самий tail_fast, скомпільований зі «старим» середовищем ядер (TAIL_ENV_V5 і без нових прапорців v6) —
     час і звіряння всіх виходів: max|Δ|/max|ref| по кожному масиву, Δ loss (vec[0]), скінченність;
  3) ознаки помилки: NaN/Inf у виходах v6, відносна похибка dh > TAIL_DIAG_TOL (типово 2e-2) → ev="tail_diag_bad".
Друкує через emit (живий лог). Без TAIL_DIAG=1 нічого не робиться (побітово як було).
Вхід — реальний вихід стовбура (bl.trunk) на першому батчі. Час: компіляція другої програми хвоста (~7 хв на trn2, поза лімітом) + 2·REPS викликів (~0.2 с кожен) ≈ 2–3 с."""
import os
import time

import jax
import numpy as np

# прапорці v6 поверх v5 (їх вимикаємо для еталона); TNH лишається (він змінює лише prep, побітово)
V6_ONLY = ("TNA", "TNE", "TNI", "TNL", "TNQ", "TND", "TNZ", "TNF")


class _Env:
    def __init__(self, upd):
        self.upd, self.old = upd, {}

    def __enter__(self):
        for k, v in self.upd.items():
            self.old[k] = os.environ.get(k)
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def __exit__(self, *a):
        for k, v in self.old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _times(fn, reps):
    ts = []
    out = None
    for _ in range(reps):
        t0 = time.perf_counter()
        out = fn()
        jax.block_until_ready(out)
        ts.append((time.perf_counter() - t0) * 1e3)
    return out, ts


def _leaves(x):
    return [np.asarray(l, np.float32) for l in jax.tree_util.tree_leaves(x)]


def run(make_step, state, xy, prep, emit, reps=None):
    """make_step() — новий make_train_step2 з поточним cfg (викликається під «старим» середовищем)."""
    if os.environ.get("TAIL_DIAG", "0") != "1":
        return
    reps = int(os.environ.get("TAIL_DIAG_REPS", "5")) if reps is None else reps
    tol = float(os.environ.get("TAIL_DIAG_TOL", "2e-2"))
    t_all = time.perf_counter()
    try:
        step_v6 = make_step.current
        bl = step_v6.block
        tr = bl.trunk(state["rest"], xy, prep, state["tau"])      # (h, c1, g[, on_mix], rtn, vec)
        jax.block_until_ready(tr)
        ptr = bool(getattr(bl, "ptr_on", False))
        ta = tuple(tr[:4] if ptr else tr[:3])
        rtn = tr[-2]
        mu = state["mix_u"]
        call = lambda b: b.tail_fast(state["rest"], *ta, state["tau"], rtn, xy, prep, mu)
        _times(lambda: call(bl), 1)                                  # прогрів (програма вже скомпільована)
        out6, t6 = _times(lambda: call(bl), reps)
        l6 = _leaves(out6)
        # tail_fast кладе NaN у vec[1:] за задумом (статистики не рахуються) — перевіряємо лише loss = vec[0]
        fin = lambda i, a: np.all(np.isfinite(a.reshape(a.shape[0], -1)[:, 0] if i == 1 else a))
        bad = [i for i, a in enumerate(l6) if not fin(i, a)]
        env_old = {k: None for k in V6_ONLY}
        t_c = time.perf_counter()
        with _Env(env_old):
            step_ref = make_step()
            step_ref.block.keys.update(bl.keys)       # порядок статистик — той самий, що в робочому кроці
            out_r, _ = _times(lambda: call(step_ref.block), 1)       # трасування+компіляція під старим середовищем
            _times(lambda: call(step_ref.block), 1)                  # прогрів
        comp_s = time.perf_counter() - t_c
        out_r, tr_ = _times(lambda: call(step_ref.block), reps)
        lr_ = _leaves(out_r)
        _sel = lambda i, a: a.reshape(a.shape[0], -1)[:, :1] if i == 1 else a
        errs = [float(np.abs(_sel(i, a) - _sel(i, b)).max() / max(float(np.abs(_sel(i, b)).max()), 1e-30))
                if a.shape == b.shape else None for i, (a, b) in enumerate(zip(l6, lr_))]
        loss6 = float(np.mean(l6[1].reshape(l6[1].shape[0], -1)[:, 0])) if len(l6) > 1 else None
        lossr = float(np.mean(lr_[1].reshape(lr_[1].shape[0], -1)[:, 0])) if len(lr_) > 1 else None
        rec = dict(ev="tail_diag", reps=reps, v6_ms_min=round(min(t6), 2), v6_ms_med=round(float(np.median(t6)), 2),
                   ref_ms_min=round(min(tr_), 2), ref_ms_med=round(float(np.median(tr_)), 2),
                   speedup=round(float(np.median(tr_)) / max(float(np.median(t6)), 1e-9), 3),
                   rel_err=[None if e is None else float(f"{e:.3e}") for e in errs],
                   shapes=[list(a.shape) for a in l6], loss_v6=loss6, loss_ref=lossr,
                   nonfinite_v6=bad, ref_compile_s=round(comp_s, 1), total_s=round(time.perf_counter() - t_all, 1),
                   env={k: os.environ.get(k) for k in V6_ONLY + ("TNS", "TNX", "TNH")})
        emit(**rec)
        e_dh = errs[0] if errs else None
        if bad or (e_dh is not None and e_dh > tol):
            emit(ev="tail_diag_bad", nonfinite=bad, dh_rel=e_dh, tol=tol)
    except Exception as e:      # діагностика не має зупиняти тренування
        emit(ev="tail_diag_error", err=f"{type(e).__name__}: {str(e)[:300]}", total_s=round(time.perf_counter() - t_all, 1))
