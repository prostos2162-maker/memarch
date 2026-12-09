"""Самоперевірка колективів на справжньому залізі (18.11, після сесій 11–13: втрата для Instinct на trn2 = 0).

Малі програми shard_map з відомими входами x[c, j] = (c + 1) + j·1e-3 (c — ядро): сума по ядрах відома точно.
Варіанти — саме ті шаблони, що є в кроці, на тих самих довжинах:
  psum_in_L      lax.psum рядка входу програми (як старий Instinct prep, де на trn2 виходили нулі)
  psum_calc_L    lax.psum обчисленого в програмі вектора (x·1 + 0)
  gather_in_L    all_gather (tiled) + сума — meshstep2.mean_over_cores (новий prep)
  gather_nan_L   mean_over_cores з NaN посередині (як tail_fast + opt_prep: NaN не мають затікати в сусідів)
  pmean_scalar   lax.pmean скаляра (як eval-хвіст, на trn2 правильний)
L — довжина склеєного вектора prep (реальна, непарна) і 2560. Результат — подія diag_coll: для кожного варіанта
максимальна відносна похибка (по ВСІХ ядрах/шардах) і ok. Якщо gather_in_* або gather_nan_* не ok — тренер зупиняється."""
import numpy as np
import jax
import jax.numpy as jnp
from jax import lax
from jax.sharding import PartitionSpec as P

from .meshstep import smap, put, AX
from .meshstep2 import mean_over_cores


def build(mesh, lengths):
    """→ {назва: (виклик без аргументів, очікування numpy)}."""
    W = mesh.devices.size
    S, R = P(AX), P()
    out = {}
    for L in sorted(set(int(v) for v in lengths)):
        x = (np.arange(W, dtype=np.float32)[:, None] + 1.0) + np.arange(L, dtype=np.float32)[None, :] * 1e-3
        xs = put(x, mesh, S)
        want_sum = x.astype(np.float64).sum(0)
        f_in = jax.jit(smap(lambda a: lax.psum(a[0], AX), mesh, (S,), R))
        f_calc = jax.jit(smap(lambda a: lax.psum(a[0] * jnp.float32(1.0) + jnp.float32(0.0), AX), mesh, (S,), R))
        f_gat = jax.jit(smap(lambda a: mean_over_cores(a[0]) * jnp.float32(W), mesh, (S,), R))
        out[f"psum_in_{L}"] = (lambda f=f_in, a=xs: f(a), want_sum)
        out[f"psum_calc_{L}"] = (lambda f=f_calc, a=xs: f(a), want_sum)
        out[f"gather_in_{L}"] = (lambda f=f_gat, a=xs: f(a), want_sum)
        if L >= 64:
            xn = x.copy()
            n0, n1 = L // 2, min(L - 4, L // 2 + 23)
            xn[:, n0:n1] = np.nan
            xns = put(xn, mesh, S)
            want_n = want_sum.copy()
            want_n[n0:n1] = np.nan
            out[f"gather_nan_{L}"] = (lambda f=f_gat, a=xns: f(a), want_n)
    xs1 = put(np.arange(W, dtype=np.float32)[:, None] + 1.0, mesh, S)
    f_pm = jax.jit(smap(lambda a: lax.pmean(a[0, 0] * jnp.float32(1.0), AX), mesh, (S,), R))
    out["pmean_scalar"] = (lambda f=f_pm, a=xs1: f(a), np.float64((W + 1) / 2.0))
    return out


def _eval_one(got_arr, want):
    shs = getattr(got_arr, "addressable_shards", None)
    arrs = [np.asarray(sh.data, np.float64) for sh in shs] if shs else [np.asarray(got_arr, np.float64)]
    want_a = np.asarray(want, np.float64)
    fin = np.isfinite(want_a)
    nan_ok = all(bool(np.all(np.isnan(g[~fin]))) for g in arrs) if (~fin).any() else True
    fin_ok = all(bool(np.all(np.isfinite(g[fin]))) for g in arrs) if fin.any() else True
    denom = float(np.max(np.abs(want_a[fin])) + 1e-30) if fin.any() else 1e-30
    err = max(float(np.max(np.abs(g[fin] - want_a[fin])) / denom) for g in arrs) if fin.any() else 0.0
    sdiff = max(float(np.max(np.abs(g[fin] - arrs[0][fin]))) for g in arrs) if fin.any() else 0.0
    ok = bool(nan_ok and fin_ok and np.isfinite(err) and err < 1e-5)
    first = float(np.ravel(arrs[0])[0])
    return {"err": err, "ok": ok, "first": first, "shards": len(arrs), "shard_diff": sdiff}


def evaluate_results(checks, outputs):
    """Оцінити вже пораховані виходи (з run_jobs) по всіх шардах. → {назва: словник}."""
    res = {}
    for k, (_, want) in checks.items():
        if k not in outputs:
            res[k] = {"err": None, "ok": False, "first": None, "exc": "не запущено"}
            continue
        val = outputs[k]
        if isinstance(val, dict) and "exc" in val:
            res[k] = {"err": None, "ok": False, "first": None, "exc": val["exc"]}
            continue
        try:
            res[k] = _eval_one(val, want)
        except Exception as e:  # noqa: BLE001
            res[k] = {"err": None, "ok": False, "first": None, "exc": f"{type(e).__name__}: {e}"[:300]}
    return res


def evaluate(checks):
    """→ {назва: {"err": відносна похибка по всіх шардах, "ok": bool, "first": перше значення, "shards": N, "shard_diff": max|s_i-s_0|}}."""
    outputs = {}
    for k, (fn, _) in checks.items():
        try:
            outputs[k] = fn()
        except Exception as e:  # noqa: BLE001
            outputs[k] = {"exc": f"{type(e).__name__}: {e}"[:300]}
    return evaluate_results(checks, outputs)
