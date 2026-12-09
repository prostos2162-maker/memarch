"""Самоперевірка всіх ризикових місць компілятора neuronx-cc / trn2 перед тренуванням.

Доповнює trn/coll_check.py: покриває ВСІ класи тихих розбіжностей «на ПК правильно, на trn2 мовчки не те»,
виявлені в кроці (trn/meshstep2.py, trn/fishsplit.py, trn/opt_split.py, memarch_jax/{instinct,prims,ce}.py)
та тренері (trn/train_trn.py), з обов'язковою перевіркою УСІХ адресованих шардів (0..W-1), а не лише шард-0:

  1.  pmean_sr                 lax.pmean всередині обчислень -> 0-D R вихід (trunk rope_tau_new) + (S, R) разом
  2.  ev_tail_coll             суміш lax.pmean + 2x lax.psum у (3,) R (ev_tail; eval не має loss_host звірки)
  3.  psum_mixu_2560           обчислений lax.psum(du, AX) на 2560-d f32 (--mix_ctx tail_local)
  4.  ag_norms_bf16            lax.all_gather(fl["norm"], AX, axis=0, tiled=True) у (El, 2560) bfloat16 (порядок ядер)
  5.  psum_scatter_dnorm       lax.psum_scatter(dn, AX, scatter_dimension=0, tiled=True) (E, 2560) f32 (dnorm, мапінг LNC)
  6.  psum_gw_bf16             lax.psum(g_w, AX) на 2D (2560, E) bfloat16 (точні двійкові та знакозмінні суми)
  7.  a2a_bitcast_routes       усі 4 all_to_all (0->1 / 1->0, bf16 з непарним cap+1 і f32) + pack/unpack_vec_rows
                               з ворожими IEEE-754 бітами (bf16 субнормалі, -0.0, payload NaN), + ширина d=2560
  8.  merge_bitcast_ag_dus     _to32/_from32 біткаст int32/bool <-> f32 (субнормалі 1e-45 і payload NaN) -> all_gather
                               -> dynamic_update_slice_in_dim + сума ds у seed_t (merge_fin_local)
  9.  instinct_sr_sub_outcap   _hash_u32 + _sr_with для idx > 2^24 (до 60M, fish.up 49.8M), _gear_core 1e-30 у where,
                               out_cap при capr=0 (0^2) та capr>0 з value_and_grad
  10. mxu_f32_bf16_prec        телеметрія точності MXU: f32@f32, bf16@bf16->f32 і f32@bf16.astype(f32) (trn10 ~2e-3)
  11. prims_radix_t1f          заміни без sort (t1f): kth_largest з -inf та рівними, topk_mask, quantile_radix,
                               quantile (в finish), first_positions, argmax на рівних
  12. ce_cumsum_b2             гілки B=2: chunk_ce/short_logp з N=8320 > TOK=8192 (loop_map/loop_scan + top_k(2-i/N) +
                               _take_rare_rows scatter), _cumsum_axis1(..., fast=True) вперед і у зворотний бік
  13. opt_split_trace_index    SplitOpt (main5.icfg) із traced i_off = 3*(c*El+j) всередині smap на W ядрах: паритет з хостом
                               і точний збіг усіх шардів для small, new_r, u_out, seed_t
  14. stop_grad_vjp_fresh      stop_gradient не протікає (short_logp/out_cap), custom_vjp apply2 vs apply2_fwd/bwd_with_r1,
                               fresh_fish PRNG fold_in(axis_index) — усі ядра скінченні й попарно різні

Використання:
  - Автоматично з trn/train_trn.py (--diag_coll 1) паралельно з компіляцією кроків.
  - Окремо на чипі перед тренуванням: PYTHONIOENCODING=utf-8 python -m trn.chip_check --mesh 64
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import types

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax
from jax.sharding import PartitionSpec as P

if __package__ is None:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from memarch_jax import ce, instinct, prims
from trn import fishsplit as fsp
from trn import main5
from trn import meshstep as ms
from trn import opt_split as osp
from trn.meshstep import AX, put, smap

BF = jnp.bfloat16
F32 = jnp.float32


def _on_cpu():
    cpus = [d for d in jax.devices() if d.platform == "cpu"]
    return jax.default_device(cpus[0] if cpus else jax.devices("cpu")[0])


def _bf16_round_np(x):
    """Точне округлення numpy f32/f64 до bf16 (як JAX bfloat16 via fp32 -> round-to-even u16)."""
    with _on_cpu():
        return np.asarray(jnp.asarray(x, BF).astype(F32), np.float64)


def _with_jits(fn, jits):
    fn.jits = jits
    return fn


def _hash_u32_np(x):
    x = np.asarray(x, dtype=np.uint32)
    with np.errstate(over="ignore"):
        x = x ^ (x >> np.uint32(16))
        x = x * np.uint32(0x7FEB352D)
        x = x ^ (x >> np.uint32(15))
        x = x * np.uint32(0x846CA68B)
        x = x ^ (x >> np.uint32(16))
    return x


def _sr_with_np(x_f32, r16_u32):
    """Бітова еталонна реалізація instinct._sr_with на CPU numpy → uint16."""
    xi = np.asarray(x_f32, dtype=np.float32).view(np.uint32)
    with np.errstate(over="ignore"):
        res = (xi + np.asarray(r16_u32, dtype=np.uint32)) & np.uint32(0xFFFF0000)
    return (res >> np.uint32(16)).astype(np.uint16)


def _out_cap_np(out, x, capr, capf=1.5, cap_p=2.0, skip_eos=True, ref="mid", eos=2):
    out_f = np.asarray(out, np.float64)
    r_ = np.sqrt(np.mean(out_f * out_f, axis=-1) + 1e-30)
    cm = (x != eos) if skip_eos else np.ones(x.shape, dtype=bool)
    if ref == "mid" and eos >= 0:
        cm = cm & (x[:, :1] != eos)
    wn = cm.reshape(-1).astype(np.float64)
    num = float(np.sum(r_ * wn))
    den = float(np.sum(wn))
    if capr <= 0.0:
        s_ = np.ones_like(r_)
    else:
        s_ = np.minimum(capf * capr / np.maximum(r_, 1e-12), 1.0) ** cap_p
    out2 = out_f * s_[:, None]
    # stop_gradient(s_): d(sum(out2))/d(out) = s_[:, None]
    grad = np.broadcast_to(s_[:, None], out_f.shape).copy()
    return out2, grad, num, den


def _leaf_array_views(arr):
    """Отримати numpy-вигляди ВСІХ адресованих шардів jax.Array без мовчазного читання лише шард-0."""
    shs = getattr(arr, "addressable_shards", None)
    if not shs:
        return [np.asarray(arr)]
    return [np.asarray(sh.data) for sh in shs]


def _rel_err(got, want):
    g = np.asarray(got, np.float64)
    w = np.asarray(want, np.float64)
    fin = np.isfinite(w)
    nan_ok = bool(np.all(np.isnan(g[~fin]))) if (~fin).any() else True
    fin_ok = bool(np.all(np.isfinite(g[fin]))) if fin.any() else True
    if not (nan_ok and fin_ok):
        return float("inf"), False
    if not fin.any():
        return 0.0, True
    denom = float(np.max(np.abs(w[fin])) + 1e-30)
    err = float(np.max(np.abs(g[fin] - w[fin])) / denom)
    return err, bool(np.isfinite(err))


def _check_leaf(got_arr, rule):
    """Перевірка одного вихідного масиву (replicated, sharded або distinct_shards)."""
    arrs = _leaf_array_views(got_arr)
    mode = rule.get("mode", "float")
    sharded = bool(rule.get("sharded", False))
    tol = float(rule.get("tol", 1e-5))
    shard_tol = float(rule.get("shard_tol", 1e-6))

    if mode == "distinct_shards":
        f_arrs = [np.asarray(a, np.float64) for a in arrs]
        if not all(np.all(np.isfinite(a)) for a in f_arrs):
            return {"ok": False, "err": float("inf"), "shard_diff": 0.0, "shards": len(arrs), "note": "non-finite"}
        if len(f_arrs) > 1:
            pair_min = min(float(np.max(np.abs(a - f_arrs[0]))) for a in f_arrs[1:])
            means = [float(np.mean(a)) for a in f_arrs]
            mean_span = max(means) - min(means)
        else:
            pair_min, mean_span = 1.0, 1.0
        stds = [float(np.std(a)) for a in f_arrs]
        std_ok = all(rule.get("std_min", 0.02) <= s <= rule.get("std_max", 2.0) for s in stds)
        ok = bool(std_ok and (len(f_arrs) == 1 or (pair_min > rule.get("min_diff", 0.05) and mean_span > 1e-4)))
        return {"ok": ok, "err": 0.0 if ok else 1.0, "shard_diff": float(pair_min), "shards": len(arrs)}

    want = rule["want"]
    if mode == "bitwise_u32":
        u_arrs = [np.asarray(a).view(np.uint32) if np.asarray(a).dtype != np.uint32 else np.asarray(a) for a in arrs]
        if sharded:
            got_full = np.concatenate(u_arrs, axis=0)
            want_u = np.asarray(want, np.uint32)
            diff = int(np.sum(got_full != want_u))
            return {"ok": diff == 0, "err": float(diff), "shard_diff": 0.0, "shards": len(arrs)}
        want_u = np.asarray(want, np.uint32)
        diff = max(int(np.sum(u != want_u)) for u in u_arrs)
        sdiff = max(int(np.sum(u != u_arrs[0])) for u in u_arrs)
        return {"ok": diff == 0 and sdiff == 0, "err": float(diff), "shard_diff": float(sdiff), "shards": len(arrs)}

    if mode == "exact_int":
        i_arrs = [np.asarray(a, np.int64) for a in arrs]
        want_i = np.asarray(want, np.int64)
        if sharded:
            got_full = np.concatenate(i_arrs, axis=0)
            diff = int(np.max(np.abs(got_full - want_i)))
            return {"ok": diff == 0, "err": float(diff), "shard_diff": 0.0, "shards": len(arrs)}
        diff = max(int(np.max(np.abs(i - want_i))) for i in i_arrs)
        sdiff = max(int(np.max(np.abs(i - i_arrs[0]))) for i in i_arrs)
        return {"ok": diff == 0 and sdiff == 0, "err": float(diff), "shard_diff": float(sdiff), "shards": len(arrs)}

    if sharded:
        f_arrs = [np.asarray(a, np.float64) for a in arrs]
        got_full = np.concatenate(f_arrs, axis=0)
        err, fin_ok = _rel_err(got_full, want)
        return {"ok": bool(fin_ok and err < tol), "err": err, "shard_diff": 0.0, "shards": len(arrs)}

    f_arrs = [np.asarray(a, np.float64) for a in arrs]
    errs, fins = zip(*(_rel_err(a, want) for a in f_arrs))
    err = float(max(errs))
    fin_ok = all(fins)
    w_fin = np.isfinite(np.asarray(want, np.float64))
    if w_fin.any() and fin_ok:
        sdiff = max(float(np.max(np.abs(a[w_fin] - f_arrs[0][w_fin]))) for a in f_arrs)
    else:
        sdiff = 0.0 if fin_ok else float("inf")
    ok = bool(fin_ok and err < tol and sdiff <= shard_tol + tol * (float(np.max(np.abs(np.asarray(want, np.float64)[w_fin]))) if w_fin.any() else 0.0))
    return {"ok": ok, "err": err, "shard_diff": sdiff, "shards": len(arrs)}


def build(mesh):
    """Побудувати всі апаратні самоперевірки для mesh. → {назва: (fn, spec)}."""
    W = mesh.devices.size
    S, R = P(AX), P()
    E = max(W, 128)
    while E % W != 0:
        E += W
    El = E // W
    out = {}

    # 1. pmean_sr: lax.pmean всередині обчислень -> 0-D R вихід + S вихід (як trunk/trunk_h rope_tau_new)
    x1 = ((np.arange(W, dtype=np.float32)[:, None] + 1.0) * 0.5
          + (np.arange(128, dtype=np.float32)[None, :] % 17) * 0.125)
    x1_d = put(x1, mesh, S)

    def _pmean_sr(a):
        pm = lax.pmean(jnp.mean(a * jnp.float32(1.5)), AX)
        r_out = pm * jnp.float32(1.25) + jnp.float32(0.5)
        s_out = a + r_out * jnp.float32(0.1)
        return s_out, r_out

    j_pmean_sr = jax.jit(smap(_pmean_sr, mesh, (S,), (S, R)))
    r1_want = float(np.mean(x1.astype(np.float64) * 1.5)) * 1.25 + 0.5
    s1_want = x1.astype(np.float64) + r1_want * 0.1
    out["pmean_sr"] = (
        _with_jits(lambda: j_pmean_sr(x1_d), [(j_pmean_sr, (x1_d,))]),
        {"s": {"want": s1_want, "sharded": True, "tol": 1e-5},
         "r": {"want": np.float64(r1_want), "sharded": False, "tol": 1e-5}},
    )

    # 2. ev_tail_coll: stack([pmean, psum, psum]) -> (3,) R (ev_tail, де eval не має звірки з хостом)
    x2 = np.stack([
        (np.arange(W, dtype=np.float32) + 1.0) * 0.25,
        (np.arange(W, dtype=np.float32) + 1.0) * 0.5,
        1.0 + (np.arange(W, dtype=np.float32) % 5) * 0.25,
    ], axis=1)
    x2_d = put(x2, mesh, S)

    def _ev_coll(a):
        v = a[0]
        return jnp.stack([lax.pmean(v[0], AX), lax.psum(v[1], AX), lax.psum(v[2], AX)])

    j_ev_coll = jax.jit(smap(_ev_coll, mesh, (S,), R))
    ev_want = np.asarray([x2[:, 0].astype(np.float64).mean(), x2[:, 1].astype(np.float64).sum(),
                          x2[:, 2].astype(np.float64).sum()], dtype=np.float64)
    out["ev_tail_coll"] = (
        _with_jits(lambda: j_ev_coll(x2_d), [(j_ev_coll, (x2_d,))]),
        {"want": ev_want, "sharded": False, "tol": 1e-5},
    )

    # 3. psum_mixu_2560: обчислений lax.psum(du.astype(F32), AX) на (2560,) R (tail_local --mix_ctx 1)
    x3 = ((np.arange(W, dtype=np.float32)[:, None] + 1.0) * 0.25
          + np.arange(2560, dtype=np.float32)[None, :] * 1e-3)
    x3_d = put(x3, mesh, S)
    j_psum_mixu = jax.jit(smap(
        lambda a: lax.psum((a[0] * jnp.float32(1.25) - jnp.float32(0.5)).astype(F32), AX),
        mesh, (S,), R))
    u_want = (x3.astype(np.float64) * 1.25 - 0.5).sum(axis=0)
    out["psum_mixu_2560"] = (
        _with_jits(lambda: j_psum_mixu(x3_d), [(j_psum_mixu, (x3_d,))]),
        {"want": u_want, "sharded": False, "tol": 1e-5},
    )

    # 4. ag_norms_bf16: lax.all_gather((El, 2560) bf16, AX, axis=0, tiled=True).astype(F32) (fish_local)
    e_idx = np.arange(E, dtype=np.float32)[:, None]
    d_idx = (np.arange(2560, dtype=np.float32)[None, :] % 16)
    norms_np = ((e_idx + 1.0) * 0.25 + d_idx * 0.0625).astype(np.float32)
    with _on_cpu():
        norms_bf_np = np.asarray(jnp.asarray(norms_np, BF))
    norms_bf_d = put(norms_bf_np, mesh, S)

    def _ag_norms(a):
        g = lax.all_gather(a, AX, axis=0, tiled=True).astype(F32)
        return g[:, :32], jnp.sum(g, axis=1), jnp.sum(g, axis=0)

    j_ag_norms = jax.jit(smap(_ag_norms, mesh, (S,), (R, R, R)))
    n_f64 = _bf16_round_np(norms_np)
    out["ag_norms_bf16"] = (
        _with_jits(lambda: j_ag_norms(norms_bf_d), [(j_ag_norms, (norms_bf_d,))]),
        {"head": {"want": n_f64[:, :32], "sharded": False, "tol": 1e-5},
         "rsum": {"want": n_f64.sum(axis=1), "sharded": False, "tol": 1e-4},
         "csum": {"want": n_f64.sum(axis=0), "sharded": False, "tol": 1e-4}},
    )

    # 5. psum_scatter_dnorm: lax.psum_scatter((E, 2560) f32, AX, scatter_dimension=0, tiled=True) (fish_bwd_local)
    seed_w = put(np.arange(W, dtype=np.float32)[:, None] + 1.0, mesh, S)
    row_c = np.arange(E, dtype=np.float32)[:, None]
    col_c = (np.arange(2560, dtype=np.float32)[None, :] % 16) * 0.0625
    row_c_d = put(row_c, mesh, R)
    col_c_d = put(col_c, mesh, R)

    def _ps_scatter(sw, rc, cc):
        # КОЖНЕ ядро будує власний (E, 2560) з унікальним внеском по axis_index(AX) та експерту
        c = lax.axis_index(AX).astype(F32)
        dn = (c + jnp.float32(1.0)) * jnp.float32(0.5) + rc * jnp.float32(0.125) + cc + sw[0, 0] * jnp.float32(0.0)
        return lax.psum_scatter(dn, AX, scatter_dimension=0, tiled=True)

    j_ps_scatter = jax.jit(smap(_ps_scatter, mesh, (S, R, R), S))
    # Сума по c = 0..W-1: W * (W + 1) / 4 + W * (rc * 0.125 + cc)
    ps_want = W * (W + 1) * 0.25 + W * (row_c.astype(np.float64) * 0.125 + col_c.astype(np.float64))
    out["psum_scatter_dnorm"] = (
        _with_jits(lambda: j_ps_scatter(seed_w, row_c_d, col_c_d), [(j_ps_scatter, (seed_w, row_c_d, col_c_d))]),
        {"want": ps_want, "sharded": True, "tol": 1e-5},
    )

    # 6. psum_gw_bf16: lax.psum(g_w, AX) на 2D (2560, E) bf16 -> R (fish_bwd_local)
    r2560 = put(np.arange(2560, dtype=np.float32)[:, None], mesh, R)
    cE = put(np.arange(E, dtype=np.float32)[None, :], mesh, R)

    def _psum_gw(r, ce_i):
        c = lax.axis_index(AX).astype(F32)
        c_idx = lax.axis_index(AX).astype(jnp.int32)
        # Цілі числа <= 256 у bf16 абсолютно точні за будь-якого порядку сумування (перевірка без похибки bf16)
        mine = (ce_i.astype(jnp.int32) // El) == c_idx
        gw = (jnp.float32(1.0) + jnp.where(mine, (r % jnp.float32(4.0)) + (c + jnp.float32(1.0)), jnp.float32(0.0))).astype(BF)
        gs = lax.psum(gw, AX)
        # Змішаний знакозмінний тест (64, E) у bf16: ловить грубі похибки акумулятора
        r64 = r[:64]
        sign = jnp.where((c_idx % 2) == 0, jnp.float32(1.0), jnp.float32(-1.0))
        gm = (sign * ((r64 + jnp.float32(1.0)) * jnp.float32(0.05) + ce_i * jnp.float32(0.01))
              + jnp.float32(0.5)).astype(BF)
        gm_s = lax.psum(gm, AX)
        return gs[:32].astype(F32), jnp.sum(gs.astype(F32), axis=1), jnp.sum(gs.astype(F32), axis=0), gm_s.astype(F32)

    j_psum_gw = jax.jit(smap(_psum_gw, mesh, (R, R), (R, R, R, R)))
    # Еталон точної матриці: W + (row % 4) + (col // El + 1) (усі доданки й суми <= 132 < 256)
    r_np = np.arange(2560, dtype=np.float64)[:, None]
    ce_np = np.arange(E, dtype=np.float64)[None, :]
    gw_want = np.float64(W) + (r_np % 4.0) + (ce_np // El + 1.0)
    gm_want = np.zeros((64, E), dtype=np.float64)
    r64_np = np.arange(64, dtype=np.float64)[:, None]
    for ci in range(W):
        sgn = 1.0 if (ci % 2 == 0) else -1.0
        gm_want += _bf16_round_np(sgn * ((r64_np + 1.0) * 0.05 + ce_np * 0.01) + 0.5)
    out["psum_gw_bf16"] = (
        _with_jits(lambda: j_psum_gw(r2560, cE), [(j_psum_gw, (r2560, cE))]),
        {"head": {"want": gw_want[:32], "sharded": False, "tol": 1e-4},
         "rsum": {"want": gw_want.sum(axis=1), "sharded": False, "tol": 1e-4},
         "csum": {"want": gw_want.sum(axis=0), "sharded": False, "tol": 1e-4},
         "mix": {"want": gm_want, "sharded": False, "tol": 3e-2}},
    )

    # 7. a2a_bitcast_routes: усі 4 all_to_all (0->1 / 1->0, bf16 odd cap+1 та f32) + pack/unpack_vec_rows
    # з ворожими IEEE-754 бітами (bf16 субнормалі, -0.0, payload NaN), плюс прогін ширини d=2560
    cap_sm, d_sm = 16, 64  # rows=1 => cap+1 = 17 (непарне)
    # Кожен елемент — СКІНЧЕННИЙ нормальний f32, але його молодші 16 біт при біткасті в 2x bf16 дають
    # ворожі bf16-біти (bf16 субнормалі, -0.0, +inf, -inf, канонічні +-qNaN). Слоти 4, 5, 12 перевіряють
    # ще й значення f32 на неканонічних payload NaN (XLA LLVM може канонізувати 0x7FC1 -> 0x7FC0, що дає ~1e-7 в f32,
    # але якщо trn2 скине знак чи обнулить — помилка зросте до ~4e-3 і впіймається).
    adv_exact = np.asarray([
        0x00000000, 0x80008000, 0x0001007F, 0x8001807F,
        0x3F807FC0, 0xBF80FFC0, 0x3F80FF80, 0x3F80BF80,
        0x3F004000, 0x4120C240, 0x00013F80, 0x80003F80,
        0x3F807F80, 0x3F808001, 0x3E80BE80, 0x3F40BF40,
    ], dtype=np.uint32)
    adv_pay = np.asarray([0x3F807FC1, 0xBF807FFF, 0x3F80FFC3, 0xBF808001], dtype=np.uint32)
    rng_a = np.random.RandomState(101)
    mat_a = ((rng_a.randn(W, E, cap_sm, d_sm) * 0.5).astype(np.float32))
    with _on_cpu():
        mat_a_bf = jnp.asarray(mat_a, BF)
        mat_a_np_bf = np.asarray(mat_a_bf)
        mat_u16_want = np.asarray(lax.bitcast_convert_type(mat_a_bf, jnp.uint16), dtype=np.uint32)
        mat_f32_want = np.asarray(mat_a_bf.astype(F32), dtype=np.float64)
    vec_u32 = np.broadcast_to(adv_exact[None, None, :], (W, E, cap_sm)).copy()
    for c_i in range(W):
        for e_i in range(E):
            vec_u32[c_i, e_i, 14:] ^= np.uint32(((c_i & 0x3F) << 16) | (e_i & 0xFF))
    vec_a_f32 = vec_u32.view(np.float32)
    # 4 елементи з неканонічним payload NaN пакуємо в окремий масив cap_p = 4
    pay_mat_np = np.broadcast_to(mat_a_np_bf[:, :, :4, :], (W, E, 4, d_sm)).copy()
    pay_u32 = np.broadcast_to(adv_pay[None, None, :], (W, E, 4)).copy()
    mat_a_d = put(mat_a_np_bf, mesh, S)
    vec_a_d = put(vec_a_f32, mesh, S)
    pay_mat_d = put(pay_mat_np, mesh, S)
    pay_vec_d = put(pay_u32.view(np.float32), mesh, S)
    # Попередньо зібрані бази (R) для d=2560, щоб не плодити broadcast_in_dim всередині smap (NCC_ISMP901 на trn2)
    eb_base_np = np.broadcast_to(
        (np.arange(E, dtype=np.float32)[:, None, None] * np.float32(0.25)
         + np.arange(2560, dtype=np.float32)[None, None, :] * np.float32(0.0625)),
        (E, cap_sm, 2560),
    ).copy()
    vb_base_np = np.broadcast_to(np.arange(E, dtype=np.float32)[:, None] * np.float32(0.5), (E, cap_sm)).copy()
    eb_base_d = put(eb_base_np, mesh, R)
    vb_base_d = put(vb_base_np, mesh, R)

    def _a2a_check(m_in, v_in, pm_in, pv_in, eb_in, vb_in):
        m0, v0 = m_in[0], v_in[0]
        pk_f, rw_f = fsp.pack_vec_rows(m0, v0)                              # (E, 17, 64) bf16
        rx_01 = lax.all_to_all(pk_f, AX, 0, 1, tiled=True)                 # (El, W*17, 64) bf16
        m_rx, v_rx = fsp.unpack_vec_rows(rx_01, cap_sm, rw_f, from_01=True)
        # combine2_out-шлях: f32 all_to_all(1, 0)
        yf32_rt = lax.all_to_all(m_rx.astype(F32), AX, 1, 0, tiled=True)   # (E, cap, 64) f32
        # route2_bwd-шлях: pack -> all_to_all(1, 0) -> unpack (bf16 з тими самими бітами)
        pk_b, rw_b = fsp.pack_vec_rows(m_rx.reshape(El, W, cap_sm, d_sm), v_rx.reshape(El, W, cap_sm))
        rx_10 = lax.all_to_all(pk_b, AX, 1, 0, tiled=True)
        m_rt, v_rt = fsp.unpack_vec_rows(rx_10, cap_sm, rw_b, from_01=False)
        # Перевірка значень f32 на неканонічних payload NaN (5 непарних рядків: 4 + 1)
        pp_f, pr_f = fsp.pack_vec_rows(pm_in[0], pv_in[0])
        prx_01 = lax.all_to_all(pp_f, AX, 0, 1, tiled=True)
        pm_rx, pv_rx = fsp.unpack_vec_rows(prx_01, 4, pr_f, from_01=True)
        pp_b, pr_b = fsp.pack_vec_rows(pm_rx.reshape(El, W, 4, d_sm), pv_rx.reshape(El, W, 4))
        _, pv_rt = fsp.unpack_vec_rows(lax.all_to_all(pp_b, AX, 1, 0, tiled=True), 4, pr_b, from_01=False)
        # Широкий d=2560 перевірочний туди-сюди всередині ядра (rows=1 -> 17 рядків)
        c = lax.axis_index(AX).astype(F32)
        eb = (eb_in + (c + jnp.float32(1.0)) * jnp.float32(0.5)).astype(BF)
        vb = vb_in + c
        pb, rwb = fsp.pack_vec_rows(eb, vb)
        rb01 = lax.all_to_all(pb, AX, 0, 1, tiled=True)
        eb_rx, vb_rx = fsp.unpack_vec_rows(rb01, cap_sm, rwb, from_01=True)
        pb2, rwb2 = fsp.pack_vec_rows(eb_rx.reshape(El, W, cap_sm, 2560), vb_rx.reshape(El, W, cap_sm))
        eb_rt, vb_rt = fsp.unpack_vec_rows(lax.all_to_all(pb2, AX, 1, 0, tiled=True), cap_sm, rwb2, from_01=False)
        wide_err = jnp.maximum(jnp.max(jnp.abs(eb_rt.astype(F32) - eb.astype(F32))), jnp.max(jnp.abs(vb_rt - vb)))
        return (lax.bitcast_convert_type(v_rt, jnp.uint32),
                lax.bitcast_convert_type(m_rt, jnp.uint16).astype(jnp.uint32),
                yf32_rt,
                pv_rt,
                wide_err.reshape(1))

    j_a2a = jax.jit(smap(_a2a_check, mesh, (S, S, S, S, R, R), (S, S, S, S, S)))
    a2a_in = (mat_a_d, vec_a_d, pay_mat_d, pay_vec_d, eb_base_d, vb_base_d)
    out["a2a_bitcast_routes"] = (
        _with_jits(lambda: j_a2a(*a2a_in), [(j_a2a, a2a_in)]),
        {"vec_u32": {"want": vec_u32.reshape(-1, cap_sm), "sharded": True, "mode": "bitwise_u32"},
         "mat_u16": {"want": mat_u16_want.reshape(-1, cap_sm, d_sm), "sharded": True, "mode": "bitwise_u32"},
         "yf32_rt": {"want": mat_f32_want.reshape(-1, cap_sm, d_sm), "sharded": True, "tol": 1e-5},
         "pay_f32": {"want": pay_u32.view(np.float32).astype(np.float64).reshape(-1, 4), "sharded": True, "tol": 1e-4},
         "wide_err": {"want": np.zeros((W,), dtype=np.float64), "sharded": True, "tol": 1e-5}},
    )

    # 8. merge_bitcast_ag_dus: точний шаблон merge_fin_local (_to32/_from32 + all_gather + dynamic_update_slice_in_dim)
    P_sm = 3 * E + 2
    pf_rel_np = ((np.arange(W * 3 * El, dtype=np.float32) + 1.0) * 0.125).reshape(W, 3 * El)
    pf_dv_np = ((np.arange(W * 3 * El * 2, dtype=np.float32) + 1.0) * 0.0625).reshape(W, 3 * El, 2)
    gidx_choices = np.asarray([0, 1, 2, 3, -1, 0x7FC00001], dtype=np.int32)
    pf_gidx_np = gidx_choices[(np.arange(W * 3 * El) % len(gidx_choices))].reshape(W, 3 * El).astype(np.int32)
    pf_used_np = ((np.arange(W * 3 * El) % 3) != 0).reshape(W, 3 * El)
    dsf_np = (np.arange(W, dtype=np.int32)[:, None] + 1)
    rel_init = np.zeros((P_sm,), dtype=np.float32)
    dv_init = np.zeros((2, P_sm), dtype=np.float32)
    gidx_init = np.full((P_sm,), 2, dtype=np.int32)
    used_init = np.zeros((P_sm,), dtype=bool)
    seed_init = np.int32(257)

    m_in = (put(pf_rel_np, mesh, S), put(pf_dv_np, mesh, S), put(pf_gidx_np, mesh, S),
            put(pf_used_np, mesh, S), put(dsf_np, mesh, S),
            put(rel_init, mesh, R), put(dv_init, mesh, R), put(gidx_init, mesh, R),
            put(used_init, mesh, R), put(seed_init, mesh, R))

    def _to32(v):
        if v.dtype == jnp.bool_:
            v = v.astype(jnp.int32)
        if v.dtype in (jnp.int32, jnp.uint32):
            return lax.bitcast_convert_type(v.astype(jnp.int32), F32)
        return v.astype(F32)

    def _from32(v, dt):
        if dt == jnp.bool_:
            return lax.bitcast_convert_type(v, jnp.int32) != 0
        if dt in (jnp.int32, jnp.uint32):
            return lax.bitcast_convert_type(v, jnp.int32).astype(dt)
        return v.astype(dt)

    def _merge_bitcast(pr, pdv, pg, pu, dsf, r0, dv0, g0, u0, st0):
        # Видаляємо ведучу вісь W від smap (шард 1 x ...) -> (3*El, ...)
        pr0, pdv0, pg0, pu0, d0 = pr[0], pdv[0], pg[0], pu[0], dsf[0]
        ds_col = jnp.pad(d0, (0, pr0.shape[0] - d0.size))[:, None]
        cat = jnp.concatenate([_to32(pr0[:, None]), _to32(pdv0), _to32(pg0[:, None]),
                               _to32(pu0[:, None]), _to32(ds_col)], axis=1)
        full = lax.all_gather(cat, AX, axis=0, tiled=True)                 # (3*E, 6)
        r_out = lax.dynamic_update_slice_in_dim(r0, _from32(full[:, 0], F32), 0, axis=0)
        dv_col = jnp.moveaxis(_from32(full[:, 1:3], F32), 0, -1)
        dv_out = lax.dynamic_update_slice_in_dim(dv0, dv_col, 0, axis=1)
        g_out = lax.dynamic_update_slice_in_dim(g0, _from32(full[:, 3], jnp.int32), 0, axis=0)
        u_out = lax.dynamic_update_slice_in_dim(u0, _from32(full[:, 4], jnp.bool_), 0, axis=0)
        ds = jnp.sum(_from32(full[:, 5], jnp.int32)).astype(jnp.int32)
        st_out = (st0 + ds).astype(jnp.int32)
        return r_out, dv_out, lax.bitcast_convert_type(g_out, jnp.uint32), u_out.astype(jnp.int32), lax.bitcast_convert_type(st_out, jnp.uint32)

    j_merge = jax.jit(smap(_merge_bitcast, mesh, (S, S, S, S, S, R, R, R, R, R), (R, R, R, R, R)))
    rel_w = rel_init.copy(); rel_w[:3 * E] = pf_rel_np.reshape(-1)
    dv_w = dv_init.copy(); dv_w[:, :3 * E] = pf_dv_np.reshape(3 * E, 2).T
    gidx_w = gidx_init.copy(); gidx_w[:3 * E] = pf_gidx_np.reshape(-1)
    used_w = used_init.copy(); used_w[:3 * E] = pf_used_np.reshape(-1)
    seed_w_want = np.int32(seed_init + dsf_np.sum())
    out["merge_bitcast_ag_dus"] = (
        _with_jits(lambda: j_merge(*m_in), [(j_merge, m_in)]),
        {"rel": {"want": rel_w.astype(np.float64), "sharded": False, "tol": 1e-6},
         "dv": {"want": dv_w.astype(np.float64), "sharded": False, "tol": 1e-6},
         "gidx_u32": {"want": gidx_w.view(np.uint32), "sharded": False, "mode": "bitwise_u32"},
         "used_i32": {"want": used_w.astype(np.int64), "sharded": False, "mode": "exact_int"},
         "seed_u32": {"want": seed_w_want.view(np.uint32), "sharded": False, "mode": "bitwise_u32"}},
    )

    # 9. instinct_sr_sub_outcap: _hash_u32 + _sr_with при idx > 2^24, _gear_core 1e-30 (без субнормалі 1e-38 і межі r=2.0), out_cap capr=0 та >0 + grad
    idx_np = np.asarray([0, 1, 16777215, 16777216, 16777217, 33554431, 49807360, 60000001], dtype=np.uint32)
    vals_sr_np = np.asarray([1.0, -1.0, 0.125, -0.00390625, 1e-4, -1e-4, 3.1415927, 0.0], dtype=np.float32)
    seed_sr = np.uint32(1799 * 1000003)
    dv_g = np.asarray([0.0, 1e-30, 0.0, 1e-10, 1e-5, 1e-5, 1e-12], dtype=np.float32)
    gg_g = np.asarray([0.0, 1e-30, 1e-10, 0.0, 3.5e-5, 5e-5, 1e-2], dtype=np.float32)
    v_g = np.asarray([1.0, 1.0, 1.25, 0.5, 1.0, 1.0, 1.125], dtype=np.float32)
    gi_g = np.asarray([2, 2, 3, 1, 2, 2, 3], dtype=np.int32)
    s_g = np.asarray([-0.1, 0.0, -0.2, 0.1, 0.05, 0.05, -0.05], dtype=np.float32)

    oc_out = ((np.arange(4 * 16 * 32, dtype=np.float32) % 29) - 14.0).reshape(4 * 16, 32) * np.float32(0.125)
    oc_x = np.full((4, 16), 7, dtype=np.int32)
    oc_x[0, 0] = 2     # рядок починається з EOS -> випадає з ref="mid"
    oc_x[1, 5] = 2     # EOS посередині -> випадає лише це слово
    oc_cfg = types.SimpleNamespace(rope_doc_eos=2, fish_center_skip_eos=True, fish_out_cap_ref="mid",
                                   fish_out_cap=1.5, fish_out_cap_p=2.0)
    gcfg_sr = main5.icfg("bf16")

    sr_args = tuple(put(a, mesh, R) for a in (idx_np, vals_sr_np, seed_sr, dv_g, gg_g, v_g, gi_g, s_g, oc_out, oc_x))

    def _inst_sr_oc(idx, vs, sd_u, dv, gg, vv, gii, ss, oo, xx):
        h = instinct._hash_u32(idx ^ (sd_u * jnp.uint32(0x9E3779B9)))
        sr_bf = instinct._sr_with(vs, h >> jnp.uint32(16))
        sr_u16 = lax.bitcast_convert_type(sr_bf, jnp.uint16).astype(jnp.uint32)
        cfs, gins, dvns = [], [], []
        for k in range(dv_g.size):
            cf, gn, dvn = instinct._gear_core(gg[k], dv[k], vv[k], gii[k], ss[k], gcfg_sr)
            cfs.append(cf); gins.append(gn); dvns.append(dvn)
        def loss_oc(o_, cr_):
            o2, _, num_, den_ = fsp.out_cap(o_, xx, cr_, oc_cfg)
            return jnp.sum(o2), (o2, num_, den_)
        (_, (o0, num0, den0)), g_o0 = jax.value_and_grad(loss_oc, has_aux=True)(oo, jnp.float32(0.0))
        (_, (o1, num1, den1)), g_o1 = jax.value_and_grad(loss_oc, has_aux=True)(oo, jnp.float32(0.25))
        return (sr_u16, jnp.stack(cfs), jnp.stack(gins), jnp.stack(dvns),
                o0, g_o0, num0, den0, o1, g_o1, num1, den1)

    j_sr_oc = jax.jit(smap(_inst_sr_oc, mesh, (R,) * len(sr_args), (R,) * 12))
    h_np = _hash_u32_np(idx_np ^ np.uint32(int(seed_sr) * 0x9E3779B9 & 0xFFFFFFFF))
    sr_u16_want = _sr_with_np(vals_sr_np, h_np >> np.uint32(16)).astype(np.uint32)
    cf_w, gin_w, dvn_w = [], [], []
    with _on_cpu():
        for k in range(dv_g.size):
            cf_k, gn_k, dvn_k = instinct._gear_core(jnp.float32(gg_g[k]), jnp.float32(dv_g[k]),
                                                   jnp.float32(v_g[k]), jnp.int32(gi_g[k]),
                                                   jnp.float32(s_g[k]), gcfg_sr)
            cf_w.append(float(cf_k)); gin_w.append(int(gn_k)); dvn_w.append(float(dvn_k))
    o0_w, go0_w, num0_w, den0_w = _out_cap_np(oc_out, oc_x, 0.0)
    o1_w, go1_w, num1_w, den1_w = _out_cap_np(oc_out, oc_x, 0.25)
    out["instinct_sr_sub_outcap"] = (
        _with_jits(lambda: j_sr_oc(*sr_args), [(j_sr_oc, sr_args)]),
        {"sr_u16": {"want": sr_u16_want, "sharded": False, "mode": "bitwise_u32"},
         "gear_cf": {"want": np.asarray(cf_w, np.float64), "sharded": False, "tol": 1e-5},
         "gear_gin": {"want": np.asarray(gin_w, np.int64), "sharded": False, "mode": "exact_int"},
         "gear_dvn": {"want": np.asarray(dvn_w, np.float64), "sharded": False, "tol": 1e-5},
         "oc0_out": {"want": o0_w, "sharded": False, "tol": 1e-5},
         "oc0_grad": {"want": go0_w, "sharded": False, "tol": 1e-5},
         "oc0_num": {"want": np.float64(num0_w), "sharded": False, "tol": 1e-5},
         "oc0_den": {"want": np.float64(den0_w), "sharded": False, "tol": 1e-5},
         "oc1_out": {"want": o1_w, "sharded": False, "tol": 1e-5},
         "oc1_grad": {"want": go1_w, "sharded": False, "tol": 1e-5},
         "oc1_num": {"want": np.float64(num1_w), "sharded": False, "tol": 1e-5},
         "oc1_den": {"want": np.float64(den1_w), "sharded": False, "tol": 1e-5}},
    )

    # 10. mxu_f32_bf16_prec: точність MXU при f32@f32, bf16@bf16->f32 та змішаному f32@bf16.astype(f32)
    rng_m = np.random.RandomState(202)
    A_np = (rng_m.randn(128, 256) * 0.25).astype(np.float32)
    B_np = (rng_m.randn(256, 128) * 0.25).astype(np.float32)
    A_d, B_d = put(A_np, mesh, R), put(B_np, mesh, R)

    def _mxu_prec(a, b):
        p_f32 = lax.dot_general(a, b, (((1,), (0,)), ((), ())),
                                precision=lax.Precision.HIGHEST, preferred_element_type=F32)
        a_bf, b_bf = a.astype(BF), b.astype(BF)
        p_bf = lax.dot_general(a_bf, b_bf, (((1,), (0,)), ((), ())), preferred_element_type=F32)
        p_mix = lax.dot_general(a, b_bf.astype(F32), (((1,), (0,)), ((), ())),
                                precision=lax.Precision.HIGHEST, preferred_element_type=F32)
        return p_f32, p_bf, p_mix

    j_mxu = jax.jit(smap(_mxu_prec, mesh, (R, R), (R, R, R)))
    A_bf_np, B_bf_np = _bf16_round_np(A_np), _bf16_round_np(B_np)
    p_f32_w = A_np.astype(np.float64) @ B_np.astype(np.float64)
    p_bf_w = A_bf_np @ B_bf_np
    p_mix_w = A_np.astype(np.float64) @ B_bf_np
    out["mxu_f32_bf16_prec"] = (
        _with_jits(lambda: j_mxu(A_d, B_d), [(j_mxu, (A_d, B_d))]),
        {"p_f32": {"want": p_f32_w, "sharded": False, "tol": 1e-4},
         "p_bf": {"want": p_bf_w, "sharded": False, "tol": 5e-3, "warn_above": 2e-3},
         "p_mix": {"want": p_mix_w, "sharded": False, "tol": 1e-2, "warn_above": 5e-4}},
    )

    # 11. prims_radix_t1f: kth_largest з -inf/-0/рівними, topk_mask, quantile_radix, quantile, first_positions, argmax
    rng_p = np.random.RandomState(303)
    x_rad = rng_p.randn(4, 256).astype(np.float32)
    x_rad[0, :40] = -np.inf
    x_rad[1, 10:25] = x_rad[1, 10]       # багато рівних
    x_rad[2, 0] = -0.0
    x_rad[2, 1] = 0.0
    x_rad[3, :] = -10.0
    x_q = rng_p.randn(128).astype(np.float32)
    keep_fp = np.zeros((4, 256), dtype=bool)
    keep_fp[0, 3::5] = True
    keep_fp[1, :] = True                 # усе True
    keep_fp[2, :] = False                # усе False
    keep_fp[3, :10] = True
    x_am = np.asarray([[1.0, 3.0, 3.0, 2.0, -5.0, 3.0],
                       [-4.0, -4.0, -4.0, -1.0, -1.0, -2.0]], dtype=np.float32)
    p_args = tuple(put(a, mesh, R) for a in (x_rad, x_q, keep_fp, x_am))

    def _prims_check(xr, xq, kp, xa):
        k32 = prims.kth_largest(xr, 32)
        k1 = prims.kth_largest(xr, 1)
        tkm = prims.topk_mask(xr, 32).astype(jnp.int32)
        qr = prims.quantile_radix(xq, 0.85)
        qt = prims.quantile(xq, 0.85)
        qr_lo = prims.quantile_radix(xq, 0.20)
        qt_lo = prims.quantile(xq, 0.20)
        fp = prims.first_positions(kp, 32)
        am = prims.argmax(xa, axis=-1)
        return k32, k1, tkm, qr, qt, qr_lo, qt_lo, fp, am

    j_prims = jax.jit(smap(_prims_check, mesh, (R, R, R, R), (R,) * 9))
    k32_w = np.sort(x_rad, axis=-1)[:, -32].astype(np.float64)
    k1_w = np.max(x_rad, axis=-1).astype(np.float64)
    # exact tie-breaking як у XLA TopK: спадні значення, серед рівних — менший індекс першим
    tkm_w = np.zeros_like(x_rad, dtype=np.int64)
    for r_i in range(x_rad.shape[0]):
        order = np.lexsort((np.arange(x_rad.shape[1]), -x_rad[r_i].astype(np.float64)))
        tkm_w[r_i, order[:32]] = 1
    fp_w = np.zeros((4, 32), dtype=np.int64)
    for r_i in range(4):
        trues = np.flatnonzero(keep_fp[r_i])
        falses = np.flatnonzero(~keep_fp[r_i])
        fp_w[r_i] = np.concatenate([trues, falses])[:32]
    out["prims_radix_t1f"] = (
        _with_jits(lambda: j_prims(*p_args), [(j_prims, p_args)]),
        {"k32": {"want": k32_w, "sharded": False, "tol": 1e-6},
         "k1": {"want": k1_w, "sharded": False, "tol": 1e-6},
         "topk_mask": {"want": tkm_w, "sharded": False, "mode": "exact_int"},
         "q_rad_hi": {"want": np.float64(np.quantile(x_q.astype(np.float64), 0.85)), "sharded": False, "tol": 1e-5},
         "q_top_hi": {"want": np.float64(np.quantile(x_q.astype(np.float64), 0.85)), "sharded": False, "tol": 1e-5},
         "q_rad_lo": {"want": np.float64(np.quantile(x_q.astype(np.float64), 0.20)), "sharded": False, "tol": 1e-5},
         "q_top_lo": {"want": np.float64(np.quantile(x_q.astype(np.float64), 0.20)), "sharded": False, "tol": 1e-5},
         "first_pos": {"want": fp_w, "sharded": False, "mode": "exact_int"},
         "argmax": {"want": np.asarray([1, 3], dtype=np.int64), "sharded": False, "mode": "exact_int"}},
    )

    # 12. ce_cumsum_b2: гілки B=2 (N=8320 > TOK=8192 loop_map/scan, short_logp top_k(2-i/N)+_take_rare_rows,
    # _cumsum_axis1(..., fast=True) вперед та назад [:, ::-1, :] на B=2, T=8192)
    N_ce, d_ce, V_ce, K_ce, C_ce = 8320, 32, 128, 32, 512
    rng_c = np.random.RandomState(404)
    h_ce = (rng_c.randn(N_ce, d_ce) * 0.25).astype(np.float32)
    W_ce = (rng_c.randn(V_ce, d_ce) * 0.25).astype(np.float32)
    y_ce = (rng_c.randint(0, K_ce, size=(N_ce,))).astype(np.int32)
    rare_pos = np.linspace(0, N_ce - 1, 380, dtype=int)  # < C_ce=512 аж до N>8192 -> rare_drop=0 і немає дублікатів top_k
    y_ce[rare_pos] = K_ce + (np.arange(rare_pos.size) % (V_ce - K_ce - 1))
    sv_ids = np.arange(K_ce, dtype=np.int32)
    sv_pos = np.full((V_ce,), K_ce, dtype=np.int32)
    sv_pos[:K_ce] = np.arange(K_ce, dtype=np.int32)
    sv_mask = np.zeros((V_ce,), dtype=np.float32)
    sv_mask[:K_ce] = -1e9
    sv_mask[V_ce - 1] = -1e9
    sc_ce = {
        "K": K_ce, "bucket": V_ce - 1, "prior0": np.float32(0.0),
        "sv_ids": sv_ids, "sv_pos": sv_pos, "sv_mask": sv_mask,
        "rare_cap": float(C_ce) / float(N_ce), "rare_min": C_ce, "rare_max": C_ce,
    }
    x_cs = (rng_c.randn(2, 8192, 2) * 0.05).astype(np.float32)
    ce_args = (put(h_ce, mesh, R), put(W_ce, mesh, R), put(y_ce, mesh, R), put(x_cs, mesh, R))

    def _ce_b2_fn(hh, WW, yy, xcs):
        def sl_loss(h_):
            lp, st = ce.short_logp(h_, WW, yy, sc_ce, ch=64, gather_bwd=True, rare_capacity=C_ce)
            return jnp.mean(-lp), (lp, st["rare_drop"])
        (l_val, (lp_v, rdrop)), dh_v = jax.value_and_grad(sl_loss, has_aux=True)(hh)
        cs_fwd = fsp._cumsum_axis1(xcs, fast=True, chunk=128)
        cs_rev = fsp._cumsum_axis1(xcs[:, ::-1, :], fast=True, chunk=128)[:, ::-1, :]
        return l_val, lp_v[:64], rdrop, jnp.sum(dh_v * dh_v), dh_v[:32], cs_fwd[:, -1, :], cs_rev[:, 0, :]

    j_ce_b2 = jax.jit(smap(_ce_b2_fn, mesh, (R, R, R, R), (R,) * 7))
    # Точний numpy еталон двоступеневої короткої/повної крос-ентропії (без loop_map)
    hb_f = _bf16_round_np(h_ce)
    Wb_f = _bf16_round_np(W_ce)
    Ws_f = np.concatenate([Wb_f[:K_ce], Wb_f[V_ce - 1:V_ce]], axis=0)
    lo_s = hb_f @ Ws_f.T
    m_s = lo_s.max(axis=1, keepdims=True)
    lse_s = np.log(np.exp(lo_s - m_s).sum(axis=1)) + m_s[:, 0]
    ys_np = sv_pos[y_ce]
    ly_s = (hb_f * Ws_f[ys_np]).sum(axis=1)
    logp_ref = ly_s - lse_s
    rare_mask = ys_np == K_ce
    lo_r = hb_f[rare_mask] @ Wb_f.T + sv_mask[None, :]
    m_r = lo_r.max(axis=1, keepdims=True)
    lse_r = np.log(np.exp(lo_r - m_r).sum(axis=1)) + m_r[:, 0]
    ly_r = (hb_f[rare_mask] * Wb_f[y_ce[rare_mask]]).sum(axis=1) + sv_mask[y_ce[rare_mask]]
    logp_ref[rare_mask] += ly_r - lse_r
    with _on_cpu():
        def _cpu_sl(h_):
            lp, _ = ce.short_logp(h_, jnp.asarray(W_ce), jnp.asarray(y_ce), sc_ce, ch=64, gather_bwd=False,
                                  rare_capacity=C_ce)
            return jnp.mean(-lp)
        dh_cpu = np.asarray(jax.grad(_cpu_sl)(jnp.asarray(h_ce)), np.float64)
    cs_all = x_cs.astype(np.float64).sum(axis=1)
    out["ce_cumsum_b2"] = (
        _with_jits(lambda: j_ce_b2(*ce_args), [(j_ce_b2, ce_args)]),
        {"loss": {"want": np.float64(np.mean(-logp_ref)), "sharded": False, "tol": 2e-3},
         "lp64": {"want": logp_ref[:64], "sharded": False, "tol": 2e-3},
         "rare_drop": {"want": np.float64(0.0), "sharded": False, "tol": 1e-6},
         "dh_n2": {"want": np.float64(np.sum(dh_cpu * dh_cpu)), "sharded": False, "tol": 5e-3},
         "dh32": {"want": dh_cpu[:32], "sharded": False, "tol": 5e-3},
         "cs_fwd": {"want": cs_all, "sharded": False, "tol": 1e-4},
         "cs_rev": {"want": cs_all, "sharded": False, "tol": 1e-4}},
    )

    # 13. opt_split_trace_index: SplitOpt (main5.icfg) із traced i_off = 3*(c*El+j) всередині smap на W ядрах
    d_o, hf_o = 4, 8
    fish1_sd = {"down": jax.ShapeDtypeStruct((hf_o, d_o), BF), "norm": jax.ShapeDtypeStruct((d_o,), BF),
                "up": jax.ShapeDtypeStruct((d_o, hf_o), BF)}
    so_chk = osp.SplitOpt(fish1_sd, jax.ShapeDtypeStruct((d_o, E), BF), E, 1, d_o, main5.icfg("bf16"),
                          jit=lambda f: f, mixu=jax.ShapeDtypeStruct((d_o,), BF))
    qf_o, qr_o = so_chk.seed_offsets(None, None)
    rng_o = np.random.RandomState(505)
    with _on_cpu():
        f_p = {"down": (rng_o.randn(E, hf_o, d_o) * 0.1).astype(np.float32),
               "norm": (1.0 + rng_o.randn(E, d_o) * 0.05).astype(np.float32),
               "up": (rng_o.randn(E, d_o, hf_o) * 0.1).astype(np.float32)}
        f_p = {k: jnp.asarray(v, BF) for k, v in f_p.items()}
        f_g = {"down": jnp.asarray((rng_o.randn(E, hf_o, d_o) * 0.05).astype(np.float32), BF),
               "norm": jnp.asarray((rng_o.randn(E, d_o) * 0.05).astype(np.float32), BF).at[0].set(0),
               "up": jnp.asarray((rng_o.randn(E, d_o, hf_o) * 0.05).astype(np.float32), BF)}
        r_p = jnp.asarray((rng_o.randn(d_o, E) * 0.05).astype(np.float32), BF)
        r_g = jnp.asarray((rng_o.randn(d_o, E) * 0.02).astype(np.float32), BF)
        u_p = jnp.asarray((rng_o.randn(d_o) * 0.1).astype(np.float32), BF)
        u_g = jnp.asarray((rng_o.randn(d_o) * 0.03).astype(np.float32), BF)
        sm_init = so_chk.init_small()
        fm_init, fcs_init = jax.tree_util.tree_map(
            np.asarray, jax.vmap(lambda dn, nm, up: so_chk.init_fish({"down": dn, "norm": nm, "up": up}))(
                f_p["down"], f_p["norm"], f_p["up"]))
        rm_init, rcs_init = so_chk.init_router({"w": r_p})
        um_init, ucs_init = so_chk.init_mixu({"w": u_p})

    sit_o = np.asarray([0.2, -0.3, 0.5, -0.1], dtype=np.float32)
    lr_o = np.float32(6e-4)
    loss_o = np.float32(3.25)

    def _opt_smap_step(sm, fp, fg, fm, fcs, rp, rg, rm, rcs, up_, ug_, um, ucs):
        sm1 = so_chk.prep(sm, jnp.float32(loss_o), sit_o, lr_o, jnp.int32(0))
        c = lax.axis_index(AX).astype(jnp.int32)
        p2s, m2s, cs2s, parts, ds_f = [], [], [], [], jnp.zeros((), jnp.int32)
        for j in range(El):
            f_idx = c * jnp.int32(El) + jnp.int32(j)
            p_j = {k: fp[k][j] for k in osp.FKEYS}
            g_j = {k: fg[k][j] for k in osp.FKEYS}
            m_j = {k: fm[k][j] for k in fm}
            cs_j = {k: fcs[k][j] for k in fcs}
            p2, m2, cs2, prt, d_ = so_chk.fish(p_j, g_j, m_j, cs_j, sm1, jnp.int32(3) * f_idx,
                                               jnp.int32(qf_o) * f_idx, lr_o)
            p2s.append(p2); m2s.append(m2); cs2s.append(cs2); parts.append(prt); ds_f = ds_f + d_
        stack = lambda ts: {k: jnp.stack([t[k] for t in ts]) for k in ts[0]}
        pf_cat = {k: jnp.concatenate([jnp.moveaxis(pr[k], -1, 0) for pr in parts], axis=0) for k in parts[0]}
        # Роутер + mix_u + all_gather таблиць фішок -> merge (точний аналог merge_fin_r_local через osp.merge_sharded)
        r2, rm2, rcs2, rprt, d_r = so_chk.router({"w": rp}, {"w": rg}, rm, rcs, sm1,
                                                 jnp.int32(osp.router_off(E, 0)), jnp.int32(E * qf_o), lr_o)
        u2, um2, ucs2, uprt, d_u = so_chk.mixu({"w": up_}, {"w": ug_}, um, ucs, sm1,
                                               jnp.int32(osp.mixu_off(E, 1)), jnp.int32(E * qf_o + qr_o), lr_o)
        out_sm = osp.merge_sharded(sm1, [pf_cat], [ds_f], [rprt, uprt], [d_r, d_u], E, E, AX, main5.icfg("bf16"),
                                   offs=(osp.router_off(E, 0), osp.mixu_off(E, 1)))
        return (stack(p2s)["up"], stack(p2s)["down"], out_sm["s"], out_sm["seed_t"],
                out_sm["rel"], out_sm["gidx"], r2["w"], u2["w"])

    to_np = lambda t: jax.tree_util.tree_map(np.asarray, t)
    opt_in = (put(to_np(sm_init), mesh, R), put(to_np(f_p), mesh, S), put(to_np(f_g), mesh, S), put(to_np(fm_init), mesh, S),
              put(to_np(fcs_init), mesh, S), put(to_np(r_p), mesh, R), put(to_np(r_g), mesh, R), put(to_np(rm_init), mesh, R),
              put(to_np(rcs_init), mesh, R), put(to_np(u_p), mesh, R), put(to_np(u_g), mesh, R), put(to_np(um_init), mesh, R), put(to_np(ucs_init), mesh, R))
    j_opt = jax.jit(smap(_opt_smap_step, mesh, (R, S, S, S, S, R, R, R, R, R, R, R, R), (S, S, R, R, R, R, R, R)))
    with _on_cpu():
        def _opt_ref_cpu(sm_in, fp_in, fg_in, fm_in, fcs_in, rp_in, rg_in, rm_in, rcs_in, up_in, ug_in, um_in, ucs_in):
            sm_r = so_chk.prep(sm_in, jnp.float32(loss_o), jnp.asarray(sit_o, F32), jnp.float32(lr_o), jnp.int32(0))
            prts_r, ds_r, ups_r, dns_r = [], [], [], []
            for f_idx in range(E):
                p2, _, _, prt, d_ = so_chk.fish({k: fp_in[k][f_idx] for k in osp.FKEYS},
                                                {k: fg_in[k][f_idx] for k in osp.FKEYS},
                                                {k: fm_in[k][f_idx] for k in fm_in},
                                                {k: fcs_in[k][f_idx] for k in fcs_in},
                                                sm_r, jnp.int32(3 * f_idx), jnp.int32(qf_o * f_idx), jnp.float32(lr_o))
                ups_r.append(p2["up"]); dns_r.append(p2["down"])
                prts_r.append(prt); ds_r.append(d_)
            r2_r, _, _, rprt_r, dr_r = so_chk.router({"w": rp_in}, {"w": rg_in}, rm_in, rcs_in, sm_r,
                                                     jnp.int32(osp.router_off(E, 0)), jnp.int32(E * qf_o), jnp.float32(lr_o))
            u2_r, _, _, uprt_r, du_r = so_chk.mixu({"w": up_in}, {"w": ug_in}, um_in, ucs_in, sm_r,
                                                   jnp.int32(osp.mixu_off(E, 1)), jnp.int32(E * qf_o + qr_o), jnp.float32(lr_o))
            return sm_r, prts_r, ds_r, jnp.stack(ups_r), jnp.stack(dns_r), r2_r, rprt_r, dr_r, u2_r, uprt_r, du_r
        _cpu_dev = [d for d in jax.devices() if d.platform == "cpu"]
        _cpu_dev = _cpu_dev[0] if _cpu_dev else jax.devices("cpu")[0]
        sm_ref, _prts, _ds, _up_s, _dn_s, r2_ref, rprt_ref, dr_ref, u2_ref, uprt_ref, du_ref = jax.jit(
            _opt_ref_cpu, device=_cpu_dev
        )(sm_init, f_p, f_g, fm_init, fcs_init, r_p, r_g, rm_init, rcs_init, u_p, u_g, um_init, ucs_init)
        parts_ref = [(3 * f_idx, _prts[f_idx], _ds[f_idx]) for f_idx in range(E)]
        parts_ref.append((osp.router_off(E, 0), rprt_ref, dr_ref))
        parts_ref.append((osp.mixu_off(E, 1), uprt_ref, du_ref))
        sm_ref2 = jax.jit(lambda s_: instinct.finish(s_, main5.icfg("bf16")), device=_cpu_dev)(
            so_chk.merge(sm_ref, parts_ref)
        )
        up_ref = np.asarray(_up_s, np.float64)
        dn_ref = np.asarray(_dn_s, np.float64)

    out["opt_split_trace_index"] = (
        _with_jits(lambda: j_opt(*opt_in), [(j_opt, opt_in)]),
        {"up": {"want": np.stack(up_ref), "sharded": True, "tol": 1e-4},
         "down": {"want": np.stack(dn_ref), "sharded": True, "tol": 1e-4},
         "s": {"want": np.asarray(sm_ref2["s"], np.float64), "sharded": False, "tol": 1e-5},
         "seed_t": {"want": np.asarray(sm_ref2["seed_t"], np.int64), "sharded": False, "mode": "exact_int"},
         "rel": {"want": np.asarray(sm_ref2["rel"], np.float64), "sharded": False, "tol": 1e-4},
         "gidx": {"want": np.asarray(sm_ref2["gidx"], np.int64), "sharded": False, "mode": "exact_int"},
         "router": {"want": np.asarray(r2_ref["w"], np.float64), "sharded": False, "tol": 1e-4},
         "mix_u": {"want": np.asarray(u2_ref["w"], np.float64), "sharded": False, "tol": 1e-4}},
    )

    # 14. stop_grad_vjp_fresh: stop_gradient не протікає, custom_vjp apply2 == apply2_fwd/bwd_with_r1, fresh_fish PRNG
    rng_v = np.random.RandomState(606)
    with _on_cpu():
        v_up = jnp.asarray((rng_v.randn(32, 64) * 0.2).astype(np.float32), BF)
        v_dn = jnp.asarray((rng_v.randn(64, 32) * 0.2).astype(np.float32), BF)
        v_xe = jnp.asarray((rng_v.randn(16, 32) * 0.3).astype(np.float32), BF)
        v_gw = jnp.asarray((rng_v.randn(16) * 0.5).astype(np.float32), F32)
        v_sg = jnp.asarray((rng_v.randn(32) * 0.4).astype(np.float32), F32)
        _, vjp_cpu = jax.vjp(lambda u, d, x, g: fsp.apply2(u, d, x, g, BF, False, True), v_up, v_dn, v_xe, v_gw)
        gu_w, _, _, ggw_w = vjp_cpu(jnp.ones((16, 32), F32))
        sg_np = tuple(np.asarray(a) for a in (v_up, v_dn, v_xe, v_gw, v_sg))
        ff_np = np.asarray(jax.random.PRNGKey(12345))
    sg_in = tuple(put(a, mesh, R) for a in sg_np)
    ff_key = put(ff_np, mesh, R)

    def _sg_vjp(up_, dn_, xe_, gw_, x_sg):
        (_, vjp_a) = jax.vjp(lambda u, d, x, g: fsp.apply2(u, d, x, g, BF, False, True), up_, dn_, xe_, gw_)
        dy = jnp.ones((16, 32), F32)
        gu_a, gd_a, gxe_a, ggw_a = vjp_a(dy)
        _, r1 = fsp.apply2_fwd_with_r1(up_, dn_, xe_, gw_, BF)
        gu_b, gd_b, gxe_b, ggw_b = fsp.apply2_bwd_with_r1(up_, dn_, xe_, gw_, r1, dy, BF, False, True)
        diff_vjp = jnp.maximum(jnp.max(jnp.abs(gu_a.astype(F32) - gu_b.astype(F32))),
                               jnp.maximum(jnp.max(jnp.abs(gd_a.astype(F32) - gd_b.astype(F32))),
                                           jnp.maximum(jnp.max(jnp.abs(gxe_a.astype(F32) - gxe_b.astype(F32))),
                                                       jnp.max(jnp.abs(ggw_a - ggw_b)))))
        # Перевірка stop_gradient (не має пропускати x*3 у похідну)
        sg_grad = jax.grad(lambda z: jnp.sum(z * lax.stop_gradient(z * jnp.float32(3.0) + jnp.float32(1.0))))(x_sg)
        return diff_vjp, gu_a.astype(F32), ggw_a, sg_grad

    def _fresh_fish(key):
        c = lax.axis_index(AX)
        k = jax.random.fold_in(key, c)
        return (jax.random.normal(k, (El, 32, 64), F32) * jnp.float32(64 ** -0.5)).astype(BF)

    j_sg_vjp = jax.jit(smap(_sg_vjp, mesh, (R,) * 5, (R, R, R, R)))
    j_ff = jax.jit(smap(_fresh_fish, mesh, (R,), S))
    sg_w = np.asarray(v_sg, np.float64) * 3.0 + 1.0
    out["stop_grad_vjp_fresh"] = (
        _with_jits(lambda: j_sg_vjp(*sg_in) + (j_ff(ff_key),), [(j_sg_vjp, sg_in), (j_ff, (ff_key,))]),
        {"vjp_diff": {"want": np.float64(0.0), "sharded": False, "tol": 1e-5},
         "gu": {"want": np.asarray(gu_w, np.float64), "sharded": False, "tol": 2e-2},
         "ggw": {"want": np.asarray(ggw_w, np.float64), "sharded": False, "tol": 5e-3},
         "sg_grad": {"want": sg_w, "sharded": False, "tol": 1e-5},
         "fresh_prng": {"mode": "distinct_shards", "std_min": 0.05, "std_max": 0.25, "min_diff": 0.05}},
    )
    return out


def evaluate_results(checks, outputs):
    """Оцінити вже пораховані виходи (з run_jobs або прямих викликів) по ВСІХ шардів. → {назва: словник}."""
    res = {}
    for name, (_, spec) in checks.items():
        if name not in outputs:
            res[name] = {"ok": False, "err": None, "exc": "не запущено"}
            continue
        val = outputs[name]
        if isinstance(val, dict) and "exc" in val:
            res[name] = {"ok": False, "err": None, "exc": val["exc"]}
            continue
        try:
            if isinstance(spec, dict) and "want" in spec or (isinstance(spec, dict) and spec.get("mode") == "distinct_shards"):
                r = _check_leaf(val, spec)
                res[name] = r
            else:
                if not isinstance(val, (tuple, list)) or len(val) != len(spec):
                    raise ValueError(f"очікувалось {len(spec)} виходів, отримано {type(val).__name__}")
                subs = {}
                warns = []
                max_err, max_sdiff, min_sh, ok_all = 0.0, 0.0, 1 << 30, True
                for (sub_k, sub_rule), sub_arr in zip(spec.items(), val):
                    sr = _check_leaf(sub_arr, sub_rule)
                    subs[sub_k] = {"ok": sr["ok"], "err": sr["err"], "shard_diff": sr["shard_diff"]}
                    ok_all = ok_all and sr["ok"]
                    if np.isfinite(sr["err"]):
                        max_err = max(max_err, float(sr["err"]))
                    else:
                        max_err = float("inf")
                    if np.isfinite(sr["shard_diff"]):
                        max_sdiff = max(max_sdiff, float(sr["shard_diff"]))
                    else:
                        max_sdiff = float("inf")
                    min_sh = min(min_sh, int(sr["shards"]))
                    wa = sub_rule.get("warn_above")
                    if wa is not None and np.isfinite(sr["err"]) and sr["err"] > wa:
                        warns.append(f"{sub_k}={sr['err']:.2e}")
                res[name] = {"ok": ok_all, "err": max_err, "shard_diff": max_sdiff, "shards": min_sh,
                             **({"warn": ",".join(warns)} if warns else {}),
                             "sub": subs}
        except Exception as e:  # noqa: BLE001
            res[name] = {"ok": False, "err": None, "exc": f"{type(e).__name__}: {e}"[:300]}
    return res


def evaluate(checks):
    """Запустити й оцінити всі перевірки послідовно (зручно для тестів та окремого запуску)."""
    outputs = {}
    for k, (fn, _) in checks.items():
        try:
            outputs[k] = fn()
        except Exception as e:  # noqa: BLE001
            outputs[k] = {"exc": f"{type(e).__name__}: {e}"[:300]}
    return evaluate_results(checks, outputs)


def main():
    ap = argparse.ArgumentParser(description="Апаратна самоперевірка ризикових місць memarch перед тренуванням")
    ap.add_argument("--mesh", type=int, default=64, help="кількість ядер / віртуальних пристроїв (на trn2: 64)")
    ap.add_argument("--parallel", type=int, default=1, help="1 — компілювати й ганяти всі перевірки паралельно")
    ap.add_argument("--coll", type=int, default=1, help="1 — ще й запустити перевірки trn/coll_check.py")
    ap.add_argument("--prep_len", type=int, default=2599, help="реальна довжина L_prep для coll_check")
    a = ap.parse_args()

    from trn import coll_check, meshstep2 as ms2

    devs = jax.devices()
    assert len(devs) >= a.mesh, f"потрібно {a.mesh} пристроїв, доступно {len(devs)} ({jax.default_backend()})"
    mesh = ms.make_mesh(devs[:a.mesh])
    print(f"chip_check: backend={jax.default_backend()}, W={a.mesh}, parallel={a.parallel}", flush=True)

    t0 = time.perf_counter()
    checks = build(mesh)
    coll = coll_check.build(mesh, [a.prep_len, 2560]) if a.coll else {}
    outputs = {}
    times = {}

    if a.parallel:
        import threading
        def _run(k, fn):
            ts = time.perf_counter()
            try:
                out = fn()
                jax.block_until_ready(out)
                outputs[k] = out
            except Exception as e:  # noqa: BLE001
                outputs[k] = {"exc": f"{type(e).__name__}: {e}"[:300]}
            times[k] = round(time.perf_counter() - ts, 2)
        ths = [threading.Thread(target=_run, args=(k, fn), daemon=True) for k, (fn, _) in checks.items()]
        for th in ths:
            th.start()
        for th in ths:
            th.join()
    else:
        for k, (fn, _) in checks.items():
            ts = time.perf_counter()
            try:
                out = fn()
                jax.block_until_ready(out)
                outputs[k] = out
            except Exception as e:  # noqa: BLE001
                outputs[k] = {"exc": f"{type(e).__name__}: {e}"[:300]}
            times[k] = round(time.perf_counter() - ts, 2)

    res = evaluate_results(checks, outputs)
    bad = 0
    for k, r in res.items():
        st = "WARN" if (r["ok"] and r.get("warn")) else ("OK  " if r["ok"] else "FAIL")
        if not r["ok"]:
            bad += 1
        info = r.get("exc") or (f"err={r['err']:.2e} sdiff={r.get('shard_diff', 0):.1e} sh={r.get('shards', 0)}"
                                + (f" [{r['warn']}]" if r.get("warn") else ""))
        print(f"  {st} {k:24s} ({times.get(k, 0.0):5.2f}s)  {info}", flush=True)

    if coll:
        tc0 = time.perf_counter()
        cr = coll_check.evaluate(coll)
        print(f"coll_check ({time.perf_counter() - tc0:.2f}s):", flush=True)
        for k, r in cr.items():
            st = "OK  " if r["ok"] else ("INFO" if k.startswith("psum_in_") else "FAIL")
            if not r["ok"] and (k.startswith("gather_") or k == "pmean_scalar"):
                bad += 1
            info = r.get("exc") or f"err={r['err']:.2e} sdiff={r.get('shard_diff', 0):.1e} sh={r.get('shards', 0)}"
            print(f"  {st} {k:24s}  {info}", flush=True)

    tot = round(time.perf_counter() - t0, 2)
    print(f"Разом: {len(res)} перевірок chip_check + {len(coll)} coll_check за {tot:.2f} с; помилок={bad}", flush=True)
    raise SystemExit(2 if bad else 0)


if __name__ == "__main__":
    main()
