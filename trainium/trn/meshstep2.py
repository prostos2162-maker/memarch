"""Крок на сітці ядер, версія 2 (сесія 10). Та сама математика, що meshstep.MeshStep (паритет — tests/test_meshstep2.py),
інший розклад роботи й даних. Що змінено і чому (сесія 9: 1244 мс = стовбур 599, хвіст 250, fish_bwd 200, fish 98, opt 78):

  стовбур   один колектив (pmean квантиля якорів — без нього не та математика). Решта, що раніше йшла pmean окремими
            колективами (8 шт.: статистики, sit, rtn), тепер — один упакований вектор НА ЯДРО (S), середнє рахує
            програма Instinct одним all_gather разом з усім іншим. rtn і так однаковий на всіх ядрах (з pmean
            квантиля і спільного tau) → без pmean. Доданок легкої голови (lh заморожений → стала для фішок) рахується
            тут, тож у хвіст не їде lh (42 МБ/ядро). x = xy[:, :-1] — всередині (без окремої програми _xcut).
  фішки     fishsplit.route2/apply2/combine2: жодного розсіювання (scatter) ні вперед, ні назад — збирання рядків за
            картою місць slot (побітово ті самі числа, tests/test_fishsplit2.py); вхід фішки xe = bf16(xg·norm)
            рахується на ядрі слів (norm усіх фішок — all_gather 0.6 МБ) → у all_to_all їде bf16, а не f32;
            градієнт dh[tok] (bf16) і dxe (bf16) — теж bf16 (ті самі біти, що раніше в f32-контейнері);
            aux/load — на ядро (S), без pmean.
  хвіст     градієнт рахується ВСЕРЕДИНІ shard_map від локальної втрати ÷W (= градієнт середнього по ядрах) →
            нуль колективів (було ~25 pmean уперед + їхні транспозиції назад). Скаляри — упакований вектор на ядро.
  fish_bwd  + норми градієнтів кожної фішки (була окрема програма gnorm, що перечитувала всі градієнти).
  Instinct  таблиці стану (small) ЖИВУТЬ НА ЯДРАХ (копія на кожному): раніше щокроку ~20 numpy-масивів їхали на 64 ядра
            (×2 виклики) і ще ~7 таблиць поверталися на хост для злиття. Тепер: prep (втрата й sit — середнє упакованих
            векторів одним all_gather, на ядрі) → upd_fish → upd_router → merge_fin (злиття стовпців і finish на ядрі).
            Хост читає лише одне число втрати (для відкатника) — один синхрон на крок.
  крок      без block_until_ready між фазами (timing=False): програми йдуть у чергу одна за одною, хост чекає лише
            втрату в кінці; timing=True — як раніше, з часом фаз (для діагностики).
"""
import contextlib
import dataclasses
import functools
import os
import threading
import time

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax
from jax.sharding import NamedSharding, PartitionSpec as P

from memarch_jax import model, ce, instinct, induct
from memarch_jax.prims import rmsnorm
from . import fishsplit as fsp
from . import opt_split as osp
from .meshstep import smap, put, _QDist, AX, FKEYS, Timing
from .rollback import Rollback

F32 = jnp.float32
TAIL_CE_COMPACT_ROWS = 1536
import os as _os
FAULT_PREP_ZERO = _os.environ.get("MEMARCH_FAULT_PREP_ZERO", "0") == "1"   # тест сторожа втрати: prep бачить нулі
# 18.11: середнє по ядрах для Instinct prep рахує хост (на trn2 mean_over_cores у prep давав нулі). 0 — старий шлях.
PREP_HOST = _os.environ.get("MEMARCH_PREP_HOST", "1") == "1" and not FAULT_PREP_ZERO
# RNK_P2: два проходи Instinct для fish.down/up (inst_nki.rows_rc + apply_c), коли всі cs > 0; інакше — звичайна програма
P2_ON = _os.environ.get("RNK_P2", "0") == "1" and _os.environ.get("RNK", "0") == "1"
NOPP_ON = P2_ON and _os.environ.get("RNK_NOPP", "0") == "1"
# RNK_DIAG=1: діагностика фази оптимізатора в живий лог ([optdiag]): програма кроку, час host_mean, час програми
# (лише на кроках RNK_DIAG_STEPS / кожні RNK_DIAG_EVERY — там крок синхронізується), звіряння з еталонною програмою
# fused (стара математика) на кроках RNK_DIAG_CMP. Без прапорця — нічого не змінюється.
DIAG_ON = _os.environ.get("RNK_DIAG", "0") == "1"
DIAG_STEPS = {int(x) for x in _os.environ.get("RNK_DIAG_STEPS", "2,3,4,5,10,20").split(",") if x}
DIAG_EVERY = int(_os.environ.get("RNK_DIAG_EVERY", "100"))
DIAG_CMP = {int(x) for x in _os.environ.get("RNK_DIAG_CMP", "3,4").split(",") if x}
SIM_MS = {"fused_p2": 6.281, "fused_p2n": 6.281, "fused": 13.59}     # perf_sim (ПК) — для розриву sim↔чип


def _diag(msg):
    print("[optdiag] " + msg, flush=True)


_TRUNK_ONLY_REST = frozenset(("emb", "ind_in_g", "light_a", "light_b", "l_norm", "l_head0", "l_head1", "prev_g"))


def put_zeros(shape, dtype, mesh, spec):
    """Нулі на сітці БЕЗ виділення W×локальної форми на хості (при spec=P(AX) — один локальний буфер на всі W ядер)."""
    sh = NamedSharding(mesh, spec)
    shape = tuple(int(x) for x in shape)
    dt = np.dtype(dtype)
    devs = list(mesh.devices.flat)
    W = len(devs)
    is_sharded = bool(spec) and spec[0] is not None and len(shape) >= 1 and shape[0] % W == 0
    loc_shape = ((shape[0] // W,) + shape[1:]) if is_sharded else shape
    loc = np.zeros(loc_shape, dtype=dt)
    bufs = [jax.device_put(loc, d) for d in devs]
    return jax.make_array_from_single_device_arrays(shape, sh, bufs)


@jax.jit
def _diag_cmp(new_l, ref_l, old_l, new_f, ref_f):
    """Звіряння нового оновлення з еталонним на пристрої → скаляри (без копіювання ваг на хост)."""
    out = {}
    for k in ("down", "up", "norm"):
        if k not in new_l:
            continue
        a, b, o = new_l[k], ref_l[k], old_l[k]
        ab = jax.lax.bitcast_convert_type(a, jnp.uint16).astype(jnp.int32)
        bb = jax.lax.bitcast_convert_type(b, jnp.uint16).astype(jnp.int32)
        du, dr = a.astype(jnp.float32) - o.astype(jnp.float32), b.astype(jnp.float32) - o.astype(jnp.float32)
        out["p." + k] = jnp.stack([jnp.mean((ab == bb).astype(jnp.float32)), jnp.max(jnp.abs(ab - bb)).astype(jnp.float32),
                                   jnp.sum(jnp.abs(du - dr)) / (jnp.sum(jnp.abs(dr)) + 1e-30),
                                   jnp.sum(du * dr) / jnp.sqrt(jnp.sum(du * du) * jnp.sum(dr * dr) + 1e-30)])
    nm, nc = new_f
    rm, rc = ref_f
    for k in nm:
        x, y = nm[k], rm[k]
        if x.dtype == jnp.bfloat16:
            out["m." + k] = jnp.mean((jax.lax.bitcast_convert_type(x, jnp.uint16) == jax.lax.bitcast_convert_type(y, jnp.uint16)).astype(jnp.float32))
        else:
            out["m." + k] = jnp.max(jnp.abs(x.astype(jnp.float32) - y.astype(jnp.float32)) / (jnp.abs(y.astype(jnp.float32)) + 1e-30))
    for k in nc:
        x, y = nc[k].astype(jnp.float32), rc[k].astype(jnp.float32)
        out["cs." + k] = jnp.max(jnp.abs(x - y) / (jnp.abs(y) + 1e-30))
    return out     # RNK_NOPP: запис без Σp² на кроках без перерахунку rel


def compact_tail_ce_eligible(xy, prep, cfg, consts):
    """Перевірка перед device_put, на тих самих цілях і шардах, що у хвості."""
    N = cfg.B * cfg.T
    sc = consts["sc"]
    if ce.short_rare_capacity(N, sc) <= TAIL_CE_COMPACT_ROWS:
        return False
    y = xy[:, 1:]
    if getattr(cfg, "remind_blank", False) and isinstance(prep, dict) and "rem_y" in prep:
        y = np.where(prep["rem"] > 0, prep["rem_y"].astype(y.dtype), y)
    rare = sc["sv_pos"][y] == sc["K"]
    return bool(np.all(rare.reshape(-1, N).sum(1) <= TAIL_CE_COMPACT_ROWS))


def _scatter_add_bf16(idx_i32, val_bf16, n_out, chunk=2048):
    """Точний BF16 one-hot matmul з F32-накопиченням замість F32 scatter-add (~4x швидше на TensorEngine trn2)."""
    idx_f = idx_i32.astype(F32)
    parts = []
    for c0 in range(0, n_out, chunk):
        c1 = min(c0 + chunk, n_out)
        row = jnp.arange(c0, c1, dtype=F32)[:, None]
        oh = (row == idx_f[None, :]).astype(jnp.bfloat16)
        parts.append(lax.dot_general(oh, val_bf16, (((1,), (0,)), ((), ())), preferred_element_type=F32))
    return jnp.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]


def _scatter_add_exact(idx_i32, val, n_out, chunk=2048):
    """06.12: Σ val[t] у рядок idx[t] (рядки ≥ n_out — відкинути) БЕЗ scatter-add: BF16 one-hot matmul з F32-накопиченням
    на розкладі val = hi + lo (hi = bf16(val), lo = bf16(val − hi)): похибка доданка ≤ 2^-17 відносно (для bf16 val lo = 0
    і результат точний до порядку F32-сум). Причина: neuronx-cc 2.28 залежно від контексту хибно оптимізує scatter-add з
    повторними індексами (BIRSim: ∂mix_w у jit(tl) relerr 0.63, див. _tmp/oob_report.md)."""
    if val.dtype == jnp.bfloat16:
        return _scatter_add_bf16(idx_i32, val, n_out, chunk)
    v = val.astype(F32)
    hi = v.astype(jnp.bfloat16)
    lo = (v - hi.astype(F32)).astype(jnp.bfloat16)
    d_ = v.shape[1]
    both = _scatter_add_bf16(idx_i32, jnp.concatenate([hi, lo], axis=1), n_out, chunk)    # один матмул шириною 2d
    return both[:, :d_] + both[:, d_:]


def make_emb_compact(svslot, V, K, W, EC, d, RG16, axis=None, bf16_mm=False, stripe=False):
    """REC=1 (див. Block2): локальний (T,d) градієнт рядків emb слів x цього ядра → (V/W, d) f32 — свій шард
    рядків суми по всіх ядрах. Виклик усередині shard_map по осі axis (AX).
    stripe=True (REMB=1, 04.12): шард idx володіє рядками id % W == idx (loc = id // W) замість суміжних блоків
    (id // Rs) — знижує пік рідкісних id на шард з 585 до 52 на реальному тексті. 08.12: синтетика нагадувань (випадкові
    слова з усього словника) давала до 168 на КОЖНОМУ синтетичному кроці → місткість гарантує завантажувач (data.EmbFit)."""
    _svslot, _Ve, _Ke, _EC, _Rse = svslot, V, K, EC, V // W
    AX_ = AX if axis is None else axis
    # RSB=1 (speed2, 06.12): за RG16=1 gsv і snd однаково округлюються до bf16 перед psum/all_to_all, тому
    # hi+lo (_scatter_add_exact, 2 ширини d) зайвий — один BF16 one-hot матмул з F32-накопиченням (половина FLOP).
    if RG16 and os.environ.get("RSB", "0") == "1":
        bf16_mm = True
    # RSV=1 (speed2, 06.12): часті рядки потрібні ядру лише свої (≈K/W) → psum_scatter (reduce-scatter) рядків,
    # переставлених за власником, замість psum усіх K рядків (all-reduce K×d) + вибірки. Сума та сама.
    _rsv = os.environ.get("RSV", "0") == "1"
    if _rsv:
        _svi = np.full(_Ke, -1, np.int64)
        _m = _svslot < _Ke
        _svi[_svslot[_m]] = np.nonzero(_m)[0]                       # слот → id слова
        _own = (_svi % W) if stripe else (_svi // _Rse)
        _cnt = np.bincount(_own, minlength=W)
        _Cm = int(_cnt.max())
        _pos = np.zeros(_Ke, np.int64)
        for w_ in range(W):
            ks = np.nonzero(_own == w_)[0]
            _pos[ks] = np.arange(len(ks))
        _perm = np.full(W * _Cm, _Ke, np.int32)                    # переставлений рядок → слот (K = нуль)
        _perm[_own * _Cm + _pos] = np.arange(_Ke)
        _ids = np.arange(_Ve).reshape(_Rse, W).T if stripe else np.arange(_Ve).reshape(W, _Rse)
        _sl = _svslot[_ids]                                        # (W, Rs) слот локального рядка
        _lp = np.where(_sl < _Ke, _pos[np.minimum(_sl, _Ke - 1)], _Cm).astype(np.int32)   # (W, Rs) → 0.._Cm
    def f(xs, du):
        du_b = du.astype(jnp.bfloat16) if bf16_mm else None
        du_f = None if bf16_mm else du.astype(F32)
        svs = jnp.asarray(_svslot)[xs]                             # (T,) K — рідкісне
        rare = svs == _Ke
        # (1) часті: psum компактних рядків
        if bf16_mm:
            gsv = _scatter_add_bf16(svs, du_b, _Ke)
        else:
            gsv = _scatter_add_exact(svs, du_f, _Ke)                 # 06.12: без scatter-add (svs = _Ke — рідкісні, відкидаються)
        if _rsv:
            gs_ = gsv.astype(jnp.bfloat16) if RG16 else gsv
            gp = jnp.concatenate([gs_, jnp.zeros((1, d), gs_.dtype)], axis=0)[jnp.asarray(_perm)]   # (W·Cm, d)
            gown = lax.psum_scatter(gp, AX_, scatter_dimension=0, tiled=True)                      # (Cm, d)
            gz = jnp.concatenate([gown, jnp.zeros((1, d), gown.dtype)], axis=0)
            lp = lax.dynamic_slice_in_dim(jnp.asarray(_lp), lax.axis_index(AX_), 1, axis=0).reshape(_Rse)
            g_sv = gz[lp].astype(F32)                              # (Rs, d)
        else:
            gsv = lax.psum(gsv.astype(jnp.bfloat16) if RG16 else gsv, AX_)
            gz = jnp.concatenate([gsv, jnp.zeros((1, d), gsv.dtype)], axis=0)
            if stripe:
                sl = lax.dynamic_slice_in_dim(
                    jnp.asarray(_svslot).reshape(_Rse, W), lax.axis_index(AX_), 1, axis=1
                ).reshape(_Rse)
            else:
                sl = lax.dynamic_slice_in_dim(jnp.asarray(_svslot), lax.axis_index(AX_) * _Rse, _Rse)
            g_sv = gz[sl].astype(F32)                                  # (Rs, d)
        # (2) рідкісні: ранг id серед рідкісних цього ядра в шарді власника
        xr = jnp.where(rare, xs, _Ve)
        if stripe:
            pres = jnp.zeros((_Ve + 1,), F32).at[xr].set(1.0)[:_Ve].reshape(_Rse, W).T
        else:
            pres = jnp.zeros((_Ve + 1,), F32).at[xr].set(1.0)[:_Ve].reshape(W, _Rse)
        if _os.environ.get("SIM_CPU") == "1":          # CPU-симуляція: той самий ранг (Σ_{j<l}) cumsum-ом, без матриці Rse×Rse
            rank = jnp.cumsum(pres.astype(F32), axis=1) - pres.astype(F32)
        else:
            _io = lax.iota(jnp.int32, _Rse)
            _tri = (_io[:, None] < _io[None, :]).astype(jnp.bfloat16)   # [j, l] = 1, якщо j < l
            rank = lax.dot_general(pres.astype(jnp.bfloat16), _tri,
                                   (((1,), (0,)), ((), ())), preferred_element_type=F32)
        if stripe:
            own, loc = xs % W, xs // W
            rk = rank.T.reshape(-1)[jnp.minimum(xs, _Ve - 1)].astype(jnp.int32)
        else:
            own, loc = xs // _Rse, xs % _Rse
            rk = rank.reshape(-1)[jnp.minimum(xs, _Ve - 1)].astype(jnp.int32)
        slot = jnp.where(rare & (rk < _EC), own * _EC + rk, W * _EC)
        if bf16_mm:
            snd = _scatter_add_bf16(slot, du_b, W * _EC).reshape(W, _EC, d)
        else:
            snd = _scatter_add_exact(slot, du_f, W * _EC).reshape(W, _EC, d)   # 06.12: без scatter-add
        sid = jnp.full((W * _EC + 1,), _Rse, jnp.int32).at[slot].set(loc)[:W * _EC].reshape(W, _EC)
        rcv = lax.all_to_all(snd.astype(jnp.bfloat16) if RG16 else snd, AX_, 0, 0, tiled=True)
        rid = lax.all_to_all(sid, AX_, 0, 0, tiled=True)
        if bf16_mm:
            g_r = _scatter_add_bf16(rid.reshape(-1), rcv.reshape(-1, d).astype(jnp.bfloat16), _Rse)
        else:
            g_r = _scatter_add_exact(rid.reshape(-1), rcv.reshape(-1, d), _Rse)   # 06.12: без scatter-add
        return g_sv + g_r
    return f


def make_emb_lookup_sharded(svslot, V, K, W, EC, d, axis=None, stripe=False):
    """REMB=1 (02.12): точний транспонований двійник make_emb_compact для прямого проходу emb[x] без
    all_gather 131K×2560 (672 МБ): часті слова (sv_ids) читаються локально з emb_sv (K×d), рідкісні —
    all_to_all запитів (W×EC int32, 64 КБ) → вибірка зі свого шарда emb_loc (V/W×d) → all_to_all відповідей."""
    _svslot, _Ve, _Ke, _EC, _Rse = svslot, V, K, EC, V // W
    AX_ = AX if axis is None else axis

    def f(emb_loc, emb_sv, xs):
        svs = jnp.asarray(_svslot)[xs]                               # (T,) K — рідкісне
        rare = svs == _Ke
        h_sv = emb_sv[jnp.minimum(svs, _Ke - 1)]                     # (T, d)
        xr = jnp.where(rare, xs, _Ve)
        if stripe:
            pres = jnp.zeros((_Ve + 1,), F32).at[xr].set(1.0)[:_Ve].reshape(_Rse, W).T
        else:
            pres = jnp.zeros((_Ve + 1,), F32).at[xr].set(1.0)[:_Ve].reshape(W, _Rse)
        if _os.environ.get("SIM_CPU") == "1":          # CPU-симуляція: той самий ранг (Σ_{j<l}) cumsum-ом, без матриці Rse×Rse
            rank = jnp.cumsum(pres.astype(F32), axis=1) - pres.astype(F32)
        else:
            _io = lax.iota(jnp.int32, _Rse)
            _tri = (_io[:, None] < _io[None, :]).astype(jnp.bfloat16)   # [j, l] = 1, якщо j < l
            rank = lax.dot_general(pres.astype(jnp.bfloat16), _tri,
                                   (((1,), (0,)), ((), ())), preferred_element_type=F32)
        if stripe:
            own, loc = xs % W, xs // W
            rk = rank.T.reshape(-1)[jnp.minimum(xs, _Ve - 1)].astype(jnp.int32)
        else:
            own, loc = xs // _Rse, xs % _Rse
            rk = rank.reshape(-1)[jnp.minimum(xs, _Ve - 1)].astype(jnp.int32)
        slot = jnp.where(rare & (rk < _EC), own * _EC + rk, W * _EC)
        req_loc = jnp.zeros((W * _EC + 1,), jnp.int32).at[slot].set(loc)[:W * _EC].reshape(W, _EC)
        got_req = lax.all_to_all(req_loc, AX_, 0, 0, tiled=True)     # (W, EC) int32
        resp = emb_loc[got_req.reshape(-1)].reshape(W, _EC, d)       # (W, EC, d)
        rcv = lax.all_to_all(resp, AX_, 0, 0, tiled=True).reshape(W * _EC, d)
        rcv_z = jnp.concatenate([rcv, jnp.zeros((1, d), emb_loc.dtype)], axis=0)
        h_r = rcv_z[slot]
        return jnp.where(rare[:, None], h_r, h_sv)
    return f


def check_emb_cap(xy, cfg, consts, cap, W, stripe=False):
    """REC=1: на кожному ядрі різних рідкісних (не sv_ids) id у шарді рядків кожного власника має бути ≤ cap
    (місткість all_to_all компактного градієнта emb) — інакше частина градієнта загубилась би. Перевірка на хості."""
    V = int(cfg.V); Rs = V // W
    insv = np.zeros(V, bool); insv[np.asarray(consts["sc"]["sv_ids"])] = True
    x = np.asarray(xy).reshape(W, -1)
    for i in range(W):
        u = np.unique(x[i]); u = u[~insv[u]]
        mx = np.bincount((u % W) if stripe else (u // Rs), minlength=W).max() if len(u) else 0
        if mx > cap:
            raise RuntimeError(f"REC: ядро {i}: {mx} різних рідкісних id в одному шарді > REC_CAP={cap}")


def rare_big_rows(cfg, consts):
    """RCB (08.12): місткість рідкісної CE «великої» програми хвоста для батчів, де звичайна губить забагато. 0 — немає."""
    c = int(os.environ.get("RCB", "0") or 0)
    N = cfg.B * cfg.T
    return min(c, N) if cfg.B == 1 and min(c, N) > ce.short_rare_capacity(N, consts["sc"]) else 0


def rare_plan(xy, prep, cfg, consts, big):
    """Хост, кожен батч: → (лічильники для журналу, індекси великої програми (W, RCB) або None).
    Велика програма береться, коли звичайна місткість губить ≥ RCB_THR рідкісних цілей батчу (решту вирівнює вага RCW)."""
    sc = consts["sc"]
    y = np.asarray(xy)[:, 1:]
    rem = np.asarray(prep["rem"]) if "rem" in prep else None
    if getattr(cfg, "remind_blank", False) and "rem_y" in prep:
        y = np.where(rem > 0, np.asarray(prep["rem_y"]).astype(y.dtype), y)
    n = (np.asarray(sc["sv_pos"])[y] == sc["K"]).sum(1)
    C = ce.short_rare_capacity(cfg.B * cfg.T, sc)
    tot, lost = int(n.sum()), int(np.maximum(n - C, 0).sum())
    idx = None                                                # big = block.rare_big (0 — великої програми немає)
    if big and lost > float(os.environ.get("RCB_THR", "0.06")) * max(tot, 1):
        idx = np.stack([ce.host_rare_idx(y[i], sc, None if rem is None else rem[i], C=big) for i in range(len(y))])
        idx = sample_rare_idx(y, rem, idx, sc).astype(np.int32)
        lost = int(np.maximum(n - big, 0).sum())
    return {"rare": tot, "unsampled": lost, "rows_over": int((n > C).sum()), "big": idx is not None}, idx


def sample_rare_idx(y, rem, idx, sc):
    """08.12: рідкісних цілей у рядку більше за місткість C (2560 з 8192: finewiki_pl 90% рядків, finewiki_es 77%, stack_v3 12%) —
    host_rare_idx брав ПЕРШІ C, тож кінець рядка ніколи не вчив точного рідкісного слова. Тут — випадкові C з усіх
    (пріоритетні rem — завжди), за зростанням позицій; зерно — від слів рядка (resume дає те саме). Форма, кількість і
    програма ті самі; рядки, де рідкісні вміщаються, побітово без змін."""
    import zlib
    C = idx.shape[1]
    pos, K = np.asarray(sc["sv_pos"]), sc["K"]
    out = idx
    for i in range(y.shape[0]):
        rare = pos[y[i]] == K
        if int(rare.sum()) <= C:
            continue
        pr = (rem[i] > 0) if rem is not None else np.zeros(rare.shape, bool)
        a, b = np.flatnonzero(rare & pr), np.flatnonzero(rare & ~pr)
        if len(a) >= C:
            continue
        rng = np.random.default_rng(zlib.crc32(np.ascontiguousarray(y[i]).tobytes()))
        if out is idx:
            out = idx.copy()
        out[i] = np.concatenate([a, np.sort(rng.choice(b, C - len(a), replace=False))])
    return out


def add_host_ce_idx(xy, prep, cfg, consts):
    """TNH=1 (агент хвоста, 24.11): індекси місць рідкісної частини CE хвоста рахуються на хості (numpy, ті самі,
    що prims.first_positions_3 у ce.short_logp) і йдуть у prep["ce_idx"] (рядки, C) — без ~43 вибірок на пристрої.
    Лише B=1 на ядро (один рядок слів на ядро); інакше prep без змін."""
    if getattr(cfg, "B", 1) != 1 or not isinstance(prep, dict):
        return prep
    y = np.asarray(xy)[:, 1:]
    if getattr(cfg, "remind_blank", False) and "rem_y" in prep:
        y = np.where(np.asarray(prep["rem"]) > 0, np.asarray(prep["rem_y"]).astype(y.dtype), y)
    rem = np.asarray(prep["rem"]) if "rem" in prep else None
    idx = np.stack([ce.host_rare_idx(y[i], consts["sc"], None if rem is None else rem[i]) for i in range(y.shape[0])])
    if os.environ.get("CE_RARE_SAMPLE", "1") == "1":
        idx = sample_rare_idx(y, rem, idx, consts["sc"])
    return dict(prep, ce_idx=idx.astype(np.int32))


def mean_over_cores(v, pad=128):
    """Середнє 1-D вектора по ядрах (усередині shard_map). Сесії 11–13 (trn2): lax.psum склеєного вектора входів програми
    Instinct prep (довжина ~2600) повертав НУЛІ — втрата для Instinct = 0 (несподіванка s = 0, очікування, картки, відкатник
    мертві), межа фішок (capr) не росла; на CPU — правильно. Сесії 8–9 (pmean у програмах-виробниках) і all_gather у
    merge_fin (лічильник насіння +257/крок — точно) на trn2 працюють. Тут — той самий шаблон, що merge_fin: all_gather
    (tiled, вісь 0) рядка (1, L), доповненого до кратного pad, і сума в програмі (ще й детермінований порядок)."""
    L = v.shape[0]
    Lp = -(-L // pad) * pad
    allr = lax.all_gather(jnp.pad(v.astype(F32), (0, Lp - L))[None], AX, axis=0, tiled=True)        # (W, Lp)
    return (jnp.sum(allr, 0) / jnp.float32(allr.shape[0]))[:L]


def _pack(d):
    """dict скалярів → (ключі, вектор f32)."""
    ks = sorted(d)
    return ks, jnp.stack([jnp.asarray(d[k], F32).reshape(()) for k in ks]) if ks else jnp.zeros((0,), F32)


@jax.custom_vjp
def _attach_grad_tag(val, tag):
    """Forward = val (0 ops); backward forwards cotangent directly to tag."""
    return val


def _attach_grad_tag_fwd(val, tag):
    return val, ()


def _attach_grad_tag_bwd(_, g):
    return jnp.zeros_like(g), g


_attach_grad_tag.defvjp(_attach_grad_tag_fwd, _attach_grad_tag_bwd)


class MeshStep2:
    def __init__(self, cfg, consts, mesh, jit=jax.jit):
        assert getattr(cfg, "fish_moe", 0) > 0
        self.cfg, self.consts, self.mesh = cfg, consts, mesh
        self.W = W = mesh.devices.size
        self.M = int(cfg.fish_moe)
        self.E = E = cfg.fish_n // self.M
        assert E % W == 0, f"фішок у шарі ({E}) має бути кратно ядрам ({W})"
        self.El = El = E // W
        self.keys = {}                                   # порядок полів упакованих векторів (заповнюється при трасуванні)
        cfg_, consts_ = cfg, consts
        cdt = cfg.cdt
        S, R = P(AX), P()
        d = cfg.d
        N_loc = cfg.B * cfg.T
        inv_w = 1.0 / W

        def ys_of(xy, prep):
            """Цілі як у loss_terms (з --remind_blank: справжня відповідь голки лише в цілі)."""
            y = xy[:, 1:]
            if getattr(cfg_, "remind_blank", False) and isinstance(prep, dict) and "rem_y" in prep:
                y = jnp.where(prep["rem"] > 0, prep["rem_y"].astype(y.dtype), y)
            return y

        ptr_on = bool(getattr(cfg_, "ptr_copy", False))
        self.ptr_on = ptr_on
        # 25.11 --unfreeze_trunk: бекворд стовбура (програма trunk_bwd: перерахунок стовбура + vjp по rest), хвіст дає
        # ще градієнт rest (голова, норми) і gate g; шар фішок 0 — звичайна програма (потрібен dh у стовбур).
        # --trunk_fish_boost α: котангенс у h стовбура = (1+α)·dh_повний − α·dh_хвоста, тобто прямий (residual) шлях
        # як є, а шлях ЧЕРЕЗ фішки ×(1+α); градієнти фішок/роутера не змінюються; вперед без змін (trunk_bwd, 0 мс).
        tt = self.trunk_train = bool(getattr(cfg_, "trunk_train", False))
        boost = float(getattr(cfg_, "trunk_fish_boost", 0.0) or 0.0) if tt else 0.0

        # ---- стовбур
        def trunk_local(rest, xy, prep, tau):
            x = xy[:, :-1]
            ts = model.forward_trunk(rest, consts_, x, prep, tau, cfg_, True, False, _QDist)
            lh = ts["lh"]
            if os.environ.get("RSM", "0") == "1":
                # 22.11: XLA (CPU, allow_excess_precision) у злитій програмі віддавав rmsnorm НЕокругленого до cdt h →
                # легка голова тут ≠ side (бере збережений h): з RSM 8.456381 проти 8.456489. Бар'єр — та сама функція
                # від того самого округленого h, що й у side / на виході програми.
                lh = rmsnorm(lax.optimization_barrier(ts["h"]), rest["l_norm"])
            light = ce.light_head_aux(lh, rest["l_head0"], rest["l_head1"], ys_of(xy, prep), cfg_.ce_chunk, None)
            sit = rest["emb"][x].astype(F32).mean((0, 1))
            st = {k: v for k, v in ts["stats"].items() if not k.startswith("_")}
            ks, sv = _pack(st)
            self.keys["trunk"] = ks
            vec = jnp.concatenate([light.astype(F32)[None], sv, sit])[None]          # (1, 1+ns+d)
            if ptr_on:
                return ts["h"], ts["c1"], ts["g"], ts["on_mix"], ts["rope_tau_new"].astype(F32), vec
            return ts["h"], ts["c1"], ts["g"], ts["rope_tau_new"].astype(F32), vec
        self.trunk = jit(smap(trunk_local, mesh, (R, S, S, R),
                              (S, S, S, S, R, S) if ptr_on else (S, S, S, R, S)))

        # ---- стовбур РОЗЩЕПЛЕНИЙ (сесія 12). Сесія 11 (trn11/full_b1): стовбур з усіма виходами — 591 мс окремо,
        # «лише h» — 224 мс (та сама програма). Тут велика програма віддає лише h і rtn; c1/g (замки), sit, доданок
        # легкої голови — окрема мала програма; статистики троса (rope_share тощо) — лише повним стовбуром на кроках
        # логування. Математика та сама (ті самі функції на тих самих входах).
        def trunk_h_local(rest, xy, prep, tau):
            ts = model.forward_trunk(rest, consts_, xy[:, :-1], prep, tau, cfg_, True, False, _QDist)
            if ptr_on:
                return ts["h"], ts["c1"], ts["g"], ts["on_mix"], ts["rope_tau_new"].astype(F32)
            return ts["h"], ts["rope_tau_new"].astype(F32)
        self.trunk_h = jit(smap(trunk_h_local, mesh, (R, S, S, R),
                                (S, S, S, S, R) if ptr_on else (S, R)))

        def side_local(rest, h, xy, prep):
            x = xy[:, :-1]
            c1, g, st_mix = induct.induct_mix(prep["cand"], prep["on"], prep["bk"], rest["mix_w"])
            lh = rmsnorm(h, rest["l_norm"])
            light = ce.light_head_aux(lh, rest["l_head0"], rest["l_head1"], ys_of(xy, prep), cfg_.ce_chunk, None)
            sit = rest["emb"][x].astype(F32).mean((0, 1))
            have = dict(st_mix, trust=jnp.mean(consts_["lock_w"].astype(F32)))
            ks = self.keys.get("trunk")
            assert ks is not None, "side: спершу протрасуй повний стовбур (порядок статистик)"
            sv = jnp.stack([jnp.asarray(have[k], F32).reshape(()) if k in have else jnp.float32(jnp.nan) for k in ks]) \
                if ks else jnp.zeros((0,), F32)
            vec = jnp.concatenate([light.astype(F32)[None], sv, sit])[None]
            return c1, g, vec
        self.side = jit(smap(side_local, mesh, (R, S, S, S), (S, S, S)))

        # ---- шар фішок уперед
        remat_act = bool(getattr(cfg_, "fish_remat", True))
        b_bf16 = bool(getattr(cfg_, "fish_bwd_bf16", False))
        y_bf16 = bool(getattr(cfg_, "fish_yb_bf16", False))
        fast_bwd = bool(getattr(cfg_, "fish_fast_bwd", False))
        save_ye = bool(getattr(cfg_, "fish_save_ye", False))
        local_norm = bool(getattr(cfg_, "fish_local_norm", False))
        ddn_x1 = bool(getattr(cfg_, "fish_ddn_x1", False))
        ddn_f8 = bool(getattr(cfg_, "fish_ddn_f8lo", False))
        bwd_f8 = bool(getattr(cfg_, "fish_bwd_f8", False))
        fwd_f8 = int(getattr(cfg_, "fish_fwd_f8", 0) or 0)
        tchunks = max(1, int(getattr(cfg_, "fish_fwd_tchunks", 0) or 0))
        dnT_fwd = bool(getattr(cfg_, "fish_dnT_fwd", False)) and bool(getattr(cfg_, "fish_nki_dup", False))
        ddn_loop = bool(getattr(cfg_, "fish_ddn_loop", False))
        nki_dup = bool(getattr(cfg_, "fish_nki_dup", False))
        nki_dx = bool(getattr(cfg_, "fish_nki_dx", False))
        nki_fwd = bool(getattr(cfg_, "fish_nki_fwd", False)) and nki_dup and El == 2 and cdt == jnp.bfloat16 and not remat_act
        # злиття 25.11: --fast_all на малих/f32 конфігах (тести ПК) — NKI-ядро непридатне за будовою → старий XLA-шлях
        # (як без прапорця) замість помилки компіляції; на повній bf16-моделі з 2 фішками на ядро нічого не змінюється
        if nki_dup and not (cdt == jnp.bfloat16 and El == 2 and save_ye and not remat_act
                            and bool(getattr(cfg_, "fish_dnorm_dup", False))):
            nki_dup = False
            dnT_fwd = False
        da_fold = bool(getattr(cfg_, "fish_da_fold", False))
        hchunks = max(1, int(getattr(cfg_, "fish_bwd_hchunks", 0) or 0))
        ddn_x2 = bool(getattr(cfg_, "fish_ddn_x2", False))
        ddn_x3 = bool(getattr(cfg_, "fish_ddn_x3", False)) or ddn_x2 or ddn_x1 or ddn_f8
        pipe = bool(getattr(cfg_, "fish_pipe_a2a", False)) and El > 1
        dnorm_dup = bool(getattr(cfg_, "fish_dnorm_dup", False))
        xe_word_on = bool(getattr(cfg_, "fish_xe_word", False))
        in_split = bool(getattr(cfg_, "fish_in_split", False)) and El > 1
        y_bf16w = bool(getattr(cfg_, "fish_y_bf16w", False))

        def a2a_in(v):
            """(E, R, ...) → (El, W·R, ...) як all_to_all(v, 0, 1); pipe: окремий обмін на кожного експерта."""
            if not pipe:
                return lax.all_to_all(v, AX, 0, 1, tiled=True)
            vv = v.reshape((W, El) + v.shape[1:])
            return jnp.concatenate([lax.all_to_all(vv[:, j], AX, 0, 1, tiled=True) for j in range(El)], axis=0)

        def a2a_out(v):
            """(El, W·R, ...) → (E, R, ...) як all_to_all(v, 1, 0); pipe: окремий обмін на кожного експерта."""
            if not pipe:
                return lax.all_to_all(v, AX, 1, 0, tiled=True)
            parts = [lax.all_to_all(v[j:j + 1], AX, 1, 0, tiled=True) for j in range(El)]   # (W, R, ...)
            return jnp.stack(parts, axis=1).reshape((W * El,) + parts[0].shape[1:])
        # FA8 (30.11, бітова маска): обміни all_to_all фішок у fp8 e4m3 з масштабом-степенем 2 на рядок (fsp.q8) —
        # удвічі менше байтів (a2a 84 МБ ≈ 18.9 мс perf_sim). 1 — вхід x, 2 — вихід y, 4 — dy назад, 8 — dxe назад (dh стовбура).
        FA8 = int(_os.environ.get("FA8", "0") or "0")
        FF8 = _os.environ.get("FF8", "0") == "1"
        FB8 = _os.environ.get("FB8", "0") == "1"
        FRN = _os.environ.get("FRN", "0") == "1"

        def a2a8(fn, v, bit):
            if not (FA8 & bit):
                return fn(v)
            x8, inv = fsp.q8(v, -1)
            return (fn(x8).astype(F32) * fn(inv)).astype(v.dtype)
        if ddn_x3 and not fast_bwd:
            raise ValueError("fish_ddn_x3 requires fish_fast_bwd")
        if fast_bwd and (b_bf16 or y_bf16):
            raise ValueError("fish_fast_bwd requires full-precision fish gradients and output")
        if save_ye and not fast_bwd:
            raise ValueError("fish_save_ye requires fish_fast_bwd")
        if local_norm and not fast_bwd:
            raise ValueError("fish_local_norm requires fish_fast_bwd")
        if dnorm_dup and not local_norm:
            raise ValueError("fish_dnorm_dup requires fish_local_norm")
        if xe_word_on and not dnorm_dup:
            raise ValueError("fish_xe_word requires fish_dnorm_dup")
        if (in_split or y_bf16w) and not xe_word_on:
            raise ValueError("fish_in_split / fish_y_bf16w require fish_xe_word")
        cap_on = float(getattr(cfg_, "fish_out_cap", 0.0)) > 0          # r3: межа rms дельти фішок на слово
        mix_on = bool(getattr(cfg_, "mix_ctx", False))                  # copy_diag: вага суміші від стану слова
        self.cap_on, self.mix_on = cap_on, mix_on
        # 25.11 --fish_bal_lr > 0: зміщення вибору фішок (fishsplit.bal_update). Вектор av шару стає (1, 3+E) =
        # [aux, Σ, Σ, load (E)] — навантаження їде на хост тим самим вектором (host_mean), без нових передач;
        # capr шару в програмі фішок — пара (capr (1,), bias (E,)). Рядків bias: 2 (текст, синтетика) з
        # --fish_bal_syn 1, інакше 1. Без прапорця — av (1,3), capr (1,) — побітово як було.
        self.bal = bal_on = float(getattr(cfg_, "fish_bal_lr", 0.0) or 0.0) > 0
        self.bal_rows = (2 if bool(getattr(cfg_, "fish_bal_syn", True)) else 1) if bal_on else 0
        self.av_w = 3 + (E if bal_on else 0)

        def _cap_bias(capr):
            if isinstance(capr, (tuple, list)):
                return capr[0], capr[1]
            return capr, None

        def _av(aux, num, den, load):
            v = jnp.stack([aux.astype(F32), num, den])
            if bal_on:
                v = jnp.concatenate([v, load.astype(F32)])
            return v[None]
        self.ptr_nw = 7 if (mix_on and getattr(cfg_, "ptr_copy", False) and getattr(cfg_, "ptr_gate_learn", False)) else 0
        RES_SP = (S,) * (16 + int(cap_on) + int(not remat_act) + int(save_ye))
        FIRST_RES_SP = RES_SP[:-2] if local_norm else RES_SP  # Проміжки без усіх норм та xf на ядрі слів.
        if dnT_fwd:
            FIRST_RES_SP = FIRST_RES_SP + (S,)                 # + downᵀ (cdt) для fish_nki_dup

        def fish_local(fl, w, h, xy, capr, *, norm_at_expert=False):
            """capr (1,) f32 — EMA середнього rms дельти цього шару (fish_out_cap; 0 — межі ще немає).
            → h2, av (1,3) = [aux, Σ rms·wn, Σ wn] на ядро (середнє для EMA межі — у програмі Instinct), load, res."""
            x = xy[:, :-1]
            capr, fbias = _cap_bias(capr)
            # fish_xe_word (з fish_dnorm_dup): градієнт norm шару 0 не потребує xg на ядрі фішки → xe = (xg·norm)→cdt рахується на ядрі
            # слів (ті самі біти, що на ядрі фішки) і по мережі їде cdt замість f32; у проміжки йде xe (cdt), не xg.
            xe_word = norm_at_expert and xe_word_on
            norms = None if (norm_at_expert and not xe_word) else lax.all_gather(fl["norm"], AX, axis=0, tiled=True).astype(F32)
            (routed, gw, tok, slot, aux, load), rres = fsp.route2_with_res(w, h, x, cfg_, norms, fbias)
            cap = gw.shape[1]
            if xe_word:
                return fish_first_xe_word(fl, h, x, capr, routed, gw, tok, slot, aux, load, rres)
            if xe_word_on and not norm_at_expert:
                # 29.11 (--unfreeze_trunk + --fast_all): routed уже xe (cdt) з route2_with_res; окремий 64 КіБ обмін gw
                # замість bitcast pack_vec_rows (neuronx-cc 2.28 компілював pack_vec_rows >5..22 хв!)
                xl = a2a8(lambda v: lax.all_to_all(v, AX, 0, 1, tiled=True), routed, 1)
                gl = lax.all_to_all(gw, AX, 0, 1, tiled=True)
            else:
                routed_pk, pk_rows = fsp.pack_vec_rows(routed, gw)
                al = a2a_in(routed_pk)                                                   # (El, W·(cap+pk_rows), d)
                xl, gl = fsp.unpack_vec_rows(al, cap, pk_rows, from_01=True)
            if xe_word:
                rdata = (xl, gl, tok, slot) + rres[1:]
            elif norm_at_expert:
                # Ненормовані дані лишаються f32 і потрібні для градієнта norm на ядрі фішки.
                rdata = (xl, gl, tok, slot) + rres[1:]
                xl = (xl * fl["norm"][:, None, :].astype(F32)).astype(cdt)
            else:
                rdata = (xl, gl, tok, slot, norms) + rres
            if remat_act and not save_ye:
                ys = jnp.stack([fsp.apply2(fl["up"][j], fl["down"][j], xl[j], gl[j], cdt, bf16_bwd=b_bf16)
                                for j in range(El)])
                saved = ()
            elif (FF8 and save_ye and xl.dtype == cdt and cdt == jnp.bfloat16 and El == 2
                  and (y_bf16 or y_bf16w) and xl.shape[1] % 512 == 0 and d % 512 == 0
                  and fl["up"].shape[2] % 512 == 0):
                from memarch_jax import tail_nki as _tn_ff
                if _tn_ff.nki_active():
                    from trn import fish_nki as fk
                    nt = gl.shape[1]
                    gwT = gl.reshape(El, nt // 128, 128).transpose(0, 2, 1)
                    _b128 = lambda v: jnp.broadcast_to(v[:, None, None], (El, 128, 1)).astype(F32)
                    sx = fsp._p2(jnp.max(jnp.abs(xl), axis=(1, 2)).astype(F32), 7)
                    su = fsp._p2(jnp.max(jnp.abs(fl["up"]), axis=(1, 2)).astype(F32), 7)
                    sd = fsp._p2(jnp.max(jnp.abs(fl["down"]), axis=(1, 2)).astype(F32), 7)
                    ys, ye_k, r1_k = fk.fwd_ffn8[El](
                        jnp.swapaxes(xl, 1, 2), fl["up"].astype(cdt), fl["down"].astype(cdt), gwT,
                        _b128(sx), _b128(su), _b128(sd), _b128(1.0 / (sx * su)), _b128(1.0 / sd),
                    )
                    saved = (r1_k, ye_k)
                else:
                    pairs = [fsp.apply2_fwd_with_r1(fl["up"][j], fl["down"][j], xl[j], gl[j], cdt, return_ye=save_ye,
                                                    f8=3)
                             for j in range(El)]
                    ys = jnp.stack([p[0] for p in pairs])
                    saved = (jnp.stack([p[1] for p in pairs]), jnp.stack([p[2] for p in pairs]))
            elif nki_fwd and save_ye and xl.dtype == cdt:
                # fish_nki_fwd (30.11): up→relu→r1²→down обох фішок ядра NKI-ядром trn/fish_nki.fwd_ffn_tm (сітка [2]:
                # фізичне ядро p — фішка p; XLA ганяв обидві на одному PE). Та сама арифметика (тест test_fish_nki TM=1).
                from trn import fish_nki as fk
                nt = gl.shape[1]
                gwT = gl.reshape(El, nt // 128, 128).transpose(0, 2, 1)
                ys, ye_k, r1_k = fk.fwd_ffn_tm[El](jnp.swapaxes(xl, 1, 2), fl["up"].astype(cdt), fl["down"].astype(cdt), gwT)
                saved = (r1_k, ye_k)
            else:
                pairs = [fsp.apply2_fwd_with_r1(fl["up"][j], fl["down"][j], xl[j], gl[j], cdt, return_ye=save_ye,
                                                f8=fwd_f8)
                         for j in range(El)]
                ys = jnp.stack([p[0] for p in pairs])
                saved = () if remat_act else (jnp.stack([p[1] for p in pairs]),)
                if save_ye:
                    saved += (jnp.stack([p[2] for p in pairs]),)
            if y_bf16 or y_bf16w:
                ys = ys.astype(cdt)
            yb = a2a8(a2a_out, ys, 2)                                                    # (E, cap, d)
            out = fsp.combine2_out((yb.astype(F32) if (y_bf16 or y_bf16w) else yb).reshape(-1, d), slot)   # (N_loc, d) f32
            out, scw, num, den = fsp.out_cap(out, x, capr[0], cfg_)
            h2 = h + out.reshape(h.shape).astype(h.dtype)
            av = _av(aux, num, den, load)                                               # (1,3) | (1,3+E)
            return h2, av, load[None], rdata + ((scw,) if cap_on else ()) + saved
        def fish_first_xe_word(fl, h, x, capr, routed, gw, tok, slot, aux, load, rres):
            """fish_xe_word (шар 0): xe (cdt) з ядра слів; ваги gw (64 КіБ) — окремим малим обміном (пакування bitcast
            cdt-рядків, як у pack_vec_rows, neuronx-cc 2.28 компілює тут >5 хв). Математика та сама, що fish_local."""
            # вхід — ОДНИМ обміном (обидві фішки ядра), вихід — по фішці: вихід фішки 0 іде під матмулами фішки 1
            # (з fish_pipe_a2a вхід фішки 1 інакше стояв у черзі колективів після виходу фішки 0 і тримав PE)
            if in_split:
                gl = lax.all_to_all(gw, AX, 0, 1, tiled=True)                           # (El, W·cap) f32
                # fish_in_split: вхід кожної фішки — окремим обміном (ті самі біти). Фішка 0 чекає лише свій вхід,
                # вхід фішки 1 летить під її матмулами; вихід фішки 0 прив'язано (optimization_barrier) до входу фішки 1,
                # щоб компілятор не ставив вхід 1 у чергу колективів після виходу 0.
                rv = routed.reshape((W, El) + routed.shape[1:])
                xin = [lax.all_to_all(rv[:, j], AX, 0, 1, tiled=True)[0] for j in range(El)]   # (W·cap, d) кожен
                xl = jnp.stack(xin)
                ys_l = []
                for j in range(El):
                    yj = fsp.apply2_fwd_with_r1(fl["up"][j], fl["down"][j], xin[j], gl[j], cdt, return_ye=save_ye)
                    ys_l.append(yj)
                pairs = ys_l
                yv = [p[0] for p in pairs]
                for j in range(El - 1):
                    yv[j], _ = lax.optimization_barrier((yv[j], xin[j + 1]))
            else:
                xl = a2a8(lambda v: lax.all_to_all(v, AX, 0, 1, tiled=True), routed, 1)  # (El, W·cap, d) cdt
                gl = lax.all_to_all(gw, AX, 0, 1, tiled=True)                           # (El, W·cap) f32
                def ffn(j):
                    nt = xl.shape[1]
                    if tchunks == 1 or nt % tchunks:
                        return fsp.apply2_fwd_with_r1(fl["up"][j], fl["down"][j], xl[j], gl[j], cdt, return_ye=save_ye,
                                                      f8=fwd_f8)
                    # fish_fwd_tchunks: up→relu→down шматками токенів (рядки незалежні — ті самі біти)
                    c = nt // tchunks
                    ps = [fsp.apply2_fwd_with_r1(fl["up"][j], fl["down"][j], xl[j, i * c:(i + 1) * c], gl[j, i * c:(i + 1) * c],
                                                 cdt, return_ye=save_ye) for i in range(tchunks)]
                    return tuple(jnp.concatenate([p[k] for p in ps], axis=0) for k in range(len(ps[0])))
                pairs = [ffn(j) for j in range(El)]
                yv = [p[0] for p in pairs]
            if y_bf16w:
                # fish_y_bf16w: вихід фішки (уже ×gw) по мережі в cdt; сума двох фішок і межа — f32 на ядрі слів.
                yb = a2a8(a2a_out, jnp.stack([v.astype(cdt) for v in yv]), 2).astype(F32)
            else:
                yb = a2a8(a2a_out, jnp.stack(yv), 2)                                     # (E, cap, d)
            out = fsp.combine2_out(yb.reshape(-1, d), slot)
            out, scw, num, den = fsp.out_cap(out, x, capr[0], cfg_)
            h2 = h + out.reshape(h.shape).astype(h.dtype)
            av = _av(aux, num, den, load)
            saved = () if remat_act else (jnp.stack([p[1] for p in pairs]),)
            if save_ye:
                saved += (jnp.stack([p[2] for p in pairs]),)
            if dnT_fwd:
                # fish_dnT_fwd: downᵀ для NKI-ядра bwd — тут, під маршрутизацією (PE простоює), а не перед ядром у bwd
                saved += (jnp.swapaxes(fl["down"].astype(cdt), 1, 2),)
            return h2, av, load[None], (xl, gl, tok, slot) + rres[1:] + ((scw,) if cap_on else ()) + saved

        self._fish_local, self._fish_specs = fish_local, ((S, R, S, S, R), (S, S, S, RES_SP))
        from memarch_jax import tail_nki as _tn_sp
        self._fish_p1 = self._fish_p2 = None
        _ff8_split = bool(
            FF8 and save_ye and not remat_act and xe_word_on and cdt == jnp.bfloat16
            and El == 2 and (y_bf16 or y_bf16w) and _tn_sp.nki_active()
            and d % 512 == 0 and cfg_.fish_hf % 512 == 0
        )
        if _ff8_split:
            RDATA_SP = (S,) * 16
            EXTRA_SP = (S,) * (int(cap_on) + 2)

            def fish_p1_local(fl, w, h, xy, capr):
                x = xy[:, :-1]
                _, fbias = _cap_bias(capr)
                norms = lax.all_gather(fl["norm"], AX, axis=0, tiled=True).astype(F32)
                (routed, gw, tok, slot, aux, load), rres = fsp.route2_with_res(w, h, x, cfg_, norms, fbias)
                xl = a2a8(lambda v: lax.all_to_all(v, AX, 0, 1, tiled=True), routed, 1)
                gl = lax.all_to_all(gw, AX, 0, 1, tiled=True)
                rdata = (xl, gl, tok, slot, norms) + rres
                return rdata, aux.astype(F32)[None], load[None]

            def fish_p2_local(fl, h, xy, capr, xl, gl, slot, aux1, load1):
                from trn import fish_nki as fk
                x = xy[:, :-1]
                capr_v, _ = _cap_bias(capr)
                nt = gl.shape[1]
                gwT = gl.reshape(El, nt // 128, 128).transpose(0, 2, 1)
                _b128 = lambda v: jnp.broadcast_to(v[:, None, None], (El, 128, 1)).astype(F32)
                sx = fsp._p2(jnp.max(jnp.abs(xl), axis=(1, 2)).astype(F32), 7)
                su = fsp._p2(jnp.max(jnp.abs(fl["up"]), axis=(1, 2)).astype(F32), 7)
                sd = fsp._p2(jnp.max(jnp.abs(fl["down"]), axis=(1, 2)).astype(F32), 7)
                xT8 = fk.quant_transpose_e4m3[El](xl, _b128(sx))
                up8 = fk.quant_e4m3[El](fl["up"].astype(cdt), _b128(su))
                dn8 = fk.quant_e4m3[El](fl["down"].astype(cdt), _b128(sd))
                ys, ye_k, r1_k = fk.fwd_ffn8[El](
                    xT8, up8, dn8, gwT,
                    _b128(1.0 / (sx * su)), _b128(1.0 / sd),
                )
                yb = a2a8(a2a_out, ys.astype(cdt), 2)
                out = fsp.combine2_out(yb.astype(F32).reshape(-1, d), slot)
                out, scw, num, den = fsp.out_cap(out, x, capr_v[0], cfg_)
                h2 = h + out.reshape(h.shape).astype(h.dtype)
                av = _av(aux1[0], num, den, load1[0])
                extra = ((scw,) if cap_on else ()) + (r1_k, ye_k)
                return h2, av, extra

            self._fish_p1 = jit(smap(fish_p1_local, mesh, (S, R, S, S, R), (RDATA_SP, S, S)))
            self._fish_p1_local = fish_p1_local
            self._fish_p1_rdata_sp = RDATA_SP
            self._fish_p2 = jit(smap(fish_p2_local, mesh, (S, S, S, R, S, S, S, S, S), (S, S, EXTRA_SP)))
            self._fish_p2_local = fish_p2_local
            self._fish_p2_extra_sp = EXTRA_SP

            def _fish_split(fl, w, h, xy, capr):
                rdata, aux1, load1 = self._fish_p1(fl, w, h, xy, capr)
                h2, av, extra = self._fish_p2(fl, h, xy, capr, rdata[0], rdata[1], rdata[3], aux1, load1)
                return h2, av, load1, rdata + extra

            self.fish = _fish_split
        else:
            self.fish = jit(smap(fish_local, mesh, (S, R, S, S, R), (S, S, S, RES_SP)))
        self.fish_first = None
        if local_norm:
            first_fwd_local = functools.partial(fish_local, norm_at_expert=True)
            self.fish_first = jit(smap(first_fwd_local, mesh, (S, R, S, S, R), (S, S, S, FIRST_RES_SP)))

        # ---- шар фішок назад (+ норми градієнтів кожної фішки)
        def fish_bwd_local(fl, w, h, xy, dh, res, *, need_dh=True, norm_at_expert=False, emit_gnorm=True):
            if norm_at_expert and xe_word_on and fast_bwd and not need_dh:
                xl, gl, tok, slot = res[:4]                                  # xl — уже xe (cdt), див. fish_local
                norms, rres = None, (None,) + res[4:14]
                k_sc = 14
            elif norm_at_expert:
                xgl, gl, tok, slot = res[:4]
                xl = (xgl * fl["norm"][:, None, :].astype(F32)).astype(cdt)
                norms, rres = None, (None,) + res[4:14]
                k_sc = 14
            else:
                xl, gl, tok, slot, norms = res[:5]
                rres = res[5:16]
                k_sc = 16
            k_r1 = k_sc + int(cap_on)
            cap = tok.shape[1]
            if FRN and fsp._frn_ok(int(tok.size), d):
                from trn import fish_nki as _fk_g
                dyb = _fk_g.gather_rows[2](dh.reshape(N_loc, d), tok.reshape(-1, 1).astype(jnp.int32)).reshape(tok.shape + (d,))
            else:
                dyb = dh.reshape(N_loc, d)[tok.reshape(-1)].reshape(tok.shape + (d,))     # (E,cap,d) bf16 — точні біти
            if cap_on:
                # δ·s (s — множник межі слова, без градієнта): котангенс дельти = dh·s у f32.
                sct = res[k_sc][tok.reshape(-1)].reshape(tok.shape)                    # (E,cap) f32
                if xe_word_on and need_dh:
                    # 29.11: окремий 64 КіБ обмін sct без bitcast pack_vec_rows (швидка компіляція neuronx-cc)
                    dyl = a2a8(a2a_in, dyb, 4)
                    scl = lax.all_to_all(sct, AX, 0, 1, tiled=True)
                else:
                    pk, pk_rows = fsp.pack_vec_rows(dyb, sct)
                    if pipe:
                        # Збір рядків одразу для експерта j (ті самі біти, що зріз пакета) — окремий обмін на експерта.
                        tok_v = tok.reshape(W, El, cap)
                        def piece(j):
                            tj = tok_v[:, j].reshape(-1)
                            pj, _ = fsp.pack_vec_rows(dh.reshape(N_loc, d)[tj].reshape(W, cap, d),
                                                      res[k_sc][tj].reshape(W, cap))
                            return fsp.unpack_vec_rows(lax.all_to_all(pj, AX, 0, 1, tiled=True), cap, pk_rows, from_01=True)
                        parts = [piece(j) for j in range(El)]
                        dyl = jnp.concatenate([q[0] for q in parts], axis=0)
                        scl = jnp.concatenate([q[1] for q in parts], axis=0)
                    else:
                        dyl, scl = fsp.unpack_vec_rows(a2a_in(pk), cap, pk_rows, from_01=True)
                dy_of = lambda j: dyl[j].astype(F32) * scl[j][:, None]
            else:
                dyl = a2a8(a2a_in, dyb, 4)                                             # (El, W·cap, d)
                dy_of = lambda j: dyl[j].astype(F32)
            gups, gdowns, dxes, dgs = [], [], [], []
            if fast_bwd:
                r1s = None if remat_act else res[k_r1]
                scales = scl if cap_on else None
                yes = res[k_r1 + int(not remat_act)] if save_ye else None

                skip_dxe = dnorm_dup and norm_at_expert and not need_dh
                from memarch_jax import tail_nki as _tn_fb
                use_fb8 = bool(
                    FB8 and need_dh and save_ye and not remat_act and cdt == jnp.bfloat16
                    and El == 2 and dyl.dtype == jnp.bfloat16 and _tn_fb.nki_active()
                    and d % 512 == 0 and fl["up"].shape[2] % 512 == 0 and dyl.shape[1] % 512 == 0
                )

                use_nki = (not use_fb8) and (nki_dup and (skip_dxe or (nki_dx and need_dh)) and save_ye and not remat_act
                           and cdt == jnp.bfloat16 and El == 2 and dyl.dtype == jnp.bfloat16)
                nki_da = use_nki and not skip_dxe          # fish_nki_dx: ядро віддає ще й da → dxe = da·upᵀ (XLA)
                if nki_dup and not use_nki and not use_fb8 and not need_dh:
                    raise ValueError("fish_nki_dup: лише шар 0 з fish_dnorm_dup, fish_save_ye, fish_no_remat, bf16, 2 фішки на ядро")

                def expert(up, down, xe, gw, r1, dy, scale, ye, nrm):
                    if use_nki:
                        return fsp.apply2_bwd_full_precision(up, down, xe, gw, r1, dy, cdt, scale, ye=ye, ddn_x3=ddn_x3,
                                                             ddn_parts=8 if ddn_f8 else (1 if ddn_x1 else (2 if ddn_x2 else 3)),
                                                             skip_dup=True)
                    return fsp.apply2_bwd_full_precision(up, down, xe, gw, r1, dy, cdt, scale, ye=ye, ddn_x3=ddn_x3, dup_f8=bwd_f8,
                                                         ddn_parts=8 if ddn_f8 else (1 if ddn_x1 else (2 if ddn_x2 else 3)),
                                                         dnorm_of=nrm, hchunks=hchunks if nrm is not None else 1, da_fold=da_fold)

                # Вісь локальних експертів дає компілятору пакет матмулів однакової форми.
                if use_fb8:
                    # FB8=1: повний FP8 double_row LNC=2 backward (IN-SBUF quant, ZERO XLA weight casts/transposes!)
                    from trn import fish_nki as fk
                    rw = gl if scales is None else gl * scales
                    nt = rw.shape[1]
                    dy_f_all = dyl.astype(F32) if scales is None else dyl.astype(F32) * scales[:, :, None]
                    dgs = jnp.sum(dy_f_all * yes, axis=-1)
                    _b128 = lambda v: jnp.broadcast_to(v[:, None, None], (El, 128, 1)).astype(F32)
                    s_dy = fsp._p2(jnp.max(jnp.abs(dyl), axis=(1, 2)).astype(F32), 7)
                    s_dn = fsp._p2(jnp.max(jnp.abs(fl["down"]), axis=(1, 2)).astype(F32), 7)
                    s_x = fsp._p2(jnp.max(jnp.abs(xl), axis=(1, 2)).astype(F32), 7)
                    s_u = fsp._p2(jnp.max(jnp.abs(fl["up"]), axis=(1, 2)).astype(F32), 7)
                    rg = (dyl.astype(F32) * rw[:, :, None]).astype(cdt)
                    s_rg = fsp._p2(jnp.max(jnp.abs(rg), axis=(1, 2)).astype(F32), 7)
                    b_da = (jnp.max(jnp.abs(rw), axis=1) * jnp.max(jnp.abs(dyl), axis=(1, 2)).astype(F32)
                            * jnp.max(jnp.abs(fl["down"]), axis=(1, 2)).astype(F32) * jnp.float32(d * 2.0)
                            * jnp.maximum(jnp.max(jnp.abs(xl), axis=(1, 2)).astype(F32), 1e-3)
                            * jnp.max(jnp.abs(fl["up"]), axis=(1, 2)).astype(F32))
                    S_da = fsp._p2(b_da, 12)
                    rwp = rw / (s_dy * s_dn)[:, None]
                    rwT8 = rwp.reshape(El, nt // 128, 128).transpose(0, 2, 1)
                    dyT8 = fk.quant_transpose_e4m3[El](dyl, _b128(s_dy))
                    dnT8 = fk.quant_transpose_e4m3[El](fl["down"].astype(cdt), _b128(s_dn))
                    xe8 = fk.quant_e4m3[El](xl, _b128(s_x))
                    rg8 = fk.quant_e4m3[El](rg, _b128(s_rg))
                    gups, gdowns, da8_o, dnp_out = fk.bwd_fish_f8[El](
                        dyT8, dnT8, fl["up"].astype(cdt),
                        r1s, rwT8, xe8, rg8,
                        _b128(S_da), _b128(1.0 / (s_x * S_da)), _b128(1.0 / s_rg),
                    )
                    upT8 = fk.quant_transpose_e4m3[El](fl["up"].astype(cdt), _b128(s_u))
                    dxes = fk.bwd_dxe8[El](
                        da8_o, upT8, _b128(1.0 / (s_u * S_da)),
                    )
                    nrm_f = fl["norm"].astype(F32)
                    dnorm_fb8 = jnp.where(nrm_f != 0, dnp_out[:, :, 0] / jnp.where(nrm_f != 0, nrm_f, 1.0), 0.0)
                elif use_nki and ddn_loop:
                    # fish_ddn_loop: d_down кожної фішки окремо — фішка 0 стартує, щойно прийшов її dy (fish_pipe_a2a)
                    outs = [expert(fl["up"][j], fl["down"][j], xl[j], gl[j], r1s[j], dyl[j],
                                   None if scales is None else scales[j], yes[j], None) for j in range(El)]
                    gdowns = jnp.stack([o[1] for o in outs]); dgs = jnp.stack([o[3] for o in outs])
                else:
                    gups, gdowns, dxes, dgs = jax.vmap(expert)(fl["up"], fl["down"], xl, gl, r1s, dyl, scales, yes,
                                                               fl["norm"] if skip_dxe else None)
                if use_nki:
                    # fish_nki_dup: dr2 → da → d_up одним NKI-ядром (фізичне ядро p — фішка p); da не йде окремим проходом
                    from trn import fish_nki as fk
                    rw = gl if scales is None else gl * scales                           # (El, n) f32
                    nt = rw.shape[1]
                    rwT = rw.reshape(El, nt // 128, 128).transpose(0, 2, 1)
                    if bwd_f8 and not nki_da:
                        # fish_bwd_f8: fp8-входи (ті самі масштаби й округлення, що fishsplit.dup_f8_ref) → bwd_dup8
                        s_t, s_dn, sx, S_da = jax.vmap(fsp.dup_f8_scales)(fl["up"], fl["down"], xl, dyl, rw)
                        dyT8 = jnp.swapaxes((dyl.astype(F32) * s_t).astype(fsp.F8), 1, 2)
                        dnT8 = jnp.swapaxes((fl["down"].astype(F32) * s_dn[:, None, None]).astype(fsp.F8), 1, 2)
                        rwp = (rw[:, :, None] / (s_t * s_dn[:, None, None]))[:, :, 0]
                        rwT8 = rwp.reshape(El, nt // 128, 128).transpose(0, 2, 1)
                        xe8 = (xl.astype(F32) * sx).astype(fsp.F8)
                        sda = jnp.broadcast_to(S_da[:, None, None], (El, 128, 1)).astype(F32)
                        isx = (1.0 / (sx[:, 0, :] * S_da[:, None])).reshape(El, -1, 128).transpose(0, 2, 1)
                        dup_f = fk.bwd_dup8[El](dyT8, dnT8, r1s, rwT8, xe8, sda, isx)
                    elif nki_da:
                        dup_f, da_k = fk.bwd_dup_da[El](jnp.swapaxes(dyl, 1, 2), jnp.swapaxes(fl["down"].astype(cdt), 1, 2),
                                                        r1s, rwT, xl)
                    else:
                        dup_f = fk.bwd_dup[El](jnp.swapaxes(dyl, 1, 2), (res[-1] if dnT_fwd else jnp.swapaxes(fl["down"].astype(cdt), 1, 2)), r1s, rwT, xl)
                    gups = dup_f.astype(fl["up"].dtype)
                    if nki_da:
                        # ті самі біти da, що в XLA-шляху (apply2_bwd_full_precision): dxe = bf16(da·upᵀ), накопичення f32
                        dxes = jax.vmap(lambda a_, u_: lax.dot_general(a_, u_.astype(cdt), (((1,), (1,)), ((), ())),
                                                                       preferred_element_type=F32).astype(xl.dtype))(da_k, fl["up"])
                    else:
                        nrm_f = fl["norm"].astype(F32)
                        dnp = jnp.sum(fl["up"].astype(F32) * dup_f, axis=-1)
                        dxes = jnp.where(nrm_f != 0, dnp / jnp.where(nrm_f != 0, nrm_f, 1.0), 0.0)
            elif remat_act:
                for j in range(El):
                    _, vjp = jax.vjp(lambda u_, dn_, xe_, gw_: fsp.apply2(u_, dn_, xe_, gw_, cdt, bf16_bwd=b_bf16),
                                     fl["up"][j], fl["down"][j], xl[j], gl[j])
                    gu, gd, dxe, dg = vjp(dy_of(j))
                    gups.append(gu); gdowns.append(gd); dxes.append(dxe); dgs.append(dg)
            else:
                r1s = res[k_r1]
                for j in range(El):
                    gu, gd, dxe, dg = fsp.apply2_bwd_with_r1(
                        fl["up"][j], fl["down"][j], xl[j], gl[j], r1s[j], dy_of(j), cdt, bf16_bwd=b_bf16)
                    gups.append(gu); gdowns.append(gd); dxes.append(dxe); dgs.append(dg)
            if norm_at_expert:
                if fast_bwd and dnorm_dup and not need_dh:
                    dnorm = dxes                                                     # (El,d) f32 — див. fish_dnorm_dup
                else:
                    # Дві суми f32: по словах кожного джерела і по всіх ядрах-джерелах.
                    dn_by_source = jnp.sum((jnp.stack(dxes).astype(F32) * xgl).reshape(El, W, cap, d), axis=2)
                    dnorm = jnp.sum(dn_by_source, axis=1)
                dxe_b = None
                dgw_b = lax.all_to_all(jnp.stack(dgs).reshape(El, W, cap), AX, 1, 0, tiled=True).reshape(E, cap)  # 64 КіБ
            elif xe_word_on:
                dxe_s = jnp.stack(dxes) if isinstance(dxes, list) else dxes
                dgs_s = jnp.stack(dgs) if isinstance(dgs, list) else dgs
                dxe_b = a2a8(a2a_out, dxe_s, 8)
                dgw_b = lax.all_to_all(dgs_s.reshape(El, W, cap), AX, 1, 0, tiled=True).reshape(E, cap)
            else:
                pk_b, pk_rows_b = fsp.pack_vec_rows(jnp.stack(dxes).reshape(El, W, cap, d),
                                                    jnp.stack(dgs).reshape(El, W, cap))
                al_b = a2a_out(pk_b)                                                     # (E, cap+pk_rows_b, d)
                dxe_b, dgw_b = fsp.unpack_vec_rows(al_b, cap, pk_rows_b, from_01=False)
            g_w, dh_r, dn = fsp.route2_bwd(w, h, norms, cfg_, (tok, slot) + rres, dxe_b, dgw_b,
                                           jnp.float32(0.01) * jnp.float32(inv_w), need_dh=need_dh,
                                           skip_dnorm=(fast_bwd and use_fb8))
            if fast_bwd and use_fb8:
                dnorm = dnorm_fb8
            elif not norm_at_expert:
                dnorm = lax.psum_scatter(dn, AX, scatter_dimension=0, tiled=True)        # (El,d): сума по ядрах слів
            g_fl = {"down": jnp.stack(gdowns), "norm": dnorm.astype(fl["norm"].dtype), "up": jnp.stack(gups)}
            gn = (jnp.stack([jnp.stack([jnp.sqrt(jnp.sum(jnp.square(g_fl[k][j].astype(F32)))) for k in FKEYS])
                             for j in range(El)]) if emit_gnorm else ())                 # (El,3): down, norm, up
            g_w = lax.psum(g_w, AX)
            if need_dh:
                return g_fl, g_w, dh + dh_r.astype(dh.dtype), gn
            return g_fl, g_w, gn
        self._fish_bwd_p1 = self._fish_bwd_p1_tr = self._fish_bwd_p2 = None
        _fb8_split = bool(
            FB8 and fast_bwd and save_ye and not remat_act and xe_word_on and cdt == jnp.bfloat16
            and El == 2 and _tn_sp.nki_active() and d % 512 == 0 and cfg_.fish_hf % 512 == 0
        )
        if _fb8_split:
            def _make_fb8_p1(emit_gnorm):
                def fb8_p1_local(fl, dh, res):
                    from trn import fish_nki as fk
                    xl, gl, tok = res[0], res[1], res[2]
                    k_sc = 16
                    k_r1 = k_sc + int(cap_on)
                    if FRN and fsp._frn_ok(int(tok.size), d):
                        dyb = fk.gather_rows[2](dh.reshape(N_loc, d), tok.reshape(-1, 1).astype(jnp.int32)).reshape(tok.shape + (d,))
                    else:
                        dyb = dh.reshape(N_loc, d)[tok.reshape(-1)].reshape(tok.shape + (d,))
                    if cap_on:
                        sct = res[k_sc][tok.reshape(-1)].reshape(tok.shape)
                        dyl = a2a8(a2a_in, dyb, 4)
                        scl = lax.all_to_all(sct, AX, 0, 1, tiled=True)
                        rw = gl * scl
                        dy_f_all = dyl.astype(F32) * scl[:, :, None]
                    else:
                        dyl = a2a8(a2a_in, dyb, 4)
                        rw = gl
                        dy_f_all = dyl.astype(F32)
                    r1s = res[k_r1]
                    yes = res[k_r1 + 1]
                    nt = rw.shape[1]
                    dgs = jnp.sum(dy_f_all * yes, axis=-1)
                    _b128 = lambda v: jnp.broadcast_to(v[:, None, None], (El, 128, 1)).astype(F32)
                    s_dy = fsp._p2(jnp.max(jnp.abs(dyl), axis=(1, 2)).astype(F32), 7)
                    s_dn = fsp._p2(jnp.max(jnp.abs(fl["down"]), axis=(1, 2)).astype(F32), 7)
                    s_x = fsp._p2(jnp.max(jnp.abs(xl), axis=(1, 2)).astype(F32), 7)
                    rg = (dyl.astype(F32) * rw[:, :, None]).astype(cdt)
                    s_rg = fsp._p2(jnp.max(jnp.abs(rg), axis=(1, 2)).astype(F32), 7)
                    b_da = (jnp.max(jnp.abs(rw), axis=1) * jnp.max(jnp.abs(dyl), axis=(1, 2)).astype(F32)
                            * jnp.max(jnp.abs(fl["down"]), axis=(1, 2)).astype(F32) * jnp.float32(d * 2.0)
                            * jnp.maximum(jnp.max(jnp.abs(xl), axis=(1, 2)).astype(F32), 1e-3)
                            * jnp.max(jnp.abs(fl["up"]), axis=(1, 2)).astype(F32))
                    S_da = fsp._p2(b_da, 12)
                    rwp = rw / (s_dy * s_dn)[:, None]
                    rwT8 = rwp.reshape(El, nt // 128, 128).transpose(0, 2, 1)
                    dyT8 = fk.quant_transpose_e4m3[El](dyl, _b128(s_dy))
                    dnT8 = fk.quant_transpose_e4m3[El](fl["down"].astype(cdt), _b128(s_dn))
                    xe8 = fk.quant_e4m3[El](xl, _b128(s_x))
                    rg8 = fk.quant_e4m3[El](rg, _b128(s_rg))
                    gups, gdowns, da8_o, dnp_out = fk.bwd_fish_f8[El](
                        dyT8, dnT8, fl["up"].astype(cdt),
                        r1s, rwT8, xe8, rg8,
                        _b128(S_da), _b128(1.0 / (s_x * S_da)), _b128(1.0 / s_rg),
                    )
                    nrm_f = fl["norm"].astype(F32)
                    dnorm = jnp.where(nrm_f != 0, dnp_out[:, :, 0] / jnp.where(nrm_f != 0, nrm_f, 1.0), 0.0)
                    g_fl = {"down": gdowns, "norm": dnorm.astype(fl["norm"].dtype), "up": gups}
                    gn = (jnp.stack([jnp.stack([jnp.sqrt(jnp.sum(jnp.square(g_fl[k][j].astype(F32)))) for k in FKEYS])
                                     for j in range(El)]) if emit_gnorm else ())
                    return g_fl, da8_o, dgs, S_da, gn
                return fb8_p1_local

            def fb8_p2_local(fl, w, h, dh, res, da8_o, dgs, S_da):
                from trn import fish_nki as fk
                tok, slot, norms = res[2], res[3], res[4]
                rres = res[5:16]
                cap = tok.shape[1]
                _b128 = lambda v: jnp.broadcast_to(v[:, None, None], (El, 128, 1)).astype(F32)
                s_u = fsp._p2(jnp.max(jnp.abs(fl["up"]), axis=(1, 2)).astype(F32), 7)
                upT8 = fk.quant_transpose_e4m3[El](fl["up"].astype(cdt), _b128(s_u))
                dxes = fk.bwd_dxe8[El](
                    da8_o, upT8, _b128(1.0 / (s_u * S_da)),
                )
                dxe_b = a2a8(a2a_out, dxes, 8)
                dgw_b = lax.all_to_all(dgs.reshape(El, W, cap), AX, 1, 0, tiled=True).reshape(E, cap)
                g_w, dh_r, _ = fsp.route2_bwd(w, h, norms, cfg_, (tok, slot) + rres, dxe_b, dgw_b,
                                              jnp.float32(0.01) * jnp.float32(inv_w), need_dh=True, skip_dnorm=True)
                g_w = lax.psum(g_w, AX)
                return g_w, dh + dh_r.astype(dh.dtype)

            self._fish_bwd_p1_local = _make_fb8_p1(True)
            self._fish_bwd_p1_tr_local = _make_fb8_p1(False)
            self._fish_bwd_p1 = jit(smap(self._fish_bwd_p1_local, mesh, (S, S, RES_SP), (S, S, S, S, S)))
            self._fish_bwd_p2 = jit(smap(fb8_p2_local, mesh, (S, R, S, S, RES_SP, S, S, S), (R, S)))
            self._fish_bwd_p2_local = fb8_p2_local
            self._fish_bwd_res_sp = RES_SP

            def _bwd_split(fl, w, h, xy, dh, res):
                g_fl, da8_o, dgs, S_da, gn = self._fish_bwd_p1(fl, dh, res)
                g_w, dh_out = self._fish_bwd_p2(fl, w, h, dh, res, da8_o, dgs, S_da)
                return g_fl, g_w, dh_out, gn
            self.fish_bwd = _bwd_split
        else:
            self.fish_bwd = jit(smap(fish_bwd_local, mesh, (S, R, S, S, S, RES_SP), (S, R, S, S)))
        self.fish_bwd_first = None
        self.fish_bwd_train = self.fish_bwd_train_first = None
        if fast_bwd:
            # Шар 0 отримує активації замороженого стовбура. Між шарами фішок передається повний котангенс.
            first_bwd_local = functools.partial(fish_bwd_local, need_dh=False, norm_at_expert=local_norm)
            self.fish_bwd_first = jit(smap(first_bwd_local, mesh, (S, R, S, S, S, FIRST_RES_SP), (S, R, S)))
        if getattr(cfg_, "fish_reuse_gnorm", False):
            if _fb8_split:
                self._fish_bwd_p1_tr = jit(smap(_make_fb8_p1(False), mesh, (S, S, RES_SP), (S, S, S, S, ())))

                def _bwd_split_tr(fl, w, h, xy, dh, res):
                    g_fl, da8_o, dgs, S_da, gn = self._fish_bwd_p1_tr(fl, dh, res)
                    g_w, dh_out = self._fish_bwd_p2(fl, w, h, dh, res, da8_o, dgs, S_da)
                    return g_fl, g_w, dh_out, gn
                self.fish_bwd_train = _bwd_split_tr
            else:
                train_bwd = functools.partial(fish_bwd_local, emit_gnorm=False)
                self.fish_bwd_train = jit(smap(train_bwd, mesh, (S, R, S, S, S, RES_SP), (S, R, S, ())))
            if fast_bwd:
                train_first = functools.partial(first_bwd_local, emit_gnorm=False)
                self.fish_bwd_train_first = jit(smap(train_first, mesh, (S, R, S, S, S, FIRST_RES_SP), (S, R, ())))

        RTS = max(1, int(_os.environ.get("RTS", "1")))
        self.trunk_stride = RTS if tt else 1
        # trunk_fish_boost = −1 (30.11): dh стовбура = dh хвоста (шлях ЧЕРЕЗ фішки ×(1+α) = ×0) → фішкам не потрібно
        # віддавати dh, тож шар 0 іде тими самими програмами, що й у замороженому кроці (fish_first / fish_bwd_first).
        self.fish_dh = not (tt and boost <= -1.0)
        if tt and self.trunk_stride == 1 and self.fish_dh:      # шар 0 має віддати dh у стовбур → звичайні програми фішок (fish_first/… — лише для замороженого)
            self.fish_first = self.fish_bwd_first = self.fish_bwd_train_first = None

        # 03.12 (рішення Стефана): RHC=1 більше НЕ вмикається за замовчуванням — голова 131K розморожується повністю.
        # При TNF8=1 + TNS=3 + RHEAD=1 (self.rhead_full) коротка гілка йде через NKI short FP8, а рідкісна (усі 131K
        # рядків без OOM Shared Scratchpad) — через nki_ce_onepass_tg_f8_save + nki_rare_ce_dw_f8 + psum_scatter під final bwd!
        from memarch_jax import tail_nki as _tn_hk0
        _rhc_on = os.environ.get("RHC", "0") == "1"
        _rsh_on = os.environ.get("RSH", "0") == "1"
        _tnf8_on0 = bool(os.environ.get("TNF8", "0") == "1" and os.environ.get("TNS", "0") == "3" and _tn_hk0.nki_active())
        _full_head_f8 = bool(
            tt and _rsh_on and (not _rhc_on) and _tnf8_on0 and self.trunk_stride == 1
            and getattr(cfg_, "tail_ce_nki", False) and int(cfg_.V) >= 1024 and int(cfg_.V) % 256 == 0 and d % 512 == 0
        )
        _rhk_on = bool(tt and _rsh_on and os.environ.get("RHK", "0") == "1" and (_rhc_on or _full_head_f8)
                       and getattr(cfg_, "tail_ce_nki", False) and _tn_hk0.nki_active())
        _rhk_ids_c = None
        _rhk_rem_extra = np.zeros((0,), dtype=np.int32)
        _rhk_rem_pos = None
        _rhk_compact_tail = False
        if _rhk_on:
            _sc0 = consts_["sc"]
            _sv0 = np.asarray(_sc0["sv_ids"], np.int32)
            _b0 = int(_sc0["bucket"])
            if getattr(cfg_, "remind_cand", False):
                _v0_r = int(getattr(cfg_, "remind_tok0", 1000)) + 512
                _rem_all = np.arange(_v0_r, _v0_r + 64, dtype=np.int32)
                _in_sv = set(_sv0.tolist()) | {_b0}
                _rhk_rem_extra = np.array([int(r) for r in _rem_all if int(r) not in _in_sv], dtype=np.int32)
                _rhk_ids_c = np.concatenate([_sv0, [_b0], _rhk_rem_extra]).astype(np.int32)
                _id_to_c = {int(v): i for i, v in enumerate(_rhk_ids_c.tolist())}
                _rhk_rem_pos = np.array([_id_to_c[int(r)] for r in _rem_all], dtype=np.int32)
            else:
                _rhk_ids_c = np.concatenate([_sv0, [_b0]]).astype(np.int32)
            _rhk_compact_tail = bool(
                N_loc <= ce.TOK and N_loc % 256 == 0 and d % 512 == 0 and int(_sc0["K"]) % 512 == 0
                and not getattr(cfg_, "iw_random", False) and not getattr(cfg_, "remind_strict", False)
            )
        from memarch_jax import stefan_accretion as _sa0
        _rst_m0 = _sa0.rst_mode() if tt else 0
        self.rhead = bool(
            _rhk_on and _rhk_compact_tail and _rst_m0 == 2
            and os.environ.get("REC", "0") == "1" and os.environ.get("REMB", "0") == "1"
            and os.environ.get("RHEAD", "0") == "1"
        )
        self.rhead_full = bool(self.rhead and _full_head_f8)
        self.rhyp = bool(_rsh_on and _rst_m0 == 2 and os.environ.get("RHYP", "0") == "1")
        self._rhead_unified = bool(self.rhead_full and self.rhyp and os.environ.get("RHU", "0") == "1")
        # Wave Z2 (04.12): 100%-unfrozen-head CCL overlap inside sgs=1 blocks (0 truncation, exact same math!):
        # 1) all_gather(h8_loc) (6.75ms) moves trunk_a -> fish_fwd_p1 (sgs=1, 9.79ms, 1.8ms CCL!)
        # 2) all_to_all(dW_rare)+sum (9.85ms) moves tail_f_bwd -> fish_bwd_p1 (sgs=1, 39.20ms, 0ms CCL!)
        self._h8_in_fish_p1 = bool(self.rhead_full and self._fish_p1 is not None and self.rhyp)
        self._fish_p1_h8 = None
        if self._h8_in_fish_p1:
            _fp1_loc = self._fish_p1_local
            def _fp1_h8_loc(fl, w, h, xy, capr, h8_loc):
                rdata, aux1, load1 = _fp1_loc(fl, w, h, xy, capr)
                head8_full = lax.all_gather(h8_loc, AX, axis=0, tiled=True)
                return rdata, aux1, load1, head8_full
            self._fish_p1_h8 = jit(smap(_fp1_h8_loc, mesh, (S, R, S, S, R, S), (self._fish_p1_rdata_sp, S, S, R)))
        self._dhr_in_fish_bwd_p1 = bool(self.rhead_full and self._fish_bwd_p1 is not None and self.rhyp and self.M == 1)
        self._fish_bwd_p1_hr = self._fish_bwd_p1_tr_hr = self._reduce_dhr_fn = None
        if self._dhr_in_fish_bwd_p1:
            def _wrap_fb_hr(p1_loc):
                def _loc(fl, dh, res, d_hr):
                    d_hr_a2a = lax.all_to_all(d_hr, AX, split_axis=0, concat_axis=0, tiled=True)
                    g_fl, da8_o, dgs, S_da, gn = p1_loc(fl, dh, res)
                    d_hr_sh = _tn_hk0.sum_w_e5m2_nki(d_hr_a2a, int(cfg_.V) // W, W, 1.0 / _tn_hk0.DW_RARE_F8_SCALE)
                    return g_fl, da8_o, dgs, S_da, gn, d_hr_sh
                return _loc
            self._fish_bwd_p1_hr = jit(smap(_wrap_fb_hr(self._fish_bwd_p1_local), mesh,
                                            (S, S, self._fish_bwd_res_sp, S), (S, S, S, S, S, S)))
            self._fish_bwd_p1_tr_hr = jit(smap(_wrap_fb_hr(self._fish_bwd_p1_tr_local), mesh,
                                               (S, S, self._fish_bwd_res_sp, S), (S, S, S, S, (), S)))
            self._reduce_dhr_fn = jit(smap(
                lambda d_hr: _tn_hk0.sum_w_e5m2_nki(
                    lax.all_to_all(d_hr, AX, split_axis=0, concat_axis=0, tiled=True),
                    int(cfg_.V) // W, W, 1.0 / _tn_hk0.DW_RARE_F8_SCALE),
                mesh, (S,), S,
            ))
        self._reduce_gr_fn = None
        self._reduce_head_fn = None
        self._emb_lookup_sh = None
        self._nr_pos_tbl = None
        self._ce_inc_meta = None

        # ---- хвіст: градієнт від локальної втрати ÷W, без колективів
        def _tail_impl(rest, h, c1, g, tau, rtn, xy, prep, mix_u, on_mix=None, rare_capacity=None, with_stats=True,
                       tt_cur=tt, hn_done=False, early_red=False):
            """mix_u (d,) — вага суміші від стану слова (--mix_ctx, вчиться з фішками; інакше не вживається).
            → dh, vec, tau_new, du (d,) f32 — градієнт mix_u (сума по ядрах; нулі без --mix_ctx)."""
            ce_ex = {k: v for k, v in rest.items() if k.startswith("_ce_")}
            rest_all = {k: v for k, v in rest.items() if not k.startswith("_ce_")} if ce_ex else rest
            # 29.11: диференціюємо ЛИШЕ ключі, що реально читає хвіст (final/head/norm/mix_w/…); emb/light_a/light_b/
            # l_head* у хвості доведено нульові → економія ~1.03 ГіБ/ядро HBM у кроці й у warm_jobs!
            _skip_diff = (_TRUNK_ONLY_REST | {"final", "norm"}) if hn_done else _TRUNK_ONLY_REST
            rest_diff = {k: v for k, v in rest_all.items() if k not in _skip_diff}
            rest_fix = {k: v for k, v in rest_all.items() if k in _skip_diff}
            _unified_hs_ids = None
            if tt_cur and _rhk_compact_tail and self.rhead and (
                "_head_c" in rest_diff or (self._rhead_unified and "_ce_full_w8" in ce_ex)
            ):
                # RHEAD=1: head шардований (S, 10.5 МБ/ядро); при _rhead_unified без _head_c (економія 42 МБ psum!)
                _h_loc = rest_diff.pop("head", None)
                _h_c = rest_diff.pop("_head_c", None)
                if _h_loc is not None:
                    rest_fix = dict(rest_fix, head=_h_loc)
                if _rhk_rem_pos is not None:
                    rest_fix["_head_rem_pos"] = jnp.asarray(_rhk_rem_pos)
                if _h_c is not None:
                    rest_diff["_head_s"] = _h_c
                else:
                    rest_diff["_head_s"] = jnp.broadcast_to(jnp.zeros((), jnp.bfloat16), (len(_rhk_ids_c), d))
                    _unified_hs_ids = (
                        jnp.asarray(consts_["sc"]["sv_ids"], jnp.int32),
                        int(consts_["sc"]["bucket"]),
                        jnp.asarray(_rhk_rem_extra, jnp.int32) if len(_rhk_rem_extra) > 0 else None,
                    )
                if self.rhead_full and "_ce_full_w8" in ce_ex:
                    # 100% розморожена голова 131K (RHC=0): zero-cost broadcast (V, d) e5m2 для повернення dW_rare (336 МБ)!
                    rest_diff["_head_rare_tag"] = jnp.broadcast_to(jnp.zeros((), jnp.float8_e5m2), (int(cfg_.V), d))
                _K_rh = int(consts_["sc"]["K"])
                if not self.rhead_full and "_ce_nr_w8" in ce_ex and self._nr_pos_tbl is not None:
                    # RHEAD=1 + TNF8=1: Wy напряму з реплікованого _ce_nr_w8 * isw (NKI indirect DMA, 0 all_to_all, 0 GPSIMD!)
                    _npt = self._nr_pos_tbl
                    def _wy_w8(y_r, _w8=ce_ex["_ce_nr_w8"], _isw=ce_ex["_ce_nr_isw"], _tbl=_npt):
                        _w2 = _w8.reshape(-1, d)
                        if (_tn_hk0.nki_active() and os.environ.get("TNS", "0") == "3"
                                and y_r.shape[0] % 256 == 0 and d % 512 == 0):
                            from trn import fish_nki as _fk_w
                            _p = _tn_hk0._get_kernels()[10][2](
                                jnp.asarray(_tbl, jnp.int32).reshape(-1, 1),
                                y_r.astype(jnp.int32).reshape(-1, 1),
                            )
                            _row8 = _fk_w.gather_rows[2](_w2, _p)
                        else:
                            _p = jnp.asarray(_tbl)[y_r]
                            _row8 = _w2[_p]
                        return (_row8.astype(F32) * _isw.astype(F32).reshape(())).astype(jnp.bfloat16)
                    rest_fix["_ce_wy_fn"] = _wy_w8
                elif "_ce_nr_w" in ce_ex and self._nr_pos_tbl is not None:
                    _npt = self._nr_pos_tbl
                    rest_fix["_ce_wy_fn"] = (lambda y_r, _wn=ce_ex["_ce_nr_w"]: _wn[jnp.asarray(_npt)[y_r]])
                elif (not self.rhead_full) and _h_loc is not None and _h_c is not None and self._emb_lookup_sh is not None:
                    rest_fix["_ce_wy_fn"] = (lambda y_r, _hl=_h_loc, _hc=_h_c[:_K_rh]: self._emb_lookup_sh(_hl, _hc, y_r))
            elif tt_cur and _rhk_compact_tail and "head" in rest_diff:
                # RHK=1: диференціюємо ЛИШЕ компактний _head_s (8222×2560 = 40 МБ) замість повної голови (641 МБ)!
                _h_full = rest_diff.pop("head")
                rest_fix = dict(rest_fix, head=_h_full)
                if _rhk_rem_pos is not None:
                    rest_fix["_head_rem_pos"] = jnp.asarray(_rhk_rem_pos)
                rest_diff["_head_s"] = _h_full[jnp.asarray(_rhk_ids_c)]

            def lf(h_, u_, rest_=rest_diff, g_=g):
                ts = dict(h=h_, lh=None, c1=c1, g=g_, tau=tau[0], rope_tau_new=rtn, rope_qtau_new=None, h_a=None,
                          s_=None, stats={}, snaps=None, _fish_done=(h_, jnp.zeros((), F32)),
                          _light_done=jnp.zeros((), F32), _frozen_head=not tt_cur)
                if hn_done:
                    ts["_hn_done"] = h_
                if on_mix is not None:
                    ts["on_mix"] = on_mix
                params = dict(rest_fix, **rest_, **ce_ex) if (rest_fix or ce_ex) else rest_
                if _unified_hs_ids is not None:
                    _sv_j, _b_i, _rem_j = _unified_hs_ids
                    _w8_f = ce_ex["_ce_full_w8"]
                    _isw_f = ce_ex["_ce_full_isw"].astype(F32).reshape(())
                    if (_tn_hk0.nki_active() and os.environ.get("TNS", "0") == "3"
                            and _sv_j.shape[0] % 256 == 0 and d % 512 == 0):
                        from trn import fish_nki as _fk_hs
                        _W8_s = _fk_hs.gather_rows[2](_w8_f, _sv_j.reshape(-1, 1))
                    else:
                        _W8_s = _w8_f[_sv_j]
                    _Ws_bf = (_W8_s.astype(F32) * _isw_f).astype(jnp.bfloat16)
                    _wr_bf = (_w8_f[_b_i].astype(F32) * _isw_f).astype(jnp.bfloat16)
                    if _rem_j is not None:
                        _Wrem_bf = (_w8_f[_rem_j].astype(F32) * _isw_f).astype(jnp.bfloat16)
                        _hc_val = jnp.concatenate([_Ws_bf, _wr_bf[None, :], _Wrem_bf], axis=0)
                    else:
                        _hc_val = jnp.concatenate([_Ws_bf, _wr_bf[None, :]], axis=0)
                    params["_head_s"] = _attach_grad_tag(_hc_val, rest_["_head_s"])
                    params["_ce_short_w8"] = (_W8_s, _isw_f)
                if mix_on:
                    params = dict(params, mix_u=u_)
                terms, total, tau_new, stats = model.loss_terms(params, consts_, xy, prep, tau, cfg_, True, False, None,
                                                                 _ts=ts, _ce_rare_capacity=rare_capacity)
                return total * jnp.float32(inv_w), (total, terms, stats, tau_new)
            tr_extra = ()
            if tt_cur:
                # розморожений стовбур: градієнт і по rest (голова, норми…) і по gate g (від induct_mix у стовбурі)
                (_, (total, terms, stats, tau_new)), (dh, du, d_rest, dg) = jax.value_and_grad(
                    lf, argnums=(0, 1, 2, 3), has_aux=True)(h, mix_u, rest_diff, g)
                du = lax.psum(du.astype(F32), AX) if mix_on else jnp.zeros(mix_u.shape, F32)
                if self._rhead_unified and "_head_s" in d_rest and "_head_rare_tag" in d_rest:
                    # Wave Z6: fold d_head_s directly into (131328, d) e5m2 dW_rare -> deletes 42MB _reduce_head psum from stefan_lo_opt!
                    _d_hs = d_rest.pop("_head_s")
                    _d_hr = d_rest["_head_rare_tag"]
                    _sc_f8 = F32(_tn_hk0.DW_RARE_F8_SCALE)
                    _n_re = len(_rhk_rem_extra)
                    if _n_re > 0:
                        _re_ids = jnp.asarray(_rhk_rem_extra, jnp.int32)
                        _old_re = _d_hr[_re_ids].astype(F32)
                        _new_re = (_old_re + _d_hs[-_n_re:].astype(F32) * _sc_f8).astype(jnp.float8_e5m2)
                        _hs_f8 = jnp.concatenate([
                            (_d_hs[:-_n_re].astype(F32) * _sc_f8).astype(jnp.float8_e5m2),
                            _new_re,
                        ], axis=0)
                    else:
                        _hs_f8 = (_d_hs.astype(F32) * _sc_f8).astype(jnp.float8_e5m2)
                    d_rest["_head_rare_tag"] = _d_hr.at[jnp.asarray(_rhk_ids_c, jnp.int32)].set(_hs_f8)
                if early_red and self._reduce_head_fn is not None and "_head_s" in d_rest:
                    d_hs = d_rest.pop("_head_s")
                    d_rest_red = {
                        k_: jax.tree_util.tree_map(lambda a: lax.psum(a.astype(F32), AX), v_)
                        for k_, v_ in d_rest.items()
                    }
                    d_rest_red["head"] = self._reduce_head_fn(d_hs)
                    tr_extra = (d_rest_red, dg)
                else:
                    tr_extra = (jax.tree_util.tree_map(lambda a: a[None] if a.ndim == 0 else a, d_rest), dg)
            elif mix_on:
                (_, (total, terms, stats, tau_new)), (dh, du) = jax.value_and_grad(lf, argnums=(0, 1), has_aux=True)(h, mix_u)
                du = lax.psum(du.astype(F32), AX)                     # градієнт середньої втрати (локальна ÷W) — сума ядер
            else:
                (_, (total, terms, stats, tau_new)), dh = jax.value_and_grad(lf, has_aux=True)(h, mix_u)
                du = jnp.zeros(mix_u.shape, F32)
            if not with_stats:
                # сесія 12: лише втрата (Instinct читає rvec[0]); статистики — NaN тієї самої довжини
                nk = len(self.keys["tail_terms"]) + len(self.keys["tail_stats"])
                return (dh, jnp.concatenate([total.astype(F32)[None], jnp.full((nk,), jnp.nan, F32)])[None],
                        tau_new.astype(F32), du) + tr_extra
            tk, tv = _pack({k: v for k, v in terms.items() if k not in ("aux", "light")})
            sk, sv = _pack({k: v for k, v in stats.items() if not k.startswith("_")})
            self.keys["tail_terms"], self.keys["tail_stats"] = tk, sk
            vec = jnp.concatenate([total.astype(F32)[None], tv, sv])[None]
            return (dh, vec, tau_new.astype(F32), du) + tr_extra

        self._tail_split3 = bool(
            tt and os.environ.get("TNF8", "0") == "1" and os.environ.get("TNS", "0") == "3"
            and _tn_hk0.nki_active() and bool(getattr(cfg_, "rope", False))
            and not getattr(cfg_, "stream_m", False) and not getattr(cfg_, "norm_dump_proj", False)
            and float(getattr(cfg_, "safe_norm_ratio", 0.0) or 0.0) <= 0.0
        )
        self._tail_f_cache = {}

        def _get_tail_final_pair(rest_ref, h_ref):
            if "pair" in self._tail_f_cache:
                return self._tail_f_cache["pair"]
            SD_ = jax.ShapeDtypeStruct
            loc_fin = jax.tree_util.tree_map(lambda a: SD_(a.shape, a.dtype), rest_ref["final"])
            loc_nrm = SD_(rest_ref["norm"].shape, rest_ref["norm"].dtype)
            loc_h = SD_((h_ref.shape[0] // W,) + h_ref.shape[1:], h_ref.dtype)
            r_light_f = model.remat_parts(False)[0]
            hyp_red = bool(self.rhyp and _rsh_on and self._reduce_gr_fn is not None and len(loc_fin) == 2)

            def _f_blk(blk_, h_):
                return model._light(blk_, h_, cfg_, r_light_f, tail=True)

            def _f_fin(fin_, nrm_, h_):
                hh = h_
                for blk_ in fin_:
                    hh = _f_blk(blk_, hh)
                return rmsnorm(hh, nrm_)

            meta_f = {}

            def _probe_f(fin_, nrm_, h_):
                in_lvs = jax.tree_util.tree_leaves((fin_, nrm_))
                id_in = {id(a): i for i, a in enumerate(in_lvs)}
                if hyp_red:
                    h1_, v0 = jax.vjp(_f_blk, fin_[0], h_)
                    h2_, v1 = jax.vjp(_f_blk, fin_[1], h1_)
                    hn_, vn = jax.vjp(rmsnorm, h2_, nrm_)
                    vjp = (v0, v1, vn)
                else:
                    hn_, vjp = jax.vjp(_f_fin, fin_, nrm_, h_)
                lvs, td = jax.tree_util.tree_flatten(vjp)
                slots, acts = [], []
                for lf in lvs:
                    if id(lf) in id_in:
                        slots.append(("p", id_in[id(lf)], False))
                    else:
                        is0 = (lf.ndim == 0)
                        slots.append(("a", len(acts), is0))
                        acts.append(lf[None] if is0 else lf)
                meta_f.update(td=td, slots=slots, n_act=len(acts), hn_dt=hn_.dtype)
                return acts

            jax.eval_shape(_probe_f, loc_fin, loc_nrm, loc_h)
            td_f, slots_f, n_act_f, hn_dt = meta_f["td"], meta_f["slots"], meta_f["n_act"], meta_f["hn_dt"]

            def _fwd_f(fin_, nrm_, h_, gather_blk=None):
                if hyp_red:
                    f0 = gather_blk(fin_[0], 0) if gather_blk is not None else fin_[0]
                    h1_, v0 = jax.vjp(_f_blk, f0, h_)
                    f1 = gather_blk(fin_[1], 1) if gather_blk is not None else fin_[1]
                    h2_, v1 = jax.vjp(_f_blk, f1, h1_)
                    hn_, vn = jax.vjp(rmsnorm, h2_, nrm_)
                    vjp = (v0, v1, vn)
                    fin_out = [f0, f1]
                else:
                    fin_out = ([gather_blk(b_, bi) for bi, b_ in enumerate(fin_)] if gather_blk is not None else fin_)
                    hn_, vjp = jax.vjp(_f_fin, fin_out, nrm_, h_)
                lvs, _ = jax.tree_util.tree_flatten(vjp)
                acts = tuple(
                    (lvs[i][None] if is0 else lvs[i])
                    for i, (kind, _, is0) in enumerate(slots_f) if kind == "a"
                )
                return (hn_, acts, fin_out) if gather_blk is not None else (hn_, acts)

            def _bwd_f(fin_, nrm_, acts, dhn_, *extra_bwd):
                in_lvs = jax.tree_util.tree_leaves((fin_, nrm_))
                full_lvs = [
                    in_lvs[idx] if kind == "p" else (acts[idx][0] if is0 else acts[idx])
                    for kind, idx, is0 in slots_f
                ]
                vjp = jax.tree_util.tree_unflatten(td_f, full_lvs)
                if hyp_red:
                    v0, v1, vn = vjp
                    dh2, d_nrm = vn(dhn_.astype(hn_dt))
                    d_hr_sh = None
                    if self.rhead_full and not self._dhr_in_fish_bwd_p1 and extra_bwd:
                        # 100% розморожена голова 131K (RHC=0): FP8 e5m2 all_to_all (336 МБ замість 672 МБ BF16!) + LNC=2 sum -> (2052, d) bf16!
                        d_hr_a2a = lax.all_to_all(extra_bwd[0], AX, split_axis=0, concat_axis=0, tiled=True)
                        d_hr_sh = _tn_hk0.sum_w_e5m2_nki(d_hr_a2a, int(cfg_.V) // W, W, 1.0 / _tn_hk0.DW_RARE_F8_SCALE)
                    d_fin1, dh1 = v1(dh2)
                    # RHYP=1: reduce-scatter(d_fin1, 105 МБ) стартує одразу після final[1] під 20 мс final[0] bwd!
                    d_fin1, dh1 = lax.optimization_barrier((d_fin1, dh1))
                    d_fin1_r = self._reduce_gr_fn(jax.tree_util.tree_map(lambda a: a.astype(F32), d_fin1))
                    d_fin0, dh = v0(dh1)
                    d_fin0_r = self._reduce_gr_fn(jax.tree_util.tree_map(lambda a: a.astype(F32), d_fin0))
                    d_nrm_r = lax.psum(d_nrm.astype(F32), AX)
                    if d_hr_sh is not None:
                        return dh, [d_fin0_r, d_fin1_r], d_nrm_r, d_hr_sh
                    return dh, [d_fin0_r, d_fin1_r], d_nrm_r
                d_fin, d_nrm, dh = vjp(dhn_.astype(hn_dt))
                return dh, d_fin, d_nrm

            act_sp = (S,) * n_act_f
            if hyp_red:
                fin_g_sp = [jax.tree_util.tree_map(lambda a: S if self.shard_ok(a) else R, b_) for b_ in loc_fin]
                _hr_in_fb = bool(self.rhead_full and not self._dhr_in_fish_bwd_p1)
                bwd_in_sp = (R, R, act_sp, S, S) if _hr_in_fb else (R, R, act_sp, S)
                bwd_out_sp = (S, fin_g_sp, R, S) if _hr_in_fb else (S, fin_g_sp, R)
            else:
                bwd_in_sp = (R, R, act_sp, S)
                bwd_out_sp = (S, S, S)
            pair = (
                jit(smap(_fwd_f, mesh, (R, R, S), (S, act_sp))),
                jit(smap(_bwd_f, mesh, bwd_in_sp, bwd_out_sp)),
            )
            self._tail_f_cache.update(pair=pair, fwd_local=_fwd_f, bwd_local=_bwd_f, act_sp=act_sp,
                                      bwd_out_sp=bwd_out_sp, hyp_red=hyp_red)
            return pair
        self._get_tail_final_pair = _get_tail_final_pair
        self._tail_fbwd_fp1_built = {}

        def _get_tail_f_bwd_fish_p1(rest_ref, h_ref, emit_gnorm=False):
            """RHYP=1 Hyperop NEFF: tail_f_bwd (final[1]+final[0] bwd + pipelined psum_scatter(d_fin)) + fish_bwd_p1
            в ОДНІЙ програмі: psum_scatter(d_fin0) (105 МБ, ~2.3 мс) перекривається під 32 мс bwd_fish_f8,
            dh (42 МБ) лишається у графі без запису/читання HBM, -1 NEFF!"""
            key = bool(emit_gnorm)
            if key not in self._tail_fbwd_fp1_built:
                _get_tail_final_pair(rest_ref, h_ref)
                _bwd_f = self._tail_f_cache["bwd_local"]
                _act_sp = self._tail_f_cache["act_sp"]
                _bwd_out_sp = self._tail_f_cache["bwd_out_sp"]
                _p1_loc = self._fish_bwd_p1_local if key else self._fish_bwd_p1_tr_local
                _res_sp = self._fish_bwd_res_sp

                def _fb_p1_loc(fin_full, nrm, acts, dhn, fl, res):
                    dh, d_fin, d_nrm = _bwd_f(fin_full, nrm, acts, dhn)
                    g_fl, da8_o, dgs, S_da, gn = _p1_loc(fl, dh, res)
                    return dh, d_fin, d_nrm, g_fl, da8_o, dgs, S_da, gn

                gn_sp = S if key else ()
                self._tail_fbwd_fp1_built[key] = jit(smap(
                    _fb_p1_loc, mesh,
                    (R, R, _act_sp, S, S, _res_sp),
                    _bwd_out_sp + (S, S, S, S, gn_sp),
                ))
            return self._tail_fbwd_fp1_built[key]
        self._get_tail_f_bwd_fish_p1 = _get_tail_f_bwd_fish_p1

        def _ce_rest_slice(rest_ex):
            _sk = _TRUNK_ONLY_REST | {"final", "norm"}
            return {k: v for k, v in rest_ex.items() if k not in _sk}
        self._ce_rest_slice = _ce_rest_slice

        def _make_tail_set(tt_cur, hn_done=False, rest_in_sp=R, drest_out_sp=S, early_red=False, big=0):
            if ptr_on:
                def tl(rest, h, c1, g, on_mix, tau, rtn, xy, prep, mix_u, rare_capacity=None, with_stats=True):
                    return _tail_impl(rest, h, c1, g, tau, rtn, xy, prep, mix_u, on_mix=on_mix,
                                      rare_capacity=rare_capacity, with_stats=with_stats, tt_cur=tt_cur,
                                      hn_done=hn_done, early_red=early_red)
                ti, to = (rest_in_sp, S, S, S, S, R, R, S, S, R), (S, S, R, R)
            else:
                def tl(rest, h, c1, g, tau, rtn, xy, prep, mix_u, rare_capacity=None, with_stats=True):
                    return _tail_impl(rest, h, c1, g, tau, rtn, xy, prep, mix_u,
                                      rare_capacity=rare_capacity, with_stats=with_stats, tt_cur=tt_cur,
                                      hn_done=hn_done, early_red=early_red)
                ti, to = (rest_in_sp, S, S, S, R, R, S, S, R), (S, S, R, R)
            if tt_cur:
                to = to + (drest_out_sp, S)
            if big:      # RCB: та сама програма хвоста (зі статистиками) з більшою місткістю рідкісної CE
                return jit(smap(functools.partial(tl, rare_capacity=big), mesh, ti, to))
            t_main = jit(smap(tl, mesh, ti, to))
            t_comp = None
            if (getattr(cfg_, "tail_ce_skip_padding", False)
                    and ce.short_rare_capacity(N_loc, consts_["sc"]) > TAIL_CE_COMPACT_ROWS):
                t_comp = jit(smap(functools.partial(tl, rare_capacity=TAIL_CE_COMPACT_ROWS), mesh, ti, to))
            t_fast = jit(smap(functools.partial(tl, with_stats=False), mesh, ti, to))
            return t_main, t_comp, t_fast

        self._tail_ce = self._tail_ce_compact = self._tail_ce_fast = None
        self._tail_ce_lazy_built = None

        def _get_tail_ce_set(rest_ex):
            if self._tail_ce_lazy_built is not None:
                return self._tail_ce_lazy_built
            rc = _ce_rest_slice(rest_ex)
            r_in_sp = {k: (S if (k == "head" and self.rhead) else R) for k in rc}
            # Не робимо early_red у tail_ce (у кінці без перекриття це +5.74мс); редукуємо _head_s у stefan_lo_opt під L1/L0!
            self._tail_ce_lazy_built = _make_tail_set(tt, hn_done=True, rest_in_sp=r_in_sp, drest_out_sp=S, early_red=False)
            return self._tail_ce_lazy_built
        self._get_tail_ce_set = _get_tail_ce_set
        self._tail_ce_big_built = None
        self.rare_big = rare_big_rows(cfg_, consts_) if (self._tail_split3 and tt and (self.rhead or self.rhyp)) else 0

        def _get_tail_ce_big(rest_ex):
            if self._tail_ce_big_built is None:
                r_in_sp = {k: (S if (k == "head" and self.rhead) else R) for k in _ce_rest_slice(rest_ex)}
                self._tail_ce_big_built = _make_tail_set(tt, hn_done=True, rest_in_sp=r_in_sp, drest_out_sp=S, big=self.rare_big)
            return self._tail_ce_big_built
        self._get_tail_ce_big = _get_tail_ce_big

        if self._tail_split3:
            if not (self.rhead or self.rhyp):
                self._tail_ce, self._tail_ce_compact, self._tail_ce_fast = _make_tail_set(tt, hn_done=True)

            def _wrap_split3(idx_kind):
                def g(rest, h, *a):
                    f_fwd, f_bwd = _get_tail_final_pair(rest, h)
                    hn, acts = f_fwd(rest["final"], rest["norm"], h)
                    if self.rhead or self.rhyp:
                        ce_fn = _get_tail_ce_set(rest)[idx_kind]
                        dhn, vec, tau_new, du, d_rest_ce, dg = ce_fn(_ce_rest_slice(rest), hn, *a)
                    else:
                        ce_fn = (self._tail_ce, self._tail_ce_compact, self._tail_ce_fast)[idx_kind]
                        dhn, vec, tau_new, du, d_rest_ce, dg = ce_fn(rest, hn, *a)
                    if self.rhead_full and "_head_rare_tag" in d_rest_ce:
                        d_hr_ = d_rest_ce.pop("_head_rare_tag")
                        if self._dhr_in_fish_bwd_p1:
                            dh, d_fin, d_nrm = f_bwd(rest["final"], rest["norm"], acts, dhn)
                            d_hr_sh = self._reduce_dhr_fn(d_hr_)
                        else:
                            dh, d_fin, d_nrm, d_hr_sh = f_bwd(rest["final"], rest["norm"], acts, dhn, d_hr_)
                        d_rest = dict(d_rest_ce, final=d_fin, norm=d_nrm, _head_rare_sh=d_hr_sh)
                    else:
                        dh, d_fin, d_nrm = f_bwd(rest["final"], rest["norm"], acts, dhn)
                        d_rest = dict(d_rest_ce, final=d_fin, norm=d_nrm)
                    return dh, vec, tau_new, du, d_rest, dg
                return g

            _has_comp = bool(
                getattr(cfg_, "tail_ce_skip_padding", False)
                and ce.short_rare_capacity(N_loc, consts_["sc"]) > TAIL_CE_COMPACT_ROWS
            )
            self.tail = _wrap_split3(0)
            self.tail_compact = _wrap_split3(1) if _has_comp else None
            self.tail_fast = _wrap_split3(2)
        else:
            self.tail, self.tail_compact, self.tail_fast = _make_tail_set(tt)
        self.tail_frz, self.tail_compact_frz, self.tail_fast_frz = (
            _make_tail_set(False) if (tt and self.trunk_stride >= 2) else (None, None, None)
        )
        # --tail_ce_wt (агент хвоста, 23.11): голова заморожена → W.T, W[sv_ids], W[sv_ids].T рахуються раз окремою
        # програмою й додаються до rest лише для програм хвоста (ті самі значення; ядра CE без транспонувань W на PE).
        # З RTS>=2 cache автоматично перераховує ex при зміні id(head) після кроку оновлення стовбура!
        self._ce_extra = None
        self._ce_cache = {}
        self._ce_lock = threading.Lock()
        self._ce_mk_extra = None
        _tnf8_on = bool(os.environ.get("TNF8", "0") == "1" and os.environ.get("TNS", "0") == "3" and _tn_hk0.nki_active())
        if self.rhead_full:
            def _mk_full_extra_local(head_sh):
                m_hd = lax.pmax(jnp.max(jnp.abs(head_sh)).astype(F32), AX)
                sw_h = _tn_hk0._p2(m_hd, 7)
                isw_h = (F32(1.0) / sw_h).reshape(1)
                h8_loc = (head_sh.astype(F32) * sw_h).astype(_tn_hk0.F8E)
                w8_full = lax.all_gather(h8_loc, AX, axis=0, tiled=True)
                return {"_ce_full_w8": w8_full, "_ce_full_isw": isw_h}
            self._ce_mk_extra = jit(smap(_mk_full_extra_local, mesh, (S,), R))
            self._ce_inc = None
            self._ce_inc_f8 = False
            self._ce_full_step = None

            def with_extra_full(rest):
                head = rest["head"]
                if isinstance(head, jax.ShapeDtypeStruct):
                    r_sh = NamedSharding(mesh, R)
                    ex = {
                        "_ce_full_w8": jax.ShapeDtypeStruct((int(cfg_.V), d), _tn_hk0.F8E, sharding=r_sh),
                        "_ce_full_isw": jax.ShapeDtypeStruct((1,), F32, sharding=r_sh),
                    }
                elif self._ce_full_step is not None and self._ce_full_step.get("key") == id(head):
                    ex = self._ce_full_step["ex"]
                else:
                    ex = self._ce_mk_extra(head)
                    self._ce_full_step = {"key": id(head), "ex": ex, "ref": head}
                out = dict(rest, **ex)
                if not self._rhead_unified:
                    out["_head_c"] = self._get_head_c(rest)
                return out
            self._ce_extra = with_extra_full

            def _wrap_full(f):
                if f is None:
                    return None

                def g(rest, *a):
                    return f(with_extra_full(rest), *a)
                if hasattr(f, "lower"):
                    g.lower = lambda rest, *a: f.lower(with_extra_full(rest), *a)
                if hasattr(f, "ce_fn"):
                    g.ce_fn = f.ce_fn
                g.inner = f
                return g
            self.tail, self.tail_compact, self.tail_fast = (
                _wrap_full(self.tail), _wrap_full(self.tail_compact), _wrap_full(self.tail_fast)
            )
        elif (getattr(cfg_, "tail_ce_wt", False) and getattr(cfg_, "tail_ce_onepass", False)
                and getattr(cfg_, "tail_ce_nki", False) and (not tt or self.trunk_stride >= 2 or _rhc_on)):
            sv_np = np.asarray(consts_["sc"]["sv_ids"]).astype(np.int32)

            nr_on = bool(getattr(cfg_, "tail_ce_nr", False))
            nr_np = np.setdiff1d(np.arange(cfg_.V, dtype=np.int32), sv_np).astype(np.int32)   # зростаючі, з кошиком V-1
            _nr_pos_tbl = np.zeros(int(cfg_.V), dtype=np.int32)
            _nr_pos_tbl[nr_np] = np.arange(len(nr_np), dtype=np.int32)
            self._nr_pos_tbl = _nr_pos_tbl
            # 29.11: з RHC=1 і tt=True (trunk_stride=1) коротка гілка бере _take_short_rows_rhc(head), а рідкісна —
            # лише _ce_nr_w/_ce_nr_t/_ce_nr_ids; _ce_head_t (641 МіБ) і _ce_short_w/t (160 МіБ) не читаються → економія 801 МіБ/ядро!
            _nr_only = bool(tt and self.trunk_stride == 1 and _rhc_on and nr_on)
            _nr_f8 = bool(_nr_only and _tnf8_on and len(nr_np) >= 512 and len(nr_np) % 256 == 0 and d % 512 == 0)

            def ce_extra_local(head):
                if self.rhead:
                    head = lax.all_gather(head, AX, axis=0, tiled=True)
                if _nr_f8:
                    wn = head[jnp.asarray(nr_np)]
                    sw = _tn_hk0._p2(jnp.max(jnp.abs(wn)).astype(F32), 7)
                    wn8 = (wn.astype(F32) * sw).astype(_tn_hk0.F8E)
                    # 256-block-tiled 3D layout (NB, 256, D) / (NB, D, 256): ce_inc updates along major axis=0 (~0.05ms!)
                    nb_nr = len(nr_np) // 256
                    w3 = wn8.reshape(nb_nr, 256, d)
                    return {"_ce_nr_w8": w3, "_ce_nr_t8": w3.swapaxes(1, 2), "_ce_nr_isw": (F32(1.0) / sw).reshape(1),
                            "_ce_nr_ids": jnp.asarray(nr_np)}
                if _nr_only:
                    wn = head[jnp.asarray(nr_np)]
                    return {"_ce_nr_w": wn, "_ce_nr_t": wn.T, "_ce_nr_ids": jnp.asarray(nr_np)}
                ws = head[jnp.asarray(sv_np)]
                ex = {"_ce_head_t": head.T, "_ce_short_w": ws, "_ce_short_t": ws.T}
                if nr_on:
                    wn = head[jnp.asarray(nr_np)]
                    ex.update(_ce_nr_w=wn, _ce_nr_t=wn.T, _ce_nr_ids=jnp.asarray(nr_np))
                return ex
            self._ce_mk_extra = jit(smap(ce_extra_local, mesh, (S if self.rhead else R,), R))
            # RCX=1 (30.11 + 02.12): з RHC=1 (_nr_only) у _ce_nr_w8/_ce_nr_t8 оновлюється 1 вирівняний 256-рядковий блок
            # по мажорній axis=0 (donate, ~0.05 мс, без копіювання 315 МБ!).
            self._ce_inc = None
            self._ce_inc_f8 = _nr_f8
            if _nr_only and os.environ.get("RCX", "0") == "1":
                b_last = int(nr_np[-1])
                _rem_ext = _rhk_rem_extra
                _rem_nr_pos = np.searchsorted(nr_np, _rem_ext).astype(np.int32) if len(_rem_ext) > 0 else np.zeros((0,), dtype=np.int32)
                if len(_rem_ext) > 0:
                    assert np.all(nr_np[_rem_nr_pos] == _rem_ext)
                _rem_a0 = (int(_rem_nr_pos[0]) // 256) * 256 if len(_rem_ext) > 0 else 0
                _rem_a1 = ((int(_rem_nr_pos[-1]) // 256) + 1) * 256 if len(_rem_ext) > 0 else 0
                _rem_aligned = bool(len(_rem_ext) > 0 and _rem_a1 <= len(nr_np) and (_rem_a1 - _rem_a0) <= 512)
                _rem_blk_ids = nr_np[_rem_a0:_rem_a1].astype(np.int32) if _rem_aligned else np.zeros((0,), dtype=np.int32)
                _rem_b0 = _rem_a0 // 256
                _rem_nb = (_rem_a1 - _rem_a0) // 256
                _rem_loc_pos = (_rem_nr_pos - _rem_a0).astype(np.int32) if _rem_aligned else np.zeros((0,), dtype=np.int32)
                _inc_h_ids = np.concatenate([[b_last], _rem_ext]).astype(np.int32)
                _inc_nr_pos = np.searchsorted(nr_np, _inc_h_ids).astype(np.int32)
                assert np.all(nr_np[_inc_nr_pos] == _inc_h_ids)
                self._ce_inc_meta = (_rem_ext, _rem_aligned, _rem_b0, _rem_nb, _rem_loc_pos, _rem_nr_pos)

                def _ce_inc_headc_f8_local(head_c, w8_old, t8_old, isw_sc):
                    sw = F32(1.0) / isw_sc.astype(F32).reshape(())
                    if len(_rem_ext) == 0:
                        return w8_old, t8_old
                    rem8 = (head_c[-len(_rem_ext):].astype(F32) * sw).astype(_tn_hk0.F8E)
                    if _rem_aligned:
                        blk_old = lax.dynamic_slice_in_dim(w8_old, _rem_b0, _rem_nb, axis=0).reshape(_rem_nb * 256, d)
                        blk_new = blk_old.at[jnp.asarray(_rem_loc_pos)].set(rem8).reshape(_rem_nb, 256, d)
                        w8_new = lax.dynamic_update_slice_in_dim(w8_old, blk_new, _rem_b0, axis=0)
                        t8_new = lax.dynamic_update_slice_in_dim(t8_old, blk_new.swapaxes(1, 2), _rem_b0, axis=0)
                        return w8_new, t8_new
                    w2 = w8_old.reshape(-1, d)
                    t2 = t8_old.swapaxes(1, 2).reshape(-1, d).T
                    pos_j = jnp.asarray(_rem_nr_pos)
                    w2 = w2.at[pos_j].set(rem8).reshape(w8_old.shape)
                    t2 = t2.at[:, pos_j].set(rem8.T).T.reshape(w8_old.shape).swapaxes(1, 2)
                    return w2, t2
                self._ce_inc_headc_f8_local = _ce_inc_headc_f8_local

                if _nr_f8:
                    def ce_inc_local(head, w8_old, t8_old, isw_sc):
                        if self.rhead:
                            return _ce_inc_headc_f8_local(head, w8_old, t8_old, isw_sc)
                        sw = F32(1.0) / isw_sc.astype(F32).reshape(())
                        if len(_rem_ext) == 0:
                            # b_last has sv_mask == -1e4 -> exact no-op for rare_ce; return aliased buffers directly!
                            return w8_old, t8_old
                        elif _rem_aligned:
                            # Single major-axis (axis=0) dynamic_update_slice_in_dim -> 100% in-place, ~0.05ms!
                            blk8 = (head[jnp.asarray(_rem_blk_ids)].astype(F32) * sw).astype(_tn_hk0.F8E).reshape(_rem_nb, 256, d)
                            w8_new = lax.dynamic_update_slice_in_dim(w8_old, blk8, _rem_b0, axis=0)
                            t8_new = lax.dynamic_update_slice_in_dim(t8_old, blk8.swapaxes(1, 2), _rem_b0, axis=0)
                            return w8_new, t8_new
                        else:
                            w2 = w8_old.reshape(-1, d)
                            t2 = t8_old.swapaxes(1, 2).reshape(-1, d).T
                            rows8 = (head[jnp.asarray(_inc_h_ids)].astype(F32) * sw).astype(_tn_hk0.F8E)
                            pos_j = jnp.asarray(_inc_nr_pos)
                            w2 = w2.at[pos_j].set(rows8).reshape(w8_old.shape)
                            t2 = t2.at[:, pos_j].set(rows8.T).T.reshape(w8_old.shape).swapaxes(1, 2)
                            return w2, t2
                    self._ce_inc_local = ce_inc_local
                    self._ce_inc = jit(smap(ce_inc_local, mesh, (R, R, R, R), (R, R)), donate_argnums=(1, 2))
                else:
                    def ce_inc_local(head, w_old, t_old):
                        if self.rhead:
                            if len(_rem_ext) == 0:
                                return w_old, t_old
                            rem_b = head[-len(_rem_ext):]
                            pos_j = jnp.asarray(_rem_nr_pos)
                            return w_old.at[pos_j].set(rem_b), t_old.at[:, pos_j].set(rem_b.T)
                        if len(_rem_ext) == 0:
                            row = lax.dynamic_slice_in_dim(head, b_last, 1, axis=0)              # (1, D)
                            w_new = lax.dynamic_update_slice_in_dim(w_old, row, w_old.shape[0] - 1, axis=0)
                            t_new = lax.dynamic_update_slice_in_dim(t_old, row.T, t_old.shape[1] - 1, axis=1)
                        elif _rem_aligned:
                            blk = head[jnp.asarray(_rem_blk_ids)]
                            w_new = lax.dynamic_update_slice_in_dim(w_old, blk, _rem_a0, axis=0)
                            t_new = lax.dynamic_update_slice_in_dim(t_old, blk.T, _rem_a0, axis=1)
                        else:
                            rows = head[jnp.asarray(_inc_h_ids)]
                            pos_j = jnp.asarray(_inc_nr_pos)
                            w_new = w_old.at[pos_j].set(rows)
                            t_new = t_old.at[:, pos_j].set(rows.T)
                        return w_new, t_new
                    self._ce_inc_local = ce_inc_local
                    self._ce_inc = jit(smap(ce_inc_local, mesh, (R, R, R), (R, R)), donate_argnums=(1, 2))

            def _set_ce_nr_cache(rest, w_n, t_n):
                with self._ce_lock:
                    cache = self._ce_cache
                    if "ex" in cache:
                        ex0 = cache["ex"]
                        if self._ce_inc_f8:
                            ex = dict(ex0, _ce_nr_w8=w_n, _ce_nr_t8=t_n)
                        else:
                            ex = dict(ex0, _ce_nr_w=w_n, _ce_nr_t=t_n)
                        cache.clear()
                        cache.update(key=id(rest["head"]), ex=ex, ref=rest["head"])
            self._set_ce_nr_cache = _set_ce_nr_cache

            def with_extra(rest):
                head = rest["head"]
                mk_ex = self._ce_mk_extra
                if isinstance(head, jax.ShapeDtypeStruct):
                    ex = jax.eval_shape(mk_ex, head)
                    r_sh = NamedSharding(mesh, R)
                    ex = {k: jax.ShapeDtypeStruct(v.shape, v.dtype, sharding=r_sh) for k, v in ex.items()}
                else:
                    with self._ce_lock:
                        cache = self._ce_cache
                        key = id(head)
                        if cache.get("key") != key:
                            if self._ce_inc is not None and "ex" in cache:
                                ex0 = cache["ex"]
                                h_arg = self._get_head_c(rest) if self.rhead else head
                                if self._ce_inc_f8:
                                    w_n, t_n = self._ce_inc(h_arg, ex0["_ce_nr_w8"], ex0["_ce_nr_t8"], ex0["_ce_nr_isw"])
                                    ex = dict(ex0, _ce_nr_w8=w_n, _ce_nr_t8=t_n)
                                else:
                                    w_n, t_n = self._ce_inc(h_arg, ex0["_ce_nr_w"], ex0["_ce_nr_t"])
                                    ex = dict(ex0, _ce_nr_w=w_n, _ce_nr_t=t_n)
                            else:
                                ex = mk_ex(head)
                            cache.clear()
                            cache.update(key=key, ex=ex, ref=head)
                        else:
                            ex = cache["ex"]
                if self.rhead:
                    return dict(rest, _head_c=self._get_head_c(rest), **ex)
                return dict(rest, **ex)
            self._ce_extra = with_extra

            def wrap(f):
                if f is None:
                    return None

                def g(rest, *a):
                    return f(with_extra(rest), *a)
                if hasattr(f, "lower"):
                    g.lower = lambda rest, *a: f.lower(with_extra(rest), *a)
                if hasattr(f, "ce_fn"):
                    g.ce_fn = f.ce_fn
                g.inner = f
                return g
            if not tt:
                self.tail, self.tail_compact, self.tail_fast = wrap(self.tail), wrap(self.tail_compact), wrap(self.tail_fast)
            else:
                if _rhc_on:
                    self.tail, self.tail_compact, self.tail_fast = wrap(self.tail), wrap(self.tail_compact), wrap(self.tail_fast)
                self.tail_frz, self.tail_compact_frz, self.tail_fast_frz = (
                    wrap(self.tail_frz), wrap(self.tail_compact_frz), wrap(self.tail_fast_frz)
                )

        # ---- 25.11 бекворд стовбура (--unfreeze_trunk). Стовбур не зберігає проміжків у прямому проході (trunk_h як
        # був) → тут перерахунок і vjp: котангенси dh (вихід першого шару фішок назад; з --trunk_fish_boost уже
        # підсилений), dg (gate суміші з хвоста), 0.3/W — доданок легкої голови (його рахує стовбур, не хвіст).
        # d_tail — градієнт rest від хвоста (голова…, локальний); сума + psum → градієнт середньої втрати (R).
        self.trunk_bwd = None
        self.trunk_noremat = bool(tt and os.environ.get("RBS", "0") == "1")
        self._nr_cache = {}
        self.remb = False
        self.rpag = False
        self.rpag_fin = False
        self.rtr_fast = False
        self.rst_ovl = False
        self.shard_ok = lambda a: False
        self.rest_spec = lambda rest: R
        self.shard_rest = lambda rest: rest
        from memarch_jax import stefan_accretion as _sa
        self.stefan_mode = _sa.rst_mode() if tt else 0
        self.stefan_curv_mode = "tidal" if self.stefan_mode == 1 else "none"
        self._stefan_box = {"past": None, "pending": None, "step": 0}
        if self.stefan_mode > 0:
            self.trunk_noremat = False
        if tt:
            RSH = os.environ.get("RSH", "0") == "1"
            RG16 = os.environ.get("RG16", "0") == "1"
            self.shard_ok = shard_ok = lambda a: (a.ndim >= 1 and a.shape[0] % W == 0 and a.size >= (1 << 20))

            def _reduce_gr(gr):
                if RSH:
                    # RSH=1: великі тензори — reduce-scatter по рядках (кожне ядро отримує суму свого 1/W рядків;
                    # RG16=1 — передача в bf16), решта — psum як було
                    def red(a):
                        if shard_ok(a):
                            return lax.psum_scatter(a.astype(jnp.bfloat16) if RG16 else a, AX,
                                                    scatter_dimension=0, tiled=True).astype(F32)
                        return lax.psum(a, AX)
                    return jax.tree_util.tree_map(red, gr)
                return jax.tree_util.tree_map(lambda a: lax.psum(a, AX), gr)
            self._reduce_gr_fn = _reduce_gr

            # RHK=1 (30.11, з RHC=1 і RSH=1): градієнт голови від хвоста ненульовий ЛИШЕ в рядках sv_ids і кошика b
            # (_take_short_rows_rhc_bwd; решта рядків — точні нулі, 93.7% тензора). Замість reduce-scatter щільних
            # 131K×2560 — psum компактних (K+1)×2560 і розкладка у свій шард рядків (ті самі суми, ті самі нулі).
            # Лише коли хвіст справді йде NKI-гілкою RHC (_short_ce_top_rhc: голова читається тільки через
            # _take_short_rows_rhc) — інакше (CPU/без NKI) градієнт голови щільний і RHK вимикається.
            RHK = _rhk_on
            self.head_compact_ids = None
            if RHK:
                _ids_c = _rhk_ids_c
                self.head_compact_ids = _ids_c
                _Vh = int(cfg_.V)
                _Rs = _Vh // W
                _slot = np.full(_Vh, len(_ids_c), np.int32)
                _slot[_ids_c] = np.arange(len(_ids_c), dtype=np.int32)

                def _reduce_head(d_head_local):
                    gc = d_head_local if d_head_local.shape[0] == len(_ids_c) else d_head_local[jnp.asarray(_ids_c)]
                    gc = lax.psum(gc.astype(jnp.bfloat16) if RG16 else gc.astype(F32), AX)
                    gz = jnp.concatenate([gc, jnp.zeros((1, gc.shape[1]), gc.dtype)], axis=0)
                    sl = lax.dynamic_slice_in_dim(jnp.asarray(_slot), lax.axis_index(AX) * _Rs, _Rs)
                    return gz[sl].astype(F32)
                self._reduce_head_fn = _reduce_head

                def _reduce_gr_h(gr, head_c=None):
                    gh = head_c if head_c is not None else gr.pop("head")
                    gr.pop("head", None)
                    out = _reduce_gr(gr)
                    out["head"] = _reduce_head(gh)
                    return out
            else:
                def _reduce_gr_h(gr, head_c=None):
                    return _reduce_gr(gr)

            # REC=1 (30.11, з RSH=1): градієнт emb від SBH ненульовий лише в рядках слів кроку (8192 на ядро з 131K).
            # Замість щільного zeros(V,d).at[x].add + reduce-scatter 672 МБ: (1) рядки sv_ids (часті слова) — psum
            # компактних K×d і розкладка у свій шард (як RHK); (2) рідкісні слова — свій шард рядків кожного власника
            # отримує їх через all_to_all з місткістю EC різних рідкісних id на пару (ядро, власник). Ранг id серед
            # рідкісних цього ядра у шарді власника — префіксна сума таблиці присутності (матмул на трикутну 0/1,
            # точні цілі). Ті самі суми (f32 у ядрі, bf16 між ядрами як RG16), ті самі нулі в решті рядків.
            REC = bool(RSH and os.environ.get("REC", "0") == "1" and self.stefan_mode == 2)
            self.emb_cap = 0
            if REC:
                _sce = consts_["sc"]
                _sv_e = np.asarray(_sce["sv_ids"]).astype(np.int32)
                _Ve, _Ke = int(cfg_.V), int(len(_sv_e))
                _Rse = _Ve // W
                _EC = int(os.environ.get("REC_CAP", "256"))
                self.emb_cap = _EC
                _svslot = np.full(_Ve, _Ke, np.int32)
                _svslot[_sv_e] = np.arange(_Ke, dtype=np.int32)
                self.emb_svslot = _svslot

                _emb_compact = make_emb_compact(_svslot, _Ve, _Ke, W, _EC, d, RG16)
            self._emb_compact = _emb_compact if REC else None

            def trunk_bwd_local(rest, xy, prep, tau, dh, dg, d_tail, dh_tail):
                x = xy[:, :-1]
                if boost:
                    dh = (jnp.float32(1.0 + boost) * dh.astype(F32) - jnp.float32(boost) * dh_tail.astype(F32)).astype(dh.dtype)

                def f(r_):
                    ts = model.forward_trunk(r_, consts_, x, prep, tau, cfg_, True, False, _QDist)
                    light = ce.light_head_aux(ts["lh"], r_["l_head0"], r_["l_head1"], ys_of(xy, prep), cfg_.ce_chunk, None)
                    return ts["h"], ts["g"], light.astype(F32)
                (h_, g_, _), vjp = jax.vjp(f, rest)
                (gr,) = vjp((dh.astype(h_.dtype), dg.astype(g_.dtype), jnp.float32(0.3 * inv_w)))
                gr = {
                    k: (jax.tree_util.tree_map(lambda a, b: a.astype(F32) + b.astype(F32).reshape(a.shape), gr[k], d_tail[k])
                        if k in d_tail else jax.tree_util.tree_map(lambda a: a.astype(F32), gr[k]))
                    for k in gr
                }
                return _reduce_gr(gr)

            if RSH:
                _built = {}

                def _tb(rest, *args):
                    if "f" not in _built:
                        osp = jax.tree_util.tree_map(lambda a: S if shard_ok(a) else R, rest)
                        _built["f"] = jit(smap(trunk_bwd_local, mesh, (R, S, S, R, S, S, S, S), osp))
                    return _built["f"](rest, *args)
                _tb.lower = lambda rest, *args: (_tb(rest, *args) and None) or _built["f"].lower(rest, *args)
                self.trunk_bwd = _tb
            else:
                self.trunk_bwd = jit(smap(trunk_bwd_local, mesh, (R, S, S, R, S, S, S, S), R))

            if self.trunk_noremat:
                # RBS=1: збереження компактних VJP-проміжків (~2.2 ГБ з RT4=1/RBF=2) у прямому проході стовбура →
                # trunk_bwd_nr НЕ перераховує forward_trunk (~60 мс економії з 0.000% різницею градієнтів!).
                def _build_nr(rest, xy, prep, tau, split_flag):
                    key = bool(split_flag)
                    if key in self._nr_cache:
                        return self._nr_cache[key]
                    SD = jax.ShapeDtypeStruct
                    loc_r = jax.tree_util.tree_map(lambda a: SD(a.shape, a.dtype), rest)
                    loc_xy = SD((xy.shape[0] // W,) + xy.shape[1:], xy.dtype)
                    loc_p = jax.tree_util.tree_map(lambda a: SD((a.shape[0] // W,) + a.shape[1:], a.dtype), prep)
                    loc_t = SD(tau.shape, tau.dtype)

                    meta = {}

                    def _f_primal(r_, x_, p_, t_, y_t, dist_=_QDist):
                        ts = model.forward_trunk(r_, consts_, x_, p_, t_, cfg_, True, False, dist_)
                        lh = ts["lh"]
                        if os.environ.get("RSM", "0") == "1":
                            lh = rmsnorm(lax.optimization_barrier(ts["h"]), r_["l_norm"])
                        light = ce.light_head_aux(lh, r_["l_head0"], r_["l_head1"], y_t, cfg_.ce_chunk, None)
                        aux_out = (ts["c1"], ts["rope_tau_new"].astype(F32),
                                   ts["on_mix"] if ptr_on else None,
                                   {k: v for k, v in ts["stats"].items() if not k.startswith("_")})
                        return (ts["h"], ts["g"], light.astype(F32)), aux_out

                    def _probe(r_, xy_, p_, t_):
                        r_lvs = jax.tree_util.tree_leaves(r_)
                        id_r = {id(a): i for i, a in enumerate(r_lvs)}
                        (h_, g_, light_), vjp, aux = jax.vjp(
                            lambda rr: _f_primal(rr, xy_[:, :-1], p_, t_, ys_of(xy_, p_), dist_=None), r_, has_aux=True)
                        lvs, td = jax.tree_util.tree_flatten(vjp)
                        slots, acts = [], []
                        for lf in lvs:
                            if id(lf) in id_r:
                                slots.append(("r", id_r[id(lf)], False))
                            else:
                                is0 = (lf.ndim == 0)
                                slots.append(("a", len(acts), is0))
                                acts.append(lf[None] if is0 else lf)
                        meta["td"] = td
                        meta["slots"] = slots
                        meta["n_act"] = len(acts)
                        meta["h_dt"] = h_.dtype
                        meta["g_dt"] = g_.dtype
                        return acts

                    jax.eval_shape(_probe, loc_r, loc_xy, loc_p, loc_t)
                    td = meta["td"]
                    slots = meta["slots"]
                    n_act = meta["n_act"]
                    h_dt, g_dt = meta["h_dt"], meta["g_dt"]

                    def fwd_nr_local(r_, xy_, p_, t_):
                        x_ = xy_[:, :-1]
                        (h_, g_, light_), vjp, (c1_, rtn_, onm_, st_) = jax.vjp(
                            lambda rr: _f_primal(rr, x_, p_, t_, ys_of(xy_, p_)), r_, has_aux=True)
                        lvs, _ = jax.tree_util.tree_flatten(vjp)
                        acts = tuple(
                            (lvs[i][None] if is0 else lvs[i])
                            for i, (kind, _, is0) in enumerate(slots) if kind == "a"
                        )
                        if key:
                            if ptr_on:
                                return h_, c1_, g_, onm_, rtn_, acts
                            return h_, rtn_, acts
                        sit = r_["emb"][x_].astype(F32).mean((0, 1))
                        ks, sv = _pack(st_)
                        self.keys["trunk"] = ks
                        vec = jnp.concatenate([light_[None], sv, sit])[None]
                        if ptr_on:
                            return h_, c1_, g_, onm_, rtn_, vec, acts
                        return h_, c1_, g_, rtn_, vec, acts

                    def bwd_nr_local(r_, acts, dh, dg, d_tail, dh_tail):
                        if boost:
                            dh = (jnp.float32(1.0 + boost) * dh.astype(F32) - jnp.float32(boost) * dh_tail.astype(F32)).astype(dh.dtype)
                        r_lvs = jax.tree_util.tree_leaves(r_)
                        full_lvs = [
                            r_lvs[idx] if kind == "r" else (acts[idx][0] if is0 else acts[idx])
                            for kind, idx, is0 in slots
                        ]
                        vjp = jax.tree_util.tree_unflatten(td, full_lvs)
                        (gr,) = vjp((dh.astype(h_dt), dg.astype(g_dt), jnp.float32(0.3 * inv_w)))
                        gr = {
                            k: (jax.tree_util.tree_map(lambda a, b: a.astype(F32) + b.astype(F32).reshape(a.shape), gr[k], d_tail[k])
                                if k in d_tail else jax.tree_util.tree_map(lambda a: a.astype(F32), gr[k]))
                            for k in gr
                        }
                        return _reduce_gr(gr)

                    act_sp = (S,) * n_act
                    if key:
                        f_out = ((S, S, S, S, R, act_sp) if ptr_on else (S, R, act_sp))
                    else:
                        f_out = ((S, S, S, S, R, S, act_sp) if ptr_on else (S, S, S, R, S, act_sp))
                    b_out = jax.tree_util.tree_map(lambda a: S if shard_ok(a) else R, rest) if RSH else R
                    pair = (
                        jit(smap(fwd_nr_local, mesh, (R, S, S, R), f_out)),
                        jit(smap(bwd_nr_local, mesh, (R, act_sp, S, S, S, S), b_out)),
                    )
                    self._nr_cache[key] = pair
                    return pair

                self._build_nr = _build_nr

            if self.stefan_mode > 0:
                import math as _math
                _curv_mode = self.stefan_curv_mode
                _is_rst2 = (self.stefan_mode == 2)
                _t_full = int(cfg_.T)
                _stefan_sub_t = _sa._env_int("RST_SUBT", 64 if _is_rst2 else 128)
                _stefan_cg = _sa._env_int("RST_CG", 3)
                _stefan_tile = _sa._env_int("RST_TILE", 128)
                _stefan_qkv = bool(_sa._env_int("RST_QKV", 1))
                _stefan_vpull = bool(_sa._env_int("RST_VPULL", 1 if _is_rst2 else 0))
                _stefan_la0v = bool(_sa._env_int("RST_LA0V", 0))
                _stefan_ctx = bool(_sa._env_int("RST_CTX", 0 if _is_rst2 else (1 if _t_full >= 8192 else 0)))
                if _is_rst2:
                    _t_act_def = _t_full
                elif _t_full >= 8192:
                    _t_act_def = 3072
                elif _t_full >= 4096:
                    _t_act_def = 2048
                else:
                    _t_act_def = _t_full
                _t_act_env = _sa._env_int("RST_TACT", _t_act_def)
                _stefan_t_act = _t_full if _t_act_env <= 0 else min(_t_full, _t_act_env)
                if _stefan_t_act < _t_full:
                    _nw = max(2, (_t_full + _stefan_t_act - 1) // _stefan_t_act)
                    if _t_full % _stefan_t_act == 0:
                        _win_offs = tuple(k * _stefan_t_act for k in range(_t_full // _stefan_t_act))
                    else:
                        _max_off = _t_full - _stefan_t_act
                        _win_offs = tuple(
                            ((k * _max_off) // max(1, _nw - 1) // 128) * 128 for k in range(_nw)
                        )
                else:
                    _win_offs = (0,)
                _n_rings = int(cfg_.light_a) + int(cfg_.light_b)
                self._stefan_n_phases = _math.lcm(_n_rings, len(_win_offs))

                def stefan_fwd_local(rest, xy, prep, tau, past):
                    x = xy[:, :-1]
                    ts, ring_acts = _sa.curved_trunk_fwd(
                        rest, consts_, x, prep, tau, cfg_, past, train=True, dist=_QDist,
                        curv_mode=_curv_mode,
                    )
                    lh = ts["lh"]
                    light = ce.light_head_aux(lh, rest["l_head0"], rest["l_head1"], ys_of(xy, prep), cfg_.ce_chunk, None)
                    sit = rest["emb"][x].astype(F32).mean((0, 1))
                    st = {k: v for k, v in ts["stats"].items() if not k.startswith("_")}
                    ks, sv = _pack(st)
                    self.keys["trunk"] = ks
                    vec = jnp.concatenate([light.astype(F32)[None], sv, sit])[None]
                    rtn = ts["rope_tau_new"].astype(F32) if ts["rope_tau_new"] is not None else tau[1].astype(F32)
                    if ptr_on:
                        return ts["h"], ts["c1"], ts["g"], ts["on_mix"], rtn, vec, ring_acts
                    return ts["h"], ts["c1"], ts["g"], rtn, vec, ring_acts

                def _make_stefan_upd_phase(phase_idx):
                    sys_r = (phase_idx % _n_rings,)
                    t_off_i = _win_offs[phase_idx % len(_win_offs)]
                    hw_off_i = (phase_idx % 2) * (_t_full // 2) if _t_full >= 256 else 0

                    def upd_phase_local(rest, xy, ring_acts, dh, d_tail, dh_tail, past):
                        x = xy[:, :-1]
                        if boost:
                            dh = (jnp.float32(1.0 + boost) * dh.astype(F32) - jnp.float32(boost) * dh_tail.astype(F32)).astype(dh.dtype)
                        g_trunk, past_new = _sa.present_blame_and_past_update(
                            rest, x, dh, ring_acts, past, cfg_,
                            curv_mode=_curv_mode, sysid_rings=sys_r, train_qkv=_stefan_qkv,
                            t_act=_stefan_t_act, t_off=t_off_i, tile_w=_stefan_tile,
                            sub_t=_stefan_sub_t, n_cg=_stefan_cg,
                            hwrite_half=(_t_full >= 256), hwrite_off=hw_off_i,
                            la0_vonly=_stefan_la0v, use_ctx=_stefan_ctx, out_f32=True,
                            v_pull_all=_stefan_vpull,
                        )
                        _pre_ph = ("final", "norm") if (self.rhyp and self._tail_split3) else ()
                        _skip_ph = ({"head"} if ("_head_s" in d_tail or "_head_rare_sh" in d_tail) else set()) | set(_pre_ph)
                        gr = {
                            k: (jax.tree_util.tree_map(lambda a, b: b.astype(F32).reshape(a.shape), rest[k], d_tail[k])
                                if k in d_tail else jax.tree_util.tree_map(lambda a: jnp.zeros_like(a, F32), rest[k]))
                            for k in rest if k not in _skip_ph
                        }
                        gr["emb"] = g_trunk["emb"].astype(F32)
                        gr["light_a"] = [
                            {k: g_trunk["light_a"][i][k].astype(F32) for k in blk}
                            for i, blk in enumerate(rest["light_a"])
                        ]
                        gr["light_b"] = [
                            {k: g_trunk["light_b"][i][k].astype(F32) for k in blk}
                            for i, blk in enumerate(rest["light_b"])
                        ]
                        # Синхронізуємо pmean ЛИШЕ реально оновлені тензори цієї фази (економія ~360 МБ all-reduce/крок на 64 ядрах!)
                        _pm = lambda a: lax.pmean(a.astype(F32), AX).astype(a.dtype)
                        _sr = set(sys_r)
                        past_sync = dict(past)
                        past_sync["g0"] = _pm(past_new["g0"])
                        past_sync["M_metric"] = _pm(past_new["M_metric"])
                        if _curv_mode != "none":
                            for _ck in ("W_lin", "M_tidal", "M_drag", "alpha"):
                                past_sync[_ck] = _pm(past_new[_ck])
                        past_sync["B_T"] = [_pm(past_new["B_T"][i]) if i in _sr else past["B_T"][i] for i in range(_n_rings)]
                        past_sync["C_T"] = [_pm(past_new["C_T"][i]) if i in _sr else past["C_T"][i] for i in range(_n_rings)]
                        past_sync["O_T"] = [_pm(past_new["O_T"][i]) if i in _sr else past["O_T"][i] for i in range(_n_rings)]
                        if _stefan_vpull:
                            past_sync["V_T"] = [_pm(past_new["V_T"][i]) if i in _sr else past["V_T"][i] for i in range(_n_rings)]
                        else:
                            q_sync = [_pm(past_new["QKV_T"][i]) if i in _sr else past["QKV_T"][i] for i in range(_n_rings)]
                            past_sync["QKV_T"] = q_sync
                            past_sync["V_T"] = [q_sync[i][2 * d:, :] if i in _sr else past["V_T"][i] for i in range(_n_rings)]
                        if "_head_rare_sh" in d_tail and "_head_s" not in d_tail:
                            out_ph = _reduce_gr(gr)
                            out_ph["head"] = d_tail["_head_rare_sh"].astype(F32)
                        else:
                            out_ph = _reduce_gr_h(gr, head_c=d_tail.get("_head_s"))
                            if "_head_rare_sh" in d_tail:
                                out_ph["head"] = out_ph["head"].astype(F32) + d_tail["_head_rare_sh"].astype(F32)
                        for _pk in _pre_ph:
                            if _pk in d_tail:
                                out_ph[_pk] = jax.tree_util.tree_map(lambda b: b.astype(F32), d_tail[_pk])
                        return out_ph, past_sync
                    return upd_phase_local

                def stefan_warm_local(rest, xy, prep, tau, past):
                    p_new = _sa.warmup_boundary_metric(
                        rest, consts_, xy[:, :-1], prep, tau, cfg_, past,
                        sub_t=min(_t_full, 512), v_pull_all=_stefan_vpull,
                    )
                    _pm = lambda a: lax.pmean(a.astype(F32), AX).astype(a.dtype)
                    out_p = dict(past)
                    for _mk in ("B_T", "C_T", "O_T"):
                        out_p[_mk] = [_pm(t_) for t_ in p_new[_mk]]
                    if _stefan_vpull:
                        out_p["V_T"] = [_pm(t_) for t_ in p_new["V_T"]]
                    else:
                        q_s = [_pm(t_) for t_ in p_new["QKV_T"]]
                        out_p["QKV_T"] = q_s
                        out_p["V_T"] = [t_[2 * d:, :] for t_ in q_s]
                    return out_p

                def stefan_warm_acts_local(ring_acts, past):
                    p_new = _sa.warmup_from_acts(
                        ring_acts, past, cfg_, step=0.90, sub_t=min(_t_full, 512),
                        n_cg=6, n_passes=2, v_pull_all=_stefan_vpull,
                    )
                    _pm = lambda a: lax.pmean(a.astype(F32), AX).astype(a.dtype)
                    out_p = dict(past)
                    for _mk in ("B_T", "C_T", "O_T"):
                        out_p[_mk] = [_pm(t_) for t_ in p_new[_mk]]
                    if _stefan_vpull:
                        out_p["V_T"] = [_pm(t_) for t_ in p_new["V_T"]]
                    else:
                        q_s = [_pm(t_) for t_ in p_new["QKV_T"]]
                        out_p["QKV_T"] = q_s
                        out_p["V_T"] = [t_[2 * d:, :] for t_ in q_s]
                    return out_p

                def stefan_ev_local(rest, xy, prep, tau, past):
                    ts, _ = _sa.curved_trunk_fwd(
                        rest, consts_, xy[:, :-1], prep, tau, cfg_, past, train=False, dist=None,
                        curv_mode=_curv_mode,
                    )
                    if ptr_on:
                        return ts["h"], ts["c1"], ts["g"], ts["on_mix"]
                    return ts["h"], ts["c1"], ts["g"]

                self._stefan_fwd_local = stefan_fwd_local
                self._stefan_fwd = jit(smap(
                    stefan_fwd_local, mesh, (R, S, S, R, R),
                    (S, S, S, S, R, S, S) if ptr_on else (S, S, S, R, S, S),
                ))
                self._stefan_upd_built = {}
                self._stefan_upd_hi_built = {}
                self._stefan_upd_lo_built = None
                self._stefan_split2 = bool(
                    _is_rst2 and _stefan_vpull and _stefan_t_act == _t_full and _n_rings == 4
                    and not _stefan_ctx and _stefan_qkv and _stefan_tile == 128 and cdt == jnp.bfloat16
                    and _sa.stefan_nki.eligible_full100(cfg_.B, _t_full, d, cfg_.heads, d // cfg_.heads, cfg_.light_hid)
                )
                # REMB=1 (02.12): emb лишається шардованим (V/W, d) по всьому кроку (0 all_gather 672 МБ в opt!);
                # часті слова (sv_ids) читаються з реплікованого emb_sv (K, d), рідкісні — a2a запитів/відповідей.
                self.remb = bool(REC and self._stefan_split2 and os.environ.get("REMB", "0") == "1")
                self.emb_cap = _EC if (REC and self._stefan_split2) else 0
                self.emb_stripe = bool(self.remb)
                if self.emb_stripe:
                    _emb_compact = make_emb_compact(_svslot, _Ve, _Ke, W, _EC, d, RG16, stripe=True)
                    self._emb_compact = _emb_compact

                def _stripe_emb_np(arr):
                    a_ = np.asarray(arr)
                    Rs_ = a_.shape[0] // W
                    return a_.reshape(Rs_, W, *a_.shape[1:]).transpose(1, 0, *range(2, a_.ndim + 1)).reshape(a_.shape)

                def _unstripe_emb_np(arr):
                    a_ = np.asarray(arr)
                    Rs_ = a_.shape[0] // W
                    return a_.reshape(W, Rs_, *a_.shape[1:]).transpose(1, 0, *range(2, a_.ndim + 1)).reshape(a_.shape)
                self.stripe_emb_np = _stripe_emb_np
                self.unstripe_emb_np = _unstripe_emb_np
                # RPAG=1 (02.12): 2D-матриці light_a/light_b/final лишаються шардованими (0 all_gather 629 МБ в opt!);
                # final збирається всередині fish_p2 під 25 мс обчислень, light_a/b — конвеєрно в stefan_fwd.
                self.rpag = bool(RSH and _is_rst2 and os.environ.get("RPAG", "0") == "1")
                self.rpag_fin = bool(self.rpag and os.environ.get("RPAG_FIN", "1") == "1")
                self.rtr_fast = bool(_is_rst2 and os.environ.get("RTR_FAST", "0") == "1")
                self.rst_ovl = bool(_is_rst2 and os.environ.get("RST_OVL", "0") == "1")
                self._emb_sv_ids = np.asarray(consts_["sc"]["sv_ids"]).astype(np.int32) if self.remb else None
                self._emb_lookup_sh = (
                    make_emb_lookup_sharded(_svslot, _Ve, _Ke, W, _EC, d, stripe=self.emb_stripe) if self.remb else None
                )
                self._emb_sv_cache = {}
                self._emb_sv_lock = threading.Lock()
                self._head_c_cache = {}
                self._head_c_lock = threading.Lock()
                if self.remb:
                    _sv_ids_e = self._emb_sv_ids
                    _st_e = self.emb_stripe

                    def _rows_sv_local(emb_loc):
                        idj = jnp.asarray(_sv_ids_e)
                        if _st_e:
                            own = (idj % W) == lax.axis_index(AX)
                            lr = jnp.where(own, idj // W, 0)
                        else:
                            Rs = emb_loc.shape[0]
                            i0 = lax.axis_index(AX) * Rs
                            own = (idj >= i0) & (idj < i0 + Rs)
                            lr = jnp.where(own, idj - i0, 0)
                        rows = jnp.where(own[:, None], emb_loc[lr], jnp.zeros((), emb_loc.dtype))
                        return lax.psum(rows, AX)
                    self._mk_emb_sv = jit(smap(_rows_sv_local, mesh, (S,), R))
                else:
                    self._mk_emb_sv = None

                if self.rhead:
                    _hc_ids_e = self.head_compact_ids

                    def _rows_hc_local(head_loc):
                        Rs = head_loc.shape[0]
                        i0 = lax.axis_index(AX) * Rs
                        idj = jnp.asarray(_hc_ids_e)
                        own = (idj >= i0) & (idj < i0 + Rs)
                        lr = jnp.where(own, idj - i0, 0)
                        rows = jnp.where(own[:, None], head_loc[lr], jnp.zeros((), head_loc.dtype))
                        return lax.psum(rows, AX)
                    self._mk_head_c = jit(smap(_rows_hc_local, mesh, (S,), R))
                    self._gather_head_fn = jit(smap(lambda h_: lax.all_gather(h_, AX, axis=0, tiled=True), mesh, (S,), R))
                    self._head8_loc_cache = {}
                    self._head8_loc_lock = threading.Lock()
                    if self.rhead_full:
                        def _mk_head8_loc_fn(head_loc):
                            m_hd = lax.pmax(jnp.max(jnp.abs(head_loc)).astype(F32), AX)
                            sw_h = _tn_hk0._p2(m_hd, 7)
                            isw_h = (F32(1.0) / sw_h).reshape(1)
                            h8_loc = (head_loc.astype(F32) * sw_h).astype(_tn_hk0.F8E)
                            return h8_loc, isw_h
                        self._mk_head8_loc = jit(smap(_mk_head8_loc_fn, mesh, (S,), (S, R)))
                    else:
                        self._mk_head8_loc = None
                else:
                    self._mk_head_c = None
                    self._gather_head_fn = None
                    self._mk_head8_loc = None

                def _rest_spec(rest):
                    if not (self.remb or self.rpag or self.rhead):
                        return R
                    out = {}
                    for k, v in rest.items():
                        if k == "emb" and self.remb and shard_ok(v):
                            out[k] = S
                        elif k == "head" and self.rhead and shard_ok(v):
                            out[k] = S
                        elif k in ("light_a", "light_b") and self.rpag:
                            out[k] = jax.tree_util.tree_map(lambda a: S if shard_ok(a) else R, v)
                        elif k == "final" and self.rpag_fin:
                            out[k] = jax.tree_util.tree_map(lambda a: S if shard_ok(a) else R, v)
                        else:
                            out[k] = jax.tree_util.tree_map(lambda _a: R, v)
                    return out
                self.rest_spec = _rest_spec

                self._shard_rest_fn = None

                def _shard_rest(rest):
                    if not (self.remb or self.rpag or self.rhead):
                        return rest
                    sp = _rest_spec(rest)
                    sh_s = NamedSharding(mesh, S)
                    need = any(
                        (isinstance(v, jax.Array) and s == S and getattr(v, "sharding", None) != sh_s)
                        for v, s in zip(jax.tree_util.tree_leaves(rest), jax.tree_util.tree_leaves(sp))
                    )
                    if not need:
                        return rest
                    if self._shard_rest_fn is None:
                        _r_sp = sp
                        _is_s = [s == S for s in jax.tree_util.tree_leaves(_r_sp)]
                        _p_lvs = [
                            (k_[0].key if (len(k_) == 1 and hasattr(k_[0], "key")) else "")
                            for k_, _ in jax.tree_util.tree_flatten_with_path(rest)[0]
                        ]
                        _is_est = [bool(self.emb_stripe and nm_ == "emb" and flg) for nm_, flg in zip(_p_lvs, _is_s)]

                        def _do_sh(r_in):
                            lvs, td = jax.tree_util.tree_flatten(r_in)
                            idx = lax.axis_index(AX)
                            out_l = []
                            for a, flg, est in zip(lvs, _is_s, _is_est):
                                if est:
                                    Rs_ = a.shape[0] // W
                                    out_l.append(lax.dynamic_slice_in_dim(
                                        a.reshape(Rs_, W, *a.shape[1:]), idx, 1, axis=1
                                    ).reshape(Rs_, *a.shape[1:]))
                                elif flg:
                                    out_l.append(lax.dynamic_slice_in_dim(a, idx * (a.shape[0] // W), a.shape[0] // W, axis=0))
                                else:
                                    out_l.append(a)
                            return jax.tree_util.tree_unflatten(td, out_l)
                        self._shard_rest_fn = jit(smap(_do_sh, mesh, (R,), _r_sp))
                    return self._shard_rest_fn(rest)
                self.shard_rest = _shard_rest

                def _get_emb_sv(rest):
                    if not self.remb:
                        return None
                    emb = rest["emb"]
                    if isinstance(emb, jax.ShapeDtypeStruct):
                        return jax.ShapeDtypeStruct((len(self._emb_sv_ids), d), emb.dtype, sharding=NamedSharding(mesh, R))
                    with self._emb_sv_lock:
                        k = id(emb)
                        if self._emb_sv_cache.get("key") != k:
                            sv_ = self._mk_emb_sv(emb)
                            self._emb_sv_cache.clear()
                            self._emb_sv_cache.update(key=k, val=sv_, ref=emb)
                        return self._emb_sv_cache["val"]

                def _set_emb_sv(rest, sv_val):
                    if not self.remb:
                        return
                    with self._emb_sv_lock:
                        self._emb_sv_cache.clear()
                        self._emb_sv_cache.update(key=id(rest["emb"]), val=sv_val, ref=rest["emb"])
                self._get_emb_sv = _get_emb_sv
                self._set_emb_sv = _set_emb_sv

                def _get_head_c(rest):
                    if not self.rhead:
                        return None
                    hd = rest["head"]
                    if isinstance(hd, jax.ShapeDtypeStruct):
                        return jax.ShapeDtypeStruct((len(self.head_compact_ids), d), hd.dtype, sharding=NamedSharding(mesh, R))
                    with self._head_c_lock:
                        k = id(hd)
                        if self._head_c_cache.get("key") != k:
                            hc_ = self._mk_head_c(hd)
                            self._head_c_cache.clear()
                            self._head_c_cache.update(key=k, val=hc_, ref=hd)
                        return self._head_c_cache["val"]

                def _set_head_c(rest, hc_val):
                    if not self.rhead:
                        return
                    with self._head_c_lock:
                        self._head_c_cache.clear()
                        self._head_c_cache.update(key=id(rest["head"]), val=hc_val, ref=rest["head"])
                self._get_head_c = _get_head_c
                self._set_head_c = _set_head_c

                def _get_head8_loc(rest):
                    if not self.rhead_full:
                        return None
                    hd = rest["head"]
                    if isinstance(hd, jax.ShapeDtypeStruct):
                        s_sh = NamedSharding(mesh, S)
                        r_sh = NamedSharding(mesh, R)
                        return (
                            jax.ShapeDtypeStruct((int(cfg_.V), d), _tn_hk0.F8E, sharding=s_sh),
                            jax.ShapeDtypeStruct((1,), F32, sharding=r_sh),
                        )
                    with self._head8_loc_lock:
                        k = id(hd)
                        if self._head8_loc_cache.get("key") != k:
                            val = self._mk_head8_loc(hd)
                            self._head8_loc_cache.clear()
                            self._head8_loc_cache.update(key=k, val=val, ref=hd)
                        return self._head8_loc_cache["val"]

                def _set_head8_loc(rest, h8_loc, isw_h):
                    if not self.rhead_full:
                        return
                    with self._head8_loc_lock:
                        self._head8_loc_cache.clear()
                        self._head8_loc_cache.update(key=id(rest["head"]), val=(h8_loc, isw_h), ref=rest["head"])
                self._get_head8_loc = _get_head8_loc
                self._set_head8_loc = _set_head8_loc

                self._fish_p2_fin_built = None
                self._fish_p2_tf_built = None
                self._gather_fin_built = None

                def _get_fish_p2_tail_fwd(rest_ref, h_ref):
                    """RHYP=1: злита програма fish_fwd_p2 + конвеєрний all_gather(final) + tail_f_fwd в ОДНОМУ NEFF!
                    h2 (42 МБ) лишається в графі; final[0]/final[1] збираються поетапно (all_gather(final[1]) під final[0])."""
                    if self._fish_p2_tf_built is None:
                        self._get_tail_final_pair(rest_ref, h_ref)
                        _fwd_f = self._tail_f_cache["fwd_local"]
                        _act_sp = self._tail_f_cache["act_sp"]
                        fin_sample = rest_ref["final"]
                        fin_sp = (jax.tree_util.tree_map(lambda a: S if shard_ok(a) else R, fin_sample)
                                  if self.rpag_fin else R)
                        _blk_sh = [
                            frozenset(k for k, v in b_.items() if shard_ok(v))
                            for b_ in fin_sample
                        ] if self.rpag_fin else None
                        _p2_loc = self._fish_p2_local
                        _ex_sp = self._fish_p2_extra_sp
                        _ret_fin = bool(self.rpag_fin)

                        def _p2_tf_loc(fl, h, xy, capr, xl, gl, slot, aux1, load1, fin_in, nrm):
                            h2, av, extra = _p2_loc(fl, h, xy, capr, xl, gl, slot, aux1, load1)
                            if _blk_sh is not None:
                                def _gblk(b_, bi):
                                    sk = _blk_sh[bi]
                                    return {k: (lax.all_gather(v, AX, axis=0, tiled=True) if k in sk else v)
                                            for k, v in b_.items()}
                                hn, acts, fin_full = _fwd_f(fin_in, nrm, h2, gather_blk=_gblk)
                            else:
                                fin_full = fin_in
                                hn, acts = _fwd_f(fin_full, nrm, h2)
                            return (h2, av, extra, hn, acts, fin_full) if _ret_fin else (h2, av, extra, hn, acts)
                        out_sp = (S, S, _ex_sp, S, _act_sp, R) if _ret_fin else (S, S, _ex_sp, S, _act_sp)
                        self._fish_p2_tf_built = jit(smap(
                            _p2_tf_loc, mesh, (S, S, S, R, S, S, S, S, S, fin_sp, R), out_sp,
                        ))
                    return self._fish_p2_tf_built
                self._get_fish_p2_tail_fwd = _get_fish_p2_tail_fwd

                def _get_fish_p2_fin(fin_sample):
                    if self._fish_p2_fin_built is None:
                        fin_sp = jax.tree_util.tree_map(lambda a: S if shard_ok(a) else R, fin_sample)
                        fin_is_sh = [shard_ok(a) for a in jax.tree_util.tree_leaves(fin_sample)]
                        _p2_loc = self._fish_p2_local
                        _ex_sp = self._fish_p2_extra_sp

                        def _p2_fin(fl, h, xy, capr, xl, gl, slot, aux1, load1, fin_sh):
                            lvs, td = jax.tree_util.tree_flatten(fin_sh)
                            fin_full = jax.tree_util.tree_unflatten(
                                td, [lax.all_gather(v, AX, axis=0, tiled=True) if flg else v for v, flg in zip(lvs, fin_is_sh)]
                            )
                            h2, av, extra = _p2_loc(fl, h, xy, capr, xl, gl, slot, aux1, load1)
                            return h2, av, extra, fin_full
                        self._fish_p2_fin_built = jit(smap(
                            _p2_fin, mesh, (S, S, S, R, S, S, S, S, S, fin_sp), (S, S, _ex_sp, R),
                        ))
                    return self._fish_p2_fin_built

                def _get_gather_fin(fin_sample):
                    if self._gather_fin_built is None:
                        fin_sp = jax.tree_util.tree_map(lambda a: S if shard_ok(a) else R, fin_sample)
                        fin_is_sh = [shard_ok(a) for a in jax.tree_util.tree_leaves(fin_sample)]

                        def _gf(fin_sh):
                            lvs, td = jax.tree_util.tree_flatten(fin_sh)
                            return jax.tree_util.tree_unflatten(
                                td, [lax.all_gather(v, AX, axis=0, tiled=True) if flg else v for v, flg in zip(lvs, fin_is_sh)]
                            )
                        self._gather_fin_built = jit(smap(_gf, mesh, (fin_sp,), R))
                    return self._gather_fin_built
                self._get_fish_p2_fin = _get_fish_p2_fin
                self._get_gather_fin = _get_gather_fin

                def _make_stefan_fwd_fn(rest_sample):
                    r_sp = _rest_spec(rest_sample)
                    blk_sh_keys = (
                        frozenset(k for k, v in rest_sample["light_a"][0].items() if shard_ok(v))
                        if (self.rpag and rest_sample["light_a"]) else frozenset()
                    )
                    _gb = (
                        (lambda blk: {k: (lax.all_gather(v, AX, axis=0, tiled=True) if k in blk_sh_keys else v)
                                      for k, v in blk.items()})
                        if blk_sh_keys else None
                    )
                    _remb_on = self.remb
                    _emb_lu = self._emb_lookup_sh

                    def _fwd_loc(rest, xy, prep, tau, past, *extra_in):
                        x = xy[:, :-1]
                        if _remb_on:
                            emb_sv = extra_in[0]
                            h_emb = _emb_lu(rest["emb"], emb_sv, x.reshape(-1)).reshape(x.shape + (d,))
                        else:
                            h_emb = rest["emb"][x]
                        ts, ring_acts = _sa.curved_trunk_fwd(
                            rest, consts_, x, prep, tau, cfg_, past, train=True, dist=_QDist,
                            curv_mode=_curv_mode, _h_emb=h_emb, _gather_blk=_gb,
                        )
                        lh = ts["lh"]
                        light = ce.light_head_aux(lh, rest["l_head0"], rest["l_head1"], ys_of(xy, prep), cfg_.ce_chunk, None,
                                                  no_grad=self.rtr_fast)
                        sit = h_emb.astype(F32).mean((0, 1))
                        st = {k: v for k, v in ts["stats"].items() if not k.startswith("_")}
                        ks, sv = _pack(st)
                        self.keys["trunk"] = ks
                        vec = jnp.concatenate([light.astype(F32)[None], sv, sit])[None]
                        rtn = ts["rope_tau_new"].astype(F32) if ts["rope_tau_new"] is not None else tau[1].astype(F32)
                        if ptr_on:
                            return ts["h"], ts["c1"], ts["g"], ts["on_mix"], rtn, vec, ring_acts
                        return ts["h"], ts["c1"], ts["g"], rtn, vec, ring_acts
                    in_sp = (r_sp, S, S, R, R) + ((R,) if _remb_on else ())
                    out_sp = (S, S, S, S, R, S, S) if ptr_on else (S, S, S, R, S, S)
                    return jit(smap(_fwd_loc, mesh, in_sp, out_sp))

                self._stefan_fwd_sh_built = None
                self._stefan_fwd_ab_built = None

                def _get_stefan_fwd(rest):
                    if not (self.remb or self.rpag or self.rtr_fast):
                        return self._stefan_fwd
                    if self._stefan_fwd_sh_built is None:
                        self._stefan_fwd_sh_built = _make_stefan_fwd_fn(rest)
                    return self._stefan_fwd_sh_built
                self._get_stefan_fwd = _get_stefan_fwd

                def _get_stefan_fwd_ab(rest):
                    """RTR_FAST=1: 2-частинний прямий прохід стовбура (trunk_a + trunk_b) — 2× швидша паралельна
                    компіляція і ≤3.5 ГБ RAM на блок у neuronx-cc; та сама математика, що _stefan_fwd."""
                    if self._stefan_fwd_ab_built is not None:
                        return self._stefan_fwd_ab_built
                    r_sp = _rest_spec(rest)
                    blk_sh_keys = (
                        frozenset(k for k, v in rest["light_a"][0].items() if shard_ok(v))
                        if (self.rpag and rest["light_a"]) else frozenset()
                    )
                    _gb = (
                        (lambda blk: {k: (lax.all_gather(v, AX, axis=0, tiled=True) if k in blk_sh_keys else v)
                                      for k, v in blk.items()})
                        if blk_sh_keys else None
                    )
                    _remb_on = self.remb
                    _emb_lu = self._emb_lookup_sh
                    _rhf_on = bool(self.rhead_full and not self._h8_in_fish_p1)

                    def _fwd_a_loc(r_, xy, prep, tau, past, *extra_in):
                        x = xy[:, :-1]
                        ei = 0
                        if _remb_on:
                            h_emb = _emb_lu(r_["emb"], extra_in[ei], x.reshape(-1)).reshape(x.shape + (d,))
                            ei += 1
                        else:
                            h_emb = r_["emb"][x]
                        head8_full = None
                        if _rhf_on:
                            head8_full = lax.all_gather(extra_in[ei], AX, axis=0, tiled=True)
                        st_a = _sa.curved_trunk_fwd_a(
                            r_, consts_, x, prep, tau, cfg_, past, train=True, dist=_QDist,
                            curv_mode=_curv_mode, _h_emb=h_emb, _gather_blk=_gb,
                        )
                        st_a["rope_anc_stat"] = st_a["rope_anc_stat"][None]
                        sit = h_emb.astype(F32).mean((0, 1))[None]
                        return (st_a, sit, head8_full) if _rhf_on else (st_a, sit)

                    def _fwd_b_loc(r_, xy, prep, tau, st_b, sit):
                        x = xy[:, :-1]
                        st_b_in = dict(st_b, rope_anc_stat=st_b["rope_anc_stat"][0])
                        ts, parts_b = _sa.curved_trunk_fwd_b(
                            r_, consts_, x, prep, tau, cfg_, st_b_in, curv_mode=_curv_mode, _gather_blk=_gb,
                        )
                        lh = ts["lh"]
                        light = ce.light_head_aux(lh, r_["l_head0"], r_["l_head1"], ys_of(xy, prep), cfg_.ce_chunk, None,
                                                  no_grad=True)
                        st = {k: v for k, v in ts["stats"].items() if not k.startswith("_")}
                        ks, sv = _pack(st)
                        self.keys["trunk"] = ks
                        vec = jnp.concatenate([light.astype(F32)[None], sv, sit[0]])[None]
                        rtn = ts["rope_tau_new"].astype(F32) if ts["rope_tau_new"] is not None else tau[1].astype(F32)
                        return ((ts["h"], ts["c1"], ts["g"], ts["on_mix"], rtn, vec, parts_b) if ptr_on
                                else (ts["h"], ts["c1"], ts["g"], rtn, vec, parts_b))

                    st_a_sp = {
                        "h0": S, "parts_a": S, "m_curv": S, "g_ij": S, "w_l": S, "phi": S, "psi2": S,
                        "rp_cached": S, "rope_tau_new": R, "rope_anc_stat": S,
                    }
                    st_b_sp = {
                        "h0": S, "ys_a": S, "m_curv": S, "g_ij": S, "w_l": S,
                        "rp_cached": S, "rope_tau_new": R, "rope_anc_stat": S,
                    }
                    in_a = (r_sp, S, S, R, R) + ((R,) if _remb_on else ()) + ((S,) if _rhf_on else ())
                    out_a = (st_a_sp, S, R) if _rhf_on else (st_a_sp, S)
                    in_b = (r_sp, S, S, R, st_b_sp, S)
                    out_b = (S, S, S, S, R, S, S) if ptr_on else (S, S, S, R, S, S)
                    fwd_a = jit(smap(_fwd_a_loc, mesh, in_a, out_a))
                    fwd_b = jit(smap(_fwd_b_loc, mesh, in_b, out_b))
                    self._stefan_fwd_ab_built = (fwd_a, fwd_b)
                    self._stefan_fwd_b_meta = (_fwd_b_loc, r_sp, st_b_sp, out_b)
                    return self._stefan_fwd_ab_built
                self._get_stefan_fwd_ab = _get_stefan_fwd_ab
                self._trunk_b_fp1_built = None

                def _get_trunk_b_fish_p1(rest):
                    """RHYP=1 Hyperop NEFF: trunk_b + fish_fwd_p1 в ОДНІЙ програмі!
                    h (42 МБ) лишається в графі, all_gather(norm)+a2a_in перекриваються з light_head_aux, -1 NEFF!"""
                    if self._trunk_b_fp1_built is None:
                        _get_stefan_fwd_ab(rest)
                        _fwd_b_loc, r_sp, st_b_sp, out_b = self._stefan_fwd_b_meta
                        _p1_loc = self._fish_p1_local
                        _rd_sp = self._fish_p1_rdata_sp

                        def _tb_fp1_loc(r_, xy, prep, tau, st_b, sit, fl, w, capr):
                            bo = _fwd_b_loc(r_, xy, prep, tau, st_b, sit)
                            rdata, aux1, load1 = _p1_loc(fl, w, bo[0], xy, capr)
                            return bo + (rdata, aux1, load1)

                        self._trunk_b_fp1_built = jit(smap(
                            _tb_fp1_loc, mesh,
                            (r_sp, S, S, R, st_b_sp, S, S, R, R),
                            out_b + (_rd_sp, S, S),
                        ))
                    return self._trunk_b_fp1_built
                self._get_trunk_b_fish_p1 = _get_trunk_b_fish_p1

                def _pack_st_b(st_a):
                    return {
                        "h0": st_a["h0"], "ys_a": [pt[0] for pt in st_a["parts_a"]],
                        "m_curv": st_a["m_curv"], "g_ij": st_a["g_ij"], "w_l": st_a["w_l"],
                        "rp_cached": st_a["rp_cached"], "rope_tau_new": st_a["rope_tau_new"],
                        "rope_anc_stat": st_a["rope_anc_stat"],
                    }

                def _join_ring_acts(st_a, parts_b):
                    return dict(
                        h0=st_a["h0"], parts=list(st_a["parts_a"]) + list(parts_b),
                        g_ij=st_a["g_ij"], w_l=st_a["w_l"], phi=st_a["phi"], psi2=st_a["psi2"],
                    )
                self._pack_st_b = _pack_st_b
                self._join_ring_acts = _join_ring_acts

                self._stefan_ev_sh_built = None

                def _get_stefan_ev(rest):
                    if not (self.remb or self.rpag):
                        return self._stefan_ev_trunk
                    if self._stefan_ev_sh_built is None:
                        r_sp = _rest_spec(rest)
                        blk_sh_keys = (
                            frozenset(k for k, v in rest["light_a"][0].items() if shard_ok(v))
                            if (self.rpag and rest["light_a"]) else frozenset()
                        )
                        _gb = (
                            (lambda blk: {k: (lax.all_gather(v, AX, axis=0, tiled=True) if k in blk_sh_keys else v)
                                          for k, v in blk.items()})
                            if blk_sh_keys else None
                        )
                        _remb_on = self.remb
                        _emb_lu = self._emb_lookup_sh

                        def _ev_loc(r_, xy, prep, tau, past, *extra_in):
                            x = xy[:, :-1]
                            h_emb = (
                                _emb_lu(r_["emb"], extra_in[0], x.reshape(-1)).reshape(x.shape + (d,))
                                if _remb_on else None
                            )
                            ts, _ = _sa.curved_trunk_fwd(
                                r_, consts_, x, prep, tau, cfg_, past, train=False, dist=None,
                                curv_mode=_curv_mode, _h_emb=h_emb, _gather_blk=_gb,
                            )
                            if ptr_on:
                                return ts["h"], ts["c1"], ts["g"], ts["on_mix"]
                            return ts["h"], ts["c1"], ts["g"]
                        in_sp = (r_sp, S, S, R, R) + ((R,) if _remb_on else ())
                        out_sp = (S, S, S, S) if ptr_on else (S, S, S)
                        self._stefan_ev_sh_built = jit(smap(_ev_loc, mesh, in_sp, out_sp))
                    return self._stefan_ev_sh_built
                self._get_stefan_ev = _get_stefan_ev

                def _make_stefan_upd_hi(phase_idx):
                    r_i = phase_idx % _n_rings
                    _ovl = self.rst_ovl

                    def upd_hi_local(rest, ring_acts, dh, dh_tail, past):
                        if boost:
                            dh = (jnp.float32(1.0 + boost) * dh.astype(F32) - jnp.float32(boost) * dh_tail.astype(F32)).astype(dh.dtype)
                        _pm = lambda a: lax.pmean(a.astype(F32), AX).astype(a.dtype)
                        if _ovl:
                            # RST_OVL=1: 1 all_gather токенів (3.28 МБ ≈ 0.10 мс) замість 4×pmean 157.3 МБ (9.08 мс!)
                            # → усі 64 ядра рахують ідентичний Kaczmarz CG на спільному батчі; reduce_gr(g3) під шаром 2!
                            _sys_ga = lambda pk_: lax.all_gather(pk_, AX, axis=0, tiled=True)
                            _on_g3 = lambda g3_: _reduce_gr({k: g3_[k].astype(F32) for k in rest["light_b"][1]})
                            g3_red, g2, du3, du2, s_dl, i_dl, B_n, C_n, O_n, V_n = _sa.present_blame_full100_hi(
                                rest, dh, ring_acts, past, cfg_,
                                sysid_rings=(r_i,), sub_t=_stefan_sub_t, n_cg=_stefan_cg, out_f32=True,
                                on_g3=_on_g3, sysid_gather=_sys_ga, sysid_w=W,
                            )
                            g2_red = _reduce_gr({k: g2[k].astype(F32) for k in rest["light_b"][0]})
                            return [g2_red, g3_red], du3[None], du2[None], s_dl[None], i_dl[None], B_n[r_i], C_n[r_i], O_n[r_i], V_n[r_i]
                        g3, g2, du3, du2, s_dl, i_dl, B_n, C_n, O_n, V_n = _sa.present_blame_full100_hi(
                            rest, dh, ring_acts, past, cfg_,
                            sysid_rings=(r_i,), sub_t=_stefan_sub_t, n_cg=_stefan_cg, out_f32=True,
                        )
                        g_lb = [
                            {k: g2[k].astype(F32) for k in rest["light_b"][0]},
                            {k: g3[k].astype(F32) for k in rest["light_b"][1]},
                        ]
                        return (
                            _reduce_gr(g_lb), du3[None], du2[None], s_dl[None], i_dl[None],
                            _pm(B_n[r_i]), _pm(C_n[r_i]), _pm(O_n[r_i]), _pm(V_n[r_i]),
                        )
                    return upd_hi_local

                def _make_upd_lo_local(lhead1_sh, dtail_pre_red=False):
                    _ovl = self.rst_ovl

                    def upd_lo_local(rest, xy, ring_acts, dh, d_tail, dh_tail, past, du3, du2, s_dl, i_dl, B_lo, C_lo, O_lo, V_lo):
                        x = xy[:, :-1]
                        if boost:
                            dh = (jnp.float32(1.0 + boost) * dh.astype(F32) - jnp.float32(boost) * dh_tail.astype(F32)).astype(dh.dtype)
                        _pm = lambda a: lax.pmean(a.astype(F32), AX).astype(a.dtype)
                        _skip_lo = (
                            {"light_b"}
                            | ({"head"} if ("_head_s" in d_tail or "_head_rare_sh" in d_tail) else set())
                            | ({"emb"} if REC else set())
                            | ({"l_head1"} if lhead1_sh else set())
                        )
                        if _ovl:
                            # RST_OVL=1: (1) редукція d_tail (final/norm вже pre-reduced при RHYP=1; _head_s/mix_w редукуються тут!)
                            _pre_keys = ("final", "norm") if dtail_pre_red else ()
                            out_lo = {}
                            gr_tail = {}
                            for k in rest:
                                if k in _skip_lo or k == "light_a":
                                    continue
                                if k in d_tail:
                                    if k in _pre_keys:
                                        out_lo[k] = jax.tree_util.tree_map(lambda b: b.astype(F32), d_tail[k])
                                    elif k == "final":
                                        gr_tail[k] = jax.tree_util.tree_map(lambda b: b.astype(F32), d_tail[k])
                                    else:
                                        gr_tail[k] = jax.tree_util.tree_map(lambda a, b: b.astype(F32).reshape(a.shape), rest[k], d_tail[k])
                                else:
                                    # Нульові градієнти (ind_in_g, l_norm, l_head0…) — без 5 зайвих psum нулів!
                                    out_lo[k] = jax.tree_util.tree_map(
                                        lambda a: jnp.zeros(((a.shape[0] // W,) + a.shape[1:]) if (RSH and shard_ok(a)) else a.shape, F32),
                                        rest[k],
                                    )
                            if gr_tail or "_head_s" in d_tail or "_head_rare_sh" in d_tail:
                                if "_head_s" in d_tail:
                                    out_lo.update(_reduce_gr_h(gr_tail, head_c=d_tail["_head_s"]))
                                    if "_head_rare_sh" in d_tail:
                                        out_lo["head"] = out_lo["head"].astype(F32) + d_tail["_head_rare_sh"].astype(F32)
                                elif "_head_rare_sh" in d_tail:
                                    if gr_tail:
                                        out_lo.update(_reduce_gr(gr_tail))
                                    out_lo["head"] = d_tail["_head_rare_sh"].astype(F32)
                                elif gr_tail:
                                    out_lo.update(_reduce_gr(gr_tail))
                            # (2) редукція g1 (105 МБ) стартує одразу після L1 під 13 мс обчислень L0!
                            _on_g1 = lambda g1_: _reduce_gr({k: g1_[k].astype(F32) for k in rest["light_a"][1]})
                            g1_red, g0_b, g_emb, g0_new, M_metric_new = _sa.present_blame_full100_lo(
                                rest, x, dh, ring_acts, past, cfg_,
                                du3[0], du2[0], s_dl[0], i_dl[0], B_lo, C_lo, O_lo, V_lo, out_f32=True,
                                return_du=REC, on_g1=_on_g1,
                            )
                            g0_red = _reduce_gr({k: g0_b[k].astype(F32) for k in rest["light_a"][0]})
                            out_lo["light_a"] = [g0_red, g1_red]
                            if lhead1_sh:
                                out_lo["l_head1"] = jnp.zeros((rest["l_head1"].shape[0] // W, rest["l_head1"].shape[1]), F32)
                            if REC:
                                out_lo["emb"] = _emb_compact(x.reshape(-1), g_emb.reshape(-1, d))
                            else:
                                out_lo["emb"] = _reduce_gr(g_emb.astype(F32))
                            return out_lo, _pm(g0_new), _pm(M_metric_new)
                        g1, g0_b, g_emb, g0_new, M_metric_new = _sa.present_blame_full100_lo(
                            rest, x, dh, ring_acts, past, cfg_,
                            du3[0], du2[0], s_dl[0], i_dl[0], B_lo, C_lo, O_lo, V_lo, out_f32=True,
                            return_du=REC,
                        )
                        gr_lo = {}
                        for k in rest:
                            if k in _skip_lo:
                                continue
                            if k in d_tail:
                                if k == "final":
                                    gr_lo[k] = jax.tree_util.tree_map(lambda b: b.astype(F32), d_tail[k])
                                else:
                                    gr_lo[k] = jax.tree_util.tree_map(lambda a, b: b.astype(F32).reshape(a.shape), rest[k], d_tail[k])
                            else:
                                gr_lo[k] = jax.tree_util.tree_map(lambda a: jnp.zeros_like(a, F32), rest[k])
                        gr_lo["light_a"] = [
                            {k: g0_b[k].astype(F32) for k in rest["light_a"][0]},
                            {k: g1[k].astype(F32) for k in rest["light_a"][1]},
                        ]
                        if "_head_rare_sh" in d_tail and "_head_s" not in d_tail:
                            out_lo = _reduce_gr(gr_lo)
                            out_lo["head"] = d_tail["_head_rare_sh"].astype(F32)
                        else:
                            out_lo = _reduce_gr_h(gr_lo, head_c=d_tail.get("_head_s"))
                            if "_head_rare_sh" in d_tail:
                                out_lo["head"] = out_lo["head"].astype(F32) + d_tail["_head_rare_sh"].astype(F32)
                        if lhead1_sh:
                            # l_head1 у RST=2 має нульовий градієнт — без psum_scatter 33.6 МБ нулів!
                            out_lo["l_head1"] = jnp.zeros((rest["l_head1"].shape[0] // W, rest["l_head1"].shape[1]), F32)
                        if REC:
                            out_lo["emb"] = _emb_compact(x.reshape(-1), g_emb.reshape(-1, d))
                        else:
                            out_lo["emb"] = _reduce_gr(g_emb.astype(F32))
                        return out_lo, _pm(g0_new), _pm(M_metric_new)
                    return upd_lo_local
                self._make_upd_lo_local = _make_upd_lo_local

                def _dtail_spec(rest, d_tail_sample=None):
                    if not (self.rhyp and self._tail_split3):
                        return S
                    sp = {
                        "final": [jax.tree_util.tree_map(lambda a: S if shard_ok(a) else R, b_) for b_ in rest["final"]],
                        "norm": R,
                    }
                    if d_tail_sample is not None:
                        for k_ in d_tail_sample:
                            if k_ not in sp:
                                sp[k_] = S
                    else:
                        if self.head_compact_ids is not None and not self._rhead_unified:
                            sp["_head_s"] = S
                        if self.rhead_full:
                            sp["_head_rare_sh"] = S
                        if "mix_w" in rest:
                            sp["mix_w"] = S
                    return sp
                self._dtail_spec = _dtail_spec

                def _get_stefan_hi(phase_idx, rest):
                    if phase_idx not in self._stefan_upd_hi_built:
                        r_sp = _rest_spec(rest)
                        g_lb_out = jax.tree_util.tree_map(lambda a: S if shard_ok(a) else R, rest["light_b"]) if RSH else R
                        self._stefan_upd_hi_built[phase_idx] = jit(smap(
                            _make_stefan_upd_hi(phase_idx), mesh, (r_sp, S, S, S, R),
                            (g_lb_out, S, S, S, S, R, R, R, R),
                        ))
                    return self._stefan_upd_hi_built[phase_idx]

                def _get_stefan_lo(rest, d_tail_sample=None):
                    if self._stefan_upd_lo_built is None:
                        r_sp = _rest_spec(rest)
                        r_lo = {k: v for k, v in rest.items() if k != "light_b"}
                        g_lo_out = jax.tree_util.tree_map(lambda a: S if shard_ok(a) else R, r_lo) if RSH else R
                        lhead1_sh = bool(RSH and "l_head1" in rest and shard_ok(rest["l_head1"]))
                        pre_red = bool(self.rhyp and self._tail_split3)
                        dt_sp = _dtail_spec(rest, d_tail_sample)
                        self._stefan_upd_lo_built = jit(smap(
                            _make_upd_lo_local(lhead1_sh, dtail_pre_red=pre_red), mesh,
                            (r_sp, S, S, S, dt_sp, S, R, S, S, S, S, R, R, R, R),
                            (g_lo_out, R, R),
                        ))
                    return self._stefan_upd_lo_built

                self._get_stefan_hi = _get_stefan_hi
                self._get_stefan_lo = _get_stefan_lo
                self._fish_bwd_p2_hi_built = {}

                def _get_fish_bwd_p2_stefan_hi(phase_idx, rest):
                    """RHYP=1 Hyperop NEFF: fish_bwd_p2 (dxe8 + a2a + route2_bwd + psum(g_w)) + stefan_hi (L3+L2+sysid)
                    в ОДНІЙ програмі (dh 42 МБ лишається в графі, psum(g_w) перекривається під L3, -1 NEFF!)."""
                    if phase_idx not in self._fish_bwd_p2_hi_built:
                        r_sp = _rest_spec(rest)
                        g_lb_out = jax.tree_util.tree_map(lambda a: S if shard_ok(a) else R, rest["light_b"]) if RSH else R
                        _p2_bwd = self._fish_bwd_p2_local
                        _res_sp = self._fish_bwd_res_sp
                        _hi_loc = _make_stefan_upd_hi(phase_idx)

                        def _p2_hi_loc(fl, w, h_f, dh_tail, res, da8_o, dgs, S_da, rest_in, ring_acts, past):
                            g_w, dh_new = _p2_bwd(fl, w, h_f, dh_tail, res, da8_o, dgs, S_da)
                            hi_out = _hi_loc(rest_in, ring_acts, dh_new, dh_tail, past)
                            return (g_w, dh_new) + hi_out

                        self._fish_bwd_p2_hi_built[phase_idx] = jit(smap(
                            _p2_hi_loc, mesh,
                            (S, R, S, S, _res_sp, S, S, S, r_sp, S, R),
                            (R, S, g_lb_out, S, S, S, S, R, R, R, R),
                        ))
                    return self._fish_bwd_p2_hi_built[phase_idx]
                self._get_fish_bwd_p2_stefan_hi = _get_fish_bwd_p2_stefan_hi

                def _stefan_upd_phase(phase_idx, rest, xy, ring_acts, dh, d_tail, dh_tail, past):
                    if self._stefan_split2:
                        r_i = phase_idx % _n_rings
                        g_lb, du3, du2, s_dl, i_dl, B_r, C_r, O_r, V_r = _get_stefan_hi(phase_idx, rest)(
                            rest, ring_acts, dh, dh_tail, past
                        )
                        B_all = [B_r if i == r_i else past["B_T"][i] for i in range(_n_rings)]
                        C_all = [C_r if i == r_i else past["C_T"][i] for i in range(_n_rings)]
                        O_all = [O_r if i == r_i else past["O_T"][i] for i in range(_n_rings)]
                        V_all = [V_r if i == r_i else past["V_T"][i] for i in range(_n_rings)]
                        gr_lo, g0_sync, M_sync = _get_stefan_lo(rest)(
                            rest, xy, ring_acts, dh, d_tail, dh_tail, past,
                            du3, du2, s_dl, i_dl, B_all[:2], C_all[:2], O_all[:2], V_all[:2],
                        )
                        gr = dict(gr_lo, light_b=g_lb)
                        past_sync = dict(
                            past, g0=g0_sync, M_metric=M_sync,
                            B_T=B_all, C_T=C_all, O_T=O_all, V_T=V_all,
                        )
                        return gr, past_sync
                    if phase_idx not in self._stefan_upd_built:
                        r_sp = _rest_spec(rest)
                        dt_sp = _dtail_spec(rest, d_tail)
                        g_out = jax.tree_util.tree_map(lambda a: S if shard_ok(a) else R, rest) if RSH else R
                        self._stefan_upd_built[phase_idx] = jit(smap(
                            _make_stefan_upd_phase(phase_idx), mesh, (r_sp, S, S, S, dt_sp, S, R), (g_out, R)
                        ))
                    return self._stefan_upd_built[phase_idx](rest, xy, ring_acts, dh, d_tail, dh_tail, past)
                self._stefan_upd_phase = _stefan_upd_phase
                self._stefan_warm = jit(smap(stefan_warm_local, mesh, (R, S, S, R, R), R))
                self._stefan_warm_acts = jit(smap(stefan_warm_acts_local, mesh, (S, R), R))
                self._stefan_ev_trunk = jit(smap(
                    stefan_ev_local, mesh, (R, S, S, R, R),
                    (S, S, S, S) if ptr_on else (S, S, S),
                ))

                def init_stefan_past(key=None):
                    k_ = jax.random.PRNGKey(42) if key is None else key
                    # 29.11: на CPU — на trn2 «голі» jnp.linalg.qr/random поза jit компілюються на чипі поодинці
                    # (старт trn_1129_1501 стояв 37 хв до першої компіляції); математика та сама
                    try:
                        _cpu = jax.devices("cpu")[0]
                    except Exception:  # noqa: BLE001
                        _cpu = None
                    _t0 = time.time()
                    with (jax.default_device(_cpu) if _cpu is not None else contextlib.nullcontext()):
                        p0 = _sa.init_past(jax.device_put(k_, _cpu) if _cpu is not None else k_, cfg_, mem_dtype=cfg_.cdt)
                        p0 = jax.tree_util.tree_map(np.asarray, p0)
                    print(f"[stefan] init_past на CPU: {time.time() - _t0:.1f} с", flush=True)
                    p_m = put(p0, mesh, R)
                    self._stefan_box["past"] = p_m
                    self._stefan_box["pending"] = None
                    self._stefan_box["step"] = 0
                    return p_m
                self.init_stefan_past = init_stefan_past

        # ---- оцінка без градієнта (fish_gain): ті самі блоки, train=False
        def ev_trunk(rest, xy, prep, tau):
            ts = model.forward_trunk(rest, consts_, xy[:, :-1], prep, tau, cfg_, False, False, None)
            if ptr_on:
                return ts["h"], ts["c1"], ts["g"], ts["on_mix"]
            return ts["h"], ts["c1"], ts["g"]

        def _ev_tail_impl(rest, h, c1, g, tau, xy, prep, mix_u, on_mix=None):
            ts = dict(h=h, lh=None, c1=c1, g=g, tau=tau[0], rope_tau_new=tau[1], rope_qtau_new=None, h_a=None, s_=None,
                      stats={}, snaps=None, _fish_done=(h, jnp.zeros((), F32)), _light_done=jnp.zeros((), F32))
            if on_mix is not None:
                ts["on_mix"] = on_mix
            params = dict(rest, mix_u=mix_u) if mix_on else rest
            terms, main, _, st = model.loss_terms(params, consts_, xy, prep, tau, cfg_, False, False, None, _ts=ts)
            f_s, f_n = st.get("first128_sum", jnp.zeros((), F32)), st.get("first128_n", jnp.zeros((), F32))
            # (main — середнє по ядру; перші 128 — сума і кількість по ядру) → середнє/суми по ядрах
            return jnp.stack([lax.pmean(main, AX), lax.psum(f_s, AX), lax.psum(f_n, AX)])

        if ptr_on:
            def ev_tail(rest, h, c1, g, on_mix, tau, xy, prep, mix_u):
                return _ev_tail_impl(rest, h, c1, g, tau, xy, prep, mix_u, on_mix=on_mix)
            self._ev_trunk = jit(smap(ev_trunk, mesh, (R, S, S, R), (S, S, S, S)))
            self._ev_tail = jit(smap(ev_tail, mesh, (R, S, S, S, S, R, S, S, R), R))
        else:
            def ev_tail(rest, h, c1, g, tau, xy, prep, mix_u):
                return _ev_tail_impl(rest, h, c1, g, tau, xy, prep, mix_u)
            self._ev_trunk = jit(smap(ev_trunk, mesh, (R, S, S, R), (S, S, S)))
            self._ev_tail = jit(smap(ev_tail, mesh, (R, S, S, S, R, S, S, R), R))

    # ------------------------------------------------------------------------------------------------------------
    def tail_program(self, compact_tail_ce=False, stats=True, trunk_step=True):
        """Програма хвоста: зі статистиками / без (stats=False, кроки без логування; сесія 12) / компактна CE
        (агент хвоста, 18.11: коротша програма лише після позитивної перевірки compact_tail_ce_eligible на хості;
        компактна — завжди зі статистиками, щоб не множити програми). З RTS>=2 і trunk_step=False — заморожений хвіст."""
        if not trunk_step and self.tail_frz is not None:
            if compact_tail_ce and self.tail_compact_frz is not None:
                return self.tail_compact_frz
            return self.tail_frz if stats else self.tail_fast_frz
        if compact_tail_ce and self.tail_compact is not None:
            return self.tail_compact
        return self.tail if stats else self.tail_fast

    def zeros_capr(self):
        """Межа дельти фішок (fish_out_cap) — список по шарах, кожен (1,) f32 на ядрах (без зрізів поза jit)."""
        return [put(np.zeros((1,), np.float32), self.mesh, P()) for _ in range(self.M)]

    def zeros_fbias(self):
        """--fish_bal_lr: зміщення вибору фішок — по шару список рядків (текст[, синтетика]), кожен (E,) f32 на ядрах."""
        return [[put(np.zeros((self.E,), np.float32), self.mesh, P()) for _ in range(self.bal_rows)]
                for _ in range(self.M)]

    def capr_pair(self, state, syn=False):
        """→ (capr для програм фішок, capr для Instinct prep, номер рядка bias). Без --fish_bal_lr — обидва = capr."""
        capr = state.get("capr") or self.zeros_capr()
        if not self.bal:
            return capr, capr, 0
        rows = state.get("fbias") or self.zeros_fbias()
        r = 1 if (syn and len(rows[0]) > 1) else 0
        return [(capr[m], rows[m][r]) for m in range(self.M)], list(capr) + [rows[m][r] for m in range(self.M)], r

    def zeros_mix_u(self):
        return put(np.zeros((self.cfg.d + getattr(self, "ptr_nw", 0),), np.dtype(self.cfg.cdt)), self.mesh, P())

    def ext_mix_u(self, u, mix_w):
        """--ptr_gate_learn: u (d,) → [u, θ=0] (θ=0 — довіра вказівника = довіра 1-грам-замка mix_w[0]); інакше u."""
        u = np.asarray(u)
        if getattr(self, "ptr_nw", 0) and u.shape[0] == self.cfg.d:
            u = np.concatenate([u, np.zeros((self.ptr_nw,), u.dtype)])
        return put(u.astype(np.dtype(self.cfg.cdt)), self.mesh, P())

    def backward_programs(self, reuse_gnorm):
        if reuse_gnorm:
            return self.fish_bwd_train, self.fish_bwd_train_first
        return self.fish_bwd, self.fish_bwd_first

    def forward_backward(self, rest, layers, routers, xy, prep, tau, tick=None, split=False, stats=True,
                         compact_tail_ce=False, capr=None, mix_u=None, *, reuse_gnorm=False, trunk_step=True,
                         trunk_dry=False, defer_stefan_lo=False, ce_big=None):
        """→ dict з усім потрібним Instinct і логам (масиви на ядрах; нічого не читається на хост).
        split — розщеплений стовбур (h + мала програма), stats=False — хвіст без статистик (на кроках без логування);
        compact_tail_ce — компактна CE хвоста (див. tail_program). Математика кроку та сама.
        capr — список (1,) по шарах: межа дельти фішок (fish_out_cap), mix_u (d,) — вага суміші (--mix_ctx); None — нулі."""
        do_tr = bool(self.trunk_train and trunk_step)
        tk = tick or (lambda name, t0, val: None)
        capr = self.zeros_capr() if capr is None else capr
        mix_u = self.zeros_mix_u() if mix_u is None else mix_u
        t0 = time.perf_counter()
        on_mix = None
        nr_res = nr_bwd = None
        ring_acts = None
        _p1_pre = None
        if do_tr and self.stefan_mode > 0:
            if self.remb or self.rpag or self.rhead:
                rest = self.shard_rest(rest)
            if self._stefan_box["past"] is None:
                self.init_stefan_past()
            _spast = self._stefan_box["past"]
            if self.rtr_fast:
                fwd_a, fwd_b = self._get_stefan_fwd_ab(rest)
                _rhf_a = bool(self.rhead_full and not self._h8_in_fish_p1)
                _h8_t = self._get_head8_loc(rest) if _rhf_a else None
                _sf_a = (rest, xy, prep, tau, _spast) + ((self._get_emb_sv(rest),) if self.remb else ()) + ((_h8_t[0],) if _rhf_a else ())
                _fa_o = fwd_a(*_sf_a)
                if _rhf_a:
                    st_a, sit_a, _head8_full = _fa_o
                    self._ce_full_step = {
                        "key": id(rest["head"]),
                        "ex": {"_ce_full_w8": _head8_full, "_ce_full_isw": _h8_t[1]},
                        "ref": rest["head"],
                    }
                else:
                    st_a, sit_a = _fa_o
                # Роздільні trunk_b + fish_fwd_p1 швидші за злитий (63.53 мс)
                _fuse_tb_p1 = False
                if _fuse_tb_p1:
                    _tbo = self._get_trunk_b_fish_p1(rest)(
                        rest, xy, prep, tau, self._pack_st_b(st_a), sit_a, layers[0], routers[0], capr[0],
                    )
                    _out_b, _p1_pre = _tbo[:-3], _tbo[-3:]
                else:
                    _out_b = fwd_b(rest, xy, prep, tau, self._pack_st_b(st_a), sit_a)
                if self.ptr_on:
                    h, c1, g, on_mix, rtn, tvec, parts_b = _out_b
                else:
                    h, c1, g, rtn, tvec, parts_b = _out_b
                ring_acts = self._join_ring_acts(st_a, parts_b)
            else:
                _sfwd = self._get_stefan_fwd(rest)
                _sf_args = (rest, xy, prep, tau, _spast) + ((self._get_emb_sv(rest),) if self.remb else ())
                if self.ptr_on:
                    h, c1, g, on_mix, rtn, tvec, ring_acts = _sfwd(*_sf_args)
                else:
                    h, c1, g, rtn, tvec, ring_acts = _sfwd(*_sf_args)
        elif do_tr and self.trunk_noremat:
            nr_fwd, nr_bwd = self._build_nr(rest, xy, prep, tau, split)
            if self.ptr_on:
                if split:
                    h, c1, g, on_mix, rtn, nr_res = nr_fwd(rest, xy, prep, tau)
                    _, _, tvec = self.side(rest, h, xy, prep)
                else:
                    h, c1, g, on_mix, rtn, tvec, nr_res = nr_fwd(rest, xy, prep, tau)
            elif split:
                h, rtn, nr_res = nr_fwd(rest, xy, prep, tau)
                c1, g, tvec = self.side(rest, h, xy, prep)
            else:
                h, c1, g, rtn, tvec, nr_res = nr_fwd(rest, xy, prep, tau)
        elif self.ptr_on:
            if split:
                h, c1, g, on_mix, rtn = self.trunk_h(rest, xy, prep, tau)
                _, _, tvec = self.side(rest, h, xy, prep)
            else:
                h, c1, g, on_mix, rtn, tvec = self.trunk(rest, xy, prep, tau)
        elif split:
            h, rtn = self.trunk_h(rest, xy, prep, tau)
            c1, g, tvec = self.side(rest, h, xy, prep)
        else:
            h, c1, g, rtn, tvec = self.trunk(rest, xy, prep, tau)
        tk("trunk", t0, h)
        t0 = time.perf_counter()
        hs, avs, lds, ress = [], [], [], []
        fin_full = None
        hn_pre = acts_pre = None
        for m in range(self.M):
            hs.append(h)
            _nodh = (not do_tr) or (not self.fish_dh)
            if do_tr and self.rhyp and self._tail_split3 and m == self.M - 1 and self._fish_p2 is not None and not (m == 0 and _nodh and self.fish_first is not None):
                if _p1_pre is not None and m == 0:
                    rdata, aux1, load1 = _p1_pre
                elif self._h8_in_fish_p1:
                    _h8_t = self._get_head8_loc(rest)
                    rdata, aux1, load1, _head8_full = self._fish_p1_h8(layers[m], routers[m], h, xy, capr[m], _h8_t[0])
                    self._ce_full_step = {
                        "key": id(rest["head"]),
                        "ex": {"_ce_full_w8": _head8_full, "_ce_full_isw": _h8_t[1]},
                        "ref": rest["head"],
                    }
                else:
                    rdata, aux1, load1 = self._fish_p1(layers[m], routers[m], h, xy, capr[m])
                _p2o = self._get_fish_p2_tail_fwd(rest, h)(
                    layers[m], h, xy, capr[m], rdata[0], rdata[1], rdata[3], aux1, load1, rest["final"], rest["norm"],
                )
                if self.rpag_fin:
                    h, av, extra, hn_pre, acts_pre, fin_full = _p2o
                else:
                    h, av, extra, hn_pre, acts_pre = _p2o
                ld, res = load1, rdata + extra
            elif do_tr and self.rpag_fin and m == self.M - 1:
                if self._fish_p2 is not None and not (m == 0 and _nodh and self.fish_first is not None):
                    rdata, aux1, load1 = self._fish_p1(layers[m], routers[m], h, xy, capr[m])
                    h, av, extra, fin_full = self._get_fish_p2_fin(rest["final"])(
                        layers[m], h, xy, capr[m], rdata[0], rdata[1], rdata[3], aux1, load1, rest["final"],
                    )
                    ld, res = load1, rdata + extra
                else:
                    fwd = self.fish_first if (m == 0 and _nodh and self.fish_first is not None) else self.fish
                    h, av, ld, res = fwd(layers[m], routers[m], h, xy, capr[m])
                    fin_full = self._get_gather_fin(rest["final"])(rest["final"])
            else:
                fwd = self.fish_first if (m == 0 and _nodh and self.fish_first is not None) else self.fish
                h, av, ld, res = fwd(layers[m], routers[m], h, xy, capr[m])
            avs.append(av); lds.append(ld); ress.append(res)
        tk("fish_fwd", t0, h)
        t0 = time.perf_counter()
        rest_tail = dict(rest, final=fin_full) if fin_full is not None else rest
        _fuse_fb_p1 = False
        _fb_p1_res = None
        _d_hr_pending = None
        if hn_pre is not None:
            rest_ex = self._ce_extra(rest_tail) if self._ce_extra is not None else rest_tail
            ce_idx = 1 if (compact_tail_ce and self.tail_compact is not None) else (0 if stats else 2)
            ce_fn = (self._get_tail_ce_set(rest_ex)[ce_idx] if (self.rhead or self.rhyp)
                     else (self._tail_ce, self._tail_ce_compact, self._tail_ce_fast)[ce_idx])
            rc_in = self._ce_rest_slice(rest_ex) if (self.rhead or self.rhyp) else rest_ex
            if ce_big is not None and self.rare_big:        # RCB: інші програми бачать той самий prep, лише CE — довший список місць
                ce_fn, prep = self._get_tail_ce_big(rest_ex), dict(prep, ce_idx=ce_big)
            if self.ptr_on:
                dhn, rvec, tau_new, du, d_rest_ce, dg = ce_fn(rc_in, hn_pre, c1, g, on_mix, tau, rtn, xy, prep, mix_u)
            else:
                dhn, rvec, tau_new, du, d_rest_ce, dg = ce_fn(rc_in, hn_pre, c1, g, tau, rtn, xy, prep, mix_u)
            # Роздільні tail_f_bwd (45.75 мс, 172s) + fish_bwd_p1 (39.20 мс) = 84.95 мс швидші за злитий (85.33 мс, 482s)
            _fuse_fb_p1 = False
            if _fuse_fb_p1:
                _emit_gn = not reuse_gnorm
                _fbo = self._get_tail_f_bwd_fish_p1(rest_tail, h, emit_gnorm=_emit_gn)(
                    rest_tail["final"], rest_tail["norm"], acts_pre, dhn, layers[0], ress[0],
                )
                dh, d_fin, d_nrm = _fbo[0], _fbo[1], _fbo[2]
                _fb_p1_res = _fbo[3:]
            else:
                _, f_bwd = self._get_tail_final_pair(rest_tail, h)
                if self.rhead_full and "_head_rare_tag" in d_rest_ce:
                    d_hr_ = d_rest_ce.pop("_head_rare_tag")
                    if self._dhr_in_fish_bwd_p1:
                        dh, d_fin, d_nrm = f_bwd(rest_tail["final"], rest_tail["norm"], acts_pre, dhn)
                        _d_hr_pending = d_hr_
                        tr_x = (dict(d_rest_ce, final=d_fin, norm=d_nrm), dg)
                    else:
                        dh, d_fin, d_nrm, d_hr_sh = f_bwd(rest_tail["final"], rest_tail["norm"], acts_pre, dhn, d_hr_)
                        tr_x = (dict(d_rest_ce, final=d_fin, norm=d_nrm, _head_rare_sh=d_hr_sh), dg)
                else:
                    dh, d_fin, d_nrm = f_bwd(rest_tail["final"], rest_tail["norm"], acts_pre, dhn)
                    tr_x = (dict(d_rest_ce, final=d_fin, norm=d_nrm), dg)
        else:
            tail_fn = self.tail_program(compact_tail_ce, stats, trunk_step=do_tr)
            if self.ptr_on:
                dh, rvec, tau_new, du, *tr_x = tail_fn(rest_tail, h, c1, g, on_mix, tau, rtn, xy, prep, mix_u)
            else:
                dh, rvec, tau_new, du, *tr_x = tail_fn(rest_tail, h, c1, g, tau, rtn, xy, prep, mix_u)
        dh_tail = dh
        if _os.environ.get("RNK_HPF", "0") == "1":
            # RNK_HPF (Hyperop): вектори для host_mean починають їхати одразу після tail — за 90+ мс до opt!
            for a_ in (tvec, rvec, *avs):
                try:
                    a_.copy_to_host_async()
                except AttributeError:
                    pass
        tk("tail", t0, dh)
        t0 = time.perf_counter()
        gl, gr, gns = [None] * self.M, [None] * self.M, [None] * self.M
        bwd, first_bwd = self.backward_programs(reuse_gnorm)
        # Роздільні fish_bwd_p2 (21.20 мс) + stefan_hi (30.29 мс) = 51.49 мс швидші за злитий (52.42 мс)
        _fuse_p2_hi = False
        _hi_fused_out = None
        if _fb_p1_res is not None:
            g_fl0, da8_0, dgs_0, sda_0, gn0 = _fb_p1_res
            gl[0], gns[0] = g_fl0, gn0
            gr[0], dh = self._fish_bwd_p2(layers[0], routers[0], hs[0], dh, ress[0], da8_0, dgs_0, sda_0)
        elif _fuse_p2_hi:
            p1_fn = self._fish_bwd_p1_tr if reuse_gnorm else self._fish_bwd_p1
            g_fl0, da8_0, dgs_0, sda_0, gn0 = p1_fn(layers[0], dh, ress[0])
            gl[0], gns[0] = g_fl0, gn0
            ph_i = int(self._stefan_box["step"]) % self._stefan_n_phases
            past0 = self._stefan_box["past"]
            _p2ho = self._get_fish_bwd_p2_stefan_hi(ph_i, rest)(
                layers[0], routers[0], hs[0], dh, ress[0], da8_0, dgs_0, sda_0, rest, ring_acts, past0,
            )
            gr[0], dh = _p2ho[0], _p2ho[1]
            _hi_fused_out = (ph_i, past0, _p2ho[2:])
        elif _d_hr_pending is not None:
            p1_hr = self._fish_bwd_p1_tr_hr if reuse_gnorm else self._fish_bwd_p1_hr
            g_fl0, da8_0, dgs_0, sda_0, gn0, d_hr_sh = p1_hr(layers[0], dh, ress[0], _d_hr_pending)
            gl[0], gns[0] = g_fl0, gn0
            gr[0], dh = self._fish_bwd_p2(layers[0], routers[0], hs[0], dh, ress[0], da8_0, dgs_0, sda_0)
            tr_x = (dict(tr_x[0], _head_rare_sh=d_hr_sh), tr_x[1])
        else:
            for m in reversed(range(self.M)):
                args = layers[m], routers[m], hs[m], xy, dh, ress[m]
                if m == 0 and ((not do_tr) or (not self.fish_dh)) and first_bwd is not None:
                    gl[m], gr[m], gns[m] = first_bwd(*args)
                elif do_tr and not self.fish_dh:
                    gl[m], gr[m], _dh_unused, gns[m] = bwd(*args)       # α=−1: dh стовбура — лише хвіст
                else:
                    gl[m], gr[m], dh, gns[m] = bwd(*args)
        tk("fish_bwd", t0, (gl, gr, gns) if (((not do_tr) or (not self.fish_dh)) and first_bwd is not None) or reuse_gnorm else gl)
        grads = dict(layers=gl, routers=gr, mix_u=du)
        stefan_lo_pack = None
        if do_tr:
            t0 = time.perf_counter()
            if self.stefan_mode > 0:
                ph_i = int(self._stefan_box["step"]) % self._stefan_n_phases
                if (defer_stefan_lo and self.rhyp and self._stefan_split2 and not trunk_dry
                        and _os.environ.get("RST_DELAY", "0") == "0"):
                    _n_r = int(self.cfg.light_a) + int(self.cfg.light_b)
                    r_i = ph_i % _n_r
                    if _hi_fused_out is not None:
                        _, past0, _ho = _hi_fused_out
                        g_lb, du3, du2, s_dl, i_dl, B_r, C_r, O_r, V_r = _ho
                    else:
                        past0 = self._stefan_box["past"]
                        g_lb, du3, du2, s_dl, i_dl, B_r, C_r, O_r, V_r = self._get_stefan_hi(ph_i, rest)(
                            rest, ring_acts, dh, dh_tail, past0
                        )
                    B_all = [B_r if i == r_i else past0["B_T"][i] for i in range(_n_r)]
                    C_all = [C_r if i == r_i else past0["C_T"][i] for i in range(_n_r)]
                    O_all = [O_r if i == r_i else past0["O_T"][i] for i in range(_n_r)]
                    V_all = [V_r if i == r_i else past0["V_T"][i] for i in range(_n_r)]
                    stefan_lo_pack = dict(
                        xy=xy, ring_acts=ring_acts, dh=dh, d_tail=tr_x[0], dh_tail=dh_tail, past=past0,
                        du3=du3, du2=du2, s_dl=s_dl, i_dl=i_dl,
                        B_all=B_all, C_all=C_all, O_all=O_all, V_all=V_all, g_lb=g_lb,
                    )
                    self._stefan_box["step"] = int(self._stefan_box["step"]) + 1
                elif trunk_dry:
                    # Під час --trunk_dry: 2-прохідне прогрівання ВСІХ 4 метрик межі (B,C,O,QKV) прямо з ring_acts,
                    # зберігаючи горизонт і метрику g0 на початкових значеннях (0.00% шоку на 1-му живому кроці)!
                    past_w = self._stefan_warm_acts(ring_acts, self._stefan_box["past"])
                    gr_new, _ = self._stefan_upd_phase(
                        ph_i, rest, xy, ring_acts, dh, tr_x[0], dh_tail, past_w
                    )
                    self._stefan_box["past"] = past_w
                    self._stefan_box["step"] = int(self._stefan_box["step"]) + 1
                    grads["rest"] = gr_new
                else:
                    gr_new, past_n = self._stefan_upd_phase(
                        ph_i, rest, xy, ring_acts, dh, tr_x[0], dh_tail, self._stefan_box["past"]
                    )
                    self._stefan_box["past"] = past_n
                    self._stefan_box["step"] = int(self._stefan_box["step"]) + 1
                    if _os.environ.get("RST_DELAY", "0") != "0":
                        pend = self._stefan_box["pending"]
                        if pend is None:
                            gr_use = dict(gr_new)
                            gr_use["emb"] = jnp.zeros_like(gr_new["emb"])
                            gr_use["light_a"] = jax.tree_util.tree_map(jnp.zeros_like, gr_new["light_a"])
                            gr_use["light_b"] = jax.tree_util.tree_map(jnp.zeros_like, gr_new["light_b"])
                        else:
                            gr_use = dict(gr_new)
                            gr_use["emb"] = pend["emb"]
                            gr_use["light_a"] = pend["light_a"]
                            gr_use["light_b"] = pend["light_b"]
                        self._stefan_box["pending"] = {
                            "emb": gr_new["emb"], "light_a": gr_new["light_a"], "light_b": gr_new["light_b"]
                        }
                        grads["rest"] = gr_use
                    else:
                        grads["rest"] = gr_new
            elif nr_bwd is not None:
                grads["rest"] = nr_bwd(rest, nr_res, dh, tr_x[1], tr_x[0], dh_tail)
            else:
                grads["rest"] = self.trunk_bwd(rest, xy, prep, tau, dh, tr_x[1], tr_x[0], dh_tail)
            tk("trunk_bwd", t0, stefan_lo_pack["g_lb"] if stefan_lo_pack is not None else grads["rest"])
        out_fb = dict(grads=grads, tvec=tvec, rvec=rvec, avs=avs, loads=lds, gnorm=gns, tau_new=tau_new)
        if stefan_lo_pack is not None:
            out_fb["stefan_lo_pack"] = stefan_lo_pack
        return out_fb

    def unpack_logs(self, tv, rv, av, ld):
        """Хост: середні по ядрах упакованих векторів → (loss, terms, stats, sit). tv/rv — numpy (W, n);
        av — по шару (W, 3): [aux, Σ rms дельти·wn, Σ wn] (rms дельти фішок — середнє по словах-зразках межі)."""
        tv, rv = np.asarray(tv, np.float64).mean(0), np.asarray(rv, np.float64).mean(0)
        avs = [np.asarray(a, np.float64).reshape(-1, self.av_w)[:, :3] for a in av]
        aux = float(sum(a[:, 0].mean() for a in avs))
        kt, kts, kss = self.keys["trunk"], self.keys["tail_terms"], self.keys["tail_stats"]
        light = float(tv[0])
        stats = {k: float(v) for k, v in zip(kt, tv[1:1 + len(kt)]) if np.isfinite(v)}
        sit = tv[1 + len(kt):]
        terms = {k: float(v) for k, v in zip(kts, rv[1:1 + len(kts)]) if np.isfinite(v)}
        stats.update({k: float(v) for k, v in zip(kss, rv[1 + len(kts):]) if np.isfinite(v)})
        terms["aux"], terms["light"] = aux, light
        loss = float(rv[0]) + 0.01 * aux + 0.3 * light
        ldm = np.stack([np.asarray(l, np.float64).mean(0) for l in ld])
        stats["fish_load_max"] = float(ldm.max() * ldm.shape[1])
        stats["fish_load_min"] = float(ldm.min() * ldm.shape[1])
        # 24.11 (bug_hunt_2411): moe_drop моделі з фішками MoE — стала 0 (model.py: drop = zeros), реальних відкинутих
        # слів не видно. Оцінка за навантаженням КОЖНОГО ядра: місткість (ядро, фішка) = fish_cap·N·k/E слотів →
        # частка слотів понад місткість = Σ_e max(0, load_ce − fish_cap/E) (без округлення ceil місткості).
        try:
            capf = float(getattr(self.cfg, "fish_cap", 1.0)) / float(self.E)
            drs = [float(np.maximum(np.asarray(l, np.float64).reshape(-1, self.E) - capf, 0.0).sum(1).mean()) for l in ld]
            stats["fish_drop_est"] = float(np.mean(drs))
            stats["fish_drop_est_max"] = float(np.max(drs))
        except Exception:  # noqa: BLE001 — лише лог
            pass
        for m, a in enumerate(avs):
            if a[:, 2].sum() > 0:
                stats[f"fish_dr{m}"] = float(a[:, 1].sum() / a[:, 2].sum())
        return loss, terms, stats, sit

    def eval_loss(self, rest, layers, routers, xy, prep, tau, fish=True, h0=None, capr=None, mix_u=None):
        """→ ((main, сума nll перших 128 слів, їх кількість), h стовбура). fish=False — без фішок (fish_gain);
        h0 — готовий h стовбура (той самий батч) — щоб не рахувати стовбур двічі. capr/mix_u — як у кроці (та сама
        межа дельти фішок і та сама вага суміші, що в навчанні)."""
        capr = self.zeros_capr() if capr is None else capr
        if self.bal and not isinstance(capr[0], (tuple, list)):     # --fish_bal_lr: та сама програма фішок, bias 0
            capr = [(c_, r_[0]) for c_, r_ in zip(capr, self.zeros_fbias())]
        mix_u = self.zeros_mix_u() if mix_u is None else mix_u
        if self.remb or self.rpag or self.rhead:
            rest = self.shard_rest(rest)
        if h0 is None:
            if self.stefan_mode > 0:
                if self._stefan_box["past"] is None:
                    self.init_stefan_past()
                _sev = self._get_stefan_ev(rest)
                _sev_args = (rest, xy, prep, tau, self._stefan_box["past"]) + ((self._get_emb_sv(rest),) if self.remb else ())
                h0 = _sev(*_sev_args)
            else:
                h0 = self._ev_trunk(rest, xy, prep, tau)
        if self.ptr_on:
            h, c1, g, on_mix = h0
        else:
            h, c1, g = h0
        if fish:
            for m in range(self.M):
                h = self.fish(layers[m], routers[m], h, xy, capr[m])[0]
        rest_ev_tail = ({k: v for k, v in rest.items() if k not in _TRUNK_ONLY_REST}
                        if (self.remb or self.rpag or self.rhead) else dict(rest))
        if self.rpag_fin:
            rest_ev_tail["final"] = self._get_gather_fin(rest["final"])(rest["final"])
        if self.rhead and self._gather_head_fn is not None:
            rest_ev_tail["head"] = self._gather_head_fn(rest["head"])
        if self.ptr_on:
            return self._ev_tail(rest_ev_tail, h, c1, g, on_mix, tau, xy, prep, mix_u), h0
        return self._ev_tail(rest_ev_tail, h, c1, g, tau, xy, prep, mix_u), h0


# ---------------------------------------------------------------------------------------------------------------- Instinct
class MeshOpt2:
    """Instinct на сітці; малі таблиці стану — на ядрах (копія на кожному), хост їх не бачить.
    Блоки: prep (втрата/sit з упакованих векторів кроку → картка, очікування…; + EMA межі дельти фішок),
    upd_fish (на ядрах фішок, як meshstep.MeshOpt), upd_router, merge_fin (стовпці таблиць від кожного блока + finish).
    З --mix_ctx — ще вага mix_u (d,): окремий тензор Instinct (номер 3·NF+M), оновлюється в merge_fin_r."""

    def __init__(self, cfg, mesh, icfg, step2, jit=jax.jit):
        self.mesh, self.icfg = mesh, icfg
        self._step2_ref = step2
        self.W = W = mesh.devices.size
        self.M = M = int(cfg.fish_moe)
        self.E = E = cfg.fish_n // M
        self.El = El = E // W
        self.NF = NF = M * E
        d, HF, dt = cfg.d, cfg.fish_hf, cfg.cdt
        SD = jax.ShapeDtypeStruct
        fish1 = {"down": SD((HF, d), dt), "norm": SD((d,), dt), "up": SD((d, HF), dt)}
        self.mix_on = mix_on = bool(getattr(cfg, "mix_ctx", False))
        # --ptr_gate_learn: mix_u = [u (d), 7 логітів довіри позицій лише з вказівником] — один тензор Instinct
        self.ptr_nw = 7 if (mix_on and getattr(cfg, "ptr_copy", False) and getattr(cfg, "ptr_gate_learn", False)) else 0
        self.cap_on = cap_on = float(getattr(cfg, "fish_out_cap", 0.0)) > 0
        cap_beta = float(getattr(cfg, "fish_out_cap_beta", 0.98))
        bal_lr = float(getattr(cfg, "fish_bal_lr", 0.0) or 0.0)
        can_reuse_gnorm = bool(getattr(icfg, "gearbox", False) and getattr(icfg, "damp", 0) > 0
                              and not getattr(icfg, "safe16", False))
        self.so = so = osp.SplitOpt(fish1, SD((d, E), dt), NF, M, d, icfg, jit=lambda f: f,
                                    mixu=SD((d + self.ptr_nw,), dt) if mix_on else None, reuse_gnorm=can_reuse_gnorm)
        qf, qr = so.seed_offsets(None, None)
        self.qf, self.qr = qf, qr
        # 25.11 --unfreeze_trunk: стовбур — тензори P0.. у кінці таблиць (trn/trunk_opt.py), насіння після mix_u
        self.trunk_train = bool(getattr(step2, "trunk_train", False))
        self.trunk_stride = int(getattr(step2, "trunk_stride", 1))
        self._tr_attach = self._tr_detach = None
        self.P0 = osp.n_tensors(NF, M, 1 if mix_on else 0)
        qu = sum(1 for e in so.spec_u if e[1] in ("hs", "hs3", "vocab")) if mix_on else 0
        self.trunk_seed_off = NF * qf + M * qr + qu
        self.trunk_lr_mul = float(getattr(cfg, "trunk_lr_mul", 1.0) or 1.0)
        self.tro = None
        self.new_rest = None
        self.d_model = d
        S, R = P(AX), P()
        spec_f, icfg_ = so.spec_f, icfg
        st2 = step2

        def init_local(fl):
            ms, css = [], []
            for j in range(El):
                st = instinct.init({"fish": {k: fl[k][j] for k in FKEYS}}, d, icfg_, spec_f)
                ms.append(st["m"])
                css.append(st["cs"])
            stack = lambda ts: {k: jnp.stack([t[k] for t in ts]) for k in ts[0]}
            return stack(ms), stack(css)
        self.init_fish = jit(smap(init_local, mesh, (S,), (S, S)))
        self.init_router = jit(smap(lambda p: (lambda s: (s["m"], s["cs"]))(instinct.init({"fish_moe_router": p["w"]}, d, icfg_, so.spec_r)),
                                    mesh, (R,), (R, R)))
        if mix_on:
            self.init_mixu = jit(smap(lambda p: (lambda s: (s["m"], s["cs"]))(instinct.init({"mix_u": p["w"]}, d, icfg_, so.spec_u)),
                                      mesh, (R,), (R, R)))

        def prep_local(small, sc, tvec, rvec, avec, capr):
            """sc = [lr, card]. Середні по ядрах — одним all_gather склеєного вектора (mean_over_cores; psum давав 0 на trn2).
            avec — по шару [aux, Σ rms дельти·wn, Σ wn] (M·3 стовпців). capr — список (1,) по шарах: EMA середнього
            rms дельти фішок (r22: β·capr + (1−β)·dr; перший раз — dr; батч без слів-зразків — без змін; лаг 1 крок,
            як train_tpu.capr_update). → small', lvec (1,4) на ядро [loss, main-хвіст, light, Σaux], capr'."""
            nt, nr = tvec.shape[1], rvec.shape[1]
            allv = mean_over_cores(jnp.concatenate([tvec[0], rvec[0], avec[0]], 0))
            if FAULT_PREP_ZERO:                  # ЛИШЕ тест (tests/test_loss_device.py): відтворити поломку trn2 (нулі)
                allv = jnp.zeros_like(allv)
            return prep_core(small, sc, allv, capr, nt, nr)

        def prep_core(small, sc, allv, capr, nt, nr):
            """allv — середні по ядрах [tvec, rvec, avec] (у пристрої або вже з хоста)."""
            tv, rv, av = allv[:nt], allv[nt:nt + nr], allv[nt + nr:]
            nk = len(st2.keys["trunk"])
            light, sit = tv[0], tv[1 + nk:]
            AW = st2.av_w
            aux = av[0::AW]
            loss = rv[0] + jnp.float32(0.01) * jnp.sum(aux) + jnp.float32(0.3) * light
            small2 = so.prep(small, loss, sit, sc[0], sc[1].astype(jnp.int32))
            capr2 = []
            for m in range(M):
                c_ = capr[m]
                if cap_on:
                    num, den = av[AW * m + 1], av[AW * m + 2]
                    dr = num / jnp.maximum(den, jnp.float32(1e-30))
                    upd = jnp.where(c_ > 0, jnp.float32(cap_beta) * c_ + jnp.float32(1 - cap_beta) * dr, dr)
                    c_ = jnp.where(den > 0, upd, c_)
                capr2.append(c_)
            if st2.bal and len(capr) == 2 * M:
                # --fish_bal_lr: рядок bias цього кроку ← крок за навантаженням (середнє по ядрах, лаг 1 крок, як capr)
                for m in range(M):
                    capr2.append(fsp.bal_update(capr[M + m], av[AW * m + 3:AW * m + 3 + E], bal_lr))
            lvec = jnp.stack([loss, rv[0], light, jnp.sum(aux)])[None]
            return small2, lvec, capr2
        self.prep = jit(smap(prep_local, mesh, (R, R, S, S, S, R), (R, S, R)))

        # 18.11 (trn_1118_1925): на trn2 prep з mean_over_cores видавав нулі (loss Instinct 0 ≠ хост 4.04), хоча вхідні
        # вектори правильні (хост читає їх же) і окремі перевірки колективів проходять. Тому середнє по ядрах рахує хост
        # (ті самі вектори, що й так читаються) і подає готовим (L,) на всі ядра — як lr у sc.
        self.prep_nt_nr = None

        def prep_h_local(small, sc, allv, capr):
            nt, nr = self.prep_nt_nr
            return prep_core(small, sc, allv, capr, nt, nr)
        self.prep_h = jit(smap(prep_h_local, mesh, (R, R, R, R), (R, S, R)))

        def upd_local(fl, gf, m, cs, small, sc, base, *, with_gnorm=False, p2=False, nopp=False):
            lr = sc[0]
            c = lax.axis_index(AX).astype(jnp.int32)
            out_p, out_m, out_c, rels, dss = [], [], [], [], []
            gns = []
            update = so.fish_with_gnorm if with_gnorm else so.fish
            rnk_def = _os.environ.get("RNK", "0") == "1" and _os.environ.get("RNK_DEF", "1") == "1"
            ctx = None
            if rnk_def:
                # RNK: великі ваги фішок (down, up) — ядра статистик читають зрізи складених масивів, запис — одне
                # пакетне ядро на всі El фішок ядра (без копій зрізів p/m/g і без складання виходів)
                ctx = {"stk": {"fish." + k: (fl[k], m["fish." + k], gf[k]) for k in ("down", "up")}, "def": {}}
                if p2:     # RNK_P2: два проходи (лише коли всі cs > 0 — обирає хост)
                    ctx["cs"] = {"fish." + k: cs["fish." + k] for k in ("down", "up")}
                    ctx["p2"] = True
                if _os.environ.get("RNK_TABP", "1") == "1":
                    _ok = int(_os.environ.get("RNK_OFSK", "1"))
                    _cm = max(int(fl[k].shape[-1]) for k in ("down", "up"))
                    _rm = max(int(fl[k].shape[-2]) for k in ("down", "up"))
                    _wt = (_cm + (_rm // 128) * _ok + 4096) if _ok else (2 * _cm + 4096)
                    _sd = instinct._seed_bits(small["seed_t"] + base + c * El) * jnp.uint32(0x9E3779B9) ^ jnp.uint32(0x51ED270B)
                    if _os.environ.get("RNK_RNG", "1") == "1":
                        # біти SR — апаратний ГВЧ GpSimd (XORWOW) у першому ядрі статистик; насіння — хеш кроку й ядра
                        _wt = -(-_wt // 2048) * 2048
                        ctx["tab_w"] = _wt
                        ctx["seeds"] = instinct._hash_u32(jnp.arange(2 * 128 * 6, dtype=jnp.uint32).reshape(2, 128, 6) ^ _sd) | jnp.uint32(1)
                    else:
                        ctx["tab"] = instinct._hash_u32(jnp.arange(128 * _wt, dtype=jnp.uint32).reshape(128, _wt) ^ _sd)
                instinct.set_rnk_ctx(ctx)
            try:
                for j in range(El):
                    f = base + c * El + j
                    pj = {k: fl[k][j] for k in FKEYS}
                    gj = {k: gf[k][j] for k in FKEYS}
                    mj = {k: m[k][j] for k in m}
                    cj = {k: cs[k][j] for k in cs}
                    if ctx is not None:
                        ctx["j"] = j
                    p2, m2, c2, parts, ds, *gn = update(pj, gj, mj, cj, small, 3 * f, qf * f, lr)
                    out_p.append(p2); out_m.append(m2); out_c.append(c2); rels.append(parts); dss.append(ds)
                    gns.extend(gn)
            finally:
                instinct.set_rnk_ctx(None)
            stack = lambda ts: {k: jnp.stack([t[k] for t in ts]) for k in ts[0]}
            sp, smm = stack(out_p), stack(out_m)
            p2_cs = {}
            if ctx is not None and ctx["def"]:
                from memarch_jax import inst_nki
                apply2b = inst_nki.kernels(icfg_.beta)[6]
                want_rel = (small["n_step"] % icfg_.rel_every) == 0
                for k in ("down", "up"):
                    dd = ctx["def"].get("fish." + k)
                    if not dd:
                        continue
                    stk = lambda name: jnp.stack([dd[j][name] for j in range(El)])
                    if ("p2", "fish." + k) in ctx:     # RNK_P2: m' уже з rows_rc, тут — w
                        _ddu = ctx["def"].get("fish.up")
                        _gl = (_os.environ.get("RNK_GLUE", "0") == "1" and ("p2b0s", "fish." + k) in ctx)
                        _f1k = ctx.get(("f1", "fish." + k))
                        if _f1k is not None:
                            # RNK_F1: увесь крок вузької ваги одним ядром (rd, mfc, r2d, w, обидва SR, стовпці)
                            if (_os.environ.get("RNK_P2M", "0") == "1" and k == "down" and _ddu
                                    and ("p2b0s", "fish.up") in ctx and ("f1", "fish.up") not in ctx):
                                stku = lambda name: jnp.stack([_ddu[j][name] for j in range(El)])
                                _oa = inst_nki.kernels_f1m(icfg_.beta)[1](_f1k[0], ctx[("p2b0s", "fish.up")], nopp)(
                                    m["fish." + k], gf[k], fl[k], _f1k[1], ctx["tab"], stk("sc"),
                                    fl["up"], ctx[("p2", "fish.up")][4], stku("rd"), stku("r2d"), stku("sc"))
                                _o = _oa[:6]
                                ctx[("acm", "up")] = tuple(_oa[6:])
                            else:
                                _o = inst_nki.kernels_f1(icfg_.beta)[1](_f1k[0], nopp)(
                                    m["fish." + k], gf[k], fl[k], _f1k[1], ctx["tab"], stk("sc"))
                            _c1 = jnp.swapaxes(_o[3], -1, -2).reshape(_o[3].shape[0], _o[3].shape[1], -1)
                            _ac = (_o[0], _o[2], _c1)
                            ctx[("p2", "fish." + k)] = ctx[("p2", "fish." + k)][:5] + (_o[1],)
                        elif ("acm", k) in ctx:
                            _ac = ctx[("acm", k)]
                        elif _gl:
                            # RNK_GLUE: вікна SR — зі спільної таблиці за статичними зсувами (без зрізів/concatenate)
                            _apt = inst_nki.kernels_p2t(icfg_.beta)[1]
                            _b0k = ctx[("p2b0s", "fish." + k)]
                            if (_os.environ.get("RNK_P2M", "0") == "1" and k == "down" and _ddu
                                    and ("p2", "fish.up") in ctx):
                                stku = lambda name: jnp.stack([_ddu[j][name] for j in range(El)])
                                _a2 = _apt(_b0k, ctx[("p2b0s", "fish.up")], nopp)(
                                    fl[k], ctx[("p2", "fish." + k)][4], stk("rd"), stk("r2d"), ctx["tab"], stk("sc"),
                                    fl["up"], ctx[("p2", "fish.up")][4], stku("rd"), stku("r2d"), stku("sc"))
                                _h = 2 if (_os.environ.get("RNK_COL1", "0") == "1" or inst_nki.p2_coln(int(fl[k].shape[-1]))) else 3
                                _ac = tuple(_a2[:_h])
                                ctx[("acm", "up")] = tuple(_a2[_h:])
                            else:
                                _ac = _apt(_b0k, None, nopp)(fl[k], ctx[("p2", "fish." + k)][4], stk("rd"), stk("r2d"),
                                                             ctx["tab"], stk("sc"))
                        elif (_os.environ.get("RNK_P2M", "0") == "1" and k == "down" and _ddu
                              and ("p2", "fish.up") in ctx):
                            # RNK_P2M: запис down і up одним ядром
                            stku = lambda name: jnp.stack([_ddu[j][name] for j in range(El)])
                            _a2 = (inst_nki.kernels_p2n(icfg_.beta)[1] if nopp else inst_nki.kernels_p2m(icfg_.beta)[1])(
                                fl[k], ctx[("p2", "fish." + k)][4], stk("rd"), stk("r2d"), stk("tab"), stk("sc"),
                                fl["up"], ctx[("p2", "fish.up")][4], stku("rd"), stku("r2d"), stku("tab"), stku("sc"))
                            _h = 2 if (_os.environ.get("RNK_COL1", "0") == "1" or inst_nki.p2_coln(int(fl[k].shape[-1]))) else 3
                            _ac = tuple(_a2[:_h])
                            ctx[("acm", "up")] = tuple(_a2[_h:])
                        else:
                            applyc = inst_nki.kernels_p2n(icfg_.beta)[0] if nopp else inst_nki.kernels_p2(icfg_.beta)[1]
                            _ac = applyc(fl[k], ctx[("p2", "fish." + k)][4], stk("rd"), stk("r2d"), stk("tab"), stk("sc"))
                        P2, PP = _ac[0], _ac[1]
                        COL = ctx[("p2", "fish." + k)][6] if len(_ac) == 2 else _ac[2]     # RNK_COL1: частки з rows_rc
                        M2 = ctx[("p2", "fish." + k)][5]
                        icA = ctx[("p2", "fish." + k)][3]
                        p2_cs["fish." + k] = jnp.sum(COL, axis=1) / (icA * icA) * jnp.float32(1.0 / fl[k].shape[-2])
                    elif len(ctx.get(("mfs", "fish." + k), ())) == 4:     # RNK_MFS=2: m' уже з rows1bs, тут — лише w
                        apply2w = inst_nki.kernels_mfs2(icfg_.beta)[2]
                        P2, PP = apply2w(fl[k], ctx[("mfs", "fish." + k)][2], stk("rd"), stk("r2d"), stk("icdb"),
                                         stk("tab"), stk("sc"))
                        M2 = ctx[("mfs", "fish." + k)][3]
                    elif ("mfs", "fish." + k) in ctx:     # RNK_MFS: запис читає mf з rows1b замість m, g
                        apply2m = inst_nki.kernels_mfs(icfg_.beta)[3]
                        P2, M2, PP = apply2m(fl[k], ctx[("mfs", "fish." + k)][2], stk("rd"), stk("r2d"), stk("icdb"),
                                             stk("tab"), stk("sc"))
                    else:
                        P2, M2, PP = apply2b(fl[k], m["fish." + k], gf[k], stk("rd"), stk("r2d"), stk("icdb"), stk("tab"), stk("sc"))
                    sp[k], smm["fish." + k] = P2, M2
                    for j in range(El):
                        f = base + c * El + j
                        ix = dd[j]["idx"]
                        rel_old = lax.dynamic_slice_in_dim(small["rel"], 3 * f + ix, 1)[0]
                        val = jnp.sqrt(dd[j]["gg"]) / (jnp.sqrt(jnp.sum(PP[j])) + jnp.float32(instinct.EPS))
                        if nopp:     # RNK_NOPP: програма лише для кроків без перерахунку rel (обирає хост за n_step)
                            val = rel_old
                        rels[j] = dict(rels[j], rel=rels[j]["rel"].at[..., ix].set(
                            jnp.where(want_rel, val, rel_old).astype(rels[j]["rel"].dtype)))
            parts = {k: jnp.concatenate([jnp.moveaxis(r[k], -1, 0) for r in rels], 0) for k in rels[0]}
            scs_ = stack(out_c)
            for k_, v_ in p2_cs.items():     # RNK_P2: cs' = now зі стовпцевих сум запису
                scs_[k_] = v_.reshape(scs_[k_].shape).astype(scs_[k_].dtype)
            out = sp, smm, scs_, parts, jnp.stack(dss)
            return out + (jnp.stack(gns),) if with_gnorm else out
        self.upd_fish = jit(smap(upd_local, mesh, (S, S, S, S, R, R, R), (S, S, S, S, S)))
        self.upd_fish_with_gnorm = (jit(smap(functools.partial(upd_local, with_gnorm=True), mesh,
                                           (S, S, S, S, R, R, R), (S, S, S, S, S, S))) if can_reuse_gnorm else None)
        # RNK_P2 і на розмороженому кроці (30.11): ті самі дво-прохідні програми фішок (та сама математика), коли всі
        # cs > 0 (прапорець попереднього кроку читає хост на початку наступного — без нового синхрону)
        self.upd_fish_p2 = {}
        if P2_ON:
            for _wg in ((False, True) if can_reuse_gnorm else (False,)):
                for _np in ((False, True) if NOPP_ON else (False,)):
                    self.upd_fish_p2[(_wg, _np)] = jit(smap(functools.partial(upd_local, with_gnorm=_wg, p2=True, nopp=_np),
                                                            mesh, (S, S, S, S, R, R, R), (S, S, S, S, S) + ((S,) if _wg else ())))

            def _zl_local(css):
                zl = jnp.stack([jnp.any(~(c_["fish." + k] > 0)) for c_ in css for k in ("down", "up")]).any()
                return jnp.max(lax.all_gather(zl.astype(jnp.float32)[None], AX, axis=0, tiled=True))[None]
            self._zl_flag = jit(smap(_zl_local, mesh, ([S] * M,), R))
        self._p2u_flag = None
        self.upd_router = jit(smap(lambda p, g, m, cs, small, i_off, s_off, sc: so.router(p, g, m, cs, small, i_off, s_off, sc[0]),
                                   mesh, (R,) * 8, (R,) * 5))

        def merge_fin_local(small, pf_list, ds_list, pr_list, dsr_list, offs=None, flag=None):
            return osp.merge_sharded(small, pf_list, ds_list, pr_list, dsr_list, NF, E, AX, icfg_, offs=offs, flag=flag)
        self.merge_fin = jit(smap(merge_fin_local, mesh, (R, S, S, R, R), R))

        def merge_fin_r_local(small, pf_list, ds_list, routers, r_grads, r_ms, r_css, sc, ux, tr=(), flag=None):
            """Злитий opt_router (+ mix_u) + opt_merge_fin без зайвого запуску програми (малі, replicated).
            ux = (mix_u, градієнт, m, cs) з --mix_ctx, інакше ()."""
            new_r, new_ms, new_cs, prs, dsrs, offs = [], [], [], [], [], []
            for m in range(M):
                p2, m2, c2, pr, ds = so.router({"w": routers[m]}, {"w": r_grads[m]}, r_ms[m], r_css[m], small,
                                               jnp.int32(osp.router_off(NF, m)), jnp.int32(NF * qf + m * qr), sc[0])
                new_r.append(p2["w"]); new_ms.append(m2); new_cs.append(c2); prs.append(pr); dsrs.append(ds)
                offs.append(osp.router_off(NF, m))
            u_out = ()
            if mix_on:
                u, gu, mu, csu = ux
                p2, m2, c2, pr, ds = so.mixu({"w": u}, {"w": gu}, mu, csu, small, jnp.int32(osp.mixu_off(NF, M)),
                                             jnp.int32(NF * qf + M * qr), sc[0])
                prs.append(pr); dsrs.append(ds); offs.append(osp.mixu_off(NF, M))
                u_out = (p2["w"], m2, c2)
            if tr:      # 25.11 --unfreeze_trunk: стовпці стовбура (TrunkOpt.update) — у кінці таблиць, off = P0
                prs.append(tr[0]); dsrs.append(tr[1]); offs.append(self.P0)
            if flag is not None:
                mf_, fa_ = merge_fin_local(small, pf_list, ds_list, prs, dsrs, offs, flag=flag)
                return (mf_, new_r, new_ms, new_cs, u_out), fa_
            return merge_fin_local(small, pf_list, ds_list, prs, dsrs, offs), new_r, new_ms, new_cs, u_out
        UX = (R, R, R, R) if mix_on else ()
        self.merge_fin_r = jit(smap(merge_fin_r_local, mesh, (R, S, S, R, R, R, R, R, UX),
                                    (R, R, R, R, (R, R, R) if mix_on else ())))
        self.merge_fin_rt = jit(smap(merge_fin_r_local, mesh, (R, S, S, R, R, R, R, R, UX, (R, R)),
                                     (R, R, R, R, (R, R, R) if mix_on else ())))

        def fused_local(small, sc, allv, capr, layers, grads, fstates, routers, r_grads, r_ms, r_css, ux, *, with_gnorm=False,
                        p2=False, nopp=False):
            """RNK_FUSE: prep_h → upd_fish (усі шари) → merge_fin_r однією програмою (один запуск замість 2 + M;
            та сама математика — ті самі функції по черзі)."""
            nt, nr = self.prep_nt_nr
            small2, lvec, capr2 = prep_core(small, sc, allv, capr, nt, nr)
            outs, pfs, dsfs, gns = [], [], [], []
            for mi_ in range(M):
                mm_, cs_ = fstates[mi_]
                o = upd_local(layers[mi_], grads[mi_], mm_, cs_, small2, sc, jnp.int32(mi_ * E), with_gnorm=with_gnorm, p2=p2,
                              nopp=nopp)
                outs.append(o[:3]); pfs.append(o[3]); dsfs.append(o[4])
                if with_gnorm:
                    gns.append(o[5])
            _fm = P2_ON and _os.environ.get("RNK_FLAGM", "0") == "1"
            if _fm:     # RNK_FLAGM: прапорець cs' == 0 — тим самим all_gather, що й злиття таблиць
                zl0 = jnp.stack([jnp.any(~(o[2]["fish." + k] > 0)) for o in outs for k in ("down", "up")]).any()
                mr, _fall = merge_fin_r_local(small2, pfs, dsfs, routers, r_grads, r_ms, r_css, sc, ux, flag=zl0)
            else:
                mr = merge_fin_r_local(small2, pfs, dsfs, routers, r_grads, r_ms, r_css, sc, ux)
            res = (lvec, capr2, [o[0] for o in outs], [(o[1], o[2]) for o in outs]) + tuple(mr)
            res = res + (gns,) if with_gnorm else res
            if P2_ON:
                # прапорець для наступного кроку: чи є стовпці з cs' == 0 у великих вагах фішок (усі ядра — all_gather)
                if _fm:
                    res = res + (_fall[None],)
                else:
                    zl = jnp.stack([jnp.any(~(o[2]["fish." + k] > 0)) for o in outs for k in ("down", "up")]).any()
                    za = lax.all_gather(zl.astype(jnp.float32)[None], AX, axis=0, tiled=True)
                    res = res + (jnp.max(za)[None],)
            return res
        FO = (S, R, [S] * M, [(S, S)] * M, R, R, R, R, (R, R, R) if mix_on else ())
        FI = (R, R, R, R, [S] * M, [S] * M, [(S, S)] * M, R, R, R, R, UX)
        FOz = (R,) if P2_ON else ()
        self.fused = jit(smap(fused_local, mesh, FI, FO + FOz))
        self.fused_with_gnorm = (jit(smap(functools.partial(fused_local, with_gnorm=True), mesh, FI, FO + ([S] * M,) + FOz))
                                 if can_reuse_gnorm else None)
        self.p2_ok = False      # RNK_P2: дво-прохідна програма — лише коли попередній крок дав усі cs' > 0
        if P2_ON:
            self.fused_p2 = jit(smap(functools.partial(fused_local, p2=True), mesh, FI, FO + FOz))
            self.fused_with_gnorm_p2 = (jit(smap(functools.partial(fused_local, with_gnorm=True, p2=True), mesh, FI,
                                                 FO + ([S] * M,) + FOz)) if can_reuse_gnorm else None)
            if NOPP_ON:     # RNK_NOPP: ще дві програми — без Σp² у записі (кроки, де rel не перераховується)
                self.fused_p2n = jit(smap(functools.partial(fused_local, p2=True, nopp=True), mesh, FI, FO + FOz))
                self.fused_with_gnorm_p2n = (jit(smap(functools.partial(fused_local, with_gnorm=True, p2=True, nopp=True),
                                                      mesh, FI, FO + ([S] * M,) + FOz)) if can_reuse_gnorm else None)

        # RFOPT=1 (02.12): злитий розморожений оптимізатор однією shard_map-програмою:
        # prep_h + upd_fish (RNK_P2/NOPP) + точний шардований TrunkOpt (instinct.update(..., shard_leaves)) +
        # merge_fin_rt; колективи голови/emb_sv (84 МБ) перекриваються під 7.3 мс обчислень фішок!
        # З RHEAD=1 — head лишається шардованим S (без 672 МБ scatter!), повертає _head_c (42 МБ) + злитий ce_inc!
        # З RHYP=1 — get_stefan_lo_opt зливає stefan_lo + opt_fused + ce_inc в ОДИН Hyperop NEFF!
        self._fused_unfrz_cache = {}
        self._stefan_lo_opt_cache = {}
        self.rfopt = bool(
            self.trunk_train and self.trunk_stride == 1 and PREP_HOST
            and _os.environ.get("RFOPT", "0") == "1" and _os.environ.get("RSH", "0") == "1"
        )

        def _make_unfrz_opt_core(rest_sample, with_gnorm=False, p2=False, nopp=False, with_ce_inc=False):
            from .trunk_opt import UPD_KEYS as _TR_UPD_KEYS
            tro = self.trunk_opt(rest_sample)
            sh_ok = st2.shard_ok
            rest_sp = st2.rest_spec(rest_sample)
            if rest_sp == R:
                rest_sp = jax.tree_util.tree_map(lambda _a: R, rest_sample)
            g_sp = jax.tree_util.tree_map(lambda a: S if sh_ok(a) else R, rest_sample)
            ms_sh = jax.eval_shape(tro.init_ms, rest_sample)
            m_sp = {k_: (S if sh_ok(v_) else R) for k_, v_ in ms_sh["m"].items()}
            cs_sp = {k_: R for k_ in ms_sh["cs"]}
            flat_r, td_r = jax.tree_util.tree_flatten_with_path(rest_sample)
            flat_sp = jax.tree_util.tree_leaves(rest_sp)
            sh_leaves = frozenset(instinct.path_str(p_) for p_, v_ in flat_r if sh_ok(v_))
            leaf_names = [instinct.path_str(p_) for p_, _ in flat_r]
            rest_is_sh = {nm: (sp_ == S) for nm, sp_ in zip(leaf_names, flat_sp)}
            remb_on = bool(st2.remb)
            rhead_on = bool(getattr(st2, "rhead", False))
            rhead_full_on = bool(getattr(st2, "rhead_full", False))
            rhead_unified = bool(getattr(st2, "_rhead_unified", False))
            rhead_c_out = bool(rhead_on and not rhead_unified)
            ce_inc_on = bool(
                with_ce_inc and rhead_on and (not rhead_full_on) and getattr(st2, "_ce_inc_f8", False)
                and getattr(st2, "_ce_inc_headc_f8_local", None) is not None
            )
            sv_e_ids = st2._emb_sv_ids if remb_on else None
            rhk_ids = getattr(st2, "head_compact_ids", None)
            need_rh_psum = bool(rhk_ids is not None and not rhead_unified)
            rst_on = bool(getattr(st2, "stefan_mode", 0) > 0)
            rw8_on = (_os.environ.get("RW8", "0") == "1")
            tr_lr_mul = self.trunk_lr_mul
            tr_seed_off = self.trunk_seed_off

            def _rows_local_zero(mat_loc, ids_np, idx_, stripe=False):
                idj = jnp.asarray(ids_np)
                if stripe:
                    own = (idj % W) == idx_
                    lr_ = jnp.where(own, idj // W, 0)
                else:
                    Rs = mat_loc.shape[0]
                    i0 = idx_ * Rs
                    own = (idj >= i0) & (idj < i0 + Rs)
                    lr_ = jnp.where(own, idj - i0, 0)
                return jnp.where(own[:, None], mat_loc[lr_], jnp.zeros((), mat_loc.dtype))

            sh_cs_keys = tuple(k_ for k_ in cs_sp if k_ in sh_leaves)

            def _run_opt(small, sc, allv, capr, layers, grads, fstates, routers, r_grads, r_ms, r_css, ux,
                         rest_p, g_rest, m_tr, cs_tr, ce_args=(), pre_fish=None):
                if pre_fish is not None:
                    small2, lvec, capr2, outs, pfs, dsfs, gns = pre_fish
                else:
                    nt, nr = self.prep_nt_nr
                    small2, lvec, capr2 = prep_core(small, sc, allv, capr, nt, nr)
                    outs, pfs, dsfs, gns = [], [], [], []
                    for mi_ in range(M):
                        mm_, cs_ = fstates[mi_]
                        o = upd_local(layers[mi_], grads[mi_], mm_, cs_, small2, sc, jnp.int32(mi_ * E),
                                      with_gnorm=with_gnorm, p2=p2, nopp=nopp)
                        outs.append(o[:3]); pfs.append(o[3]); dsfs.append(o[4])
                        if with_gnorm:
                            gns.append(o[5])
                lr_tr = sc[0] * jnp.float32(tr_lr_mul)
                lr_t, lr_v, _ = instinct.lr_scalars(lr_tr, tro.icfg)
                s0 = small2["seed_t"] + jnp.int32(tr_seed_off)
                loc = dict(small2, m=m_tr, cs=cs_tr, seed_t=s0)
                for k_ in ("g",) + _TR_UPD_KEYS:
                    if k_ in small2:
                        a_ = small2[k_]
                        loc[k_] = lax.dynamic_slice_in_dim(a_, tro.off, tro.n, axis=a_.ndim - 1)
                idx_ = lax.axis_index(AX)
                r_lvs = jax.tree_util.tree_leaves(rest_p)
                p_loc_lvs = [
                    (lax.dynamic_slice_in_dim(a_, idx_ * (a_.shape[0] // W), a_.shape[0] // W, axis=0)
                     if (nm in sh_leaves and not rest_is_sh[nm]) else a_)
                    for nm, a_ in zip(leaf_names, r_lvs)
                ]
                p_loc = jax.tree_util.tree_unflatten(td_r, p_loc_lvs)
                p2_loc, st_tr = instinct.update(
                    p_loc, g_rest, loc, lr_t, lr_v, tro.icfg, tro.spec, i_off=0,
                    seed_base_t=small2["seed_t"], seed_i_off=tro.off,
                    shard_leaves=sh_leaves, shard_axis=AX, shard_cs_p2=p2,
                )
                p2_lvs = jax.tree_util.tree_leaves(p2_loc)
                # (2a) Один об'єднаний psum для head (RHK/RHEAD) + emb_sv (REMB); при _rhead_unified head береться з h8_loc!
                rh_loc = _rows_local_zero(p2_loc["head"], rhk_ids, idx_) if need_rh_psum else None
                re_loc = _rows_local_zero(p2_loc["emb"], sv_e_ids, idx_, stripe=bool(getattr(st2, "emb_stripe", False))) if remb_on else None
                rows_h = emb_sv2 = None
                if rh_loc is not None and re_loc is not None:
                    n_h = rh_loc.shape[0]
                    both = lax.psum(jnp.concatenate([rh_loc, re_loc], axis=0), AX)
                    rows_h, emb_sv2 = both[:n_h], both[n_h:]
                elif rh_loc is not None:
                    rows_h = lax.psum(rh_loc, AX)
                elif re_loc is not None:
                    emb_sv2 = lax.psum(re_loc, AX)
                # (2b) Один запакований all_gather для решти шардованих матриць (коли RPAG=0)
                ag_idx = [
                    i_ for i_, nm in enumerate(leaf_names)
                    if (nm in sh_leaves and not rest_is_sh[nm]
                        and not (nm == "head" and rhk_ids is not None)
                        and not (nm == "l_head1" and rst_on))
                ]
                ag_out = {}
                if ag_idx:
                    if rw8_on:
                        x8s, invs, x8_sz, inv_sz, shps = [], [], [], [], []
                        for i_ in ag_idx:
                            a_new, a_orig, a_loc = p2_lvs[i_], r_lvs[i_], p_loc_lvs[i_]
                            dl = (a_new.astype(F32) - a_loc.astype(F32)).reshape(a_loc.shape[0], -1)
                            x8, inv = fsp.q8(dl, -1)
                            x8s.append(x8.reshape(-1)); x8_sz.append(x8.size)
                            invs.append(inv.reshape(-1)); inv_sz.append(inv.size)
                            shps.append((a_loc.shape[0], x8.shape[1], a_orig.shape, a_orig.dtype))
                        xg_all = lax.all_gather(jnp.concatenate(x8s, axis=0)[None], AX, axis=0, tiled=True)
                        ig_all = lax.all_gather(jnp.concatenate(invs, axis=0)[None], AX, axis=0, tiled=True)
                        ox = oi = 0
                        for i_, sx_, si_, (rl_, cl_, oshp, odt) in zip(ag_idx, x8_sz, inv_sz, shps):
                            xg = xg_all[:, ox:ox + sx_].reshape(W * rl_, cl_)
                            ig = ig_all[:, oi:oi + si_].reshape(W * rl_, 1)
                            ag_out[i_] = (r_lvs[i_].astype(F32) + (xg.astype(F32) * ig).reshape(oshp)).astype(odt)
                            ox += sx_; oi += si_
                    else:
                        # Прямий per-leaf all_gather по axis=0 (без повільного (1,total) concat + неконтигуальних зрізів!)
                        for i_ in ag_idx:
                            ag_out[i_] = lax.all_gather(p2_lvs[i_], AX, axis=0, tiled=True).astype(r_lvs[i_].dtype)
                r2_lvs = []
                for i_, (nm, a_new, a_orig) in enumerate(zip(leaf_names, p2_lvs, r_lvs)):
                    if nm == "head" and rhk_ids is not None and not rhead_on:
                        r2_lvs.append(a_orig.at[jnp.asarray(rhk_ids)].set(rows_h))
                    elif nm == "l_head1" and rst_on:
                        r2_lvs.append(a_orig)
                    elif i_ in ag_out:
                        r2_lvs.append(ag_out[i_])
                    else:
                        r2_lvs.append(a_new)
                rest2 = jax.tree_util.tree_unflatten(td_r, r2_lvs)
                tr_parts = {k_: st_tr[k_] for k_ in _TR_UPD_KEYS if k_ in st_tr}
                tr_ds = st_tr["seed_t"] - s0
                _zl_parts = [jnp.any(~(o[2]["fish." + k] > 0)) for o in outs for k in ("down", "up")]
                _zl_parts += [jnp.any(~(st_tr["cs"][k_] > 0)) for k_ in sh_cs_keys]
                zl_any = jnp.stack(_zl_parts).any()
                _fm = P2_ON and _os.environ.get("RNK_FLAGM", "0") == "1"
                if _fm:
                    mr, _fall = merge_fin_r_local(
                        small2, pfs, dsfs, routers, r_grads, r_ms, r_css, sc, ux, tr=(tr_parts, tr_ds), flag=zl_any,
                    )
                else:
                    mr = merge_fin_r_local(
                        small2, pfs, dsfs, routers, r_grads, r_ms, r_css, sc, ux, tr=(tr_parts, tr_ds),
                    )
                res = (lvec, capr2, [o[0] for o in outs], [(o[1], o[2]) for o in outs]) + tuple(mr) + (
                    rest2, st_tr["m"], st_tr["cs"],
                )
                if remb_on:
                    res = res + (emb_sv2,)
                if rhead_c_out:
                    res = res + (rows_h,)
                if rhead_full_on:
                    from memarch_jax import tail_nki as _tn_opt
                    m_hd = lax.pmax(jnp.max(jnp.abs(p2_loc["head"])).astype(F32), AX)
                    sw_h = _tn_opt._p2(m_hd, 7)
                    isw_h = (F32(1.0) / sw_h).reshape(1)
                    h8_loc = (p2_loc["head"].astype(F32) * sw_h).astype(_tn_opt.F8E)
                    res = res + (h8_loc, isw_h)
                if ce_inc_on:
                    w8_n, t8_n = st2._ce_inc_headc_f8_local(rows_h, ce_args[0], ce_args[1], ce_args[2])
                    res = res + (w8_n, t8_n)
                if with_gnorm:
                    res = res + (gns,)
                if P2_ON:
                    if _fm:
                        res = res + (_fall[None],)
                    else:
                        za = lax.all_gather(zl_any.astype(jnp.float32)[None], AX, axis=0, tiled=True)
                        res = res + (jnp.max(za)[None],)
                return res

            fo_extra = (
                ((R,) if remb_on else ())
                + ((R,) if rhead_c_out else ())
                + ((S, R) if rhead_full_on else ())
                + ((R, R) if ce_inc_on else ())
                + (([S] * M,) if with_gnorm else ())
                + FOz
            )
            return _run_opt, rest_sp, g_sp, m_sp, cs_sp, ce_inc_on, fo_extra

        def _get_fused_unfrz(rest_sample, with_gnorm=False, p2=False, nopp=False, with_ce_inc=False):
            key = (bool(with_gnorm), bool(p2), bool(nopp), bool(with_ce_inc))
            if key in self._fused_unfrz_cache:
                return self._fused_unfrz_cache[key]
            _run_opt, rest_sp, g_sp, m_sp, cs_sp, ce_inc_on, fo_extra = _make_unfrz_opt_core(
                rest_sample, with_gnorm=with_gnorm, p2=p2, nopp=nopp, with_ce_inc=with_ce_inc,
            )

            def fused_unfrz_local(small, sc, allv, capr, layers, grads, fstates, routers, r_grads, r_ms, r_css, ux,
                                  rest_p, g_rest, m_tr, cs_tr, *ce_args):
                return _run_opt(small, sc, allv, capr, layers, grads, fstates, routers, r_grads, r_ms, r_css, ux,
                                rest_p, g_rest, m_tr, cs_tr, ce_args=ce_args)

            fi_u = FI + (rest_sp, g_sp, m_sp, cs_sp) + ((R, R, R) if ce_inc_on else ())
            fo_u = FO + (rest_sp, m_sp, cs_sp) + fo_extra
            don = (len(fi_u) - 3, len(fi_u) - 2) if ce_inc_on else ()
            fn = jit(smap(fused_unfrz_local, mesh, fi_u, fo_u), donate_argnums=don)
            self._fused_unfrz_cache[key] = fn
            return fn
        self.get_fused_unfrz = _get_fused_unfrz

        def _get_stefan_lo_opt(rest_sample, d_tail_sample=None, with_gnorm=False, p2=False, nopp=False, with_ce_inc=False):
            if os.environ.get("SIM_TRACE") == "1":      # CPU-симуляція: який варіант найбільшого модуля потрібен кроку (лінива компіляція)
                print(f"[sim] stefan_lo_opt variant p2={bool(p2)} nopp={bool(nopp)} ce_inc={bool(with_ce_inc)} gnorm={bool(with_gnorm)}", flush=True)
            """RHYP=1 Hyperop NEFF: stefan_lo (L1+L0+emb_compact) + opt_fused (prep+upd_fish+trunk_opt+merge) + ce_inc
            в ОДНІЙ shard_map-програмі! upd_fish (7.3 мс, 0 колективів) виконується паралельно з emb_compact, а
            градієнти g_la/g_emb/g_norm лишаються у графі без запису/читання HBM."""
            key = (bool(with_gnorm), bool(p2), bool(nopp), bool(with_ce_inc))
            if key in self._stefan_lo_opt_cache:
                return self._stefan_lo_opt_cache[key]
            _run_opt, rest_sp, g_sp, m_sp, cs_sp, ce_inc_on, fo_extra = _make_unfrz_opt_core(
                rest_sample, with_gnorm=with_gnorm, p2=p2, nopp=nopp, with_ce_inc=with_ce_inc,
            )
            sh_ok = st2.shard_ok
            lhead1_sh = bool(_os.environ.get("RSH", "0") == "1" and "l_head1" in rest_sample and sh_ok(rest_sample["l_head1"]))
            pre_red = bool(st2.rhyp and st2._tail_split3)
            upd_lo_fn = st2._make_upd_lo_local(lhead1_sh, dtail_pre_red=pre_red)
            dt_sp = st2._dtail_spec(rest_sample, d_tail_sample)
            g_lb_sp = jax.tree_util.tree_map(lambda a: S if sh_ok(a) else R, rest_sample["light_b"])

            def stefan_lo_opt_local(small, sc, allv, capr, layers, grads, fstates, routers, r_grads, r_ms, r_css, ux,
                                    rest_p, m_tr, cs_tr,
                                    xy, ring_acts, dh, d_tail, dh_tail, past, du3, du2, s_dl, i_dl,
                                    B_lo, C_lo, O_lo, V_lo, g_lb, *ce_args):
                # (0) Fish update (7.3 мс, 0 колективів, не залежить від stefan_lo → перекривається з emb_compact!)
                nt, nr = self.prep_nt_nr
                small2, lvec, capr2 = prep_core(small, sc, allv, capr, nt, nr)
                outs, pfs, dsfs, gns = [], [], [], []
                for mi_ in range(M):
                    mm_, cs_ = fstates[mi_]
                    o = upd_local(layers[mi_], grads[mi_], mm_, cs_, small2, sc, jnp.int32(mi_ * E),
                                  with_gnorm=with_gnorm, p2=p2, nopp=nopp)
                    outs.append(o[:3]); pfs.append(o[3]); dsfs.append(o[4])
                    if with_gnorm:
                        gns.append(o[5])
                # (1) stefan_lo (L1+L0+emb_compact) → g_rest лишається у графі (0 HBM roundtrip!)
                gr_lo, g0_sync, M_sync = upd_lo_fn(
                    rest_p, xy, ring_acts, dh, d_tail, dh_tail, past, du3, du2, s_dl, i_dl, B_lo, C_lo, O_lo, V_lo,
                )
                g_rest = dict(gr_lo, light_b=g_lb)
                # (2) Trunk Instinct + merged psum(head_c + emb_sv) + in-place ce_inc + merge_fin_rt
                res = _run_opt(
                    small, sc, allv, capr, layers, grads, fstates, routers, r_grads, r_ms, r_css, ux,
                    rest_p, g_rest, m_tr, cs_tr, ce_args=ce_args,
                    pre_fish=(small2, lvec, capr2, outs, pfs, dsfs, gns),
                )
                return res + (g0_sync, M_sync)

            lo_in_sp = (S, S, S, dt_sp, S, R, S, S, S, S, R, R, R, R, g_lb_sp)
            fi_lo = FI + (rest_sp, m_sp, cs_sp) + lo_in_sp + ((R, R, R) if ce_inc_on else ())
            fo_lo = FO + (rest_sp, m_sp, cs_sp) + fo_extra + (R, R)
            don = (len(fi_lo) - 3, len(fi_lo) - 2) if ce_inc_on else ()
            fn = jit(smap(stefan_lo_opt_local, mesh, fi_lo, fo_lo), donate_argnums=don)
            self._stefan_lo_opt_cache[key] = fn
            return fn
        self.get_stefan_lo_opt = _get_stefan_lo_opt

    def trunk_opt(self, rest):
        """TrunkOpt над усім rest (стовбур, голова, норми, mix_w…) — ті самі імена/види, що на TPU."""
        if self.tro is None:
            from .trunk_opt import TrunkOpt
            like = jax.tree_util.tree_map(lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype), rest)
            icfg_tr = (dataclasses.replace(self.icfg, gb_acc=max(1, int(round(self.icfg.gb_acc / self.trunk_stride))))
                       if self.trunk_stride >= 2 else self.icfg)
            self.tro = TrunkOpt(like, icfg_tr, self.P0, self.d_model)
            if _os.environ.get("RSH", "0") == "1":
                W_ = self.mesh.devices.size
                self.tro.enable_shard(self.mesh, AX, lambda a: (a.ndim >= 1 and a.shape[0] % W_ == 0
                                                                and a.size >= (1 << 20)))
                self.tro._emb_stripe = bool(getattr(self._step2_ref, "emb_stripe", False)) if hasattr(self, "_step2_ref") else False
                _hc = getattr(self._step2_ref, "head_compact_ids", None) if hasattr(self, "_step2_ref") else None
                if _hc is not None and not getattr(self._step2_ref, "rhead_full", False):
                    self.tro.enable_head_compact(_hc)
            if self.trunk_stride >= 2:
                R_ = P()
                self._tr_attach = jax.jit(smap(TrunkOpt.attach, self.mesh, (R_, R_), R_))
                self._tr_detach = jax.jit(smap(self.tro.detach, self.mesh, (R_,), (R_, R_)))
        return self.tro

    def unfreeze_state(self, rest, ost, ts, dry_steps=0, gear=0):
        """Стан Instinct стовбура → у стан оптимізатора. ts — {m, cs, cols} (TrunkOpt.state_* / пакет / чекпойнт до
        розморожування). dry_steps > 0 — спершу стільки «сухих» кроків (стан без оновлення ваг), потім передача gear
        і справжні кроки; 0 — одразу передача gear і справжні кроки."""
        tro = self.trunk_opt(rest)
        ost = dict(ost)
        ms_dev = tro.put_ms(ts, self.mesh)
        if dry_steps > 0:
            ost["trunk"] = {"m": ms_dev["m"], "cs": ms_dev["cs"], "cols": ts["cols"],
                            "dry_left": int(dry_steps), "gear": int(gear)}
            return ost
        ts = tro.set_gear(ts, gear)
        if self.trunk_stride >= 2:
            # RTS>=2 (detach_skip): ost['small'] лишається ширини P0 для fused_p2n на K-1 заморожених кроках,
            # а cols стовбура приклеюються лише на 1-з-K кроків оновлення стовбура.
            ost["trunk"] = {
                "m": ms_dev["m"],
                "cs": ms_dev["cs"],
                "cols": put({k: np.asarray(v) for k, v in ts["cols"].items()}, self.mesh, P()),
            }
            return ost
        small = {k: np.asarray(v) for k, v in jax.device_get(ost["small"]).items()}
        ost["small"] = put({k: np.asarray(v) for k, v in tro.attach(small, ts["cols"]).items()}, self.mesh, P())
        ost["trunk"] = {"m": ms_dev["m"], "cs": ms_dev["cs"]}
        return ost

    def _trunk_upd(self, rest, g_rest, ost, small, sc):
        """→ (rest', стан стовбура', частини таблиць або None (сухий крок), ds)."""
        tro, ts = self.trunk_opt(rest), ost["trunk"]
        shs = getattr(sc, "addressable_shards", None)
        lr_val = float(np.asarray(shs[0].data if shs else sc, np.float32).reshape(-1)[0])
        lr_tr = put(np.asarray(lr_val * self.trunk_lr_mul, np.float32), self.mesh, P())
        if "dry_left" in ts:
            # сухий крок: справжній instinct.update на справжньому градієнті, ваги не змінюються, таблиці фішок теж
            sm = {k: np.asarray(v) for k, v in jax.device_get(small).items()}
            rest_dry = (self._step2_ref.shard_rest(rest)
                        if (hasattr(self, "_step2_ref") and getattr(self._step2_ref, "emb_stripe", False))
                        else rest)
            ts2 = tro.dry_step(rest_dry, g_rest, {"m": ts["m"], "cs": ts["cs"], "cols": ts["cols"]}, sm, lr_tr)
            left = ts["dry_left"] - 1
            if left > 0:
                return rest, dict(ts2, dry_left=left, gear=ts["gear"]), None, None
            return rest, dict(ts2, _attach_gear=ts["gear"]), None, None
        ms_in = tro.put_ms(ts, self.mesh)
        seed_off = put(np.asarray(self.trunk_seed_off, np.int32), self.mesh, P())
        rest2, ms2_, parts, ds = tro.update(rest, g_rest, ms_in, small, seed_off, lr_tr)
        return rest2, ms2_, parts, ds

    def init_state(self, layers, routers, mix_u=None):
        small = put({k: np.asarray(v) for k, v in self.so.init_small().items()}, self.mesh, P())
        st = {"small": small, "fish": [self.init_fish(fl) for fl in layers],
              "router": [self.init_router({"w": w}) for w in routers]}
        if self.mix_on:
            assert mix_u is not None, "--mix_ctx: потрібна вага mix_u для стану Instinct"
            st["mixu"] = self.init_mixu({"w": mix_u})
        return st

    def host_mean(self, tvec, rvec, avec):
        """Хост: середнє по ядрах склеєного [tvec, rvec, avec] (кожен (W, n), рядок ядра) → (L,) f32 на всіх ядрах.
        Порядок і NaN — як у mean_over_cores (сума рядків / W)."""
        nt, nr = int(tvec.shape[1]), int(rvec.shape[1])
        if self.prep_nt_nr is None:
            self.prep_nt_nr = (nt, nr)
        rows = np.concatenate([np.asarray(tvec, np.float32), np.asarray(rvec, np.float32),
                               np.asarray(avec, np.float32)], 1)
        allv = (rows.astype(np.float64).sum(0) / rows.shape[0]).astype(np.float32)
        self.last_av = rows[:, nt + nr:]          # (W, av_w·M) — з --fish_bal_lr тут і навантаження ядер (лог фішок)
        return put(allv, self.mesh, P())

    def step(self, layers, routers, grads, ost, fb, sc, capr, mix_u, *, reuse_gnorm=False, rest=None):
        """fb — вихід MeshStep2.forward_backward; sc — масив [lr, card] на ядрах; capr — список (1,) по шарах;
        mix_u (d,). → нові layers, routers, стан, lvec (W,4) [loss, …], capr', mix_u'."""
        M, E, NF, qf, qr = self.M, self.E, self.NF, self.qf, self.qr
        if M > 1 and _os.environ.get("RNK_HPF", "0") == "1" and PREP_HOST:
            avec = np.concatenate([np.asarray(a_, np.float32) for a_ in fb["avs"]], 1)   # без програми concat на пристрої
        else:
            avec = jnp.concatenate(fb["avs"], 1) if M > 1 else fb["avs"][0]
        tt_on = self.trunk_train and "trunk" in ost and ("rest" in grads or "stefan_lo_pack" in fb)
        self.new_rest = None
        if PREP_HOST and _os.environ.get("RNK_FUSE", _os.environ.get("RNK", "0")) == "1" and not tt_on:
            if DIAG_ON:
                self._dg_n = getattr(self, "_dg_n", 0) + 1
                _dn = self._dg_n
                _dt = _dn in DIAG_STEPS or (DIAG_EVERY > 0 and _dn % DIAG_EVERY == 0)
                _th = time.perf_counter()
            allv = self.host_mean(fb["tvec"], fb["rvec"], avec)
            if DIAG_ON:
                _th = (time.perf_counter() - _th) * 1e3
            ux = (mix_u, fb["grads"]["mix_u"]) + tuple(ost["mixu"]) if self.mix_on else ()
            if P2_ON and self.p2_ok:
                fn = self.fused_with_gnorm_p2 if reuse_gnorm else self.fused_p2
                if NOPP_ON:
                    # n_step входу цієї програми (масив уже готовий — попередній виклик дочитано через p2_ok)
                    _ns = int(np.asarray(ost["small"]["n_step"].addressable_shards[0].data).reshape(-1)[0])
                    if _ns % self.icfg.rel_every != 0:
                        fn = self.fused_with_gnorm_p2n if reuse_gnorm else self.fused_p2n
            else:
                fn = self.fused_with_gnorm if reuse_gnorm else self.fused
            r_ms = [ost["router"][m][0] for m in range(M)]
            r_css = [ost["router"][m][1] for m in range(M)]
            _args = (ost["small"], sc, allv, capr, list(layers), list(fb["grads"]["layers"]), list(ost["fish"]),
                     list(routers), list(fb["grads"]["routers"]), r_ms, r_css, ux)
            if DIAG_ON and _dt:
                jax.block_until_ready(_args)        # лише на кроках діагностики: час самої програми
                _t0 = time.perf_counter()
            res = fn(*_args)
            if DIAG_ON:
                _nm = ("fused_p2n" if fn in (getattr(self, "fused_p2n", None), getattr(self, "fused_with_gnorm_p2n", None))
                       else "fused_p2" if fn in (getattr(self, "fused_p2", None), getattr(self, "fused_with_gnorm_p2", None))
                       else "fused")
                _msg = "step %d prog=%s p2_ok_in=%s host_mean=%.2fms hpf=%s" % (
                    _dn, _nm, getattr(self, "p2_ok", None), _th, _os.environ.get("RNK_HPF", "0"))
                if _dt:
                    jax.block_until_ready(res)
                    _tp = (time.perf_counter() - _t0) * 1e3
                    _msg += " prog_time=%.2fms sim=%.2fms chip/sim=%.2f" % (_tp, SIM_MS[_nm], _tp / SIM_MS[_nm])
                _diag(_msg)
                if _dn in DIAG_CMP and _nm != "fused":
                    # еталон: стара програма (та сама математика Instinct без RNK_P2) на тих самих входах
                    fref = self.fused_with_gnorm if reuse_gnorm else self.fused
                    jax.block_until_ready(res)
                    _t1 = time.perf_counter()
                    rr = fref(*_args)
                    jax.block_until_ready(rr)
                    _tr = (time.perf_counter() - _t1) * 1e3
                    for li in range(M):
                        st_ = _diag_cmp(res[2][li], rr[2][li], layers[li], res[3][li], rr[3][li])
                        st_ = {k: np.asarray(v).tolist() for k, v in st_.items()}
                        _diag("step %d cmp layer %d vs fused (ref_time=%.2fms, ref chip/sim=%.2f): %s" % (
                            _dn, li, _tr, _tr / SIM_MS["fused"],
                            "; ".join("%s=%s" % (k, ("[eq %.6f maxbitdiff %d upd_rel %.2e cos %.6f]" % tuple(v)) if isinstance(v, list)
                                                    else "%.3e" % v) for k, v in sorted(st_.items()))))
                    _diag("step %d loss new=%s ref=%s" % (_dn, np.asarray(res[0]).reshape(-1)[:1].tolist(),
                                                           np.asarray(rr[0]).reshape(-1)[:1].tolist()))
            lvec, capr2, new_l, new_fs, small, new_r, new_rms, new_rcs, u_out = res[:9]
            ost2 = {"small": small, "fish": list(new_fs), "router": list(zip(new_rms, new_rcs))}
            if "trunk" in ost:
                ost2["trunk"] = ost["trunk"]
            if self.mix_on:
                mix_u = u_out[0]
                ost2["mixu"] = (u_out[1], u_out[2])
            out = list(new_l), list(new_r), ost2, lvec, capr2, mix_u
            if P2_ON:   # один float з ядра 0 (те саме читання, що й lvec у train_step — без нового синхрону кроку)
                self.p2_ok = float(np.asarray(res[-1].addressable_shards[0].data).reshape(-1)[0]) == 0.0
            return out + (list(res[9]),) if reuse_gnorm else out
        use_detach = bool(tt_on and self.trunk_stride >= 2 and "cols" in ost["trunk"] and "dry_left" not in ost["trunk"])
        if tt_on and self.rfopt and not use_detach and "dry_left" not in ost["trunk"]:
            allv = self.host_mean(fb["tvec"], fb["rvec"], avec)
            ux = (mix_u, fb["grads"]["mix_u"]) + tuple(ost["mixu"]) if self.mix_on else ()
            use_p2 = bool(P2_ON and self.p2_ok)
            use_nopp = False
            if use_p2 and NOPP_ON:
                _ns = int(np.asarray(ost["small"]["n_step"].addressable_shards[0].data).reshape(-1)[0])
                use_nopp = (_ns % self.icfg.rel_every != 0)
            st2_r = self._step2_ref
            rest_in = st2_r.shard_rest(rest) if (st2_r.remb or st2_r.rpag or st2_r.rhead) else rest
            tro = self.trunk_opt(rest_in)
            ms_in = tro.put_ms(ost["trunk"], self.mesh)
            r_ms = [ost["router"][m][0] for m in range(M)]
            r_css = [ost["router"][m][1] for m in range(M)]
            ce_ex0 = st2_r._ce_cache.get("ex") if (st2_r.rhead and st2_r.rhyp and getattr(st2_r, "_ce_inc_f8", False)) else None
            use_ce_inc = bool(ce_ex0 is not None and "_ce_nr_w8" in ce_ex0)
            ce_in = (ce_ex0["_ce_nr_w8"], ce_ex0["_ce_nr_t8"], ce_ex0["_ce_nr_isw"]) if use_ce_inc else ()
            slp = fb.get("stefan_lo_pack")
            if slp is not None:
                fn = self.get_stefan_lo_opt(rest_in, d_tail_sample=slp["d_tail"], with_gnorm=reuse_gnorm,
                                            p2=use_p2, nopp=use_nopp, with_ce_inc=use_ce_inc)
                res = fn(
                    ost["small"], sc, allv, capr, list(layers), list(fb["grads"]["layers"]), list(ost["fish"]),
                    list(routers), list(fb["grads"]["routers"]), r_ms, r_css, ux,
                    rest_in, ms_in["m"], ms_in["cs"],
                    slp["xy"], slp["ring_acts"], slp["dh"], slp["d_tail"], slp["dh_tail"], slp["past"],
                    slp["du3"], slp["du2"], slp["s_dl"], slp["i_dl"],
                    slp["B_all"][:2], slp["C_all"][:2], slp["O_all"][:2], slp["V_all"][:2], slp["g_lb"],
                    *ce_in,
                )
                g0_sync, M_sync = res[-2], res[-1]
                res = res[:-2]
                st2_r._stefan_box["past"] = dict(
                    slp["past"], g0=g0_sync, M_metric=M_sync,
                    B_T=slp["B_all"], C_T=slp["C_all"], O_T=slp["O_all"], V_T=slp["V_all"],
                )
            else:
                fn = self.get_fused_unfrz(rest_in, with_gnorm=reuse_gnorm, p2=use_p2, nopp=use_nopp,
                                          with_ce_inc=use_ce_inc)
                res = fn(
                    ost["small"], sc, allv, capr, list(layers), list(fb["grads"]["layers"]), list(ost["fish"]),
                    list(routers), list(fb["grads"]["routers"]), r_ms, r_css, ux,
                    rest_in, grads["rest"], ms_in["m"], ms_in["cs"], *ce_in,
                )
            lvec, capr2, new_l, new_fs, small, new_r, new_rms, new_rcs, u_out, rest2, m_tr2, cs_tr2 = res[:12]
            idx_r = 12
            if st2_r.remb:
                st2_r._set_emb_sv(rest2, res[idx_r])
                idx_r += 1
            if st2_r.rhead and not getattr(st2_r, "_rhead_unified", False):
                st2_r._set_head_c(rest2, res[idx_r])
                idx_r += 1
            if getattr(st2_r, "rhead_full", False):
                st2_r._set_head8_loc(rest2, res[idx_r], res[idx_r + 1])
                idx_r += 2
            if use_ce_inc:
                st2_r._set_ce_nr_cache(rest2, res[idx_r], res[idx_r + 1])
                idx_r += 2
            gns_out = list(res[idx_r]) if reuse_gnorm else None
            if reuse_gnorm:
                idx_r += 1
            if P2_ON:
                self.p2_ok = float(np.asarray(res[-1].addressable_shards[0].data).reshape(-1)[0]) == 0.0
            self.new_rest = rest2
            ost2 = {"small": small, "fish": list(new_fs), "router": list(zip(new_rms, new_rcs)),
                    "trunk": {"m": m_tr2, "cs": cs_tr2}}
            if self.mix_on:
                mix_u = u_out[0]
                ost2["mixu"] = (u_out[1], u_out[2])
            out = list(new_l), list(new_r), ost2, lvec, capr2, mix_u
            return out + (gns_out,) if reuse_gnorm else out
        small_in = ost["small"]
        if use_detach:
            self.trunk_opt(rest)
            small_in = self._tr_attach(small_in, ost["trunk"]["cols"])
        if PREP_HOST:
            allv = self.host_mean(fb["tvec"], fb["rvec"], avec)
            small, lvec, capr2 = self.prep_h(small_in, sc, allv, capr)
        else:
            small, lvec, capr2 = self.prep(small_in, sc, fb["tvec"], fb["rvec"], avec, capr)
        new_l, new_fs, pfs, dsfs = [], [], [], []
        gnorms = []
        update = self.upd_fish_with_gnorm if reuse_gnorm else self.upd_fish
        if P2_ON and self.upd_fish_p2 and _os.environ.get("RP2U", "0") == "1":
            ok = False
            if self._p2u_flag is not None:
                ok = float(np.asarray(self._p2u_flag.addressable_shards[0].data).reshape(-1)[0]) == 0.0
            if ok:
                _np = False
                if NOPP_ON:
                    _ns = int(np.asarray(small_in["n_step"].addressable_shards[0].data).reshape(-1)[0])
                    _np = _ns % self.icfg.rel_every != 0
                update = self.upd_fish_p2.get((bool(reuse_gnorm), _np), update)
        for m in range(M):
            mm, cs = ost["fish"][m]
            p2, m2, c2, pr, ds, *gn = update(layers[m], fb["grads"]["layers"][m], mm, cs, small, sc, np.int32(m * E))
            new_l.append(p2); new_fs.append((m2, c2)); pfs.append(pr); dsfs.append(ds)
            gnorms.extend(gn)
        r_ms = [ost["router"][m][0] for m in range(M)]
        r_css = [ost["router"][m][1] for m in range(M)]
        ux = (mix_u, fb["grads"]["mix_u"]) + tuple(ost["mixu"]) if self.mix_on else ()
        tr_parts, ts2 = None, None
        if tt_on:
            # 25.11 --unfreeze_trunk: крок стовбура тими самими таблицями (prepare цього кроку), стовпці P0..
            self.new_rest, ts2, tr_parts, tr_ds = self._trunk_upd(rest, grads["rest"], ost, small, sc)
        if tr_parts is not None:
            small, new_r, new_rms, new_rcs, u_out = self.merge_fin_rt(
                small, pfs, dsfs, routers, fb["grads"]["routers"], r_ms, r_css, sc, ux, (tr_parts, tr_ds))
        else:
            small, new_r, new_rms, new_rcs, u_out = self.merge_fin_r(
                small, pfs, dsfs, routers, fb["grads"]["routers"], r_ms, r_css, sc, ux)
        new_rs = list(zip(new_rms, new_rcs))
        if P2_ON and self.upd_fish_p2 and _os.environ.get("RP2U", "0") == "1":
            self._p2u_flag = self._zl_flag([c_ for (_, c_) in new_fs])
        if use_detach:
            small, tr_cols2 = self._tr_detach(small)
            ts2 = dict(ts2, cols=tr_cols2)
        ost2 = {"small": small, "fish": new_fs, "router": new_rs}
        if tt_on:
            if "_attach_gear" in ts2:      # кінець сухих кроків: передача, стовпці стовбура — у кінець таблиць
                g_ = ts2.pop("_attach_gear")
                ost2 = self.unfreeze_state(rest, ost2, ts2, 0, g_)
            else:
                ost2["trunk"] = ts2
        elif "trunk" in ost:
            ost2["trunk"] = ost["trunk"]
        if self.mix_on:
            mix_u = u_out[0]
            ost2["mixu"] = (u_out[1], u_out[2])
        out = new_l, new_r, ost2, lvec, capr2, mix_u
        return out + (gnorms,) if reuse_gnorm else out


def make_train_step2(cfg, consts, mesh, icfg, jit=jax.jit, timing=False, on_phase=None, rollback=False, share=None,
                     share_trunk=False, rb=None):
    """train_step(state, batch, timing=None) → (state, metrics). state: rest, layers, routers, opt, tau, step.
    metrics: loss (float — єдине, що хост читає щокроку), а для логів — масиви на ядрах (tvec/rvec/avs/loads/gnorm),
    які читає train_step.logs(metrics) лише коли треба. timing=True — синхрон після кожної фази (час фаз).
    batch['compact_tail_ce'] — результат compact_tail_ce_eligible для цього батча до device_put; типово False.
    share — інший train_step з тими самими фішками/Instinct (варіант відрізняється лише стовбуром/хвостом): блоки
    fish, fish_bwd і весь Instinct беруться звідти (одна компіляція на всі варіанти)."""
    block = MeshStep2(cfg, consts, mesh, jit=jit)
    if share is not None:
        sc = share.block.cfg
        if (getattr(sc, "fish_bwd_bf16", False) == getattr(cfg, "fish_bwd_bf16", False)
                and getattr(sc, "fish_yb_bf16", False) == getattr(cfg, "fish_yb_bf16", False)
                and getattr(sc, "fish_remat", True) == getattr(cfg, "fish_remat", True)
                and getattr(sc, "fish_fast_cumsum", False) == getattr(cfg, "fish_fast_cumsum", False)
                and getattr(sc, "fish_fast_bwd", False) == getattr(cfg, "fish_fast_bwd", False)
                and getattr(sc, "fish_save_ye", False) == getattr(cfg, "fish_save_ye", False)
                and getattr(sc, "fish_local_norm", False) == getattr(cfg, "fish_local_norm", False)
                and getattr(sc, "fish_ddn_x3", False) == getattr(cfg, "fish_ddn_x3", False)
                and getattr(sc, "fish_ddn_x2", False) == getattr(cfg, "fish_ddn_x2", False)
                and getattr(sc, "fish_ddn_x1", False) == getattr(cfg, "fish_ddn_x1", False)
                and getattr(sc, "fish_ddn_f8lo", False) == getattr(cfg, "fish_ddn_f8lo", False)
                and getattr(sc, "fish_nki_dup", False) == getattr(cfg, "fish_nki_dup", False)
                and getattr(sc, "fish_route_hw", False) == getattr(cfg, "fish_route_hw", False)
                and getattr(sc, "fish_pipe_a2a", False) == getattr(cfg, "fish_pipe_a2a", False)
                and getattr(sc, "fish_dnorm_dup", False) == getattr(cfg, "fish_dnorm_dup", False)
                and getattr(sc, "fish_xe_word", False) == getattr(cfg, "fish_xe_word", False)
                and getattr(sc, "fish_in_split", False) == getattr(cfg, "fish_in_split", False)
                and getattr(sc, "fish_y_bf16w", False) == getattr(cfg, "fish_y_bf16w", False)):
            block.fish, block.fish_bwd = share.block.fish, share.block.fish_bwd
            block._fish_p1, block._fish_p2 = share.block._fish_p1, share.block._fish_p2
            block._fish_bwd_p1, block._fish_bwd_p1_tr, block._fish_bwd_p2 = (
                share.block._fish_bwd_p1, share.block._fish_bwd_p1_tr, share.block._fish_bwd_p2,
            )
            block.fish_first = share.block.fish_first
            block.fish_bwd_first = share.block.fish_bwd_first
            if getattr(sc, "fish_reuse_gnorm", False) == getattr(cfg, "fish_reuse_gnorm", False):
                block.fish_bwd_train = share.block.fish_bwd_train
                block.fish_bwd_train_first = share.block.fish_bwd_train_first
        opt = share.opt
        if share_trunk:                                  # синтетичний крок: той самий стовбур (інший лише хвіст)
            block.trunk, block.trunk_h, block.side = share.block.trunk, share.block.trunk_h, share.block.side
            block.keys["trunk"] = share.block.keys.get("trunk")    # порядок статистик стовбура (якщо вже трасовано)
            if share.block._ce_extra is not None and block._ce_extra is not None:
                block._ce_cache = share.block._ce_cache            # спільний кеш _ce_nr_w/t (економія 1.12 ГіБ/ядро!)
                block._ce_lock = share.block._ce_lock
                block._ce_mk_extra = share.block._ce_mk_extra
            if getattr(share.block, "stefan_mode", 0) > 0:
                block.stefan_mode = share.block.stefan_mode
                block.stefan_curv_mode = share.block.stefan_curv_mode
                block._stefan_n_phases = share.block._stefan_n_phases
                block._stefan_fwd = share.block._stefan_fwd
                block._stefan_upd_phase = share.block._stefan_upd_phase
                block._stefan_upd_built = share.block._stefan_upd_built
                block._stefan_split2 = share.block._stefan_split2
                block._stefan_upd_hi_built = share.block._stefan_upd_hi_built
                block._stefan_upd_lo_built = share.block._stefan_upd_lo_built
                block._get_stefan_hi = share.block._get_stefan_hi
                block._get_stefan_lo = share.block._get_stefan_lo
                block._stefan_warm = share.block._stefan_warm
                block._stefan_warm_acts = share.block._stefan_warm_acts
                block._stefan_ev_trunk = share.block._stefan_ev_trunk
                block._stefan_box = share.block._stefan_box
                block.init_stefan_past = share.block.init_stefan_past
                block.remb = share.block.remb
                block.emb_cap = getattr(share.block, "emb_cap", 0)
                block.emb_stripe = getattr(share.block, "emb_stripe", False)
                block.stripe_emb_np = getattr(share.block, "stripe_emb_np", None)
                block.unstripe_emb_np = getattr(share.block, "unstripe_emb_np", None)
                block.rpag = share.block.rpag
                block.rpag_fin = share.block.rpag_fin
                block.rhead = share.block.rhead
                block.rhead_full = share.block.rhead_full
                block.rhyp = share.block.rhyp
                block._rhead_unified = share.block._rhead_unified
                block._h8_in_fish_p1 = share.block._h8_in_fish_p1
                block._fish_p1_h8 = share.block._fish_p1_h8
                block._dhr_in_fish_bwd_p1 = share.block._dhr_in_fish_bwd_p1
                block._fish_bwd_p1_hr = share.block._fish_bwd_p1_hr
                block._fish_bwd_p1_tr_hr = share.block._fish_bwd_p1_tr_hr
                block.rtr_fast = share.block.rtr_fast
                block.rst_ovl = share.block.rst_ovl
                block.rest_spec = share.block.rest_spec
                block.shard_rest = share.block.shard_rest
                block._get_stefan_fwd = share.block._get_stefan_fwd
                block._get_stefan_fwd_ab = share.block._get_stefan_fwd_ab
                block._get_trunk_b_fish_p1 = share.block._get_trunk_b_fish_p1
                block._pack_st_b = share.block._pack_st_b
                block._join_ring_acts = share.block._join_ring_acts
                block._get_stefan_ev = share.block._get_stefan_ev
                block._get_emb_sv = share.block._get_emb_sv
                block._set_emb_sv = share.block._set_emb_sv
                block._get_head_c = share.block._get_head_c
                block._set_head_c = share.block._set_head_c
                block._get_head8_loc = share.block._get_head8_loc
                block._set_head8_loc = share.block._set_head8_loc
                block._head8_loc_cache = getattr(share.block, "_head8_loc_cache", {})
                block._head8_loc_lock = getattr(share.block, "_head8_loc_lock", None)
                block._get_fish_p2_fin = share.block._get_fish_p2_fin
                block._get_fish_p2_tail_fwd = share.block._get_fish_p2_tail_fwd
                block._get_tail_f_bwd_fish_p1 = share.block._get_tail_f_bwd_fish_p1
                block._get_fish_bwd_p2_stefan_hi = share.block._get_fish_bwd_p2_stefan_hi
                block._get_gather_fin = share.block._get_gather_fin
                block._gather_head_fn = share.block._gather_head_fn
    else:
        opt = MeshOpt2(cfg, mesh, icfg, block, jit=jit)
    seen = set()
    if rb is None:
        rb = Rollback(icfg, getattr(icfg, "cards", 1)) if rollback else None
    R = P()

    def reuse_grad_norms(state):
        return (block.fish_bwd_train is not None and opt.upd_fish_with_gnorm is not None
                and "dv" in state["opt"]["small"])

    def train_step(state, batch, timing=timing, split=False, stats=True):
        t_all = time.perf_counter()
        was_rep = False
        if rb is not None:
            if getattr(block, "stefan_mode", 0) > 0 and rb.box is None:
                rb.box = block._stefan_box
            batch, was_rep = rb.pick_batch(batch)
        card = int(batch.get("card", 0))
        tm = Timing() if timing else None
        ph = {}

        def tick(field, t0, val):
            if tm is not None:
                jax.block_until_ready(val)
                dt = time.perf_counter() - t0
                ph[field] = ph.get(field, 0.0) + dt
                if on_phase is not None:
                    on_phase(field, dt, field not in seen)
                seen.add(field)
        capr_f, capr_o, b_row = block.capr_pair(state, syn=bool(batch.get("_syn", False)))
        mix_u = state.get("mix_u")
        if mix_u is None:
            mix_u = block.zeros_mix_u()
        compact_tail_ce = block.tail_compact is not None and batch.get("compact_tail_ce", False)
        reuse_gnorm = reuse_grad_norms(state)
        sc_early = None
        if _os.environ.get("RNK_HPF", "0") == "1":     # RNK_HPF: put [lr, card] до прямого проходу (не в фазі opt)
            sc_early = put(np.asarray([float(np.asarray(batch["lr"])), float(card)], np.float32), mesh, R)
        ts_opt = state["opt"].get("trunk")
        is_dry = bool(block.trunk_train and ts_opt is not None and "dry_left" in ts_opt)
        if block.trunk_stride >= 2:
            do_tr = bool(block.trunk_train and ts_opt is not None
                         and ("dry_left" in ts_opt or (state["step"] % block.trunk_stride == 0)))
        else:
            do_tr = True
        _defer_lo = bool(block.rhyp and opt.rfopt and getattr(block, "_stefan_split2", False)
                         and not is_dry and do_tr and ts_opt is not None and "dry_left" not in ts_opt
                         and block.trunk_stride == 1 and _os.environ.get("RST_DELAY", "0") == "0")
        fb = block.forward_backward(state["rest"], state["layers"], state["routers"], batch["xy"], batch["prep"],
                                    state["tau"], tick=tick, split=split, stats=stats,
                                    compact_tail_ce=compact_tail_ce, capr=capr_f, mix_u=mix_u, reuse_gnorm=reuse_gnorm,
                                    trunk_step=do_tr, trunk_dry=is_dry, defer_stefan_lo=_defer_lo,
                                    ce_big=batch.get("ce_big"))
        t0 = time.perf_counter()
        sc = sc_early if sc_early is not None else put(np.asarray([float(np.asarray(batch["lr"])), float(card)], np.float32), mesh, R)
        opt.last_av = None
        new_l, new_r, ost, lvec, capr2, mix_u2, *gn = opt.step(state["layers"], state["routers"], fb["grads"], state["opt"],
                                                               fb, sc, capr_o, mix_u, reuse_gnorm=reuse_gnorm,
                                                               rest=state["rest"])
        extra_st = {}
        if block.bal:
            rows = [list(r_) for r_ in (state.get("fbias") or block.zeros_fbias())]
            for m in range(block.M):
                rows[m][b_row] = capr2[block.M + m]
            capr2 = list(capr2[:block.M])
            extra_st["fbias"] = rows
        if reuse_gnorm:
            fb["gnorm"] = gn[0]
        # єдиний синхрон кроку: рядок ядра 0 вектора [loss, main-хвіст, light, Σaux] (сесії 11–12: скалярний вихід
        # програми prep на neuron читався як 0.0 — тепер вектор на ядро, плюс складові для звірки з хостом)
        lv = np.asarray(lvec.addressable_shards[0].data, np.float64).reshape(-1)
        loss = float(lv[0])
        if tm is not None:
            jax.block_until_ready((new_l, new_r, ost["small"]))
            ph["opt"] = time.perf_counter() - t0
            if on_phase is not None:
                on_phase("opt", ph["opt"], "opt" not in seen)
            seen.add("opt")
        out = dict(state, layers=new_l, routers=new_r, opt=ost, tau=fb["tau_new"], step=state["step"] + 1,
                   capr=capr2, mix_u=mix_u2, **extra_st)
        if opt.new_rest is not None:                     # --unfreeze_trunk: новий стовбур (на сухих кроках — той самий)
            out["rest"] = opt.new_rest
        metrics = {"loss": loss, "loss_parts": [float(v) for v in lv], "fb": fb, "compact_tail_ce": compact_tail_ce}
        if block.bal and getattr(opt, "last_av", None) is not None:
            metrics["av_rows"] = opt.last_av          # (W, av_w·M) numpy — навантаження ядер КОЖНОГО кроку (лог фішок)
        if rb is not None:
            out, hit = rb.after(state, out, batch, loss, card, state["step"], was_rep)
            if hit:
                block._ce_cache.clear()
                if hasattr(block, "_head_c_cache"):
                    block._head_c_cache.clear()
                if hasattr(block, "_head8_loc_cache"):
                    block._head8_loc_cache.clear()
                if hasattr(block, "_ce_full_step"):
                    block._ce_full_step = None
                if hasattr(block, "_emb_sv_cache"):
                    block._emb_sv_cache.clear()
            metrics["rollback"] = {"hit": hit, "repeat": was_rep, "hits": rb.n_hits}
        if tm is not None:
            metrics["phase_s"] = dict(ph, total=time.perf_counter() - t_all)
        return out, metrics

    def logs(metrics):
        """Хост: loss/terms/stats/норми градієнтів фішок (E,3) з масивів кроку (читання — лише тут)."""
        fb = metrics["fb"]
        loss, terms, stats, sit = block.unpack_logs(np.asarray(fb["tvec"]), np.asarray(fb["rvec"]),
                                                    [np.asarray(a) for a in fb["avs"]], [np.asarray(l) for l in fb["loads"]])
        if block.mix_on:
            stats["mix_u_gnorm"] = float(np.sqrt(np.sum(np.square(np.asarray(fb["grads"]["mix_u"], np.float64)))))
        return dict(loss_host=loss, terms=terms, stats=stats, gnorm_fish=[np.asarray(g) for g in fb["gnorm"]])

    def warm_jobs(state, batch, only=None):
        """{назва блока: виклик на нулях потрібної форми/розкладки} — для паралельної першої компіляції."""
        S_, R_ = P(AX), P()
        W_, N_ = block.W, block.W * cfg.B
        T_, d_ = cfg.T, cfg.d
        z = lambda shape, dt, spec=S_: put_zeros(shape, dt, mesh, spec)
        cd = np.dtype(jax.dtypes.bfloat16) if cfg.dtype == "bf16" else np.float32
        rest, layers, routers, tau = state["rest"], state["layers"], state["routers"], state["tau"]
        xy, prep = batch["xy"], batch["prep"]
        capr_f, capr, _ = block.capr_pair(state)
        mix_u = state.get("mix_u")
        if mix_u is None:
            mix_u = block.zeros_mix_u()
        rest_sh = block.shard_rest(rest) if (block.remb or block.rpag or block.rhead) else rest
        emb_sv0 = block._get_emb_sv(rest_sh) if block.remb else None
        # форми проміжних результатів — eval_shape (без обчислень і без компіляції)
        _st_on = getattr(block, "stefan_mode", 0) > 0
        if _st_on:
            _spast0 = block._stefan_box["past"] if block._stefan_box["past"] is not None else block.init_stefan_past()
            if block.rtr_fast:
                _sfa0, _sfb0 = block._get_stefan_fwd_ab(rest_sh)
                _rhf_a0 = bool(block.rhead_full and not getattr(block, "_h8_in_fish_p1", False))
                _h8_0 = block._get_head8_loc(rest_sh) if _rhf_a0 else None
                _sfa_a0 = (rest_sh, xy, prep, tau, _spast0) + ((emb_sv0,) if block.remb else ()) + ((_h8_0[0],) if _rhf_a0 else ())
                _fa_sh = jax.eval_shape(_sfa0, *_sfa_a0)
                _sta_sh, _sit_sh = _fa_sh[0], _fa_sh[1]
                _sta0 = {
                    k_: (None if v_ is None else (z(v_.shape, v_.dtype, R_) if k_ == "rope_tau_new"
                         else jax.tree_util.tree_map(lambda s_: z(s_.shape, s_.dtype, S_), v_)))
                    for k_, v_ in _sta_sh.items()
                }
                _stb0 = block._pack_st_b(_sta0)
                _sit0 = z(_sit_sh.shape, _sit_sh.dtype, S_)
                _sfb_a0 = (rest_sh, xy, prep, tau, _stb0, _sit0)
                tr_sh = jax.eval_shape(_sfb0, *_sfb_a0)
            else:
                _sfwd0 = block._get_stefan_fwd(rest_sh)
                _sf_a0 = (rest_sh, xy, prep, tau, _spast0) + ((emb_sv0,) if block.remb else ())
                tr_sh = jax.eval_shape(_sfwd0, *_sf_a0)
        else:
            tr_sh = jax.eval_shape(block.trunk, rest, xy, prep, tau)
        h0 = z((N_, T_, d_), cd)
        fwd = block.fish_first if block.fish_first is not None else block.fish
        fwd_args = layers[0], routers[0], h0, xy, capr_f[0]
        fi_sh = jax.eval_shape(fwd, *fwd_args)
        c10, g0 = z(tr_sh[1].shape, tr_sh[1].dtype), z(tr_sh[2].shape, tr_sh[2].dtype)
        on_m0 = z(tr_sh[3].shape, tr_sh[3].dtype) if block.ptr_on else None
        rtn_sh = tr_sh[4] if block.ptr_on else tr_sh[3]
        tvec_sh = tr_sh[5] if block.ptr_on else tr_sh[4]
        rest_tail0 = dict(rest_sh, final=rest["final"]) if (block.rpag or block.rhead) else rest
        ta_sh = (jax.eval_shape(block.tail, rest_tail0, h0, c10, g0, on_m0, tau, rtn_sh, xy, prep, mix_u) if block.ptr_on
                 else jax.eval_shape(block.tail, rest_tail0, h0, c10, g0, tau, rtn_sh, xy, prep, mix_u))
        res0 = tuple(z(s.shape, s.dtype) for s in fi_sh[3])
        rtn0 = put(np.asarray(cfg.rope_tau0, np.float32), mesh, R_)
        sc0 = put(np.asarray([1e-4, 0.0], np.float32), mesh, R_)
        tv0, rv0 = z(tvec_sh.shape, np.float32), z(ta_sh[1].shape, np.float32)
        av0 = z((N_ // cfg.B, block.av_w * opt.M), np.float32)
        if PREP_HOST:
            opt.prep_nt_nr = (int(tv0.shape[1]), int(rv0.shape[1]))
        small = state["opt"]["small"]
        mm, cs = state["opt"]["fish"][0]
        reuse_gnorm = reuse_grad_norms(state)
        update = opt.upd_fish_with_gnorm if reuse_gnorm else opt.upd_fish
        up_sh = jax.eval_shape(update, layers[0], layers[0], mm, cs, small, sc0, np.int32(0))
        rr_sh = jax.eval_shape(opt.upd_router, {"w": routers[0]}, {"w": routers[0]}, *state["opt"]["router"][0], small,
                               np.int32(0), np.int32(0), sc0)
        pf0 = [jax.tree_util.tree_map(lambda s: z(s.shape, s.dtype), up_sh[3])] * opt.M
        dsf0 = [z(up_sh[4].shape, up_sh[4].dtype)] * opt.M
        pr0 = [jax.tree_util.tree_map(lambda s: z(s.shape, s.dtype, R_), rr_sh[3])] * opt.M
        dsr0 = [z(rr_sh[4].shape, rr_sh[4].dtype, R_)] * opt.M
        r_ms0 = [r[0] for r in state["opt"]["router"]]
        r_css0 = [r[1] for r in state["opt"]["router"]]
        ux0 = ((mix_u, z((d_ + block.ptr_nw,), np.float32, R_)) + tuple(state["opt"]["mixu"])) if opt.mix_on else ()
        full_bwd, first_bwd = block.backward_programs(reuse_gnorm)
        bwd = first_bwd if first_bwd is not None else full_bwd
        _tt_warm = bool(block.trunk_train and "trunk" in state["opt"] and block.trunk_stride == 1)
        allv0_h = opt.host_mean(tv0, rv0, av0) if PREP_HOST else None
        jobs = {
            "fish_fwd": lambda: fwd(*fwd_args),
            "tail": (lambda: block.tail(rest_tail0, h0, c10, g0, on_m0, tau, rtn0, xy, prep, mix_u)) if block.ptr_on
                    else (lambda: block.tail(rest_tail0, h0, c10, g0, tau, rtn0, xy, prep, mix_u)),
            "fish_bwd": lambda: bwd(layers[0], routers[0], h0, xy, h0, res0),
            "opt_prep": ((lambda: opt.prep_h(small, sc0, allv0_h, capr)) if PREP_HOST
                         else (lambda: opt.prep(small, sc0, tv0, rv0, av0, capr))),
            "opt_fish": lambda: update(layers[0], layers[0], mm, cs, small, sc0, np.int32(0)),
            "opt_merge_fin_r": lambda: opt.merge_fin_r(small, pf0, dsf0, routers, routers, r_ms0, r_css0, sc0, ux0),
        }
        if getattr(block, "_h8_in_fish_p1", False) and block._fish_p1_h8 is not None:
            _h8_p1_0 = block._get_head8_loc(rest_sh)[0]
            jobs["fish_fwd_p1_h8"] = lambda: block._fish_p1_h8(layers[0], routers[0], h0, xy, capr_f[0], _h8_p1_0)
        if block.rhyp and block._tail_split3 and getattr(block, "_fish_p2", None) is not None and _st_on:
            _p1_sh0 = jax.eval_shape(block._fish_p1, layers[0], routers[0], h0, xy, capr_f[0])
            _rd0, _aux0, _ld0 = _p1_sh0
            _p2tf_fn = block._get_fish_p2_tail_fwd(rest_sh, h0)
            jobs["fish_p2_tail_fwd"] = lambda: _p2tf_fn(
                layers[0], h0, xy, capr_f[0],
                z(_rd0[0].shape, _rd0[0].dtype), z(_rd0[1].shape, _rd0[1].dtype), z(_rd0[3].shape, _rd0[3].dtype),
                z(_aux0.shape, _aux0.dtype), z(_ld0.shape, _ld0.dtype), rest_sh["final"], rest_sh["norm"],
            )
        if getattr(block, "_dhr_in_fish_bwd_p1", False) and block._fish_bwd_p1_tr_hr is not None:
            _d_hr0 = z((W_ * int(cfg.V), d_), np.dtype(jnp.float8_e5m2))
            _p1hr_fn = block._fish_bwd_p1_tr_hr if reuse_gnorm else block._fish_bwd_p1_hr
            jobs["fish_bwd_p1_hr"] = lambda: _p1hr_fn(layers[0], h0, res0, _d_hr0)
        if _st_on and block.rtr_fast:
            jobs["trunk_a"] = lambda: _sfa0(*_sfa_a0)
            jobs["trunk_b"] = lambda: _sfb0(*_sfb_a0)
        elif _st_on:
            jobs["trunk"] = lambda: _sfwd0(*_sf_a0)
        else:
            jobs["trunk"] = lambda: block.trunk(rest, xy, prep, tau)
        if PREP_HOST and _os.environ.get("RNK_FUSE", _os.environ.get("RNK", "0")) == "1" and not _tt_warm:
            # RNK_FUSE: одна програма оптимізатора замість prep_h / upd_fish / merge_fin_r (лише коли стовбур заморожено або RTS>=2)
            fused = opt.fused_with_gnorm if reuse_gnorm else opt.fused
            def _fused_job():
                return fused(small, sc0, allv0_h, capr, list(layers), list(layers), list(state["opt"]["fish"]),
                             list(routers), list(routers), r_ms0, r_css0, ux0)
            for k_ in ("opt_prep", "opt_fish", "opt_merge_fin_r"):
                jobs.pop(k_)
            jobs["opt_fused"] = _fused_job
        elif _tt_warm:
            # 29.11: прогріваємо РЕАЛЬНІ програми розмороженого оптимізатора (dry + live), а не мертвий opt_fused!
            tro = opt.trunk_opt(rest_sh)
            ts_tr = state["opt"]["trunk"]
            ms_tr0 = tro.put_ms(ts_tr, mesh)
            sof_r = getattr(tro, "shard_of", None)
            g_rest0 = jax.tree_util.tree_map(
                lambda a: z(a.shape, np.float32, S_ if (sof_r is not None and sof_r(a) == tro._shd) else R_), rest_sh
            )
            lr_tr0 = put(np.asarray(1e-4 * opt.trunk_lr_mul, np.float32), mesh, R_)
            seed_tr0 = put(np.asarray(opt.trunk_seed_off, np.int32), mesh, R_)
            _use_slo_w = bool(
                _st_on and block.rhyp and opt.rfopt and getattr(block, "_stefan_split2", False)
                and _os.environ.get("RST_DELAY", "0") == "0"
            )
            if "dry_left" in ts_tr:
                sm_h0 = {k_: np.asarray(v_) for k_, v_ in jax.device_get(small).items()}
                sm_ext0 = put({k_: np.asarray(v_) for k_, v_ in tro.attach(sm_h0, ts_tr["cols"]).items()}, mesh, R_)
                rest_dry0 = rest_sh if getattr(block, "emb_stripe", False) else rest
                jobs["trunk_opt_dry"] = lambda: tro._dry(rest_dry0, g_rest0, ms_tr0, sm_ext0, lr_tr0)
                if not opt.rfopt:
                    jobs["opt_prep_ext"] = ((lambda: opt.prep_h(sm_ext0, sc0, allv0_h, capr)) if PREP_HOST
                                            else (lambda: opt.prep(sm_ext0, sc0, tv0, rv0, av0, capr)))
                    jobs["opt_fish_ext"] = lambda: update(layers[0], layers[0], mm, cs, sm_ext0, sc0, np.int32(0))
            else:
                sm_ext0 = small
                jobs.pop("opt_merge_fin_r", None)
                if opt.rfopt:
                    for k_ in ("opt_prep", "opt_fish", "opt_merge_fin_r"):
                        jobs.pop(k_, None)
            if opt.rfopt and not _use_slo_w:
                fu_fn = opt.get_fused_unfrz(rest_sh, with_gnorm=reuse_gnorm, p2=False, nopp=False)
                jobs["opt_fused_unfrz"] = lambda: fu_fn(
                    sm_ext0, sc0, allv0_h, capr, list(layers), list(layers), list(state["opt"]["fish"]),
                    list(routers), list(routers), r_ms0, r_css0, ux0,
                    rest_sh, g_rest0, ms_tr0["m"], ms_tr0["cs"],
                )
            elif not opt.rfopt:
                jobs["trunk_opt_update"] = lambda: tro.update(rest, g_rest0, ms_tr0, sm_ext0, seed_tr0, lr_tr0)
                tu_sh = jax.eval_shape(tro.update, rest, g_rest0, ms_tr0, sm_ext0, seed_tr0, lr_tr0)
                tr_p0 = jax.tree_util.tree_map(lambda s: z(s.shape, s.dtype, R_), tu_sh[2])
                tr_ds0 = z(tu_sh[3].shape, tu_sh[3].dtype, R_)
                jobs["opt_merge_fin_rt"] = lambda: opt.merge_fin_rt(
                    sm_ext0, pf0, dsf0, routers, routers, r_ms0, r_css0, sc0, ux0, (tr_p0, tr_ds0)
                )
        if block.fish_first is not None:
            jobs["fish_fwd_full"] = lambda: block.fish(*fwd_args)
        if first_bwd is not None and block.M > 1:
            if block.fish_first is not None:
                full_res = tuple(z(s.shape, s.dtype) for s in jax.eval_shape(block.fish, *fwd_args)[3])
            else:
                full_res = res0
            jobs["fish_bwd_full"] = lambda: full_bwd(layers[0], routers[0], h0, xy, h0, full_res)
        if block.tail_compact is not None:
            jobs["tail_compact"] = (
                (lambda: block.tail_compact(rest_tail0, h0, c10, g0, on_m0, tau, rtn0, xy, prep, mix_u)) if block.ptr_on
                else (lambda: block.tail_compact(rest_tail0, h0, c10, g0, tau, rtn0, xy, prep, mix_u)))
        if block.rare_big and block._tail_split3 and not getattr(cfg, "remind_only", False):
            def _big_job():
                rx_ = block._ce_extra(rest_tail0) if block._ce_extra is not None else rest_tail0
                pb_ = dict(prep, ce_idx=z((N_, block.rare_big), np.int32))
                return block._get_tail_ce_big(rx_)(block._ce_rest_slice(rx_), h0, c10, g0, *((on_m0,) if block.ptr_on else ()),
                                                   tau, rtn0, xy, pb_, mix_u)
            jobs["tail_ce_big"] = _big_job
        if _st_on:
            if block.rtr_fast:
                _pb0 = jax.tree_util.tree_map(lambda s: z(s.shape, s.dtype), tr_sh[-1])
                racts0 = block._join_ring_acts(_sta0, _pb0)
            else:
                racts0 = jax.tree_util.tree_map(lambda s: z(s.shape, s.dtype), tr_sh[-1])
            dt_sp0 = block._dtail_spec(rest_sh, ta_sh[4]) if hasattr(block, "_dtail_spec") else S_
            if isinstance(dt_sp0, dict):
                dtail0 = jax.tree_util.tree_map(lambda s, sp_: z(s.shape, s.dtype, sp_), ta_sh[4], dt_sp0)
            else:
                dtail0 = jax.tree_util.tree_map(lambda s: z(s.shape, s.dtype), ta_sh[4])
            jobs["stefan_warm_acts"] = lambda: block._stefan_warm_acts(racts0, _spast0)
            if getattr(block, "_stefan_split2", False):
                du0_s = z((N_, T_, d_), cd)
                sc1_s = z((W_, 1, 1), np.float32)
                for _ph in range(block._stefan_n_phases):
                    jobs[f"stefan_upd_hi_p{_ph}"] = (
                        lambda p_=_ph: block._get_stefan_hi(p_, rest_sh)(rest_sh, racts0, h0, h0, _spast0)
                    )
                if not (_tt_warm and _use_slo_w and "dry_left" not in state["opt"]["trunk"]):
                    jobs["stefan_upd_lo"] = lambda: block._get_stefan_lo(rest_sh, dtail0)(
                        rest_sh, xy, racts0, h0, dtail0, h0, _spast0,
                        du0_s, du0_s, sc1_s, sc1_s,
                        _spast0["B_T"][:2], _spast0["C_T"][:2], _spast0["O_T"][:2], _spast0["V_T"][:2],
                    )
                if _tt_warm and _use_slo_w:
                    _glb0 = jax.tree_util.tree_map(
                        lambda a: z(a.shape, np.float32, S_ if block.shard_ok(a) else R_), rest_sh["light_b"]
                    )
                    # 06.12: живий крок просить p2=p2_ok (другий і далі — True) та nopp за n_step; без прогріву ці програми
                    # компілювались посеред навчання (trn_1206_1809: один крок 189.6 с)
                    _slo_vars = [("stefan_lo_opt", False, False)]
                    if P2_ON:
                        _slo_vars.append(("stefan_lo_opt_p2", True, False))
                        if NOPP_ON:
                            _slo_vars.append(("stefan_lo_opt_p2n", True, True))
                    for _sn, _sp2, _snp in _slo_vars:
                        _slo_fn = opt.get_stefan_lo_opt(rest_sh, d_tail_sample=dtail0, with_gnorm=reuse_gnorm, p2=_sp2, nopp=_snp)
                        jobs[_sn] = lambda _slo_fn=_slo_fn: _slo_fn(
                            sm_ext0, sc0, allv0_h, capr, list(layers), list(layers), list(state["opt"]["fish"]),
                            list(routers), list(routers), r_ms0, r_css0, ux0,
                            rest_sh, ms_tr0["m"], ms_tr0["cs"],
                            xy, racts0, h0, dtail0, h0, _spast0, du0_s, du0_s, sc1_s, sc1_s,
                            _spast0["B_T"][:2], _spast0["C_T"][:2], _spast0["O_T"][:2], _spast0["V_T"][:2], _glb0,
                        )
            else:
                for _ph in range(block._stefan_n_phases):
                    jobs[f"stefan_upd_p{_ph}"] = (
                        lambda p_=_ph: block._stefan_upd_phase(p_, rest_sh, xy, racts0, h0, dtail0, h0, _spast0)
                    )
        return {k: v for k, v in jobs.items() if only is None or k in only}

    def warmup(state, batch, parallel=True, emit=None, only=None):
        """Перша компіляція ВСІХ блоків кроку одночасно (кожен у своєму потоці). → ({блок: с}, стінний час, {блок: помилка})."""
        jobs = warm_jobs(state, batch, only)
        times, errs = run_jobs(jobs, parallel, emit)
        seen.update(("trunk", "fish_fwd", "tail", "fish_bwd", "opt"))
        return times, round(max(times.values()) if times else 0.0, 2), errs

    def init_opt(layers, routers, mix_u=None):
        return opt.init_state(layers, routers, mix_u)

    train_step.block, train_step.opt, train_step.init_opt, train_step.warmup, train_step.logs = block, opt, init_opt, warmup, logs
    train_step.warm_jobs = warm_jobs
    train_step.rb = rb
    return train_step


def run_jobs(jobs, parallel=True, emit=None, tag=""):
    """Виконати {назва: виклик} у потоках (neuronx-cc — окремий процес на компіляцію → справді паралельно)."""
    import threading
    times, errs = {}, {}

    def run(name, fn):
        t0 = time.perf_counter()
        if os.environ.get("SIM_TRACE") == "1":      # CPU-симуляція: який блок прогрівається (діагностика зависань)
            print(f"[sim] warm start {tag}{name}", flush=True)
        try:
            res_ = fn()
            jax.block_until_ready(res_)
            del res_
        except Exception as e:  # noqa: BLE001
            errs[name] = f"{type(e).__name__}: {e}"[:600]
        times[name] = round(time.perf_counter() - t0, 2)
        if emit is not None:
            emit(ev="compile", block=(tag + name), s=times[name], parallel=parallel, **({"err": errs[name]} if name in errs else {}))
    if parallel and os.environ.get("WARM_AOT", "0") == "1":
        return _run_jobs_aot(jobs, emit=emit, tag=tag)
    _wp = int(os.environ.get("WARM_PAR", "0") or 0)     # 05.12 страховка сегфолту: ≤N jobs одночасно (0 = як було)
    if parallel and _wp > 0:
        _sem = threading.Semaphore(_wp)
        _run0 = run

        def run(name, fn):  # noqa: F811
            with _sem:
                _run0(name, fn)
    if parallel:
        ths = [threading.Thread(target=run, args=kv, daemon=True) for kv in jobs.items()]
        for t in ths:
            t.start()
        for t in ths:
            t.join()
    else:
        for kv in jobs.items():
            run(*kv)
    return times, errs



_AOT_TL = None
_AOT_LOCK = None


def _install_aot_hook():
    """ExecuteReplicated.__call__: у потоках warm-jobs з прапорцем виконання на пристрої йдуть строго ПО ОДНОМУ
    (глобальний замок + block_until_ready всередині замка). Трасування/компіляція/завантаження NEFF — паралельно."""
    global _AOT_TL, _AOT_LOCK
    if _AOT_TL is not None:
        return _AOT_TL
    import threading
    from jax._src.interpreters import pxla as _px
    _AOT_TL, _AOT_LOCK = threading.local(), threading.Lock()
    _orig = _px.ExecuteReplicated.__call__

    def _call(self, *a, **k):
        if not getattr(_AOT_TL, "on", False):
            return _orig(self, *a, **k)
        with _AOT_LOCK:
            out = _orig(self, *a, **k)
            jax.block_until_ready(out)
            return out
    _px.ExecuteReplicated.__call__ = _call
    return _AOT_TL


def _run_jobs_aot(jobs, emit=None, tag=""):
    """WARM_AOT=1 (05.12; OOM HBM trn_1129_1725, сегфолт trn_1204_2212): компіляція паралельно, виконання по одному,
    виходи кожного job звільняються одразу після нього."""
    import threading
    tl = _install_aot_hook()
    times, errs = {}, {}
    # 05.12 trn_1205_1844: 48 jobs одночасно створювали свої входи на пристрої (замок лише на виконанні) → Tensors 18.9 ГБ/NC
    # + scratchpad → OOM HBM і зависання. Тепер одночасно живуть входи/виходи не більше ніж WARM_AOT_PAR jobs
    # (NEFF уже в кеші neuron_cache з S3, тож компіляція з кешу швидка).
    _sem = threading.Semaphore(max(1, int(os.environ.get("WARM_AOT_PAR", "6") or 6)))

    def run(name, fn):
        with _sem:
            _run_inner(name, fn)

    def _run_inner(name, fn):
        t0 = time.perf_counter()
        tl.on = True
        try:
            res_ = fn()
            jax.block_until_ready(res_)
            del res_
        except Exception as e:  # noqa: BLE001
            errs[name] = f"{type(e).__name__}: {e}"[:600]
        finally:
            tl.on = False
        times[name] = round(time.perf_counter() - t0, 2)
        if emit is not None:
            emit(ev="compile", block=(tag + name), s=times[name], parallel=True, aot=True,
                 **({"err": errs[name]} if name in errs else {}))
    ths = [threading.Thread(target=run, args=kv, daemon=True) for kv in jobs.items()]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    return times, errs
