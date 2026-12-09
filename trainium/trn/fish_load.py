"""25.11: облік експозиції фішок (лог) і EMA ваг фішок + роутера (eval і фінальна модель).

FishLoadLog (лише хост, математика кроку не змінюється)
    Скільки слів (виборів top-k) дістала КОЖНА фішка — за крок і накопичено з початку тренування, окремо по картках
    (вид кроку; остання — синтетика), скільки з них пройшло місткість ядра (kept). Джерело навантаження:
      • з --fish_bal_lr — вектор av кроку (уже їде на хост щокроку в host_mean) → ТОЧНО кожен крок;
      • без нього — масиви loads на кроках зі статистиками (кожен --stats_every, синтетика — завжди) → оцінка:
        середнє виміряних кроків картки × кількість усіх кроків картки (exact=False у події).
    Голодна фішка — накопичена частка < starve_thr × середньої. «Прив'язка до виду» — для кожної фішки
    max_c p(c | фішка) / p(c): 1 — фішка бачить види в тій самій пропорції, що й корпус; K — уся з одного виду.
    Стан (лічильники) пишеться в meta чекпойнта і відновлюється.

FishEMA (--fish_ema β > 0; без прапорця нічого не створюється)
    ema ← a·ema + (1−a)·w кожні K кроків, a = β^K (та сама стала часу 1/(1−β) кроків, що щокрокова EMA).
    Ваги фішок (up/down/norm) — у dtype ema (bf16 зі стохастичним округленням — без зсуву, або f32), роутер — f32.
    Розкладка та сама, що у ваг (фішки — S, роутер — R), окремі програми, без синхрону з хостом."""
import json
import math

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax
from jax.sharding import PartitionSpec as P

F32 = jnp.float32


class FishLoadLog:
    def __init__(self, M, E, cards, n_loc, k, cap_slots, W, starve_thr=0.25):
        self.M, self.E, self.C, self.n_loc, self.k, self.cap, self.W = M, E, cards, n_loc, k, cap_slots, W
        self.thr = float(starve_thr)
        z = lambda: np.zeros((cards, M, E), np.float64)
        self.routed, self.kept = z(), z()                 # Σ по виміряних кроках картки: вибори фішки / пройшли місткість
        self.n_meas = np.zeros((cards,), np.int64)        # виміряних кроків картки
        self.n_all = np.zeros((cards,), np.int64)         # усіх кроків картки (з початку обліку)
        self.n_exact = 0
        self.last = None                                  # (card, routed (M,E), kept (M,E)) останнього виміру

    # ---- облік
    def note_step(self, card):
        self.n_all[int(card)] += 1

    def add(self, card, loads, exact):
        """loads — по шару (W, E): load ядра (частка виборів слів, Σ_e ≤ 1)."""
        c = int(card)
        r = np.zeros((self.M, self.E)); kp = np.zeros((self.M, self.E))
        for m, l in enumerate(loads):
            sel = np.asarray(l, np.float64).reshape(-1, self.E) * (self.n_loc * self.k)   # вибори на ядрі
            r[m] = sel.sum(0)
            kp[m] = np.minimum(sel, self.cap).sum(0)
        self.routed[c] += r
        self.kept[c] += kp
        self.n_meas[c] += 1
        self.n_exact += int(bool(exact))
        self.last = (c, r, kp)

    # ---- звіт
    def totals(self):
        """→ оцінка накопиченого (C, M, E) виборів і пройдених: середнє виміряних кроків картки × усі кроки картки."""
        sc = np.where(self.n_meas > 0, self.n_all / np.maximum(self.n_meas, 1), 0.0)[:, None, None]
        return self.routed * sc, self.kept * sc

    def report(self, top=8):
        tot_r, tot_k = self.totals()
        R, K = tot_r.sum(0), tot_k.sum(0)                 # (M, E)
        out = {"steps": int(self.n_all.sum()), "measured": int(self.n_meas.sum()),
               "exact": bool(self.n_meas.sum() > 0 and self.n_exact == int(self.n_meas.sum())
                             and np.all(self.n_meas == self.n_all)),
               "steps_by_card": self.n_all.tolist(), "measured_by_card": self.n_meas.tolist(), "layers": []}
        for m in range(self.M):
            mu = max(R[m].mean(), 1e-30)
            share = R[m] / mu
            kshare = K[m] / max(K[m].mean(), 1e-30)
            o = np.argsort(share)
            starved = [int(e) for e in o if share[e] < self.thr]
            kept_frac = float(K[m].sum() / max(R[m].sum(), 1e-30))
            lay = {"tok": [int(round(v)) for v in R[m]], "kept": [int(round(v)) for v in K[m]],
                   "share_min": round(float(share.min()), 4), "share_max": round(float(share.max()), 4),
                   "share_cv": round(float(share.std()), 4), "kept_share_min": round(float(kshare.min()), 4),
                   "kept_frac": round(kept_frac, 5), "lowest": [[int(e), round(float(share[e]), 4)] for e in o[:top]],
                   "highest": [[int(e), round(float(share[e]), 4)] for e in o[::-1][:top]],
                   "starved": starved, "starve_thr": self.thr}
            # прив'язка до виду: p(c|e)/p(c) — лише по картках з вимірами
            pc = tot_r[:, m].sum(1)
            if pc.sum() > 0 and (pc > 0).sum() > 1:
                pcn = pc / pc.sum()
                pce = tot_r[:, m] / np.maximum(tot_r[:, m].sum(0, keepdims=True), 1e-30)       # (C, E)
                ratio = np.where(pcn[:, None] > 0, pce / np.maximum(pcn[:, None], 1e-30), 0.0)
                bind = ratio.max(0)
                ob = np.argsort(bind)[::-1]
                lay["kind_bind_max"] = round(float(bind.max()), 3)
                lay["kind_bind_med"] = round(float(np.median(bind)), 3)
                lay["kind_bind_top"] = [[int(e), int(np.argmax(ratio[:, e])), round(float(bind[e]), 3)] for e in ob[:top]]
                # частка фішки в межах кожного виду (min по фішках — голодні на конкретному виді)
                per_c = {}
                for c in range(self.C):
                    if self.n_meas[c] > 0:
                        sh = tot_r[c, m] / max(tot_r[c, m].mean(), 1e-30)
                        per_c[str(c)] = {"min": round(float(sh.min()), 4), "max": round(float(sh.max()), 4),
                                         "argmin": int(np.argmin(sh)), "argmax": int(np.argmax(sh))}
                lay["by_card"] = per_c
            out["layers"].append(lay)
        return out

    def step_stats(self):
        """Скаляри останнього виміру для запису кроку."""
        if self.last is None:
            return {}
        c, r, kp = self.last
        mu = np.maximum(r.mean(1, keepdims=True), 1e-30)
        return {"fish_share_min": float((r / mu).min()), "fish_share_max": float((r / mu).max()),
                "fish_kept": float(kp.sum() / max(r.sum(), 1e-30))}

    # ---- чекпойнт
    def state_dict(self):
        return {"C": self.C, "M": self.M, "E": self.E, "routed": self.routed.tolist(), "kept": self.kept.tolist(),
                "n_meas": self.n_meas.tolist(), "n_all": self.n_all.tolist(), "n_exact": self.n_exact}

    def load_state_dict(self, d):
        if not d or d.get("C") != self.C or d.get("M") != self.M or d.get("E") != self.E:
            return False
        self.routed = np.asarray(d["routed"], np.float64)
        self.kept = np.asarray(d["kept"], np.float64)
        self.n_meas = np.asarray(d["n_meas"], np.int64)
        self.n_all = np.asarray(d["n_all"], np.int64)
        self.n_exact = int(d.get("n_exact", 0))
        return True


def loads_from_av(av_rows, M, E, av_w):
    """(W, av_w·M) рядки av ядер (з --fish_bal_lr) → по шару (W, E) навантаження."""
    a = np.asarray(av_rows, np.float64)
    return [a[:, av_w * m + 3: av_w * m + 3 + E] for m in range(M)]


# ---------------------------------------------------------------------------------------------------------------- EMA
def _hash_u32(x):
    x = x ^ (x >> 16)
    x = x * jnp.uint32(0x7FEB352D)
    x = x ^ (x >> 15)
    x = x * jnp.uint32(0x846CA68B)
    x = x ^ (x >> 16)
    return x


import os as _os
# біти стохастичного округлення bf16-EMA (perf_sim trn2, 2 фішки ядра, одне оновлення): fmul 6.47 мс (зсув ~4e-5 відн.,
# rms як у хешу), hash 24.6 мс (як Instinct: iota + хеш), weyl 27.2 мс (і зсув 5e-4); bf16 без SR 2.86, f32-EMA 4.25 мс
SR_BITS = _os.environ.get("FISH_EMA_SR", "fmul")              # fmul | hash | weyl


def _sr_bf16(x, bits):
    xi = lax.bitcast_convert_type(x, jnp.uint32)
    return lax.bitcast_convert_type((xi + (bits & jnp.uint32(0xFFFF))) & jnp.uint32(0xFFFF0000), F32).astype(jnp.bfloat16)


def ema_local(ema, w, seed, c, a, sr, dt, nch):
    """ema, w — {k: (El, …)} фішок ядра. Шматками рядків (злиті поелементні цикли, без f32-копій тензорів)."""
    out = {}
    for k in sorted(w):
        e_, w_ = ema[k], w[k]
        El = w_.shape[0]
        rows = w_.shape[1] if w_.ndim > 1 else 1
        parts_j = []
        for j in range(El):
            ej, wj = e_[j], w_[j]
            if ej.ndim == 1 or rows < nch:
                cuts = [(0, ej.shape[0])]
            else:
                step = -(-rows // nch)
                cuts = [(s, min(rows, s + step)) for s in range(0, rows, step)]
            pieces = []
            for (s0, s1) in cuts:
                ep, wp = ej[s0:s1].astype(F32), wj[s0:s1].astype(F32)
                v = jnp.float32(a) * ep + jnp.float32(1.0 - a) * wp
                if sr:
                    # індекс елемента в межах фішки + зсув (ядро, фішка) — різні біти для кожного елемента
                    rowsz = int(np.prod(ej.shape[1:])) if ej.ndim > 1 else 1
                    idx = jnp.arange(int(np.prod(ep.shape)), dtype=jnp.uint32).reshape(ep.shape)
                    off = jnp.uint32((s0 * rowsz) % (1 << 32))
                    base = (c * jnp.uint32(El) + jnp.uint32(j)) * jnp.uint32(int(np.prod(ej.shape)) % (1 << 32))
                    if SR_BITS == "fmul" and ej.ndim > 1:
                        # (лише up/down: біти від значень → для однакових значень корельовані; norm (1-D, малий) — хеш)
                        # молодші біти f32-добутку (w·√2·крок-залежна стала) — лише f32-множення + bitcast, без iota
                        kk = (seed.astype(F32) * jnp.float32(0.6180339887) + jnp.float32(1.4142135)) % jnp.float32(1.0)
                        bits = lax.bitcast_convert_type(wp * (jnp.float32(1.7320508) + kk) + ep * jnp.float32(2.2360679),
                                                        jnp.uint32)
                    elif SR_BITS == "weyl":
                        # послідовність Вейля — лише для порівняння (на trn2 не дешевше хешу, зсув більший)
                        bits = ((idx + off + base) * jnp.uint32(0x9E3779B9) + seed * jnp.uint32(0x632BE5AB)) >> 16
                    else:
                        bits = _hash_u32((idx + off + base) ^ (seed * jnp.uint32(0x9E3779B9)))
                    pieces.append(_sr_bf16(v, bits))
                else:
                    pieces.append(v.astype(dt))
            parts_j.append(pieces[0] if len(pieces) == 1 else jnp.concatenate(pieces, 0))
        out[k] = jnp.stack(parts_j)
    return out


class FishEMA:
    """EMA фішок і роутера на ядрах. layers — список шарів {down, up, norm} (S), routers — список (d,E) (R)."""

    def __init__(self, mesh, beta, every=10, dtype="bf16", chunks=8):
        from .meshstep import smap, AX
        self.mesh, self.beta, self.every = mesh, float(beta), max(1, int(every))
        self.a = float(self.beta ** self.every)
        self.dt = jnp.bfloat16 if dtype == "bf16" else F32
        self.dtype_name = dtype
        self.n_upd = 0
        S, R = P(AX), P()
        a, dt, sr = self.a, self.dt, self.dt == jnp.bfloat16
        nch = max(1, int(chunks))

        def upd_local(ema, w, seed):
            return ema_local(ema, w, seed, lax.axis_index(AX).astype(jnp.uint32), a, sr, dt, nch)

        # без donate: фоновий запис чекпойнта (ckpt_trn.Saver) читає знімок старих масивів EMA
        self._upd = jax.jit(smap(upd_local, mesh, (S, S, R), S))
        self._upd_r = jax.jit(smap(lambda e, w: jnp.float32(a) * e + jnp.float32(1.0 - a) * w.astype(F32), mesh, (R, R), R))
        self._cast = jax.jit(smap(lambda w: {k: v.astype(dt) for k, v in w.items()}, mesh, (S,), S))
        self._cast_r = jax.jit(smap(lambda w: w.astype(F32), mesh, (R,), R))
        self._to = jax.jit(smap(lambda e, ref: {k: e[k].astype(ref[k].dtype) for k in e}, mesh, (S, S), S))
        self._to_r = jax.jit(smap(lambda e, ref: e.astype(ref.dtype), mesh, (R, R), R))
        self.layers = self.routers = None

    def init(self, layers, routers):
        self.layers = [self._cast(l) for l in layers]
        self.routers = [self._cast_r(r) for r in routers]
        self.n_upd = 0

    def maybe_update(self, i, layers, routers):
        """i — номер кроку ПІСЛЯ кроку. Оновлення кожні every кроків (у черзі пристрою, без синхрону)."""
        if i % self.every:
            return False
        from .meshstep import put
        sd = put(np.asarray(i & 0xFFFFFFFF, np.uint32), self.mesh, P())
        self.layers = [self._upd(e, w, sd) for e, w in zip(self.layers, layers)]
        self.routers = [self._upd_r(e, w) for e, w in zip(self.routers, routers)]
        self.n_upd += 1
        return True

    def eval_weights(self, layers, routers):
        """Ваги EMA у dtype моделі (для eval тієї самої програми). bf16-EMA з bf16-моделлю — без копії."""
        ls = [e if all(e[k].dtype == layers[m][k].dtype for k in e) else self._to(e, layers[m])
              for m, e in enumerate(self.layers)]
        rs = [self._to_r(e, routers[m]) for m, e in enumerate(self.routers)]
        return ls, rs

    def tree(self):
        return {"layers": self.layers, "routers": self.routers}

    def meta(self):
        return {"beta": self.beta, "every": self.every, "dtype": self.dtype_name, "n_upd": self.n_upd}

    def load(self, tree, meta, put_s, put_r, layers, routers):
        """З чекпойнта (numpy). Невідповідність форм/dtype → False (тоді init з поточних ваг)."""
        try:
            ls = tree["layers"]
            ok = len(ls) == len(layers) and all(
                set(ls[m]) == set(layers[m]) and all(tuple(np.shape(ls[m][k])) == tuple(layers[m][k].shape) for k in ls[m])
                for m in range(len(layers)))
            ok = ok and all(tuple(np.shape(r)) == tuple(routers[m].shape) for m, r in enumerate(tree["routers"]))
            if not ok:
                return False
            self.layers = [self._cast(put_s(l)) for l in ls]
            self.routers = [self._cast_r(put_r(np.asarray(r))) for r in tree["routers"]]
            self.n_upd = int((meta or {}).get("n_upd", 0))
            return True
        except Exception:  # noqa: BLE001
            return False
