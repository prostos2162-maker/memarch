"""Генерація тексту (CPU) з чекпойнта нової моделі memarch (Trainium: заморожений стовбур + MoE-фішки + --mix_ctx).

Математика forward ідентична тренуванню (memarch_jax.model/ce/induct, trn/meshstep2, trn/fishsplit):
  1. Стовбур (заморожений, з пакета старту --init): emb + induct_in + prev_in -> light_a -> anchors/rope_v5 -> light_b.
  2. Шар фішок MoE (з --ckpt): роутер на слово (top-k) -> центрування -> читання з диска (mmap) ЛИШЕ вибраних
     роутером фішок (up/down) -> apply2 -> combine2_out -> out_cap (capr з ckpt).
  3. Хвіст (з пакета старту + mix_u/mix_w з --ckpt): final -> norm -> mix_gate_ctx -> дворівнева голова short_logp + суміш.

Приклади:
  python tools/generate_trn.py --prompt "The history of" --max_new 60
  python tools/generate_trn.py --prompt "def fib(n):" --no_mix
  python tools/generate_trn.py --prompt "Київ — столиця" --no_fish
  python tools/generate_trn.py --eval_dir D:\\ai\\_cpu_t1\\tok --eval_rows 4
"""
import argparse
from collections import OrderedDict
import dataclasses
import json
import os
import sys
import time
import types

os.environ.setdefault("JAX_PLATFORMS", "cpu")
_TMP_DEF = r"D:\ai\memarch\_tmp\gen_trn\tmp"
_CACHE_DEF = r"D:\ai\memarch\_tmp\gen_trn\jax_cache"
os.makedirs(_TMP_DEF, exist_ok=True)
os.makedirs(_CACHE_DEF, exist_ok=True)
os.environ.setdefault("TMP", _TMP_DEF)
os.environ.setdefault("TEMP", _TMP_DEF)
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", _CACHE_DEF)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

DEF_CKPT = r"D:\ai\memarch\_tmp\ckpt_trn_step_42011"
DEF_INIT = r"D:\ai\memarch\_tmp\trn_init39000"
DEF_TOK = r"D:\ai\memarch\tok\qwen36_pruned131k\tokenizer.json"
DEF_INIT_CACHE = r"D:\ai\memarch\_tmp\gen_trn\init_cache"


def _set_priority(mode):
    """Пріоритет процесу на Windows: normal (типово) | below | idle."""
    if os.name != "nt" or mode == "normal":
        return
    import ctypes
    cls = {"idle": 0x40, "below": 0x4000}[mode]
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), cls)


def _resolve_dir(path, cache_dir):
    """Якщо path — s3://..., копіює локально в cache_dir (лише якщо ще не скопійовано)."""
    s = str(path).rstrip("/\\")
    if not s.startswith("s3://"):
        return s
    if os.path.exists(os.path.join(cache_dir, "meta.json")):
        return cache_dir
    from trn import ckpt_trn as ck
    os.makedirs(cache_dir, exist_ok=True)
    ck._run("s3", "cp", "--recursive", s + "/", cache_dir + "/", "--only-show-errors")
    return cache_dir


def _resolve_cmeta(imeta, ckpt_dir, no_fish):
    cpath = os.path.join(ckpt_dir, "meta.json") if ckpt_dir else ""
    if cpath and os.path.exists(cpath):
        return json.load(open(cpath, encoding="utf-8")), True
    if not no_fish:
        return json.load(open(cpath, encoding="utf-8")), True
    head_shape = next((l["shape"] for l in imeta["leaves"] if l["path"] == ["params", "head"]), None)
    size = "small" if (head_shape and int(head_shape[1]) < 2560) else "full"
    return {
        "step": int(imeta.get("step", 0)),
        "variant": "t1f_tail_compact",
        "args": {"variant": "t1f_tail_compact", "mix_ctx": 0, "size": size},
    }, False


# ---------------------------------------------------------------- конфігурація (trn/train_trn.py)

def build_cfg(imeta, cmeta, dtype="bf16", T=0, fish_cap=None,
              ptr_copy=False, ptr_min_dist=6, ptr_all_win=False, ptr_gate_learn=False):
    """Побудова Cfg точно за логікою trn/train_trn.py (variant + main5 + meta['args'])."""
    from memarch_jax import train_tpu
    from trn import bench_trn as bt, bench2, main5

    margs = types.SimpleNamespace(**vars(train_tpu._args([])))
    for k, v in imeta.get("args", {}).items():
        setattr(margs, k, v)
    ca = cmeta.get("args", {})
    eos = int(margs.eos) if margs.eos is not None else train_tpu.EOS_DEFAULT
    variant = cmeta.get("variant") or ca.get("variant") or "t1f_tail_compact"

    extra = dict(rope_read="v4", **main5.cfg_extra())
    extra.update(bench2.VARIANTS[variant])
    extra["rope_doc_eos"] = eos
    size = str(ca.get("size", "full"))
    if size == "small":
        head_shape = next((l["shape"] for l in imeta["leaves"] if l["path"] == ["params", "head"]), None)
        v_sz = int(head_shape[0]) if head_shape else 131328
        sv_sz = int(margs.short_v or (512 if v_sz >= 4096 else v_sz // 8))
        extra.update(V=v_sz, short_v=sv_sz)
    extra.update(
        fish_out_cap=float(ca.get("fish_out_cap", 0.0)),
        fish_out_cap_p=float(ca.get("fish_out_cap_p", 1.0)),
        fish_out_cap_ref=str(ca.get("fish_out_cap_ref", "all")),
        fish_out_cap_beta=float(ca.get("fish_out_cap_beta", 0.98)),
        mix_ctx=bool(ca.get("mix_ctx", 0)),
        row_loop=False,
    )
    if ptr_copy:
        extra.update(
            ptr_copy=True,
            ptr_min_dist=int(ptr_min_dist),
            ptr_all_win=bool(ptr_all_win),
            ptr_gate_learn=bool(ptr_gate_learn),
        )
    if ca.get("fish_no_remat"):
        extra["fish_remat"] = False
    if ca.get("fish_fast_cumsum"):
        extra["fish_fast_cumsum"] = True

    E = int(ca.get("E", 128))
    topk = int(ca.get("topk", 2))
    cap = float(ca.get("cap", 1.0)) if (fish_cap is None or fish_cap < 0) else float(fish_cap)
    cfg = bt.make_cfg(size, 1, T, 1, E, 0, topk, cap, dtype, "block", extra)
    weights = dict(imeta.get("mix") or train_tpu.MIX)
    return cfg, margs, weights, eos


# ---------------------------------------------------------------- ваги + mmap фішок

def _view_dtype(arr, dtype_name):
    if dtype_name == "bfloat16":
        import ml_dtypes
        return arr.view(ml_dtypes.bfloat16)
    return arr


class ExpertStore:
    """Читає ваги вибраних роутером фішок з mmap-файлів на диску з обмеженим LRU-кешем у RAM."""

    def __init__(self, layers_meta, cdt, max_cached=32):
        self.layers = layers_meta
        self.cdt = cdt
        self.max_cached = int(max_cached)
        self.cache = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.bytes_read = 0

    def get(self, m, e):
        import jax.numpy as jnp
        key = (int(m), int(e))
        if self.max_cached > 0 and key in self.cache:
            self.cache.move_to_end(key)
            self.hits += 1
            return self.cache[key]

        lm = self.layers[m]
        up_np = np.ascontiguousarray(lm["up_mmap"][e])
        dn_np = np.ascontiguousarray(lm["down_mmap"][e])
        self.bytes_read += up_np.nbytes + dn_np.nbytes
        up_np = _view_dtype(up_np, lm["up_dtype"])
        dn_np = _view_dtype(dn_np, lm["down_dtype"])
        pair = (jnp.asarray(up_np, dtype=self.cdt), jnp.asarray(dn_np, dtype=self.cdt))
        self.misses += 1

        if self.max_cached > 0:
            self.cache[key] = pair
            while len(self.cache) > self.max_cached:
                self.cache.popitem(last=False)
        return pair

    def clear(self):
        self.cache.clear()

    def close(self):
        self.cache.clear()
        for lm in self.layers:
            for k in ("up_mmap", "down_mmap"):
                mm = lm.pop(k, None)
                if mm is not None and hasattr(mm, "_mmap") and mm._mmap is not None:
                    mm._mmap.close()


def load_weights(init_dir, ckpt_dir, cfg, no_fish=False, tok_path=None, use_ema=False, fbias_out=None):
    """Завантажує стовбур із init_dir, роутери/capr/tau/mix_u/mix_w із ckpt_dir; фішки лишаються mmap на диску."""
    import jax.numpy as jnp
    from memarch_jax import model, induct
    from trn import ckpt_trn as ck

    imeta = json.load(open(os.path.join(init_dir, "meta.json"), encoding="utf-8"))
    cmeta, has_ckpt = _resolve_cmeta(imeta, ckpt_dir, no_fish)

    # Перевірка цілісності потрібних для інференсу файлів (без opt/*)
    if has_ckpt:
        miss = []
        for i, l in enumerate(cmeta["leaves"]):
            p = l["path"]
            if p[0] == "opt":
                continue
            if no_fish and p[0] in ("layers", "routers", "ema"):
                continue
            if p[0] == "ema" and not use_ema:
                continue
            if use_ema and p[0] in ("layers", "routers"):
                continue
            f = os.path.join(ckpt_dir, "arrays", f"{i}.npy")
            if not os.path.exists(f):
                miss.append(f"{i}.npy ({'/'.join(map(str, p))})")
        if miss:
            raise SystemExit(f"Немає {len(miss)} файлів ваг у {ckpt_dir} (завантаження ще триває?): {miss[:4]}")

    cnt = np.load(os.path.join(init_dir, "counts.npy")).astype(np.int64)[:cfg.V]
    cnt = np.pad(cnt, (0, cfg.V - len(cnt)))
    lt = np.load(os.path.join(init_dir, "lock_trust.npy")).astype(np.float32)
    pflags = induct.build_ptr_flags(tok_path, cfg.V, eos=cfg.rope_doc_eos) if (
        getattr(cfg, "ptr_copy", False) and tok_path is not None
    ) else None
    pflags2 = induct.build_ptr_flags2(tok_path, cfg.V, eos=cfg.rope_doc_eos) if (
        getattr(cfg, "ptr_copy", False) and tok_path is not None
    ) else None
    premap, pids_du = induct.build_ptr_remap(tok_path, cfg.V) if (
        getattr(cfg, "ptr_copy", False) and tok_path is not None
    ) else (None, None)
    consts = model.build_consts(cfg, cnt, lt, ptr_flags=pflags, ptr_remap=premap, ptr_ids_du=pids_du, ptr_flags2=pflags2)

    rest_items = []
    tau = None
    for i, l in enumerate(imeta["leaves"]):
        p = l["path"]
        arr = np.load(os.path.join(init_dir, "arrays", f"{i}.npy"))
        arr = _view_dtype(arr, l["dtype"]).reshape(l["shape"])
        if p[0] == "tau":
            tau = jnp.asarray(arr, jnp.float32)
            continue
        if p[0] != "params":
            continue
        x = jnp.asarray(arr)
        if p[1] != "emb" and jnp.issubdtype(x.dtype, jnp.floating):
            x = x.astype(cfg.cdt)
        rest_items.append((tuple(p[1:]), x))
    rest = ck.unflatten(rest_items)

    M = int(getattr(cfg, "fish_moe", 1) or 1)
    capr = [jnp.zeros((1,), jnp.float32) for _ in range(M)]
    routers = [None] * M
    layers_meta = [{} for _ in range(M)]

    n_rest_ckpt = [0]
    if has_ckpt:
        for i, l in enumerate(cmeta["leaves"]):
            p = l["path"]
            if p[0] == "opt":
                continue
            fpath = os.path.join(ckpt_dir, "arrays", f"{i}.npy")
            if p[0] == "ema":                        # 25.11 --use_ema: ваги EMA фішок/роутера з чекпойнта (train_trn --fish_ema)
                if not use_ema:
                    continue
                p = list(p[1:])
            elif use_ema and p[0] in ("layers", "routers"):
                continue
            if p[0] == "fbias":                      # 25.11 --fish_bal_lr: зміщення вибору фішок, рядок 0 (текст)
                if fbias_out is not None and int(p[2]) == 0:
                    fbias_out[int(p[1])] = jnp.asarray(_view_dtype(np.load(fpath), l["dtype"]), jnp.float32).reshape(-1)
                continue
            if p[0] == "rest" and len(p) > 1:        # 29.11: розморожений стовбур — ваги стовбура з чекпойнта, а не з пакета старту
                x = jnp.asarray(_view_dtype(np.load(fpath), l["dtype"])).reshape(l["shape"])
                if p[1] != "emb" and jnp.issubdtype(x.dtype, jnp.floating):
                    x = x.astype(cfg.cdt)
                d_ = rest
                for k_ in p[1:-1]:
                    d_ = d_[int(k_)] if isinstance(d_, list) else d_.setdefault(k_, {})
                if isinstance(d_, list):
                    d_[int(p[-1])] = x
                else:
                    d_[p[-1]] = x
                n_rest_ckpt[0] += 1
                continue
            if p[0] == "tau":
                tau = jnp.asarray(_view_dtype(np.load(fpath), l["dtype"]), jnp.float32).reshape(l["shape"])
            elif p[0] == "capr":
                capr[int(p[1])] = jnp.asarray(_view_dtype(np.load(fpath), l["dtype"]), jnp.float32).reshape(1)
            elif p[0] == "mix_w":
                rest["mix_w"] = jnp.asarray(_view_dtype(np.load(fpath), l["dtype"])).astype(cfg.cdt).reshape(l["shape"])
            elif p[0] == "mix_u":
                rest["mix_u"] = jnp.asarray(_view_dtype(np.load(fpath), l["dtype"])).astype(cfg.cdt).reshape(l["shape"])
            elif p[0] == "routers" and not no_fish:
                routers[int(p[1])] = jnp.asarray(_view_dtype(np.load(fpath), l["dtype"])).astype(cfg.cdt).reshape(l["shape"])
            elif p[0] == "layers" and not no_fish:
                m, key = int(p[1]), str(p[2])
                if key == "norm":
                    arr = _view_dtype(np.load(fpath), l["dtype"]).reshape(l["shape"])
                    layers_meta[m]["norm"] = jnp.asarray(arr, jnp.float32)
                elif key in ("up", "down"):
                    mm = np.load(fpath, mmap_mode="r")
                    layers_meta[m][f"{key}_mmap"] = mm
                    layers_meta[m][f"{key}_dtype"] = l["dtype"]

    if tau is None:
        raise SystemExit("У чекпойнтах відсутній tau")
    print(f"стовбур: {'з чекпойнта (' + str(n_rest_ckpt[0]) + ' тензорів)' if n_rest_ckpt[0] else 'з пакета старту (заморожений)'}", flush=True)
    if cfg.mix_ctx and "mix_u" not in rest:
        rest["mix_u"] = jnp.zeros((cfg.d,), cfg.cdt)
    if cfg.mix_ctx and getattr(cfg, "ptr_copy", False) and getattr(cfg, "ptr_gate_learn", False) and rest["mix_u"].shape[0] == cfg.d:
        rest["mix_u"] = jnp.concatenate([rest["mix_u"], jnp.zeros((7,), cfg.cdt)])   # θ = 0 → довіра 1-грам-замка
    if not no_fish:
        for m in range(M):
            assert routers[m] is not None and "norm" in layers_meta[m]
            assert "up_mmap" in layers_meta[m] and "down_mmap" in layers_meta[m]
    return rest, consts, tau, capr, routers, layers_meta, imeta, cmeta


# ---------------------------------------------------------------- скомпільовані етапи forward

def _os_force_g():
    """GEN_FORCE_G=0.9 — діагностика: ворота mix_ctx = це значення там, де є кандидат (on>0)."""
    import os as _o
    v = _o.environ.get("GEN_FORCE_G")
    return float(v) if v else None


def _make_stage_fns(cfg, consts, no_mix=False, want_diag=False):
    import jax
    import jax.numpy as jnp
    from memarch_jax import model, induct, ce
    from trn import fishsplit as fsp

    F32 = jnp.float32
    BF = jnp.bfloat16
    sc = consts["sc"]
    K, bucket = sc["K"], sc["bucket"]
    sv_ids = jnp.asarray(sc["sv_ids"])
    sv_mask = jnp.asarray(sc["sv_mask"], F32)
    bs = jnp.concatenate([jnp.zeros((K,), F32), jnp.full((1,), sc["prior0"], F32)])
    mix_on = bool(getattr(cfg, "mix_ctx", False))
    ptr_on = bool(getattr(cfg, "ptr_copy", False))
    d = cfg.d

    def trunk_fn(rest, x, prep, tau):
        ts = model.forward_trunk(rest, consts, x, prep, tau, cfg, train=False, remat=False, dist=None)
        share = ts["stats"].get("rope_share", jnp.zeros((), F32))
        if not ptr_on:
            return ts["h"], ts["c1"], ts["g"], share
        return (
            ts["h"], ts["c1"], ts["g"], share,
            ts["on_mix"],
            ts["stats"].get("ptr_frac", jnp.zeros((), F32)),
            ts["stats"].get("ptr_rope_frac", jnp.zeros((), F32)),
        )

    def route_fn(w, h, x, norms, bias=None):
        return fsp.route2(w, h, x, cfg, norms, bias)

    def apply_fn(up, down, xe, gw):
        return fsp.apply2(up, down, xe, gw, cfg.cdt)

    def combine_fn(h, x, buf, slot, capr_m):
        out = fsp.combine2_out(buf.reshape(-1, d), slot)
        out, _, _, _ = fsp.out_cap(out, x, capr_m, cfg)
        return h + out.reshape(h.shape).astype(h.dtype)

    def logp_rows(W, h_rows):
        """h_rows (Q, d) -> log P (Q, V) дворівневої голови (ce._logits: bf16-входи, f32-накопичення)."""
        hb = h_rows.astype(BF)
        Wb = W.astype(BF)
        Wsb = jnp.concatenate([Wb[sv_ids], Wb[bucket:bucket + 1]])
        lps = jax.nn.log_softmax(jnp.dot(hb, Wsb.T, preferred_element_type=F32) + bs, -1)
        lpf = jax.nn.log_softmax(jnp.dot(hb, Wb.T, preferred_element_type=F32) + sv_mask, -1)
        lp = lpf + lps[:, K:K + 1]
        return lp.at[:, sv_ids].set(lps[:, :K])

    def _tail_hn_g(rest, h, c1, g_in, x, prep, tau, on_mix=None):
        ts = dict(
            h=h, lh=None, c1=c1, g=g_in, tau=tau[0], rope_tau_new=tau[1],
            rope_qtau_new=None, h_a=None, s_=None, stats={}, snaps=None,
            _fish_done=(h, jnp.zeros((), F32)), _light_done=jnp.zeros((), F32),
            on_mix=on_mix,
        )
        (hn, _), _, _, (c1_t, g_t), _, _ = model.forward_tail(
            rest, consts, x, prep, ts, cfg, train=False, remat=False, dist=None
        )
        if no_mix:
            g_t = jnp.zeros(g_t.shape, F32)
        elif mix_on and "mix_u" in rest and "on" in prep:
            _on_gate = on_mix if (ptr_on and on_mix is not None) else prep["on"]
            if ptr_on and getattr(cfg, "ptr_gate_learn", False):
                _u, _d = rest["mix_u"], hn.shape[-1]
                g_t = induct.mix_gate_ctx(_on_gate, prep["bk"], rest["mix_w"], hn, _u[:_d], on_lock=prep["on"], ptr_w=rest["mix_w"].astype(jnp.float32)[0] + float(getattr(cfg, "ptr_gate_lr_mul", 30.0)) * _u[_d:].astype(jnp.float32))
            else:
                g_t = induct.mix_gate_ctx(_on_gate, prep["bk"], rest["mix_w"], hn, rest["mix_u"])
            _fg = _os_force_g()
            if _fg is not None:  # ДІАГНОСТИКА: примусово відкриті ворота там, де є кандидат
                g_t = jnp.where(jnp.asarray(_on_gate).reshape(g_t.shape) > 0, jnp.float32(_fg), 0.0).astype(g_t.dtype)
        return hn, c1_t, g_t

    def tail_step_fn(rest, h, c1, g_in, x, prep, tau, pos, on_mix=None):
        hn, c1_t, g_t = _tail_hn_g(rest, h, c1, g_in, x, prep, tau, on_mix)
        lp = logp_rows(rest["head"], hn[0, pos])
        gp = g_t[0, pos].astype(F32)[:, None]
        p = (1.0 - gp) * jnp.exp(lp)
        p = p.at[jnp.arange(pos.shape[0]), c1_t[0, pos]].add(gp[:, 0])
        if want_diag:
            return p, g_t[0, pos], c1_t[0, pos], jnp.argmax(lp, axis=-1), jnp.argmax(p, axis=-1)
        return p, g_t[0, pos], c1_t[0, pos]

    def tail_loss_fn(rest, h, c1, g_in, xy, prep, tau, first128, on_mix=None):
        x, y = xy[:, :-1], xy[:, 1:]
        B, T = x.shape
        if getattr(cfg, "remind_blank", False) and "rem_y" in prep:
            y = jnp.where(prep["rem"] > 0, prep["rem_y"].astype(y.dtype), y)
        hn, c1_t, g_t = _tail_hn_g(rest, h, c1, g_in, x, prep, tau, on_mix)
        logp, st_r = ce.short_logp(
            hn.reshape(B * T, -1), rest["head"], y.reshape(-1), sc, cfg.ce_chunk
        )
        if getattr(cfg, "remind_mask_main", False) and "rem" in prep:
            k0 = int(getattr(cfg, "remind_tok0", 1000))
            row = (prep["rem"] > 0).any(axis=1, keepdims=True)
            keep = 1.0 - ((y >= k0) & (y <= k0 + 576) & row).astype(F32)
            py = jnp.exp(logp.reshape(B, T).astype(F32))
            pm = (1.0 - g_t).astype(F32) * py + g_t.astype(F32) * (c1_t == y).astype(F32)
            main = (-jnp.log(jnp.maximum(pm, 1e-30)) * keep).sum() / (B * T)
        else:
            main = induct.mix_nll(logp.reshape(B, T), c1_t, g_t, y) / (B * T)
        py = jnp.exp(logp.reshape(B, T).astype(F32))
        pm = (1.0 - g_t).astype(F32) * py + g_t.astype(F32) * (c1_t == y).astype(F32)
        mk = first128.astype(F32)
        f128_sum = jnp.sum(-jnp.log(jnp.maximum(pm, 1e-30)) * mk)
        f128_n = jnp.sum(mk)
        anyon = (on_mix if (ptr_on and on_mix is not None) else prep["on"]).any(-1)
        g_ctx = g_t.astype(F32).sum() / jnp.maximum(anyon.sum(), 1).astype(F32)
        return main, f128_sum, f128_n, st_r["rare_drop"], g_ctx

    return (
        jax.jit(trunk_fn),
        jax.jit(route_fn),
        jax.jit(apply_fn),
        jax.jit(combine_fn),
        jax.jit(tail_step_fn),
        jax.jit(tail_loss_fn),
    )


class Runner:
    def __init__(self, ckpt=DEF_CKPT, init=DEF_INIT, dtype="bf16", no_mix=False, no_fish=False,
                 cache_experts=32, fish_cap=None, ptr_copy=False, ptr_min_dist=6, ptr_all_win=False, ptr_gate_learn=False,
                 ptr_diag=False, tok=None, use_ema=False):
        import jax
        import jax.numpy as jnp
        self.jnp = jnp
        self.no_mix = bool(no_mix)
        self.no_fish = bool(no_fish)
        self.ptr_diag = bool(ptr_diag)

        t0 = time.perf_counter()
        init_dir = _resolve_dir(init, DEF_INIT_CACHE)
        imeta = json.load(open(os.path.join(init_dir, "meta.json"), encoding="utf-8"))
        cmeta, _ = _resolve_cmeta(imeta, ckpt, self.no_fish)
        self.cfg, self.margs, self.weights, self.eos = build_cfg(
            imeta, cmeta, dtype=dtype, T=0, fish_cap=fish_cap,
            ptr_copy=ptr_copy, ptr_min_dist=ptr_min_dist, ptr_all_win=ptr_all_win, ptr_gate_learn=ptr_gate_learn,
        )
        tok_path = tok
        if tok_path is None and self.cfg.ptr_copy and self.cfg.V >= 131072 and os.path.exists(DEF_TOK):
            tok_path = DEF_TOK
        self.fbias = {}
        self.use_ema = use_ema
        self.rest, self.consts, self.tau, self.capr, self.routers, layers_meta, _, _ = load_weights(
            init_dir, ckpt, self.cfg, no_fish=self.no_fish, tok_path=tok_path, use_ema=use_ema, fbias_out=self.fbias
        )
        self.M = int(getattr(self.cfg, "fish_moe", 1) or 1)
        self.E = self.cfg.fish_n // self.M
        self.experts = None if self.no_fish else ExpertStore(layers_meta, self.cfg.cdt, max_cached=cache_experts)
        self.trunk_fn, self.route_fn, self.apply_fn, self.combine_fn, self.tail_step_fn, self.tail_loss_fn = (
            _make_stage_fns(self.cfg, self.consts, no_mix=self.no_mix, want_diag=self.ptr_diag)
        )
        self.compiled = {}
        self.step = int(cmeta["step"])

        nb_trunk = sum(x.nbytes for x in jax.tree_util.tree_leaves(self.rest))
        nb_rt = 0 if self.no_fish else sum(r.nbytes for r in self.routers)
        print(
            f"[gen_trn] крок {self.step} (init {imeta.get('src')}, variant={cmeta.get('variant')}); "
            f"стовбур у RAM {(nb_trunk + nb_rt) / 2**30:.2f} GiB; dtype={self.cfg.dtype}; "
            f"E={self.E} topk={self.cfg.fish_topk} cap={self.cfg.fish_cap} "
            f"out_cap={self.cfg.fish_out_cap} capr={[round(float(np.asarray(c)[0]), 4) for c in self.capr]}; "
            f"mix_ctx={self.cfg.mix_ctx} no_mix={self.no_mix} no_fish={self.no_fish} "
            f"ptr_copy={self.cfg.ptr_copy}(d={self.cfg.ptr_min_dist},allw={self.cfg.ptr_all_win}); "
            f"tau={np.asarray(self.tau).round(4).tolist()}; {time.perf_counter() - t0:.1f} с",
            file=sys.stderr, flush=True,
        )

    def _call(self, key, fn, *args):
        tc = 0.0
        if key not in self.compiled:
            t0 = time.perf_counter()
            self.compiled[key] = fn.lower(*args).compile()
            tc = time.perf_counter() - t0
            print(f"[gen_trn] компіляція {key}: {tc:.1f} с", file=sys.stderr, flush=True)
        t0 = time.perf_counter()
        out = self.compiled[key](*args)
        import jax
        jax.block_until_ready(out)
        return out, time.perf_counter() - t0, tc

    def prep_np(self, x_np):
        from memarch_jax import induct
        c, on, bk, src = induct.induct_raw(x_np, self.cfg.V, self.consts["lock_bucket"])
        return dict(
            cand=self.jnp.asarray(c, self.jnp.int32),
            on=self.jnp.asarray(on),
            bk=self.jnp.asarray(bk, self.jnp.int32),
            src=self.jnp.asarray(src, self.jnp.int32),
        )

    def _first128_jnp(self, x_np):
        idx = np.where(x_np == self.eos, np.arange(x_np.shape[1])[None, :], -1)
        last = np.maximum.accumulate(idx, axis=1)
        f128 = ((last >= 0) & (np.arange(x_np.shape[1])[None, :] - last < 128)).astype(np.int8)
        return self.jnp.asarray(f128)

    def _run_trunk_and_fish(self, x_np, pr):
        T = x_np.shape[1]
        x_j = self.jnp.asarray(x_np, self.jnp.int32)
        out_tr, dt_tr, tc_tr = self._call(
            ("trunk", T), self.trunk_fn, self.rest, x_j, pr, self.tau
        )
        if self.cfg.ptr_copy:
            h, c1, g_in, share, on_mix, ptr_f, ptr_rf = out_tr
        else:
            h, c1, g_in, share = out_tr
            on_mix, ptr_f, ptr_rf = None, 0.0, 0.0
        h, fish_info, dt_f, tc_f = self._run_fish_only(h, x_j)
        return h, c1, g_in, share, on_mix, ptr_f, ptr_rf, x_j, dt_tr, dt_f, tc_tr + tc_f, fish_info

    def next_p(self, ids, pad=128):
        """ids -> p (V,), info dict (rope_share, g, c1, active_experts, dt, tc)."""
        n = len(ids)
        T = max(2, n) if pad <= 1 else max(2, -(-n // pad) * pad)
        x_np = np.full((1, T), self.eos, np.int32)
        x_np[0, :n] = ids
        pr = self.prep_np(x_np)
        on_l = np.asarray(pr["on"])[0, n - 1]
        c_l = np.asarray(pr["cand"])[0, n - 1]
        c_lit = int(c_l[int(np.argmax(on_l))]) if on_l.any() else -1
        h, c1, g_in, share, on_mix, ptr_f, ptr_rf, x_j, dt_tr, dt_f, tc1, fish_info = self._run_trunk_and_fish(x_np, pr)
        pos = self.jnp.asarray([n - 1], self.jnp.int32)
        ts_args = (self.rest, h, c1, g_in, x_j, pr, self.tau, pos) + ((on_mix,) if on_mix is not None else ())
        out_st, dt2, tc2 = self._call(("tail_step", T), self.tail_step_fn, *ts_args)
        if self.ptr_diag:
            p, g_val, c1_val, head_t1, mix_t1 = out_st
        else:
            p, g_val, c1_val = out_st
        info = {
            "rope_share": float(np.asarray(share)),
            "g": float(np.asarray(g_val)[0]),
            "c1": int(np.asarray(c1_val)[0]),
            "c_lit": c_lit,
            "ptr_frac": float(np.asarray(ptr_f)),
            "ptr_rope_frac": float(np.asarray(ptr_rf)),
            "dt": dt_tr + dt_f + dt2,
            "dt_trunk": dt_tr,
            "tc": tc1 + tc2,
            **fish_info,
        }
        if self.ptr_diag:
            info["head_top1"] = int(np.asarray(head_t1)[0])
            info["mix_top1"] = int(np.asarray(mix_t1)[0])
        return np.asarray(p, np.float32)[0], info

    def eval_row(self, xy_np, also_compare=False):
        """xy_np (1, T+1) int32 -> dict(loss, first128_sum, first128_n, rare_drop, g_ctx, dt, tc, ...)."""
        xy_np = np.asarray(xy_np, np.int32)
        if xy_np.ndim == 1:
            xy_np = xy_np[None, :]
        x_np = xy_np[:, :-1]
        T = x_np.shape[1]
        pr = self.prep_np(x_np)
        f128 = self._first128_jnp(x_np)
        xy_j = self.jnp.asarray(xy_np, self.jnp.int32)
        if not also_compare:
            h, c1, g_in, share, on_mix, ptr_f, ptr_rf, _, dt_tr, dt_f, tc1, fish_info = self._run_trunk_and_fish(x_np, pr)
            tl_args = (self.rest, h, c1, g_in, xy_j, pr, self.tau, f128) + ((on_mix,) if on_mix is not None else ())
            (main, f128_s, f128_n, rd, g_ctx), dt2, tc2 = self._call(
                ("tail_loss", T), self.tail_loss_fn, *tl_args
            )
            return {
                "loss": float(np.asarray(main)),
                "first128_sum": float(np.asarray(f128_s)),
                "first128_n": float(np.asarray(f128_n)),
                "rare_drop": float(np.asarray(rd)),
                "mix_g_ctx": float(np.asarray(g_ctx)),
                "rope_share": float(np.asarray(share)),
                "ptr_frac": float(np.asarray(ptr_f)),
                "ptr_rope_frac": float(np.asarray(ptr_rf)),
                "dt": dt_tr + dt_f + dt2,
                "dt_trunk": dt_tr,
                "tc": tc1 + tc2,
                **fish_info,
            }

        # Порівняльний режим для eval: один прохід стовбура -> fish, nofish, no_mix
        x_j = self.jnp.asarray(x_np, self.jnp.int32)
        out_tr, dt_tr, tc_tr = self._call(
            ("trunk", T), self.trunk_fn, self.rest, x_j, pr, self.tau
        )
        if self.cfg.ptr_copy:
            h_tr, c1, g_in, share, on_mix, ptr_f, ptr_rf = out_tr
        else:
            h_tr, c1, g_in, share = out_tr
            on_mix, ptr_f, ptr_rf = None, 0.0, 0.0
        om = (on_mix,) if on_mix is not None else ()
        h_fish, fish_info, dt_f, tc_f = self._run_fish_only(h_tr, x_j)
        (main_f, f128_s, f128_n, rd, g_ctx), dt_tf, tc_tf = self._call(
            ("tail_loss", T), self.tail_loss_fn, self.rest, h_fish, c1, g_in, xy_j, pr, self.tau, f128, *om
        )
        (main_nf, f128_nf, _, _, _), dt_tnf, tc_tnf = self._call(
            ("tail_loss", T), self.tail_loss_fn, self.rest, h_tr, c1, g_in, xy_j, pr, self.tau, f128, *om
        )
        if not hasattr(self, "tail_loss_nomix_fn"):
            _, _, _, _, _, self.tail_loss_nomix_fn = _make_stage_fns(
                self.cfg, self.consts, no_mix=True, want_diag=self.ptr_diag
            )
        (main_nm, f128_nm, _, _, _), dt_tnm, tc_tnm = self._call(
            ("tail_loss_nomix", T), self.tail_loss_nomix_fn, self.rest, h_fish, c1, g_in, xy_j, pr, self.tau, f128, *om
        )
        return {
            "loss": float(np.asarray(main_f)),
            "loss_nofish": float(np.asarray(main_nf)),
            "loss_nomix": float(np.asarray(main_nm)),
            "first128_sum": float(np.asarray(f128_s)),
            "first128_sum_nofish": float(np.asarray(f128_nf)),
            "first128_sum_nomix": float(np.asarray(f128_nm)),
            "first128_n": float(np.asarray(f128_n)),
            "rare_drop": float(np.asarray(rd)),
            "mix_g_ctx": float(np.asarray(g_ctx)),
            "rope_share": float(np.asarray(share)),
            "ptr_frac": float(np.asarray(ptr_f)),
            "ptr_rope_frac": float(np.asarray(ptr_rf)),
            "dt": dt_tr + dt_f + dt_tf + dt_tnf + dt_tnm,
            "dt_trunk": dt_tr,
            "tc": tc_tr + tc_f + tc_tf + tc_tnf + tc_tnm,
            **fish_info,
        }

    def _run_fish_only(self, h, x_j):
        T = x_j.shape[1]
        dt_f, tc_f = 0.0, 0.0
        fish_info = {"active": 0, "load_max": 0.0, "cap": 0}
        if self.no_fish:
            return h, fish_info, dt_f, tc_f
        d = self.cfg.d
        for m in range(self.M):
            norm_m = self.experts.layers[m]["norm"]
            (xe, gw, tok, slot, aux, load), dt_r, tc_r = self._call(
                ("route", T), self.route_fn, self.routers[m], h, x_j, norm_m, *((self.fbias[m],) if m in self.fbias else ())
            )
            dt_f += dt_r
            tc_f += tc_r
            gw_np = np.asarray(gw, np.float32)
            active = np.flatnonzero(gw_np.max(axis=1) > 0)
            cap = gw_np.shape[1]
            buf = np.zeros((self.E, cap, d), np.float32)
            for e in active:
                up_e, dn_e = self.experts.get(m, int(e))
                y_e, dt_a, tc_a = self._call(
                    ("apply", cap), self.apply_fn, up_e, dn_e, xe[e], gw[e]
                )
                dt_f += dt_a
                tc_f += tc_a
                buf[e] = np.asarray(y_e, np.float32)
            h, dt_c, tc_c = self._call(
                ("combine", T, cap), self.combine_fn, h, x_j,
                self.jnp.asarray(buf, self.jnp.float32), slot, self.capr[m]
            )
            dt_f += dt_c
            tc_f += tc_c
            ld_np = np.asarray(load, np.float32)
            fish_info = {
                "active": int(len(active)),
                "load_max": float(ld_np.max() * self.E),
                "cap": int(cap),
            }
        return h, fish_info, dt_f, tc_f


# ---------------------------------------------------------------- семплінг і генерація

def sample(p, rng, temp, top_p, ban, prev=None, rep_pen=1.0):
    p = np.asarray(p, np.float64).copy()
    p[ban] = 0.0
    if rep_pen != 1.0 and prev:
        u = np.unique(np.asarray(prev))
        p[u] = p[u] / rep_pen
    if temp <= 0:
        return int(p.argmax())
    lp = np.log(np.maximum(p, 1e-30)) / temp
    p = np.exp(lp - lp.max())
    p /= p.sum()
    if top_p < 1.0:
        o = np.argsort(-p)
        c = np.cumsum(p[o])
        keep = o[:int(np.searchsorted(c, top_p) + 1)]
        q = np.zeros_like(p)
        q[keep] = p[keep]
        p = q / q.sum()
    return int(rng.choice(len(p), p=p))


def _tok_repr(tok, tid):
    if tid is None or tid < 0:
        return "-"
    return repr(tok.decode([int(tid)]))


def generate(R, tok, o):
    text = o.prompt if o.prompt_file is None else open(o.prompt_file, encoding="utf-8").read()
    ids = ([R.eos] if not o.no_bos else []) + tok.encode(text).ids
    V = R.cfg.V
    ban = np.zeros(V, bool)
    ban[tok.get_vocab_size():] = True
    ban[R.consts["sc"]["bucket"]] = True
    rng = np.random.default_rng(o.seed)
    gen, shown = [], ""
    times, tr_times, tcs, act_counts, gs = [], [], 0.0, [], []
    print(
        f"[gen_trn] промпт {len(ids)} токенів, temp={o.temp}, top_p={o.top_p}, "
        f"no_mix={R.no_mix}, no_fish={R.no_fish}, ptr_copy={R.cfg.ptr_copy}",
        file=sys.stderr, flush=True,
    )
    sys.stdout.write(text)
    sys.stdout.flush()
    t_all = time.perf_counter()
    for step_i in range(o.max_new):
        ctx = (ids + gen)[-o.ctx:]
        p, info = R.next_p(ctx, pad=o.pad)
        tcs += info["tc"]
        if info["tc"] == 0:
            times.append(info["dt"])
            tr_times.append(info["dt_trunk"])
        act_counts.append(info["active"])
        gs.append(info["g"])
        t = sample(p, rng, o.temp, o.top_p, ban, gen[-64:], o.rep_pen)
        if getattr(o, "ptr_diag", False):
            ht = _tok_repr(tok, info.get("head_top1", -1))
            mt = _tok_repr(tok, info.get("mix_top1", -1))
            print(
                f"[ptr #{step_i}] lit={_tok_repr(tok, info['c_lit'])} c1={_tok_repr(tok, info['c1'])} "
                f"ptr={info['ptr_frac']:.2f} rope={info['ptr_rope_frac']:.2f} g={info['g']:.3f} "
                f"head={ht} mix={mt} out={_tok_repr(tok, t)} trunk={info['dt_trunk'] * 1000:.0f}мс",
                file=sys.stderr, flush=True,
            )
        if t == R.eos and not o.ignore_eos:
            break
        gen.append(t)
        s = tok.decode(gen)
        if not s.endswith("\ufffd"):
            sys.stdout.write(s[len(shown):])
            sys.stdout.flush()
            shown = s
    s = tok.decode(gen)
    sys.stdout.write(s[len(shown):] + "\n")
    sys.stdout.flush()
    tot = time.perf_counter() - t_all
    ms = np.mean(times) if times else float("nan")
    tr_ms = np.mean(tr_times) if tr_times else float("nan")
    ex_msg = ""
    if R.experts is not None:
        ex_msg = (
            f"; активні фішки/крок {np.mean(act_counts):.1f}/{R.E}, "
            f"кеш hits/misses {R.experts.hits}/{R.experts.misses} "
            f"({R.experts.bytes_read / 2**30:.2f} GiB з mmap)"
        )
    print(
        f"[gen_trn] {len(gen)} нових токенів за {tot:.1f} с (компіляція {tcs:.1f} с); "
        f"{1 / ms if times else float('nan'):.2f} ток/с ({ms * 1000:.0f} мс/ток, trunk {tr_ms * 1000:.0f} мс), "
        f"сер. g={np.mean(gs) if gs else 0:.3f}{ex_msg}",
        file=sys.stderr, flush=True,
    )
    return gen


def run_eval(R, data_root, eval_sets, rows_per_set, seed=None, compare=False):
    """Оцінка NLL на held-out або локальному корпусі (формат trn/train_trn.py)."""
    from memarch_jax import data, train_tpu
    eval_cache = os.path.join(r"D:\ai\memarch\_tmp\gen_trn", "eval_cache")
    os.makedirs(eval_cache, exist_ok=True)
    ho = train_tpu.Heldout(data, R.margs.heldout_tok, eval_cache)
    ho.eos = R.eos
    for s in R.weights:
        ho.last[s] = data._ls(data_root, s)[-1]
    sd = R.margs.seed if seed is None else int(seed)
    results = {}
    for nm in eval_sets:
        if nm == "eos":
            w = dict(R.weights)
            ec = data.Corpus(w, root=data_root, seq=R.cfg.T, seed=20_000 + sd, rank=0, world=1, cache=eval_cache, eos=R.eos)
            ec.bos_frac = 1.0
        else:
            w = train_tpu.EVAL_SETS[nm] or R.weights
            w = {k: v for k, v in w.items() if k in R.weights}
            ec = data.Corpus(w, root=data_root, seq=R.cfg.T, seed=10_000 + sd, rank=0, world=1, cache=eval_cache, eos=R.eos)
        for src in ec.sources:
            src.names = [ho.last[src.src]]
            src._order()
        vals, vals_nf, vals_nm, f_s, f_snf, f_n = [], [], [], 0.0, 0.0, 0.0
        for r_i in range(rows_per_set):
            xy = ec.batch(1)
            res = R.eval_row(xy, also_compare=compare)
            vals.append(res["loss"])
            f_s += res["first128_sum"]
            f_n += res["first128_n"]
            if compare:
                vals_nf.append(res["loss_nofish"])
                vals_nm.append(res["loss_nomix"])
                f_snf += res["first128_sum_nofish"]
                print(
                    f"[eval] {nm} row {r_i}: loss={res['loss']:.5f}, nofish={res['loss_nofish']:.5f} "
                    f"(gain={res['loss_nofish'] - res['loss']:+.5f}), nomix={res['loss_nomix']:.5f}, "
                    f"g_ctx={res['mix_g_ctx']:.4f}, active={res['active']}/{R.E}, "
                    f"dt={res['dt']:.1f}s (compile {res['tc']:.1f}s)",
                    flush=True,
                )
            else:
                print(
                    f"[eval] {nm} row {r_i}: loss={res['loss']:.5f}, g_ctx={res['mix_g_ctx']:.4f}, "
                    f"rare_drop={res['rare_drop']:.5f}, active={res['active']}/{R.E}, "
                    f"dt={res['dt']:.1f}s (compile {res['tc']:.1f}s)",
                    flush=True,
                )
        results[nm] = {
            "loss": float(np.mean(vals)),
            "first128": f_s / max(f_n, 1.0),
            "rows": rows_per_set,
        }
        if compare:
            results[nm]["loss_nofish"] = float(np.mean(vals_nf))
            results[nm]["loss_nomix"] = float(np.mean(vals_nm))
            results[nm]["fish_gain"] = results[nm]["loss_nofish"] - results[nm]["loss"]
            results[nm]["first128_nofish"] = f_snf / max(f_n, 1.0)
            print(
                f"[eval] SUMMARY {nm}: loss={results[nm]['loss']:.5f}, nofish={results[nm]['loss_nofish']:.5f} "
                f"(fish_gain={results[nm]['fish_gain']:+.5f}), nomix={results[nm]['loss_nomix']:.5f}, "
                f"first128={results[nm]['first128']:.5f} (nofish={results[nm]['first128_nofish']:.5f})",
                flush=True,
            )
        else:
            print(f"[eval] SUMMARY {nm}: loss={results[nm]['loss']:.5f}, first128={results[nm]['first128']:.5f}", flush=True)
    return results


def main(argv=None):
    ap = argparse.ArgumentParser(description="Генерація тексту memarch Trainium (CPU + mmap фішки)")
    ap.add_argument("--ckpt", default=DEF_CKPT, help="тека чекпойнта фішок/роутера (meta.json + arrays/)")
    ap.add_argument("--init", default=DEF_INIT, help="пакет старту стовбура (тека або s3://...)")
    ap.add_argument("--tok", default=DEF_TOK)
    ap.add_argument("--prompt", default="The history of the Roman Empire")
    ap.add_argument("--prompt_file", default=None)
    ap.add_argument("--max_new", type=int, default=64)
    ap.add_argument("--temp", type=float, default=0.8, help="0 — жадібно")
    ap.add_argument("--top_p", type=float, default=0.9)
    ap.add_argument("--rep_pen", type=float, default=1.0)
    ap.add_argument("--no_mix", action="store_true", help="вимкнути суміш induct (--mix_ctx) — діагностика копіювання")
    ap.add_argument("--no_fish", action="store_true", help="вимкнути шар фішок MoE — порівняння зі стовбуром")
    ap.add_argument("--ptr_gate_learn", action="store_true", help="як у train_trn: mix_u = [u, 7 навчених логітів довіри вказівника]")
    ap.add_argument("--ptr_copy", action="store_true", help="брати кандидата на переписування з уваги/троса")
    ap.add_argument("--ptr_min_dist", type=int, default=6, help="мін. відстань t-j для віконного вказівника")
    ap.add_argument("--ptr_all_win", action="store_true", help="агрегувати віконних кандидатів з усіх віконних шарів")
    ap.add_argument("--ptr_diag", action="store_true", help="друкувати кандидата c_lit/c1, гейт g і top-1 голови на крок")
    ap.add_argument("--use_ema", action="store_true", help="25.11: фішки й роутер з EMA чекпойнта (train_trn --fish_ema)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--pad", type=int, default=128, help="вирівнювання довжини контексту (1 — без паддінгу)")
    ap.add_argument("--no_bos", action="store_true")
    ap.add_argument("--ignore_eos", action="store_true")
    ap.add_argument("--dtype", default="bf16", choices=("bf16", "f32"))
    ap.add_argument("--prio", default="normal", choices=("normal", "below", "idle"))
    ap.add_argument("--cache_experts", type=int, default=32, help="LRU-кеш фішок у RAM (0 — щоразу читати з mmap)")
    ap.add_argument("--fish_cap", type=float, default=-1.0, help=">=0 — перевизначити capacity factor фішок")
    ap.add_argument("--eval_dir", default=None, help="тека корпусу для оцінки loss (напр. D:\\ai\\_cpu_t1\\tok)")
    ap.add_argument("--eval_sets", default="mix", help="через кому: mix,code,uk,eos")
    ap.add_argument("--eval_rows", type=int, default=4)
    ap.add_argument("--eval_compare", action="store_true", help="рахувати одночасно fish, --no_fish та --no_mix зі спільним стовбуром")
    o = ap.parse_args(argv)
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
    _set_priority(o.prio)
    R = Runner(
        ckpt=o.ckpt, init=o.init, dtype=o.dtype, no_mix=o.no_mix, no_fish=o.no_fish,
        cache_experts=o.cache_experts, fish_cap=None if o.fish_cap < 0 else o.fish_cap,
        ptr_copy=o.ptr_copy, ptr_min_dist=o.ptr_min_dist, ptr_all_win=o.ptr_all_win,
        ptr_gate_learn=o.ptr_gate_learn,
        ptr_diag=o.ptr_diag, tok=(o.tok if o.tok and os.path.exists(o.tok) else None), use_ema=o.use_ema,
    )
    if o.eval_dir is not None:
        sets = [s.strip() for s in o.eval_sets.split(",") if s.strip()]
        run_eval(R, o.eval_dir, sets, o.eval_rows, seed=o.seed, compare=o.eval_compare)
        return
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(o.tok)
    generate(R, tok, o)


if __name__ == "__main__":
    main()
