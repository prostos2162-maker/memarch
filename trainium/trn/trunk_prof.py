"""Чому стовбур повільний (сесія 6: 5.2 с на 8192 слова ≈ 2% піку ядра): час стовбура ПО ЧАСТИНАХ на повному розмірі.

Кожен вимір — окремий процес на своєму ядрі (паралельно, 192 vCPU хоста): компілює свою частину і міряє 5 прогонів.
 A) наростаючі зрізи справжнього стовбура (ті самі дані й ваги) — різниця сусідніх = час частини:
      emb → light_a → anchors (здивування+квантиль+якорі) → rope1 (блок із тросом) → light_b → full
 B) варіанти троса на зрізі rope1: читання dense, маршрут hier, шматок 1024 / 4096 запитів замість 256
 C) окремі цеглини на випадкових даних: увага (блокова r=2 / r=1 / щільна), FFN легкого блока, здивування
    (l_head1 131328×128), квантиль (top_k), вибірка рядків таблиці слів, top_k якорів
Для кожного — оцінка корисних FLOP і частка піку ядра (137.6 TFLOP/с, сесія 3).

Запуск: python -m trn.trunk_prof --log /data/log/trunk_prof.jsonl [--size full] [--par 20] [--timeout 700]
Один вимір: python -m trn.trunk_prof --one A:rope1"""
import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PEAK = 137.6e12
LOG = None

A_STOPS = ["emb", "light_a", "anchors", "rope1", "light_b", "full"]
# Варіанти блока з тросом. "_env" — змінні середовища процесу виміру. SAME — та сама математика, що в головному
# прогоні (точний пошук якорів, повна точність): лише з них bench_trn --auto_rope вибирає найшвидший.
# hier — НАБЛИЖЕНИЙ пошук (сесія 7 помилково взяла його як «ту саму математику»); pvbf16 округлює ймовірності.
B_VARS = {"dense_read": dict(rope_dense_read=True),
          "v4": dict(rope_read="v4"),
          "v4_qb2048": dict(rope_read="v4", _env={"ROPE_V4_QB": "2048"}),
          "v4_qb512": dict(rope_read="v4", _env={"ROPE_V4_QB": "512"}),
          "v4_elem": dict(rope_read="v4", _env={"ROPE_V4_GATHER": "elem"}),
          "v4_pvbf16": dict(rope_read="v4", _env={"ROPE_V4_PV_BF16": "1"}),
          "v4_O1": dict(rope_read="v4", _env={"NEURON_CC_FLAGS": "--optlevel 1"}),
          "v4_prefix": dict(rope_read="v4", rope_v4_prefix=True),
          "dense_hier": dict(rope_dense_read=True, rope_route="hier")}
SAME = ("dense_read", "v4", "v4_qb2048", "v4_qb512", "v4_elem", "v4_prefix")
C_PARTS = ["attn_block_r2", "attn_block_r1", "ffn", "surprise", "matmul_ref", "attn_fwdbwd", "ffn_fwdbwd", "qkv_fwdbwd",
           # хвіст (сесія 7: 510 мс) по частинах: два final-блоки вперед+назад по h; CE головної голови вперед+назад по
           # h (короткий словник + рідкісні на повному); допоміжна втрата легкої голови; увесь хвіст одним блоком
           "final_fwdbwd", "ce_main_fwdbwd", "light_aux", "tail_full", "tail_full_O1",
           # фішки на формах сітки 64 ядер: роутер 128 фішок на 8192 слова (вперед і назад), одна фішка на 8192 словах
           "fish_route", "fish_route_bwd", "fish_apply", "fish_apply_bwd"]
C_ENV = {"tail_full_O1": {"NEURON_CC_FLAGS": "--optlevel 1"}}


def emit(**kw):
    kw["t"] = round(time.time(), 2)
    line = json.dumps(kw, ensure_ascii=False, default=str)
    print(line, flush=True)
    if LOG:
        LOG.write(line + "\n")
        LOG.flush()
        os.fsync(LOG.fileno())


def one(tag, size):
    rec = {"ev": "part", "part": tag, "size": size}
    t_all = time.perf_counter()
    try:
        try:
            import jax_neuronx  # noqa: F401
        except Exception:  # noqa: BLE001
            pass
        import dataclasses
        import numpy as np
        import ml_dtypes
        import jax
        import jax.numpy as jnp
        from jax import lax
        from memarch_jax import model, ce, attn, light, prims, instinct
        from trn import bench_trn as bt
        cfg = bt.make_cfg(size)
        kind, name = tag.split(":")
        if kind == "B":
            cfg = dataclasses.replace(cfg, **{k: v for k, v in B_VARS[name].items() if k != "_env"})
        consts, lt = bt.make_consts(cfg)
        T, V, d = cfg.T, cfg.V, cfg.d
        np_dt = ml_dtypes.bfloat16 if cfg.dtype == "bf16" else np.float32
        g0 = np.random.default_rng(0)
        dev = jax.devices()[0]
        flops = None
        if kind in ("A", "B"):
            def fill(path, sd):
                nm = instinct.path_str(path)
                last = nm.split(".")[-1]
                if last in ("ind_in_g", "prev_g"):
                    arr = np.full(sd.shape, -1.0, np.float32)
                elif len(sd.shape) <= 1 or "norm" in nm or last in ("n1", "n2"):
                    arr = np.ones(sd.shape, np.float32)
                else:
                    arr = g0.standard_normal(sd.shape, np.float32) * float(sd.shape[-1]) ** -0.5
                return arr.astype(np_dt)
            rest = jax.device_put(jax.tree_util.tree_map_with_path(fill, bt.trunk_shapes(cfg, lt)), dev)
            g = np.random.default_rng(1)
            xy = np.minimum(g.zipf(1.2, (1, T + 1)) + 4, V - 2).astype(np.int64)
            xy[0, 0] = bt.EOS
            for p in g.integers(1, T, max(1, T // 1024)):
                xy[0, p] = bt.EOS
            from memarch_jax import induct
            c, on, bk, src = induct.induct_raw(xy[:, :-1], V, consts["lock_bucket"])
            prep = dict(cand=c.astype(np.int32), on=np.asarray(on), bk=bk.astype(np.int32), src=src.astype(np.int32))
            x = xy[:, :-1].astype(np.int32)
            tau = np.asarray([7.5, cfg.rope_tau0], np.float32)
            stop = None if (kind == "A" and name == "full") else (name if kind == "A" else "rope1")

            def f(rest, x, prep, tau):
                out = model.forward_trunk(rest, consts, x, prep, tau, cfg, True, False, None, _stop=stop)
                if stop is None:
                    return out["h"], out["lh"], out["s_"]
                return out
            args = (rest, x, prep, tau)
        else:
            H, hd, w = cfg.heads, cfg.head_dim, cfg.window
            rn = lambda *s: jax.device_put(g0.standard_normal(s, np.float32).astype(np_dt), dev)
            if name.startswith("attn"):
                q, k, v = rn(1, H, T, hd), rn(1, H, T, hd), rn(1, H, T, hd)
                if name == "attn_dense":
                    f, keys = (lambda q, k, v: attn.dense_ref(q, k, v, w)), T
                else:
                    r = 2 if name.endswith("r2") else 1
                    f, keys = (lambda q, k, v: attn.block_ref(q, k, v, w, r)), (r + 1) * w // r
                args = (q, k, v)
                flops = 2 * 2.0 * T * keys * H * hd
            elif name == "ffn":
                blk = {k_: rn(*s) for k_, s in dict(n1=(d,), qkv=(3 * d, d), o=(d, d), n2=(d,), up=(cfg.light_hid, d), down=(d, cfg.light_hid)).items()}
                xh, a_ = rn(1, T, d), rn(1, H, T, hd)
                f = lambda blk, xh, a_: light.post_attn(blk, xh, a_, cfg)
                args = (blk, xh, a_)
                flops = 2.0 * T * d * (d + 2 * cfg.light_hid)
            elif name == "qkv":
                blk = {k_: rn(*s) for k_, s in dict(n1=(d,), qkv=(3 * d, d)).items()}
                xh = rn(1, T, d)
                f = lambda blk, xh: light.pre_attn(blk, xh, cfg)
                args = (blk, xh)
                flops = 2.0 * T * 3 * d * d
            elif name == "surprise":
                lh, w0, W2 = rn(1, T, d), rn(128, d), rn(V, 128)
                x = g0.integers(4, V - 2, (1, T)).astype(np.int32)
                f = lambda lh, w0, W2, x: ce.surprise(lh, w0, W2, x, cfg.ce_chunk, None)
                args = (lh, w0, W2, x)
                flops = 2.0 * T * (128 * d + V * 128)
            elif name == "quantile":
                s = jax.device_put(g0.standard_normal((T - 1,), np.float32), dev)
                f = lambda s: prims.quantile(s, 1 - cfg.frac)
                args = (s,)
            elif name == "emb_gather":
                emb = rn(V, d)
                x = g0.integers(4, V - 2, (1, T)).astype(np.int32)
                f = lambda emb, x: emb[x]
                args = (emb, x)
            elif name == "topk_anchors":
                s = jax.device_put(g0.standard_normal((1, T), np.float32), dev)
                A = max(1, round(T * cfg.cap))
                f = lambda s: lax.top_k(s, A)[1]
                args = (s,)
            elif name == "attn_fwdbwd":
                q, k, v = rn(1, H, T, hd), rn(1, H, T, hd), rn(1, H, T, hd)
                f = jax.grad(lambda q, k, v: attn.block_ref(q, k, v, w).astype(jnp.float32).sum(), argnums=(0, 1, 2))
                args = (q, k, v)
            elif name == "ffn_fwdbwd":
                blk = {k_: rn(*s) for k_, s in dict(n1=(d,), qkv=(3 * d, d), o=(d, d), n2=(d,), up=(cfg.light_hid, d), down=(d, cfg.light_hid)).items()}
                xh, a_ = rn(1, T, d), rn(1, H, T, hd)
                f = jax.grad(lambda xh, a_, blk: light.post_attn(blk, xh, a_, cfg).astype(jnp.float32).sum(), argnums=(0, 1))
                args = (xh, a_, blk)
            elif name == "qkv_fwdbwd":
                blk = {k_: rn(*s) for k_, s in dict(n1=(d,), qkv=(3 * d, d)).items()}
                xh = rn(1, T, d)
                f = jax.grad(lambda xh, blk: sum(t.astype(jnp.float32).sum() for t in light.pre_attn(blk, xh, cfg)))
                args = (xh, blk)
            elif name == "final_fwdbwd":
                mkb = lambda: {k_: rn(*s) for k_, s in dict(n1=(d,), qkv=(3 * d, d), o=(d, d), n2=(d,), up=(cfg.light_hid, d), down=(d, cfg.light_hid)).items()}
                b1, b2, xh = mkb(), mkb(), rn(1, T, d)
                f = jax.grad(lambda xh, b1, b2: light.flex_block(b2, light.flex_block(b1, xh, cfg), cfg).astype(jnp.float32).sum())
                args = (xh, b1, b2)
            elif name == "ce_main_fwdbwd":
                hn, Wh = rn(T, d), rn(V, d)
                y = g0.integers(4, V - 2, (T,)).astype(np.int32)
                f = jax.grad(lambda hn, Wh, y: ce.short_logp(hn, Wh, y, consts["sc"], cfg.ce_chunk)[0].sum())
                args = (hn, Wh, y)
            elif name == "light_aux":
                lh, w0, W2 = rn(1, T, d), rn(128, d), rn(V, 128)
                y = g0.integers(4, V - 2, (1, T)).astype(np.int32)
                f = lambda lh, w0, W2, y: ce.light_head_aux(lh, w0, W2, y, cfg.ce_chunk, None)
                args = (lh, w0, W2, y)
            elif name in ("tail_full", "tail_full_O1"):
                from trn import blockstep as bs_
                def fill(path, sd):
                    nm = instinct.path_str(path)
                    last = nm.split(".")[-1]
                    if last in ("ind_in_g", "prev_g"):
                        arr = np.full(sd.shape, -1.0, np.float32)
                    elif len(sd.shape) <= 1 or "norm" in nm or last in ("n1", "n2"):
                        arr = np.ones(sd.shape, np.float32)
                    else:
                        arr = g0.standard_normal(sd.shape, np.float32) * float(sd.shape[-1]) ** -0.5
                    return arr.astype(np_dt)
                rest = jax.device_put(jax.tree_util.tree_map_with_path(fill, bt.trunk_shapes(cfg, lt)), dev)
                st_ = bs_.BlockStep(cfg, consts, frozen_trunk=True, jit=lambda fn: fn)
                xy = g0.integers(4, V - 2, (1, T + 1)).astype(np.int32)
                prep = dict(cand=np.zeros((1, T, 3), np.int32), on=np.zeros((1, T, 3), bool), bk=np.zeros((1, T), np.int32),
                            src=np.zeros((1, T, 3), np.int32))
                ts = dict(h=rn(1, T, d), lh=rn(1, T, d), c1=np.zeros((1, T), np.int32), g=np.zeros((1, T), np_dt),
                          tau=np.float32(7.5), rope_tau_new=np.float32(5.0), rope_qtau_new=None, h_a=None, s_=None,
                          stats={}, snaps=None)
                f = lambda rest, h, ts, xy, prep: st_.tail(rest, h, (jnp.zeros((), jnp.float32),), ts, xy, prep)[:1] + st_.tail(rest, h, (jnp.zeros((), jnp.float32),), ts, xy, prep)[2:]
                args = (rest, ts["h"], ts, xy, prep)
            elif name.startswith("fish_"):
                import dataclasses as dc_
                from trn import fishsplit as fsp
                E_ = 128 if size == "full" else 8
                cf = dc_.replace(cfg, fish_n=E_, fish_moe=1)
                w_, h_ = rn(d, E_), rn(1, T, d)
                x_ = g0.integers(4, V - 2, (1, T)).astype(np.int32)
                HFn = cfg.fish_hf
                if name == "fish_route":
                    f, args = (lambda w_, h_, x_: fsp.route_stacked(w_, h_, x_, cf)), (w_, h_, x_)
                elif name == "fish_route_bwd":
                    f = jax.grad(lambda w_, h_, x_: (lambda r: r[0].sum() + r[1].sum() + r[3])(fsp.route_stacked(w_, h_, x_, cf)), argnums=(0, 1))
                    args = (w_, h_, x_)
                else:
                    fish = {"norm": rn(d), "up": rn(d, HFn), "down": rn(HFn, d)}
                    xg = jax.device_put(g0.standard_normal((T, d), np.float32), dev)
                    gw = jax.device_put(g0.random((T,), np.float32), dev)
                    ap = lambda fish, xg, gw: fsp.apply(fish["norm"], fish["up"], fish["down"], xg, gw, cfg.cdt)
                    if name == "fish_apply":
                        f, flops = ap, 2.0 * T * 2 * d * HFn
                    else:
                        f, flops = jax.grad(lambda fish, xg, gw: ap(fish, xg, gw).sum(), argnums=(0, 1, 2)), 2.0 * T * 2 * d * HFn * 3
                    args = (fish, xg, gw)
            elif name == "matmul_ref":
                a_, b_ = rn(T, d), rn(d, cfg.light_hid)
                f = lambda a_, b_: jnp.dot(a_, b_, preferred_element_type=jnp.float32).astype(a_.dtype)
                args = (a_, b_)
                flops = 2.0 * T * d * cfg.light_hid
            else:
                raise ValueError(name)
        jf = jax.jit(f)
        t0 = time.perf_counter()
        jax.block_until_ready(jf(*args))
        rec["first_call_s"] = round(time.perf_counter() - t0, 2)
        ts = []
        for _ in range(5):
            t0 = time.perf_counter()
            jax.block_until_ready(jf(*args))
            ts.append(time.perf_counter() - t0)
        p50 = sorted(ts)[2]
        rec.update(ok=True, p50_ms=round(p50 * 1e3, 2), min_ms=round(min(ts) * 1e3, 2))
        if flops:
            rec.update(gflop=round(flops / 1e9, 1), tflops=round(flops / p50 / 1e12, 2), pct_of_peak=round(100 * flops / p50 / PEAK, 1))
    except Exception as e:  # noqa: BLE001
        s = f"{type(e).__name__}: {e}"
        rec.update(ok=False, err=s[:900], tb=traceback.format_exc()[-600:])
    rec["total_s"] = round(time.perf_counter() - t_all, 1)
    print("PROF_ONE " + json.dumps(rec, ensure_ascii=False, default=str), flush=True)


def main():
    global LOG
    ap = argparse.ArgumentParser()
    ap.add_argument("--one", default="")
    ap.add_argument("--size", default="full")
    ap.add_argument("--log", default="")
    ap.add_argument("--par", type=int, default=24)
    ap.add_argument("--timeout", type=int, default=700)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    if a.one:
        one(a.one, a.size)
        return
    if a.log:
        os.makedirs(os.path.dirname(a.log) or ".", exist_ok=True)
        LOG = open(a.log, "a", encoding="utf-8")
    tags = [f"A:{s}" for s in A_STOPS] + [f"B:{v}" for v in B_VARS] + [f"C:{p}" for p in C_PARTS]
    if a.only:
        tags = [t for t in tags if any(t.startswith(o) for o in a.only.split(","))]
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    def job(arg):
        i, tag = arg
        kind_, name_ = tag.split(":")
        extra_env = (B_VARS.get(name_, {}).get("_env", {}) if kind_ == "B" else C_ENV.get(name_, {}))
        env = dict(os.environ, NEURON_RT_VISIBLE_CORES=str(i), **extra_env)
        t0 = time.perf_counter()
        try:
            p = subprocess.run([sys.executable, "-m", "trn.trunk_prof", "--one", tag, "--size", a.size], capture_output=True,
                               text=True, timeout=a.timeout, env=env, cwd=root)
            for line in p.stdout.splitlines():
                if line.startswith("PROF_ONE "):
                    r = json.loads(line[9:])
                    emit(**r)
                    return r
            r = {"ev": "part", "part": tag, "ok": False, "err": "процес не дав результату", "tail": (p.stdout + p.stderr)[-1200:]}
        except subprocess.TimeoutExpired:
            r = {"ev": "part", "part": tag, "ok": False, "err": f"довше за {a.timeout} с", "total_s": round(time.perf_counter() - t0, 1)}
        emit(**r)
        return r
    with ThreadPoolExecutor(a.par) as ex:
        res = {r["part"]: r for r in ex.map(job, enumerate(tags))}
    # підсумок: різниці наростаючих зрізів
    prev, parts = 0.0, {}
    for s in A_STOPS:
        r = res.get(f"A:{s}")
        if r and r.get("ok"):
            parts[s] = round(r["p50_ms"] - prev, 1)
            prev = r["p50_ms"]
    emit(ev="TRUNK_PARTS_MS", parts=parts, total_ms=prev,
         rope_variants_ms={v: (res.get(f"B:{v}") or {}).get("p50_ms") for v in B_VARS},
         note="parts = приріст часу між сусідніми зрізами стовбура; rope_variants — зріз rope1 з іншим варіантом троса "
              "(порівнювати з A:rope1)")


if __name__ == "__main__":
    main()
