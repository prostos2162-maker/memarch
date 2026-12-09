"""Мікрозаміри сесії 10 (усе — докази для наступних кроків, без здогадок):

  prec   ЧИ ПОВНА ТОЧНІСТЬ: f32-множення на чипі — справжнє fp32, чи компілятор округлює до bf16 (--auto-cast)?
         f32 @ f32 (звичайне і HIGHEST), bf16-входи з f32-виходом, P·v як в увазі, cumsum f32 — проти float64 на хості.
         Відносна похибка ~1e-6 — fp32; ~1e-3 — bf16. Запускається і з NEURON_CC_FLAGS за замовчуванням, і з
         --auto-cast none (дочірній процес) — видно, чи є різниця.
  ops    одне ядро, форми кроку (8192 слова, d=2560, 128 фішок, cap 128): scatter-add рядків (combine/VJP вибірки),
         збирання рядків, два збирання (combine2), top_k(gate.T, cap), cumsum (8192×2560 f32), матмул f32 і bf16.
  coll   64 ядра: програма з 1 і з 8 pmean скаляра (ціна колективу всередині програми), all_to_all (128,128,2560)
         f32 і bf16 (у кроці — диспетч фішок).
Запуск: python -m trn.micro_trn --log /data/log/micro.jsonl [--stages prec,ops,coll]"""
import argparse
import json
import os
import subprocess
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LOG = None


def emit(**kw):
    kw["t"] = round(time.time(), 2)
    line = json.dumps(kw, ensure_ascii=False, default=str)
    print(line, flush=True)
    if LOG:
        LOG.write(line + "\n")
        LOG.flush()
        os.fsync(LOG.fileno())


def timeit(f, args, reps=5):
    import jax
    t0 = time.perf_counter()
    jax.block_until_ready(f(*args))
    first = time.perf_counter() - t0
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        jax.block_until_ready(f(*args))
        ts.append(time.perf_counter() - t0)
    return round(first, 2), round(sorted(ts)[len(ts) // 2] * 1e3, 3)


def st_prec(tag):
    import numpy as np
    import jax
    import jax.numpy as jnp
    dev = jax.devices()[0]
    g = np.random.default_rng(0)
    a = g.standard_normal((256, 1024)).astype(np.float32)
    b = g.standard_normal((1024, 256)).astype(np.float32)
    ref = a.astype(np.float64) @ b.astype(np.float64)
    ab, bb = a.astype(jnp.bfloat16), b.astype(jnp.bfloat16)
    ref_b = np.asarray(ab, np.float64) @ np.asarray(bb, np.float64)
    s = g.standard_normal((512, 2048)).astype(np.float32) * 3
    p = np.exp(s - s.max(1, keepdims=True)); p = (p / p.sum(1, keepdims=True)).astype(np.float32)
    v = np.asarray(g.standard_normal((2048, 256)).astype(jnp.bfloat16))
    ref_pv = p.astype(np.float64) @ np.asarray(v, np.float64)
    c = g.standard_normal((8192, 64)).astype(np.float32)
    ref_c = np.cumsum(c.astype(np.float64), 0)
    rel = lambda x, r: float(np.abs(np.asarray(x, np.float64) - r).max() / np.abs(r).max())
    put = lambda x: jax.device_put(x, dev)
    tests = {
        "f32_matmul": (lambda x, y: x @ y, (a, b), ref),
        "f32_matmul_highest": (lambda x, y: jnp.dot(x, y, precision=jax.lax.Precision.HIGHEST), (a, b), ref),
        "bf16_in_f32_out": (lambda x, y: jnp.dot(x, y, preferred_element_type=jnp.float32), (ab, bb), ref_b),
        "pv_f32_highest": (lambda x, y: jnp.einsum("qk,kd->qd", x, y.astype(jnp.float32), precision=jax.lax.Precision.HIGHEST),
                           (p, v), ref_pv),
        "cumsum_f32": (lambda x: jnp.cumsum(x, 0), (c,), ref_c),
    }
    out = {}
    for name, (f, args, r) in tests.items():
        try:
            y = jax.jit(f)(*[put(x) for x in args])
            out[name] = rel(y, r)
        except Exception as e:  # noqa: BLE001
            out[name] = f"ERR {type(e).__name__}: {e}"[:300]
    fp32 = isinstance(out.get("f32_matmul"), float) and out["f32_matmul"] < 1e-4
    emit(ev="PREC", flags=os.environ.get("NEURON_CC_FLAGS", ""), tag=tag, rel_err=out, f32_matmul_is_fp32=fp32,
         note="~1e-6 — справжнє fp32; ~1e-3 — округлення до bf16 (auto-cast)")


def st_ops():
    import numpy as np
    import jax
    import jax.numpy as jnp
    from jax import lax
    dev = jax.devices()[0]
    g = np.random.default_rng(1)
    N, d, E, cap = 8192, 2560, 128, 128
    put = lambda x: jax.device_put(x, dev)
    y = put(g.standard_normal((E * cap, d)).astype(np.float32))
    xf = put(g.standard_normal((N, d)).astype(np.float32))
    tok = put(g.integers(0, N, (E * cap,)).astype(np.int32))
    slot = put(g.integers(-1, E * cap, (N, 2)).astype(np.int32))
    gate = put(g.random((N, E)).astype(np.float32))
    a32 = put(g.standard_normal((N, d)).astype(np.float32))
    w32 = put(g.standard_normal((d, d)).astype(np.float32))
    ops = {
        "gather_rows": (lambda xf, tok: xf[tok], (xf, tok)),
        "gather2_slot": (lambda y, s: sum(jnp.where((s[:, j] >= 0)[:, None], y[jnp.clip(s[:, j], 0, E * cap - 1)], 0.0)
                                          for j in range(2)), (y, slot)),
        "topk_gateT_cap": (lambda gt: lax.top_k(gt.T, cap), (gate,)),
        "topk_pr_2": (lambda gt: lax.top_k(gt, 2), (gate,)),
        "cumsum_Nxd_f32": (lambda x: jnp.cumsum(x, 0), (a32,)),
        "matmul_f32": (lambda a, w: a @ w, (a32, w32)),
        "matmul_bf16": (lambda a, w: jnp.dot(a.astype(jnp.bfloat16), w.astype(jnp.bfloat16), preferred_element_type=jnp.float32),
                        (a32, w32)),
        "scatter_add_rows": (lambda y, tok: jnp.zeros((N, d), jnp.float32).at[tok].add(y), (y, tok)),
    }
    flops = {"matmul_f32": 2.0 * N * d * d, "matmul_bf16": 2.0 * N * d * d}
    for name, (f, args) in ops.items():
        try:
            first, ms = timeit(jax.jit(f), args)
            rec = dict(ev="OP", op=name, first_s=first, ms=ms)
            if name in flops:
                rec["tflops"] = round(flops[name] / ms / 1e9, 1)
            emit(**rec)
        except Exception as e:  # noqa: BLE001
            emit(ev="OP", op=name, err=f"{type(e).__name__}: {e}"[:600])


def st_coll():
    import numpy as np
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.sharding import PartitionSpec as P
    from trn import meshstep as ms
    devs = jax.devices()
    W = len(devs)
    mesh = ms.make_mesh(devs)
    S, R = P("x"), P()
    g = np.random.default_rng(2)
    x = ms.put(g.standard_normal((W, 8192, 64)).astype(np.float32), mesh, S)

    def body(a, n):
        z = jnp.tanh(a).sum()
        outs = []
        for i in range(n):
            z = lax.pmean(z * 1.0001 + i, "x")
            outs.append(z)
        return jnp.stack(outs)[None]
    for n in (0, 1, 8):
        f = jax.jit(ms.smap(lambda a, n=n: body(a, n) if n else jnp.tanh(a).sum()[None, None], mesh, (S,), S))
        try:
            first, t = timeit(f, (x,))
            emit(ev="COLL", what=f"pmean скаляра ×{n} в одній програмі", W=W, first_s=first, ms=t)
        except Exception as e:  # noqa: BLE001
            emit(ev="COLL", what=f"pmean×{n}", err=f"{type(e).__name__}: {e}"[:600])
    E, cap, d = 128, 128, 2560
    for dt in (np.float32, jnp.bfloat16):
        try:
            xs = ms.put(np.zeros((W * E, cap, d), dt), mesh, S)
            f = jax.jit(ms.smap(lambda a: lax.all_to_all(a, "x", 0, 1, tiled=True), mesh, (S,), S))
            first, t = timeit(f, (xs,))
            mb = E * cap * d * np.dtype(dt).itemsize / 1e6
            emit(ev="COLL", what=f"all_to_all ({E},{cap},{d}) {np.dtype(dt).name}", W=W, mb_per_core=round(mb, 1),
                 first_s=first, ms=t, gb_s_per_core=round(mb / t, 2))
        except Exception as e:  # noqa: BLE001
            emit(ev="COLL", what=f"all_to_all {np.dtype(dt).name}", err=f"{type(e).__name__}: {e}"[:600])


def main():
    global LOG
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="")
    ap.add_argument("--stages", default="prec,ops,coll")
    ap.add_argument("--prec_child", default="")
    a = ap.parse_args()
    if a.log:
        LOG = open(a.log, "a", encoding="utf-8")
    if a.prec_child:
        try:
            import jax_neuronx  # noqa: F401
        except Exception:  # noqa: BLE001
            pass
        st_prec(a.prec_child)
        return
    stages = a.stages.split(",")
    if "prec" in stages:
        # дитина з --auto-cast none — ДО того, як цей процес візьме ядра (дитина бере лише ядро 0 і відпускає)
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env = dict(os.environ, NEURON_CC_FLAGS=(os.environ.get("NEURON_CC_FLAGS", "") + " --auto-cast none").strip(),
                   NEURON_RT_VISIBLE_CORES="0")
        try:
            subprocess.run([sys.executable, "-m", "trn.micro_trn", "--prec_child", "auto-cast none"] + (["--log", a.log] if a.log else []),
                           cwd=root, env=env, timeout=300)
        except Exception as e:  # noqa: BLE001
            emit(ev="PREC", tag="auto-cast none", err=f"{type(e).__name__}: {e}"[:300])
        if LOG:
            LOG.close()
            LOG = open(a.log, "a", encoding="utf-8")
        env0 = dict(os.environ, NEURON_RT_VISIBLE_CORES="0")
        try:
            subprocess.run([sys.executable, "-m", "trn.micro_trn", "--prec_child", "default"] + (["--log", a.log] if a.log else []),
                           cwd=root, env=env0, timeout=300)
        except Exception as e:  # noqa: BLE001
            emit(ev="PREC", tag="default", err=f"{type(e).__name__}: {e}"[:300])
    try:                                  # лише тепер цей процес бере ядра (діти вже відпустили ядро 0)
        import jax_neuronx  # noqa: F401
    except Exception:  # noqa: BLE001
        pass
    for name, fn in (("coll", st_coll), ("ops", st_ops)):
        if name in stages:
            try:
                fn()
            except Exception as e:  # noqa: BLE001
                emit(ev="STAGE_ERR", stage=name, err=f"{type(e).__name__}: {e}"[:800], tb=traceback.format_exc()[-800:])


if __name__ == "__main__":
    main()
