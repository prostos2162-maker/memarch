"""Перевірка компіляції на trn2 БЕЗ прогону кроку: що neuronx-cc приймає, що ні, і скільки компілює.
Мета — за одну платну сесію зібрати ВСІ відмови компілятора одразу (а не по одній на сесію, як sort у сесії 3).

  1. micro   — таблиця окремих операцій (scatter-add, cumsum, top_k, цикл while, gather, …): компілюється? рахує
               правильно (звірка з numpy)? скільки секунд компіляція.
  2. blocks  — кожен блок кроку (trunk, fish_fwd, tail, fish_bwd, trunk_bwd, opt, …) компілюється в ОКРЕМОМУ
               процесі паралельно (192 vCPU хоста), у двох варіантах циклів: while (MEMARCH_UNROLL=0) і розгорнуті (=1).
               Спершу мала модель (швидко, ті самі види операцій), потім повний розмір.
Результат: jsonl + файл unroll.txt (0|1|none) — який варіант циклів пройшов на повному розмірі, для bench_trn.

Запуск: python -m trn.cc_check --log /data/log/cc.jsonl --out_dir /data/log [--sizes small,full] [--par 16]
Внутрішній виклик одного блока: python -m trn.cc_check --one small trunk"""
import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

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


def _err(e):
    s = f"{type(e).__name__}: {e}"
    codes = sorted(set(__import__("re").findall(r"NCC_[A-Z0-9]+", s)))
    return {"codes": codes, "err": s[:1200] + (" … " + s[-600:] if len(s) > 1800 else "")}


def micro():
    """Окремі операції: компіляція + значення проти numpy."""
    import numpy as np
    try:
        import jax_neuronx  # noqa: F401
    except Exception:  # noqa: BLE001
        pass
    import jax
    import jax.numpy as jnp
    from jax import lax
    r = np.random.default_rng(0)
    x = r.standard_normal((64, 256)).astype(np.float32)
    v = r.standard_normal((1024,)).astype(np.float32)
    idx = r.integers(0, 64, (200,)).astype(np.int32)
    upd = r.standard_normal((200, 256)).astype(np.float32)
    xb = x.astype(jnp.bfloat16)

    def lmap(a):
        return lax.map(lambda row: jnp.tanh(row).sum(), a)

    def lscan(a):
        return lax.scan(lambda c, row: (c + row.sum(), c), jnp.float32(0), a)[0]

    def cond(a):
        return lax.cond(a.sum() > 0, lambda: a * 2, lambda: a * 3)

    tests = {
        "top_k_f32_k64": (lambda a: lax.top_k(a, 64)[0], (v,)),
        "top_k_idx": (lambda a: lax.top_k(a, 64)[1], (v,)),
        "top_k_k513_of_8191": (lambda a: lax.top_k(a, 513)[0], (r.standard_normal((8191,)).astype(np.float32),)),
        "top_k_rows": (lambda a: lax.top_k(a, 2)[1], (x,)),
        "scatter_add_rows": (lambda a, i, u: a.at[i].add(u), (x, idx, upd)),
        "scatter_set_2d": (lambda a, i: jnp.zeros((64, 256), jnp.float32).at[jnp.arange(64)[:, None], i].set(a[:, :2]),
                           (x, r.integers(0, 256, (64, 2)).astype(np.int32))),
        "cumsum_axis1": (lambda a: jnp.cumsum(a, 1), (x,)),
        "cumsum_int": (lambda a: jnp.cumsum((a > 0).astype(jnp.int32), 1), (x,)),
        "gather_rows": (lambda a, i: a[i], (x, idx)),
        "take_along_axis": (lambda a, i: jnp.take_along_axis(a, i, axis=1), (x, r.integers(0, 256, (64, 8)).astype(np.int32))),
        "argmax": (lambda a: jnp.argmax(a, -1), (x,)),
        "while_lax_map": (lmap, (x,)),
        "while_lax_scan": (lscan, (x,)),
        "cond": (cond, (x,)),
        "dynamic_slice": (lambda a, i: lax.dynamic_slice(a, (i, 0), (8, 256)), (x, np.int32(5))),
        "logsumexp": (lambda a: jax.nn.logsumexp(a, -1), (x,)),
        "softmax": (lambda a: jax.nn.softmax(a, -1), (x,)),
        "rsqrt_norm": (lambda a: a * lax.rsqrt(jnp.mean(a * a, -1, keepdims=True) + 1e-6), (x,)),
        "bf16_dot_f32acc": (lambda a: jnp.dot(a, a.T, preferred_element_type=jnp.float32), (xb,)),
        "relu2_bf16": (lambda a: jnp.square(jax.nn.relu(a)), (xb,)),
        "sin_cos": (lambda a: jnp.sin(a) + jnp.cos(a), (x,)),
        "bitcast_sr": (lambda a: lax.bitcast_convert_type((lax.bitcast_convert_type(a, jnp.uint32) + jnp.uint32(7)) & jnp.uint32(0xFFFF0000), jnp.float32), (x,)),
        "where_isfinite": (lambda a: jnp.where(jnp.isfinite(a), a, 0.0), (x,)),
        "sort (очікуємо відмову)": (lambda a: jnp.sort(a), (v,)),
        "grad_scatter_gather": (jax.grad(lambda a, i: (a[i] ** 2).sum()), (x, idx)),
        "grad_top_k_take": (jax.grad(lambda a: (jnp.take_along_axis(a, lax.top_k(a, 2)[1], 1) ** 2).sum()), (x,)),
    }
    ref = {}
    rp = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tests", "micro_ref.json")
    if os.path.exists(rp) and jax.default_backend() != "cpu":
        ref = json.load(open(rp, encoding="utf-8"))
    out_ref = {}
    for name, (fn, args) in tests.items():
        rec = {"ev": "micro", "op": name}
        try:
            t0 = time.perf_counter()
            y = jax.jit(fn)(*args)
            y = np.asarray(y, np.float64) if not isinstance(y, (tuple, list)) else np.asarray(y[0], np.float64)
            rec["first_call_s"] = round(time.perf_counter() - t0, 2)
            rec["ok"] = True
            # звірка значень: ті самі входи (seed 0) пораховані на ПК → tests/micro_ref.json (сума і сума модулів)
            rec["out_sum"] = float(np.nansum(y))
            rec["out_abs"] = float(np.nansum(np.abs(y)))
            out_ref[name] = [rec["out_sum"], rec["out_abs"]]
            if name in ref:
                rec["rel_diff_vs_pc"] = max(abs(rec["out_sum"] - ref[name][0]), abs(rec["out_abs"] - ref[name][1])) / (ref[name][1] + 1e-9)
        except Exception as e:  # noqa: BLE001
            rec.update(ok=False, **_err(e))
        emit(**rec)
    if jax.default_backend() == "cpu":       # на ПК: записати еталон
        json.dump(out_ref, open(rp, "w", encoding="utf-8"), ensure_ascii=False, indent=0)


def one(size, name, train_trunk, E=0):
    """Один блок: lower + compile (без прогону). Друкує один json-рядок CC_ONE."""
    t0 = time.perf_counter()
    rec = {"ev": "block", "size": size, "block": name, "unroll": os.environ.get("MEMARCH_UNROLL", "0")}
    try:
        try:
            import jax_neuronx  # noqa: F401
        except Exception:  # noqa: BLE001
            pass
        import jax
        from trn import op_census as oc
        b = oc.build(size, E=E or (4 if size == "small" else 6))
        blk = {n: (f, a) for n, f, a in oc.blocks(*b, frozen=not train_trunk)}
        fn, args = blk[name]
        t1 = time.perf_counter()
        low = jax.jit(fn).lower(*args)
        rec["lower_s"] = round(time.perf_counter() - t1, 2)
        try:
            import collections
            import re
            ops = collections.Counter(re.findall(r"stablehlo\.([a-z_]+)", low.as_text()))
            rec["n_ops"] = sum(ops.values())
        except Exception:  # noqa: BLE001
            pass
        t2 = time.perf_counter()
        low.compile()
        rec["compile_s"] = round(time.perf_counter() - t2, 2)
        rec["ok"] = True
    except Exception as e:  # noqa: BLE001
        rec.update(ok=False, **_err(e), tb=traceback.format_exc()[-800:])
    rec["total_s"] = round(time.perf_counter() - t0, 2)
    print("CC_ONE " + json.dumps(rec, ensure_ascii=False, default=str), flush=True)


def run_blocks(size, unroll, names, par, timeout, train_trunk, core0=0, E=0):
    def job(arg):
        i, name = arg
        # сесія 4: усі діти впали з «Unable to initialize backend 'neuron'» — батько (micro) уже тримав усі 64 ядра,
        # а діти двох пулів мали однакові номери. Тепер: батько бекенд не відкриває, у кожної дитини СВОЄ ядро.
        env = dict(os.environ, MEMARCH_UNROLL=str(unroll), NEURON_RT_VISIBLE_CORES=str(core0 + i))
        cmd = ([sys.executable, "-m", "trn.cc_check", "--one", size, name, "--E", str(E)]
               + (["--train_trunk"] if train_trunk else []))
        t0 = time.perf_counter()
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env,
                               cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            for line in p.stdout.splitlines():
                if line.startswith("CC_ONE "):
                    return json.loads(line[7:])
            return {"ev": "block", "size": size, "block": name, "unroll": str(unroll), "ok": False,
                    "err": "процес не дав результату", "tail": (p.stdout + p.stderr)[-1500:]}
        except subprocess.TimeoutExpired:
            return {"ev": "block", "size": size, "block": name, "unroll": str(unroll), "ok": False,
                    "err": f"компіляція довша за {timeout} с (ліміт)", "total_s": round(time.perf_counter() - t0, 1)}
    with ThreadPoolExecutor(par) as ex:
        res = list(ex.map(job, enumerate(names)))
    for k, r in enumerate(res):          # ядро не дісталось → ще раз, по одному (послідовно)
        if not r.get("ok") and "initialize backend" in str(r.get("err", "")):
            emit(ev="retry_serial", block=r["block"], size=size, unroll=str(unroll))
            res[k] = job((k, names[k]))
            res[k]["retried_serial"] = True
    for r in res:
        emit(**r)
    return res


def main():
    global LOG
    ap = argparse.ArgumentParser()
    ap.add_argument("--one", nargs=2, default=None)
    ap.add_argument("--train_trunk", action="store_true")
    ap.add_argument("--log", default="")
    ap.add_argument("--out_dir", default="")
    ap.add_argument("--sizes", default="small,full")
    ap.add_argument("--par", type=int, default=16)
    ap.add_argument("--timeout_small", type=int, default=420)
    ap.add_argument("--timeout_full", type=int, default=900)
    ap.add_argument("--no_micro", action="store_true")
    ap.add_argument("--micro_only", action="store_true")
    ap.add_argument("--E", type=int, default=0, help="фішок у шарі (0 — 4 для small, 6 для full)")
    a = ap.parse_args()
    if a.one:
        one(a.one[0], a.one[1], a.train_trunk, a.E)
        return
    if a.log:
        os.makedirs(os.path.dirname(a.log) or ".", exist_ok=True)
        LOG = open(a.log, "a", encoding="utf-8")
    if a.micro_only:
        micro()
        return
    if not a.no_micro:                       # окремим процесом: батько не відкриває бекенд neuron (див. run_blocks)
        cmd = [sys.executable, "-m", "trn.cc_check", "--micro_only"] + (["--log", a.log] if a.log else [])
        if LOG:
            LOG.close()
        subprocess.run(cmd, cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))), timeout=900)
        if a.log:
            LOG = open(a.log, "a", encoding="utf-8")
    names = ["trunk", "tail", "route", "fish_apply", "combine", "combine_bwd", "fish_bwd", "route_bwd",
             "opt_prep", "opt_fish", "opt_fin"]
    ok_all = False
    for size in a.sizes.split(","):
        tmo = a.timeout_small if size == "small" else a.timeout_full
        t0 = time.perf_counter()
        res = run_blocks(size, 0, names, a.par, tmo, False, 0, a.E)
        wall = round(time.perf_counter() - t0, 1)
        ok_all = all(r.get("ok") for r in res)
        emit(ev="blocks_summary", size=size, E=a.E, ok=ok_all, wall_s=wall,
             compile_s={r["block"]: r.get("compile_s", r.get("err", "?")[:40]) for r in res},
             sum_compile_s=round(sum((r.get("compile_s") or 0) for r in res), 1), compile_le_10min=bool(ok_all and wall <= 600),
             note="wall_s = перша компіляція ВСЬОГО кроку, коли блоки компілюються паралельно (кожен процес — своє ядро)")
    if a.out_dir:
        with open(os.path.join(a.out_dir, "unroll.txt"), "w") as f:
            f.write("0" if ok_all else "none")
    emit(ev="CC_RESULT", ok=ok_all)


if __name__ == "__main__":
    main()
