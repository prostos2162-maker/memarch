"""Замір блокового кроку: час першої компіляції КОЖНОГО блока (наживо), час фаз, ток/с, норми градієнтів.
Працює і на CPU (smoke: --size small), і на Trainium (jax-neuronx: кожен блок → окремий NEFF у кеші).

Приклади:
  python -m trn.bench_trn --size small --steps 5                                          # ПК
  python -m trn.bench_trn --size full --E 6 --steps 6 --precompile --log bench.jsonl     # trn2, 1 ядро
  python -m trn.bench_trn --size full --E 110 --cores 64 --mode words --steps 6          # 12B: фішки на 64 ядрах

--cores N      фішки (ваги + стан Instinct) розкладені по N ядрах по колу; слова і стовбур — на ядрі 0
--mode         words: слова їдуть на ядро фішки | weights: ваги фішки щокроку їдуть на ядро слів («підвезення ваг»)
--precompile   перед заміром скомпілювати найдовші блоки (trunk, tail) ПАРАЛЕЛЬНО в окремих процесах у спільний
               кеш; чи взяв основний процес їх із кешу — видно з рядків {"ev":"compile"} (перший виклик ≪ часу дитини)

Рядки json (одразу flush):
  {"ev":"env"} {"ev":"precompile",...} {"ev":"init"} {"ev":"compile","block":..,"s":..} — щойно блок уперше відпрацював
  {"ev":"step","i":..,"phase_ms":{..},"tok_s":..}  {"ev":"RESULT","tok_s_median":..,"compile_total_s":..}"""
import argparse
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EOS = 3


def pick_rope(prof_log):
    """Найшвидший варіант троса за trunk_prof (усі варіанти — та сама математика). → dict полів Cfg (може бути порожній)."""
    best, best_ms, base = {}, None, None
    try:
        from trn import trunk_prof as tp
        for line in open(prof_log, encoding="utf-8"):
            r = json.loads(line)
            if r.get("ev") != "part" or not r.get("ok"):
                continue
            if r["part"] == "A:rope1":
                base = r["p50_ms"]
            if r["part"].startswith("B:") and r["part"][2:] in tp.SAME and (best_ms is None or r["p50_ms"] < best_ms):
                best, best_ms = dict(tp.B_VARS[r["part"][2:]]), r["p50_ms"]
        if base is not None and (best_ms is None or base <= best_ms):
            return {}, base, base
        return best, best_ms, base
    except Exception:  # noqa: BLE001
        return {}, None, None


def make_cfg(size, B=1, T=0, M=1, E=6, hf=0, topk=2, cap=1.0, dtype="bf16", attn="block", extra=None):
    """Конфігурація заміру — та сама схема, що головний прогін (трос у light_b, fish_moe, skip_eos, prev_in…)."""
    from memarch_jax import config
    common = dict(rope=True, rope_layers=1, rope_route="exact", rope_read="v3", rope_pallas=False, rope_doc_eos=EOS,
                  rope_anchor_top=True, attn_gain=3.0, prev_in=True, frac=0.0625, fish_moe=M, fish_n=M * E,
                  fish_topk=topk, fish_cap=cap, fish_center=True, fish_center_skip_eos=True, attn_impl=attn,
                  dtype=dtype, B=B)
    common.update(extra or {})
    if size == "small":
        kw = dict(d=128, head_dim=64, light_a=1, light_b=2, final=1, window=64, seg=64, V=4096, short_v=512,
                  ce_chunk=512, T=T or 256, rope_pcut=32.0, fish_hf=hf or 256)
        kw.update(common)                       # extra (напр. V справжнього словника в тесті тренера) — пріоритетніше
        return config.small(**kw)
    return config.Cfg(T=T or 8192, rope_pcut=256.0, fish_hf=hf or 19456, **common)


def make_consts(cfg):
    import numpy as np
    from memarch_jax import model
    r = np.random.default_rng(0)
    counts = np.floor(1e9 / np.arange(1, cfg.V + 1) ** 1.1 * r.uniform(0.5, 1.5, cfg.V)).astype(np.int64)
    counts[cfg.V - 1] = 0
    lt = r.uniform(1.0, 4.0, (3, 7)).astype(np.float32)
    return model.build_consts(cfg, counts, lt), lt


def trunk_shapes(cfg, lt):
    """Форми ваг стовбура/хвоста без обчислень (eval_shape) — для numpy-ініціалізації і компіляції без ваг."""
    import jax
    from memarch_jax import model
    sh = jax.eval_shape(lambda k: model.init_params(k, cfg, lt), jax.random.PRNGKey(0))
    return {k: v for k, v in sh.items() if k not in ("fish", "fish_moe_router")}


def batch_specs(cfg, B):
    import jax
    import jax.numpy as jnp
    S, T = jax.ShapeDtypeStruct, cfg.T
    prep = dict(cand=S((B, T, 3), jnp.int32), on=S((B, T, 3), jnp.bool_), bk=S((B, T), jnp.int32), src=S((B, T, 3), jnp.int32))
    return S((B, T + 1), jnp.int32), S((B, T), jnp.int32), prep, S((2,), jnp.float32)


def compile_only(a, name, emit):
    """Дитина --precompile: скомпілювати один блок за формами (без ваг, без прогону) у спільний кеш."""
    try:
        import jax_neuronx  # noqa: F401
    except Exception:  # noqa: BLE001
        pass
    import jax
    import jax.numpy as jnp
    from trn import blockstep as bs
    cfg = make_cfg(a.size, a.B, a.T, a.M, a.E, a.hf, a.topk, a.cap, a.dtype, a.attn)
    consts, lt = make_consts(cfg)
    rest = trunk_shapes(cfg, lt)
    xy, x, prep, tau = batch_specs(cfg, a.B)
    st = bs.BlockStep(cfg, consts, frozen_trunk=True)
    t0 = time.perf_counter()
    if name == "trunk":
        st.trunk_fwd.lower(rest, x, prep, tau).compile()
    elif name == "tail":
        ts, _ = jax.eval_shape(lambda r, x_, p, t: st.trunk_fwd(r, x_, p, t), rest, x, prep, tau)
        aux = jax.ShapeDtypeStruct((), jnp.float32)
        st.tail.lower(rest, ts["h"], (aux,) * a.M, ts, xy, prep).compile()
    else:
        raise SystemExit(f"невідомий блок {name}")
    emit(ev="precompile_child", block=name, s=round(time.perf_counter() - t0, 1), ok=True)


def mesh_main(a, cfg, emit, backend):
    """Замір кроку на сітці з W ядер: слова на кожному ядрі (B рядків), фішки по ядрах, слова їдуть до фішок."""
    import numpy as np
    import ml_dtypes
    import jax
    from jax.sharding import PartitionSpec as P
    from memarch_jax import instinct, induct
    from trn import meshstep as ms, main5
    W = a.mesh
    devs = jax.devices()
    assert W <= len(devs), (W, len(devs))
    mesh = ms.make_mesh(devs[:W])
    T, V, M, E, d, HF = cfg.T, cfg.V, a.M, a.E, cfg.d, cfg.fish_hf
    assert E % W == 0, f"--E ({E}) має бути кратно --mesh ({W})"
    t0 = time.perf_counter()
    consts, lt = make_consts(cfg)
    np_dt = ml_dtypes.bfloat16 if cfg.dtype == "bf16" else np.float32
    g0 = np.random.default_rng(0)

    def fill(path, sd):
        name = instinct.path_str(path)
        last = name.split(".")[-1]
        if last in ("ind_in_g", "prev_g"):
            arr = np.full(sd.shape, -1.0, np.float32)
        elif len(sd.shape) <= 1 or "norm" in name or last in ("n1", "n2"):
            arr = np.ones(sd.shape, np.float32)
        else:
            arr = g0.standard_normal(sd.shape, np.float32) * float(sd.shape[-1]) ** -0.5
        return arr.astype(np_dt)
    S, R = P("x"), P()
    rest = ms.put(jax.tree_util.tree_map_with_path(fill, trunk_shapes(cfg, lt)), mesh, R)     # копія на кожному ядрі
    up0 = (g0.standard_normal((d, HF), np.float32) * d ** -0.5).astype(np_dt)
    dn0 = (g0.standard_normal((HF, d), np.float32) * HF ** -0.5 * 0.5).astype(np_dt)
    # одна випадкова фішка на всі E (значення на швидкість не впливають); broadcast_to — без копії на хості
    one = {"down": np.broadcast_to(dn0, (E, HF, d)), "norm": np.ones((E, d), np_dt), "up": np.broadcast_to(up0, (E, d, HF))}
    layers = [ms.put(one, mesh, S) for _ in range(M)]
    routers = [ms.put((g0.standard_normal((d, E), np.float32) * 0.02).astype(np_dt), mesh, R) for _ in range(M)]
    tau = ms.put(np.asarray([7.5, cfg.rope_tau0], np.float32), mesh, R)
    jax.block_until_ready((rest, layers))
    nparam = lambda t: int(sum(np.prod(x.shape) for x in jax.tree_util.tree_leaves(t)))
    emit(ev="init", s=round(time.perf_counter() - t0, 2), params_trunk=nparam(rest), params_fish=nparam(layers),
         mesh=W, fish_per_core=E // W, words_per_core=a.B * T, cap_words_per_fish_per_core=int(-(-a.cap * a.B * T * a.topk // E)))
    if a.trunk_parts:
        # Стовбур ПО ЧАСТИНАХ на всіх W ядрах одночасно (сесія 8: на одному ядрі стовбур з v4 ≈ 0.3 с, на 64 ядрах — 0.67 с;
        # треба побачити, яка частина росте під навантаженням усіх ядер) + варіанти троса v4 з тією самою математикою.
        import dataclasses
        import threading
        from memarch_jax import model
        from trn import hostprep
        g = np.random.default_rng(0)
        xy = np.minimum(g.zipf(1.2, (W * a.B, T + 1)) + 4, V - 2).astype(np.int64)
        xy[:, 0] = EOS
        for b in range(W * a.B):
            xy[b, g.integers(1, T, max(1, T // 1024))] = EOS
        prep = ms.put(hostprep.induct_parallel(xy[:, :-1], V, consts["lock_bucket"], threads=a.prep_threads), mesh, S)
        x = ms.put(xy[:, :-1].astype(np.int32), mesh, S)
        v4 = dict(rope_read="v4")
        variants = [("emb", "emb", v4), ("light_a", "light_a", v4), ("anchors", "anchors", v4), ("rope1", "rope1", v4),
                    ("full_v4", None, v4), ("full_v4_prefix", None, dict(v4, rope_v4_prefix=True)),
                    ("full_v4_qb512", None, dict(v4, rope_v4_qb=512)),
                    ("full_v4_prefix_qb2048", None, dict(v4, rope_v4_prefix=True, rope_v4_qb=2048))]
        fns = {}
        for name, stop, kw in variants:
            cv = dataclasses.replace(cfg, **kw)

            def local(rest_, x_, prep_, tau_, cv=cv, stop=stop):
                out = model.forward_trunk(rest_, consts, x_, prep_, tau_, cv, True, False, ms._QDist, _stop=stop)
                if stop is None:
                    return out["h"]
                return out[0] if isinstance(out, tuple) else out
            fns[name] = jax.jit(ms.smap(local, mesh, (R, S, S, R), S))
        first = {}

        def comp1(name):
            t0 = time.perf_counter()
            try:
                jax.block_until_ready(fns[name](rest, x, prep, tau))
                first[name] = round(time.perf_counter() - t0, 1)
            except Exception as e:  # noqa: BLE001
                first[name] = f"ERR {type(e).__name__}: {e}"[:400]
            emit(ev="trunk_part_compile", part=name, first_call_s=first[name])
        ths = [threading.Thread(target=comp1, args=(n,), daemon=True) for n, _, _ in variants]
        t0 = time.perf_counter()
        for t in ths:
            t.start()
        for t in ths:
            t.join()
        emit(ev="trunk_parts_compiled", wall_s=round(time.perf_counter() - t0, 1))
        res = {}
        for name, _, kw in variants:
            if isinstance(first[name], str):
                continue
            ts = []
            for _ in range(4):
                t0 = time.perf_counter()
                jax.block_until_ready(fns[name](rest, x, prep, tau))
                ts.append(time.perf_counter() - t0)
            res[name] = round(sorted(ts)[1] * 1e3, 1)
            emit(ev="trunk_part", part=name, ms=res[name], mesh=W, cfg={k: v for k, v in kw.items() if k != "rope_read"})
        fulls = {k: v for k, v in res.items() if k.startswith("full_")}
        best = min(fulls, key=fulls.get) if fulls else None
        emit(ev="TRUNK_MESH", mesh=W, ms=res, best_full=best,
             best_cfg=dict(next(kw for n, _, kw in variants if n == best)) if best else None,
             note="emb, light_a, anchors, rope1, full — наростаючі зрізи на всіх ядрах одночасно; порівняти з одним ядром "
                  "(trunk_prof: rope1 з v4 ≈ 185 мс)")
        return
    comp = {}

    def on_phase(name, dt, first):
        if first:
            comp[name] = dt
            emit(ev="compile", block=name, s=round(dt, 2))
    icfg = (instinct.InstinctCfg(lr_peak=1e-4, use_pallas=False, sr=cfg.dtype == "bf16", rel_cond=False) if a.plain
            else main5.icfg(cfg.dtype))
    step = ms.make_train_step(cfg, consts, mesh, icfg, on_phase=on_phase, rollback=not a.plain)
    emit(ev="set", plain=a.plain, instinct={k: getattr(icfg, k) for k in ("snr", "snr_only", "gearbox", "damp", "card_by_kind",
                                                                         "cards", "lr_mul", "culprit", "g_max", "scale")},
         rollback=not a.plain, model={k: getattr(cfg, k) for k in ("inst_word", "iw_rewrite", "remind", "remind_cand",
                                                                   "remind_mask_main", "remind_blank", "remind_w",
                                                                   "fish_topk", "fish_moe", "light_noffn")},
         active_fish_params_per_word=int(M * a.topk * 2 * d * HF), sched="wsd")
    t0 = time.perf_counter()
    ost = step.init_opt(layers, routers)
    jax.block_until_ready(ost["fish"])
    emit(ev="compile", block="opt_init", s=round(time.perf_counter() - t0, 2))
    state = {"rest": rest, "layers": layers, "routers": routers, "tau": tau, "step": 0, "opt": ost}
    toks = W * a.B * T
    from trn import hostprep

    def make_batch(i):
        t0 = time.perf_counter()
        g = np.random.default_rng(i)
        xy = np.minimum(g.zipf(1.2, (W * a.B, T + 1)) + 4, V - 2).astype(np.int64)
        xy[:, 0] = EOS
        for b in range(W * a.B):
            xy[b, g.integers(1, T, max(1, T // 1024))] = EOS
        rem = None
        if getattr(cfg, "remind", False):
            xy, rem, rem_y = hostprep.needles(xy, g, p=0.5, n=cfg.remind_q, tok0=cfg.remind_tok0)
        t1 = time.perf_counter()
        prep = hostprep.induct_parallel(xy[:, :-1], V, consts["lock_bucket"], threads=a.prep_threads)
        if rem is not None:
            prep.update(rem=rem, rem_y=rem_y)
        t2 = time.perf_counter()
        # крок навчання — за розкладом головного прогону (WSD); картка = вид кроку (0 — текст)
        lr = np.float32(1e-4 if a.plain else main5.lr_at(max(i, 0) if i < 10_000 else 0))
        batch = {"xy": ms.put(xy.astype(np.int32), mesh, S), "prep": ms.put(prep, mesh, S), "lr": lr, "card": 0}
        return batch, {"gen_ms": round((t1 - t0) * 1e3, 1), "induct_ms": round((t2 - t1) * 1e3, 1),
                       "put_ms": round((time.perf_counter() - t2) * 1e3, 1)}
    b0, hp0 = make_batch(10_000)
    emit(ev="host_prep", threads=a.prep_threads, rows=W * a.B, **hp0)
    if not a.no_warmup:                 # перша компіляція всіх блоків одночасно — це число для вимоги «≤10 хв»
        tms, wall, errs = step.warmup(state, b0, parallel=True, emit=emit)
        emit(ev="compile_all", wall_s=wall, sum_s=round(sum(tms.values()), 1), le_10min=bool(wall <= 600 and not errs),
             errors=errs)
        comp.clear()
        comp["all_parallel"] = wall
    pf = hostprep.Prefetch(make_batch, depth=3)
    times, t_last = [], None
    for i in range(a.steps):
        t_wait = time.perf_counter()
        batch, hp = pf.get()
        t_wait = time.perf_counter() - t_wait
        state, m = step(state, batch)
        ph = m["phase_s"]
        now = time.perf_counter()
        wall = (now - t_last) if t_last is not None else None       # між кінцями сусідніх кроків: з очікуванням батча
        t_last = now
        gn = np.asarray(m["gnorm_fish"][0], np.float32)
        emit(ev="step", i=i, loss=float(m["loss"]), main=float(m["terms"]["main"]),
             terms={k: round(float(v), 4) for k, v in m["terms"].items()}, rollback=m.get("rollback"),
             phase_ms={k: round(v * 1e3, 1) for k, v in ph.items()}, batch_wait_ms=round(t_wait * 1e3, 1), host=hp,
             wall_ms=None if wall is None else round(wall * 1e3, 1),
             tok_s=round(toks / (wall or ph["total"]), 1),
             gnorm={"fish_down_max": float(gn[:, 0].max()), "fish_up_max": float(gn[:, 2].max()),
                    "fish_dead": int((gn[:, 2] == 0).sum()), "fish_n": int(gn.shape[0])})
        if i > 1 and wall is not None:
            times.append(wall)
    pf.close()
    med = float(np.median(times)) if times else float("nan")
    ctot = sum(comp.values())
    emit(ev="RESULT", tokens_per_step=toks, step_ms_median=round(med * 1e3, 1),
         tok_s_median=round(toks / med, 1) if times else None, compile_total_s=round(ctot, 1),
         compile_le_10min=bool(ctot <= 600), backend=backend, E=E, M=M, mesh=W, rope_read=cfg.rope_read,
         rope_route=cfg.rope_route, meets_500k=bool(times and toks / med >= 500000),
         meets_700k=bool(times and toks / med >= 700000),
         note="tok_s — за стінним часом між кроками, РАЗОМ з підготовкою батча на хості (фонова, паралельна)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="small", choices=["small", "full"])
    ap.add_argument("--B", type=int, default=1)
    ap.add_argument("--T", type=int, default=0)
    ap.add_argument("--M", type=int, default=1, help="MoE-шарів фішок")
    ap.add_argument("--E", type=int, default=6, help="фішок у шарі")
    ap.add_argument("--hf", type=int, default=0)
    ap.add_argument("--topk", type=int, default=2)
    ap.add_argument("--cap", type=float, default=1.0)
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--attn", default="block", choices=["block", "dense"])
    ap.add_argument("--no_opt", action="store_true", help="лише loss+градієнти, без Instinct")
    ap.add_argument("--cores", type=int, default=1, help="на скільки ядер розкласти фішки")
    ap.add_argument("--mode", default="words", choices=["words", "weights"])
    ap.add_argument("--precompile", action="store_true")
    ap.add_argument("--mesh", type=int, default=0, help="W>0: слова на всіх W ядрах, фішки по ядрах (meshstep); E кратне W")
    ap.add_argument("--rope_dense", action="store_true", help="щільне читання троса (та сама математика)")
    ap.add_argument("--rope_chunk", type=int, default=0)
    ap.add_argument("--auto_rope", default="", help="лог trunk_prof: взяти найшвидший варіант троса")
    ap.add_argument("--rope_read", default="", help="v4 — трос без збирання слів (та сама математика)")
    ap.add_argument("--prep_threads", type=int, default=32)
    ap.add_argument("--no_warmup", action="store_true", help="без паралельної першої компіляції (блоки по черзі)")
    ap.add_argument("--plain", action="store_true", help="без набору головного прогону (Instinct базовий, без голок/inst_word)")
    ap.add_argument("--noffn", action="store_true", help="TNOLFF: легкі блоки без FFN")
    ap.add_argument("--trunk_parts", action="store_true", help="--mesh: лише стовбур по частинах і варіанти троса на всіх ядрах")
    ap.add_argument("--auto_trunk", default="", help="лог --trunk_parts: взяти найшвидший варіант повного стовбура")
    ap.add_argument("--compile_only", default="")
    ap.add_argument("--np_init", action="store_true", help="ваги з numpy за формами (перевірка шляху без CPU-пристрою)")
    ap.add_argument("--log", default="")
    a = ap.parse_args()

    logf = open(a.log, "a", encoding="utf-8") if a.log else None

    def emit(**kw):
        kw["t"] = round(time.time(), 2)
        line = json.dumps(kw, ensure_ascii=False, default=float)
        print(line, flush=True)
        if logf:
            logf.write(line + "\n")
            logf.flush()
            os.fsync(logf.fileno())

    if a.compile_only:
        try:
            compile_only(a, a.compile_only, emit)
        except Exception as e:  # noqa: BLE001
            emit(ev="precompile_child", block=a.compile_only, ok=False, err=f"{type(e).__name__}: {e}"[:1500])
        return

    if a.precompile:
        # до будь-якого імпорту jax у цьому процесі: діти беруть по одному ядру (62, 63), потім звільняють
        t0 = time.perf_counter()
        base = [sys.executable, "-m", "trn.bench_trn", "--size", a.size, "--B", str(a.B), "--T", str(a.T), "--M", str(a.M),
                "--E", str(a.E), "--hf", str(a.hf), "--topk", str(a.topk), "--cap", str(a.cap), "--dtype", a.dtype,
                "--attn", a.attn] + (["--log", a.log] if a.log else [])
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        if logf:
            logf.close()
        ps = [subprocess.Popen(base + ["--compile_only", n], cwd=root,
                               env=dict(os.environ, NEURON_RT_VISIBLE_CORES=str(62 + i)),
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
              for i, n in enumerate(("trunk", "tail"))]
        for p in ps:
            try:
                p.wait(timeout=900)
            except subprocess.TimeoutExpired:
                p.kill()
        if a.log:
            logf = open(a.log, "a", encoding="utf-8")
        emit(ev="precompile", wall_s=round(time.perf_counter() - t0, 1), rc=[p.returncode for p in ps])

    backend = "cpu"
    try:
        import jax_neuronx  # noqa: F401  (на Trainium реєструє бекенд)
        backend = "neuron"
    except Exception as e:  # noqa: BLE001
        emit(ev="note", msg=f"jax_neuronx немає: {type(e).__name__}: {e}")
    if backend == "cpu" and max(a.cores, a.mesh) > 1:
        os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "")
                                   + f" --xla_force_host_platform_device_count={max(a.cores, a.mesh)}")
    import contextlib
    import numpy as np
    import ml_dtypes
    import jax
    from memarch_jax import model, instinct, induct
    from trn import blockstep as bs, step_trn

    devs = jax.devices()
    emit(ev="env", backend=backend, jax=jax.__version__, n_devices=len(devs), args=vars(a))
    assert a.cores <= len(devs), (a.cores, len(devs))
    extra = {}
    if a.auto_rope:
        extra, ms_best, ms_base = pick_rope(a.auto_rope)
        emit(ev="auto_rope", chosen=extra or "як було", rope1_ms_chosen=ms_best, rope1_ms_base=ms_base,
             note="вибір лише серед варіантів з тією самою математикою (точний пошук, повна точність)")
        os.environ.update(extra.pop("_env", {}))
        if not extra and ms_best is None:          # профіль не дав жодного варіанта — беремо v4 (перевірений на ПК)
            extra = {"rope_read": "v4"}
    if a.rope_dense:
        extra["rope_dense_read"] = True
    if a.rope_chunk:
        extra["rope_chunk"] = a.rope_chunk
    if a.rope_read:
        extra["rope_read"] = a.rope_read
    if a.auto_trunk:
        try:
            for line in open(a.auto_trunk, encoding="utf-8"):
                r = json.loads(line)
                if r.get("ev") == "TRUNK_MESH" and r.get("best_cfg"):
                    extra.update(r["best_cfg"])
                    emit(ev="auto_trunk", chosen=r["best_cfg"], ms=r["ms"].get(r["best_full"]))
        except Exception as e:  # noqa: BLE001
            emit(ev="auto_trunk", err=f"{type(e).__name__}: {e}")
        extra.setdefault("rope_read", "v4")
    if a.mesh and not a.plain:           # набір головного прогону: швидкість рахується від нього
        from trn import main5 as _m5
        extra.update(_m5.cfg_extra())
    if a.noffn:
        extra["light_noffn"] = True
    cfg = make_cfg(a.size, a.B, a.T, a.M, a.E, a.hf, a.topk, a.cap, a.dtype, a.attn, extra)
    if a.mesh:
        return mesh_main(a, cfg, emit, backend)
    T, V, M, E = cfg.T, cfg.V, a.M, a.E
    t0 = time.perf_counter()
    # На бекенді neuron КОЖНА операція поза jit — окрема компіляція neuronx-cc. Тому ініціалізація — numpy на хості,
    # на чип ідуть готові масиви (device_put — без компіляції). Розподіл ваг — N(0, 1/√fan): для заміру швидкості.
    cpu = None
    if backend == "neuron":
        try:
            cpu = jax.devices("cpu")[0]
        except Exception:  # noqa: BLE001
            pass
    host = (lambda: jax.default_device(cpu)) if cpu is not None else contextlib.nullcontext
    np_dt = ml_dtypes.bfloat16 if cfg.dtype == "bf16" else np.float32
    with host():
        consts, lt = make_consts(cfg)
    g0 = np.random.default_rng(0)

    def fill(path, sd):
        name = instinct.path_str(path)
        last = name.split(".")[-1]
        if last in ("ind_in_g", "prev_g"):
            arr = np.full(sd.shape, -1.0, np.float32)
        elif len(sd.shape) <= 1 or "norm" in name or last in ("n1", "n2"):
            arr = np.ones(sd.shape, np.float32)
        else:
            arr = g0.standard_normal(sd.shape, np.float32) * float(sd.shape[-1]) ** -0.5
        return arr.astype(np_dt)
    rest = jax.tree_util.tree_map_with_path(fill, trunk_shapes(cfg, lt))
    d, HF = cfg.d, cfg.fish_hf
    use_place = a.cores > 1
    place = bs.FishPlacement.spread(M, E, devs[:a.cores], a.mode) if use_place else None
    home = devs[0]
    put = (lambda t, dv: jax.device_put(t, dv)) if (backend == "neuron" or use_place) else (lambda t, dv: jax.tree_util.tree_map(jax.numpy.asarray, t))
    rest = put(rest, home)
    # фішки: одна випадкова пара (up, down) на всі фішки (значення на швидкість не впливають; 110 фішок = 11B чисел),
    # down ×0.5 як у model; роутери — свої
    up0 = (g0.standard_normal((d, HF), np.float32) * d ** -0.5).astype(np_dt)
    dn0 = (g0.standard_normal((HF, d), np.float32) * HF ** -0.5 * 0.5).astype(np_dt)
    nm0 = np.ones((d,), np_dt)
    layers = [[put({"down": dn0, "norm": nm0, "up": up0}, place.devs[m][e] if use_place else home) for e in range(E)]
              for m in range(M)]
    routers = [put((g0.standard_normal((d, E), np.float32) * 0.02).astype(np_dt), home) for _ in range(M)]
    jax.block_until_ready(layers)
    tau = put(np.asarray([7.5, cfg.rope_tau0], np.float32), home)
    nparam = lambda t: int(sum(np.prod(x.shape) for x in jax.tree_util.tree_leaves(t)))
    emit(ev="init", s=round(time.perf_counter() - t0, 2), params_trunk=nparam(rest), params_fish=nparam(layers),
         params_fish_per_word=int(M * a.topk * 2 * d * HF), cores=a.cores, mode=a.mode,
         cap_words_per_fish=int(-(-a.cap * a.B * T * a.topk // E)))

    def batch_np(seed):
        g = np.random.default_rng(seed)
        xy = np.minimum(g.zipf(1.2, (a.B, T + 1)) + 4, V - 2).astype(np.int64)
        for b in range(a.B):
            xy[b, 0] = EOS
            for p in g.integers(1, T, max(1, T // 1024)):
                xy[b, p] = EOS
        return xy

    comp = {}

    def on_phase(name, dt, first):
        if first:                               # перший виклик блока = компіляція (або кеш) + один прогін — наживо
            comp[name] = dt
            emit(ev="compile", block=name, s=round(dt, 2))

    icfg = instinct.InstinctCfg(lr_peak=1e-4, use_pallas=False, sr=cfg.dtype == "bf16", rel_cond=False)
    t0 = time.perf_counter()
    state, opt = step_trn.init_state(rest, layers, routers, tau, cfg, icfg)
    jax.block_until_ready(state["opt"]["fish"])
    emit(ev="compile", block="opt_init", s=round(time.perf_counter() - t0, 2))
    step = step_trn.make_train_step(cfg, consts, icfg, opt, placement=place, on_phase=on_phase)
    toks = a.B * T
    times = []
    for i in range(a.steps):
        t_prep = time.perf_counter()
        xy = batch_np(i)
        cand, on, bk, src = induct.induct_raw(xy[:, :-1], cfg.V, consts["lock_bucket"])     # хост, numpy
        prep = dict(cand=cand.astype(np.int32), on=np.asarray(on), bk=bk.astype(np.int32), src=src.astype(np.int32))
        batch = {"xy": xy.astype(np.int32), "prep": prep, "lr": np.float32(1e-4)}
        t_prep = time.perf_counter() - t_prep
        if a.no_opt:
            t1 = time.perf_counter()
            loss, (tau_n, terms, stats), grads, sit, tm = step.block.loss_and_grads(
                state["rest"], state["layers"], state["routers"], batch["xy"], batch["prep"], state["tau"], timing=True)
            ph = dict(tm.asdict(), total=time.perf_counter() - t1)
            m = {"loss": loss, "terms": terms, "gnorm": bs.grad_norms(grads)}
        else:
            state, m = step(state, batch)
            ph = m["phase_s"]
        gn = m.get("gnorm", {})
        gsum = {"fish_down_max": max((v for k, v in gn.items() if k.endswith(".down")), default=0.0),
                "fish_up_max": max((v for k, v in gn.items() if k.endswith(".up")), default=0.0),
                "fish_dead": sum(1 for k, v in gn.items() if k.endswith(".up") and v == 0.0),
                "router_max": max((v for k, v in gn.items() if k.startswith("router")), default=0.0)}
        emit(ev="step", i=i, loss=float(m["loss"]), main=float(m["terms"]["main"]),
             phase_ms={k: round(v * 1e3, 1) for k, v in ph.items()}, host_prep_ms=round(t_prep * 1e3, 1),
             tok_s=round(toks / ph["total"], 1), gnorm=gsum)
        if i > 1:            # крок 0 — компіляція; крок 1 — можливе повторне трасування (масиви вже «прив'язані» до ядра)
            times.append(ph["total"])
    med = float(np.median(times)) if times else float("nan")
    ctot = sum(comp.values())
    emit(ev="RESULT", tokens_per_step=toks, step_ms_median=round(med * 1e3, 1),
         tok_s_median=round(toks / med, 1) if times else None, compile_total_s=round(ctot, 1),
         compile_le_10min=bool(ctot <= 600), backend=backend, E=E, M=M, cores=a.cores, mode=a.mode)


if __name__ == "__main__":
    main()
