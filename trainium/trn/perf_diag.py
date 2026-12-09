"""Діагностика часу кроку на залізі (--perf_diag N у train_trn; за замовчуванням вимкнено, поведінка та сама).

Що міряє (усе — події ev="perf_*" у живий лог тренування):
  perf_env      — прапорці, NEURON_*/XLA, версії, символи профілювання libnrt;
  perf_mem      — пам'ять пристрою (memory_stats кожного ядра: зведення + ядро 0), RSS хоста — до/після;
  perf_async    — N кроків як у тренуванні (без синхрону): стіна кроку, очікування батча (черга даних), час виклику
                  кроку, для КОЖНОЇ програми — момент і тривалість постановки в чергу (dispatch), очікування втрати
                  після останньої постановки (= хвіст роботи пристрою), put (хост→пристрій), host_mean;
  perf_sync     — N кроків із синхроном після КОЖНОЇ програми (час кожної програми окремо, разом із запуском) + фази
                  timing=True (trunk/fish_fwd/tail/fish_bwd/opt) — як compare_modes;
  perf_iso      — кожна програма кроку окремо на тих самих входах: K повторів із синхроном (min/med — чистий час
                  NEFF+запуск), K повторів без синхрону і один синхрон (пропускна здатність/розрив між запусками);
  perf_coll     — те саме для програм самоперевірки колективів (coll_check/chip_check), якщо вони скомпільовані;
  perf_hostprof — cProfile хоста на кількох асинхронних кроках (top-N за cumtime і tottime);
  perf_cache    — розмір кешу трасувань кожної програми до/після (перекомпіляції), події компіляції jax.monitoring;
  perf_nki      — виклики/час під NKI-замком (nki_serial) за час діагностики (MEMARCH_NKI_STATS=1);
  perf_inspect  — спроба nrt_inspect_begin/stop (профіль пристрою на 2 кроки), якщо libnrt має такі символи;
  perf_summary  — зведення: стіна, Σ dispatch, Σ sync-часу програм, різниця (простій/хост), топ програм."""
import cProfile
import ctypes
import functools
import io
import os
import pstats
try:
    import resource
except ImportError:  # Windows (тест на ПК)
    resource = None
import threading
import time

import numpy as np

pc = time.perf_counter


class Tracer:
    """mode: off — прозоро; dispatch — лише час постановки в чергу; sync — block_until_ready після кожної програми;
    capture — як off, але зберігає останні аргументи кожної програми (для perf_iso)."""

    def __init__(self):
        self.mode = "off"
        self.rec = []
        self.t0 = 0.0
        self.args = {}
        self.fns = {}
        self.lock = threading.Lock()

    def begin(self, mode):
        self.mode, self.rec, self.t0 = mode, [], pc()

    def wrap(self, name, fn):
        if getattr(fn, "_perf_wrapped", False) or fn is None:
            return fn
        import jax
        tr = self

        @functools.wraps(fn)
        def w(*a, **k):
            m = tr.mode
            if m == "off":
                return fn(*a, **k)
            if m == "capture":
                tr.args[name] = (a, k)
                return fn(*a, **k)
            t0 = pc()
            out = fn(*a, **k)
            t1 = pc()
            t2 = None
            if m == "sync":
                jax.block_until_ready(out)
                t2 = pc()
            with tr.lock:
                tr.rec.append((name, round((t0 - tr.t0) * 1e3, 3), round((t1 - t0) * 1e3, 3),
                               None if t2 is None else round((t2 - t0) * 1e3, 3)))
            return out
        w._perf_wrapped = True
        w._perf_inner = fn
        for at in ("lower", "eval_shape", "trace", "_cache_size", "clear_cache"):
            if hasattr(fn, at):
                try:
                    setattr(w, at, getattr(fn, at))
                except Exception:  # noqa: BLE001
                    pass
        self.fns[name] = fn
        return w


BLOCK_PROGS = ("trunk", "trunk_h", "side", "fish", "fish_first", "fish_bwd", "fish_bwd_first", "fish_bwd_train",
               "fish_bwd_train_first", "tail", "tail_fast", "tail_compact")
OPT_PROGS = ("prep", "prep_h", "upd_fish", "upd_fish_with_gnorm", "upd_router", "merge_fin", "merge_fin_r", "fused",
             "fused_with_gnorm", "host_mean")


def install(tr, steps, ms2, prefix=""):
    """Обгорнути програми блоків/оптимізатора всіх кроків (спільні об'єкти — один раз) і ms2.put."""
    seen = {}
    for st in steps:
        for obj, names, pre in ((st.block, BLOCK_PROGS, ""), (st.opt, OPT_PROGS, "opt.")):
            for nm in names:
                f = getattr(obj, nm, None)
                if f is None:
                    continue
                inner = getattr(f, "_perf_inner", f)
                if id(inner) in seen:
                    setattr(obj, nm, seen[id(inner)])
                    continue
                tag = prefix + pre + nm
                if tag in tr.fns and tr.fns[tag] is not inner:
                    tag = f"{tag}#{len([k for k in tr.fns if k.startswith(tag)])}"
                w = tr.wrap(tag, f)
                seen[id(inner)] = w
                setattr(obj, nm, w)
    if not getattr(ms2.put, "_perf_wrapped", False):
        ms2.put = tr.wrap("put", ms2.put)


def cache_sizes(tr):
    out = {}
    for k, f in tr.fns.items():
        try:
            out[k] = int(f._cache_size())
        except Exception:  # noqa: BLE001
            pass
    return out


def mem_snapshot(jax):
    devs = jax.devices()
    per = []
    for d in devs:
        try:
            per.append(d.memory_stats() or {})
        except Exception as e:  # noqa: BLE001
            per.append({"err": str(e)[:200]})
    keys = sorted({k for p in per for k, v in p.items() if isinstance(v, (int, float))})
    agg = {k: {"min": min(p.get(k, 0) for p in per), "max": max(p.get(k, 0) for p in per)} for k in keys}
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss if resource else None
    try:
        with open("/proc/self/status") as f:
            st = {l.split(":")[0]: l.split(":")[1].strip() for l in f if l.startswith(("VmRSS", "VmHWM"))}
    except Exception:  # noqa: BLE001
        st = {}
    return dict(n_dev=len(devs), dev0=per[0] if per else None, agg=agg, ru_maxrss_kb=rss, proc=st)


def nrt_symbols():
    """Символи libnrt для профілювання з процесу (якщо є — perf_inspect)."""
    found = {}
    for nm in ("libnrt.so.1", "libnrt.so", "/opt/aws/neuron/lib/libnrt.so.1"):
        try:
            lib = ctypes.CDLL(nm)
        except OSError:
            continue
        for s in ("nrt_inspect_begin", "nrt_inspect_stop", "nrt_inspect_begin_with_options", "nrt_profile_start",
                  "nrt_profile_stop", "nrt_get_version"):
            found[s] = hasattr(lib, s)
        found["_lib"] = nm
        return found, lib
    return found, None


def _summ(xs):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    return dict(n=len(xs), min=round(xs[0], 3), med=round(xs[len(xs) // 2], 3), max=round(xs[-1], 3),
                mean=round(sum(xs) / len(xs), 3))


def _agg_rec(recs, idx):
    """[(name, t_rel, dispatch_ms, sync_ms)] по кроках → {name: зведення}."""
    by = {}
    for rec in recs:
        per = {}
        for r in rec:
            if r[idx] is not None:
                per[r[0]] = per.get(r[0], 0.0) + r[idx]
        for k, v in per.items():
            by.setdefault(k, []).append(v)
    return {k: _summ(v) for k, v in sorted(by.items(), key=lambda kv: -np.median(kv[1]))}


class EnvSet:
    """Набір прапорців середовища на час виклику (os.environ: ключі known); env=None — нічого не міняти."""

    def __init__(self, env, known):
        self.env, self.known, self.saved = env, known, None

    def __enter__(self):
        if self.env is None:
            return self
        self.saved = {k: os.environ.get(k) for k in self.known}
        for k in self.known:
            os.environ.pop(k, None)
        os.environ.update({k: str(v) for k, v in self.env.items()})
        return self

    def __exit__(self, *exc):
        if self.saved is None:
            return False
        for k, v in self.saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self.saved = None
        return False


def _profile(a, emit, label, one_fn, lib, syms):
    """Профіль пристрою на 2 кроки в цьому ж процесі: jax.profiler.trace з NEURON_RT_INSPECT_DEVICE_PROFILE=1 і
    NEURON_RT_INSPECT_OUTPUT_DIR (документація Neuron: без NEURON_RT_INSPECT_ENABLE); запасний — nrt_inspect_begin/stop."""
    if not a.perf_inspect_dir:
        emit(ev="perf_inspect", set=label, skipped=True)
        return
    import jax
    d = os.path.join(a.perf_inspect_dir, label)
    os.makedirs(d, exist_ok=True)
    keys = ("NEURON_RT_INSPECT_DEVICE_PROFILE", "NEURON_RT_INSPECT_OUTPUT_DIR")
    old = {k: os.environ.get(k) for k in keys}
    os.environ["NEURON_RT_INSPECT_DEVICE_PROFILE"] = "1"
    os.environ["NEURON_RT_INSPECT_OUTPUT_DIR"] = d
    res = {"set": label, "dir": d}
    t0 = pc()
    try:
        with jax.profiler.trace(os.path.join(d, "jax_trace")):
            for _ in range(2):
                one_fn()
        res["jax_trace_s"] = round(pc() - t0, 2)
    except Exception as e:  # noqa: BLE001
        res["jax_trace_exc"] = f"{type(e).__name__}: {e}"[:300]
    n0 = sum(len(f) for _, _, f in os.walk(d))
    if n0 <= 1 and lib is not None and syms.get("nrt_inspect_begin") and syms.get("nrt_inspect_stop"):
        try:
            rc0 = lib.nrt_inspect_begin()
            for _ in range(2):
                one_fn()
            rc1 = lib.nrt_inspect_stop()
            res["nrt_rc"] = (int(rc0), int(rc1))
        except Exception as e2:  # noqa: BLE001
            res["nrt_exc"] = f"{type(e2).__name__}: {e2}"[:300]
    for k, v in old.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    n, sz = 0, 0
    for base, _, files in os.walk(d):
        for fn in files:
            n += 1
            sz += os.path.getsize(os.path.join(base, fn))
    res.update(files=n, mb=round(sz / 2 ** 20, 1), s=round(pc() - t0, 2))
    emit(ev="perf_inspect", **res)


def run(a, emit, jax, ms2, sets, get_batch, lr_of, i, toks, coll=None, chip=None, dq=None, known_env=()):
    """sets: [(назва, step, step_syn, state, env або None)] — перший набір головний (його стан повертається).
    → (state першого набору, i). N = a.perf_diag кроків у кожному режимі."""
    import jax as _jax
    from memarch_jax import fast_flags as _ff
    N = int(a.perf_diag)
    K = int(getattr(a, "perf_iso_reps", 5))
    tr = Tracer()
    main = sets[0][0]
    for lab, st_, sy_, _, _ in sets:
        install(tr, [st_, sy_], ms2, prefix="" if lab == main else lab + ":")
    syms, lib = nrt_symbols()
    emit(ev="perf_env", N=N, K=K, split=bool(a.split), nrt_symbols=syms, sets=[s_[0] for s_ in sets],
         set_env={s_[0]: s_[4] for s_ in sets},
         env={k: v for k, v in os.environ.items() if k.startswith(("NEURON", "XLA", "MEMARCH", "R", "JAX"))
              and len(k) < 40 and k.isupper()},
         programs=sorted(tr.fns))
    emit(ev="perf_mem", when="before", **mem_snapshot(jax))
    cache0 = cache_sizes(tr)
    comp_ev = []

    def _lis(name, dur, *args, **kw):
        if "compil" in name or "trac" in name or "lower" in name:
            comp_ev.append((name, round(float(dur), 3)))
    try:
        jax.monitoring.register_event_duration_secs_listener(_lis)
    except Exception:  # noqa: BLE001
        pass
    from memarch_jax import nki_serial
    nki_serial.stats_reset()
    states = {s_[0]: s_[3] for s_ in sets}
    cur = {"i": i}

    for lab, step, step_syn, _, env in sets:
        def one(mode, split, stats, timing=False, lab=lab, step=step, step_syn=step_syn, env=env):
            tw0 = pc()
            qn = dq.qsize() if dq is not None else None
            b, _, _ = get_batch()
            tb = pc()
            b = dict(b, lr=lr_of(cur["i"]))
            fn = step_syn if b["_syn"] else step
            with _ff.thread_env(env):
                tr.begin(mode)
                ts = pc()
                states[lab], m = fn(states[lab], b, timing=timing, split=split, stats=stats)
                te = pc()
            cur["i"] += 1
            rec = list(tr.rec)
            last_disp = max((r[1] + r[2] for r in rec), default=0.0)
            out = dict(set=lab, i=cur["i"], syn=b["_syn"], batch_wait_ms=round((tb - tw0) * 1e3, 3), queue_len=qn,
                       step_call_ms=round((te - ts) * 1e3, 3), last_dispatch_end_ms=round(last_disp, 3),
                       wait_after_dispatch_ms=round((te - ts) * 1e3 - last_disp, 3),
                       dispatch_sum_ms=round(sum(r[2] for r in rec), 3),
                       sync_sum_ms=round(sum(r[3] for r in rec if r[3] is not None), 3) if mode == "sync" else None,
                       progs=rec, loss=m["loss"])
            if timing:
                out["phase_ms"] = {k: round(v * 1e3, 2) for k, v in m["phase_s"].items()}
            return out, rec

        tr.mode = "off"
        t_set = pc()
        for _ in range(3):                                     # розгін (перші виклики після компіляції)
            one("off", bool(a.split), False)
        walls, recs_a, t_prev = [], [], pc()
        for k in range(N):                                     # як у тренуванні, без синхрону
            o, rec = one("dispatch", bool(a.split), False)
            now = pc()
            o["wall_ms"] = round((now - t_prev) * 1e3, 3)
            t_prev = now
            if not o["syn"]:
                walls.append(o["wall_ms"])
            recs_a.append(rec)
            emit(ev="perf_async", k=k, **o)
        for k in range(max(2, N // 4)):                        # кроки зі статистиками (логування)
            o, _ = one("dispatch", bool(a.split), True)
            emit(ev="perf_async_stats", k=k, **{kk: v for kk, v in o.items() if kk != "progs"})
        recs_s = []
        for k in range(N):                                     # синхрон після кожної програми + фази
            o, rec = one("sync", bool(a.split), False, timing=True)
            recs_s.append(rec)
            emit(ev="perf_sync", k=k, **o)
        for k in range(2):                                     # цілий стовбур (кроки rope_stats)
            o, _ = one("sync", False, False, timing=True)
            emit(ev="perf_sync_nosplit", k=k, **o)
        if lab == main:                                        # хост-профіль — головний набір
            prof = cProfile.Profile()
            prof.enable()
            for _ in range(3):
                one("off", bool(a.split), False)
            prof.disable()
            for key in ("cumulative", "tottime"):
                s_ = io.StringIO()
                pstats.Stats(prof, stream=s_).sort_stats(key).print_stats(30)
                emit(ev="perf_hostprof", set=lab, sort=key, text=s_.getvalue()[-12000:])
        tr.args = {}                                           # кожна програма окремо на тих самих входах
        tr.mode = "capture"
        one("capture", bool(a.split), False)
        one("capture", bool(a.split), True)
        tr.mode = "off"
        iso = {}
        with _ff.thread_env(env):
            for name, (args_, kw_) in sorted(tr.args.items()):
                f = tr.fns.get(name)
                if f is None or name.endswith(("put", "opt.host_mean")):
                    continue
                try:
                    ts_, ds_ = [], []
                    for _ in range(K):
                        t0 = pc()
                        out = f(*args_, **kw_)
                        t1 = pc()
                        _jax.block_until_ready(out)
                        ts_.append((pc() - t0) * 1e3)
                        ds_.append((t1 - t0) * 1e3)
                        del out
                    t0 = pc()
                    outs = [f(*args_, **kw_) for _ in range(K)]
                    t1 = pc()
                    _jax.block_until_ready(outs)
                    pipe = ((pc() - t0) * 1e3) / K
                    del outs
                    iso[name] = dict(sync=_summ(ts_), dispatch=_summ(ds_), pipelined_per_call_ms=round(pipe, 3),
                                     enqueue_K_ms=round((t1 - t0) * 1e3, 3))
                except Exception as e:  # noqa: BLE001
                    iso[name] = {"exc": f"{type(e).__name__}: {e}"[:300]}
                emit(ev="perf_iso", set=lab, prog=name, **iso[name])
        tr.args = {}
        _profile(a, emit, lab, lambda one=one: one("off", bool(a.split), False), lib, syms)
        cnt = {}
        for r in (recs_s[-1] if recs_s else []):
            cnt[r[0]] = cnt.get(r[0], 0) + 1
        wmed = float(np.median(walls)) if walls else float("nan")
        sync_tot = float(np.median([sum(r[3] for r in rec if r[3] is not None) for rec in recs_s])) if recs_s else None
        emit(ev="perf_summary", set=lab, s=round(pc() - t_set, 1), async_wall_ms_med=round(wmed, 2),
             tok_s=round(toks / (wmed / 1e3), 1) if wmed == wmed else None,
             sync_sum_ms_med=None if sync_tot is None else round(sync_tot, 2),
             async_dispatch_by_prog=_agg_rec(recs_a, 2), sync_by_prog=_agg_rec(recs_s, 3),
             iso_sync_med={k: (v.get("sync") or {}).get("med") for k, v in iso.items()},
             iso_pipelined={k: v.get("pipelined_per_call_ms") for k, v in iso.items()},
             iso_calls_per_step=cnt,
             iso_sum_weighted_ms=round(sum(((iso.get(k) or {}).get("sync") or {}).get("med", 0.0) * c
                                           for k, c in cnt.items()), 2))
    # ---- програми колективів (самоперевірка), якщо скомпільовані
    for src, dd in (("coll", coll or {}), ("chip", chip or {})):
        for nm, val in dd.items():
            fn_ = val[0] if isinstance(val, tuple) else val
            try:
                ts_ = []
                for _ in range(K):
                    t0 = pc()
                    _jax.block_until_ready(fn_())
                    ts_.append((pc() - t0) * 1e3)
                emit(ev="perf_coll", src=src, prog=nm, sync=_summ(ts_))
            except Exception as e:  # noqa: BLE001
                emit(ev="perf_coll", src=src, prog=nm, exc=f"{type(e).__name__}: {e}"[:300])
    emit(ev="perf_mem", when="after", **mem_snapshot(jax))
    cache1 = cache_sizes(tr)
    emit(ev="perf_cache", before=cache0, after=cache1,
         grew={k: (cache0.get(k), v) for k, v in cache1.items() if cache0.get(k) != v},
         compile_events=comp_ev[:200], n_compile_events=len(comp_ev))
    emit(ev="perf_nki", **nki_serial.stats())
    tr.mode = "off"
    return states[main], cur["i"]
