"""Діагностика правок стовбура для спільного запуску на чипі trn2 (за прапорцем TRUNK_DIAG=1;
без прапорця — побітово як було, 0 додаткових операцій у HLO).

Режим 1 (автоматично в живому тренуванні при TRUNK_DIAG=1 / --fast_env TRUNK_DIAG=1):
  • emit_trace_summary(): 1 рядок JSON (ev="trunk_diag_trace") у живий лог під час трасування forward_trunk —
    активні прапорці TRUNK_ENV, придатність кожного NKI-ядра, стан RAC=1 (A) і RFE=1 (FP8 e5m2); 0 мс на чипі.
  • add_health_stats(): чисті JAX-скаляри у ts["stats"] (td_h_rms, td_h_max, td_h_bad, td_rac_sat, td_own_span,
    td_own_nonmono) — 100% сумісні з neuronx-cc (без host-callback), повністю прибираються DCE у trunk_h (0.0 мс)
    і автоматично пишуться в живий лог на кроках статистик (<0.1 мс).

Режим 2 (окремий ~20 с прогін на чипі перед/після кроку, у межах частки 15 хв):
  PYTHONIOENCODING=utf-8 python -m memarch_jax.trunk_diag [--init PATH] [--steps 2] [--reps 5] [--log PATH] [--smoke]
  Друкує JSON-події ev="trunk_diag_*" у живий лог (stdout + --log):
    • trunk_diag_env     — бекенд, пристрої, форми, активні прапорці;
    • trunk_diag_kernels — чистий час на чипі (min/med/max мс) 4 етапів trunk_h (emb, light_a, anchors, full)
                           та всіх 8 LNC=2 NKI-ядер (ce_ms2, fwd_only_v5, ptr_cons_v7, rope_route_v3,
                           rope_read_v7, linear_e5m2_up, qkv_rope_e5m2, o_res_ht_e5m2);
    • trunk_diag_parity  — 3-стороннє звіряння на 1–2 кроках (XLA OFF vs TRUNK_EXACT_ENV vs TRUNK_ENV +RAC+RFE):
                           час (мс), h_cos/h_rel/h_max/h_bad, lh_cos, c1_mis, on_mis, g_max, ptr_frac,
                           rope_anchors/rac_sat/own_span/own_nonmono, rope_share, s_max + ізольована дельта FP8;
    • trunk_diag_summary — ok (true/false), перелік попереджень alerts, сумарний час виконання (с).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import jax
import jax.numpy as jnp

from . import fast_flags

F32 = jnp.float32
BF = jnp.bfloat16
_TRACED_SIGS: set = set()


def enabled() -> bool:
    return os.environ.get("TRUNK_DIAG", "0") == "1"


def _emit(logf, **kw):
    kw["t"] = round(time.time(), 2)
    line = json.dumps(kw, ensure_ascii=False, default=float)
    print(line, flush=True)
    if logf is not None:
        logf.write(line + "\n")
        logf.flush()
        os.fsync(logf.fileno())


def emit_trace_summary(cfg, T: int, rope_cap_eff: float, n_la: int, n_lb: int):
    """Друкує 1 JSON-рядок під час трасування forward_trunk (лише при TRUNK_DIAG=1; 0 HLO-операцій, 0 мс на чипі)."""
    if not enabled():
        return
    act = {k: os.environ.get(k, "0") for k in (
        "RCE", "RNL", "RNR", "RRT", "RQP", "RAC", "RFE", "RMX2", "RKT", "RCP", "RLW", "RLF", "RL4",
    )}
    sig = (T, cfg.d, cfg.heads, cfg.window, int(round(T * rope_cap_eff)), tuple(sorted(act.items())))
    if sig in _TRACED_SIGS:
        return
    _TRACED_SIGS.add(sig)
    from . import trunk_nki
    hd = cfg.d // cfg.heads
    A_eff = max(1, round(T * rope_cap_eff))
    _emit(
        None,
        ev="trunk_diag_trace",
        T=int(T),
        D=int(cfg.d),
        H=int(cfg.heads),
        hd=int(hd),
        W_local=int(cfg.window),
        W_rope=int(getattr(cfg, "rope_win", 64)),
        A_eff=int(A_eff),
        n_light_a=int(n_la),
        n_light_b=int(n_lb),
        nki_active=bool(trunk_nki._trunk_nki_active()),
        rfe_fp8=bool(act["RFE"] == "1"),
        rac_a1024=bool(act["RAC"] == "1"),
        flags=act,
    )


def add_health_stats(stats: dict, h, rp, rope_cap_eff: float, T: int):
    """Чисті JAX-скаляри здоров'я стовбура (лише при TRUNK_DIAG=1; DCE-нульова ціна у trunk_h, <0.1 мс у trunk)."""
    if not enabled():
        return
    hf = h.astype(F32)
    stats["td_h_rms"] = jax.lax.stop_gradient(jnp.sqrt(jnp.mean(hf * hf)))
    stats["td_h_max"] = jax.lax.stop_gradient(jnp.max(jnp.abs(hf)))
    stats["td_h_bad"] = jax.lax.stop_gradient(jnp.sum(~jnp.isfinite(hf)).astype(F32))
    if rp is not None:
        own, _, avalid = rp
        A_eff = max(1, round(T * rope_cap_eff))
        stats["td_rac_sat"] = jax.lax.stop_gradient(avalid.astype(F32).sum() / F32(A_eff))
        stats["td_own_nonmono"] = jax.lax.stop_gradient(jnp.sum(own[:, 1:] < own[:, :-1]).astype(F32))
        if T % 512 == 0:
            blk = own[0].reshape(T // 512, 512)
            stats["td_own_span"] = jax.lax.stop_gradient(jnp.max(blk.max(axis=1) - blk.min(axis=1)).astype(F32))
        else:
            stats["td_own_span"] = F32(0.0)


def _metrics(a, b):
    a64 = np.asarray(a, np.float64).ravel()
    b64 = np.asarray(b, np.float64).ravel()
    diff = np.abs(a64 - b64)
    mx = float(diff.max()) if diff.size else 0.0
    rel = mx / (float(np.abs(b64).max()) + 1e-30)
    na, nb = float(np.linalg.norm(a64)), float(np.linalg.norm(b64))
    cos = float(np.dot(a64, b64) / (na * nb + 1e-30)) if (na > 0 and nb > 0) else 1.0
    bad = int(np.sum(~np.isfinite(a64)))
    return dict(cos=round(cos, 6), rel=round(rel, 6), max=round(mx, 6), bad=bad)


def _time_fn(fn, args, reps: int):
    jax.block_until_ready(fn(*args))
    ts = []
    for _ in range(max(1, reps)):
        t0 = time.perf_counter()
        out = fn(*args)
        jax.block_until_ready(out)
        ts.append((time.perf_counter() - t0) * 1e3)
    ts.sort()
    return dict(min=round(ts[0], 3), med=round(ts[len(ts) // 2], 3), max=round(ts[-1], 3), n=len(ts))


def _build_fixture(smoke: bool, init_dir: str, T_override: int):
    from trn import bench_trn as bt, bench2, main5
    from . import induct, model, prims

    if init_dir:
        from trn import ckpt_trn as ck
        items, meta = ck.read_local(init_dir)
        tree = ck.unflatten(items)
        p = tree["params"]
        tau = jnp.asarray(tree["tau"], F32)
        lt = np.load(os.path.join(init_dir, "lock_trust.npy"))
        counts = np.load(os.path.join(init_dir, "counts.npy"))
        extra = dict(rope_read="v5", **main5.cfg_extra())
        extra.update(bench2.VARIANTS["t1f_tail_v3"])
        extra["rope_doc_eos"] = 131072
        extra.update(mix_ctx=True, ptr_copy=True, ptr_gate_learn=True, row_loop=False)
        T = int(T_override or 8192)
        cfg = bt.make_cfg("full", B=1, T=T, M=1, E=128, dtype="bf16", attn="block", extra=extra)
        consts = model.build_consts(cfg, counts, lt)
        bufs = [sub["buf"] for sub in meta["data_state"]["subs"]]
        toks = [tok for b in bufs for tok in b]
        xs = []
        for si in range(2):
            off = si * (T // 2) if len(toks) < (si + 1) * (T + 1) else si * T
            arr = np.asarray(toks[off:off + T], dtype=np.int32)[None, :]
            if arr.shape[1] < T:
                arr = np.resize(arr, (1, T))
            c, on, bk, src = induct.induct_raw(arr, cfg.V, consts["lock_bucket"])
            prep = dict(cand=jnp.asarray(c, jnp.int32), on=jnp.asarray(on),
                        bk=jnp.asarray(bk, jnp.int32), src=jnp.asarray(src, jnp.int32))
            xs.append((jnp.asarray(arr, jnp.int32), prep))
        return cfg, consts, p, tau, xs

    if smoke:
        T, D, H, V, W_loc, qb, ch = 256, 256, 2, 512, 128, 128, 256
    else:
        T = int(T_override or 8192)
        D, H, V, W_loc, qb, ch = 2560, 10, 131328, 2048, 1024, 16416
    extra = dict(
        V=V, short_v=min(1024, V // 2), d=D, head_dim=D // H, light_ffn=2.0,
        light_a=2, light_b=2, final=1,
        window=W_loc, trunk_attn="trunk_fast", attn_pv="f32",
        rope=True, rope_layers=1, rope_win=64, rope_k=12 if not smoke else 4,
        rope_links=8 if not smoke else 4, rope_span_cap=64,
        rope_cap=0.0, frac=0.0625, cap=0.25,
        rope_read="v5", rope_v4_qb=qb, rope_v5_groups=4 if not smoke else 2, rope_pv="f32",
        rope_route="exact", rope_route_rot=False, rope_rgrad=True, rope_anchor_top=True,
        rope_doc_eos=3, ce_chunk=ch,
        ptr_copy=True, ptr_min_dist=6, ptr_rtr=False, ptr_cons=True,
        ptr_win_heads=min(5, H), ptr_win_weights=(1.0, 1.0, 1.0, 1.0, 0.5)[:min(5, H)],
        ptr_next_heads=(1, 3) if H >= 4 else (1,),
        ptr_rope_heads=(7, 9) if H >= 10 else (0, H - 1),
        mix_ctx=True, prev_in=True, fish_n=1, fish_moe=1, fish_kinds=4,
    )
    cfg = bt.make_cfg("small" if smoke else "full", B=1, T=T, M=1, E=4, dtype="bf16", attn="block", extra=extra)
    consts, lt = bt.make_consts(cfg)
    p = prims.cast_tree(model.init_params(jax.random.PRNGKey(0), cfg, lt), cfg.cdt)
    tau_v = float(np.log(cfg.V) + 0.15)
    tau = jnp.asarray([tau_v, tau_v], F32)
    rng = np.random.default_rng(7)
    xs = []
    for _ in range(2):
        arr = rng.integers(4, cfg.V - 2, (1, T), dtype=np.int32)
        arr[:, 0] = 3
        prep = model.make_prep(arr, cfg, consts)
        xs.append((jnp.asarray(arr, jnp.int32), prep))
    return cfg, consts, p, tau, xs


def _run_kernel_timings(emit, cfg, reps: int, smoke: bool):
    """Ізольований замір часу на чипі кожного з 8 LNC=2 NKI-ядер стовбура (лише коли доступний nki/neuron)."""
    from . import trunk_nki
    if smoke or not trunk_nki._trunk_nki_active():
        emit(ev="trunk_diag_kernels", skipped=True, reason="smoke_or_non_neuron_backend")
        return {}
    from . import celse_nki
    fwd_only, ptr_kern, rope_blk, route_blk, lin_e5m2, qkv_rope, o_res_ht = trunk_nki._get_kernels()
    T, D, H = cfg.T, cfg.d, cfg.heads
    hd = D // H
    hid = cfg.light_hid
    q = jnp.zeros((H * T, hd), BF)
    okp = jnp.zeros((1, T + cfg.window), F32)
    x_2d = jnp.zeros((T, D), BF)
    w_qkv = jnp.zeros((3 * D, D), BF)
    w_o = jnp.zeros((D, D), BF)
    w_up = jnp.zeros((hid, D), BF)
    nw = jnp.ones((1, D), BF)
    cs = jnp.ones((T, hd // 2), F32)
    Q, A, L, K_r = int(cfg.rope_v4_qb), 1024, int(cfg.rope_links), int(cfg.rope_k)
    q_b = jnp.zeros((H * Q, hd), BF)
    kl_b = jnp.zeros((H * L * A, hd), BF)
    bm_b = jnp.zeros((H * Q * A,), F32)
    ab_b = jnp.zeros((1, T // 512), jnp.int32)
    ow_b = jnp.zeros((1, T), jnp.uint32)
    ok_b = jnp.ones((1, T), F32)
    nx_b = jnp.zeros((1, A), F32)
    dq_b = jnp.zeros((Q, 1), F32)
    sc = float(1.0 / np.sqrt(hd))
    ch = int(cfg.ce_chunk)
    nc = cfg.V // ch
    res = {}
    cases = [
        ("ce_ms2[2]", jax.jit(lambda a, b: celse_nki.ce_ms2[2](a, b)),
         (jnp.zeros((128, T), BF), jnp.zeros((nc, 128, ch), BF))),
        ("fwd_only_v5[2]", jax.jit(lambda a, b, c: fwd_only[2](a, b, c, H, T, cfg.window, sc)), (q, q, q)),
        ("ptr_cons_v7[2]", jax.jit(lambda a, b, c, d, e: ptr_kern[2](a, b, c, d, e, H, T, cfg.window, 5, 6, 10, 16, 0.7, sc)),
         (q, q, q, okp, okp)),
        ("rope_route_v3[2]", jax.jit(lambda a, b, c, d, e: route_blk[2](a, b, c, d, e, H, Q, A, A, L, K_r, Q, 1, 1.0, 1, sc)),
         (q_b, kl_b, nx_b, nx_b, dq_b)),
        ("rope_read_v7[2]_blk7", jax.jit(lambda a, b, c, d, e, f, g: rope_blk[2](a, b, c, d, e, f, g, H, Q, T, T - Q, A, cfg.rope_win, 7, 9, sc)),
         (q_b, q, q, bm_b, ab_b, ow_b, ok_b)),
        ("lin_e5m2_up[2]", jax.jit(lambda a, b, c: lin_e5m2[2](a, b, c, 1, 1, 0)), (x_2d, w_up, nw)),
        ("qkv_rope_e5m2[2]", jax.jit(lambda a, b, c, d, e: qkv_rope[2](a, b, c, d, e, H, hd, 1, 1.0)), (x_2d, w_qkv, nw, cs, cs)),
        ("o_res_ht_e5m2[2]", jax.jit(lambda a, b, c: o_res_ht[2](a, b, c, H, T, hd)), (q, w_o, x_2d)),
    ]
    for nm, fn, args in cases:
        try:
            res[nm] = _time_fn(fn, args, reps)
        except Exception as exc:  # noqa: BLE001
            res[nm] = {"err": f"{type(exc).__name__}: {exc}"[:200]}
    emit(ev="trunk_diag_kernels", kernels=res)
    return res


def run_cli(argv=None) -> int:
    ap = argparse.ArgumentParser(description="On-chip trunk diagnostic (TRUNK_DIAG)")
    ap.add_argument("--init", default="", help="Шлях до локального чекпойнта (напр. trn_init39000); порожньо — синтетика")
    ap.add_argument("--T", type=int, default=0, help="Перевизначити T (0 — за замовчуванням 8192 або 256 у --smoke)")
    ap.add_argument("--steps", type=int, default=2, help="Кількість кроків для 3-стороннього звіряння (1–2)")
    ap.add_argument("--reps", type=int, default=5, help="Повторів для виміру часу ядер і етапів")
    ap.add_argument("--log", default="", help="Опційний JSONL-файл живого логу")
    ap.add_argument("--smoke", action="store_true", help="Швидкий димовий тест на CPU (T=256, D=256)")
    args = ap.parse_args(argv)

    fast_flags.install_thread_env()
    t0 = time.perf_counter()
    logf = open(args.log, "a", encoding="utf-8") if args.log else None
    emit = lambda **kw: _emit(logf, **kw)
    try:
        from . import model
        devs = jax.devices()
        backend = devs[0].platform if devs else "unknown"
        cfg, consts, p, tau, xs = _build_fixture(args.smoke, args.init, args.T)
        emit(ev="trunk_diag_env", backend=backend, n_dev=len(devs), T=cfg.T, D=cfg.d, H=cfg.heads, V=cfg.V,
             smoke=bool(args.smoke), init=bool(args.init), trunk_env=fast_flags.TRUNK_ENV,
             trunk_exact_env=fast_flags.TRUNK_EXACT_ENV)

        # 1) Час 4 етапів trunk_h (TRUNK_ENV) + 8 NKI-ядер
        stages = {}
        with fast_flags.thread_env(dict(fast_flags.TRUNK_ENV, TRUNK_DIAG="1")):
            x0, pr0 = xs[0]
            for st_name in ("emb", "light_a", "anchors", None):
                lab = st_name or "full_trunk"
                fn_s = jax.jit(lambda x_, pr_, _s=st_name: model.forward_trunk(
                    p, consts, x_, pr_, tau, cfg, train=False, _stop=_s))
                stages[lab] = _time_fn(fn_s, (x0, pr0), 2 if args.smoke else args.reps)
            emit(ev="trunk_diag_stages", stages=stages)
            _run_kernel_timings(emit, cfg, args.reps, args.smoke)

        # 2) 3-стороннє звіряння на 1–2 кроках: XLA OFF vs TRUNK_EXACT_ENV vs TRUNK_ENV (+RAC+RFE FP8)
        modes = [
            ("xla_off", {}),
            ("trunk_exact", dict(fast_flags.TRUNK_EXACT_ENV, TRUNK_DIAG="1")),
            ("trunk_env_fp8", dict(fast_flags.TRUNK_ENV, TRUNK_DIAG="1")),
        ]
        compiled = {}
        for mname, menv in modes:
            with fast_flags.thread_env(menv):
                fn = jax.jit(lambda x_, pr_: model.forward_trunk(p, consts, x_, pr_, tau, cfg, train=False))
                jax.block_until_ready(fn(*xs[0]))
                compiled[mname] = (fn, menv)

        alerts = []
        n_steps = max(1, min(int(args.steps), len(xs)))
        for si in range(n_steps):
            xi, pri = xs[si]
            outs = {}
            ms_map = {}
            for mname, (fn, menv) in compiled.items():
                with fast_flags.thread_env(menv):
                    ts0 = time.perf_counter()
                    o = fn(xi, pri)
                    jax.block_until_ready(o)
                    ms_map[mname] = round((time.perf_counter() - ts0) * 1e3, 3)
                    outs[mname] = o

            ref = outs["xla_off"]
            ex = outs["trunk_exact"]
            fp = outs["trunk_env_fp8"]
            m_ex_h = _metrics(ex["h"], ref["h"])
            m_fp_h = _metrics(fp["h"], ref["h"])
            m_fp_vs_ex = _metrics(fp["h"], ex["h"])
            m_fp_lh = _metrics(fp["lh"], ref["lh"])
            m_fp_s = _metrics(fp["s_"][:, 1:], ref["s_"][:, 1:])
            c1_ex_mis = int(np.sum(np.asarray(ex["c1"]) != np.asarray(ref["c1"])))
            c1_fp_mis = int(np.sum(np.asarray(fp["c1"]) != np.asarray(ref["c1"])))
            on_fp_mis = int(np.sum(np.asarray(fp["on_mix"]) != np.asarray(ref["on_mix"])))
            st_fp = {k: round(float(v), 5) for k, v in fp["stats"].items() if k in (
                "rope_anchors", "rope_share", "ptr_frac", "td_h_rms", "td_h_max",
                "td_h_bad", "td_rac_sat", "td_own_span", "td_own_nonmono",
            )}
            if m_ex_h["bad"] > 0 or m_fp_h["bad"] > 0:
                alerts.append(f"step{si}:NaN_or_Inf_in_h")
            if st_fp.get("td_own_nonmono", 0.0) > 0:
                alerts.append(f"step{si}:own_non_monotonic")
            if st_fp.get("td_own_span", 0.0) >= 511:
                alerts.append(f"step{si}:own_span_ge_511")
            if st_fp.get("td_rac_sat", 0.0) > 0.95:
                alerts.append(f"step{si}:rac_A1024_near_saturation({st_fp['td_rac_sat']})")
            if m_ex_h["cos"] < 0.999:
                alerts.append(f"step{si}:exact_h_cos_low({m_ex_h['cos']})")
            if m_fp_h["cos"] < 0.990:
                alerts.append(f"step{si}:fp8_h_cos_low({m_fp_h['cos']})")
            emit(
                ev="trunk_diag_parity",
                step=si,
                ms=ms_map,
                exact_vs_xla=dict(h=m_ex_h, c1_mis=c1_ex_mis),
                fp8_vs_xla=dict(h=m_fp_h, lh=m_fp_lh, s=m_fp_s, c1_mis=c1_fp_mis, on_mis=on_fp_mis),
                fp8_delta_vs_exact=m_fp_vs_ex,
                ref_ptr_frac=round(float(ref["stats"].get("ptr_frac", 0.0)), 5),
                fp8_stats=st_fp,
            )

        emit(ev="trunk_diag_summary", ok=(len(alerts) == 0), alerts=alerts, exec_s=round(time.perf_counter() - t0, 2))
        return 0 if not alerts else 1
    finally:
        if logf is not None:
            logf.close()


if __name__ == "__main__":
    raise SystemExit(run_cli())
