"""Замір кроку v2 (trn/meshstep2.py) на сітці W ядер — сесія 10. Набір головного прогону (main5) увімкнено весь.

Варіанти (відрізняються ЛИШЕ блоками стовбура й хвоста; фішки й увесь Instinct — спільні, компілюються раз):
  s1   увага як у сесії 9 (block_ref, автодиф), трос v4 з P·v у f32 — та сама точність, що в сесії 9
  s1f  увага block_attn (власний VJP з перерахунком p — менше пам'яті), точність та сама (f32)
  s1r  точність Pallas-ядер головного прогону на TPU: P·v як bf16(e)·v з f32-накопиченням (увага й трос) — ТАК
       вчилась модель на TPU; потребує «так» Стефана, бо нижче за f32 сесії 9
  s1f_attn, s1f_qkv, s1f_ce  окремі оптимізації хвоста з точністю s1f; s1f_tail — разом
  s1f_tail_compact  s1f_tail + коротша програма CE, коли хост перевірив місткість на всіх ядрах
Порядок: усі блоки всіх варіантів (+ стовбур сесії 9 для діагностики) компілюються ОДНОЧАСНО; далі для кожного
варіанта: --tsteps кроків із синхроном після кожної фази (час фаз, логи, норми градієнтів), --steps кроків без
синхронів (швидкість: стінний час між кінцями кроків, з підготовкою батча на хості у фоні), потім кожен блок
окремо на готових входах (--reps повторів) — сума блоків проти кроку = накладні між блоками.

Рядки json: env, init, compile (кожен блок наживо), compile_all, step (фази), tstep (швидкість), BLOCKS, RESULT2,
TRUNK_S9, SUMMARY."""
import dataclasses
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EOS = 3

VARIANTS = {
    "s1": dict(attn_impl="block"),
    "s1f": dict(attn_impl="block2", attn_pv="f32"),
    "s1r": dict(attn_impl="block2", attn_pv="ref", rope_pv="ref", fish_bwd_bf16=True, fish_yb_bf16=True),
}
TAIL_OPTS = dict(tail_attn_impl="block3", tail_qkv_pack=True, tail_ce_gather=True)
TAIL_OPTS_V2 = dict(tail_attn_impl="block3_opt", tail_qkv_pack=True, tail_ce_gather=True,
                    tail_ce_skip_padding=True, tail_ce_onepass=True, tail_qkv_bwd_pack=True)
TAIL_OPTS_V3 = dict(TAIL_OPTS_V2, tail_attn_impl="block3_nki", tail_ce_nki=True)
TAIL_OPTS_V3R2 = dict(TAIL_OPTS_V3, tail_ce_rare="v2")      # v3, але рідкісний CE — chunk_ce_frozen_w (XLA, без NKI)
# v4 (агент хвоста 23.11): v3 + готові W.T/W[sv_ids]/W[sv_ids].T замороженої голови для ядер CE (без транспонувань W на PE),
# рідкісна CE лише по рядках поза коротким словником, QKV назад з bf16-входами (точні) і f32-накопиченням.
# Потребує TNS=3 у середовищі (статичні ядра tail_nki_static: перерозподіл рушіїв, двопрохідна увага вперед, групове dv/dk; train_trn --tail_opt v4 ставить сам).
TAIL_OPTS_V4 = dict(TAIL_OPTS_V3, tail_ce_wt=True, tail_ce_nr=True, tail_qkv_bwd_bf16=True)
# v5 (агент хвоста 24.11): v4 + назад o/up/down final-блоків з bf16-входами PE (ті самі точні добутки, f32-накопичення);
# середовище: TAIL_ENV_V5 — TNS=3 + TNX=1 (bf16-транспонування ядер DMA-рушієм; train_trn --tail_opt v5 ставить сам).
TAIL_OPTS_V5 = dict(TAIL_OPTS_V4, tail_lin_bf16=True)
TAIL_ENV_V5 = dict(TNS="3", TNX="1")
# v6 (агент хвоста 24.11, третій): v5 + TNA=1 — у ядрах локальної уваги множники PE P·V (уперед), Pᵀ·dO, dSᵀ·Q, dS·K
# (назад) у bf16 з f32-накопиченням, як FlashAttention-2 (softmax, m, l, D, s, dp — f32; виходи o/dq/dk/dv і так bf16).
TAIL_OPTS_V6 = dict(TAIL_OPTS_V5)
# TNE=1 — побітово: пропуск 128-підблоків (запит, ключ) поза вікном у ядрах уваги (їх внески — точні нулі).
# TNA=2 — bf16-множники і вперед, і назад (TNA=1 — лише вперед). perf_sim не моделює fp32-матмули як 1/4 швидкості
# bf16 (на trn2: 79 проти 20 TFLOPS), тож справжній виграш на чипі більший за видимий на ПК.
# TNI=1 / TNL=1 — побітово: входи/виходи ядер уваги в розкладці (T, H·hd) без доповнень (зникають DMA-перестановки XLA);
# TNQ=1 — dx = [dq,dk,dv]·W_qkv назад NKI-ядром (та сама сума bf16-добутків у f32; XLA-версія в блоці 0 впиралась у DMA).
# TNH=1 — побітово: індекси рідкісних CE з хоста (prep["ce_idx"], train_trn), без ~43 вибірок на пристрої.
# TND=1 — побітово: dq ядра уваги назад накопичується в SBUF, без HBM-читання-запису на кожен блок ключів.
# TNZ=1, TNF=1 — побітово: плитки запитів (назад) і блоки ключів (уперед) завантажуються й транспонуються раз, з кешу в SBUF.
TAIL_ENV_V6 = dict(TAIL_ENV_V5, TNA="2", TNE="1", TNI="1", TNL="1", TNQ="1", TNH="1", TND="1", TNZ="1", TNF="1")
VARIANTS.update(s1f_attn=dict(VARIANTS["s1f"], tail_attn_impl=TAIL_OPTS["tail_attn_impl"]),
                s1f_qkv=dict(VARIANTS["s1f"], tail_qkv_pack=True),
                s1f_ce=dict(VARIANTS["s1f"], tail_ce_gather=True),
                s1f_tail=dict(VARIANTS["s1f"], **TAIL_OPTS),
                s1f_tail_compact=dict(VARIANTS["s1f"], **TAIL_OPTS, tail_ce_skip_padding=True),
                s1f_tail_v2=dict(VARIANTS["s1f"], **TAIL_OPTS_V2),
                s1f_tail_v3=dict(VARIANTS["s1f"], **TAIL_OPTS_V3),
                s1f_tail_v3r2=dict(VARIANTS["s1f"], **TAIL_OPTS_V3R2),
                s1f_tail_v4=dict(VARIANTS["s1f"], **TAIL_OPTS_V4),
                s1f_tail_v5=dict(VARIANTS["s1f"], **TAIL_OPTS_V5))
SAME_PRECISION = ("s1", "s1f", "s1f_attn", "s1f_qkv", "s1f_ce", "s1f_tail", "s1f_tail_compact", "s1f_tail_v2", "s1f_tail_v3", "s1f_tail_v3r2", "s1f_tail_v4", "s1f_tail_v5")
# сесія 12 (агент стовбура): швидкий стовбур — та сама математика (tests/test_trunk_fast.py). FAST: трос v5 (частка
# троса без проходу по (H,Q,T), без «×sc», «+lbias», масок вікна на всьому T), якорі й квантиль без top_k, увага
# легких блоків стовбура block_fast (лише вперед: стовбур заморожений). t0* — лише ПОБІТОВІ заміни (вихід стовбура
# той самий до біта); t1* — FAST (±1 молодший біт bf16 частини h: порядок f32-сум у тросі, як v3↔v4);
# t1d — ще й без ділення ймовірностей; t1g/t1g4 — далека зона троса 2/4 групами зі своїм префіксом ключів.
FAST = dict(rope_read="v5", rope_anchor_notopk=True, rope_quantile_radix=True, trunk_attn="trunk_fast")
EXACT = dict(rope_anchor_notopk=True, rope_quantile_radix=True, trunk_attn="trunk_fast")
VARIANTS.update(t0=dict(VARIANTS["s1"], **EXACT), t0f=dict(VARIANTS["s1f"], **EXACT),
                t1=dict(VARIANTS["s1"], **FAST), t1f=dict(VARIANTS["s1f"], **FAST), t1r=dict(VARIANTS["s1r"], **FAST),
                t1d=dict(VARIANTS["s1"], **dict(FAST, trunk_attn="trunk_fast_nd", rope_v5_nodiv=True)),
                t1g=dict(VARIANTS["s1"], rope_v5_groups=2, **FAST), t1g4=dict(VARIANTS["s1"], rope_v5_groups=4, **FAST),
                t1v=dict(VARIANTS["s1f"], rope_read="v5"))           # лише трос v5 (для розкладу виграшу)
SAME_PRECISION = tuple(SAME_PRECISION) + ("t0", "t0f", "t1", "t1f", "t1d", "t1g", "t1g4", "t1v")
for _k in [k for k in VARIANTS if k.startswith("s1f_")]:      # оптимізації хвоста/фішок + швидкий стовбур
    VARIANTS["t1f_" + _k[4:]] = dict(VARIANTS[_k], **FAST)
    if _k in SAME_PRECISION:
        SAME_PRECISION = SAME_PRECISION + ("t1f_" + _k[4:],)
VARIANT_BLOCKS = ("trunk", "tail", "tail_compact")


def main2(a, emit, backend, extra):
    import numpy as np
    import ml_dtypes
    import jax
    from jax.sharding import PartitionSpec as P
    from memarch_jax import instinct
    from trn import bench_trn as bt, meshstep as ms, meshstep2 as ms2, main5, hostprep
    W = a.mesh
    devs = jax.devices()
    assert W <= len(devs), (W, len(devs))
    mesh = ms.make_mesh(devs[:W])
    vnames = [v for v in a.variants.split(",") if v]
    cfgs = {v: bt.make_cfg(a.size, a.B, a.T, a.M, a.E, a.hf, a.topk, a.cap, a.dtype, a.attn, dict(extra, **VARIANTS[v]))
            for v in vnames}
    cfg = cfgs[vnames[0]]
    T, V, M, E, d, HF = cfg.T, cfg.V, a.M, a.E, cfg.d, cfg.fish_hf
    t0 = time.perf_counter()
    consts, lt = bt.make_consts(cfg)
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
    rest = ms.put(jax.tree_util.tree_map_with_path(fill, bt.trunk_shapes(cfg, lt)), mesh, R)
    up0 = (g0.standard_normal((d, HF), np.float32) * d ** -0.5).astype(np_dt)
    dn0 = (g0.standard_normal((HF, d), np.float32) * HF ** -0.5 * 0.5).astype(np_dt)
    one = {"down": np.broadcast_to(dn0, (E, HF, d)), "norm": np.ones((E, d), np_dt), "up": np.broadcast_to(up0, (E, d, HF))}
    layers = [ms.put(one, mesh, S) for _ in range(M)]
    routers = [ms.put((g0.standard_normal((d, E), np.float32) * 0.02).astype(np_dt), mesh, R) for _ in range(M)]
    tau = ms.put(np.asarray([7.5, cfg.rope_tau0], np.float32), mesh, R)
    jax.block_until_ready((rest, layers))
    nparam = lambda t: int(sum(np.prod(x.shape) for x in jax.tree_util.tree_leaves(t)))
    emit(ev="init", s=round(time.perf_counter() - t0, 2), params_trunk=nparam(rest), params_fish=nparam(layers), mesh=W,
         fish_per_core=E // W, words_per_core=a.B * T, variants=vnames,
         active_fish_params_per_word=int(M * a.topk * 2 * d * HF))
    icfg = main5.icfg(cfg.dtype)
    steps = {}
    for v in vnames:
        steps[v] = ms2.make_train_step2(cfgs[v], consts, mesh, icfg, rollback=True,
                                        share=steps[vnames[0]] if steps else None)
    check_compact = any(step.block.tail_compact is not None for step in steps.values())
    first = steps[vnames[0]]
    t0 = time.perf_counter()
    ost = first.init_opt(layers, routers)
    jax.block_until_ready(ost["fish"])
    emit(ev="compile", block="opt_init", s=round(time.perf_counter() - t0, 2))
    state = {"rest": rest, "layers": layers, "routers": routers, "tau": tau, "step": 0, "opt": ost}
    toks = W * a.B * T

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
        compact_tail_ce = check_compact and ms2.compact_tail_ce_eligible(xy, prep, cfg, consts)
        t2 = time.perf_counter()
        lr = np.float32(main5.lr_at(i if i < 10_000 else 0))
        batch = {"xy": ms.put(xy.astype(np.int32), mesh, S), "prep": ms.put(prep, mesh, S), "lr": lr, "card": 0,
                 "compact_tail_ce": compact_tail_ce}
        return batch, {"gen_ms": round((t1 - t0) * 1e3, 1), "induct_ms": round((t2 - t1) * 1e3, 1),
                       "put_ms": round((time.perf_counter() - t2) * 1e3, 1)}
    b0, hp0 = make_batch(10_000)
    emit(ev="host_prep", rows=W * a.B, **hp0)

    # ---- перша компіляція: усі блоки всіх варіантів одночасно
    jobs = {}
    for i, v in enumerate(vnames):
        if i == 0:
            only = None
        elif steps[v].block.fish is not steps[vnames[0]].block.fish:      # варіант з іншими прапорцями фішок
            only = tuple(VARIANT_BLOCKS) + ("fish_fwd", "fish_bwd")
        else:
            only = VARIANT_BLOCKS
        for k, fn in steps[v].warm_jobs(state, b0, only).items():
            jobs[f"{v}.{k}"] = fn
    s9 = honly = None
    if a.diag_s9:
        # діагностика стовбура: (1) стовбур сесії 9 (8 колективів, lh/c1/g на вихід); (2) «лише h» (як заміри частин
        # сесії 9: 224 мс на 64 ядрах проти 599 мс стовбура в кроці) — та сама програма, лише вихід h
        from memarch_jax import model as _model
        s9 = ms.MeshStep(cfgs[vnames[0]], consts, mesh)
        x0 = s9._x(b0["xy"])
        jobs["s9.trunk"] = lambda: s9.trunk(rest, x0, b0["prep"], tau)
        cf0 = cfgs[vnames[0]]
        honly = jax.jit(ms.smap(lambda r_, x_, p_, t_: _model.forward_trunk(r_, consts, x_, p_, t_, cf0, True, False, ms._QDist)["h"],
                                mesh, (R, S, S, R), S))
        jobs["diag.trunk_h_only"] = lambda: honly(rest, x0, b0["prep"], tau)
    diag = {}
    if a.diag_trunk:
        # сесія 12: звідки 591 мс стовбура проти 224 мс «лише h» — та сама програма з різними виходами (бісекція):
        #   h_share   — h + частка троса v4 (where(far,p)·sum по (H,Q,T) у циклі блоків)
        #   noshare   — увесь стовбур кроку (s1.trunk), але частка троса v4 не рахується (rope_share=False)
        #   h_light   — h + доданок легкої голови (без частки)
        #   h_misc    — h + c1/g/sit/поріг/статистики без частки троса
        from memarch_jax import model as _model, ce as _ce
        cf0 = cfgs[vnames[0]]
        cfn = dataclasses.replace(cf0, rope_share=False)

        def mk(cfx, want):
            def f(r_, xy_, p_, t_):
                x_ = xy_[:, :-1]
                ts = _model.forward_trunk(r_, consts, x_, p_, t_, cfx, True, False, ms._QDist)
                out = [ts["h"]]
                if "share" in want:
                    out.append(ts["stats"]["rope_share"][None])
                if "light" in want:
                    y_ = xy_[:, 1:]
                    if "rem" in p_:
                        y_ = jax.numpy.where(p_["rem"] > 0, p_["rem_y"].astype(y_.dtype), y_)
                    out.append(_ce.light_head_aux(ts["lh"], r_["l_head0"], r_["l_head1"], y_, cfx.ce_chunk, None)[None])
                if "misc" in want:
                    st = {k: v for k, v in ts["stats"].items() if not k.startswith("_") and k != "rope_share"}
                    sit = r_["emb"][x_].astype(jax.numpy.float32).mean((0, 1))
                    out += [ts["c1"], ts["g"], ts["rope_tau_new"][None],
                            jax.numpy.concatenate([jax.numpy.stack([jax.numpy.asarray(v, jax.numpy.float32) for v in st.values()]), sit])]
                return tuple(out)
            n_out = 1 + ("share" in want) + ("light" in want) + 4 * ("misc" in want)
            return jax.jit(ms.smap(f, mesh, (R, S, S, R), (S,) * n_out))
        diag = {"h_share": mk(cf0, ("share",)), "h_light": mk(cfn, ("light",)), "h_misc": mk(cfn, ("misc",)),
                "noshare": ms2.make_train_step2(cfn, consts, mesh, icfg, share=first).block.trunk}
        for k_, f_ in diag.items():
            jobs[f"diag.{k_}"] = (lambda f_=f_: f_(rest, b0["xy"], b0["prep"], tau))
    t0 = time.perf_counter()
    times, errs = ms2.run_jobs(jobs, True, emit)
    wall = round(time.perf_counter() - t0, 1)
    per_var = {v: round(max(t for k, t in times.items() if k.startswith(v + ".") or (v != vnames[0] and k.startswith(vnames[0] + ".")
                                                                                      and k.split(".")[1] not in VARIANT_BLOCKS)), 1)
               for v in vnames}
    emit(ev="compile_all", wall_s=wall, sum_s=round(sum(times.values()), 1), errors=errs, per_variant_max_s=per_var,
         le_10min=bool(wall <= 600 and not errs), note="усі варіанти разом; per_variant_max_s — найдовший блок варіанта")
    shared_bad = [k for k in errs if k.startswith(vnames[0] + ".") and k.split(".")[1] not in VARIANT_BLOCKS]
    if shared_bad:
        emit(ev="FATAL", msg="спільний блок не скомпілювався — кроку немає", blocks=shared_bad)
        return
    pf = hostprep.Prefetch(make_batch, depth=3)
    summary = {}
    gstep = 0
    for v in vnames:
        if any(k.startswith(v + ".") for k in errs):
            emit(ev="RESULT2", variant=v, skipped=True, errors={k: e for k, e in errs.items() if k.startswith(v + ".")})
            continue
        try:
            state, gstep, r = _measure(a, emit, v, steps[v], state, pf, gstep, toks, mesh, R)
            summary[v] = r
        except Exception as e:  # noqa: BLE001
            import traceback
            emit(ev="RESULT2", variant=v, failed=True, err=f"{type(e).__name__}: {e}"[:1500], tb=traceback.format_exc()[-1500:])
    pf.close()
    for name, fn_args in (("TRUNK_S9", (s9.trunk, None) if s9 is not None and "s9.trunk" not in errs else None),
                          ("TRUNK_H_ONLY", (honly, None) if honly is not None and "diag.trunk_h_only" not in errs else None)):
        if fn_args is None:
            continue
        try:
            batch, _ = make_batch(20_000)
            x = s9._x(batch["xy"])
            ms_, _ = _reps(fn_args[0], (state["rest"], x, batch["prep"], state["tau"]), a.reps)
            emit(ev=name, ms=ms_, note="окремо на готових входах — порівняти з BLOCKS.trunk і фазою trunk у кроці")
        except Exception as e:  # noqa: BLE001
            emit(ev=name, err=f"{type(e).__name__}: {e}"[:600])
    if diag:
        batch, _ = make_batch(20_001)
        dms = {}
        for k_, f_ in diag.items():
            if f"diag.{k_}" in errs:
                dms[k_] = "err"
                continue
            try:
                dms[k_], _ = _reps(f_, (state["rest"], batch["xy"], batch["prep"], state["tau"]), a.reps)
            except Exception as e:  # noqa: BLE001
                dms[k_] = f"{type(e).__name__}: {e}"[:300]
        emit(ev="TRUNK_DIAG", ms=dms, note="бісекція стовбура: порівняти з TRUNK_H_ONLY (лише h) і BLOCKS.trunk (усе)")
    best_same = max((v for v in summary if v in SAME_PRECISION and summary[v]), key=lambda v: summary[v], default=None)
    emit(ev="SUMMARY", tok_s=summary, best_same_precision=best_same,
         best_same_precision_tok_s=summary.get(best_same) if best_same else None,
         neuron_cc_flags=os.environ.get("NEURON_CC_FLAGS", ""),
         note="s1r — точність ядер TPU головного прогону (bf16(e)·v): лише з «так» Стефана")


def _measure(a, emit, v, step, state, pf, gstep, toks, mesh, R):
    import numpy as np
    from trn import meshstep as ms
    W, E = mesh.devices.size, a.E
    # (а) кроки з синхроном після кожної фази — час фаз і логи
    for i in range(a.tsteps):
        t_wait = time.perf_counter()
        batch, hp = pf.get()
        t_wait = time.perf_counter() - t_wait
        state, m = step(state, batch, timing=True)
        lg = step.logs(m)
        gn = lg["gnorm_fish"][0]
        emit(ev="step", variant=v, i=gstep, loss=m["loss"], loss_host=round(lg["loss_host"], 5),
             terms={k: round(x, 4) for k, x in lg["terms"].items()}, rollback=m.get("rollback"),
             compact_tail_ce=m["compact_tail_ce"],
             phase_ms={k: round(x * 1e3, 1) for k, x in m["phase_s"].items()}, batch_wait_ms=round(t_wait * 1e3, 1),
             host=hp, tok_s_phases=round(toks / m["phase_s"]["total"], 1),
             gnorm={"fish_down_max": float(gn[:, 0].max()), "fish_up_max": float(gn[:, 2].max()),
                    "fish_norm_max": float(gn[:, 1].max()), "fish_dead": int((gn[:, 2] == 0).sum()), "fish_n": int(gn.shape[0])},
             stats={k: round(x, 4) for k, x in lg["stats"].items()})
        gstep += 1
    # (б) швидкість: без синхронів між фазами, хост чекає лише втрату в кінці кроку
    walls, t_last = [], None
    for i in range(a.steps):
        t_wait = time.perf_counter()
        batch, hp = pf.get()
        t_wait = time.perf_counter() - t_wait
        state, m = step(state, batch, timing=False)
        now = time.perf_counter()
        wall_ = (now - t_last) if t_last is not None else None
        t_last = now
        emit(ev="tstep", variant=v, i=gstep, loss=round(m["loss"], 5), wall_ms=None if wall_ is None else round(wall_ * 1e3, 1),
             tok_s=None if wall_ is None else round(toks / wall_, 1), batch_wait_ms=round(t_wait * 1e3, 1),
             rollback=m.get("rollback"), compact_tail_ce=m["compact_tail_ce"])
        if wall_ is not None and i >= 1:
            walls.append(wall_)
        gstep += 1
    med = float(np.median(walls)) if walls else float("nan")
    # (в) кожен блок окремо на готових входах (ті самі скомпільовані програми)
    blk = {}
    try:
        bl, op = step.block, step.opt
        batch, _ = pf.get()
        xy, prep = batch["xy"], batch["prep"]
        rs = lambda f, *args: _reps(f, args, a.reps)
        blk["trunk"], (h, c1, g, rtn, tvec) = rs(bl.trunk, state["rest"], xy, prep, state["tau"])
        capr0 = state.get("capr") or bl.zeros_capr()
        mu0 = state.get("mix_u") if state.get("mix_u") is not None else bl.zeros_mix_u()
        blk["fish_fwd"], (h2, av, ld, res) = rs(bl.fish, state["layers"][0], state["routers"][0], h, xy, capr0[0])
        tail = bl.tail_program(batch["compact_tail_ce"])
        blk["tail"], (dh, rvec, tau2, du) = rs(tail, state["rest"], h2, c1, g, state["tau"], rtn, xy, prep, mu0)
        blk["fish_bwd"], (gfl, gw, dh2, gn) = rs(bl.fish_bwd, state["layers"][0], state["routers"][0], h, xy, dh, res)
        sc = ms.put(np.asarray([1e-4, 0.0], np.float32), mesh, R)
        blk["opt_prep"], (small, loss_d, _cp) = rs(op.prep, state["opt"]["small"], sc, tvec, rvec, av, capr0)
        mm, cs = state["opt"]["fish"][0]
        blk["opt_fish"], up = rs(op.upd_fish, state["layers"][0], gfl, mm, cs, small, sc, np.int32(0))
        rr = state["opt"]["router"][0]
        from trn import opt_split as osp
        blk["opt_router"], ur = rs(op.upd_router, {"w": state["routers"][0]}, {"w": gw}, *rr, small,
                                   np.int32(osp.router_off(op.NF, 0)), np.int32(op.NF * op.qf), sc)
        blk["opt_merge_fin"], _ = rs(op.merge_fin, small, [up[3]], [up[4]], [ur[3]], [ur[4]])
    except Exception as e:  # noqa: BLE001
        blk["err"] = f"{type(e).__name__}: {e}"[:600]
    ssum = round(sum(x for k, x in blk.items() if k != "err"), 1)
    emit(ev="BLOCKS", variant=v, ms=blk, sum_ms=ssum, step_ms=round(med * 1e3, 1),
         between_blocks_ms=round(med * 1e3 - ssum, 1) if walls else None,
         note="кожен блок окремо (медіана повторів) на входах із кроку; різниця з кроком — запуски/синхрони/хост")
    r = dict(ev="RESULT2", variant=v, tokens_per_step=toks, step_ms_median=round(med * 1e3, 1),
             tok_s_median=round(toks / med, 1) if walls else None, steps=len(walls),
             same_precision_as_s9=v in SAME_PRECISION, B=a.B, mesh=W, E=E, topk=a.topk,
             meets_500k=bool(walls and toks / med >= 500000), meets_700k=bool(walls and toks / med >= 700000),
             meets_1m=bool(walls and toks / med >= 1000000),
             note="tok_s — стінний час між кінцями кроків без синхронів між фазами, з фоновою підготовкою батча")
    emit(**r)
    return state, gstep, r["tok_s_median"]


def _reps(f, args, reps):
    import jax
    out = f(*args)
    jax.block_until_ready(out)
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        out = f(*args)
        jax.block_until_ready(out)
        ts.append(time.perf_counter() - t0)
    return round(sorted(ts)[len(ts) // 2] * 1e3, 2), out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="small", choices=["small", "full"])
    ap.add_argument("--B", type=int, default=1)
    ap.add_argument("--T", type=int, default=0)
    ap.add_argument("--M", type=int, default=1)
    ap.add_argument("--E", type=int, default=128)
    ap.add_argument("--hf", type=int, default=0)
    ap.add_argument("--topk", type=int, default=2)
    ap.add_argument("--cap", type=float, default=1.0)
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--attn", default="block")
    ap.add_argument("--mesh", type=int, default=64)
    ap.add_argument("--variants", default="s1,s1f,s1r")
    ap.add_argument("--tsteps", type=int, default=3)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--prep_threads", type=int, default=32)
    ap.add_argument("--diag_s9", action="store_true")
    ap.add_argument("--diag_trunk", action="store_true", help="сесія 12: бісекція вартості стовбура (TRUNK_DIAG)")
    ap.add_argument("--rope_read", default="v4")
    ap.add_argument("--fish_bwd_bf16", action="store_true")
    ap.add_argument("--fish_yb_bf16", action="store_true")
    ap.add_argument("--fish_no_remat", action="store_true")
    ap.add_argument("--fish_fast_cumsum", action="store_true")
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
    backend = "cpu"
    try:
        import jax_neuronx  # noqa: F401
        backend = "neuron"
    except Exception as e:  # noqa: BLE001
        emit(ev="note", msg=f"jax_neuronx немає: {type(e).__name__}: {e}")
    if backend == "cpu":
        os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + f" --xla_force_host_platform_device_count={a.mesh}"
    import jax
    from trn import main5
    emit(ev="env", backend=backend, jax=jax.__version__, n_devices=len(jax.devices()), args=vars(a),
         neuron_cc_flags=os.environ.get("NEURON_CC_FLAGS", ""))
    extra = dict(rope_read=a.rope_read)
    if a.fish_bwd_bf16:
        extra["fish_bwd_bf16"] = True
    if a.fish_yb_bf16:
        extra["fish_yb_bf16"] = True
    if a.fish_no_remat:
        extra["fish_remat"] = False
    if a.fish_fast_cumsum:
        extra["fish_fast_cumsum"] = True
    extra.update(main5.cfg_extra())
    main2(a, emit, backend, extra)


if __name__ == "__main__":
    main()
