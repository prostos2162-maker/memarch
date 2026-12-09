"""Діагностика прискорень фішок шару 0 на залізі (--fish_diag у train_trn; без прапорця не викликається).

Один крок тренування з перехопленням входів програм фішок шару 0 (fish_first і fish_bwd*_first), потім на ТИХ САМИХ
входах — ті самі програми еталонного набору без прапорців opus_fish (fish_ddn_x1, fish_nki_dup, fish_route_hw,
fish_bwd_f8, fish_fwd_f8). Друкує одну подію ev="fish_diag":
  flags      — які з цих прапорців увімкнені;
  ms         — час кожної програми (fast / ref): медіана й мінімум з REPS запусків із синхроном;
  route      — частка однакових tok/slot (вибір слів експертами) між fast і ref;
  fwd        — відн. L2 і max|Δ| виходу h2 шару 0 (fast проти ref);
  bwd        — відн. L2 градієнтів up/down/norm і роутера (fast проти ref на однакових залишках ref-fwd);
  finite     — чи всі виходи fast скінченні;
  err        — текст помилки, якщо щось упало (діагностика не зупиняє тренування).
Тривалість: 1 крок + (fwd + bwd) × 2 набори × (1 + REPS) запусків ≈ 1–3 с на trn2 (без компіляції ref-програм)."""
import dataclasses
import time

import numpy as np

OPUS_FLAGS = dict(fish_ddn_x1=False, fish_nki_dup=False, fish_route_hw=False, fish_bwd_f8=False, fish_fwd_f8=0)
FWD_NAMES = ("fish_first",)
BWD_NAMES = ("fish_bwd_train_first", "fish_bwd_first")


def _rel(a, b):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    nb = float(np.linalg.norm(b))
    return dict(rel=round(float(np.linalg.norm(a - b)) / max(nb, 1e-30), 6), max_abs=float(np.max(np.abs(a - b))) if a.size else 0.0)


def _time(jax, fn, args, reps):
    out = jax.block_until_ready(fn(*args))
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        jax.block_until_ready(fn(*args))
        ts.append((time.perf_counter() - t0) * 1e3)
    return out, dict(med=round(float(np.median(ts)), 3), min=round(float(np.min(ts)), 3))


def run(emit, jax, ms2, step, cfg, consts, mesh, icfg, state, batch, reps=3):
    """→ новий стан після одного кроку (крок рахується як звичайний крок тренування)."""
    flags = {k: getattr(cfg, k, v) for k, v in OPUS_FLAGS.items()}
    rec = {"flags": flags, "reps": reps}
    t_all = time.perf_counter()
    blk = step.block
    cap, orig = {}, {}
    for nm in FWD_NAMES + BWD_NAMES:
        fn = getattr(blk, nm, None)
        if fn is None:
            continue
        orig[nm] = fn

        def wrap(*a, _nm=nm, _fn=fn, **k):
            cap.setdefault(_nm, a)
            return _fn(*a, **k)
        setattr(blk, nm, wrap)
    try:
        state, _ = step(state, batch)
        jax.block_until_ready(state)
    finally:
        for nm, fn in orig.items():
            setattr(blk, nm, fn)
    try:
        fwd_nm = next(n for n in FWD_NAMES if n in cap)
        bwd_nm = next(n for n in BWD_NAMES if n in cap)
        cfg_ref = dataclasses.replace(cfg, **{k: v for k, v in OPUS_FLAGS.items() if hasattr(cfg, k)})
        ref = ms2.make_train_step2(cfg_ref, consts, mesh, icfg).block
        f_fast, f_ref = getattr(blk, fwd_nm), getattr(ref, fwd_nm)
        b_fast, b_ref = getattr(blk, bwd_nm), getattr(ref, bwd_nm)
        fa, ba = cap[fwd_nm], cap[bwd_nm]
        of, tf = _time(jax, f_fast, fa, reps)
        orf, trf = _time(jax, f_ref, fa, reps)
        # bwd: fast — на власних залишках (перехоплені), ref — на залишках ref-fwd (той самий dh)
        bargs_ref = tuple(ba[:5]) + (orf[3],)
        ob, tb = _time(jax, b_fast, ba, reps)
        orb, trb = _time(jax, b_ref, bargs_ref, reps)
        rec["ms"] = {"fwd_fast": tf, "fwd_ref": trf, "bwd_fast": tb, "bwd_ref": trb, "programs": [fwd_nm, bwd_nm]}
        tok_f, tok_r = np.asarray(of[3][2]), np.asarray(orf[3][2])
        slot_f, slot_r = np.asarray(of[3][3]), np.asarray(orf[3][3])
        rec["route"] = {"tok_same": round(float(np.mean(tok_f == tok_r)), 6),
                        "slot_same": round(float(np.mean(slot_f == slot_r)), 6)}
        # tok_same/slot_same — ПОЗИЦІЙНІ: порядок слів у буфері експерта = сортування за gate, і близькі gate (~0.5)
        # міняються місцями від округлення без зміни вибору (обчислення експерта від порядку не залежить).
        # Справжній збіг вибору: набір слів в експерта (tok_set_same) і набір експертів у слова (expert_set_same).
        try:
            cap_ = int(tok_f.shape[-1])
            tf2, tr2 = tok_f.reshape(-1, cap_), tok_r.reshape(-1, cap_)
            rec["route"]["tok_set_same"] = round(float(np.mean(
                [np.intersect1d(a, b_).size / cap_ for a, b_ in zip(tf2, tr2)])), 6)
            kk = int(slot_f.shape[-1])
            ef = np.sort(np.where(slot_f >= 0, slot_f // cap_, -1).reshape(-1, kk), -1)
            er = np.sort(np.where(slot_r >= 0, slot_r // cap_, -1).reshape(-1, kk), -1)
            rec["route"]["expert_set_same"] = round(float(np.mean(np.all(ef == er, -1))), 6)
        except Exception as e:  # noqa: BLE001
            rec["route"]["set_err"] = f"{type(e).__name__}: {e}"[:200]
        rec["fwd"] = {"h2": _rel(of[0], orf[0]), "aux": _rel(of[1], orf[1])}
        gf, gr = ob[0], orb[0]
        rec["bwd"] = {k: _rel(gf[k], gr[k]) for k in ("up", "down", "norm")}
        rec["bwd"]["router"] = _rel(ob[1], orb[1])
        leaves = jax.tree_util.tree_leaves((of[:3], ob[:2]))
        rec["finite"] = bool(all(np.all(np.isfinite(np.asarray(x, np.float32))) for x in leaves
                                 if np.issubdtype(np.asarray(x).dtype, np.floating) or str(np.asarray(x).dtype) == "bfloat16"))
    except Exception as e:  # noqa: BLE001
        rec["err"] = f"{type(e).__name__}: {e}"[:400]
    rec["s"] = round(time.perf_counter() - t_all, 2)
    emit(ev="fish_diag", **rec)
    return state
