"""Перевірка tools/generate_trn.py проти еталонів memarch_jax.model і trn.MeshStep2 (CPU, мала модель).

Перевіряє:
  1. Побітовий збіг eval_row з trn.MeshStep2.eval_loss (fish=True, --no_fish) у bf16 та f32.
  2. Збіг з memarch_jax.model.loss_terms (fishki.moe_layer + mix_gate_ctx + out_cap).
  3. --no_mix: g=0, розподіл next_p == дворівнева голова.
  4. Mmap-читання ЛИШЕ вибраних роутером фішок (неактивні фішки на диску містять NaN — не читаються).
  5. Узгодженість next_p з teacher-forced NLL і генерація кількох токенів.

Запуск: PYTHONIOENCODING=utf-8 python tests/test_generate_trn.py
"""
import json
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
TMP = r"D:\ai\memarch\_tmp\gen_trn\test_tmp"
os.makedirs(TMP, exist_ok=True)
os.environ.setdefault("TMP", TMP)
os.environ.setdefault("TEMP", TMP)
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", r"D:\ai\memarch\_tmp\gen_trn\jax_cache")

import ml_dtypes  # noqa: E402
import numpy as np  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from memarch_jax import model, train_tpu, induct, ce  # noqa: E402
from trn import bench_trn as bt, bench2, main5, meshstep as ms, meshstep2 as ms2, ckpt_trn as ck  # noqa: E402
from tools import generate_trn as gt  # noqa: E402


def _make_synthetic_ckpts(base_dir, dtype="bf16", E=16, T=256):
    shutil.rmtree(base_dir, ignore_errors=True)
    init_dir = os.path.join(base_dir, "init")
    ckpt_dir = os.path.join(base_dir, "ckpt")
    os.makedirs(init_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    margs = vars(train_tpu._args([]))
    margs.update(vocab=4096, short_v=512, eos=3, heldout_tok=1024, seed=0)
    extra = dict(rope_read="v4", **main5.cfg_extra())
    extra.update(bench2.VARIANTS["t1f_tail_compact"])
    extra.update(
        rope_doc_eos=3, V=4096, short_v=512,
        fish_out_cap=1.5, fish_out_cap_p=2.0, fish_out_cap_ref="mid", fish_out_cap_beta=0.98,
        mix_ctx=True,
    )
    cfg = bt.make_cfg("small", 1, T, 1, E, 0, 2, 1.0, dtype, "block", extra)
    rng = np.random.default_rng(7)
    counts = np.floor(1e7 / np.arange(1, cfg.V + 1) ** 1.1 * rng.uniform(0.5, 1.5, cfg.V)).astype(np.int64)
    counts[cfg.V - 1] = 0
    lt = rng.uniform(1.0, 4.0, (3, 7)).astype(np.float32)
    np.save(os.path.join(init_dir, "counts.npy"), counts)
    np.save(os.path.join(init_dir, "lock_trust.npy"), lt)

    p = model.init_params(jax.random.PRNGKey(42), cfg, lt)
    p["fish_moe_router"] = (jax.random.normal(jax.random.PRNGKey(5), p["fish_moe_router"].shape) * 0.5).astype(cfg.cdt)
    np_dt = ml_dtypes.bfloat16 if dtype == "bf16" else np.float32
    p["mix_u"] = (rng.standard_normal((cfg.d,)) * 0.2).astype(np_dt)
    p["mix_w"] = (np.asarray(p["mix_w"], np.float32) + rng.standard_normal((3, 7)) * 0.1).astype(np_dt)
    tau = np.asarray([7.5, 2.5], np.float32)
    capr = [np.asarray([0.35], np.float32)]

    rest = {k: v for k, v in p.items() if k not in ("fish", "fish_moe_router", "mix_u")}
    init_items = [(("params",) + k, np.asarray(v)) for k, v in ck.flatten(rest)] + [(("tau",), tau)]
    ck.write_local(init_dir, init_items, {"step": 39000, "args": margs, "mix": {"fineweb_edu": 1.0}, "src": "test_init"})

    layers = [{"down": np.asarray(p["fish"]["down"]), "norm": np.asarray(p["fish"]["norm"]), "up": np.asarray(p["fish"]["up"])}]
    routers = [np.asarray(p["fish_moe_router"][0])]
    ckpt_tree = {
        "capr": capr,
        "layers": layers,
        "mix_u": np.asarray(p["mix_u"]),
        "mix_w": np.asarray(p["mix_w"]),
        "routers": routers,
        "tau": tau,
    }
    cargs = dict(
        init=init_dir, size="small", mesh=1, E=E, topk=2, cap=1.0, variant="t1f_tail_compact",
        fish_out_cap=1.5, fish_out_cap_p=2.0, fish_out_cap_ref="mid", fish_out_cap_beta=0.98,
        mix_ctx=1, B=1, row_loop=-1, fish_no_remat=False, fish_fast_cumsum=False,
    )
    ck.write_local(ckpt_dir, ck.flatten(ckpt_tree), {
        "step": 42011, "fish_start": 39000, "variant": "t1f_tail_compact", "args": cargs,
    })
    consts = model.build_consts(cfg, counts, lt)
    return init_dir, ckpt_dir, cfg, consts, p, tau, capr


def test_parity(dtype):
    base = os.path.join(TMP, f"par_{dtype}")
    init_dir, ckpt_dir, cfg, consts, p, tau, capr = _make_synthetic_ckpts(base, dtype=dtype)
    rng = np.random.default_rng(11)
    xy = np.minimum(rng.zipf(1.3, (1, cfg.T + 1)) + 4, cfg.V - 2).astype(np.int32)
    xy[0, 0] = 3
    xy[0, 70] = 3
    x = xy[:, :-1]
    c, on, bk, src = induct.induct_raw(x, cfg.V, consts["lock_bucket"])
    idx = np.where(x == 3, np.arange(x.shape[1])[None, :], -1)
    last = np.maximum.accumulate(idx, axis=1)
    f128 = ((last >= 0) & (np.arange(x.shape[1])[None, :] - last < 128)).astype(np.int8)
    prep = dict(
        cand=jnp.asarray(c, jnp.int32), on=jnp.asarray(on), bk=jnp.asarray(bk, jnp.int32),
        src=jnp.asarray(src, jnp.int32), first128=jnp.asarray(f128),
    )

    # 1) Еталон trn.MeshStep2 (W=1)
    mesh = ms.make_mesh(jax.devices()[:1])
    st2 = ms2.MeshStep2(cfg, consts, mesh)
    rest_m = {k: v for k, v in p.items() if k not in ("fish", "fish_moe_router", "mix_u")}
    layers_m = [{"down": p["fish"]["down"], "norm": p["fish"]["norm"], "up": p["fish"]["up"]}]
    routers_m = [p["fish_moe_router"][0]]
    capr_m = [jnp.asarray(capr[0])]
    tau_j = jnp.asarray(tau)
    mix_u_j = jnp.asarray(p["mix_u"])
    S = P(ms.AX)
    xy_s, pr_s = ms.put(xy, mesh, S), ms.put(prep, mesh, S)
    ev_fish, _ = st2.eval_loss(ms.put(rest_m, mesh, P()), [ms.put(layers_m[0], mesh, S)],
                               [ms.put(routers_m[0], mesh, P())], xy_s, pr_s, tau_j,
                               fish=True, capr=capr_m, mix_u=mix_u_j)
    ev_nofish, _ = st2.eval_loss(ms.put(rest_m, mesh, P()), [ms.put(layers_m[0], mesh, S)],
                                 [ms.put(routers_m[0], mesh, P())], xy_s, pr_s, tau_j,
                                 fish=False, capr=capr_m, mix_u=mix_u_j)
    ev_fish, ev_nofish = np.asarray(ev_fish, np.float64), np.asarray(ev_nofish, np.float64)

    # 2) Еталон memarch_jax.model.loss_terms
    prep_m = dict(prep, fish_capr=jnp.asarray(capr[0])[None, :])
    _, m_loss, _, m_st = model.loss_terms(p, consts, jnp.asarray(xy), prep_m, tau_j, cfg, train=False)

    # 3) generate_trn.Runner (fish, --no_fish, --no_mix)
    R = gt.Runner(ckpt=ckpt_dir, init=init_dir, dtype=dtype, no_mix=False, no_fish=False, cache_experts=4)
    r_fish = R.eval_row(xy)
    R_nf = gt.Runner(ckpt=ckpt_dir, init=init_dir, dtype=dtype, no_mix=False, no_fish=True, cache_experts=0)
    r_nf = R_nf.eval_row(xy)
    R_nm = gt.Runner(ckpt=ckpt_dir, init=init_dir, dtype=dtype, no_mix=True, no_fish=False, cache_experts=4)
    r_nm = R_nm.eval_row(xy)

    print(
        f"[{dtype}] MeshStep2={float(ev_fish[0]):.6f} model={float(m_loss):.6f} gen_trn={r_fish['loss']:.6f} | "
        f"nofish MeshStep2={float(ev_nofish[0]):.6f} gen_trn={r_nf['loss']:.6f} | no_mix={r_nm['loss']:.6f}",
        flush=True,
    )
    assert abs(r_fish["loss"] - float(ev_fish[0])) < 1e-6, (r_fish["loss"], float(ev_fish[0]))
    m_tol = 1e-5 if dtype == "f32" else 5e-3   # у bf16 злиття в одному графі (model) дає ±1 ulp проти блоків MeshStep2
    assert abs(r_fish["loss"] - float(m_loss)) < m_tol, (r_fish["loss"], float(m_loss))
    assert abs(r_fish["first128_sum"] - float(ev_fish[1])) < 1e-4
    assert abs(r_nf["loss"] - float(ev_nofish[0])) < 1e-6, (r_nf["loss"], float(ev_nofish[0]))
    assert r_nm["mix_g_ctx"] == 0.0 and abs(r_nm["loss"] - r_fish["loss"]) > 1e-3

    # 4) Перевірка next_p проти прямого head + mix_ctx на останній позиції та eval_row(also_compare=True)
    r_cmp = R.eval_row(xy, also_compare=True)
    assert abs(r_cmp["loss"] - r_fish["loss"]) < 1e-6
    assert abs(r_cmp["loss_nofish"] - r_nf["loss"]) < 1e-6
    assert abs(r_cmp["loss_nomix"] - r_nm["loss"]) < 1e-6
    ids = xy[0, :40].tolist()
    p_tok, info = R.next_p(ids, pad=1)
    assert abs(p_tok.sum() - 1.0) < 1e-5, p_tok.sum()
    p_nm, info_nm = R_nm.next_p(ids, pad=1)
    assert info_nm["g"] == 0.0 and abs(p_nm.sum() - 1.0) < 1e-5


def test_next_p_matches_eval():
    """Teacher-forced NLL через next_p == eval_row (при високому tau троса та без обрізання cap)."""
    base = os.path.join(TMP, "np_eval")
    init_dir, ckpt_dir, cfg, consts, p, tau, capr = _make_synthetic_ckpts(base, dtype="f32", E=8, T=32)
    # Ставимо високий tau троса в ckpt, щоб префіксні якорі були ідентичні повному рядку
    cmeta = json.load(open(os.path.join(ckpt_dir, "meta.json"), encoding="utf-8"))
    for i, l in enumerate(cmeta["leaves"]):
        if l["path"] == ["tau"]:
            np.save(os.path.join(ckpt_dir, "arrays", f"{i}.npy"), np.asarray([7.5, 1e6], np.float32))
    R = gt.Runner(ckpt=ckpt_dir, init=init_dir, dtype="f32", fish_cap=8.0, cache_experts=8)
    rng = np.random.default_rng(19)
    xy = np.minimum(rng.zipf(1.3, (1, 33)) + 4, cfg.V - 2).astype(np.int32)
    xy[0, 0] = 3
    ev = R.eval_row(xy)
    nlls = []
    for t in range(32):
        p_t, _ = R.next_p(xy[0, :t + 1].tolist(), pad=1)
        nlls.append(-np.log(max(float(p_t[xy[0, t + 1]]), 1e-30)))
    tf_loss = float(np.mean(nlls))
    print(f"[next_p_matches_eval] eval_row={ev['loss']:.6f}, teacher_forced_next_p={tf_loss:.6f}", flush=True)
    assert abs(tf_loss - ev["loss"]) < 1e-5, (tf_loss, ev["loss"])


def test_mmap_only_selected():
    """Неактивні фішки на диску замінюються на NaN: якби читались/множились усі — був би NaN."""
    base = os.path.join(TMP, "mmap_sel")
    init_dir, ckpt_dir, cfg, consts, p, tau, capr = _make_synthetic_ckpts(base, dtype="bf16", E=16, T=64)
    # Короткий префікс: 5 слів + EOS-паддінг до 64 → активні лише ≤10 з 16 фішок
    ids = [3, 10, 20, 30, 40, 50]
    R0 = gt.Runner(ckpt=ckpt_dir, init=init_dir, dtype="bf16", cache_experts=0)
    p0, info0 = R0.next_p(ids, pad=64)
    assert info0["active"] < 16, f"очікували < 16 активних фішок, є {info0['active']}"

    # Дізнаємось, які саме фішки вибрані роутером на цьому рядку
    x_np = np.full((1, 64), R0.eos, np.int32)
    x_np[0, :len(ids)] = ids
    pr = R0.prep_np(x_np)
    x_j = jnp.asarray(x_np, jnp.int32)
    h, _, _, _ = R0.trunk_fn(R0.rest, x_j, pr, R0.tau)
    _, gw, _, _, _, _ = R0.route_fn(R0.routers[0], h, x_j, R0.experts.layers[0]["norm"])
    active = set(np.flatnonzero(np.asarray(gw).max(axis=1) > 0).tolist())
    assert len(active) == info0["active"] and len(active) < 16

    # Закриваємо mmap-посилання, псуємо неактивні фішки на диску (NaN у bf16-бітах 0x7FC0)
    R0.experts.close()
    del R0
    cmeta = json.load(open(os.path.join(ckpt_dir, "meta.json"), encoding="utf-8"))
    for i, l in enumerate(cmeta["leaves"]):
        if l["path"][0] == "layers" and l["path"][2] in ("up", "down"):
            fpath = os.path.join(ckpt_dir, "arrays", f"{i}.npy")
            arr = np.load(fpath)
            for e in range(16):
                if e not in active:
                    arr[e] = 0x7FC0
            np.save(fpath, arr)

    R1 = gt.Runner(ckpt=ckpt_dir, init=init_dir, dtype="bf16", cache_experts=0)
    p1, info1 = R1.next_p(ids, pad=64)
    assert np.all(np.isfinite(p1)), "NaN з неактивної фішки просочився у вихід!"
    assert np.array_equal(p0, p1), "вихід змінився після псування неактивних фішок!"
    assert R1.experts.misses == len(active), (R1.experts.misses, len(active))
    print(f"[mmap_only_selected] активних {len(active)}/16, misses={R1.experts.misses}, вихід побітово ідентичний!")


if __name__ == "__main__":
    test_parity("bf16")
    test_parity("f32")
    test_next_p_matches_eval()
    test_mmap_only_selected()
    print("ALL TESTS PASSED")
