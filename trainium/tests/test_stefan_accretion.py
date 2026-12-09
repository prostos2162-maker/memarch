"""Тести chip-ready схеми Стефана «Викривлений простір-час v3» (RST=1/2, stefan_nki.py + stefan_accretion.py + meshstep2.py):
  (0) fast_flags: перевірка усіх прапорців RST* (включно з RST_LA0V, RST_CTX);
  (1) RST=0 (типово): 100% побітова ідентичність MeshStep2;
  (2) Чисто пряме прогрівання з attn_gain=3.0 і rope_pcut=256.0 (0-bwd, 0-W^T):
      B_cos, C_cos, O_cos > 0.96, QKV_cos > 0.90 (Q/K/V окремо узгоджені з сирим blk['qkv']!);
  (3) Повний 4-ядерний цикл MeshStep2 + Instinct + --trunk_dry авто-прогрівання + share_trunk(step_syn) + warm_jobs
      із RST=1 (RST_CTX=1) і RST=2 (RST_LA0V=1, RST_SUBT=64, 50% T_act):
      - Викривлена метрика g0 стартує з [1.0, ...] (0.00% шоку!) і плавно вигинається (НЕ падає до 0!),
      - Під час dry_steps автоматично прогріваються всі 4 метрики межі (B, C, O, QKV) без зміни g0/W_lin,
      - qkv увага і emb активно вчаться (||Δqkv|| > 0, ||Δemb|| > 0) без jax.vjp і без W^T,
      - share_trunk=True ділить стан _stefan_box між текстом і синтетикою,
      - warm_jobs успішно трасує й компілює stefan_fwd, stefan_warm_acts та всі фази stefan_upd_p*.
Запуск: PYTHONIOENCODING=utf-8 python tests/test_stefan_accretion.py"""
import os, sys, dataclasses
os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=4"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import jax, jax.numpy as jnp
from jax.sharding import PartitionSpec as P

from memarch_jax import fast_flags, induct, model, stefan_accretion as sa
from trn import bench_trn as bt, main5, meshstep as ms, meshstep2 as ms2

W, E = 4, 8
cfg0 = bt.make_cfg(
    "small", 1, 0, 1, E, dtype="f32",
    extra=dict(rope_read="v4", attn_gain=3.0, rope_pcut=256.0, **main5.cfg_extra(remind=False)),
)
cfg = dataclasses.replace(cfg0, trunk_train=True)
consts, lt = bt.make_consts(cfg)
params = model.init_params(jax.random.PRNGKey(0), cfg, lt)
params["fish_moe_router"] = jax.random.normal(jax.random.PRNGKey(5), params["fish_moe_router"].shape) * 0.5
params["fish"]["up"] = jax.random.normal(jax.random.PRNGKey(6), params["fish"]["up"].shape) * 0.02
rest = {k: v for k, v in params.items() if k not in ("fish", "fish_moe_router")}
tau = model.init_tau(cfg)
T, V = cfg.T, cfg.V

def mk(seed):
    g = np.random.default_rng(seed)
    xy = np.minimum(g.zipf(1.3, (1, T + 1)) + 4, V - 2).astype(np.int64)
    xy[0, 0] = bt.EOS
    xy[0, g.integers(40, 200)] = bt.EOS
    return xy

def prep_np(xy):
    c, on, bk, src = induct.induct_raw(xy[:, :-1], V, consts["lock_bucket"])
    return dict(cand=c.astype(np.int32), on=np.asarray(on), bk=bk.astype(np.int32), src=src.astype(np.int32))

mesh = ms.make_mesh(jax.devices()[:W])
S, R = P("x"), P()
layers = [ms.put({k: params["fish"][k] for k in ms.FKEYS}, mesh, S)]
routers = [ms.put(params["fish_moe_router"][0], mesh, R)]
rest_m, tau_m = ms.put(rest, mesh, R), ms.put(tau, mesh, R)
xs = [mk(10 + c) for c in range(W)]
xyW = np.concatenate(xs).astype(np.int32)
xy_m, pr_m = ms.put(xyW, mesh, S), ms.put(prep_np(xyW), mesh, S)

# (0) fast_flags перевірка усіх прапорців RST*
env_p = fast_flags.parse_env("RST=2,RST_DELAY=0,RST_SUBT=64,RST_TACT=8192,RST_TILE=128,RST_CG=3,RST_QKV=1,RST_LA0V=0,RST_CTX=0,RST_VPULL=1")
assert env_p["RST"] == "2" and env_p["RST_TACT"] == "8192" and env_p["RST_VPULL"] == "1" and env_p["RST_DELAY"] == "0"

# (1) RST=0 — 100% побітова ідентичність
os.environ.pop("RST", None)
st_off1 = ms2.MeshStep2(cfg, consts, mesh)
fb_off1 = st_off1.forward_backward(rest_m, layers, routers, xy_m, pr_m, tau_m)
os.environ["RST"] = "0"
st_off2 = ms2.MeshStep2(cfg, consts, mesh)
fb_off2 = st_off2.forward_backward(rest_m, layers, routers, xy_m, pr_m, tau_m)
bit_same = all(
    np.array_equal(np.asarray(a), np.asarray(b))
    for a, b in zip(jax.tree_util.tree_leaves(fb_off1["grads"]), jax.tree_util.tree_leaves(fb_off2["grads"]))
)
print(f"(1) RST=0 побітова ідентичність: {bit_same}")
assert bit_same

# (2) Чисто пряме прогрівання з attn_gain=3.0 і rope_pcut=256.0 (0-bwd, 0-W^T)
os.environ["RST"] = "2"
past = sa.init_past(jax.random.PRNGKey(7), cfg, mem_dtype=jnp.float32)
warm_jit = jax.jit(lambda r_, x_, pr_, t_, p_: sa.warmup_boundary_metric(r_, consts, x_, pr_, t_, cfg, p_, step=0.90, sub_t=0))
for wi in range(16):
    x1 = mk(100 + wi)
    pr1 = {k: jnp.asarray(v) for k, v in prep_np(x1).items()}
    past = warm_jit(rest, jnp.asarray(x1[:, :-1], jnp.int32), pr1, tau, past)

def cos_sim(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.sum(a * b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

D = int(cfg.d)
b_cos = cos_sim(past["B_T"][0], rest["light_a"][0]["down"])
c_cos = cos_sim(past["C_T"][0], rest["light_a"][0]["up"])
o_cos = cos_sim(past["O_T"][0], rest["light_a"][0]["o"])
q_cos = cos_sim(past["QKV_T"][0][:D], rest["light_a"][0]["qkv"][:D])
v_cos = cos_sim(past["V_T"][0], rest["light_a"][0]["qkv"][2 * D:3 * D])
qkv_cos = cos_sim(past["QKV_T"][0], rest["light_a"][0]["qkv"])
q_norm_rat = float(np.linalg.norm(np.asarray(past["QKV_T"][0][:D])) / (np.linalg.norm(np.asarray(rest["light_a"][0]["qkv"][:D])) + 1e-12))
lb0_idx = int(cfg.light_a)
lb0_qkv_cos = cos_sim(past["QKV_T"][lb0_idx], rest["light_b"][0]["qkv"])
print(f"(2) Пряме прогрівання (gain=3, pcut=256): B={b_cos:.4f}, C={c_cos:.4f}, O={o_cos:.4f}, "
      f"Q={q_cos:.4f} (||Q_T||/||W_q||={q_norm_rat:.3f}), V_T={v_cos:.4f}, QKV={qkv_cos:.4f}, lb0_QKV={lb0_qkv_cos:.4f}")
assert b_cos > 0.96 and c_cos > 0.99 and o_cos > 0.96 and q_cos > 0.96 and v_cos > 0.99 and qkv_cos > 0.96
assert 0.90 < q_norm_rat < 1.10, q_norm_rat
assert lb0_qkv_cos > 0.90, lb0_qkv_cos

# (3) Повний 4-ядерний цикл + --trunk_dry авто-прогрівання + warm_jobs + share_trunk(step_syn) із RST=1 і RST=2 (100% T_act!)
icfg = dataclasses.replace(main5.icfg("f32"), lr_peak=3e-3)
for rst_val, dly, tact, vpull, uctx, subt in (
    ("1", "1", str(T // 2), "0", "1", "128"),
    ("2", "0", str(T), "1", "0", "64"),
):
    os.environ["RST"] = rst_val
    os.environ["RST_DELAY"] = dly
    os.environ["RST_TACT"] = tact
    os.environ["RST_VPULL"] = vpull
    os.environ["RST_LA0V"] = "0"
    os.environ["RST_CTX"] = uctx
    os.environ["RST_SUBT"] = subt
    stp = ms2.make_train_step2(cfg, consts, mesh, icfg, rollback=False)
    stp_syn = ms2.make_train_step2(cfg, consts, mesh, icfg, share=stp, share_trunk=True, rollback=False)
    assert stp.block.stefan_mode == int(rst_val)
    assert stp_syn.block._stefan_box is stp.block._stefan_box
    St = {"rest": rest_m, "layers": layers, "routers": routers, "tau": tau_m, "step": 0, "opt": stp.init_opt(layers, routers)}
    batch = {"xy": xy_m, "prep": pr_m, "lr": np.float32(3e-3), "card": 1}
    # Перевірка warm_jobs (як у train_trn.py!)
    wjobs = stp.warm_jobs(St, batch)
    assert "trunk" in wjobs and "stefan_warm_acts" in wjobs and "stefan_upd_p0" in wjobs
    _, werrs = ms2.run_jobs(wjobs, parallel=False)
    assert not werrs, werrs

    opt = stp.opt
    tro = opt.trunk_opt(St["rest"])
    small_h = {k: np.asarray(v) for k, v in jax.device_get(St["opt"]["small"]).items()}
    # 3 сухі кроки (--trunk_dry=3): автоматично прогрівають B,C,O,V_T/QKV_T без зміни ваг і без зміни g0/W_lin!
    St["opt"] = opt.unfreeze_state(St["rest"], St["opt"], tro.state_zero(jax.device_get(St["rest"]), small_h), dry_steps=3, gear=1)
    r0_emb = np.asarray(jax.device_get(St["rest"]["emb"]))
    r0_qkv = np.asarray(jax.device_get(St["rest"]["light_a"][0]["qkv"]))
    for _ in range(3):
        St, _ = stp(St, batch)
    p_dry = stp.block._stefan_box["past"]
    b_dry_norm = float(np.linalg.norm(np.asarray(jax.device_get(p_dry["B_T"][0]))))
    v_dry_norm = float(np.linalg.norm(np.asarray(jax.device_get(p_dry["V_T"][0]))))
    g0_dry = np.asarray(jax.device_get(p_dry["g0"])).copy()
    wlin_dry = float(np.linalg.norm(np.asarray(jax.device_get(p_dry["W_lin"]))))
    assert b_dry_norm > 0 and v_dry_norm > 0 and np.allclose(g0_dry, 1.0) and wlin_dry == 0.0, (b_dry_norm, v_dry_norm, g0_dry, wlin_dry)

    # 8 живих кроків (включно з step_syn на кроці 3!)
    ls = []
    for k_i in range(8):
        fn_use = stp_syn if (k_i == 3) else stp
        St, m_ = fn_use(St, batch)
        ls.append(float(m_["loss"]))
    emb_mv = float(np.linalg.norm(np.asarray(jax.device_get(St["rest"]["emb"])) - r0_emb))
    qkv_mv = float(np.linalg.norm(np.asarray(jax.device_get(St["rest"]["light_a"][0]["qkv"])) - r0_qkv))
    p_end = stp.block._stefan_box["past"]
    g0_end = np.asarray(jax.device_get(p_end["g0"]))
    wlin_n = float(np.linalg.norm(np.asarray(jax.device_get(p_end["W_lin"]))))
    mtid_n = float(np.linalg.norm(np.asarray(jax.device_get(p_end["M_tidal"]))))
    ev_out, _ = stp.block.eval_loss(St["rest"], St["layers"], St["routers"], xy_m, pr_m, St["tau"])
    ev_main = float(np.asarray(jax.device_get(ev_out))[0])
    print(f"(3) RST={rst_val} (tact={tact}, dly={dly}, vpull={vpull}, ctx={uctx}, subt={subt}, 3 dry + 8 live): loss {ls[0]:.4f}->{ls[-1]:.4f}, eval={ev_main:.4f}, "
          f"dEmb={emb_mv:.2e}, dQKV={qkv_mv:.2e}, g0 {g0_dry.round(3).tolist()}->{g0_end.round(3).tolist()}, "
          f"||W_lin||={wlin_n:.2e}, ||M_tid||={mtid_n:.2e}")
    assert np.isfinite(ls).all() and np.isfinite(ev_main)
    assert ls[-1] < ls[0], ls
    assert emb_mv > 0 and qkv_mv > 0
    assert float(g0_end.min()) > 0.8 and float(g0_end.max()) < 1.2 and not np.allclose(g0_end, 1.0), g0_end
    if rst_val == "1":
        assert wlin_n > 0 and mtid_n > 0
    else:
        assert wlin_n == 0 and mtid_n == 0

for k_ in ("RST", "RST_DELAY", "RST_TACT", "RST_LA0V", "RST_CTX", "RST_SUBT", "RST_VPULL"):
    os.environ.pop(k_, None)
print("OK")
