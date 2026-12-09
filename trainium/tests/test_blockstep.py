"""Паритет блокового кроку (trn/blockstep.py) з монолітним jax.value_and_grad(model.train_loss).
Мала модель у ТІЙ САМІЙ схемі, що головний прогін: трос (rope) у light_b, fish_moe, fish_center + skip_eos,
prev_in, attn_gain, rope_pcut, якорі top. Перевіряє:
 (1) model.forward після розрізу == як раніше (loss скінченний, градієнти живі);
 (2) заморожений стовбур: loss і градієнти фішок/роутера блоками == монолітні;
 (3) стовбур вчиться: градієнти ВСІХ ваг блоками == монолітні;
 (4) фішки розкладені по 8 пристроях (слова їдуть до фішки / ваги їдуть до слів) == те саме;
 (5) те саме в bf16 (точність заліза; урок №6: тестувати в тій самій точності).
Запуск: PYTHONIOENCODING=utf-8 python tests/test_blockstep.py [f32|bf16]"""
import dataclasses
import os
import sys

os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=8"

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import jax
import jax.numpy as jnp

from memarch_jax import config, model
from trn import blockstep as bs

DT = sys.argv[1] if len(sys.argv) > 1 else "f32"
if DT == "f32":
    jax.config.update("jax_default_matmul_precision", "highest")
V, K, CH, T, B = 4096, 512, 512, 256, 2
_r = np.random.default_rng(0)
COUNTS = np.floor(1e6 / np.arange(1, V + 1) ** 1.1 * _r.uniform(0.5, 1.5, V)).astype(np.int64)
COUNTS[V - 1] = 0
LT = _r.uniform(1.0, 4.0, (3, 7)).astype(np.float32)
EOS = 3
CFG = config.small(d=128, head_dim=64, light_a=1, light_b=2, final=1, window=64, seg=64, V=V, short_v=K, ce_chunk=CH,
                   T=T, B=B, dtype=DT, rope=True, rope_layers=1, rope_route="exact", rope_read="v3", rope_doc_eos=EOS,
                   rope_anchor_top=True, rope_pcut=32.0, attn_gain=3.0, prev_in=True, frac=0.0625,
                   fish_n=8, fish_hf=256, fish_moe=2, fish_topk=2, fish_cap=1.0, fish_center=True,
                   fish_center_skip_eos=True)


def make_xy(seed):
    g = np.random.default_rng(seed)
    xy = np.minimum(g.zipf(1.3, (B, T + 1)) + 4, V - 2).astype(np.int64)
    for b in range(B):
        for _ in range(8):
            L = g.integers(3, 12)
            s = g.integers(0, T // 2)
            d_ = g.integers(L, T + 1 - s - L)
            xy[b, s + d_:s + d_ + L] = xy[b, s:s + L]
        xy[b, 0] = EOS
        xy[b, g.integers(40, 200)] = EOS
    return xy


def rel(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.abs(a - b).max() / (np.abs(b).max() + 1e-30))


params = model.init_params(jax.random.PRNGKey(0), CFG, LT)
# фішки з ненульовим down (init і так ненульовий), роутер ворушимо, щоб top-k був нетривіальний
params["fish_moe_router"] = (jax.random.normal(jax.random.PRNGKey(5), params["fish_moe_router"].shape) * 0.5
                             ).astype(params["fish_moe_router"].dtype)
consts = model.build_consts(CFG, COUNTS, LT)
xy = jnp.asarray(make_xy(1), jnp.int32)
prep = model.make_prep(np.asarray(xy[:, :-1]), CFG, consts)
tau = model.init_tau(CFG)

f = lambda p: model.train_loss(p, consts, xy, prep, tau, CFG)
(l0, (tau0, terms0, st0)), g0 = jax.jit(jax.value_and_grad(f, has_aux=True))(params)
print(f"[{DT}] моноліт: loss {float(l0):.6f} terms { {k: round(float(v), 5) for k, v in terms0.items()} }")
assert np.isfinite(float(l0))
gu = np.abs(np.asarray(g0["fish"]["up"], np.float32)).sum((1, 2))
assert (gu > 0).all(), gu
rest, layers, routers = bs.split_params(params, CFG)
M = CFG.fish_moe
E = CFG.fish_n // M
tol = 2e-4 if DT == "f32" else 6e-2      # bf16: інше групування сум у блоках → різниця в межах округлення bf16
tol_l = 1e-5 if DT == "f32" else 5e-3


def check(tag, frozen, placement=None, lay=None):
    lay = layers if lay is None else lay
    st = bs.BlockStep(CFG, consts, frozen_trunk=frozen, placement=placement)
    loss, (tau1, terms1, st1), gr, sit, tm = st.loss_and_grads(rest, lay, routers, xy, prep, tau, timing=True)
    dl = abs(float(loss) - float(l0)) / abs(float(l0))
    worst = ("", 0.0)
    for m in range(M):
        for e in range(E):
            for k in ("norm", "up", "down"):
                r = rel(gr["layers"][m][e][k], g0["fish"][k][m * E + e])
                worst = max(worst, (f"fish.L{m}.{e}.{k}", r), key=lambda t: t[1])
        r = rel(gr["routers"][m], g0["fish_moe_router"][m])
        worst = max(worst, (f"router.L{m}", r), key=lambda t: t[1])
    if not frozen:
        g0r = {k: v for k, v in g0.items() if k not in ("fish", "fish_moe_router")}
        fa = jax.tree_util.tree_flatten_with_path(gr["rest"])[0]
        fb = jax.tree_util.tree_leaves(g0r)
        for (p, a), b in zip(fa, fb):
            if float(np.abs(np.asarray(b, np.float32)).max()) == 0:
                continue
            worst = max(worst, (".".join(str(getattr(k, "key", getattr(k, "idx", k))) for k in p), rel(a, b)),
                        key=lambda t: t[1])
    dtau = rel(tau1, tau0)
    print(f"  {tag}: Δloss {dl:.2e}  найгірший градієнт {worst[0]} {worst[1]:.2e}  Δtau {dtau:.1e}")
    assert dl < tol_l, dl
    assert worst[1] < tol, worst
    assert dtau < 1e-5
    return st


s1 = check("заморожений стовбур", True)
check("стовбур вчиться     ", False)
# розкладка фішок по 8 «ядрах» (CPU-пристрої): слова їдуть до фішки / ваги їдуть до слів — та сама математика
devs = jax.devices()
if len(devs) >= 2:
    for mode in ("words", "weights"):
        pl = bs.FishPlacement.spread(M, E, devs, mode)
        lay_d = [[jax.device_put(f, pl.devs[m][e]) for e, f in enumerate(l)] for m, l in enumerate(layers)]
        check(f"фішки на {len(devs)} пристроях, {mode:7s}", True, pl, lay_d)
# fish_gain тим самим кодом блоків
lw, _ = s1.eval_loss(rest, layers, routers, xy, prep, tau, fish=True)
ln, _ = s1.eval_loss(rest, layers, routers, xy, prep, tau, fish=False)
le = model.loss_terms(params, consts, xy, prep, tau, CFG, train=False)[1]
print(f"  eval: з фішками {float(lw):.5f} (моноліт {float(le):.5f}), без {float(ln):.5f}, fish_gain {float(ln) - float(lw):+.5f}")
assert abs(float(lw) - float(le)) < tol_l * abs(float(le)) * 10
gn = bs.grad_norms(s1.loss_and_grads(rest, layers, routers, xy, prep, tau)[2])
print("  норми (перші 7):", {k: round(float(v), 5) for k, v in list(gn.items())[:7]})
print("OK")
