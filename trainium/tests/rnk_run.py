"""RNK (NKI-ядра Instinct, тут — їх jnp-емуляція RNK_EMU=1): 6 кроків MeshOpt2 (prep_h → upd_fish → merge_fin_r) на
малій сітці CPU, стан після кожного кроку → npz. Порівняння еталон (RNK=0) ↔ RNK=1 — tests/rnk_cmp.py.
Запуск: XLA_FLAGS=--xla_force_host_platform_device_count=2 RNK=… python tests/rnk_run.py out.npz"""
import dataclasses, os, sys, types
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=2")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import jax, jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P
from trn import main5, meshstep as ms, meshstep2 as ms2

W = 2
mesh = ms.make_mesh(jax.devices()[:W])
S, R = NamedSharding(mesh, P("x")), NamedSharding(mesh, P())
d, HF, E = 256, 384, 4                       # down (HF, d) = (384, 256): RT = 3? → потрібно кратне 2·128
HF = 512
cfg = types.SimpleNamespace(fish_moe=1, fish_n=E, d=d, fish_hf=HF, cdt=jnp.bfloat16, mix_ctx=False, ptr_copy=False,
                            ptr_gate_learn=False, fish_out_cap=0.0, fish_out_cap_beta=0.98)
icfg = dataclasses.replace(main5.icfg("bf16"), lr_mul=(("fish.", 0.25), ("final.", 0.25)),
                           gear_cap=(("fish.up", 0.25), ("fish.norm", 0.25)))
opt = ms2.MeshOpt2(cfg, mesh, icfg, types.SimpleNamespace(keys={"trunk": ["a", "b", "c"]}), jit=jax.jit)
r = np.random.default_rng(0)
bf = lambda a: jax.device_put(jnp.asarray(a, jnp.float32).astype(jnp.bfloat16), S)
layer = {"down": bf(r.standard_normal((E, HF, d)) * 0.02), "norm": bf(1 + r.standard_normal((E, d)) * 0.02),
         "up": bf(r.standard_normal((E, d, HF)) * 0.02)}
router = jax.device_put(jnp.asarray(r.standard_normal((d, E)) * 0.02, jnp.bfloat16), R)
st = opt.init_state([layer], [router])
small = st["small"]
mm, cs = st["fish"][0]
rm, rc = st["router"][0]
opt.prep_nt_nr = (1 + 3 + d, 4)
out = {}
for it in range(6):
    scale = 1e-3 * (30.0 if it == 3 else 1.0) * np.exp(r.uniform(-1, 1, (E, 1, 1)))
    g = {"down": bf(r.standard_normal((E, HF, d)) * scale), "norm": bf(r.standard_normal((E, d)) * scale[:, 0]),
         "up": bf(r.standard_normal((E, d, HF)) * scale)}
    gr = jax.device_put(jnp.asarray(r.standard_normal((d, E)) * 1e-3, jnp.bfloat16), R)
    allv = jax.device_put(jnp.asarray(np.concatenate([[0.5, 0, 0, 0], r.standard_normal(d) * 0.1, [3.0 - 0.2 * it + (0.8 if it in (2, 3) else 0), 0, 0, 0], [0.01, 0, 0]]), jnp.float32), R)
    sc = jax.device_put(jnp.asarray([2e-3, float(it % 2)], jnp.float32), R)
    capr = [jax.device_put(jnp.zeros((1,), jnp.float32), R)]
    if os.environ.get("RNK_FEED") and it > 0:
        # вхідний стан кроку — з еталонного прогону (той самий для обох шляхів): похибка одного кроку без розходження траєкторій
        ref = np.load(os.environ["RNK_FEED"])
        layer = {k: jax.device_put(jnp.asarray(ref[f"{it - 1}.p.{k}"]).astype(jnp.bfloat16), S) for k in layer}
        mm = {k: jax.device_put(jnp.asarray(ref[f"{it - 1}.m.{k}"]).astype(jnp.bfloat16), S) for k in mm}
        cs = {k: jax.device_put(jnp.asarray(ref[f"{it - 1}.cs.{k}"]), S) for k in cs}
        small = {k: jax.device_put(jnp.asarray(ref[f"{it - 1}.s.{k}"]), R) for k in small}
    if os.environ.get("RNK_FUSE") == "1":
        res = opt.fused(small, sc, allv, capr, [layer], [g], [(mm, cs)], [router], [gr], [rm], [rc], ())
        lvec, capr2, nl_, nfs, small3, new_r, new_rm, new_rc, _ = res
        p2, (m2, c2) = nl_[0], nfs[0]
    else:
        small2, lvec, capr2 = opt.prep_h(small, sc, allv, capr)
        p2, m2, c2, pr, ds = opt.upd_fish(layer, g, mm, cs, small2, sc, np.int32(0))
        small3, new_r, new_rm, new_rc, _ = opt.merge_fin_r(small2, [pr], [ds], [router], [gr], [rm], [rc], sc, ())
    layer, mm, cs, small, router, rm, rc = p2, m2, c2, small3, new_r[0], new_rm[0], new_rc[0]
    for k, v in layer.items():
        out[f"{it}.p.{k}"] = np.asarray(v.astype(jnp.float32))
    for k, v in mm.items():
        out[f"{it}.m.{k}"] = np.asarray(v.astype(jnp.float32))
    for k, v in cs.items():
        out[f"{it}.cs.{k}"] = np.asarray(v)
    for k, v in small.items():
        out[f"{it}.s.{k}"] = np.asarray(v)
    # еталон f64 кроку для фішок (ті самі вхідні стани) — для оцінки похибки відносно точного значення
np.savez(sys.argv[1], **out)
print("saved", len(out))
