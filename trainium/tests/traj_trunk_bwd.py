"""Траєкторія loss розмороженого стовбура на CPU (справжній чекпойнт 39000, справжні токени):
стовбур (повна ширина d=2560, 4 легкі блоки + трос + ptr) навчається Adam-ом N кроків по головній CE через final-блоки
(final/голова заморожені, фішок немає — CPU), варіанти чисел ЗВОРОТНОГО проходу лінійних шарів стовбура:
  exact — як без прапорців (bf16-входи, f32-накопичення);
  fp8   — як RBF=1 (g масштабується степенем 2 до amax≈2^14, g, W, x → e5m2, f32-накопичення).
Батчі — 4 неперекривні шматки по T токенів; навчання на 3, утримана — 4-й (оцінка після кожного кроку).
python tests/traj_trunk_bwd.py [T=2048] [steps=20] [lr=2e-5] [variants=exact,fp8]"""
import json, os, sys, time
import numpy as np
os.environ["JAX_PLATFORMS"] = "cpu"
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
import jax, jax.numpy as jnp
from memarch_jax import ce, induct, light, model, prims
from trn import bench_trn as bt, bench2, ckpt_trn as ck, main5

T = int(sys.argv[1]) if len(sys.argv) > 1 else 2048
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 20
LR = float(sys.argv[3]) if len(sys.argv) > 3 else 2e-5
VARS = (sys.argv[4] if len(sys.argv) > 4 else "exact,fp8").split(",")
INIT = r"D:\ai\memarch\_tmp\trn_init39000"
F32, BF = jnp.float32, jnp.bfloat16

items, meta = ck.read_local(INIT)
tree = ck.unflatten(items)
p0 = jax.tree_util.tree_map(jnp.asarray, tree["params"])
tau = jnp.asarray(tree["tau"], F32)
lt = np.load(os.path.join(INIT, "lock_trust.npy"))
counts = np.load(os.path.join(INIT, "counts.npy"))
extra = dict(rope_read="v5", **main5.cfg_extra())
extra.update(bench2.VARIANTS["t1f_tail_v3"])
extra["rope_doc_eos"] = 131072
extra.update(mix_ctx=True, ptr_copy=True, ptr_gate_learn=True, row_loop=False)
cfg = bt.make_cfg("full", B=1, T=T, M=1, E=128, dtype="bf16", attn="block", extra=extra)
consts = model.build_consts(cfg, counts, lt)
seq = []
for sub in meta["data_state"]["subs"]:
    seq.extend(sub["buf"])
NB = min(4, (len(seq) - 1) // T)
assert NB >= 2, f"замало токенів: {len(seq)}"
batches = []
for b in range(NB):
    xy = np.asarray(seq[b * T:b * T + T + 1], np.int32)[None]
    x = xy[:, :-1]
    c, on, bk, src = induct.induct_raw(x, cfg.V, consts["lock_bucket"])
    prep = dict(cand=jnp.asarray(c, jnp.int32), on=jnp.asarray(on), bk=jnp.asarray(bk, jnp.int32),
                src=jnp.asarray(src, jnp.int32))
    batches.append((jnp.asarray(x), jnp.asarray(xy[:, 1:]), prep))
train_b, held = batches[:-1], batches[-1]
FROZEN = ("emb", "final", "norm", "head", "fish", "l_head", "l_norm")
trn0 = {k: v for k, v in p0.items() if not any(k.startswith(s) for s in FROZEN)}
frz = {k: v for k, v in p0.items() if k not in trn0}


def _e5(a):
    return a.astype(jnp.float8_e5m2)


@jax.custom_vjp
def lin_fp8bwd(x, W):
    return prims.linear(x, W)


def _lf(x, W):
    return prims.linear(x, W), (x, W)


def _lb(res, g):
    x, W = res
    gf = g.astype(F32)
    am = jnp.max(jnp.abs(gf))
    s = jnp.exp2(jnp.clip(jnp.floor(jnp.log2(16384.0 / jnp.maximum(am, 1e-30))), -60, 60))
    g8 = _e5((gf * s).astype(BF))
    dx = jax.lax.dot_general(g8, _e5(W.astype(BF)), (((g.ndim - 1,), (0,)), ((), ())),
                             preferred_element_type=F32) / s
    ax = tuple(range(x.ndim - 1))
    dw = jax.lax.dot_general(g8, _e5(x.astype(BF)), ((ax, ax), ((), ())), preferred_element_type=F32) / s
    return dx.astype(x.dtype), dw.astype(W.dtype)


lin_fp8bwd.defvjp(_lf, _lb)


def loss_fn(tp, x, y, prep, variant):
    p = dict(frz, **tp)
    orig = light.linear
    if variant == "fp8":
        light.linear = lambda x_, W_, out_dtype=None: lin_fp8bwd(x_, W_) if out_dtype is None else orig(x_, W_, out_dtype)
    try:
        ts = model.forward_trunk(p, consts, x, prep, tau, cfg, train=True)
    finally:
        light.linear = orig
    h = ts["h"]
    for blk in p["final"]:
        h = light.flex_block(blk, h, cfg, tail=True)
    hn = prims.rmsnorm(h, p["norm"])
    lse, ly = ce.chunk_ce(hn.reshape(-1, cfg.d), p["head"], jnp.zeros((cfg.V,), F32), y.reshape(-1), cfg.ce_chunk)
    return jnp.mean(lse - ly)


out = {}
for var in VARS:
    vg = jax.jit(jax.value_and_grad(lambda tp, x, y, pr: loss_fn(tp, x, y, pr, var)))
    ev = jax.jit(lambda tp, x, y, pr: loss_fn(tp, x, y, pr, "exact"))
    tp = jax.tree_util.tree_map(lambda a: a.astype(F32), trn0)            # майстер-ваги f32
    m = jax.tree_util.tree_map(jnp.zeros_like, tp)
    v = jax.tree_util.tree_map(jnp.zeros_like, tp)
    hist = []
    t0 = time.time()
    h0 = float(ev(jax.tree_util.tree_map(lambda a: a.astype(BF), tp), *held))
    hist.append(dict(step=0, held=h0))
    print(f"[{var}] step 0 held={h0:.5f}", flush=True)
    for st in range(1, STEPS + 1):
        x, y, pr = train_b[(st - 1) % len(train_b)]
        tb = jax.tree_util.tree_map(lambda a: a.astype(BF), tp)
        L, g = vg(tb, x, y, pr)
        b1, b2 = 0.9, 0.95
        m = jax.tree_util.tree_map(lambda a, b: b1 * a + (1 - b1) * b.astype(F32), m, g)
        v = jax.tree_util.tree_map(lambda a, b: b2 * a + (1 - b2) * jnp.square(b.astype(F32)), v, g)
        c1, c2 = 1 - b1 ** st, 1 - b2 ** st
        tp = jax.tree_util.tree_map(lambda w, a, b: w - LR * (a / c1) / (jnp.sqrt(b / c2) + 1e-8), tp, m, v)
        hl = float(ev(jax.tree_util.tree_map(lambda a: a.astype(BF), tp), *held))
        gn = float(jnp.sqrt(sum(jnp.sum(jnp.square(a.astype(F32))) for a in jax.tree_util.tree_leaves(g))))
        hist.append(dict(step=st, train=float(L), held=hl, gnorm=gn))
        print(f"[{var}] step {st} train={float(L):.5f} held={hl:.5f} |g|={gn:.4e} ({time.time() - t0:.0f}s)", flush=True)
    out[var] = hist
json.dump(out, open(os.path.join(REPO, "tests", f"traj_trunk_bwd_T{T}.json"), "w"), indent=1)
if "exact" in out:
    for var in out:
        if var == "exact":
            continue
        d = [(b["held"] - a["held"]) / a["held"] * 100 for a, b in zip(out["exact"], out[var])]
        print(f"{var} vs exact: held Δ% по кроках:", " ".join(f"{x:+.3f}" for x in d))
