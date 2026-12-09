"""Розморожування стовбура зі станом Instinct не з нуля (trn/trunk_opt.py). CPU, мала модель.

A. Паритет: SplitOpt (фішки+роутер) + TrunkOpt (стовбур у кінці таблиць) == один instinct.step над усім деревом
   (порядок: фішки, роутери, стовбур), набір main5, f32 і bf16+SR — побітово.
B. Модель-іграшка, повний сценарій: (1) «TPU» — усе вчиться монолітним instinct.step, чекпойнт memarch_jax.ckpt з opt;
   (2) «trn» — стовбур заморожений, фішки нові (down=0), вчаться лише фішки+роутер; (3) розморожування стовбура:
   frozen (не розморожувати) / zero / dry / tpu / tpu+dry, ті самі батчі; loss перших кроків після розморожування.
C. Resume: зберегти/відновити (memarch_jax.ckpt) посеред теплого старту і посеред кроків після розморожування →
   побітово як без перерви.
Запуск: PYTHONIOENCODING=utf-8 python tests/test_trunk_unfreeze.py [--seeds 3]"""
import dataclasses
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import jax
import jax.numpy as jnp

from memarch_jax import instinct, ckpt as mck
from trn import opt_split as osp, main5
from trn.trunk_opt import TrunkOpt

V, d, HF, NF, M, E = 64, 32, 48, 4, 1, 4
dif = lambda a, b: float(np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64)).max())
SEEDS = int(sys.argv[sys.argv.index("--seeds") + 1]) if "--seeds" in sys.argv else 3


def mk_trunk(r, dt):
    n = lambda *s: jnp.asarray(r.standard_normal(s).astype(np.float32) / np.sqrt(s[-1])).astype(dt)
    one = lambda: jnp.ones((d,), dt)
    blk = lambda: {"n1": one(), "up": n(2 * d, d), "down": (n(d, 2 * d) * 0.5).astype(dt)}
    return {"emb": n(V, d), "light_a": [dict(blk(), o=n(d, d)), blk()], "final": [blk()], "norm": one(), "head": n(V, d)}


def mk_fish(r, dt, zero_down=False):
    n = lambda *s: jnp.asarray(r.standard_normal(s).astype(np.float32) / np.sqrt(s[-1])).astype(dt)
    # вихідна матриця нової фішки = 0 (фішка стартує без внеску, як fresh_fish на trn)
    fish = [{"down": n(HF, d), "norm": jnp.ones((d,), dt), "up": (jnp.zeros((d, HF), dt) if zero_down else n(d, HF))}
            for _ in range(NF)]
    return fish, [(n(d, E) * 0.1).astype(dt) for _ in range(M)]


def rms(x, w):
    return x * jax.lax.rsqrt(jnp.mean(x * x, -1, keepdims=True) + 1e-6) * w


def forward(trunk, fish, routers, x):
    f32 = lambda a: a.astype(jnp.float32)
    xt, xp = x[:, 1:-1], x[:, :-2]
    h = f32(trunk["emb"])[xt] + f32(trunk["emb"])[xp] @ f32(trunk["light_a"][0]["o"]).T
    mlp = lambda h, b: h + jax.nn.relu(rms(h, f32(b["n1"])) @ f32(b["up"]).T) ** 2 @ f32(b["down"]).T * 0.5
    for b in trunk["light_a"]:
        h = mlp(h, b)
    # фішки: м'який MoE (усі NF вчаться щокроку — без простою, як у test_opt_split)
    gate = jax.nn.softmax(h @ f32(routers[0]), -1)                  # (B,T,E); E == NF
    for f in range(NF):
        z = jax.nn.relu(rms(h, f32(fish[f]["norm"])) @ f32(fish[f]["down"]).T)
        h = h + gate[..., f:f + 1] * (z @ f32(fish[f]["up"]).T)
    h = mlp(h, trunk["final"][0])
    lg = rms(h, f32(trunk["norm"])) @ f32(trunk["head"]).T
    y = x[:, 2:]
    ce = -jnp.take_along_axis(jax.nn.log_softmax(lg, -1), y[..., None], -1)[..., 0]
    return jnp.mean(ce), jnp.mean(h, (0, 1))


lossgrad = jax.jit(jax.value_and_grad(lambda t, f, r, x: forward(t, f, r, x), argnums=(0, 1, 2), has_aux=True))


class Data:
    """3 види тексту: x_{t+1} = (A_k[x_t] + B_k[x_{t-1}]) mod V з ймовірністю 0.85, інакше випадковий."""
    def __init__(self, seed):
        r = np.random.default_rng(1000 + seed)
        self.A, self.B = r.integers(0, V, (3, V)), r.integers(0, V, (3, V))
        self.seed = seed

    def batch(self, i, Bn=48, T=34):
        r = np.random.default_rng((self.seed, i))
        k = int(r.integers(0, 3))
        x = np.zeros((Bn, T), np.int32)
        x[:, :2] = r.integers(0, V, (Bn, 2))
        for t in range(2, T):
            nxt = (self.A[k][x[:, t - 1]] + self.B[k][x[:, t - 2]]) % V
            x[:, t] = np.where(r.random(Bn) < 0.85, nxt, r.integers(0, V, Bn))
        return jnp.asarray(x), k


# ------------------------------------------------------------------------------------------------- A. паритет
def parity(tag, dt, icfg):
    r = np.random.default_rng(0)
    trunk = mk_trunk(r, dt)
    fish, routers = mk_fish(r, dt)
    so = osp.SplitOpt(fish[0], routers[0], NF, M, d, icfg)
    to = TrunkOpt(trunk, icfg, osp.n_tensors(NF, M), d)
    tree = {"fish": fish, "fish_moe_router": routers, **trunk}
    full = instinct.make_spec(tree, stacked=())
    names = [e[0] for e in full]
    order = [n for n in names if n.startswith("fish")] + to.names
    spec = instinct.make_spec(tree, order=order, stacked=())
    st = instinct.init(tree, d, icfg, spec)
    ref = jax.jit(lambda t, g, s, lr, sit, loss, card: instinct.step(t, g, s, lr=lr, situation=sit, loss=loss, spec=spec,
                                                                     cfg=icfg, card=card))
    small0 = so.init_small()
    ts = to.state_zero(trunk, small0)
    small = {k: np.asarray(v) for k, v in to.attach(small0, ts["cols"]).items()}
    tms = {"m": ts["m"], "cs": ts["cs"]}
    qf, qr = so.seed_offsets()
    fs = [so.init_fish(f) for f in fish]
    rs = [so.init_router({"w": w}) for w in routers]
    fb, rb, tb = list(fish), list(routers), trunk
    worst = 0.0
    for it in range(6):
        sc = 0.01 * (30.0 if it == 3 else 1.0)
        g = jax.tree_util.tree_map(lambda a: jnp.asarray(r.standard_normal(a.shape).astype(np.float32) * sc).astype(a.dtype), tree)
        loss = jnp.float32(3.0 - 0.3 * it + (0.9 if it in (2, 3) else 0))
        sit, lr, card = jnp.asarray(r.standard_normal(d), jnp.float32), jnp.float32(2e-3), jnp.int32(it % 2)
        tree, st = ref(tree, g, st, lr, sit, loss, card)
        sm = {k: np.asarray(v) for k, v in so.prep(small, loss, sit, lr, card).items()}
        parts = []
        for f in range(NF):
            fb[f], m2, c2, pr, ds = so.fish(fb[f], g["fish"][f], *fs[f], sm, np.int32(osp.fish_off(f)), np.int32(f * qf), lr)
            fs[f] = (m2, c2); parts.append((osp.fish_off(f), pr, ds))
        for m in range(M):
            p2, m2, c2, pr, ds = so.router({"w": rb[m]}, {"w": g["fish_moe_router"][m]}, *rs[m], sm,
                                           np.int32(osp.router_off(NF, m)), np.int32(NF * qf + m * qr), lr)
            rb[m] = p2["w"]; rs[m] = (m2, c2); parts.append((osp.router_off(NF, m), pr, ds))
        gt = {k: g[k] for k in trunk}
        tb, tms, pr, ds = to.update(tb, gt, tms, sm, np.int32(NF * qf + M * qr), lr)
        parts.append((to.off, pr, ds))
        small = {k: np.asarray(v) for k, v in so.fin(so.merge(sm, parts)).items()}
        for k in trunk:
            for a, b in zip(jax.tree_util.tree_leaves(tb[k]), jax.tree_util.tree_leaves(tree[k])):
                worst = max(worst, dif(a, b))
        for leaf, v in tms["m"].items():
            worst = max(worst, dif(v, st["m"][leaf]))
        for leaf, v in tms["cs"].items():
            worst = max(worst, dif(v, st["cs"][leaf]))
        for f in range(NF):
            for k in osp.FKEYS:
                worst = max(worst, dif(fb[f][k], tree["fish"][f][k]))
        for k, v in small.items():
            if k in st:
                worst = max(worst, dif(v, st[k]))
    print(f"  A {tag}: найбільша різниця з монолітом за 6 кроків {worst:.3e} (P={len(spec)}, стовбур {to.n} тензорів)")
    assert worst == 0.0, worst


# ------------------------------------------------------------------------------------------------- B. сценарій
LR = float(sys.argv[sys.argv.index("--lr") + 1]) if "--lr" in sys.argv else 2e-3
T1, T2, T3, NDRY = 500, 300, 120, 24


def run_scenario(seed, icfg, tmp):
    data = Data(seed)
    r = np.random.default_rng(seed)
    dt = jnp.float32
    trunk = mk_trunk(r, dt)
    fish, routers = mk_fish(r, dt)
    # (1) «TPU»: моноліт над усім деревом
    tree = {"fish": fish, "fish_moe_router": routers, **trunk}
    spec = instinct.make_spec(tree, stacked=())
    st = instinct.init(tree, d, icfg, spec)
    ref = jax.jit(lambda t, g, s, lr, sit, loss, card: instinct.step(t, g, s, lr=lr, situation=sit, loss=loss, spec=spec,
                                                                     cfg=icfg, card=card))
    for i in range(T1):
        x, k = data.batch(i)
        (l, sit), (gt, gf, gr) = lossgrad({k_: tree[k_] for k_ in trunk}, tree["fish"], tree["fish_moe_router"], x)
        g = {"fish": gf, "fish_moe_router": gr, **gt}
        tree, st = ref(tree, g, st, jnp.float32(LR), sit, l, jnp.int32(k))
    tpu_dir = os.path.join(tmp, f"tpu_{seed}")
    mck.save(tpu_dir, {"params": tree, "opt": st, "step": jnp.int32(T1)})
    l_tpu = float(l)
    trunk = {k_: tree[k_] for k_ in trunk}
    # (2) «trn»: стовбур заморожений, фішки нові (down=0)
    fish, routers = mk_fish(np.random.default_rng(seed + 77), dt, zero_down=True)
    so = osp.SplitOpt(fish[0], routers[0], NF, M, d, icfg)
    qf, qr = so.seed_offsets()
    P0 = osp.n_tensors(NF, M)
    to = TrunkOpt(trunk, icfg, P0, d)
    small = so.init_small()
    fs = [so.init_fish(f) for f in fish]
    rs = [so.init_router({"w": w}) for w in routers]

    def step_split(i, fish, routers, trunk, small, fs, rs, tms=None, dry=None):
        """Крок «trn»: фішки+роутер (+ стовбур, якщо tms) за opt_split; dry — (ts) теплий старт без оновлення."""
        x, k = data.batch(i)
        (l, sit), (gt, gf, gr) = lossgrad(trunk, fish, routers, x)
        lr = jnp.float32(LR)
        sm = {k_: np.asarray(v) for k_, v in so.prep(small, l, sit, lr, jnp.int32(k)).items()}
        parts, fish, routers, fs, rs = [], list(fish), list(routers), list(fs), list(rs)
        for f in range(NF):
            fish[f], m2, c2, pr, ds = so.fish(fish[f], gf[f], *fs[f], sm, np.int32(osp.fish_off(f)), np.int32(f * qf), lr)
            fs[f] = (m2, c2); parts.append((osp.fish_off(f), pr, ds))
        for m in range(M):
            p2, m2, c2, pr, ds = so.router({"w": routers[m]}, {"w": gr[m]}, *rs[m], sm, np.int32(osp.router_off(NF, m)),
                                           np.int32(NF * qf + m * qr), lr)
            routers[m] = p2["w"]; rs[m] = (m2, c2); parts.append((osp.router_off(NF, m), pr, ds))
        if dry is not None:
            dry = to.dry_step(trunk, gt, dry, sm, lr)
        if tms is not None:
            trunk, tms, pr, ds = to.update(trunk, gt, tms, sm, np.int32(NF * qf + M * qr), lr)
            parts.append((to.off, pr, ds))
        small = {k_: np.asarray(v) for k_, v in so.fin(so.merge(sm, parts)).items()}
        return float(l), fish, routers, trunk, small, fs, rs, tms, dry

    S = (fish, routers, trunk, small, fs, rs)
    for i in range(T1, T1 + T2 - NDRY):
        l, *S2, _, _ = step_split(i, *S)
        S = tuple(S2)
    # теплий старт: останні NDRY кроків замороженої фази — паралельно «сухі» кроки стовбура
    tpu_st, _, _ = mck.restore(tpu_dir)
    ts_tpu, rep = to.state_tpu(trunk, S[3], tpu_st["params"], tpu_st["opt"], tpu_stacked=())
    assert not rep["miss"], rep["why"]
    dry0 = {"dry": to.state_zero(trunk, S[3]), "tpu+dry": ts_tpu}
    Sd = {kk: (S, v) for kk, v in dry0.items()}
    for i in range(T1 + T2 - NDRY, T1 + T2):
        for kk in Sd:
            S_, ts_ = Sd[kk]
            l, *S2, _, ts2 = step_split(i, *S_, dry=ts_)
            Sd[kk] = (tuple(S2), ts2)
    # без сухих кроків: базова замор. гілка = та сама траєкторія фішок (сухі кроки фішок не чіпають)
    Sbase = Sd["dry"][0]
    for kk in Sd:
        for a, b in zip(jax.tree_util.tree_leaves(Sd[kk][0][:3]), jax.tree_util.tree_leaves(Sbase[:3])):
            assert dif(a, b) == 0.0, "сухі кроки змінили фішки"
    variants = {
        "frozen": None,
        "zero": to.state_zero(trunk, Sbase[3]),
        "dry": to.set_gear(Sd["dry"][1], GEAR),
        "dry_g2": Sd["dry"][1],
        "tpu": to.set_gear(ts_tpu, GEAR),
        "tpu+dry": to.set_gear(Sd["tpu+dry"][1], GEAR),
        "zero_g0": to.set_gear(to.state_zero(trunk, Sbase[3]), GEAR),
    }
    out = {}
    for name, ts in variants.items():
        fish_, routers_, trunk_, small_, fs_, rs_ = Sbase
        tms = None
        if ts is not None:
            small_ = {k_: np.asarray(v) for k_, v in TrunkOpt.attach(small_, ts["cols"]).items()}
            tms = {"m": ts["m"], "cs": ts["cs"]}
        ls = []
        for i in range(T1 + T2, T1 + T2 + T3):
            l, fish_, routers_, trunk_, small_, fs_, rs_, tms, _ = step_split(i, fish_, routers_, trunk_, small_, fs_, rs_, tms)
            ls.append(l)
        out[name] = np.asarray(ls)
    return out, l_tpu, (to, so, Sbase, Sd, step_split, variants)


def resume_check(ctx, tmp):
    """C: «tpu+dry» — 10 кроків, зберегти, відновити, ще 10 == 20 без перерви; і збереження стану посеред сухих кроків."""
    to, so, Sbase, Sd, step_split, variants = ctx
    ts = variants["tpu+dry"]

    def run(n, S, small, tms, i0):
        fish_, routers_, trunk_, _, fs_, rs_ = S
        for i in range(i0, i0 + n):
            _, fish_, routers_, trunk_, small, fs_, rs_, tms, _ = step_split(i, fish_, routers_, trunk_, small, fs_, rs_, tms)
        return (fish_, routers_, trunk_, small, fs_, rs_), small, tms
    small0 = {k_: np.asarray(v) for k_, v in TrunkOpt.attach(Sbase[3], ts["cols"]).items()}
    tms0 = {"m": ts["m"], "cs": ts["cs"]}
    i0 = T1 + T2
    S20, sm20, tm20 = run(20, Sbase, small0, tms0, i0)
    S10, sm10, tm10 = run(10, Sbase, small0, tms0, i0)
    path = os.path.join(tmp, "res")
    tree = {"fish": S10[0], "routers": S10[1], "trunk": S10[2], "fs": S10[4], "rs": S10[5],
            "opt": {"small": sm10, "trunk_opt": tm10}}
    mck.write(path, jax.device_get(tree))
    tr, _, _ = mck.restore(path)
    fs = [tuple(x) for x in tr["fs"]]
    rs = [tuple(x) for x in tr["rs"]]
    tms = {"m": tr["opt"]["trunk_opt"]["m"], "cs": tr["opt"]["trunk_opt"].get("cs", {})}
    sm = {k_: np.asarray(v) for k_, v in tr["opt"]["small"].items()}
    Sr, smr, tmr = run(10, (list(tr["fish"]), list(tr["routers"]), tr["trunk"], None, fs, rs), sm, tms, i0 + 10)
    w = 0.0
    for a, b in zip(jax.tree_util.tree_leaves((Sr[:3], smr, tmr["m"])), jax.tree_util.tree_leaves((S20[:3], sm20, tm20["m"]))):
        w = max(w, dif(a, b))
    # стан теплого старту (ts з cols) теж переживає запис/читання
    p2 = os.path.join(tmp, "res_dry")
    mck.write(p2, {"trunk_opt": jax.device_get(Sd["tpu+dry"][1])})
    back, _, _ = mck.restore(p2)
    for a, b in zip(jax.tree_util.tree_leaves(back["trunk_opt"]), jax.tree_util.tree_leaves(jax.device_get(Sd["tpu+dry"][1]))):
        w = max(w, dif(a, b))
    print(f"  C resume (10+зберегти+10 проти 20; стан сухих кроків): найбільша різниця {w:.3e}")
    assert w == 0.0, w


def package_check(ctx, tmp):
    """D: пакет trn.trunk_opt (npz) → load_package; і шлях train_trn: ckpt_trn.flatten/write_local/read_local/unflatten."""
    from trn import ckpt_trn as ck, trunk_opt as tro
    to, so, Sbase, Sd, _, _ = ctx
    ts = jax.device_get(Sd["tpu+dry"][1])
    p = os.path.join(tmp, "pkg")
    mck.write(p, {"trunk_opt": ts}, extra={"names": to.names}, backend="npz")
    back, _ = tro.load_package(p, jax.device_get(Sbase[2]))
    lp = os.path.join(tmp, "trnck")
    tr = {"layers": [np.zeros(2)], "trunk_opt": back}
    ck.write_local(lp, ck.flatten(tr), {"step": 1})
    items, _ = ck.read_local(lp)
    got = ck.unflatten(items)["trunk_opt"]
    w = 0.0
    for a, b in zip(jax.tree_util.tree_leaves(got), jax.tree_util.tree_leaves(ts)):
        w = max(w, dif(a, b))
    assert set(got) >= {"m", "cols"} and len(jax.tree_util.tree_leaves(got)) == len(jax.tree_util.tree_leaves(ts))
    print(f"  D пакет + чекпойнт trn (ckpt_trn): найбільша різниця {w:.3e}")
    assert w == 0.0, w


GEAR = 0
if __name__ == "__main__":
    icfg = main5.icfg("bf16")
    parity("main5 bf16+SR", jnp.bfloat16, dataclasses.replace(icfg, lr_peak=3e-3))
    parity("main5 f32", jnp.float32, main5.icfg("f32"))
    icf = dataclasses.replace(main5.icfg("f32"), cards=4)
    res, ctx = [], None
    with tempfile.TemporaryDirectory() as tmp:
        for s in range(SEEDS):
            o, l_tpu, c = run_scenario(s, icf, tmp)
            res.append(o)
            ctx = ctx or c
            print(f"  B сід {s}: loss кінця «TPU» {l_tpu:.3f}; " + ", ".join(
                f"{k} {v[0]:.3f}" for k, v in o.items()) + "  (1-й крок після розморожування)")
        resume_check(ctx, tmp)
        package_check(ctx, tmp)
    names = list(res[0])
    L = {k: np.mean([r_[k] for r_ in res], 0) for k in names}
    base = L["frozen"]
    print("\n  B середнє по сідах, Δloss проти frozen (мінус = краще):")
    print("  " + "варіант".ljust(9) + "".join(f"{h:>9}" for h in ("крок1", "кр2", "кр3", "1-5", "1-10 max", "1-20", "21-60", "61-120")))
    for k in names:
        dd = L[k] - base
        print("  " + k.ljust(9) + "".join(f"{v:>9.4f}" for v in (dd[0], dd[1], dd[2], dd[:5].mean(), dd[:10].max(), dd[:20].mean(),
                                                                 dd[20:60].mean(), dd[60:].mean())))
    print("\n  B абсолютний loss (середнє по сідах), кроки 1..10 після розморожування:")
    for k in names:
        print("  " + k.ljust(9) + " ".join(f"{v:.3f}" for v in L[k][:10]))
    print("OK")
