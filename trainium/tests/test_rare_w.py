"""08.12 RCW/RCB: вага рідкісних цілей. Запуск: python tests/test_rare_w.py
 A) без переповнення значення і градієнт побітово як без RCW;  B) значення = старе означення
 C) середнє градієнта по ВСІХ вибірках = градієнт повної втрати (незміщеність), разом з сумішшю замка g і голками
 D) велика місткість: повний градієнт точно, значення має те саме матсподівання, що мала місткість;  E) план хоста"""
import itertools, os, sys
os.environ["JAX_PLATFORMS"] = "cpu"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import dataclasses, types
import numpy as np, jax, jax.numpy as jnp
from memarch_jax import ce, model
from trn import meshstep2 as ms2
V, K, T, d = 64, 8, 12, 6
cnt = np.arange(V, 0, -1); cnt[-1] = 0
rng = np.random.default_rng(0)
W0 = jnp.asarray(rng.standard_normal((V, d)), jnp.float32); h0 = jnp.asarray(rng.standard_normal((1, T, d)), jnp.float32)
g0 = jnp.asarray(rng.uniform(0, .6, (1, T)), jnp.float32)
def sc_of(C):
    s = ce.short_consts(cnt, V, K); s["rare_cap"] = C / T; return s
real = ce.short_rare_capacity; ce.short_rare_capacity = lambda n, s: min(n, int(round(s["rare_cap"] * n)))
cfg = types.SimpleNamespace(remind_mask_main=True, remind_tok0=10 ** 6, ce_chunk=V, remind_cand=False, remind_q=1, rope=False, remind_w=0.0,
                            read_cost=0.0, remind_use_w=0.0)
def run(y, idx, C0, rcw, big=None, rem=None):
    os.environ["RCW"] = "1" if rcw else "0"
    rem = np.zeros((1, T), np.int8) if rem is None else rem
    xy = jnp.asarray(np.r_[0, y][None], jnp.int32); c1 = jnp.asarray(np.where(np.arange(T) % 3 == 0, y, 1)[None], jnp.int32)
    def f(h, W, g):
        sc = sc_of(C0)
        ts = dict(_hn_done=h, lh=None, c1=c1, g=g, tau=jnp.float32(0), stats={}, _light_done=jnp.float32(0))
        orig = ce.short_logp
        ce.short_logp = lambda *a, **k: orig(*a, **dict(k, rare_idx=jnp.asarray(idx, jnp.int32)))
        try:
            t, tot, _, st = model.loss_terms({"head": W}, {"sc": sc}, xy, {"rem": jnp.asarray(rem)}, jnp.float32(0), cfg, True, _ts=ts,
                                             _ce_rare_capacity=big)
        finally:
            ce.short_logp = orig
        return t["main"], st
    (v, st), gr = jax.value_and_grad(f, argnums=(0, 1, 2), has_aux=True)(h0, W0, g0)
    return float(v), [np.asarray(x, np.float64) for x in gr], {k: float(x) for k, x in st.items() if np.ndim(x) == 0}
y = np.array([20, 3, 21, 30, 5, 41, 22, 50, 2, 33, 20, 7])          # 8 рідкісних
pos = np.flatnonzero(y >= K); fill = np.flatnonzero(y < K)
full = np.r_[pos, fill]
a, b = run(y, full[:9], 9, False), run(y, full[:9], 9, True)
assert a[0] == b[0] and all(np.array_equal(p, q) for p, q in zip(a[1], b[1])) and b[2]["rare_full_add"] == 0
print("A OK: без переповнення побітово")
F = run(y, full, T, False)
for nm, rem in (("без голок", None), ("голка", np.eye(T, dtype=np.int8)[[int(pos[-1])]])):
    pr = [] if rem is None else [int(pos[-1])]; rest = [p for p in pos if p not in pr]; C = 5
    G = [0, 0, 0]; G0 = [0, 0, 0]; v1 = v0 = add = 0; n = 0
    for s in itertools.combinations(rest, C - len(pr)):
        i = np.array(pr + list(s)); r1, r0 = run(y, i, C, True, rem=rem), run(y, i, C, False, rem=rem)
        assert abs(r1[0] - r0[0]) < 1e-6; v1 += r1[0]; add += r1[2]["rare_full_add"]; n += 1
        G = [x + q for x, q in zip(G, r1[1])]; G0 = [x + q for x, q in zip(G0, r0[1])]
    e1 = max(np.abs(x / n - f).max() / np.abs(f).max() for x, f in zip(G, F[1])); e0 = max(np.abs(x / n - f).max() / np.abs(f).max() for x, f in zip(G0, F[1]))
    assert e1 < 0.008 and e0 > 0.05 and abs((v1 + add) / n - F[0]) < 1e-6
    print(f"B, C OK ({nm}): {n} вибірок, значення = старе; похибка середнього градієнта {e1:.1e} (без ваги {e0:.2f}); значення + rare_full_add = повна втрата")
B = run(y, full[:10], 5, True, big=10)
assert max(np.abs(p - q).max() / np.abs(q).max() for p, q in zip(B[1], F[1])) < 0.008      # крок bf16 = 2^-8
m = np.mean([run(y, np.array(s), 5, False)[0] for s in itertools.combinations(pos, 5)])
assert abs(B[0] - m) < 1e-6 and abs(B[0] + B[2]["rare_full_add"] - F[0]) < 1e-6
print("D OK: велика місткість — повний градієнт; значення без стрибка")
ce.short_rare_capacity = real
V2, T2 = 131328, 8192; c2 = np.arange(V2, 0, -1); c2[-1] = 0; sc = ce.short_consts(c2, V2, 8192)
cf = types.SimpleNamespace(B=1, T=T2, remind_blank=False); os.environ.update(RCB="4096", RCB_THR="0.06")
def xy_of(ns):
    x = np.full((len(ns), T2 + 1), 5); [x[i].__setitem__(slice(T2 + 1 - n, None), rng.integers(9000, 130000, n)) for i, n in enumerate(ns)]; return x
for ns, big, lost in (([2560, 1000], False, 0), ([2700, 2000], False, 140), ([3500, 3500], True, 0), ([5000, 3000], True, 904)):
    st, i = ms2.rare_plan(xy_of(ns), {"rem": np.zeros((2, T2), np.int8)}, cf, {"sc": sc}, ms2.rare_big_rows(cf, {"sc": sc}))
    assert st["big"] == big == (i is not None) and st["unsampled"] == lost and (i is None or i.shape == (2, 4096) and all(len(set(r)) == 4096 for r in i.tolist())), (ns, st)
print("E OK: план хоста")
