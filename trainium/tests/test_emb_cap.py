"""08.12: місткість обміну emb (REC_CAP) — data.EmbFit. Запуск: python tests/test_emb_cap.py
 A) найгірші рядки тексту (різні id одного шарда; випадкові; дамп словника): межа дотримана, жодне слово не загублене
 B) звичайний текст: батчі побітово як без EmbFit;  C) resume посеред розрізаних рядків — той самий потік
 D) нагадування: синтетика і текст з голками на найгіршому тексті ≤ cap; голки, rem, rem_y не змінені
 E) місця рідкісної CE: у межах — побітово host_rare_idx, понад — C різних рідкісних місць з усього рядка, rem завжди
 F) битий шматок пропускається, короткий .score не падає, мережевий збій — повтор"""
import json, os, sys, tempfile
os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import zstandard as zstd
from memarch_jax import data, ce
from trn import meshstep2 as ms2

V, K, W, CAP, EOS, T = 131328, 8192, 64, 96, 131072, 8192
rng = np.random.default_rng(0)
cnt = np.zeros(V, np.int64); cnt[rng.permutation(V - 1)[:100000]] = rng.integers(1, 10 ** 6, 100000); cnt[EOS] = 10 ** 9
sc = ce.short_consts(cnt, V, K)
rare_ids = np.flatnonzero(np.asarray(sc["sv_pos"]) == K); rare_ids = rare_ids[rare_ids < V - 1]
fit = lambda: data.EmbFit(sc["sv_ids"], V, W, CAP, stripe=True, needle=(1000, 1576))


def brute(row):
    u = np.unique(row); u = u[np.asarray(sc["sv_pos"])[u] == K]
    return int(np.bincount(u % W, minlength=W).max()) if len(u) else 0


def shard(root, src, name, docs):
    os.makedirs(os.path.join(root, src), exist_ok=True)
    with open(os.path.join(root, src, name + ".u32.zst"), "wb") as f:
        f.write(zstd.ZstdCompressor().compress(np.concatenate([np.append(d, EOS) for d in docs]).astype(np.uint32).tobytes()))


data.REFRESH_S = 0.0
root = tempfile.mkdtemp(prefix="embcap_", dir=os.environ.get("EMBCAP_TMP"))
one = rare_ids[rare_ids % W == 5]
hard = [np.tile(one, 5)[:9000], rng.permutation(rare_ids)[:30000], rare_ids[:30000], rng.integers(0, EOS, 20000)] * 3
shard(root, "hard", "h_0", hard)
easy = [rng.choice(np.asarray(sc["sv_ids"]), int(rng.integers(50, 4000))) for _ in range(400)]
shard(root, "easy", "e_0", easy)
mk = lambda s, f, bf=0.0: (lambda c: (setattr(c, "fit", f), setattr(c, "bos_frac", bf), c)[2])(
    data.Corpus({s: 1.0}, root=root, seq=T, seed=3, cache=root, eos=EOS))

# A
data.NO_REREAD = True
src = np.concatenate(mk("hard", None).sources[0]._load(0))
for B in (1, 4):
    f = fit(); c = mk("hard", f); got, cuts, n, real = [], [], 0, f.split
    def spy(row, eos):
        o, rest = real(row, eos); cuts.append(len(row) - len(rest)); return o, rest
    f.split = spy
    try:
        while True:
            cuts.clear()
            xy = c.batch(B); n += B
            assert max(map(brute, xy)) <= f.text_cap and np.array_equal(f.load(xy), [brute(r) for r in xy])
            got.append((xy.copy(), list(cuts)))
    except data.Exhausted:
        pass
    # справжній текст = кожен рядок до місця різання; порядок різаних рядків у батчі відновлюємо за EOS + повтором початку
    txt = []
    for xy, cu in got:
        cu = list(cu)
        for row in xy:
            if cu and cu[0] < T + 1 and row[cu[0]] == EOS and np.array_equal(row[cu[0] + 1:], np.resize(row[:cu[0]], T + 1 - cu[0])[:T - cu[0]]):
                assert cu[0] >= f.text_cap; txt.append(row[:cu.pop(0)])
            else:
                txt.append(row)
        assert not cu
    txt = np.concatenate(txt + [c.buf.astype(np.int64)])
    assert np.array_equal(np.sort(txt), np.sort(src)), (len(txt), len(src))
    if B == 1:
        assert np.array_equal(txt, src)                                      # і порядок слів той самий
    print(f"A OK: найгірший текст, B={B}: рядків {n}, розрізано {f.n_split}; усі {len(src)} слів корпусу на місці, кожне рівно раз")

# B
data.NO_REREAD = False
for bf in (0.0, 0.25):
    a, b = mk("easy", None, bf), mk("easy", fit(), bf)
    for _ in range(8):
        assert np.array_equal(a.batch(8), b.batch(8))
    assert a.state_dict() == b.state_dict()
print("B OK: текст у межах — побітово як було (і стан)")

# C
a = mk("hard", fit(), 0.25); [a.batch(3) for _ in range(4)]
st = json.loads(json.dumps(a.state_dict())); b = mk("hard", fit(), 0.25); b.load_state_dict(st)
for _ in range(4):
    assert np.array_equal(a.batch(3), b.batch(3))
print("C OK: resume")

# D
def rem(f_):
    r = data.Reminders(0.5, T, n=16, dist=2082, tok0=1000, seed=0, V=V, synth=10, pack=True, pack_round=256, pack_mult=W,
                       doc_eos=EOS, near=0.3, near_max=2000, blank=True, tail=True)
    r.same_fmt, r.per_row, r.far_log, r.short, r.fit = True, 8, 0.75, False, f_
    r.pchanges = [(0, len(r.plevels) - 1)]
    return r
nz = lambda x: (x >= 1000) & (x <= 1576)
for kind in ("synth", "text"):
    f = fit(); r0, r1 = rem(None), rem(f); worst0 = worst1 = 0; chg = []
    c = mk("hard", f)
    for j in range(6):
        x = np.zeros((8, T + 1), np.int32) if kind == "synth" else c.batch(8)
        if kind == "synth":
            x[:, 0] = np.arange(8); x[:, 1] = j
        else:
            x[:, 100:700] = rng.integers(1000, 1577, (8, 600))      # найгірше: багато слів, які Reminders замінить сміттям
        n_ = 3 if kind == "synth" else 50
        (x0, e0), (x1, e1) = r0(x, n=n_), r1(x, n=n_)
        worst0, worst1 = max(worst0, max(map(brute, x0))), max(worst1, max(map(brute, x1)))
        assert max(map(brute, x1)) <= CAP
        assert all(np.array_equal(e0[k_], e1[k_]) for k_ in e0) and np.array_equal(nz(x0), nz(x1)) and np.array_equal(x0[nz(x0)], x1[nz(x1)])
        chg.append((x0 != x1).mean())
        if kind == "text":
            same = x0 == x                                           # слова справжнього тексту не чіпаємо
            assert np.array_equal(x1[same], x[same])
    print(f"D OK {kind}: max/шард {worst0} → {worst1}, змінено {100 * np.mean(chg):.2f}% слів (лише сміття), голки/rem/rem_y ті самі")

# E
C = ce.short_rare_capacity(T, sc)
y = np.stack([rng.choice(np.asarray(sc["sv_ids"]), T), rng.choice(rare_ids, T)]); y[0, :C] = rare_ids[:C]
rm = np.zeros((2, T), np.int8); rm[1, -5:] = 1
i0 = np.stack([ce.host_rare_idx(y[i], sc, rm[i]) for i in range(2)]); i1 = ms2.sample_rare_idx(y, rm, i0, sc)
assert np.array_equal(i0[0], i1[0]) and len(np.unique(i1[1])) == C and set(range(T - 5, T)) <= set(i1[1].tolist())
assert np.array_equal(i1, ms2.sample_rare_idx(y, rm, i0, sc)) and (i1[1] > T // 2).mean() > 0.45 and (i0[1] > T // 2).mean() < 0.01
print("E OK: рідкісна CE — у межах побітово, понад — рівномірно з усього рядка")

# F
shard(root, "br", "b_0", easy[:20]); shard(root, "br", "b_1", easy[20:40])
open(os.path.join(root, "br", "b_0.u32.zst"), "wb").write(b"not zstd")
np.save(os.path.join(root, "br", "b_1.score.npy"), np.full(5, 2.7, np.float32))
c = data.Corpus({"br": 1.0}, root=root, seq=255, seed=0, cache=root, eos=EOS); [c.batch(4) for _ in range(5)]
assert data.BAD_SHARDS == ["br/b_0"], data.BAD_SHARDS
import subprocess
real, calls = subprocess.run, []
def fake(cmd, **k):
    calls.append(1); d = cmd[5]
    if len(calls) >= 3:
        open(os.path.join(d, "n_0.u32.zst"), "wb").write(b"x"); open(os.path.join(d, "n_0.drop.npy"), "wb").write(b"x")
    elif len(calls) == 2:
        open(os.path.join(d, "n_0.u32.zst"), "wb").write(b"x")      # шматок є, маски — ні: раніше це мовчки приймалось
    return type("R", (), dict(returncode=0 if len(calls) >= 3 else 1, stderr="net"))()
data.FETCH_WAIT = 0.0; subprocess.run = fake
got = data._fetch("s3://b/t", "s", "n_0", os.path.join(root, "_c")); subprocess.run = real
assert len(calls) == 3 and got[0] and got[1] and not got[2]
print("F OK: битий шматок, короткий score, повтор завантаження з масками")
# G: «s3»-корінь (заглушка aws з локальної теки): прочитані шматки зникають з кешу, потік той самий, що з локального кореня
import shutil
for j in range(6):
    shard(root, "ev", f"v_{j}", easy[j * 10:j * 10 + 10])
def fake3(cmd, **k):
    nm = cmd[cmd.index("--include") + 1][:-2]
    for x in os.listdir(os.path.join(root, "ev")):
        if x.startswith(nm + "."):
            shutil.copy(os.path.join(root, "ev", x), cmd[5])
    return type("R", (), dict(returncode=0, stderr=""))()
raw = data._ls_raw; data._ls_raw = lambda r, s_: raw(root, s_) if r.startswith("s3://") else raw(r, s_)
subprocess.run = fake3; cc = os.path.join(root, "_c3"); data.NO_REREAD = True; mxn = 0; out = []
for r_ in ("s3://b/t", root):
    c = data.Corpus({"ev": 1.0}, root=r_, seq=1023, seed=1, cache=cc, eos=EOS); o_ = []
    try:
        while True:
            o_.append(c.batch(2)); mxn = max(mxn, len([x for x in os.listdir(os.path.join(cc, "ev")) if x.endswith(".zst")]))
    except data.Exhausted:
        pass
    out.append(np.concatenate(o_))
subprocess.run = real; data._ls_raw = raw
assert np.array_equal(*out) and mxn <= 3 and len(os.listdir(os.path.join(root, "ev"))) == 6, mxn
print(f"G OK: у кеші щонайбільше {mxn} шматки з 6, потік побітово той самий")
shutil.rmtree(root, ignore_errors=True)
