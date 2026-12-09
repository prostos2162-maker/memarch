"""08.12: збій S3 не губить шматків і не зупиняє навчання. Запуск: python tests/test_s3_wait.py  (тимчасове — у $TMP)
aws cli замінено заглушкою над локальною текою, яка вміє «лежати» для окремих джерел.
 A) без збоїв потік «s3» побітово = локальний корінь (звичайний шлях не змінився), разом з межами епох
 B) збій одного джерела: батчі йдуть далі з інших, жодного пропуску шматка; після відновлення кожен документ — рівно раз
 C) після довгого збою немає «наздоганяння»: джерело/вид повертається на свою частку, а не сотнями кроків поспіль
 D) стан посеред збою → JSON → новий процес: документи не губляться й не повторюються; наздоганяння теж немає
 E) лежить усе: HostLoader чекає, стан останнього виданого батчу не змінюється, starved_since; далі продовжує; close() швидкий
 F) відсутній файл і справді битий пропускаються; зіпсований у дорозі завантажується знову; збій масок не дає шматка без масок
 G) завислий aws (без помилки) не блокує решту;  H) список шматків під час збою не блокує і не «дочитує» джерело"""
import json, os, shutil, subprocess, sys, tempfile, threading, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import zstandard as zstd
from memarch_jax import data

EOS = 7
root = tempfile.mkdtemp(prefix="s3wait_")
S3 = "s3://b/t"
nid = [100]
real_run, real_ls = subprocess.run, data._ls_raw
down, hang, calls = set(), set(), []
hook = {}


def shard(src, name, n, L=5):
    os.makedirs(os.path.join(root, src), exist_ok=True)
    ids, t = [], []
    for _ in range(n):
        ids.append(nid[0]); t += [nid[0]] * L + [EOS]; nid[0] += 1
    with open(os.path.join(root, src, name + ".u32.zst"), "wb") as f:
        f.write(zstd.ZstdCompressor().compress(np.asarray(t, np.uint32).tobytes()))
    return ids


def fake(cmd, **k):
    assert cmd[:3] == ["aws", "s3", "cp"], cmd
    src = cmd[4].rstrip("/").split("/")[-1]; nm = cmd[cmd.index("--include") + 1][:-2]; dst = cmd[5]
    calls.append((src, nm))
    R = lambda rc, e="": type("R", (), dict(returncode=rc, stderr=e))()
    while src in hang:
        time.sleep(0.02)
    if src in hook:
        r = hook[src](nm, dst)
        if r is not None:
            return R(*r)
    if src in down or "*" in down:
        return R(1, "fatal error: Could not connect to the endpoint URL")
    for x in os.listdir(os.path.join(root, src)):
        if x.startswith(nm + "."):
            shutil.copy(os.path.join(root, src, x), dst)
    return R(0)


def fake_ls(r, s):
    if r.startswith("s3://"):
        if s in down or "*" in down:
            raise subprocess.CalledProcessError(255, "aws s3 ls", stderr="Could not connect")
        return real_ls(root, s)
    return real_ls(r, s)


subprocess.run, data._ls_raw = fake, fake_ls
data.FETCH_WAIT, data.FETCH_WAIT_MAX, data.REFRESH_S, data.NO_REREAD = 0.02, 0.05, 0.0, True
nc = [0]


def corpus(w, r=S3, seq=59, **k):
    nc[0] += 1
    return data.Corpus(w, root=r, seq=seq, seed=1, cache=os.path.join(root, f"_c{nc[0]}"), eos=EOS, **k)


def docs(xs):
    """Номери документів у потоці (кожен документ — 5 однакових слів)."""
    f = np.concatenate([np.asarray(x).reshape(-1) for x in xs])
    u, c = np.unique(f[f >= 100], return_counts=True)
    return dict(zip(u.tolist(), c.tolist()))


def drain(c, B=2, limit=10 ** 6, wait=5.0):
    out, t0 = [], time.time()
    while len(out) < limit:
        try:
            out.append(c.batch(B)); t0 = time.time()
        except data.NotReady:
            assert time.time() - t0 < wait, "не відновилось"
            time.sleep(0.01)
        except data.Exhausted:
            break
    return out


ids = {s: sum([shard(s, f"{s}_{j}", 60) for j in range(5)], []) for s in ("a", "b", "c")}
w3 = {"a": 0.5, "b": 0.3, "c": 0.2}

# A
x, y = corpus(w3), corpus(w3, root)
xs, ys = drain(x), drain(y)
assert len(xs) == len(ys) > 20 and all(np.array_equal(p, q) for p, q in zip(xs, ys)) and x.state_dict() == y.state_dict()
data.NO_REREAD = False
x, y = corpus(w3), corpus(w3, root)
assert all(np.array_equal(x.batch(2), y.batch(2)) for _ in range(90)) and x.sources[0].epoch >= 1
data.NO_REREAD = True
print("A OK: без збоїв s3 побітово = локально, і через межу епохи")


def whole(c, out, keys="abc"):
    got = docs(out + [c.buf])
    want = sum((ids[k] for k in keys), [])
    assert sorted(got) == sorted(want) and set(got.values()) == {5}, (len(got), len(want), set(got.values()))


# B
c = corpus(w3); out = drain(c, limit=4); down.add("a")
out += drain(c, limit=18)
assert c.sources[0].blocked() and data.WAITS and not data.BAD_SHARDS, (c.sources[0].blocked(), data.WAITS)
w = list(data.WAITS.values())[0]
assert w["tries"] >= 1 and "connect" in w["err"]
time.sleep(0.3); down.clear(); time.sleep(0.2)
out += drain(c); whole(c, out)
assert not data.BAD_SHARDS and not data.WAITS
print("B OK: збій одного джерела — навчання йде на решті, після відновлення кожен документ рівно раз")

# C, D
for s, n in (("p", 12), ("q", 12), ("r", 12)):
    ids[s] = sum([shard(s, f"{s}_{j}", 150) for j in range(n)], [])
kinds = {"k0": {"p": 0.5}, "k1": {"q": 0.3}, "k2": {"r": 0.2}}


def kc():
    nc[0] += 1
    return data.KindCorpus(kinds, [[0, 1], [1, 2], [2, 0]], 1, root=S3, seq=59, seed=1, cache=os.path.join(root, f"_c{nc[0]}"), eos=EOS)


def kind_run(c, n):
    ks = []
    for _ in range(n):
        while True:
            try:
                xy = c.batch(1); break
            except data.NotReady:
                time.sleep(0.01)
        ks.append(int(c.extra()["kind"][0, 0])); stream.append(xy)
    return ks


def longest(ks, k):
    m = r = 0
    for v in ks:
        r = r + 1 if v == k else 0; m = max(m, r)
    return m


for resume in (False, True):
    stream = []
    c = kc(); kind_run(c, 10); down.add("p")
    ks = kind_run(c, 110)
    assert c.subs[0].blocked()
    tail = ks[-60:]
    assert 0 not in tail and abs(tail.count(1) / 60 - 0.6) < 0.05, "решта видів — у своїх відносних частках"
    assert c.n == 120 and abs(c.count.sum() - 120) < 1e-6
    if resume:
        st = json.loads(json.dumps(c.state_dict()))
        left = [np.array(s["buf"]) for s in st["subs"]]
        down.clear(); c = kc(); c.load_state_dict(st)
    else:
        down.clear(); time.sleep(0.3)
    ks = kind_run(c, 100)
    assert longest(ks, 0) <= 3 and abs(ks.count(0) - 50) <= 4, (longest(ks, 0), ks.count(0))
    rest = []
    try:
        while True:
            rest.append(c.batch(1))
    except data.Exhausted:
        pass
    got = docs(stream + rest + [s.buf for s in c.subs]); want = ids["p"] + ids["q"] + ids["r"]
    assert sorted(got) == sorted(want) and set(got.values()) == {5}
    print(f"{'D' if resume else 'C'} OK: {'resume зі стану посеред збою' if resume else 'після збою'} — вид повертається на свою частку "
          f"({ks.count(0)}/100, поспіль ≤ {longest(ks, 0)}), кожен документ рівно раз")

# E
c2 = corpus(w3); c = corpus(w3); hl = data.HostLoader(c, 2, depth=2); out = [hl.next()[0] for _ in range(4)]; down.add("*")
t0 = time.time()
while hl.starved_since is None:
    if not hl.q.empty():
        out.append(hl.next()[0])
    assert time.time() - t0 < 20; time.sleep(0.002)
while not hl.q.empty():
    out.append(hl.next()[0])
s0 = json.dumps(hl.state_dict()); time.sleep(0.5)
assert json.dumps(hl.state_dict()) == s0 and hl.starved_since is not None and hl.t.is_alive()
c2.load_state_dict(json.loads(s0))              # чекпойнт, записаний під час паузи
down.clear(); whole(c2, list(out) + drain(c2))
hl_out = list(out)
try:
    while True:
        hl_out.append(hl.next()[0])
except data.Exhausted:
    pass
whole(c, hl_out); assert hl.starved_since is None
c = corpus(w3); hl = data.HostLoader(c, 2); hl.next(); down.add("*"); time.sleep(0.5); t0 = time.time()
while not hl.q.empty():
    hl.next()
hl.close(); assert time.time() - t0 < 3
down.clear()
print("E OK: лежить усе — чекаємо, стан для чекпойнта незмінний і правильний, далі продовжуємо; close() не зависає")

# F
for s in ("m",):
    ids_m = {j: shard(s, f"m_{j}", 20) for j in range(5)}
np.save(os.path.join(root, "m", "m_2.drop.npy"), np.arange(10))
st = {"m_3": 0, "m_2": 0}


def hk(nm, dst):
    if nm == "m_0":
        return 0, ""                                              # є в списку, але сховище каже: такого файлу немає
    if nm == "m_1":
        open(os.path.join(dst, nm + ".u32.zst"), "wb").write(b"broken"); return 0, ""
    if nm == "m_3" and st["m_3"] == 0:
        st["m_3"] = 1; open(os.path.join(dst, nm + ".u32.zst"), "wb").write(b"broken"); return 0, ""
    if nm == "m_2" and st["m_2"] < 8:                              # 8 невдач поспіль: шматок уже є, маска — ні
        st["m_2"] += 1; shutil.copy(os.path.join(root, "m", nm + ".u32.zst"), dst); return 1, "timeout on m_2.drop.npy"


hook["m"] = hk
c = corpus({"m": 1.0}); got = docs(drain(c) + [c.buf])
assert sorted(data.BAD_SHARDS) == ["m/m_0", "m/m_1"], data.BAD_SHARDS
assert sorted(got) == sorted(ids_m[3] + ids_m[4] + ids_m[2][10:]) and st["m_2"] == 8
data.BAD_SHARDS.clear(); hook.clear()
print("F OK: відсутній і битий пропущено; зіпсований у дорозі й 8 збоїв маски — шматок узято, і з маскою")

# G
data.TAKE_PATIENCE = 0.3
c = corpus(w3); out = drain(c, limit=4); hang.add("b"); t0 = time.time(); out += drain(c, limit=22)
assert c.sources[1].blocked() and time.time() - t0 < 5
hang.clear(); time.sleep(0.2); out += drain(c); whole(c, out); data.TAKE_PATIENCE = 120.0
print("G OK: завислий aws не блокує решту джерел")

# H
data.REFRESH_S = 0.01
c = corpus({"a": 1.0}); out = drain(c, limit=2)
time.sleep(0.6)   # 09.12: дати наступному шматку передзавантажитись ДО збою (без цього — гонка в самому тесті)
down.add("*"); n0 = len(c.sources[0].order)
slow = data._ls_raw
data._ls_raw = lambda r, s: (time.sleep(1.0), slow(r, s))[1]
t0 = time.time(); out += drain(c, limit=2); assert time.time() - t0 < 0.9 and not c.sources[0].exhausted
down.clear(); data._ls_raw = slow; new = shard("a", "a_9", 10); ids["a"] += new
time.sleep(1.1); out += drain(c); whole(c, out, "a")
print("H OK: список під час збою — у фоні; новий шматок підхоплено")

subprocess.run, data._ls_raw = real_run, real_ls
shutil.rmtree(root, ignore_errors=True)
print("S3_WAIT_OK")
