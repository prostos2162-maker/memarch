"""24.11 (bug_hunt_2411): data.NO_REREAD і відновлення джерела на 2-му колі без нових шматків.
 E) старий формат, epoch 1, нових шматків нема → раніше assert (падіння resume); тепер: NO_REREAD → джерело
    дочитане, Corpus бере інші; без NO_REREAD → нове коло (як _advance).
 F) NO_REREAD: джерело дочитує все → не перечитує, Corpus продовжує з іншого; нові шматки повертають джерело.
 G) KindCorpus: вид, де всі джерела дочитані, випадає з розкладу.
Запуск: python tests/test_data_noreread.py"""
import os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import zstandard as zstd
from memarch_jax import data

EOS = 7
_id = [100]


def shard(root, src, name, n):
    os.makedirs(os.path.join(root, src), exist_ok=True)
    toks, ids = [], set()
    for _ in range(n):
        d = _id[0]; _id[0] += 1
        ids.add(d)
        toks += [d, EOS]
    with open(os.path.join(root, src, name + ".u32.zst"), "wb") as f:
        f.write(zstd.ZstdCompressor().compress(np.asarray(toks, np.uint32).tobytes()))
    return ids


data.REFRESH_S = 0.0
# ---- E
for flag in (True, False):
    data.NO_REREAD = flag
    data.OLD_SHARDS.clear(); data.WRAPS.clear()
    root = tempfile.mkdtemp(prefix="noreread_")
    shard(root, "a", "a_0", 3); shard(root, "a", "a_1", 3)
    s = data._Source(root, "a", os.path.join(root, "_c"), seed=1, rank=0, world=1, eos=EOS)
    data.OLD_SHARDS["a"] = ["a_0", "a_1"]
    s.restore({"epoch": 1, "si": 0, "di": 1, "off": 0})
    if flag:
        assert s.exhausted
        try:
            s.next_piece(2); raise SystemExit("E: дочитане джерело віддало дані")
        except data.Exhausted:
            pass
    else:
        assert not s.exhausted and s.epoch == 2 and len(s.order) == 2
print("E OK: resume на 2-му колі без нових шматків не падає")

# ---- F
data.NO_REREAD = True
data.OLD_SHARDS.clear(); data.WRAPS.clear()
root = tempfile.mkdtemp(prefix="noreread_")
ia = shard(root, "a", "a_0", 4)
ib = shard(root, "b", "b_0", 200)
c = data.Corpus({"a": 0.5, "b": 0.5}, root=root, seq=3, seed=0, cache=os.path.join(root, "_c"), eos=EOS)
seen = []
for _ in range(20):
    seen += [int(v) for v in c.batch(2).reshape(-1) if v != EOS]
got_a = [v for v in seen if v in ia]
assert sorted(got_a) == sorted(ia), ("F: a прочитано не рівно раз", got_a)
assert c.sources[0].exhausted and data.WRAPS.get("a", 0) == 0
ia2 = shard(root, "a", "a_1", 4)
data.REFRESH_S = 1e-9
for _ in range(10):
    seen += [int(v) for v in c.batch(2).reshape(-1) if v != EOS]
data.REFRESH_S = 0.0
got_a = [v for v in seen if v in ia | ia2]
assert sorted(got_a) == sorted(ia | ia2), ("F: нові шматки не повернули джерело", got_a)
st = c.state_dict()
assert st["sources"][0]["exhausted"] in (True, False)
print("F OK: без перечитування, нові шматки підхоплено")

# ---- G
data.OLD_SHARDS.clear(); data.WRAPS.clear()
root = tempfile.mkdtemp(prefix="noreread_")
shard(root, "a", "a_0", 3)
shard(root, "b", "b_0", 500)
kc = data.KindCorpus({"k0": {"a": 1.0}, "k1": {"b": 1.0}}, {0: [0, 1], 1: [2, 3]}, 1, root=root, seq=3, seed=0,
                     cache=os.path.join(root, "_c"), eos=EOS)
kinds = []
for _ in range(30):
    kc.batch(2)
    kinds.append(int(kc.extra()["kind"][0, 0]))
assert kinds[-10:] == [1] * 10, kinds
print("G OK: дочитаний вид випав з розкладу")

# ---- H: SYNTH_NO_READ — синтетичні батчі не читають корпус, розклад видів той самий
class _X:
    def synth_at(self, n):
        return n % 3 == 1
    def __call__(self, xy, n=None):
        if self.synth_at(n):
            xy = np.full_like(xy, -5)                        # як Reminders: рядок повністю перезаписано
        return xy, None


def run(flag):
    data.SYNTH_NO_READ = flag
    data.OLD_SHARDS.clear(); data.WRAPS.clear()
    _id[0] = 100
    root = tempfile.mkdtemp(prefix="noreread_")
    shard(root, "a", "a_0", 400); shard(root, "b", "b_0", 400)
    kc = data.KindCorpus({"k0": {"a": 1.0}, "k1": {"b": 1.0}}, {0: [0, 1], 1: [2, 3]}, 1, root=root, seq=3, seed=0,
                         cache=os.path.join(root, "_c"), eos=EOS)
    hl = data.HostLoader(kc, 2, xform=_X())
    toks, kinds = [], []
    for _ in range(12):
        xy, prep = hl.next()
        toks += [int(v) for v in xy.reshape(-1) if v not in (EOS, -5)]
        kinds.append(int(prep["kind"][0, 0]))
    hl.close()
    st = hl.state_dict()
    taken = sum(sum(sub["taken"]) for sub in st["subs"])
    return toks, kinds, (st["_n"], taken)


t0, k0, n0 = run(False)
t1, k1, n1 = run(True)
assert k0 == k1 and n0[0] == n1[0], (k0, k1)
assert n1[1] < n0[1], ("H: синтетика все ще витрачає корпус", n0, n1)
assert len(t1) == len(set(t1)), "H: повтор"
used0 = len(t0); used1 = len(t1)
print(f"H OK: розклад видів той самий; з корпусу взято {used1} док. (видно й раніше {used0}); прочитано токенів {n1[1]:.0f} проти {n0[1]:.0f}")
data.SYNTH_NO_READ = False
data.NO_REREAD = False
print("DATA_NOREREAD_OK")
