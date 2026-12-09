"""19.11: продовження на дописаному корпусі без перечитування (memarch_jax/data.py: _Source.restore/refresh).
Локальний корпус з маленьких шматків (кожен документ = унікальний номер). Перевіряє:
 A) старий чекпойнт (стан без 'order', коло 0) + нові файли → жоден прочитаний документ не повторюється, усі
    непрочитані старі й усі нові прочитуються рівно раз до кінця кола;
 B) старий чекпойнт на 2-му колі (epoch 1) → читаються лише нові файли;
 C) новий формат стану: файли, дописані під час читання, підхоплюються (refresh), повторів нема;
 D) стан нового формату → відновлення → та сама подальша послідовність, що й без зупинки.
Запуск: python tests/test_data_resume.py"""
import os, sys, shutil, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import zstandard as zstd
from memarch_jax import data

EOS = 7
ROOT = tempfile.mkdtemp(prefix="data_resume_")
SRC = "src"
os.makedirs(os.path.join(ROOT, SRC))
_next_id = [100]


def make_shard(name, n_docs):
    ids = []
    toks = []
    for _ in range(n_docs):
        d = _next_id[0]; _next_id[0] += 1
        ids.append(d)
        toks += [d, d + 1_000_000, EOS]                    # документ: [id, мітка, EOS]
    with open(os.path.join(ROOT, SRC, name + ".u32.zst"), "wb") as f:
        f.write(zstd.ZstdCompressor().compress(np.asarray(toks, np.uint32).tobytes()))
    return set(ids)


def read_all(s, limit=None):
    out = []
    while True:
        if limit is not None and len(out) >= limit:
            return out
        try:
            p = s.next_piece(3)
        except Exception:
            return out
        out.append(int(p[0]))
        if s.epoch > 0 and s._started_epoch == 0:
            return out[:-1]


def take(s, n):
    return [int(s.next_piece(3)[0]) for _ in range(n)]


def until_wrap(s):
    """Читати, доки джерело не почне нове коло (WRAPS зросте)."""
    w0 = data.WRAPS.get(SRC, 0)
    out = []
    while True:
        p = s.next_piece(3)
        if data.WRAPS.get(SRC, 0) > w0:
            return out
        out.append(int(p[0]))


def reset():
    global ROOT, cache                                     # новий корінь (Windows не дає стерти файл, який ще читає префетч)
    ROOT = tempfile.mkdtemp(prefix="data_resume_")
    os.makedirs(os.path.join(ROOT, SRC))
    cache = os.path.join(ROOT, "_cache")
    data.OLD_SHARDS.clear(); data.WRAPS.clear()


data.REFRESH_S = 0.0
cache = os.path.join(ROOT, "_cache")

# ---- A: старий формат, коло 0
reset()
old_ids = set()
for i in range(6):
    old_ids |= make_shard(f"src_w000_{i:05d}", 5)
s = data._Source(ROOT, SRC, cache, seed=11, rank=0, world=1, eos=EOS)
before = take(s, 13)                                       # 2 повні шматки + 3 документи третього
st = s.state()
legacy = {k: st[k] for k in ("epoch", "si", "di", "off")}
new_ids = set()
for i in range(6, 9):
    new_ids |= make_shard(f"src_w000_{i:05d}", 5)
data.OLD_SHARDS[SRC] = [f"src_w000_{i:05d}" for i in range(6)]
s2 = data._Source(ROOT, SRC, cache, seed=11, rank=0, world=1, eos=EOS)
s2.restore(legacy)
after = until_wrap(s2)
assert not (set(before) & set(after)), "A: повтор прочитаного"
assert len(after) == len(set(after)), "A: дублікат усередині"
assert set(after) == (old_ids | new_ids) - set(before), ("A: не все прочитано", len(after))
print(f"A OK: до {len(before)}, після {len(after)} (нових {len(new_ids)}), повторів 0")

# ---- B: старий формат, джерело вже на 2-му колі
reset()
for i in range(3):
    make_shard(f"src_w000_{i:05d}", 4)
s = data._Source(ROOT, SRC, cache, seed=5, rank=0, world=1, eos=EOS)
until_wrap(s)                                              # перше коло повністю
take(s, 2)                                                 # частина другого
st = s.state()
legacy = {k: st[k] for k in ("epoch", "si", "di", "off")}
assert legacy["epoch"] == 1
new_ids = set()
for i in range(3, 5):
    new_ids |= make_shard(f"src_w000_{i:05d}", 4)
data.OLD_SHARDS[SRC] = [f"src_w000_{i:05d}" for i in range(3)]
s2 = data._Source(ROOT, SRC, cache, seed=5, rank=0, world=1, eos=EOS)
s2.restore(legacy)
after = until_wrap(s2)
assert set(after) == new_ids and len(after) == len(new_ids), ("B", sorted(after), sorted(new_ids))
print(f"B OK: після 2-го кола читаються лише нові ({len(after)} док.)")

# ---- C: дописування під час читання (refresh) + D: відновлення нового формату
reset()
ids = set()
for i in range(4):
    ids |= make_shard(f"src_w000_{i:05d}", 5)
s = data._Source(ROOT, SRC, cache, seed=3, rank=0, world=1, eos=EOS)
got = take(s, 7)
for i in range(4, 7):
    ids |= make_shard(f"src_w000_{i:05d}", 5)
data.REFRESH_S = 1e-9                                      # наступне читання перечитає бакет
got += take(s, 3)
data.REFRESH_S = 0.0
st = s.state()
cont = until_wrap(s)                                       # еталон: без зупинки
s3 = data._Source(ROOT, SRC, cache, seed=3, rank=0, world=1, eos=EOS)
s3.restore(st)
cont2 = until_wrap(s3)
assert cont == cont2, "D: після відновлення інша послідовність"
allr = got + cont
assert len(allr) == len(set(allr)) and set(allr) == ids, ("C", len(allr), len(ids))
print(f"C OK: дописані шматки підхоплено ({len(ids)} док., повторів 0); D OK: відновлення точне")

print("DATA_RESUME_OK")
