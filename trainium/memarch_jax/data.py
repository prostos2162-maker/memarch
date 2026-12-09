"""M11-дані: корпус для тренування (порт D:\\ai\\memarch\\data\\loader.py, та сама логіка → ті самі токени).

Шматки `<джерело>/<ім'я>.u32.zst` (uint32, документи до EOS) + маски поруч: `.drop.npy` (дедуп), `.cdrop.npy`
(бенчмарки) — номери документів для пропуску; `.score.npy` (код) — якість 0–5 → повтори ≥3.0 ×3, 2.5–3.0 ×1,
<2.5 — кожен 4-й. Джерела змішуються в заданих частках за токенами; вікна по seq+1. Корінь — gs://... (через
gcloud storage, кеш на диску) або локальна тека. Кілька хостів: шматок i береться хостом i % world == rank.

Відмінності від torch-лоадера: EOS — поле екземпляра (не глобальна змінна), вихід int32 (V=131328 < 2^31),
кеш за замовчуванням — tempdir. HostLoader додає префетч у треді + хостову підготовку induct_raw (CPU_PREP) і
state_dict, що вказує на ПЕРШИЙ НЕВИДАНИЙ батч (префетчені, але не видані батчі після resume повторяться).

    c = Corpus({"fineweb_edu": 0.3, "stack_v3": 0.7}, root="gs://memarch-tputest-43ab6701/tokens", seq=8192)
    xy = c.batch(16)            # (16, seq+1) int32 numpy
    hl = HostLoader(c, B=4, prep_fn=lambda x: induct.induct_raw(x, V, lock_bucket))
    xy, prep = hl.next()
"""
import json
import os
import queue
import subprocess
import tempfile
import threading
import time

import numpy as np

DEFAULT_ROOT = "gs://memarch-tputest-43ab6701/tokens"


def _now():
    import time
    return time.time()
_EXTS = (".u32.zst", ".drop.npy", ".cdrop.npy", ".score.npy")


def _gcloud(*args):
    return subprocess.run(["gcloud", "storage", *args], capture_output=True, text=True, check=True).stdout


def _aws(*args):
    """Trainium (сесія 12): корпус у S3 — через aws cli (є на машині; ключі — роль інстансу)."""
    return subprocess.run(["aws", *args], capture_output=True, text=True, check=True).stdout


LS_TTL = 0.0          # >0 — кеш списків шматків у процесі на стільки секунд (train_trn --ls_cache_s; 0 — як раніше)
_LS = {}


def prefill_ls(root, srcs, threads=16):
    """Паралельно заповнити кеш списків (старт: десятки «aws s3 ls» послідовно — хвилини)."""
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(lambda s_: _ls_wait(root, s_), list(srcs)))


def _ls_wait(root, src):
    """Список шматків на старті: збій сховища — повторювати (до BLOCK_MAX_S), а не падати."""
    t0, w = _now(), FETCH_WAIT
    while True:
        try:
            return _ls(root, src)
        except (OSError, subprocess.SubprocessError) as e:
            if not _remote(root) or _now() - t0 > BLOCK_MAX_S:
                raise
            print(f"[data] DATA_LS_WAIT {src}: {_now() - t0:.0f} с: {str(getattr(e, 'stderr', None) or e)[-200:]}", flush=True)
            time.sleep(w)
            w = min(2 * w, FETCH_WAIT_MAX)


def _ls(root, src):
    """Імена шматків джерела (без розширення), відсортовані."""
    if LS_TTL > 0:
        hit = _LS.get((root, src))
        if hit is not None and _now() - hit[0] < LS_TTL:
            return list(hit[1])
        out = _ls_raw(root, src)
        _LS[(root, src)] = (_now(), out)
        return list(out)
    return _ls_raw(root, src)


def _ls_raw(root, src):
    if root.startswith("s3://"):
        names = [ln.split()[-1][:-len(".u32.zst")] for ln in _aws("s3", "ls", f"{root}/{src}/", "--cli-connect-timeout", "10",
                                                                  "--cli-read-timeout", "30").splitlines()
                 if ln.strip().endswith(".u32.zst")]
    elif root.startswith("gs://"):
        names = [os.path.basename(p)[:-len(".u32.zst")] for p in _gcloud("ls", f"{root}/{src}/*.u32.zst").split()]
    else:
        names = [f[:-len(".u32.zst")] for f in os.listdir(os.path.join(root, src)) if f.endswith(".u32.zst")]
    return sorted(names)


class EmbFit:
    """08.12 (trn_1208_1929): місткість обміну рядками emb (REC_CAP) гарантує завантажувач, а не падіння у feeder.
    Рядок слів ядра може мати ≤ cap РІЗНИХ рідкісних (не sv_ids) id на шард власника (id % W, stripe; інакше id // (V/W)).
    Граф не змінюється. Гарантія для будь-яких даних:
      • текст (Corpus.batch): рядок понад cap − reserve ріжеться: початок лишається, решта рядка повертається в буфер корпусу
        і йде наступним рядком (нічого не губиться), вільне місце — EOS і повтор початку (нових id немає);
      • сміття нагадувань (Reminders): зайві різні id замінюються іншими словами сміття ЦЬОГО Ж рядка.
    reserve — місце під токени голок (їх Reminders дописує в текст). Рядки в межах не змінюються (побітово)."""

    def __init__(self, sv_ids, V, W, cap, stripe=True, needle=None):
        self.V, self.W, self.cap, self.stripe = int(V), int(W), int(cap), bool(stripe)
        self.rare = np.ones(self.V, bool)
        self.rare[np.asarray(sv_ids)] = False
        self.own = (np.arange(self.V) % self.W) if stripe else np.minimum(np.arange(self.V) // (self.V // self.W), self.W - 1)
        self.reserve = 0
        self.needle = needle
        if needle is not None:
            ids = np.arange(needle[0], needle[1] + 1)
            ids = ids[self.rare[ids]]
            self.reserve = int(np.bincount(self.own[ids], minlength=self.W).max()) if len(ids) else 0
        self.text_cap = max(self.cap - self.reserve - 1, self.cap // 2, 1)        # −1: EOS-заповнювач, якщо він рідкісний
        self.n_split = self.n_noise = self.n_net = self.n_rows = 0                # лічильники для журналу

    def load(self, xy):
        """(B, T) → (B,) максимум різних рідкісних id на шард."""
        s = np.sort(np.asarray(xy), axis=1)
        new = np.ones(s.shape, bool)
        new[:, 1:] = s[:, 1:] != s[:, :-1]
        new &= self.rare[s]
        r, _ = np.nonzero(new)
        return np.bincount(r * self.W + self.own[s[new]], minlength=len(s) * self.W).reshape(len(s), self.W).max(1)

    def _first(self, row):
        """Різні рідкісні id рядка в порядку першої появи: (id, позиція, номер серед id свого шарда)."""
        u, p = np.unique(row, return_index=True)
        k = self.rare[u]
        u, p = u[k], p[k]
        o = np.argsort(p)
        u, p = u[o], p[o]
        ow = self.own[u]
        oo = np.argsort(ow, kind="stable")
        so = ow[oo]
        rk = np.empty(len(u), np.int64)
        rk[oo] = np.arange(len(u)) - np.searchsorted(so, so, side="left")
        return u, p, rk

    def split(self, row, eos):
        """Рядок тексту понад text_cap → (новий рядок, залишок, який повернути в буфер)."""
        _, p, rk = self._first(row)
        cut = int(p[rk >= self.text_cap].min())                                   # ≥ text_cap ≥ 1 слів завжди лишається
        out = np.concatenate([row[:cut], [eos], np.resize(row[:cut], len(row) - cut)])[:len(row)].astype(row.dtype)
        return out, np.array(row[cut:], copy=True)

    def noise(self, row, free, rng):
        """free — позиції сміття. Різні id понад cap (ті, що трапляються лише у смітті) → слова сміття цього ж рядка."""
        u, p, _ = self._first(row)
        fixed = np.isin(u, row[~free])                                            # ці id є і в тексті/голках — лишаються
        o = np.lexsort((p, ~fixed))
        ow = self.own[u[o]]
        oo = np.argsort(ow, kind="stable")
        so = ow[oo]
        rk = np.empty(len(u), np.int64)
        rk[oo] = np.arange(len(u)) - np.searchsorted(so, so, side="left")
        bad_ids = u[o][(rk >= self.cap) & ~fixed[o]]
        bad = free & np.isin(row, bad_ids)
        pool = row[free & ~bad]
        if not len(pool):                                                         # усе сміття зайве: часті слова поза голками
            pool = np.flatnonzero(~self.rare)
            if self.needle is not None:
                pool = pool[(pool < self.needle[0]) | (pool > self.needle[1])]
            if not len(pool):
                return row
        row[bad] = pool[rng.integers(0, len(pool), int(bad.sum()))]
        return row

    def stats(self):
        return {"rows": self.n_rows, "split": self.n_split, "noise": self.n_noise, "net": self.n_net,
                "cap": self.cap, "text_cap": self.text_cap}


# 08.12 (суддя speed3): збій мережі/доступу — НЕ привід пропустити шматок. Завантаження повторюється, доки не вдасться
# (паузи FETCH_WAIT, ×2, до FETCH_WAIT_MAX; подія кожні WAIT_LOG_S). Пропускаються лише відсутній або справді битий файл.
# Джерело, що чекає, на цей час поза сумішшю (NotReady), навчання йде на решті; частки після паузи — без «наздоганяння».
FETCH_WAIT, FETCH_WAIT_MAX = 5.0, 60.0
FETCH_TIMEOUT = 1800.0    # одна спроба завантаження шматка (завислий aws cli)
WAIT_LOG_S = 180.0
TAKE_PATIENCE = 120.0     # шматок вантажиться довше без помилки (завислий зв'язок) → теж не блокувати решту джерел
BLOCK_MAX_S = 3600.0      # межа очікування лише там, де без файлу не стартувати (eval-шматки)
WAITS = {}                # «джерело/шматок» → {"since", "tries", "err"} — хто зараз чекає на сховище (для журналу)
_JOB = threading.local()  # .box потоку завантаження: {"wait": True після першої невдачі, "stop": більше не потрібен}


class NotReady(Exception):
    """Шматок ще не завантажено через збій сховища; позиція джерела збережена — брати інше джерело."""


class Missing(Exception):
    """Сховище відповіло, але такого шматка немає."""


class _Cancelled(Exception):
    pass


def _remote(root):
    return root.startswith(("gs://", "s3://"))


def _download(cmd, path, what):
    """Повторювати cmd до успіху. rc=0 без файлу двічі поспіль = файлу немає (Missing); решта помилок — чекати."""
    box = getattr(_JOB, "box", None)
    t0, t_log, k, absent = _now(), 0.0, 0, 0
    try:
        while True:
            if box is not None and box.get("stop"):
                raise _Cancelled()
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=FETCH_TIMEOUT)
                rc, err = r.returncode, (r.stderr or "")[-300:]
            except (OSError, subprocess.SubprocessError) as e:       # немає процесу/пам'яті, таймаут — теж тимчасове
                rc, err = -1, f"{type(e).__name__}: {e}"[-300:]
            have = os.path.exists(path)
            if rc == 0 and have:
                return
            absent = absent + 1 if (rc == 0 or "matched no objects" in err) else 0
            if absent >= 2:
                raise Missing(what)
            k += 1
            if box is not None:
                box["wait"] = True
            WAITS[what] = {"since": t0, "tries": k, "err": err or "rc=0, файлу немає"}
            if k == 1 or _now() - t_log >= WAIT_LOG_S:
                t_log = _now()
                print(f"[data] DATA_S3_WAIT {what}: {t_log - t0:.0f} с, спроб {k}, rc={rc}: {err}", flush=True)
            if box is None and _now() - t0 > BLOCK_MAX_S:
                raise OSError(f"{what}: сховище недоступне {_now() - t0:.0f} с: {err}")
            end = _now() + min(FETCH_WAIT * 2 ** min(k - 1, 10), FETCH_WAIT_MAX)
            while _now() < end and not (box is not None and box.get("stop")):
                time.sleep(min(0.5, max(end - _now(), 0.0)))
    finally:
        if WAITS.pop(what, None) is not None and os.path.exists(path):
            print(f"[data] DATA_S3_OK {what}: через {_now() - t0:.0f} с, невдалих спроб {k}", flush=True)


def _fetch(root, src, name, cache):
    """Шматок і маски — локальні шляхи (з бакета качаються в cache; відсутні — None)."""
    if not _remote(root):
        paths = [os.path.join(root, src, name + e) for e in _EXTS]
        return [p if os.path.exists(p) else None for p in paths]
    d = os.path.join(cache, src)
    os.makedirs(d, exist_ok=True)
    have = [os.path.join(d, name + e) for e in _EXTS]
    if not os.path.exists(have[0]) or not os.path.exists(have[0] + ".ok"):
        # «.ok» — шматок і ВСІ маски на місці (код повернення 0): без нього збій на .drop/.cdrop/.score мовчки дав би
        # шматок без масок. aws пише в тимчасове ім'я і перейменовує: обірване завантаження не лишає «готового» файлу.
        if root.startswith("s3://"):
            cmd = ["aws", "s3", "cp", "--recursive", f"{root}/{src}/", d + "/", "--exclude", "*",
                   "--include", f"{name}.*", "--only-show-errors"]
        else:
            cmd = ["gcloud", "storage", "cp", f"{root}/{src}/{name}.*", d + "/"]
        _download(cmd, have[0], f"{src}/{name}")
        open(have[0] + ".ok", "w").close()
    return [p if os.path.exists(p) else None for p in have]


def _docs(paths, rng, eos):
    """Документи шматка після масок і повторів за якістю коду (список uint32-масивів, кожен з EOS у кінці)."""
    import zstandard as zstd
    tok, drop, cdrop, score = paths
    with open(tok, "rb") as f:
        arr = np.frombuffer(zstd.ZstdDecompressor().decompress(f.read()), dtype=np.uint32)
    ends = np.flatnonzero(arr == eos) + 1
    starts = np.concatenate([[0], ends[:-1]])
    keep = np.ones(len(ends), dtype=bool)
    for m in (drop, cdrop):
        if m:
            idx = np.load(m).astype(np.int64)
            keep[idx[idx < len(keep)]] = False
    reps = np.ones(len(ends), dtype=np.int64)
    if score:
        s = np.load(score).astype(np.float32)[:len(ends)]
        if len(s) < len(ends):                         # 08.12: оцінок менше, ніж документів → решта по разу (був би ValueError)
            s = np.concatenate([s, np.full(len(ends) - len(s), 2.5, np.float32)])
        reps = np.where(s >= 3.0, 3, np.where(s >= 2.5, 1, (rng.random(len(s)) < 0.25).astype(np.int64)))
    out = []
    for i in np.flatnonzero(keep & (reps > 0)):
        out.extend([arr[starts[i]:ends[i]]] * int(reps[i]))
    order = rng.permutation(len(out))                  # повтори одного репозиторію не стоять поруч
    return [out[j] for j in order]


# 19.11 (Стефан): «я проти перечитування … ті 6% не мають попасти в продовження тренування»; корпус дописується
# під час тренування. Тому: (1) порядок обходу зберігається в стані ЯВНО — списком (ім'я, ключ rng), а не номерами
# в перестановці, що залежить від кількості файлів; (2) нові шматки в бакеті підхоплюються на льоту (REFRESH_S);
# (3) для старих чекпойнтів без списку — OLD_SHARDS (список файлів на 18.11) відтворює їхній порядок, і все вже
# прочитане (повні шматки + прочитані документи поточного) виключається; джерело, що вже пішло на 2-ге коло,
# продовжує лише з нових файлів. Кінець списку без нових файлів → WRAPS (лічильник для сторожа) + нове коло.
OLD_SHARDS = {}          # src -> відсортований список імен шматків на момент старого чекпойнта
REFRESH_S = 600.0        # як часто перечитувати список шматків у бакеті (с); 0 — ніколи
BAD_SHARDS = []          # 08.12: шматки, пропущені через помилку читання (подія в журналі train_trn)
WRAPS = {}               # src -> скільки разів джерело почало нове коло (для сторожа «перечитування»)
_NEW_KEY = 1_000_000     # ключі rng нових шматків (не перетинаються зі старими номерами позицій)
# 24.11 (bug_hunt_2411): True — джерело, що дочитало все (і нових шматків нема), НЕ починає нове коло, а
# виключається з суміші (exhausted) до появи нових шматків; eval-джерела (frozen) не зачіпає. False — як було.
NO_REREAD = False
# 24.11: True — на синтетичних кроках нагадувань (Reminders.synth_at: кожен рядок перезаписується сміттям) корпус НЕ
# читається: раніше справжній батч тягнувся, позначався прочитаним і викидався (≈ частка синтетики корпусу втрачено).
SYNTH_NO_READ = False


class Exhausted(Exception):
    """Джерело дочитане (NO_REREAD) — Corpus бере наступне за недобором."""


class _Source:
    def __init__(self, root, src, cache, seed, rank, world, eos):
        self.root, self.src, self.cache, self.eos = root, src, cache, eos
        self.rank, self.world = rank, world
        self.names = [n for i, n in enumerate(_ls_wait(root, src)) if i % world == rank]
        assert self.names, f"{src}: немає шматків для rank {rank}/{world}"
        self.seed = seed
        self.epoch, self.si, self.di, self.off = 0, 0, 0, 0
        self._docs, self._next = None, None
        self._ls_job = None                                # фонове оновлення списку шматків (лише бакет)
        self.waiting = False                               # потрібний шматок чекає на сховище (NotReady)
        self._n_new = 0
        self._t_ls = _now()
        self.frozen = False                                # eval-джерела: список не оновлюється
        self.exhausted = False                             # NO_REREAD: усе прочитано, нових шматків нема
        self._order()

    def _list(self):
        return [n for i, n in enumerate(_ls(self.root, self.src)) if i % self.world == self.rank]

    def _order(self):
        """Нове коло: усі відомі шматки у випадковому порядку (як раніше: та сама перестановка тих самих імен)."""
        perm = np.random.default_rng((self.seed, self.epoch)).permutation(len(self.names))
        self.order = [(self.names[j], self.epoch, si) for si, j in enumerate(perm)]

    def refresh(self, force=False):
        """Нові шматки в бакеті → у випадкові місця ще не пройденої частини обходу (не ламає позицію)."""
        if self.frozen or (not force and (REFRESH_S <= 0 or _now() - self._t_ls < REFRESH_S)):
            return 0
        if _remote(self.root) and not force:
            # 08.12: список — у фоні: під час збою S3 «aws s3 ls» висить хвилинами, а 33 джерела питали б по черзі
            if self._ls_job is None:
                box = {}

                def run():
                    try:
                        box["names"] = self._list()
                    except Exception:                         # noqa: BLE001 — мережа: спробуємо наступного разу
                        pass
                self._ls_job = (threading.Thread(target=run, daemon=True), box)
                self._ls_job[0].start()
                return 0
            if self._ls_job[0].is_alive():
                return 0
            now, self._ls_job, self._t_ls = self._ls_job[1].get("names"), None, _now()
            if now is None:
                return 0
        else:
            self._t_ls = _now()
            try:
                now = self._list()
            except Exception:                                 # noqa: BLE001 — мережа: спробуємо наступного разу
                return 0
        known = set(self.names)
        new = [n for n in now if n not in known]
        if not new:
            return 0
        rng = np.random.default_rng((self.seed, self.epoch, 777, len(self.names)))
        tail = self.order[self.si + 1:]
        for n in new:
            tail.insert(int(rng.integers(0, len(tail) + 1)), (n, self.epoch, _NEW_KEY + self._n_new))
            self._n_new += 1
        self.order = self.order[:self.si + 1] + tail
        self.names = sorted(known | set(new))
        if self.exhausted and self.si < len(self.order):     # дочитане джерело отримало нові шматки
            self.exhausted, self.di, self.off, self._docs, self._next = False, 0, 0, None, None
        return len(new)

    def _load(self, si):
        return self._load_ent(self.order[si])

    def _load_ent(self, ent):
        name, ep, key = ent
        k = 0
        while k < 2:
            try:
                paths = _fetch(self.root, self.src, name, self.cache)
                rng = np.random.default_rng((self.seed, ep, key))
                return _docs(paths, rng, self.eos)
            except _Cancelled:
                raise
            except Missing as e:
                err = e
                break
            except Exception as e:                           # noqa: BLE001 — завантажено, але не читається: битий файл
                if isinstance(e, (OSError, MemoryError)) and (_remote(self.root) or isinstance(e, MemoryError)):
                    box = getattr(_JOB, "box", None)          # диск повний, немає пам'яті — шматок не винен: чекаємо
                    if self.frozen or box is None:
                        raise
                    box["wait"], what = True, f"{self.src}/{name}"
                    w = WAITS.setdefault(what, {"since": _now(), "tries": 0, "err": ""})
                    w["tries"], w["err"] = w["tries"] + 1, f"{type(e).__name__}: {e}"[-300:]
                    print(f"[data] DATA_LOCAL_WAIT {what}: {w['err']}", flush=True)
                    end = _now() + FETCH_WAIT_MAX
                    while _now() < end and not box.get("stop"):
                        time.sleep(0.2)
                    WAITS.pop(what, None)
                    if box.get("stop"):
                        raise _Cancelled()
                    continue
                err = e
                k += 1
                print(f"[data] DATA_SHARD_ERR {self.src}/{name} (спроба {k}/2): {type(e).__name__}: {e}"[:400], flush=True)
                if _remote(self.root):                       # можливо, зіпсовано в дорозі — завантажити ще раз
                    for x in (*_EXTS, ".u32.zst.ok"):
                        try:
                            os.remove(os.path.join(self.cache, self.src, name + x))
                        except OSError:
                            pass
        if self.frozen:
            raise RuntimeError(f"eval-шматок {self.src}/{name} не читається: {err}")
        BAD_SHARDS.append(f"{self.src}/{name}")
        print(f"[data] DATA_SHARD_SKIP {self.src}/{name}: {'немає в сховищі' if isinstance(err, Missing) else 'битий'}, пропущено",
              flush=True)
        return []

    def _evict(self, si):
        """08.12: дочитаний шматок — геть з локального кешу. Кеш не чистився: корпус 598 ГБ, диск машини 200 ГБ → довгий ран
        упав би на «No space left». Лише завантажене з бакета (локальний корінь не чіпаємо); resume завантажить знову."""
        if self.frozen or not self.root.startswith(("s3://", "gs://")) or not 0 <= si < len(self.order):
            return
        for x in (*_EXTS, ".u32.zst.ok", ".json"):
            try:
                os.remove(os.path.join(self.cache, self.src, self.order[si][0] + x))
            except OSError:
                pass

    def _job(self, si):
        """Завантаження шматка si у фоні (одне на джерело; попереднє, якщо вже не потрібне, скасовується)."""
        self._drop_job()
        if si >= len(self.order):
            return
        ent, box = self.order[si], {}

        def run():
            _JOB.box = box
            try:
                box["d"] = self._load_ent(ent)
            except _Cancelled:
                pass
            except BaseException as e:                       # noqa: BLE001 — віддати тому, хто чекає на шматок
                box["e"] = e
        t = threading.Thread(target=run, daemon=True)
        t.start()
        self._next = (si, t, box, ent)

    def _drop_job(self):
        if self._next is not None:
            self._next[2]["stop"] = True
            self._next = None

    def _prefetch(self):
        self._job(self.si + 1)

    def _take(self, si):
        """Документи шматка si. Звичайне завантаження — чекаємо, як і раніше (порядок даних детермінований); збій сховища →
        NotReady: si/di/off уже вказують на цей шматок, тож стан для чекпойнта правильний, а завантаження триває у фоні."""
        j = self._next
        if j is None or j[0] != si or j[3] != self.order[si]:
            self._job(si)
            j = self._next
        _, t, box, _ = j
        t0 = _now()
        while t.is_alive():
            if not self.frozen and (box.get("wait") or _now() - t0 > TAKE_PATIENCE):
                box["wait"] = self.waiting = True
                raise NotReady(f"{self.src}/{self.order[si][0]}")
            if self.frozen and _now() - t0 > BLOCK_MAX_S:
                raise OSError(f"eval-шматок {self.src}/{self.order[si][0]}: сховище недоступне")
            t.join(0.05)
        self.waiting, self._next = False, None
        if "e" in box:
            raise box["e"]
        return box["d"]

    def blocked(self):
        """Чи джерело досі чекає на сховище."""
        if self.waiting and (self._next is None or not self._next[1].is_alive()):
            self.waiting = False
        return self.waiting

    def next_piece(self, n):
        """Наступні ≤ n токенів джерела (великий документ — частинами)."""
        self.refresh()
        if self.exhausted:
            raise Exhausted(self.src)
        if self._docs is None or self.di >= len(self._docs):
            self._advance()
        d = self._docs[self.di]
        piece = d[self.off:self.off + n]
        self.off += len(piece)
        if self.off >= len(d):
            self.di, self.off = self.di + 1, 0
        return piece

    def _advance(self):
        while True:
            if self._docs is None:
                self._docs = self._take(self.si)
                self._prefetch()
            if self.di < len(self._docs):
                return
            self._evict(self.si)
            self.si, self.di, self.off = self.si + 1, 0, 0       # off ≠ 0 тут лише після resume у пропущений битий шматок
            self._docs = None
            if self.si >= len(self.order):
                self.refresh(force=True)                   # спершу — чи не з'явились нові шматки
            if self.si >= len(self.order) and NO_REREAD and not self.frozen:
                self.si = len(self.order)                # refresh допише нові шматки саме сюди
                self.exhausted = True
                self._drop_job()
                print(f"[data] DATA_EXHAUSTED {self.src}: усе прочитано, без перечитування — джерело поза сумішшю",
                      flush=True)
                raise Exhausted(self.src)
            if self.si >= len(self.order):              # нова епоха — новий порядок шматків (ПЕРЕЧИТУВАННЯ)
                WRAPS[self.src] = WRAPS.get(self.src, 0) + 1
                print(f"[data] DATA_EPOCH_WRAP {self.src}: коло {self.epoch} → {self.epoch + 1}", flush=True)
                self.epoch, self.si = self.epoch + 1, 0
                self._order()

    def state(self):
        return {"epoch": self.epoch, "si": self.si, "di": self.di, "off": self.off,
                "order": [[n, int(e), int(k)] for n, e, k in self.order], "n_new": self._n_new,
                "exhausted": bool(self.exhausted)}

    def restore(self, st):
        self.epoch, self.si, self.di, self.off = st["epoch"], st["si"], st["di"], st.get("off", 0)
        self._drop_job()
        self._docs, self.waiting = None, False
        if "order" in st:                                # новий формат: порядок збережено явно
            self.order = [(n, e, k) for n, e, k in st["order"]]
            self._n_new = int(st.get("n_new", 0))
            self.names = sorted(set(self.names) | {n for n, _, _ in self.order})
            self.exhausted = bool(st.get("exhausted", False))
            self.refresh(force=True)
            return
        # старий формат (до 19.11): порядок = перестановка СТАРОГО списку файлів; прочитане виключити
        old = OLD_SHARDS.get(self.src)
        if old is None:                                  # список не задано — поведінка як була (той самий порядок)
            self._order()
            return
        old = [n for i, n in enumerate(sorted(old)) if i % self.world == self.rank]
        perm = np.random.default_rng((self.seed, self.epoch)).permutation(len(old))
        old_order = [(old[j], self.epoch, si) for si, j in enumerate(perm)]
        cur = set(self._list())
        assert set(old) <= cur | set(old), self.src
        if self.epoch >= 1:
            # джерело вже пройшло все старе хоч раз → жоден старий шматок не повертається; лише нові
            rest, keep_partial = [], False
        else:
            rest = old_order[self.si + 1:]               # ще не початі старі шматки цього кола
            keep_partial = self.si < len(old_order)      # поточний: продовжити з тієї самої позиції
        new = sorted(cur - set(old))
        rng = np.random.default_rng((self.seed, self.epoch, 778))
        entries = rest + [(n, self.epoch, _NEW_KEY + j) for j, n in enumerate(new)]
        entries = [entries[j] for j in rng.permutation(len(entries))]
        self._n_new = len(new)
        if keep_partial:
            self.order = [old_order[self.si]] + entries   # di/off лишаються — прочитані документи пропускаються
        else:
            self.order, self.di, self.off = entries, 0, 0
        self.si = 0
        self.names = sorted(cur | set(old))
        if not self.order:
            # 24.11: раніше тут був assert → падіння resume для джерела на 2-му колі без нових шматків (hplt_uk,
            # finewiki_uk у ckpt 52548: epoch 1). NO_REREAD — джерело поза сумішшю; інакше — нове коло, як _advance.
            if NO_REREAD:
                self.exhausted, self.di, self.off = True, 0, 0
                print(f"[data] DATA_EXHAUSTED {self.src}: після виключення прочитаного шматків нема", flush=True)
            else:
                WRAPS[self.src] = WRAPS.get(self.src, 0) + 1
                self.epoch, self.di, self.off = self.epoch + 1, 0, 0
                self._order()


def _read_eos(root, src0):
    n0 = _ls(root, src0)[0]
    if root.startswith("gs://"):
        man = json.loads(_gcloud("cat", f"{root}/{src0}/{n0}.json"))
    else:
        with open(os.path.join(root, src0, n0 + ".json")) as f:
            man = json.load(f)
    return int(man["eos"])


class _Detour:
    """Вибір, поки частина джерел (видів) чекає на сховище: за недобором серед доступних, з власними лічильниками від початку
    паузи. Основні лічильники в цей час ростуть рівно за частками (account), тож недобір кожного заморожено: після паузи
    (і після resume посеред неї) немає сотень кроків поспіль з одного джерела, яке «наздоганяє»."""

    def __init__(self):
        self.c = None

    def pick(self, p, ok):
        if not ok.any():
            raise NotReady("усі доступні джерела чекають на сховище")
        if self.c is None or not np.array_equal(ok, self.ok):
            self.c, self.ok = np.zeros(len(p)), ok.copy()
        q = np.where(ok, p, 0.0)
        q = q / q.sum()
        return int(np.argmax(np.where(ok, q * (self.c.sum() + 1) - self.c, -np.inf)))

    def account(self, main, p, k, n):
        """n одиниць узято з k: звичайно — main[k] += n; під час паузи — main += p·n."""
        if self.c is None:
            main[k] += n
        else:
            self.c[k] += n
            main += p * n

    def end(self):
        self.c = None


class Corpus:
    fit = None                                               # EmbFit | None (None — побітово як було)

    def __init__(self, weights, root=DEFAULT_ROOT, seq=8192, seed=0, rank=0, world=1, cache=None, eos=None):
        cache = cache or os.path.join(tempfile.gettempdir(), "corpus_cache")
        self.eos = _read_eos(root, next(iter(weights))) if eos is None else int(eos)
        tot = sum(weights.values())
        self.srcs = list(weights)
        self.p = np.array([weights[s] / tot for s in self.srcs])
        self.sources = [_Source(root, s, cache, seed + 1000 * k, rank, world, self.eos)
                        for k, s in enumerate(self.srcs)]
        self.seq, self.seed, self.rank = seq, seed, rank
        self.n_docs = 0
        self.buf = np.zeros(0, dtype=np.uint32)
        self.taken = np.zeros(len(self.srcs))
        self.detour = _Detour()

    def blocked(self):
        """Жодне джерело зараз не може дати даних, і хоч одне з них — через збій сховища (а не дочитане)."""
        b = np.array([s.blocked() for s in self.sources])
        return bool(b.any() and (b | np.array([s.exhausted for s in self.sources])).all())

    def _pick(self):
        blk = np.array([s.blocked() for s in self.sources])
        if blk.any():
            return self.detour.pick(self.p, ~(blk | self.dead()))
        self.detour.end()
        want = self.p * (self.taken.sum() + 1) - self.taken     # найбільший недобір від цільової частки
        dead = self.dead()
        if dead.any():
            if dead.all():
                raise Exhausted("усі джерела корпусу дочитані")
            want = np.where(dead, -np.inf, want)
        return int(np.argmax(want))

    def dead(self):
        """Маска дочитаних джерел (NO_REREAD); refresh — щоб нові шматки повернули джерело."""
        for s in self.sources:
            if s.exhausted:
                s.refresh()
        return np.array([s.exhausted for s in self.sources])

    def batch(self, B):
        need = B * (self.seq + 1)
        parts = [self.buf]
        have = len(self.buf)
        while have < need:
            try:
                k = self._pick()
            except (Exhausted, NotReady):
                self.buf = np.concatenate(parts)            # прочитане не губиться: лишається в буфері
                raise
            try:
                d = self.sources[k].next_piece(self.seq + 1)
            except (Exhausted, NotReady):
                continue
            self.detour.account(self.taken, self.p, k, len(d))
            self.n_docs += 1
            parts.append(d)
            have += len(d)
        flat = np.concatenate(parts)
        self.buf = flat[need:]
        out = flat[:need].astype(np.int32).reshape(B, self.seq + 1)
        bf = float(getattr(self, "bos_frac", 0.0))
        if bf > 0:
            # r21 (17.11, memarch_jax_r3, --fish_bos_frac): частка рядків починається з EOS + початок документа — як
            # промпт generate (EOS = BOS). Фішки, що бачили лише рядки з середини документа, на таких рядках шкодять.
            e = np.flatnonzero(flat[:need] == self.eos)
            rng = np.random.default_rng([self.seed, 4242, self.n_docs])
            L = self.seq + 1
            for r in range(B):
                if rng.random() < bf:
                    c = e[(e >= r * L) & (e + L <= len(flat))]
                    if len(c):
                        out[r] = flat[c[0]:c[0] + L].astype(np.int32)
        if self.fit is not None:                            # 08.12: місткість обміну emb (див. EmbFit)
            self.fit.n_rows += B
            back = []
            for r in np.flatnonzero(self.fit.load(out) > self.fit.text_cap):
                out[r], rest = self.fit.split(out[r], self.eos)
                back.append(rest.astype(np.uint32))
                self.fit.n_split += 1
            if back:
                self.buf = np.concatenate(back + [self.buf])
        return out

    def state_dict(self):
        return {"sources": [s.state() for s in self.sources], "taken": self.taken.tolist(), "buf": self.buf.tolist(),
                "n_docs": self.n_docs}

    def load_state_dict(self, st):
        for s, ss in zip(self.sources, st["sources"]):
            s.restore(ss)
        taken = np.array(st["taken"], dtype=np.float64)
        if len(taken) < len(self.sources):               # 19.11: нові джерела в кінці — стартують «на своїй частці»,
            tot = taken.sum()                            # інакше недобір змусив би довго читати лише їх
            extra = self.p[len(taken):] * tot / max(1e-9, 1.0 - self.p[len(taken):].sum())
            taken = np.concatenate([taken, extra])
        self.taken = taken
        self.buf = np.array(st["buf"], dtype=np.uint32)
        self.n_docs = st["n_docs"]

    def mix(self):
        t = self.taken.sum() or 1
        return {s: round(float(x / t), 4) for s, x in zip(self.srcs, self.taken)}


class KindCorpus:
    """Фішки (Стефан 11.11): УВЕСЬ батч кроку — один вид тексту. kinds: {вид: {джерело: вага}}; pools: набори фішок
    за видом (fishki.pools). Вид кроку — детермінований недобір від частки виду (однаковий на всіх процесах, бо
    залежить лише від номера кроку), комбінація фішок — випадкова з набору виду (seed, крок) — теж однакова скрізь.
    full=True (фінальна фаза) — весь набір виду в його порядку. extra() → {'kind': (B,1), 'fish': (B,C)} для prep."""

    def __init__(self, kinds, pools, c, root=DEFAULT_ROOT, seq=8192, seed=0, rank=0, world=1, cache=None, eos=None,
                 doc_seed=None, bos_frac=0.0):
        self.names = list(kinds)
        w = np.array([sum(kinds[k].values()) for k in self.names], np.float64)
        self.p = w / w.sum()
        ds_ = seed if doc_seed is None else doc_seed          # 14.11 --data_reseed: інші документи, той самий розклад видів
        self.subs = [Corpus(kinds[k], root=root, seq=seq, seed=ds_ + 7919 * i, rank=rank, world=world, cache=cache,
                            eos=eos) for i, k in enumerate(self.names)]
        self.eos = self.subs[0].eos
        for sc in self.subs:                                  # r21 --fish_bos_frac (0 — як було)
            sc.bos_frac = float(bos_frac)
        self.pools, self.c, self.seed = pools, int(c), seed
        self.full = False
        self.n = 0
        self.count = np.zeros(len(self.names))
        self._extra = None
        self.detour = _Detour()

    def _kind(self):
        blk = np.array([sc.blocked() for sc in self.subs])
        if blk.any():
            return self.detour.pick(self.p, ~(blk | np.array([sc.dead().all() for sc in self.subs])))
        self.detour.end()
        want = self.p * (self.n + 1) - self.count
        dead = np.array([sc.dead().all() for sc in self.subs])
        if dead.any():                                      # NO_REREAD: вид, де все дочитано, — поза розкладом
            if dead.all():
                raise Exhausted("усі види дочитані")
            want = np.where(dead, -np.inf, want)
        return int(np.argmax(want))

    def batch(self, B):
        while True:
            k = self._kind()
            try:
                xy = self.subs[k].batch(B)
                break                                       # (узяте недозібраним видом лишається в його буфері)
            except (Exhausted, NotReady):                   # вид дочитано / чекає на сховище — наступний за недобором
                continue
        if self.full:
            order = list(self.pools[k])
        else:
            rng = np.random.default_rng([self.seed, 31337, self.n])
            order = [int(i) for i in rng.choice(self.pools[k], self.c, replace=False)]
        self._extra = {"kind": np.full((B, 1), k, np.int32), "fish": np.tile(np.asarray(order, np.int32), (B, 1))}
        self.detour.account(self.count, self.p, k, 1)
        self.n += 1
        return xy

    def extra(self):
        return self._extra

    def fake_batch(self, B, n_batch=0):
        """SYNTH_NO_READ: той самий розклад видів/комбінацій, що batch(), але без читання корпусу. Рядки — заглушка з
        (номер батчу, рядок): Reminders сіє сміття від crc32 рядка, тож рядки різні й детерміновані."""
        k = self._kind()
        L = self.subs[k].seq + 1
        xy = np.zeros((B, L), np.int32)
        xy[:, 0] = np.arange(B)
        xy[:, 1] = int(n_batch) % (2 ** 31)
        xy[:, 2] = 1 + k
        if self.full:
            order = list(self.pools[k])
        else:
            rng = np.random.default_rng([self.seed, 31337, self.n])
            order = [int(i) for i in rng.choice(self.pools[k], self.c, replace=False)]
        self._extra = {"kind": np.full((B, 1), k, np.int32), "fish": np.tile(np.asarray(order, np.int32), (B, 1))}
        self.detour.account(self.count, self.p, k, 1)
        self.n += 1
        return xy

    def state_dict(self):
        return {"subs": [s.state_dict() for s in self.subs], "count": self.count.tolist(), "n": self.n}

    def load_state_dict(self, st):
        if st.get("subs") is not None:                      # None — --data_reseed: документи з нового зерна з початку
            for s, ss in zip(self.subs, st["subs"]):
                s.load_state_dict(ss)
        self.count = np.array(st["count"], np.float64)
        self.n = int(st["n"])

    def mix(self):
        t = self.count.sum() or 1
        return {k: round(float(x / t), 4) for k, x in zip(self.names, self.count)}


class HostLoader:
    """Префетч батчів хоста в треді: next() → (xy (B,T+1) int32, prep), prep = prep_fn(xy[:, :-1]) (напр. induct_raw).
    Кожен елемент черги несе стан корпусу ПІСЛЯ свого батчу, тож state_dict() — точний стан «перед першим
    НЕвиданим батчем» (префетчені, але не видані батчі після resume повторяться — нічого не губиться)."""

    def __init__(self, corpus, B, prep_fn=None, depth=2, xform=None, fit=None):
        self.fit = fit
        if fit is not None:
            for c_ in getattr(corpus, "subs", [corpus]):
                c_.fit = fit
            if xform is not None:
                xform.fit = fit
        self.c, self.B, self.prep_fn, self.depth, self.xform = corpus, B, prep_fn, depth, xform
        self._state = corpus.state_dict()
        self.starved_since = None                           # час, відколи жодне джерело не дає даних через збій сховища
        self.n_prod = 0                                     # індекс наступного батчу (лише з xform: розклад нагадувань)
        self._start()

    def _start(self):
        self.q = queue.Queue(self.depth)
        self._stop = threading.Event()
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self):
        try:
            while not self._stop.is_set():
                try:
                    if (SYNTH_NO_READ and self.xform is not None and hasattr(self.c, "fake_batch")
                            and hasattr(self.xform, "synth_at") and self.xform.synth_at(self.n_prod)):
                        xy = self.c.fake_batch(self.B, self.n_prod)   # синтетика: корпус не витрачаємо
                    else:
                        xy = self.c.batch(self.B)
                except NotReady:                            # немає звідки читати: чекаємо; стан виданих батчів не змінюється
                    self.starved_since = self.starved_since or _now()
                    self._stop.wait(0.5)
                    continue
                self.starved_since = None
                st = self.c.state_dict()
                extra = None
                if self.xform is not None:                  # напр. Reminders: голки в текст + маска відповідей
                    xy, extra = self.xform(xy, n=self.n_prod)
                    self.n_prod += 1
                    st = dict(st, _n=self.n_prod)
                if self.fit is not None:                    # остання сітка: за побудовою не спрацьовує; не падаємо, а пишемо
                    ov = np.flatnonzero(self.fit.load(xy) > self.fit.cap)
                    if len(ov):
                        self.fit.n_net += len(ov)
                        print(f"[data] DATA_EMB_CAP батч {self.n_prod}: рядки {ov.tolist()[:8]} понад {self.fit.cap}", flush=True)
                prep = self.prep_fn(xy[:, :-1]) if self.prep_fn else None
                kx = self.c.extra() if hasattr(self.c, "extra") else None    # фішки: вид і комбінація кроку
                if kx:                                      # синтетика (--remind_pack) має інше число рядків
                    prep = dict(prep or {}, **{k: np.repeat(v[:1], xy.shape[0], 0) for k, v in kx.items()})
                if extra:
                    prep = mask_induct(dict(prep or {}, **extra))
                while not self._stop.is_set():
                    try:
                        self.q.put((xy, prep, st), timeout=0.1)
                        break
                    except queue.Full:
                        pass
        except BaseException as e:                          # помилку треду віддаємо споживачу
            self.q.put((e, None, None))

    def next(self):
        xy, prep, st = self.q.get()
        if isinstance(xy, BaseException):
            raise xy
        self._state = st
        return xy, prep

    def state_dict(self):
        return self._state

    def load_state_dict(self, st):
        self.close()
        self.c.load_state_dict(st)
        self._state = self.c.state_dict()
        if self.xform is not None:
            self.n_prod = int(st.get("_n", 0))
            self._state = dict(self._state, _n=self.n_prod)
        self._start()

    def close(self):
        self._stop.set()
        self.t.join()


def induct_prep(V, lock_bucket):
    """prep_fn для HostLoader: induct_raw на хості (numpy) → dict як model.make_prep (до jnp — у step.make_batch)."""
    from .induct import induct_raw

    def fn(x):
        cand, on, bk, src = induct_raw(np.asarray(x), V, lock_bucket)
        return dict(cand=cand.astype(np.int32), on=on, bk=bk.astype(np.int32), src=src.astype(np.int32))
    return fn


def mask_induct(prep):
    """Нагадування: на позиціях питань вимикаємо замки індукції (on=False). Інакше induct_raw (остання попередня поява
    слова на БУДЬ-якій відстані → наступне слово) дає відповідь голки без пам'яті, і модель кидає трос."""
    rem = prep.get("rem")
    if rem is not None and "on" in prep and rem.any():
        on = np.array(prep["on"], copy=True)
        on[rem.astype(bool)] = False
        prep["on"] = on
    return prep


class Reminders:
    """exact (лише eval): відстань факти→питання рівно exact слів (заміри пригадування на кількох довжинах).
    Нагадування (порт RECALL_REMIND з memarch/rope_recall.py на справжній текст).
    З імовірністю p рядок отримує голку: блок фактів [M k1 v1 … kn vn M] і далі, не ближче ніж dist слів після
    нього, блок питань [M kq1 vq1 … M] (кожен ключ рівно раз, у випадковому порядку) — як recall_long.batch:
    ключі різні з 512, значення з 64. Решта рядка — звичайний текст. Маска rem (B,T) = 1 на позиціях x, де стоїть
    ключ-питання (ціль y там — значення). Форми не змінюються (перезапис на місці).
    Випадковість — від (seed, вміст рядка): той самий батч після resume дає ті самі голки (стану немає)."""

    N_KEYS, N_VALS = 512, 64

    def __init__(self, p, T, n=16, dist=2048, tok0=1000, seed=0, V=None, p0=None, warm=0, decay=0,
                 ladder=None, thr=0.9, win=800, lag=5, dmin=0, synth=0, pack=False,
                 pack_gap=0, pack_round=1, pack_mult=1, doc_eos=None,
                 near=0.0, near_max=0, strict=False, pack_frac=None, win_ref=None, blank=False, tail=False):
        """Розклад (необов'язковий): p0 перші warm батчів, далі лінійно за decay батчів до p (кінцевого).
        ladder (необов'язковий): відстані рівнів (зростають). Рівень k: відстань рівно з [ladder[k-1], ladder[k]]
        (k=0: [dmin, ladder[0]]); останній рівень — уся [dmin, ladder[-1]] (як RECALL_MIX у torch: не забувати короткі).
        Рівень росте, коли точність на останніх ≥win відповідях нагадувань ≥thr (torch: 50 кроків > 0.9).
        Новий рівень діє з батчу (поточний + lag) — lag > глибини префетчу, тож вибір детермінований; стан — state()."""
        self.p, self.T, self.n, self.dist, self.seed = float(p), int(T), int(n), int(dist), int(seed)
        self.p0, self.warm, self.decay = (None if p0 is None else float(p0)), int(warm), int(decay)
        self.ladder = [int(v) for v in ladder] if ladder else None
        self.thr, self.win, self.lag, self.dmin = float(thr), int(win), int(lag), int(dmin)
        self.synth, self.V = int(synth), V                  # етап 1: перші synth батчів — чиста синтетика (як recall_long)
        # --rope_doc_mask: трос не бачить через EOS → у сміття EOS не потрапляє, а EOS між фактами й питанням
        # у рядку справжнього тексту прибирається (голка = один «документ»), інакше вона нерозв'язна за вікном
        self.doc_eos = None if doc_eos is None or int(doc_eos) < 0 else int(doc_eos)
        # near: частка голок справжнього тексту на відстані 0..near_max (у вікні, трос відкритий) — щоб трос
        # не заважав близьким фактам (рішення Стефана 11.11: лікувати даними, не архітектурою)
        self.near, self.near_max = float(near), int(near_max)
        self.strict = bool(strict)                           # --remind_strict: етап 1 віддає ще rem_vals (значення рядка)
        # --remind_blank (Стефан 12.11, «відповіді бачиш лише після тесту»): у синтетичних епізодах на місці відповіді
        # стоїть заглушка (mark), правильне значення — лише в rem_y (ціль втрати). Кожен prep тоді має rem_y.
        self.blank = bool(blank)
        # --remind_mix (Стефан 12.11): плавний перехід синтетика → текст: після етапу 1 частка СИНТЕТИЧНИХ кроків
        # спадає фазами по mix_len кроків (напр. 0.9, 0.75, 0.5, 0.25, 0.05), остання частка лишається назавжди
        self.mix_fracs, self.mix_len = None, 250
        # ПРОПОЗИЦІЯ (--remind_tail, вимкнено): у короткому рядку етапу 1 сміття між фактами й питаннями лишається
        # НОМІНАЛЬНИМ (16, 32, … як у драбині), а доповнення рядка до pack_round іде ПІСЛЯ питань (хвіст без втрати).
        # Без прапорця округлення до 256 розтягує сміття рівня 0 з 16 до 241. Форма батчу й число відповідей ті самі.
        self.tail = bool(tail)
        self.changes = [(0, 0)]                              # (з якого батчу, рівень)
        self.acc_h = self.acc_n = 0.0
        self.k0, self.v0, self.mark = tok0, tok0 + self.N_KEYS, tok0 + self.N_KEYS + self.N_VALS
        self.L = 2 * self.n + 2
        # pack (етап 1, --remind_pack): синтетичний рядок щільно викладено епізодами torch recall_long.batch
        # ([k v]·пар, сміття, [k v]·пар — без міток), рівні (пар, сміття) «за успіхом», як у torch: сміття 16,32,… × пари 4,8,n
        self.pack, self.pack_gap = bool(pack), int(pack_gap)
        self.pack_round, self.pack_mult = max(1, int(pack_round)), max(1, int(pack_mult))
        if self.pack:
            if pack_frac:
                # драбина в частках вікна моделі (Стефан 12.11): однакова для моделей різного розміру; без злиплих
                # сходинок після округлення рядка до pack_round
                assert win_ref, "pack_frac потребує win_ref (вікно моделі)"
                fl = sorted({max(16, int(round(float(fr) * win_ref))) for fr in pack_frac})
            else:
                fl = [16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536]
            fl = [f for f in fl if 4 * self.n + f <= self.T + 1]
            assert fl, f"T={T} замале для епізоду з {self.n} пар і сміття 16"
            self.pfill = fl
            lv, seen = [], set()
            for f in fl:
                for pp in sorted({min(4, self.n), min(8, self.n), self.n}):
                    fn = f
                    if pack_frac and self.pack_round > 1 and not self.tail:   # до НАЙБЛИЖЧОЇ кратної довжини, а не вгору
                        # (з --remind_tail доповнення йде в хвіст після питань — номінальне сміття не чіпаємо)
                        r_ = self.pack_round
                        Ts = max(r_, int(round((4 * pp + f - 1) / r_)) * r_)
                        fn = Ts + 1 - 4 * pp                        # номінальне f, яке _short_batch не змінить
                    real = self.real_fill(pp, fn)
                    if pack_frac and (pp, real) in seen:            # та сама справжня відстань — не нова сходинка
                        continue
                    seen.add((pp, real))
                    lv.append((pp, fn))
            self.plevels = lv
            self.pchanges, self.pacc_h, self.pacc_n = [(0, 0)], 0.0, 0.0
        assert V is None or self.mark < V, f"токени нагадувань {tok0}..{self.mark} ≥ V {V}"
        assert self.n <= self.N_KEYS
        assert 2 * self.L + self.dist <= self.T + 1, f"T={T} замале для 2 блоків по {self.L} і відстані {dist}"
        if self.ladder:
            assert self.ladder == sorted(self.ladder) and self.ladder[-1] <= self.T + 1 - 2 * self.L, self.ladder

    def synth_at(self, n):
        """Чи батч n — синтетичний (етап 1). До self.synth — завжди; далі — за --remind_mix (детерміновано від n)."""
        if n is None:
            return False
        if n < self.synth:
            return True
        if not self.mix_fracs:
            return False
        k = min((n - self.synth) // max(self.mix_len, 1), len(self.mix_fracs) - 1)
        return ((n * 0.6180339887498949) % 1.0) < self.mix_fracs[k]

    def real_fill(self, pp, f):
        """Справжнє сміття короткого рядка етапу 1 після округлення довжини до pack_round (як _short_batch)."""
        if getattr(self, "tail", False):                        # --remind_tail: сміття номінальне, доповнення — у хвості
            return f
        Ts = -(-(4 * pp + f - 1) // self.pack_round) * self.pack_round
        return Ts + 1 - 4 * pp

    far_frac, far_win = None, 2048

    def _pick_last(self, rng, pp, fs):
        """Останній рівень: довжина сміття батчу. За замовчуванням — рівномірно з усіх довжин (з 9 лише 2 за вікном,
        і 12.11 журнали показали: пригадування за вікном слабне 0.94–0.98 → 0.59–0.74 ще на чистій синтетиці).
        --remind_far_frac F: з імовірністю F — довжина за вікном (сміття + 2 > far_win, тобто лише трос), інакше у вікні."""
        if self.far_frac is None:
            return fs[int(rng.integers(0, len(fs)))]
        far = [f for f in fs if self.real_fill(pp, f) + 2 > self.far_win]
        near = [f for f in fs if f not in far]
        pool = (far if rng.random() < self.far_frac else near) if far and near else fs
        return pool[int(rng.integers(0, len(pool)))]

    def pack_fill_at(self, n):
        """(пар, справжнє сміття) синтетичного батчу n — та сама детермінована вибірка, що й у _short_batch
        (на останньому рівні довжина сміття випадкова на батч). Для журналу точності окремо за вікном і у вікні."""
        k = self.plevel_at(n)
        pp, f = self.plevels[k]
        if k == len(self.plevels) - 1:
            rng = np.random.default_rng([self.seed, 7919, n])
            fs = [f_ for p_, f_ in self.plevels if p_ == pp] or self.pfill
            f = self._pick_last(rng, pp, fs)
        return pp, self.real_fill(pp, f)

    def _filler(self, rng, n):
        """Випадкові слова поза токенами голок (torch: FILL0..FILL0+20000)."""
        V = self.V or (self.mark + 20001)
        f = rng.integers(0, V - (self.mark + 1 - self.k0), n)
        f = np.where(f >= self.k0, f + (self.mark + 1 - self.k0), f).astype(np.int32)
        if self.doc_eos is not None:
            f[f == self.doc_eos] = 0
        return f

    def p_at(self, i):
        if self.p0 is None:
            return self.p
        if i < self.warm:
            return self.p0
        f = min(1.0, (i - self.warm) / max(self.decay, 1))
        return self.p0 + (self.p - self.p0) * f

    def level_at(self, i):
        k = 0
        for n0, kk in self.changes:
            if n0 <= i:
                k = kk
        return k

    def range_at(self, i):
        k = self.level_at(i)
        if k == len(self.ladder) - 1:
            return self.dmin, self.ladder[-1]
        return (self.ladder[k - 1] if k else self.dmin), self.ladder[k]

    def plevel_at(self, i):
        k = 0
        for n0, kk in self.pchanges:
            if n0 <= i:
                k = kk
        return k

    def _observe_pack(self, i, hits, n_ans):
        self.pacc_h += hits
        self.pacc_n += n_ans
        k = self.pchanges[-1][1]
        if self.pacc_n < self.win or k >= len(self.plevels) - 1:
            return None
        acc = self.pacc_h / self.pacc_n
        self.pacc_h = self.pacc_n = 0.0
        if acc < self.thr:
            return None
        self.pchanges.append((i + self.lag, k + 1))
        return (f"синтетика: рівень {k} → {k + 1} (точність {acc:.3f}), з батчу {i + self.lag} "
                f"пар {self.plevels[k + 1][0]} сміття {self.plevels[k + 1][1]}"
                + (" (останній: усі довжини впереміш)" if k + 1 == len(self.plevels) - 1 else ""))

    def _pack_row(self, row, rng, pp, f):
        """Рядок (уже сміття) → епізоди [k v]·pp, сміття f, [k v]·pp (питання в іншому порядку) до кінця рядка.
        pack_gap = 0: епізоди впритул. pack_gap = g > 0: між епізодами g однакових слів-міток M і мітки ж на початку
        рядка — у вікні питання лише свій епізод (короткий контекст, як рядок torch довжиною 4·pp+f), а не чужі факти.
        Ключі — з перестановок 512 поспіль (той самий ключ повториться не ближче ніж через ~512/pp епізодів)."""
        T1, Le, g = len(row), 4 * pp + f, self.pack_gap
        ne = (T1 + g) // (Le + g)
        # ключі в рядку без повторів (решта рядка — сміття): з повторами 49–68% питань мали в тому ж рядку той самий ключ
        # з іншим значенням, і точність eval pack_fN була б занижена навіть у ідеальної моделі (12.11, Стефан: полагодь)
        ne = min(ne, self.N_KEYS // pp)
        off = T1 - (ne * Le + (ne - 1) * g)
        if g:
            row[:off] = self.mark
        keys = self.k0 + np.concatenate([rng.permutation(self.N_KEYS) for _ in range(-(-ne * pp // self.N_KEYS))])
        keys = keys[:ne * pp].reshape(ne, pp)
        vals = self.v0 + rng.integers(0, self.N_VALS, (ne, pp))
        pos = []
        for e in range(ne):
            b0 = off + e * (Le + g)
            if g and e:
                row[b0 - g:b0] = self.mark
            qi = rng.permutation(pp)
            row[b0:b0 + 2 * pp] = np.stack([keys[e], vals[e]], 1).reshape(-1)
            q0 = b0 + 2 * pp + f
            row[q0:q0 + 2 * pp] = np.stack([keys[e][qi], vals[e][qi]], 1).reshape(-1)
            pos.append(q0 + 2 * np.arange(pp))
        return np.concatenate(pos)

    def _short_batch(self, shape, n):
        """Етап 1 (--remind_pack), батч n: КОРОТКІ рядки точно як torch recall_long.batch — [k v]·пар на ПОЧАТКУ рядка,
        сміття, [k v]·пар (питання в іншому порядку). Довжина рядка = 4·пар + сміття (округлена вгору до pack_round),
        рядків стільки, щоб слів у батчі було як у звичайному (B·T), кратно pack_mult (чипам). Форма батчу залежить
        від рівня → крок компілюється раз на рівень. Факти на початку рядка — суть: там увага бачить лише кілька слів,
        і зв'язка «значення ← свій ключ» вчиться швидко; посеред довгого рядка та сама задача з нуля вчиться в рази довше."""
        B, T1 = shape
        k = self.plevel_at(n)
        pp, f = self.plevels[k]
        rng = np.random.default_rng([self.seed, 7919, n])
        if k == len(self.plevels) - 1:                      # останній рівень: усі довжини сміття впереміш (torch RECALL_MIX)
            fs = [f_ for p_, f_ in self.plevels if p_ == pp] or self.pfill   # ті самі відстані, що й на сходинках
            f = self._pick_last(rng, pp, fs)
        Ts = -(-(4 * pp + f - 1) // self.pack_round) * self.pack_round          # довжина x
        if not self.tail:
            f = Ts + 1 - 4 * pp
        m = self.pack_mult
        R = max(m, (B * (T1 - 1) // Ts) // m * m)
        xy = np.empty((R, Ts + 1), np.int32)
        if self.tail:                                           # хвіст рядка після питань — сміття (втрати там немає)
            xy[:] = self._filler(rng, R * (Ts + 1)).reshape(R, Ts + 1)
        rem = np.zeros((R, Ts), np.int8)
        ans = 2 * pp + f + 2 * np.arange(pp)
        rv = np.full((R, self.n), -1, np.int32)                 # значення фактів рядка (для --remind_strict), решта −1
        ry = np.zeros((R, Ts), np.int32)                        # --remind_blank: ціль на місцях відповідей
        for r in range(R):
            keys = self.k0 + rng.permutation(self.N_KEYS)[:pp]
            vals = self.v0 + rng.integers(0, self.N_VALS, pp)
            qi = rng.permutation(pp)
            xy[r, :2 * pp] = np.stack([keys, vals], 1).reshape(-1)
            xy[r, 2 * pp:2 * pp + f] = self._filler(rng, f)
            xy[r, 2 * pp + f:4 * pp + f] = np.stack([keys[qi], vals[qi]], 1).reshape(-1)
            rem[r, ans] = 1
            rv[r, :pp] = vals
            if self.blank:
                ry[r, ans] = vals[qi]
                xy[r, 2 * pp + f + 1:4 * pp + f:2] = self.mark      # відповідь у тексті не видно — лише в оцінці
        ex = {"rem": rem, "rem_vals": rv} if self.strict else {"rem": rem}
        if self.blank:
            ex["rem_y"] = ry
        return xy, ex

    def observe(self, i, hits, n_ans):
        """Головний цикл після кроку i (батч i): точність голок у train → можливий перехід. → рядок або None."""
        if self.pack and self.synth_at(i):
            return self._observe_pack(i, hits, n_ans)
        if not self.ladder:
            return None
        self.acc_h += hits
        self.acc_n += n_ans
        k = self.changes[-1][1]
        if self.acc_n < self.win or k >= len(self.ladder) - 1:
            return None
        acc = self.acc_h / self.acc_n
        self.acc_h = self.acc_n = 0.0
        if acc < self.thr:
            return None
        self.changes.append((i + self.lag, k + 1))
        lo, hi = self.range_at(i + self.lag)
        return f"нагадування: рівень {k} → {k + 1} (точність {acc:.3f}), з батчу {i + self.lag} відстань {lo}..{hi}"

    def state(self):
        st = dict(changes=[list(c) for c in self.changes], acc_h=self.acc_h, acc_n=self.acc_n)
        if self.pack:
            st.update(pchanges=[list(c) for c in self.pchanges], pacc_h=self.pacc_h, pacc_n=self.pacc_n)
        return st

    def load(self, st):
        self.changes = [tuple(c) for c in st["changes"]]
        self.acc_h, self.acc_n = st["acc_h"], st["acc_n"]
        if self.pack and "pchanges" in st:
            self.pchanges = [tuple(c) for c in st["pchanges"]]
            self.pacc_h, self.pacc_n = st["pacc_h"], st["pacc_n"]

    def _row(self, row, rng, exact=None, rng_d=None):
        n, L, T1 = self.n, self.L, len(row)
        keys = self.k0 + rng.permutation(self.N_KEYS)[:n]
        vals = self.v0 + rng.integers(0, self.N_VALS, n)
        if exact is None and rng_d is not None:              # драбина: відстань рівно з діапазону рівня
            exact = int(rng.integers(rng_d[0], rng_d[1] + 1))
        if exact is None:
            s = int(rng.integers(0, T1 - 2 * L - self.dist + 1))
            q = int(rng.integers(s + L + self.dist, T1 - L + 1))
        else:                                               # eval: рівно exact слів між блоком фактів і питань
            assert 0 <= exact <= T1 - 2 * L, (exact, T1)
            s = int(rng.integers(0, T1 - 2 * L - exact + 1))
            q = s + L + exact
        kv = np.stack([keys, vals], 1).reshape(-1)
        qi = rng.permutation(n)
        qs = np.stack([keys[qi], vals[qi]], 1).reshape(-1)
        if self.same_fmt:   # 12.11: той самий формат, що й синтетика етапу 1: [k v]·n без міток, питання [k v]·n
            # як у синтетиці (там сміття взагалі без токенів голок): ключі й значення цієї голки в рядку більше ніде
            # не трапляються — у справжньому тексті токени 1000..1576 звичайні, і трос знаходив хибні збіги ключа
            # (12.11, заміри на справжніх шматках: токени 1000..1576 — це 4.6–7.2% англ./коду/матем., ~375–587 на рядок
            # 8192; синтетика вчила «кожен такий токен — факт», тож у тексті трос тонув у хибних фактах) → увесь діапазон
            hit = (row >= self.k0) & (row <= self.mark)
            if hit.any():
                row[hit] = self._filler(rng, int(hit.sum()))
            row[s:s + 2 * n] = kv                     # (значення питань __call__ ховає заглушкою, ціль — rem_y)
            row[q:q + 2 * n] = qs
            pos = q + 2 * np.arange(n)
        else:
            row[s] = row[s + L - 1] = self.mark
            row[s + 1:s + L - 1] = kv
            row[q] = row[q + L - 1] = self.mark
            row[q + 1:q + L - 1] = qs
            pos = q + 1 + 2 * np.arange(n)
        if self.doc_eos is not None:                        # межі документів між фактами й питанням → сміття
            seg = row[s:q + L]
            hit = seg == self.doc_eos
            if hit.any():
                seg[hit] = self._filler(rng, int(hit.sum()))
        return pos                                          # позиції ключів-питань (у x; y там = значення)

    fit = None                                           # EmbFit | None: сміття рядка в межах місткості обміну emb

    def _fit_noise(self, new, old):
        """Рядки батчу понад місткість: сміття = змінені проти old позиції (old=None — увесь рядок) поза токенами голок."""
        import zlib
        for b in np.flatnonzero(self.fit.load(new) > self.fit.cap):
            free = (new[b] < self.k0) | (new[b] > self.mark)
            if old is not None:
                free &= new[b] != old[b]
            rng = np.random.default_rng([self.seed, 1208, zlib.crc32(new[b].tobytes())])
            self.fit.noise(new[b], free, rng)
            self.fit.n_noise += 1

    same_fmt = False
    per_row, far_log = 1, None      # 13.11 (solve_curriculum): --remind_per_row, --remind_far_log

    def _multi(self, row, rng):
        """13.11 (solve_curriculum): кілька голок у рядку тексту (формат --remind_same_fmt: [k v]·n, питання [k v]·n).
        Ключі всіх голок рядка різні; блоки не накладаються (голки можуть вкладатися одна в одну — як у розмові).
        Відстань: з імовірністю far_log — лог-рівномірно від dist (за вікном) до кінця рядка; інакше 0..near_max.
        → позиції ключів-питань (у x; y там = значення)."""
        n, T1 = self.n, len(row)
        Lb = 2 * n
        hit = (row >= self.k0) & (row <= self.mark)       # як _row(same_fmt): слова голок більше ніде в рядку
        if hit.any():
            row[hit] = self._filler(rng, int(hit.sum()))
        R = max(1, min(int(self.per_row), self.N_KEYS // n))
        keys_all = self.k0 + rng.permutation(self.N_KEYS)[:R * n]
        occ = np.zeros(T1, bool)
        dmax = T1 - 2 * Lb
        far = self.far_log if self.far_log is not None else 1.0 - self.near
        lo = max(1, min(self.dist, dmax))
        pos = []
        for r in range(R):
            for _ in range(32):
                if rng.random() < far:
                    d = int(np.exp(rng.uniform(np.log(lo), np.log(dmax + 1))))
                    d = min(max(d, lo), dmax)
                else:
                    d = int(rng.integers(0, min(self.near_max, dmax) + 1))
                s = int(rng.integers(0, dmax - d + 1))
                q = s + Lb + d
                if occ[s:s + Lb].any() or occ[q:q + Lb].any():
                    continue
                keys = keys_all[r * n:(r + 1) * n]
                vals = self.v0 + rng.integers(0, self.N_VALS, n)
                qi = rng.permutation(n)
                row[s:s + Lb] = np.stack([keys, vals], 1).reshape(-1)
                row[q:q + Lb] = np.stack([keys[qi], vals[qi]], 1).reshape(-1)
                occ[s:s + Lb] = occ[q:q + Lb] = True
                if self.doc_eos is not None:                # межі документів між фактами й питанням → сміття
                    seg = row[s:q + Lb]
                    he = seg == self.doc_eos
                    if he.any():
                        seg[he] = self._filler(rng, int(he.sum()))
                pos.append(q + 2 * np.arange(n))
                break
        return np.sort(np.concatenate(pos)) if pos else np.zeros(0, np.int64)

    def _hide(self, xy, b, pq, ry_pack):
        """--remind_same_fmt + --remind_blank: як у синтетиці — значення в питаннях не видно (заглушка), ціль у rem_y."""
        if not (self.same_fmt and self.blank):
            return
        ry_b = ry_pack.setdefault(b, {})
        for p_ in pq:
            ry_b[int(p_)] = int(xy[b, p_ + 1])
        xy[b, pq + 1] = self.mark

    def __call__(self, xy, p=None, exact=None, n=None, synth=None, pack=None):
        import zlib
        if synth is None:
            synth = self.synth_at(n)
        rng_d = None
        if n is not None and p is None:                     # train-батч n: розклад частки і рівень драбини
            p = self.p_at(n)
            rng_d = self.range_at(n) if self.ladder else None
        p = self.p if p is None else p
        if synth and self.pack and n is not None and pack is None and getattr(self, "short", True):
            # Trainium (сесія 12): short=False — епізоди щільно в рядках ПОВНОЇ довжини (форма кроку та сама, гілка
            # нижче), бо короткі рядки = нова форма кроку на кожну довжину сміття = перекомпіляція всіх блоків
            return self._short_batch(xy.shape, n)
        xy_in = xy
        xy = np.array(xy, copy=True)
        B, T1 = xy.shape
        rem = np.zeros((B, T1 - 1), np.int8)
        ry_pack = {}                                            # --remind_blank: справжні відповіді до заміни заглушкою
        for b in range(B):
            rng = np.random.default_rng([self.seed, zlib.crc32(xy[b].tobytes())])
            if synth and (pack is not None or (self.pack and n is not None)):   # щільні епізоди torch (--remind_pack)
                xy[b] = self._filler(rng, T1)
                if pack is not None:                        # eval: рівно (пар, сміття)
                    pp, f = pack
                else:
                    k = self.plevel_at(n)
                    pp, f = self.plevels[k]
                    if k == len(self.plevels) - 1:          # останній рівень: усі довжини сміття впереміш (torch RECALL_MIX)
                        f = self.pfill[int(rng.integers(0, len(self.pfill)))]
                pq = self._pack_row(xy[b], rng, pp, f)
                rem[b, pq] = 1
                if self.blank:                                      # eval pack_fN теж без видимих відповідей
                    ry_b = ry_pack.setdefault(b, {})
                    for p_ in pq:
                        ry_b[int(p_)] = int(xy[b, p_ + 1])
                    xy[b, pq + 1] = self.mark
            elif synth:                                     # рядок — лише сміття + голка (torch recall_long.batch)
                xy[b] = self._filler(rng, T1)
                pq = self._row(xy[b], rng, exact, rng_d)
                rem[b, pq] = 1
                self._hide(xy, b, pq, ry_pack)
            elif rng.random() < p:
                ex = exact
                if (ex is None and self.near > 0 and self.near_max > 0 and not (self.per_row > 1 or self.far_log is not None)
                        and rng.random() < self.near):
                    ex = int(rng.integers(0, min(self.near_max, T1 - 2 * self.L) + 1))
                if ex is None and rng_d is None and (self.per_row > 1 or self.far_log is not None):
                    pq = self._multi(xy[b], rng)            # 13.11: щільні голки в тексті (лише train; eval — як було)
                else:
                    pq = self._row(xy[b], rng, ex, None if ex is not None else rng_d)
                rem[b, pq] = 1
                self._hide(xy, b, pq, ry_pack)
        if self.fit is not None:
            self._fit_noise(xy, None if synth else xy_in)
        out = {"rem": rem}
        if self.blank:                                          # ціль на відповідях: справжнє значення (і там, де заглушка)
            ry = np.where(rem > 0, xy[:, 1:], 0).astype(np.int32)
            for b, d in ry_pack.items():
                for p_, v in d.items():
                    ry[b, p_] = v
            out["rem_y"] = ry
        return xy, out
