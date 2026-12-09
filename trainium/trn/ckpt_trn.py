"""Чекпойнти тренування на trn2 у S3 (або локальну теку — тести на ПК), стійкі до смерті spot-машини в будь-яку мить.

  • Знімок — дерево numpy (ваги фішок, роутери, стан Instinct, tau, step) + json (стан даних, нагадувань, відкатника,
    аргументи). Знімок береться з НЕЗМІННИХ масивів JAX кроку i, тому копіювання на хост іде у фоновому потоці,
    поки тренування рахує наступні кроки (жодної паузи кроку, крім миті виклику).
  • Запис: файли в RAM-диск (/dev/shm — на trn2 ~1 ТБ; root-EBS gp3 дає лише ~125 МБ/с) → `aws s3 cp --recursive`
    (паралельні multipart) → маркер COMPLETE ОСТАННІМ. Без COMPLETE чекпойнт не існує для відновлення (обірваний
    запис не підхоплюється). Старі повні чекпойнти понад keep — видаляються після нового COMPLETE.
  • Відновлення: найновіший крок з COMPLETE → завантаження → масиви на сітку з тими самими розкладками.
  • SpotWatch: потік опитує метадані інстансу (IMDSv2) кожні 5 с; попередження про забирання spot (≥2 хв до кінця)
    → прапорець; цикл тренування одразу робить знімок і чекає завершення запису.
Формат чекпойнта: <store>/step_<N>/arrays/<i>.npy, meta.json {"leaves": [{"path", "dtype", "shape"}], "step", ...},
COMPLETE."""
import json
import os
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request

import numpy as np

AWS = os.environ.get("AWS_CLI", "aws")


def _is_s3(p):
    return str(p).startswith("s3://")


def _run(*args, check=True):
    r = subprocess.run([AWS, *args], capture_output=True, text=True)
    if check and r.returncode:
        raise RuntimeError(f"aws {' '.join(args[:3])}: {r.stderr.strip()[:500]}")
    return r.stdout


# ------------------------------------------------------------------------------------------------- дерево ↔ листки
def flatten(tree, path=()):
    """→ [(шлях-кортеж, листок)] для dict/list/tuple; листки — масиви."""
    if isinstance(tree, dict):
        out = []
        for k in sorted(tree, key=str):
            out += flatten(tree[k], path + (k,))
        return out
    if isinstance(tree, (list, tuple)):
        out = []
        for i, v in enumerate(tree):
            out += flatten(v, path + (i,))
        return out
    return [(path, tree)]


def unflatten(items):
    """[(шлях, значення)] → вкладені dict/list (ціле в шляху = індекс списку)."""
    root = {}
    for path, v in items:
        d = root
        for j, k in enumerate(path):
            last = j == len(path) - 1
            if last:
                d[k] = v
            else:
                d = d.setdefault(k, {})
    return _lists(root)


def _lists(x):
    if isinstance(x, dict):
        x = {k: _lists(v) for k, v in x.items()}
        if x and all(isinstance(k, int) for k in x):
            return [x[i] for i in range(len(x))]
    return x


def _np_dtype(name):
    if name == "bfloat16":
        import ml_dtypes
        return np.dtype(ml_dtypes.bfloat16)
    return np.dtype(name)


# ------------------------------------------------------------------------------------------------- сховище
class Store:
    def __init__(self, root, tmp):
        self.root = str(root).rstrip("/\\")
        self.tmp = tmp
        os.makedirs(tmp, exist_ok=True)

    def _p(self, *a):
        return "/".join([self.root, *a]) if _is_s3(self.root) else os.path.join(self.root, *a)

    def steps(self, complete=True):
        """Кроки з чекпойнтом (лише повні — з COMPLETE), за зростанням."""
        out = []
        if _is_s3(self.root):
            txt = _run("s3", "ls", self.root + "/", check=False)
            names = [ln.split()[-1].rstrip("/") for ln in txt.splitlines() if ln.strip().startswith("PRE ")]
            for n in names:
                if n.startswith("step_") and n[5:].isdigit():
                    if not complete or _run("s3", "ls", self._p(n, "COMPLETE"), check=False).strip():
                        out.append(int(n[5:]))
        elif os.path.isdir(self.root):
            for n in os.listdir(self.root):
                if n.startswith("step_") and n[5:].isdigit():
                    if not complete or os.path.exists(os.path.join(self.root, n, "COMPLETE")):
                        out.append(int(n[5:]))
        return sorted(out)

    def put_dir(self, local, step):
        """Тека чекпойнта → сховище; COMPLETE — останнім."""
        dst = self._p(f"step_{step}")
        if _is_s3(self.root):
            _run("s3", "cp", "--recursive", local, dst + "/", "--only-show-errors")
            open(os.path.join(local, "COMPLETE"), "w").write(str(step))
            _run("s3", "cp", os.path.join(local, "COMPLETE"), dst + "/COMPLETE", "--only-show-errors")
        else:
            if os.path.exists(dst):
                shutil.rmtree(dst)
            shutil.copytree(local, dst)
            open(os.path.join(dst, "COMPLETE"), "w").write(str(step))

    def get_dir(self, step, local):
        src = self._p(f"step_{step}")
        if os.path.exists(local):
            shutil.rmtree(local)
        if _is_s3(self.root):
            _run("s3", "cp", "--recursive", src + "/", local + "/", "--only-show-errors")
        else:
            shutil.copytree(src, local)

    def delete(self, step):
        p = self._p(f"step_{step}")
        if _is_s3(self.root):
            _run("s3", "rm", "--recursive", p + "/", "--only-show-errors", check=False)
        else:
            shutil.rmtree(p, ignore_errors=True)


def write_local(path, items, meta):
    """items: [(шлях, numpy)] → <path>/arrays/<i>.npy + meta.json. bf16 → сирі uint16 (як ckpt.py)."""
    os.makedirs(os.path.join(path, "arrays"), exist_ok=True)
    leaves = []
    for i, (p, a) in enumerate(items):
        a = np.asarray(a)
        dt = str(a.dtype)
        np.save(os.path.join(path, "arrays", f"{i}.npy"), a.view(np.uint16) if dt == "bfloat16" else a)
        leaves.append({"path": list(p), "dtype": dt, "shape": list(a.shape)})
    json.dump(dict(meta, leaves=leaves), open(os.path.join(path, "meta.json"), "w", encoding="utf-8"),
              ensure_ascii=False, default=str)


def read_local(path):
    """→ ([(шлях-кортеж, numpy)], meta)."""
    meta = json.load(open(os.path.join(path, "meta.json"), encoding="utf-8"))
    items = []
    for i, l in enumerate(meta["leaves"]):
        a = np.load(os.path.join(path, "arrays", f"{i}.npy"))
        dt = _np_dtype(l["dtype"])
        if a.dtype != dt:
            a = a.view(dt)
        items.append((tuple(l["path"]), a.reshape(l["shape"])))
    return items, meta


# ------------------------------------------------------------------------------------------------- фоновий записувач
WEIGHT_ROOTS = ("layers", "routers", "rest", "mix_u", "mix_w", "ema", "stefan_past")
WEIGHT_OPT = ("fish", "router", "trunk", "mixu")


def nonfinite_paths(items, chunk=1 << 24):
    """06.12 (hunt1): шляхи ваг/інерції з NaN/inf. Таблиці Instinct (opt.small) і tau не перевіряються (там можуть бути
    службові значення). bf16 — за бітами показника (0x7F80), без копії у f32; великі масиви — шматками."""
    bad = []
    for p, a in items:
        if not p or not (p[0] in WEIGHT_ROOTS or (p[0] == "opt" and len(p) > 1 and p[1] in WEIGHT_OPT)
                         or p[0] == "trunk_opt"):
            continue
        a = np.asarray(a)
        if str(a.dtype) == "bfloat16":
            u = a.reshape(-1).view(np.uint16)
            if any(np.any((u[i:i + chunk] & 0x7F80) == 0x7F80) for i in range(0, u.size, chunk)):
                bad.append("/".join(map(str, p)))
        elif a.dtype.kind == "f":
            f = a.reshape(-1)
            if not all(np.isfinite(f[i:i + chunk]).all() for i in range(0, f.size, chunk)):
                bad.append("/".join(map(str, p)))
    return bad


class Saver:
    """submit(get_tree, step, meta): у фоновому потоці get_tree() (копія масивів кроку на хост) → файли → сховище.
    Поки попередній запис іде, новий не стартує (busy()). wait() — дочекатися. Події — у emit."""

    def __init__(self, store, keep=2, emit=print):
        self.store, self.keep, self.emit = store, int(keep), emit
        self.t = None
        self.last_ok = None
        self.err = None

    def busy(self):
        return self.t is not None and self.t.is_alive()

    def wait(self):
        if self.t is not None:
            self.t.join()

    def submit(self, get_tree, step, meta):
        assert not self.busy()

        def run():
            t0 = time.perf_counter()
            try:
                tree = get_tree()
                t1 = time.perf_counter()
                items = flatten(tree)
                bad = nonfinite_paths(items)
                if bad:
                    # не пишемо і НЕ видаляємо старі: інакше resume підхопить NaN, а keep=2 зітре добрий чекпойнт
                    raise FloatingPointError(f"NaN/inf у {len(bad)} масивах: {bad[:6]}")
                loc = os.path.join(self.store.tmp, f"step_{step}")
                if os.path.exists(loc):
                    shutil.rmtree(loc)
                write_local(loc, items, meta)
                nb = sum(np.asarray(a).nbytes for _, a in items)
                t2 = time.perf_counter()
                self.store.put_dir(loc, step)
                t3 = time.perf_counter()
                shutil.rmtree(loc, ignore_errors=True)
                done = self.store.steps()
                for s in done[:-self.keep] if self.keep > 0 else []:
                    if s != step:
                        self.store.delete(s)
                self.last_ok = step
                self.emit(ev="ckpt", step=step, gb=round(nb / 1e9, 2), host_copy_s=round(t1 - t0, 1),
                          write_s=round(t2 - t1, 1), upload_s=round(t3 - t2, 1), total_s=round(t3 - t0, 1),
                          kept=self.store.steps()[-self.keep:])
            except Exception as e:  # noqa: BLE001
                self.err = f"{type(e).__name__}: {e}"[:600]
                self.emit(ev="ckpt_err", step=step, err=self.err)
                # 08.12: збій S3 — локальна копія не має накопичуватись у /dev/shm щоразу, як запис не вдався
                shutil.rmtree(os.path.join(self.store.tmp, f"step_{step}"), ignore_errors=True)
        self.t = threading.Thread(target=run, daemon=True)
        self.t.start()


# ------------------------------------------------------------------------------------------------- spot
class SpotWatch:
    """Попередження AWS про забирання spot-машини (IMDSv2, /latest/meta-data/spot/instance-action) → self.notice."""

    URL = "http://169.254.169.254/latest"

    def __init__(self, emit=print, period=5.0):
        self.notice = None
        self.emit = emit
        self.period = period
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _get(self, path, token):
        req = urllib.request.Request(f"{self.URL}/{path}", headers={"X-aws-ec2-metadata-token": token})
        with urllib.request.urlopen(req, timeout=2) as r:
            return r.read().decode()

    def _token(self):
        req = urllib.request.Request(f"{self.URL}/api/token", method="PUT",
                                     headers={"X-aws-ec2-metadata-token-ttl-seconds": "21600"})
        with urllib.request.urlopen(req, timeout=2) as r:
            return r.read().decode()

    def _run(self):
        try:
            tok = self._token()
        except Exception:  # noqa: BLE001  — не EC2 (ПК): спостерігати нічого
            return
        while self.notice is None:
            try:
                self.notice = self._get("meta-data/spot/instance-action", tok)
                self.emit(ev="spot_notice", body=self.notice)
            except urllib.error.HTTPError as e:
                if e.code == 401:
                    try:
                        tok = self._token()
                    except Exception:  # noqa: BLE001
                        pass
            except Exception:  # noqa: BLE001
                pass
            time.sleep(self.period)
