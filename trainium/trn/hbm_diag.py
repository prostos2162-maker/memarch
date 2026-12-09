"""HBM_DIAG=1 (05.12): облік живих тензорів на пристрої — що саме займає HBM ядра.

report(stage, emit, roots) — групує jax.live_arrays() за іменами з roots (дерева станів, локальні змінні, замикання
jobs) і пише подію ev=hbm: байти на ОДНЕ ядро (пристрій 0), топ груп, разом; плюс memory_stats рантайму, якщо є.
Без прапорця — нічого не робить (жодного впливу на крок)."""
import os
import sys
import types

import jax
import numpy as np

ON = os.environ.get("HBM_DIAG", "0") == "1"


def _per_dev_bytes(a, dev0):
    try:
        sh = a.sharding
        if dev0 not in sh.device_set:
            return 0
        shp = sh.shard_shape(a.shape)
        return int(np.prod(shp)) * np.dtype(a.dtype).itemsize
    except Exception:  # noqa: BLE001
        return 0


def _walk(obj, path, out, depth, seen):
    if depth > 6 or id(obj) in seen:
        return
    seen.add(id(obj))
    if isinstance(obj, jax.Array):
        out.setdefault(id(obj), path)
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            _walk(v, f"{path}.{k}", out, depth + 1, seen)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _walk(v, f"{path}[{i}]", out, depth + 1, seen)
    elif isinstance(obj, types.FunctionType):
        for nm, c in zip(obj.__code__.co_freevars, obj.__closure__ or ()):
            try:
                _walk(c.cell_contents, f"{path}<{nm}>", out, depth + 1, seen)
            except ValueError:
                pass
    elif hasattr(obj, "__dict__") and not isinstance(obj, type) and depth < 3:
        for k, v in list(vars(obj).items()):
            if isinstance(v, (jax.Array, dict, list, tuple)):
                _walk(v, f"{path}.{k}", out, depth + 1, seen)


def _desc(o):
    if isinstance(o, dict):
        ks = list(o.keys())[:6]
        return f"dict{ks}"
    if isinstance(o, (list, tuple)):
        return f"{type(o).__name__}[{len(o)}]"
    if isinstance(o, types.FrameType):
        return f"frame:{o.f_code.co_name}@{o.f_code.co_filename.split('/')[-1]}:{o.f_lineno}"
    if isinstance(o, types.CellType):
        return "cell"
    if isinstance(o, types.FunctionType):
        return f"fn:{o.__qualname__}"
    return type(o).__qualname__


def _holders(groups, dev0, n_groups=14, depth=40):
    """Для найбільших безіменних груп: хто тримає зразок масиву. Ідемо вгору по gc-рефererах крізь кадри/кортежі/
    списки/словники/комірки до «кінцевого» власника (traceback, exception, об'єкт, модуль...)."""
    import gc
    want = set(sorted((k for k in groups if k.startswith("?")), key=lambda k: -groups[k][0])[:n_groups])
    samp = {}
    live = jax.live_arrays()
    for a in live:
        k = f"?{tuple(a.shape)}:{a.dtype}"
        if k in want and k not in samp and _per_dev_bytes(a, dev0):
            samp[k] = a
    del live
    gc.collect()
    me = sys._getframe()
    out = {}
    passthru = (tuple, list, dict, types.FrameType, types.CellType)
    for k in list(samp):
        a = samp.pop(k)
        lines = [f"refcount={sys.getrefcount(a) - 2}"]
        frontier = [a]
        seen = {id(samp), id(me), id(a), id(frontier)}
        terminals = []
        for lvl in range(depth):
            nxt = []
            for obj in frontier:
                for r in gc.get_referrers(obj):
                    if id(r) in seen or r is frontier or r is nxt or r is terminals:
                        continue
                    if isinstance(r, types.FrameType) and r.f_code.co_filename == __file__:
                        continue
                    if isinstance(r, list) and len(r) > 5000:
                        continue
                    seen.add(id(r))
                    if isinstance(r, passthru):
                        nxt.append(r)
                    else:
                        terminals.append(f"L{lvl+1}:{_desc(r)}" + (f" ({str(r)[:120]})" if isinstance(r, BaseException) else ""))
            frontier = nxt[:200]
            if not frontier or len(terminals) > 12:
                break
        fr = [_desc(f) for f in frontier[:0]]
        lines += terminals[:12]
        out[k] = lines
        del a
    return out


def report(stage, emit, roots=None, top=40, frame_locals=True):
    if not ON:
        return None
    dev0 = jax.devices()[0]
    names = {}
    seen = set()
    for k, v in (roots or {}).items():
        _walk(v, k, names, 0, seen)
    if frame_locals:
        f = sys._getframe(1)
        for k, v in list(f.f_locals.items()):
            _walk(v, k, names, 0, seen)
    groups = {}
    tot = 0
    n = 0
    for a in jax.live_arrays():
        b = _per_dev_bytes(a, dev0)
        if not b:
            continue
        n += 1
        tot += b
        nm = names.get(id(a))
        if nm is None:
            nm = f"?{tuple(a.shape)}:{a.dtype}"
        else:
            # згорнути індекси шарів/фішок, щоб групи були читабельні
            import re
            nm = re.sub(r"\[\d+\]", "[*]", nm)
        g = groups.setdefault(nm, [0, 0])
        g[0] += b
        g[1] += 1
    ms = None
    try:
        ms = dev0.memory_stats()
    except Exception:  # noqa: BLE001
        pass
    tops = sorted(groups.items(), key=lambda kv: -kv[1][0])[:top]
    rec = dict(ev="hbm", stage=stage, n_arrays=n, live_gib=round(tot / 2**30, 3),
               top=[[k, round(v[0] / 2**20, 1), v[1]] for k, v in tops],
               rt_in_use_gib=(round(ms.get("bytes_in_use", 0) / 2**30, 3) if ms else None),
               rt_peak_gib=(round(ms.get("peak_bytes_in_use", 0) / 2**30, 3) if ms and "peak_bytes_in_use" in ms else None))
    if os.environ.get("HBM_DIAG_REFS", "0") == "1":
        rec["holders"] = _holders(groups, dev0)
    if emit is not None:
        emit(**rec)
    print(f"[hbm] {stage}: live {rec['live_gib']} GiB/ядро ({n} масивів); rt={rec['rt_in_use_gib']}", flush=True)
    return rec
