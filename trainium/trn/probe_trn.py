"""Замір заліза й інструментів на trn2 (крок 1 плану порту). Кожен етап — у try/except і з власним лімітом часу:
одна платна сесія має дати відповіді на ВСІ відкриті питання, навіть якщо частина етапів упаде.
Вивід — jsonl (stdout + --log), рядок на факт. Запуск: python -m trn.probe_trn --log /data/log/probe.jsonl [--only a,b]

Етапи:
  env        neuron-ls (чипи, ядра, пам'ять), версії пакетів Neuron, CPU/RAM хоста, диски
  cc         чи закритий neuronx-cc (py-джерела проти .so), які прапорці (--target trn2, fp8, --optlevel)
  nki_ok     NKI: matmul_tiled і fish_ffn проти numpy на малому вході (коректність ядер)
  nki_peak   пік тензорного блока: matmul_tiled bf16 і fp8 на розмірі фішки (2560×19456), FLOP/с на ядро → на чип ×8
  jax        jax-neuronx: чи є, скільки пристроїв бачить, час компіляції й прогону матмулу розміру фішки
  coll       колективи між ядрами/чипами: shard_map + psum / all_gather (чи взагалі працюють, ГБ/с) — NeuronLink
  rust       чи є cargo/rustc на образі (хост-код); GpSimd для Rust — лише довідка (ядра чипа приймають NEFF, не ELF)
Блоковий крок повного розміру міряє окремо bench_trn.py (--size full)."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LOG = None


def emit(**kw):
    kw["t"] = round(time.time(), 2)
    line = json.dumps(kw, ensure_ascii=False, default=str)
    print(line, flush=True)
    if LOG:
        LOG.write(line + "\n")
        LOG.flush()
        os.fsync(LOG.fileno())


def sh(cmd, timeout=120):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (r.stdout + r.stderr).strip()[-6000:]
    except Exception as e:  # noqa: BLE001
        return f"ERR {type(e).__name__}: {e}"


def st_env():
    emit(ev="env", path=os.environ.get("PATH", ""), python=sys.executable,
         which={k: shutil.which(k) for k in ("neuronx-cc", "neuron-ls", "neuron-top", "neuron-monitor")},
         find=sh("find /opt /usr/local /usr/bin -maxdepth 6 -name 'neuronx-cc*' 2>/dev/null | head -20; "
                 "find /opt /usr/local /usr/bin -maxdepth 6 -name 'neuron-ls' 2>/dev/null | head"),
         venvs=sh("ls -d /opt/aws_neuron* /opt/aws/neuron/bin 2>/dev/null; ls /opt/aws/neuron/bin 2>/dev/null | head -30"))
    emit(ev="env", neuron_ls=sh("neuron-ls 2>&1 | head -60"), neuron_ls_json=sh("neuron-ls --json-output 2>&1 | head -c 4000"))
    emit(ev="env", pip=sh(sys.executable + " -m pip list 2>/dev/null | grep -i -E 'neuron|nki|jax|torch|numpy|ml.dtypes'"),
         nproc=sh("nproc"), mem=sh("free -g | head -2"), disk=sh("df -h / /data 2>/dev/null; lsblk | head -20"),
         kernel=sh("uname -r"), driver=sh("modinfo neuron 2>/dev/null | head -5"))


def st_cc():
    out = sh(sys.executable + " - <<'E'\nimport neuronxcc, os, collections\nr=os.path.dirname(neuronxcc.__file__)\n"
             "c=collections.Counter()\nfor d,_,fs in os.walk(r):\n  for f in fs: c[os.path.splitext(f)[1]]+=1\n"
             "print(neuronxcc.__version__, r, dict(c.most_common(8)))\nE")
    emit(ev="cc", files=out, help=sh("neuronx-cc compile --help 2>&1 | grep -i -E 'target|optlevel|auto-cast|fp8|float8|model-type|distribution' | head -30"),
         note="багато .so/.pyc і мало .py у starfish/ = компілятор закритий; NKI (neuronxcc/nki) — відкритий фронт")


def st_nki_api():
    """Який NKI на образі (сесія 3: пакет `nki` 0.7.0 без simulate_kernel/baremetal/benchmark): повний перелік імен,
    підмодулів і підписів → nki_api.txt поруч із логом; у jsonl — стислий підсумок. Плюс пробні виклики ядра."""
    import importlib
    import inspect
    import pkgutil
    out = []
    from trn import nki_kernels as K
    if not K.HAVE_NKI:
        emit(ev="nki_api", ok=False, err=K.NKI_ERR)
        return
    nki = K.nki
    emit(ev="nki_api", file=getattr(nki, "__file__", "?"), version=getattr(nki, "__version__", "?"),
         top=[n for n in dir(nki) if not n.startswith("_")])
    mods = [m.name for m in pkgutil.walk_packages(nki.__path__, nki.__name__ + ".")]
    emit(ev="nki_api", n_modules=len(mods), modules=mods[:150])
    hits = {}
    keys = ("simul", "bench", "bare", "profil", "jit", "compile", "trace", "run", "neff", "numpy", "jax", "call")
    for mn in [nki.__name__] + mods:
        try:
            mod = importlib.import_module(mn)
        except Exception as e:  # noqa: BLE001
            out.append(f"## {mn}: IMPORT FAIL {type(e).__name__}: {e}")
            continue
        names = [n for n in dir(mod) if not n.startswith("_")]
        out.append(f"## {mn}\n" + " ".join(names))
        for n in names:
            if any(k in n.lower() for k in keys):
                obj = getattr(mod, n, None)
                try:
                    sig = str(inspect.signature(obj))
                except Exception:  # noqa: BLE001
                    sig = ""
                hits[f"{mn}.{n}"] = sig[:200]
                out.append(f"### {mn}.{n}{sig}\n{(inspect.getdoc(obj) or '')[:1500]}")
    emit(ev="nki_api", runners=hits)
    # ПОВНА документація мови та інструкцій (сесія 4 зберегла лише імена) — з неї пишуться ядра під цей API
    full = []
    for mn in ("nki.language", "nki.isa", "nki.collectives", "nki.compiler"):
        try:
            mod = importlib.import_module(mn)
        except Exception as e:  # noqa: BLE001
            full.append(f"## {mn}: {e}")
            continue
        for n in sorted(x for x in dir(mod) if not x.startswith("_")):
            obj = getattr(mod, n)
            try:
                sig = str(inspect.signature(obj))
            except Exception:  # noqa: BLE001
                sig = ""
            full.append(f"### {mn}.{n}{sig}\n{inspect.getdoc(obj) or ''}")
    if LOG:
        d = os.path.dirname(LOG.name)
        with open(os.path.join(d, "nki_docs_full.txt"), "w", encoding="utf-8") as f:
            f.write("\n\n".join(full))
        # сам пакет (лише тексти: .py/.pyi/.md) + підказки AWS для NKI — щоб писати й ганяти симулятор на ПК безкоштовно
        sp = os.path.dirname(os.path.dirname(nki.__file__))
        emit(ev="nki_api", pkg_tar=sh(f"cd {sp} && tar czf {d}/nki_pkg_text.tgz --ignore-failed-read "
                                      "$(find nki neuron_dtypes neuron_agentic_development -type f "
                                      "\\( -name '*.py' -o -name '*.pyi' -o -name '*.md' -o -name '*.txt' -o -name '*.json' \\) "
                                      "2>/dev/null) 2>&1 | tail -2; ls -la " + d + "/nki_pkg_text.tgz", timeout=180))
    emit(ev="nki_api", pip_show=sh(sys.executable + " -m pip show -f nki neuron-agentic-development 2>/dev/null | grep -i -E 'Name|Version|Location|Requires|[.]md|example|doc|tutorial' | head -60"),
         docs=sh("find / -xdev -name '*.md' 2>/dev/null | grep -i -E 'nki|agentic' | head -40"))
    if LOG:
        with open(os.path.join(os.path.dirname(LOG.name), "nki_api.txt"), "w", encoding="utf-8") as f:
            f.write("\n\n".join(out))
    # пробні виклики: ядро як звичайна функція — на numpy і на масивах jax (у новому NKI декоратор сам вирішує шлях)
    import numpy as np
    r = np.random.default_rng(0)
    a = r.standard_normal((256, 128)).astype(np.float32)
    b = r.standard_normal((256, 512)).astype(np.float32)
    ref = a.T @ b
    os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    for kname in K.CANDIDATES:
        kern = getattr(K, kname)
        for how in ("simulate", "numpy", "jax", "jax_jit"):
            try:
                t0 = time.perf_counter()
                if how == "simulate":                      # CPU-симулятор NKI: чип не потрібен
                    c = nki.simulate(kern)(a, b)
                elif how == "numpy":                       # окреме ядро на чипі без фреймворка
                    c = kern(a, b)
                else:
                    import jax
                    f = kern if how == "jax" else jax.jit(lambda x, y: kern(x, y))
                    c = f(jax.device_put(a), jax.device_put(b))
                c = np.asarray(c, np.float32)
                emit(ev="nki_api", kernel=kname, call=how, ok=True, s=round(time.perf_counter() - t0, 2),
                     max_err=float(np.abs(c - ref).max()))
            except Exception as e:  # noqa: BLE001
                emit(ev="nki_api", kernel=kname, call=how, ok=False, err=f"{type(e).__name__}: {e}"[:900],
                     tb=traceback.format_exc()[-700:])


def st_nki_peak():
    """Пік ядра NKI на розмірі фішки (2048 слів × 2560 × 19456), bf16 і fp8, через jax.jit на одному ядрі.
    Порівнювати з виміряним у сесії 3 звичайним JAX-матмулом: 137.6 TFLOP/с на логічне ядро."""
    import numpy as np
    import ml_dtypes
    import jax
    from trn import nki_kernels as K
    if not K.HAVE_NKI:
        emit(ev="nki_peak", ok=False, err=K.NKI_ERR)
        return
    nl = K.nl
    Kd, M, N = 2560, 2048, 19456
    r = np.random.default_rng(0)
    a32 = r.standard_normal((Kd, M)).astype(np.float32)
    b32 = r.standard_normal((Kd, N)).astype(np.float32)
    for kname in K.CANDIDATES:
        kern = getattr(K, kname)
        for dname, dt in (("bf16", ml_dtypes.bfloat16), ("fp8_e4m3", getattr(ml_dtypes, "float8_e4m3", None))):
            if dt is None:
                continue
            try:
                a, b = jax.device_put(a32.astype(dt)), jax.device_put(b32.astype(dt))
                f = jax.jit(lambda x, y: kern(x, y))
                t0 = time.perf_counter()
                jax.block_until_ready(f(a, b))
                first = time.perf_counter() - t0
                ts = []
                for _ in range(10):
                    t0 = time.perf_counter()
                    jax.block_until_ready(f(a, b))
                    ts.append(time.perf_counter() - t0)
                p50 = sorted(ts)[5]
                emit(ev="nki_peak", kernel=kname, dtype=dname, first_call_s=round(first, 1), p50_ms=round(p50 * 1e3, 3),
                     tflops_core=round(2.0 * Kd * M * N / p50 / 1e12, 2))
            except Exception as e:  # noqa: BLE001
                emit(ev="nki_peak", kernel=kname, dtype=dname, ok=False, err=f"{type(e).__name__}: {e}"[:900])


def st_xfer():
    """Підвезення між ядрами через device_put (так блоковий крок возить слова або ваги фішок):
    одна фішка (up+down bf16 = 0.2 ГБ) з ядра a на ядро b — у межах чипа, на сусідній чип, на далекий; 63 фішки
    одночасно на ядро 0 («ваги їдуть до слів» для шару з 64 фішок); і слова однієї фішки (cap×d fp32)."""
    import numpy as np
    import ml_dtypes
    try:
        import jax_neuronx  # noqa: F401
    except Exception:  # noqa: BLE001
        pass
    import jax
    devs = jax.devices()
    n = len(devs)
    d, HF = 2560, 19456
    r = np.random.default_rng(0)
    fish = {"up": r.standard_normal((d, HF), np.float32).astype(ml_dtypes.bfloat16),
            "down": r.standard_normal((HF, d), np.float32).astype(ml_dtypes.bfloat16)}
    gb = sum(v.nbytes for v in fish.values()) / 1e9

    def timed(fn, reps=3):
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            jax.block_until_ready(fn())
            ts.append(time.perf_counter() - t0)
        return sorted(ts)[len(ts) // 2]
    t = timed(lambda: jax.device_put(fish, devs[0]))
    emit(ev="xfer", what="хост → ядро 0, одна фішка", gb=round(gb, 3), s=round(t, 4), gb_s=round(gb / t, 2))
    if n < 2:
        emit(ev="xfer", note="один пристрій — міжядерних вимірів немає")
        return
    on = {i: jax.device_put(fish, devs[i]) for i in sorted({0, 1, min(4, n - 1), n - 1})}
    jax.block_until_ready(on)
    for src, dst, lab in ((0, 1, "те саме чип-ядро → сусіднє ядро чипа"), (0, min(4, n - 1), "ядро 0 → сусідній чип"),
                          (0, n - 1, "ядро 0 → останнє ядро"), (n - 1, 0, "останнє ядро → ядро 0")):
        try:
            t = timed(lambda: jax.device_put(on[src], devs[dst]))
            emit(ev="xfer", what="ваги однієї фішки: " + lab, gb=round(gb, 3), s=round(t, 4), gb_s=round(gb / t, 2))
        except Exception as e:  # noqa: BLE001
            emit(ev="xfer", what=lab, ok=False, err=f"{type(e).__name__}: {e}"[:600])
    try:
        k = min(n, 64)
        src = [jax.device_put(fish, devs[i]) for i in range(1, k)]
        jax.block_until_ready(src)
        t = timed(lambda: [jax.device_put(f, devs[0]) for f in src], reps=2)
        tot = gb * (k - 1)
        emit(ev="xfer", what=f"{k - 1} фішок з {k - 1} ядер одночасно → ядро 0 (підвезення ваг шару)", gb=round(tot, 2),
             s=round(t, 3), gb_s=round(tot / t, 2), s_per_110_fish=round(t / (k - 1) * 110, 2))
        del src
    except Exception as e:  # noqa: BLE001
        emit(ev="xfer", what="багато фішок → ядро 0", ok=False, err=f"{type(e).__name__}: {e}"[:600])
    for cap in (149, 2731):          # слова однієї фішки: 110 фішок у шарі / 6 фішок (B·T = 8192, top-2)
        xg = jax.device_put(r.standard_normal((cap, d), np.float32), devs[0])
        jax.block_until_ready(xg)
        t = timed(lambda: jax.device_put(xg, devs[n - 1]))
        mb = cap * d * 4 / 1e6
        emit(ev="xfer", what=f"слова однієї фішки ({cap}×{d} fp32) ядро 0 → останнє", mb=round(mb, 2), ms=round(t * 1e3, 3),
             gb_s=round(mb / 1e3 / t, 3))


def st_jax():
    try:
        import jax_neuronx  # noqa: F401
        emit(ev="jax", jax_neuronx=getattr(jax_neuronx, "__version__", "?"), api=[n for n in dir(jax_neuronx) if not n.startswith("_")][:40])
    except Exception as e:  # noqa: BLE001
        emit(ev="jax", jax_neuronx=False, err=f"{type(e).__name__}: {e}"[:800])
    import jax
    import jax.numpy as jnp
    devs = jax.devices()
    emit(ev="jax", version=jax.__version__, n_devices=len(devs), devices=[str(d) for d in devs][:8],
         default_backend=jax.default_backend())
    for dt in ("bfloat16",):
        try:
            x = jnp.ones((2048, 2560), dt)
            w = jnp.ones((2560, 19456), dt)
            f = jax.jit(lambda x, w: jnp.dot(x, w, preferred_element_type=jnp.float32).astype(x.dtype))
            t0 = time.perf_counter()
            jax.block_until_ready(f(x, w))
            comp = time.perf_counter() - t0
            ts = []
            for _ in range(10):
                t0 = time.perf_counter()
                jax.block_until_ready(f(x, w))
                ts.append(time.perf_counter() - t0)
            p50 = sorted(ts)[len(ts) // 2]
            emit(ev="jax", test="matmul 2048×2560×19456", dtype=dt, first_call_s=round(comp, 2), p50_ms=round(p50 * 1e3, 3),
                 tflops=round(2.0 * 2048 * 2560 * 19456 / p50 / 1e12, 2),
                 note="порівняти з nki_peak того самого розміру: різниця = накладні jax-neuronx/компілятора")
        except Exception as e:  # noqa: BLE001
            emit(ev="jax", test="matmul", dtype=dt, ok=False, err=f"{type(e).__name__}: {e}"[:1500])


def st_coll():
    import numpy as np
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, PartitionSpec as P
    devs = jax.devices()
    for n in sorted({min(len(devs), k) for k in (2, 8, 16, 128)}):
        if n < 2:
            emit(ev="coll", ok=False, err="jax бачить 1 пристрій — колективів через jax немає")
            return
        try:
            mesh = Mesh(np.array(devs[:n]), ("x",))
            from jax.experimental.shard_map import shard_map
            x = jax.device_put(jnp.ones((n, 64 * 1024 * 1024 // 2), jnp.bfloat16),
                               jax.sharding.NamedSharding(mesh, P("x")))        # 64 МБ на пристрій
            for name, fn, osp in (("psum", lambda a: jax.lax.psum(a, "x"), P("x")),
                                  ("all_gather", lambda a: jax.lax.all_gather(a, "x", tiled=True)[: a.shape[0]], P("x"))):
                f = jax.jit(shard_map(fn, mesh=mesh, in_specs=P("x"), out_specs=osp, check_rep=False))
                t0 = time.perf_counter()
                jax.block_until_ready(f(x))
                comp = time.perf_counter() - t0
                ts = []
                for _ in range(5):
                    t0 = time.perf_counter()
                    jax.block_until_ready(f(x))
                    ts.append(time.perf_counter() - t0)
                p50 = sorted(ts)[len(ts) // 2]
                emit(ev="coll", op=name, n=n, first_call_s=round(comp, 2), p50_ms=round(p50 * 1e3, 2),
                     gb_per_s_per_dev=round(0.064 / p50, 2))
        except Exception as e:  # noqa: BLE001
            emit(ev="coll", n=n, ok=False, err=f"{type(e).__name__}: {e}"[:1500], tb=traceback.format_exc()[-1500:])


def st_rust():
    emit(ev="rust", cargo=shutil.which("cargo"), rustc=sh("rustc --version"),
         note="ядра Trainium виконують лише NEFF (вихід neuronx-cc/NKI); GpSimd програмується через NKI isa, "
              "власного ELF-коду (Rust/C++) на чипі немає → Rust лишається для хоста")


STAGES = dict(env=st_env, cc=st_cc, xfer=st_xfer, nki_api=st_nki_api, nki_peak=st_nki_peak, jax=st_jax, coll=st_coll, rust=st_rust)


def main():
    global LOG
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    if a.log:
        os.makedirs(os.path.dirname(a.log) or ".", exist_ok=True)
        LOG = open(a.log, "a", encoding="utf-8")
    for name in (a.only.split(",") if a.only else STAGES):
        t0 = time.perf_counter()
        emit(ev="stage_start", stage=name)
        try:
            STAGES[name]()
        except Exception as e:  # noqa: BLE001
            emit(ev="stage_fail", stage=name, err=f"{type(e).__name__}: {e}"[:1500], tb=traceback.format_exc()[-2500:])
        emit(ev="stage_end", stage=name, s=round(time.perf_counter() - t0, 1))


if __name__ == "__main__":
    main()
