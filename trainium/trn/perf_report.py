"""Розбір діагностичного запуску (launch_trn2 --job perfdiag) на ПК.

  python trn/perf_report.py trn_MMDD_HHMM            # тягне s3://…/trn/<run>/log/ у _tmp/perf/<run> і друкує звіт
  python trn/perf_report.py D:/шлях/до/теки/log      # уже завантажена тека
Порівняння з базою 650k (без прискорень): D:/ai/memarch/_tmp/trn19/train_drill.jsonl (phase_ms)."""
import gzip
import json
import os
import subprocess
import sys

AWS = r"C:\Program Files\Amazon\AWSCLIV2\aws.exe"
BUCKET = "<your-bucket>"
BASE = r"D:\ai\memarch\_tmp\trn19\train_drill.jsonl"


def load(p):
    out = []
    if not os.path.exists(p):
        return out
    for l in open(p, encoding="utf-8", errors="replace"):
        l = l.strip()
        if l.startswith("{"):
            try:
                out.append(json.loads(l))
            except json.JSONDecodeError:
                pass
    return out


def med(xs):
    xs = sorted(x for x in xs if x is not None)
    return xs[len(xs) // 2] if xs else None


def f(x, w=8):
    return f"{x:{w}.1f}" if isinstance(x, (int, float)) else f"{'—':>{w}}"


def by(ev, kind):
    return [e for e in ev if e.get("ev") == kind]


def stage(ev):
    r = {}
    asy = [e for e in by(ev, "perf_async") if not e.get("syn")]          # синтетика (5%) — окремо
    r_syn = [e["wall_ms"] for e in by(ev, "perf_async") if e.get("syn")]
    r["wall"] = med([e["wall_ms"] for e in asy[1:]] or [e["wall_ms"] for e in asy])
    r["wall_syn"] = med(r_syn)
    r["batch_wait"] = med([e["batch_wait_ms"] for e in asy])
    r["call"] = med([e["step_call_ms"] for e in asy])
    r["dispatch_sum"] = med([e["dispatch_sum_ms"] for e in asy])
    r["last_disp"] = med([e["last_dispatch_end_ms"] for e in asy])
    r["wait_after"] = med([e["wait_after_dispatch_ms"] for e in asy])
    r["queue"] = med([e["queue_len"] for e in asy])
    st = by(ev, "perf_async_stats")
    r["wall_stats_call"] = med([e["step_call_ms"] for e in st])
    sy = by(ev, "perf_sync")
    r["sync_sum"] = med([e["sync_sum_ms"] for e in sy])
    r["sync_call"] = med([e["step_call_ms"] for e in sy])
    ph = {}
    for e in sy:
        for k, v in (e.get("phase_ms") or {}).items():
            ph.setdefault(k, []).append(v)
    r["phase"] = {k: med(v) for k, v in ph.items()}
    prog = {}
    for e in sy:
        per = {}
        for nm, _, d, s in e["progs"]:
            per[nm] = per.get(nm, 0.0) + (s or 0.0)
        for k, v in per.items():
            prog.setdefault(k, []).append(v)
    r["prog_sync"] = {k: med(v) for k, v in prog.items()}
    pd = {}
    for e in asy:
        per = {}
        for nm, _, d, s in e["progs"]:
            per[nm] = per.get(nm, 0.0) + d
        for k, v in per.items():
            pd.setdefault(k, []).append(v)
    r["prog_disp"] = {k: med(v) for k, v in pd.items()}
    r["iso"] = {e["prog"]: e for e in by(ev, "perf_iso")}
    r["coll"] = by(ev, "perf_coll")
    r["summary"] = (by(ev, "perf_summary") or [{}])[-1]
    r["cache"] = (by(ev, "perf_cache") or [{}])[-1]
    r["nki"] = (by(ev, "perf_nki") or [{}])[-1]
    r["mem"] = by(ev, "perf_mem")
    r["hostprof"] = by(ev, "perf_hostprof")
    r["env"] = (by(ev, "perf_env") or [{}])[-1]
    r["inspect"] = (by(ev, "perf_inspect") or [{}])[-1]
    r["nosplit"] = med([e["sync_sum_ms"] for e in by(ev, "perf_sync_nosplit")])
    r["result"] = (by(ev, "RESULT") or [{}])[-1]
    r["compile_all"] = (by(ev, "compile_all") or [{}])[-1]
    r["timeline"] = sy[-1]["progs"] if sy else []
    r["timeline_async"] = asy[-1]["progs"] if asy else []
    return r


def monitor(p):
    """neuron-monitor: середня завантаженість ядер і пам'ять пристрою."""
    util, mem = [], []
    for e in load(p):
        for rt in e.get("neuron_runtime_data") or []:
            rep = rt.get("report", {})
            cnt = rep.get("neuroncore_counters", {}).get("neuroncores_in_use", {})
            us = [v.get("neuroncore_utilization") for v in cnt.values() if isinstance(v, dict)]
            if us:
                util.append(sum(us) / len(us))
            mu = rep.get("memory_used", {}).get("neuron_runtime_used_bytes", {})
            if mu:
                mem.append(mu.get("neuron_device") or mu.get("usage_breakdown"))
    return dict(samples=len(util), util_med=med(util), util_max=max(util) if util else None,
                mem_last=mem[-1] if mem else None)


def main():
    src = sys.argv[1]
    d = src
    if not os.path.isdir(src):
        d = os.path.join(r"D:\ai\memarch\_tmp\perf", src)
        os.makedirs(d, exist_ok=True)
        subprocess.run([AWS, "s3", "sync", f"s3://{BUCKET}/trn/{src}/log/", d, "--only-show-errors"])
    P = os.path.join(d, "perf") if os.path.isdir(os.path.join(d, "perf")) else d
    allev = load(os.path.join(P, "perf.jsonl"))
    sets = [e.get("sets") for e in allev if e.get("ev") == "perf_env"]
    sets = (sets[-1] if sets else None) or ["fast", "nofast"]
    st = {nm: stage([e for e in allev if e.get("set") in (nm, None)]) for nm in sets}
    for e in allev:
        if e.get("ev") in ("startup", "compile_all", "perf_nofast_cfg", "perf_nofast_compile_err", "perf_done"):
            print("  ", {k: v for k, v in e.items() if k not in ("errors",)} if e.get("ev") != "perf_nofast_compile_err" else e)
    print("  компіляція (найдовші):", sorted(((e["s"], e["block"]) for e in allev if e.get("ev") == "compile"), reverse=True)[:12])
    base = [e for e in load(BASE) if e.get("phase_ms")]
    bph = {}
    for e in base:
        for k, v in e["phase_ms"].items():
            bph.setdefault(k, []).append(v)
    bph = {k: med(v) for k, v in bph.items()}
    print("=" * 100)
    print("СЕСІЯ:", [e for e in load(os.path.join(d, "session.jsonl")) if e.get("ev", "").startswith("perf")])
    for nm, r in st.items():
        print(f"{nm}: RESULT {r['result'].get('status')}, compile_all {r['compile_all'].get('wall_s')} с, "
              f"кроків у режимі {r['env'].get('N')}")
    print("\n--- КРОК (мс, медіани)          " + "".join(f"{n:>10s}" for n in st))
    for k, lab in (("wall", "стіна кроку async"), ("wall_syn", "стіна кроку синтетики"), ("call", "виклик train_step"),
                   ("batch_wait", "очікування батча"), ("queue", "черга даних (шт)"), ("dispatch_sum", "Σ постановок у чергу"),
                   ("last_disp", "кінець останньої постановки"), ("wait_after", "очікування пристрою після неї"),
                   ("wall_stats_call", "крок зі stats"), ("sync_sum", "Σ програм (синхрон)"),
                   ("sync_call", "крок із синхроном"), ("nosplit", "Σ програм, стовбур цілий")):
        print(f"  {lab:32s}" + "".join(f(st[n][k], 10) for n in st))
    for n in st:
        w = st[n]["wall"]
        if w:
            print(f"  {n}: {524288 / (w / 1e3):,.0f} ток/с; простій/хост = стіна − Σsync = {f(w - (st[n]['sync_sum'] or 0))} мс")
    print("\n--- ФАЗИ timing=True (мс)        " + "".join(f"{n:>10s}" for n in st) + "  база650k")
    for k in ("trunk", "fish_fwd", "tail", "fish_bwd", "opt", "total"):
        print(f"  {k:32s}" + "".join(f(st[n]["phase"].get(k), 10) for n in st) + f(bph.get(k), 10))
    print("\n--- ПРОГРАМИ (мс): синхрон у кроці | постановка async | iso med | iso конвеєр")
    for n in st:
        r = st[n]
        for k in sorted(r["prog_sync"], key=lambda k: -(r["prog_sync"].get(k) or 0)):
            iso = r["iso"].get(k, {})
            print(f"  {n:7s} {k:32s}" + f(r["prog_sync"].get(k)) + f(r["prog_disp"].get(k))
                  + f((iso.get("sync") or {}).get("med")) + f(iso.get("pipelined_per_call_ms")))
    for n in st:
        print(f"\n--- ЧАСОВА ЛІНІЯ [{n}] останнього sync-кроку (програма, старт мс, постановка мс, разом мс)")
        for x in st[n]["timeline"]:
            print("  ", x)
        print(f"--- ЧАСОВА ЛІНІЯ [{n}] останнього async-кроку")
        for x in st[n]["timeline_async"]:
            print("  ", x)
    first = st[list(st)[0]]
    print("\n--- КОЛЕКТИВИ (самоперевірка, мс sync)")
    for e in first["coll"]:
        print(f"  {e['src']}.{e['prog']:28s} {(e.get('sync') or {}).get('med')}  {e.get('exc', '')[:80]}")
    print(f"\n--- кеш трасувань виріс: {first['cache'].get('grew')}; подій компіляції: {first['cache'].get('n_compile_events')}")
    print(f"    NKI-замок: {first['nki']}")
    for m in first["mem"]:
        print(f"    пам'ять {m.get('when')}: dev0={ {k: v for k, v in (m.get('dev0') or {}).items() if 'bytes' in k} } proc={m.get('proc')}")
    print(f"    neuron-monitor: {monitor(os.path.join(P, 'monitor.jsonl'))}")
    for n in st:
        print(f"    inspect [{n}]: {st[n]['inspect']}")
    for hp in first["hostprof"][:1]:
        print("    хост-профіль (cumulative, верх):")
        print("\n".join("      " + l for l in hp["text"].splitlines()[:45]))
    nd = os.path.join(P, "nprof")
    if os.path.isdir(nd):
        print("\n--- ПРОФІЛЬ ПРИСТРОЮ (neuron-profile), index:")
        if os.path.exists(os.path.join(nd, "index.txt")):
            print(open(os.path.join(nd, "index.txt"), encoding="utf-8").read())
        for fn in sorted(os.listdir(nd)):
            if fn.endswith(".summary.txt"):
                print(f"== {fn}")
                print("\n".join(open(os.path.join(nd, fn), encoding="utf-8", errors="replace").read().splitlines()[:60]))
            if fn.endswith(".json.gz"):
                try:
                    js = json.load(gzip.open(os.path.join(nd, fn), "rt"))
                    summ = js.get("summary") if isinstance(js, dict) else None
                    print(f"== {fn}: ключі {list(js)[:12] if isinstance(js, dict) else type(js)}; summary: "
                          f"{json.dumps(summ, ensure_ascii=False)[:1500] if summ else '—'}")
                except Exception as e:  # noqa: BLE001
                    print(f"== {fn}: {e}")
    tools = os.path.join(P, "tools.txt")
    if os.path.exists(tools):
        print("\n--- інструменти (tools.txt): див. файл", tools)


if __name__ == "__main__":
    main()
