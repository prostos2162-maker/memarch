"""Перевірка NEFF на ПК: оцінка кількості DMA-дескрипторів на чергу (кільце) — до запуску на чипі.

Рантайм Neuron має межу 16 777 200 дескрипторів на кільце (vring); якщо програма її перевищує, вона компілюється
й проходить perf_sim, але на чипі не завантажується: «Descriptor limit reached … Failed to allocated io queues …
Failed to load NN» (прогін trn_1124_2051, fused_p2 з RNK_DMASR=1: ~1.99e8 дескрипторів).
Оцінка: на кожен опис DMA — кількість неперервних шматків (вимір з кроком ≠ накопиченому розміру рве шматок),
максимум по джерелах і приймачу. Черга має 16 кілець; рівномірний розподіл не гарантований, тому поріг
за замовчуванням — межа ОДНОГО кільця на всю чергу (запас).
Використання: python tools/neff_dma_check.py model.neff [--limit N]  → exit 1, якщо перевищено."""
import argparse, collections, io, json, sys, tarfile

LIMIT = 16_777_200


def _runs(sz, st):
    c = 1
    for s, t in zip(sz, st):
        if t == c:
            c *= s
        else:
            break
    tot = 1
    for s in sz:
        tot *= s
    return tot // max(c, 1)


def _nd(d):
    if "from_sizes" in d:
        return max(_runs(d["from_sizes"], d["from_steps"]), _runs(d["to_sizes"], d["to_steps"]))
    if "from_arr" in d:
        return max([_runs(a["from_sizes"], a["from_steps"]) for a in d["from_arr"]] + [_runs(d["to_sizes"], d["to_steps"])])
    return 0


def count(neff_path):
    raw = open(neff_path, "rb").read()
    tf = tarfile.open(fileobj=io.BytesIO(raw[1024:]))
    per, ops = collections.Counter(), collections.Counter()
    for m in tf.getmembers():
        if not m.isfile() or not m.name.endswith(".json") or "/sg" not in "/" + m.name:
            continue
        try:
            j = json.load(tf.extractfile(m))
        except Exception:  # noqa: BLE001
            continue
        if not isinstance(j, dict) or not isinstance(j.get("dma"), list):
            continue
        sg = m.name.rsplit("/", 1)[0]     # кожен підграф / NC — окремі кільця
        for blk in j["dma"]:
            for d in blk.get("desc", []):
                n = _nd(d)
                per[sg + ":" + blk["queue"]] += n
                ops[(sg + ":" + blk["queue"], d.get("op"))] += n
    return per, ops


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("neff", nargs="+")
    ap.add_argument("--limit", type=int, default=LIMIT)
    a = ap.parse_args()
    bad = False
    for p in a.neff:
        per, ops = count(p)
        worst = max(per.values()) if per else 0
        ok = worst <= a.limit
        bad |= not ok
        print("%s %s max_queue=%d limit=%d queues=%s" % ("OK " if ok else "BAD", p, worst, a.limit, dict(per)))
        if not ok:
            for (q, op), n in sorted(ops.items(), key=lambda x: -x[1])[:5]:
                print("    %s %s %d" % (q, op, n))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
