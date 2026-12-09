"""Пакет старту тренування на trn2 з чекпойнта TPU (npz): ваги стовбура БЕЗ старих фішок/роутера (стовбур
заморожений → його стан Instinct не потрібен), tau, step, стан даних, аргументи прогону, сталі (counts, lock_trust).
Формат: <out>/arrays/<i>.npy + <out>/meta.json {"leaves": [{"path": [...], "dtype", "shape"}], ...}.
Запуск: python -m trn.make_init --src D:/ai/memarch/_tmp/ckpt_v6_39000 --out D:/ai/memarch/_tmp/trn_init39000"""
import argparse, json, os, shutil
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--counts", default=r"D:\ai\memarch\_tmp\phr\counts_qwen.npy")
ap.add_argument("--lock_trust", default=r"D:\ai\memarch\_tmp\phr\lock_trust_qwen.npy")
a = ap.parse_args()
m = json.load(open(os.path.join(a.src, "meta.json"), encoding="utf-8"))
os.makedirs(os.path.join(a.out, "arrays"), exist_ok=True)
leaves, tot = [], 0
for i, l in enumerate(m["leaves"]):
    p = [x[1] for x in l["path"]]
    if p[0] == "opt" or (p[0] == "params" and p[1] in ("fish", "fish_router")):
        continue
    j = len(leaves)
    shutil.copyfile(os.path.join(a.src, "arrays", f"{i}.npy"), os.path.join(a.out, "arrays", f"{j}.npy"))
    leaves.append({"path": p, "dtype": l["dtype"], "shape": l["shape"]})
    tot += os.path.getsize(os.path.join(a.out, "arrays", f"{j}.npy"))
shutil.copyfile(a.counts, os.path.join(a.out, "counts.npy"))
shutil.copyfile(a.lock_trust, os.path.join(a.out, "lock_trust.npy"))
meta = {"leaves": leaves, "step": m["step"], "data_state": m["data_state"], "args": m["extra"]["args"],
        "mix": m["extra"].get("mix"), "run_id": m["extra"].get("run_id"), "src": os.path.basename(a.src.rstrip("/\\"))}
json.dump(meta, open(os.path.join(a.out, "meta.json"), "w", encoding="utf-8"), ensure_ascii=False)
print(f"листків {len(leaves)}, {tot / 2**30:.2f} ГіБ → {a.out}")
