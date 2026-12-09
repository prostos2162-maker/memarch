"""Втрата, яку бачить Instinct на пристрої (сесії 11–13 на trn2: 0 на кожному кроці при втраті 3.4 з тих самих векторів
на хості; причина — lax.psum склеєного вектора входів програми prep). Перевірки на ПК:
 (1) самоперевірка колективів trn/coll_check.py (та, що тепер іде на trn2 перед циклом): psum/all_gather/pmean на
     довжинах prep — на CPU усі правильні (перевірка самої перевірки);
 (2) HLO програми Instinct prep на повних формах (64 ядра): середнє по ядрах — all-gather, all-reduce немає (шаблон,
     що на trn2 давав нулі, не повернувся);
 (3) крок: loss_parts[0] (те, що бачить Instinct) == втрата хоста з тих самих векторів, s (несподіванка) і межа фішок
     рухаються;
 (4) відтворення поломки trn2 (MEMARCH_FAULT_PREP_ZERO=1 — prep бачить нулі): train_trn сам ловить розбіжність і
     зупиняється з кодом 3 (сторож loss_mismatch) — саме цей випадок на залізі більше не пройде непоміченим.
Запуск: PYTHONIOENCODING=utf-8 python tests/test_loss_device.py"""
import os, sys, json, subprocess, dataclasses, re
os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=64"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, jax, jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P
from trn import bench_trn as bt, meshstep as ms, meshstep2 as ms2, main5, bench2, coll_check

# (1)
mesh8 = ms.make_mesh(jax.devices()[:8])
res = coll_check.evaluate(coll_check.build(mesh8, [2599, 2560]))
print("(1) колективи на CPU:", {k: (v["ok"], f"{v['err']:.1e}") for k, v in res.items()})
assert all(v["ok"] for v in res.values())

# (2)
W, E = 64, 128
mesh = ms.make_mesh(jax.devices()[:W])
S, R = NamedSharding(mesh, P("x")), NamedSharding(mesh, P())
SD = jax.ShapeDtypeStruct
sd = lambda shape, dt, sh: SD(tuple(shape), jnp.dtype(dt), sharding=sh)
with_sh = lambda tree, sh: jax.tree_util.tree_map(lambda s: sd(s.shape, s.dtype, sh), tree)
extra = dict(dict(rope_read="v4", **main5.cfg_extra()), **bench2.VARIANTS["t1f_tail_compact"], rope_doc_eos=131072,
             fish_out_cap=1.5, fish_out_cap_p=2.0, fish_out_cap_ref="mid", mix_ctx=True)
cfg = bt.make_cfg("full", 1, 0, 1, E, 0, 2, 1.0, "bf16", "block", extra)
consts, lt = bt.make_consts(cfg)
st = ms2.make_train_step2(cfg, consts, mesh, main5.icfg("bf16"))
op = st.opt
small = with_sh({k: SD(np.asarray(x).shape, np.asarray(x).dtype) for k, x in op.so.init_small().items()}, R)
rest = with_sh(bt.trunk_shapes(cfg, lt), R)
N, T = W, cfg.T
xy = sd((N, T + 1), jnp.int32, S)
prep = dict(cand=sd((N, T, 3), jnp.int32, S), on=sd((N, T, 3), jnp.bool_, S), bk=sd((N, T), jnp.int32, S),
            src=sd((N, T, 3), jnp.int32, S), rem=sd((N, T), jnp.int8, S), rem_y=sd((N, T), jnp.int32, S))
tau = sd((2,), jnp.float32, R)
tr = jax.eval_shape(st.block.trunk, rest, xy, prep, tau)
h = sd(tr[0].shape, tr[0].dtype, S)
ta = jax.eval_shape(st.block.tail, rest, h, sd(tr[1].shape, tr[1].dtype, S), sd(tr[2].shape, tr[2].dtype, S), tau,
                    sd(tr[3].shape, tr[3].dtype, R), xy, prep, sd((cfg.d,), jnp.bfloat16, R))
hlo = op.prep.lower(small, sd((2,), jnp.float32, R), sd(tr[4].shape, jnp.float32, S), sd(ta[1].shape, jnp.float32, S),
                    sd((W, 3), jnp.float32, S), [sd((1,), jnp.float32, R)]).compiler_ir("hlo").as_hlo_text()
n_ar, n_ag = len(re.findall(r"\ball-reduce\(", hlo)), len(re.findall(r"\ball-gather\(", hlo))
L = tr[4].shape[1] + ta[1].shape[1] + 3
print(f"(2) HLO opt_prep (повні форми): all-gather {n_ag}, all-reduce {n_ar}; довжина склеєного вектора {L}")
assert n_ag >= 1 and n_ar == 0, "у prep повернувся psum склеєного вектора (на trn2 — нулі)"

# (3) і (4) — тренер на малій моделі (8 CPU-ядер), справжні токени
ROOT = r"D:\ai\memarch\_tmp\test_loss_device"
TOK, REAL_INIT = r"D:\ai\_cpu_t1\tok", r"D:\ai\memarch\_tmp\trn_init39000"
import shutil
from trn import ckpt_trn as ck
from memarch_jax import model
shutil.rmtree(ROOT, ignore_errors=True)
os.makedirs(ROOT)
meta = json.load(open(os.path.join(REAL_INIT, "meta.json"), encoding="utf-8"))
ex = dict(dict(rope_read="v4", **main5.cfg_extra()), **bench2.VARIANTS["t1f_tail_compact"], rope_doc_eos=131072, V=131328, short_v=512)
cfs = bt.make_cfg("small", 1, 0, 1, 16, 0, 2, 1.0, "f32", "block", ex)
lt0 = np.load(os.path.join(REAL_INIT, "lock_trust.npy"))
p0 = model.init_params(jax.random.PRNGKey(0), cfs, lt0)
items = [(("params",) + k, np.asarray(v)) for k, v in ck.flatten({k: v for k, v in p0.items() if k not in ("fish", "fish_moe_router")})]
items += [(("tau",), np.asarray([7.5, 5.0], np.float32))]
INIT = os.path.join(ROOT, "init")
ck.write_local(INIT, items, {"step": 39000, "data_state": {"_n": 39000}, "args": meta["args"], "mix": meta["mix"], "src": "test_small"})
shutil.copy(os.path.join(REAL_INIT, "counts.npy"), INIT); shutil.copy(os.path.join(REAL_INIT, "lock_trust.npy"), INIT)


def run(name, fault, extra_args):
    log = os.path.join(ROOT, name + ".jsonl")
    env = dict(os.environ, PYTHONIOENCODING="utf-8", TMP=os.path.join(ROOT, "tmp"), TEMP=os.path.join(ROOT, "tmp"),
               MEMARCH_FAULT_PREP_ZERO="1" if fault else "0", JAX_COMPILATION_CACHE_DIR="D:/ai/memarch/_tmp/jax_cache_test")
    env["XLA_FLAGS"] = ""
    os.makedirs(env["TMP"], exist_ok=True)
    cmd = [sys.executable, "-m", "trn.train_trn", "--size", "small", "--mesh", "8", "--E", "16", "--init", INIT,
           "--data_root", TOK, "--prep_threads", "4", "--eval_every", "0", "--compare_modes", "0", "--stats_every", "1",
           "--fish_warmup", "4", "--log_every", "1", "--variant", "t1f_tail_compact", "--store", os.path.join(ROOT, "st_" + name),
           "--work", os.path.join(ROOT, "w_" + name), "--shm", os.path.join(ROOT, "s_" + name), "--log", log,
           "--fish_out_cap", "1.5", "--fish_out_cap_p", "2", "--fish_out_cap_ref", "mid", "--mix_ctx", "1",
           "--ckpt_every_s", "1e9", "--final_ckpt", "0"] + extra_args
    pr = subprocess.run(cmd, cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))), env=env,
                        stdout=subprocess.DEVNULL, stderr=open(os.path.join(ROOT, name + ".err"), "w"))
    ev = [json.loads(l) for l in open(log, encoding="utf-8")]
    return pr.returncode, ev


rc, ev = run("ok", False, ["--max_steps", "12", "--guard_mode", "stop"])
steps = [e for e in ev if e["ev"] == "step"]
dc = [e for e in ev if e["ev"] == "diag_coll"]
pairs = [(e["loss_parts"][0], e["loss_host"]) for e in steps if "loss_host" in e]
ss = [e["inst"]["s"] for e in steps if "inst" in e]
print(f"(3) код {rc}; Instinct/хост {[(round(x, 4), round(y, 4)) for x, y in pairs]}; несподіванка s {ss}; "
      f"самоперевірка колективів {all(v['ok'] for v in dc[0]['results'].values()) if dc else None}")
assert rc == 0 and pairs and all(abs(x - y) < 1e-3 * abs(y) for x, y in pairs) and all(y > 1 for _, y in pairs)
assert dc and all(v["ok"] for v in dc[0]["results"].values())
assert any(abs(v) > 0 for v in ss), "несподіванка Instinct стоїть на 0 (картка, побачена вдруге, має дати s ≠ 0)"
rc, ev = run("fault", True, ["--max_steps", "4", "--guard_mode", "stop"])
gd = [e for e in ev if e["ev"] == "guard" and e["kind"] == "loss_mismatch"]
res = [e for e in ev if e["ev"] == "RESULT"]
print(f"(4) відтворена поломка trn2 (prep бачить нулі): код {rc}, сторож {gd[0]['reason'] if gd else None}, "
      f"RESULT {res[-1]['status'] if res else None}")
assert rc == 3 and gd and gd[0]["loss_parts"][0] == 0.0
print("OK")
