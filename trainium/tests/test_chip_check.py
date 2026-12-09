"""Тести самоперевірки ризиків trn2 (trn/chip_check.py і trn/coll_check.py):
 (1) усі перевірки проходять на W=8 і W=64 віртуальних ядрах CPU (включно з перевіркою ВСІХ шардів);
 (2) HLO КОЖНОЇ JIT-програми з coll_check та chip_check чистий за правилами check_hlo_all.py:
     0 variadic reduce, 0 sort, 0 conditional, 0 заборонених custom-call, оцінка HBM < 5 ГБ;
 (3) ін'єкція несправностей (розбіжність шардів у P(), затікання NaN у mean_over_cores, FTZ/знак NaN у bf16
     all_to_all, FTZ субнормалей у _to32/_from32, перестановка ядер у psum_scatter, нулі в psum_gw, однакове
     PRNG на ядрах, витік stop_gradient) гарантовано ловиться.
Запуск: PYTHONIOENCODING=utf-8 python tests/test_chip_check.py"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=64"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import ctypes
try:
    ctypes.windll.kernel32.SetPriorityClass(-1, 0x00004000)
except Exception:
    pass

import numpy as np
import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P

import hlo_mem
from trn import chip_check, coll_check, meshstep as ms


class _FakeShard:
    def __init__(self, data):
        self.data = data


class _FakeShardedArray:
    def __init__(self, shards):
        self.addressable_shards = [_FakeShard(s) for s in shards]

    def __array__(self, dtype=None):
        return np.asarray(self.addressable_shards[0].data, dtype=dtype)


def _check_hlo_clean(name, lowered):
    hlo = lowered.compiler_ir("hlo").as_hlo_text()
    var_red = [ln.strip()[:160] for ln in hlo.splitlines()
               if (" reduce(" in ln or " reduce-window(" in ln) and re.search(r"=\s*\(", ln.split(" reduce")[0])]
    n_sort = len(re.findall(r"\bsort\(", hlo))
    n_cond = len(re.findall(r"\bconditional\(", hlo))
    cc = sorted(set(t for t in re.findall(r'custom_call_target="([^"]+)"', hlo)
                    if not t.startswith("xla.sdy.") and t not in ("Sharding", "SPMDFullToShardShape", "SPMDShardToFullShape")))
    est = hlo_mem.estimate(lowered)["neuron"]
    ok = (not var_red) and n_sort == 0 and n_cond == 0 and (not cc) and est < 5.0
    print(f"  {'OK ' if ok else 'BAD'} HLO {name:34s} var_red={len(var_red)} sort={n_sort} cond={n_cond} "
          f"cc={cc or '-'} mem={est:.3f}GB")
    assert ok, f"брудний HLO в {name}: var_red={var_red}, sort={n_sort}, cond={n_cond}, cc={cc}, mem={est}"


# ---- (1) Повний прогін на W=8 і W=64
for W_test in (8, 64):
    print(f"=== (1) W={W_test}: coll_check + chip_check ===")
    mesh = ms.make_mesh(jax.devices()[:W_test])
    cr = coll_check.evaluate(coll_check.build(mesh, [2599, 2560]))
    assert all(v["ok"] and v["shards"] == W_test and v["shard_diff"] < 1e-6 for v in cr.values()), cr
    checks = chip_check.build(mesh)
    chr_ = chip_check.evaluate(checks)
    for k, v in chr_.items():
        assert v["ok"] and v["shards"] == W_test, (W_test, k, v)
    print(f"  OK W={W_test}: {len(cr)} coll_check + {len(chr_)} chip_check, усі ok, shards={W_test}")

# ---- (2) Перевірка чистоти HLO для КОЖНОЇ JIT-програми при W=64
print("=== (2) Чистота HLO всіх програм при W=64 ===")
mesh64 = ms.make_mesh(jax.devices()[:64])
coll64 = coll_check.build(mesh64, [2599, 2560])
seen_fn = set()
for k, (fn, _) in coll64.items():
    jit_fn, arg = fn.__defaults__
    if id(jit_fn) not in seen_fn:
        seen_fn.add(id(jit_fn))
        _check_hlo_clean(f"coll.{k}", jit_fn.lower(arg))

checks64 = chip_check.build(mesh64)
for k, (fn, _) in checks64.items():
    for idx_j, (jit_fn, args) in enumerate(fn.jits):
        lo = jit_fn.lower(*args)
        _check_hlo_clean(f"chip.{k}[{idx_j}]", lo)
        if k == "a2a_bitcast_routes":
            hlo_t = lo.compiler_ir("hlo").as_hlo_text()
            ns_bc = [ln.strip()[:120] for ln in hlo_t.splitlines() if "broadcast(" in ln and "dimensions={}" not in ln]
            assert not ns_bc, f"нескалярний broadcast у a2a_bitcast_routes (ризик NCC_ISMP901): {ns_bc[:5]}"
        if k == "opt_split_trace_index":
            hlo_t = lo.compiler_ir("hlo").as_hlo_text()
            s32_dus = [ln.strip()[:120] for ln in hlo_t.splitlines() if "dynamic-update-slice(" in ln and "= s32[" in ln]
            assert not s32_dus, f"s32 DUS у opt_split_trace_index: {s32_dus[:5]}"

# ---- (3) Ін'єкція несправностей (перевіряємо, що кожен сторож реально ловить злам!)
print("=== (3) Ін'єкція несправностей ===")
mesh8 = ms.make_mesh(jax.devices()[:8])
c8 = coll_check.build(mesh8, [2599, 2560])
ch8 = chip_check.build(mesh8)

# 3a. Розбіжність шардів у P() (шард 0 правильний, шард 1..7 — нулі) -> coll_check і chip_check обидва ловлять!
fn_gat, want_gat = c8["gather_in_2560"]
fake_div = _FakeShardedArray([want_gat.astype(np.float32)] + [np.zeros_like(want_gat, np.float32)] * 7)
res_3a = coll_check.evaluate({"gather_in_2560": (lambda: fake_div, want_gat)})
assert not res_3a["gather_in_2560"]["ok"] and res_3a["gather_in_2560"]["shard_diff"] > 1.0, res_3a

# 3b. Затікання NaN у сусідній скінченний елемент mean_over_cores (gather_nan_*)
_, want_nan = c8["gather_nan_2560"]
bad_nan = want_nan.astype(np.float32).copy()
bad_nan[np.isfinite(bad_nan).nonzero()[0][-1]] = np.nan
res_3b = coll_check.evaluate({"gather_nan_2560": (lambda: bad_nan, want_nan)})
assert not res_3b["gather_nan_2560"]["ok"], res_3b

# 3c. Зміна знака або FTZ субнормалі в bf16 all_to_all (a2a_bitcast_routes)
out_a2a = list(ch8["a2a_bitcast_routes"][0]())
v_shs = [np.asarray(s.data).copy() for s in out_a2a[0].addressable_shards]
v_shs[0][0, 2] = 0x0000007F            # імітуємо FTZ для субнормалі 0x0001007F
out_a2a[0] = _FakeShardedArray(v_shs)
res_3c = chip_check.evaluate_results({"a2a_bitcast_routes": ch8["a2a_bitcast_routes"]},
                                     {"a2a_bitcast_routes": tuple(out_a2a)})
assert not res_3c["a2a_bitcast_routes"]["ok"] and not res_3c["a2a_bitcast_routes"]["sub"]["vec_u32"]["ok"], res_3c

# 3d. FTZ субнормалей int32 (gidx=1 -> 0) в _to32/_from32 (merge_bitcast_ag_dus)
out_mrg = list(ch8["merge_bitcast_ag_dus"][0]())
g_shs = [np.asarray(s.data).copy() for s in out_mrg[2].addressable_shards]
g_shs[3][g_shs[3] == 1] = 0             # лише на шарді 3!
out_mrg[2] = _FakeShardedArray(g_shs)
res_3d = chip_check.evaluate_results({"merge_bitcast_ag_dus": ch8["merge_bitcast_ag_dus"]},
                                     {"merge_bitcast_ag_dus": tuple(out_mrg)})
assert not res_3d["merge_bitcast_ag_dus"]["ok"] and not res_3d["merge_bitcast_ag_dus"]["sub"]["gidx_u32"]["ok"], res_3d

# 3e. Неправильний порядок ядер у psum_scatter (міняємо шард 0 і шард 1 місцями)
out_ps = [np.asarray(s.data).copy() for s in ch8["psum_scatter_dnorm"][0]().addressable_shards]
out_ps[0], out_ps[1] = out_ps[1], out_ps[0]
res_3e = chip_check.evaluate_results({"psum_scatter_dnorm": ch8["psum_scatter_dnorm"]},
                                     {"psum_scatter_dnorm": _FakeShardedArray(out_ps)})
assert not res_3e["psum_scatter_dnorm"]["ok"], res_3e

# 3f. Нулі в 2D bf16 psum (psum_gw_bf16)
out_gw = [np.zeros_like(np.asarray(s.data)) for s in ch8["psum_gw_bf16"][0]()[0].addressable_shards]
full_gw = list(ch8["psum_gw_bf16"][0]())
full_gw[0] = _FakeShardedArray(out_gw)
res_3f = chip_check.evaluate_results({"psum_gw_bf16": ch8["psum_gw_bf16"]}, {"psum_gw_bf16": tuple(full_gw)})
assert not res_3f["psum_gw_bf16"]["ok"], res_3f

# 3g. Однакові PRNG-ваги на всіх ядрах (fresh_fish) і витік stop_gradient
out_sg = list(ch8["stop_grad_vjp_fresh"][0]())
ff_sh0 = np.asarray(out_sg[4].addressable_shards[0].data).copy()
out_sg[4] = _FakeShardedArray([ff_sh0.copy() for _ in range(8)])
res_3g = chip_check.evaluate_results({"stop_grad_vjp_fresh": ch8["stop_grad_vjp_fresh"]},
                                     {"stop_grad_vjp_fresh": tuple(out_sg)})
assert not res_3g["stop_grad_vjp_fresh"]["ok"] and not res_3g["stop_grad_vjp_fresh"]["sub"]["fresh_prng"]["ok"], res_3g

out_sg2 = list(ch8["stop_grad_vjp_fresh"][0]())
sg_shs = [np.asarray(s.data).copy() * 2.0 for s in out_sg2[3].addressable_shards]
out_sg2[3] = _FakeShardedArray(sg_shs)
res_3h = chip_check.evaluate_results({"stop_grad_vjp_fresh": ch8["stop_grad_vjp_fresh"]},
                                     {"stop_grad_vjp_fresh": tuple(out_sg2)})
assert not res_3h["stop_grad_vjp_fresh"]["ok"] and not res_3h["stop_grad_vjp_fresh"]["sub"]["sg_grad"]["ok"], res_3h

# 3i. Імітація збою компіляції в coll_check і chip_check -> evaluate_results фіксує exc
def _boom():
    raise RuntimeError("[NCC_ISMP901] simulated compile failure")


res_3i_c = coll_check.evaluate({"gather_in_2560": (_boom, c8["gather_in_2560"][1])})
assert not res_3i_c["gather_in_2560"]["ok"] and "NCC_ISMP901" in res_3i_c["gather_in_2560"].get("exc", ""), res_3i_c
res_3i_ch = chip_check.evaluate({"a2a_bitcast_routes": (_boom, ch8["a2a_bitcast_routes"][1])})
assert not res_3i_ch["a2a_bitcast_routes"]["ok"] and "NCC_ISMP901" in res_3i_ch["a2a_bitcast_routes"].get("exc", ""), res_3i_ch

# 3j. mxu_f32_bf16_prec: очікувана похибка bf16 (2.4e-3) -> ok=True + warn; справжній збій (1e-2) -> ok=False
out_mx = list(ch8["mxu_f32_bf16_prec"][0]())
want_pbf = np.asarray(ch8["mxu_f32_bf16_prec"][1]["p_bf"]["want"], np.float32)
scale_mx = float(np.max(np.abs(want_pbf)))
sh_warn = [want_pbf.copy() for _ in range(8)]
sh_warn[0][0, 0] += np.float32(0.0024 * scale_mx)
out_mx_warn = (out_mx[0], _FakeShardedArray(sh_warn), out_mx[2])
res_3j_w = chip_check.evaluate_results({"mxu_f32_bf16_prec": ch8["mxu_f32_bf16_prec"]}, {"mxu_f32_bf16_prec": out_mx_warn})
assert res_3j_w["mxu_f32_bf16_prec"]["ok"] and "p_bf=" in res_3j_w["mxu_f32_bf16_prec"].get("warn", ""), res_3j_w
sh_bad = [want_pbf.copy() for _ in range(8)]
sh_bad[0][0, 0] += np.float32(0.01 * scale_mx)
out_mx_bad = (out_mx[0], _FakeShardedArray(sh_bad), out_mx[2])
res_3j_b = chip_check.evaluate_results({"mxu_f32_bf16_prec": ch8["mxu_f32_bf16_prec"]}, {"mxu_f32_bf16_prec": out_mx_bad})
assert not res_3j_b["mxu_f32_bf16_prec"]["ok"], res_3j_b

print("  OK усі 10 ін'єкцій несправностей (включно з exc та mxu warn/fail) спіймано чисто!")

# ---- (4) Перевірка виживання train_trn при збої компіляції в chip.* і diag.* (вимога б)
_TOK, _INIT_SRC = r"D:\ai\_cpu_t1\tok", r"D:\ai\memarch\_tmp\trn_init39000"
if os.path.isdir(_TOK) and os.path.isdir(_INIT_SRC):
    print("=== (4) Перевірка виживання train_trn при збої компіляції перевірок ===")
    from trn import bench_trn as bt, main5, bench2, ckpt_trn as ck
    from memarch_jax import model
    _tmp_base = os.environ.get("TEMP") or os.environ.get("TMP")
    with tempfile.TemporaryDirectory(dir=_tmp_base, prefix="chip_surv_") as _td:
        with open(os.path.join(_INIT_SRC, "meta.json"), encoding="utf-8") as _f:
            _meta = json.load(_f)
        _ex = dict(dict(rope_read="v4", **main5.cfg_extra()), **bench2.VARIANTS["t1f_tail_compact"],
                   rope_doc_eos=131072, V=131328, short_v=512)
        _cfs = bt.make_cfg("small", 1, 0, 1, 16, 0, 2, 1.0, "f32", "block", _ex)
        _lt0 = np.load(os.path.join(_INIT_SRC, "lock_trust.npy"))
        _p0 = model.init_params(jax.random.PRNGKey(0), _cfs, _lt0)
        _items = [(("params",) + k, np.asarray(v)) for k, v in ck.flatten(
            {k: v for k, v in _p0.items() if k not in ("fish", "fish_moe_router")})]
        _items += [(("tau",), np.asarray([7.5, 5.0], np.float32))]
        _init_dir = os.path.join(_td, "init")
        ck.write_local(_init_dir, _items, {"step": 39000, "data_state": {"_n": 39000},
                                           "args": _meta["args"], "mix": _meta["mix"], "src": "test_chip_surv"})
        shutil.copy(os.path.join(_INIT_SRC, "counts.npy"), _init_dir)
        shutil.copy(os.path.join(_INIT_SRC, "lock_trust.npy"), _init_dir)
        _log = os.path.join(_td, "train.jsonl")
        _root_repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        _runner = (
            "import sys\n"
            "from trn import chip_check, coll_check, train_trn\n"
            "_cb, _db = chip_check.build, coll_check.build\n"
            "def _bad():\n"
            "    raise RuntimeError('[NCC_ISMP901] simulated compile failure')\n"
            "def _cb_bad(m):\n"
            "    d = _cb(m)\n"
            "    d['a2a_bitcast_routes'] = (_bad, d['a2a_bitcast_routes'][1])\n"
            "    return d\n"
            "def _db_bad(m, L):\n"
            "    d = _db(m, L)\n"
            "    d['gather_in_2560'] = (_bad, d['gather_in_2560'][1])\n"
            "    return d\n"
            "chip_check.build = _cb_bad\n"
            "coll_check.build = _db_bad\n"
            "sys.exit(train_trn.main())\n"
        )
        _cmd = [
            sys.executable, "-c", _runner, "--size", "small", "--mesh", "8", "--E", "16", "--init", _init_dir,
            "--data_root", _TOK, "--prep_threads", "2", "--eval_every", "0", "--compare_modes", "0",
            "--stats_every", "1", "--fish_warmup", "4", "--log_every", "1", "--variant", "t1f_tail_compact",
            "--diag_coll", "1", "--diag_chip", "1", "--synth", "off", "--max_steps", "2",
            "--ckpt_every_s", "1e9", "--final_ckpt", "0",
            "--store", os.path.join(_td, "st"), "--work", os.path.join(_td, "wk"),
            "--shm", os.path.join(_td, "shm"), "--log", _log,
        ]
        _env = dict(os.environ, PYTHONIOENCODING="utf-8", JAX_COMPILATION_CACHE_DIR="D:/ai/memarch/_tmp/jax_cache_test")
        _env["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
        _pr = subprocess.run(_cmd, cwd=_root_repo, env=_env,
                             **({"creationflags": 0x00004000} if os.name == "nt" else {}),
                             capture_output=True, text=True, encoding="utf-8", errors="replace")
        assert _pr.returncode == 0, f"train_trn впав rc={_pr.returncode}: {_pr.stderr[-1500:]}"
        with open(_log, encoding="utf-8") as _lf:
            _evs = [json.loads(l) for l in _lf]
        _ce = [e for e in _evs if e["ev"] == "diag_compile_err"]
        _dc = [e for e in _evs if e["ev"] == "diag_coll"][-1]["results"]
        _dch = [e for e in _evs if e["ev"] == "diag_chip"][-1]["results"]
        _ca = [e for e in _evs if e["ev"] == "compile_all"][-1]
        _fat = [e for e in _evs if e["ev"] == "FATAL"]
        _st = [e for e in _evs if e["ev"] == "step"]
        assert _ce and "chip.a2a_bitcast_routes" in _ce[0]["errors"] and "diag.gather_in_2560" in _ce[0]["errors"], _ce
        assert "NCC_ISMP901" in _dch["a2a_bitcast_routes"].get("exc", "") and "NCC_ISMP901" in _dc["gather_in_2560"].get("exc", "")
        assert all(v["ok"] for k, v in _dch.items() if k != "a2a_bitcast_routes"), _dch
        assert all(v["ok"] for k, v in _dc.items() if k != "gather_in_2560"), _dc
        assert _ca["errors"] == {} and not _fat and len(_st) == 2, (_ca, _fat, _st)
        print(f"  OK train_trn пережив збій компіляції chip/diag (код 0, кроків {len(_st)}, FATAL=0, помилки лише у подіях)")

print("ALL OK (tests/test_chip_check.py)")
