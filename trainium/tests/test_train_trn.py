"""Тренер trn (trn/train_trn.py) на ПК, мала модель, 8 CPU-ядер, справжні токени (локальна підмножина корпусу):
 A) свіжий старт з пакета (формат trn/make_init.py), 8 кроків, чекпойнт у кінці;
 B) відновлення з A, ще 4 кроки;   C) безперервно 12 кроків з того самого старту — втрати B == C (resume точний);
 D) вбивство процесу посеред запису/кроку (TerminateProcess, як смерть spot) → відновлення з останнього ПОВНОГО.
Злиття 18.11: прапорці перевірочної сесії (r3: межа фішок, рядки від EOS, lr_mul, gear_cap, eval «eos»; --mix_ctx;
відкатник вимкнено; варіант t1f_tail_compact). Частини: ABC, D (як вище), G — сторож падіння fish_gain зупиняє прогін
(код 3, STOP з «ПИТАННЯ ДО СТЕФАНА»), B2 — 2 рядки на ядро (цикл по рядках, --fish_no_remat --fish_fast_cumsum).
Запуск: PYTHONIOENCODING=utf-8 python tests/test_train_trn.py [ABC|D|G|B2]"""
import os, sys, json, shutil, subprocess, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, jax
ROOT = os.environ.get("TEST_TRAIN_TRN_ROOT", r"D:\ai\memarch\_tmp\test_train_trn")
TOK = os.environ.get("TEST_TRAIN_TRN_TOK", r"D:\ai\_cpu_t1\tok")
REAL_INIT = os.environ.get("TEST_TRAIN_TRN_INIT", r"D:\ai\memarch\_tmp\trn_init39000")
shutil.rmtree(ROOT, ignore_errors=True)
os.makedirs(ROOT)
from trn import bench_trn as bt, main5, bench2, ckpt_trn as ck
from memarch_jax import model
# --- малий пакет старту в тому самому форматі
meta = json.load(open(os.path.join(REAL_INIT, "meta.json"), encoding="utf-8"))
VAR = os.environ.get("TRN_VARIANT", "t1f_tail_compact")
extra = dict(dict(rope_read="v4", **main5.cfg_extra()), **bench2.VARIANTS[VAR], rope_doc_eos=131072, V=131328, short_v=512)
cfg = bt.make_cfg("small", 1, 0, 1, 16, 0, 2, 1.0, "f32", "block", extra)
lt = np.load(os.path.join(REAL_INIT, "lock_trust.npy"))
p = model.init_params(jax.random.PRNGKey(0), cfg, lt)
items = [(("params",) + k, np.asarray(v)) for k, v in ck.flatten({k: v for k, v in p.items() if k not in ("fish", "fish_moe_router")})]
items += [(("tau",), np.asarray([7.5, 5.0], np.float32))]
INIT = os.path.join(ROOT, "init")
ck.write_local(INIT, items, {"step": 39000, "data_state": {"_n": 39000}, "args": meta["args"], "mix": meta["mix"], "src": "test_small"})
shutil.copy(os.path.join(REAL_INIT, "counts.npy"), INIT); shutil.copy(os.path.join(REAL_INIT, "lock_trust.npy"), INIT)
BASE = [sys.executable, "-m", "trn.train_trn", "--size", "small", "--mesh", "8", "--E", "16", "--init", INIT,
        "--data_root", TOK, "--prep_threads", "4", "--eval_every", "4", "--compare_modes", "1", "--stats_every", "3",
        "--fish_warmup", "4", "--log_every", "1", "--variant", VAR,
        # набір перевірочної сесії (launch_trn2 --job check2)
        "--fish_out_cap", "1.5", "--fish_out_cap_p", "2", "--fish_out_cap_ref", "mid", "--fish_bos_frac", "0.25",
        "--opt_lr_mul", "fish.:0.25,final.:0.25", "--opt_gear_cap", "fish.up:0.25,fish.norm:0.25", "--eval_eos", "1",
        "--rollback", "0", "--mix_ctx", "1"] + (["--ptr_copy", "1"] if os.environ.get("TRN_PTR") == "1" else []) + (["--ptr_gate_learn", "1"] if os.environ.get("TRN_PGL") == "1" else []) + os.environ.get("TRN_ARGS", "").split()   # напр. TRN_ARGS="--fast_all 1"
env = dict(os.environ, PYTHONIOENCODING="utf-8", TMP=os.path.join(ROOT, "tmp"), TEMP=os.path.join(ROOT, "tmp"),
           JAX_COMPILATION_CACHE_DIR=os.environ.get("TEST_TRAIN_TRN_JAX_CACHE", "D:/ai/memarch/_tmp/jax_cache_test"))
os.makedirs(env["TMP"], exist_ok=True)


def run(name, store, extra, kill_when=None):
    log = os.path.join(ROOT, name + ".jsonl")
    cmd = BASE + ["--store", os.path.join(ROOT, store), "--work", os.path.join(ROOT, "work_" + name),
                  "--shm", os.path.join(ROOT, "shm_" + name), "--log", log] + extra
    t0 = time.time()
    pr = subprocess.Popen(cmd, cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))), env=env,
                          stdout=subprocess.DEVNULL, stderr=open(os.path.join(ROOT, name + ".err"), "w"))
    while pr.poll() is None:
        time.sleep(0.5)
        if kill_when and kill_when(log):
            pr.kill(); pr.wait()
            print(f"  {name}: процес ВБИТО (як смерть spot) через {time.time() - t0:.0f} с")
            break
    ev = [json.loads(l) for l in open(log, encoding="utf-8")] if os.path.exists(log) else []
    res = [e for e in ev if e["ev"] == "RESULT"]
    print(f"  {name}: код {pr.returncode}, {time.time() - t0:.0f} с, RESULT {res[-1] if res else '—'}")
    if pr.returncode not in (0, None) and not kill_when:
        print(open(os.path.join(ROOT, name + ".err"), encoding="utf-8", errors="replace").read()[-3000:])
    return ev


losses = lambda ev: {e["i"]: e["loss"] for e in ev if e["ev"] == "step"}
PART = sys.argv[1] if len(sys.argv) > 1 else "ABC"
if PART == "NEWSRC":                  # 20.11: старий чекпойнт (без 'order') + нові джерела + файл ваг + список старих шардів
    NR = "D:/ai/memarch/_tmp/test_newsrc"
    BASE[BASE.index("--data_root") + 1] = NR + "/tok"
    evA = run("NA", "store_ns", ["--max_steps", "5", "--ckpt_every_s", "1e9"])
    import glob as _g
    mp = sorted(_g.glob(os.path.join(ROOT, "store_ns", "step_*", "meta.json")))[-1]
    m = json.load(open(mp, encoding="utf-8"))
    def _strip(x):
        if isinstance(x, dict):
            return {k: _strip(v) for k, v in x.items() if k not in ("order", "n_new")}
        if isinstance(x, list):
            return [_strip(v) for v in x]
        return x
    m["data_state"] = _strip(m["data_state"])
    json.dump(m, open(mp, "w", encoding="utf-8"))
    evB = run("NB", "store_ns", ["--max_steps", "4", "--ckpt_every_s", "1e9", "--mix_file", NR + "/mix.json",
                                  "--old_shards", NR + "/old.json"])
    okB = any(e["ev"] == "RESULT" for e in evB) and not any(e["ev"] == "RESULT" and "помил" in str(e) for e in evB)
    mixes = [e for e in evB if e["ev"] == "data"]
    print("NB data:", mixes[-1] if mixes else None)
    print("OK NEWSRC" if okB else "FAIL NEWSRC")
    sys.exit(0)
if PART == "PERF":                    # 22.11: діагностика часу кроку (--perf_diag): обидва набори в одному процесі
    ev = run("PERF", "store_perf", ["--perf_diag", "3", "--perf_iso_reps", "2", "--eval_every", "0", "--ckpt_every_s", "1e9",
                                    "--ls_cache_s", "300", "--perf_inspect_dir", os.path.join(ROOT, "inspect")])
    kinds = {e["ev"] for e in ev}
    need = {"perf_env", "perf_mem", "perf_async", "perf_async_stats", "perf_sync", "perf_sync_nosplit", "perf_hostprof",
            "perf_iso", "perf_cache", "perf_nki", "perf_inspect", "perf_summary", "perf_done", "RESULT", "startup"}
    miss = need - kinds
    sm = {e["set"]: e for e in ev if e["ev"] == "perf_summary"}
    print("  відсутні події:", miss or "—", "; набори:", list(sm))
    for k, s_ in sm.items():
        print(f"  [{k}] async_wall {s_['async_wall_ms_med']} sync_sum {s_['sync_sum_ms_med']} iso_w {s_['iso_sum_weighted_ms']} s={s_['s']}")
        print("     sync_by_prog:", {kk: v["med"] for kk, v in s_["sync_by_prog"].items()})
    print("  startup:", [(e["stage"], e["s"]) for e in ev if e["ev"] == "startup"])
    print("  compile_all:", [e.get("wall_s") for e in ev if e["ev"] == "compile_all"], [e for e in ev if e["ev"] == "perf_nofast_compile_err"])
    print("  inspect:", [e for e in ev if e["ev"] == "perf_inspect"])
    print("  nofast cfg:", [e for e in ev if e["ev"] == "perf_nofast_cfg"])
    bad_iso = [(e["set"], e["prog"]) for e in ev if e["ev"] == "perf_iso" and "exc" in e]
    print("  iso з помилкою:", bad_iso or "—")
    want_sets = 2 if "--fast_all 1" in " ".join(BASE) else 1
    print("PERF", "OK" if not miss and not bad_iso and len(sm) == want_sets else "FAIL")
    sys.exit(0)
if PART == "D":
    shutil.rmtree(ROOT + "_d", ignore_errors=True)
if PART == "ABC":
  evA = run("A", "store_ab", ["--max_steps", "5", "--ckpt_every_s", "1e9"])
  evB = run("B", "store_ab", ["--max_steps", "3", "--ckpt_every_s", "1e9"])
  evC = run("C", "store_c", ["--max_steps", "8", "--ckpt_every_s", "1e9"])
  la, lb, lc = losses(evA), losses(evB), losses(evC)
  assert all(v > 0 for v in list(la.values()) + list(lc.values())), "втрата кроку 0 — не та (сесії 11–12 на neuron)"
  hostl = [(e["loss"], e["loss_host"]) for e in evC if e["ev"] == "step" and "loss_host" in e]
  print("C: loss пристрій/хост на кроках зі статистиками:", hostl[:4])
  assert hostl and all(abs(x - y) < 1e-4 * abs(y) for x, y in hostl)
  print("A:", la); print("B:", lb); print("C:", {k: v for k, v in lc.items() if k in lb})
  rs = [e for e in evB if e["ev"] == "resume"]
  ra = [e for e in evA if e["ev"] == "RESULT"]
  assert rs and ra and rs[0]["step"] == ra[-1]["step"], (rs, ra)
  d = max(abs(lb[k] - lc[k]) for k in lb)
  print(f"resume: B з кроку {rs[0]['step']}, max|Δloss| B проти C = {d:.2e}")
  assert d < 1e-4, d
  ev_ = [e for e in evC if e["ev"] == "eval"]
  print("eval C:", {k: v for k, v in ev_[-1].items() if k.endswith(("fish_gain", "first128_gain")) or k in ("step", "capr", "mix_u_norm")})
  assert all(k in ev_[-1] for k in ("mix_fish_gain", "code_fish_gain", "uk_fish_gain", "eos_fish_gain", "eos_first128_gain")), ev_[-1].keys()
  assert ev_[-1]["capr"][0] > 0, "межа фішок не оновлюється"
  rsB = [e for e in evB if e["ev"] == "resume"][0]
  print("resume B: capr", rsB.get("capr"), "|mix_u|", rsB.get("mix_u_norm"))
  ck_ = [e for e in evC if e["ev"] == "ckpt"]
  print("ckpt C:", ck_[-1] if ck_ else "—")
  print("syn кроків у C:", sum(1 for e in evC if e["ev"] == "step" and e.get("syn")), "з", len(lc))
  print("OK ABC")
  sys.exit(0)
if PART == "UNF":
  # 25.11 --unfreeze_trunk: U1 заморожений 4 кроки → U2 розморожування з чекпойнта (2 сухі + передача 0, boost 0.3)
  # 4 кроки → U3 resume ще 3; U4 — безперервно з чекпойнта U1 7 кроків з прапорцем: U3 == U4 (resume точний,
  # у чекпойнті rest + стан Instinct стовбура + розширені таблиці); стовбур рухається лише після сухих кроків
  UF = ["--unfreeze_trunk", "1", "--trunk_dry", "2", "--trunk_fish_boost", "0.3"]
  evU1 = run("U1", "store_u", ["--max_steps", "4", "--ckpt_every_s", "1e9"])
  shutil.copytree(os.path.join(ROOT, "store_u"), os.path.join(ROOT, "store_u4"))
  evU2 = run("U2", "store_u", ["--max_steps", "4", "--ckpt_every_s", "1e9"] + UF)
  evU3 = run("U3", "store_u", ["--max_steps", "3", "--ckpt_every_s", "1e9"] + UF)
  evU4 = run("U4", "store_u4", ["--max_steps", "7", "--ckpt_every_s", "1e9"] + UF)
  l1, l2, l3, l4 = losses(evU1), losses(evU2), losses(evU3), losses(evU4)
  print("U1:", l1); print("U2:", l2); print("U3:", l3); print("U4:", l4)
  uf = [e for e in evU2 if e["ev"] == "unfreeze_trunk"]; uf3 = [e for e in evU3 if e["ev"] == "unfreeze_trunk"]
  print("U2 unfreeze:", uf, "U3:", uf3)
  assert uf and uf[0]["dry"] == 2 and uf3 and uf3[0]["src"] == "resume"
  d = max(abs(l3[k] - l4[k]) for k in l3)
  d2 = max(abs(l2[k] - l4[k]) for k in l2)
  print(f"resume після розморожування: max|Δloss| U3 проти U4 = {d:.2e}; U2 проти U4 = {d2:.2e}")
  assert d < 1e-4 and d2 < 1e-4 and all(np.isfinite(list(l4.values())))
  print("OK UNF")
  sys.exit(0)
if PART == "BAL":
  # 25.11: --fish_bal_lr + --fish_ema + лог експозиції фішок: resume точний (bias, EMA, лічильники — з чекпойнта)
  FL = os.environ.get("BAL_EXTRA", "").split() + ["--fish_bal_lr", "0.01", "--fish_ema", "0.9", "--fish_ema_every", "2", "--fish_ema_eval_every", "0", "--fish_load_every", "4"]
  evA = run("LA", "store_lab", ["--max_steps", "5", "--ckpt_every_s", "1e9"] + FL)
  evB = run("LB", "store_lab", ["--max_steps", "3", "--ckpt_every_s", "1e9"] + FL)
  evC = run("LC", "store_lc", ["--max_steps", "8", "--ckpt_every_s", "1e9"] + FL)
  la, lb, lc = losses(evA), losses(evB), losses(evC)
  d = max(abs(lb[k] - lc[k]) for k in lb)
  bal = [e for e in evB if e["ev"] == "fish_bal"]; ema = [e for e in evB if e["ev"] == "fish_ema"]
  flr = [e for e in evB if e["ev"] == "fish_load_resume"]
  print("A:", la); print("B:", lb); print("C:", {k: v for k, v in lc.items() if k in lb})
  print(f"resume B проти C: max|Δloss| = {d:.2e}; fish_bal {bal}; fish_ema {ema}; fish_load_resume {flr}")
  assert d < 1e-4 and bal and bal[0]["src"] == "ckpt" and ema and ema[0]["src"] == "ckpt" and flr and flr[0]["ok"]
  fl_ = [e for e in evC if e["ev"] == "fish_load"]
  print("fish_load C:", {k: v for k, v in fl_[-1].items() if k != "layers"}, {k: v for k, v in fl_[-1]["layers"][0].items()
                                                                              if k not in ("tok", "kept")})
  assert fl_ and fl_[-1]["exact"] and fl_[-1]["steps"] == 8
  if "--fish_refill" in FL:          # BAL_EXTRA="--fish_refill 4": слова не губляться місткістю
    assert fl_[-1]["layers"][0]["kept_frac"] > 0.97, fl_[-1]["layers"][0]["kept_frac"]
  evl = [e for e in evC if e["ev"] == "eval"][-1]
  evlB = [e for e in evB if e["ev"] == "eval"][-1]
  print("eval C:", {k: v for k, v in evl.items() if "ema" in k or k in ("mix", "step", "fish_bias_absmax")})
  assert all(k in evl for k in ("mix_ema", "mix_ema_fish_gain", "eos_ema", "ema_n_upd", "fish_bias_absmax"))
  assert abs(evl["mix_ema"] - evlB["mix_ema"]) < 1e-4, (evl["mix_ema"], evlB["mix_ema"])
  st_ = [e for e in evC if e["ev"] == "step" and "fish_load" in e]
  print("крок C:", st_[-1]["fish_load"])
  print("OK BAL")
  sys.exit(0)
if PART == "G":
  # сторож: fish_gain (підмінена крива) росте, потім падає два eval поспіль → зупинка, код 3, STOP з питанням
  evG = run("G", "store_g", ["--max_steps", "20", "--ckpt_every_s", "1e9", "--eval_every", "1", "--guard_fall", "1",
                             "--guard_mode", "stop", "--guard_test_seq", "0,0.01,0.02,0.015,0.01,0.03"])
  gd = [e for e in evG if e["ev"] == "guard"]
  res = [e for e in evG if e["ev"] == "RESULT"][-1]
  stop = open(os.path.join(ROOT, "STOP"), encoding="utf-8").read()
  print("G: guard", gd)
  print("   RESULT", res["status"], "кроків", res["steps_run"])
  print("   STOP:", stop)
  assert gd and res["steps_run"] == 4 and "ПИТАННЯ ДО СТЕФАНА" in stop and "падає 2 eval поспіль" in stop
  print("OK G")
  sys.exit(0)
if PART == "X":
  # сценарій сесії check2: старт і чекпойнт на B=1 → відновлення того самого сховища на B=2 (--fish_no_remat --fish_fast_cumsum)
  evX1 = run("X1", "store_x", ["--max_steps", "4", "--ckpt_every_s", "1e9", "--eval_every", "2"])
  evX2 = run("X2", "store_x", ["--max_steps", "3", "--ckpt_every_s", "1e9", "--eval_every", "2", "--B", "2",
                              "--fish_no_remat", "--fish_fast_cumsum", "--until_fish_steps", "6", "--final_ckpt", "0"])
  r1 = [e for e in evX1 if e["ev"] == "RESULT"][-1]
  rs = [e for e in evX2 if e["ev"] == "resume"]
  r2 = [e for e in evX2 if e["ev"] == "RESULT"][-1]
  l2 = losses(evX2)
  ev2 = [e for e in evX2 if e["ev"] == "eval"]
  print("X: B=1 до кроку", r1["step"], "→ B=2 resume", rs[0]["step"] if rs else None, "capr", rs[0].get("capr") if rs else None,
        "; втрати B=2", l2, "; RESULT", r2["status"], "кроків фішок", r2["fish_steps"],
        "; eval eos/mix fish_gain", [(e["eos_fish_gain"], e["mix_fish_gain"]) for e in ev2])
  assert rs and rs[0]["step"] == r1["step"] and all(v > 0 for v in l2.values()) and r2["status"] == "until_fish_steps"
  assert r2["fish_steps"] == 6
  print("OK X")
  sys.exit(0)
if PART == "B2":
  evB2 = run("B2", "store_b2", ["--max_steps", "4", "--ckpt_every_s", "1e9", "--eval_every", "2", "--B", "2",
                               "--fish_no_remat", "--fish_fast_cumsum"])
  cf = [e for e in evB2 if e["ev"] == "config"][-1]
  l2 = losses(evB2)
  print("B2: рядків на ядро", cf["model"]["B"], "row_loop", cf["model"]["row_loop"], "fish_remat", cf["model"]["fish_remat"],
        "токенів/крок", cf["tokens_per_step"], "; втрати", l2)
  assert cf["model"]["B"] == 2 and cf["model"]["row_loop"] and not cf["model"]["fish_remat"] and all(v > 0 for v in l2.values())
  print("OK B2")
  sys.exit(0)
# D) вбивство посеред роботи: після 3-го повного чекпойнта (кожні 10 с) чекаємо 2 с і вбиваємо процес (крок або
#    запис наступного чекпойнта обриваються на півдорозі) → відновлення має взяти останній ПОВНИЙ
_kill = {}
def killer(log):
    if not os.path.exists(log):
        return False
    n_ck = sum(1 for l in open(log, encoding="utf-8") if '"ev": "ckpt"' in l)
    if n_ck >= 3 and "t" not in _kill:
        _kill["t"] = time.time()
    return "t" in _kill and time.time() - _kill["t"] > 2.0
evD = run("D", "store_d", ["--max_steps", "200", "--ckpt_every_s", "10", "--eval_every", "0"], kill_when=killer)
last_d = max([e["i"] for e in evD if e["ev"] == "step"] or [0])
print(f"D: останній крок до вбивства {last_d}, чекпойнтів записано {sum(1 for e in evD if e['ev'] == 'ckpt')}")
steps_d = ck.Store(os.path.join(ROOT, "store_d"), os.path.join(ROOT, "tmpd")).steps()
print("D: повні чекпойнти в сховищі після вбивства:", steps_d)
evD2 = run("D2", "store_d", ["--max_steps", "2", "--ckpt_every_s", "1e9", "--eval_every", "0"])
rs = [e for e in evD2 if e["ev"] == "resume"]
assert rs and rs[0]["step"] == steps_d[-1], (rs, steps_d)
print(f"D2: відновлено з кроку {rs[0]['step']} (останній повний), далі {losses(evD2)}")
print("OK")
