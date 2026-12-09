"""Оцінка пікової пам'яті ядра для neuronx-cc за HLO (без trn2), 18.11 після сесії check2 (trn_1118_1413).

Чому не XLA CPU: його розподіл буферів оновлює dynamic-update-slice НА МІСЦІ й перевикористовує буфери між
ітераціями циклу — для opt_fish (тайлове оновлення Instinct циклом fori_loop з повними p/m у переносі циклу) він
давав ~2–4 ГБ, а neuronx-cc — 48.79 ГБ (NCC_EOOM002). Модель тут (HLO до оптимізацій, тіло shard_map = одне ядро):
  seq  — послідовна жива множина в порядку програми; тимчасові тіла циклу — один раз (neuronx-cc їх перевикористовує:
         трос v5 — цикл 8 ітерацій з тимчасовими (H,Q,T) f32 — скомпілювався за 24 ГБ);
  dus  — КОЖНА ітерація циклу while пише свою копію буфера, який оновлює dynamic-update-slice (перенос циклу:
         тайли p/m Instinct, стек виходів lax.map/scan), і всі копії живі до кінця циклу: ітерацій × байтів DUS;
  io   — входи + виходи програми.
  оцінка neuron = io + 1.55·seq + dus (коефіцієнт 1.55 — з s1.tail B=2 сесії 11: seq 16.3 → trn2 26.62 ГБ; neuronx-cc
  звільняє тимчасові пізніше, ніж порядок програми). Перевірка: opt_fish check2 → 47.8 ГБ (trn2 48.79), opt_fish
  сесії 12 → 5.3 (влізло), решта блоків check2 — 3–7 ГБ (влізли). Межа з запасом — 20 ГБ (24 − ~15%).
Калібрування (--calib у звіті злиття): opt_fish коду check2 — 48.79 ГБ на trn2; той самий блок коду сесії 12 і решта
блоків check2 — влізли; s1.tail B=2 коду сесії 11 — 26.62 ГБ.
Запуск: PYTHONIOENCODING=utf-8 python tests/hlo_mem.py [--root <дерево memarch_trn>] [--B 1,2] [--calib]"""
import re

DT = {"pred": 1, "s8": 1, "u8": 1, "s16": 2, "u16": 2, "f16": 2, "bf16": 2, "s32": 4, "u32": 4, "f32": 4,
      "s64": 8, "u64": 8, "f64": 8}
SHAPE = re.compile(r"\b(" + "|".join(DT) + r")\[([^\]]*)\]")
ALIAS_OPS = ("parameter", "tuple", "get-tuple-element", "bitcast", "reshape", "broadcast", "iota", "constant",
             "after-all", "partition-id", "replica-id")


def _bytes(t):
    n = 0
    for m in SHAPE.finditer(t):
        k = 1
        for x in m.group(2).split(","):
            x = x.strip()
            if x:
                k *= int(x)
        n += k * DT[m.group(1)]
    return n


def parse(hlo):
    comps, cur, lines = {}, None, []
    for ln in hlo.splitlines():
        s = ln.strip()
        if not s or s.startswith("HloModule") or s.startswith("//"):
            continue
        if s.endswith("{") and " = " not in s:
            if cur:
                comps[cur] = lines
            hdr = s[6:] if s.startswith("ENTRY ") else s
            cur, lines = hdr.split("(")[0].split("{")[0].strip().lstrip("%"), []
        elif s == "}":
            if cur:
                comps[cur] = lines
            cur, lines = None, []
        elif cur:
            lines.append(s)
    return comps


def _inst(s):
    root = s.startswith("ROOT ")
    s = s[5:] if root else s
    if " = " not in s:
        return None
    lhs, rhs = s.split(" = ", 1)
    d, i = 0, 0
    while i < len(rhs):
        c = rhs[i]
        if c in "([{":
            d += 1
        elif c in ")]}":
            d -= 1
        elif c == " " and d == 0:
            break
        i += 1
    typ, rest = rhs[:i], rhs[i:].strip()
    op = rest.split("(")[0].strip()
    args = ""
    if "(" in rest:
        j, dp = rest.index("("), 0
        for k in range(j, len(rest)):
            if rest[k] == "(":
                dp += 1
            elif rest[k] == ")":
                dp -= 1
                if dp == 0:
                    args = rest[j + 1:k]
                    attrs = rest[k + 1:]
                    break
        else:
            attrs = ""
    else:
        attrs = ""
    ops = [t.strip().lstrip("%") for t in args.split(",") if t.strip()]
    called = re.findall(r"(?:to_apply|calls|body|condition|branch_computations=\{[^}]*)=?%?([A-Za-z0-9_.\-]+)", attrs)
    body = re.search(r"body=%?([A-Za-z0-9_.\-]+)", attrs)
    cond = re.search(r"condition=%?([A-Za-z0-9_.\-]+)", attrs)
    return dict(name=lhs.strip().lstrip("%"), root=root, op=op, ops=ops, called=called, bytes=_bytes(typ),
                body=body.group(1) if body else None, cond=cond.group(1) if cond else None, raw=s)


def _trips(comps, cond):
    """Кількість ітерацій while: найбільша ціла стала в умові (fori_loop/scan JAX: i < N)."""
    best = 1
    for s in comps.get(cond, []):
        for m in re.finditer(r"s32\[\] constant\((\d+)\)", s):
            best = max(best, int(m.group(1)))
    return best


def analyze(comps, name, memo):
    """→ dict(seq — пік живих виділень у порядку програми (цикли одним тілом), alloc — Σ усіх виділень
    (без повторного використання), unr — пік з розгорнутими циклами без повторного використання між ітераціями)."""
    if name in memo:
        return memo[name]
    ins = [x for x in (_inst(s) for s in comps.get(name, [])) if x]
    last = {}
    for k, x in enumerate(ins):
        for o in x["ops"]:
            last[o] = k
    live, seq, unr, alloc, dus = {}, 0, 0, 0, 0
    dus_body = sum(x["bytes"] for x in ins if x["op"] == "dynamic-update-slice" and x["bytes"] >= 2 ** 20)
    for k, x in enumerate(ins):
        b = x["bytes"]
        is_alloc = x["op"] not in ALIAS_OPS
        extra_seq = extra_unr = 0
        if x["op"] == "while" and x["body"]:
            sub = analyze(comps, x["body"], memo)
            n = _trips(comps, x["cond"])
            extra_seq = sub["seq"]
            extra_unr = sub["alloc"] * n
            alloc += sub["alloc"] * n
            dus += n * sub["dus_body"] + sub["dus"]
        else:
            for c in x["called"]:
                if c in comps:
                    sub = analyze(comps, c, memo)
                    extra_seq = max(extra_seq, sub["seq"])
                    extra_unr = max(extra_unr, sub["unr"])
                    alloc += sub["alloc"]
                    dus += sub["dus"]
        cur = sum(live.values())
        seq = max(seq, cur + extra_seq + (b if is_alloc else 0))
        unr = max(unr, cur + extra_unr + (b if is_alloc else 0))
        if is_alloc and b:
            live[x["name"]] = b
            alloc += b
        for n_ in [n_ for n_ in live if last.get(n_, -1) <= k]:
            del live[n_]
    r = dict(seq=seq, unr=unr, alloc=alloc, n=len(ins), dus=dus, dus_body=dus_body)
    memo[name] = r
    return r


SEQ_K = 1.55          # калібрування: s1.tail B=2 (сесія 11) 26.62 ГБ на trn2
LIMIT = 20.0          # ГБ: 24 ГБ HBM ядра trn2 мінус запас ~15% на похибку оцінки


def estimate(lowered):
    """lowered (jax Lowered) → dict ГБ: io, seq, unr, neuron = io + max(seq, unr), loops [(ітерацій, ГБ переносу)]."""
    hlo = lowered.compiler_ir("hlo").as_hlo_text()
    comps = parse(hlo)
    bodies = [c for c in comps if "manual_computation_body" in c]
    body = max(bodies, key=lambda c: len(comps[c])) if bodies else next(iter(comps))
    ins = [x for x in (_inst(s) for s in comps[body]) if x]
    io = sum(x["bytes"] for x in ins if x["op"] == "parameter") + next((x["bytes"] for x in ins if x["root"]), 0)
    a = analyze(comps, body, {})
    loops = []
    for c, ls in comps.items():
        for s in ls:
            x = _inst(s)
            if x and x["op"] == "while":
                loops.append((_trips(comps, x["cond"]), round(x["bytes"] / 2 ** 30, 2)))
    G = 2 ** 30
    return dict(io=io / G, seq=a["seq"] / G, unr=a["unr"] / G, dus=a["dus"] / G, neuron=(io + SEQ_K * a["seq"] + a["dus"]) / G,
                loops=sorted(set(loops), key=lambda t: -t[0] * t[1])[:4])


if __name__ == "__main__":
    import os, sys, argparse, dataclasses
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap.add_argument("--B", default="1")
    ap.add_argument("--variant", default="t1f_tail_compact")
    ap.add_argument("--only", default="")
    ap.add_argument("--api", default="new", choices=("new", "old"), help="old — сигнатури блоків до злиття 18.11")
    ap.add_argument("--r3", type=int, default=1, help="набір перевірочної сесії (межа, mix_ctx, lr_mul/gear_cap)")
    a = ap.parse_args()
    os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=64"
    sys.path.insert(0, a.root)
    import numpy as np, jax, jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P
    from trn import bench_trn as bt, meshstep as ms, meshstep2 as ms2, main5, bench2
    W, E = 64, 128
    mesh = ms.make_mesh(jax.devices()[:W])
    S, R = NamedSharding(mesh, P("x")), NamedSharding(mesh, P())
    SD = jax.ShapeDtypeStruct
    sd = lambda shape, dt, sh: SD(tuple(shape), jnp.dtype(dt), sharding=sh)
    with_sh = lambda tree, sh: jax.tree_util.tree_map(lambda s: sd(s.shape, s.dtype, sh), tree)
    rows = []
    for B in [int(b) for b in a.B.split(",")]:
        extra = dict(dict(rope_read="v4", **main5.cfg_extra()), **bench2.VARIANTS[a.variant], rope_doc_eos=131072)
        icfg = main5.icfg("bf16")
        if a.api == "new" and a.r3:
            extra.update(fish_out_cap=1.5, fish_out_cap_p=2.0, fish_out_cap_ref="mid", mix_ctx=True, row_loop=B > 1)
            if B > 1:
                extra.update(fish_remat=False, fish_fast_cumsum=True)
            icfg = dataclasses.replace(icfg, lr_mul=(("fish.", 0.25), ("final.", 0.25)),
                                       gear_cap=(("fish.up", 0.25), ("fish.norm", 0.25)))
        cfg = bt.make_cfg("full", B, 0, 1, E, 0, 2, 1.0, "bf16", "block", extra)
        consts, lt = bt.make_consts(cfg)
        T, d, HF, N = cfg.T, cfg.d, cfg.fish_hf, W * B
        rest = with_sh(bt.trunk_shapes(cfg, lt), R)
        layer = {"down": sd((E, HF, d), jnp.bfloat16, S), "norm": sd((E, d), jnp.bfloat16, S), "up": sd((E, d, HF), jnp.bfloat16, S)}
        router = sd((d, E), jnp.bfloat16, R)
        tau = sd((2,), jnp.float32, R)
        xy = sd((N, T + 1), jnp.int32, S)
        prep = dict(cand=sd((N, T, 3), jnp.int32, S), on=sd((N, T, 3), jnp.bool_, S), bk=sd((N, T), jnp.int32, S),
                    src=sd((N, T, 3), jnp.int32, S), rem=sd((N, T), jnp.int8, S), rem_y=sd((N, T), jnp.int32, S))
        st = ms2.make_train_step2(cfg, consts, mesh, icfg)
        bl, op = st.block, st.opt
        tr = jax.eval_shape(bl.trunk, rest, xy, prep, tau)
        h = sd(tr[0].shape, tr[0].dtype, S)
        c1, g, rtn, tvec = sd(tr[1].shape, tr[1].dtype, S), sd(tr[2].shape, tr[2].dtype, S), sd(tr[3].shape, tr[3].dtype, R), sd(tr[4].shape, tr[4].dtype, S)
        new = a.api == "new"
        capr = [sd((1,), jnp.float32, R)]
        mu = sd((d,), jnp.bfloat16, R)
        fx = (capr[0],) if new else ()
        tx = (mu,) if new else ()
        small = with_sh({k: SD(np.asarray(x).shape, np.asarray(x).dtype) for k, x in op.so.init_small().items()}, R)
        sc = sd((2,), jnp.float32, R)
        mi = jax.eval_shape(op.init_fish, layer)
        mm, cs = with_sh(mi[0], S), with_sh(mi[1], S)
        i32 = sd((), jnp.int32, R)
        fo = jax.eval_shape(bl.fish, layer, router, h, xy, *fx)
        res = tuple(sd(s.shape, s.dtype, S) for s in fo[3])
        jobs = {"opt_fish": (op.upd_fish, (layer, layer, mm, cs, small, sc, i32)),
                "trunk_h": (bl.trunk_h, (rest, xy, prep, tau)) if hasattr(bl, "trunk_h") else None,
                "trunk": (bl.trunk, (rest, xy, prep, tau)),
                "tail": (bl.tail, (rest, h, c1, g, tau, rtn, xy, prep) + tx),
                "fish_fwd": (bl.fish, (layer, router, h, xy) + fx),
                "fish_bwd": (bl.fish_bwd, (layer, router, h, xy, h, res))}
        if getattr(bl, "tail_compact", None) is not None:
            jobs["tail_compact"] = (bl.tail_compact, (rest, h, c1, g, tau, rtn, xy, prep) + tx)
        for k, v in jobs.items():
            if v is None or (a.only and k not in a.only.split(",")):
                continue
            e = estimate(v[0].lower(*v[1]))
            rows.append((B, k, e))
            print(f"B{B} {k:13s} io {e['io']:5.2f} | seq {e['seq']:6.2f} | dus {e['dus']:6.2f} | оцінка neuron {e['neuron']:6.2f} ГБ"
                  f"{'  ← > ' + str(LIMIT) + ' ГБ' if e['neuron'] > LIMIT else ''} | цикли (ітерацій, ГБ переносу) {e['loops']}", flush=True)
