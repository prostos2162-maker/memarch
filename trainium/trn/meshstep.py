"""Крок на ВСІХ ядрах: слова на кожному ядрі (свій батч), фішки розкладені по ядрах, слова їдуть до фішок.

Кожен блок — одна скомпільована програма shard_map над сіткою з W ядер (один виклик з хоста на всі ядра; у сесії 3
psum/all_gather під shard_map на trn2 працювали). Блоки:

  trunk      стовбур на своїх словах (ваги стовбура — копія на кожному ядрі; заморожені → синхронізація не потрібна);
             поріг якорів троса — спільний (pmean квантиля), як у dist.py
  fish       один MoE-шар: роутер на своїх словах → all_to_all: слова кожної фішки їдуть на ядро, де живуть її ваги →
             там фішка рахує слова З УСІХ ядер одним множенням → all_to_all назад → збирання в потік
  tail       final + norm + CE + втрата на своїх словах; втрата = середнє по ядрах
  fish_bwd   VJP шару (той самий обмін у зворотний бік): градієнт фішки одразу повний (слова всіх ядер), на її ядрі
  opt_fish   Instinct фішок на їхніх ядрах (блок із opt_split, номер тензора — з номера ядра); роутер — копія на
             кожному ядрі, його градієнт — psum

Розкладка: у шарі E фішок, E кратне W; ядро c тримає фішки c·El … c·El+El−1 (El = E/W) — ваги, інерцію m і cs.
110 фішок на 64 ядра не діляться → для 64 ядер береться 128 фішок (2 на ядро, 12.75B) — див. звіт.
Місткість (cap) і баланс навантаження (aux) рахуються НА ЯДРО (на свій батч), як у dist.py на TPU.

Математика: tests/test_meshstep.py — проти model.train_loss (ті самі дані на всіх ядрах → рівно моноліт; різні дані
→ середнє монолітів по ядрах)."""
import dataclasses
import time

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from memarch_jax import model, moe, instinct
from . import fishsplit as fsp
from . import opt_split as osp
from .rollback import Rollback

try:
    from jax import shard_map as _shard_map          # jax ≥ 0.8
except ImportError:                                  # старіші
    from jax.experimental.shard_map import shard_map as _shard_map

F32 = jnp.float32
AX = "x"
FKEYS = ("down", "norm", "up")


def smap(f, mesh, in_specs, out_specs):
    try:
        return _shard_map(f, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False)
    except TypeError:
        return _shard_map(f, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_rep=False)


class _QDist:
    """Лише спільний поріг якорів: квантиль здивування усереднюється по ядрах (dist.quantile_hook на TPU)."""
    vocab = None
    exchange = moe.IDENTITY
    quantile_hook = staticmethod(lambda q: lax.pmean(q, AX))


def make_mesh(devices):
    return Mesh(np.array(devices), (AX,))


def put(tree, mesh, spec):
    return jax.device_put(tree, NamedSharding(mesh, spec))


@dataclasses.dataclass
class Timing:
    trunk: float = 0.0
    fish_fwd: float = 0.0
    tail: float = 0.0
    fish_bwd: float = 0.0

    def asdict(self):
        return dataclasses.asdict(self)


class MeshStep:
    def __init__(self, cfg, consts, mesh, jit=jax.jit, on_phase=None):
        assert getattr(cfg, "fish_moe", 0) > 0
        self.cfg, self.consts, self.mesh = cfg, consts, mesh
        self.W = W = mesh.devices.size
        self.M = int(cfg.fish_moe)
        self.E = E = cfg.fish_n // self.M
        assert E % W == 0, f"фішок у шарі ({E}) має бути кратно ядрам ({W})"
        self.El = El = E // W
        self.on_phase = on_phase
        self._seen = set()
        cfg_, consts_ = cfg, consts
        cdt = cfg.cdt
        S, R = P(AX), P()

        # ---- стовбур (свої слова; спільний поріг якорів)
        def trunk_local(rest, x, prep, tau):
            ts = model.forward_trunk(rest, consts_, x, prep, tau, cfg_, True, False, _QDist)
            sit = lax.pmean(rest["emb"][x].astype(F32).mean((0, 1)), AX)
            stats = {k: lax.pmean(jnp.asarray(v, F32), AX) for k, v in ts["stats"].items()}
            rtn = lax.pmean(ts["rope_tau_new"], AX)
            return ts["h"], ts["lh"], ts["c1"], ts["g"], rtn, stats, sit
        self.trunk = jit(smap(trunk_local, mesh, (R, S, S, R), (S, S, S, S, R, R, R)))

        # ---- шар фішок: роутер → слова до фішок → фішки → назад → збирання
        N_loc = cfg.B * cfg.T

        def fish_local(fl, w, h, x):
            xg, gw, tok, aux, load = fsp.route_stacked(w, h, x, cfg_)   # (E,cap,d), (E,cap), (E,cap)
            # all_to_all: вісь фішок ділиться на W шматків по El → шматок c їде на ядро c (там ці фішки живуть);
            # отримане від усіх ядер складається по осі слів: (El, W·cap, d)
            xl = lax.all_to_all(xg, AX, 0, 1, tiled=True)
            gl = lax.all_to_all(gw, AX, 0, 1, tiled=True)
            ys = [fsp.apply(fl["norm"][j], fl["up"][j], fl["down"][j], xl[j], gl[j], cdt) for j in range(El)]
            yl = jnp.stack(ys)                                    # (El, W·cap, d) f32
            yb = lax.all_to_all(yl, AX, 1, 0, tiled=True)         # назад: (E, cap, d) на ядрі слів
            h2 = fsp.combine_stacked(h, tok, yb)
            # xl, gl, tok — залишки для зворотного проходу (сесія 8: fish_bwd перераховував увесь шар уперед)
            return h2, lax.pmean(aux, AX), lax.pmean(load, AX), (xl, gl, tok)
        self.fish = jit(smap(fish_local, mesh, (S, R, S, S), (S, R, R, (S, S, S))))

        def fish_bwd_local(fl, w, h, x, dh, daux, res):
            """Зворотний прохід шару вручну, тими самими розрізами, без перерахунку обміну й збирання:
            збирання → (слова до фішок) → VJP кожної фішки на її ядрі → (назад) → VJP роутера на ядрі слів."""
            xl, gl, tok = res
            d_ = dh.shape[-1]
            dyb = dh.astype(F32).reshape(N_loc, d_)[tok.reshape(-1)].reshape(tok.shape + (d_,))   # (E,cap,d)
            dyl = lax.all_to_all(dyb, AX, 0, 1, tiled=True)                                    # (El, W·cap, d)
            gfs, dxs, dgs = [], [], []
            for j in range(El):
                fj = {k: fl[k][j] for k in FKEYS}
                _, vjp = jax.vjp(lambda f_, xg_, gw_: fsp.apply(f_["norm"], f_["up"], f_["down"], xg_, gw_, cdt),
                                 fj, xl[j], gl[j])
                gf, dx, dg = vjp(dyl[j])
                gfs.append(gf); dxs.append(dx); dgs.append(dg)
            g_fl = {k: jnp.stack([g[k] for g in gfs]) for k in FKEYS}
            dxg = lax.all_to_all(jnp.stack(dxs), AX, 1, 0, tiled=True)                         # (E,cap,d) на ядрі слів
            dgw = lax.all_to_all(jnp.stack(dgs), AX, 1, 0, tiled=True)                         # (E,cap)

            def rt(w_, h_):
                r = fsp.route_stacked(w_, h_, x, cfg_)
                return r[0], r[1], r[3]
            _, vjp = jax.vjp(rt, w, h)
            # aux шару = середнє по ядрах → на локальний aux припадає daux / W
            g_w, dh_r = vjp((dxg, dgw, daux / W))
            return g_fl, lax.psum(g_w, AX), dh + dh_r.astype(dh.dtype)
        self.fish_bwd = jit(smap(fish_bwd_local, mesh, (S, R, S, S, S, R, (S, S, S)), (S, R, S)))

        # ---- хвіст: втрата = середнє по ядрах; градієнт по (h після фішок, aux)
        def tail_local(rest, h, aux, lh, c1, g, tau, rtn, xy, prep):
            ts = dict(h=h, lh=lh, c1=c1, g=g, tau=tau[0], rope_tau_new=rtn, rope_qtau_new=None, h_a=None, s_=None,
                      stats={}, snaps=None, _fish_done=(h, aux))
            terms, total, tau_new, stats = model.loss_terms(rest, consts_, xy, prep, tau, cfg_, True, False, None, _ts=ts)
            pm = lambda t: {k: lax.pmean(jnp.asarray(v, F32), AX) for k, v in t.items()}
            return lax.pmean(total, AX), (lax.pmean(tau_new, AX), pm(terms), pm(stats))
        tail_sm = smap(tail_local, mesh, (R, S, R, S, S, S, R, R, S, S), (R, (R, R, R)))

        def tail(rest, h, auxs, lh, c1, g, tau, rtn, xy, prep):
            aux = sum(auxs[1:], auxs[0])
            (loss, auxo), (dh, daux) = jax.value_and_grad(
                lambda h_, a_: tail_sm(rest, h_, a_, lh, c1, g, tau, rtn, xy, prep), argnums=(0, 1), has_aux=True)(h, aux)
            return loss, auxo, dh, daux
        self.tail = jit(tail)

        # ---- норми градієнтів по кожній фішці (на її ядрі) — урок №9
        def gn_local(gf):
            return jnp.stack([jnp.sqrt(jnp.sum(jnp.square(gf[k].astype(F32)), axis=tuple(range(1, gf[k].ndim))))
                              for k in FKEYS], 1)                 # (El, 3)
        self.gnorm = jit(smap(gn_local, mesh, (S,), S))

        # ---- оцінка без градієнта (fish_gain)
        def ev_trunk(rest, x, prep, tau):
            ts = model.forward_trunk(rest, consts_, x, prep, tau, cfg_, False, False, None)
            return ts["h"], ts["lh"], ts["c1"], ts["g"]

        def ev_tail(rest, h, lh, c1, g, tau, xy, prep):
            ts = dict(h=h, lh=lh, c1=c1, g=g, tau=tau[0], rope_tau_new=tau[1], rope_qtau_new=None, h_a=None, s_=None,
                      stats={}, snaps=None, _fish_done=(h, jnp.zeros((), F32)))
            return lax.pmean(model.loss_terms(rest, consts_, xy, prep, tau, cfg_, False, False, None, _ts=ts)[1], AX)
        self._ev_trunk = jit(smap(ev_trunk, mesh, (R, S, S, R), (S, S, S, S)))
        self._ev_tail = jit(smap(ev_tail, mesh, (R, S, S, S, S, R, S, S), R))

    # ------------------------------------------------------------------------------------------------------------
    def loss_and_grads(self, rest, layers, routers, xy, prep, tau, timing=False):
        """xy (W·B, T+1) і prep — розкладені по ядрах; rest/routers/tau — копії; layers[m] = {down,norm,up} зі стеком
        (E,…) по ядрах. → loss, (tau_new, terms, stats), grads={"layers", "routers"}, situation, Timing|None."""
        x = self._x(xy)
        tm = Timing() if timing else None

        def tick(field, t0, val):
            if tm is not None:
                jax.block_until_ready(val)
                dt = time.perf_counter() - t0
                setattr(tm, field, getattr(tm, field) + dt)
                if self.on_phase is not None:
                    self.on_phase(field, dt, field not in self._seen)
                self._seen.add(field)

        t0 = time.perf_counter()
        h, lh, c1, g, rtn, st_tr, sit = self.trunk(rest, x, prep, tau)
        tick("trunk", t0, h)
        t0 = time.perf_counter()
        hs, auxs, loads, ress = [], [], [], []
        for m in range(self.M):
            hs.append(h)
            h, a, ld, res = self.fish(layers[m], routers[m], h, x)
            auxs.append(a)
            loads.append(ld)
            ress.append(res)
        tick("fish_fwd", t0, h)
        t0 = time.perf_counter()
        loss, (tau_new, terms, stats), dh, daux = self.tail(rest, h, tuple(auxs), lh, c1, g, tau, rtn, xy, prep)
        tick("tail", t0, dh)
        t0 = time.perf_counter()
        gl, gr = [None] * self.M, [None] * self.M
        for m in reversed(range(self.M)):
            gl[m], gr[m], dh = self.fish_bwd(layers[m], routers[m], hs[m], x, dh, daux, ress[m])
        tick("fish_bwd", t0, (dh, gl))
        stats = dict(st_tr, **stats)
        ld = np.stack([np.asarray(l, np.float32) for l in loads])
        stats["fish_load_max"] = float(ld.max() * ld.shape[1])
        stats["fish_load_min"] = float(ld.min() * ld.shape[1])
        return loss, (tau_new, terms, stats), dict(layers=gl, routers=gr), sit, tm

    def _x(self, xy):
        if not hasattr(self, "_xcut"):
            self._xcut = jax.jit(smap(lambda a: a[:, :-1], self.mesh, (P(AX),), P(AX)))
        return self._xcut(xy)

    def eval_loss(self, rest, layers, routers, xy, prep, tau, fish=True):
        x = self._x(xy)
        h, lh, c1, g = self._ev_trunk(rest, x, prep, tau)
        if fish:
            for m in range(self.M):
                h = self.fish(layers[m], routers[m], h, x)[0]
        return self._ev_tail(rest, h, lh, c1, g, tau, xy, prep)


# ---------------------------------------------------------------------------------------------------------------- Instinct
class MeshOpt:
    """Instinct на сітці: фішки оновлюються на своїх ядрах блоком opt_split (кожна фішка — окрема вага Instinct),
    роутер — копія на всіх ядрах. Таблиці стану (rel, gain, …) — малі, на хості."""

    def __init__(self, cfg, mesh, icfg, jit=jax.jit):
        self.mesh, self.icfg = mesh, icfg
        W = mesh.devices.size
        self.M = M = int(cfg.fish_moe)
        self.E = E = cfg.fish_n // M
        self.El = El = E // W
        self.NF = NF = M * E
        d, HF, dt = cfg.d, cfg.fish_hf, cfg.cdt
        SD = jax.ShapeDtypeStruct
        fish1 = {"down": SD((HF, d), dt), "norm": SD((d,), dt), "up": SD((d, HF), dt)}
        self.so = so = osp.SplitOpt(fish1, SD((d, E), dt), NF, M, d, icfg, jit=lambda f: f)
        qf, qr = so.seed_offsets(None, None)
        self.qf, self.qr = qf, qr
        S, R = P(AX), P()
        spec_f, icfg_ = so.spec_f, icfg

        def init_local(fl):
            ms, css = [], []
            for j in range(El):
                st = instinct.init({"fish": {k: fl[k][j] for k in FKEYS}}, d, icfg_, spec_f)
                ms.append(st["m"])
                css.append(st["cs"])
            stack = lambda ts: {k: jnp.stack([t[k] for t in ts]) for k in ts[0]}
            return stack(ms), stack(css)
        self.init_fish = jit(smap(init_local, mesh, (S,), (S, S)))

        def upd_local(fl, gf, m, cs, small, base, lr):
            c = lax.axis_index(AX).astype(jnp.int32)
            out_p, out_m, out_c, rels, dss = [], [], [], [], []
            for j in range(El):
                f = base + c * El + j                              # номер фішки в моделі (ядро-старший порядок)
                pj = {k: fl[k][j] for k in FKEYS}
                gj = {k: gf[k][j] for k in FKEYS}
                mj = {k: m[k][j] for k in m}
                cj = {k: cs[k][j] for k in cs}
                p2, m2, c2, parts, ds = so.fish(pj, gj, mj, cj, small, 3 * f, qf * f, lr)
                out_p.append(p2); out_m.append(m2); out_c.append(c2); rels.append(parts); dss.append(ds)
            stack = lambda ts: {k: jnp.stack([t[k] for t in ts]) for k in ts[0]}
            # рядки таблиць стану: остання вісь (3 тензори фішки) → перша, щоб розкладка по ядрах склеїла їх у (3·E, …)
            parts = {k: jnp.concatenate([jnp.moveaxis(r[k], -1, 0) for r in rels], 0) for k in rels[0]}
            return stack(out_p), stack(out_m), stack(out_c), parts, jnp.stack(dss)
        self.upd_fish = jit(smap(upd_local, mesh, (S, S, S, S, R, R, R), (S, S, S, S, S)))
        self.upd_router = jit(smap(lambda p, g, m, cs, small, i_off, s_off, lr: so.router(p, g, m, cs, small, i_off, s_off, lr),
                                   mesh, (R,) * 8, (R,) * 5))
        self.init_router = jit(smap(lambda p: (lambda s: (s["m"], s["cs"]))(instinct.init({"fish_moe_router": p["w"]}, d, icfg_, so.spec_r)),
                                    mesh, (R,), (R, R)))
        self.prep = jax.jit(so.prep)
        self.fin = jax.jit(so.fin)

    def init_state(self, layers, routers):
        return {"small": self.so.init_small(), "fish": [self.init_fish(fl) for fl in layers],
                "router": [self.init_router({"w": w}) for w in routers]}

    def step(self, layers, routers, grads, ost, loss, sit, lr, card=0):
        """→ нові layers, routers, стан. loss/sit/lr — скаляри (numpy або масиви); card — вид кроку (картка)."""
        M, E, NF, qf, qr = self.M, self.E, self.NF, self.qf, self.qr
        small = self.prep(ost["small"], np.asarray(loss, np.float32), np.asarray(sit, np.float32), lr, np.int32(card))
        small = {k: np.asarray(v) for k, v in small.items()}
        new_l, new_fs, new_r, new_rs, parts = [], [], [], [], []
        for m in range(M):
            mm, cs = ost["fish"][m]
            p2, m2, c2, pr, ds = self.upd_fish(layers[m], grads["layers"][m], mm, cs, small, np.int32(m * E), lr)
            new_l.append(p2)
            new_fs.append((m2, c2))
            parts.append((3 * m * E, pr, ds, True))
        for m in range(M):
            mm, cs = ost["router"][m]
            p2, m2, c2, pr, ds = self.upd_router({"w": routers[m]}, {"w": grads["routers"][m]}, mm, cs, small,
                                                 np.int32(osp.router_off(NF, m)), np.int32(NF * qf + m * qr), lr)
            new_r.append(p2["w"])
            new_rs.append((m2, c2))
            parts.append((osp.router_off(NF, m), pr, ds, False))
        # тут чекаємо всі ядра: рядки таблиць їдуть на хост (фішки — з віссю тензорів попереду, див. upd_local)
        plist = [(off, ({k: np.moveaxis(np.asarray(v), 0, -1) for k, v in pr.items()} if lead else pr), ds)
                 for off, pr, ds, lead in parts]
        small = self.so.merge(small, plist)
        small = {k: np.asarray(v) for k, v in self.fin(small).items()}
        return new_l, new_r, {"small": small, "fish": new_fs, "router": new_rs}


def make_train_step(cfg, consts, mesh, icfg, jit=jax.jit, timing=True, grad_norms=True, on_phase=None, rollback=False):
    """train_step(state, batch) → (state, metrics). state: rest, layers, routers, opt, tau, step."""
    block = MeshStep(cfg, consts, mesh, jit=jit, on_phase=on_phase)
    opt = MeshOpt(cfg, mesh, icfg, jit=jit)
    seen = set()

    def init_opt(layers, routers):
        return opt.init_state(layers, routers)

    rb = Rollback(icfg, getattr(icfg, "cards", 1)) if rollback else None

    def train_step(state, batch):
        t_all = time.perf_counter()
        was_rep = False
        if rb is not None:
            batch, was_rep = rb.pick_batch(batch)
        card = int(batch.get("card", 0))
        loss, (tau_new, terms, stats), grads, sit, tm = block.loss_and_grads(
            state["rest"], state["layers"], state["routers"], batch["xy"], batch["prep"], state["tau"], timing=timing)
        metrics = {"loss": loss, "terms": terms, "stats": stats}
        if grad_norms:
            metrics["gnorm_fish"] = [block.gnorm(g) for g in grads["layers"]]      # (E,3): down, norm, up
        t0 = time.perf_counter()
        new_l, new_r, ost = opt.step(state["layers"], state["routers"], grads, state["opt"], loss, sit, batch["lr"], card)
        if timing:
            jax.block_until_ready((new_l, new_r))
        t_opt = time.perf_counter() - t0
        if on_phase is not None:
            on_phase("opt", t_opt, "opt" not in seen)
            seen.add("opt")
        out = dict(state, layers=new_l, routers=new_r, opt=ost, tau=tau_new, step=state["step"] + 1)
        if rb is not None:
            out, hit = rb.after(state, out, batch, float(loss), card, state["step"], was_rep)
            metrics["rollback"] = {"hit": hit, "repeat": was_rep, "hits": rb.n_hits}
        if tm is not None:
            metrics["phase_s"] = dict(tm.asdict(), opt=t_opt, total=time.perf_counter() - t_all)
        return out, metrics

    def warmup(state, batch, parallel=True, emit=None):
        """Перша компіляція ВСІХ блоків кроку одночасно (вимога: ≤10 хв). Кожен блок викликається у своєму потоці на
        масивах потрібної форми й розкладки (ті самі jit-функції й типи аргументів, що в кроці → далі крок бере
        готове). neuronx-cc — окремий процес на кожну компіляцію, тож потоки справді паралельні. Результати викликів
        відкидаються (стан не змінюється). → {блок: секунд}, стінний час."""
        import threading
        S_, R_ = P(AX), P()
        cfg_ = cfg
        W, B_, T_ = block.W, cfg.B, cfg.T
        N = W * B_
        z = lambda shape, dt: put(np.zeros(shape, dt), mesh, S_)
        cd = np.dtype(jax.dtypes.bfloat16) if cfg.dtype == "bf16" else np.float32
        h0, c10, g0_ = z((N, T_, cfg.d), cd), z((N, T_), np.int32), z((N, T_), cd)
        aux0 = put(np.zeros((), np.float32), mesh, R_)
        rtn0 = put(np.asarray(cfg.rope_tau0, np.float32), mesh, R_)
        rest, layers, routers, tau = state["rest"], state["layers"], state["routers"], state["tau"]
        xy, prep = batch["xy"], batch["prep"]
        x = block._x(xy)
        jax.block_until_ready(x)
        small = {k: np.asarray(v) for k, v in state["opt"]["small"].items()}
        lr = batch["lr"]
        jobs = {
            "trunk": lambda: block.trunk(rest, x, prep, tau),
            "fish_fwd": lambda: block.fish(layers[0], routers[0], h0, x),
            "tail": lambda: block.tail(rest, h0, (aux0,) * block.M, h0, c10, g0_, tau, rtn0, xy, prep),
            "fish_bwd": lambda: block.fish_bwd(layers[0], routers[0], h0, x, h0, aux0, block.fish(layers[0], routers[0], h0, x)[3]),
            "opt_fish": lambda: opt.upd_fish(layers[0], layers[0], *state["opt"]["fish"][0], small, np.int32(0), lr),
            "opt_router": lambda: opt.upd_router({"w": routers[0]}, {"w": routers[0]}, *state["opt"]["router"][0], small,
                                                 np.int32(osp.router_off(opt.NF, 0)), np.int32(0), lr),
            "opt_prep_fin": lambda: opt.fin(opt.prep(small, np.float32(1.0), np.zeros((cfg.d,), np.float32), lr, np.int32(0))),
            "gnorm": lambda: block.gnorm(layers[0]),
        }
        times, errs = {}, {}

        def run(name, fn):
            t0 = time.perf_counter()
            try:
                jax.block_until_ready(fn())
            except Exception as e:  # noqa: BLE001
                errs[name] = f"{type(e).__name__}: {e}"[:600]
            times[name] = round(time.perf_counter() - t0, 2)
            if emit is not None:
                emit(ev="compile", block=name, s=times[name], parallel=parallel, **({"err": errs[name]} if name in errs else {}))
        t_all = time.perf_counter()
        if parallel:
            ths = [threading.Thread(target=run, args=kv, daemon=True) for kv in jobs.items()]
            for t in ths:
                t.start()
            for t in ths:
                t.join()
        else:
            for kv in jobs.items():
                run(*kv)
        block._seen.update(("trunk", "fish_fwd", "tail", "fish_bwd"))
        seen.add("opt")
        return times, round(time.perf_counter() - t_all, 2), errs

    train_step.block, train_step.opt, train_step.init_opt, train_step.warmup = block, opt, init_opt, warmup
    return train_step
