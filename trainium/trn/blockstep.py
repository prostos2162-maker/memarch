"""Власний порядок кроку для Trainium: крок = ланцюжок МАЛИХ окремо скомпільованих блоків (а не один великий граф).

Навіщо (вимоги Стефана 16.11): перша компіляція повного кроку ≤10 хв; свій порядок кроку; кеш компіляції.
Кожен УНІКАЛЬНИЙ блок компілюється один раз і кешується; блоки однакової форми спільні для всіх фішок/шарів:

  trunk        стовбур: emb + замки + light_a + трос/light_b + здивування                (1 компіляція)
  route        роутер MoE-шару фішок (нормування, top-k, вибір слів для кожної фішки)     (1 на всі шари)
  fish_apply   ОДНА фішка на своїх словах                                                (1 на всі 110 фішок)
  combine      збирання виходів фішок у потік                                            (1 на всі шари)
  tail         final-блоки + norm + CE (fp32-логіти) + усі доданки втрати, з градієнтом   (1)
  combine_bwd / fish_bwd / route_bwd — зворотний прохід тими самими розрізами             (по 1)
  trunk_bwd    лише коли стовбур НЕ заморожений                                           (1)

Режим «заморожений стовбур» (рішення 16.11: вчаться лише фішки + роутер): зворотний прохід зупиняється на вході
першого шару фішок; градієнти ваг хвоста (final, голови) не рахуються. Модель не підрізана: вперед рахується все.

Розкладка по ядрах (FishPlacement): ваги КОЖНОЇ фішки (і її стан Instinct) живуть на своєму ядрі.
  mode="words"   — слова фішки (cap×d) їдуть на її ядро, там рахується apply, назад їде вихід (cap×d);
  mode="weights" — ваги фішки (0.2 ГБ) щокроку їдуть на ядро слів («ваги їдуть до слів»), градієнт — назад.
Обидва режими — та сама математика; bench_trn міряє обидва (вимога Стефана: виміряти підвезення ваг на 64 ядрах).

Математика — та сама, що model.train_loss (паритет з монолітним jax.value_and_grad — tests/test_blockstep.py)."""
import dataclasses
import time

import numpy as np
import jax
import jax.numpy as jnp

from memarch_jax import model
from . import fishsplit as fsp

F32 = jnp.float32
FKEYS = ("down", "norm", "up")


def split_params(params, cfg):
    """params (розкладка model.init_params: fish.{norm,up,down} стеком (NF,…)) → (rest, layers, routers).
    layers[m][e] = {down (HF,d), norm (d), up (d,HF)} — ОКРЕМІ масиви на кожну фішку (їх можна тримати на різних
    ядрах і оновлювати одним спільним блоком); routers[m] = (d,E)."""
    M = int(cfg.fish_moe)
    E = cfg.fish_n // M
    pf = params["fish"]
    layers = [[{k: pf[k][m * E + e] for k in FKEYS} for e in range(E)] for m in range(M)]
    routers = [params["fish_moe_router"][m] for m in range(M)]
    rest = {k: v for k, v in params.items() if k not in ("fish", "fish_moe_router")}
    return rest, layers, routers


def merge_params(rest, layers, routers):
    """Обернена до split_params (чекпойнт у розкладці моделі, монолітний еталон). numpy на хості."""
    fish = {k: np.stack([np.asarray(f[k]) for l in layers for f in l]) for k in FKEYS}
    return dict(rest, fish=fish, fish_moe_router=np.stack([np.asarray(w) for w in routers]))


@dataclasses.dataclass
class FishPlacement:
    """Де живе кожна фішка. devs[m][e] — пристрій JAX (None — пристрій за замовчуванням); home — ядро слів."""
    devs: list
    home: object = None
    mode: str = "words"            # "words" | "weights"

    @staticmethod
    def single(M, E):
        return FishPlacement([[None] * E for _ in range(M)], None, "words")

    @staticmethod
    def spread(M, E, devices, mode="words"):
        """Фішки по колу на всі ядра: фішка f → devices[f % n]; ядро слів — devices[0]."""
        n = len(devices)
        return FishPlacement([[devices[(m * E + e) % n] for e in range(E)] for m in range(M)], devices[0], mode)


def _mv(x, dev, home):
    """Перенести дерево на пристрій dev, якщо він інший за home (device_put між ядрами)."""
    if dev is None or dev is home or dev == home:
        return x
    return jax.device_put(x, dev)


@dataclasses.dataclass
class Timing:
    """Час фаз кроку (с) — друкується з кожним кроком (діагностика з першого прогону)."""
    trunk: float = 0.0
    fish_fwd: float = 0.0
    tail: float = 0.0
    fish_bwd: float = 0.0
    trunk_bwd: float = 0.0

    def asdict(self):
        return dataclasses.asdict(self)


class BlockStep:
    def __init__(self, cfg, consts, frozen_trunk=True, jit=jax.jit, placement=None, on_phase=None):
        assert getattr(cfg, "fish_moe", 0) > 0, "блоковий крок написаний під fish_moe (рішення 16.11)"
        self.cfg, self.consts = cfg, consts
        self.frozen = bool(frozen_trunk)
        self.M = int(cfg.fish_moe)
        self.E = cfg.fish_n // self.M
        self.place = placement or FishPlacement.single(self.M, self.E)
        self.on_phase = on_phase                    # on_phase(назва, секунд, перший_виклик) — живий лог компіляції
        self._seen = set()
        cfg_, consts_ = cfg, consts
        cdt = cfg.cdt

        def trunk(rest, x, prep, tau):
            ts = model.forward_trunk(rest, consts_, x, prep, tau, cfg_, True, False, None)
            sit = rest["emb"][x].astype(F32).mean((0, 1))        # «ситуація» Instinct (step.situation_full)
            return ts, sit
        self.trunk_fwd = jit(trunk)

        self.route = jit(lambda w, h, x: fsp.route(w, h, x, cfg_))

        def route_bwd(w, h, x, dxgs, dgws, daux):
            def f(w_, h_):
                r = fsp.route(w_, h_, x, cfg_)
                return r[0], r[1], r[3]                           # xgs, gws, aux (toks/load — без градієнта)
            _, vjp = jax.vjp(f, w, h)
            return vjp((dxgs, dgws, daux))                        # → (g_router, dh_in)
        self.route_bwd = jit(route_bwd)

        self.fish_apply = jit(lambda f, xg, gw: fsp.apply(f["norm"], f["up"], f["down"], xg, gw, cdt))

        def fish_bwd(f, xg, gw, dy):
            _, vjp = jax.vjp(lambda f_, xg_, gw_: fsp.apply(f_["norm"], f_["up"], f_["down"], xg_, gw_, cdt), f, xg, gw)
            return vjp(dy)                                        # → (g_fish, dxg, dgw)
        self.fish_bwd = jit(fish_bwd)
        self.combine = jit(fsp.combine)
        self.combine_bwd = jit(fsp.combine_bwd)

        def tail_loss(rest, h, aux, lh, g, ts_const, xy, prep):
            ts = dict(ts_const, lh=lh, g=g, h=h, _fish_done=(h, aux))
            terms, total, tau_new, stats = model.loss_terms(rest, consts_, xy, prep, ts_const["tau"], cfg_, True,
                                                            False, None, _ts=ts)
            return total, (tau_new, terms, stats)

        if self.frozen:
            def tail(rest, h, auxs, ts, xy, prep):
                aux = sum(auxs[1:], auxs[0])
                tc = {k: v for k, v in ts.items() if k not in ("h", "lh", "g")}
                (loss, auxo), (dh, daux) = jax.value_and_grad(
                    lambda h_, a_: tail_loss(rest, h_, a_, ts["lh"], ts["g"], tc, xy, prep), argnums=(0, 1),
                    has_aux=True)(h, aux)
                return loss, auxo, dh, daux
        else:
            def tail(rest, h, auxs, ts, xy, prep):
                aux = sum(auxs[1:], auxs[0])
                tc = {k: v for k, v in ts.items() if k not in ("h", "lh", "g")}
                (loss, auxo), gr = jax.value_and_grad(
                    lambda r_, h_, a_, lh_, g_: tail_loss(r_, h_, a_, lh_, g_, tc, xy, prep), argnums=(0, 1, 2, 3, 4),
                    has_aux=True)(rest, h, aux, ts["lh"], ts["g"])
                return loss, auxo, gr[1], gr[2], gr[0], gr[3], gr[4]
        self.tail = jit(tail)

        if not self.frozen:
            def trunk_bwd(rest, x, prep, tau, dh, dlh, dg):
                def f(r_):
                    ts, _ = trunk(r_, x, prep, tau)
                    return ts["h"], ts["lh"], ts["g"]
                _, vjp = jax.vjp(f, rest)
                return vjp((dh, dlh, dg))[0]
            self.trunk_bwd = jit(trunk_bwd)
            self._tree_add = jit(lambda a, b: jax.tree_util.tree_map(lambda u, v: u + v, a, b))

        def eval_trunk(rest, x, prep, tau):
            return model.forward_trunk(rest, consts_, x, prep, tau, cfg_, False, False, None)

        def eval_tail(rest, h, ts, xy, prep):
            ts2 = dict(ts, h=h, _fish_done=(h, jnp.zeros((), F32)))
            terms, total, _, stats = model.loss_terms(rest, consts_, xy, prep, ts["tau"], cfg_, False, False, None,
                                                      _ts=ts2)
            return total, stats
        self._eval_trunk, self._eval_tail = jit(eval_trunk), jit(eval_tail)

    # ------------------------------------------------------------------------------------------------------------
    def _fish_layer_fwd(self, m, fl, w, h, x):
        """Один MoE-шар уперед блоками. → (h_out, aux, load, кеш для зворотного проходу)."""
        pl = self.place
        xgs, gws, toks, aux, load = self.route(w, h, x)
        ys, cache = [], []
        for e in range(self.E):
            D = pl.devs[m][e]
            if pl.mode == "words":             # слова їдуть до фішки
                xg, gw = _mv((xgs[e], gws[e]), D, pl.home)
                y = _mv(self.fish_apply(fl[e], xg, gw), pl.home, D)
                cache.append((xg, gw))
            else:                               # ваги їдуть до слів
                fw = _mv(fl[e], pl.home, D)
                y = self.fish_apply(fw, xgs[e], gws[e])
                cache.append((xgs[e], gws[e], fw))
            ys.append(y)
        return self.combine(h, toks, tuple(ys)), aux, load, (toks, cache)

    def _fish_layer_bwd(self, m, fl, w, h, x, dh, daux, cc):
        pl = self.place
        toks, cache = cc
        dh_in, dys = self.combine_bwd(dh, toks)
        gfs, dxgs, dgws = [], [], []
        for e in range(self.E):
            D = pl.devs[m][e]
            if pl.mode == "words":
                xg, gw = cache[e]
                gf, dxg, dgw = self.fish_bwd(fl[e], xg, gw, _mv(dys[e], D, pl.home))
                dxg, dgw = _mv((dxg, dgw), pl.home, D)
            else:
                xg, gw, fw = cache[e]
                gf, dxg, dgw = self.fish_bwd(fw, xg, gw, dys[e])
                gf = _mv(gf, D, pl.home)        # градієнт їде на ядро фішки (там її Instinct)
            gfs.append(gf)
            dxgs.append(dxg)
            dgws.append(dgw)
        gw_r, dh_r = self.route_bwd(w, h, x, tuple(dxgs), tuple(dgws), daux)
        return gfs, gw_r, self._add_dh(dh_in, dh_r)

    def _add_dh(self, a, b):
        if not hasattr(self, "_add2"):
            self._add2 = jax.jit(lambda u, v: u + v.astype(u.dtype))
        return self._add2(a, b)

    def loss_and_grads(self, rest, layers, routers, xy, prep, tau, timing=False):
        """→ loss, (tau_new, terms, stats), grads={"layers": [[дерево фішки]], "routers": [...], "rest": дерево|None},
        situation, Timing | None."""
        x = xy[:, :-1]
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
        ts, sit = self.trunk_fwd(rest, x, prep, tau)
        tick("trunk", t0, ts["h"])
        t0 = time.perf_counter()
        h = ts["h"]
        hs, ccs, loads, auxs = [], [], [], []
        for m in range(self.M):
            hs.append(h)
            h, a, ld, cc = self._fish_layer_fwd(m, layers[m], routers[m], h, x)
            auxs.append(a)
            loads.append(ld)
            ccs.append(cc)
        tick("fish_fwd", t0, h)
        t0 = time.perf_counter()
        out = self.tail(rest, h, tuple(auxs), ts, xy, prep)
        if self.frozen:
            loss, auxo, dh, daux = out
            g_rest = dlh = dg = None
        else:
            loss, auxo, dh, daux, g_rest, dlh, dg = out
        tick("tail", t0, dh)
        t0 = time.perf_counter()
        gl, gr = [None] * self.M, [None] * self.M
        for m in reversed(range(self.M)):
            gl[m], gr[m], dh = self._fish_layer_bwd(m, layers[m], routers[m], hs[m], x, dh, daux, ccs[m])
        tick("fish_bwd", t0, (dh, gl))
        if not self.frozen:
            t0 = time.perf_counter()
            g_tr = self.trunk_bwd(rest, x, prep, tau, dh, dlh, dg)
            g_rest = self._tree_add(g_rest, g_tr)
            tick("trunk_bwd", t0, g_rest)
        tau_new, terms, stats = auxo
        stats = dict(stats)
        ld = np.stack([np.asarray(l, np.float32) for l in loads])      # (M,E) — мале, на хості
        stats["fish_load_max"] = float(ld.max() * ld.shape[1])
        stats["fish_load_min"] = float(ld.min() * ld.shape[1])
        return loss, (tau_new, terms, stats), dict(layers=gl, routers=gr, rest=g_rest), sit, tm

    def eval_loss(self, rest, layers, routers, xy, prep, tau, fish=True):
        """Втрата main без градієнта тими самими блоками. fish=False — абляція (фішки нічого не додають):
        fish_gain = eval_loss(fish=False) − eval_loss(fish=True)."""
        x = xy[:, :-1]
        ts = self._eval_trunk(rest, x, prep, tau)
        h = ts["h"]
        if fish:
            for m in range(self.M):
                h = self._fish_layer_fwd(m, layers[m], routers[m], h, x)[0]
        return self._eval_tail(rest, h, ts, xy, prep)


def _norm3(g):
    return {k: jnp.sqrt(jnp.sum(jnp.square(v.astype(F32)))) for k, v in g.items()}


_norm3_jit = jax.jit(_norm3)
_norm1_jit = jax.jit(lambda v: jnp.sqrt(jnp.sum(jnp.square(v.astype(F32)))))
_norm_tree_jit = jax.jit(lambda t: jax.tree_util.tree_map(lambda v: jnp.sqrt(jnp.sum(jnp.square(v.astype(F32)))), t))


def grad_norms(grads):
    """Норми градієнта по КОЖНОМУ тензору кожної фішки (урок №9: логувати щокроку). → dict ім'я → float.
    Рахується на ядрі фішки (один скомпільований блок на всі фішки), на хост їдуть лише скаляри."""
    pend = []
    for m, (gl, gw) in enumerate(zip(grads["layers"], grads["routers"])):
        for e, gf in enumerate(gl):
            pend.append((f"fish.L{m}.{e}", _norm3_jit(gf)))
        pend.append((f"router.L{m}", _norm1_jit(gw)))
    out = {}
    for name, v in pend:
        if isinstance(v, dict):
            for k, s in v.items():
                out[f"{name}.{k}"] = float(s)
        else:
            out[name] = float(v)
    if grads.get("rest") is not None:
        for p, v in jax.tree_util.tree_flatten_with_path(_norm_tree_jit(grads["rest"]))[0]:
            out[".".join(str(getattr(k, "key", getattr(k, "idx", k))) for k in p)] = float(v)
    return out
