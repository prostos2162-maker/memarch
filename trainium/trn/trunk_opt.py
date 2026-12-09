"""Стан Instinct для СТОВБУРА при розморожуванні (bug_hunt_2411 п.18: «треба аби не починався з нуля»).

Поки стовбур заморожений, таблиці `small` (opt_split) мають P = 3·NF + M (+1 mix_u) стовпців — лише фішки, роутер,
mix_u. Стовбур при розморожуванні додається В КІНЕЦЬ таблиць (номери тензорів фішок/роутера не міняються):
стовпці off .. off+n-1, off = P_frozen, n = кількість тензорів стовбура (make_spec(rest), ті самі імена, що на TPU).
До розморожування таблиці НЕ розширюються (finish рахує квантиль «винних» і середнє підсилювачів по всіх P — інакше
фішки вчились би інакше): стан стовбура живе окремо, state["trunk_opt"] = {"m", "cs", "cols"}, cols — його стовпці
P-таблиць (gain (K,n), rel, rel_avg, snr_v, snr_f, dv (K,n), df, gidx, gcalm). Без прапорця state["trunk_opt"] немає →
усе побітово як було.

Джерела стану (TrunkOpt.state_*):
  zero  — instinct.init (як свіжий оптимізатор; для порівняння)
  tpu   — справжній стан з TPU-чекпойнта main5 (memarch_jax.ckpt: opt = стан instinct над УСІМ деревом TPU):
          m/cs — за іменем листка, стовпці таблиць — за іменем тензора в TPU-spec (make_spec(params TPU)).
          Ваги стовбура з 39000 не мінялись (заморожений) → інерція m відповідає тим самим вагам.
  dry   — «кілька кроків без оновлення»: справжній instinct.update на справжніх градієнтах стовбура, ваги
          відкидаються, береться лише стан: m (EMA градієнта), cs (норми стовпців гомеостазу), dv (звична ||g||²
          тензора НА КАРТЦІ-ВИДІ кроку — для коробки передач/гасіння), snr_v, rel/rel_avg (винні). k/s/stake/g —
          з prepare цього ж кроку (тобто карта й здивування справжні); підсилювачі карток стовбура = 1 (нейтрально:
          наслідків кроків стовбура ще не було). Можна поверх tpu (освіжити dv/snr після нових фішок).
Після теплого старту коробка передач стовбура ставиться на передачу --unfreeze_gear (типово 0 = 0.25×, швидкість
0.25): далі вона САМА піднімає передачу за своїми правилами (спокійно → вгору, +gb_acc за крок) — «рушати з першої».
Крок ∝ здивуванню (stake/g), гомеостаз, картки — без змін: стовбур іде тим самим instinct.update, що й на TPU.

update(...) — крок стовбура (тим самим instinct.update, i_off = off у загальних таблицях); паритет з моноліт-
ним instinct.step — tests/test_trunk_unfreeze.py."""
import numpy as np
import jax
import jax.numpy as jnp

from memarch_jax import instinct
from trn import opt_split as osp

COLS_P = ("rel", "rel_avg", "snr_v", "snr_f", "df", "gidx", "gcalm")      # (P,)
COLS_KP = ("gain", "dv")                                                   # (K, P)
UPD_KEYS = ("rel", "snr_v", "snr_f", "dv", "df", "gidx", "gcalm")          # що пише instinct.update


def trunk_tree(rest, skip=()):
    """Дерево ваг стовбура, які розморожуються (усе rest без префіксів skip)."""
    return {k: v for k, v in rest.items() if not any(k.startswith(s) for s in skip)}


class TrunkOpt:
    def __init__(self, trunk_like, icfg, P0, d_sit, jit=jax.jit):
        """trunk_like — дерево ваг стовбура (масиви або ShapeDtypeStruct), P0 — стовпців у таблицях до розморожування."""
        self.icfg, self.P0, self.d_sit = icfg, int(P0), d_sit
        self.spec = instinct.make_spec(trunk_like, stacked=())
        self.names = [e[0] for e in self.spec]
        self.n = len(self.spec)
        self.off = self.P0
        icfg_, spec, n, off = icfg, self.spec, self.n, self.off

        def upd(p, g, ts, small, seed_off, lr):
            lr_t, lr_v, _ = instinct.lr_scalars(lr, icfg_)
            s0 = small["seed_t"] + seed_off
            loc = dict(small, m=ts["m"], cs=ts["cs"], seed_t=s0)
            for k in ("g",) + UPD_KEYS:
                if k in small:
                    a = small[k]
                    loc[k] = jax.lax.dynamic_slice_in_dim(a, off, n, axis=a.ndim - 1)
            p2, st = instinct.update(p, g, loc, lr_t, lr_v, icfg_, spec, i_off=0,
                                     seed_base_t=small["seed_t"], seed_i_off=off)
            parts = {k: st[k] for k in UPD_KEYS if k in st}
            return p2, {"m": st["m"], "cs": st["cs"]}, parts, st["seed_t"] - s0
        self._upd = upd
        self.update = jit(upd)

        def dry(p, g, ts, small, lr):
            """Крок без оновлення ваг: small — prepare цього кроку з ПРИКЛЕЄНИМИ стовпцями стовбура (attach)."""
            _, ts2, parts, _ = upd(p, g, ts, small, jnp.int32(0), lr)
            return ts2, parts
        self._dry = jit(dry)
        self._dry_raw = dry
        self.init_ms = jit(lambda p: (lambda s: {"m": s["m"], "cs": s["cs"]})(instinct.init(p, d_sit, icfg_, spec)))

    def enable_shard(self, mesh, axis, ok):
        """RSH=1 (ZeRO-1/2 через GSPMD): градієнт і m великих тензорів шардовані по рядках між ядрами (ok(leaf) → True),
        крок Instinct — та сама програма (XLA SPMD сам додає psum для глобальних сум норм/стовпців), нові ваги —
        all_gather у репліковані (потрібні стовбуру вперед). Математика Instinct без змін."""
        from jax.sharding import NamedSharding, PartitionSpec as P
        rep, shd = NamedSharding(mesh, P()), NamedSharding(mesh, P(axis))
        wsc = jax.lax.with_sharding_constraint
        self._mesh, self._axis, self._ok = mesh, axis, ok
        self._rep, self._shd = rep, shd
        self.shard_of = lambda a: shd if ok(a) else rep
        upd, dry = self._upd, self._dry_raw

        def con_m(m):
            return {k: wsc(v, shd if ok(v) else rep) for k, v in m.items()}

        import os as _os
        RW8 = _os.environ.get("RW8", "0") == "1"

        def gather_new(a_new, a_old):
            """RW8=1 (01.12): нові ваги великого шардованого тензора = старі + fp8-e4m3 дельта з масштабом-степенем 2 на рядок
            (fishsplit.q8) — у all_gather їде 1 байт/елемент замість 2 (perf_sim trunk_opt 36.63 → 30.02 мс). Дельти
            Instinct — кілька ulp, e4m3 тримає їх майже точно (стенд: ~2e5 з ~1e9 елементів інші за крок). Однаково на всіх ядрах."""
            if not (RW8 and ok(a_old)):
                return wsc(a_new, rep)
            from trn import fishsplit as _fsp
            dl = wsc(a_new.astype(jnp.float32) - a_old.astype(jnp.float32), shd).reshape(a_old.shape[0], -1)
            x8, inv = _fsp.q8(dl, -1)
            x8, inv = wsc(x8, rep), wsc(inv, rep)
            return (a_old.astype(jnp.float32) + (x8.astype(jnp.float32) * inv).reshape(a_old.shape)).astype(a_old.dtype)

        def upd_s(p, g, ts, small, seed_off, lr, _keep_head=False):
            g = jax.tree_util.tree_map(lambda v: wsc(v, shd if ok(v) else rep), g)
            ts = {"m": con_m(ts["m"]), "cs": ts["cs"]}
            p2, ms, parts, ds = upd(p, g, ts, small, seed_off, lr)
            p2 = {k: (v if (_keep_head and k == "head") else jax.tree_util.tree_map(gather_new, v, p[k]))
                  for k, v in p2.items()}
            return p2, {"m": con_m(ms["m"]), "cs": ms["cs"]}, parts, ds

        def dry_s(p, g, ts, small, lr):
            g = jax.tree_util.tree_map(lambda v: wsc(v, shd if ok(v) else rep), g)
            ms, parts = dry(p, g, {"m": con_m(ts["m"]), "cs": ts["cs"]}, small, lr)
            return {"m": con_m(ms["m"]), "cs": ms["cs"]}, parts
        self.update = jax.jit(upd_s)
        self._dry = jax.jit(dry_s)
        self._upd_s_raw, self._dry_s_raw = upd_s, dry_s

    def enable_head_compact(self, ids_c):
        """RHK=1 (30.11, після enable_shard): голова (kind vocab — рядки без градієнта не рухаються) з RHC=1 має градієнт
        лише в рядках ids_c (sv_ids + кошик) → нові ваги голови = старі репліковані з заміною ЛИШЕ цих рядків
        (masked-gather свого шарда + psum компактних рядків, (K+1)×2560 bf16) замість all_gather усіх 131K рядків.
        Ті самі біти: решта рядків після кроку побітово дорівнює старим (крок 0, SR від точного bf16 — те саме)."""
        from jax.sharding import PartitionSpec as P
        from .meshstep import smap
        mesh, axis = self._mesh, self._axis
        W = mesh.devices.size
        ids = np.asarray(ids_c, np.int32)
        wsc = jax.lax.with_sharding_constraint

        def rows_local(h_loc):
            Rs = h_loc.shape[0]
            i0 = jax.lax.axis_index(axis) * Rs
            idj = jnp.asarray(ids)
            own = (idj >= i0) & (idj < i0 + Rs)
            lr = jnp.where(own, idj - i0, 0)
            rows = jnp.where(own[:, None], h_loc[lr], jnp.zeros((), h_loc.dtype))
            return jax.lax.psum(rows, axis)                      # одна ненульова частина на елемент — сума точна
        gather_rows = smap(rows_local, mesh, (P(axis),), P())
        upd_s, dry_s = self._upd_s_raw, self._dry_s_raw

        def upd_h(p, g, ts, small, seed_off, lr):
            p2, ms, parts, ds = upd_s(p, g, ts, small, seed_off, lr, _keep_head=True)
            hs = wsc(p2["head"], self._shd)
            rows = gather_rows(hs)
            p2 = dict(p2, head=wsc(p["head"].at[jnp.asarray(ids)].set(rows), self._rep))
            return p2, ms, parts, ds
        self.head_ids = ids
        self.update = jax.jit(upd_h)

    def put_ms(self, ts, mesh=None):
        """Покласти m/cs стовбура на сітку: з RSH=1 (enable_shard) великі m шардовані (0.04 ГБ/ядро замість 1.87 ГБ!),
        малі m та cs — репліковані. Якщо вже мають потрібний sharding на цій сітці — без зайвого копіювання."""
        msh = mesh if mesh is not None else getattr(self, "_mesh", None)
        if msh is None:
            return {"m": dict(ts["m"]), "cs": dict(ts["cs"])}
        from jax.sharding import NamedSharding, PartitionSpec as P
        rep = getattr(self, "_rep", NamedSharding(msh, P()))
        sof = getattr(self, "shard_of", lambda _a: rep)

        _st_emb = bool(getattr(self, "_emb_stripe", False))
        _W = msh.devices.size
        _shd = getattr(self, "_shd", None)

        def _place(k, v, sh):
            if isinstance(v, jax.Array) and getattr(v, "sharding", None) == sh:
                return v
            arr = np.asarray(jax.device_get(v)) if isinstance(v, jax.Array) else np.asarray(v)
            if _st_emb and k == "emb" and _shd is not None and sh == _shd and arr.shape[0] % _W == 0:
                Rs_ = arr.shape[0] // _W
                arr = arr.reshape(Rs_, _W, *arr.shape[1:]).transpose(1, 0, *range(2, arr.ndim + 1)).reshape(arr.shape)
            return jax.device_put(arr, sh)
        return {
            "m": {k: _place(k, v, sof(v)) for k, v in ts["m"].items()},
            "cs": {k: _place(k, v, rep) for k, v in ts["cs"].items()},
        }

    # ---------------------------------------------------------------- стовпці таблиць
    def zero_cols(self, small):
        """Стовпці стовбура як у свіжому instinct.init (ті самі ключі, що є в small)."""
        K, n = small["gain"].shape[0], self.n
        fresh = dict(gain=np.ones((K, n), np.float32), rel=np.zeros(n, np.float32), rel_avg=np.zeros(n, np.float32),
                     snr_v=np.zeros(n, np.float32), snr_f=np.ones(n, np.float32), dv=np.zeros((K, n), np.float32),
                     df=np.ones(n, np.float32), gidx=np.full(n, 2, np.int32), gcalm=np.zeros(n, np.int32))
        return {k: fresh[k].astype(np.asarray(small[k]).dtype) for k in fresh if k in small}

    def state_zero(self, trunk, small):
        import contextlib
        try:
            _cpu = jax.devices("cpu")[0]
        except Exception:  # noqa: BLE001
            _cpu = None
        with (jax.default_device(_cpu) if _cpu is not None else contextlib.nullcontext()):
            tr_c = jax.tree_util.tree_map(lambda v: jax.device_put(np.asarray(v), _cpu) if _cpu is not None else v, trunk)
            st = instinct.init(tr_c, self.d_sit, self.icfg, self.spec)
            m_np = {k: np.asarray(v) for k, v in st["m"].items()}
            cs_np = {k: np.asarray(v) for k, v in st["cs"].items()}
        return {"m": m_np, "cs": cs_np, "cols": self.zero_cols(small)}

    @staticmethod
    def attach(small, cols):
        """Таблиці з приклеєними стовпцями стовбура (розморожування). g (P,) — теж (prepare його перерахує)."""
        is_traced = any(isinstance(v, jax.core.Tracer) for v in small.values()) or any(
            isinstance(v, jax.core.Tracer) for v in cols.values())
        out = dict(small)
        if not is_traced:
            for k, v in cols.items():
                sk = np.asarray(small[k])
                out[k] = np.concatenate([sk, np.asarray(v).astype(sk.dtype)], axis=-1)
            if "g" in small:
                K = int(np.asarray(small["gain"]).shape[0])
                gk = np.asarray(cols["gain"])[np.clip(int(np.asarray(small["k"])), 0, K - 1)]
                sg = np.asarray(small["g"])
                out["g"] = np.concatenate([sg, gk.astype(sg.dtype)], axis=-1)
            return out
        for k, v in cols.items():
            out[k] = jnp.concatenate([jnp.asarray(small[k]), jnp.asarray(v).astype(jnp.asarray(small[k]).dtype)], -1)
        if "g" in small:
            K = small["gain"].shape[0]
            gk = jnp.asarray(cols["gain"])[jnp.clip(jnp.asarray(small["k"]), 0, K - 1)]
            out["g"] = jnp.concatenate([jnp.asarray(small["g"]), gk.astype(jnp.asarray(small["g"]).dtype)], -1)
        return out

    def detach(self, small_ext):
        """Зворотне до attach: (таблиці фішок P0, стовпці стовбура)."""
        sm, cols = dict(small_ext), {}
        for k in COLS_P + COLS_KP + ("g",):
            if k in small_ext and np.shape(small_ext[k])[-1] == self.P0 + self.n:
                a = small_ext[k]
                sm[k] = a[..., :self.P0]
                if k != "g":
                    cols[k] = a[..., self.P0:]
        return sm, cols

    # ---------------------------------------------------------------- теплий старт
    def dry_step(self, trunk, grads, ts, small_prepped, lr):
        """Один крок «без оновлення». small_prepped — таблиці ПІСЛЯ prepare цього кроку (P0 стовпців, без стовбура).
        → новий ts (m, cs, cols); ваги стовбура не змінюються; таблиці фішок не чіпаються."""
        sm = self.attach(small_prepped, ts["cols"])
        msh = getattr(self, "_mesh", None)
        if msh is not None:
            rep = self._rep
            sm_in = {k: jax.device_put(np.asarray(v), rep) for k, v in sm.items()}
            ms_in = self.put_ms(ts, msh)
            lr_in = lr if (isinstance(lr, jax.Array) and getattr(lr, "sharding", None) == rep) else jax.device_put(
                np.asarray(lr, np.float32), rep)
        else:
            sm_in, ms_in, lr_in = sm, {"m": ts["m"], "cs": ts["cs"]}, lr
        ms2, parts = self._dry(trunk, grads, ms_in, sm_in, lr_in)
        cols = dict(ts["cols"])
        for k, v in parts.items():
            if k in cols:
                cols[k] = np.asarray(jax.device_get(v))
        if self.icfg.culprit == "ema" and "rel_avg" in cols:
            # та сама EMA, що в instinct.finish (rel перераховано лише на кроках n_step % rel_every == 0)
            ra, rel = np.asarray(cols["rel_avg"]), np.asarray(cols["rel"])
            ra0 = np.where(ra > 0, ra, rel)
            fresh = int(np.asarray(small_prepped["n_step"])) % self.icfg.rel_every == 0
            cols["rel_avg"] = (0.9 * ra0 + 0.1 * rel if fresh else ra0).astype(np.float32)
        return {"m": ms2["m"], "cs": ms2["cs"], "cols": cols}

    def set_gear(self, ts, gear):
        """Коробка передач стовбура — на передачу gear (швидкість = її множник); далі коробка веде сама."""
        if gear is None or gear < 0 or "gidx" not in ts["cols"]:
            return ts
        cols = dict(ts["cols"])
        cols["gidx"] = np.full(self.n, int(gear), np.asarray(cols["gidx"]).dtype)
        cols["df"] = np.full(self.n, instinct.GEARS[int(gear)], np.asarray(cols["df"]).dtype)
        return dict(ts, cols=cols)

    def state_tpu(self, trunk, small, tpu_params, tpu_opt, tpu_stacked=("heavy",)):
        """Справжній стан з TPU-чекпойнта: tpu_params / tpu_opt — дерева params / opt з memarch_jax.ckpt.restore.
        → (ts, звіт {перенесено, без_стану, причини})."""
        tspec = instinct.make_spec(tpu_params, stacked=tpu_stacked)
        tcol = {e[0]: j for j, e in enumerate(tspec)}
        tkind = {e[0]: e[1] for e in tspec}
        ts = self.state_zero(trunk, small)
        K = np.asarray(small["gain"]).shape[0]
        Kt = np.asarray(tpu_opt["gain"]).shape[0]
        rep = {"ok": [], "miss": [], "why": {}, "K": (K, Kt)}
        for j, (n, kind, *_r, leaf, li) in enumerate(self.spec):
            if n not in tcol:
                rep["miss"].append(n); rep["why"][n] = "немає в TPU-spec"
                continue
            if tkind[n] != kind:
                rep["miss"].append(n); rep["why"][n] = f"вид {tkind[n]} ≠ {kind}"
                continue
            mt = tpu_opt.get("m", {}).get(leaf)
            if mt is None or tuple(np.shape(mt)) != tuple(np.shape(ts["m"][leaf])):
                rep["miss"].append(n); rep["why"][n] = "m інша форма/немає"
                continue
            ts["m"][leaf] = jnp.asarray(mt).astype(ts["m"][leaf].dtype)
            if leaf in ts["cs"] and leaf in tpu_opt.get("cs", {}) and np.shape(tpu_opt["cs"][leaf]) == np.shape(ts["cs"][leaf]):
                ts["cs"][leaf] = jnp.asarray(tpu_opt["cs"][leaf]).astype(ts["cs"][leaf].dtype)
            c = tcol[n]
            for k in COLS_P:
                if k in ts["cols"] and k in tpu_opt:
                    ts["cols"][k][j] = np.asarray(tpu_opt[k])[c]
            for k in COLS_KP:
                if k in ts["cols"] and k in tpu_opt:
                    src = np.asarray(tpu_opt[k])[:, c]
                    # картки за видом кроку: ті самі види → рядок у рядок; інша кількість карток → середнє по картках
                    ts["cols"][k][:, j] = src if Kt == K else np.mean(src)
            rep["ok"].append(n)
        if "gain" in ts["cols"]:
            # підсилювачі TPU нормовані на середнє по ВСІХ тензорах TPU; тут — на середнє стовбура (finish знову нормує)
            g = ts["cols"]["gain"]
            ts["cols"]["gain"] = (g / np.maximum(g.mean(1, keepdims=True), 1e-6)).astype(g.dtype)
        return ts, rep


# ---------------------------------------------------------------- офлайн: пакет стану стовбура з TPU-чекпойнта
def main():
    """python -m trn.trunk_opt --tpu_ckpt <тека ckpt_v6_39000 з opt> --out <тека>: ts у форматі memarch_jax.ckpt."""
    import argparse
    from memarch_jax import ckpt as mck
    from trn import main5
    ap = argparse.ArgumentParser()
    ap.add_argument("--tpu_ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip", default="", help="префікси листків rest, що лишаються замороженими (через кому)")
    a = ap.parse_args()
    st, _, extra = mck.restore(a.tpu_ckpt)
    assert "opt" in st and "m" in st["opt"], "у чекпойнті немає стану Instinct (opt)"
    rest = {k: v for k, v in st["params"].items() if k not in ("fish", "fish_router", "fish_moe_router")}
    tr = trunk_tree(rest, tuple(s for s in a.skip.split(",") if s))
    icfg = main5.icfg("bf16")
    small = {k: np.asarray(v) for k, v in st["opt"].items() if k not in ("m", "cs")}
    to = TrunkOpt(tr, icfg, 0, int(rest["emb"].shape[1]))
    ts, rep = to.state_tpu(tr, small, st["params"], st["opt"])
    print(f"перенесено {len(rep['ok'])} тензорів, без стану {len(rep['miss'])}: {rep['why']}; карток {rep['K']}")
    mck.write(a.out, {"trunk_opt": jax.device_get(ts)}, extra={"src": a.tpu_ckpt, "report": rep, "names": to.names},
              backend="npz")


def load_package(path, rest):
    """Пакет python -m trn.trunk_opt (memarch_jax.ckpt, npz) → ts як numpy на хості; перевірка форм проти rest."""
    from memarch_jax import ckpt as mck
    st, _, extra = mck.restore(path)
    ts = jax.tree_util.tree_map(np.asarray, st["trunk_opt"])
    ts.setdefault("cs", {})
    flat = {instinct.path_str(p): x for p, x in jax.tree_util.tree_flatten_with_path(rest)[0]}
    for leaf, v in ts["m"].items():
        assert leaf in flat and tuple(np.shape(v)) == tuple(np.shape(flat[leaf])), (leaf, np.shape(v))
    return ts, extra


if __name__ == "__main__":
    main()
