"""Instinct малими блоками (сесія 5: один блок оновлення всіх ваг на повному розмірі не скомпілювався за 900 с).

Той самий instinct.prepare → update → finish, але update викликається БЛОКОМ НА ОДНУ ФІШКУ (3 тензори: fish.down,
fish.norm, fish.up) з traced-зсувом i_off у загальних таблицях стану. Усі фішки однакової форми → блок компілюється
ОДИН раз і працює для всіх; блок роутера — ще один. Блок фішки виконується на ядрі, де живуть її ваги та інерція m.

  prep(small, loss, sit, lr, card)           глобальна частина (картка ситуації/виду кроку, очікування, підсилювачі)
  fish(p, g, m, cs, small, i_off, s_off, lr) одна фішка → (p', m', cs', parts, Δseed); parts — її рядки таблиць на P
                                             тензорів (rel, а з snr/коробкою передач — ще snr_v, snr_f, dv, df, gidx, gcalm)
  router(...)                                те саме для роутера шару (1 тензор)
  fin(small)                                 навчання підсилювачів картки (на всіх P тензорах)

Імена листків у блоці — як у головному прогоні ("fish.down" …, "fish_moe_router"), тож правила Instinct за іменем
(snr_skip/snr_only, пізня коробка передач для фішок, lr_mul) діють так само.

УВІМКНЕНО як у головному прогоні main5 (trn/main5.py): snr (лише light_a./light_b. — тобто на фішки не діє, як і було),
коробка передач (gearbox + damp), картка за видом кроку, lr_mul (final. — на фішки не діє), culprit=ema, g_max.
Відкатник — на рівні кроку (trn/rollback.py): попередній стан — це просто старі масиви (JAX не змінює їх на місці).

ЕТАЛОН математики: instinct.step над деревом {"fish": [NF × {down, norm, up}], "routers": [...]} з тим самим конфігом —
кожна фішка окрема вага Instinct (свої rel/gain/передача). Паритет — tests/test_opt_split.py (побітово).
Це ЗМІНА проти прогону на TPU: там fish.* були трьома вагами на всі 110 фішок (спільні норми)."""
import numpy as np
import jax
import jax.numpy as jnp

from memarch_jax import instinct

FKEYS = ("down", "norm", "up")          # порядок листків у дереві однієї фішки (сортування ключів dict)
PKEYS = ("rel", "snr_v", "snr_f", "dv", "df", "gidx", "gcalm")    # таблиці розміру P (остання вісь), які пише update


def n_tensors(NF, M, U=0):
    return 3 * NF + M + U


def mixu_off(NF, M):
    """--mix_ctx (18.11): вага суміші mix_u — останній тензор Instinct (після роутерів)."""
    return 3 * NF + M


def fish_off(f):
    return 3 * f


def router_off(NF, m):
    return 3 * NF + m


class SplitOpt:
    def __init__(self, fish_tree, router, NF, M, d_sit, icfg, jit=jax.jit, mixu=None, *, reuse_gnorm=False):
        """fish_tree — дерево ОДНІЄЇ фішки {down, norm, up} (масиви або ShapeDtypeStruct), router — (d,E);
        mixu — (d,) вага суміші --mix_ctx (вчиться з фішками; тензор номер 3·NF+M) або None."""
        for bad in ("stream_proj", "m_rate", "gnorm", "rollback"):
            assert not getattr(icfg, bad, False), f"opt_split: {bad} не підтримано в блоковому режимі"
        assert not icfg.use_pallas
        if getattr(icfg, "gearbox", False):
            # передпрохід коробки (GB_PRE) рахує ||g||² усіх тензорів разом зі статичними номерами — у блоці одна вага,
            # тож коробка йде «старим шляхом» на тензор (правила ті самі, instinct.py)
            instinct.GB_PRE = False
        self.U = 0 if mixu is None else 1
        self.icfg, self.NF, self.M, self.P, self.d_sit = icfg, NF, M, n_tensors(NF, M, self.U), d_sit
        self.spec_f = instinct.make_spec({"fish": fish_tree}, stacked=())
        self.spec_r = instinct.make_spec({"fish_moe_router": router}, stacked=())
        assert [e[0] for e in self.spec_f] == ["fish." + k for k in FKEYS], self.spec_f
        icfg_, spec_f, spec_r = icfg, self.spec_f, self.spec_r

        def prep(small, loss, sit, lr, card):
            _, _, ratio = instinct.lr_scalars(lr, icfg_)
            return instinct.prepare(small, loss, sit, ratio, icfg_, card=card if icfg_.card_by_kind else None)

        def upd(spec, n, wrap, unwrap, *, with_gnorm=False):
            def f(p, g, m, cs, small, i_off, seed_off, lr):
                # seed_off — скільки «ядерних» ваг (hs, bf16+SR) стоїть перед цим блоком у загальному порядку: лічильник
                # насіння округлення у моноліті крокує на кожну таку вагу. Без зсуву всі фішки й усі кроки мали б ОДНЕ
                # насіння → округлення перестало б бути стохастичним (bf16 + малий крок = ваги не рухаються).
                lr_t, lr_v, _ = instinct.lr_scalars(lr, icfg_)
                s0 = small["seed_t"] + seed_off
                small_loc = dict(small, m=m, cs=cs, seed_t=s0)
                # Зрізаємо [i_off : i_off+n] ДО update: статичні індекси 0..n-1 без розсіювань (scatter) по (P,).
                for k in ("g",) + PKEYS:
                    if k in small:
                        a = small[k]
                        small_loc[k] = jax.lax.dynamic_slice_in_dim(a, i_off, n, axis=a.ndim - 1)
                gg = {} if with_gnorm else None
                p2, st = instinct.update(wrap(p), wrap(g), small_loc, lr_t, lr_v, icfg_, spec,
                                         i_off=0, seed_base_t=small["seed_t"], seed_i_off=i_off, raw_grad_squares=gg)
                parts = {k: st[k] for k in PKEYS if k in st}
                out = unwrap(p2), st["m"], st["cs"], parts, st["seed_t"] - s0
                return out + (jnp.sqrt(jnp.stack([gg["fish." + k] for k in FKEYS])),) if with_gnorm else out
            return f

        self.prep = jit(prep)
        fish_upd = lambda **kw: upd(spec_f, 3, lambda t: {"fish": t}, lambda t: t["fish"], **kw)
        self.fish = jit(fish_upd())
        self.fish_with_gnorm = jit(fish_upd(with_gnorm=True)) if reuse_gnorm else None
        self.router = jit(upd(spec_r, 1, lambda t: {"fish_moe_router": t["w"]}, lambda t: {"w": t["fish_moe_router"]}))
        if mixu is not None:
            self.spec_u = spec_u = instinct.make_spec({"mix_u": mixu}, stacked=())
            self.mixu = jit(upd(spec_u, 1, lambda t: {"mix_u": t["w"]}, lambda t: {"w": t["mix_u"]}))
            self.init_mixu = jit(lambda p: (lambda s: (s["m"], s["cs"]))(instinct.init({"mix_u": p["w"]}, d_sit, icfg_, spec_u)))
        self.fin = jit(lambda small: instinct.finish(small, icfg_))
        # стан однієї ваги (m, cs) — одним скомпільованим блоком (на бекенді neuron eager-операції = компіляції)
        self.init_fish = jit(lambda p: (lambda s: (s["m"], s["cs"]))(instinct.init({"fish": p}, d_sit, icfg_, spec_f)))
        self.init_router = jit(lambda p: (lambda s: (s["m"], s["cs"]))(
            instinct.init({"fish_moe_router": p["w"]}, d_sit, icfg_, spec_r)))

    def init_small(self):
        """Глобальна частина стану (без m/cs): таблиці на P тензорів. numpy на хості (малі масиви)."""
        P = self.P
        dummy = {f"t{i:05d}": np.zeros((1,), np.float32) for i in range(P)}
        spec = instinct.make_spec(dummy, stacked=())
        cpu = None
        try:
            cpu = jax.devices("cpu")[0]
        except Exception:  # noqa: BLE001
            pass
        if cpu is not None and jax.default_backend() != "cpu":
            with jax.default_device(cpu):
                st = instinct.init(dummy, self.d_sit, self.icfg, spec)
        else:
            st = jax.jit(lambda: instinct.init(dummy, self.d_sit, self.icfg, spec))()
        return {k: np.asarray(v) for k, v in st.items() if k not in ("m", "cs")}

    @staticmethod
    def merge(small, parts_list):
        """parts_list: список (i_off, parts блока, приріст seed_t) → таблиці стану й лічильник насіння.
        Кожен блок пише лише свої стовпці; seed_t росте на суму приростів (як у моноліті за один крок)."""
        out = {k: np.array(v, copy=True) for k, v in small.items()}
        ds = 0
        for off, parts, d in parts_list:
            for k, v in parts.items():
                v = np.asarray(v)
                out[k][..., off:off + v.shape[-1]] = v
            ds += int(np.asarray(d).sum())
        out["seed_t"] = np.asarray(small["seed_t"] + ds, np.int32)
        return out

    def seed_offsets(self, *_):
        """(ядерних ваг в одній фішці, у роутері): hs/hs3/vocab-види. Фішка f → seed_off = f·qf; роутер m → NF·qf + m·qr."""
        qf = sum(1 for e in self.spec_f if e[1] in ("hs", "hs3", "vocab"))
        qr = sum(1 for e in self.spec_r if e[1] in ("hs", "hs3", "vocab"))
        return qf, qr


def merge_sharded(small, pf_list, ds_list, pr_list, dsr_list, NF, E, axis_name, icfg, offs=None, flag=None):
    """Злиття таблиць Instinct (фішки all_gather по ядрах + роутери/mix_u) і finish усередині shard_map.
    Малі цілі таблиці (gidx, gcalm) і ds ідуть як точні f32 без біткасту s32<->f32 і s32 dynamic_update_slice
    (на trn2 s32-біткаст/DUS давав біти float32(3.0) = 0x40400000 у gidx)."""
    F32 = jnp.float32
    out = dict(small)
    int_ks = sorted(k for k in small if k in PKEYS and small[k].dtype in (jnp.int32, jnp.uint32, jnp.bool_))
    for k in int_ks:
        out[k] = out[k].astype(F32)
    ds = jnp.zeros((), jnp.int32)
    for m, (pf, dsf) in enumerate(zip(pf_list, ds_list)):
        off = 3 * m * E
        ks = sorted(pf)
        # усі стовпці таблиць цього шару і dsf — ОДНИМ all_gather (dsf пакується у додатковий стовпець)
        flat = [pf[k].reshape(pf[k].shape[0], -1) for k in ks]
        n_r = flat[0].shape[0]
        ds_col = jnp.pad(dsf.reshape(-1), (0, n_r - dsf.size))[:, None]
        fl_col = [jnp.broadcast_to(flag.astype(F32).reshape(1, 1), (n_r, 1))] if (flag is not None and m == 0) else []
        full = jax.lax.all_gather(jnp.concatenate([f.astype(F32) for f in flat] + [ds_col.astype(F32)] + fl_col, 1),
                                  axis_name, axis=0, tiled=True)                                                  # (3E, Σw+1[+1])
        if fl_col:      # RNK_FLAGM: прапорець ядер (RNK_P2) — тим самим all_gather
            flag_all = jnp.max(full[:, -1])
        c0 = 0
        for k, fl in zip(ks, flat):
            wdt = fl.shape[1]
            part = full[:, c0:c0 + wdt].reshape((full.shape[0],) + pf[k].shape[1:])
            c0 += wdt
            col = jnp.moveaxis(part.astype(out[k].dtype), 0, -1)                                                  # (…, 3E)
            out[k] = jax.lax.dynamic_update_slice_in_dim(out[k], col, off, axis=out[k].ndim - 1)
        ds_f = jnp.sum(full[:, c0:c0 + 1])
        ds = ds + jnp.where(ds_f >= 0, ds_f + jnp.float32(0.5), ds_f - jnp.float32(0.5)).astype(jnp.int32)
    for m, (pr, dsr) in enumerate(zip(pr_list, dsr_list)):
        off = router_off(NF, m) if offs is None else offs[m]
        for k, v in pr.items():
            out[k] = jax.lax.dynamic_update_slice_in_dim(out[k], v.astype(out[k].dtype), off, axis=out[k].ndim - 1)
        ds = ds + jnp.sum(dsr).astype(jnp.int32)
    for k in int_ks:
        dt = small[k].dtype
        if dt == jnp.bool_:
            out[k] = out[k] != 0
        else:
            v = out[k]
            out[k] = jnp.where(v >= 0, v + jnp.float32(0.5), v - jnp.float32(0.5)).astype(dt)
    out["seed_t"] = (small["seed_t"] + ds).astype(small["seed_t"].dtype)
    if flag is not None:
        return instinct.finish(out, icfg), flag_all
    return instinct.finish(out, icfg)
