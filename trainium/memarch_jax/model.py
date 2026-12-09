"""Повна модель FullLM2 (Fv2moeK40h14d2560) на JAX, один чіп (W=1): forward + loss + init.

Порядок (full2.py:1547-1814, train_loss 1953-1995, fastloop loss_fn):
  emb + INDUCT_IN → light_a → +memory reads → light_b → lh=l_norm → здивування (без grad) → якорі/tau
  → heavy MoE ×L (lax.scan) → scatter_add → final → +reread (REREAD_SEP/ANCH) → hn=norm
  loss = L_main(SHORT_V, з сумішшю INDUCT_MIX)/(B·T) + 0.01·mean(aux) + 0.3·light-head CE + read_cost·cost.

params — pytree (dict) з іменами як у torch; consts — статичні (python/numpy), передаються замиканням:
  consts = {'sc': ce.short_consts(...), 'lock_bucket': np, 'lock_w': (3,7), 'ind_a': (2,)}  (lock_w/ind_a заморожені).
prep — хостова підготовка induct.induct_raw (cand, on, bk, src)."""
import dataclasses
import os

import numpy as np
import jax
import jax.numpy as jnp

from . import ce, induct, anchors, moe, memory, reread, rope, uroboros, fishki
from .light import block_attention, flex_block, init_block, post_attn, pre_attn, pre_attn_rope
from . import light as _light_mod
from .prims import argmax as _argmax, rmsnorm, dump_proof_norm, quantile as _quantile, quantile_radix as _quantile_radix
from .config import mix_w_init

F32 = jnp.float32


# ---------------------------------------------------------------- конфіги підмодулів

def mem_cfg(cfg):
    return memory.MemCfg(d=cfg.d, Fn=cfg.mem_fresh, Dn=cfg.mem_dim, Dmax=cfg.mem_dim_max, nf=2, df=64,
                         dc=cfg.d // 4, W=cfg.mem_write, K=cfg.mem_focus, seg=cfg.seg, cdt=cfg.cdt, eb=cfg.mem_eb)


def rr_cfg(cfg):
    return reread.RereadCfg(df=64, k=4, R=4, seg=cfg.seg, frac=cfg.reread_anch, cdt=cfg.cdt, eb=cfg.mem_eb)


def moe_cfg(cfg):
    # обруч: усі A=budget·T місць зайняті (top-k без порожніх) → fill = 1; місткість рахується від B·A
    fill = 1.0 if getattr(cfg, "uroboros", False) else cfg.frac / cfg.cap
    return moe.MoECfg(E=cfg.E, k=cfg.moe_k, group=cfg.moe_group, cap_align=cfg.cap_align, fill=fill,
                      fast=getattr(cfg, "moe_fast", True), a2a_chunks=getattr(cfg, "moe_a2a_chunks", 1))


def rope_cfg(cfg):
    return rope.RopeCfg(K=cfg.rope_k, links=cfg.rope_links, win=cfg.rope_win, span_cap=cfg.rope_span_cap,
                        gather_cap=cfg.rope_gather_cap or None, route=cfg.rope_route, G=cfg.rope_hier_g,
                        NB=cfg.rope_hier_nb, BM=cfg.rope_hier_bm, excl_win=cfg.rope_excl_win,
                        route_rot=cfg.rope_route_rot, rgrad=cfg.rope_rgrad, chunk=cfg.rope_chunk,
                        route_lazy=cfg.rope_route_lazy, dense_read=cfg.rope_dense_read, route_bf16=cfg.rope_route_bf16, pallas=cfg.rope_pallas,
                        read=getattr(cfg, "rope_read", "v3"), mass_pos=bool(getattr(cfg, "remind", False)),
                        v4_qb=int(getattr(cfg, "rope_v4_qb", 0)), v4_prefix=bool(getattr(cfg, "rope_v4_prefix", False)),
                        mgrad=bool(getattr(cfg, "remind", False)) and getattr(cfg, "remind_use_w", 0.0) > 0,
                        pv=str(getattr(cfg, "rope_pv", "f32")), share=bool(getattr(cfg, "rope_share", True)),
                        v5_nodiv=bool(getattr(cfg, "rope_v5_nodiv", False)),
                        v5_groups=int(getattr(cfg, "rope_v5_groups", 1)),
                        row_loop=bool(getattr(cfg, "row_loop", False)),
                        ptr_copy=bool(getattr(cfg, "ptr_copy", False)),
                        ptr_min_dist=int(getattr(cfg, "ptr_min_dist", 6)),
                        ptr_rtr=bool(getattr(cfg, "ptr_rtr", False)),
                        ptr_heads=tuple(int(h) for h in getattr(cfg, "ptr_rope_heads", (7, 9))))


def init_tau(cfg, tau=7.5):
    """Початковий стан порогів: скаляр (як було) або (2,) = [tau важких якорів, rope_tau] при cfg.rope;
    (3,) = [.., rope_qtau] при cfg.rope_qfrac < 1 (поріг слів, що читають трос)."""
    if not getattr(cfg, "rope", False):
        return jnp.asarray(tau, F32)
    if getattr(cfg, "rope_qfrac", 1.0) < 1.0:
        return jnp.asarray([tau, cfg.rope_tau0, cfg.rope_qtau0], F32)
    return jnp.asarray([tau, cfg.rope_tau0], F32)


def moe_h2(cfg):
    """Ширина експерта relu2 (BankMoE): hid = 2·d·2//k, h2 = 3·hid//2."""
    return 3 * (2 * cfg.d * 2 // cfg.moe_k) // 2


# ---------------------------------------------------------------- сталі

def build_consts(cfg, counts, lock_trust, ptr_flags=None, ptr_remap=None, ptr_ids_du=None, ptr_flags2=None):
    """Сталі моделі з частот слів (numpy) і LOCK_TRUST (3,7)."""
    lt = np.asarray(lock_trust, np.float32)
    out = dict(sc=ce.short_consts(counts, cfg.V, cfg.short_v, cfg.rare_cap),
               lock_bucket=induct.lock_bucket(counts, cfg.V),
               lock_w=jnp.asarray(lt).astype(cfg.cdt), ind_a=jnp.ones((2,), cfg.cdt))
    if ptr_flags is not None:
        out["ptr_flags"] = jnp.asarray(ptr_flags, jnp.uint8)[:cfg.V]
    if ptr_remap is not None:
        out["ptr_remap"] = jnp.asarray(ptr_remap, jnp.int32)[:, :cfg.V]
    if ptr_ids_du is not None:
        out["ptr_ids_du"] = jnp.asarray(ptr_ids_du, jnp.int32)[:2]
    if ptr_flags2 is not None:
        out["ptr_flags2"] = jnp.asarray(ptr_flags2, jnp.uint8)[:cfg.V]
    return out


def make_prep(x, cfg, consts):
    """Хостова підготовка (CPU_PREP): induct_raw → dict jnp-масивів."""
    cand, on, bk, src = induct.induct_raw(np.asarray(x), cfg.V, consts["lock_bucket"])
    return dict(cand=jnp.asarray(cand, jnp.int32), on=jnp.asarray(on), bk=jnp.asarray(bk, jnp.int32),
                src=jnp.asarray(src, jnp.int32))


# ---------------------------------------------------------------- init (ті самі розподіли, що в torch)

def _lin(k, out, inp):
    b = 1.0 / np.sqrt(inp)
    return jax.random.uniform(k, (out, inp), F32, -b, b)


def init_params(key, cfg, lock_trust=None):
    """Нові ваги (новий seed, розподіли torch): Embedding N(0,1), Linear U(±1/√in) (і зсув), RMSNorm 1,
    head[V-1]=0, експерти N·d^-½ / N·h2^-½·½, offset N·0.02, dim_weight −0.5, ind_in_g −2, mix_w з LOCK_TRUST.
    Усі float-листки у cfg.cdt (BF16_ALL)."""
    d, V, E, L = cfg.d, cfg.V, cfg.E, cfg.heavy
    ks = iter(jax.random.split(key, 64))
    nk = lambda: next(ks)
    h2 = moe_h2(cfg)
    head = jax.random.uniform(nk(), (V, d), F32, -1 / np.sqrt(d), 1 / np.sqrt(d)).at[V - 1].set(0)
    blocks = lambda n: [init_block(nk(), cfg) for _ in range(n)]
    dc, df = d // 4, 64
    ub = lambda k, n, inp: jax.random.uniform(k, (n,), F32, -1 / np.sqrt(inp), 1 / np.sqrt(inp))
    mem = {"norm_w.weight": jnp.ones(d), "face.weight": _lin(nk(), df, d), "content.weight": _lin(nk(), d, d),
           "importance.weight": _lin(nk(), 1, d), "importance.bias": ub(nk(), 1, d),
           "gate.weight": _lin(nk(), 1, 2 * d), "gate.bias": ub(nk(), 1, 2 * d),
           "down.weight": _lin(nk(), dc, d), "up.weight": _lin(nk(), d, dc), "norm_r.weight": jnp.ones(d),
           "norm_c.weight": jnp.ones(d), "query.weight": _lin(nk(), df, d), "value.weight": _lin(nk(), d, d),
           "out.weight": _lin(nk(), d, d), "dim_weight": jnp.asarray(-0.5, F32),
           "focus_gate.weight": _lin(nk(), 1, 2 * d), "focus_gate.bias": ub(nk(), 1, 2 * d)}
    rr = {"norm.weight": jnp.ones(d), "query.weight": _lin(nk(), df, d),
          "offset": jax.random.normal(nk(), (4, 128), F32) * 0.02,
          "halt_v.weight": _lin(nk(), 1, 128), "halt_v.bias": ub(nk(), 1, 128), "halt_h.weight": _lin(nk(), 1, d),
          "recog_r.weight": _lin(nk(), df, 128), "recog_c.weight": _lin(nk(), df, d), "out.weight": _lin(nk(), d, 128)}
    heavy = {"norm": jnp.ones((L, d)),
             "router": jax.random.uniform(nk(), (L, E, d), F32, -1 / np.sqrt(d), 1 / np.sqrt(d)),
             "up": jax.random.normal(nk(), (L, E, d, h2), F32) * d ** -0.5,
             "down": jax.random.normal(nk(), (L, E, h2, d), F32) * h2 ** -0.5 * 0.5}
    lt = np.ones((3, 7), np.float32) if lock_trust is None else np.asarray(lock_trust, np.float32)
    p = dict(emb=jax.random.normal(nk(), (V, d), F32), book=jax.random.normal(nk(), (V, 128), F32),
             light_a=blocks(cfg.light_a), light_b=blocks(cfg.light_b), final=blocks(cfg.final),
             memory=mem, reread=rr, l_norm=jnp.ones(d), l_head0=_lin(nk(), 128, d), l_head1=_lin(nk(), V, 128),
             heavy=heavy, norm=jnp.ones(d), head=head, ind_in_g=jnp.full((3,), -2.0, F32),
             mix_w=jnp.asarray(mix_w_init(lt)))
    if getattr(cfg, "fish_n", 0) > 0:               # фішки замість важких MoE-шарів
        del p["heavy"]
        p["fish"] = fishki.init(nk(), cfg)
        p["fish_router"] = jnp.zeros((d, cfg.fish_kinds), F32)
        if getattr(cfg, "fish_moe", 0) > 0:
            del p["fish_router"]
            p["fish_moe_router"] = fishki.moe_init_router(nk(), cfg)
    if getattr(cfg, "rope", False):                 # вагонетка замість mem2 і перечитування (book — лише для reread)
        for name in ("memory", "reread", "book"):
            del p[name]
    if getattr(cfg, "prev_in", False):
        p["prev_g"] = jnp.full((1,), -1.0, F32)
    if getattr(cfg, "uroboros", False):
        p["hoop"] = uroboros.init(nk(), d)        # ключ параметрів лишається "hoop": сумісність зі старими ckpt
    return jax.tree_util.tree_map(lambda a: a.astype(cfg.cdt), p)


# ---------------------------------------------------------------- remat (jax.checkpoint по блоках)

# Мітки checkpoint_name: moe.py (агент MoE) — виходи обох a2a і dispatch; light.py/attn.py — легкі блоки.
MOE_SAVE_NAMES = ("moe_a2a_in", "moe_a2a_out", "moe_disp")
LIGHT_SAVE_NAMES = ("light_o", "light_up", "attn_out")


class LightSplit:
    """Режим легкого блоку «увага поза checkpoint»: pre_attn і post_attn — окремі jax.checkpoint (policy),
    а увага (splash, свій custom_vjp) — без remat, тож її залишки (q,k,v,out,lse) зберігаються і splash fwd
    не перераховується в bwd. Математика та сама (ті самі функції, лише інша межа checkpoint)."""

    def __init__(self, policy):
        self.policy = policy


def _policies():
    cp = jax.checkpoint_policies
    moe_save = cp.save_only_these_names(*MOE_SAVE_NAMES)
    return {"nothing": cp.nothing_saveable, "dots": cp.dots_saveable,
            "dots_nobatch": cp.dots_with_no_batch_dims_saveable,
            "moe_save": moe_save,
            # підмножини MOE_SAVE_NAMES — менше збережених залишків heavy (для B=5/6)
            "moe_save_out": cp.save_only_these_names("moe_a2a_out"),
            "moe_save_a2a": cp.save_only_these_names("moe_a2a_in", "moe_a2a_out"),
            "moe_save_disp": cp.save_only_these_names("moe_disp", "moe_a2a_out"),
            "light_save_noattn": LightSplit(cp.save_only_these_names("light_o", "light_up")),
            "moe_save_dots": cp.save_from_both_policies(moe_save, cp.dots_with_no_batch_dims_saveable),
            "light_save": LightSplit(cp.save_only_these_names(*LIGHT_SAVE_NAMES)),
            "light_save_dots": LightSplit(cp.save_from_both_policies(
                cp.save_only_these_names(*LIGHT_SAVE_NAMES), cp.dots_with_no_batch_dims_saveable))}


# назва → (light, heavy, memory); кожне: False (без checkpoint) | True (нічого не зберігати) | назва policy
REMAT_POLICIES = {
    "none": (False, False, False),
    "heavy": (False, True, True),            # MoE-шари (scan) і сегменти пам'яті; легкі — без remat
    "all": (True, True, True),               # усе перераховується в bwd
    "dots_saveable": ("dots", "dots", "dots"),            # зберігаємо результати матмулів
    # design §4: light — dots без batch-вимірів, heavy/mem — нічого. Увага: splash (custom call) і решта
    # легкого блоку все одно перераховуються, тому на TPU ≈ "all" (824 ms) — див. decisions.md.
    "dots_nobatch": ("dots_nobatch", True, True),
    "dots_nobatch_all": ("dots_nobatch", "dots_nobatch", "dots_nobatch"),   # policy доходить і до heavy/mem
    # звіт prof_b4_all п.1+п.5: heavy зберігає виходи a2a і dispatch; легкі — splash поза remat + light_*;
    "moe_save": ("light_save", "moe_save", True),
    "moe_save_dots": ("light_save_dots", "moe_save_dots", True),           # + dots без batch-вимірів
    "moe_save_heavy": (False, "moe_save", True),
    # економніші варіанти moe_save (менше temps → більший B): heavy зберігає лише частину назв
    "moe_save_out": ("light_save", "moe_save_out", True),
    "moe_save_a2a": ("light_save", "moe_save_a2a", True),
    "moe_save_disp": ("light_save", "moe_save_disp", True),
    "moe_save_lite": ("light_save_noattn", "moe_save", True),   # легкі не зберігають attn_out          # як "heavy", але heavy зберігає a2a/dispatch
}


def remat_parts(remat):
    """remat: bool (стара поведінка: True → heavy+memory) | назва з REMAT_POLICIES | (light, heavy, mem).
    → (light, heavy, mem), кожне False | True | policy-функція | LightSplit (лише light).
    Невідома назва частини — помилка (раніше кортеж з bench_tpu мовчки перетворював її на False)."""
    if remat is False or remat is None:
        return False, False, False
    if remat is True:
        return False, True, True
    parts = REMAT_POLICIES[remat] if isinstance(remat, str) else tuple(remat)
    pol = _policies()
    out = tuple(pol[x] if isinstance(x, str) else x for x in parts)
    if isinstance(out[1], LightSplit) or isinstance(out[2], LightSplit):
        raise ValueError("light_save* — лише для легких блоків")
    return out


def _light(blk, h, cfg, r, tail=False, ptr_min_dist=0, ptr_ban=None, ptr_heads=None, ptr_cons=None,
           ptr_qb=None, ptr_ban_src=None, ptr_renorm=None):
    """Легкий блок, за потреби під jax.checkpoint (r: False | True | policy | LightSplit)."""
    if ptr_min_dist <= 0:
        if r is False:
            return flex_block(blk, h, cfg, tail)
        if isinstance(r, LightSplit):
            q, k, v = jax.checkpoint(pre_attn, static_argnums=(2, 3, 4, 5), policy=r.policy)(
                blk, h, cfg, tail and getattr(cfg, "tail_qkv_pack", False),
                _light_mod._qkv_bwd_mode(cfg, tail), tail)
            a = block_attention(q, k, v, cfg, tail)
            if not tail and int(os.environ.get("RQA", "0") or "0") in (2, 3):
                a = jax.lax.stop_gradient(a)
            return jax.checkpoint(post_attn, static_argnums=(3, 4), policy=r.policy)(blk, h, a, cfg, tail)
        return jax.checkpoint(flex_block, static_argnums=(2, 3), policy=None if r is True else r)(blk, h, cfg, tail)
    if r is False:
        pre, post = pre_attn, post_attn
    else:
        pol = r.policy if isinstance(r, LightSplit) else (None if r is True else r)
        pre = jax.checkpoint(pre_attn, static_argnums=(2, 3, 4, 5), policy=pol)
        post = jax.checkpoint(post_attn, static_argnums=(3, 4), policy=pol)
    q, k, v = pre(blk, h, cfg, tail and getattr(cfg, "tail_qkv_pack", False), False, tail)
    a, ptr = block_attention(
        q, k, v, cfg, tail, ptr_min_dist=ptr_min_dist, ptr_ban=ptr_ban, ptr_heads=ptr_heads, ptr_cons=ptr_cons,
        ptr_qb=ptr_qb, ptr_ban_src=ptr_ban_src, ptr_renorm=ptr_renorm,
    )
    if not tail and int(os.environ.get("RQA", "0") or "0") in (2, 3):
        a = jax.lax.stop_gradient(a)
    return post(blk, h, a, cfg, tail), ptr


def _light_rope(blk, h, cfg, r, rp, routed=None, qmask=None, docs=None, ptr_ban=None):
    """Легкий блок із вагонеткою. Увага завжди поза зовнішнім checkpoint: її шматки вже мають свій jax.checkpoint.
    rp = (own, apos, avalid). → h, stats вагонетки."""
    if r is False:
        pre, post = pre_attn_rope, post_attn
    else:
        pol = r.policy if isinstance(r, LightSplit) else (None if r is True else r)
        pre = jax.checkpoint(pre_attn_rope, static_argnums=(2,), policy=pol)
        post = jax.checkpoint(post_attn, static_argnums=(3,), policy=pol)
    qr, kr, qu, ku, v = pre(blk, h, cfg)
    _rqa = int(os.environ.get("RQA", "0") or "0")
    if _rqa == 1:
        qr, kr, qu, ku = (jax.lax.stop_gradient(t) for t in (qr, kr, qu, ku))
    if getattr(cfg, "ptr_copy", False):
        a, share, st = rope.rope_attention(qr, kr, qu, ku, v, *rp, rope_cfg(cfg),
                                           routed=routed, qmask=qmask, docs=docs, ptr_ban=ptr_ban)
    else:
        a, share, st = rope.rope_attention(qr, kr, qu, ku, v, *rp, rope_cfg(cfg), routed=routed, qmask=qmask, docs=docs)
    if _rqa in (2, 3):
        a = jax.lax.stop_gradient(a)
    return post(blk, h, a, cfg), dict(st, rope_share=share)


def _ptr_flags(consts, cfg):
    if "ptr_flags" in consts:
        return jnp.asarray(consts["ptr_flags"], jnp.uint8)
    flags = jnp.zeros((cfg.V,), jnp.uint8)
    eos = int(getattr(cfg, "rope_doc_eos", -1))
    if 0 <= eos < cfg.V:
        flags = flags.at[eos].set(jnp.uint8(induct.PTR_BAN | induct.PTR_SKIP))
    return flags


def _ptr_remap(consts):
    if "ptr_remap" in consts and "ptr_ids_du" in consts:
        return jnp.asarray(consts["ptr_remap"], jnp.int32), jnp.asarray(consts["ptr_ids_du"], jnp.int32)
    return None, None


def _ptr_flags2(consts):
    return jnp.asarray(consts["ptr_flags2"], jnp.uint8) if "ptr_flags2" in consts else None


def _tok_extra_masks(x, f_x, f2_arr, ids_du):
    """Повертає (is_dot, is_nl, is_sent_stop, is_dig_s, is_dig_e) для x (B,T) без зайвих таблиць."""
    if f2_arr is not None:
        f2_x = f2_arr[jnp.clip(x, 0, len(f2_arr) - 1)]
        is_dot = (f2_x & jnp.uint8(induct.PTR2_DOT)) != 0
        is_nl = (f2_x & jnp.uint8(induct.PTR2_NL)) != 0
        is_sent_stop = (f2_x & jnp.uint8(induct.PTR2_SENT_STOP)) != 0
        is_dig_s = (f2_x & jnp.uint8(induct.PTR2_DIG_S)) != 0
        is_dig_e = (f2_x & jnp.uint8(induct.PTR2_DIG_E)) != 0
        return is_dot, is_nl, is_sent_stop, is_dig_s, is_dig_e
    dot_id = ids_du[0] if ids_du is not None else -1
    x_ws = (f_x & jnp.uint8(induct.PTR_WS)) != 0
    x_qm = (f_x & jnp.uint8(induct.PTR_QMARK)) != 0
    is_dot = (x == dot_id) | (((f_x & jnp.uint8(induct.PTR_PUNCT)) != 0) & ((f_x & jnp.uint8(induct.PTR_JOINER)) != 0))
    is_nl = ((f_x & jnp.uint8(induct.PTR_BAN)) != 0) & (~x_ws) & (~x_qm)
    is_sent_stop = is_nl | is_dot | x_qm
    z = jnp.zeros_like(is_dot)
    return is_dot, is_nl, is_sent_stop, z, z


def _shift_r(arr, k, pad_val=0):
    if k <= 0:
        return arr
    if k >= arr.shape[1]:
        return jnp.full_like(arr, pad_val)
    return jnp.concatenate([jnp.full((arr.shape[0], k), pad_val, arr.dtype), arr[:, :-k]], axis=1)


def _or_win(m, span=48):
    out = m
    step = 1
    while step < span:
        rem = min(step, span - step)
        out = out | _shift_r(out, rem, False)
        step += rem
    return out


def _echo_win(c_tok, x_shifts):
    out = (c_tok == x_shifts[0])
    for xs in x_shifts[1:]:
        out = out | (c_tok == xs)
    return out


def _merge_win_ptr(acc, ptr, cfg=None, x=None):
    """Обирає найкращу по вибраних головах вікна позицію за ймовірністю p_win (або s_win/консенсусом) без sort."""
    s_w, p_w, j_w = ptr
    B, H_w, T = s_w.shape
    cons_on = True if cfg is None else (H_w == 1 and bool(getattr(cfg, "ptr_cons", True)))
    w_lim = int(getattr(cfg, "ptr_win_heads", 5)) if cfg is not None else 0
    if 0 < w_lim < H_w:
        s_w, p_w, j_w = s_w[:, :w_lim], p_w[:, :w_lim], j_w[:, :w_lim]
        H_w = w_lim
    nh_cfg = tuple(int(h) for h in getattr(cfg, "ptr_next_heads", (1, 3))) if cfg is not None else ()
    is_next_h = jnp.asarray([False if cons_on else (h in nh_cfg) for h in range(H_w)], bool)
    echo_len = int(getattr(cfg, "ptr_echo_len", 6)) if (cfg is None or bool(getattr(cfg, "ptr_ban_echo", True))) else 0

    def _echo_mask(j_arr, ti_arr):
        B_ = x.shape[0]
        xj = jax.vmap(lambda xr, ir: xr[ir])(x, j_arr)
        jn = jnp.minimum(j_arr + 1, ti_arr)
        xn = jax.vmap(lambda xr, ir: xr[ir])(x, jn)
        same_tok = (xj == (x if j_arr.ndim == 2 else x[:, None, :]))
        in_rec = jnp.zeros_like(same_tok)
        for off in range(0, max(0, echo_len)):
            px = x if off == 0 else jnp.concatenate([jnp.full((B_, off), -1, x.dtype), x[:, :-off]], axis=1)
            in_rec = in_rec | (xn == (px if j_arr.ndim == 2 else px[:, None, :]))
        return same_tok & in_rec & (j_arr > 0) & (ti_arr >= 4)

    rank_p = True if (cfg is None or cons_on) else bool(getattr(cfg, "ptr_rank_prob", True))
    if H_w == 1:
        s_top, p_top, j_top = s_w[:, 0], p_w[:, 0], j_w[:, 0]
        fn_top = jnp.zeros((B, T), bool) if cons_on else jnp.broadcast_to(is_next_h[0], (B, T))
        if x is not None and echo_len > 0:
            em = _echo_mask(j_top, jnp.arange(T, dtype=jnp.int32)[None, :])
            p_top = jnp.where(em, F32(0.0), p_top)
            if not cons_on:
                s_top = jnp.where(em, F32(-1e9), s_top)
    else:
        if x is not None and echo_len > 0:
            em = _echo_mask(j_w, jnp.arange(T, dtype=jnp.int32)[None, None, :])
            p_w = jnp.where(em, F32(0.0), p_w)
            s_w = jnp.where(em, F32(-1e9), s_w)
        sc_w = p_w if rank_p else s_w
        hw = _argmax(sc_w, axis=1)
        s_top = jnp.take_along_axis(s_w, hw[:, None, :], axis=1)[:, 0]
        p_top = jnp.take_along_axis(p_w, hw[:, None, :], axis=1)[:, 0]
        j_top = jnp.take_along_axis(j_w, hw[:, None, :], axis=1)[:, 0]
        fn_top = is_next_h[hw]

    if acc is None:
        return s_top, p_top, j_top, fn_top
    s_cur, p_cur, j_cur, fn_cur = acc
    take = (p_top > p_cur) if rank_p else (s_top > s_cur)
    return (jnp.where(take, s_top, s_cur), jnp.where(take, p_top, p_cur),
            jnp.where(take, j_top, j_cur), jnp.where(take, fn_top, fn_cur))


def _combine_ptr(cfg, x, flags, win_acc, rope_ptr, bk=None, remap=None, ids_du=None, return_h02=False,
                 la1_acc=None, qban_m=None, has_any=None, has23=None, lit_in_q=None,
                 f_x=None, f2_arr=None, is_nl_x=None, is_sent_stop=None, is_dig_e=None, is_dot_x=None,
                 c_lit0=None, src0=None, c_kv=None):
    """Зводить віконний і тросовий вказівники, клаузний відкат, BPE-адаптацію та фільтри → (c_ptr, ptr_ok, take_rope, p_sel[, h02_sel, kv_cur, qb_active])."""
    B, T = x.shape
    cons_on = bool(getattr(cfg, "ptr_cons", True))
    if win_acc is None:
        win_s = jnp.zeros((B, T), F32) if cons_on else jnp.full((B, T), jnp.float32(-1e9), F32)
        win_pmax = jnp.zeros((B, T), F32)
        win_j = jnp.zeros((B, T), jnp.int32)
        win_fn = jnp.zeros((B, T), bool)
    else:
        win_s, win_pmax, win_j, win_fn = win_acc
    rank_p = bool(getattr(cfg, "ptr_rank_prob", True))
    win_ok = (win_pmax > F32(0.0)) if (cons_on or rank_p) else (win_s > jnp.float32(-1e8))
    h02_win = win_s if (win_acc is not None and cons_on) else jnp.zeros((B, T), F32)
    rtr_fb = jnp.zeros((B, T), bool)
    if rope_ptr is not None:
        if len(rope_ptr) == 2:
            j_far, p_far = rope_ptr
            j_rtr = s_rtr = None
        else:
            _, j_far, p_far, j_rtr, s_rtr = rope_ptr
        Hr = p_far.shape[1]
        rh_cfg = tuple(int(h) for h in getattr(cfg, "ptr_rope_heads", (7, 9)))
        if rh_cfg and max(rh_cfg) < Hr and len(rh_cfg) < Hr:
            rmask = jnp.asarray([h in rh_cfg for h in range(Hr)], bool)[None, :, None]
            p_far = jnp.where(rmask, p_far, F32(-1.0))
            if s_rtr is not None:
                s_rtr = jnp.where(rmask, s_rtr, F32(-1e9))
        hf = _argmax(p_far, axis=1)
        jf = jnp.take_along_axis(j_far, hf[:, None, :], axis=1)[:, 0]
        pf = jnp.take_along_axis(p_far, hf[:, None, :], axis=1)[:, 0]
        use_far = pf >= jnp.float32(getattr(cfg, "ptr_far_prob", 0.20))
        if s_rtr is not None and j_rtr is not None and bool(getattr(cfg, "ptr_rtr", False)):
            hr = _argmax(s_rtr, axis=1)
            jr = jnp.take_along_axis(j_rtr, hr[:, None, :], axis=1)[:, 0]
            sr = jnp.take_along_axis(s_rtr, hr[:, None, :], axis=1)[:, 0]
            j_rope = jnp.where(use_far, jf, jr)
            rope_ok = jnp.where(use_far, jf > 0, (sr > jnp.float32(-1e8)) & (jr > 0))
            fn_rope = ~use_far
            p_rope = jnp.where(use_far, pf, F32(0.0))
            rtr_rope = ~use_far
        else:
            j_rope = jf
            rope_ok = use_far & (jf > 0)
            fn_rope = jnp.zeros((B, T), bool)
            p_rope = pf
            rtr_rope = jnp.zeros((B, T), bool)
        take_rope = rope_ok & ((use_far & (pf > win_pmax)) | (~win_ok))
        j_ptr = jnp.where(take_rope, j_rope, win_j)
        ptr_ok = jnp.where(take_rope, rope_ok, win_ok)
        force_next = jnp.where(take_rope, fn_rope, win_fn)
        p_sel = jnp.where(take_rope, p_rope, win_pmax)
        h02_sel = jnp.where(take_rope, F32(0.0), h02_win)
        rtr_fb = take_rope & rtr_rope
    else:
        j_ptr, ptr_ok, force_next = win_j, win_ok, win_fn
        take_rope = jnp.zeros((B, T), bool)
        p_sel = win_pmax
        h02_sel = h02_win

    f_arr = jnp.asarray(flags, jnp.uint8)
    xf = f_x if f_x is not None else f_arr[jnp.clip(x, 0, cfg.V - 1)]
    x_joiner = (xf & jnp.uint8(induct.PTR_JOINER)) != 0
    x_ws = (xf & jnp.uint8(induct.PTR_WS)) != 0
    x_skip = (xf & jnp.uint8(induct.PTR_SKIP)) != 0
    x_qc = (xf & jnp.uint8(induct.PTR_QC)) != 0
    x_kv = (xf & jnp.uint8(induct.PTR_KV)) != 0

    adapt_on = bool(getattr(cfg, "ptr_adapt", True)) and remap is not None and ids_du is not None
    kv_no_nl = bool(getattr(cfg, "ptr_kv_no_nl", True))
    no_punct = bool(getattr(cfg, "ptr_no_punct", True))
    min_p = F32(getattr(cfg, "ptr_min_prob", 0.42 if cons_on else 0.32))
    qa_min_p = F32(getattr(cfg, "ptr_qa_min_prob", 0.28))
    qa_kv_min_p = F32(getattr(cfg, "ptr_qa_kv_min_prob", 0.12))
    free_bk4_min_p = F32(getattr(cfg, "ptr_free_bk4_min_prob", 0.78))

    qb_active = _or_win(qban_m, 48) if qban_m is not None else jnp.zeros((B, T), bool)
    x_kv_prev = _shift_r(x_kv, 1, False)
    x_kv_prev2 = _shift_r(x_kv, 2, False)
    kv_prompt = x_kv | ((x_ws | x_qc) & x_kv_prev) | (x_ws & x_qc & x_kv_prev2)
    prompt_ctx = qb_active | kv_prompt

    fb_k = int(getattr(cfg, "ptr_fb_k", 5)) if (getattr(cfg, "ptr_prev_fallback", True) and T >= 2) else 0
    ti = jnp.arange(T, dtype=jnp.int32)[None, :]
    cur_max = F32(getattr(cfg, "ptr_prev_cur_max", 0.42 if cons_on else 0.25))
    prev_thr = F32(getattr(cfg, "ptr_prev_thr", 0.40 if cons_on else 0.30))
    fb2_thr = F32(getattr(cfg, "ptr_fb2_thr", 0.42))
    best_fb2 = bool(getattr(cfg, "ptr_best_fb2", True))

    pk_ok_base = (xf & jnp.uint8(induct.PTR_SKIP | induct.PTR_WS | induct.PTR_BAN)) == 0
    pk_ok_kv_base = pk_ok_base | x_kv
    stop_base = (((xf & jnp.uint8(induct.PTR_BAN)) != 0) & (~x_ws)) | (
        is_sent_stop if is_sent_stop is not None else jnp.zeros((B, T), bool)
    )

    # Крок А: k=1 для з'єднувачів ('.', '_', '->', '::') ДО ptr_content_after — зберігає w0_ad для '_limit' тощо.
    if fb_k >= 1:
        p1 = _shift_r(p_sel, 1, F32(0.0))
        use_j1 = x_joiner & _shift_r(pk_ok_base, 1, False) & (p1 >= prev_thr) & (p1 > p_sel) & (ti >= 8)
        j_ptr = jnp.where(use_j1, _shift_r(j_ptr, 1, 0), j_ptr)
        force_next = jnp.where(use_j1, _shift_r(force_next, 1, False), force_next)
        p_sel = jnp.where(use_j1, p1, p_sel)
        take_rope = jnp.where(use_j1, _shift_r(take_rope, 1, False), take_rope)
        h02_sel = jnp.where(use_j1, _shift_r(h02_sel, 1, F32(0.0)), h02_sel)
        rtr_fb = jnp.where(use_j1, _shift_r(rtr_fb, 1, False), rtr_fb)
        ptr_ok = ptr_ok | use_j1
    else:
        use_j1 = jnp.zeros((B, T), bool)

    # Крок Б: ОДИН виклик ptr_content_after (без зайвого ptr_adapt до фіналу!)
    c_cur, kv_cur = induct.ptr_content_after(
        x, j_ptr, f_arr, force_next,
        remap=remap if adapt_on else None,
        is_joiner=x_joiner, ids_du=ids_du,
        return_kv=True, is_nl_x=is_nl_x if kv_no_nl else None, x_flags=xf,
    )

    # Одноразові маски валідності кандидата (0 vocab gathers у циклі fb_k!)
    prev_x = _shift_r(x, 1, 0)
    dot_id = ids_du[0] if ids_du is not None else -1
    under_id = ids_du[1] if ids_du is not None else -1
    is_ident_dot = (x == dot_id) & (~_shift_r(is_dig_e, 1, False)) if (ids_du is not None and is_dig_e is not None) else jnp.zeros((B, T), bool)

    def _c_punct_dig(c_tok):
        c_clip = jnp.clip(c_tok, 0, cfg.V - 1)
        cp = ((f_arr[c_clip] & jnp.uint8(induct.PTR_PUNCT)) != 0) if no_punct else jnp.zeros((B, T), bool)
        cd = ((f2_arr[c_clip] & jnp.uint8(induct.PTR2_DIG_S)) != 0) if f2_arr is not None else jnp.zeros((B, T), bool)
        return cp, cd

    c_p_base, c_dig_base = _c_punct_dig(c_cur)
    bad_cur = c_p_base | (is_ident_dot & c_dig_base) | (x_joiner & (c_cur == prev_x))
    eff_p_base = jnp.where(bad_cur, F32(0.0), p_sel)
    kv_base0 = kv_cur
    taken1 = use_j1 & (~bad_cur)
    bad_now = bad_cur

    # Крок В: клаузний відкат k=1..fb_k (0 vocab gathers усередині циклу!)
    if fb_k >= 1:
        has_rtr = bool(getattr(cfg, "ptr_rtr", False))
        j_base, p_base = j_ptr, p_sel
        tr_base, h02_base = take_rope, h02_sel
        rtr_base = rtr_fb
        c_base, kv_base, ok_base = c_cur, kv_cur, ptr_ok
        alive_clause = jnp.ones((B, T), bool)
        has23_m = has23 if has23 is not None else jnp.zeros((B, T), bool)
        if has_any is not None and lit_in_q is not None:
            elig_any = (~has_any) | lit_in_q | ((x_ws | x_qc) & (~has23_m))
        else:
            elig_any = jnp.ones((B, T), bool)
        best_fb_p = jnp.zeros((B, T), F32)
        x_shifts = [x if eo == 0 else _shift_r(x, eo, -1) for eo in range(min(8, T))]
        for k in range(1, min(fb_k, T - 1) + 1):
            pk_ok = _shift_r(pk_ok_kv_base if k > 1 else pk_ok_base, k, False)
            if k > 1:
                alive_clause = alive_clause & (~_shift_r(stop_base, k, True))
            j_k = _shift_r(j_base, k, 0)
            p_k = _shift_r(p_base, k, F32(0.0))
            tr_k = _shift_r(tr_base, k, False)
            h02_k = _shift_r(h02_base, k, F32(0.0))
            c_k = _shift_r(c_base, k, 0)
            kv_k = _shift_r(kv_base, k, False)
            ok_k = _shift_r(ok_base, k, False)
            bad_k = _shift_r(c_p_base, k, True) | (is_ident_dot & _shift_r(c_dig_base, k, False)) | (x_joiner & (c_k == prev_x))
            if k == 1:
                if bk is not None:
                    do_bk = (bk >= 4) & (~x_ws) & (~x_skip) & (eff_p_base < cur_max) & (kv_k | prompt_ctx)
                    if cons_on:
                        do_ws = x_ws & (eff_p_base < cur_max)
                    else:
                        bk_prev = _shift_r(bk, 1, 99)
                        do_ws = x_ws & (bk_prev <= 3) & (eff_p_base < cur_max)
                else:
                    do_bk = jnp.zeros((B, T), bool)
                    do_ws = jnp.zeros((B, T), bool)
                trig = do_bk | do_ws
                thr_k = jnp.where(qb_active & kv_k, qa_kv_min_p, prev_thr)
                echo_ok = jnp.ones((B, T), bool)
                beat_ok = (p_k > eff_p_base) | (qb_active & kv_k & (~kv_base0) & (eff_p_base < cur_max))
                ti_ok = ti >= 8
                can_take = ~taken1
            else:
                ws_ov = x_ws & qb_active & kv_k & (~has23_m) & ((~kv_base0) | (p_k > eff_p_base))
                base_weak = (eff_p_base < cur_max) | ws_ov
                j_trig = x_joiner & (eff_p_base < cur_max)
                trig = alive_clause & elig_any & ((base_weak & (kv_k | prompt_ctx)) | j_trig)
                thr_k = jnp.where(qb_active & kv_k, qa_kv_min_p, fb2_thr)
                echo_ok = ~_echo_win(c_k, x_shifts)
                qa_kv_beat = qb_active & kv_k & (~kv_base0) & (eff_p_base < cur_max)
                beat_ok = (p_k > eff_p_base) | ws_ov | qa_kv_beat
                ti_ok = ti >= (8 + k)
                if best_fb2:
                    sc_k = p_k + jnp.where(qb_active & kv_k, F32(0.25), F32(0.0))
                    can_take = (~taken1) & (sc_k > best_fb_p)
                else:
                    can_take = ~taken1
            use_k = can_take & pk_ok & trig & (p_k >= thr_k) & beat_ok & (~bad_k) & echo_ok & ti_ok & ok_k
            j_ptr = jnp.where(use_k, j_k, j_ptr)
            p_sel = jnp.where(use_k, p_k, p_sel)
            take_rope = jnp.where(use_k, tr_k, take_rope)
            h02_sel = jnp.where(use_k, h02_k, h02_sel)
            if has_rtr:
                rtr_fb = jnp.where(use_k, _shift_r(rtr_base, k, False), rtr_fb)
            c_cur = jnp.where(use_k, c_k, c_cur)
            kv_cur = jnp.where(use_k, kv_k, kv_cur)
            ptr_ok = ptr_ok | use_k
            bad_now = jnp.where(use_k, False, bad_now)
            if k == 1:
                taken1 = taken1 | (use_k & (p_k >= cur_max))
                if best_fb2:
                    sc1 = p_k + jnp.where(qb_active & kv_k, F32(0.25), F32(0.0))
                    best_fb_p = jnp.where(use_k, sc1, best_fb_p)
            elif best_fb2:
                sc_k = p_k + jnp.where(qb_active & kv_k, F32(0.25), F32(0.0))
                best_fb_p = jnp.where(use_k, sc_k, best_fb_p)
            else:
                taken1 = taken1 | use_k

    # Опціональний резерв la1 (вимкнено за замовчуванням: ptr_la1_heads=())
    if la1_acc is not None and bool(getattr(cfg, "ptr_la1_heads", ())):
        _, p_la1, j_la1, _ = la1_acc
        c_la1, kv_la1 = induct.ptr_content_after(
            x, j_la1, f_arr, jnp.zeros((B, T), bool),
            remap=remap if adapt_on else None,
            is_joiner=x_joiner, ids_du=ids_du,
            return_kv=True, is_nl_x=is_nl_x if kv_no_nl else None, x_flags=xf,
        )
        la1_p, _ = _c_punct_dig(c_la1)
        eff_p_cur = jnp.where(bad_now, F32(0.0), p_sel)
        ws_thr = F32(getattr(cfg, "ptr_la1_ws_thr", 0.50))
        la1_w = F32(getattr(cfg, "ptr_la1_w", 0.90))
        sc_la1 = p_la1 * la1_w
        allow_ws = x_ws & (~kv_cur) & (~has23 if has23 is not None else jnp.ones((B, T), bool))
        empty_ok = ((~has_any) | lit_in_q) if (has_any is not None and lit_in_q is not None) else jnp.ones((B, T), bool)
        use_la1 = qb_active & kv_la1 & (~la1_p) & (j_la1 > 0) & (sc_la1 >= min_p) & (((eff_p_cur < min_p) & empty_ok) | (allow_ws & (p_la1 >= ws_thr)))
        j_ptr = jnp.where(use_la1, j_la1, j_ptr)
        force_next = jnp.where(use_la1, False, force_next)
        p_sel = jnp.where(use_la1, sc_la1, p_sel)
        take_rope = jnp.where(use_la1, False, take_rope)
        h02_sel = jnp.where(use_la1, F32(0.0), h02_sel)
        rtr_fb = jnp.where(use_la1, False, rtr_fb)
        c_cur = jnp.where(use_la1, c_la1, c_cur)
        kv_cur = jnp.where(use_la1, kv_la1, kv_cur)
        ptr_ok = ptr_ok | use_la1
        bad_now = jnp.where(use_la1, False, bad_now)

    # Поширення існуючого 2/3-грамного KV буквального замка (з prep['src']) у межах клаузи (k=1..2)
    if bool(getattr(cfg, "ptr_lit_kv_fb", True)) and src0 is not None and has23 is not None and c_kv is not None and T >= 2:
        lit_in_q_m = lit_in_q if lit_in_q is not None else jnp.zeros((B, T), bool)
        lit_kv_ok = has23 & c_kv & (~lit_in_q_m)
        s1 = jnp.minimum(src0 + 1, ti)
        s2 = jnp.minimum(src0 + 2, ti)
        t1 = jax.vmap(lambda xr, ir: xr[ir])(x, s1)
        t2 = jax.vmap(lambda xr, ir: xr[ir])(x, s2)
        f_t1 = jax.vmap(lambda fr, ir: fr[ir])(xf, s1)
        t1_skip = (f_t1 & jnp.uint8(induct.PTR_SKIP)) != 0
        t1_nl = jax.vmap(lambda nr, ir: nr[ir])(is_nl_x, s1) if is_nl_x is not None else jnp.zeros((B, T), bool)
        c_lkv = jnp.where(t1_skip, t2, t1)
        f_lkv = jnp.where(t1_skip, jax.vmap(lambda fr, ir: fr[ir])(xf, s2), f_t1)
        lkv_p = ((f_lkv & jnp.uint8(induct.PTR_PUNCT)) != 0) if no_punct else jnp.zeros((B, T), bool)
        lkv_ok = lit_kv_ok & (~t1_nl) & (~lkv_p) & (c_lkv > 0)
        eff_now = jnp.where(bad_now, F32(0.0), p_sel)
        need_l = ((eff_now < min_p) | (x_ws & (~kv_cur))) & ((~has23) | lit_in_q_m)
        bk_ok_l = (bk >= 4) if bk is not None else jnp.zeros((B, T), bool)
        ctx_ok_l = x_ws | bk_ok_l | x_qc
        alive_l = jnp.ones((B, T), bool)
        taken_l = jnp.zeros((B, T), bool)
        for k in range(1, min(3, T - 1) + 1):
            if k > 1:
                alive_l = alive_l & (~_shift_r(stop_base, k, True))
            ck_l = _shift_r(c_lkv, k, 0)
            use_l = (~taken_l) & alive_l & need_l & ctx_ok_l & _shift_r(lkv_ok, k, False)
            c_cur = jnp.where(use_l, ck_l, c_cur)
            p_sel = jnp.where(use_l, F32(0.60), p_sel)
            h02_sel = jnp.where(use_l, F32(0.60), h02_sel)
            kv_cur = jnp.where(use_l, True, kv_cur)
            take_rope = jnp.where(use_l, False, take_rope)
            ptr_ok = ptr_ok | use_l
            bad_now = jnp.where(use_l, False, bad_now)
            taken_l = taken_l | use_l

    # Для з'єднувачів ('.'/'_'): якщо ptr слабкий, а в t-1 був буквальний замок на '.X'/'_X' (0 зайвих gather remap!)
    if bool(getattr(cfg, "ptr_lit_joiner_k1", True)) and adapt_on and c_lit0 is not None and has_any is not None and has23 is not None and T >= 2:
        eff_now2 = jnp.where(bad_now, F32(0.0), p_sel)
        c_prev_lit = _shift_r(c_lit0, 1, 0)
        on_prev_lit = _shift_r(has_any, 1, False)
        if f2_arr is not None:
            f2_pl = f2_arr[jnp.clip(c_prev_lit, 0, len(f2_arr) - 1)]
            can_ad = ((x == dot_id) & ((f2_pl & jnp.uint8(induct.PTR2_LEAD_DOT)) != 0)) | (
                (x == under_id) & ((f2_pl & jnp.uint8(induct.PTR2_LEAD_UND)) != 0)
            )
        else:
            can_ad = induct.ptr_adapt(c_prev_lit, x, remap, x_joiner, dot_id, under_id) != c_prev_lit
        use_lj = x_joiner & (~has23) & (eff_now2 < min_p) & on_prev_lit & can_ad
        c_cur = jnp.where(use_lj, c_prev_lit, c_cur)
        p_sel = jnp.where(use_lj, F32(0.60), p_sel)
        h02_sel = jnp.where(use_lj, F32(0.60), h02_sel)
        take_rope = jnp.where(use_lj, False, take_rope)
        ptr_ok = ptr_ok | use_lj

    c_ptr = induct.ptr_adapt(c_cur, x, remap, x_joiner, dot_id, under_id) if adapt_on else c_cur

    c_p_fin, c_dig_fin = _c_punct_dig(c_ptr)
    bad_fin = c_p_fin | (is_ident_dot & c_dig_fin) | (x_joiner & ((c_cur == prev_x) | (c_ptr == prev_x)))
    in_struct = qb_active | kv_prompt | kv_cur | x_joiner | x_ws | x_qc
    if is_dot_x is not None:
        # 1D-фільтр переносу через крапку в неструктурованій прозі (без додаткової маски у вікні attn!)
        j_prev_dot = (j_ptr > 0) & jax.vmap(lambda dr, ir: dr[ir])(is_dot_x, jnp.maximum(j_ptr - 1, 0))
        bad_fin = bad_fin | (j_prev_dot & (~in_struct) & (~take_rope))
    eff_p = jnp.where(bad_fin, F32(0.0), p_sel)

    bk_free = ((bk >= 4) & (~in_struct)) if bk is not None else jnp.zeros((B, T), bool)
    win_min = jnp.where(qb_active & kv_cur, qa_kv_min_p,
              jnp.where(qb_active, qa_min_p,
              jnp.where(bk_free, free_bk4_min_p, min_p)))
    far_min_p = F32(getattr(cfg, "ptr_far_min_prob", 0.32))
    eff_min = jnp.where(take_rope, far_min_p, win_min)
    thr_ok = (eff_p >= eff_min) | rtr_fb
    ptr_ok = ptr_ok & thr_ok & (c_ptr > 0)
    if return_h02:
        return c_ptr, ptr_ok, take_rope, p_sel, h02_sel, kv_cur, qb_active
    return c_ptr, ptr_ok, take_rope, p_sel


# ---------------------------------------------------------------- forward

def forward_trunk(params, consts, x, prep, tau, cfg, train=True, remat=False, dist=None, _stop=None, _h_emb=None):
    """Trainium-порт (16.11): ПЕРША половина forward — усе до фішок/важких (стовбур: emb, замки, light_a, трос,
    light_b, здивування). → dict стану для forward_tail. Математика та сама, що була в forward (лише розріз).
    x (B,T) int.
    dist — None (W=1) або dist.Dist (усередині shard_map): шардовані рядки словника, EP-обмін, спільний tau."""
    p = params
    take = None if (dist is None or dist.vocab is None) else dist.vocab.take   # vocab=None: лише спільний поріг (meshstep)
    vocab = None if dist is None else dist.vocab
    exchange = moe.IDENTITY if dist is None else dist.exchange
    qhook = None if dist is None else dist.quantile_hook
    B, T = x.shape
    cdt = cfg.cdt
    use_rope = getattr(cfg, "rope", False)
    rope_tau_new = None
    qf = getattr(cfg, "rope_qfrac", 1.0) if use_rope else 1.0
    rope_qtau = rope_qtau_new = None
    if use_rope:                                      # стан порогів (2,) або (3,): див. init_tau
        if qf < 1.0:
            rope_qtau = tau[2]
        tau, rope_tau = tau[0], tau[1]
    r_light, r_heavy, r_mem = remat_parts(remat)
    if getattr(cfg, "trunk_attn", ""):               # сесія 12: своя реалізація уваги легких блоків стовбура
        cfg = dataclasses.replace(cfg, attn_impl=cfg.trunk_attn)
        if (os.environ.get("R4P", "0") == "1" and getattr(cfg, "ptr_copy", False)
                and cfg.trunk_attn in ("trunk_fast", "trunk_fast_r4")):
            # R4P (лише з ptr_copy): блоки запитів window/4 — та сама f32-увага з меншою кількістю замаскованих оцінок
            cfg = dataclasses.replace(cfg, attn_impl="trunk_fast_r4nd" if os.environ.get("NDP", "0") == "1" else "trunk_fast_r4")
    quant = _quantile_radix if getattr(cfg, "rope_quantile_radix", False) else _quantile
    notopk = bool(getattr(cfg, "rope_anchor_notopk", False))
    stats = {}
    if _h_emb is not None:
        h = _h_emb.astype(cdt)
    else:
        h = (p["emb"][x] if take is None else take(p["emb"], x)).astype(cdt)
    # --- INDUCT=lock: суміш і вхід
    cand, on, bk, src = prep["cand"], prep["on"], prep["bk"], prep["src"]
    lock_w = consts["lock_w"]
    val = induct.induct_val(on, bk, lock_w)
    ptr_on = bool(getattr(cfg, "ptr_copy", False))
    ptr_d = int(getattr(cfg, "ptr_min_dist", 6)) if ptr_on else 0
    ptr_h = int(getattr(cfg, "ptr_win_heads", 5)) if (ptr_on and not bool(getattr(cfg, "ptr_all_win", False))) else 0
    ptr_cons = None
    qban_m = None
    if ptr_on:
        p_flags = _ptr_flags(consts, cfg)
        ptr_remap, ptr_du = _ptr_remap(consts)
        f_x0 = p_flags[jnp.clip(x, 0, cfg.V - 1)]
        ptr_ban = (f_x0 & jnp.uint8(induct.PTR_BAN)) != 0
        if bool(getattr(cfg, "ptr_ban_echo", True)):
            is_qm = (f_x0 & jnp.uint8(induct.PTR_QMARK)) != 0
            qspan = int(getattr(cfg, "ptr_qspan", 16))
            if qspan > 1:
                is_nl_q_eos = ((f_x0 & jnp.uint8(induct.PTR_BAN)) != 0) & ((f_x0 & jnp.uint8(induct.PTR_WS)) == 0)
                is_dot = (x == ptr_du[0]) if ptr_du is not None else False
                not_stop = ~(is_nl_q_eos | is_dot)
                _shl = lambda a, k_, v_: (jnp.concatenate([a[:, k_:], jnp.full((B, k_), v_, bool)], axis=1)
                                          if k_ < a.shape[1] else jnp.full_like(a, v_))
                qban_m = _shl(is_qm, 1, False)
                prop = not_stop
                step = 1
                while step < qspan:
                    rem = min(step, qspan - step)
                    qban_m = qban_m | (prop & _shl(qban_m, rem, False))
                    if step + rem < qspan:
                        prop = prop & _shl(prop, rem, False)
                    step += rem
            else:
                qban_m = jnp.concatenate([is_qm[:, 1:], jnp.zeros((B, 1), bool)], axis=1)
            ptr_ban = ptr_ban | qban_m
        if bool(getattr(cfg, "ptr_cons", True)):
            wh = tuple(float(w) for w in getattr(cfg, "ptr_win_weights", (1.0, 1.0, 1.0, 1.0, 0.5)))
            if 0 < ptr_h < len(wh):
                wh = wh[:ptr_h]
            nh = tuple(int(h) for h in getattr(cfg, "ptr_next_heads", (1, 3)))
            ptr_cons = (wh, nh, float(getattr(cfg, "ptr_cons_alpha", 0.7)))
        has_lb_win = ((not use_rope and len(p["light_b"]) > 0)
                      or (use_rope and bool(cfg.rope_layers) and cfg.rope_layers < len(p["light_b"])))
        sink_w = float(getattr(cfg, "ptr_sink_w", 0.0))
        qb_w_c = float(getattr(cfg, "ptr_qb_w", 0.0))
        floor_c = float(getattr(cfg, "ptr_renorm_floor", 0.25))
        ptr_renorm = (sink_w, qb_w_c, floor_c) if (sink_w != 0.0 or qb_w_c != 0.0) else None
        ptr_qb_arg = qban_m if (ptr_renorm is not None and qb_w_c != 0.0 and qban_m is not None) else None
        p_flags2 = _ptr_flags2(consts)
        is_dot_tok, is_nl_x, is_sent_stop_m, _, is_dig_e = _tok_extra_masks(x, f_x0, p_flags2, ptr_du)
        ptr_ban_src = is_dot_tok if bool(getattr(cfg, "ptr_ban_dot_nxt", False)) else None
        la1_h = tuple(int(hi) for hi in getattr(cfg, "ptr_la1_heads", ()))
        win_acc, la1_acc, rope_ptr = None, None, None
    else:
        c1, g, st_mix = induct.induct_mix(cand, on, bk, p["mix_w"])
        stats.update(st_mix)
    stats["trust"] = jnp.mean(lock_w.astype(F32))
    h0 = h
    h = induct.induct_in(h, val, src, p["ind_in_g"], one_gather=(ptr_on and os.environ.get("RIG", "0") == "1"))
    if getattr(cfg, "prev_in", False):                # ПРОПОЗИЦІЯ (вимкнено): слово знає попереднє слово (як 2-слівний замок)
        pg = jax.nn.sigmoid(p["prev_g"].astype(F32)).astype(h.dtype)
        h = h + pg * jnp.concatenate([jnp.zeros_like(h0[:, :1]), h0[:, :-1]], 1)
    if _stop == "emb":                                 # профіль (trn/trunk_prof.py): таблиця слів + замки
        return h
    # --- легкі до пам'яті
    cfg_la = cfg
    if os.environ.get("RLW", "0") == "1" and cfg.window >= 2048 and len(p["light_a"]) >= 2:
        # RLW=1: звужене вікно window//2 на light_a (2 стекові шари зберігають повне поле 2048; light_b[1] ptr_cons — повне window)
        cfg_la = dataclasses.replace(cfg_la, window=cfg.window // 2)
    rlf_mode = os.environ.get("RLF", "0")
    if rlf_mode in ("1", "2"):
        # RLF=1: light_a без FFN (light_b зберігають повний FFN); RLF=2: усі легкі без FFN (як light_noffn)
        cfg_la = dataclasses.replace(cfg_la, light_noffn=True)
    if rlf_mode == "2":
        cfg = dataclasses.replace(cfg, light_noffn=True)
    for li, blk in enumerate(p["light_a"]):
        if ptr_on and (bool(getattr(cfg, "ptr_all_win", False)) or (not has_lb_win and li == len(p["light_a"]) - 1)):
            h, ptr_l = _light(blk, h, cfg_la, r_light, ptr_min_dist=ptr_d, ptr_ban=ptr_ban, ptr_heads=ptr_h, ptr_cons=ptr_cons,
                              ptr_qb=ptr_qb_arg, ptr_ban_src=ptr_ban_src, ptr_renorm=ptr_renorm)
            win_acc = _merge_win_ptr(win_acc, ptr_l, cfg=cfg, x=x)
        elif ptr_on and has_lb_win and la1_h and li == len(p["light_a"]) - 1:
            h, ptr_la1 = _light(blk, h, cfg_la, r_light, ptr_min_dist=ptr_d, ptr_ban=ptr_ban, ptr_heads=la1_h, ptr_cons=None,
                                ptr_qb=ptr_qb_arg, ptr_renorm=ptr_renorm)
            la1_cfg = dataclasses.replace(cfg, ptr_cons=False, ptr_win_heads=0, ptr_next_heads=(), ptr_rank_prob=True)
            la1_acc = _merge_win_ptr(None, ptr_la1, cfg=la1_cfg, x=x)
        else:
            h = _light(blk, h, cfg_la, r_light)
    h_a = h                                           # для голови обруча при uroboros_at="light_a"
    if _stop == "light_a":
        return h
    # --- пам'ять: вагонетка (cfg.rope) замість mem2 і перечитування, інакше — як було
    if use_rope:
        # якорі — здивування легкої голови після light_a; порядок як у full2: спершу оновлення порогу, потім маска
        sr = ce.surprise(rmsnorm(h, p["l_norm"]), p["l_head0"], p["l_head1"], x, cfg.ce_chunk, vocab,
                         vocab_loop=bool(getattr(cfg, "ptr_copy", False)))
        rope_tau_new = rope_tau
        if train:
            q = quant(sr[:, 1:].reshape(-1)[:100_000], 1 - (getattr(cfg, "rope_frac", 0.0) or cfg.frac))
            q = q if qhook is None else qhook(q)
            rope_tau_new = (rope_tau * 0.9 + 0.1 * q).astype(F32)
        rope_cap_eff = getattr(cfg, "rope_cap", 0.0) or cfg.cap
        if (os.environ.get("RAC", "0") == "1" and getattr(cfg, "rope_cap", 0.0) == 0.0
                and (getattr(cfg, "rope_frac", 0.0) or cfg.frac) <= 0.0625):
            # RAC=1: при frac ≤ 0.0625 (~512 якорів) стеля 0.125 (A=1024) дає 2× запас без втрати жодного якоря
            rope_cap_eff = min(rope_cap_eff, 0.125)
        rp = rope.anchors_from_surprise(sr, rope_tau_new, max(1, round(T * rope_cap_eff)),
                                        top=bool(getattr(cfg, "rope_anchor_top", False)), notopk=notopk)
        stats["rope_anchors"] = rp[2].astype(F32).sum(1).mean() / T
        if _stop == "anchors":                         # + здивування легкої голови, квантиль, якорі
            return h, sr, rp
        # ДІАГНОСТИКА (без впливу на навчання): чи бачить маршрутизація слова голок. Ключі голок — токени
        # [k0, k0+512). key_link — частка таких слів у перших rope_links словах шматка свого якоря (лише їх бачить
        # пошук), key_anch — частка, що самі є якорями. Гіпотеза 13.11: у тексті/посеред рядка key_link ≈ 0.3–0.5.
        if getattr(cfg, "rope_key_diag", False):                # --rope_key_diag (вимкнено = як було)
            _k0 = int(getattr(cfg, "remind_tok0", 1000))
            _own, _apos = rp[0], rp[1]
            _isk = jax.lax.stop_gradient((x >= _k0) & (x < _k0 + 512))
            _a = jnp.take_along_axis(_apos, jnp.clip(_own, 0, _apos.shape[1] - 1), axis=1)
            _t = jnp.arange(T, dtype=jnp.int32)[None, :]
            _n = jnp.maximum(_isk.astype(F32).sum(), 1.0)
            stats["rope_key_link"] = (_isk & (_own >= 0) & (_t - _a < cfg.rope_links)).astype(F32).sum() / _n
            stats["rope_key_anch"] = (_isk & (_own >= 0) & (_t == _a)).astype(F32).sum() / _n
        qmask = None
        docs = None
        if getattr(cfg, "rope_doc_eos", -1) >= 0:              # межа документа для троса (лише маска вибору якорів)
            docs = jax.lax.stop_gradient(jnp.cumsum((x == cfg.rope_doc_eos).astype(jnp.int32), axis=1))
        if qf < 1.0:
            # ROPE_QFRAC (як full2, 10.11): трос читають лише слова зі здивуванням sr >= порога; решта — лише вікно.
            # Поріг — EMA квантиля (1-qf) у навчанні, заморожений в оцінці (причинно, як rope_tau)
            rope_qtau_new = rope_qtau
            if train:
                qq = quant(sr[:, 1:].reshape(-1)[:100_000], 1 - qf)
                qq = qq if qhook is None else qhook(qq)
                rope_qtau_new = (rope_qtau * 0.9 + 0.1 * qq).astype(F32)
            qmask = jax.lax.stop_gradient(sr >= rope_qtau_new)
            stats["rope_qfrac_real"] = qmask.astype(F32).mean()
        routed = None
        mps = []
        for bi, blk in enumerate(p["light_b"]):
            if cfg.rope_layers and bi >= cfg.rope_layers:
                if ptr_on and (bool(getattr(cfg, "ptr_all_win", False)) or bi == len(p["light_b"]) - 1):
                    h, ptr_l = _light(blk, h, cfg, r_light, ptr_min_dist=ptr_d, ptr_ban=ptr_ban, ptr_heads=ptr_h, ptr_cons=ptr_cons,
                                      ptr_qb=ptr_qb_arg, ptr_ban_src=ptr_ban_src, ptr_renorm=ptr_renorm)
                    win_acc = _merge_win_ptr(win_acc, ptr_l, cfg=cfg, x=x)
                else:
                    h = _light(blk, h, cfg, r_light)
                continue
            h, st_r = _light_rope(blk, h, cfg, r_light, rp, routed, qmask, docs,
                                  ptr_ban=ptr_ban if ptr_on else None)
            rt = st_r.pop("_route")
            rptr = st_r.pop("_ptr", None)
            mp = st_r.pop("_mass_pos", None)
            if mp is not None:                        # нагадування: частка троса по позиціях, середнє по шарах троса
                mps.append(mp)
            routed = rt if cfg.rope_share_route else None
            if _stop == "rope1":                      # + перший блок light_b з тросом
                return h
            if bi == 0:                               # як full2: rope_share першого шару
                stats.update(st_r)
                if rptr is not None:
                    rope_ptr = rptr
        if mps:
            stats["_rope_mass_pos"] = sum(mps) / len(mps)
    else:
        reads, snaps, st, _ = memory.memory_pass(p["memory"], h, mem_cfg(cfg), remat=r_mem)
        h = h + reads.astype(h.dtype)
        stats["mem_cards"] = st["valid"].astype(F32).sum(1).mean()
        for bi, blk in enumerate(p["light_b"]):
            if ptr_on and (bool(getattr(cfg, "ptr_all_win", False)) or bi == len(p["light_b"]) - 1):
                h, ptr_l = _light(blk, h, cfg, r_light, ptr_min_dist=ptr_d, ptr_ban=ptr_ban, ptr_heads=ptr_h, ptr_cons=ptr_cons,
                                  ptr_qb=ptr_qb_arg, ptr_ban_src=ptr_ban_src, ptr_renorm=ptr_renorm)
                win_acc = _merge_win_ptr(win_acc, ptr_l, cfg=cfg, x=x)
            else:
                h = _light(blk, h, cfg, r_light)
    if _stop == "light_b":
        return h
    out = dict(h=h, lh=rmsnorm(h, p["l_norm"]), s_=None, h_a=h_a, tau=tau, rope_tau_new=rope_tau_new,
               rope_qtau_new=rope_qtau_new, stats=stats, snaps=None if use_rope else snaps)
    if ptr_on:
        k_lit = _argmax(on.astype(F32), -1)
        c_lit0 = jnp.take_along_axis(cand, k_lit[..., None], axis=-1)[..., 0]
        src0 = jnp.take_along_axis(src, k_lit[..., None], axis=-1)[..., 0]
        f_x = f_x0
        f_c = p_flags[jnp.clip(c_lit0, 0, cfg.V - 1)]
        x_ws = (f_x & jnp.uint8(induct.PTR_WS)) != 0
        x_qc = (f_x & jnp.uint8(induct.PTR_QC)) != 0
        c_kv = (f_c & jnp.uint8(induct.PTR_KV)) != 0
        c_qc = (f_c & jnp.uint8(induct.PTR_QC)) != 0
        lit1_thr = jnp.float32(getattr(cfg, "ptr_lit1_thr", 0.32))
        h02_thr = jnp.float32(getattr(cfg, "ptr_lit1_h02_thr", 0.48))
        ws_thr = jnp.float32(getattr(cfg, "ptr_lit1_ws_thr", 0.42))
        qa_kv_thr = jnp.float32(getattr(cfg, "ptr_qa_kv_min_prob", 0.12))
        skip_thr = jnp.float32(getattr(cfg, "ptr_skip_lit_thr", 0.75))
        has_any = on.any(-1)
        has23 = on[..., 1:].any(-1)
        lit_in_q = jnp.zeros((B, T), bool)
        if qban_m is not None:
            lit_in_q = has_any & (
                jnp.take_along_axis(qban_m, jnp.maximum(src0 - 1, 0), axis=1)
                | jnp.take_along_axis(qban_m, src0, axis=1)
            )
        c_ptr, ptr_ok, take_rope, p_sel, h02_sel, kv_cur, qb_active = _combine_ptr(
            cfg, x, p_flags, win_acc, rope_ptr, bk=bk, remap=ptr_remap, ids_du=ptr_du, return_h02=True,
            la1_acc=la1_acc, qban_m=qban_m, has_any=has_any, has23=has23, lit_in_q=lit_in_q,
            f_x=f_x, f2_arr=p_flags2, is_nl_x=is_nl_x, is_sent_stop=is_sent_stop_m, is_dig_e=is_dig_e, is_dot_x=is_dot_tok,
            c_lit0=c_lit0, src0=src0, c_kv=c_kv,
        )
        rope_lim = (~take_rope) | x_ws | c_kv | (~has_any) if bool(getattr(cfg, "ptr_rope_empty_only", True)) else jnp.ones_like(ptr_ok)
        ws_thr_eff = jnp.where(qb_active & kv_cur, qa_kv_thr, ws_thr)
        rope_ws_ok = kv_cur if bool(getattr(cfg, "ptr_rope_ws_kv_only", True)) else (p_sel >= jnp.float32(0.35))
        repl_1g = (((c_kv | x_qc | c_qc) & (p_sel >= lit1_thr))
                   | ((~take_rope) & ((h02_sel >= h02_thr) | (x_ws & (p_sel >= ws_thr_eff))))
                   | (x_ws & take_rope & rope_ws_ok)) & rope_lim
        s23_c = (c_kv | c_qc) if bool(getattr(cfg, "ptr_skip_lit_cqc", False)) else c_kv
        skip_23 = (((~take_rope) & s23_c & (p_sel >= skip_thr)) | lit_in_q) & ptr_ok
        keep_23 = bool(getattr(cfg, "ptr_keep_lit23", True))
        if keep_23:
            use_ptr = ptr_ok & rope_lim & ((~has_any) | skip_23 | ((~has23) & repl_1g))
            col0 = jnp.asarray([True, False, False])[None, None, :]
            cand_mix = jnp.where(col0 & use_ptr[..., None], c_ptr.astype(cand.dtype)[..., None], cand)
            on_mix = jnp.where(col0, on | use_ptr[..., None], on & (~(use_ptr & skip_23)[..., None]))
        else:
            cand_mix, on_mix = induct.ptr_merge_cand(cand, on, c_ptr, ptr_ok, keep_lit23=False, repl_1g=repl_1g)
        c1, g, st_mix = induct.induct_mix(cand_mix, on_mix, bk, p["mix_w"])
        stats.update(st_mix)
        stats["ptr_frac"] = jax.lax.stop_gradient(ptr_ok.astype(F32).mean())
        stats["ptr_rope_frac"] = jax.lax.stop_gradient(take_rope.astype(F32).mean())
        out["on_mix"] = on_mix
    out["c1"], out["g"] = c1, g
    # --- здивування → якорі
    out["s_"] = ce.surprise(out["lh"], p["l_head0"], p["l_head1"], x, cfg.ce_chunk, vocab,
                            vocab_loop=bool(getattr(cfg, "ptr_copy", False)))
    if os.environ.get("TRUNK_DIAG", "0") == "1":
        from . import trunk_diag as _td
        _td.emit_trace_summary(cfg, T, rope_cap_eff if use_rope else 0.0, len(p["light_a"]), len(p["light_b"]))
        _td.add_health_stats(stats, h, rp if use_rope else None, rope_cap_eff if use_rope else 0.0, T)
    return out


def forward_tail(params, consts, x, prep, ts, cfg, train=True, remat=False, dist=None):
    """ДРУГА половина forward: фішки/важкі → final → norm. ts — dict з forward_trunk."""
    p = params
    take = None if (dist is None or dist.vocab is None) else dist.vocab.take   # vocab=None: лише спільний поріг (meshstep)
    exchange = moe.IDENTITY if dist is None else dist.exchange
    qhook = None if dist is None else dist.quantile_hook
    B, T = x.shape
    use_rope = getattr(cfg, "rope", False)
    qf = getattr(cfg, "rope_qfrac", 1.0) if use_rope else 1.0
    r_light, r_heavy, r_mem = remat_parts(remat)
    h, lh, s_, h_a, c1, g, tau = ts["h"], ts["lh"], ts["s_"], ts["h_a"], ts["c1"], ts["g"], ts["tau"]
    rope_tau_new, rope_qtau_new, snaps = ts["rope_tau_new"], ts["rope_qtau_new"], ts["snaps"]
    stats = dict(ts["stats"])
    if ts.get("on_mix") is not None:
        stats["_on_mix"] = ts["on_mix"]
    fish_on = getattr(cfg, "fish_n", 0) > 0
    if ts.get("_fish_done") is not None:
        # Trainium-порт: фішки вже пораховано блоками поза цією функцією (trn/blockstep.py) — h після фішок і aux
        h, aux = ts["_fish_done"]
        drop = jnp.zeros((), F32)
        tau_new = tau
    elif fish_on:
        # --- фішки (схема Стефана 11.11): увесь крок — один вид, текст іде через комбінацію фішок prep['fish'];
        # якорі для важкої частини не потрібні (трос бере свої якорі в легких шарах)
      fax = None if (dist is None or dist.vocab is None) else dist.vocab.axis
      if getattr(cfg, "fish_moe", 0) > 0:
        # 16.11: фішки — експерти MoE, роутер на слово (градієнт LM), без міток виду
        cm = (x != cfg.rope_doc_eos) if getattr(cfg, "fish_center_skip_eos", False) else None
        # 18.11 r3 (еталон для trn/meshstep2 — та сама межа rms дельти, що memarch_jax r3)
        capr = None
        if getattr(cfg, "fish_out_cap", 0.0) > 0 and isinstance(prep, dict) and "fish_capr" in prep:
            capr = prep["fish_capr"].reshape(-1, prep["fish_capr"].shape[-1])[0].astype(F32)   # (M,) — однакова в рядках
        wref = None
        if getattr(cfg, "fish_out_cap_ref", "all") == "mid" and getattr(cfg, "rope_doc_eos", -1) >= 0:
            wref = (cm if cm is not None else jnp.ones(x.shape, bool)) & (x[:, :1] != cfg.rope_doc_eos)
        h, aux, loads, (fdr, fnum, fden) = fishki.moe_stack(p["fish"], p["fish_moe_router"], h, cfg, fax, remat=r_heavy,
                                                            cm=cm, capr=capr, wref=wref)
        stats["fish_dr"] = fdr
        stats["fish_dr_num"], stats["fish_dr_den"] = fnum, fden
        drop = jnp.zeros((), F32)
        tau_new = tau
        stats["fish_load_max"] = loads.max() * loads.shape[1]
        stats["fish_load_min"] = loads.min() * loads.shape[1]
      else:
        r_ce, r_acc, r_logits = fishki.router_loss(p["fish_router"], lh, prep["kind"].reshape(-1))
        fax = None if (dist is None or dist.vocab is None) else dist.vocab.axis
        if getattr(cfg, "fish_eval", False):
            # готова модель: роутер вибирає вид КОЖНОГО рядка, рядок іде через увесь набір цього виду
            kinds = r_logits.argmax(-1)
            out = jnp.zeros_like(h)
            ec = int(getattr(cfg, "fish_eval_c", 0))
            for k, pool in enumerate(fishki.pools(cfg)):
                if 0 < ec < len(pool):   # без фінальної фази: як на тренуванні — ec фішок виду (фіксована вибірка)
                    pool = [int(v) for v in np.random.default_rng(1000 + k).permutation(pool)[:ec]]
                hk = fishki.chain(p["fish"], h, jnp.asarray(pool, jnp.int32), fax, remat=r_heavy,
                                  center=getattr(cfg, "fish_center", False))
                out = out + jnp.where((kinds == k)[:, None, None], hk, jnp.zeros_like(hk))
            h = out
        else:
            order = prep["fish"].reshape(-1, prep["fish"].shape[-1])[0]
            h = fishki.chain(p["fish"], h, order, fax, remat=r_heavy,
                                  center=getattr(cfg, "fish_center", False))
        aux = 10.0 * r_ce                                  # у total іде 0.01·aux = 0.1·CE роутера
        drop = jnp.zeros((), F32)
        tau_new = tau
        stats["fish_router_acc"] = r_acc
    elif getattr(cfg, "uroboros", False):
        # --- обруч: модель сама передбачає свою помилку ДО важких шарів і віддає їм лише top-k «не з'їдених»
        # (локально на чипі, по кожній послідовності — у shard_map B локальне, комунікацій немає)
        feat = lh if cfg.uroboros_at == "light_b" else rmsnorm(h_a, p["l_norm"])
        pred = uroboros.predict(p["hoop"], feat, s_)
        Bq, Tq = pred.shape
        if cfg.uroboros_thr >= 0:      # каузально: поріг на кожне слово окремо, без ранжування по послідовності
            idx = jnp.broadcast_to(jnp.arange(Tq)[None], (Bq, Tq))
            valid = (pred > cfg.uroboros_thr).at[:, 0].set(True)
        else:
            idx, valid = uroboros.select(pred, cfg.uroboros_budget)
        tau_new = tau
        stats["anchors"] = jnp.mean(valid.astype(F32)) * idx.shape[1] / Tq
        stats["_uroboros_pred"], stats["_uroboros_idx"] = pred, idx      # забирає loss_terms (не йдуть у pmean)
        s_heavy = pred
    else:
        idx, valid, tau_new, st_a = anchors.select_anchors(s_, tau, cfg.frac, cfg.cap, train, quantile_hook=qhook)
        stats.update(st_a)
        s_heavy = s_
    # --- важкі (MoE) на якорях
    if fish_on:
        pass
    elif getattr(cfg, "heavy_all", False) or getattr(cfg, "heavy_rotate", False):
        fi = None if getattr(cfg, "heavy_all", False) else prep["hfull"].reshape(-1)[0]
        h, aux, drop = moe.heavy_stack_full(p["heavy"], h, idx, valid, s_heavy, moe_cfg(cfg), exchange, remat=r_heavy,
                                            stats=stats, full_idx=fi, all_full=getattr(cfg, "heavy_all", False))
    else:
        h, aux, drop = moe.heavy_stack(p["heavy"], h, idx, valid, s_heavy, moe_cfg(cfg), exchange, remat=r_heavy, stats=stats)
    stats["moe_drop"] = drop
    for blk in p["final"]:
        h = _light(blk, h, cfg, r_light, tail=True)
    # --- перечитування (при вагонетці його немає: full2 no_mem → cost = 0)
    if use_rope:
        cost = jnp.zeros((), F32)
        tau_new = jnp.stack([tau_new, rope_tau_new] + ([rope_qtau_new] if qf < 1.0 else []))
    else:
        o, cost = reread.reread_sep(p["reread"], h, s_, x, p["book"], snaps, rr_cfg(cfg), take)
        h = h + o.astype(h.dtype)
    if getattr(cfg, "stream_m", False):                 # K1 (13.11): середнє h перед фінальною norm (dist: pmean)
        stats["stream_m"] = jax.lax.stop_gradient(h).astype(F32).mean((0, 1))
    if getattr(cfg, "norm_dump_proj", False):           # fix14 F1: norm гасить спільний вектор у будь-якому каналі
        hn = dump_proof_norm(h, p["norm"], prep.get("stream_u") if isinstance(prep, dict) else None)
    else:
        hn = rmsnorm(h, p["norm"])
    if getattr(cfg, "safe_norm_ratio", 0.0) > 0:            # fix16: спільний вектор після norm ≤ ratio·сигнал слів
        from .prims import cap_shared
        hn = cap_shared(hn, cfg.safe_norm_ratio, getattr(cfg, "safe_norm_t0", 256))
    return (hn, lh), cost, aux, (c1, g), tau_new, stats


def forward(params, consts, x, prep, tau, cfg, train=True, remat=False, dist=None):
    """x (B,T) int. → (hn, lh), cost, aux, mix (c1, g), tau_new, stats. = forward_tail(forward_trunk(...))."""
    ts = forward_trunk(params, consts, x, prep, tau, cfg, train, remat, dist)
    return forward_tail(params, consts, x, prep, ts, cfg, train, remat, dist)


def loss_terms(params, consts, xy, prep, tau, cfg, train=True, remat=False, dist=None, _ts=None, *, _ce_rare_capacity=None):
    """xy (B,T+1). → dict доданків (main, aux, light, cost), total, tau_new, stats."""
    x, y = xy[:, :-1], xy[:, 1:]
    B, T = x.shape
    if getattr(cfg, "remind_blank", False) and isinstance(prep, dict) and "rem_y" in prep:
        # --remind_blank: у тексті на місці відповіді заглушка, справжня відповідь — лише ціль (бачить у «оцінці»)
        y = jnp.where(prep["rem"] > 0, prep["rem_y"].astype(y.dtype), y)
    if _ts is None:
        (hn, lh), cost, aux, (c1, g), tau_new, stats = forward(params, consts, x, prep, tau, cfg, train, remat, dist)
    elif _ts.get("_hn_done") is not None:
        # 01.12 split tail: final + norm вже пораховано у _tail_f_fwd → одразу CE без дублювання final!
        hn, lh = _ts["_hn_done"], _ts["lh"]
        cost, aux = jnp.zeros((), F32), jnp.zeros((), F32)
        c1, g = _ts["c1"], _ts["g"]
        tau_new = jnp.stack([_ts["tau"], _ts["rope_tau_new"]]) if getattr(cfg, "rope", False) else _ts["tau"]
        stats = dict(_ts["stats"])
        stats["moe_drop"] = jnp.zeros((), F32)
        if _ts.get("on_mix") is not None:
            stats["_on_mix"] = _ts["on_mix"]
    else:           # Trainium-порт: стовбур (і, можливо, фішки) пораховано окремими блоками — лише хвіст
        (hn, lh), cost, aux, (c1, g), tau_new, stats = forward_tail(params, consts, x, prep, _ts, cfg, train, remat, dist)
    _on_mix = stats.pop("_on_mix", None)
    if getattr(cfg, "mix_ctx", False) and "mix_u" in params and isinstance(prep, dict) and "on" in prep:
        # copy_diag 18.11 (--mix_ctx): стала g ≈0.23 давала кандидату замка 1.3–2.0× його справжньої точності на прозі
        # (жадібно top-1 = c1 на 44% слів fineweb_edu проти 9.6% справжніх) → модель копіює з контексту. g від стану слова
        # hn (вихід norm) вчиться з фішками: σ(mix_w[k,bk] + hn·mix_u). mix_u = 0 → та сама g, що induct_mix.
        _on_gate = _on_mix if (getattr(cfg, "ptr_copy", False) and _on_mix is not None) else prep["on"]
        if getattr(cfg, "ptr_copy", False) and getattr(cfg, "ptr_gate_learn", False):
            # --ptr_gate_learn: mix_u = [u (d), ptr_w (7)] — довіра позицій лише з вказівником вчиться разом з u
            _u, _d = params["mix_u"], hn.shape[-1]
            g = induct.mix_gate_ctx(_on_gate, prep["bk"], params["mix_w"], hn, _u[:_d], on_lock=prep["on"], ptr_w=params["mix_w"].astype(jnp.float32)[0] + float(getattr(cfg, "ptr_gate_lr_mul", 30.0)) * _u[_d:].astype(jnp.float32))
        else:
            g = induct.mix_gate_ctx(_on_gate, prep["bk"], params["mix_w"], hn, params["mix_u"])
        stats["mix_g_ctx"] = jax.lax.stop_gradient(g.sum() / jnp.maximum(_on_gate.any(-1).sum(), 1).astype(F32))
    vocab = None if dist is None else dist.vocab
    _rp = prep.get("rem") if isinstance(prep, dict) else None
    # 15.11: k+1 — правильне слово може бути серед top-k, конкурентів беремо k без нього
    _iwk = int(cfg.iw_k) + 1 if (train and getattr(cfg, "inst_word", False) and getattr(cfg, "iw_rewrite", False)
                                 and not getattr(cfg, "iw_random", False)) else 0
    _iwr = bool(train and getattr(cfg, "inst_word", False)
                and (getattr(cfg, "iw_random", False) or getattr(cfg, "iw_rewrite", False)))
    _onepass = bool(train and getattr(cfg, "tail_ce_onepass", False)
                    and _ts is not None and _ts.get("_frozen_head", False) and vocab is None)
    _rhc = bool(train and not _onepass and os.environ.get("RHC", "0") == "1" and vocab is None)
    _tnf8_full = bool(
        train and not _onepass and not _rhc and vocab is None
        and os.environ.get("TNF8", "0") == "1" and os.environ.get("TNS", "0") == "3"
        and "_ce_full_w8" in params and "_head_rare_tag" in params
    )
    _ce_nki_on = bool((_onepass or _rhc or _tnf8_full) and getattr(cfg, "tail_ce_nki", False))
    _ce_opts = dict(gather_bwd=getattr(cfg, "tail_ce_gather", False), rare_capacity=_ce_rare_capacity,
                    onepass=_onepass, nki=_ce_nki_on,
                    rare_nki={"": None, "nki": True, "v2": False}[getattr(cfg, "tail_ce_rare", "") or ""] if (_onepass or _rhc or _tnf8_full) else None)
    _rcw = bool(train and not _onepass and vocab is None and os.environ.get("RCW", "0") == "1")
    if _rcw:
        _ce_opts["rare_w"] = True
    if _tnf8_full:
        _ce_opts["nr"] = (params["_ce_full_w8"], params["_ce_full_isw"])
        _ce_opts["rare_w_tag"] = params["_head_rare_tag"]
    elif (_onepass or _rhc) and getattr(cfg, "tail_ce_wt", False):
        # tail_ce_wt: готові сталі голови (trn/meshstep2 рахує раз), ті самі значення, що W/W[sv_ids]
        if "_ce_head_t" in params:
            _ce_opts.update(w_t=params["_ce_head_t"], short_w=params["_ce_short_w"], short_t=params["_ce_short_t"])
        if "_ce_nr_w8" in params and os.environ.get("TNF8", "0") == "1":
            _ce_opts["nr"] = (params["_ce_nr_w8"], params["_ce_nr_t8"], params["_ce_nr_isw"],
                              jnp.asarray(consts["sc"]["sv_mask"])[jnp.asarray(params["_ce_nr_ids"])])
        elif "_ce_nr_w" in params:            # --tail_ce_nr (з RHC=1 лише рідкісні рядки, без 801 МіБ невикористаних _ce_head_t/short)
            _ce_opts["nr"] = (params["_ce_nr_w"], params["_ce_nr_t"], jnp.asarray(consts["sc"]["sv_mask"])[
                jnp.asarray(params["_ce_nr_ids"])])
    if "_head_s" in params:
        _K_hs = consts["sc"]["K"]
        _ce_opts["short_w_diff"] = (params["_head_s"][:_K_hs], params["_head_s"][_K_hs])
    if "_ce_short_w8" in params:
        _ce_opts["short_w8"] = params["_ce_short_w8"]
    if "_ce_wy_fn" in params:
        _ce_opts["wy_fn"] = params["_ce_wy_fn"]
    if (_onepass or _rhc or _tnf8_full) and B == 1 and isinstance(prep, dict) and "ce_idx" in prep:     # TNH=1: індекси рідкісних з хоста
        _ce_opts["rare_idx"] = prep["ce_idx"]
    _sl = ce.short_logp(hn.reshape(B * T, -1), params["head"], y.reshape(-1), consts["sc"], cfg.ce_chunk,
                        vocab, **({"prio": _rp} if _rp is not None else {}), **({"topk": _iwk} if _iwk else {}),
                        **({"want_lse": True} if _iwr else {}), **_ce_opts)
    logp, st_r = _sl[0], dict(_sl[1])
    lse_s = st_r.pop("_lse_s", None)           # (B·T,) lse короткого рівня з градієнтом (лише iw_random)
    iw_top = _sl[2] if _iwk else None          # 15.11: top-k переписаної відповіді — з того ж проходу main CE
    _rw = st_r.pop("_rare_w", None)
    stats.update(st_r)
    _rm = prep.get("rem") if isinstance(prep, dict) else None
    if getattr(cfg, "remind_mask_main", False) and _rm is not None:
        # fix19: у рядках з голками токени голок (ключі/значення/мітка) не вчать main — вони випадкові, а повний
        # softmax на них тягне вгору всю групу токенів 1000..1576 (і кошик рідкісних) на всьому тексті
        _k0 = int(getattr(cfg, "remind_tok0", 1000))
        _row = (_rm > 0).any(axis=1, keepdims=True)
        _keep = 1.0 - ((y >= _k0) & (y <= _k0 + 576) & _row).astype(F32)
        _py = jnp.exp(logp.reshape(B, T).astype(F32))
        _p = (1 - g).astype(F32) * _py + g.astype(F32) * (c1 == y).astype(F32)
        _nll = -jnp.log(jnp.maximum(_p, 1e-30))
        if _rw is not None:
            # RCW=1: доданок точного рідкісного слова — з вагою (ce.rare_weights); повна втрата = main + rare_full_add
            _nll, _more = ce.rare_weighted_nll(_nll, _rw, g, c1 == y)
            # замість rare_drop (його щокроку точно рахує хост): та сама довжина вектора статистик → програми Instinct ті самі
            stats.pop("rare_drop", None)
            stats["rare_full_add"] = (_more * _keep).sum() / (B * T)
        main = (_nll * _keep).sum() / (B * T)
        stats["remind_main_masked"] = jax.lax.stop_gradient(1.0 - _keep.mean())
    else:
        main = induct.mix_nll(logp.reshape(B, T), c1, g, y) / (B * T)
    hl = None
    if "_uroboros_pred" in stats:
        pred, idx = stats.pop("_uroboros_pred"), stats.pop("_uroboros_idx")
        # справжня помилка моделі на кожному слові (та сама суміш, що в main), зупинена — ціль обруча
        py = jnp.exp(logp.reshape(B, T).astype(F32))
        pm = (1 - g).astype(F32) * py + g.astype(F32) * (c1 == y).astype(F32)
        nll_tok = jax.lax.stop_gradient(-jnp.log(jnp.maximum(pm, 1e-30)))
        hl = uroboros.loss(pred, nll_tok)
        stats.update(uroboros.stats(pred, nll_tok, idx, cfg.uroboros_eat))
    rem = prep.get("rem") if isinstance(prep, dict) else None
    rem_t = None
    if rem is not None:                                                 # нагадування: лише відповіді голок
        if getattr(cfg, "remind_cand", False):
            # fix19: softmax лише по 64 токенах-значеннях (v0..v0+63): спільна складова їхніх рядків голови
            # градієнта не отримує → немає глобального підсилення групи токенів голок і кошика V-1
            _v0 = int(getattr(cfg, "remind_tok0", 1000)) + 512
            if "_head_s" in params and "_head_rem_pos" in params:
                Wv = params["_head_s"][params["_head_rem_pos"]]
                hv = hn.reshape(B * T, -1)
                lv = jnp.dot(hv.astype(jnp.bfloat16), Wv.astype(jnp.bfloat16).T, preferred_element_type=F32)
            elif getattr(cfg, "tail_ce_onepass", False) and vocab is None:
                # dynamic_slice + barrier на 64 рядки: не дає neuronx-cc піднімати pftranspose на всю таблицю (V,d)
                Wv = jax.lax.dynamic_slice(params["head"], (jnp.int32(_v0), jnp.int32(0)), (64, params["head"].shape[1]))
                hv = hn.reshape(B * T, -1)
                lv = jnp.dot(hv.astype(jnp.bfloat16), Wv.astype(jnp.bfloat16).T, preferred_element_type=F32)
            else:
                _ids = jnp.arange(_v0, _v0 + 64, dtype=jnp.int32)
                Wv = params["head"][_ids] if vocab is None else vocab.take_same(params["head"], _ids)
                hv = hn.reshape(B * T, -1)
                lv = jnp.dot(hv.astype(jnp.bfloat16), Wv.astype(jnp.bfloat16).T, preferred_element_type=F32)
            lsm = jax.nn.log_softmax(lv, axis=-1)
            yi = jnp.clip(y.reshape(-1) - _v0, 0, 63)
            py_r = jnp.exp(jnp.take_along_axis(lsm, yi[:, None], 1)[:, 0]).reshape(B, T)
        else:
            py_r = jnp.exp(logp.reshape(B, T).astype(F32))
        pm_r = (1 - g).astype(F32) * py_r + g.astype(F32) * (c1 == y).astype(F32)
        mk = rem.astype(F32)
        den = float(B * cfg.remind_q)
        nll_r = -jnp.log(jnp.maximum(pm_r, 1e-30))
        rem_t = (nll_r * mk).sum() / den
        hit_r = (pm_r > 0.5).astype(F32)
        stats["remind_hit"] = (hit_r * mk).sum() / den   # p(відповідь)>0.5 ⇒ argmax правильний
        stats["remind_n"] = mk.sum() / den
        stats["remind_nll"] = rem_t
        if getattr(cfg, "remind_mean", False) or getattr(cfg, "remind_strict", False):
            # етап 1: точність окремо на 1..4-му питанні рядка (перебір дає 25/33/50/100%, чесний зв'язок — рівно)
            qn = jnp.cumsum(mk, axis=1) * mk
            for qk in range(1, 5):
                mq = (qn == qk).astype(F32)
                stats[f"remind_hit_q{qk}"] = (hit_r * mq).sum() / den
                stats[f"remind_n_q{qk}"] = mq.sum() / den
        strict = getattr(cfg, "remind_strict", False) and isinstance(prep, dict) and "rem_vals" in prep
        mk_ce = mk
        if strict:
            # «чесний тест» (Стефан 12.11): відповіді рядка йдуть по порядку; після першої помилки правильні
            # відповіді не винагороджуються (їх можна взяти перебором залишку) — keep; штраф pen діє на всі
            wrong = mk * (1.0 - jax.lax.stop_gradient(hit_r))
            prior = jnp.cumsum(wrong, axis=1) - wrong
            mk_ce = mk * (prior < 0.5).astype(F32)
            stats["remind_strict_keep"] = mk_ce.sum() / jnp.maximum(mk.sum(), 1.0)
            # штраф за перебір: −log(1 − P(інші значення свого рядка)) на кожній відповіді
            Q = cfg.remind_q
            ai = jax.lax.top_k(mk * (T - jnp.arange(T, dtype=F32))[None], Q)[1]          # (B,Q) позиції відповідей
            av = jnp.take_along_axis(mk, ai, 1)                                             # (B,Q) 1 — справжня
            hq = jnp.take_along_axis(hn.reshape(B, T, -1), ai[..., None], 1).reshape(B * Q, -1)
            yq = jnp.take_along_axis(y, ai, 1)                                              # (B,Q)
            rv = prep["rem_vals"].astype(jnp.int32)                                          # (B,n), −1 — немає
            p_oth = jnp.zeros((B, Q), F32)
            drop = jnp.zeros((), F32)
            for j in range(rv.shape[1]):
                vj = rv[:, j]
                lpj, stj = ce.short_logp(hq, params["head"], jnp.broadcast_to(jnp.maximum(vj, 0)[:, None], (B, Q)
                                                                              ).reshape(-1),
                                         consts["sc"], cfg.ce_chunk, vocab, prio=jnp.ones((B * Q,), jnp.int8),
                                         gather_bwd=_ce_opts["gather_bwd"])
                other = ((vj >= 0)[:, None] & (vj[:, None] != yq)).astype(F32)
                p_oth = p_oth + jnp.exp(lpj.reshape(B, Q).astype(F32)) * other
                drop = drop + stj["rare_drop"]
            pen = (-jnp.log(jnp.maximum(1.0 - p_oth, 1e-6)) * av).sum() / jnp.maximum(av.sum(), 1.0)
            stats["remind_strict_pen"] = jax.lax.stop_gradient(pen)
            stats["remind_strict_pother"] = jax.lax.stop_gradient((p_oth * av).sum() / jnp.maximum(av.sum(), 1.0))
            stats["remind_strict_rare_drop"] = jax.lax.stop_gradient(drop / rv.shape[1])
            rem_t = (nll_r * mk_ce).sum() / den
        if getattr(cfg, "remind_mean", False):                          # --remind_pack: середнє по відповідях (як torch CE)
            rem_t = rem_t * (den / jnp.maximum(mk_ce.sum(), 1.0))
        if strict:
            rem_t = rem_t + cfg.remind_strict_w * pen
        mpos = stats.pop("_rope_mass_pos", None)
        if mpos is not None:                                            # частка уваги троса саме на питаннях
            use = (mpos.astype(F32) * mk).sum() / den                       # Σ mass на питаннях / (B·q)
            stats["remind_rope_share"] = jax.lax.stop_gradient(use)
            if cfg.remind_use_w > 0:                                    # штраф: mean(1 − mass) по питаннях
                rem_use = (mk.sum() / den) - use
                stats["remind_use_pen"] = jax.lax.stop_gradient(rem_use)
    stats.pop("_rope_mass_pos", None)
    if isinstance(prep, dict) and "first128" in prep:
        # Trainium (сесія 12), лише eval: та сама суміш, що в main, на словах з позицій 0..127 свого документа
        # (маска рахується на хості від EOS; слова до першого EOS рядка — середина документа, не рахуються)
        _py = jnp.exp(logp.reshape(B, T).astype(F32))
        _pm = (1 - g).astype(F32) * _py + g.astype(F32) * (c1 == y).astype(F32)
        _mk = prep["first128"].astype(F32)
        stats["first128_sum"] = jnp.sum(-jnp.log(jnp.maximum(_pm, 1e-30)) * _mk)
        stats["first128_n"] = jnp.sum(_mk)
    if not train:
        return dict(main=main), main, tau_new, stats
    if _ts is not None and _ts.get("_light_done") is not None:
        # Trainium (сесія 10): стовбур заморожений → lh і доданок легкої голови — стала для фішок; його рахує блок
        # стовбура (той самий ce.light_head_aux на тих самих y), сюди приходить готове число (або 0 — додає хост)
        light = _ts["_light_done"]
    else:
        light = ce.light_head_aux(lh, params["l_head0"], params["l_head1"], y, cfg.ce_chunk, vocab)
    terms = dict(main=main, aux=aux, light=light, cost=cost.astype(F32))
    total = main + 0.01 * aux + 0.3 * light + cfg.read_cost * cost.astype(F32)
    if getattr(cfg, "hn_guard_w", 0.0) > 0:
        # fix17 (14.11, анатомія r12_an): злам 15000→15250 — у стовбурі: середнє hn по позиціях рядка 9.8→45.9
        # (напрям новий, cos 0.04), довжина hn 35.5→58.1; голова 15250 на hn 15000 дає +0.017. Шарнірний штраф
        # лише понад пороги (на 15000 обидва нижче ⇒ доданок і градієнт = 0, forward/eval без змін).
        h32 = hn.astype(F32)
        mn = jnp.sqrt(jnp.sum(jnp.square(h32.mean(1)), -1) + 1e-12)                  # (B,) |середнє hn рядка|
        ln = jnp.sqrt(jnp.sum(jnp.square(h32), -1) + 1e-12).mean(1)                   # (B,) середня |hn|
        em = jnp.maximum(mn / cfg.hn_guard_mean - 1.0, 0.0)
        el = jnp.maximum(ln / cfg.hn_guard_len - 1.0, 0.0)
        hg = jnp.mean(jnp.square(em)) + jnp.mean(jnp.square(el))
        stats["hn_mean"] = jax.lax.stop_gradient(mn.mean())
        stats["hn_len"] = jax.lax.stop_gradient(ln.mean())
        terms["hn_guard"] = hg
        total = total + cfg.hn_guard_w * hg
    if rem_t is not None:
        terms["remind"] = rem_t
        total = total + cfg.remind_w * rem_t
        if getattr(cfg, "remind_only", False):                         # етап 1: як torch loss_and_pred — лише відповіді
            total = total - main
        if cfg.remind_use_w > 0 and "remind_use_pen" in stats:
            terms["remind_use"] = rem_use
            total = total + cfg.remind_use_w * rem_use
    if hl is not None:
        terms["uroboros"] = hl
        total = total + cfg.uroboros_w * hl
    if getattr(cfg, "inst_word", False):
        # 15.11 Instinct на словах (задум Стефана): слово вгадане нормально (p ≥ iw_ok) — нічого понад звичайне;
        # ймовірність розмазана (лідер < iw_spread) — легкий поштовх правильного до iw_target (не далі);
        # модель впевнена в неправильному (лідер ≠ y, p_лідера > iw_cw) — обережно знизити лише це одне слово до
        # iw_cw (не далі) — без розмазування (урок «чесного тесту» 12.11). prep["iw_mult"] — посилення на відкаті.
        hv = hn.reshape(B * T, -1)
        lp = logp.reshape(B, T).astype(F32)
        ok = jax.lax.stop_gradient(jnp.exp(lp)) >= cfg.iw_ok
        mult = prep.get("iw_mult", jnp.float32(1.0)) if isinstance(prep, dict) else jnp.float32(1.0)
        if getattr(cfg, "iw_random", False):
            # 15.11 Стефан (дешево): правильне слово відоме → підняти його +δ (через уже пораховане lp, без нових
            # множень); знизити −δ ВИПАДКОВЕ слово короткого словника (не правильне), одне на рядок — B рядків таблиці
            # замість вибірки на кожне слово і без пошуку top-k. Діє лише на словах поза нормою (p < iw_ok).
            sc = consts["sc"]
            yb = y.reshape(B, T)
            act = ~ok
            _h = (jnp.sum(x.astype(jnp.uint32), axis=1) * jnp.uint32(2654435761)
                  + jnp.uint32(40503) * jnp.arange(B, dtype=jnp.uint32))
            o_row = (_h % jnp.uint32(sc["K"])).astype(jnp.int32)                     # (B,) позиція в короткому
            o_ids = jnp.asarray(sc["sv_ids"])[o_row]                                    # (B,) номер у словнику
            # o_ids з локальних x — на кожному чипі різні → take (власні номери), не take_same (той — для однакових)
            # швидкість (15.11): лише B рядків — маскований шлях (all_gather B·W номерів + psum_scatter (W,B,d)),
            # а не vocab.take («ag»: all_gather ВСІЄЇ таблиці (V,d) щокроку заради 4 рядків). Значення й градієнт ті самі.
            Wo = (params["head"][o_ids] if vocab is None else vocab._take_masked(params["head"], o_ids)).astype(F32)
            zo = jnp.einsum("btd,bd->bt", hn.astype(F32), Wo)
            act = act & (o_ids[:, None] != yb)
            # 15.11 виправлення: було δ·(z_o − log p_c) — сирий логіт z_o без lse: градієнт по логітах
            # δ(e_o − e_y + p) має суму δ ≠ 0 (тисне ВНИЗ усі логіти одним напрямком у hn на всіх словах рядка) і
            # не має межі (z_o → −∞ «вигідно» завжди; на TPU доданок iw дійшов до ≈ −1.8, loss < main). Переписана
            # відповідь q = p + δ'(e_c − e_o) як мішень CE(q,p): градієнт p − q = δ'(e_o − e_c) — лише два слова,
            # сума 0. log p_o = z_o − lse_s (короткий рівень, той самий lse, що в log p_c) → lse скорочується.
            # δ' = min(δ, p_o): у переписаній відповіді не можна відняти більше, ніж слово має (q_o ≥ 0).
            lpo = zo - lse_s.reshape(B, T)
            d_eff = jnp.minimum(jnp.float32(cfg.iw_delta), jax.lax.stop_gradient(jnp.exp(lpo)))
            iw = mult * jnp.sum(d_eff * (lpo - lp) * act) / (B * T)
            stats["iw_po"] = jax.lax.stop_gradient(jnp.sum(jnp.exp(lpo) * act) / jnp.maximum(act.sum(), 1))
            stats["iw_act_frac"] = jax.lax.stop_gradient(act.mean())
            spread, cw = act, jnp.zeros_like(act)   # для статистик нижче (у цій гілці розмаз/хибне не розрізняємо)
        elif getattr(cfg, "iw_rewrite", False):
            # 15.11 рішення Стефана: ПЕРЕПИСАНА відповідь q як мішень CE(q,p) на словах поза нормою (p_c < iw_ok):
            # q = p, крім правильного (+δ') і top-k конкурентів короткого словника без правильного (−δ'·p_i/Σp_конк);
            # δ' = min(δ, Σp_конк) — жоден не віддає більше, ніж має; решта словника = p; Σq = 1.
            # Градієнт по логітах p − q = δ'(Σ w_i e_i − e_c), w_i = p_i/Σp_конк: сума 0, обмежений.
            # loss = δ'·(Σ w_i·log p_i − log p_c), log p_i = tv_i − lse_s (lse скорочується; δ', w — без градієнта).
            # Швидкість: tv — top-k логіти з того ж проходу main CE (chunk_ce_top), їхній градієнт додається в тому ж
            # зворотному проході по шматках — без вибірок рядків на слово і без нових множень на словник.
            sc = consts["sc"]
            pk, ipk, _Ws, tv = iw_top
            k1 = pk.shape[-1]
            pk, ipk, tv = pk.reshape(B, T, k1), ipk.reshape(B, T, k1), tv.reshape(B, T, k1)
            yb = y.reshape(B, T)
            c_pos = jnp.asarray(sc["sv_pos"])[yb]
            other = ipk != c_pos[..., None]
            sel = other & (jnp.cumsum(other.astype(jnp.int32), -1) <= int(cfg.iw_k))
            pc = jnp.where(sel, pk, 0.0)
            S = pc.sum(-1)
            act = (~ok) & (S > 0)
            d_eff = jnp.minimum(jnp.float32(cfg.iw_delta), S)
            w = pc / jnp.maximum(S, 1e-30)[..., None]
            lpk = tv.astype(F32) - lse_s.reshape(B, T, 1)
            d = jnp.sum(w * lpk, -1) - lp
            iw = mult * jnp.sum(d_eff * d * act) / (B * T)
            p_top = pk[..., 0]
            spread = (~ok) & (p_top < cfg.iw_spread)
            cw = (~ok) & (p_top > cfg.iw_cw) & (ipk[..., 0] != c_pos)
            stats["iw_act_frac"] = jax.lax.stop_gradient(act.mean())
            stats["iw_deff"] = jax.lax.stop_gradient(jnp.sum(d_eff * act) / jnp.maximum(act.sum(), 1))
        else:
            p_top, top_tok = ce.short_top(hv, params["head"], consts["sc"], cfg.ce_chunk, vocab)
            p_top, top_tok = p_top.reshape(B, T), top_tok.reshape(B, T)
            spread = (~ok) & (p_top < cfg.iw_spread)
            cw = (~ok) & (p_top > cfg.iw_cw) & (top_tok != y)
            l_sp = jnp.maximum(jnp.log(jnp.float32(cfg.iw_target)) - lp, 0.0) * spread
            lpt = ce.short_only_logp(hv, params["head"], top_tok.reshape(-1), consts["sc"], cfg.ce_chunk, vocab)
            pt = jnp.exp(lpt.reshape(B, T).astype(F32))
            l_cw = jnp.maximum(-jnp.log1p(-jnp.minimum(pt, 1 - 1e-6)) - (-jnp.log1p(-jnp.float32(cfg.iw_cw))), 0.0) * cw
            iw = (cfg.iw_spread_w * l_sp.sum() + cfg.iw_cw_w * mult * l_cw.sum()) / (B * T)
        terms["iw"] = iw
        stats["iw_spread_frac"] = jax.lax.stop_gradient(spread.mean())
        stats["iw_cw_frac"] = jax.lax.stop_gradient(cw.mean())
        stats["iw_ok_frac"] = jax.lax.stop_gradient(ok.mean())
        total = total + iw
    return terms, total, tau_new, stats


def train_loss(params, consts, xy, prep, tau, cfg, remat=False, dist=None):
    """Для value_and_grad(has_aux=True): loss, (tau_new, terms, stats). dist — див. forward (W>1: dist.py)."""
    terms, total, tau_new, stats = loss_terms(params, consts, xy, prep, tau, cfg, True, remat, dist)
    return total, (tau_new, terms, stats)
