"""Легкий блок FlexBlock (full.py:113-175) під BLK=relu2,qkv3 і LIGHT_FFN=2:
x += o(attn(rope(q), rope(k), v)) ; x += down(relu(up(n2 x))²). Параметри — у розкладці torch (out, in)."""
import functools
import os
import jax
import jax.numpy as jnp
from jax.ad_checkpoint import checkpoint_name

from .attn import local_attention
from .prims import linear, linear_xb, relu2, rmsnorm, rope_half
from . import trunk_nki

KEYS = ("n1", "qkv", "o", "n2", "up", "down")


def _trunk_rfe(tail):
    # RFT=1 (01.12): ті самі double_row FP8 e5m2 ядра RFE і у final-блоках хвоста (уперед + RBF назад)
    return (os.environ.get("RFE", "0") == "1"
            and ((not tail) or os.environ.get("RFT", "0") == "1"))


def init_block(key, cfg, dtype=jnp.float32):
    """Init як у torch: Linear ~ U(±1/sqrt(in)), RMSNorm = 1."""
    d, hid = cfg.d, cfg.light_hid
    ks = jax.random.split(key, 4)
    u = lambda k, shape: jax.random.uniform(k, shape, jnp.float32, -1, 1) / jnp.sqrt(shape[1])
    p = dict(n1=jnp.ones(d), qkv=u(ks[0], (3 * d, d)), o=u(ks[1], (d, d)), n2=jnp.ones(d),
             up=u(ks[2], (hid, d)), down=u(ks[3], (d, hid)))
    return {k: v.astype(dtype) for k, v in p.items()}


def from_torch(sd, prefix=""):
    """state_dict FlexBlock → pytree (numpy → jnp, dtype зберігається)."""
    import numpy as np
    m = dict(n1="n1.weight", qkv="qkv.weight", o="o.weight", n2="n2.weight", up="up.weight", down="down.weight")
    out = {}
    for k, n in m.items():
        t = sd[prefix + n].detach()
        out[k] = jnp.asarray(t.float().numpy()).astype(jnp.bfloat16 if str(t.dtype) == "torch.bfloat16" else jnp.float32)
    return out


# RoPE у розкладці (B,T,H,hd) до транспозиції (звіт prof_b4_all п.6, ≈15–20 ms). False — старий шлях
# (транспозиція, потім rope у (B,H,T,hd)). Поелементно ті самі операції → побітово однаково.
ROPE_BTHD = True


def _qkv_split(x, w):
    d = x.shape[-1]
    return tuple(linear(x, w[i * d:(i + 1) * d]) for i in range(3))


@jax.custom_vjp
def _qkv_packed(x, w):
    return tuple(jnp.split(linear(x, w), 3, axis=-1))


def _qkv_packed_fwd(x, w):
    return _qkv_packed(x, w), (x, w)


def _qkv_packed_bwd(res, cotangents):
    # Транспозиція трьох лінійних шарів зберігає окремі приведення dtype
    # та порядок додавання внесків до градієнта спільного входу.
    _, pullback = jax.vjp(_qkv_split, *res)
    return pullback(cotangents)


_qkv_packed.defvjp(_qkv_packed_fwd, _qkv_packed_bwd)


@jax.custom_vjp
def _qkv_packed_f32bwd(x, w):
    """Те саме об'єднане QKV уперед, а назад — одне злите f32-множення [gq,gk,gv]@w (точність f32 HIGHEST)."""
    return tuple(jnp.split(linear(x, w), 3, axis=-1))


def _qkv_packed_f32bwd_fwd(x, w):
    return _qkv_packed_f32bwd(x, w), (x, w)


def _qkv_packed_f32bwd_bwd(res, cotangents):
    x, w = res
    g = jnp.concatenate([c.astype(jnp.float32) for c in cotangents], axis=-1)
    wf = w.astype(jnp.float32)
    dx = jax.lax.dot_general(g, wf, (((g.ndim - 1,), (0,)), ((), ())),
                             precision=jax.lax.Precision.HIGHEST).astype(x.dtype)
    axes = tuple(range(x.ndim - 1))
    dw = jax.lax.dot_general(g, x.astype(jnp.float32), ((axes, axes), ((), ())),
                             precision=jax.lax.Precision.HIGHEST).astype(w.dtype)
    return dx, dw


_qkv_packed_f32bwd.defvjp(_qkv_packed_f32bwd_fwd, _qkv_packed_f32bwd_bwd)


@jax.custom_vjp
def _qkv_packed_exactbwd(x, w):
    """Як _qkv_packed_f32bwd, але коли градієнти q/k/v і w — bf16 (точні в f32), злите множення назад іде з bf16-входами
    і f32-накопиченням: добутки bf16×bf16 точні у f32, накопичення f32 — те саме значення, що f32 HIGHEST над тими
    самими (точно перетвореними) числами, без f32-режиму PE (--tail_qkv_bwd_bf16, агент хвоста 23.11)."""
    return tuple(jnp.split(linear(x, w), 3, axis=-1))


def _qkv_packed_exactbwd_fwd(x, w):
    return _qkv_packed_exactbwd(x, w), (x, w)


def _qkv_packed_exactbwd_bwd(res, cotangents):
    x, w = res
    if not (w.dtype == jnp.bfloat16 and all(c.dtype == jnp.bfloat16 for c in cotangents)):
        return _qkv_packed_f32bwd_bwd(res, cotangents)
    g = jnp.concatenate(cotangents, axis=-1)
    if os.environ.get("TNQ", "0") == "1" and os.environ.get("TNS", "0") == "3":
        # TNQ=1 (агент хвоста, 24.11): те саме g @ w (bf16-входи, f32-накопичення) NKI-ядром — без перевантажень w з HBM
        from . import tail_nki
        g2 = g.reshape(-1, g.shape[-1])
        if (tail_nki.nki_active() and g2.shape[0] % 1024 == 0 and g2.shape[1] % 128 == 0 and w.shape[1] % 512 == 0):
            dx = tail_nki._get_kernels()[8][2](g2, w).reshape(g.shape[:-1] + (w.shape[1],)).astype(x.dtype)
        else:
            dx = jax.lax.dot_general(g, w, (((g.ndim - 1,), (0,)), ((), ())),
                                     preferred_element_type=jnp.float32).astype(x.dtype)
    else:
        dx = jax.lax.dot_general(g, w, (((g.ndim - 1,), (0,)), ((), ())),
                                 preferred_element_type=jnp.float32).astype(x.dtype)
    axes = tuple(range(x.ndim - 1))
    dw = jax.lax.dot_general(g.astype(jnp.float32), x.astype(jnp.float32), ((axes, axes), ((), ())),
                             precision=jax.lax.Precision.HIGHEST).astype(w.dtype)
    return dx, dw


_qkv_packed_exactbwd.defvjp(_qkv_packed_exactbwd_fwd, _qkv_packed_exactbwd_bwd)


def _rope_nki_ok(q):
    """TNR=1 (агент хвоста, 24.11): RoPE хвоста NKI-ядром у розкладці (T, H·hd) — ті самі f32-операції, що rope_half."""
    if os.environ.get("TNR", "0") != "1" or os.environ.get("TNS", "0") != "3":
        return False
    from . import tail_nki
    B, T, H, hd = q.shape
    return tail_nki.nki_active() and B == 1 and T % 256 == 0 and q.dtype == jnp.bfloat16 and hd % 2 == 0


@functools.partial(jax.custom_vjp, nondiff_argnums=(1,))
def _rope_nki(x, base):
    return _rope_nki_fwd(x, base)[0]


def _rope_nki_fwd(x, base):
    from . import tail_nki
    from .prims import rope_cs
    B, T, H, hd = x.shape
    c, s_ = rope_cs(T, hd, base)
    y = tail_nki._get_kernels()[9][2](x.reshape(T, H * hd), jnp.concatenate([c, s_], -1))
    return y.reshape(B, T, H, hd), x


def _rope_nki_bwd(base, x, g):
    # назад — автодиференціювання того самого rope_half (побітово як без прапорця)
    _, vjp = jax.vjp(lambda a: rope_half(a, base, t_axis=-3), x)
    return vjp(g)


_rope_nki.defvjp(_rope_nki_fwd, _rope_nki_bwd)


def pre_attn(p, x, cfg, pack_qkv=False, pack_qkv_bwd=False, tail=False):
    """n1 → qkv → rope. x (B,T,d) → q, k, v (B,H,T,hd)."""
    B, T, D = x.shape
    H, hd = cfg.heads, D // cfg.heads
    gain = float(getattr(cfg, "attn_gain", 1.0))
    if _trunk_rfe(tail) and trunk_nki.fp8_qkv_rope_eligible(x, p["qkv"], H, hd):
        return trunk_nki.trunk_qkv_rope_fp8_nki(x, p["n1"], p["qkv"], H, hd, float(cfg.rope_base), 0.0, False, gain)
    if _trunk_rfe(tail) and trunk_nki.fp8_linear_eligible(x, p["qkv"]):
        qkv = trunk_nki.trunk_rmsnorm_linear_fp8_nki(x, p["n1"], p["qkv"], False)
        q, k, v = (t.reshape(B, T, H, hd) for t in jnp.split(qkv, 3, axis=-1))
    else:
        n1 = rmsnorm(x, p["n1"])
        if pack_qkv or os.environ.get("RQP", "0") == "1":
            project = ((_qkv_packed_exactbwd if pack_qkv_bwd == "bf16" else _qkv_packed_f32bwd) if pack_qkv_bwd
                       else _qkv_packed)
        else:
            project = _qkv_split
        q, k, v = (t.reshape(B, T, H, hd) for t in project(n1, p["qkv"]))
    if gain != 1.0:                                         # ПРОПОЗИЦІЯ (вимкнено): гостріша увага
        q = q * jnp.asarray(gain, q.dtype)
    if ROPE_BTHD and _rope_nki_ok(q):
        q, k = _rope_nki(q, cfg.rope_base), _rope_nki(k, cfg.rope_base)
        q, k, v = (t.transpose(0, 2, 1, 3) for t in (q, k, v))
    elif ROPE_BTHD:
        q, k = rope_half(q, cfg.rope_base, t_axis=-3), rope_half(k, cfg.rope_base, t_axis=-3)
        q, k, v = (t.transpose(0, 2, 1, 3) for t in (q, k, v))
    else:
        q, k, v = (t.transpose(0, 2, 1, 3) for t in (q, k, v))
        q, k = rope_half(q, cfg.rope_base), rope_half(k, cfg.rope_base)
    return q, k, v


def pre_attn_rope(p, x, cfg):
    """Як pre_attn, але віддає і ключі без RoPE (вагонетка: вибір груп без обертання).
    → qr, kr (з RoPE, dtype x), qu, ku (без RoPE), v — усі (B,H,T,hd)."""
    B, T, D = x.shape
    H, hd = cfg.heads, D // cfg.heads
    gain = float(getattr(cfg, "attn_gain", 1.0))
    pc = float(getattr(cfg, "rope_pcut", 0.0))              # p-RoPE троса (0 — як було)
    if _trunk_rfe(False) and trunk_nki.fp8_qkv_rope_eligible(x, p["qkv"], H, hd):
        return trunk_nki.trunk_qkv_rope_fp8_nki(x, p["n1"], p["qkv"], H, hd, float(cfg.rope_base), pc, True, gain)
    if _trunk_rfe(False) and trunk_nki.fp8_linear_eligible(x, p["qkv"]):
        qkv = trunk_nki.trunk_rmsnorm_linear_fp8_nki(x, p["n1"], p["qkv"], False)
        qu, ku, v = (t.reshape(B, T, H, hd).transpose(0, 2, 1, 3) for t in jnp.split(qkv, 3, axis=-1))
    else:
        n1 = rmsnorm(x, p["n1"])
        if os.environ.get("RQP", "0") == "1":
            qu, ku, v = (t.reshape(B, T, H, hd).transpose(0, 2, 1, 3) for t in _qkv_packed(n1, p["qkv"]))
        else:
            qu, ku, v = (linear(n1, p["qkv"][i * D:(i + 1) * D]).reshape(B, T, H, hd).transpose(0, 2, 1, 3) for i in range(3))
    if gain != 1.0:                                         # ПРОПОЗИЦІЯ (вимкнено)
        qu = qu * jnp.asarray(gain, qu.dtype)
    return rope_half(qu, cfg.rope_base, pcut=pc), rope_half(ku, cfg.rope_base, pcut=pc), qu, ku, v


def post_attn(p, x, a, cfg, tail=False, lin=None):
    """x += o(a) ; x += down(relu(up(n2 x))²). Мітки checkpoint_name — для remat-політик (model.REMAT_POLICIES).
    lin — (o, up, down) множення (--tail_lin_bf16); None — linear, як було."""
    lo, lu, ld = lin or (linear, linear, linear)
    B, T, D = x.shape
    if _trunk_rfe(tail) and trunk_nki.fp8_o_res_ht_eligible(a, x, p["o"]):
        x = checkpoint_name(trunk_nki.trunk_o_res_ht_fp8_nki(a, x, p["o"]), "light_o")
        if getattr(cfg, "light_noffn", False):
            return x
        if trunk_nki.fp8_linear_eligible(x, p["up"]):
            h = checkpoint_name(trunk_nki.trunk_rmsnorm_linear_fp8_nki(x, p["n2"], p["up"], True), "light_up")
        else:
            h = relu2(checkpoint_name(linear(rmsnorm(x, p["n2"]), p["up"]), "light_up"))
        if trunk_nki.fp8_linear_eligible(h, p["down"]):
            return trunk_nki.trunk_linear_res_fp8_nki(h, x, p["down"])
        return x + linear(h, p["down"]).astype(x.dtype)
    if _trunk_rfe(tail) and trunk_nki.fp8_linear_eligible(x, p["o"]):
        a_flat = a.transpose(0, 2, 1, 3).reshape(B, T, D)
        x = checkpoint_name(trunk_nki.trunk_linear_res_fp8_nki(a_flat, x, p["o"]), "light_o")
        if getattr(cfg, "light_noffn", False):
            return x
        if trunk_nki.fp8_linear_eligible(x, p["up"]):
            h = checkpoint_name(trunk_nki.trunk_rmsnorm_linear_fp8_nki(x, p["n2"], p["up"], True), "light_up")
        else:
            h = relu2(checkpoint_name(linear(rmsnorm(x, p["n2"]), p["up"]), "light_up"))
        if trunk_nki.fp8_linear_eligible(h, p["down"]):
            return trunk_nki.trunk_linear_res_fp8_nki(h, x, p["down"])
        return x + linear(h, p["down"]).astype(x.dtype)
    x = x + checkpoint_name(lo(a.transpose(0, 2, 1, 3).reshape(B, T, D), p["o"]).astype(x.dtype), "light_o")
    if getattr(cfg, "light_noffn", False):               # TNOLFF: без FFN (ваги up/down лишаються в дереві, не вживаються)
        return x
    h = checkpoint_name(lu(rmsnorm(x, p["n2"]), p["up"]), "light_up")
    return x + ld(relu2(h), p["down"]).astype(x.dtype)


def block_attention(q, k, v, cfg, tail=False, ptr_min_dist=0, ptr_ban=None, ptr_heads=None, ptr_cons=None,
                    ptr_qb=None, ptr_ban_src=None, ptr_renorm=None):
    _rqa = int(os.environ.get("RQA", "0") or "0")
    if _rqa and (not tail or _rqa == 3):
        q, k = jax.lax.stop_gradient(q), jax.lax.stop_gradient(k)
    impl = (getattr(cfg, "tail_attn_impl", "") if tail else "") or cfg.attn_impl
    pv = getattr(cfg, "attn_pv", "f32")
    if getattr(cfg, "row_loop", False) and q.shape[0] > 1:
        # 18.11 B=2 (Trainium): рядки батча незалежні в увазі → цикл по рядках (lax.map): кожна ітерація — та сама
        # програма, що B=1 (пам'ять проміжків і розмір графа — як B=1; назад — так само по рядку). Математика та сама.
        from .prims import loop_map
        if ptr_min_dist <= 0:
            return loop_map(lambda a: local_attention(a[0][None], a[1][None], a[2][None], cfg.window, impl, pv)[0], (q, k, v))
        opt_args = [(k_n, val) for k_n, val in (("ptr_ban", ptr_ban), ("ptr_qb", ptr_qb), ("ptr_ban_src", ptr_ban_src)) if val is not None]
        xs = (q, k, v) + tuple(v_i for _, v_i in opt_args)
        def _one(a):
            kw = {k_n: a[3 + idx][None] for idx, (k_n, _) in enumerate(opt_args)}
            o1, ptr1 = local_attention(
                a[0][None], a[1][None], a[2][None], cfg.window, impl, pv,
                ptr_min_dist=ptr_min_dist, ptr_heads=ptr_heads, ptr_cons=ptr_cons, ptr_renorm=ptr_renorm, **kw
            )
            return o1[0], tuple(x[0] for x in ptr1)
        return loop_map(_one, xs)
    return local_attention(q, k, v, cfg.window, impl, pv, ptr_min_dist=ptr_min_dist, ptr_ban=ptr_ban,
                           ptr_heads=ptr_heads, ptr_cons=ptr_cons, ptr_qb=ptr_qb, ptr_ban_src=ptr_ban_src, ptr_renorm=ptr_renorm)


def _qkv_bwd_mode(cfg, tail):
    """False | True (f32 HIGHEST) | "bf16" (--tail_qkv_bwd_bf16: ті самі точні добутки без f32-режиму PE)."""
    if not (tail and getattr(cfg, "tail_qkv_bwd_pack", False)):
        return False
    return "bf16" if getattr(cfg, "tail_qkv_bwd_bf16", False) else True


def flex_block(p, x, cfg, tail=False):
    """x (B, T, d) у dtype залишкового потоку (bf16 на TPU). Повертає x того ж dtype."""
    if tail and trunk_nki.final_block_fp8_eligible(p, x, cfg):
        return trunk_nki.final_block_fp8_nki(
            x, p["n1"], p["qkv"], p["o"], p["n2"], p["up"], p["down"],
            int(cfg.heads), int(x.shape[-1] // cfg.heads), int(cfg.window),
            float(cfg.rope_base), float(getattr(cfg, "attn_gain", 1.0)),
        )
    q, k, v = pre_attn(p, x, cfg, tail and getattr(cfg, "tail_qkv_pack", False),
                       pack_qkv_bwd=_qkv_bwd_mode(cfg, tail), tail=tail)
    a = block_attention(q, k, v, cfg, tail)
    if not tail and int(os.environ.get("RQA", "0") or "0") in (2, 3):
        a = jax.lax.stop_gradient(a)
    if tail and getattr(cfg, "tail_lin_bf16", False):
        sel = os.environ.get("TLX", "oud")
        return post_attn(p, x, a, cfg, tail=tail, lin=tuple(linear_xb if c in sel else linear for c in "oud"))
    return post_attn(p, x, a, cfg, tail=tail)
