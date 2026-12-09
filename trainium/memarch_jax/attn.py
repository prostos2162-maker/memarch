"""Каузальна увага з локальним вікном: ключ j видно запиту i ⇔ j ≤ i і i−j < window (window ключів разом із собою).

dense_ref — щільна маскована (CPU-еталон, f32 softmax). splash — Pallas splash_attention для TPU.
Масштаб 1/sqrt(hd) (за замовчуванням SDPA / splash_sdpa)."""
import functools
import math
import os

import jax
import jax.numpy as jnp
from jax.ad_checkpoint import checkpoint_name

if os.environ.get("RNC", "0") == "1" or os.environ.get("RBM", "0") == "1":
    from . import pred_const as _pred_const   # великі pred-константи → u8 (NCC_EMOD021 у плагіні neuron)
    _pred_const.install()


def _win_blocks_ban(ban, nb, b, r, pad_val=True):
    """Зсув маски ключів (B, T) → (B, 1, nb, 1, (r+1)·b) без матеріалізації T×T."""
    B, T = ban.shape
    tb = ban.reshape(B, nb, b)
    parts = []
    for s_ in range(r, -1, -1):
        if s_ == 0:
            parts.append(tb)
        elif s_ >= nb:
            parts.append(jnp.ones_like(tb) if pad_val else jnp.zeros_like(tb))
        else:
            pad = jnp.ones((B, s_, b), bool) if pad_val else jnp.zeros((B, s_, b), bool)
            parts.append(jnp.concatenate([pad, tb[:, :nb - s_]], 1))
    return jnp.concatenate(parts, 2)[:, None, :, None, :]


def _ptr_renorm_inv_l(e_sel, l_sel, is_sink=None, qb_mask=None, ptr_renorm=None):
    """Обернений знаменник softmax 1 / (l_sum · max(floor, 1 - sink_w·p0 - qb_w·p_qb)) без зайвих ділень на (Q,K)."""
    l_safe = jax.lax.stop_gradient(jnp.maximum(l_sel, jnp.float32(1e-30)))
    if ptr_renorm is not None:
        sink_w, qb_w, floor = ptr_renorm
        e_sub = jnp.float32(0.0)
        if sink_w != 0.0 and is_sink is not None:
            e_sink = jnp.sum(jnp.where(is_sink, jax.lax.stop_gradient(e_sel), jnp.float32(0.0)), axis=-1, keepdims=True)
            e_sub = e_sub + jnp.float32(sink_w) * e_sink
        if qb_w != 0.0 and qb_mask is not None:
            e_qb = jnp.sum(jnp.where(qb_mask, jax.lax.stop_gradient(e_sel), jnp.float32(0.0)), axis=-1, keepdims=True)
            e_sub = e_sub + jnp.float32(qb_w) * e_qb
        l_safe = jnp.maximum(l_safe * jnp.float32(floor), l_safe - e_sub)
    return jnp.reciprocal(l_safe)


def _ptr_from_exp(e, m_max, l_sum, m_cand, base_j, T, ptr_heads=None, ptr_cons=None, m_dst=None, m_src=None,
                  is_sink=None, qb_mask=None, ptr_renorm=None, p_pre=None):
    """(s_win, p_win, j_win) форми (B, H', ...) з уже обчисленого e=exp(s-m) (не тримає s живим), без sort і variadic reduce.
    Коли передано ptr_cons=(weights, next_heads, alpha), виконує зсунутий консенсус усередині вікна і повертає 1 канал
    (h02_win, p_cons, j_cons) замість H_p каналів."""
    if ptr_cons is not None:
        weights, next_heads, alpha = ptr_cons
        H_p = min(e.shape[1], len(weights))
        nh_set = {int(h) for h in next_heads}
        m_dir = jax.lax.stop_gradient(m_cand)[:, 0]
        m_src_n = m_dir if m_src is None else jax.lax.stop_gradient(m_src)[:, 0]
        m_nxt = m_dir if m_dst is None else jax.lax.stop_gradient(m_dst)[:, 0]
        is_sink_h = None if is_sink is None else is_sink[:, 0]
        qb_mask_h = None if qb_mask is None else qb_mask[:, 0]
        use_pre = (p_pre is not None) and (ptr_renorm is None)
        p_hp = jax.lax.stop_gradient(p_pre[:, :H_p]) if use_pre else None
        e_hp = None if use_pre else jax.lax.stop_gradient(e[:, :H_p])
        l_safe = None if (use_pre or ptr_renorm is not None) else jax.lax.stop_gradient(jnp.maximum(l_sum[:, :H_p], jnp.float32(1e-30)))
        m_sum = m_max_h = h02_map = None
        for h in range(H_p):
            if use_pre:
                ph = p_hp[:, h]
            elif l_safe is not None:
                ph = e_hp[:, h] / l_safe[:, h]
            else:
                eh = e_hp[:, h]
                ph = eh * _ptr_renorm_inv_l(eh, l_sum[:, h], is_sink=is_sink_h, qb_mask=qb_mask_h, ptr_renorm=ptr_renorm)
            if h in nh_set:
                ph_src = jnp.where(m_src_n, ph, jnp.float32(0.0))
                ph_al = jnp.concatenate([jnp.zeros_like(ph_src[..., :1]), ph_src[..., :-1]], axis=-1)
                ph_al = jnp.where(m_nxt, ph_al, jnp.float32(0.0))
            else:
                ph_al = jnp.where(m_dir, ph, jnp.float32(0.0))
            wh_f = float(weights[h])
            th = ph_al if wh_f == 1.0 else (ph_al * jnp.float32(wh_f))
            m_sum = th if m_sum is None else (m_sum + th)
            m_max_h = th if m_max_h is None else jnp.maximum(m_max_h, th)
            if h in (0, 2):
                h02_map = th if h02_map is None else jnp.maximum(h02_map, th)
        sc = (m_max_h + jnp.float32(alpha) * (m_sum - m_max_h))[:, None]
        sc_top = jax.lax.stop_gradient(jnp.max(sc, axis=-1, keepdims=True))
        valid = sc_top[..., 0] > jnp.float32(0.0)
        k_loc = jnp.arange(sc.shape[-1], dtype=jnp.int32)
        k_win = jax.lax.stop_gradient(jnp.max(jnp.where(sc == sc_top, k_loc, -1), axis=-1))
        j_win = jnp.where(valid, jnp.clip(base_j + k_win, 0, T - 1), 0)
        p_win = jax.lax.stop_gradient(jnp.where(valid, sc_top[..., 0], jnp.float32(0.0)))
        if h02_map is not None:
            h02_eq = jnp.where(k_win[..., None] == k_loc, h02_map[:, None], jnp.float32(0.0))
            h02_win = jax.lax.stop_gradient(jnp.where(valid, jnp.max(h02_eq, axis=-1), jnp.float32(0.0)))
        else:
            h02_win = jnp.zeros_like(p_win)
        return h02_win, p_win, j_win

    if isinstance(ptr_heads, (tuple, list)):
        h_idx = jnp.asarray([int(h) for h in ptr_heads], dtype=jnp.int32)
        e = e[:, h_idx]
        m_max = m_max[:, h_idx]
        l_sum = l_sum[:, h_idx]
    elif ptr_heads is not None and 0 < int(ptr_heads) < e.shape[1]:
        H_p = int(ptr_heads)
        e = e[:, :H_p]
        m_max = m_max[:, :H_p]
        l_sum = l_sum[:, :H_p]
    e_c = jax.lax.stop_gradient(jnp.where(m_cand, e, jnp.float32(0.0)))
    ec = jax.lax.stop_gradient(jnp.max(e_c, axis=-1, keepdims=True))
    inv_l = _ptr_renorm_inv_l(e, l_sum, is_sink=is_sink, qb_mask=qb_mask, ptr_renorm=ptr_renorm)
    valid = ec[..., 0] > jnp.float32(0.0)
    k_loc = jnp.arange(e.shape[-1], dtype=jnp.int32)
    k_win = jax.lax.stop_gradient(jnp.max(jnp.where(e_c == ec, k_loc, -1), axis=-1))
    j_win = jnp.clip(base_j + k_win, 0, T - 1)
    p_win = jax.lax.stop_gradient(jnp.where(valid, ec[..., 0] * inv_l[..., 0], jnp.float32(0.0)))
    s_win = jax.lax.stop_gradient(jnp.where(
        valid, m_max[..., 0] + jnp.log(jnp.maximum(ec[..., 0], jnp.float32(1e-38))), jnp.float32(-1e9)
    ))
    j_win = jnp.where(valid, j_win, 0)
    return s_win, p_win, j_win


def _blk_ptr_from_exp(e, m, l, nb, b, r, window, T, ptr_min_dist, ptr_ban=None, ptr_heads=None, ptr_cons=None,
                      ptr_qb=None, ptr_ban_src=None, ptr_renorm=None, p_pre=None):
    """Спільне видобування вказівника з блочної віконної уваги."""
    B = e.shape[0]
    i = jnp.arange(nb)[:, None, None] * b + jnp.arange(b)[None, :, None]
    j = (jnp.arange(nb)[:, None, None] - r) * b + jnp.arange((r + 1) * b)[None, None, :]
    win_geom = (j > 0) & (i - j < window)
    m_src_g = (win_geom & (j <= i - ptr_min_dist))[None, None, ...]
    m_cand = m_src_g
    m_dst = (win_geom & (j <= i - max(1, ptr_min_dist - 1)))[None, None, ...] if ptr_cons is not None else None
    if ptr_ban is not None:
        ban_w = _win_blocks_ban(ptr_ban, nb, b, r)
        m_cand = m_cand & (~ban_w)
        if m_dst is not None:
            m_dst = m_dst & (~ban_w)
    m_src = m_src_g
    if ptr_ban_src is not None and ptr_cons is not None:
        m_src = m_src & (~_win_blocks_ban(ptr_ban_src, nb, b, r))
    is_sink = (j == 0)[None, None, ...] if (ptr_renorm is not None and ptr_renorm[0] != 0.0) else None
    qb_mask = _win_blocks_ban(ptr_qb, nb, b, r, pad_val=False) if (ptr_qb is not None and ptr_renorm is not None and ptr_renorm[1] != 0.0) else None
    base_j = ((jnp.arange(nb, dtype=jnp.int32) - r) * b)[None, None, :, None]
    s_w, p_w, j_w = _ptr_from_exp(
        e, m, l, m_cand, base_j, T, ptr_heads=ptr_heads, ptr_cons=ptr_cons, m_dst=m_dst, m_src=m_src,
        is_sink=is_sink, qb_mask=qb_mask, ptr_renorm=ptr_renorm, p_pre=p_pre,
    )
    H_p = s_w.shape[1]
    return s_w.reshape(B, H_p, T), p_w.reshape(B, H_p, T), j_w.reshape(B, H_p, T)


def dense_ref(q, k, v, window, ptr_min_dist=0, ptr_ban=None, ptr_heads=None, ptr_cons=None,
              ptr_qb=None, ptr_ban_src=None, ptr_renorm=None):
    """q, k, v: (B, H, T, hd). Оцінки й softmax у f32, вихід — у dtype v."""
    T, hd = q.shape[-2], q.shape[-1]
    s = jnp.einsum("bhqd,bhkd->bhqk", q, k, preferred_element_type=jnp.float32,
                   precision=jax.lax.Precision.HIGHEST) * (1.0 / math.sqrt(hd))
    i = jnp.arange(T)[:, None]
    j = jnp.arange(T)[None]
    ok = (j <= i) & (i - j < window)
    s = jnp.where(ok, s, -jnp.inf)
    if ptr_min_dist <= 0:
        p = jax.nn.softmax(s, -1)
        o = jnp.einsum("bhqk,bhkd->bhqd", p, v.astype(jnp.float32), precision=jax.lax.Precision.HIGHEST)
        return o.astype(v.dtype)
    m = jax.lax.stop_gradient(jnp.max(s, -1, keepdims=True))
    e = jnp.exp(s - m)
    l = jnp.sum(e, -1, keepdims=True)
    o = jnp.einsum("bhqk,bhkd->bhqd", e / l, v.astype(jnp.float32), precision=jax.lax.Precision.HIGHEST)
    win_geom = (j > 0) & (i - j < window)
    m_src_g = (win_geom & (j <= i - ptr_min_dist))[None, None, :, :]
    m_cand = m_src_g
    m_dst = (win_geom & (j <= i - max(1, ptr_min_dist - 1)))[None, None, :, :] if ptr_cons is not None else None
    if ptr_ban is not None:
        ban_m = ~ptr_ban[:, None, None, :]
        m_cand = m_cand & ban_m
        if m_dst is not None:
            m_dst = m_dst & ban_m
    m_src = m_src_g & (~ptr_ban_src[:, None, None, :]) if (ptr_ban_src is not None and ptr_cons is not None) else m_src_g
    is_sink = (j == 0)[None, None, :, :] if (ptr_renorm is not None and ptr_renorm[0] != 0.0) else None
    qb_mask = ptr_qb[:, None, None, :] if (ptr_qb is not None and ptr_renorm is not None and ptr_renorm[1] != 0.0) else None
    ptr = _ptr_from_exp(e, m, l, m_cand, 0, T, ptr_heads=ptr_heads, ptr_cons=ptr_cons, m_dst=m_dst, m_src=m_src,
                        is_sink=is_sink, qb_mask=qb_mask, ptr_renorm=ptr_renorm)
    return o.astype(v.dtype), ptr


@functools.lru_cache(maxsize=None)
def _splash_kernel(H, T, window, bq, bkv, bkvc):
    from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_kernel as sk
    from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_mask as sm
    # splash: «window−1 попередніх ключів + сам» = наше вікно (q − kv < window)
    mask = sm.MultiHeadMask([sm.LocalMask((T, T), (window - 1, 0), 0) for _ in range(H)])
    bs = sk.BlockSizes(block_q=bq, block_kv_compute=bkvc, block_kv=bkv,
                       block_q_dkv=bq, block_kv_dkv=bkv, block_kv_dkv_compute=bkvc,
                       block_q_dq=bq, block_kv_dq=bkv)
    # будується під трасуванням (перший виклик усередині jit) → масиви маски ставали трейсерами й
    # потрапляли в lru_cache (UnexpectedTracerError / «compiled for 231 inputs but called with 217»).
    with jax.ensure_compile_time_eval():
        return sk.make_splash_mha(mask=mask, block_sizes=bs, head_shards=1, q_seq_shards=1)


def splash(q, k, v, window, bq=1024, bkv=1024, bkvc=512):
    """TPU: splash_attention (Pallas, свій bwd). q заздалегідь множиться на 1/sqrt(hd) — у JAX-splash масштаб
    не вбудований. (Не перевірено на CPU; паритет з dense_ref — тест на TPU.)"""
    B, H, T, hd = q.shape

    def _blk(n, pref):                     # найбільший блок ≤ pref, на який n ділиться (splash вимагає кратності)
        for b in (pref, 1024, 512, 256, 128):
            if b <= pref and b <= n and n % b == 0:
                return b
        return n
    # 12.11: короткі рядки етапу 1 (768, 1280, …) падали: «bkv=768 must be a multiple of bkv_compute=512».
    # Для T=8192 блоки ті самі (1024/1024/512).
    bq, bkv = _blk(T, bq), _blk(T, bkv)
    bkvc = _blk(bkv, bkvc)
    kern = _splash_kernel(H, T, window, bq, bkv, bkvc)
    q = (q.astype(jnp.float32) * (1.0 / math.sqrt(hd))).astype(q.dtype)
    return jax.vmap(kern)(q, k, v)


def block_ref(q, k, v, window, r=2, ptr_min_dist=0, ptr_ban=None, ptr_heads=None, ptr_cons=None,
              ptr_qb=None, ptr_ban_src=None, ptr_renorm=None):
    """Trainium-порт (16.11): та сама увага з вікном, що dense_ref, але БЕЗ повної матриці T×T. Рядок ріжеться на блоки
    запитів по b = window/r слів; блок запитів бачить ключі r попередніх блоків + свій (r+1 блоків ⊇ вікно), маска та
    сама (j ≤ i, i−j < window). Обчислень (r+1)/r·T·window замість T² (T=8192, вікно 2048, r=2: у 2.7 раза менше),
    пам'ять оцінок — так само. Чистий jnp (матмули йдуть у тензорний блок чипа). Математика = dense_ref (softmax по
    тих самих видимих ключах; невидимі мали −inf). Якщо T ≤ window або T не кратне b — повертає dense_ref."""
    B, H, T, hd = q.shape
    b = window // r
    if T <= window or window % r or T % b:
        return dense_ref(q, k, v, window, ptr_min_dist=ptr_min_dist, ptr_ban=ptr_ban, ptr_heads=ptr_heads, ptr_cons=ptr_cons,
                         ptr_qb=ptr_qb, ptr_ban_src=ptr_ban_src, ptr_renorm=ptr_renorm)
    nb = T // b
    # ключі блока запитів n: блоки n−r … n. БЕЗ вибірки за індексами (сесія 8: два final-блоки вперед+назад = 930 мс
    # при 50 мс уперед — зворотний прохід вибірки це розсіювання (scatter) 164 тис. рядків): блоки ключів зсуваються
    # зрізами й склеюються, тож і вперед, і назад — лише зрізи/склейки. Ті самі числа в тих самих місцях.
    def win_blocks(t):
        tb = t.reshape(B, H, nb, b, hd)
        parts = []
        for s_ in range(r, -1, -1):                      # зсув на s_ блоків назад (перші s_ блоків — нулі під маскою)
            if s_ == 0:
                parts.append(tb)
            elif s_ >= nb:
                parts.append(jnp.zeros_like(tb))
            else:
                parts.append(jnp.concatenate([jnp.zeros((B, H, s_, b, hd), t.dtype), tb[:, :, :nb - s_]], 2))
        return jnp.concatenate(parts, 3)                 # (B,H,nb,(r+1)·b,hd)
    kb, vb = win_blocks(k), win_blocks(v)
    qb = q.reshape(B, H, nb, b, hd)
    s = jnp.einsum("bhnqd,bhnkd->bhnqk", qb, kb, preferred_element_type=jnp.float32,
                   precision=jax.lax.Precision.HIGHEST) * (1.0 / math.sqrt(hd))
    i = jnp.arange(nb)[:, None, None] * b + jnp.arange(b)[None, :, None]                 # позиція запиту
    j = (jnp.arange(nb)[:, None, None] - r) * b + jnp.arange((r + 1) * b)[None, None, :]  # позиція ключа (<0 — доповнення)
    ok = (j >= 0) & (j <= i) & (i - j < window)
    s = jnp.where(ok, s, -jnp.inf)
    if ptr_min_dist <= 0:
        p = jax.nn.softmax(s, -1)
        o = jnp.einsum("bhnqk,bhnkd->bhnqd", p, vb.astype(jnp.float32), precision=jax.lax.Precision.HIGHEST)
        return o.reshape(B, H, T, hd).astype(v.dtype)
    m = jax.lax.stop_gradient(jnp.max(s, -1, keepdims=True))
    e = jnp.exp(s - m)
    l = jnp.sum(e, -1, keepdims=True)
    p = e / l
    o = jnp.einsum("bhnqk,bhnkd->bhnqd", p, vb.astype(jnp.float32), precision=jax.lax.Precision.HIGHEST)
    ptr = _blk_ptr_from_exp(e, m, l, nb, b, r, window, T, ptr_min_dist, ptr_ban=ptr_ban, ptr_heads=ptr_heads, ptr_cons=ptr_cons,
                            ptr_qb=ptr_qb, ptr_ban_src=ptr_ban_src, ptr_renorm=ptr_renorm)
    return o.reshape(B, H, T, hd).astype(v.dtype), ptr


# ---------------------------------------------------------------------------------------------- сесія 10 (Trainium)
# Блокова увага з ВЛАСНИМ зворотним проходом (перерахунок p з lse, як flash): залишки — q, k, v, lse (а не p (H,T,3b)
# f32 ≈ 1 ГБ на блок на рядок) → менше пам'яті хвоста (2 рядки на ядро). Точність множень — pv:
#   "f32" — як block_ref: оцінки з bf16-входів у f32, P·v і всі множення назад у f32 (HIGHEST);
#   "ref" — як Pallas-ядра головного прогону на TPU (splash / rope_read_v3: e.astype(bf16)·v з f32-накопиченням,
#           ділення на l у f32; назад: bf16(p)ᵀ·do, bf16(ds)·k) — ТАК вчилась модель на TPU; «f32» точніше за TPU.
def _blk_shift_sum(tb_parts, nb, r):
    """Транспозиція _win_blocks: (B,H,nb,(r+1)·b,hd) → (B,H,nb,b,hd): частина зі зсувом s_ повертається на s_ назад."""
    B, H, _, L, hd = tb_parts.shape
    b = L // (r + 1)
    out = None
    for i, s_ in enumerate(range(r, -1, -1)):
        part = tb_parts[:, :, :, i * b:(i + 1) * b]
        if s_ == 0:
            sh = part
        elif s_ >= nb:
            continue
        else:
            sh = jnp.concatenate([part[:, :, s_:], jnp.zeros((B, H, s_, b, hd), part.dtype)], 2)
        out = sh if out is None else out + sh
    return out


def _win_blocks(t, nb, b, r):
    B, H, T, hd = t.shape
    tb = t.reshape(B, H, nb, b, hd)
    parts = []
    for s_ in range(r, -1, -1):
        if s_ == 0:
            parts.append(tb)
        elif s_ >= nb:
            parts.append(jnp.zeros_like(tb))
        else:
            parts.append(jnp.concatenate([jnp.zeros((B, H, s_, b, hd), t.dtype), tb[:, :, :nb - s_]], 2))
    return jnp.concatenate(parts, 3)


def _blk_mask(nb, b, r, window):
    if os.environ.get("RBM", "0") == "1":
        # RBM (виправлено): факторизована 2-D маска band[iq,k] & okn[n,k] із 1-D jnp.arange (без 3-D 21M iota і без
        # великих u8/pred-констант та optimization_barrier)
        iq = jnp.arange(b, dtype=jnp.int32)[:, None]
        k = jnp.arange((r + 1) * b, dtype=jnp.int32)[None, :]
        band = (k - r * b <= iq) & (r * b + iq - k < window)
        okn = ((jnp.arange(nb, dtype=jnp.int32)[:, None] - r) * b + k) >= 0
        return band[None, :, :] & okn[:, None, :]
    i = jnp.arange(nb)[:, None, None] * b + jnp.arange(b)[None, :, None]
    j = (jnp.arange(nb)[:, None, None] - r) * b + jnp.arange((r + 1) * b)[None, None, :]
    return (j >= 0) & (j <= i) & (i - j < window)


def _mm(eq, a, b, pv, f32_operands):
    """einsum з f32-накопиченням: pv="ref" — bf16-входи (округлення до bf16, як у ядрах TPU); "f32" — f32 HIGHEST."""
    if pv == "ref":
        return jnp.einsum(eq, a.astype(jnp.bfloat16), b.astype(jnp.bfloat16), preferred_element_type=jnp.float32)
    if f32_operands:
        a, b = a.astype(jnp.float32), b.astype(jnp.float32)
    return jnp.einsum(eq, a, b, preferred_element_type=jnp.float32, precision=jax.lax.Precision.HIGHEST)


def _blk_fwd_core(q, k, v, window, r, pv, compact=False, ptr_min_dist=0, ptr_ban=None, ptr_heads=None, ptr_cons=None,
                  ptr_qb=None, ptr_ban_src=None, ptr_renorm=None):
    if compact and pv != "f32":
        raise ValueError("The output-based softmax gradient requires f32 attention probabilities")
    B, H, T, hd = q.shape
    b = window // r
    nb = T // b
    sc = 1.0 / math.sqrt(hd)
    kb, vb = _win_blocks(k, nb, b, r), _win_blocks(v, nb, b, r)
    qb = q.reshape(B, H, nb, b, hd)
    s = jnp.einsum("bhnqd,bhnkd->bhnqk", qb, kb, preferred_element_type=jnp.float32,
                   precision=jax.lax.Precision.HIGHEST) * sc
    ok = _blk_mask(nb, b, r, window)
    s = jnp.where(ok, s, -jnp.inf)
    m = jnp.max(s, -1, keepdims=True)
    e = jnp.exp(s - m)
    l = jnp.sum(e, -1, keepdims=True)
    if pv == "ref":
        o = _mm("bhnqk,bhnkd->bhnqd", e, vb, "ref", False) / l
    else:
        o = _mm("bhnqk,bhnkd->bhnqd", e / l, vb, "f32", True)
    # Похідна softmax потребує суми P*dP по рядку. Для f32 можна взяти той самий скаляр
    # як добуток dO та O до приведення до dtype v, оскільки O = P·V.
    residual = (m, l, o) if compact else m + jnp.log(l)
    if ptr_min_dist <= 0:
        return o.reshape(B, H, T, hd).astype(v.dtype), residual
    ptr = _blk_ptr_from_exp(e, m, l, nb, b, r, window, T, ptr_min_dist, ptr_ban=ptr_ban, ptr_heads=ptr_heads, ptr_cons=ptr_cons,
                            ptr_qb=ptr_qb, ptr_ban_src=ptr_ban_src, ptr_renorm=ptr_renorm)
    return o.reshape(B, H, T, hd).astype(v.dtype), residual, ptr


@functools.partial(jax.custom_vjp, nondiff_argnums=(3, 4, 5, 6))
def block_attn(q, k, v, window, r=2, pv="f32", compact=False):
    """Та сама увага, що block_ref (pv="f32" — та сама точність уперед), з власним VJP (перерахунок p)."""
    return _blk_fwd_core(q, k, v, window, r, pv, compact)[0]


def _block_attn_fwd(q, k, v, window, r, pv, compact):
    o, residual = _blk_fwd_core(q, k, v, window, r, pv, compact)
    return o, (q, k, v, residual)


def _block_attn_bwd(window, r, pv, compact, res, g):
    q, k, v, residual = res
    B, H, T, hd = q.shape
    b = window // r
    nb = T // b
    sc = 1.0 / math.sqrt(hd)
    kb, vb = _win_blocks(k, nb, b, r), _win_blocks(v, nb, b, r)
    qb = q.reshape(B, H, nb, b, hd)
    s = jnp.einsum("bhnqd,bhnkd->bhnqk", qb, kb, preferred_element_type=jnp.float32,
                   precision=jax.lax.Precision.HIGHEST) * sc
    ok = _blk_mask(nb, b, r, window)
    do = g.reshape(B, H, nb, b, hd)
    if compact:
        m, l, o = residual
        p = jnp.exp(jnp.where(ok, s, -jnp.inf) - m) / l
        correction = jnp.sum(do.astype(jnp.float32) * o, -1, keepdims=True)
    else:
        p = jnp.where(ok, jnp.exp(s - residual), 0.0)                             # (B,H,nb,b,(r+1)b)
    f32o = pv != "ref"
    dv_b = _mm("bhnqk,bhnqd->bhnkd", p, do, pv, f32o)
    # dO та V вже у bf16 у бойовому прогоні. Добутки цих входів точні у f32,
    # а накопичення лишається f32. P і dS, навпаки, потребують f32-входів.
    cast_dp = f32o and not (compact and do.dtype == vb.dtype == jnp.bfloat16)
    dp = _mm("bhnqd,bhnkd->bhnqk", do, vb, pv, cast_dp)
    if not compact:
        correction = jnp.sum(p * dp, -1, keepdims=True)
    ds = p * (dp - correction)
    dq = _mm("bhnqk,bhnkd->bhnqd", ds, kb, pv, f32o) * sc
    dk_b = _mm("bhnqk,bhnqd->bhnkd", ds, qb, pv, f32o) * sc
    dk = _blk_shift_sum(dk_b, nb, r).reshape(B, H, T, hd)
    dv = _blk_shift_sum(dv_b, nb, r).reshape(B, H, T, hd)
    return dq.reshape(B, H, T, hd).astype(q.dtype), dk.astype(k.dtype), dv.astype(v.dtype)


block_attn.defvjp(_block_attn_fwd, _block_attn_bwd)


def _blk_opt_fwd_core(q, k, v, window, r):
    """block3 з попереднім точним масштабуванням q на 1/√hd = 2⁻ᵏ (hd=256 → 1/16): прибирає 2 проходи s·sc
    по (H,nb,b,L_w) і dk·sc без зниження f32-точності (P·v і всі зворотні матмули — f32 HIGHEST)."""
    B, H, T, hd = q.shape
    b = window // r
    nb = T // b
    sc = 1.0 / math.sqrt(hd)
    m2 = math.log2(sc)
    pow2 = abs(m2 - round(m2)) < 1e-12
    q_eff = (q * jnp.asarray(sc, q.dtype)) if pow2 else q
    post = 1.0 if pow2 else sc
    kb, vb = _win_blocks(k, nb, b, r), _win_blocks(v, nb, b, r)
    qb = q_eff.reshape(B, H, nb, b, hd)
    s = jnp.einsum("bhnqd,bhnkd->bhnqk", qb, kb, preferred_element_type=jnp.float32,
                   precision=jax.lax.Precision.HIGHEST)
    if post != 1.0:
        s = s * post
    ok = _blk_mask(nb, b, r, window)
    s = jnp.where(ok, s, -jnp.inf)
    m = jnp.max(s, -1, keepdims=True)
    e = jnp.exp(s - m)
    l = jnp.sum(e, -1, keepdims=True)
    p = e / l
    o = _mm("bhnqk,bhnkd->bhnqd", p, vb, "f32", True)
    return o.reshape(B, H, T, hd).astype(v.dtype), (q_eff, k, v, p, o)


def _blk_opt_bwd_core(window, r, res, g):
    q_eff, k, v, p, o = res
    B, H, T, hd = q_eff.shape
    b = window // r
    nb = T // b
    sc = 1.0 / math.sqrt(hd)
    m2 = math.log2(sc)
    pow2 = abs(m2 - round(m2)) < 1e-12
    kb, vb = _win_blocks(k, nb, b, r), _win_blocks(v, nb, b, r)
    qb = q_eff.reshape(B, H, nb, b, hd)
    do = g.reshape(B, H, nb, b, hd)
    correction = jnp.sum(do.astype(jnp.float32) * o, -1, keepdims=True)
    dv_b = _mm("bhnqk,bhnqd->bhnkd", p, do, "f32", True)
    cast_dp = not (do.dtype == vb.dtype == jnp.bfloat16)
    dp = _mm("bhnqd,bhnkd->bhnqk", do, vb, "f32", cast_dp)
    ds = p * (dp - correction)
    dq = _mm("bhnqk,bhnkd->bhnqd", ds, kb, "f32", True) * sc
    dk_b = _mm("bhnqk,bhnqd->bhnkd", ds, qb, "f32", True)
    if not pow2:
        dk_b = dk_b * sc
    dk = _blk_shift_sum(dk_b, nb, r).reshape(B, H, T, hd)
    dv = _blk_shift_sum(dv_b, nb, r).reshape(B, H, T, hd)
    return dq.reshape(B, H, T, hd).astype(q_eff.dtype), dk.astype(k.dtype), dv.astype(v.dtype)


@functools.partial(jax.custom_vjp, nondiff_argnums=(3, 4))
def block_attn_opt(q, k, v, window, r=4):
    return _blk_opt_fwd_core(q, k, v, window, r)[0]


block_attn_opt.defvjp(_blk_opt_fwd_core, _blk_opt_bwd_core)


@functools.partial(jax.custom_vjp, nondiff_argnums=(4, 5, 6, 7, 8, 9, 10, 13))
def _block_attn_ptr(q, k, v, ptr_ban, window, r=2, pv="f32", compact=False, ptr_min_dist=6, ptr_heads=None, ptr_cons=None,
                    ptr_qb=None, ptr_ban_src=None, ptr_renorm=None):
    o, _, ptr = _blk_fwd_core(q, k, v, window, r, pv, compact, ptr_min_dist=ptr_min_dist, ptr_ban=ptr_ban, ptr_heads=ptr_heads, ptr_cons=ptr_cons,
                              ptr_qb=ptr_qb, ptr_ban_src=ptr_ban_src, ptr_renorm=ptr_renorm)
    return o, ptr


def _block_attn_ptr_fwd(q, k, v, ptr_ban, window, r, pv, compact, ptr_min_dist, ptr_heads, ptr_cons, ptr_qb, ptr_ban_src, ptr_renorm):
    o, residual, ptr = _blk_fwd_core(q, k, v, window, r, pv, compact, ptr_min_dist=ptr_min_dist, ptr_ban=ptr_ban, ptr_heads=ptr_heads, ptr_cons=ptr_cons,
                                     ptr_qb=ptr_qb, ptr_ban_src=ptr_ban_src, ptr_renorm=ptr_renorm)
    return (o, ptr), (q, k, v, residual)


def _block_attn_ptr_bwd(window, r, pv, compact, ptr_min_dist, ptr_heads, ptr_cons, ptr_renorm, res, g):
    dq, dk, dv = _block_attn_bwd(window, r, pv, compact, res, g[0])
    return dq, dk, dv, None, None, None


_block_attn_ptr.defvjp(_block_attn_ptr_fwd, _block_attn_ptr_bwd)


def _blk_ptr_cons_fast(qb, kb, k, lse_p, nb, b, r, window, T, ptr_min_dist, ptr_ban=None, ptr_ban_src=None,
                       ptr_cons=None, post=1.0, p_main=None):
    """Витяг зсунутого консенсусу (ptr_cons) одним батчевим s5 по H_p головах (зсунуті k для next_heads)."""
    weights, next_heads, alpha = ptr_cons
    B, H = qb.shape[0], qb.shape[1]
    H_p = min(H, len(weights))
    nh_set = {int(h) for h in next_heads}
    L_w = (r + 1) * b
    # прямі голови — вже побудовані kb; вікна будуємо лише для зсунутих next_heads
    nh_l = [h for h in range(H_p) if h in nh_set]
    if p_main is not None:
        # RS5=2: імовірності основної уваги p = e/l (H_p голів) — exp(s − lse) без окремого exp по кожній голові
        p_m = jax.lax.stop_gradient(p_main[:, :H_p])
        # Зсунуті next_heads: вікно ключів суцільне, тож p[pos−1] у позиції ik = p у позиції ik−1 того ж вікна;
        # ik=0 відкидає geom_nxt (ik>0), тож нуль там нічого не змінює.
        p_sh = jnp.concatenate([jnp.zeros_like(p_m[..., :1]), p_m[..., :-1]], axis=-1)
        p_sh_of = {h: p_sh[:, h] for h in nh_set if h < H_p}
        nh_l = []
    if nh_l:
        k_n = k[:, nh_l]
        k_n = jnp.concatenate([jnp.zeros_like(k_n[:, :, :1]), k_n[:, :, :-1]], axis=2)
        kb_n = _win_blocks(k_n, nb, b, r)
    if p_main is None:
        kb_p = jax.lax.stop_gradient(jnp.stack([kb_n[:, nh_l.index(h)] if h in nh_set else kb[:, h] for h in range(H_p)], 1))
        s5 = jnp.einsum("bhnqd,bhnkd->bhnqk", jax.lax.stop_gradient(qb[:, :H_p]), kb_p,
                        preferred_element_type=jnp.float32, precision=jax.lax.Precision.HIGHEST)
        if post != 1.0:
            s5 = s5 * post
    # RNC (виправлено): 1-D jnp.arange (int32) — без 2-D u8/pred-констант і без optimization_barrier
    iq = jnp.arange(b, dtype=jnp.int32)[:, None]
    ik = jnp.arange(L_w, dtype=jnp.int32)[None, :]
    dist = r * b + iq - ik
    geom_dir = (dist < window) & (dist >= ptr_min_dist)
    geom_nxt = (dist < window - 1) & (dist >= max(1, ptr_min_dist - 1)) & (ik > 0)
    k_loc = jnp.arange(L_w, dtype=jnp.int32)
    j_1d = (jnp.arange(nb, dtype=jnp.int32)[:, None] - r) * b + k_loc[None, :]
    k_ok_dir = jnp.broadcast_to((j_1d > 0)[None, :, :], (B, nb, L_w))
    k_ok_nxt = jnp.broadcast_to((j_1d > 1)[None, :, :], (B, nb, L_w))
    if ptr_ban is not None:
        ban_w = _win_blocks_ban(jax.lax.stop_gradient(ptr_ban), nb, b, r)[:, 0, :, 0, :]
        k_ok_dir = k_ok_dir & (~ban_w)
        k_ok_nxt = k_ok_nxt & (~ban_w)
    if ptr_ban_src is not None:
        bsrc = jax.lax.stop_gradient(ptr_ban_src)
        bsrc_sh = jnp.concatenate([jnp.ones((B, 1), bool), bsrc[:, :-1]], axis=1)
        bsrc_w = _win_blocks_ban(bsrc_sh, nb, b, r)[:, 0, :, 0, :]
        k_ok_nxt = k_ok_nxt & (~bsrc_w)
    lse_s = jax.lax.stop_gradient(lse_p)
    m_sum = m_max_h = h02_map = None
    for h in range(H_p):
        m_h = (k_ok_nxt[:, :, None, :] & geom_nxt[None, None, :, :]) if (h in nh_set) else (k_ok_dir[:, :, None, :] & geom_dir[None, None, :, :])
        if p_main is not None:
            ph_al = jnp.where(m_h, p_sh_of[h] if h in nh_set else p_m[:, h], jnp.float32(0.0))
        else:
            ph_al = jnp.exp(jnp.where(m_h, s5[:, h] - lse_s[:, h], -jnp.inf))
        wh_f = float(weights[h])
        th = ph_al if wh_f == 1.0 else (ph_al * jnp.float32(wh_f))
        m_sum = th if m_sum is None else (m_sum + th)
        m_max_h = th if m_max_h is None else jnp.maximum(m_max_h, th)
        if h in (0, 2):
            h02_map = th if h02_map is None else jnp.maximum(h02_map, th)
    sc = (m_max_h + jnp.float32(alpha) * (m_sum - m_max_h))[:, None]
    if os.environ.get('RAM', '0') == '1':
        # RAM (виправлено): max і найбільший індекс серед рівних у f32 без reverse/TopK і без int32 downcast
        _n = sc.shape[-1]
        sc_sg = jax.lax.stop_gradient(sc)
        sc_top = jnp.max(sc_sg, axis=-1, keepdims=True)
        k_win = jnp.max(jnp.where(sc_sg == sc_top, jnp.arange(_n, dtype=jnp.float32), jnp.float32(-1.0)), axis=-1).astype(jnp.int32)
    else:
        sc_top = jax.lax.stop_gradient(jnp.max(sc, axis=-1, keepdims=True))
        k_win = None
    valid = sc_top[..., 0] > jnp.float32(0.0)
    if k_win is None:
        k_win = jax.lax.stop_gradient(jnp.max(jnp.where(sc == sc_top, k_loc, -1), axis=-1))
    base_j = ((jnp.arange(nb, dtype=jnp.int32) - r) * b)[None, None, :, None]
    j_win = jnp.where(valid, jnp.clip(base_j + k_win, 0, T - 1), 0)
    p_win = jax.lax.stop_gradient(jnp.where(valid, sc_top[..., 0], jnp.float32(0.0)))
    if h02_map is not None:
        if os.environ.get('RHG', '0') == '1':
            # RHG: значення h02_map у вже знайденому k_win — одна вибірка на рядок замість проходу where+max по L_w
            # (h02_map ≥ 0, тож max(where(k == k_win, h02, 0)) = h02[k_win]; побітово те саме)
            _hv = jnp.take_along_axis(h02_map[:, None], jnp.clip(k_win, 0, k_loc.shape[0] - 1)[..., None], axis=-1)[..., 0]
            h02_win = jax.lax.stop_gradient(jnp.where(valid, _hv, jnp.float32(0.0)))
        else:
            h02_win = jax.lax.stop_gradient(jnp.where(valid, jnp.max(jnp.where(k_win[..., None] == k_loc, h02_map[:, None], jnp.float32(0.0)), axis=-1), jnp.float32(0.0)))
    else:
        h02_win = jnp.zeros_like(p_win)
    return h02_win.reshape(B, 1, T), p_win.reshape(B, 1, T), j_win.reshape(B, 1, T)


def block_fast(q, k, v, window, r=2, pv="f32", nodiv=False, ptr_min_dist=0, ptr_ban=None, ptr_heads=None, ptr_cons=None,
               ptr_qb=None, ptr_ban_src=None, ptr_renorm=None):
    """Сесія 12 (стовбур — лише вперед; градієнт — звичайний автодиф): та сама увага, що block_ref (pv="f32") /
    block_attn (pv="ref"), з меншою поелементною роботою на оцінках (H, nb, b, (r+1)·b):
      • 1/√hd = 2⁻ᵏ (hd=256 → 1/16) множиться на q до множення — точно, оцінки побітово ті самі, без проходу «×sc»
        (вихід ПОБІТОВО як block_ref / block_attn — tests/test_trunk_fast.py);
      • nodiv=True (impl "trunk_fast_nd"): o = (e·v)/l замість (e/l)·v — без проходу ділення по всіх оцінках (ділиться лише
        вихід (b, hd)); відмінність — порядок f32-округлень у P·v (у bf16 — ±1 молодший біт частини виходів)."""
    if os.environ.get("RNL", "0") == "1" and pv == "f32":
        from . import trunk_nki as _tr_nki
        if ptr_min_dist <= 0 and _tr_nki.fwd_eligible(q, k, v, window):
            return _tr_nki.trunk_local_attn_nki(q, k, v, window)
        if ptr_min_dist > 0 and _tr_nki.ptr_cons_eligible(q, k, v, window, ptr_min_dist, ptr_cons, ptr_renorm):
            return _tr_nki.trunk_local_attn_ptr_cons_nki(q, k, v, window, ptr_min_dist, ptr_ban, ptr_ban_src, ptr_cons)
    B, H, T, hd = q.shape
    b = window // r
    if T <= window or window % r or T % b:
        return dense_ref(q, k, v, window, ptr_min_dist=ptr_min_dist, ptr_ban=ptr_ban, ptr_heads=ptr_heads, ptr_cons=ptr_cons,
                         ptr_qb=ptr_qb, ptr_ban_src=ptr_ban_src, ptr_renorm=ptr_renorm)
    nb = T // b
    sc = 1.0 / math.sqrt(hd)
    m2 = math.log2(sc)
    if abs(m2 - round(m2)) < 1e-12:
        q, post = q * jnp.asarray(sc, q.dtype), 1.0
    else:
        post = sc
    kb, vb = _win_blocks(k, nb, b, r), _win_blocks(v, nb, b, r)
    qb = q.reshape(B, H, nb, b, hd)
    s = jnp.einsum("bhnqd,bhnkd->bhnqk", qb, kb, preferred_element_type=jnp.float32,
                   precision=jax.lax.Precision.HIGHEST)
    if post != 1.0:
        s = s * post
    s = jnp.where(_blk_mask(nb, b, r, window), s, -jnp.inf)
    m = jax.lax.stop_gradient(((jax.lax.top_k(s, 1)[0]) if os.environ.get("RMX", "0") == "1" else jnp.max(s, -1, keepdims=True)))
    e = jnp.exp(s - m)
    l = jnp.sum(e, -1, keepdims=True)
    use_cons_fast = (ptr_min_dist > 0) and (ptr_cons is not None) and (ptr_renorm is None)
    if pv == "ref":
        o = _mm("bhnqk,bhnkd->bhnqd", e, vb, "ref", False) / l
        p_pre = None
    elif nodiv:
        o = _mm("bhnqk,bhnkd->bhnqd", e, vb, "f32", True) / l
        p_pre = None
    else:
        p_pre = e / l
        o = _mm("bhnqk,bhnkd->bhnqd", p_pre, vb, "f32", True)
        if use_cons_fast and os.environ.get('RS5', '0') != '2':
            p_pre = None
    o = o.reshape(B, H, T, hd).astype(v.dtype)
    if ptr_min_dist <= 0:
        return o
    if use_cons_fast:
        H_p = min(H, len(ptr_cons[0]))
        lse_p = jax.lax.stop_gradient(m[:, :H_p] + jnp.log(jnp.maximum(l[:, :H_p], jnp.float32(1e-30))))
        ptr = _blk_ptr_cons_fast(qb, kb, k, lse_p, nb, b, r, window, T, ptr_min_dist, ptr_ban=ptr_ban,
                                 ptr_ban_src=ptr_ban_src, ptr_cons=ptr_cons, post=post,
                                 p_main=((p_pre if p_pre is not None else e[:, :H_p] / l[:, :H_p])
                                         if os.environ.get('RS5', '0') == '2' else None))
        return o, ptr
    ptr = _blk_ptr_from_exp(e, m, l, nb, b, r, window, T, ptr_min_dist, ptr_ban=ptr_ban, ptr_heads=ptr_heads, ptr_cons=ptr_cons,
                            ptr_qb=ptr_qb, ptr_ban_src=ptr_ban_src, ptr_renorm=ptr_renorm, p_pre=p_pre)
    return o, ptr


def local_attention(q, k, v, window, impl="dense", pv="f32", block_r=4, ptr_min_dist=0, ptr_ban=None, ptr_heads=None, ptr_cons=None,
                    ptr_qb=None, ptr_ban_src=None, ptr_renorm=None):
    """Вибір реалізації. При T ≤ window обидві дають звичайну каузальну увагу (як SDPA is_causal у torch).
    impl="block2" (сесія 10) — block_attn (власний VJP, точність pv).
    impl="block3" — коротші блоки та зведення похідної softmax по каналах за f32."""
    if ptr_min_dist <= 0:
        if impl in ("trunk_fast", "trunk_fast_nd", "trunk_fast_r4", "trunk_fast_r4nd"):   # сесія 12: стовбур (лише вперед) — block_ref/block_attn з меншою поелементною роботою
            # trunk_fast_r4 (20.11): блоки запитів window/4 замість window/2 — ключів на блок 1.25·window замість 1.5·window
            # (менше замаскованих оцінок); та сама математика у f32 (інший лише порядок підсумовування нулів)
            # trunk_fast_r4nd (лише з ptr_copy, R4P+NDP): r=4 і o = (e·v)/l
            return checkpoint_name(block_fast(q, k, v, window, 4 if impl in ("trunk_fast_r4", "trunk_fast_r4nd") else 2, pv,
                                              nodiv=impl in ("trunk_fast_nd", "trunk_fast_r4nd")), "attn_out")
        if impl == "splash":
            return checkpoint_name(splash(q, k, v, window), "attn_out")
        if impl in ("block2", "block3", "block3_opt", "block3_nki"):
            T = q.shape[2]
            if T > window and impl == "block3_nki" and pv == "f32" and block_r > 0:
                b = window // block_r
                if b and window % block_r == 0 and T % b == 0:
                    from . import tail_nki
                    return checkpoint_name(tail_nki.local_attn_nki(q, k, v, window, block_r), "attn_out")
            if T > window and impl == "block3_opt" and pv == "f32" and block_r > 0:
                b = window // block_r
                if b and window % block_r == 0 and T % b == 0:
                    return checkpoint_name(block_attn_opt(q, k, v, window, block_r), "attn_out")
            if T > window and impl == "block3" and pv == "f32" and block_r > 0:
                b = window // block_r
                if b and window % block_r == 0 and T % b == 0:
                    return checkpoint_name(block_attn(q, k, v, window, block_r, pv, compact=True), "attn_out")
            b = window // 2
            if T > window and b and window % 2 == 0 and T % b == 0:
                return checkpoint_name(block_attn(q, k, v, window, 2, pv), "attn_out")
            return checkpoint_name(dense_ref(q, k, v, window), "attn_out")
        if impl == "block":                    # Trainium: блокова увага (точно те саме, без матриці T×T)
            return checkpoint_name(block_ref(q, k, v, window), "attn_out")
        return checkpoint_name(dense_ref(q, k, v, window), "attn_out")
    if impl in ("trunk_fast", "trunk_fast_nd", "trunk_fast_r4", "trunk_fast_r4nd"):
        o, ptr = block_fast(q, k, v, window, 4 if impl in ("trunk_fast_r4", "trunk_fast_r4nd") else 2, pv,
                            nodiv=impl in ("trunk_fast_nd", "trunk_fast_r4nd"), ptr_min_dist=ptr_min_dist,
                            ptr_ban=ptr_ban, ptr_heads=ptr_heads, ptr_cons=ptr_cons,
                            ptr_qb=ptr_qb, ptr_ban_src=ptr_ban_src, ptr_renorm=ptr_renorm)
        return checkpoint_name(o, "attn_out"), ptr
    if impl in ("block2", "block3"):
        T = q.shape[2]
        if T > window and impl == "block3" and pv == "f32" and block_r > 0:
            b = window // block_r
            if b and window % block_r == 0 and T % b == 0:
                o, ptr = _block_attn_ptr(q, k, v, ptr_ban, window, block_r, pv, True, ptr_min_dist, ptr_heads, ptr_cons,
                                         ptr_qb, ptr_ban_src, ptr_renorm)
                return checkpoint_name(o, "attn_out"), ptr
        b = window // 2
        if T > window and b and window % 2 == 0 and T % b == 0:
            o, ptr = _block_attn_ptr(q, k, v, ptr_ban, window, 2, pv, False, ptr_min_dist, ptr_heads, ptr_cons,
                                     ptr_qb, ptr_ban_src, ptr_renorm)
            return checkpoint_name(o, "attn_out"), ptr
        o, ptr = dense_ref(q, k, v, window, ptr_min_dist=ptr_min_dist, ptr_ban=ptr_ban, ptr_heads=ptr_heads, ptr_cons=ptr_cons,
                           ptr_qb=ptr_qb, ptr_ban_src=ptr_ban_src, ptr_renorm=ptr_renorm)
        return checkpoint_name(o, "attn_out"), ptr
    if impl == "block":
        o, ptr = block_ref(q, k, v, window, ptr_min_dist=ptr_min_dist, ptr_ban=ptr_ban, ptr_heads=ptr_heads, ptr_cons=ptr_cons,
                           ptr_qb=ptr_qb, ptr_ban_src=ptr_ban_src, ptr_renorm=ptr_renorm)
        return checkpoint_name(o, "attn_out"), ptr
    o, ptr = dense_ref(q, k, v, window, ptr_min_dist=ptr_min_dist, ptr_ban=ptr_ban, ptr_heads=ptr_heads, ptr_cons=ptr_cons,
                       ptr_qb=ptr_qb, ptr_ban_src=ptr_ban_src, ptr_renorm=ptr_renorm)
    return checkpoint_name(o, "attn_out"), ptr
