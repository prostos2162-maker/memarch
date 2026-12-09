"""Схема Стефана «Викривлений простір-час v3» (RST=1/2): chip-ready навчання стовбура БЕЗ зворотного проходу (0-vjp, 0-W^T).

Ключова ідея Стефана (fabric_curved.webp): шари стовбура — не «рівний ряд» і не жорсткий ланцюжок, а ВИМІРИ викривленого
простору-часу, зв'язані метричним тензором g_ij(h0), що формується масою моделі і плавно вчиться без бекворду:
  1. ВИКРИВЛЕНА МЕТРИКА ПРОСТОРУ-ЧАСУ g_ij(h0) = clip(g0_ij + 0.25·tanh(φ(h0)·M_metric), 0.35, 1.65):
     u_i = h0 + Σ_{j<i} g_ij(h0)·y_j. На старті з ckpt 39000 g0 = [1, 1, 1, 1, 1, 1], M_metric = 0 → 0.00% шоку!
     Зв'язки НЕ гасяться до 0, а плавно вигинаються під дією локального моменту τ_ij = ⟨du_i, y_j⟩ (0-vjp, 0-W^T).
  2. КОМПАКТНИЙ ГОРИЗОНТ КРИВИНИ (RST=1: W_lin(D) + M_tidal(D/2) + M_drag + M_metric; RST=2: лише M_metric):
     RST=2 скорочує горизонт до 0.564 мс (проти 4.354 мс у RST=1), звільняючи бюджет під УСІ 100% токенів!
  3. ТРАНСПОРТ КРИСТОФФЕЛЯ + LNC=2 NKI-ЯДРА (stefan_nki.get_full100(): компактні 2-way FP8 dW + hardware 4D
     nisa.dma_transpose + ping-pong RMSNorm_bwd + злитий O_tidal128 + hardware nisa.dma_compute 5-way sum):
     усі 4 виміри активні щокроку на 100% усіх слів (T_act=8192, БЕЗ вікна, 0-delay, повний g_qkv + V_T pullback)!
  4. ОБЕРТОВИЙ KACZMARZ CG (B_T, C_T, O_T, V_T/QKV_T): 1 вимір/крок (T_sub=64), автоматичне 2-прохідне прогрівання
     всіх 4 вимірів під час --trunk_dry (0 додаткових прямих проходів!).

Перевірений бюджет на trn2 (B=1, T=8192, d=2560, H=10, hd=256, H_ff=5120, V=131328, заморожена база = 362.000 мс):
  • RST=2 (РЕКОМЕНДОВАНО, T_act=8192 = 100% УСІХ СЛІВ = 524,288 ток/крок, RST_DELAY=0, RST_VPULL=1, RST_SUBT=64):
      повна 4-шарова програма stefan_upd_phase + 0.564 (hread) + 362.000 (база) < 419.1 мс (> 1.25M ток/с, rc=0, dma=OK)!
      Якість на 200 кроках реального 1.0B ckpt 39000 (B_accum=2, 400 свіжих батчів): +0.14% проти Seq_bwd 100% (2.7499 vs 2.7461)!
  • RST=1 (повний горизонт W_lin/M_tidal, T_act=3072 = 37.5%, RST_CTX=1, RST_SUBT=128):
      400.81 мс (1.308M ток/с, усі dma=OK).

Прапорці (fast_flags.py):
  RST=0 (типово): вимкнено (100% побітова ідентичність).
  RST=2: рекомендований повний 100%-токенний режим (T_act=8192, RST_DELAY=0, RST_VPULL=1, < 419.1 мс, > 1.25M ток/с).
  RST=1: повний горизонт W_lin/M_tidal + перекривний тайлінг 128×256 (T_act=3072)."""
import dataclasses as _dc
import math
import os
import jax
import jax.numpy as jnp

from . import ce, induct, light, model, prims, rope, stefan_nki, trunk_nki

F32 = jnp.float32
BF = jnp.bfloat16
FP8 = jnp.float8_e5m2


def rst_mode():
    """0 = OFF, 1 = full Curved Spacetime v3, 2 = zero-extra-horizon-param curved metric + boundary metrics (100% T_act=8192)."""
    v = os.environ.get("RST", "0") or "0"
    return int(v) if v in ("1", "2") else 0


def _env_float(name, default):
    v = os.environ.get(name, "")
    return float(v) if v else float(default)


def _env_int(name, default):
    v = os.environ.get(name, "")
    return int(v) if v else int(default)


def _use_fp8_nki(T, N, K):
    return (trunk_nki._rbf_mode() == 2 and trunk_nki._fp8_bwd_v2_ok(T, K, N))


def _mm_dx(g, w):
    """g (T, N) @ w (N, K) → (T, K) f32. Автоматично використовує zero-transpose RBF=2 nki_dx_e5m2 на trn2."""
    T, N = g.shape
    K = w.shape[1]
    if _use_fp8_nki(T, N, K):
        from . import trunk_bwd_nki
        dx_k = trunk_bwd_nki.get_v2()[0]
        s = trunk_nki._pow2_scale(g)
        inv = (1.0 / s).astype(F32)
        return trunk_nki._run_kernel(
            dx_k[2], jax.ShapeDtypeStruct((T, K), BF),
            (g.astype(BF), w.astype(BF), s.reshape(1, 1), inv.reshape(1, 1)), ()
        ).astype(F32)
    return jax.lax.dot_general(
        g.astype(F32), w.astype(F32), (((1,), (0,)), ((), ())), preferred_element_type=F32
    )


def _mm_dw(g, x):
    """gᵀ (N, T) @ x (T, K) → (N, K) f32. Автоматично використовує zero-transpose RBF=2 nki_dw_e5m2_v6/v4 на trn2."""
    T, N = g.shape
    K = x.shape[1]
    if _use_fp8_nki(T, N, K):
        s = trunk_nki._pow2_scale(g)
        inv = (1.0 / s).astype(F32)
        if T % 512 == 0 and K % 512 == 0 and (N // 2) % 128 == 0 and (K // 512) <= 75:
            dw_k = stefan_nki.get()[0]
        else:
            from . import trunk_bwd_nki
            dw_k = trunk_bwd_nki.get_v2()[1]
        return trunk_nki._run_kernel(
            dw_k[2], jax.ShapeDtypeStruct((N, K), F32),
            (g.astype(BF), x.astype(BF), s.reshape(1, 1), inv.reshape(1, 1)), ()
        )
    return jax.lax.dot_general(
        g.astype(F32), x.astype(F32), (((0,), (0,)), ((), ())), preferred_element_type=F32
    )


def _kaczmarz_sysid_T(X_f, Y_f, M_T, step=0.65, lam=1e-3, n_cg=3):
    """Блочно-качмаржівська проєкція метрики межі g^{μν} = (XXᵀ + λI)⁻¹ на чистих матмулах CG (0 linalg.solve, 0 GPSIMD, 0 транспонувань M_T!).
    M зберігається транспонованою M_T (N, K) для zero-transpose _mm_dx на trn2.
    CG-система A = G + (λ·tr)I та ітерації CG виконуються у F32: у BF16 ULP (~7.8e-3) > λ (1e-3), тому BF16-округлення
    стирало регуляризацію й давало від'ємні власні значення A на повторюваних токенах → вибух/NaN у pᵀAp."""
    dt_mm = BF if M_T.dtype == BF else F32
    X_m = X_f.astype(dt_mm)
    m = X_m.shape[0]
    pred = jax.lax.dot_general(X_m, M_T.astype(dt_mm), (((1,), (1,)), ((), ())), preferred_element_type=F32)
    R = Y_f.astype(F32) - pred                                           # (m, N)
    G = jax.lax.dot_general(X_m, X_m, (((1,), (1,)), ((), ())), preferred_element_type=F32)  # (m, m)
    tr = jnp.mean(jnp.diag(G)) + F32(1e-8)
    # lam_eff >= 1e-2 (10× вище за TF32 ULP ≈ 9.8e-4 на Trn2 TensorEngine): строго СПВ навіть на rank-1 (t_blend) і краща зумовленість CG
    lam_eff = F32(max(float(lam), 1e-2))
    A = G + (lam_eff * tr) * jnp.eye(m, dtype=F32)
    U = jnp.zeros_like(R)
    r, p_ = R, R
    rs = jnp.sum(r * r, axis=0, keepdims=True)
    for _ in range(n_cg):
        Ap = jax.lax.dot_general(A, p_, (((1,), (0,)), ((), ())), preferred_element_type=F32)
        pAp = jnp.sum(p_ * Ap, axis=0, keepdims=True)
        al = jnp.where(pAp > F32(1e-12), rs / jnp.maximum(pAp, F32(1e-12)), F32(0.0))
        U = U + al * p_
        r = r - al * Ap
        rs2 = jnp.sum(r * r, axis=0, keepdims=True)
        beta = jnp.where(rs > F32(1e-12), rs2 / jnp.maximum(rs, F32(1e-12)), F32(0.0))
        p_ = r + beta * p_
        rs = rs2
    dM_T = jax.lax.dot_general(U.astype(dt_mm), X_m, (((0,), (0,)), ((), ())), preferred_element_type=F32)
    out32 = M_T.astype(F32) + F32(step) * dM_T
    # abs(out32) < 1e30 (без jnp.isfinite): ловить і NaN, і ±Inf без uint32 bitcast, який у neuronx-cc 2.28 дає NCC_ISIM019
    return jnp.where(jnp.abs(out32) < F32(1e30), out32, M_T.astype(F32)).astype(M_T.dtype)


def _rope_inv(x, base, pos_off=0, pcut=0.0):
    """Точне обернене обертання RoPE (-sin, з урахуванням pcut для шарів троса) — 0 jax.vjp! x: (B, H, T_, hd)."""
    _, _, T_, hd = x.shape
    c, s = prims.rope_cs(T_, hd, float(base), offset=int(pos_off), pcut=float(pcut))
    c = c[None, None, :, :]
    s = (-s)[None, None, :, :]
    x0, x1 = x[..., :hd // 2], x[..., hd // 2:]
    return jnp.concatenate([x0 * c - x1 * s, x0 * s + x1 * c], axis=-1)


def _metric_pairs(n_rings):
    """Нижньотрикутні пари вимірів (i, j) з 0 <= j < i < n_rings."""
    return tuple((i, j) for i in range(1, n_rings) for j in range(i))


def _ring_is_rope(cfg):
    use_rope = bool(getattr(cfg, "rope", False))
    r_layers = int(getattr(cfg, "rope_layers", 0) or 0)
    out = [False] * int(cfg.light_a)
    for bi in range(int(cfg.light_b)):
        out.append(use_rope and (r_layers == 0 or bi < r_layers))
    return out


def _ring_specs(params, cfg):
    flags = _ring_is_rope(cfg)
    blks = list(params["light_a"]) + list(params["light_b"])
    return list(zip(blks, flags))


def init_past(key, cfg, n_rings=None, mem_dtype=None, **_ignored):
    """Ініціалізація стану МИНУЛОГО: викривлена метрика g_ij(h0) + горизонт W_lin/M_tidal(D/2) + метрики B,C,O,QKV."""
    D, H_ff = int(cfg.d), int(cfg.light_hid)
    if n_rings is None:
        n_rings = int(cfg.light_a) + int(cfg.light_b)
    if mem_dtype is None:
        mem_dtype = cfg.cdt
    r_tid = max(64, D // 2) if D >= 128 else D
    n_pairs = len(_metric_pairs(n_rings))
    Q2 = jnp.linalg.qr(jax.random.normal(key, (D, r_tid), F32))[0].astype(mem_dtype)
    return {
        "Q2": Q2,                                                        # (D, r_tid) приливний скремблер (0.5d)
        "W_lin": jnp.zeros((D, D), mem_dtype),                           # дипольна кривина (без Q1)
        "M_tidal": jnp.zeros((r_tid, D), mem_dtype),                     # приливна квадрупольна кривина (0.5d)
        "M_drag": jnp.zeros((D, n_rings), F32),                          # орбітальна вага вимірів у ТЕПЕРІШНЬОМУ
        "alpha": jnp.zeros((n_rings,), F32),                             # базова вага вимірів (init -> w_l = 1.0)
        # Викривлена метрика простору-часу g_ij(h0) = clip(g0 + 0.25·tanh(φ·M_metric), 0.35, 1.65):
        # Ініціалізація g0 = 1.0 -> 0.00% шоку на ckpt 39000!
        "g0": jnp.ones((max(1, n_pairs),), F32),
        "M_metric": jnp.zeros((D, max(1, n_pairs)), F32),
        # Транспоновані лінійні метрики межі (zero-transpose для nki_dx_e5m2!):
        "B_T": [jnp.zeros((D, H_ff), mem_dtype) for _ in range(n_rings)],
        "C_T": [jnp.zeros((H_ff, D), mem_dtype) for _ in range(n_rings)],
        "O_T": [jnp.zeros((D, D), mem_dtype) for _ in range(n_rings)],
        "QKV_T": [jnp.zeros((3 * D, D), mem_dtype) for _ in range(n_rings)],
        "V_T": [jnp.zeros((D, D), mem_dtype) for _ in range(n_rings)],
    }


def horizon_read(h0, past, curv_mode="tidal"):
    """Коричнева дуга (МИНУЛЕ→ТЕПЕРІШНЄ) + поле викривленої метрики g_ij(h0) (0.564 мс у RST=2, 3.057 мс у RST=1)."""
    B, T, D = h0.shape
    h0f = h0.reshape(-1, D).astype(F32)
    n_rings = int(past["alpha"].shape[0])
    n_pairs = int(past["g0"].shape[0])
    dt_m = past["W_lin"].dtype
    dt_mm = BF if dt_m == BF else F32
    phi = (h0f * jax.lax.rsqrt(jnp.sum(h0f * h0f, axis=-1, keepdims=True) + F32(1e-8))).astype(dt_m)
    fold = F32(0.25) * jnp.tanh(
        jax.lax.dot_general(phi.astype(dt_mm), past["M_metric"].astype(dt_mm), (((1,), (0,)), ((), ())), preferred_element_type=F32)
    )
    g_ij = jnp.clip(past["g0"][None, :] + fold, F32(0.35), F32(1.65)).reshape(B, T, n_pairs)
    if curv_mode == "none":
        return None, g_ij, None, phi.reshape(B, T, D), None
    q2 = jax.nn.relu(_mm_dx(phi, past["Q2"]))
    q2 = q2 * q2
    psi2 = (q2 * jax.lax.rsqrt(jnp.sum(q2 * q2, axis=-1, keepdims=True) + F32(1e-8))).astype(dt_m)
    m_curv = _mm_dx(phi, past["W_lin"]) + _mm_dx(psi2, past["M_tidal"])
    g_drag = jax.lax.dot_general(phi.astype(dt_mm), past["M_drag"].astype(dt_mm), (((1,), (0,)), ((), ())), preferred_element_type=F32)
    g_c = g_drag - jnp.mean(g_drag, axis=-1, keepdims=True)
    w_l = jax.nn.sigmoid(past["alpha"][None, :] - F32(0.5) * g_c) * F32(2.0)
    return m_curv.reshape(B, T, D), g_ij, w_l.reshape(B, T, n_rings), phi.reshape(B, T, D), psi2.reshape(B, T, -1)


def _ring_attn_cfg(cfg):
    """RSA=1 (30.11): увага нерухомих (не-rope) вимірів-шарів — та сама реалізація, що в model.forward_trunk
    (cfg.trunk_attn: block_fast / NKI-ядро RNL з тим самим f32-softmax), а не загальна XLA block2 зі спілами."""
    if os.environ.get("RSA", "0") != "1" or not getattr(cfg, "trunk_attn", ""):
        return cfg
    c = _dc.replace(cfg, attn_impl=cfg.trunk_attn)
    if (os.environ.get("R4P", "0") == "1" and getattr(cfg, "ptr_copy", False)
            and cfg.trunk_attn in ("trunk_fast", "trunk_fast_r4")):
        c = _dc.replace(c, attn_impl="trunk_fast_r4nd" if os.environ.get("NDP", "0") == "1" else "trunk_fast_r4")
    return c


def curved_ring_fwd(blk, u, cfg, is_rope=False, rp0=None, docs=None):
    """Прямий прохід ОДНОГО виміру-шару стовбура (0 бекворду!)."""
    B, T, D = u.shape
    rtr_fast = (os.environ.get("RTR_FAST", "0") == "1")
    n1 = prims.rmsnorm(u, blk["n1"])
    if is_rope:
        qr, kr, qu, ku, v = light.pre_attn_rope(blk, u, cfg)
        rcfg = model.rope_cfg(cfg)
        if rtr_fast:
            # curved_ring_fwd не використовує stats["_ptr"] → без зайвої ptr-роботи на головах (7, 9)!
            rcfg = _dc.replace(rcfg, ptr_heads=())
        a_4d, _, _ = rope.rope_attention(qr, kr, qu, ku, v, *rp0, rcfg, docs=docs)
        q_a, k_a = qr, kr
    else:
        q_a, k_a, v = light.pre_attn(blk, u, cfg, False, False, False)
        if rtr_fast:
            from . import tail_nki as _tn_r
            if _tn_r._attn_eligible(q_a, k_a, v, cfg.window):
                a_4d = _tn_r.local_attn_nki(q_a, k_a, v, cfg.window)
            else:
                a_4d = light.block_attention(q_a, k_a, v, _ring_attn_cfg(cfg), False)
        else:
            a_4d = light.block_attention(q_a, k_a, v, _ring_attn_cfg(cfg), False)
    a_2d = a_4d.transpose(0, 2, 1, 3).reshape(B, T, D)
    # RSF=1 (01.12): o/up/down виміру — ті самі LNC=2 double_row FP8 e5m2 ядра, що RFE у звичайному стовбурі.
    # RTR_FAST=1: _fp8_mm (has_res=0) без зайвого 42-84 МБ читання нульового залишку!
    rsf = (os.environ.get("RSF", "0") == "1" and u.dtype == BF)
    def lin(x_, w_):
        if rsf and trunk_nki.fp8_linear_eligible(x_, w_):
            if rtr_fast:
                return trunk_nki._fp8_mm(x_[0], w_)[None]
            return trunk_nki.trunk_linear_res_fp8_nki(x_, jnp.zeros(x_.shape[:2] + (w_.shape[0],), BF), w_)
        return prims.linear(x_, w_)
    y_attn = lin(a_2d.astype(u.dtype), blk["o"]).astype(u.dtype)
    x_mid = (u + y_attn).astype(u.dtype)
    nu_ffn = prims.rmsnorm(x_mid, blk["n2"])
    s_ffn = lin(nu_ffn.astype(u.dtype), blk["up"]).astype(F32)
    r_ffn = jax.nn.relu(s_ffn)
    z_ffn = (r_ffn * r_ffn).astype(u.dtype)
    y_ffn = lin(z_ffn, blk["down"]).astype(u.dtype)
    y_tot = y_attn.astype(F32) + y_ffn.astype(F32)
    return tuple(jax.lax.stop_gradient(t) for t in (
        y_tot, y_attn.astype(u.dtype), a_2d, z_ffn, r_ffn.astype(u.dtype), s_ffn.astype(u.dtype),
        nu_ffn, x_mid, y_ffn.astype(u.dtype), u, n1, q_a, k_a, v,
    ))


def curved_trunk_fwd(params, consts, x, prep, tau, cfg, past, train=True, dist=None, curv_mode="tidal",
                     _h_emb=None, _gather_blk=None, **_ignored):
    """Прямий прохід стовбура на викривленій тканині простору-часу (0-vjp, 0.00% шоку на ckpt 39000!).
    u_i = h0 + Σ_{j<i} g_ij(h0)·y_j; h_pres = h0 + Σ_i w_i(h0)·y_i + m_curv(h0)."""
    B, T = x.shape
    cdt = cfg.cdt
    use_rope = bool(getattr(cfg, "rope", False))
    qhook = None if dist is None else dist.quantile_hook
    vocab = None if dist is None else dist.vocab

    specs = _ring_specs(params, cfg)
    n_rings = len(specs)
    blk_cur = _gather_blk(specs[0][0]) if (_gather_blk is not None and n_rings > 0) else (specs[0][0] if n_rings > 0 else None)

    h0 = jax.lax.stop_gradient(model.forward_trunk(params, consts, x, prep, tau, cfg, train=False, _stop="emb", _h_emb=_h_emb))
    h0f = h0.astype(F32)
    m_curv, g_ij, w_l, phi, psi2 = horizon_read(h0, past, curv_mode=curv_mode)
    pair_idx = {p: idx for idx, p in enumerate(_metric_pairs(n_rings))}

    tau0 = tau[0] if use_rope else tau
    rope_tau_new = tau[1] if use_rope else None
    stats = {"trust": jnp.mean(consts["lock_w"].astype(F32))}
    docs = (jax.lax.stop_gradient(jnp.cumsum((x == cfg.rope_doc_eos).astype(jnp.int32), axis=1))
            if (use_rope and getattr(cfg, "rope_doc_eos", -1) >= 0) else None)

    parts, ys = [], []
    rp_cached = None
    for i, (blk_raw, is_r) in enumerate(specs):
        blk = blk_cur if _gather_blk is not None else blk_raw
        if i == 0:
            u_i = h0
        else:
            acc = h0f
            for j in range(i):
                pidx = pair_idx[(i, j)]
                acc = acc + g_ij[..., pidx:pidx + 1] * ys[j]
            u_i = acc.astype(cdt)
        blk_next = None
        if _gather_blk is not None and (i + 1) < n_rings:
            # Конвеєрний all_gather наступного шару паралельно з обчисленням поточного!
            nxt_sh, u_i = jax.lax.optimization_barrier((specs[i + 1][0], u_i))
            blk_next = _gather_blk(nxt_sh)
        if is_r and rp_cached is None:
            rope_tau = tau[1]
            sr0 = ce.surprise(prims.rmsnorm(u_i, params["l_norm"]), params["l_head0"], params["l_head1"],
                              x, cfg.ce_chunk, vocab, vocab_loop=bool(getattr(cfg, "ptr_copy", False)))
            rope_tau_new = rope_tau
            if train:
                q = prims.quantile_skip0(sr0, 1 - (getattr(cfg, "rope_frac", 0.0) or cfg.frac))
                q = q if qhook is None else qhook(q)
                rope_tau_new = (rope_tau * F32(0.9) + F32(0.1) * q).astype(F32)
            rope_cap_eff = getattr(cfg, "rope_cap", 0.0) or cfg.cap
            rp_cached = jax.lax.stop_gradient(rope.anchors_from_surprise(
                sr0, rope_tau_new, max(1, round(T * rope_cap_eff)),
                top=bool(getattr(cfg, "rope_anchor_top", False)),
                notopk=bool(getattr(cfg, "rope_anchor_notopk", False)),
            ))
            stats["rope_anchors"] = rp_cached[2].astype(F32).sum(1).mean() / T
        pt = curved_ring_fwd(blk, u_i, cfg, is_rope=is_r, rp0=rp_cached, docs=docs)
        parts.append(pt)
        ys.append(pt[0])
        if _gather_blk is not None:
            blk_cur = blk_next

    if curv_mode == "none":
        h_pres = jax.lax.stop_gradient((h0f + sum(ys)).astype(cdt))
    else:
        h_pres = jax.lax.stop_gradient(
            (h0f + sum(w_l[..., i:i + 1] * ys[i] for i in range(n_rings)) + m_curv).astype(cdt)
        )
    c1, g, st_mix = induct.induct_mix(prep["cand"], prep["on"], prep["bk"], params["mix_w"])
    stats.update(st_mix)
    lh = prims.rmsnorm(h_pres, params["l_norm"])
    ts = dict(
        h=h_pres, lh=lh, s_=None, h_a=h0, tau=tau0,
        rope_tau_new=rope_tau_new, rope_qtau_new=None,
        stats=stats, snaps=None, c1=c1, g=g,
    )
    if bool(getattr(cfg, "ptr_copy", False)):
        ts["on_mix"] = prep["on"]
    ring_acts = dict(h0=h0, parts=parts, g_ij=g_ij, w_l=w_l, phi=phi, psi2=psi2)
    return ts, ring_acts


def curved_trunk_fwd_a(params, consts, x, prep, tau, cfg, past, train=True, dist=None, curv_mode="tidal",
                       _h_emb=None, _gather_blk=None):
    """RTR_FAST=1 перша половина прямого проходу стовбура: emb + induct_in + horizon + light_a + surprise/anchors.
    2× швидша паралельна компіляція й утричі менше RAM у neuronx-cc; та сама математика, що curved_trunk_fwd."""
    B, T = x.shape
    cdt = cfg.cdt
    use_rope = bool(getattr(cfg, "rope", False))
    qhook = None if dist is None else dist.quantile_hook
    vocab = None if dist is None else dist.vocab

    specs = _ring_specs(params, cfg)
    n_la = len(params["light_a"])
    n_rings = len(specs)
    pair_idx = {p: idx for idx, p in enumerate(_metric_pairs(n_rings))}

    blk_cur = _gather_blk(specs[0][0]) if (_gather_blk is not None and n_la > 0) else (specs[0][0] if n_la > 0 else None)
    h0 = jax.lax.stop_gradient(model.forward_trunk(params, consts, x, prep, tau, cfg, train=False, _stop="emb", _h_emb=_h_emb))
    h0f = h0.astype(F32)
    m_curv, g_ij, w_l, phi, psi2 = horizon_read(h0, past, curv_mode=curv_mode)

    parts_a, ys_a = [], []
    for i in range(n_la):
        blk_raw, is_r = specs[i]
        blk = blk_cur if _gather_blk is not None else blk_raw
        if i == 0:
            u_i = h0
        else:
            acc = h0f
            for j in range(i):
                pidx = pair_idx[(i, j)]
                acc = acc + g_ij[..., pidx:pidx + 1] * ys_a[j]
            u_i = acc.astype(cdt)
        blk_next = None
        if _gather_blk is not None and (i + 1) < n_la:
            nxt_sh, u_i = jax.lax.optimization_barrier((specs[i + 1][0], u_i))
            blk_next = _gather_blk(nxt_sh)
        pt = curved_ring_fwd(blk, u_i, cfg, is_rope=is_r, rp0=None, docs=None)
        parts_a.append(pt)
        ys_a.append(pt[0])
        if _gather_blk is not None:
            blk_cur = blk_next

    # Розрахунок u_{n_la} + surprise / anchors для light_b[0] (якщо є трос)
    rope_tau_new = tau[1] if use_rope else tau
    rp_cached = None
    rope_anc_stat = jnp.zeros((), F32)
    has_rope_b = any(is_r for _, is_r in specs[n_la:])
    if has_rope_b:
        acc = h0f
        for j in range(n_la):
            pidx = pair_idx[(n_la, j)]
            acc = acc + g_ij[..., pidx:pidx + 1] * ys_a[j]
        u_b0 = acc.astype(cdt)
        rope_tau = tau[1]
        sr0 = ce.surprise(prims.rmsnorm(u_b0, params["l_norm"]), params["l_head0"], params["l_head1"],
                          x, cfg.ce_chunk, vocab, vocab_loop=bool(getattr(cfg, "ptr_copy", False)))
        rope_tau_new = rope_tau
        if train:
            q = prims.quantile_skip0(sr0, 1 - (getattr(cfg, "rope_frac", 0.0) or cfg.frac))
            q = q if qhook is None else qhook(q)
            rope_tau_new = (rope_tau * F32(0.9) + F32(0.1) * q).astype(F32)
        rope_cap_eff = getattr(cfg, "rope_cap", 0.0) or cfg.cap
        rp_cached = jax.lax.stop_gradient(rope.anchors_from_surprise(
            sr0, rope_tau_new, max(1, round(T * rope_cap_eff)),
            top=bool(getattr(cfg, "rope_anchor_top", False)),
            notopk=bool(getattr(cfg, "rope_anchor_notopk", False)),
        ))
        rope_anc_stat = rp_cached[2].astype(F32).sum(1).mean() / T
    return dict(
        h0=h0, parts_a=parts_a, m_curv=m_curv, g_ij=g_ij, w_l=w_l, phi=phi, psi2=psi2,
        rp_cached=rp_cached, rope_tau_new=rope_tau_new, rope_anc_stat=rope_anc_stat,
    )


def curved_trunk_fwd_b(params, consts, x, prep, tau, cfg, state_a, curv_mode="tidal", _gather_blk=None):
    """RTR_FAST=1 друга половина прямого проходу стовбура: light_b[0..1] + h_pres + induct_mix + lh.
    Приймає лише ys_a (2 тензори замість 24 тензорів parts_a = економія ~1.1 ГБ прогону HBM!) і повертає parts_b."""
    cdt = cfg.cdt
    use_rope = bool(getattr(cfg, "rope", False))
    specs = _ring_specs(params, cfg)
    n_la = len(params["light_a"])
    n_rings = len(specs)
    pair_idx = {p: idx for idx, p in enumerate(_metric_pairs(n_rings))}

    h0 = state_a["h0"]
    h0f = h0.astype(F32)
    ys_a = list(state_a["ys_a"])
    m_curv, g_ij, w_l = state_a["m_curv"], state_a["g_ij"], state_a["w_l"]
    rp_cached = state_a["rp_cached"]
    rope_tau_new = state_a["rope_tau_new"]

    docs = (jax.lax.stop_gradient(jnp.cumsum((x == cfg.rope_doc_eos).astype(jnp.int32), axis=1))
            if (use_rope and getattr(cfg, "rope_doc_eos", -1) >= 0) else None)

    parts_b = []
    ys = list(ys_a)
    n_lb = n_rings - n_la
    blk_cur = _gather_blk(specs[n_la][0]) if (_gather_blk is not None and n_lb > 0) else (specs[n_la][0] if n_lb > 0 else None)

    for k_b in range(n_lb):
        i = n_la + k_b
        blk_raw, is_r = specs[i]
        blk = blk_cur if _gather_blk is not None else blk_raw
        acc = h0f
        for j in range(i):
            pidx = pair_idx[(i, j)]
            acc = acc + g_ij[..., pidx:pidx + 1] * ys[j]
        u_i = acc.astype(cdt)
        blk_next = None
        if _gather_blk is not None and (k_b + 1) < n_lb:
            nxt_sh, u_i = jax.lax.optimization_barrier((specs[i + 1][0], u_i))
            blk_next = _gather_blk(nxt_sh)
        pt = curved_ring_fwd(blk, u_i, cfg, is_rope=is_r, rp0=rp_cached, docs=docs)
        parts_b.append(pt)
        ys.append(pt[0])
        if _gather_blk is not None:
            blk_cur = blk_next

    if curv_mode == "none":
        h_pres = jax.lax.stop_gradient((h0f + sum(ys)).astype(cdt))
    else:
        h_pres = jax.lax.stop_gradient(
            (h0f + sum(w_l[..., i:i + 1] * ys[i] for i in range(n_rings)) + m_curv).astype(cdt)
        )
    tau0 = tau[0] if use_rope else tau
    stats = {"trust": jnp.mean(consts["lock_w"].astype(F32))}
    if rp_cached is not None:
        stats["rope_anchors"] = state_a["rope_anc_stat"]
    c1, g, st_mix = induct.induct_mix(prep["cand"], prep["on"], prep["bk"], params["mix_w"])
    stats.update(st_mix)
    lh = prims.rmsnorm(h_pres, params["l_norm"])
    ts = dict(
        h=h_pres, lh=lh, s_=None, h_a=h0, tau=tau0,
        rope_tau_new=rope_tau_new if use_rope else None, rope_qtau_new=None,
        stats=stats, snaps=None, c1=c1, g=g,
    )
    if bool(getattr(cfg, "ptr_copy", False)):
        ts["on_mix"] = prep["on"]
    return ts, parts_b


# Зворотна сумісність назв
parallel_trunk_fwd = curved_trunk_fwd


def _qkv_unrope_slice(q_a, k_a, v_a, cfg, s0, m, is_rope=False):
    """Зріз (B, H, s0:s0+m, HD) → [unrope(q)/gain, unrope(k), v] у формі (B*m, 3D) (0 W^T!).
    Ділення q на attn_gain дає точну сиру проекцію W_qkv = [W_q; W_k; W_v] → QKV_T збігається з blk['qkv']
    і дозволяє подавати той самий dQKV (з gain) напряму і в g_qkv, і в d_n1 = dQKV @ QKV_T (0 зайвих операцій!)."""
    pcut = float(getattr(cfg, "rope_pcut", 0.0)) if is_rope else 0.0
    gain = float(getattr(cfg, "attn_gain", 1.0))
    q_s = _rope_inv(q_a[:, :, s0:s0 + m, :].astype(F32), cfg.rope_base, pos_off=s0, pcut=pcut)
    if gain != 1.0:
        q_s = q_s * F32(1.0 / gain)
    k_s = _rope_inv(k_a[:, :, s0:s0 + m, :].astype(F32), cfg.rope_base, pos_off=s0, pcut=pcut)
    v_s = v_a[:, :, s0:s0 + m, :].astype(F32)
    D = q_a.shape[1] * q_a.shape[3]
    to2 = lambda t_: t_.transpose(0, 2, 1, 3).reshape(-1, D)
    return jnp.concatenate([to2(q_s), to2(k_s), to2(v_s)], axis=-1)


def warmup_from_acts(ring_acts, past, cfg, step=0.90, sub_t=512, n_cg=6, n_passes=2, v_pull_all=False):
    """Швидке 2-прохідне чисто пряме прогрівання метрик межі (B_T, C_T, O_T, V_T / QKV_T) безпосередньо з ring_acts
    під час --trunk_dry (0 додаткових прямих проходів, 0-bwd, 0-W^T!)."""
    D, H_ff = int(cfg.d), int(cfg.light_hid)
    parts = ring_acts["parts"]
    is_rope_l = _ring_is_rope(cfg)
    _, T_full, _ = ring_acts["h0"].shape
    m = min(T_full, int(sub_t)) if sub_t else T_full
    passes = n_passes if T_full >= 2 * m else 1
    B_n, C_n, O_n, Q_n = list(past["B_T"]), list(past["C_T"]), list(past["O_T"]), list(past["QKV_T"])
    V_n = list(past["V_T"]) if "V_T" in past else [q[2 * D:, :] for q in Q_n]
    for i, pt in enumerate(parts):
        _, y_attn, a_2d, z_ffn, _, s_ffn, nu_ffn, _, y_ffn, _, n1, q_a, k_a, v_a = pt
        Bi, Ci, Oi, Qi, Vi = B_n[i], C_n[i], O_n[i], Q_n[i], V_n[i]
        is_r = is_rope_l[i] if i < len(is_rope_l) else False
        for p_k in range(passes):
            s0 = (p_k * (T_full // passes)) if passes > 1 else 0
            Bi = _kaczmarz_sysid_T(z_ffn[:, s0:s0 + m].reshape(-1, H_ff), y_ffn[:, s0:s0 + m].reshape(-1, D), Bi, step, 1e-3, n_cg)
            Ci = _kaczmarz_sysid_T(nu_ffn[:, s0:s0 + m].reshape(-1, D), s_ffn[:, s0:s0 + m].reshape(-1, H_ff), Ci, step, 1e-3, n_cg)
            Oi = _kaczmarz_sysid_T(a_2d[:, s0:s0 + m].reshape(-1, D), y_attn[:, s0:s0 + m].reshape(-1, D), Oi, step, 1e-3, n_cg)
            if v_pull_all:
                v_s = v_a[:, :, s0:s0 + m, :].transpose(0, 2, 1, 3).reshape(-1, D)
                Vi = _kaczmarz_sysid_T(n1[:, s0:s0 + m].reshape(-1, D), v_s, Vi, step, 1e-3, n_cg)
            else:
                qkv_s = _qkv_unrope_slice(q_a, k_a, v_a, cfg, s0, m, is_rope=is_r)
                Qi = _kaczmarz_sysid_T(n1[:, s0:s0 + m].reshape(-1, D), qkv_s, Qi, step, 1e-3, n_cg)
                Vi = Qi[2 * D:, :]
        B_n[i], C_n[i], O_n[i], Q_n[i], V_n[i] = Bi, Ci, Oi, Qi, Vi
    return dict(past, B_T=B_n, C_T=C_n, O_T=O_n, QKV_T=Q_n, V_T=V_n)


def warmup_boundary_metric(params, consts, x, prep, tau, cfg, past, step=0.90, sub_t=512, n_cg=6, v_pull_all=False):
    """Чисто пряме прогрівання метрик межі B_T, C_T, O_T, V_T / QKV_T (0-bwd, 0-W^T!)."""
    _, acts = curved_trunk_fwd(params, consts, x, prep, tau, cfg, past, train=False, curv_mode="none")
    return warmup_from_acts(acts, past, cfg, step=step, sub_t=sub_t, n_cg=n_cg, n_passes=2, v_pull_all=v_pull_all)


def _tidal_tile_qkv(
    d_yattn, O_T, QKV_T, q_full, k_full, v_full, n1_sub, u_sub, n1w, cfg, sc_t,
    tile_w=128, pos_off=0, tw_len=None, is_rope=False, la0_vonly=False, use_ctx=False, V_T=None,
):
    """Чистий JAX-еталон припливного тайлінгу 128×128 (або перекривного 128×256 при use_ctx=True) + attn_gain + rope_pcut.
    Повна метрика QKV_T (або V_T для нижнього шару при la0_vonly=True), 0 jax.vjp, 0 W^T!"""
    B, H, _, HD = q_full.shape
    D = H * HD
    Tw = int(tw_len) if tw_len is not None else (q_full.shape[2] - int(pos_off))
    c0 = int(pos_off)
    tw = min(Tw, int(tile_w))
    while Tw % tw != 0:
        tw //= 2
    nt = Tw // tw
    dt_mm = BF if O_T.dtype == BF else F32
    gain = float(getattr(cfg, "attn_gain", 1.0))
    pcut = float(getattr(cfg, "rope_pcut", 0.0)) if is_rope else 0.0
    sc_a = F32(1.0 / math.sqrt(HD))

    da_full = _mm_dx(d_yattn, O_T)                                       # (B*Tw, D) f32
    da_t = da_full.reshape(B, nt, tw, H, HD).transpose(0, 3, 1, 2, 4).astype(dt_mm)  # (B, H, nt, tw, HD)
    q_sub = q_full[:, :, c0:c0 + Tw, :]
    k_sub = k_full[:, :, c0:c0 + Tw, :]
    v_sub = v_full[:, :, c0:c0 + Tw, :]
    to_t = lambda a: a.reshape(B, H, nt, tw, HD).astype(dt_mm)
    qf, kf, vf = to_t(q_sub), to_t(k_sub), to_t(v_sub)

    if use_ctx and nt >= 1:
        has_prev = (c0 >= tw)
        dq_l, dk_l, dv_l = [], [], []
        dk_acc = [jnp.zeros((B, H, tw, HD), F32) for _ in range(nt)]
        dv_acc = [jnp.zeros((B, H, tw, HD), F32) for _ in range(nt)]
        causal = jnp.tril(jnp.ones((tw, tw), dtype=jnp.bool_))
        for ti in range(nt):
            q_i, da_i = qf[:, :, ti], da_t[:, :, ti]
            k_i, v_i = kf[:, :, ti], vf[:, :, ti]
            if ti > 0 or has_prev:
                k_p = kf[:, :, ti - 1] if ti > 0 else k_full[:, :, c0 - tw:c0, :].astype(dt_mm)
                v_p = vf[:, :, ti - 1] if ti > 0 else v_full[:, :, c0 - tw:c0, :].astype(dt_mm)
                k2 = jnp.concatenate([k_p, k_i], axis=2)
                v2 = jnp.concatenate([v_p, v_i], axis=2)
                lg = jax.lax.dot_general(q_i, k2, (((3,), (3,)), ((0, 1), (0, 1))), preferred_element_type=F32) * sc_a
                m2 = jnp.concatenate([jnp.ones((tw, tw), dtype=jnp.bool_), causal], axis=1)
                P = jax.nn.softmax(jnp.where(m2[None, None], lg, F32(-1e9)), axis=-1).astype(dt_mm)
                a_rec = jax.lax.dot_general(P, v2, (((3,), (2,)), ((0, 1), (0, 1))), preferred_element_type=F32)
                dP = jax.lax.dot_general(da_i, v2, (((3,), (3,)), ((0, 1), (0, 1))), preferred_element_type=F32)
                dot_da = jnp.sum(da_i.astype(F32) * a_rec, axis=-1, keepdims=True)
                dS = (P.astype(F32) * (dP - dot_da) * sc_a).astype(dt_mm)
                dq_i = jax.lax.dot_general(dS, k2, (((3,), (2,)), ((0, 1), (0, 1))), preferred_element_type=F32)
                dk2 = jax.lax.dot_general(dS, q_i, (((2,), (2,)), ((0, 1), (0, 1))), preferred_element_type=F32)
                dv2 = jax.lax.dot_general(P, da_i, (((2,), (2,)), ((0, 1), (0, 1))), preferred_element_type=F32)
                dq_l.append(dq_i)
                if ti > 0:
                    dk_acc[ti - 1] = dk_acc[ti - 1] + dk2[:, :, :tw, :]
                    dv_acc[ti - 1] = dv_acc[ti - 1] + dv2[:, :, :tw, :]
                dk_acc[ti] = dk_acc[ti] + dk2[:, :, tw:, :]
                dv_acc[ti] = dv_acc[ti] + dv2[:, :, tw:, :]
            else:
                lg = jax.lax.dot_general(q_i, k_i, (((3,), (3,)), ((0, 1), (0, 1))), preferred_element_type=F32) * sc_a
                P = jax.nn.softmax(jnp.where(causal[None, None], lg, F32(-1e9)), axis=-1).astype(dt_mm)
                a_rec = jax.lax.dot_general(P, v_i, (((3,), (2,)), ((0, 1), (0, 1))), preferred_element_type=F32)
                dP = jax.lax.dot_general(da_i, v_i, (((3,), (3,)), ((0, 1), (0, 1))), preferred_element_type=F32)
                dot_da = jnp.sum(da_i.astype(F32) * a_rec, axis=-1, keepdims=True)
                dS = (P.astype(F32) * (dP - dot_da) * sc_a).astype(dt_mm)
                dq_l.append(jax.lax.dot_general(dS, k_i, (((3,), (2,)), ((0, 1), (0, 1))), preferred_element_type=F32))
                dk_acc[ti] = dk_acc[ti] + jax.lax.dot_general(dS, q_i, (((2,), (2,)), ((0, 1), (0, 1))), preferred_element_type=F32)
                dv_acc[ti] = dv_acc[ti] + jax.lax.dot_general(P, da_i, (((2,), (2,)), ((0, 1), (0, 1))), preferred_element_type=F32)
        dQ = jnp.concatenate(dq_l, axis=2)
        dK = jnp.concatenate(dk_acc, axis=2)
        dV = jnp.concatenate(dv_acc, axis=2)
    else:
        lg = jax.lax.dot_general(qf, kf, (((4,), (4,)), ((0, 1, 2), (0, 1, 2))), preferred_element_type=F32) * sc_a
        causal = jnp.tril(jnp.ones((tw, tw), dtype=jnp.bool_))
        P = jax.nn.softmax(jnp.where(causal[None, None, None], lg, F32(-1e9)), axis=-1).astype(dt_mm)
        a_rec = jax.lax.dot_general(P, vf, (((4,), (3,)), ((0, 1, 2), (0, 1, 2))), preferred_element_type=F32)
        dP = jax.lax.dot_general(da_t, vf, (((4,), (4,)), ((0, 1, 2), (0, 1, 2))), preferred_element_type=F32)
        dot_da = jnp.sum(da_t.astype(F32) * a_rec, axis=-1, keepdims=True)
        dS = (P.astype(F32) * (dP - dot_da) * sc_a).astype(dt_mm)
        dQ = jax.lax.dot_general(dS, kf, (((4,), (3,)), ((0, 1, 2), (0, 1, 2))), preferred_element_type=F32).reshape(B, H, Tw, HD)
        dK = jax.lax.dot_general(dS, qf, (((3,), (3,)), ((0, 1, 2), (0, 1, 2))), preferred_element_type=F32).reshape(B, H, Tw, HD)
        dV = jax.lax.dot_general(P, da_t, (((3,), (3,)), ((0, 1, 2), (0, 1, 2))), preferred_element_type=F32).reshape(B, H, Tw, HD)

    if gain != 1.0:
        dQ = dQ * F32(gain)
    dQ = _rope_inv(dQ, cfg.rope_base, pos_off=c0, pcut=pcut)
    dK = _rope_inv(dK, cfg.rope_base, pos_off=c0, pcut=pcut)
    to2 = lambda t_: t_.transpose(0, 2, 1, 3).reshape(-1, D)
    dV2 = to2(dV)
    dQKV = jnp.concatenate([to2(dQ), to2(dK), dV2], axis=-1)             # (B*Tw, 3D) f32
    n1_f = n1_sub.reshape(-1, D)
    g_qkv = sc_t * _mm_dw(dQKV, n1_f)
    d_n1 = _mm_dx(dV2, V_T if V_T is not None else QKV_T[2 * D:, :]) if la0_vonly else _mm_dx(dQKV, QKV_T)
    us_f = u_sub.reshape(-1, D).astype(F32)
    ir0 = jax.lax.rsqrt(jnp.mean(us_f * us_f, axis=-1, keepdims=True) + F32(1e-6))
    u0n = us_f * ir0
    g_n1 = sc_t * jnp.sum(d_n1 * u0n, axis=0)
    dn1 = d_n1 * n1w.astype(F32)
    du_attn = ir0 * (dn1 - u0n * jnp.mean(dn1 * u0n, axis=-1, keepdims=True))
    return g_qkv, g_n1, du_attn


def _ring_step_nki(
    d_l, blk, pt, B_i, C_i, O_i, Q_i, cfg, sc_t_f, c0, Tw,
    is_rope=False, la0_vonly=False, use_ctx=False, cs_pair=None, out_f32=False, V_i=None,
):
    """Злитий zero-copy LNC=2 NKI-крок одного виміру-шару (9.115 мс верхній, 8.20 мс нижній la0 на T_act=4096 trn2, dma=1 OK!)."""
    from . import trunk_bwd_nki
    SD = jax.ShapeDtypeStruct
    D, H_ff = int(cfg.d), int(cfg.light_hid)
    H, HD = int(cfg.heads), D // int(cfg.heads)
    gain = float(getattr(cfg, "attn_gain", 1.0))
    pcut = float(getattr(cfg, "rope_pcut", 0.0)) if is_rope else 0.0
    sc_a = float(1.0 / math.sqrt(HD))

    dw6_k, ez_k, dx_rms_k, t128_k, ctx256_k = stefan_nki.get()
    dx_k = trunk_bwd_nki.get_v2()[0]

    _, _, a_2d, z_ffn, r_ffn, _, nu_ffn, x_mid, _, u_in, n1, q_a, k_a, v_a = pt
    T_full = int(a_2d.shape[1])
    c0_i = int(c0)
    # 0-copy view (B=1 -> reshape без копіювання HBM; зміщення c0_i передається напряму в NKI-ядра!)
    z_all = z_ffn.reshape(T_full, H_ff).astype(BF)
    r_all = r_ffn.reshape(T_full, H_ff).astype(BF)
    nu_all = nu_ffn.reshape(T_full, D).astype(BF)
    xm_all = x_mid.reshape(T_full, D).astype(BF)
    a_all = a_2d.reshape(T_full, D).astype(BF)
    n1_all = n1.reshape(T_full, D).astype(BF)
    u_all = u_in.reshape(T_full, D).astype(BF)
    q_all = q_a.reshape(H * T_full, HD).astype(BF)
    k_all = k_a.reshape(H * T_full, HD).astype(BF)
    v_all = v_a.reshape(H * T_full, HD).astype(BF)

    # Єдиний power-of-2 масштаб E5M2 на шар (target=16 -> 3584× запас зверху і 2.6e5 знизу, 0 зайвих max-проходів!)
    d_l_bf = d_l if d_l.dtype == BF else d_l.astype(BF)
    s_dl = trunk_nki._pow2_scale(d_l_bf, target=16.0).reshape(1, 1)
    i_dl = (F32(1.0) / s_dl).astype(F32)
    i_dw = (F32(sc_t_f) / s_dl).astype(F32)

    g_dn = trunk_nki._run_kernel(dw6_k[2], SD((D, H_ff), F32), (d_l_bf, z_all, s_dl, i_dw), (c0_i,))
    ez = trunk_nki._run_kernel(ez_k[2], SD((Tw, H_ff), BF), (d_l_bf, B_i, r_all, s_dl, i_dl), (c0_i,))
    g_up = trunk_nki._run_kernel(dw6_k[2], SD((H_ff, D), F32), (ez, nu_all, s_dl, i_dw), (c0_i,))

    d_xmid, d_yattn, gn2_p = trunk_nki._run_kernel(
        dx_rms_k[2], (SD((Tw, D), BF), SD((Tw, D), BF), SD((256, D), F32)),
        (ez, C_i, xm_all, blk["n2"].reshape(1, D).astype(BF), d_l_bf, s_dl, i_dl),
        (float(sc_t_f), 1, c0_i, 0, 0, 0),
    )
    g_n2 = jnp.sum(gn2_p, axis=0)
    g_o = trunk_nki._run_kernel(dw6_k[2], SD((D, D), F32), (d_yattn, a_all, s_dl, i_dw), (c0_i,))
    da_full = trunk_nki._run_kernel(dx_k[2], SD((Tw, D), BF), (d_yattn, O_i, s_dl, i_dl), ())

    if cs_pair is not None:
        c_th, s_th = cs_pair
    else:
        c_th, s_th = prims.rope_cs(Tw, HD, float(cfg.rope_base), offset=c0_i, pcut=pcut)
    if use_ctx:
        has_prev = 1 if c0_i >= 128 else 0
        dQKV = trunk_nki._run_kernel(
            ctx256_k[2], SD((Tw, 3 * D), BF), (q_all, k_all, v_all, da_full, c_th, s_th),
            (H, Tw, HD, sc_a, gain, has_prev, T_full, c0_i),
        )
    else:
        dQKV = trunk_nki._run_kernel(
            t128_k[2], SD((Tw, 3 * D), BF), (q_all, k_all, v_all, da_full, c_th, s_th),
            (H, Tw, HD, sc_a, gain, T_full, c0_i),
        )

    g_qkv = trunk_nki._run_kernel(dw6_k[2], SD((3 * D, D), F32), (dQKV, n1_all, s_dl, i_dw), (c0_i,))
    if la0_vonly:
        w_v = V_i if V_i is not None else Q_i
        w_off = 0 if V_i is not None else 2 * D
        du_bf, gn1_p = trunk_nki._run_kernel(
            dx_rms_k[2], (SD((Tw, D), BF), SD((256, D), F32)),
            (dQKV, w_v, u_all, blk["n1"].reshape(1, D).astype(BF), d_xmid, s_dl, i_dl),
            (float(sc_t_f), 0, c0_i, 2 * D, w_off, D),
        )
    else:
        du_bf, gn1_p = trunk_nki._run_kernel(
            dx_rms_k[2], (SD((Tw, D), BF), SD((256, D), F32)),
            (dQKV, Q_i, u_all, blk["n1"].reshape(1, D).astype(BF), d_xmid, s_dl, i_dl),
            (float(sc_t_f), 0, c0_i, 0, 0, 0),
        )
    g_n1 = jnp.sum(gn1_p, axis=0)
    if out_f32:
        g_blk = {"n1": g_n1, "qkv": g_qkv, "o": g_o, "n2": g_n2, "up": g_up, "down": g_dn}
    else:
        g_blk = {
            "n1": g_n1.astype(blk["n1"].dtype),
            "qkv": g_qkv.astype(blk["qkv"].dtype),
            "o": g_o.astype(blk["o"].dtype),
            "n2": g_n2.astype(blk["n2"].dtype),
            "up": g_up.astype(blk["up"].dtype),
            "down": g_dn.astype(blk["down"].dtype),
        }
    return g_blk, du_bf


def _ring_100_nki(i, d_l, d_l_e, s_dl, i_dl, specs, parts, B_i, C_i, O_i, V_i, cs_cache, cfg, kernels, out_f32=False):
    """Один вимір-шар 100%-токенного LNC=2 NKI-графа RST=2 (12.010 мс на trn2, dma=0 OK!)."""
    SD = jax.ShapeDtypeStruct
    D, H_ff = int(cfg.d), int(cfg.light_hid)
    H, HD = int(cfg.heads), D // int(cfg.heads)
    Tw = int(d_l.shape[0])
    gain = float(getattr(cfg, "attn_gain", 1.0))
    sc_a = float(1.0 / math.sqrt(HD))
    dw_k1p, dw_n1p, ez_dmatp, dx_rms_fast, o_t128 = kernels[:5]

    blk, is_r = specs[i]
    _, _, a_2d, z_ffn, r_ffn, _, nu_ffn, x_mid, _, u_in, n1, q_a, k_a, v_a = parts[i]
    c_th, s_th = cs_cache[is_r]
    a_s = a_2d.reshape(Tw, D).astype(BF)
    z_s = z_ffn.reshape(Tw, H_ff).astype(BF)
    r_s = r_ffn.reshape(Tw, H_ff).astype(BF)
    nu_s = nu_ffn.reshape(Tw, D).astype(BF)
    xm_s = x_mid.reshape(Tw, D).astype(BF)
    n1_s = n1.reshape(Tw, D).astype(BF)
    u_s = u_in.reshape(Tw, D).astype(BF)
    q_ht = q_a.reshape(H * Tw, HD).astype(BF)
    k_ht = k_a.reshape(H * Tw, HD).astype(BF)
    v_ht = v_a.reshape(H * Tw, HD).astype(BF)

    g_dn = trunk_nki._run_kernel(dw_k1p[2], SD((D, H_ff), F32), (d_l_e, z_s, i_dl), ())
    ez_e = trunk_nki._run_kernel(ez_dmatp[2], SD((Tw, H_ff), FP8), (d_l, B_i, r_s, s_dl), ())
    g_up = trunk_nki._run_kernel(dw_n1p[2], SD((H_ff, D), F32), (ez_e, nu_s, s_dl, i_dl), (1,))
    d_xmid, d_yattn, d_yattn_e, gn2_p = trunk_nki._run_kernel(
        dx_rms_fast[2],
        (SD((Tw, D), BF), SD((Tw, D), BF), SD((Tw, D), FP8), SD((256, D), F32)),
        (ez_e, C_i, xm_s, blk["n2"].reshape(1, D).astype(BF), d_l, s_dl, i_dl),
        (1.0, 1, 1, 0),
    )
    g_n2 = jnp.sum(gn2_p, axis=0)
    g_o = trunk_nki._run_kernel(dw_n1p[2], SD((D, D), F32), (d_yattn_e, a_s, s_dl, i_dl), (1,))
    dqkv_e, dv_b = trunk_nki._run_kernel(
        o_t128[2], (SD((Tw, 3 * D), FP8), SD((Tw, D), BF)),
        (d_yattn, O_i, q_ht, k_ht, v_ht, c_th, s_th, s_dl),
        (H, Tw, HD, sc_a, gain),
    )
    g_qkv = trunk_nki._run_kernel(dw_n1p[2], SD((3 * D, D), F32), (dqkv_e, n1_s, s_dl, i_dl), (1,))
    du_bf, gn1_p = trunk_nki._run_kernel(
        dx_rms_fast[2], (SD((Tw, D), BF), SD((256, D), F32)),
        (dv_b, V_i, u_s, blk["n1"].reshape(1, D).astype(BF), d_xmid, s_dl, i_dl),
        (1.0, 0, 0, 1),
    )
    g_n1 = jnp.sum(gn1_p, axis=0)
    if out_f32:
        g_blk = {"n1": g_n1, "qkv": g_qkv, "o": g_o, "n2": g_n2, "up": g_up, "down": g_dn}
    else:
        g_blk = {
            "n1": g_n1.astype(blk["n1"].dtype),
            "qkv": g_qkv.astype(blk["qkv"].dtype),
            "o": g_o.astype(blk["o"].dtype),
            "n2": g_n2.astype(blk["n2"].dtype),
            "up": g_up.astype(blk["up"].dtype),
            "down": g_dn.astype(blk["down"].dtype),
        }
    return g_blk, du_bf


def present_blame_full100_hi(
    params, delta, ring_acts, past, cfg,
    sysid_rings=None, sub_t=64, n_cg=3, sysid_step=0.65, out_f32=False,
    on_sysid=None, on_g3=None, sysid_gather=None, sysid_w=1,
):
    """Верхня половина 2-програмного 100%-токенного RST=2 (sysid4 + шари 3 і 2: 26.201 мс, dma=1 OK, ~139с компіляції!)."""
    SD = jax.ShapeDtypeStruct
    D, H_ff = int(cfg.d), int(cfg.light_hid)
    H, HD = int(cfg.heads), D // int(cfg.heads)
    specs = _ring_specs(params, cfg)
    n_rings = len(specs)
    sysid_set = set(range(n_rings)) if sysid_rings is None else set(int(i) for i in sysid_rings)
    parts = ring_acts["parts"]
    g_ij = ring_acts["g_ij"]
    Tw = int(delta.shape[1])

    # 1. Обертовий zero-transpose Kaczmarz CG (T_sub=64, 0 транспонувань M_T -> 0.659 мс!)
    # З sysid_gather (RST_OVL=1): 1 all_gather по k_loc = max(1, 64//W) токенів з кожного ядра (3.28 МБ ≈ 0.10 мс)
    # замість 4×pmean по 157.3 МБ матриць (9.08 мс!) → усі 64 ядра отримують ідентичні B_T/C_T/O_T/V_T!
    m_sys = min(Tw, int(sub_t)) if sub_t else Tw
    k_loc = max(1, m_sys // max(1, int(sysid_w))) if sysid_gather is not None else m_sys
    V_in = past["V_T"] if "V_T" in past else [q[2 * D:, :] for q in past["QKV_T"]]
    B_n, C_n, O_n, V_n = [], [], [], []
    for i in range(n_rings):
        _, y_attn, a_2d, z_ffn, _, s_ffn, nu_ffn, _, y_ffn, _, n1, _, _, v_a = parts[i]
        if i in sysid_set:
            if sysid_gather is not None:
                v_l = v_a[:, :, :k_loc, :].transpose(0, 2, 1, 3).reshape(-1, D).astype(BF)
                pk = jnp.concatenate([
                    z_ffn[:, :k_loc].reshape(-1, H_ff).astype(BF),
                    y_ffn[:, :k_loc].reshape(-1, D).astype(BF),
                    nu_ffn[:, :k_loc].reshape(-1, D).astype(BF),
                    s_ffn[:, :k_loc].reshape(-1, H_ff).astype(BF),
                    a_2d[:, :k_loc].reshape(-1, D).astype(BF),
                    y_attn[:, :k_loc].reshape(-1, D).astype(BF),
                    n1[:, :k_loc].reshape(-1, D).astype(BF),
                    v_l,
                ], axis=-1)
                ga = sysid_gather(pk)
                o0 = 0
                z_g = ga[:, o0:o0 + H_ff]; o0 += H_ff
                yf_g = ga[:, o0:o0 + D]; o0 += D
                nu_g = ga[:, o0:o0 + D]; o0 += D
                sf_g = ga[:, o0:o0 + H_ff]; o0 += H_ff
                a_g = ga[:, o0:o0 + D]; o0 += D
                ya_g = ga[:, o0:o0 + D]; o0 += D
                n1_g = ga[:, o0:o0 + D]; o0 += D
                v_g = ga[:, o0:o0 + D]
                Bi_T = _kaczmarz_sysid_T(z_g, yf_g, past["B_T"][i], sysid_step, 1e-3, n_cg)
                Ci_T = _kaczmarz_sysid_T(nu_g, sf_g, past["C_T"][i], sysid_step, 1e-3, n_cg)
                Oi_T = _kaczmarz_sysid_T(a_g, ya_g, past["O_T"][i], sysid_step, 1e-3, n_cg)
                Vi_T = _kaczmarz_sysid_T(n1_g, v_g, V_in[i], sysid_step, 1e-3, n_cg)
            else:
                Bi_T = _kaczmarz_sysid_T(z_ffn[:, :m_sys].reshape(-1, H_ff), y_ffn[:, :m_sys].reshape(-1, D), past["B_T"][i], sysid_step, 1e-3, n_cg)
                Ci_T = _kaczmarz_sysid_T(nu_ffn[:, :m_sys].reshape(-1, D), s_ffn[:, :m_sys].reshape(-1, H_ff), past["C_T"][i], sysid_step, 1e-3, n_cg)
                Oi_T = _kaczmarz_sysid_T(a_2d[:, :m_sys].reshape(-1, D), y_attn[:, :m_sys].reshape(-1, D), past["O_T"][i], sysid_step, 1e-3, n_cg)
                v_s = v_a[:, :, :m_sys, :].transpose(0, 2, 1, 3).reshape(-1, D)
                Vi_T = _kaczmarz_sysid_T(n1[:, :m_sys].reshape(-1, D), v_s, V_in[i], sysid_step, 1e-3, n_cg)
        else:
            Bi_T, Ci_T, Oi_T, Vi_T = past["B_T"][i], past["C_T"][i], past["O_T"][i], V_in[i]
        B_n.append(Bi_T); C_n.append(Ci_T); O_n.append(Oi_T); V_n.append(Vi_T)

    sysid_red = on_sysid(B_n, C_n, O_n, V_n) if on_sysid is not None else None

    kernels = stefan_nki.get_full100()
    q_fp8, dl_p1 = kernels[5], kernels[6]
    cs_cache = {False: prims.rope_cs(Tw, HD, float(cfg.rope_base), offset=0, pcut=0.0)}
    if any(is_r for _, is_r in specs[2:]):
        pc = float(getattr(cfg, "rope_pcut", 0.0))
        cs_cache[True] = cs_cache[False] if pc == 0.0 else prims.rope_cs(Tw, HD, float(cfg.rope_base), offset=0, pcut=pc)

    delta_bf = delta.reshape(Tw, D).astype(BF)
    g_ij_s = g_ij.reshape(Tw, 6).astype(F32)
    # Єдиний power-of-2 масштаб E5M2 (target=16 -> 3584× запас зверху під ріст d_l/r_ffn/gain і 2.6e5 знизу; 0 андерфлоу на 64 ядрах!)
    s_dl = trunk_nki._pow2_scale(delta_bf, target=16.0).reshape(1, 1)
    i_dl = (F32(1.0) / s_dl).astype(F32)

    dl3_e = trunk_nki._run_kernel(q_fp8[2], SD((Tw, D), FP8), (delta_bf, s_dl), ())
    g3, du3 = _ring_100_nki(3, delta_bf, dl3_e, s_dl, i_dl, specs, parts, B_n[3], C_n[3], O_n[3], V_n[3], cs_cache, cfg, kernels, out_f32=out_f32)
    if on_g3 is not None:
        g3, du3 = jax.lax.optimization_barrier((g3, du3))
        g3 = on_g3(g3)

    dl2, dl2_e = trunk_nki._run_kernel(
        dl_p1[2], (SD((Tw, D), BF), SD((Tw, D), FP8)), (delta_bf, du3, g_ij_s[:, 5:6], s_dl), ()
    )
    g2, du2 = _ring_100_nki(2, dl2, dl2_e, s_dl, i_dl, specs, parts, B_n[2], C_n[2], O_n[2], V_n[2], cs_cache, cfg, kernels, out_f32=out_f32)
    if sysid_red is not None:
        return g3, g2, du3, du2, s_dl, i_dl, sysid_red
    return g3, g2, du3, du2, s_dl, i_dl, B_n, C_n, O_n, V_n


def present_blame_full100_lo(
    params, x, delta, ring_acts, past, cfg,
    du3, du2, s_dl, i_dl, B_lo, C_lo, O_lo, V_lo,
    metric_lr=0.003, out_f32=False, return_du=False,
    on_g1=None,
):
    """Нижня половина 2-програмного 100%-токенного RST=2 (шари 1 і 0 + tau_512 + sum5 + emb_bwd: 29.343 мс, sgs=1, dma=148 OK!)."""
    SD = jax.ShapeDtypeStruct
    D = int(cfg.d)
    HD = D // int(cfg.heads)
    specs = _ring_specs(params, cfg)
    parts = ring_acts["parts"]
    g_ij = ring_acts["g_ij"]
    phi = ring_acts["phi"]
    Tw = int(delta.shape[1])

    kernels = stefan_nki.get_full100()
    dl_p2, dl_p3, sum5_k = kernels[7], kernels[8], kernels[9]
    cs_cache = {False: prims.rope_cs(Tw, HD, float(cfg.rope_base), offset=0, pcut=0.0)}
    if any(is_r for _, is_r in specs[:2]):
        pc = float(getattr(cfg, "rope_pcut", 0.0))
        cs_cache[True] = cs_cache[False] if pc == 0.0 else prims.rope_cs(Tw, HD, float(cfg.rope_base), offset=0, pcut=pc)

    delta_bf = delta.reshape(Tw, D).astype(BF)
    g_ij_s = g_ij.reshape(Tw, 6).astype(F32)

    dl1, dl1_e = trunk_nki._run_kernel(
        dl_p2[2], (SD((Tw, D), BF), SD((Tw, D), FP8)),
        (delta_bf, du3, g_ij_s[:, 4:5], du2, g_ij_s[:, 2:3], s_dl), (),
    )
    g1, du1 = _ring_100_nki(1, dl1, dl1_e, s_dl, i_dl, specs, parts, B_lo[1], C_lo[1], O_lo[1], V_lo[1], cs_cache, cfg, kernels, out_f32=out_f32)
    if on_g1 is not None:
        g1, du1 = jax.lax.optimization_barrier((g1, du1))
        g1 = on_g1(g1)

    dl0, dl0_e = trunk_nki._run_kernel(
        dl_p3[2], (SD((Tw, D), BF), SD((Tw, D), FP8)),
        (delta_bf, du3, g_ij_s[:, 3:4], du2, g_ij_s[:, 1:2], du1, g_ij_s[:, 0:1], s_dl), (),
    )
    g0_b, du0 = _ring_100_nki(0, dl0, dl0_e, s_dl, i_dl, specs, parts, B_lo[0], C_lo[0], O_lo[0], V_lo[0], cs_cache, cfg, kernels, out_f32=out_f32)

    # Акреція викривленої метрики g0 (6 скалярів) і M_metric (D×6): T_tau=512 (32,768 ток/крок на 64 ядрах!)
    T_tau = min(Tw, 512)
    dus = (du1[:T_tau].astype(F32), du2[:T_tau].astype(F32), du3[:T_tau].astype(F32))
    yss = tuple(parts[j][0].reshape(Tw, D)[:T_tau].astype(F32) for j in range(3))
    PAIRS = ((0, 0), (1, 0), (1, 1), (2, 0), (2, 1), (2, 2))
    tau_mat = jnp.stack([jnp.sum(dus[ii] * yss[jj], axis=-1) for ii, jj in PAIRS], axis=-1)
    tau_rms = jnp.sqrt(jnp.mean(tau_mat * tau_mat, axis=0) + F32(1e-10))
    g0_new = jnp.clip(
        past["g0"] - F32(metric_lr) * (jnp.mean(tau_mat, axis=0) / (tau_rms + F32(1e-6))),
        F32(0.45), F32(1.55),
    )
    tau_c = (tau_mat - jnp.mean(tau_mat, axis=0, keepdims=True)) / (tau_rms[None, :] + F32(1e-6))
    phi_tau = phi.reshape(Tw, D)[:T_tau].astype(BF)
    M_m = F32(0.997) * past["M_metric"] - F32(0.025 / float(T_tau)) * jax.lax.dot_general(
        phi_tau, tau_c.astype(BF), (((0,), (0,)), ((), ())), preferred_element_type=F32
    )
    M_metric_new = M_m * jnp.minimum(F32(1.0), F32(1.5) / (jnp.linalg.norm(M_m) + F32(1e-8)))

    du_tot = trunk_nki._run_kernel(sum5_k[2], SD((Tw, D), BF), (delta_bf, du3, du2, du1, du0), ())
    if return_du:                                   # REC=1: компактний градієнт emb будує викликач (meshstep2)
        return g1, g0_b, du_tot, g0_new, M_metric_new
    x_sub = x.reshape(-1)
    g_emb = jnp.zeros_like(params["emb"]).at[x_sub].add(du_tot.astype(params["emb"].dtype))
    return g1, g0_b, g_emb, g0_new, M_metric_new


def _full100_nki_update(
    params, x, delta, ring_acts, past, cfg,
    sysid_rings=None, sub_t=64, n_cg=3, sysid_step=0.65, metric_lr=0.003, out_f32=False,
):
    """Повний 100%-токенний LNC=2 NKI-граф RST=2 (єдина точка входу над hi + lo)."""
    g3, g2, du3, du2, s_dl, i_dl, B_n, C_n, O_n, V_n = present_blame_full100_hi(
        params, delta, ring_acts, past, cfg,
        sysid_rings=sysid_rings, sub_t=sub_t, n_cg=n_cg, sysid_step=sysid_step, out_f32=out_f32,
    )
    g1, g0_b, g_emb, g0_new, M_metric_new = present_blame_full100_lo(
        params, x, delta, ring_acts, past, cfg,
        du3, du2, s_dl, i_dl, B_n[:2], C_n[:2], O_n[:2], V_n[:2],
        metric_lr=metric_lr, out_f32=out_f32,
    )
    g_blks = [g0_b, g1, g2, g3]
    n_la = len(params["light_a"])
    g_trunk = {"emb": g_emb, "light_a": g_blks[:n_la], "light_b": g_blks[n_la:]}
    past_new = dict(
        Q2=past["Q2"], W_lin=past["W_lin"], M_tidal=past["M_tidal"], M_drag=past["M_drag"], alpha=past["alpha"],
        g0=g0_new, M_metric=M_metric_new, B_T=B_n, C_T=C_n, O_T=O_n, QKV_T=past["QKV_T"], V_T=V_n,
    )
    return g_trunk, past_new


def present_blame_and_past_update(
    params, x, delta, ring_acts, past, cfg,
    curv_mode="tidal", sysid_rings=None, train_qkv=True,
    t_act=0, t_off=0, tile_w=128, sub_t=64, n_cg=3,
    hwrite_half=True, hwrite_off=0,
    la0_vonly=False, use_ctx=False, out_f32=False, v_pull_all=False,
    blame_boost=0.10, curv_lr=0.0020, metric_lr=0.003, sysid_step=0.65,
    **_ignored,
):
    """ТЕПЕРІШНЄ → рожева дуга (горизонт W_lin/M_tidal + метрика g_ij) → транспорт Кристоффеля (0-vjp, 0-W^T!).
    Усі 4 виміри активні щокроку:
      • RST=2 (РЕКОМЕНДОВАНО): T_act=8192 (100% УСІХ СЛІВ, v_pull_all=True, sub_t=64, 0-delay) → < 419.1 мс (> 1.25M ток/с)!
      • RST=1: повний горизонт W_lin/M_tidal, T_act=3072, use_ctx=True, sub_t=128 → 400.81 мс!
    Повністю БЕЗ jax.lax.cond і БЕЗ dynamic_slice → 100% прямий статичний граф для neuronx-cc!"""
    D, H_ff = int(cfg.d), int(cfg.light_hid)
    H, HD = int(cfg.heads), D // int(cfg.heads)
    specs = _ring_specs(params, cfg)
    n_rings = len(specs)
    pairs = _metric_pairs(n_rings)
    pair_idx = {p: idx for idx, p in enumerate(pairs)}
    n_pairs = len(pairs)
    sysid_set = set(range(n_rings)) if sysid_rings is None else set(int(i) for i in sysid_rings)

    parts = ring_acts["parts"]
    g_ij = ring_acts["g_ij"]
    w_l = ring_acts["w_l"]
    phi = ring_acts["phi"]
    psi2 = ring_acts["psi2"]
    delta_f = delta.astype(F32)
    B_dim, T_full, _ = delta_f.shape

    Tw = min(T_full, int(t_act)) if (t_act and int(t_act) > 0) else T_full
    c0 = int(t_off) % max(1, T_full - Tw + 1) if Tw < T_full else 0
    sc_t_f = float(T_full) / float(Tw)
    sc_t = F32(sc_t_f)

    ys = [pt[0] for pt in parts]
    W_lin_new, M_tidal_new, M_drag_new, alpha_new = past["W_lin"], past["M_tidal"], past["M_drag"], past["alpha"]
    dt_mm = BF if past["W_lin"].dtype == BF else F32

    # 1–2. ТЕПЕРІШНЄ → РОЖЕВА ДУГА: компактний горизонт W_lin/M_tidal/M_drag (пропускається у RST=2!)
    if curv_mode != "none":
        h0f = ring_acts["h0"].reshape(-1, D).astype(F32)
        h0_rms = jnp.sqrt(jnp.mean(h0f * h0f) + F32(1e-8))
        Th = (T_full // 2) if (hwrite_half and T_full >= 256 and (T_full % 2 == 0)) else T_full
        h0_c = int(hwrite_off) % max(1, T_full - Th + 1) if Th < T_full else 0

        cs = [jnp.sum(w_l[..., i:i + 1] * ys[i] * delta_f, axis=-1) for i in range(n_rings)]
        c_all = jnp.stack(cs, axis=-1)
        c_rel = c_all - jnp.mean(c_all, axis=-1, keepdims=True)
        c_std = jnp.std(c_rel) + F32(1e-8)
        harm_pos = jax.nn.relu(c_all)
        q_culprit = harm_pos / (jnp.sum(harm_pos, axis=-1, keepdims=True) + F32(1e-8))
        scale_all = F32(1.0) + F32(blame_boost) * (q_culprit - F32(1.0 / n_rings))

        cap_scale = float((D / 64.0) ** 0.5)
        phi_h = phi[:, h0_c:h0_c + Th].reshape(-1, D)
        d_h = delta_f[:, h0_c:h0_c + Th].reshape(-1, D)
        N_hw = float(B_dim * Th)

        G_lin = _mm_dw(phi_h, d_h)
        PG_lin = _mm_dx(phi_h, G_lin)
        eta_lin = F32(curv_lr) * h0_rms / (jnp.sqrt(jnp.mean(PG_lin * PG_lin) + F32(1e-16)) + F32(1e-8))
        W_lin_f = F32(0.997) * past["W_lin"].astype(F32) - eta_lin * G_lin
        W_lin_new = (W_lin_f * jnp.minimum(F32(1.0), F32(0.95 * cap_scale) / (jnp.linalg.norm(W_lin_f) + F32(1e-8)))).astype(past["W_lin"].dtype)

        c_rel_h = (c_rel[:, h0_c:h0_c + Th] / c_std).reshape(-1, n_rings)
        M_drag_f = F32(0.996) * past["M_drag"] + F32(0.03 / N_hw) * jax.lax.dot_general(
            phi_h.astype(dt_mm), c_rel_h.astype(dt_mm), (((0,), (0,)), ((), ())), preferred_element_type=F32)
        M_drag_new = M_drag_f * jnp.minimum(F32(1.0), F32(1.5) / (jnp.linalg.norm(M_drag_f) + F32(1e-8)))
        alpha_g = jnp.mean(c_all, axis=(0, 1))
        an = jnp.linalg.norm(alpha_g) + F32(1e-6)
        alpha_new = jnp.clip(past["alpha"] - F32(0.015) * alpha_g / an * jnp.minimum(an, F32(0.05)), F32(-0.5), F32(0.5))

        if curv_mode == "tidal" and psi2 is not None:
            r_tid = int(past["M_tidal"].shape[0])
            psi2_h = psi2[:, h0_c:h0_c + Th].reshape(-1, r_tid)
            G_tid = _mm_dw(psi2_h, d_h)
            PG_tid = _mm_dx(psi2_h, G_tid)
            eta_tid = F32(curv_lr) * h0_rms / (jnp.sqrt(jnp.mean(PG_tid * PG_tid) + F32(1e-16)) + F32(1e-8))
            M_tid_f = F32(0.997) * past["M_tidal"].astype(F32) - eta_tid * G_tid
            M_tidal_new = (M_tid_f * jnp.minimum(F32(1.0), F32(0.95 * cap_scale) / (jnp.linalg.norm(M_tid_f) + F32(1e-8)))).astype(past["M_tidal"].dtype)
    else:
        scale_all = None

    # 2.5 Швидкий 100%-токенний LNC=2 NKI-граф RST=2 (T_act = T_full = 8192, 4 шари, V_T pullback, 418.1 мс!)
    if (
        curv_mode == "none" and bool(v_pull_all) and bool(train_qkv)
        and Tw == T_full and n_rings == 4 and int(tile_w) == 128 and not bool(use_ctx)
        and past["B_T"][0].dtype == BF
        and stefan_nki.eligible_full100(B_dim, Tw, D, H, HD, H_ff)
    ):
        return _full100_nki_update(
            params, x, delta, ring_acts, past, cfg,
            sysid_rings=sysid_rings, sub_t=sub_t, n_cg=n_cg, sysid_step=sysid_step,
            metric_lr=metric_lr, out_f32=bool(out_f32),
        )

    # 3. МИНУЛЕ: обертовий Kaczmarz CG (1 вимір/крок, T_sub=64, 0 транспонувань M_T!)
    m_sys = min(T_full, int(sub_t)) if sub_t else T_full
    s_sys = c0 if (c0 + m_sys <= T_full) else 0
    V_in = past["V_T"] if "V_T" in past else [q[2 * D:, :] for q in past["QKV_T"]]
    B_n, C_n, O_n, Q_n, V_n = [], [], [], [], []
    for i in range(n_rings):
        _, is_r = specs[i]
        _, y_attn, a_2d, z_ffn, _, s_ffn, nu_ffn, _, y_ffn, _, n1, q_a, k_a, v_a = parts[i]
        if i in sysid_set:
            Bi_T = _kaczmarz_sysid_T(z_ffn[:, s_sys:s_sys + m_sys].reshape(-1, H_ff), y_ffn[:, s_sys:s_sys + m_sys].reshape(-1, D), past["B_T"][i], sysid_step, 1e-3, n_cg)
            Ci_T = _kaczmarz_sysid_T(nu_ffn[:, s_sys:s_sys + m_sys].reshape(-1, D), s_ffn[:, s_sys:s_sys + m_sys].reshape(-1, H_ff), past["C_T"][i], sysid_step, 1e-3, n_cg)
            Oi_T = _kaczmarz_sysid_T(a_2d[:, s_sys:s_sys + m_sys].reshape(-1, D), y_attn[:, s_sys:s_sys + m_sys].reshape(-1, D), past["O_T"][i], sysid_step, 1e-3, n_cg)
            if v_pull_all:
                v_s = v_a[:, :, s_sys:s_sys + m_sys, :].transpose(0, 2, 1, 3).reshape(-1, D)
                Vi_T = _kaczmarz_sysid_T(n1[:, s_sys:s_sys + m_sys].reshape(-1, D), v_s, V_in[i], sysid_step, 1e-3, n_cg)
                Qi_T = past["QKV_T"][i]
            else:
                qkv_s = _qkv_unrope_slice(q_a, k_a, v_a, cfg, s_sys, m_sys, is_rope=is_r)
                Qi_T = _kaczmarz_sysid_T(n1[:, s_sys:s_sys + m_sys].reshape(-1, D), qkv_s, past["QKV_T"][i], sysid_step, 1e-3, n_cg)
                Vi_T = Qi_T[2 * D:, :]
        else:
            Bi_T, Ci_T, Oi_T, Qi_T, Vi_T = past["B_T"][i], past["C_T"][i], past["O_T"][i], past["QKV_T"][i], V_in[i]
        B_n.append(Bi_T); C_n.append(Ci_T); O_n.append(Oi_T); Q_n.append(Qi_T); V_n.append(Vi_T)

    # 4. ТРАНСПОРТ КРИСТОФФЕЛЯ ПО ВИКРИВЛЕНІЙ МЕТРИЦІ g_ij(h0): i = L-1 .. 0 (УСІ 4 виміри активні щокроку!)
    d_sub_base = delta_f[:, c0:c0 + Tw].reshape(-1, D)
    g_ij_s = g_ij[:, c0:c0 + Tw].reshape(-1, max(1, n_pairs))
    ys_s = [ys[i][:, c0:c0 + Tw].reshape(-1, D) for i in range(n_rings)]
    pull = [jnp.zeros((B_dim * Tw, D), F32) for _ in range(n_rings)]
    g_blks = [None] * n_rings
    du_total = d_sub_base
    tau_list = [None] * n_pairs

    use_fused_nki = (
        bool(train_qkv) and int(tile_w) == 128 and past["B_T"][0].dtype == BF
        and stefan_nki.eligible(B_dim, Tw, D, H, HD, H_ff, use_ctx=bool(use_ctx))
    )
    cs_cache = {}
    if use_fused_nki:
        cs_cache[False] = prims.rope_cs(Tw, HD, float(cfg.rope_base), offset=c0, pcut=0.0)
        if any(is_r for _, is_r in specs):
            pc = float(getattr(cfg, "rope_pcut", 0.0))
            cs_cache[True] = cs_cache[False] if pc == 0.0 else prims.rope_cs(Tw, HD, float(cfg.rope_base), offset=c0, pcut=pc)

    for i in reversed(range(n_rings)):
        blk, is_r = specs[i]
        v_only_i = bool(v_pull_all) or (bool(la0_vonly) and i == 0)
        if curv_mode == "none":
            d_dir = d_sub_base
        else:
            d_dir = (delta_f[:, c0:c0 + Tw] * w_l[:, c0:c0 + Tw, i:i + 1] * scale_all[:, c0:c0 + Tw, i:i + 1]).reshape(-1, D)
        d_l = d_dir + pull[i]                                            # Точна сила Кристоффеля на викривленій тканині!

        if use_fused_nki:
            g_blk, du_bf = _ring_step_nki(
                d_l, blk, parts[i], B_n[i], C_n[i], O_n[i], Q_n[i], cfg, sc_t_f, c0, Tw,
                is_rope=is_r, la0_vonly=v_only_i, use_ctx=bool(use_ctx),
                cs_pair=cs_cache[is_r], out_f32=bool(out_f32), V_i=(V_n[i] if v_only_i else None),
            )
            g_blks[i] = g_blk
            du_i = du_bf.astype(F32)
        else:
            _, _, a_2d, z_ffn, r_ffn, _, nu_ffn, x_mid, _, u_in, n1, q_a, k_a, v_a = parts[i]
            z_s = z_ffn[:, c0:c0 + Tw].reshape(-1, H_ff)
            r_s = r_ffn[:, c0:c0 + Tw].reshape(-1, H_ff).astype(F32)
            nu_s = nu_ffn[:, c0:c0 + Tw].reshape(-1, D)
            xm_s = x_mid[:, c0:c0 + Tw].reshape(-1, D).astype(F32)
            a_s = a_2d[:, c0:c0 + Tw].reshape(-1, D)

            g_dn = (sc_t * _mm_dw(d_l, z_s)).astype(blk["down"].dtype)
            ez = _mm_dx(d_l, B_n[i]) * (F32(2.0) * r_s)
            g_up = (sc_t * _mm_dw(ez, nu_s)).astype(blk["up"].dtype)
            d_nu = _mm_dx(ez, C_n[i])
            inv_r = jax.lax.rsqrt(jnp.mean(xm_s * xm_s, axis=-1, keepdims=True) + F32(1e-6))
            x_norm = xm_s * inv_r
            g_n2 = (sc_t * jnp.sum(d_nu * x_norm, axis=0)).astype(blk["n2"].dtype)
            dn = d_nu * blk["n2"].astype(F32)
            d_xmid = inv_r * (dn - x_norm * jnp.mean(dn * x_norm, axis=-1, keepdims=True))

            d_yattn = d_l + d_xmid
            g_o = (sc_t * _mm_dw(d_yattn, a_s)).astype(blk["o"].dtype)

            if train_qkv:
                g_qkv_f, g_n1_f, du_attn = _tidal_tile_qkv(
                    d_yattn, O_n[i], Q_n[i],
                    q_a, k_a, v_a,
                    n1[:, c0:c0 + Tw, :], u_in[:, c0:c0 + Tw, :], blk["n1"], cfg,
                    sc_t=sc_t, tile_w=tile_w, pos_off=c0, tw_len=Tw,
                    is_rope=is_r, la0_vonly=v_only_i, use_ctx=bool(use_ctx),
                    V_T=(V_n[i] if v_only_i else None),
                )
                g_qkv = g_qkv_f.astype(blk["qkv"].dtype)
                g_n1 = g_n1_f.astype(blk["n1"].dtype)
                du_i = d_xmid + du_attn
            else:
                g_qkv = jnp.zeros_like(blk["qkv"])
                g_n1 = jnp.zeros_like(blk["n1"])
                du_i = d_xmid

            g_blks[i] = {"n1": g_n1, "qkv": g_qkv, "o": g_o, "n2": g_n2, "up": g_up, "down": g_dn}

        du_total = du_total + du_i

        # Зв'язок викривленої метрики до всіх нижчих вимірів j < i + локальний момент метрики τ_ij = ⟨du_i, y_j⟩!
        for j in range(i):
            pidx = pair_idx[(i, j)]
            pull[j] = pull[j] + g_ij_s[:, pidx:pidx + 1] * du_i
            tau_list[pidx] = jnp.sum(du_i * ys_s[j], axis=-1)

    # 5. АКРЕЦІЯ ВИКРИВЛЕНОЇ МЕТРИКИ ПРОСТОРУ-ЧАСУ (g0 та токен-залежне поле M_metric — 0-vjp!)
    g0_new, M_metric_new = past["g0"], past["M_metric"]
    if n_pairs > 0:
        tau_mat = jnp.stack(tau_list, axis=-1)                           # (B*Tw, n_pairs)
        tau_rms = jnp.sqrt(jnp.mean(tau_mat * tau_mat, axis=0) + F32(1e-10))
        g0_new = jnp.clip(
            past["g0"] - F32(metric_lr) * (jnp.mean(tau_mat, axis=0) / (tau_rms + F32(1e-6))),
            F32(0.45), F32(1.55),
        )
        tau_c = (tau_mat - jnp.mean(tau_mat, axis=0, keepdims=True)) / (tau_rms[None, :] + F32(1e-6))
        phi_s = phi[:, c0:c0 + Tw].reshape(-1, D)
        M_m = F32(0.997) * past["M_metric"] - F32(0.025 / float(B_dim * Tw)) * jax.lax.dot_general(
            phi_s.astype(dt_mm), tau_c.astype(dt_mm), (((0,), (0,)), ((), ())), preferred_element_type=F32
        )
        M_metric_new = M_m * jnp.minimum(F32(1.0), F32(1.5) / (jnp.linalg.norm(M_m) + F32(1e-8)))

    n_la = len(params["light_a"])
    x_sub = x[:, c0:c0 + Tw].reshape(-1)
    g_emb = jnp.zeros_like(params["emb"]).at[x_sub].add((sc_t * du_total).astype(params["emb"].dtype))
    g_trunk = {
        "emb": g_emb,
        "light_a": g_blks[:n_la],
        "light_b": g_blks[n_la:],
    }
    past_new = dict(
        Q2=past["Q2"], W_lin=W_lin_new, M_tidal=M_tidal_new, M_drag=M_drag_new, alpha=alpha_new,
        g0=g0_new, M_metric=M_metric_new, B_T=B_n, C_T=C_n, O_T=O_n, QKV_T=Q_n, V_T=V_n,
    )
    return g_trunk, past_new
