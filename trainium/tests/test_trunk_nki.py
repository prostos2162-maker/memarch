"""Тести NKI-ядер стовбура (RNL/RNR/RQP/RCE) на повних формах (T=8192):
1. Жорсткий assert монотонності та 512-вікна own у trunk_nki.rope_read_v5_eligible (без мовчазного відкидання ключів).
2. Паритет RQP=1 (_qkv_packed) проти RQP=0 (_qkv_split) на T=8192 (fwd + градієнт за h).
3. Паритет кожного NKI-ядра проти точного XLA-шляху (прапорці OFF) через nki.simulate() на повних бойових формах
   (T=8192, window=2048, A=2048, W=64, hd=256, H=10, V=131328):
     • RCE=2: celse_nki.ce_ms2[2] (N=8192, V=131328)
     • RNL=1: nki_local_attn_fwd_only[2] (T=8192, window=2048)
     • RNL=1: nki_local_attn_ptr_cons[2] (T=8192, window=2048, H=10, H_p=5, ptr_cons)
     • RNR=1: nki_rope_read_v5_blk[2] поблоково (Q=1024, bm_blk=84 МБ, n=0..7, зсув a_base аж до A-512)
4. ЗІБРАНИЙ крок стовбура (model.forward_trunk + RQP/RNL/RNR/RCE через nki.simulate) проти чистого XLA (прапорці OFF)
   на повній довжині T=8192: звірка всіх виходів (h, lh, c1, g, on_mix, s_, stats) + градієнт за h (і dL/dh виходу
   стовбура, і VJP-градієнт крізь блоки light.flex_block, _light(ptr_cons) та model._light_rope за вхідним h).

Запуск:
  • Повний прогін із nki.simulate (WSL / Neuron SDK): /opt/ncc/bin/python tests/test_trunk_nki.py
  • На CPU без пакета nki (перевіряє assert own, RQP fwd+grad, XLA-шлях): PYTHONIOENCODING=utf-8 python tests/test_trunk_nki.py
"""
import dataclasses
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")

import numpy as np  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

jax.config.update("jax_default_matmul_precision", "highest")

from memarch_jax import attn, ce, fast_flags, induct, light, model, rope, rope_v4, trunk_nki  # noqa: E402
from trn import bench_trn as bt, bench2, main5  # noqa: E402

try:
    import nki  # noqa: F401
    HAS_NKI = True
except ImportError:
    HAS_NKI = False

BF = jnp.bfloat16
F32 = jnp.float32

fast_flags.install_thread_env()


def _metrics(a, b):
    a64 = np.asarray(a, np.float64).ravel()
    b64 = np.asarray(b, np.float64).ravel()
    diff = np.abs(a64 - b64)
    max_abs = float(diff.max()) if diff.size else 0.0
    rel = max_abs / (float(np.abs(b64).max()) + 1e-30)
    na, nb = float(np.linalg.norm(a64)), float(np.linalg.norm(b64))
    cos = float(np.dot(a64, b64) / (na * nb + 1e-30)) if (na > 0 and nb > 0) else 1.0
    return max_abs, rel, cos


def test_own_monotonic_assert():
    """Пункт 3: rope_read_v5_eligible жорстко перевіряє монотонність own і розкид < 512 у кожному 512-блоці."""
    T, H, hd, A, W = 8192, 10, 256, 2048, 64
    q_s = jax.ShapeDtypeStruct((1, H, T, hd), BF)
    # 1) Коректний own з anchors_from_surprise (крок ∈ {0, 1}) — допускається
    rng = np.random.default_rng(1)
    sr = jnp.asarray(rng.uniform(0.0, 10.0, (1, T)), F32).at[:, 0].set(1e4)
    own_ok, apos_ok, avalid_ok = rope.anchors_from_surprise(sr, 7.5, A, top=True)
    with trunk_nki.simulate_nki():
        assert trunk_nki.rope_read_v5_eligible(q_s, q_s, q_s, A, W, True, False, (7, 9), "f32", own=own_ok, Q=1024)
        # own=None не допускається
        assert not trunk_nki.rope_read_v5_eligible(q_s, q_s, q_s, A, W, True, False, (7, 9), "f32", own=None, Q=1024)

        # 2) Немонотонний own (зменшення на позиції 1000) → AssertionError
        own_dec = np.asarray(own_ok).copy()
        own_dec[0, 1000] = max(0, int(own_dec[0, 999]) - 1)
        try:
            trunk_nki.rope_read_v5_eligible(q_s, q_s, q_s, A, W, True, False, (7, 9), "f32", own=jnp.asarray(own_dec), Q=1024)
            raise RuntimeError("expected AssertionError for non-monotonic own")
        except AssertionError as e:
            assert "monotonically" in str(e), str(e)

        # 3) Монотонний, але зі стрибком >= 511 всередині одного 512-токенного блока → AssertionError
        own_jump = np.zeros((1, T), dtype=np.int32)
        own_jump[0, 511:] = 511
        try:
            trunk_nki.rope_read_v5_eligible(q_s, q_s, q_s, A, W, True, False, (7, 9), "f32", own=jnp.asarray(own_jump), Q=1024)
            raise RuntimeError("expected AssertionError for own span >= 511")
        except AssertionError as e:
            assert "511" in str(e), str(e)

        # 4) Через rope_v4.rope_attention_v5 із RNR=1 теж має падати з AssertionError, а не мовчки губити ключі
        if HAS_NKI:
            T_sm = 1024
            qr = jnp.zeros((1, 2, T_sm, 256), BF)
            own_bad = jnp.zeros((1, T_sm), jnp.int32).at[0, 511:].set(511)
            apos_sm = jnp.arange(600, dtype=jnp.int32)[None, :]
            aval_sm = jnp.ones((1, 600), bool)
            rc = rope.RopeCfg(K=4, win=64, route="exact", links=4, span_cap=64, read="v5", route_rot=False,
                              v4_qb=512, ptr_copy=True, ptr_rtr=False, ptr_heads=(0, 1))
            with fast_flags.thread_env({"RNR": "1"}):
                try:
                    rope_v4.rope_attention_v5(qr, qr, qr, qr, qr, own_bad, apos_sm, aval_sm, rc)
                    raise RuntimeError("expected AssertionError inside rope_attention_v5")
                except AssertionError as e:
                    assert "511" in str(e), str(e)

    print("[test_own_monotonic_assert] OK (valid accepted; non-monotonic & span>=511 raise AssertionError)")


def test_rqp_parity_and_grad():
    """RQP=1 (_qkv_packed) проти RQP=0 (_qkv_split) на T=8192, d=2560 (fwd + градієнт за h)."""
    t0 = time.monotonic()
    B, T, D, H = 1, 8192, 2560, 10
    cfg = bt.make_cfg("full", B, T, 1, 4, 0, 2, 1.0, "bf16", "trunk_fast",
                      dict(d=D, head_dim=D // H, window=2048, rope_win=64, light_ffn=2.0))
    blk = light.init_block(jax.random.PRNGKey(11), cfg, dtype=BF)
    rng = np.random.default_rng(12)
    h = jnp.asarray(rng.standard_normal((B, T, D)) * 0.3, BF)
    w_q = jnp.asarray(rng.standard_normal((B, H, T, D // H)) * 0.1, F32)
    w_k = jnp.asarray(rng.standard_normal((B, H, T, D // H)) * 0.1, F32)
    w_v = jnp.asarray(rng.standard_normal((B, H, T, D // H)) * 0.1, F32)

    def _loss_pre(h_in):
        q, k, v = light.pre_attn(blk, h_in, cfg)
        return (q.astype(F32) * w_q + k.astype(F32) * w_k + v.astype(F32) * w_v).sum()

    def _loss_pre_rope(h_in):
        qr, kr, qu, ku, v = light.pre_attn_rope(blk, h_in, cfg)
        return (qr.astype(F32) * w_q + kr.astype(F32) * w_k + qu.astype(F32) * w_q + ku.astype(F32) * w_k + v.astype(F32) * w_v).sum()

    with fast_flags.thread_env({}):
        l0, g0 = jax.value_and_grad(_loss_pre)(h)
        lr0, gr0 = jax.value_and_grad(_loss_pre_rope)(h)
    with fast_flags.thread_env({"RQP": "1"}):
        l1, g1 = jax.value_and_grad(_loss_pre)(h)
        lr1, gr1 = jax.value_and_grad(_loss_pre_rope)(h)

    m_l, r_l, _ = _metrics(l1, l0)
    m_g, r_g, c_g = _metrics(g1, g0)
    m_lr, r_lr, _ = _metrics(lr1, lr0)
    m_gr, r_gr, c_gr = _metrics(gr1, gr0)
    assert r_l < 1e-4 and c_g > 0.9999 and r_g < 1e-3, (r_l, r_g, c_g)
    assert r_lr < 1e-4 and c_gr > 0.9999 and r_gr < 1e-3, (r_lr, r_gr, c_gr)
    print(f"[test_rqp_parity_and_grad T=8192 D=2560] OK ({time.monotonic()-t0:.1f}s): "
          f"pre_attn dL_rel={r_l:.2e} dh_cos={c_g:.6f} dh_max={m_g:.2e} | "
          f"pre_attn_rope dL_rel={r_lr:.2e} dh_cos={c_gr:.6f} dh_max={m_gr:.2e}")


def test_nki_kernels_full_shapes():
    """Повні бойові форми T=8192, window=2048, A=2048, W=64, hd=256, V=131328 через nki.simulate() проти XLA."""
    if not HAS_NKI:
        print("[test_nki_kernels_full_shapes] SKIP (nki package not installed on this host)")
        return

    rng = np.random.default_rng(42)

    # --- 1) RCE=2: celse_nki.ce_ms2[2] на повній бойовій формі N=8192, D=128, V=131328 (NC=8, C=16416) ---
    t0 = time.monotonic()
    N_ce, D_ce, V_ce, ch_ce = 8192, 128, 131328, 16416
    lh_ce = jnp.asarray(rng.standard_normal((1, N_ce, 256)) * 0.3, BF)
    w0_ce = jnp.asarray(rng.standard_normal((D_ce, 256)) * 0.1, BF)
    W2_ce = jnp.asarray(rng.standard_normal((V_ce, D_ce)) * 0.1, BF)
    x_ce = jnp.asarray(rng.integers(0, V_ce, size=(1, N_ce), dtype=np.int32))
    with fast_flags.thread_env({}):
        s_xla = ce.surprise(lh_ce, w0_ce, W2_ce, x_ce, ch_ce, vocab_loop=True)
    with fast_flags.thread_env({"RCE": "2"}), trunk_nki.simulate_nki():
        s_nki = ce.surprise(lh_ce, w0_ce, W2_ce, x_ce, ch_ce, vocab_loop=True)
    mx, rl, cs = _metrics(s_nki[:, 1:], s_xla[:, 1:])
    assert mx < 1e-3 and cs > 0.999999, (mx, rl, cs)
    print(f"[KERNEL RCE=2 ce_ms2[2] N=8192 V=131328] OK ({time.monotonic()-t0:.1f}s): "
          f"max_abs={mx:.2e} rel={rl:.2e} cos={cs:.7f}")

    # --- 2) RNL=1: nki_local_attn_fwd_only[2] на T=8192, window=2048, hd=256, H=10 ---
    t0 = time.monotonic()
    B, H, T, window, hd = 1, 10, 8192, 2048, 256
    q = jnp.asarray(rng.standard_normal((B, H, T, hd)) * 0.4, BF)
    k = jnp.asarray(rng.standard_normal((B, H, T, hd)) * 0.4, BF)
    v = jnp.asarray(rng.standard_normal((B, H, T, hd)) * 0.4, BF)
    with fast_flags.thread_env({}):
        o_xla = attn.block_fast(q, k, v, window, r=4, pv="f32", nodiv=False)
    with fast_flags.thread_env({"RNL": "1"}), trunk_nki.simulate_nki():
        o_nki = attn.block_fast(q, k, v, window, r=4, pv="f32", nodiv=False)
    mx, rl, cs = _metrics(o_nki, o_xla)
    assert rl < 5e-3 and cs > 0.9999, (mx, rl, cs)
    print(f"[KERNEL RNL=1 fwd_only[2] H=10 T=8192 W=2048 hd=256] OK ({time.monotonic()-t0:.1f}s): "
          f"max_abs={mx:.2e} rel={rl:.2e} cos={cs:.6f}")

    # --- 3) RNL=1: nki_local_attn_ptr_cons[2] на T=8192, window=2048, hd=256, H=10, H_p=5 ---
    t0 = time.monotonic()
    ban = jnp.asarray(rng.random((B, T)) < 0.15)
    ban_src = jnp.asarray(rng.random((B, T)) < 0.08)
    cons = ((1.0, 1.0, 1.0, 1.0, 0.5), (1, 3), 0.7)
    with fast_flags.thread_env({}):
        o_px, ptr_x = attn.block_fast(q, k, v, window, r=4, pv="f32", nodiv=False,
                                      ptr_min_dist=6, ptr_ban=ban, ptr_ban_src=ban_src, ptr_cons=cons)
    with fast_flags.thread_env({"RNL": "1"}), trunk_nki.simulate_nki():
        o_pn, ptr_n = attn.block_fast(q, k, v, window, r=4, pv="f32", nodiv=False,
                                      ptr_min_dist=6, ptr_ban=ban, ptr_ban_src=ban_src, ptr_cons=cons)
    mo, ro, co = _metrics(o_pn, o_px)
    mh, _, ch_ = _metrics(ptr_n[0], ptr_x[0])
    mp, _, cp = _metrics(ptr_n[1], ptr_x[1])
    j_mis = int(np.sum(np.asarray(ptr_n[2]) != np.asarray(ptr_x[2])))
    assert ro < 5e-3 and co > 0.9999 and mh < 5e-4 and mp < 5e-4 and j_mis == 0, (mo, ro, co, mh, mp, j_mis)
    print(f"[KERNEL RNL=1 ptr_cons[2] H=10 T=8192 W=2048 H_p=5] OK ({time.monotonic()-t0:.1f}s): "
          f"o_cos={co:.6f} o_max={mo:.2e} h02_max={mh:.2e} p_max={mp:.2e} j_mismatch={j_mis}/{T}")

    # --- 4) RNR=1: nki_rope_read_v5_blk[2] поблоково (Q=1024, bm_blk=84 МБ) на T=8192, A=2048, W=64, H=10 ---
    t0 = time.monotonic()
    A, W_r, K_r, L_r = 2048, 64, 12, 8
    qr = jnp.asarray(rng.standard_normal((B, H, T, hd)) * 0.4, BF)
    kr = jnp.asarray(rng.standard_normal((B, H, T, hd)) * 0.4, BF)
    qu = jnp.asarray(rng.standard_normal((B, H, T, hd)) * 0.4, BF)
    ku = jnp.asarray(rng.standard_normal((B, H, T, hd)) * 0.4, BF)
    vr = jnp.asarray(rng.standard_normal((B, H, T, hd)) * 0.4, BF)
    # Гарантуємо заповнення якорів майже до A-1 (перевіряємо і зсув a_base, і clamp на A-512=1536!)
    sr_r = jnp.asarray(rng.uniform(0.0, 10.0, (B, T)), F32).at[:, 0].set(1e4)
    own_r, apos_r, aval_r = rope.anchors_from_surprise(sr_r, 7.6, A, top=True)
    n_valid_a = int(np.asarray(aval_r).sum())
    docs_r = jnp.cumsum(jnp.asarray(rng.random((B, T)) < 0.002), axis=1, dtype=jnp.int32)
    rc = rope.RopeCfg(K=K_r, win=W_r, route="exact", links=L_r, span_cap=64, read="v5", route_rot=False,
                      v4_qb=1024, v5_groups=4, ptr_copy=True, ptr_min_dist=6, ptr_rtr=False, ptr_heads=(7, 9))
    with fast_flags.thread_env({}):
        or_x, shr_x, str_x = rope_v4.rope_attention_v5(qr, kr, qu, ku, vr, own_r, apos_r, aval_r, rc,
                                                       docs=docs_r, ptr_ban=ban)
    with fast_flags.thread_env({"RNR": "1", "RRT": "1", "RMX2": "1", "RKT": "1", "RCP": "1"}), trunk_nki.simulate_nki():
        or_n, shr_n, str_n = rope_v4.rope_attention_v5(qr, kr, qu, ku, vr, own_r, apos_r, aval_r, rc,
                                                       docs=docs_r, ptr_ban=ban)
    mo, ro, co = _metrics(or_n, or_x)
    dsh = abs(float(shr_n) - float(shr_x))
    j_rx, p_rx = str_x["_ptr"]
    j_rn, p_rn = str_n["_ptr"]
    mp, _, cp = _metrics(p_rn, p_rx)
    j_mis = int(np.sum(np.asarray(j_rn) != np.asarray(j_rx)))
    assert ro < 5e-3 and co > 0.9999 and dsh < 5e-4 and mp < 5e-4 and j_mis == 0, (mo, ro, co, dsh, mp, j_mis)
    print(f"[KERNEL RNR=1+RRT=1 rope_route+read[2] H=10 T=8192 A=2048({n_valid_a} valid) K=12 L=8 Q=1024] OK ({time.monotonic()-t0:.1f}s): "
          f"o_cos={co:.6f} o_max={mo:.2e} d_share={dsh:.2e} p_far_max={mp:.2e} j_far_mismatch={j_mis}/{2*T}")

    # --- 5) RRT=1 + RL4=1 (бойовий K=4, A=1024, L=4) проти XLA з RL4=1 ---
    t0 = time.monotonic()
    A1024 = 1024
    own_1024, apos_1024, aval_1024 = rope.anchors_from_surprise(sr_r, 9.0, A1024, top=True)
    rc4 = rope.RopeCfg(K=4, win=W_r, route="exact", links=8, span_cap=64, read="v5", route_rot=False,
                       v4_qb=1024, v5_groups=4, ptr_copy=True, ptr_min_dist=6, ptr_rtr=False, ptr_heads=(7, 9))
    with fast_flags.thread_env({"RL4": "1"}):
        or4_x, shr4_x, str4_x = rope_v4.rope_attention_v5(qr, kr, qu, ku, vr, own_1024, apos_1024, aval_1024, rc4,
                                                          docs=docs_r, ptr_ban=ban)
    with fast_flags.thread_env({"RNR": "1", "RRT": "1", "RL4": "1", "RMX2": "1", "RKT": "1", "RCP": "1"}), trunk_nki.simulate_nki():
        or4_n, shr4_n, str4_n = rope_v4.rope_attention_v5(qr, kr, qu, ku, vr, own_1024, apos_1024, aval_1024, rc4,
                                                          docs=docs_r, ptr_ban=ban)
    mo4, ro4, co4 = _metrics(or4_n, or4_x)
    dsh4 = abs(float(shr4_n) - float(shr4_x))
    j4_mis = int(np.sum(np.asarray(str4_n["_ptr"][0]) != np.asarray(str4_x["_ptr"][0])))
    mp4, _, _ = _metrics(str4_n["_ptr"][1], str4_x["_ptr"][1])
    assert ro4 < 5e-3 and co4 > 0.9999 and dsh4 < 5e-4 and mp4 < 5e-4 and j4_mis == 0, (mo4, ro4, co4, dsh4, mp4, j4_mis)
    print(f"[KERNEL RNR=1+RRT=1+RL4=1 H=10 T=8192 A=1024 K=4 L=4 Q=1024] OK ({time.monotonic()-t0:.1f}s): "
          f"o_cos={co4:.6f} o_max={mo4:.2e} d_share={dsh4:.2e} p_far_max={mp4:.2e} j_far_mismatch={j4_mis}/{2*T}")

    # --- 6) RFE=1: T-шардовані FP8 (e5m2) ядра стовбура на повній формі T=8192, D=2560, H=10, hid=5120 ---
    t0 = time.monotonic()
    D_f, hid_f = 2560, 5120
    cfg_f = bt.make_cfg("full", B, T, 1, 4, 0, 2, 1.0, "bf16", "trunk_fast",
                        dict(d=D_f, head_dim=hd, window=2048, rope_win=64, light_ffn=2.0))
    blk_f = light.init_block(jax.random.PRNGKey(55), cfg_f, dtype=BF)
    x_f = jnp.asarray(rng.standard_normal((B, T, D_f)) * 0.4, BF)
    a_ht = jnp.asarray(rng.standard_normal((B, H, T, hd)) * 0.4, BF)
    with fast_flags.thread_env({}):
        qr_x, kr_x, qu_x, ku_x, v_x = light.pre_attn_rope(blk_f, x_f, cfg_f)
        o_lin_x = x_f + light.linear(a_ht.transpose(0, 2, 1, 3).reshape(B, T, D_f), blk_f["o"])
        ffn_x = x_f + light.linear(light.relu2(light.linear(light.rmsnorm(x_f, blk_f["n2"]), blk_f["up"])), blk_f["down"])
    with fast_flags.thread_env({"RFE": "1"}), trunk_nki.simulate_nki():
        qr_n, kr_n, qu_n, ku_n, v_n = light.pre_attn_rope(blk_f, x_f, cfg_f)
        o_lin_n = trunk_nki.trunk_o_res_ht_fp8_nki(a_ht, x_f, blk_f["o"])
        u_n = trunk_nki.trunk_rmsnorm_linear_fp8_nki(x_f, blk_f["n2"], blk_f["up"], True)
        ffn_n = trunk_nki.trunk_linear_res_fp8_nki(u_n, x_f, blk_f["down"])
    _, _, c_qr = _metrics(qr_n, qr_x)
    _, _, c_kr = _metrics(kr_n, kr_x)
    _, _, c_v = _metrics(v_n, v_x)
    _, _, c_o = _metrics(o_lin_n, o_lin_x)
    _, _, c_ffn = _metrics(ffn_n, ffn_x)
    assert min(c_qr, c_kr, c_v, c_o, c_ffn) > 0.995, (c_qr, c_kr, c_v, c_o, c_ffn)
    print(f"[KERNEL RFE=1 qkv_rope/o_res/ffn_e5m2[2] T=8192 D=2560 hid=5120] OK ({time.monotonic()-t0:.1f}s): "
          f"qr_cos={c_qr:.5f} kr_cos={c_kr:.5f} v_cos={c_v:.5f} o_res_cos={c_o:.5f} ffn_cos={c_ffn:.5f}")


def test_assembled_step_fwd_and_grad_h():
    """ЗІБРАНИЙ крок стовбура (незмінений model.forward_trunk із RNL+RNR+RQP+RCE через nki.simulate) + градієнт за h
    на повній довжині T=8192, window=2048, A=2048, W=64, Q=1024, hd=256."""
    if not HAS_NKI:
        print("[test_assembled_step_fwd_and_grad_h] SKIP (nki package not installed on this host)")
        return

    t0 = time.monotonic()
    # Повна бойова довжина T=8192, window=2048, A=2048, W=64, Q=1024, hd=256; H=6 (H_p=5 + 1, rh=(3,5)), V=14592 (NC=2)
    # — виконує ВСІ 4 NKI-ядра (fwd_only, ce_ms2, rope_read_v5_blk, ptr_cons) + RQP в одному незміненому forward_trunk <= 4 хв!
    B, T, H, hd = 1, 8192, 6, 256
    D = H * hd
    V_asm = 14592  # 2 * 7296 (7296 = 16 * 456 → RCE=2 ce_ms2[2] активне!)
    extra = dict(
        V=V_asm, short_v=1024, d=D, head_dim=hd, light_ffn=2.0,
        light_a=1, light_b=2, final=1,
        window=2048, trunk_attn="trunk_fast", attn_pv="f32",
        rope=True, rope_layers=1, rope_win=64, rope_k=12, rope_links=8, rope_span_cap=64,
        rope_cap=0.25, rope_read="v5", rope_v4_qb=1024, rope_v5_groups=4, rope_pv="f32",
        rope_route="exact", rope_route_rot=False, rope_rgrad=True, rope_anchor_top=True,
        rope_doc_eos=3, ce_chunk=7296,
        ptr_copy=True, ptr_min_dist=6, ptr_rtr=False, ptr_cons=True,
        ptr_win_heads=5, ptr_win_weights=(1.0, 1.0, 1.0, 1.0, 0.5), ptr_next_heads=(1, 3),
        ptr_rope_heads=(3, 5), mix_ctx=True, prev_in=True,
        fish_n=1, fish_moe=1, fish_kinds=4,
    )
    cfg = bt.make_cfg("small", B, T, 1, 4, 0, 2, 1.0, "bf16", "block", extra)
    rng = np.random.default_rng(77)
    counts = np.floor(1e7 / np.arange(1, cfg.V + 1) ** 1.1).astype(np.int64)
    counts[cfg.V - 1] = 0
    lt = rng.uniform(1.0, 4.0, (3, 7)).astype(np.float32)
    pflags = np.zeros((cfg.V,), np.uint8)
    pflags[3] = induct.PTR_BAN | induct.PTR_SKIP
    pflags[4] = induct.PTR_KV
    pflags[5] = induct.PTR_WS | induct.PTR_BAN
    consts = model.build_consts(cfg, counts, lt, ptr_flags=pflags)

    ks = iter(jax.random.split(jax.random.PRNGKey(77), 32))
    nk = lambda: next(ks)
    p = dict(
        emb=(jax.random.normal(nk(), (cfg.V, D), F32) * 0.5).astype(BF),
        light_a=[light.init_block(nk(), cfg, dtype=BF) for _ in range(cfg.light_a)],
        light_b=[light.init_block(nk(), cfg, dtype=BF) for _ in range(cfg.light_b)],
        l_norm=jnp.ones((D,), BF),
        l_head0=(jax.random.uniform(nk(), (128, D), F32, -1 / np.sqrt(D), 1 / np.sqrt(D))).astype(BF),
        l_head1=(jax.random.uniform(nk(), (cfg.V, 128), F32, -1 / np.sqrt(128), 1 / np.sqrt(128))).astype(BF),
        ind_in_g=jnp.full((3,), -2.0, BF),
        prev_g=jnp.full((1,), -1.0, BF),
        mix_w=jnp.asarray(model.mix_w_init(lt), BF),
        norm=jnp.ones((D,), BF),
    )
    x = np.minimum(rng.zipf(1.3, (B, T)) + 6, cfg.V - 2).astype(np.int32)
    x[:, 0] = 3
    c, on, bk, src = induct.induct_raw(x, cfg.V, consts["lock_bucket"])
    prep = dict(cand=jnp.asarray(c, jnp.int32), on=jnp.asarray(on),
                bk=jnp.asarray(bk, jnp.int32), src=jnp.asarray(src, jnp.int32))
    tau = jnp.asarray([7.5, 9.5], F32)
    x_j = jnp.asarray(x, jnp.int32)

    # Хвостова функція втрати L(h_out) — дає і dL/dh виходу стовбура, і повний VJP крізь увесь зібраний forward_trunk!
    w_out = jnp.asarray(rng.standard_normal((D, 64)) * 0.1, BF)
    y_tgt = jnp.asarray(rng.standard_normal((B, T, 64)) * 0.2, F32)

    def _tail_loss(h_out):
        hn = model.rmsnorm(h_out, p["norm"]).astype(F32)
        pred = jnp.einsum("btd,dk->btk", hn, w_out.astype(F32), precision=jax.lax.Precision.HIGHEST)
        return jnp.mean((pred - y_tgt) ** 2)

    # Єдиний енд-ту-енд прогін: незмінений model.forward_trunk + VJP крізь light_b[1](ptr_cons) -> light_b[0](rope+rgrad) -> light_a(fwd_only) -> emb!
    def _step_loss_and_aux(emb_w):
        p_cur = dict(p, emb=emb_w)
        ts = model.forward_trunk(p_cur, consts, x_j, prep, tau, cfg, train=False)
        return _tail_loss(ts["h"]), ts

    t1 = time.monotonic()
    with fast_flags.thread_env({}):
        (l_xla, ts_xla), g_emb_xla = jax.value_and_grad(_step_loss_and_aux, has_aux=True)(p["emb"])
    dt_xla = time.monotonic() - t1

    # (A) Точний f32-набір TRUNK_EXACT_ENV (без RFE/RAC) — строгий паритет (cos > 0.9999, c1_mis = 0)
    t2 = time.monotonic()
    with fast_flags.thread_env(fast_flags.TRUNK_EXACT_ENV), trunk_nki.simulate_nki():
        (l_nki, ts_nki), g_emb_nki = jax.value_and_grad(_step_loss_and_aux, has_aux=True)(p["emb"])
    dt_nki = time.monotonic() - t2

    mh, rh_, ch_ = _metrics(ts_nki["h"], ts_xla["h"])
    mlh, rlh, clh = _metrics(ts_nki["lh"], ts_xla["lh"])
    ms_, rs_, cs_ = _metrics(ts_nki["s_"][:, 1:], ts_xla["s_"][:, 1:])
    mg, rg, cg = _metrics(ts_nki["g"], ts_xla["g"])
    c1_mis = int(np.sum(np.asarray(ts_nki["c1"]) != np.asarray(ts_xla["c1"])))
    on_mis = int(np.sum(np.asarray(ts_nki["on_mix"]) != np.asarray(ts_xla["on_mix"])))
    d_rsh = abs(float(ts_nki["stats"]["rope_share"]) - float(ts_xla["stats"]["rope_share"]))
    anch = float(ts_nki["stats"]["rope_anchors"])
    assert anch > 0.0 and ch_ > 0.9999 and clh > 0.9999 and cs_ > 0.99999 and cg > 0.9999, (anch, ch_, clh, cs_, cg)
    assert c1_mis == 0 and on_mis == 0 and d_rsh < 5e-4, (c1_mis, on_mis, d_rsh)
    print(f"[ASSEMBLED EXACT forward_trunk T=8192 H=6 W=2048 A=2048 Q=1024] OK (xla={dt_xla:.1f}s, nki_sim+bwd={dt_nki:.1f}s): "
          f"h_cos={ch_:.6f} h_max={mh:.2e} lh_cos={clh:.6f} s_cos={cs_:.7f} "
          f"c1_mis={c1_mis}/{T} on_mis={on_mis} anchors={anch:.4f} d_rope_share={d_rsh:.2e}")

    l_tx, gh_tx = jax.value_and_grad(_tail_loss)(ts_xla["h"])
    l_tn, gh_tn = jax.value_and_grad(_tail_loss)(ts_nki["h"])
    m_gt, r_gt, c_gt = _metrics(gh_tn, gh_tx)
    m_ge, r_ge, c_ge = _metrics(g_emb_nki, g_emb_xla)
    print(f"[GRAD EXACT dL/dh(trunk_out)  T=8192] dL={abs(float(l_tn)-float(l_tx)):.2e} dh_cos={c_gt:.6f} dh_rel={r_gt:.2e} dh_max={m_gt:.2e}")
    print(f"[GRAD EXACT dL/d(emb) full-trunk T=8192] dL={abs(float(l_nki)-float(l_xla)):.2e} g_cos={c_ge:.6f} g_rel={r_ge:.2e} g_max={m_ge:.2e}")
    assert abs(float(l_tn) - float(l_tx)) < 1e-3 and c_gt > 0.9999, (float(l_tn), float(l_tx), m_gt, c_gt)
    assert abs(float(l_nki) - float(l_xla)) < 1e-3 and c_ge > 0.9999 and r_ge < 5e-2, (m_ge, r_ge, c_ge)

    # (B) Повний бойовий набір TRUNK_ENV (+ RAC=1 + RFE=1 FP8 e5m2) — усі 7 NKI-ядер + повний VJP
    t3 = time.monotonic()
    with fast_flags.thread_env(fast_flags.TRUNK_ENV), trunk_nki.simulate_nki():
        (l_full, ts_full), g_emb_full = jax.value_and_grad(_step_loss_and_aux, has_aux=True)(p["emb"])
    dt_full = time.monotonic() - t3
    _, _, ch_f = _metrics(ts_full["h"], ts_xla["h"])
    _, _, clh_f = _metrics(ts_full["lh"], ts_xla["lh"])
    _, _, cs_f = _metrics(ts_full["s_"][:, 1:], ts_xla["s_"][:, 1:])
    l_tf, gh_tf = jax.value_and_grad(_tail_loss)(ts_full["h"])
    _, _, c_gtf = _metrics(gh_tf, gh_tx)
    _, _, c_gef = _metrics(g_emb_full, g_emb_xla)
    assert ch_f > 0.995 and clh_f > 0.995 and cs_f > 0.999 and c_gtf > 0.995 and c_gef > 0.995, (ch_f, clh_f, cs_f, c_gtf, c_gef)
    print(f"[ASSEMBLED FULL TRUNK_ENV (+RAC+RFE) T=8192] OK ({dt_full:.1f}s): "
          f"h_cos={ch_f:.5f} lh_cos={clh_f:.5f} s_cos={cs_f:.6f} dh_cos={c_gtf:.5f} g_emb_cos={c_gef:.5f}")
    print(f"[test_assembled_step_fwd_and_grad_h TOTAL] OK ({time.monotonic()-t0:.1f}s)")


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else "all"
    assert part in ("all", "kernels", "assembled"), f"unknown part {part!r}"
    test_own_monotonic_assert()
    if part in ("all", "kernels"):
        test_rqp_parity_and_grad()
        test_nki_kernels_full_shapes()
    if part in ("all", "assembled"):
        test_assembled_step_fwd_and_grad_h()
    print("ALL TRUNK NKI TESTS PASSED")
