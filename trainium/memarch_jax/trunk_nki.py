"""LNC=2 NKI-ядра стовбура (100% f32 softmax і P·V, лише вперед; для градієнтів — чесний f32 custom_vjp):
  • trunk_local_attn_nki: чиста локальна увага для light_a (записує лише o_bf16, без зайвих o_f32/m/inv_l);
  • trunk_local_attn_ptr_cons_nki: локальна увага + точний f32 консенсус ptr_cons (light_b[1]) за один потоковий
    прохід у SBUF без матеріалізації (H, nb, b, L_w) у HBM, без розливів, без TopK/reverse і без масок-констант;
  • rope_read_v5_blk_nki: поблокове Flash-RoPE Read (Q=1024, bm_blk ≈ 84 МБ живе лише 1 блок, без bm_all/bm_pad),
    з 512-якорним ковзним вікном та строгою перевіркою монотонності own.

На CPU без прапорця компілятора автоматично повертається до точного JAX f32-еталона (attn.block_fast / rope_v4).
У тестах контекстний менеджер simulate_nki() виконує справжні NKI-ядра через nki.simulate()."""
from contextlib import contextmanager
import functools
import os
import math

import jax
import jax.numpy as jnp
import numpy as np

from . import nki_serial, tail_nki

BF = jnp.bfloat16
F32 = jnp.float32

_KERNELS = None
_SIMULATE_NKI = False


def sim_active():
    """True усередині контексту simulate_nki() (тестування справжніх NKI-ядер через nki.simulate на CPU)."""
    return _SIMULATE_NKI


def _trunk_nki_active():
    return tail_nki.nki_active() or _SIMULATE_NKI


@contextmanager
def simulate_nki():
    """Контекст для тестів: вмикає виконання NKI-ядер стовбура (RNL/RNR/RCE) через nki.simulate() на CPU."""
    global _SIMULATE_NKI
    prev = _SIMULATE_NKI
    _SIMULATE_NKI = True
    try:
        yield
    finally:
        _SIMULATE_NKI = prev


def check_own_monotonic(own, T):
    """Перевіряє монотонність own та обмеження розкиду < 512 у кожному 512-токенному блоці ключів,
    щоб 512-якорне ковзне вікно [a_base, a_base + 512) не могло мовчки відкинути жодного дійсного ключа.
    Для конкретних (не-Tracer) масивів виконує жорсткий assert."""
    if own is None:
        raise AssertionError("rope_read_v5_eligible: own is required for 512-anchor window check")
    if isinstance(own, jax.core.Tracer):
        return
    own_np = np.asarray(own)
    if own_np.ndim == 2:
        assert own_np.shape[0] == 1, f"rope_read_v5_eligible: expected B=1, got own shape {own_np.shape}"
        own_1d = own_np[0]
    else:
        own_1d = own_np
    assert own_1d.ndim == 1 and own_1d.shape[0] == T, (
        f"rope_read_v5_eligible: expected own shape ({T},), got {own_1d.shape}"
    )
    assert bool(np.all(own_1d[1:] >= own_1d[:-1])), (
        "rope_read_v5_eligible: own must be monotonically non-decreasing (non-monotonic own would silently drop keys)"
    )
    blk = own_1d.reshape(T // 512, 512)
    spans = blk.max(axis=1) - blk.min(axis=1)
    assert bool(np.all(spans < 511)), (
        f"rope_read_v5_eligible: own span within a 512-token block reached {int(spans.max())} >= 511 "
        "(would exceed 511-anchor window and drop keys)"
    )


def _get_kernels():
    global _KERNELS
    if _KERNELS is not None:
        return _KERNELS
    import nki
    import nki.language as nl
    import nki.isa as nisa

    @nki_serial.serial
    @nki.jit
    def nki_local_attn_fwd_only(q_full, k_full, v_full, H: int, T: int, window: int, q_scale: float, save_ml: int = 0, fp8: int = 0):
        """LNC=2 Local Flash-Attention FWD-only v5 (R=8, 3-engine balanced Tensor0==Vector0==Scalar0, 100% f32,
        fp8=1: FP8 e5m2 double_row Q@K^T & P@V + dma_transpose for 2-4x PE speedup!)."""
        HT, hd = q_full.shape
        n_prgs = nl.num_programs(0)
        prg_id = nl.program_id(0)
        H_loc = H // n_prgs
        h_off = prg_id * H_loc

        BK = 512
        R = 8 if (T % 1024 == 0) else 4
        Q_BLK = R * 128
        nb_k = 4
        n_d128 = hd // 128
        n_w_blks = window // BK + (R // 4)
        use_f8 = bool(fp8 and hd == 256)
        _MPM = nisa.matmul_perf_mode

        o_bf16 = nl.ndarray((HT, hd), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        if save_ml:      # RBW=1: m і 1/l рядків — для NKI-бекворду (ядро хвоста), без перерахунку QK
            m_out = nl.ndarray((HT, 1), dtype=nl.float32, buffer=nl.shared_hbm)
            il_out = nl.ndarray((HT, 1), dtype=nl.float32, buffer=nl.shared_hbm)

        row_iota = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.iota(dst=row_iota, pattern=[[1, 1]], offset=0, channel_multiplier=1)

        for lh in nl.sequential_range(H_loc):
            h_idx = h_off + lh
            h_base = h_idx * T

            for gi in nl.sequential_range(T // Q_BLK):
                g_off = gi * Q_BLK
                q_idx = h_base + g_off

                Q_T = nl.ndarray((128, R, n_d128, 128), dtype=nl.float8_e5m2 if use_f8 else nl.bfloat16, buffer=nl.sbuf)
                for r in nl.affine_range(R):
                    q_row = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.dma_copy(dst=q_row, src=q_full[q_idx + r * 128:q_idx + (r + 1) * 128, :])
                    for dt in nl.affine_range(n_d128):
                        if use_f8:
                            qt_b = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                            nisa.dma_transpose(dst=qt_b, src=q_row[0:128, dt * 128:(dt + 1) * 128])
                            nisa.activation(dst=Q_T[0:128, r, dt, 0:128], op=nl.copy, data=qt_b, scale=q_scale)
                        else:
                            tp = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                            nisa.nc_transpose(dst=tp, data=q_row[0:128, dt * 128:(dt + 1) * 128])
                            nisa.activation(dst=Q_T[0:128, r, dt, 0:128], op=nl.copy, data=tp, scale=q_scale)

                m_acc = nl.ndarray((128, R), dtype=nl.float32, buffer=nl.sbuf)
                l_acc = nl.ndarray((128, R), dtype=nl.float32, buffer=nl.sbuf)
                o_acc = nl.ndarray((128, R, hd), dtype=nl.float32, buffer=nl.sbuf)
                nisa.memset(dst=m_acc, value=-1e20)
                nisa.memset(dst=l_acc, value=0.0)
                nisa.memset(dst=o_acc, value=0.0)

                for dk in range(n_w_blks):
                    k_real = g_off - window + dk * BK
                    if k_real < 0:
                        continue
                    k_base = h_base + k_real
                    K_T = nl.ndarray((128, n_d128, BK), dtype=nl.float8_e5m2 if use_f8 else nl.bfloat16, buffer=nl.sbuf)
                    V_f32 = nl.ndarray((128, nb_k, hd), dtype=nl.float8_e5m2 if use_f8 else nl.float32, buffer=nl.sbuf)
                    for kb in nl.affine_range(nb_k):
                        k_row = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                        nisa.dma_copy(dst=k_row, src=k_full[k_base + kb * 128:k_base + (kb + 1) * 128, :])
                        for dt in nl.affine_range(n_d128):
                            if use_f8:
                                kt_b = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                                nisa.dma_transpose(dst=kt_b, src=k_row[0:128, dt * 128:(dt + 1) * 128])
                                nisa.tensor_copy(dst=K_T[0:128, dt, kb * 128:(kb + 1) * 128], src=kt_b, engine=nisa.scalar_engine)
                            else:
                                tp = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                                nisa.nc_transpose(dst=tp, data=k_row[0:128, dt * 128:(dt + 1) * 128])
                                nisa.tensor_copy(dst=K_T[0:128, dt, kb * 128:(kb + 1) * 128], src=tp, engine=nisa.vector_engine)
                        v_bf = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                        nisa.dma_copy(dst=v_bf, src=v_full[k_base + kb * 128:k_base + (kb + 1) * 128, :])
                        nisa.tensor_copy(dst=V_f32[0:128, kb, 0:hd], src=v_bf, engine=nisa.vector_engine)

                    for r in range(R):
                        q_min = g_off + r * 128
                        q_max = q_min + 127
                        k_lo_need = q_min - window + 1
                        k_hi_need = q_max
                        if k_real + BK - 1 < k_lo_need or k_real > k_hi_need:
                            continue
                        kb_lo = max(0, (k_lo_need - k_real) // 128)
                        kb_hi = min(4, (k_hi_need - k_real) // 128 + 1)
                        k_col0 = kb_lo * 128
                        nb_sub = kb_hi - kb_lo
                        k_sub = nb_sub * 128
                        k_sub_real = k_real + k_col0
                        all_valid = (k_sub_real > q_max - window) and (k_sub_real + k_sub - 1 <= q_min)
                        s_p = nl.ndarray((128, k_sub), dtype=nl.float32, buffer=nl.psum)
                        if use_f8:
                            nisa.nc_matmul(dst=s_p, stationary=Q_T[0:128, r, 0:2, 0:128],
                                           moving=K_T[0:128, 0:2, k_col0:k_col0 + k_sub], perf_mode=_MPM.double_row)
                        else:
                            for dt in nl.affine_range(n_d128):
                                nisa.nc_matmul(dst=s_p, stationary=Q_T[0:128, r, dt, 0:128],
                                               moving=K_T[0:128, dt, k_col0:k_col0 + k_sub])
                        mc = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                        if all_valid:
                            nisa.tensor_reduce(dst=mc, op=nl.maximum, data=s_p, axis=1)
                            s_in = s_p
                        else:
                            b0 = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                            b1 = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                            nisa.tensor_scalar(dst=b0, data=row_iota, op0=nl.add, operand0=float(q_min - window - k_sub_real))
                            nisa.tensor_scalar(dst=b1, data=row_iota, op0=nl.add, operand0=float(q_min - k_sub_real))
                            s_s = nl.ndarray((128, k_sub), dtype=nl.float32, buffer=nl.sbuf)
                            nisa.range_select(dst=s_s, on_true_tile=s_p,
                                              comp_op0=nl.greater, comp_op1=nl.less_equal,
                                              bound0=b0, bound1=b1,
                                              reduce_res=mc, reduce_op=nl.maximum,
                                              range_start=0, on_false_value=-3.4028235e+38)
                            s_in = s_s

                        m_new = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_tensor(dst=m_new, data1=m_acc[0:128, r:r + 1], data2=mc, op=nl.maximum)
                        neg_m_new = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_scalar(dst=neg_m_new, data=m_new, op0=nl.multiply, operand0=-1.0)
                        a_old = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.activation(dst=a_old, op=nl.exp, data=m_acc[0:128, r:r + 1], bias=neg_m_new)
                        nisa.tensor_copy(dst=m_acc[0:128, r:r + 1], src=m_new, engine=nisa.scalar_engine)

                        e_s = nl.ndarray((128, k_sub), dtype=nl.float32, buffer=nl.sbuf)
                        sc_l = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.activation_reduce(dst=e_s, op=nl.exp, data=s_in, bias=neg_m_new,
                                               reduce_op=nl.add, reduce_res=sc_l)
                        nisa.tensor_scalar(dst=l_acc[0:128, r:r + 1], data=l_acc[0:128, r:r + 1],
                                           op0=nl.multiply, operand0=a_old, op1=nl.add, operand1=sc_l)

                        if use_f8:
                            e_b = nl.ndarray((128, k_sub), dtype=nl.bfloat16, buffer=nl.sbuf)
                            nisa.activation(dst=e_b, op=nl.copy, data=e_s, scale=16.0)
                            e_T = nl.ndarray((128, nb_sub, 128), dtype=nl.float8_e5m2, buffer=nl.sbuf)
                            for kb_i in range(nb_sub):
                                et_b = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                                nisa.dma_transpose(dst=et_b, src=e_b[0:128, kb_i * 128:(kb_i + 1) * 128])
                                nisa.tensor_copy(dst=e_T[0:128, kb_i, 0:128], src=et_b, engine=nisa.scalar_engine)
                            o_p = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.psum)
                            kb_i = 0
                            while kb_i + 2 <= nb_sub:
                                nisa.nc_matmul(dst=o_p, stationary=e_T[0:128, kb_i:kb_i + 2, 0:128],
                                               moving=V_f32[0:128, kb_lo + kb_i:kb_lo + kb_i + 2, 0:hd],
                                               perf_mode=_MPM.double_row)
                                kb_i += 2
                            if kb_i < nb_sub:
                                nisa.nc_matmul(dst=o_p, stationary=e_T[0:128, kb_i, 0:128],
                                               moving=V_f32[0:128, kb_lo + kb_i, 0:hd])
                        else:
                            e_T = nl.ndarray((128, nb_sub, 128), dtype=nl.float32, buffer=nl.sbuf)
                            for kb_i in range(nb_sub):
                                tp = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.psum)
                                nisa.nc_transpose(dst=tp, data=e_s[0:128, kb_i * 128:(kb_i + 1) * 128])
                                nisa.tensor_copy(dst=e_T[0:128, kb_i, 0:128], src=tp,
                                                 engine=(nisa.scalar_engine if (kb_i % 2 == 0) else nisa.vector_engine))
                            o_p = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.psum)
                            for kb_i in nl.affine_range(nb_sub):
                                nisa.nc_matmul(dst=o_p, stationary=e_T[0:128, kb_i, 0:128], moving=V_f32[0:128, kb_lo + kb_i, 0:hd])
                        nisa.scalar_tensor_tensor(dst=o_acc[0:128, r, 0:hd], data=o_acc[0:128, r, 0:hd],
                                                  op0=nl.multiply, operand0=a_old, op1=nl.add, operand1=o_p)

                for r in nl.affine_range(R):
                    inv_l = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.reciprocal(dst=inv_l, data=l_acc[0:128, r:r + 1])
                    ob = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                    if use_f8:
                        inv_lo = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_scalar(dst=inv_lo, data=inv_l, op0=nl.multiply, operand0=1.0 / 16.0)
                        nisa.activation(dst=ob, op=nl.copy, data=o_acc[0:128, r, 0:hd], scale=inv_lo)
                    else:
                        nisa.activation(dst=ob, op=nl.copy, data=o_acc[0:128, r, 0:hd], scale=inv_l)
                    nisa.dma_copy(dst=o_bf16[q_idx + r * 128:q_idx + (r + 1) * 128, :], src=ob)
                    if save_ml:
                        nisa.dma_copy(dst=m_out[q_idx + r * 128:q_idx + (r + 1) * 128, :], src=m_acc[0:128, r:r + 1])
                        nisa.dma_copy(dst=il_out[q_idx + r * 128:q_idx + (r + 1) * 128, :], src=inv_l)

        if save_ml:
            return o_bf16, m_out, il_out
        return o_bf16

    @nki_serial.serial
    @nki.jit
    def nki_local_attn_ptr_cons(
        q_full, k_full, v_full, ok_dir_pad, ok_nxt_pad,
        H: int, T: int, window: int, H_p: int, ptr_min_dist: int,
        nh_bits: int, w_bits_half: int, alpha_val: float, q_scale: float, save_ml: int = 0,
    ):
        """LNC=2 Local Flash-Attention FWD + точний f32 консенсус ptr_cons v7 (шардування по T//2):
        злитий масштаб q_scale у Q_T (без XLA q_eff), 3-рушійний баланс Scalar0/Vector0/Tensor0,
        1-елементний nc_n_gather для h02_w та R=8 у частині B (100% точний f32)."""
        HT, hd = q_full.shape
        n_prgs = nl.num_programs(0)
        prg_id = nl.program_id(0)
        T_loc = T // n_prgs
        t_start = prg_id * T_loc
        n_d128 = hd // 128
        NT_tot = T // 128
        NT_loc = T_loc // 128
        W_blk = window + 128
        n_full512 = window // 512
        d_min_nxt = max(1, ptr_min_dist - 1)

        o_bf16 = nl.ndarray((HT, hd), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        h02_out = nl.ndarray((128, NT_tot), dtype=nl.float32, buffer=nl.shared_hbm)
        p_out = nl.ndarray((128, NT_tot), dtype=nl.float32, buffer=nl.shared_hbm)
        j_out = nl.ndarray((128, NT_tot), dtype=nl.float32, buffer=nl.shared_hbm)
        if save_ml:
            m_out = nl.ndarray((HT, 1), dtype=nl.float32, buffer=nl.shared_hbm)
            il_out = nl.ndarray((HT, 1), dtype=nl.float32, buffer=nl.shared_hbm)

        row_iota = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.iota(dst=row_iota, pattern=[[1, 1]], offset=0, channel_multiplier=1)
        one_m_alpha = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=one_m_alpha, value=float(1.0 - alpha_val))
        col_iota = nl.ndarray((128, W_blk), dtype=nl.float32, buffer=nl.sbuf)
        nisa.iota(dst=col_iota, pattern=[[1, W_blk]], offset=0, channel_multiplier=0)
        col_iota_p1 = nl.ndarray((128, W_blk), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=col_iota_p1, data=col_iota, op0=nl.add, operand0=1.0)

        b0_dir = row_iota
        b1_dir = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=b1_dir, data=row_iota, op0=nl.add, operand0=float(window - ptr_min_dist))
        b0_nxt = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=b0_nxt, data=row_iota, op0=nl.add, operand0=1.0)
        b1_nxt = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=b1_nxt, data=row_iota, op0=nl.add, operand0=float(window - d_min_nxt))

        # Частина A: голови 0..H_p-1 (увага + консенсус ptr_cons у SBUF, баланс Scalar0/Vector0)
        h02_loc = nl.ndarray((128, NT_loc), dtype=nl.float32, buffer=nl.sbuf)
        p_loc = nl.ndarray((128, NT_loc), dtype=nl.float32, buffer=nl.sbuf)
        j_loc = nl.ndarray((128, NT_loc), dtype=nl.float32, buffer=nl.sbuf)

        for ti in nl.sequential_range(NT_loc):
            g_off = t_start + ti * 128
            ok_dir_raw = nl.ndarray((128, W_blk), dtype=nl.float32, buffer=nl.sbuf)
            ok_nxt_raw = nl.ndarray((128, W_blk), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=ok_dir_raw, src=ok_dir_pad.ap(pattern=[[0, 128], [1, W_blk]], offset=g_off))
            nisa.dma_copy(dst=ok_nxt_raw, src=ok_nxt_pad.ap(pattern=[[0, 128], [1, W_blk]], offset=g_off))

            m_dir = nl.ndarray((128, W_blk), dtype=nl.float32, buffer=nl.sbuf)
            nisa.range_select(dst=m_dir, on_true_tile=ok_dir_raw,
                              comp_op0=nl.greater, comp_op1=nl.less_equal,
                              bound0=b0_dir, bound1=b1_dir,
                              range_start=0, on_false_value=-3.4028235e+38)
            nisa.activation(dst=m_dir, op=nl.relu, data=m_dir)

            m_nxt = nl.ndarray((128, W_blk), dtype=nl.float32, buffer=nl.sbuf)
            nisa.range_select(dst=m_nxt, on_true_tile=ok_nxt_raw,
                              comp_op0=nl.greater, comp_op1=nl.less_equal,
                              bound0=b0_nxt, bound1=b1_nxt,
                              range_start=0, on_false_value=-3.4028235e+38)
            nisa.activation(dst=m_nxt, op=nl.relu, data=m_nxt)

            m_sum = nl.ndarray((128, W_blk), dtype=nl.float32, buffer=nl.sbuf)
            m_max_h = nl.ndarray((128, W_blk), dtype=nl.float32, buffer=nl.sbuf)
            h02_map = nl.ndarray((128, W_blk), dtype=nl.float32, buffer=nl.sbuf)

            t0_min = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.memset(dst=t0_min, value=float(window - 1 - g_off))
            b0_main = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=b0_main, data1=t0_min, data2=row_iota, op=nl.maximum)
            b1_main = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=b1_main, data=row_iota, op0=nl.add, operand0=float(window))

            for h in range(H_p):
                h_base = h * T
                q0 = h_base + g_off
                q_row = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=q_row, src=q_full[q0:q0 + 128, :])
                Q_T = nl.ndarray((128, n_d128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                for dt in nl.affine_range(n_d128):
                    tp = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                    nisa.nc_transpose(dst=tp, data=q_row[0:128, dt * 128:(dt + 1) * 128])
                    nisa.activation(dst=Q_T[0:128, dt, 0:128], op=nl.copy, data=tp, scale=q_scale)

                s_buf = nl.ndarray((128, W_blk), dtype=nl.float32, buffer=nl.sbuf)
                m_h = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.memset(dst=m_h, value=-3.4028235e+38)

                for dk in range(n_full512):
                    k_real = g_off - window + dk * 512
                    if k_real + 512 <= 0:
                        nisa.memset(dst=s_buf[0:128, dk * 512:(dk + 1) * 512], value=-3.4028235e+38)
                        continue
                    K_T = nl.ndarray((128, n_d128, 512), dtype=nl.bfloat16, buffer=nl.sbuf)
                    for kb in nl.affine_range(4):
                        kr_pos = k_real + kb * 128
                        if kr_pos < 0:
                            nisa.memset(dst=K_T[0:128, 0:n_d128, kb * 128:(kb + 1) * 128], value=0.0)
                        else:
                            k_row = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                            nisa.dma_copy(dst=k_row, src=k_full[h_base + kr_pos:h_base + kr_pos + 128, :])
                            for dt in nl.affine_range(n_d128):
                                tp = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                                nisa.nc_transpose(dst=tp, data=k_row[0:128, dt * 128:(dt + 1) * 128])
                                nisa.tensor_copy(dst=K_T[0:128, dt, kb * 128:(kb + 1) * 128], src=tp, engine=nisa.scalar_engine)
                    s_p = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.psum)
                    for dt in nl.affine_range(n_d128):
                        nisa.nc_matmul(dst=s_p, stationary=Q_T[0:128, dt, 0:128], moving=K_T[0:128, dt, 0:512])
                    mc = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    if k_real >= 0 and dk >= 1:
                        nisa.tensor_copy(dst=s_buf[0:128, dk * 512:(dk + 1) * 512], src=s_p, engine=nisa.vector_engine)
                        nisa.tensor_reduce(dst=mc, op=nl.maximum, data=s_buf[0:128, dk * 512:(dk + 1) * 512], axis=1)
                    else:
                        b0_c = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_scalar(dst=b0_c, data=b0_main, op0=nl.subtract, operand0=float(dk * 512))
                        b1_c = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_scalar(dst=b1_c, data=b1_main, op0=nl.subtract, operand0=float(dk * 512))
                        nisa.range_select(dst=s_buf[0:128, dk * 512:(dk + 1) * 512], on_true_tile=s_p,
                                          comp_op0=nl.greater, comp_op1=nl.less_equal,
                                          bound0=b0_c, bound1=b1_c,
                                          reduce_res=mc, reduce_op=nl.maximum,
                                          range_start=0, on_false_value=-3.4028235e+38)
                    nisa.tensor_tensor(dst=m_h, data1=m_h, data2=mc, op=nl.maximum)

                K_T_last = nl.ndarray((128, n_d128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                k_row = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=k_row, src=k_full[q0:q0 + 128, :])
                for dt in nl.affine_range(n_d128):
                    tp = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                    nisa.nc_transpose(dst=tp, data=k_row[0:128, dt * 128:(dt + 1) * 128])
                    nisa.tensor_copy(dst=K_T_last[0:128, dt, 0:128], src=tp, engine=nisa.scalar_engine)
                s_p_last = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.psum)
                for dt in nl.affine_range(n_d128):
                    nisa.nc_matmul(dst=s_p_last, stationary=Q_T[0:128, dt, 0:128], moving=K_T_last[0:128, dt, 0:128])
                b0_l = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=b0_l, data=b0_main, op0=nl.subtract, operand0=float(window))
                b1_l = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=b1_l, data=b1_main, op0=nl.subtract, operand0=float(window))
                mc_l = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.range_select(dst=s_buf[0:128, window:W_blk], on_true_tile=s_p_last,
                                  comp_op0=nl.greater, comp_op1=nl.less_equal,
                                  bound0=b0_l, bound1=b1_l,
                                  reduce_res=mc_l, reduce_op=nl.maximum,
                                  range_start=0, on_false_value=-3.4028235e+38)
                nisa.tensor_tensor(dst=m_h, data1=m_h, data2=mc_l, op=nl.maximum)

                neg_m = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=neg_m, data=m_h, op0=nl.multiply, operand0=-1.0)
                e_buf = nl.ndarray((128, W_blk), dtype=nl.float32, buffer=nl.sbuf)
                l_h = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation_reduce(dst=e_buf, op=nl.exp, data=s_buf, bias=neg_m,
                                       reduce_op=nl.add, reduce_res=l_h)
                inv_l = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.reciprocal(dst=inv_l, data=l_h)

                o_p = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.psum)
                for kb in range(W_blk // 128):
                    vr_pos = g_off - window + kb * 128
                    if vr_pos < 0:
                        continue
                    v_bf = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.dma_copy(dst=v_bf, src=v_full[h_base + vr_pos:h_base + vr_pos + 128, :])
                    v_f = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=v_f, src=v_bf, engine=nisa.scalar_engine)
                    e_tp = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.psum)
                    nisa.nc_transpose(dst=e_tp, data=e_buf[0:128, kb * 128:(kb + 1) * 128])
                    e_t = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.sbuf)
                    if kb % 2 == 0:
                        nisa.tensor_copy(dst=e_t, src=e_tp, engine=nisa.scalar_engine)
                    else:
                        nisa.tensor_copy(dst=e_t, src=e_tp, engine=nisa.vector_engine)
                    nisa.nc_matmul(dst=o_p, stationary=e_t, moving=v_f)
                ob = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.activation(dst=ob, op=nl.copy, data=o_p, scale=inv_l)
                nisa.dma_copy(dst=o_bf16[q0:q0 + 128, :], src=ob)
                if save_ml:
                    nisa.dma_copy(dst=m_out[q0:q0 + 128, :], src=m_h)
                    nisa.dma_copy(dst=il_out[q0:q0 + 128, :], src=inv_l)

                inv_w = inv_l
                if ((w_bits_half >> h) & 1) != 0:
                    inv_w = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=inv_w, data=inv_l, op0=nl.multiply, operand0=0.5)
                is_nxt = ((nh_bits >> h) & 1) != 0
                th = nl.ndarray((128, W_blk), dtype=nl.float32, buffer=nl.sbuf)
                if is_nxt:
                    nisa.memset(dst=th[0:128, 0:1], value=0.0)
                    nisa.scalar_tensor_tensor(dst=th[0:128, 1:W_blk], data=e_buf[0:128, 0:W_blk - 1],
                                              op0=nl.multiply, operand0=inv_w, op1=nl.multiply, operand1=m_nxt[0:128, 1:W_blk])
                else:
                    nisa.scalar_tensor_tensor(dst=th, data=e_buf,
                                              op0=nl.multiply, operand0=inv_w, op1=nl.multiply, operand1=m_dir)
                if h == 0:
                    nisa.tensor_copy(dst=m_sum, src=th, engine=nisa.scalar_engine)
                    nisa.tensor_copy(dst=m_max_h, src=th, engine=nisa.scalar_engine)
                    nisa.tensor_copy(dst=h02_map, src=th, engine=nisa.vector_engine)
                else:
                    nisa.tensor_tensor(dst=m_sum, data1=m_sum, data2=th, op=nl.add)
                    nisa.tensor_tensor(dst=m_max_h, data1=m_max_h, data2=th, op=nl.maximum)
                    if h == 2:
                        nisa.tensor_tensor(dst=h02_map, data1=h02_map, data2=th, op=nl.maximum)

            ms_sc = nl.ndarray((128, W_blk), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=ms_sc, op=nl.copy, data=m_sum, scale=alpha_val)
            sc = nl.ndarray((128, W_blk), dtype=nl.float32, buffer=nl.sbuf)
            nisa.scalar_tensor_tensor(dst=sc, data=m_max_h, op0=nl.multiply, operand0=one_m_alpha, op1=nl.add, operand1=ms_sc)

            sc_top = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=sc_top, op=nl.maximum, data=sc, axis=1)
            eq_m = nl.ndarray((128, W_blk), dtype=nl.uint8, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=eq_m, data=sc, op0=nl.equal, operand0=sc_top)
            idx_cand = nl.ndarray((128, W_blk), dtype=nl.float32, buffer=nl.sbuf)
            nisa.memset(dst=idx_cand, value=0.0)
            nisa.tensor_copy_predicated(dst=idx_cand, src=col_iota_p1, predicate=eq_m)
            k_win = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=k_win, op=nl.maximum, data=idx_cand, axis=1)
            nisa.tensor_scalar(dst=k_win, data=k_win, op0=nl.subtract, operand0=1.0)

            k_win_u32 = nl.ndarray((128, 1), dtype=nl.uint32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=k_win_u32, src=k_win)
            h02_w = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.nc_n_gather(dst=h02_w, data=h02_map, indices=k_win_u32)

            valid = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=valid, data=sc_top, op0=nl.greater, operand0=0.0)

            j_val = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=j_val, data=k_win, op0=nl.add, operand0=float(g_off - window))
            nisa.tensor_tensor(dst=j_val, data1=j_val, data2=valid, op=nl.multiply)
            p_val = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=p_val, data1=sc_top, data2=valid, op=nl.multiply)
            nisa.tensor_tensor(dst=h02_w, data1=h02_w, data2=valid, op=nl.multiply)

            nisa.tensor_copy(dst=h02_loc[0:128, ti:ti + 1], src=h02_w)
            nisa.tensor_copy(dst=p_loc[0:128, ti:ti + 1], src=p_val)
            nisa.tensor_copy(dst=j_loc[0:128, ti:ti + 1], src=j_val)

        c0 = t_start // 128
        nisa.dma_copy(dst=h02_out[0:128, c0:c0 + NT_loc], src=h02_loc)
        nisa.dma_copy(dst=p_out[0:128, c0:c0 + NT_loc], src=p_loc)
        nisa.dma_copy(dst=j_out[0:128, c0:c0 + NT_loc], src=j_loc)

        # Частина B: решта голів H_p..H-1 (R=8 + 3-рушійний баланс Tensor0==Vector0==Scalar0, 100% f32)
        if H_p < H:
            BK = 512
            R = 8 if (T_loc % 1024 == 0) else 4
            Q_BLK = R * 128
            nb_k = 4
            n_w_blks = window // BK + (R // 4)

            for h_idx in nl.sequential_range(H_p, H):
                h_base = h_idx * T

                for gi in nl.sequential_range(T_loc // Q_BLK):
                    g_off = t_start + gi * Q_BLK
                    q_idx = h_base + g_off
                    Q_T = nl.ndarray((128, R, n_d128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                    for r in nl.affine_range(R):
                        q_row = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                        nisa.dma_copy(dst=q_row, src=q_full[q_idx + r * 128:q_idx + (r + 1) * 128, :])
                        for dt in nl.affine_range(n_d128):
                            tp = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                            nisa.nc_transpose(dst=tp, data=q_row[0:128, dt * 128:(dt + 1) * 128])
                            nisa.activation(dst=Q_T[0:128, r, dt, 0:128], op=nl.copy, data=tp, scale=q_scale)

                    m_acc = nl.ndarray((128, R), dtype=nl.float32, buffer=nl.sbuf)
                    l_acc = nl.ndarray((128, R), dtype=nl.float32, buffer=nl.sbuf)
                    o_acc = nl.ndarray((128, R, hd), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.memset(dst=m_acc, value=-1e20)
                    nisa.memset(dst=l_acc, value=0.0)
                    nisa.memset(dst=o_acc, value=0.0)

                    for dk in range(n_w_blks):
                        k_real = g_off - window + dk * BK
                        if k_real < 0:
                            continue
                        k_base = h_base + k_real
                        K_T = nl.ndarray((128, n_d128, BK), dtype=nl.bfloat16, buffer=nl.sbuf)
                        V_f32 = nl.ndarray((128, nb_k, hd), dtype=nl.float32, buffer=nl.sbuf)
                        for kb in nl.affine_range(nb_k):
                            k_row = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                            nisa.dma_copy(dst=k_row, src=k_full[k_base + kb * 128:k_base + (kb + 1) * 128, :])
                            for dt in nl.affine_range(n_d128):
                                tp = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                                nisa.nc_transpose(dst=tp, data=k_row[0:128, dt * 128:(dt + 1) * 128])
                                nisa.tensor_copy(dst=K_T[0:128, dt, kb * 128:(kb + 1) * 128], src=tp, engine=nisa.vector_engine)
                            v_bf = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                            nisa.dma_copy(dst=v_bf, src=v_full[k_base + kb * 128:k_base + (kb + 1) * 128, :])
                            nisa.tensor_copy(dst=V_f32[0:128, kb, 0:hd], src=v_bf, engine=nisa.scalar_engine)

                        for r in range(R):
                            q_min = g_off + r * 128
                            q_max = q_min + 127
                            k_lo_need = q_min - window + 1
                            k_hi_need = q_max
                            if k_real + BK - 1 < k_lo_need or k_real > k_hi_need:
                                continue
                            kb_lo = max(0, (k_lo_need - k_real) // 128)
                            kb_hi = min(4, (k_hi_need - k_real) // 128 + 1)
                            k_col0 = kb_lo * 128
                            nb_sub = kb_hi - kb_lo
                            k_sub = nb_sub * 128
                            k_sub_real = k_real + k_col0
                            all_valid = (k_sub_real > q_max - window) and (k_sub_real + k_sub - 1 <= q_min)
                            s_p = nl.ndarray((128, k_sub), dtype=nl.float32, buffer=nl.psum)
                            for dt in nl.affine_range(n_d128):
                                nisa.nc_matmul(dst=s_p, stationary=Q_T[0:128, r, dt, 0:128],
                                               moving=K_T[0:128, dt, k_col0:k_col0 + k_sub])
                            mc = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                            if all_valid:
                                nisa.tensor_reduce(dst=mc, op=nl.maximum, data=s_p, axis=1)
                                s_in = s_p
                            else:
                                b0 = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                                b1 = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                                nisa.tensor_scalar(dst=b0, data=row_iota, op0=nl.add, operand0=float(q_min - window - k_sub_real))
                                nisa.tensor_scalar(dst=b1, data=row_iota, op0=nl.add, operand0=float(q_min - k_sub_real))
                                s_s = nl.ndarray((128, k_sub), dtype=nl.float32, buffer=nl.sbuf)
                                nisa.range_select(dst=s_s, on_true_tile=s_p,
                                                  comp_op0=nl.greater, comp_op1=nl.less_equal,
                                                  bound0=b0, bound1=b1,
                                                  reduce_res=mc, reduce_op=nl.maximum,
                                                  range_start=0, on_false_value=-3.4028235e+38)
                                s_in = s_s

                            m_new = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                            nisa.tensor_tensor(dst=m_new, data1=m_acc[0:128, r:r + 1], data2=mc, op=nl.maximum)
                            neg_m_new = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                            nisa.tensor_scalar(dst=neg_m_new, data=m_new, op0=nl.multiply, operand0=-1.0)
                            a_old = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                            nisa.activation(dst=a_old, op=nl.exp, data=m_acc[0:128, r:r + 1], bias=neg_m_new)
                            nisa.tensor_copy(dst=m_acc[0:128, r:r + 1], src=m_new, engine=nisa.scalar_engine)

                            e_s = nl.ndarray((128, k_sub), dtype=nl.float32, buffer=nl.sbuf)
                            sc_l = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                            nisa.activation_reduce(dst=e_s, op=nl.exp, data=s_in, bias=neg_m_new,
                                                   reduce_op=nl.add, reduce_res=sc_l)
                            nisa.tensor_scalar(dst=l_acc[0:128, r:r + 1], data=l_acc[0:128, r:r + 1],
                                               op0=nl.multiply, operand0=a_old, op1=nl.add, operand1=sc_l)

                            e_T = nl.ndarray((128, nb_sub, 128), dtype=nl.float32, buffer=nl.sbuf)
                            for kb_i in nl.affine_range(nb_sub):
                                tp = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.psum)
                                nisa.nc_transpose(dst=tp, data=e_s[0:128, kb_i * 128:(kb_i + 1) * 128])
                                nisa.tensor_copy(dst=e_T[0:128, kb_i, 0:128], src=tp, engine=nisa.vector_engine)
                            o_p = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.psum)
                            for kb_i in nl.affine_range(nb_sub):
                                nisa.nc_matmul(dst=o_p, stationary=e_T[0:128, kb_i, 0:128], moving=V_f32[0:128, kb_lo + kb_i, 0:hd])
                            nisa.scalar_tensor_tensor(dst=o_acc[0:128, r, 0:hd], data=o_acc[0:128, r, 0:hd],
                                                      op0=nl.multiply, operand0=a_old, op1=nl.add, operand1=o_p)

                    for r in nl.affine_range(R):
                        inv_l = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.reciprocal(dst=inv_l, data=l_acc[0:128, r:r + 1])
                        ob = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                        nisa.activation(dst=ob, op=nl.copy, data=o_acc[0:128, r, 0:hd], scale=inv_l)
                        nisa.dma_copy(dst=o_bf16[q_idx + r * 128:q_idx + (r + 1) * 128, :], src=ob)
                        if save_ml:
                            nisa.dma_copy(dst=m_out[q_idx + r * 128:q_idx + (r + 1) * 128, :], src=m_acc[0:128, r:r + 1])
                            nisa.dma_copy(dst=il_out[q_idx + r * 128:q_idx + (r + 1) * 128, :], src=inv_l)

        if save_ml:
            return o_bf16, h02_out, p_out, j_out, m_out, il_out
        return o_bf16, h02_out, p_out, j_out

    @nki_serial.serial
    @nki.jit
    def nki_rope_read_v5_blk(
        qr_blk, kr_full, v_full, bm_blk_flat, a_base_i32, own_rel_u32, ok_far_f32,
        H: int, Q: int, T_kv: int, q_global_off: int, A_cols: int, W: int, h_p0: int, h_p1: int,
        q_scale: float, save_ml: int = 0, fp8: int = 0,
    ):
        """LNC=2 поблокове Flash-RoPE Read (fp8=0: 100% f32; fp8=1: FP8 e5m2 double_row Q@K^T & P@V 2-4x PE!)."""
        HQ, hd = qr_blk.shape
        n_prgs = nl.num_programs(0)
        prg_id = nl.program_id(0)
        BK = 512
        R = Q // 128
        nb_k = 4
        n_d128 = hd // 128
        NT_b = R
        use_f8 = bool(fp8 and hd == 256)
        _MPM = nisa.matmul_perf_mode

        has_ptr = (h_p0 >= 0 and h_p1 >= 0)
        non_ptr = [h for h in range(H) if (not has_ptr or (h != h_p0 and h != h_p1))]
        half_np = len(non_ptr) // n_prgs
        my_non_ptr = non_ptr[prg_id * half_np:(prg_id + 1) * half_np]
        my_ptr_h = h_p0 if prg_id == 0 else h_p1
        my_ptr_slot = prg_id

        o_bf16 = nl.ndarray((HQ, hd), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        far_m_out = nl.ndarray((H * 128, NT_b), dtype=nl.float32, buffer=nl.shared_hbm)
        p_far_out = nl.ndarray((2 * 128, NT_b), dtype=nl.float32, buffer=nl.shared_hbm)
        j_far_out = nl.ndarray((2 * 128, NT_b), dtype=nl.float32, buffer=nl.shared_hbm)
        if save_ml:      # RBW=1: m і 1/l рядків для NKI-бекворду читання троса
            m_out = nl.ndarray((HQ, 1), dtype=nl.float32, buffer=nl.shared_hbm)
            il_out = nl.ndarray((HQ, 1), dtype=nl.float32, buffer=nl.shared_hbm)

        row_iota = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.iota(dst=row_iota, pattern=[[1, 1]], offset=0, channel_multiplier=1)
        zero_b = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=zero_b, value=0.0)
        col_iota = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
        nisa.iota(dst=col_iota, pattern=[[1, BK]], offset=0, channel_multiplier=0)
        col_iota_p1 = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=col_iota_p1, data=col_iota, op0=nl.add, operand0=1.0)

        def run_one_head(h_idx, is_ptr: bool, q_bm_sbuf_in=None):
            q_h_base = h_idx * Q
            k_h_base = h_idx * T_kv
            nk_cur = ((q_global_off + Q - 1) // BK) + 1
            has_far_blk = (q_global_off + Q - 1 >= W)

            Q_T = nl.ndarray((128, R, n_d128, 128), dtype=nl.float8_e5m2 if use_f8 else nl.bfloat16, buffer=nl.sbuf)
            for r in nl.affine_range(R):
                q_row = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=q_row, src=qr_blk[q_h_base + r * 128:q_h_base + (r + 1) * 128, :])
                for dt in nl.affine_range(n_d128):
                    tp = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                    nisa.nc_transpose(dst=tp, data=q_row[0:128, dt * 128:(dt + 1) * 128])
                    if q_scale == 1.0:
                        nisa.tensor_copy(dst=Q_T[0:128, r, dt, 0:128], src=tp, engine=nisa.scalar_engine)
                    else:
                        nisa.activation(dst=Q_T[0:128, r, dt, 0:128], op=nl.copy, data=tp, scale=q_scale)

            m_acc = nl.ndarray((128, R), dtype=nl.float32, buffer=nl.sbuf)
            l_acc = nl.ndarray((128, R), dtype=nl.float32, buffer=nl.sbuf)
            l_far = nl.ndarray((128, R), dtype=nl.float32, buffer=nl.sbuf)
            o_acc = nl.ndarray((128, R, hd), dtype=nl.float32, buffer=nl.sbuf)
            nisa.memset(dst=m_acc, value=-1e20)
            nisa.memset(dst=l_acc, value=0.0)
            nisa.memset(dst=l_far, value=0.0)
            nisa.memset(dst=o_acc, value=0.0)
            if is_ptr:
                mf_acc = nl.ndarray((128, R), dtype=nl.float32, buffer=nl.sbuf)
                jf_acc = nl.ndarray((128, R), dtype=nl.float32, buffer=nl.sbuf)
                nisa.memset(dst=mf_acc, value=0.0)
                nisa.memset(dst=jf_acc, value=0.0)

            if has_far_blk:
                # Ширина BM_k рівно 512 (511 якорів + сторож -1e20 у стовпці 511): ceil(512/512)=1 група GPSIMD!
                bm_dt = bm_blk_flat.dtype
                BM_k = nl.ndarray((128, R, 512), dtype=bm_dt, buffer=nl.sbuf)
                nisa.memset(dst=BM_k[0:128, 0:R, 511:512], value=-1e20)
                if q_bm_sbuf_in is not None:
                    q_bm_sbuf = q_bm_sbuf_in
                else:
                    q_bm_sbuf = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
                    nisa.memset(dst=q_bm_sbuf, value=q_h_base * A_cols)

            # Wave Z5: pair consecutive 100%-pure-far key blocks (G=2 -> 1024 keys/rescale, halves o_acc Vector0 ops!)
            nk_pf_all = max(0, (q_global_off - W + 1) // BK) if (use_f8 and not is_ptr and has_far_blk) else 0
            n_pf_pairs = nk_pf_all // 2
            if n_pf_pairs > 0:
                BM_k1 = nl.ndarray((128, R, 512), dtype=bm_dt, buffer=nl.sbuf)
                nisa.memset(dst=BM_k1[0:128, 0:R, 511:512], value=-1e20)
                for kp in range(n_pf_pairs):
                    ki0, ki1 = kp * 2, kp * 2 + 1
                    k_off0, k_off1 = ki0 * BK, ki1 * BK
                    k_idx0, k_idx1 = k_h_base + k_off0, k_h_base + k_off1
                    for ki_p, k_off_p, BM_dst in ((ki0, k_off0, BM_k), (ki1, k_off1, BM_k1)):
                        ab_1 = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
                        nisa.dma_copy(dst=ab_1, src=a_base_i32[:, ki_p:ki_p + 1])
                        bm_off_s = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
                        nisa.tensor_tensor(dst=bm_off_s, data1=q_bm_sbuf, data2=ab_1, op=nl.add)
                        for r in range(R):
                            nisa.dma_copy(dst=BM_dst[0:128, r, 0:511], src=bm_blk_flat.ap(
                                pattern=[[A_cols, 128], [1, 511]],
                                offset=r * 128 * A_cols,
                                scalar_offset=bm_off_s, indirect_dim=0,
                            ))
                    own_k0 = nl.ndarray((128, BK), dtype=nl.uint32, buffer=nl.sbuf)
                    own_k1 = nl.ndarray((128, BK), dtype=nl.uint32, buffer=nl.sbuf)
                    nisa.dma_copy(dst=own_k0, src=own_rel_u32.ap(pattern=[[0, 128], [1, BK]], offset=k_off0))
                    nisa.dma_copy(dst=own_k1, src=own_rel_u32.ap(pattern=[[0, 128], [1, BK]], offset=k_off1))

                    K_T0 = nl.ndarray((128, n_d128, BK), dtype=nl.float8_e5m2, buffer=nl.sbuf)
                    V_0 = nl.ndarray((128, nb_k, hd), dtype=nl.float8_e5m2, buffer=nl.sbuf)
                    K_T1 = nl.ndarray((128, n_d128, BK), dtype=nl.float8_e5m2, buffer=nl.sbuf)
                    V_1 = nl.ndarray((128, nb_k, hd), dtype=nl.float8_e5m2, buffer=nl.sbuf)
                    for k_idx_p, KT_dst, V_dst in ((k_idx0, K_T0, V_0), (k_idx1, K_T1, V_1)):
                        for kb in nl.affine_range(nb_k):
                            k_row = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                            nisa.dma_copy(dst=k_row, src=kr_full[k_idx_p + kb * 128:k_idx_p + (kb + 1) * 128, :])
                            for dt in nl.affine_range(n_d128):
                                tp = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                                nisa.nc_transpose(dst=tp, data=k_row[0:128, dt * 128:(dt + 1) * 128])
                                nisa.tensor_copy(dst=KT_dst[0:128, dt, kb * 128:(kb + 1) * 128], src=tp, engine=nisa.scalar_engine)
                            v_bf = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                            nisa.dma_copy(dst=v_bf, src=v_full[k_idx_p + kb * 128:k_idx_p + (kb + 1) * 128, :])
                            nisa.tensor_copy(dst=V_dst[0:128, kb, 0:hd], src=v_bf, engine=nisa.scalar_engine)

                    for r in range(R):
                        s_p0 = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.psum)
                        s_p1 = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.psum)
                        nisa.nc_matmul(dst=s_p0, stationary=Q_T[0:128, r, 0:2, 0:128],
                                       moving=K_T0[0:128, 0:2, 0:BK], perf_mode=_MPM.double_row)
                        nisa.nc_matmul(dst=s_p1, stationary=Q_T[0:128, r, 0:2, 0:128],
                                       moving=K_T1[0:128, 0:2, 0:BK], perf_mode=_MPM.double_row)
                        bias0 = nl.ndarray((128, BK), dtype=bm_dt, buffer=nl.sbuf)
                        bias1 = nl.ndarray((128, BK), dtype=bm_dt, buffer=nl.sbuf)
                        nisa.nc_n_gather(dst=bias0, data=BM_k[0:128, r, 0:512], indices=own_k0)
                        nisa.nc_n_gather(dst=bias1, data=BM_k1[0:128, r, 0:512], indices=own_k1)
                        s_all0 = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
                        s_all1 = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_tensor(dst=s_all0, data1=s_p0, data2=bias0, op=nl.add)
                        nisa.tensor_tensor(dst=s_all1, data1=s_p1, data2=bias1, op=nl.add)
                        mc0 = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                        mc1 = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_reduce(dst=mc0, op=nl.maximum, data=s_all0, axis=1)
                        nisa.tensor_reduce(dst=mc1, op=nl.maximum, data=s_all1, axis=1)
                        mc = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_tensor(dst=mc, data1=mc0, data2=mc1, op=nl.maximum)

                        m_new = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_tensor(dst=m_new, data1=m_acc[0:128, r:r + 1], data2=mc, op=nl.maximum)
                        neg_m_new = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_scalar(dst=neg_m_new, data=m_new, op0=nl.multiply, operand0=-1.0)
                        a_old = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.activation(dst=a_old, op=nl.exp, data=m_acc[0:128, r:r + 1], bias=neg_m_new)
                        nisa.tensor_copy(dst=m_acc[0:128, r:r + 1], src=m_new, engine=nisa.scalar_engine)
                        neg_m_e = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_scalar(dst=neg_m_e, data=neg_m_new, op0=nl.add, operand0=2.772588722239781)

                        e_s0 = nl.ndarray((128, BK), dtype=nl.bfloat16, buffer=nl.sbuf)
                        e_s1 = nl.ndarray((128, BK), dtype=nl.bfloat16, buffer=nl.sbuf)
                        sc0 = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                        sc1 = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.activation_reduce(dst=e_s0, op=nl.exp, data=s_all0, bias=neg_m_e,
                                               reduce_op=nl.add, reduce_res=sc0)
                        nisa.activation_reduce(dst=e_s1, op=nl.exp, data=s_all1, bias=neg_m_e,
                                               reduce_op=nl.add, reduce_res=sc1)
                        sc_l = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_tensor(dst=sc_l, data1=sc0, data2=sc1, op=nl.add)
                        nisa.tensor_scalar(dst=l_acc[0:128, r:r + 1], data=l_acc[0:128, r:r + 1],
                                           op0=nl.multiply, operand0=a_old, op1=nl.add, operand1=sc_l)
                        nisa.tensor_scalar(dst=l_far[0:128, r:r + 1], data=l_far[0:128, r:r + 1],
                                           op0=nl.multiply, operand0=a_old, op1=nl.add, operand1=sc_l)

                        o_p = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.psum)
                        for e_cur, V_cur in ((e_s0, V_0), (e_s1, V_1)):
                            e_T = nl.ndarray((128, 4, 128), dtype=nl.float8_e5m2, buffer=nl.sbuf)
                            for kb_i in nl.affine_range(4):
                                tp = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                                nisa.nc_transpose(dst=tp, data=e_cur[0:128, kb_i * 128:(kb_i + 1) * 128])
                                nisa.tensor_copy(dst=e_T[0:128, kb_i, 0:128], src=tp, engine=nisa.scalar_engine)
                            nisa.nc_matmul(dst=o_p, stationary=e_T[0:128, 0:2, 0:128],
                                           moving=V_cur[0:128, 0:2, 0:hd], perf_mode=_MPM.double_row)
                            nisa.nc_matmul(dst=o_p, stationary=e_T[0:128, 2:4, 0:128],
                                           moving=V_cur[0:128, 2:4, 0:hd], perf_mode=_MPM.double_row)
                        nisa.scalar_tensor_tensor(dst=o_acc[0:128, r, 0:hd], data=o_acc[0:128, r, 0:hd],
                                                  op0=nl.multiply, operand0=a_old, op1=nl.add, operand1=o_p)

            for ki in range(n_pf_pairs * 2, nk_cur):
                k_off = ki * BK
                k_idx = k_h_base + k_off
                blk_pure_win = (k_off > q_global_off + Q - 1 - W)

                if not blk_pure_win:
                    ab_1 = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
                    nisa.dma_copy(dst=ab_1, src=a_base_i32[:, ki:ki + 1])
                    bm_off_s = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=bm_off_s, data1=q_bm_sbuf, data2=ab_1, op=nl.add)
                    for r in range(R):
                        if k_off <= q_global_off + r * 128 + 127 - W:
                            nisa.dma_copy(dst=BM_k[0:128, r, 0:511], src=bm_blk_flat.ap(
                                pattern=[[A_cols, 128], [1, 511]],
                                offset=r * 128 * A_cols,
                                scalar_offset=bm_off_s, indirect_dim=0,
                            ))
                    own_k = nl.ndarray((128, BK), dtype=nl.uint32, buffer=nl.sbuf)
                    nisa.dma_copy(dst=own_k, src=own_rel_u32.ap(pattern=[[0, 128], [1, BK]], offset=k_off))
                    if is_ptr:
                        ok_k = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.dma_copy(dst=ok_k, src=ok_far_f32.ap(pattern=[[0, 128], [1, BK]], offset=k_off))

                K_T = nl.ndarray((128, n_d128, BK), dtype=nl.float8_e5m2 if use_f8 else nl.bfloat16, buffer=nl.sbuf)
                V_f32 = nl.ndarray((128, nb_k, hd), dtype=nl.float8_e5m2 if use_f8 else nl.float32, buffer=nl.sbuf)
                for kb in nl.affine_range(nb_k):
                    k_row = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.dma_copy(dst=k_row, src=kr_full[k_idx + kb * 128:k_idx + (kb + 1) * 128, :])
                    for dt in nl.affine_range(n_d128):
                        tp = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                        nisa.nc_transpose(dst=tp, data=k_row[0:128, dt * 128:(dt + 1) * 128])
                        nisa.tensor_copy(dst=K_T[0:128, dt, kb * 128:(kb + 1) * 128], src=tp, engine=nisa.scalar_engine)
                    v_bf = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.dma_copy(dst=v_bf, src=v_full[k_idx + kb * 128:k_idx + (kb + 1) * 128, :])
                    nisa.tensor_copy(dst=V_f32[0:128, kb, 0:hd], src=v_bf, engine=nisa.scalar_engine)

                for r in range(R):
                    q_min_r = q_global_off + r * 128
                    q_max_r = q_min_r + 127
                    if k_off > q_max_r:
                        continue
                    pure_far = (k_off + BK - 1 <= q_min_r - W)
                    pure_win = (k_off > q_max_r - W)
                    all_valid_win = pure_win and (k_off + BK - 1 <= q_min_r)
                    nb_sub = min(4, (q_max_r - k_off) // 128 + 1) if (k_off + BK - 1 > q_max_r) else 4
                    k_sub = nb_sub * 128

                    s_p = nl.ndarray((128, k_sub), dtype=nl.float32, buffer=nl.psum)
                    if use_f8:
                        nisa.nc_matmul(dst=s_p, stationary=Q_T[0:128, r, 0:2, 0:128],
                                       moving=K_T[0:128, 0:2, 0:k_sub], perf_mode=_MPM.double_row)
                    else:
                        for dt in nl.affine_range(n_d128):
                            nisa.nc_matmul(dst=s_p, stationary=Q_T[0:128, r, dt, 0:128], moving=K_T[0:128, dt, 0:k_sub])

                    if all_valid_win:
                        mc = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_reduce(dst=mc, op=nl.maximum, data=s_p, axis=1)
                        s_all = s_p
                    elif pure_win:
                        b_win_hi = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_scalar(dst=b_win_hi, data=row_iota, op0=nl.add, operand0=float(q_min_r - k_off))
                        s_all = nl.ndarray((128, k_sub), dtype=nl.float32, buffer=nl.sbuf)
                        mc = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.range_select(dst=s_all, on_true_tile=s_p,
                                          comp_op0=nl.greater_equal, comp_op1=nl.less_equal,
                                          bound0=zero_b, bound1=b_win_hi,
                                          reduce_res=mc, reduce_op=nl.maximum,
                                          range_start=0, on_false_value=-3.4028235e+38)
                    elif pure_far:
                        bias_r = nl.ndarray((128, BK), dtype=bm_dt, buffer=nl.sbuf)
                        nisa.nc_n_gather(dst=bias_r, data=BM_k[0:128, r, 0:512], indices=own_k)
                        s_all = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_tensor(dst=s_all, data1=s_p, data2=bias_r, op=nl.add)
                        mc = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_reduce(dst=mc, op=nl.maximum, data=s_all, axis=1)
                    else:
                        bias_r = nl.ndarray((128, k_sub), dtype=bm_dt, buffer=nl.sbuf)
                        nisa.nc_n_gather(dst=bias_r, data=BM_k[0:128, r, 0:512], indices=own_k[0:128, 0:k_sub])
                        s_wb = nl.ndarray((128, k_sub), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_tensor(dst=s_wb, data1=s_p, data2=bias_r, op=nl.add)

                        b_win_hi = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_scalar(dst=b_win_hi, data=row_iota, op0=nl.add, operand0=float(q_min_r - k_off))
                        b_far_hi = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_scalar(dst=b_far_hi, data=b_win_hi, op0=nl.subtract, operand0=float(W))

                        s_far = nl.ndarray((128, k_sub), dtype=nl.float32, buffer=nl.sbuf)
                        mc_far = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.range_select(dst=s_far, on_true_tile=s_wb,
                                          comp_op0=nl.greater_equal, comp_op1=nl.less_equal,
                                          bound0=zero_b, bound1=b_far_hi,
                                          reduce_res=mc_far, reduce_op=nl.maximum,
                                          range_start=0, on_false_value=-3.4028235e+38)

                        s_win = nl.ndarray((128, k_sub), dtype=nl.float32, buffer=nl.sbuf)
                        mc_win = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.range_select(dst=s_win, on_true_tile=s_p,
                                          comp_op0=nl.greater, comp_op1=nl.less_equal,
                                          bound0=b_far_hi, bound1=b_win_hi,
                                          reduce_res=mc_win, reduce_op=nl.maximum,
                                          range_start=0, on_false_value=-3.4028235e+38)

                        s_all = nl.ndarray((128, k_sub), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_tensor(dst=s_all, data1=s_far, data2=s_win, op=nl.maximum)
                        mc = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_tensor(dst=mc, data1=mc_far, data2=mc_win, op=nl.maximum)

                    m_new = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=m_new, data1=m_acc[0:128, r:r + 1], data2=mc, op=nl.maximum)
                    neg_m_new = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=neg_m_new, data=m_new, op0=nl.multiply, operand0=-1.0)
                    a_old = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation(dst=a_old, op=nl.exp, data=m_acc[0:128, r:r + 1], bias=neg_m_new)
                    nisa.tensor_copy(dst=m_acc[0:128, r:r + 1], src=m_new, engine=nisa.scalar_engine)

                    e_dt = nl.bfloat16 if (use_f8 and (not is_ptr) and (pure_far or pure_win)) else nl.float32
                    e_s = nl.ndarray((128, k_sub), dtype=e_dt, buffer=nl.sbuf)
                    sc_l = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    if use_f8:
                        neg_m_e = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_scalar(dst=neg_m_e, data=neg_m_new, op0=nl.add, operand0=2.772588722239781)
                        nisa.activation_reduce(dst=e_s, op=nl.exp, data=s_all, bias=neg_m_e,
                                               reduce_op=nl.add, reduce_res=sc_l)
                    else:
                        nisa.activation_reduce(dst=e_s, op=nl.exp, data=s_all, bias=neg_m_new,
                                               reduce_op=nl.add, reduce_res=sc_l)
                    nisa.tensor_scalar(dst=l_acc[0:128, r:r + 1], data=l_acc[0:128, r:r + 1],
                                       op0=nl.multiply, operand0=a_old, op1=nl.add, operand1=sc_l)

                    if pure_win:
                        if has_far_blk:
                            nisa.tensor_tensor(dst=l_far[0:128, r:r + 1], data1=l_far[0:128, r:r + 1],
                                               data2=a_old, op=nl.multiply)
                            if is_ptr:
                                nisa.tensor_tensor(dst=mf_acc[0:128, r:r + 1], data1=mf_acc[0:128, r:r + 1],
                                                   data2=a_old, op=nl.multiply)
                    elif pure_far:
                        nisa.tensor_scalar(dst=l_far[0:128, r:r + 1], data=l_far[0:128, r:r + 1],
                                           op0=nl.multiply, operand0=a_old, op1=nl.add, operand1=sc_l)
                        if is_ptr:
                            e_ok = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
                            nisa.tensor_tensor(dst=e_ok, data1=e_s, data2=ok_k, op=nl.multiply)
                            blk_m = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                            nisa.tensor_reduce(dst=blk_m, op=nl.maximum, data=e_ok, axis=1)
                            eq_b = nl.ndarray((128, BK), dtype=nl.uint8, buffer=nl.sbuf)
                            nisa.tensor_scalar(dst=eq_b, data=e_ok, op0=nl.equal, operand0=blk_m)
                            ic_b = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
                            nisa.memset(dst=ic_b, value=0.0)
                            nisa.tensor_copy_predicated(dst=ic_b, src=col_iota_p1, predicate=eq_b)
                            k_loc = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                            nisa.tensor_reduce(dst=k_loc, op=nl.maximum, data=ic_b, axis=1)
                            j_cand = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                            nisa.tensor_scalar(dst=j_cand, data=k_loc, op0=nl.add, operand0=float(k_off - 1))
                            mf_prev = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                            nisa.tensor_tensor(dst=mf_prev, data1=mf_acc[0:128, r:r + 1], data2=a_old, op=nl.multiply)
                            take = nl.ndarray((128, 1), dtype=nl.uint8, buffer=nl.sbuf)
                            nisa.tensor_tensor(dst=take, data1=blk_m, data2=mf_prev, op=nl.greater_equal)
                            pos_m = nl.ndarray((128, 1), dtype=nl.uint8, buffer=nl.sbuf)
                            nisa.tensor_scalar(dst=pos_m, data=blk_m, op0=nl.greater, operand0=0.0)
                            nisa.tensor_tensor(dst=take, data1=take, data2=pos_m, op=nl.bitwise_and)
                            nisa.tensor_copy(dst=mf_acc[0:128, r:r + 1], src=mf_prev, engine=nisa.scalar_engine)
                            nisa.tensor_copy_predicated(dst=mf_acc[0:128, r:r + 1], src=blk_m, predicate=take)
                            nisa.tensor_copy_predicated(dst=jf_acc[0:128, r:r + 1], src=j_cand, predicate=take)
                    else:
                        e_far = nl.ndarray((128, k_sub), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.range_select(dst=e_far, on_true_tile=e_s,
                                          comp_op0=nl.greater_equal, comp_op1=nl.less_equal,
                                          bound0=zero_b, bound1=b_far_hi,
                                          range_start=0, on_false_value=-3.4028235e+38)
                        nisa.activation(dst=e_far, op=nl.relu, data=e_far)
                        sc_far = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_reduce(dst=sc_far, op=nl.add, data=e_far, axis=1)
                        nisa.tensor_scalar(dst=l_far[0:128, r:r + 1], data=l_far[0:128, r:r + 1],
                                           op0=nl.multiply, operand0=a_old, op1=nl.add, operand1=sc_far)
                        if is_ptr:
                            e_ok = nl.ndarray((128, k_sub), dtype=nl.float32, buffer=nl.sbuf)
                            nisa.tensor_tensor(dst=e_ok, data1=e_far, data2=ok_k[0:128, 0:k_sub], op=nl.multiply)
                            blk_m = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                            nisa.tensor_reduce(dst=blk_m, op=nl.maximum, data=e_ok, axis=1)
                            eq_b = nl.ndarray((128, k_sub), dtype=nl.uint8, buffer=nl.sbuf)
                            nisa.tensor_scalar(dst=eq_b, data=e_ok, op0=nl.equal, operand0=blk_m)
                            ic_b = nl.ndarray((128, k_sub), dtype=nl.float32, buffer=nl.sbuf)
                            nisa.memset(dst=ic_b, value=0.0)
                            nisa.tensor_copy_predicated(dst=ic_b, src=col_iota_p1[0:128, 0:k_sub], predicate=eq_b)
                            k_loc = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                            nisa.tensor_reduce(dst=k_loc, op=nl.maximum, data=ic_b, axis=1)
                            j_cand = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                            nisa.tensor_scalar(dst=j_cand, data=k_loc, op0=nl.add, operand0=float(k_off - 1))
                            mf_prev = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                            nisa.tensor_tensor(dst=mf_prev, data1=mf_acc[0:128, r:r + 1], data2=a_old, op=nl.multiply)
                            take = nl.ndarray((128, 1), dtype=nl.uint8, buffer=nl.sbuf)
                            nisa.tensor_tensor(dst=take, data1=blk_m, data2=mf_prev, op=nl.greater_equal)
                            pos_m = nl.ndarray((128, 1), dtype=nl.uint8, buffer=nl.sbuf)
                            nisa.tensor_scalar(dst=pos_m, data=blk_m, op0=nl.greater, operand0=0.0)
                            nisa.tensor_tensor(dst=take, data1=take, data2=pos_m, op=nl.bitwise_and)
                            nisa.tensor_copy(dst=mf_acc[0:128, r:r + 1], src=mf_prev, engine=nisa.scalar_engine)
                            nisa.tensor_copy_predicated(dst=mf_acc[0:128, r:r + 1], src=blk_m, predicate=take)
                            nisa.tensor_copy_predicated(dst=jf_acc[0:128, r:r + 1], src=j_cand, predicate=take)

                    if use_f8:
                        e_T = nl.ndarray((128, nb_sub, 128), dtype=nl.float8_e5m2, buffer=nl.sbuf)
                        for kb_i in nl.affine_range(nb_sub):
                            tp = nl.ndarray((128, 128), dtype=e_dt, buffer=nl.psum)
                            nisa.nc_transpose(dst=tp, data=e_s[0:128, kb_i * 128:(kb_i + 1) * 128])
                            nisa.tensor_copy(dst=e_T[0:128, kb_i, 0:128], src=tp, engine=nisa.scalar_engine)
                        o_p = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.psum)
                        kb_i = 0
                        while kb_i + 2 <= nb_sub:
                            nisa.nc_matmul(dst=o_p, stationary=e_T[0:128, kb_i:kb_i + 2, 0:128],
                                           moving=V_f32[0:128, kb_i:kb_i + 2, 0:hd], perf_mode=_MPM.double_row)
                            kb_i += 2
                        if kb_i < nb_sub:
                            nisa.nc_matmul(dst=o_p, stationary=e_T[0:128, kb_i, 0:128], moving=V_f32[0:128, kb_i, 0:hd])
                    else:
                        e_T = nl.ndarray((128, nb_sub, 128), dtype=nl.float32, buffer=nl.sbuf)
                        for kb_i in nl.affine_range(nb_sub):
                            tp = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.psum)
                            nisa.nc_transpose(dst=tp, data=e_s[0:128, kb_i * 128:(kb_i + 1) * 128])
                            nisa.tensor_copy(dst=e_T[0:128, kb_i, 0:128], src=tp, engine=nisa.scalar_engine)
                        o_p = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.psum)
                        for kb_i in nl.affine_range(nb_sub):
                            nisa.nc_matmul(dst=o_p, stationary=e_T[0:128, kb_i, 0:128], moving=V_f32[0:128, kb_i, 0:hd])
                    nisa.scalar_tensor_tensor(dst=o_acc[0:128, r, 0:hd], data=o_acc[0:128, r, 0:hd],
                                              op0=nl.multiply, operand0=a_old, op1=nl.add, operand1=o_p)

            fm_all = nl.ndarray((128, R), dtype=nl.float32, buffer=nl.sbuf)
            if is_ptr:
                pf_all = nl.ndarray((128, R), dtype=nl.float32, buffer=nl.sbuf)
                jf_all = nl.ndarray((128, R), dtype=nl.float32, buffer=nl.sbuf)
            for r in nl.affine_range(R):
                inv_l = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.reciprocal(dst=inv_l, data=l_acc[0:128, r:r + 1])
                ob = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.activation(dst=ob, op=nl.copy, data=o_acc[0:128, r, 0:hd], scale=inv_l)
                nisa.dma_copy(dst=o_bf16[q_h_base + r * 128:q_h_base + (r + 1) * 128, :], src=ob)
                if save_ml:
                    nisa.dma_copy(dst=m_out[q_h_base + r * 128:q_h_base + (r + 1) * 128, :], src=m_acc[0:128, r:r + 1])
                    if use_f8:
                        il_r = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_scalar(dst=il_r, data=inv_l, op0=nl.multiply, operand0=16.0)
                        nisa.dma_copy(dst=il_out[q_h_base + r * 128:q_h_base + (r + 1) * 128, :], src=il_r)
                    else:
                        nisa.dma_copy(dst=il_out[q_h_base + r * 128:q_h_base + (r + 1) * 128, :], src=inv_l)
                nisa.tensor_tensor(dst=fm_all[0:128, r:r + 1], data1=l_far[0:128, r:r + 1], data2=inv_l, op=nl.multiply)
                if is_ptr:
                    val_m = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=val_m, data=mf_acc[0:128, r:r + 1], op0=nl.greater, operand0=0.0)
                    pf_r = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=pf_r, data1=mf_acc[0:128, r:r + 1], data2=inv_l, op=nl.multiply)
                    nisa.tensor_tensor(dst=pf_all[0:128, r:r + 1], data1=pf_r, data2=val_m, op=nl.multiply)
                    nisa.tensor_tensor(dst=jf_all[0:128, r:r + 1], data1=jf_acc[0:128, r:r + 1], data2=val_m, op=nl.multiply)

            nisa.dma_copy(dst=far_m_out[h_idx * 128:(h_idx + 1) * 128, 0:R], src=fm_all)
            if is_ptr:
                nisa.dma_copy(dst=p_far_out[my_ptr_slot * 128:(my_ptr_slot + 1) * 128, 0:R], src=pf_all)
                nisa.dma_copy(dst=j_far_out[my_ptr_slot * 128:(my_ptr_slot + 1) * 128, 0:R], src=jf_all)

        if has_ptr:
            for h_i in my_non_ptr:
                run_one_head(h_i, False)
            run_one_head(my_ptr_h, True)
        else:
            H_loc = H // n_prgs
            h_off = prg_id * H_loc
            has_far_all = (q_global_off + Q - 1 >= W)
            q_bm_loop = None
            if has_far_all:
                q_bm_loop = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
                nisa.memset(dst=q_bm_loop, value=h_off * Q * A_cols)
            for lh in nl.sequential_range(H_loc):
                run_one_head(h_off + lh, False, q_bm_sbuf_in=q_bm_loop)
                if has_far_all:
                    nisa.tensor_scalar(dst=q_bm_loop, data=q_bm_loop, op0=nl.add, operand0=Q * A_cols)
            z_pr = nl.ndarray((128, R), dtype=nl.float32, buffer=nl.sbuf)
            nisa.memset(dst=z_pr, value=0.0)
            nisa.dma_copy(dst=p_far_out[my_ptr_slot * 128:(my_ptr_slot + 1) * 128, 0:R], src=z_pr)
            nisa.dma_copy(dst=j_far_out[my_ptr_slot * 128:(my_ptr_slot + 1) * 128, 0:R], src=z_pr)
        if save_ml:
            return o_bf16, far_m_out, p_far_out, j_far_out, m_out, il_out
        return o_bf16, far_m_out, p_far_out, j_far_out

    @nki_serial.serial
    @nki.jit
    def nki_rope_route_blk(
        q0_blk, kl_la, nx_f32, doc_a_f32, doc_q_f32,
        H: int, Q: int, A: int, A_eff: int, L: int, K: int, q_global_off: int,
        use_rgrad: int, rgrad_scale: float, use_docs: int, q_scale: float, fp8: int = 0,
    ):
        """LNC=2 злита маршрутизація RoPE для 1 блока запитів Q (fp8=1: FP8 e5m2 double_row Q0@KL^T 2x PE!)."""
        HQ, hd = q0_blk.shape
        n_prgs = nl.num_programs(0)
        prg_id = nl.program_id(0)
        H_loc = H // n_prgs
        h_off = prg_id * H_loc
        n_d128 = hd // 128
        R = 4
        NQ_512 = Q // 512
        AC = A_eff // 512
        use_f8 = bool(fp8 and hd == 256)
        _MPM = nisa.matmul_perf_mode

        bm_out_dt = nl.bfloat16 if use_f8 else nl.float32
        bm_out = nl.ndarray((HQ, A), dtype=bm_out_dt, buffer=nl.shared_hbm)
        row_iota = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.iota(dst=row_iota, pattern=[[1, 1]], offset=0, channel_multiplier=1)

        nx_s = nl.ndarray((128, A_eff), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=nx_s, src=nx_f32.ap(pattern=[[0, 128], [1, A_eff]], offset=0))
        if use_docs:
            da_s = nl.ndarray((128, A_eff), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=da_s, src=doc_a_f32.ap(pattern=[[0, 128], [1, A_eff]], offset=0))
        if use_rgrad == 0:
            zero_a = nl.ndarray((128, A_eff), dtype=nl.float32, buffer=nl.sbuf)
            nisa.memset(dst=zero_a, value=0.0)
        if A_eff < A:
            neg_pad = nl.ndarray((128, A - A_eff), dtype=bm_out_dt, buffer=nl.sbuf)
            nisa.memset(dst=neg_pad, value=-1e20)

        hoist_kl = (AC * L <= 32)
        hoist_mask = bool(use_f8 and NQ_512 * R * A_eff <= 32768)
        if hoist_mask:
            ok_m_all = nl.ndarray((128, NQ_512, R, A_eff), dtype=nl.uint8, buffer=nl.sbuf)
            if use_docs:
                ok_doc_all = nl.ndarray((128, NQ_512, R, A_eff), dtype=nl.uint8, buffer=nl.sbuf)
            for qi_512 in range(NQ_512):
                q_loc = qi_512 * 512
                q_glob = q_global_off + q_loc
                for r in nl.affine_range(R):
                    qi_r = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=qi_r, data=row_iota, op0=nl.add, operand0=float(q_glob + r * 128))
                    nisa.tensor_scalar(dst=ok_m_all[0:128, qi_512, r, 0:A_eff], data=nx_s, op0=nl.less_equal, operand0=qi_r)
                    if use_docs:
                        dq_r = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.dma_copy(dst=dq_r, src=doc_q_f32[q_loc + r * 128:q_loc + (r + 1) * 128, :])
                        deq = nl.ndarray((128, A_eff), dtype=nl.uint8, buffer=nl.sbuf)
                        nisa.tensor_scalar(dst=deq, data=da_s, op0=nl.equal, operand0=dq_r)
                        nisa.tensor_tensor(dst=ok_doc_all[0:128, qi_512, r, 0:A_eff],
                                           data1=ok_m_all[0:128, qi_512, r, 0:A_eff], data2=deq, op=nl.bitwise_and)
        for lh in nl.sequential_range(H_loc):
            h_idx = h_off + lh
            q_h_base = h_idx * Q
            kl_h_base = h_idx * L * A

            if hoist_kl:
                KL_T_all = nl.ndarray((128, AC, L, n_d128, 512), dtype=nl.float8_e5m2 if use_f8 else nl.bfloat16, buffer=nl.sbuf)
                for ac in nl.affine_range(AC):
                    a0 = ac * 512
                    for l in nl.affine_range(L):
                        kl_base = kl_h_base + l * A + a0
                        for kb in nl.affine_range(4):
                            k_row = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                            nisa.dma_copy(dst=k_row, src=kl_la[kl_base + kb * 128:kl_base + (kb + 1) * 128, :])
                            for dt in nl.affine_range(n_d128):
                                tp = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                                nisa.nc_transpose(dst=tp, data=k_row[0:128, dt * 128:(dt + 1) * 128])
                                nisa.tensor_copy(dst=KL_T_all[0:128, ac, l, dt, kb * 128:(kb + 1) * 128], src=tp, engine=nisa.scalar_engine)

            for qi_512 in (range(NQ_512) if hoist_mask else nl.sequential_range(NQ_512)):
                q_loc = qi_512 * 512
                q_idx = q_h_base + q_loc
                q_glob = q_global_off + q_loc

                Q0_T = nl.ndarray((128, R, n_d128, 128), dtype=nl.float8_e5m2 if use_f8 else nl.bfloat16, buffer=nl.sbuf)
                for r in nl.affine_range(R):
                    q_row = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.dma_copy(dst=q_row, src=q0_blk[q_idx + r * 128:q_idx + (r + 1) * 128, :])
                    for dt in nl.affine_range(n_d128):
                        tp = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                        nisa.nc_transpose(dst=tp, data=q_row[0:128, dt * 128:(dt + 1) * 128])
                        if q_scale == 1.0:
                            nisa.tensor_copy(dst=Q0_T[0:128, r, dt, 0:128], src=tp, engine=nisa.scalar_engine)
                        else:
                            nisa.activation(dst=Q0_T[0:128, r, dt, 0:128], op=nl.copy, data=tp, scale=q_scale)

                s_a = nl.ndarray((128, R, A_eff), dtype=nl.float32, buffer=nl.sbuf)
                # Exact causal bound: nx[a] >= a + 1 -> anchors a >= q_glob + 512 are 100% masked out (bit-exact!)
                ac_run = min(AC, (q_glob + 512) // 512) if (hoist_mask and q_glob < A_eff) else AC
                for ac in range(ac_run):
                    a0 = ac * 512
                    for l in range(L):
                        if not hoist_kl:
                            kl_base = kl_h_base + l * A + a0
                            KL_T = nl.ndarray((128, n_d128, 512), dtype=nl.float8_e5m2 if use_f8 else nl.bfloat16, buffer=nl.sbuf)
                            for kb in nl.affine_range(4):
                                k_row = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                                nisa.dma_copy(dst=k_row, src=kl_la[kl_base + kb * 128:kl_base + (kb + 1) * 128, :])
                                for dt in nl.affine_range(n_d128):
                                    tp = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                                    nisa.nc_transpose(dst=tp, data=k_row[0:128, dt * 128:(dt + 1) * 128])
                                    nisa.tensor_copy(dst=KL_T[0:128, dt, kb * 128:(kb + 1) * 128], src=tp, engine=nisa.scalar_engine)
                        for r in nl.affine_range(R):
                            s_p = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.psum)
                            if use_f8:
                                kl_mv2 = KL_T_all[0:128, ac, l, 0:2, 0:512] if hoist_kl else KL_T[0:128, 0:2, 0:512]
                                nisa.nc_matmul(dst=s_p, stationary=Q0_T[0:128, r, 0:2, 0:128],
                                               moving=kl_mv2, perf_mode=_MPM.double_row)
                            else:
                                for dt in nl.affine_range(n_d128):
                                    kl_mv = KL_T_all[0:128, ac, l, dt, 0:512] if hoist_kl else KL_T[0:128, dt, 0:512]
                                    nisa.nc_matmul(dst=s_p, stationary=Q0_T[0:128, r, dt, 0:128], moving=kl_mv)
                            if l == 0:
                                nisa.tensor_copy(dst=s_a[0:128, r, a0:a0 + 512], src=s_p, engine=nisa.scalar_engine)
                            else:
                                nisa.tensor_tensor(dst=s_a[0:128, r, a0:a0 + 512],
                                                   data1=s_a[0:128, r, a0:a0 + 512], data2=s_p, op=nl.maximum)
                if ac_run < AC:
                    for r in nl.affine_range(R):
                        nisa.memset(dst=s_a[0:128, r, ac_run * 512:A_eff], value=-1e20)

                for r in nl.affine_range(R):
                    if hoist_mask:
                        nisa.tensor_copy_predicated(dst=s_a[0:128, r, 0:A_eff], src=-1e20,
                                                    predicate=ok_m_all[0:128, qi_512, r, 0:A_eff], reverse_pred=True)
                        sa_r = s_a[0:128, r, 0:A_eff]
                    else:
                        sa_r = nl.ndarray((128, A_eff), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.memset(dst=sa_r, value=-1e20)
                        qi_r = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_scalar(dst=qi_r, data=row_iota, op0=nl.add, operand0=float(q_glob + r * 128))
                        ok_m = nl.ndarray((128, A_eff), dtype=nl.uint8, buffer=nl.sbuf)
                        nisa.tensor_scalar(dst=ok_m, data=nx_s, op0=nl.less_equal, operand0=qi_r)
                        nisa.tensor_copy_predicated(dst=sa_r, src=s_a[0:128, r, 0:A_eff], predicate=ok_m)

                    top1 = nl.ndarray((128, 8), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.max8(dst=top1, src=sa_r)
                    if K <= 8:
                        thr = top1[0:128, K - 1:K]
                    else:
                        lt8 = nl.ndarray((128, A_eff), dtype=nl.uint8, buffer=nl.sbuf)
                        nisa.tensor_scalar(dst=lt8, data=sa_r, op0=nl.less, operand0=top1[0:128, 7:8])
                        sa_rem = nl.ndarray((128, A_eff), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.memset(dst=sa_rem, value=-1e20)
                        nisa.tensor_copy_predicated(dst=sa_rem, src=sa_r, predicate=lt8)
                        top2 = nl.ndarray((128, 8), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.max8(dst=top2, src=sa_rem)
                        thr = top2[0:128, (K - 8) - 1:(K - 8)]

                    ge_t = nl.ndarray((128, A_eff), dtype=nl.uint8, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=ge_t, data=sa_r, op0=nl.greater_equal, operand0=thr)
                    sel = nl.ndarray((128, A_eff), dtype=nl.uint8, buffer=nl.sbuf)
                    if hoist_mask:
                        nisa.tensor_tensor(dst=sel, data1=ge_t,
                                           data2=(ok_doc_all if use_docs else ok_m_all)[0:128, qi_512, r, 0:A_eff],
                                           op=nl.bitwise_and)
                    else:
                        nisa.tensor_tensor(dst=sel, data1=ge_t, data2=ok_m, op=nl.bitwise_and)
                        if use_docs:
                            dq_r = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                            nisa.dma_copy(dst=dq_r, src=doc_q_f32[q_loc + r * 128:q_loc + (r + 1) * 128, :])
                            deq = nl.ndarray((128, A_eff), dtype=nl.uint8, buffer=nl.sbuf)
                            nisa.tensor_scalar(dst=deq, data=da_s, op0=nl.equal, operand0=dq_r)
                            nisa.tensor_tensor(dst=sel, data1=sel, data2=deq, op=nl.bitwise_and)

                    if hoist_mask and use_rgrad != 0 and rgrad_scale == 1.0:
                        nisa.tensor_copy_predicated(dst=sa_r, src=-1e20, predicate=sel, reverse_pred=True)
                        bm_r = sa_r
                    else:
                        bm_r = nl.ndarray((128, A_eff), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.memset(dst=bm_r, value=-1e20)
                        if use_rgrad == 0:
                            nisa.tensor_copy_predicated(dst=bm_r, src=zero_a, predicate=sel)
                        elif rgrad_scale == 1.0:
                            nisa.tensor_copy_predicated(dst=bm_r, src=sa_r, predicate=sel)
                        else:
                            val_r = nl.ndarray((128, A_eff), dtype=nl.float32, buffer=nl.sbuf)
                            nisa.activation(dst=val_r, op=nl.copy, data=sa_r, scale=rgrad_scale)
                            nisa.tensor_copy_predicated(dst=bm_r, src=val_r, predicate=sel)

                    if use_f8:
                        bm_b = nl.ndarray((128, A_eff), dtype=nl.bfloat16, buffer=nl.sbuf)
                        nisa.tensor_copy(dst=bm_b, src=bm_r, engine=nisa.scalar_engine)
                        nisa.dma_copy(dst=bm_out[q_idx + r * 128:q_idx + (r + 1) * 128, 0:A_eff], src=bm_b)
                    else:
                        nisa.dma_copy(dst=bm_out[q_idx + r * 128:q_idx + (r + 1) * 128, 0:A_eff], src=bm_r)
                    if A_eff < A:
                        nisa.dma_copy(dst=bm_out[q_idx + r * 128:q_idx + (r + 1) * 128, A_eff:A], src=neg_pad)

        return bm_out

    @nki_serial.serial
    @nki.jit
    def nki_linear_tshard_e5m2(
        x_bf, w_nk_bf, aux_bf,
        has_norm: int, do_relu2: int, has_res: int,
    ):
        """LNC=2 T-шардоване SBUF-резидентне double_row FP8 (nl.float8_e5m2) лінійне ядро стовбура:
        опційно злите з RMSNorm (has_norm=1), ReLU² (do_relu2=1) або +residual (has_res=1).
        BN=512 завжди; вага W_s (6.5–19.6 МБ e5m2) 100% резидентна в SBUF без розливів і без w.T у XLA."""
        T, K = x_bf.shape
        N, _ = w_nk_bf.shape
        n_prgs = nl.num_programs(0)
        prg_id = nl.program_id(0)
        T_loc = T // n_prgs
        t_off = prg_id * T_loc
        NT_loc = T_loc // 128
        BN = 512
        NB = N // BN
        NK = K // 256
        inv_K = 1.0 / float(K)
        eps = 1.1920929e-07

        out = nl.ndarray((T, N), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        if has_norm:
            nw_s = nl.ndarray((128, K), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=nw_s, src=aux_bf.ap(pattern=[[0, 128], [1, K]], offset=0))

        W_s = nl.ndarray((128, NB, NK, 2, BN), dtype=nl.float8_e5m2, buffer=nl.sbuf)
        for nb in nl.affine_range(NB):
            for rb in nl.affine_range(4):
                row0 = nb * BN + rb * 128
                wr = nl.ndarray((128, K), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=wr, src=w_nk_bf[row0:row0 + 128, :])
                for ki in nl.affine_range(NK):
                    tp0 = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                    tp1 = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                    nisa.nc_transpose(dst=tp0, data=wr[0:128, ki * 256:ki * 256 + 128])
                    nisa.nc_transpose(dst=tp1, data=wr[0:128, ki * 256 + 128:(ki + 1) * 256])
                    nisa.tensor_copy(dst=W_s[0:128, nb, ki, 0, rb * 128:(rb + 1) * 128], src=tp0, engine=nisa.scalar_engine)
                    nisa.tensor_copy(dst=W_s[0:128, nb, ki, 1, rb * 128:(rb + 1) * 128], src=tp1, engine=nisa.scalar_engine)

        for ti in nl.sequential_range(NT_loc):
            t0 = t_off + ti * 128
            xr = nl.ndarray((128, K), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.dma_copy(dst=xr, src=x_bf[t0:t0 + 128, :])
            if has_norm:
                xf = nl.ndarray((128, K), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=xf, src=xr, engine=nisa.scalar_engine)
                sq = nl.ndarray((128, K), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=sq, data1=xf, data2=xf, op=nl.multiply)
                ms = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_reduce(dst=ms, op=nl.add, data=sq, axis=1)
                nisa.tensor_scalar(dst=ms, data=ms, op0=nl.multiply, operand0=inv_K, op1=nl.add, operand1=eps)
                rsq = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=rsq, op=nl.rsqrt, data=ms)
                xn = nl.ndarray((128, K), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=xn, op=nl.copy, data=xf, scale=rsq)
                x_in = nl.ndarray((128, K), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=x_in, data1=xn, data2=nw_s, op=nl.multiply)
            else:
                x_in = xr

            X_T = nl.ndarray((128, NK, 2, 128), dtype=nl.float8_e5m2, buffer=nl.sbuf)
            for ki in nl.affine_range(NK):
                tp0 = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                tp1 = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                nisa.nc_transpose(dst=tp0, data=x_in[0:128, ki * 256:ki * 256 + 128])
                nisa.nc_transpose(dst=tp1, data=x_in[0:128, ki * 256 + 128:(ki + 1) * 256])
                nisa.tensor_copy(dst=X_T[0:128, ki, 0, 0:128], src=tp0, engine=nisa.scalar_engine)
                nisa.tensor_copy(dst=X_T[0:128, ki, 1, 0:128], src=tp1, engine=nisa.scalar_engine)

            for nb in nl.affine_range(NB):
                acc = nl.ndarray((128, BN), dtype=nl.float32, buffer=nl.psum)
                for ki in nl.affine_range(NK):
                    nisa.nc_matmul(dst=acc, stationary=X_T[0:128, ki, 0:2, 0:128],
                                   moving=W_s[0:128, nb, ki, 0:2, 0:BN],
                                   perf_mode=nisa.matmul_perf_mode.double_row)
                ob = nl.ndarray((128, BN), dtype=nl.bfloat16, buffer=nl.sbuf)
                c0 = nb * BN
                if has_res:
                    rr = nl.ndarray((128, BN), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.dma_copy(dst=rr, src=aux_bf[t0:t0 + 128, c0:c0 + BN])
                    nisa.tensor_tensor(dst=ob, data1=acc, data2=rr, op=nl.add)
                else:
                    if do_relu2:
                        r_s = nl.ndarray((128, BN), dtype=nl.bfloat16, buffer=nl.sbuf)
                        nisa.activation(dst=r_s, op=nl.relu, data=acc)
                        nisa.tensor_tensor(dst=ob, data1=r_s, data2=r_s, op=nl.multiply)
                    else:
                        nisa.tensor_copy(dst=ob, src=acc, engine=nisa.scalar_engine)
                nisa.dma_copy(dst=out[t0:t0 + 128, c0:c0 + BN], src=ob)
        return out

    @nki_serial.serial
    @nki.jit
    def nki_qkv_rope_tshard_e5m2(
        x_bf, w_qkv_bf, nw_bf, cos_f32, sin_f32,
        H: int, hd: int, ret_unrot: int, scale_q: float,
    ):
        """LNC=2 T-шардоване double_row FP8 (e5m2) RMSNorm + QKV + злитий f32 RoPE + прямий запис у (H*T, hd).
        Прибирає XLA split, rope_half і 3× transpose (H,T,hd) на кожному блоці стовбура (0.000% додаткової втрати)."""
        T, K = x_bf.shape
        N, _ = w_qkv_bf.shape
        n_prgs = nl.num_programs(0)
        prg_id = nl.program_id(0)
        T_loc = T // n_prgs
        t_off = prg_id * T_loc
        NT_loc = T_loc // 128
        BN = 512
        NB = N // BN
        NK = K // 256
        NB_per_t = (H * hd) // BN
        hd2 = hd // 2
        inv_K = 1.0 / float(K)
        eps = 1.1920929e-07

        qr_out = nl.ndarray((H * T, hd), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        kr_out = nl.ndarray((H * T, hd), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        v_out = nl.ndarray((H * T, hd), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        if ret_unrot:
            qu_out = nl.ndarray((H * T, hd), dtype=nl.bfloat16, buffer=nl.shared_hbm)
            ku_out = nl.ndarray((H * T, hd), dtype=nl.bfloat16, buffer=nl.shared_hbm)

        nw_s = nl.ndarray((128, K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=nw_s, src=nw_bf.ap(pattern=[[0, 128], [1, K]], offset=0))

        W_s = nl.ndarray((128, NB, NK, 2, BN), dtype=nl.float8_e5m2, buffer=nl.sbuf)
        for nb in nl.affine_range(NB):
            for rb in nl.affine_range(4):
                row0 = nb * BN + rb * 128
                wr = nl.ndarray((128, K), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=wr, src=w_qkv_bf[row0:row0 + 128, :])
                for ki in nl.affine_range(NK):
                    tp0 = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                    tp1 = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                    nisa.nc_transpose(dst=tp0, data=wr[0:128, ki * 256:ki * 256 + 128])
                    nisa.nc_transpose(dst=tp1, data=wr[0:128, ki * 256 + 128:(ki + 1) * 256])
                    nisa.tensor_copy(dst=W_s[0:128, nb, ki, 0, rb * 128:(rb + 1) * 128], src=tp0, engine=nisa.scalar_engine)
                    nisa.tensor_copy(dst=W_s[0:128, nb, ki, 1, rb * 128:(rb + 1) * 128], src=tp1, engine=nisa.scalar_engine)

        for ti in nl.sequential_range(NT_loc):
            t0 = t_off + ti * 128
            xr = nl.ndarray((128, K), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.dma_copy(dst=xr, src=x_bf[t0:t0 + 128, :])
            xf = nl.ndarray((128, K), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=xf, src=xr, engine=nisa.scalar_engine)
            sq = nl.ndarray((128, K), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=sq, data1=xf, data2=xf, op=nl.multiply)
            ms = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=ms, op=nl.add, data=sq, axis=1)
            nisa.tensor_scalar(dst=ms, data=ms, op0=nl.multiply, operand0=inv_K, op1=nl.add, operand1=eps)
            rsq = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=rsq, op=nl.rsqrt, data=ms)
            xn = nl.ndarray((128, K), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=xn, op=nl.copy, data=xf, scale=rsq)
            x_in = nl.ndarray((128, K), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=x_in, data1=xn, data2=nw_s, op=nl.multiply)

            X_T = nl.ndarray((128, NK, 2, 128), dtype=nl.float8_e5m2, buffer=nl.sbuf)
            for ki in nl.affine_range(NK):
                tp0 = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                tp1 = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                nisa.nc_transpose(dst=tp0, data=x_in[0:128, ki * 256:ki * 256 + 128])
                nisa.nc_transpose(dst=tp1, data=x_in[0:128, ki * 256 + 128:(ki + 1) * 256])
                nisa.tensor_copy(dst=X_T[0:128, ki, 0, 0:128], src=tp0, engine=nisa.scalar_engine)
                nisa.tensor_copy(dst=X_T[0:128, ki, 1, 0:128], src=tp1, engine=nisa.scalar_engine)

            c_t = nl.ndarray((128, hd2), dtype=nl.float32, buffer=nl.sbuf)
            s_t = nl.ndarray((128, hd2), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=c_t, src=cos_f32[t0:t0 + 128, :])
            nisa.dma_copy(dst=s_t, src=sin_f32[t0:t0 + 128, :])

            for nb in range(NB):
                acc = nl.ndarray((128, BN), dtype=nl.float32, buffer=nl.psum)
                for ki in nl.affine_range(NK):
                    nisa.nc_matmul(dst=acc, stationary=X_T[0:128, ki, 0:2, 0:128],
                                   moving=W_s[0:128, nb, ki, 0:2, 0:BN],
                                   perf_mode=nisa.matmul_perf_mode.double_row)
                kind = nb // NB_per_t
                h0 = (nb % NB_per_t) * 2
                h1 = h0 + 1
                if kind == 2:
                    ob = nl.ndarray((128, BN), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=ob, src=acc, engine=nisa.scalar_engine)
                    nisa.dma_copy(dst=v_out[h0 * T + t0:h0 * T + t0 + 128, :], src=ob[0:128, 0:hd])
                    nisa.dma_copy(dst=v_out[h1 * T + t0:h1 * T + t0 + 128, :], src=ob[0:128, hd:BN])
                else:
                    af = nl.ndarray((128, BN), dtype=nl.float32, buffer=nl.sbuf)
                    if kind == 0 and scale_q != 1.0:
                        nisa.activation(dst=af, op=nl.copy, data=acc, scale=scale_q)
                    else:
                        nisa.tensor_copy(dst=af, src=acc, engine=nisa.scalar_engine)
                    if ret_unrot:
                        ub = nl.ndarray((128, BN), dtype=nl.bfloat16, buffer=nl.sbuf)
                        nisa.tensor_copy(dst=ub, src=af, engine=nisa.scalar_engine)
                        dst_u = qu_out if kind == 0 else ku_out
                        nisa.dma_copy(dst=dst_u[h0 * T + t0:h0 * T + t0 + 128, :], src=ub[0:128, 0:hd])
                        nisa.dma_copy(dst=dst_u[h1 * T + t0:h1 * T + t0 + 128, :], src=ub[0:128, hd:BN])
                    dst_r = qr_out if kind == 0 else kr_out
                    for hi in nl.affine_range(2):
                        ho = h0 + hi
                        c_off = hi * hd
                        x1 = af[0:128, c_off:c_off + hd2]
                        x2 = af[0:128, c_off + hd2:c_off + hd]
                        a1 = nl.ndarray((128, hd2), dtype=nl.float32, buffer=nl.sbuf)
                        b1 = nl.ndarray((128, hd2), dtype=nl.float32, buffer=nl.sbuf)
                        a2 = nl.ndarray((128, hd2), dtype=nl.float32, buffer=nl.sbuf)
                        b2 = nl.ndarray((128, hd2), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_tensor(dst=a1, data1=x1, data2=c_t, op=nl.multiply)
                        nisa.tensor_tensor(dst=b1, data1=x2, data2=s_t, op=nl.multiply)
                        nisa.tensor_tensor(dst=a2, data1=x1, data2=s_t, op=nl.multiply)
                        nisa.tensor_tensor(dst=b2, data1=x2, data2=c_t, op=nl.multiply)
                        rb = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                        nisa.tensor_tensor(dst=rb[0:128, 0:hd2], data1=a1, data2=b1, op=nl.subtract)
                        nisa.tensor_tensor(dst=rb[0:128, hd2:hd], data1=a2, data2=b2, op=nl.add)
                        nisa.dma_copy(dst=dst_r[ho * T + t0:ho * T + t0 + 128, :], src=rb)

        if ret_unrot:
            return qr_out, kr_out, qu_out, ku_out, v_out
        return qr_out, kr_out, v_out

    @nki_serial.serial
    @nki.jit
    def nki_o_res_ht_e5m2(a_ht_bf, w_o_bf, res_bf, H: int, T: int, hd: int):
        """LNC=2 T-шардоване double_row FP8 (e5m2) O-proj + residual напряму з розкладки (H*T, hd) без XLA transpose."""
        N, K = w_o_bf.shape
        n_prgs = nl.num_programs(0)
        prg_id = nl.program_id(0)
        T_loc = T // n_prgs
        t_off = prg_id * T_loc
        NT_loc = T_loc // 128
        BN = 512
        NB = N // BN
        NK = K // 256

        out = nl.ndarray((T, N), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        W_s = nl.ndarray((128, NB, NK, 2, BN), dtype=nl.float8_e5m2, buffer=nl.sbuf)
        for nb in nl.affine_range(NB):
            for rb in nl.affine_range(4):
                row0 = nb * BN + rb * 128
                wr = nl.ndarray((128, K), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=wr, src=w_o_bf[row0:row0 + 128, :])
                for ki in nl.affine_range(NK):
                    tp0 = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                    tp1 = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                    nisa.nc_transpose(dst=tp0, data=wr[0:128, ki * 256:ki * 256 + 128])
                    nisa.nc_transpose(dst=tp1, data=wr[0:128, ki * 256 + 128:(ki + 1) * 256])
                    nisa.tensor_copy(dst=W_s[0:128, nb, ki, 0, rb * 128:(rb + 1) * 128], src=tp0, engine=nisa.scalar_engine)
                    nisa.tensor_copy(dst=W_s[0:128, nb, ki, 1, rb * 128:(rb + 1) * 128], src=tp1, engine=nisa.scalar_engine)

        for ti in nl.sequential_range(NT_loc):
            t0 = t_off + ti * 128
            X_T = nl.ndarray((128, NK, 2, 128), dtype=nl.float8_e5m2, buffer=nl.sbuf)
            for ki in nl.affine_range(NK):
                ah = nl.ndarray((128, 256), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=ah, src=a_ht_bf[ki * T + t0:ki * T + t0 + 128, :])
                tp0 = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                tp1 = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                nisa.nc_transpose(dst=tp0, data=ah[0:128, 0:128])
                nisa.nc_transpose(dst=tp1, data=ah[0:128, 128:256])
                nisa.tensor_copy(dst=X_T[0:128, ki, 0, 0:128], src=tp0, engine=nisa.scalar_engine)
                nisa.tensor_copy(dst=X_T[0:128, ki, 1, 0:128], src=tp1, engine=nisa.scalar_engine)

            for nb in nl.affine_range(NB):
                acc = nl.ndarray((128, BN), dtype=nl.float32, buffer=nl.psum)
                for ki in nl.affine_range(NK):
                    nisa.nc_matmul(dst=acc, stationary=X_T[0:128, ki, 0:2, 0:128],
                                   moving=W_s[0:128, nb, ki, 0:2, 0:BN],
                                   perf_mode=nisa.matmul_perf_mode.double_row)
                ob = nl.ndarray((128, BN), dtype=nl.bfloat16, buffer=nl.sbuf)
                c0 = nb * BN
                rr = nl.ndarray((128, BN), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=rr, src=res_bf[t0:t0 + 128, c0:c0 + BN])
                nisa.tensor_tensor(dst=ob, data1=acc, data2=rr, op=nl.add)
                nisa.dma_copy(dst=out[t0:t0 + 128, c0:c0 + BN], src=ob)
        return out

    _KERNELS = (
        nki_local_attn_fwd_only,
        nki_local_attn_ptr_cons,
        nki_rope_read_v5_blk,
        nki_rope_route_blk,
        nki_linear_tshard_e5m2,
        nki_qkv_rope_tshard_e5m2,
        nki_o_res_ht_e5m2,
    )
    return _KERNELS


def _run_kernel(kern_grid, out_spec, arrays, static_args):
    """Виконує NKI-ядро: напряму в HLO (trn2/neuronx-cc) або через nki.simulate + pure_callback у тестах."""
    if _SIMULATE_NKI:
        import nki
        def _cb(*np_arrs):
            res = nki.simulate(kern_grid)(*[np.asarray(a) for a in np_arrs], *static_args)
            if isinstance(out_spec, tuple):
                return tuple(np.asarray(r, dtype=s.dtype) for r, s in zip(res, out_spec))
            return np.asarray(res, dtype=out_spec.dtype)
        return jax.pure_callback(_cb, out_spec, *arrays)
    return kern_grid(*arrays, *static_args)


# ---------------------------------------------------------------- local_attn (light_a)

def fwd_eligible(q, k, v, window):
    if not _trunk_nki_active():
        return False
    B, H, T, hd = q.shape
    sc = 1.0 / math.sqrt(hd)
    m2 = math.log2(sc)
    pow2 = abs(m2 - round(m2)) < 1e-12
    return (pow2 and q.dtype == k.dtype == v.dtype == BF
            and (B * H) % 2 == 0 and T > window and window >= 512
            and window % 512 == 0 and T % 512 == 0 and hd % 128 == 0)


def _trunk_local_attn_primal(q, k, v, window):
    fwd_only, _, _, _, _, _, _ = _get_kernels()
    B, H, T, hd = q.shape
    BH = B * H
    sc = 1.0 / math.sqrt(hd)
    q_full = q.reshape(BH * T, hd)
    k_full = k.reshape(BH * T, hd)
    v_full = v.reshape(BH * T, hd)
    use_f8 = int(os.environ.get("RFE", "0") == "1" and os.environ.get("RHYP", "0") == "1" and hd == 256)
    ob = _run_kernel(
        fwd_only[2],
        jax.ShapeDtypeStruct((BH * T, hd), BF),
        (q_full, k_full, v_full),
        (BH, T, window, float(sc), 0, use_f8),
    )
    return ob.reshape(B, H, T, hd)


@functools.partial(jax.custom_vjp, nondiff_argnums=(3,))
def trunk_local_attn_nki(q, k, v, window):
    """LNC=2 локальна увага стовбура лише вперед (f32, записує лише o_bf16; для grad — точний f32 VJP)."""
    return _trunk_local_attn_primal(q, k, v, window)


def _rbw():
    """RBW=1: зворотний прохід уваги стовбура NKI-ядром хвоста (m, 1/l зберігає ядро вперед; без XLA-перерахунку)."""
    return os.environ.get("RBW", "0") == "1"


def _trunk_local_attn_fwd_ml(q, k, v, window):
    fwd_only = _get_kernels()[0]
    B, H, T, hd = q.shape
    BH = B * H
    sc = 1.0 / math.sqrt(hd)
    spec = jax.ShapeDtypeStruct((BH * T, hd), BF)
    st = jax.ShapeDtypeStruct((BH * T, 1), F32)
    use_f8 = int(os.environ.get("RFE", "0") == "1" and os.environ.get("RHYP", "0") == "1" and hd == 256)
    ob, mm, il = _run_kernel(fwd_only[2], (spec, st, st),
                             (q.reshape(BH * T, hd), k.reshape(BH * T, hd), v.reshape(BH * T, hd)),
                             (BH, T, window, float(sc), 1, use_f8))
    return ob.reshape(B, H, T, hd), mm, il


def _nki_attn_bwd(q, k, v, o, mm, il, g, window):
    """Бекворд локальної уваги (q−window < k ≤ q) ядром хвоста nki_local_attn_bwd_all (та сама розкладка, що
    обирають прапорці хвоста TNS/TNI/TNL/TNT). D = Σ dO·o з bf16-виходу ядра вперед."""
    from . import tail_nki as _tn
    bwd = _tn._get_kernels()[1]
    e = os.environ.get
    v3 = e("TNS", "0") == "3"
    LI = v3 and e("TNI", "0") == "1"
    LTT = v3 and e("TNT", "0") == "1"
    LT = v3 and e("TNL", "0") == "1" and not LTT
    B, H, T, hd = q.shape
    BH = B * H
    T_pad = T + window
    sc = 1.0 / math.sqrt(hd)
    q_eff = q * jnp.asarray(sc, q.dtype)                 # sc = 2^-k — точно
    do_bf = g.astype(BF)
    D = jnp.sum(do_bf.astype(F32) * o.astype(F32), axis=-1, keepdims=True).reshape(BH * T, 1)
    m1, il1 = mm.reshape(BH * T, 1), il.reshape(BH * T, 1)
    if LI:
        tl = lambda a: a.transpose(2, 0, 1, 3).reshape(T, BH * hd)
        args = (tl(q_eff), tl(k), tl(v), m1, il1, D, tl(do_bf))
    else:
        zb = jnp.zeros((BH, window, hd), BF)
        z1 = jnp.zeros((BH, window, 1), F32)
        padr = lambda a, z: jnp.concatenate([a.reshape(BH, T, a.shape[-1]), z], axis=1).reshape(BH * T_pad, a.shape[-1])
        args = (padr(q_eff, zb), k.reshape(BH * T, hd), v.reshape(BH * T, hd), padr(m1, z1), padr(il1, z1),
                padr(D, z1), padr(do_bf, zb))
    if LTT:
        shp = ((BH * hd, T), (BH * hd, T))
        un = lambda a: a.reshape(B, H, hd, T).transpose(0, 1, 3, 2)
    elif LT:
        shp = ((T, BH * hd), (T, BH * hd))
        un = lambda a: a.reshape(T, B, H, hd).transpose(1, 2, 0, 3)
    else:
        shp = ((BH * T_pad, hd), (BH * T, hd))
        un = None
    spec = (jax.ShapeDtypeStruct(shp[0], F32), jax.ShapeDtypeStruct(shp[1], BF), jax.ShapeDtypeStruct(shp[1], BF))
    dq_p, dk_, dv_ = _run_kernel(bwd[2], spec, args, (BH, T, window))
    if un is None:
        dq = dq_p.reshape(B, H, T_pad, hd)[:, :, :T, :]
        dk, dv = dk_.reshape(B, H, T, hd), dv_.reshape(B, H, T, hd)
    else:
        dq, dk, dv = un(dq_p), un(dk_), un(dv_)
    return (dq * F32(sc)).astype(q.dtype), dk.astype(k.dtype), dv.astype(v.dtype)


def _trunk_local_attn_fwd(q, k, v, window):
    if _rbw():
        o, mm, il = _trunk_local_attn_fwd_ml(q, k, v, window)
        return o, (q, k, v, o, mm, il)
    return _trunk_local_attn_primal(q, k, v, window), (q, k, v)


def _trunk_local_attn_bwd(window, res, g):
    from . import attn as _attn
    if len(res) == 6:
        q, k, v, o, mm, il = res
        return _nki_attn_bwd(q, k, v, o, mm, il, g, window)
    q, k, v = res
    r = 4 if (window % 4 == 0 and q.shape[2] % (window // 4) == 0) else 2
    _, pb = jax.vjp(lambda qq, kk, vv: _attn.block_attn(qq, kk, vv, window, r, "f32", True), q, k, v)
    return pb(g)


trunk_local_attn_nki.defvjp(_trunk_local_attn_fwd, _trunk_local_attn_bwd)


# ---------------------------------------------------------------- local_attn + ptr_cons (light_b[1])

def ptr_cons_eligible(q, k, v, window, ptr_min_dist, ptr_cons, ptr_renorm):
    if not _trunk_nki_active() or ptr_cons is None or ptr_renorm is not None or ptr_min_dist <= 0:
        return False
    B, H, T, hd = q.shape
    if B != 1:
        return False
    sc = 1.0 / math.sqrt(hd)
    m2 = math.log2(sc)
    if abs(m2 - round(m2)) >= 1e-12:
        return False
    if not (q.dtype == k.dtype == v.dtype == BF and T > window and window >= 512
            and window % 512 == 0 and T % 1024 == 0 and hd % 128 == 0):
        return False
    weights, next_heads, _ = ptr_cons
    H_p = min(H, len(weights))
    if H_p <= 0 or H_p > H:
        return False
    # Підтримуємо ваги 1.0 або 0.5 (типово (1.0, 1.0, 1.0, 1.0, 0.5))
    for w in weights[:H_p]:
        wf = float(w)
        if wf != 1.0 and wf != 0.5:
            return False
    return True


def _trunk_ptr_cons_primal(q, k, v, ok_dir_pad, ok_nxt_pad, window, ptr_min_dist, ptr_cons, save_ml=False):
    _, ptr_kern, _, _, _, _, _ = _get_kernels()
    B, H, T, hd = q.shape
    assert B == 1
    weights, next_heads, alpha = ptr_cons
    H_p = min(H, len(weights))
    nh_bits = sum(1 << int(h) for h in next_heads if 0 <= int(h) < H_p)
    w_bits_half = sum(1 << h for h in range(H_p) if float(weights[h]) == 0.5)
    alpha_val = float(alpha)

    NT_tot = T // 128
    sc = 1.0 / math.sqrt(hd)
    q_full = q[0].reshape(H * T, hd)
    k_full = k[0].reshape(H * T, hd)
    v_full = v[0].reshape(H * T, hd)

    out_spec = (
        jax.ShapeDtypeStruct((H * T, hd), BF),
        jax.ShapeDtypeStruct((128, NT_tot), F32),
        jax.ShapeDtypeStruct((128, NT_tot), F32),
        jax.ShapeDtypeStruct((128, NT_tot), F32),
    )
    if save_ml:
        st = jax.ShapeDtypeStruct((H * T, 1), F32)
        out_spec = out_spec + (st, st)
    outs = _run_kernel(
        ptr_kern[2],
        out_spec,
        (q_full, k_full, v_full, ok_dir_pad, ok_nxt_pad),
        (H, T, window, H_p, int(ptr_min_dist), nh_bits, w_bits_half, alpha_val, float(sc)) + ((1,) if save_ml else ()),
    )
    ob, h02_2d, p_2d, j_2d = outs[:4]
    o = ob.reshape(1, H, T, hd)
    h02_win = h02_2d.T.reshape(1, 1, T)
    p_win = p_2d.T.reshape(1, 1, T)
    j_win = jnp.clip(j_2d.T.reshape(1, 1, T).astype(jnp.int32), 0, T - 1)
    if save_ml:
        return (o, (h02_win, p_win, j_win)), outs[4], outs[5]
    return o, (h02_win, p_win, j_win)


@functools.partial(jax.custom_vjp, nondiff_argnums=(5, 6, 7))
def _trunk_ptr_cons_vjp(q, k, v, ok_dir_pad, ok_nxt_pad, window, ptr_min_dist, ptr_cons):
    return _trunk_ptr_cons_primal(q, k, v, ok_dir_pad, ok_nxt_pad, window, ptr_min_dist, ptr_cons)


def _trunk_ptr_cons_fwd(q, k, v, ok_dir_pad, ok_nxt_pad, window, ptr_min_dist, ptr_cons):
    if _rbw():
        out, mm, il = _trunk_ptr_cons_primal(q, k, v, ok_dir_pad, ok_nxt_pad, window, ptr_min_dist, ptr_cons, True)
        return out, (q, k, v, out[0], mm, il)
    return _trunk_ptr_cons_primal(q, k, v, ok_dir_pad, ok_nxt_pad, window, ptr_min_dist, ptr_cons), (q, k, v)


def _trunk_ptr_cons_bwd(window, ptr_min_dist, ptr_cons, res, g):
    from . import attn as _attn
    if len(res) == 6:
        q, k, v, o, mm, il = res
        dq, dk, dv = _nki_attn_bwd(q, k, v, o, mm, il, g[0], window)
        return dq, dk, dv, None, None
    q, k, v = res
    r = 4 if (window % 4 == 0 and q.shape[2] % (window // 4) == 0) else 2
    _, pb = jax.vjp(lambda qq, kk, vv: _attn.block_attn(qq, kk, vv, window, r, "f32", True), q, k, v)
    dq, dk, dv = pb(g[0])
    return dq, dk, dv, None, None


_trunk_ptr_cons_vjp.defvjp(_trunk_ptr_cons_fwd, _trunk_ptr_cons_bwd)


def trunk_local_attn_ptr_cons_nki(q, k, v, window, ptr_min_dist, ptr_ban, ptr_ban_src, ptr_cons):
    """LNC=2 локальна увага стовбура + точний f32 консенсус ptr_cons (B=1)."""
    T = q.shape[2]
    idx = jnp.arange(T, dtype=jnp.int32)
    ok_d = idx > 0
    ok_n = idx > 1
    if ptr_ban is not None:
        nb_ = ~ptr_ban[0]
        ok_d = ok_d & nb_
        ok_n = ok_n & nb_
    if ptr_ban_src is not None:
        bsrc_sh = jnp.concatenate([jnp.ones((1,), bool), ptr_ban_src[0, :-1]], axis=0)
        ok_n = ok_n & (~bsrc_sh)
    z_w = jnp.zeros((window,), F32)
    ok_dir_pad = jnp.concatenate([z_w, ok_d.astype(F32)], axis=0)[None, :]
    ok_nxt_pad = jnp.concatenate([z_w, ok_n.astype(F32)], axis=0)[None, :]
    return _trunk_ptr_cons_vjp(q, k, v, ok_dir_pad, ok_nxt_pad, window, int(ptr_min_dist), ptr_cons)


# ---------------------------------------------------------------- per-block Flash-RoPE Read (RNR=1)

def rope_read_v5_eligible(qr, kr, v, A, W, ptr_on, ptr_rtr, rh, pv, own=None, Q=None):
    """Перевіряє придатність LNC=2 поблокового ядра Flash-RoPE Read.
    Для конкретних own виконує жорсткий assert монотонності й розкиду < 512 у кожному 512-токенному блоці."""
    if not _trunk_nki_active() or pv != "f32" or not ptr_on or ptr_rtr:
        return False
    B, H, T, hd = qr.shape
    q_sz = T if Q is None else int(Q)
    if B != 1 or H % 2 != 0 or T % 512 != 0 or q_sz % 512 != 0 or T % q_sz != 0 or hd % 128 != 0:
        return False
    if len(rh) == 0 and os.environ.get("RTR_FAST", "0") == "1":
        pass
    elif len(rh) != 2 or rh[0] == rh[1] or not (0 <= rh[0] < H and 0 <= rh[1] < H):
        return False
    sc = 1.0 / math.sqrt(hd)
    m2 = math.log2(sc)
    if abs(m2 - round(m2)) >= 1e-12:
        return False
    if not (qr.dtype == kr.dtype == v.dtype == BF and A <= 2048 and W > 0):
        return False
    if own is None:
        return False
    check_own_monotonic(own, T)
    return True


def rope_read_v5_prep(own_raw, own_eff, ptr_ban, A, T):
    """Готує 1-D масиви a_base, own_rel_u32 і ok_far_f32 для всіх поблокових викликів rope_read_v5_blk_nki.
    При A >= 511 обмежує a_base у [0, A - 511], тож вікно [a_base, a_base + 511) + сторож у стовпці 511 = рівно 512
    стовпців (1 група GPSIMD у nisa.nc_n_gather без копії bm_pad)."""
    check_own_monotonic(own_raw, T)
    a_max_base = max(0, A - 511)
    a_base = jnp.clip(own_raw[0].reshape(T // 512, 512)[:, 0], 0, a_max_base).astype(jnp.int32)
    a_base_tok = jnp.repeat(a_base, 512)
    rel = own_eff[0] - a_base_tok
    own_rel_u32 = jnp.where((own_eff[0] < A) & (rel >= 0) & (rel < 511), rel, 511).astype(jnp.uint32)[None, :]
    ok_f = jnp.arange(T, dtype=jnp.int32) > 0
    if ptr_ban is not None:
        ok_f = ok_f & (~ptr_ban[0])
    ok_far_f32 = ok_f.astype(F32)[None, :]
    return a_base[None, :], own_rel_u32, ok_far_f32


def _rope_blk_primal(qr_blk, kr_full, v_full, bm_blk, a_base_all, own_rel_all, ok_far_all,
                     own_eff_all, q_global_off, A, W, rh, q_scale=1.0, save_ml=False):
    _, _, rope_blk_kern, _, _, _, _ = _get_kernels()
    B, H, Q, hd = qr_blk.shape
    T_kv = kr_full.shape[2]
    assert B == 1
    if int(q_global_off) + Q <= int(W):
        bm_in = bm_blk
        A_cols = max(511, int(A))
    elif A < 511:
        bm_in = jnp.concatenate([bm_blk, jnp.full((H, Q, 511 - A), jnp.asarray(-1e20, bm_blk.dtype), bm_blk.dtype)], axis=-1)
        A_cols = 511
    else:
        bm_in = bm_blk
        A_cols = A
    NT_b = Q // 128
    out_spec = (
        jax.ShapeDtypeStruct((H * Q, hd), BF),
        jax.ShapeDtypeStruct((H * 128, NT_b), F32),
        jax.ShapeDtypeStruct((2 * 128, NT_b), F32),
        jax.ShapeDtypeStruct((2 * 128, NT_b), F32),
    )
    if save_ml:
        st = jax.ShapeDtypeStruct((H * Q, 1), F32)
        out_spec = out_spec + (st, st)
    use_f8_rb = int(os.environ.get("RFE", "0") == "1" and os.environ.get("RHYP", "0") == "1" and hd == 256)
    outs = _run_kernel(
        rope_blk_kern[2],
        out_spec,
        (
            qr_blk[0].reshape(H * Q, hd),
            kr_full[0].reshape(H * T_kv, hd),
            v_full[0].reshape(H * T_kv, hd),
            bm_in.reshape(-1),
            a_base_all,
            own_rel_all,
            ok_far_all,
        ),
        (H, Q, T_kv, int(q_global_off), A_cols, int(W),
         int(rh[0]) if len(rh) == 2 else -1, int(rh[1]) if len(rh) == 2 else -1, float(q_scale),
         int(bool(save_ml)), use_f8_rb),
    )
    ob, fm_2d, pf_2d, jf_2d = outs[:4]
    out = ob.reshape(1, H, Q, hd)
    fm_sum = jnp.sum(fm_2d).astype(F32)
    p_far = pf_2d.reshape(2, 128, NT_b).transpose(0, 2, 1).reshape(1, 2, Q)
    K_max = min(T_kv, int(q_global_off) + Q)
    j_far = jnp.clip(jf_2d.reshape(2, 128, NT_b).transpose(0, 2, 1).reshape(1, 2, Q).astype(jnp.int32), 0, K_max - 1)
    if save_ml:
        return (out, fm_sum, j_far, p_far), outs[4], outs[5]
    return out, fm_sum, j_far, p_far


def _rope_blk_ref_out(qr_blk, kr_full, v_full, bm_blk, own_eff_all, q_global_off, A, W, q_scale=1.0):
    """Точний f32 XLA-еталон одного блока для зворотного проходу (custom_vjp)."""
    _, H, Q, hd = qr_blk.shape
    T_kv = kr_full.shape[2]
    K_tot = min(T_kv, int(q_global_off) + Q)
    kr_pre = kr_full[:, :, :K_tot]
    v_pre = v_full[:, :, :K_tot]
    q_in = qr_blk if float(q_scale) == 1.0 else (qr_blk * jnp.asarray(q_scale, qr_blk.dtype))
    S = jnp.einsum("bhmd,bhtd->bhmt", q_in, kr_pre, preferred_element_type=F32,
                   precision=jax.lax.Precision.HIGHEST)
    qi = (int(q_global_off) + jnp.arange(Q, dtype=jnp.int32))[:, None]
    tk = jnp.arange(K_tot, dtype=jnp.int32)[None, :]
    win = (tk <= qi) & (qi - tk < W)
    if int(q_global_off) + Q <= int(W):
        lg = jnp.where(win[None, None], S, -jnp.inf)
    else:
        own_eff_pre = own_eff_all[:, :K_tot]
        bm_clean = jnp.where(bm_blk > F32(-1e19), bm_blk, -jnp.inf)
        bm_a1 = jnp.concatenate([bm_clean, jnp.full((H, Q, 1), -jnp.inf, F32)], axis=-1)
        bias = jnp.take(bm_a1, own_eff_pre[0], axis=-1)[None]
        far = tk <= qi - W
        lg = jnp.where(win[None, None], S, jnp.where(far[None, None], S + bias, -jnp.inf))
    p = jax.nn.softmax(lg, axis=-1)
    o = jnp.einsum("bhmt,bhtd->bhmd", p, v_pre.astype(F32), precision=jax.lax.Precision.HIGHEST)
    return o.astype(v_pre.dtype)


@functools.partial(jax.custom_vjp, nondiff_argnums=(8, 9, 10, 11, 12))
def rope_read_v5_blk_nki(qr_blk, kr_full, v_full, bm_blk, a_base_all, own_rel_all, ok_far_all,
                         own_eff_all, q_global_off, A, W, rh, q_scale=1.0):
    """LNC=2 поблокове Flash-RoPE Read (f32, bm_blk = 84 МБ, без bm_all/bm_pad і без HBM-копій kr/v)."""
    return _rope_blk_primal(qr_blk, kr_full, v_full, bm_blk, a_base_all, own_rel_all, ok_far_all,
                            own_eff_all, q_global_off, A, W, rh, q_scale)


def _rope_blk_fwd(qr_blk, kr_full, v_full, bm_blk, a_base_all, own_rel_all, ok_far_all,
                  own_eff_all, q_global_off, A, W, rh, q_scale=1.0):
    if _rbw() and A >= 511 and bm_blk.ndim == 3:
        out, mm, il = _rope_blk_primal(qr_blk, kr_full, v_full, bm_blk, a_base_all, own_rel_all, ok_far_all,
                                       own_eff_all, q_global_off, A, W, rh, q_scale, save_ml=True)
        return out, (qr_blk, kr_full, v_full, bm_blk, own_eff_all, out[0], mm, il, a_base_all, own_rel_all)
    out = _rope_blk_primal(qr_blk, kr_full, v_full, bm_blk, a_base_all, own_rel_all, ok_far_all,
                           own_eff_all, q_global_off, A, W, rh, q_scale)
    return out, (qr_blk, kr_full, v_full, bm_blk, own_eff_all)


def _rope_blk_bwd_nki(q_global_off, A, W, q_scale, res, g0):
    from . import trunk_bwd_nki
    qr_blk, kr_full, v_full, bm_blk, own_eff_all, o, mm, il, a_base_all, own_rel_all = res
    kern = trunk_bwd_nki.get()[0]
    B, H, Q, hd = qr_blk.shape
    T_kv = kr_full.shape[2]
    nk = (int(q_global_off) + Q - 1) // 512 + 1
    K_tot = min(T_kv, nk * 512)
    do_bf = g0.astype(BF)
    D = jnp.sum(do_bf.astype(F32) * o.astype(F32), axis=-1).reshape(H * Q, 1)
    spec = (jax.ShapeDtypeStruct((H * Q, hd), F32), jax.ShapeDtypeStruct((H * K_tot, hd), F32),
            jax.ShapeDtypeStruct((H * K_tot, hd), F32), jax.ShapeDtypeStruct((H * Q, A), F32))
    dq, dk, dv, dbm = _run_kernel(
        kern[2], spec,
        (qr_blk[0].reshape(H * Q, hd), kr_full[0].reshape(H * T_kv, hd), v_full[0].reshape(H * T_kv, hd),
         bm_blk.reshape(-1), a_base_all, own_rel_all, own_rel_all.astype(F32),
         do_bf[0].reshape(H * Q, hd), mm, il, D),
        (H, Q, T_kv, int(q_global_off), int(A), int(W), float(q_scale)))
    padk = lambda a: jnp.pad(a.reshape(1, H, K_tot, hd), ((0, 0), (0, 0), (0, T_kv - K_tot), (0, 0)))
    dq = (dq * F32(q_scale)).reshape(1, H, Q, hd).astype(qr_blk.dtype)
    return (dq, padk(dk).astype(kr_full.dtype), padk(dv).astype(v_full.dtype), dbm.reshape(bm_blk.shape),
            None, None, None, None)


def _rope_blk_bwd(q_global_off, A, W, rh, q_scale, res, g):
    if len(res) == 10:
        return _rope_blk_bwd_nki(q_global_off, A, W, q_scale, res, g[0])
    qr_blk, kr_full, v_full, bm_blk, own_eff_all = res
    _, pb = jax.vjp(
        lambda q_, k_, v_, bm_: _rope_blk_ref_out(q_, k_, v_, bm_, own_eff_all, q_global_off, A, W, q_scale),
        qr_blk, kr_full, v_full, bm_blk,
    )
    dq, dk, dv, dbm = pb(g[0])
    return dq, dk, dv, dbm, None, None, None, None


rope_read_v5_blk_nki.defvjp(_rope_blk_fwd, _rope_blk_bwd)


# ---------------------------------------------------------------- per-block Fused RoPE Router (RRT=1)

def rope_route_v5_eligible(q0_s, kl, Q, A, L, K):
    """Перевіряє придатність LNC=2 NKI-ядра злитої маршрутизації RoPE (nki_rope_route_blk)."""
    if not _trunk_nki_active():
        return False
    B, H, _, hd = q0_s.shape
    return (B == 1 and H % 2 == 0 and Q >= 512 and Q % 512 == 0
            and A >= 512 and A <= 2048 and A % 512 == 0
            and hd % 128 == 0 and 1 <= K <= 16 and L >= 1
            and q0_s.dtype == kl.dtype == BF and kl.shape == (1, H, L * A, hd))


def _rope_route_blk_primal(q0_blk, kl_la, nx_f32, doc_a_f32, doc_q_f32,
                           A, A_eff, L, K, q_global_off, use_rgrad, rgrad_scale, use_docs, q_scale=1.0):
    _, _, _, route_kern, _, _, _ = _get_kernels()
    B, H, Q, hd = q0_blk.shape
    assert B == 1
    use_f8_rr = int(os.environ.get("RFE", "0") == "1" and os.environ.get("RHYP", "0") == "1" and hd == 256)
    bm_2d = _run_kernel(
        route_kern[2],
        jax.ShapeDtypeStruct((H * Q, A), BF if use_f8_rr else F32),
        (
            q0_blk[0].reshape(H * Q, hd),
            kl_la[0].reshape(H * L * A, hd),
            nx_f32,
            doc_a_f32,
            doc_q_f32,
        ),
        (H, Q, int(A), int(A_eff), int(L), int(K), int(q_global_off),
         int(bool(use_rgrad)), float(rgrad_scale), int(bool(use_docs)), float(q_scale), use_f8_rr),
    )
    return bm_2d.reshape(H, Q, A)


def _rope_route_blk_ref(q0_blk, kl_la, nx_f32, doc_a_f32, doc_q_f32,
                        A, A_eff, L, K, q_global_off, use_rgrad, rgrad_scale, use_docs, q_scale=1.0):
    """Точний f32 XLA-еталон одного блока маршрутизації для зворотного проходу (rgrad=True)."""
    _, H, Q, hd = q0_blk.shape
    kl_n = kl_la if A_eff == A else kl_la.reshape(1, H, L, A, hd)[:, :, :, :A_eff].reshape(1, H, L * A_eff, hd)
    q_in = q0_blk if float(q_scale) == 1.0 else (q0_blk * jnp.asarray(q_scale, q0_blk.dtype))
    s = jnp.einsum("bhmd,bhnd->bhmn", q_in, kl_n, preferred_element_type=F32,
                   precision=jax.lax.Precision.HIGHEST)
    s_a = jnp.max(s.reshape(1, H, Q, L, A_eff), axis=3)
    if A_eff < A:
        s_a = jnp.concatenate([s_a, jnp.full((1, H, Q, A - A_eff), -jnp.inf, F32)], axis=-1)
    qi = (int(q_global_off) + jnp.arange(Q, dtype=jnp.int32)).astype(F32)
    ok = nx_f32[0][None, None, :] <= qi[None, :, None]
    s_a = jnp.where(ok[:, None], s_a, -jnp.inf)
    cur = jax.lax.stop_gradient(s_a)
    thr = jnp.full(cur.shape[:-1] + (1,), jnp.inf, F32)
    for _ in range(int(K)):
        thr = jnp.max(cur, axis=-1, keepdims=True)
        cur = jnp.where(cur >= thr, -jnp.inf, cur)
    sel = (s_a >= thr) & (s_a > -jnp.inf)
    if use_docs:
        sel = sel & (doc_a_f32[0][None, None, :] == doc_q_f32[:, 0][None, :, None])[:, None]
    sel = jax.lax.stop_gradient(sel)
    return jnp.where(sel, s_a * F32(rgrad_scale) if use_rgrad else jnp.zeros_like(s_a), F32(-1e20))[0]


@functools.partial(jax.custom_vjp, nondiff_argnums=(5, 6, 7, 8, 9, 10, 11, 12, 13))
def rope_route_v5_blk_nki(q0_blk, kl_la, nx_f32, doc_a_f32, doc_q_f32,
                          A, A_eff, L, K, q_global_off, use_rgrad, rgrad_scale, use_docs, q_scale=1.0):
    """LNC=2 поблокова злита маршрутизація RoPE (100% f32, max8, uint8-предикати, чесний f32 custom_vjp)."""
    return _rope_route_blk_primal(q0_blk, kl_la, nx_f32, doc_a_f32, doc_q_f32,
                                  A, A_eff, L, K, q_global_off, use_rgrad, rgrad_scale, use_docs, q_scale)


def _rope_route_blk_fwd(q0_blk, kl_la, nx_f32, doc_a_f32, doc_q_f32,
                        A, A_eff, L, K, q_global_off, use_rgrad, rgrad_scale, use_docs, q_scale=1.0):
    bm = _rope_route_blk_primal(q0_blk, kl_la, nx_f32, doc_a_f32, doc_q_f32,
                                A, A_eff, L, K, q_global_off, use_rgrad, rgrad_scale, use_docs, q_scale)
    return bm, (q0_blk, kl_la, nx_f32, doc_a_f32, doc_q_f32)


def _route_bwd_sparse(q0_blk, kl_la, g, A, L, K, q_scale, rgrad_scale):
    """RBW=1: градієнт маршрутизації лише по ≤K вибраних якорях кожного запиту (dbm поза ними — точні нулі):
    індекси — top_k(|dbm|), посилання-переможець — argmax по L перерахованих оцінок q0·kl вибраних якорів."""
    _, H, Q, hd = q0_blk.shape
    gg = g.astype(F32)                                                   # (H, Q, A)
    _, idx = jax.lax.top_k(jnp.abs(gg), int(K))                          # (H, Q, K)
    gv = jnp.take_along_axis(gg, idx, axis=-1)                           # (H, Q, K)
    kl5 = kl_la[0].reshape(H, L, A, hd)
    kg = jax.vmap(lambda kh, ih: kh[:, ih])(kl5, idx)                    # (H, L, Q, K, hd)
    qs = (q0_blk[0] * jnp.asarray(q_scale, q0_blk.dtype)) if float(q_scale) != 1.0 else q0_blk[0]
    sc = jnp.einsum("hqd,hlqkd->hqkl", qs, kg, preferred_element_type=F32)
    ls = jnp.clip(jnp.argmax(sc, axis=-1), 0, L - 1)                    # (H, Q, K) переможець (як max); 06.12: NaN-рядок → не OOB
    oh = jax.nn.one_hot(ls, L, dtype=F32)                                # (H, Q, K, L)
    w = gv[..., None] * oh * F32(rgrad_scale)                            # (H, Q, K, L)
    dq0 = jnp.einsum("hqkl,hlqkd->hqd", w, kg.astype(F32)) * F32(q_scale)
    flat = (ls * A + idx).reshape(H, Q * K)                              # рядки kl (L-major)
    contrib = (w.sum(-1)[..., None] * qs[:, :, None, :].astype(F32)).reshape(H, Q * K, hd)
    dkl = jax.vmap(lambda c, i: jax.ops.segment_sum(c, i, num_segments=L * A))(contrib, flat)
    return dq0[None].astype(q0_blk.dtype), dkl[None].astype(kl_la.dtype)


def _rope_route_blk_bwd(A, A_eff, L, K, q_global_off, use_rgrad, rgrad_scale, use_docs, q_scale, res, g):
    q0_blk, kl_la, nx_f32, doc_a_f32, doc_q_f32 = res
    if not use_rgrad:
        return jnp.zeros_like(q0_blk), jnp.zeros_like(kl_la), None, None, None
    if _rbw() and kl_la.shape[2] == L * A:
        dq0, dkl = _route_bwd_sparse(q0_blk, kl_la, g, A, L, K, q_scale, rgrad_scale)
        return dq0, dkl, None, None, None
    _, pb = jax.vjp(
        lambda q_, k_: _rope_route_blk_ref(q_, k_, nx_f32, doc_a_f32, doc_q_f32,
                                           A, A_eff, L, K, q_global_off, use_rgrad, rgrad_scale, use_docs, q_scale),
        q0_blk, kl_la,
    )
    dq0, dkl = pb(g)
    return dq0, dkl, None, None, None


rope_route_v5_blk_nki.defvjp(_rope_route_blk_fwd, _rope_route_blk_bwd)


# ---------------------------------------------------------------- T-Sharded SBUF-Weight-Resident double_row FP8 (RFE=1)

def fp8_linear_eligible(x, w):
    """Перевіряє придатність LNC=2 double_row FP8 (e5m2) лінійного ядра стовбура (BN=512, W у SBUF ≤ 20 МБ)."""
    if not _trunk_nki_active():
        return False
    if x.ndim != 3 or w.ndim != 2:
        return False
    B, T, K = x.shape
    N, K2 = w.shape
    return (B == 1 and K == K2 and x.dtype == w.dtype == BF
            and T >= 256 and T % 256 == 0
            and K >= 256 and K % 256 == 0
            and N >= 512 and N % 512 == 0
            and N * K <= 20 * 1024 * 1024)


def _trunk_rmsnorm_linear_fp8_primal(x, nw, w, do_relu2):
    _, _, _, _, lin_e5m2_kern, _, _ = _get_kernels()
    _, T, _ = x.shape
    N, _ = w.shape
    y = _run_kernel(
        lin_e5m2_kern[2],
        jax.ShapeDtypeStruct((T, N), BF),
        (x[0], w, nw.astype(BF)[None, :]),
        (1, int(bool(do_relu2)), 0),
    )
    return y[None]


@functools.partial(jax.custom_vjp, nondiff_argnums=(3,))
def trunk_rmsnorm_linear_fp8_nki(x, nw, w, do_relu2=False):
    """LNC=2 double_row FP8 (e5m2) RMSNorm + Linear (+ optional ReLU²) стовбура з чесним XLA VJP."""
    return _trunk_rmsnorm_linear_fp8_primal(x, nw, w, do_relu2)


def _trunk_rmsnorm_linear_fp8_fwd(x, nw, w, do_relu2):
    y = _trunk_rmsnorm_linear_fp8_primal(x, nw, w, do_relu2)
    if _rbf() and fp8_bwd_ok(x.shape[1], x.shape[2], w.shape[0]):
        return y, (x, nw, w, y if do_relu2 else None)
    return y, (x, nw, w)


def _rms_vjp(x, nw, dxin):
    from . import prims as _prims
    _, pb = jax.vjp(lambda xx, nn: _prims.rmsnorm(xx, nn), x, nw)
    return pb(dxin.astype(x.dtype))


def _trunk_rmsnorm_linear_fp8_bwd(do_relu2, res, g):
    from . import prims as _prims
    if len(res) == 4:
        x, nw, w, y = res
        xin = _prims.rmsnorm(x, nw)[0]
        gg = g[0].astype(F32)
        if do_relu2:
            gg = gg * (2.0 * jnp.sqrt(y[0].astype(F32)))
        dxin, dw = fp8_lin_bwd(xin, w, gg)
        dx, dnw = _rms_vjp(x, nw, dxin[None])
        return dx, dnw, dw.astype(w.dtype)
    x, nw, w = res
    def _ref(xx, nn, ww):
        y = _prims.linear(_prims.rmsnorm(xx, nn), ww)
        return _prims.relu2(y) if do_relu2 else y
    _, pb = jax.vjp(_ref, x, nw, w)
    return pb(g)


trunk_rmsnorm_linear_fp8_nki.defvjp(_trunk_rmsnorm_linear_fp8_fwd, _trunk_rmsnorm_linear_fp8_bwd)


def _trunk_linear_res_fp8_primal(x, res, w):
    _, _, _, _, lin_e5m2_kern, _, _ = _get_kernels()
    _, T, _ = x.shape
    N, _ = w.shape
    y = _run_kernel(
        lin_e5m2_kern[2],
        jax.ShapeDtypeStruct((T, N), BF),
        (x[0], w, res[0]),
        (0, 0, 1),
    )
    return y[None]


@jax.custom_vjp
def trunk_linear_res_fp8_nki(x, res, w):
    """LNC=2 double_row FP8 (e5m2) Linear + residual стовбура з чесним XLA VJP."""
    return _trunk_linear_res_fp8_primal(x, res, w)


def _trunk_linear_res_fp8_fwd(x, res, w):
    out = _trunk_linear_res_fp8_primal(x, res, w)
    if _rbf() and fp8_bwd_ok(x.shape[1], x.shape[2], w.shape[0]):
        return out, (x, None, w)
    return out, (x, res, w)


def _trunk_linear_res_fp8_bwd(saved, g):
    from . import prims as _prims
    x, res, w = saved
    if res is None:
        dx, dw = fp8_lin_bwd(x[0], w, g[0])
        return dx[None].astype(x.dtype), g, dw.astype(w.dtype)
    _, pb = jax.vjp(lambda xx, rr, ww: rr + _prims.linear(xx, ww).astype(rr.dtype), x, res, w)
    return pb(g)


trunk_linear_res_fp8_nki.defvjp(_trunk_linear_res_fp8_fwd, _trunk_linear_res_fp8_bwd)


def fp8_qkv_rope_eligible(x, w_qkv, H, hd):
    """Перевіряє придатність злитого ядра RMSNorm + QKV (e5m2) + RoPE + (H,T,hd) для стовбура."""
    if not _trunk_nki_active():
        return False
    if x.ndim != 3 or w_qkv.ndim != 2:
        return False
    B, T, D = x.shape
    return (B == 1 and hd == 256 and H % 2 == 0 and D == H * hd
            and w_qkv.shape == (3 * D, D) and x.dtype == w_qkv.dtype == BF
            and T >= 256 and T % 256 == 0 and D % 512 == 0
            and 3 * D * D <= 20 * 1024 * 1024)


def _trunk_qkv_rope_fp8_primal(x, nw, w_qkv, H, hd, rope_base, rope_pcut, ret_unrot, attn_gain):
    from . import prims as _prims
    _, _, _, _, _, qkv_rope_kern, _ = _get_kernels()
    _, T, _ = x.shape
    cos, sin = _prims.rope_cs(T, hd, rope_base, pcut=rope_pcut)
    ht_spec = jax.ShapeDtypeStruct((H * T, hd), BF)
    out_spec = (ht_spec, ht_spec, ht_spec, ht_spec, ht_spec) if ret_unrot else (ht_spec, ht_spec, ht_spec)
    res = _run_kernel(
        qkv_rope_kern[2],
        out_spec,
        (x[0], w_qkv, nw.astype(BF)[None, :], cos, sin),
        (int(H), int(hd), int(bool(ret_unrot)), float(attn_gain)),
    )
    return tuple(t.reshape(1, H, T, hd) for t in res)


@functools.partial(jax.custom_vjp, nondiff_argnums=(3, 4, 5, 6, 7, 8))
def trunk_qkv_rope_fp8_nki(x, nw, w_qkv, H, hd, rope_base, rope_pcut=0.0, ret_unrot=False, attn_gain=1.0):
    """LNC=2 злите RMSNorm + QKV (double_row e5m2) + RoPE + (1,H,T,hd) з чесним XLA VJP."""
    return _trunk_qkv_rope_fp8_primal(x, nw, w_qkv, H, hd, rope_base, rope_pcut, ret_unrot, attn_gain)


def _trunk_qkv_rope_fp8_fwd(x, nw, w_qkv, H, hd, rope_base, rope_pcut, ret_unrot, attn_gain):
    return _trunk_qkv_rope_fp8_primal(x, nw, w_qkv, H, hd, rope_base, rope_pcut, ret_unrot, attn_gain), (x, nw, w_qkv)


def _trunk_qkv_rope_fp8_bwd(H, hd, rope_base, rope_pcut, ret_unrot, attn_gain, saved, g):
    from . import prims as _prims
    x, nw, w_qkv = saved
    B, T, D = x.shape
    if _rbf() and B == 1 and fp8_bwd_ok(T, D, w_qkv.shape[0]):
        # RoPE і масштаб — лінійні: їх VJP у XLA (поелементно), множення — FP8 ядром
        def _post(qu, ku):
            if attn_gain != 1.0:
                qu = qu * jnp.asarray(attn_gain, qu.dtype)
            qr = _prims.rope_half(qu, rope_base, pcut=rope_pcut)
            kr = _prims.rope_half(ku, rope_base, pcut=rope_pcut)
            return (qr, kr, qu) if ret_unrot else (qr, kr)
        z = jnp.zeros((B, H, T, hd), BF)
        _, pbp = jax.vjp(_post, z, z)
        if ret_unrot:
            gqr, gkr, gqu, gku, gv = g
            dqu, dku = pbp((gqr, gkr, gqu))
            dku = dku + gku
        else:
            gqr, gkr, gv = g
            dqu, dku = pbp((gqr, gkr))
        fl = lambda a: a.astype(F32)[0].transpose(1, 0, 2).reshape(T, D)
        gq = jnp.concatenate([fl(dqu), fl(dku), fl(gv)], axis=-1)
        xin = _prims.rmsnorm(x, nw)[0]
        dxin, dw = fp8_lin_bwd(xin, w_qkv, gq)
        dx, dnw = _rms_vjp(x, nw, dxin[None])
        return dx, dnw, dw.astype(w_qkv.dtype)
    def _ref(xx, nn, ww):
        qkv = _prims.linear(_prims.rmsnorm(xx, nn), ww)
        qu, ku, v = (t.reshape(B, T, H, hd).transpose(0, 2, 1, 3) for t in jnp.split(qkv, 3, axis=-1))
        if attn_gain != 1.0:
            qu = qu * jnp.asarray(attn_gain, qu.dtype)
        qr = _prims.rope_half(qu, rope_base, pcut=rope_pcut)
        kr = _prims.rope_half(ku, rope_base, pcut=rope_pcut)
        return (qr, kr, qu, ku, v) if ret_unrot else (qr, kr, v)
    _, pb = jax.vjp(_ref, x, nw, w_qkv)
    return pb(g)


trunk_qkv_rope_fp8_nki.defvjp(_trunk_qkv_rope_fp8_fwd, _trunk_qkv_rope_fp8_bwd)


def fp8_o_res_ht_eligible(a, res, w_o):
    """Перевіряє придатність LNC=2 double_row e5m2 O-proj + residual напряму з (1,H,T,256)."""
    if not _trunk_nki_active():
        return False
    if a.ndim != 4 or res.ndim != 3 or w_o.ndim != 2:
        return False
    B, H, T, hd = a.shape
    D = H * hd
    return (B == 1 and hd == 256 and res.shape == (1, T, D) and w_o.shape == (D, D)
            and a.dtype == res.dtype == w_o.dtype == BF
            and T >= 256 and T % 256 == 0 and D % 512 == 0
            and D * D <= 20 * 1024 * 1024)


def _trunk_o_res_ht_fp8_primal(a, res, w_o):
    _, _, _, _, _, _, o_ht_kern = _get_kernels()
    _, H, T, hd = a.shape
    N = H * hd
    y = _run_kernel(
        o_ht_kern[2],
        jax.ShapeDtypeStruct((T, N), BF),
        (a[0].reshape(H * T, hd), w_o, res[0]),
        (int(H), int(T), int(hd)),
    )
    return y[None]


@jax.custom_vjp
def trunk_o_res_ht_fp8_nki(a, res, w_o):
    """LNC=2 double_row FP8 (e5m2) O-proj + residual напряму з (1,H,T,hd) без XLA transpose."""
    return _trunk_o_res_ht_fp8_primal(a, res, w_o)


def _trunk_o_res_ht_fp8_fwd(a, res, w_o):
    return _trunk_o_res_ht_fp8_primal(a, res, w_o), (a, res, w_o)


def _trunk_o_res_ht_fp8_bwd(saved, g):
    from . import prims as _prims
    a, res, w_o = saved
    B, H, T, hd = a.shape
    skip_da = int(os.environ.get("RQA", "0") or "0") in (2, 3)
    if _rbf() and B == 1 and fp8_bwd_ok(T, H * hd, w_o.shape[0]):
        af = a[0].transpose(1, 0, 2).reshape(T, H * hd)
        da, dw = fp8_lin_bwd(af, w_o, g[0], need_dx=not skip_da)
        da_out = jnp.zeros_like(a) if skip_da else da.reshape(T, H, hd).transpose(1, 0, 2)[None].astype(a.dtype)
        return da_out, g, dw.astype(w_o.dtype)
    def _ref(aa, rr, ww):
        return rr + _prims.linear(aa.transpose(0, 2, 1, 3).reshape(B, T, H * hd), ww).astype(rr.dtype)
    _, pb = jax.vjp(_ref, a, res, w_o)
    return pb(g)


trunk_o_res_ht_fp8_nki.defvjp(_trunk_o_res_ht_fp8_fwd, _trunk_o_res_ht_fp8_bwd)


# ---------------------------------------------------------------- RBF=1/2: зворотний прохід лінійних шарів стовбура FP8
# RBF=1: dx/dW через _fp8_mm (з XLA .T і nc=2); RBF=2: прямі zero-transpose nki_dx_e5m2 + PSUM nki_dw_e5m2_v4 (~2x швидше).
# Без прапорця — як було (XLA-еталон).

def _rbf():
    return os.environ.get("RBF", "0") in ("1", "2") and _trunk_nki_active()


def _rbf_mode():
    v = os.environ.get("RBF", "0")
    return int(v) if (v in ("1", "2") and _trunk_nki_active()) else 0


_LIM = 20 * 1024 * 1024


def _pow2_scale(g, target=16384.0):
    """2^e, e = clip(floor(log2(target / max|g|)), -60, 60): max|g|·s ∈ (target/2, target].
    06.12 (hunt2): БЕЗ log2/exp2/floor. На trn2 (neuronx-cc 2.28, BIRSim після компілятора) jnp.log/log2 правильні лише
    для аргументів ~[1e-20, 4e19]; поза ним — сміття (log2(2.8e20) = -62.9, log2(4.8e26) = -4.9e14), а exp2 не дає
    точних степенів 2 (0.2499997). Стара формула давала 2^-60 замість 2^60 при max|g| ≈ 6e-22, а в контексті vmap —
    2^60 для КОЖНОГО рядка (BIRSim, _tmp/hunt2/report.md). Тут лише множення на точні степені 2, порівняння і select
    (двійковий пошук показника, як tail_nki.pow2_scale): для скінченних max|g| результат = точна стара математика;
    max|g| = 0 → 2^60 (як було), inf → 2^-60 (як було), NaN → 1."""
    am = jnp.max(jnp.abs(g)).astype(F32)
    hi = F32(target)
    ok = (am > 0) & (am < jnp.inf)
    ms = jnp.where(ok, am, hi)
    s = jnp.ones_like(ms)
    for j in (64, 32, 16, 8, 4, 2, 1):
        s = jnp.where(ms * s > hi, s * F32(2.0 ** -j), s)
    for j in (64, 32, 16, 8, 4, 2, 1):
        s = jnp.where(ms * s * F32(2.0 ** j) <= hi, s * F32(2.0 ** j), s)
    s = jnp.clip(s, F32(2.0 ** -60), F32(2.0 ** 60))
    s = jnp.where(ok, s, jnp.where(am == 0, F32(2.0 ** 60), jnp.where(am == jnp.inf, F32(2.0 ** -60), F32(1.0))))
    return s.astype(F32)


def _fp8_mm(a, wt):
    """a (M, Kc) bf16 · wtᵀ, wt (N, Kc) bf16 → (M, N) bf16 одним викликом ядра (обмеження ядра перевіряє викликач)."""
    lin = _get_kernels()[4]
    M = a.shape[0]
    N = wt.shape[0]
    z = jnp.zeros((1, a.shape[1]), BF)
    return _run_kernel(lin[2], jax.ShapeDtypeStruct((M, N), BF), (a, wt, z), (0, 0, 0))


def fp8_bwd_ok(T, K, N):
    return (T % 1024 == 0 and K % 512 == 0 and N % 512 == 0 and K * N <= _LIM and min(K, N) >= 512)


def _fp8_bwd_v2_ok(T, K, N):
    return (fp8_bwd_ok(T, K, N) and (N // 2) % 128 == 0 and (T // 2) % 128 == 0)


def fp8_lin_bwd(xin, w, g, need_dx=True):
    """xin (T,K) bf16 — вхід множення (уже після норми), w (N,K), g (T,N) → dx (T,K) f32, dw (N,K) f32."""
    T, K = xin.shape
    N = w.shape[0]
    s = _pow2_scale(g)
    inv = (1.0 / s).astype(F32)
    if _rbf_mode() == 2 and _fp8_bwd_v2_ok(T, K, N):
        from . import trunk_bwd_nki
        dx_k, dw_k = trunk_bwd_nki.get_v2()[:2]
        g_bf = g.astype(BF)
        x_bf = xin.astype(BF)
        w_bf = w.astype(BF)
        s1 = s.reshape(1, 1)
        inv1 = inv.reshape(1, 1)
        dx = None
        if need_dx:
            dx = _run_kernel(dx_k[2], jax.ShapeDtypeStruct((T, K), BF), (g_bf, w_bf, s1, inv1), ()).astype(F32)
        dw = _run_kernel(dw_k[2], jax.ShapeDtypeStruct((N, K), F32), (g_bf, x_bf, s1, inv1), ())
        return dx, dw
    gs = (g.astype(F32) * s).astype(BF)
    dx = None
    if need_dx:
        dx = _fp8_mm(gs, w.T).astype(F32) * inv                       # (T,N)·(N,K)
    # dW = gᵀ·x: стягування по T частинами (обмеження SBUF ядра на «вагу» xᵀ (K, Tc))
    nc = 1
    while K * (T // nc) > _LIM or (T // nc) % 512:
        nc *= 2
    Tc = T // nc
    gT, xT = gs.T, xin.T
    dw = None
    for c in range(nc):
        part = _fp8_mm(gT[:, c * Tc:(c + 1) * Tc], xT[:, c * Tc:(c + 1) * Tc]).astype(F32)
        dw = part if dw is None else dw + part
    return dx, dw * inv


# ---------------------------------------------------------------- RT4=1: компактний Top-4 RoPE (A=2048, K=4)

def rope_top4_eligible(qr, kr, v, kl, A, W, L, K, ptr_on, ptr_rtr, rh, pv):
    """Перевіряє придатність компактних LNC=2 NKI-ядер Top-K RoPE (A=2048 без зменшення якорів, K<=8)."""
    if os.environ.get("RTR_FAST", "0") == "1" and os.environ.get("RST", "0") == "2":
        # RST=2 не виконує rope_read_bwd → RRT=1 + RNR=1 (nc_n_gather на GPSIMD0) швидший за RT4 на ~18 мс із точним f32!
        return False
    if not _trunk_nki_active() or pv != "f32" or not ptr_on or ptr_rtr:
        return False
    B, H, T, hd = qr.shape
    if B != 1 or H % 2 != 0 or T % 512 != 0 or hd != 256:
        return False
    if len(rh) == 0:
        pass
    elif len(rh) != 2 or rh[0] == rh[1] or not (0 <= rh[0] < H and 0 <= rh[1] < H):
        return False
    if not (qr.dtype == kr.dtype == v.dtype == kl.dtype == BF):
        return False
    return (A >= 512 and A <= 2048 and A % 512 == 0 and 1 <= K <= 8 and L >= 1
            and W > 0 and kl.shape == (1, H, L * A, hd))


def _rope_route_top4_primal(q0, kl, nx_f32, doc_a_i32, docs_i32, A, L, K, use_rgrad, rgrad_scale, use_docs, q_scale):
    from . import trunk_bwd_nki
    route_k = trunk_bwd_nki.get_v2()[2]
    B, H, T, hd = q0.shape
    assert B == 1
    use_f8_r = int(os.environ.get("RFE", "0") == "1" and os.environ.get("RHYP", "0") == "1" and hd == 256)
    ta_u32, ts_f32 = _run_kernel(
        route_k[2],
        (jax.ShapeDtypeStruct((H * T, K), jnp.uint32), jax.ShapeDtypeStruct((H * T, K), F32)),
        (q0[0].reshape(H * T, hd), kl[0].reshape(H * L * A, hd), nx_f32),
        (H, T, int(A), int(L), int(K), int(bool(use_rgrad)), float(rgrad_scale), float(q_scale), use_f8_r),
    )
    ta_i32 = ta_u32.reshape(H, T, K).astype(jnp.int32)
    ts_3d = ts_f32.reshape(H, T, K)
    valid = ta_i32 < int(A)
    if use_docs:
        da = jnp.take(doc_a_i32, jnp.clip(ta_i32, 0, int(A) - 1))
        valid = valid & (da == docs_i32[None, :, None])
    ta_out = jnp.where(valid, ta_i32.astype(F32), F32(65535.0))
    ts_out = jnp.where(valid, ts_3d, F32(-1e20))
    return ta_out, ts_out


@functools.partial(jax.custom_vjp, nondiff_argnums=(5, 6, 7, 8, 9, 10, 11))
def rope_route_top4_nki(q0, kl, nx_f32, doc_a_i32, docs_i32, A, L, K, use_rgrad, rgrad_scale, use_docs, q_scale):
    """RT4=1: LNC=2 маршрутизація RoPE → компактні (top_a, top_s) (H, T, K) = 2.6 МБ замість 671 МБ bm."""
    return _rope_route_top4_primal(q0, kl, nx_f32, doc_a_i32, docs_i32, A, L, K, use_rgrad, rgrad_scale, use_docs, q_scale)


def _rope_route_top4_fwd(q0, kl, nx_f32, doc_a_i32, docs_i32, A, L, K, use_rgrad, rgrad_scale, use_docs, q_scale):
    ta, ts = _rope_route_top4_primal(q0, kl, nx_f32, doc_a_i32, docs_i32, A, L, K, use_rgrad, rgrad_scale, use_docs, q_scale)
    return (ta, ts), (q0, kl, ta)


def _rope_route_top4_bwd(A, L, K, use_rgrad, rgrad_scale, use_docs, q_scale, res, g):
    q0, kl, ta = res
    if not use_rgrad:
        return jnp.zeros_like(q0), jnp.zeros_like(kl), None, None, None
    _, dts = g
    _, H, T, hd = q0.shape
    kl5 = kl[0].reshape(H, L, A, hd)
    qs = (q0[0] * jnp.asarray(q_scale, q0.dtype)) if float(q_scale) != 1.0 else q0[0]
    ta_i32 = ta.astype(jnp.int32)
    valid = ta_i32 < int(A)
    idx_all = jnp.clip(ta_i32, 0, int(A) - 1)                             # (H, T, K)
    gv_all = jnp.where(valid, dts.astype(F32), F32(0.0))                  # (H, T, K)
    # Chunk by Q=1024 to avoid materializing (H, L, T=8192, K, hd) = 2.68 GB all at once!
    Qc = min(1024, T)
    dq0_parts = []
    dkl = jnp.zeros((H, L * int(A), hd), F32)
    for t0 in range(0, T, Qc):
        idx = idx_all[:, t0:t0 + Qc, :]
        gv = gv_all[:, t0:t0 + Qc, :]
        qs_c = qs[:, t0:t0 + Qc, :]
        kg = jax.vmap(lambda kh, ih: kh[:, ih])(kl5, idx)                 # (H, L, Qc, K, hd) ~167 MB
        sc = jnp.einsum("hqd,hlqkd->hqkl", qs_c, kg, preferred_element_type=F32)
        ls = jnp.clip(jnp.argmax(sc, axis=-1), 0, L - 1)                 # (H, Qc, K); 06.12: NaN-рядок → не OOB
        oh = jax.nn.one_hot(ls, L, dtype=F32)                             # (H, Qc, K, L)
        w = gv[..., None] * oh * F32(rgrad_scale)
        dq0_parts.append(jnp.einsum("hqkl,hlqkd->hqd", w, kg.astype(F32)) * F32(q_scale))
        flat = (ls * int(A) + idx).reshape(H, Qc * K)
        contrib = (w.sum(-1)[..., None] * qs_c[:, :, None, :].astype(F32)).reshape(H, Qc * K, hd)
        dkl = dkl + jax.vmap(lambda c, i: jax.ops.segment_sum(c, i, num_segments=L * int(A)))(contrib, flat)
    dq0 = jnp.concatenate(dq0_parts, axis=1)
    return dq0[None].astype(q0.dtype), dkl[None].astype(kl.dtype), None, None, None


rope_route_top4_nki.defvjp(_rope_route_top4_fwd, _rope_route_top4_bwd)


def _rope_read_top4_primal(qr, kr, v, top_a, top_s, own_eff_f32, ok_far_f32, W, K, rh, q_scale, save_ml=False):
    from . import trunk_bwd_nki
    read_k = trunk_bwd_nki.get_v2()[3]
    B, H, T, hd = qr.shape
    assert B == 1
    Q = 2048 if (T >= 2048 and T % 2048 == 0) else T
    R = Q // 128
    outs_o, fm_sums, jf_l, pf_l, mm_l, il_l = [], [], [], [], [], []
    kr_2d = kr[0].reshape(H * T, hd)
    v_2d = v[0].reshape(H * T, hd)
    hp0 = int(rh[0]) if len(rh) == 2 else -1
    hp1 = int(rh[1]) if len(rh) == 2 else -1
    pv_bf = (2 if (os.environ.get("RTR_FAST", "0") == "1" and os.environ.get("RFE", "0") == "1"
                   and os.environ.get("RHYP", "0") == "1" and hd == 256)
             else int(os.environ.get("RTR_FAST", "0") == "1"))
    for q_off in range(0, T, Q):
        spec = (
            jax.ShapeDtypeStruct((H * Q, hd), BF),
            jax.ShapeDtypeStruct((H * 128, R), F32),
            jax.ShapeDtypeStruct((2 * 128, R), F32),
            jax.ShapeDtypeStruct((2 * 128, R), F32),
        )
        if save_ml:
            st = jax.ShapeDtypeStruct((H * Q, 1), F32)
            spec = spec + (st, st)
        outs = _run_kernel(
            read_k[2], spec,
            (qr[0, :, q_off:q_off + Q].reshape(H * Q, hd), kr_2d, v_2d,
             top_a[:, q_off:q_off + Q].reshape(H * Q, K), top_s[:, q_off:q_off + Q].reshape(H * Q, K),
             own_eff_f32, ok_far_f32),
            (H, Q, T, int(q_off), int(W), int(K), hp0, hp1, float(q_scale), int(bool(save_ml)), pv_bf),
        )
        ob, fm_2d, pf_2d, jf_2d = outs[:4]
        outs_o.append(ob.reshape(1, H, Q, hd))
        fm_sums.append(jnp.sum(fm_2d).astype(F32))
        pf_l.append(pf_2d.reshape(2, 128, R).transpose(0, 2, 1).reshape(1, 2, Q))
        K_max = min(T, q_off + Q)
        jf_l.append(jnp.clip(jf_2d.reshape(2, 128, R).transpose(0, 2, 1).reshape(1, 2, Q).astype(jnp.int32), 0, K_max - 1))
        if save_ml:
            mm_l.append(outs[4].reshape(H, Q, 1))
            il_l.append(outs[5].reshape(H, Q, 1))
    out = outs_o[0] if len(outs_o) == 1 else jnp.concatenate(outs_o, axis=2)
    fm_sum = sum(fm_sums[1:], fm_sums[0])
    p_far = pf_l[0] if len(pf_l) == 1 else jnp.concatenate(pf_l, axis=2)
    j_far = jf_l[0] if len(jf_l) == 1 else jnp.concatenate(jf_l, axis=2)
    if save_ml:
        mm = mm_l[0] if len(mm_l) == 1 else jnp.concatenate(mm_l, axis=1)
        il = il_l[0] if len(il_l) == 1 else jnp.concatenate(il_l, axis=1)
        return (out, fm_sum, j_far, p_far), mm, il
    return out, fm_sum, j_far, p_far


def _rope_read_top4_ref(qr, kr, v, top_a, top_s, own_eff_f32, W, K, q_scale):
    _, H, T, hd = qr.shape
    q_in = qr if float(q_scale) == 1.0 else (qr * jnp.asarray(q_scale, qr.dtype))
    S = jnp.einsum("bhmd,bhtd->bhmt", q_in, kr, preferred_element_type=F32, precision=jax.lax.Precision.HIGHEST)
    qi = jnp.arange(T, dtype=jnp.int32)[:, None]
    tk = jnp.arange(T, dtype=jnp.int32)[None, :]
    win = (tk <= qi) & (qi - tk < int(W))
    far = tk <= qi - int(W)
    ow = own_eff_f32[0].astype(jnp.int32)
    tai = top_a.astype(jnp.int32)
    bias = jnp.full((H, T, T), -jnp.inf, F32)
    for kk in range(int(K)):
        bias = jnp.where(ow[None, None, :] == tai[:, :, kk:kk + 1], top_s[:, :, kk:kk + 1], bias)
    lg = jnp.where(win[None, None], S, jnp.where(far[None, None], S + bias[None], -jnp.inf))
    p = jax.nn.softmax(lg, axis=-1)
    return jnp.einsum("bhmt,bhtd->bhmd", p, v.astype(F32), precision=jax.lax.Precision.HIGHEST).astype(v.dtype)


@functools.partial(jax.custom_vjp, nondiff_argnums=(7, 8, 9, 10))
def rope_read_top4_nki(qr, kr, v, top_a, top_s, own_eff_f32, ok_far_f32, W, K, rh, q_scale):
    """RT4=1: LNC=2 поблокове (Q=2048) ядро Flash-RoPE Read (A=2048, K=4) без GPSIMD і без 671 МБ bm/dbm."""
    return _rope_read_top4_primal(qr, kr, v, top_a, top_s, own_eff_f32, ok_far_f32, W, K, rh, q_scale, save_ml=False)


def _rope_read_top4_fwd(qr, kr, v, top_a, top_s, own_eff_f32, ok_far_f32, W, K, rh, q_scale):
    if _rbw():
        out, mm, il = _rope_read_top4_primal(qr, kr, v, top_a, top_s, own_eff_f32, ok_far_f32, W, K, rh, q_scale, save_ml=True)
        return out, (qr, kr, v, top_a, top_s, own_eff_f32, out[0], mm, il)
    out = _rope_read_top4_primal(qr, kr, v, top_a, top_s, own_eff_f32, ok_far_f32, W, K, rh, q_scale, save_ml=False)
    return out, (qr, kr, v, top_a, top_s, own_eff_f32)


def _rope_read_top4_bwd(W, K, rh, q_scale, res, g):
    if len(res) == 9:
        from . import trunk_bwd_nki
        qr, kr, v, top_a, top_s, own_eff_f32, o, mm, il = res
        bwd_k = trunk_bwd_nki.get_v2()[4]
        _, H, T, hd = qr.shape
        Q = 2048 if (T >= 2048 and T % 2048 == 0) else T
        do_bf = g[0].astype(BF)
        D_all = jnp.sum(do_bf.astype(F32) * o.astype(F32), axis=-1)       # (1, H, T)
        kr_2d = kr[0].reshape(H * T, hd)
        v_2d = v[0].reshape(H * T, hd)
        dq_l, dts_l = [], []
        dk_acc = jnp.zeros((1, H, T, hd), F32)
        dv_acc = jnp.zeros((1, H, T, hd), F32)
        for q_off in range(0, T, Q):
            K_tot = min(T, ((q_off + Q - 1) // 512 + 1) * 512)
            spec = (jax.ShapeDtypeStruct((H * Q, hd), BF), jax.ShapeDtypeStruct((H * K_tot, hd), BF),
                    jax.ShapeDtypeStruct((H * K_tot, hd), BF), jax.ShapeDtypeStruct((H * Q, K), F32))
            dq_b, dk_b, dv_b, dts_b = _run_kernel(
                bwd_k[2], spec,
                (qr[0, :, q_off:q_off + Q].reshape(H * Q, hd), kr_2d, v_2d,
                 top_a[:, q_off:q_off + Q].reshape(H * Q, K), top_s[:, q_off:q_off + Q].reshape(H * Q, K),
                 own_eff_f32, do_bf[0, :, q_off:q_off + Q].reshape(H * Q, hd),
                 mm[:, q_off:q_off + Q].reshape(H * Q, 1), il[:, q_off:q_off + Q].reshape(H * Q, 1),
                 D_all[0, :, q_off:q_off + Q].reshape(H * Q, 1)),
                (H, Q, T, int(q_off), int(W), int(K), float(q_scale)),
            )
            dq_l.append(dq_b.reshape(1, H, Q, hd))
            dts_l.append(dts_b.reshape(H, Q, K))
            dk_f = dk_b.reshape(1, H, K_tot, hd).astype(F32)
            dv_f = dv_b.reshape(1, H, K_tot, hd).astype(F32)
            if K_tot < T:
                dk_f = jnp.pad(dk_f, ((0, 0), (0, 0), (0, T - K_tot), (0, 0)))
                dv_f = jnp.pad(dv_f, ((0, 0), (0, 0), (0, T - K_tot), (0, 0)))
            dk_acc = dk_acc + dk_f
            dv_acc = dv_acc + dv_f
        dq = dq_l[0] if len(dq_l) == 1 else jnp.concatenate(dq_l, axis=2)
        dts = dts_l[0] if len(dts_l) == 1 else jnp.concatenate(dts_l, axis=1)
        return (dq.astype(qr.dtype), dk_acc.astype(kr.dtype), dv_acc.astype(v.dtype), None, dts, None, None)
    qr, kr, v, top_a, top_s, own_eff_f32 = res
    _, pb = jax.vjp(lambda q_, k_, v_, ts_: _rope_read_top4_ref(q_, k_, v_, top_a, ts_, own_eff_f32, W, K, q_scale),
                    qr, kr, v, top_s)
    dq, dk, dv, dts = pb(g[0])
    return dq, dk, dv, None, dts, None, None


rope_read_top4_nki.defvjp(_rope_read_top4_fwd, _rope_read_top4_bwd)


# ---------------------------------------------------------------- RFT=1 + RBF=2: злитий zero-transpose final-блок (FP8)

def final_block_fp8_eligible(p, x, cfg):
    """Перевіряє придатність злитого zero-transpose FP8 final-блоку (0 транспозицій (H,T,hd), get_full100 bwd)."""
    from . import tail_nki
    if not (_trunk_nki_active() and (tail_nki.nki_active() or sim_active())):
        return False
    if os.environ.get("RFE", "0") != "1" or os.environ.get("RFT", "0") != "1" or _rbf_mode() != 2:
        return False
    if (os.environ.get("TNS", "0") != "3" or os.environ.get("TNI", "0") != "1"
            or os.environ.get("TNL", "0") != "1" or os.environ.get("TNT", "0") == "1"):
        return False
    if getattr(cfg, "light_noffn", False) or int(os.environ.get("RQA", "0") or "0") == 3:
        return False
    impl = getattr(cfg, "tail_attn_impl", "") or cfg.attn_impl
    if impl != "block3_nki" or getattr(cfg, "attn_pv", "f32") != "f32":
        return False
    if x.ndim != 3 or x.dtype != BF:
        return False
    B, T, D = x.shape
    H = int(cfg.heads)
    hd = D // H
    W = int(cfg.window)
    H_ff = int(p["up"].shape[0])
    if B != 1 or hd != 256 or H % 2 != 0 or D != H * hd or D % 512 != 0 or H_ff % 1024 != 0:
        return False
    if T < 1024 or T <= W or W < 512 or W % 512 != 0 or T % 512 != 0 or (T // 2) % 256 != 0:
        return False
    if 3 * D * D > _LIM or D * H_ff > _LIM:
        return False
    return all(p[k].dtype == BF for k in ("n1", "qkv", "o", "n2", "up", "down"))


def _final_block_fp8_fwd_core(x, n1, w_qkv, w_o, n2, w_up, w_down, H, hd, window, rope_base, attn_gain):
    import math as _m
    from . import prims as _prims, stefan_nki as _sn, tail_nki as _tn
    SD = jax.ShapeDtypeStruct
    _, T, D = x.shape
    H_ff = w_up.shape[0]
    sc_a = 1.0 / _m.sqrt(hd)
    cos, sin = _prims.rope_cs(T, hd, float(rope_base))
    qkv_k, up_k = _sn.get_final_bwd()[:2]
    lin_k = _get_kernels()[4]
    fwd_attn = _tn._get_kernels()[6]

    x0 = x[0]
    q_eff, k_r, v_td, x_n1 = _run_kernel(
        qkv_k[2],
        (SD((T, D), BF), SD((T, D), BF), SD((T, D), BF), SD((T, D), BF)),
        (x0, w_qkv, n1.astype(BF)[None, :], cos, sin),
        (int(H), int(hd), float(attn_gain) * sc_a),
    )
    a_bf, a_f32, mm, il = _run_kernel(
        fwd_attn[2],
        (SD((T, D), BF), SD((T, D), F32), SD((H * T, 1), F32), SD((H * T, 1), F32)),
        (q_eff, k_r, v_td),
        (int(H), int(T), int(window)),
    )
    x1 = _run_kernel(lin_k[2], SD((T, D), BF), (a_bf, w_o, x0), (0, 0, 1))
    h_ffn, r_ffn, x1_n2 = _run_kernel(
        up_k[2],
        (SD((T, H_ff), BF), SD((T, H_ff), BF), SD((T, D), BF)),
        (x1, w_up, n2.astype(BF)[None, :]),
        (),
    )
    y = _run_kernel(lin_k[2], SD((T, D), BF), (h_ffn, w_down, x1), (0, 0, 1))
    res = (x0, x_n1, q_eff, k_r, v_td, a_bf, a_f32, mm, il, x1, x1_n2, r_ffn, h_ffn,
           n1, w_qkv, w_o, n2, w_up, w_down)
    return y[None], res


@functools.partial(jax.custom_vjp, nondiff_argnums=(7, 8, 9, 10, 11))
def final_block_fp8_nki(x, n1, w_qkv, w_o, n2, w_up, w_down, H, hd, window, rope_base, attn_gain):
    """LNC=2 злитий zero-transpose final-блок (FP8 double_row + local_attn 2c/TND/TNZ + get_full100 bwd)."""
    return _final_block_fp8_fwd_core(x, n1, w_qkv, w_o, n2, w_up, w_down, H, hd, window, rope_base, attn_gain)[0]


def _final_block_fp8_fwd(x, n1, w_qkv, w_o, n2, w_up, w_down, H, hd, window, rope_base, attn_gain):
    return _final_block_fp8_fwd_core(x, n1, w_qkv, w_o, n2, w_up, w_down, H, hd, window, rope_base, attn_gain)


def _final_block_fp8_bwd(H, hd, window, rope_base, attn_gain, res, g):
    import math as _m
    from . import prims as _prims, stefan_nki as _sn, tail_nki as _tn
    SD = jax.ShapeDtypeStruct
    FP8 = jnp.float8_e5m2
    (x0, x_n1, q_eff, k_r, v_td, a_bf, a_f32, mm, il, x1, x1_n2, r_ffn, h_ffn,
     n1, w_qkv, w_o, n2, w_up, w_down) = res
    dy = g[0].astype(BF)
    T, D = dy.shape
    H_ff = w_up.shape[0]
    sc_a = 1.0 / _m.sqrt(hd)

    dw_k1p, dw_n1p, dx_mul2r, dx_rms_fast, _, quant_k = _sn.get_full100()[:6]
    _, _, dx_o_k, irope_k, dx_qkv_k = _sn.get_final_bwd()
    use_f8_ab = bool(os.environ.get("RHYP", "0") == "1")
    bwd_attn = _tn._get_kernels()[19] if use_f8_ab else _tn._get_kernels()[1]

    # 1. down + relu2 bwd
    s_dy = _pow2_scale(dy, target=16.0).reshape(1, 1)
    inv_dy = (F32(1.0) / s_dy).astype(F32)
    dy_e = _run_kernel(quant_k[2], SD((T, D), FP8), (dy, s_dy), ())
    g_down = _run_kernel(dw_k1p[2], SD((D, H_ff), F32), (dy_e, h_ffn, inv_dy), ())
    ez_e = _run_kernel(dx_mul2r[2], SD((T, H_ff), FP8), (dy, w_down, r_ffn, s_dy), ())

    # 2. up + n2 RMSNorm + residual bwd
    g_up = _run_kernel(dw_n1p[2], SD((H_ff, D), F32), (ez_e, x1_n2, s_dy, inv_dy), (1,))
    dx1, gn2_r = _run_kernel(
        dx_rms_fast[2],
        (SD((T, D), BF), SD((256, D), F32)),
        (ez_e, w_up, x1, n2.astype(BF)[None, :], dy, s_dy, inv_dy),
        (1.0, 0, 0, 0),
    )
    g_n2 = jnp.sum(gn2_r, axis=0)

    # 3. o bwd (direct (T, D) layout; reuse s_dy scale — 3584x E5M2 headroom avoids 42MB max scan!)
    g_o = _run_kernel(dw_n1p[2], SD((D, D), F32), (dx1, a_bf, s_dy, inv_dy), (0,))
    da = _run_kernel(dx_o_k[2], SD((T, D), BF), (dx1, w_o, s_dy, inv_dy), ())

    # 4. local_attn bwd (TNI=1, TNL=1, TND=1, TNZ=1, TNA=2, TNE=1 — NO TNT=1!)
    D_l = jnp.sum((da.astype(F32) * a_f32).reshape(T, int(H), int(hd)), axis=-1)
    D_all = D_l.T.reshape(int(H) * T, 1)
    if use_f8_ab:
        # Scale down by 4x (effective target ~4.0) so dS16 = 16 * P * (dO*s_da@V - D_qs) stays << 57344 (e5m2 max)!
        dq_f32, dk_bf, dv_bf = _run_kernel(
            bwd_attn[2],
            (SD((T, D), F32), SD((T, D), BF), SD((T, D), BF)),
            (q_eff, k_r, v_td, mm, il, D_all, da, s_dy * F32(0.25), inv_dy * F32(4.0)),
            (int(H), int(T), int(window)),
        )
    else:
        dq_f32, dk_bf, dv_bf = _run_kernel(
            bwd_attn[2],
            (SD((T, D), F32), SD((T, D), BF), SD((T, D), BF)),
            (q_eff, k_r, v_td, mm, il, D_all, da),
            (int(H), int(T), int(window)),
        )

    # 5. fused inv-RoPE + quant -> dqkv_e (T, 3D) (reuse s_dy — avoids 168MB max scan!)
    cos, sin = _prims.rope_cs(T, int(hd), float(rope_base))
    q_mul = float(attn_gain) * sc_a
    dqkv_e = _run_kernel(
        irope_k[2],
        SD((T, 3 * D), FP8),
        (dq_f32, dk_bf, dv_bf, cos, sin, s_dy),
        (int(H), int(hd), q_mul),
    )

    # 6. qkv + n1 RMSNorm + residual bwd
    g_qkv = _run_kernel(dw_n1p[2], SD((3 * D, D), F32), (dqkv_e, x_n1, s_dy, inv_dy), (1,))
    dx, gn1_r = _run_kernel(
        dx_qkv_k[2],
        (SD((T, D), BF), SD((256, D), F32)),
        (dqkv_e, w_qkv, x0, n1.astype(BF)[None, :], dx1, inv_dy),
        (1.0,),
    )
    g_n1 = jnp.sum(gn1_r, axis=0)
    return (
        dx[None].astype(x0.dtype),
        g_n1.astype(n1.dtype),
        g_qkv.astype(w_qkv.dtype),
        g_o.astype(w_o.dtype),
        g_n2.astype(n2.dtype),
        g_up.astype(w_up.dtype),
        g_down.astype(w_down.dtype),
    )


final_block_fp8_nki.defvjp(_final_block_fp8_fwd, _final_block_fp8_bwd)
