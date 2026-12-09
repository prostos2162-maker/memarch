"""NKI LNC=2 ядра для хвоста на Trainium2 (100% f32-точність, без зниження f32):
  • local_attn_nki: каузальна локальна увага FWD+BWD (f32 softmax, f32 P·v, f32 dv/dq/dk, без HBM-розливів s/p/ds);
  • chunk_ce_frozen_w_nki: однопрохідний потоковий Flash-CE для замороженого W (рідкісна частина, W читається раз);
  • chunk_ce_top_frozen_w_nki: однопрохідний Flash-CE + апаратний top-8 (max8 + nc_find_index8) для короткого словника.

На CPU без прапорця компілятора автоматично використовує точний JAX f32-еталон (block_attn_opt / _onepass_*)."""
import functools
import math
import os

import jax

from . import nki_serial
import jax.numpy as jnp

BF = jnp.bfloat16
F32 = jnp.float32

_FORCE_NKI_HLO = False
_KERNELS = None


def enable_nki_hlo():
    """Дозволяє трасування NKI-викликів у HLO на хості CPU (для компіляції через neuronx-cc --target trn2)."""
    global _FORCE_NKI_HLO
    os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
    os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    from jax.interpreters import mlir
    import nki.framework.jax as nfj
    mlir.register_lowering(nfj.nki_call_p, nfj.lower_nki_call, platform="cpu")
    _FORCE_NKI_HLO = True


def disable_nki_hlo():
    global _FORCE_NKI_HLO
    _FORCE_NKI_HLO = False


def nki_active():
    return _FORCE_NKI_HLO or jax.default_backend() == "neuron"


def _get_kernels():
    global _KERNELS
    if os.environ.get("TNS", "0") in ("1", "2", "3"):
        # TNS=1: ті самі ядра зі статичними циклами (nl.sequential_range) і прямими зрізами (tail_nki_static)
        from . import tail_nki_static
        return tail_nki_static._get_kernels()
    if _KERNELS is not None:
        return _KERNELS
    import nki
    import nki.language as nl
    import nki.isa as nisa

    @nki_serial.serial      # паралельні потоки run_jobs: трасування NKI — глобальний стан (nki_serial)
    @nki.jit
    def nki_local_attn_fwd_all(q_eff, k_pad, v_pad, H: int, T: int, window: int):
        """LNC=2 Local Flash-Attention FWD для всіх H голів (H//2 голів на NC, вкладений fori_loop, повний f32).
        q_eff: (H*T, hd) bf16, k_pad/v_pad: (H*(T + window), hd) bf16 (зліва доповнені window нулями)."""
        HT, hd = q_eff.shape
        T_pad = T + window
        n_prgs = nl.num_programs(0)
        prg_id = nl.program_id(0)
        H_loc = H // n_prgs
        h_off = prg_id * H_loc

        BK = 512 if (window >= 512 and T >= 512) else 128
        R = BK // 128
        nb_k = BK // 128
        n_d128 = hd // 128
        n_w_blks = window // BK + 1

        o_bf16 = nl.ndarray((HT, hd), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        o_f32 = nl.ndarray((HT, hd), dtype=nl.float32, buffer=nl.shared_hbm)
        m_out = nl.ndarray((HT, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        inv_l_out = nl.ndarray((HT, 1), dtype=nl.float32, buffer=nl.shared_hbm)

        row_iota = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.iota(dst=row_iota, pattern=[[1, 1]], offset=0, channel_multiplier=1)
        g_off_sbuf = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)

        def head_body(h_idx):
            q_head = h_idx * T
            k_head = h_idx * T_pad
            nisa.memset(dst=g_off_sbuf, value=0.0)

            def g_body(g_off):
                q_idx = q_head + g_off
                k_idx = k_head + g_off

                Q_T = nl.ndarray((128, R, n_d128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                for r in nl.affine_range(R):
                    q_row = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.dma_copy(dst=q_row, src=q_eff.ap(pattern=[[hd, 128], [1, hd]],
                                                          offset=r * 128 * hd,
                                                          scalar_offset=q_idx, indirect_dim=0))
                    for dt in nl.affine_range(n_d128):
                        tp = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                        nisa.nc_transpose(dst=tp, data=q_row[0:128, dt * 128:(dt + 1) * 128])
                        nisa.tensor_copy(dst=Q_T[0:128, r, dt, 0:128], src=tp)

                m_acc = nl.ndarray((128, R), dtype=nl.float32, buffer=nl.sbuf)
                l_acc = nl.ndarray((128, R), dtype=nl.float32, buffer=nl.sbuf)
                o_acc = nl.ndarray((128, R, hd), dtype=nl.float32, buffer=nl.sbuf)
                nisa.memset(dst=m_acc, value=-1e20)
                nisa.memset(dst=l_acc, value=0.0)
                nisa.memset(dst=o_acc, value=0.0)

                t0_min = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=t0_min, data=g_off_sbuf, op0=nl.subtract, operand0=float(window - 1), reverse0=True)

                for dk in range(n_w_blks):
                    K_T = nl.ndarray((128, n_d128, BK), dtype=nl.bfloat16, buffer=nl.sbuf)
                    V_f32 = nl.ndarray((128, nb_k, hd), dtype=nl.float32, buffer=nl.sbuf)
                    for kb in nl.affine_range(nb_k):
                        k_row = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                        nisa.dma_copy(dst=k_row, src=k_pad.ap(pattern=[[hd, 128], [1, hd]],
                                                              offset=(dk * BK + kb * 128) * hd,
                                                              scalar_offset=k_idx, indirect_dim=0))
                        for dt in nl.affine_range(n_d128):
                            tp = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                            nisa.nc_transpose(dst=tp, data=k_row[0:128, dt * 128:(dt + 1) * 128])
                            nisa.tensor_copy(dst=K_T[0:128, dt, kb * 128:(kb + 1) * 128], src=tp)
                        v_bf = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                        nisa.dma_copy(dst=v_bf, src=v_pad.ap(pattern=[[hd, 128], [1, hd]],
                                                             offset=(dk * BK + kb * 128) * hd,
                                                             scalar_offset=k_idx, indirect_dim=0))
                        nisa.tensor_copy(dst=V_f32[0:128, kb, 0:hd], src=v_bf)

                    for r in nl.affine_range(R):
                        s_p = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.psum)
                        for dt in nl.affine_range(n_d128):
                            nisa.nc_matmul(dst=s_p, stationary=Q_T[0:128, r, dt, 0:128], moving=K_T[0:128, dt, 0:BK])
                        t1 = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_scalar(dst=t1, data=row_iota, op0=nl.add, operand0=float(r * 128))
                        b0 = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_tensor(dst=b0, data1=t0_min, data2=t1, op=nl.maximum)
                        nisa.tensor_scalar(dst=b0, data=b0, op0=nl.subtract, operand0=float(dk * BK))
                        b1 = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_scalar(dst=b1, data=row_iota, op0=nl.add, operand0=float(r * 128 + window - dk * BK))

                        s_s = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
                        mc = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.range_select(dst=s_s, on_true_tile=s_p,
                                          comp_op0=nl.greater, comp_op1=nl.less_equal,
                                          bound0=b0, bound1=b1,
                                          reduce_res=mc, reduce_op=nl.maximum,
                                          range_start=0, on_false_value=-3.4028235e+38)

                        m_new = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_tensor(dst=m_new, data1=m_acc[0:128, r:r + 1], data2=mc, op=nl.maximum)
                        neg_m_new = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_scalar(dst=neg_m_new, data=m_new, op0=nl.multiply, operand0=-1.0)
                        a_old = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.activation(dst=a_old, op=nl.exp, data=m_acc[0:128, r:r + 1], bias=neg_m_new)
                        nisa.tensor_copy(dst=m_acc[0:128, r:r + 1], src=m_new)

                        e_s = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
                        sc_l = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.activation_reduce(dst=e_s, op=nl.exp, data=s_s, bias=neg_m_new,
                                               reduce_op=nl.add, reduce_res=sc_l)
                        nisa.tensor_scalar(dst=l_acc[0:128, r:r + 1], data=l_acc[0:128, r:r + 1],
                                           op0=nl.multiply, operand0=a_old, op1=nl.add, operand1=sc_l)

                        e_T = nl.ndarray((128, nb_k, 128), dtype=nl.float32, buffer=nl.sbuf)
                        for kb in nl.affine_range(nb_k):
                            tp = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.psum)
                            nisa.nc_transpose(dst=tp, data=e_s[0:128, kb * 128:(kb + 1) * 128])
                            nisa.tensor_copy(dst=e_T[0:128, kb, 0:128], src=tp)
                        o_p = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.psum)
                        for kb in nl.affine_range(nb_k):
                            nisa.nc_matmul(dst=o_p, stationary=e_T[0:128, kb, 0:128], moving=V_f32[0:128, kb, 0:hd])
                        nisa.scalar_tensor_tensor(dst=o_acc[0:128, r, 0:hd], data=o_acc[0:128, r, 0:hd],
                                                  op0=nl.multiply, operand0=a_old, op1=nl.add, operand1=o_p)

                for r in nl.affine_range(R):
                    inv_l = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.reciprocal(dst=inv_l, data=l_acc[0:128, r:r + 1])
                    of = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=of, data=o_acc[0:128, r, 0:hd], op0=nl.multiply, operand0=inv_l)
                    ob = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=ob, src=of)
                    nisa.dma_copy(dst=o_f32.ap(pattern=[[hd, 128], [1, hd]], offset=r * 128 * hd,
                                               scalar_offset=q_idx, indirect_dim=0), src=of)
                    nisa.dma_copy(dst=o_bf16.ap(pattern=[[hd, 128], [1, hd]], offset=r * 128 * hd,
                                                scalar_offset=q_idx, indirect_dim=0), src=ob)
                    nisa.dma_copy(dst=m_out.ap(pattern=[[1, 128], [1, 1]], offset=r * 128,
                                               scalar_offset=q_idx, indirect_dim=0), src=m_acc[0:128, r:r + 1])
                    nisa.dma_copy(dst=inv_l_out.ap(pattern=[[1, 128], [1, 1]], offset=r * 128,
                                                   scalar_offset=q_idx, indirect_dim=0), src=inv_l)

                nisa.tensor_scalar(dst=g_off_sbuf, data=g_off_sbuf, op0=nl.add, operand0=float(BK))

            nl.fori_loop(0, T, g_body, step=BK)

        nl.fori_loop(h_off, h_off + H_loc, head_body)
        return o_bf16, o_f32, m_out, inv_l_out

    @nki_serial.serial      # паралельні потоки run_jobs: трасування NKI — глобальний стан (nki_serial)
    @nki.jit
    def nki_local_attn_bwd_all(q_pad, k, v, m_pad, inv_l_pad, D_pad, do_pad, H: int, T: int, window: int):
        """LNC=2 Local Flash-Attention BWD для всіх H голів (100% f32 dv/dq/dk, без розливів s/p/dp/ds)."""
        HT, hd = k.shape
        T_pad = T + window
        HT_pad = H * T_pad
        n_prgs = nl.num_programs(0)
        prg_id = nl.program_id(0)
        H_loc = H // n_prgs
        h_off = prg_id * H_loc

        BK = 512 if (window >= 512 and T >= 512) else 128
        nb_k = BK // 128
        n_d128 = hd // 128
        n_q_win = (window + BK) // 128

        dq_out = nl.ndarray((HT_pad, hd), dtype=nl.float32, buffer=nl.shared_hbm)
        dk_out = nl.ndarray((HT, hd), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        dv_out = nl.ndarray((HT, hd), dtype=nl.bfloat16, buffer=nl.shared_hbm)

        row_iota = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.iota(dst=row_iota, pattern=[[1, 1]], offset=0, channel_multiplier=1)

        z_tile = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=z_tile, value=0.0)

        def zero_dq(t_off):
            nisa.dma_copy(dst=dq_out.ap(pattern=[[hd, 128], [1, hd]], offset=0,
                                        scalar_offset=t_off, indirect_dim=0), src=z_tile)

        nl.fori_loop(h_off * T_pad, (h_off + H_loc) * T_pad, zero_dq, step=128)

        def head_body(h_idx):
            q_head = h_idx * T_pad
            k_head = h_idx * T

            def k_body(k_off):
                q_idx = q_head + k_off
                k_idx = k_head + k_off

                K_T = nl.ndarray((128, n_d128, BK), dtype=nl.bfloat16, buffer=nl.sbuf)
                V_T = nl.ndarray((128, n_d128, BK), dtype=nl.bfloat16, buffer=nl.sbuf)
                K_f32 = nl.ndarray((128, nb_k, hd), dtype=nl.float32, buffer=nl.sbuf)
                for kb in nl.affine_range(nb_k):
                    k_row = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.dma_copy(dst=k_row, src=k.ap(pattern=[[hd, 128], [1, hd]], offset=kb * 128 * hd,
                                                      scalar_offset=k_idx, indirect_dim=0))
                    nisa.tensor_copy(dst=K_f32[0:128, kb, 0:hd], src=k_row)
                    v_row = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.dma_copy(dst=v_row, src=v.ap(pattern=[[hd, 128], [1, hd]], offset=kb * 128 * hd,
                                                      scalar_offset=k_idx, indirect_dim=0))
                    for dt in nl.affine_range(n_d128):
                        tp_k = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                        nisa.nc_transpose(dst=tp_k, data=k_row[0:128, dt * 128:(dt + 1) * 128])
                        nisa.tensor_copy(dst=K_T[0:128, dt, kb * 128:(kb + 1) * 128], src=tp_k)
                        tp_v = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                        nisa.nc_transpose(dst=tp_v, data=v_row[0:128, dt * 128:(dt + 1) * 128])
                        nisa.tensor_copy(dst=V_T[0:128, dt, kb * 128:(kb + 1) * 128], src=tp_v)

                dk_acc = nl.ndarray((128, nb_k, hd), dtype=nl.float32, buffer=nl.sbuf)
                dv_acc = nl.ndarray((128, nb_k, hd), dtype=nl.float32, buffer=nl.sbuf)
                nisa.memset(dst=dk_acc, value=0.0)
                nisa.memset(dst=dv_acc, value=0.0)

                for dq_i in range(n_q_win):
                    q_rel = dq_i * 128
                    q_bf = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                    do_bf = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.dma_copy(dst=q_bf, src=q_pad.ap(pattern=[[hd, 128], [1, hd]], offset=q_rel * hd,
                                                         scalar_offset=q_idx, indirect_dim=0))
                    nisa.dma_copy(dst=do_bf, src=do_pad.ap(pattern=[[hd, 128], [1, hd]], offset=q_rel * hd,
                                                           scalar_offset=q_idx, indirect_dim=0))
                    q_f32 = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.sbuf)
                    do_f32 = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=q_f32, src=q_bf)
                    nisa.tensor_copy(dst=do_f32, src=do_bf)

                    m_q = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    inv_l_q = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    D_q = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.dma_copy(dst=m_q, src=m_pad.ap(pattern=[[1, 128], [1, 1]], offset=q_rel,
                                                        scalar_offset=q_idx, indirect_dim=0))
                    nisa.dma_copy(dst=inv_l_q, src=inv_l_pad.ap(pattern=[[1, 128], [1, 1]], offset=q_rel,
                                                                scalar_offset=q_idx, indirect_dim=0))
                    nisa.dma_copy(dst=D_q, src=D_pad.ap(pattern=[[1, 128], [1, 1]], offset=q_rel,
                                                        scalar_offset=q_idx, indirect_dim=0))

                    q_T = nl.ndarray((128, n_d128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                    do_T = nl.ndarray((128, n_d128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                    for dt in nl.affine_range(n_d128):
                        tp_q = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                        nisa.nc_transpose(dst=tp_q, data=q_bf[0:128, dt * 128:(dt + 1) * 128])
                        nisa.tensor_copy(dst=q_T[0:128, dt, 0:128], src=tp_q)
                        tp_do = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                        nisa.nc_transpose(dst=tp_do, data=do_bf[0:128, dt * 128:(dt + 1) * 128])
                        nisa.tensor_copy(dst=do_T[0:128, dt, 0:128], src=tp_do)

                    s_p = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.psum)
                    for dt in nl.affine_range(n_d128):
                        nisa.nc_matmul(dst=s_p, stationary=q_T[0:128, dt, 0:128], moving=K_T[0:128, dt, 0:BK])
                    is_edge = (dq_i < nb_k) or (dq_i >= window // 128)
                    s_s = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
                    if is_edge:
                        b0 = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                        b1 = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_scalar(dst=b0, data=row_iota, op0=nl.add, operand0=float(q_rel - window))
                        nisa.tensor_scalar(dst=b1, data=row_iota, op0=nl.add, operand0=float(q_rel))
                        nisa.range_select(dst=s_s, on_true_tile=s_p,
                                          comp_op0=nl.greater, comp_op1=nl.less_equal,
                                          bound0=b0, bound1=b1,
                                          range_start=0, on_false_value=-3.4028235e+38)
                    else:
                        nisa.tensor_copy(dst=s_s, src=s_p)

                    neg_m = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=neg_m, data=m_q, op0=nl.multiply, operand0=-1.0)
                    p_s = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation(dst=p_s, op=nl.exp, data=s_s, bias=neg_m)
                    nisa.tensor_scalar(dst=p_s, data=p_s, op0=nl.multiply, operand0=inv_l_q)

                    for kb in nl.affine_range(nb_k):
                        dv_p = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.psum)
                        nisa.nc_matmul(dst=dv_p, stationary=p_s[0:128, kb * 128:(kb + 1) * 128], moving=do_f32)
                        nisa.tensor_tensor(dst=dv_acc[0:128, kb, 0:hd], data1=dv_acc[0:128, kb, 0:hd], data2=dv_p, op=nl.add)

                    dp_p = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.psum)
                    for dt in nl.affine_range(n_d128):
                        nisa.nc_matmul(dst=dp_p, stationary=do_T[0:128, dt, 0:128], moving=V_T[0:128, dt, 0:BK])

                    ds_s = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.scalar_tensor_tensor(dst=ds_s, data=dp_p, op0=nl.subtract, operand0=D_q,
                                              op1=nl.multiply, operand1=p_s)

                    for kb in nl.affine_range(nb_k):
                        dk_p = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.psum)
                        nisa.nc_matmul(dst=dk_p, stationary=ds_s[0:128, kb * 128:(kb + 1) * 128], moving=q_f32)
                        nisa.tensor_tensor(dst=dk_acc[0:128, kb, 0:hd], data1=dk_acc[0:128, kb, 0:hd], data2=dk_p, op=nl.add)

                    ds_T = nl.ndarray((128, nb_k, 128), dtype=nl.float32, buffer=nl.sbuf)
                    for kb in nl.affine_range(nb_k):
                        tp_ds = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.psum)
                        nisa.nc_transpose(dst=tp_ds, data=ds_s[0:128, kb * 128:(kb + 1) * 128])
                        nisa.tensor_copy(dst=ds_T[0:128, kb, 0:128], src=tp_ds)
                    dq_p = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.psum)
                    for kb in nl.affine_range(nb_k):
                        nisa.nc_matmul(dst=dq_p, stationary=ds_T[0:128, kb, 0:128], moving=K_f32[0:128, kb, 0:hd])

                    dq_cur = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.dma_copy(dst=dq_cur, src=dq_out.ap(pattern=[[hd, 128], [1, hd]], offset=q_rel * hd,
                                                            scalar_offset=q_idx, indirect_dim=0))
                    nisa.tensor_tensor(dst=dq_cur, data1=dq_cur, data2=dq_p, op=nl.add)
                    nisa.dma_copy(dst=dq_out.ap(pattern=[[hd, 128], [1, hd]], offset=q_rel * hd,
                                                scalar_offset=q_idx, indirect_dim=0), src=dq_cur)

                for kb in nl.affine_range(nb_k):
                    dk_b = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                    dv_b = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=dk_b, src=dk_acc[0:128, kb, 0:hd])
                    nisa.tensor_copy(dst=dv_b, src=dv_acc[0:128, kb, 0:hd])
                    nisa.dma_copy(dst=dk_out.ap(pattern=[[hd, 128], [1, hd]], offset=kb * 128 * hd,
                                                scalar_offset=k_idx, indirect_dim=0), src=dk_b)
                    nisa.dma_copy(dst=dv_out.ap(pattern=[[hd, 128], [1, hd]], offset=kb * 128 * hd,
                                                scalar_offset=k_idx, indirect_dim=0), src=dv_b)

            nl.fori_loop(0, T, k_body, step=BK)

        nl.fori_loop(h_off, h_off + H_loc, head_body)
        return dq_out, dk_out, dv_out

    @nki_serial.serial      # паралельні потоки run_jobs: трасування NKI — глобальний стан (nki_serial)
    @nki.jit
    def nki_ce_onepass_dyn(h, W, b):
        """LNC=2 однопрохідний потоковий Flash-CE (для рідкісної частини: W читається раз)."""
        N, D = h.shape
        V, _ = W.shape
        n_prgs = nl.num_programs(0)
        prg_id = nl.program_id(0)
        N_loc = N // n_prgs
        n_off = prg_id * N_loc

        BV = 512 if V >= 512 else 128
        nb_v = BV // 128
        n_d128 = D // 128
        n_d512 = D // 512
        n_v_full = V // BV
        rem_v = V - n_v_full * BV

        n_r_tot = N_loc // 128
        R = 1
        for cand_r in (6, 5, 4, 2, 1):
            if n_r_tot % cand_r == 0:
                R = cand_r
                break

        out_lse = nl.ndarray((N, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        out_wbar = nl.ndarray((N, D), dtype=nl.float32, buffer=nl.shared_hbm)

        def g_body(g_off):
            h_T = nl.ndarray((128, R, n_d128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
            for r in nl.affine_range(R):
                h_row = nl.ndarray((128, D), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=h_row, src=h.ap(pattern=[[D, 128], [1, D]], offset=r * 128 * D,
                                                  scalar_offset=g_off, indirect_dim=0))
                for dt in nl.affine_range(n_d128):
                    tp = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                    nisa.nc_transpose(dst=tp, data=h_row[0:128, dt * 128:(dt + 1) * 128])
                    nisa.tensor_copy(dst=h_T[0:128, r, dt, 0:128], src=tp)

            m_acc = nl.ndarray((128, R), dtype=nl.float32, buffer=nl.sbuf)
            s_lse = nl.ndarray((128, R), dtype=nl.float32, buffer=nl.sbuf)
            s_w = nl.ndarray((128, R), dtype=nl.float32, buffer=nl.sbuf)
            w_acc = nl.ndarray((128, R, n_d512, 512), dtype=nl.float32, buffer=nl.sbuf)
            nisa.memset(dst=m_acc, value=-1e20)
            nisa.memset(dst=s_lse, value=0.0)
            nisa.memset(dst=s_w, value=0.0)
            nisa.memset(dst=w_acc, value=0.0)

            b_q = nl.ndarray((32, BV), dtype=nl.float32, buffer=nl.sbuf)
            nisa.memset(dst=b_q, value=0.0)

            def v_body(v_off):
                W_s = nl.ndarray((128, nb_v, D), dtype=nl.bfloat16, buffer=nl.sbuf)
                W_T = nl.ndarray((128, n_d128, BV), dtype=nl.bfloat16, buffer=nl.sbuf)
                for kv in nl.affine_range(nb_v):
                    nisa.dma_copy(dst=W_s[0:128, kv, 0:D],
                                  src=W.ap(pattern=[[D, 128], [1, D]], offset=kv * 128 * D,
                                           scalar_offset=v_off, indirect_dim=0))
                    for dt in nl.affine_range(n_d128):
                        tp = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                        nisa.nc_transpose(dst=tp, data=W_s[0:128, kv, dt * 128:(dt + 1) * 128])
                        nisa.tensor_copy(dst=W_T[0:128, dt, kv * 128:(kv + 1) * 128], src=tp)

                b_tile = nl.ndarray((128, BV), dtype=nl.float32, buffer=nl.sbuf)
                nisa.dma_copy(dst=b_q[0:1, 0:BV],
                              src=b.ap(pattern=[[V, 1], [1, BV]], offset=0, scalar_offset=v_off, indirect_dim=1))
                for q in nl.affine_range(4):
                    nisa.nc_stream_shuffle(dst=b_tile[q * 32:(q + 1) * 32, 0:BV], src=b_q, shuffle_mask=[0] * 32)

                for r in nl.affine_range(R):
                    lo_p = nl.ndarray((128, BV), dtype=nl.float32, buffer=nl.psum)
                    for dt in nl.affine_range(n_d128):
                        nisa.nc_matmul(dst=lo_p, stationary=h_T[0:128, r, dt, 0:128], moving=W_T[0:128, dt, 0:BV])
                    lo_s = nl.ndarray((128, BV), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=lo_s, data1=lo_p, data2=b_tile, op=nl.add)

                    mc = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_reduce(dst=mc, op=nl.maximum, data=lo_s, axis=1, keepdims=True)
                    m_new = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=m_new, data1=m_acc[0:128, r:r + 1], data2=mc, op=nl.maximum)
                    neg_m_new = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=neg_m_new, data=m_new, op0=nl.multiply, operand0=-1.0)
                    a_old = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation(dst=a_old, op=nl.exp, data=m_acc[0:128, r:r + 1], bias=neg_m_new)
                    nisa.tensor_copy(dst=m_acc[0:128, r:r + 1], src=m_new)

                    ec = nl.ndarray((128, BV), dtype=nl.float32, buffer=nl.sbuf)
                    sc_f32 = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation_reduce(dst=ec, op=nl.exp, data=lo_s, bias=neg_m_new,
                                           reduce_op=nl.add, reduce_res=sc_f32)

                    ecb = nl.ndarray((128, BV), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=ecb, src=ec)
                    sc_b = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_reduce(dst=sc_b, op=nl.add, data=ecb, axis=1, keepdims=True)

                    nisa.tensor_scalar(dst=s_lse[0:128, r:r + 1], data=s_lse[0:128, r:r + 1],
                                       op0=nl.multiply, operand0=a_old, op1=nl.add, operand1=sc_f32)
                    nisa.tensor_scalar(dst=s_w[0:128, r:r + 1], data=s_w[0:128, r:r + 1],
                                       op0=nl.multiply, operand0=a_old, op1=nl.add, operand1=sc_b)

                    ecb_T = nl.ndarray((128, nb_v, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                    for kv in nl.affine_range(nb_v):
                        tp = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                        nisa.nc_transpose(dst=tp, data=ecb[0:128, kv * 128:(kv + 1) * 128])
                        nisa.tensor_copy(dst=ecb_T[0:128, kv, 0:128], src=tp)
                    for j in nl.affine_range(n_d512):
                        wc_p = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.psum)
                        for kv in nl.affine_range(nb_v):
                            nisa.nc_matmul(dst=wc_p, stationary=ecb_T[0:128, kv, 0:128],
                                           moving=W_s[0:128, kv, j * 512:(j + 1) * 512])
                        nisa.scalar_tensor_tensor(dst=w_acc[0:128, r, j, 0:512], data=w_acc[0:128, r, j, 0:512],
                                                  op0=nl.multiply, operand0=a_old, op1=nl.add, operand1=wc_p)

            nl.fori_loop(0, n_v_full * BV, v_body, step=BV)

            if rem_v > 0:
                v_off = n_v_full * BV
                nb_r = rem_v // 128
                W_s = nl.ndarray((128, nb_r, D), dtype=nl.bfloat16, buffer=nl.sbuf)
                W_T = nl.ndarray((128, n_d128, rem_v), dtype=nl.bfloat16, buffer=nl.sbuf)
                for kv in nl.affine_range(nb_r):
                    nisa.dma_copy(dst=W_s[0:128, kv, 0:D], src=W[v_off + kv * 128:v_off + (kv + 1) * 128, 0:D])
                    for dt in nl.affine_range(n_d128):
                        tp = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                        nisa.nc_transpose(dst=tp, data=W_s[0:128, kv, dt * 128:(dt + 1) * 128])
                        nisa.tensor_copy(dst=W_T[0:128, dt, kv * 128:(kv + 1) * 128], src=tp)

                b_tile = nl.ndarray((128, rem_v), dtype=nl.float32, buffer=nl.sbuf)
                b_q_rem = nl.ndarray((32, rem_v), dtype=nl.float32, buffer=nl.sbuf)
                nisa.memset(dst=b_q_rem, value=0.0)
                nisa.dma_copy(dst=b_q_rem[0:1, 0:rem_v], src=b[0:1, v_off:v_off + rem_v])
                for q in nl.affine_range(4):
                    nisa.nc_stream_shuffle(dst=b_tile[q * 32:(q + 1) * 32, 0:rem_v], src=b_q_rem, shuffle_mask=[0] * 32)

                for r in nl.affine_range(R):
                    lo_p = nl.ndarray((128, rem_v), dtype=nl.float32, buffer=nl.psum)
                    for dt in nl.affine_range(n_d128):
                        nisa.nc_matmul(dst=lo_p, stationary=h_T[0:128, r, dt, 0:128], moving=W_T[0:128, dt, 0:rem_v])
                    lo_s = nl.ndarray((128, rem_v), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=lo_s, data1=lo_p, data2=b_tile, op=nl.add)

                    mc = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_reduce(dst=mc, op=nl.maximum, data=lo_s, axis=1, keepdims=True)
                    m_new = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=m_new, data1=m_acc[0:128, r:r + 1], data2=mc, op=nl.maximum)
                    neg_m_new = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=neg_m_new, data=m_new, op0=nl.multiply, operand0=-1.0)
                    a_old = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation(dst=a_old, op=nl.exp, data=m_acc[0:128, r:r + 1], bias=neg_m_new)
                    nisa.tensor_copy(dst=m_acc[0:128, r:r + 1], src=m_new)

                    ec = nl.ndarray((128, rem_v), dtype=nl.float32, buffer=nl.sbuf)
                    sc_f32 = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation_reduce(dst=ec, op=nl.exp, data=lo_s, bias=neg_m_new,
                                           reduce_op=nl.add, reduce_res=sc_f32)

                    ecb = nl.ndarray((128, rem_v), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=ecb, src=ec)
                    sc_b = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_reduce(dst=sc_b, op=nl.add, data=ecb, axis=1, keepdims=True)

                    nisa.tensor_scalar(dst=s_lse[0:128, r:r + 1], data=s_lse[0:128, r:r + 1],
                                       op0=nl.multiply, operand0=a_old, op1=nl.add, operand1=sc_f32)
                    nisa.tensor_scalar(dst=s_w[0:128, r:r + 1], data=s_w[0:128, r:r + 1],
                                       op0=nl.multiply, operand0=a_old, op1=nl.add, operand1=sc_b)

                    ecb_T = nl.ndarray((128, nb_r, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                    for kv in nl.affine_range(nb_r):
                        tp = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                        nisa.nc_transpose(dst=tp, data=ecb[0:128, kv * 128:(kv + 1) * 128])
                        nisa.tensor_copy(dst=ecb_T[0:128, kv, 0:128], src=tp)
                    for j in nl.affine_range(n_d512):
                        wc_p = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.psum)
                        for kv in nl.affine_range(nb_r):
                            nisa.nc_matmul(dst=wc_p, stationary=ecb_T[0:128, kv, 0:128],
                                           moving=W_s[0:128, kv, j * 512:(j + 1) * 512])
                        nisa.scalar_tensor_tensor(dst=w_acc[0:128, r, j, 0:512], data=w_acc[0:128, r, j, 0:512],
                                                  op0=nl.multiply, operand0=a_old, op1=nl.add, operand1=wc_p)

            for r in nl.affine_range(R):
                log_s = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=log_s, op=nl.log, data=s_lse[0:128, r:r + 1])
                nisa.tensor_tensor(dst=log_s, data1=log_s, data2=m_acc[0:128, r:r + 1], op=nl.add)
                nisa.dma_copy(dst=out_lse.ap(pattern=[[1, 128], [1, 1]], offset=r * 128,
                                             scalar_offset=g_off, indirect_dim=0), src=log_s)
                inv_sw = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.reciprocal(dst=inv_sw, data=s_w[0:128, r:r + 1])
                for j in nl.affine_range(n_d512):
                    wb = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=wb, data=w_acc[0:128, r, j, 0:512], op0=nl.multiply, operand0=inv_sw)
                    nisa.dma_copy(dst=out_wbar.ap(pattern=[[D, 128], [1, 512]], offset=r * 128 * D + j * 512,
                                                  scalar_offset=g_off, indirect_dim=0), src=wb)

        nl.fori_loop(n_off, n_off + N_loc, g_body, step=R * 128)
        return out_lse, out_wbar

    @nki_serial.serial      # паралельні потоки run_jobs: трасування NKI — глобальний стан (nki_serial)
    @nki.jit
    def nki_short_ce_top8_kernel(h, W):
        """LNC=2 однопрохідний Flash-CE + поблоковий f32 top-8 (max8 + nc_find_index8) для короткого словника."""
        N, D = h.shape
        K, _ = W.shape
        n_prgs = nl.num_programs(0)
        prg_id = nl.program_id(0)
        N_loc = N // n_prgs
        n_off = prg_id * N_loc

        BV = 512
        nb_v = BV // 128
        n_d128 = D // 128
        n_d512 = D // 512
        n_v = K // BV
        n_top = n_v * 8

        n_r_tot = N_loc // 128
        R = 4 if (n_r_tot % 4 == 0) else (2 if (n_r_tot % 2 == 0) else 1)

        out_m = nl.ndarray((N, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        out_lse = nl.ndarray((N, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        out_lse_w = nl.ndarray((N, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        out_wbar = nl.ndarray((N, D), dtype=nl.float32, buffer=nl.shared_hbm)
        out_topv = nl.ndarray((N, n_top), dtype=nl.float32, buffer=nl.shared_hbm)
        out_topi = nl.ndarray((N, n_top), dtype=nl.uint32, buffer=nl.shared_hbm)

        def g_body(g_off):
            h_T = nl.ndarray((128, R, n_d128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
            for r in nl.affine_range(R):
                h_row = nl.ndarray((128, D), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=h_row, src=h.ap(pattern=[[D, 128], [1, D]], offset=r * 128 * D,
                                                  scalar_offset=g_off, indirect_dim=0))
                for dt in nl.affine_range(n_d128):
                    tp = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                    nisa.nc_transpose(dst=tp, data=h_row[0:128, dt * 128:(dt + 1) * 128])
                    nisa.tensor_copy(dst=h_T[0:128, r, dt, 0:128], src=tp)

            m_acc = nl.ndarray((128, R), dtype=nl.float32, buffer=nl.sbuf)
            s_lse = nl.ndarray((128, R), dtype=nl.float32, buffer=nl.sbuf)
            s_w = nl.ndarray((128, R), dtype=nl.float32, buffer=nl.sbuf)
            w_acc = nl.ndarray((128, R, n_d512, 512), dtype=nl.float32, buffer=nl.sbuf)
            top_v = nl.ndarray((128, R, n_top), dtype=nl.float32, buffer=nl.sbuf)
            top_i = nl.ndarray((128, R, n_top), dtype=nl.uint32, buffer=nl.sbuf)
            nisa.memset(dst=m_acc, value=-1e20)
            nisa.memset(dst=s_lse, value=0.0)
            nisa.memset(dst=s_w, value=0.0)
            nisa.memset(dst=w_acc, value=0.0)

            for v in range(n_v):
                v_off = v * BV
                W_s = nl.ndarray((128, nb_v, D), dtype=nl.bfloat16, buffer=nl.sbuf)
                W_T = nl.ndarray((128, n_d128, BV), dtype=nl.bfloat16, buffer=nl.sbuf)
                for kv in nl.affine_range(nb_v):
                    nisa.dma_copy(dst=W_s[0:128, kv, 0:D],
                                  src=W[v_off + kv * 128:v_off + (kv + 1) * 128, 0:D])
                    for dt in nl.affine_range(n_d128):
                        tp = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                        nisa.nc_transpose(dst=tp, data=W_s[0:128, kv, dt * 128:(dt + 1) * 128])
                        nisa.tensor_copy(dst=W_T[0:128, dt, kv * 128:(kv + 1) * 128], src=tp)

                for r in nl.affine_range(R):
                    lo_p = nl.ndarray((128, BV), dtype=nl.float32, buffer=nl.psum)
                    for dt in nl.affine_range(n_d128):
                        nisa.nc_matmul(dst=lo_p, stationary=h_T[0:128, r, dt, 0:128], moving=W_T[0:128, dt, 0:BV])
                    lo_s = nl.ndarray((128, BV), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=lo_s, src=lo_p)

                    tv8 = nl.ndarray((128, 8), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.max8(dst=tv8, src=lo_s)
                    ti8 = nl.ndarray((128, 8), dtype=nl.uint32, buffer=nl.sbuf)
                    nisa.nc_find_index8(dst=ti8, data=lo_s, vals=tv8)
                    nisa.tensor_copy(dst=top_v[0:128, r, v * 8:(v + 1) * 8], src=tv8)
                    if v_off > 0:
                        nisa.tensor_scalar(dst=top_i[0:128, r, v * 8:(v + 1) * 8], data=ti8, op0=nl.add, operand0=v_off)
                    else:
                        nisa.tensor_copy(dst=top_i[0:128, r, v * 8:(v + 1) * 8], src=ti8)

                    m_new = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=m_new, data1=m_acc[0:128, r:r + 1], data2=tv8[0:128, 0:1], op=nl.maximum)
                    neg_m_new = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=neg_m_new, data=m_new, op0=nl.multiply, operand0=-1.0)
                    a_old = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation(dst=a_old, op=nl.exp, data=m_acc[0:128, r:r + 1], bias=neg_m_new)
                    nisa.tensor_copy(dst=m_acc[0:128, r:r + 1], src=m_new)

                    ec = nl.ndarray((128, BV), dtype=nl.float32, buffer=nl.sbuf)
                    sc_f32 = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation_reduce(dst=ec, op=nl.exp, data=lo_s, bias=neg_m_new,
                                           reduce_op=nl.add, reduce_res=sc_f32)

                    ecb = nl.ndarray((128, BV), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=ecb, src=ec)
                    sc_b = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_reduce(dst=sc_b, op=nl.add, data=ecb, axis=1, keepdims=True)

                    nisa.tensor_scalar(dst=s_lse[0:128, r:r + 1], data=s_lse[0:128, r:r + 1],
                                       op0=nl.multiply, operand0=a_old, op1=nl.add, operand1=sc_f32)
                    nisa.tensor_scalar(dst=s_w[0:128, r:r + 1], data=s_w[0:128, r:r + 1],
                                       op0=nl.multiply, operand0=a_old, op1=nl.add, operand1=sc_b)

                    ecb_T = nl.ndarray((128, nb_v, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                    for kv in nl.affine_range(nb_v):
                        tp = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                        nisa.nc_transpose(dst=tp, data=ecb[0:128, kv * 128:(kv + 1) * 128])
                        nisa.tensor_copy(dst=ecb_T[0:128, kv, 0:128], src=tp)
                    for j in nl.affine_range(n_d512):
                        wc_p = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.psum)
                        for kv in nl.affine_range(nb_v):
                            nisa.nc_matmul(dst=wc_p, stationary=ecb_T[0:128, kv, 0:128],
                                           moving=W_s[0:128, kv, j * 512:(j + 1) * 512])
                        nisa.scalar_tensor_tensor(dst=w_acc[0:128, r, j, 0:512], data=w_acc[0:128, r, j, 0:512],
                                                  op0=nl.multiply, operand0=a_old, op1=nl.add, operand1=wc_p)

            for r in nl.affine_range(R):
                nisa.dma_copy(dst=out_m.ap(pattern=[[1, 128], [1, 1]], offset=r * 128,
                                           scalar_offset=g_off, indirect_dim=0), src=m_acc[0:128, r:r + 1])
                log_s = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=log_s, op=nl.log, data=s_lse[0:128, r:r + 1])
                nisa.tensor_tensor(dst=log_s, data1=log_s, data2=m_acc[0:128, r:r + 1], op=nl.add)
                nisa.dma_copy(dst=out_lse.ap(pattern=[[1, 128], [1, 1]], offset=r * 128,
                                             scalar_offset=g_off, indirect_dim=0), src=log_s)
                log_sw = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=log_sw, op=nl.log, data=s_w[0:128, r:r + 1])
                nisa.tensor_tensor(dst=log_sw, data1=log_sw, data2=m_acc[0:128, r:r + 1], op=nl.add)
                nisa.dma_copy(dst=out_lse_w.ap(pattern=[[1, 128], [1, 1]], offset=r * 128,
                                               scalar_offset=g_off, indirect_dim=0), src=log_sw)
                inv_sw = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.reciprocal(dst=inv_sw, data=s_w[0:128, r:r + 1])
                for j in nl.affine_range(n_d512):
                    wb = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=wb, data=w_acc[0:128, r, j, 0:512], op0=nl.multiply, operand0=inv_sw)
                    nisa.dma_copy(dst=out_wbar.ap(pattern=[[D, 128], [1, 512]], offset=r * 128 * D + j * 512,
                                                  scalar_offset=g_off, indirect_dim=0), src=wb)
                nisa.dma_copy(dst=out_topv.ap(pattern=[[n_top, 128], [1, n_top]], offset=r * 128 * n_top,
                                              scalar_offset=g_off, indirect_dim=0), src=top_v[0:128, r, 0:n_top])
                nisa.dma_copy(dst=out_topi.ap(pattern=[[n_top, 128], [1, n_top]], offset=r * 128 * n_top,
                                              scalar_offset=g_off, indirect_dim=0), src=top_i[0:128, r, 0:n_top])

        nl.fori_loop(n_off, n_off + N_loc, g_body, step=R * 128)
        return out_m, out_lse, out_lse_w, out_wbar, out_topv, out_topi

    _KERNELS = (nki_local_attn_fwd_all, nki_local_attn_bwd_all, nki_ce_onepass_dyn, nki_short_ce_top8_kernel)
    return _KERNELS


# ------------------------------------------------------------------ JAX wrappers (custom_vjp)

def _attn_eligible(q, k, v, window):
    if not nki_active():
        return False
    B, H, T, hd = q.shape
    sc = 1.0 / math.sqrt(hd)
    m2 = math.log2(sc)
    pow2 = abs(m2 - round(m2)) < 1e-12
    return (pow2 and q.dtype == k.dtype == v.dtype == BF
            and H % 2 == 0 and T > window and window >= 512
            and window % 512 == 0 and T % 512 == 0 and hd % 128 == 0)


@functools.partial(jax.custom_vjp, nondiff_argnums=(3,))
def _local_attn_nki_impl(q, k, v, window):
    return _local_attn_nki_fwd(q, k, v, window)[0]


def _local_attn_nki_fwd(q, k, v, window):
    ks = _get_kernels()
    # TNS=3: двопрохідна увага вперед (tail_nki_static.nki_local_attn_fwd_2p) — та сама математика, без перемасштабувань
    fwd_all = ks[6] if os.environ.get("TNS", "0") == "3" else ks[0]
    B, H, T, hd = q.shape
    BH = B * H
    T_pad = T + window
    sc = 1.0 / math.sqrt(hd)
    q_eff = q * jnp.asarray(sc, q.dtype)
    if _tni():
        # TNI=1 (tail_nki_static): (T, BH·hd) без доповнень; перестановки скорочуються з оберненими у викликача
        tl = lambda a: a.transpose(2, 0, 1, 3).reshape(T, BH * hd)
        ql, kl, vl = tl(q_eff), tl(k), tl(v)
        ob, of, mm, il = fwd_all[2](ql, kl, vl, BH, T, window)
        un = lambda a: a.reshape(T, B, H, hd).transpose(1, 2, 0, 3)
        return un(ob), (ql, kl, vl, of, mm.reshape(B, H, T, 1), il.reshape(B, H, T, 1))
    z_pad = jnp.zeros((BH, window, hd), BF)
    q_2d = q_eff.reshape(BH * T, hd)
    k_pad = jnp.concatenate([z_pad, k.reshape(BH, T, hd)], axis=1).reshape(BH * T_pad, hd)
    v_pad = jnp.concatenate([z_pad, v.reshape(BH, T, hd)], axis=1).reshape(BH * T_pad, hd)
    ob, of, mm, il = fwd_all[2](q_2d, k_pad, v_pad, BH, T, window)
    o_bf16 = ob.reshape(B, H, T, hd)
    o_f32 = of.reshape(B, H, T, hd)
    m_all = mm.reshape(B, H, T, 1)
    il_all = il.reshape(B, H, T, 1)
    return o_bf16, (q_eff, k, v, o_f32, m_all, il_all)


def _tni():
    return os.environ.get("TNS", "0") == "3" and os.environ.get("TNI", "0") == "1"


def _local_attn_nki_bwd(window, res, g):
    bwd_all = _get_kernels()[1]
    q_eff, k, v, o_f32, m_all, il_all = res
    if _tni():
        ql, kl, vl, ofl = q_eff, k, v, o_f32
        B, H, T = m_all.shape[0], m_all.shape[1], m_all.shape[2]
        BH = B * H
        hd = ql.shape[1] // BH
        sc = 1.0 / math.sqrt(hd)
        dol = g.astype(BF).transpose(2, 0, 1, 3).reshape(T, BH * hd)
        D_l = jnp.sum((dol.astype(F32) * ofl).reshape(T, BH, hd), axis=-1)            # (T, BH)
        D_all = D_l.T.reshape(BH * T, 1)
        dq_p, dk_2d, dv_2d = bwd_all[2](ql, kl, vl, m_all.reshape(BH * T, 1), il_all.reshape(BH * T, 1), D_all, dol,
                                        BH, T, window)
        un = lambda a: a.reshape(T, B, H, hd).transpose(1, 2, 0, 3)
        if os.environ.get("TNT", "0") == "1":      # виходи (BH·hd, T): перестановка скорочується з матмулом QKV назад
            unt = lambda a: a.reshape(B, H, hd, T).transpose(0, 1, 3, 2)
            return (unt(dq_p) * jnp.float32(sc)).astype(BF), unt(dk_2d), unt(dv_2d)
        if os.environ.get("TNL", "0") == "1":
            return (un(dq_p) * jnp.float32(sc)).astype(BF), un(dk_2d), un(dv_2d)
        T_pad = T + window
        dq = (dq_p.reshape(B, H, T_pad, hd)[:, :, :T, :] * jnp.float32(sc)).astype(BF)
        return dq, dk_2d.reshape(B, H, T, hd), dv_2d.reshape(B, H, T, hd)
    B, H, T, hd = q_eff.shape
    BH = B * H
    T_pad = T + window
    sc = 1.0 / math.sqrt(hd)
    do_bf = g.astype(BF)
    D_all = jnp.sum(do_bf.astype(F32) * o_f32, axis=-1, keepdims=True)
    z_bf = jnp.zeros((BH, window, hd), BF)
    z_f1 = jnp.zeros((BH, window, 1), F32)
    q_pad = jnp.concatenate([q_eff.reshape(BH, T, hd), z_bf], axis=1).reshape(BH * T_pad, hd)
    do_pad = jnp.concatenate([do_bf.reshape(BH, T, hd), z_bf], axis=1).reshape(BH * T_pad, hd)
    m_pad = jnp.concatenate([m_all.reshape(BH, T, 1), z_f1], axis=1).reshape(BH * T_pad, 1)
    il_pad = jnp.concatenate([il_all.reshape(BH, T, 1), z_f1], axis=1).reshape(BH * T_pad, 1)
    D_pad = jnp.concatenate([D_all.reshape(BH, T, 1), z_f1], axis=1).reshape(BH * T_pad, 1)
    dq_p, dk_2d, dv_2d = bwd_all[2](
        q_pad, k.reshape(BH * T, hd), v.reshape(BH * T, hd), m_pad, il_pad, D_pad, do_pad, BH, T, window
    )
    if os.environ.get("TNS", "0") == "3" and os.environ.get("TNL", "0") == "1":
        # TNL=1 (tail_nki_static): виходи (T, BH·hd); перестановка в (B,H,T,hd) тут скорочується з оберненою у викликача
        tl = lambda a: a.reshape(T, B, H, hd).transpose(1, 2, 0, 3)
        return (tl(dq_p) * jnp.float32(sc)).astype(BF), tl(dk_2d), tl(dv_2d)
    dq = (dq_p.reshape(B, H, T_pad, hd)[:, :, :T, :] * jnp.float32(sc)).astype(BF)
    return dq, dk_2d.reshape(B, H, T, hd), dv_2d.reshape(B, H, T, hd)


_local_attn_nki_impl.defvjp(_local_attn_nki_fwd, _local_attn_nki_bwd)


def local_attn_nki(q, k, v, window, block_r=4):
    """NKI LNC=2 локальна увага (f32) з прозорим відкатом до block_attn_opt на CPU/малих формах."""
    if _attn_eligible(q, k, v, window):
        return _local_attn_nki_impl(q, k, v, window)
    from . import attn as _attn
    return _attn.block_attn_opt(q, k, v, window, block_r)


# ------------------------------------------------------------------ NKI Flash-CE (frozen W)

@functools.partial(jax.custom_vjp, nondiff_argnums=(4,))
def _chunk_ce_frozen_w_nki_impl(h, W, b, y, ch):
    return _chunk_ce_frozen_w_nki_fwd(h, W, b, y, ch)[0]


def _chunk_ce_frozen_w_nki_fwd(h, W, b, y, ch):
    ce_dyn = _get_kernels()[2]
    hb, Wb, bf = h.astype(BF), W.astype(BF), b.astype(F32)
    lse_2d, w_bar = ce_dyn[2](hb, Wb, bf[None, :])
    lse = lse_2d[:, 0]
    Wy = Wb[y]
    ly = (hb.astype(F32) * Wy.astype(F32)).sum(-1) + bf[y]
    return (lse, ly), (w_bar, Wy, jnp.zeros((), h.dtype), jnp.zeros((), W.dtype), jnp.zeros((), b.dtype),
                       W.shape, b.shape)


def _chunk_ce_frozen_w_nki_bwd(ch, res, g):
    w_bar, Wy, hz, wz, bz, w_sh, b_sh = res
    g_lse, g_ly = g
    dh = g_lse[:, None].astype(F32) * w_bar + g_ly[:, None].astype(F32) * Wy.astype(F32)
    return (dh.astype(hz.dtype), jnp.broadcast_to(wz, w_sh), jnp.broadcast_to(bz, b_sh), None)


_chunk_ce_frozen_w_nki_impl.defvjp(_chunk_ce_frozen_w_nki_fwd, _chunk_ce_frozen_w_nki_bwd)


def chunk_ce_frozen_w_nki(h, W, b, y, ch):
    N, D = h.shape
    V = W.shape[0]
    if nki_active() and N % 256 == 0 and D % 512 == 0 and V >= 512 and V % 128 == 0:
        return _chunk_ce_frozen_w_nki_impl(h, W, b, y, ch)
    from . import ce as _ce
    return _ce.chunk_ce_frozen_w(h, W, b, y, ch)


@functools.partial(jax.custom_vjp, nondiff_argnums=(3, 5))
def _chunk_ce_top_frozen_w_nki_impl(h, Ws_short, w_rare, prior0, y, k):
    return _chunk_ce_top_frozen_w_nki_fwd(h, Ws_short, w_rare, prior0, y, k)[0]


def _chunk_ce_top_frozen_w_nki_fwd(h, Ws_short, w_rare, prior0, y, k, _kernel=None):
    hb = h.astype(BF)
    Wb = Ws_short.astype(BF)
    wr = w_rare.astype(BF)
    K = Wb.shape[0]
    if _kernel is None:
        short_top8 = _get_kernels()[3]
        _kernel = short_top8[2]
    _ko = _kernel(hb, Wb)
    m_s2, lse_s2, lse_w2, wbar_s, tv_all, ti_all = _ko[:6]
    ly_k = _ko[6][:, 0] if len(_ko) > 6 else None      # TNJ: логіт цілі з ядра
    m_s, lse_s, lse_w = m_s2[:, 0], lse_s2[:, 0], lse_w2[:, 0]
    lo_r = (hb.astype(F32) * wr.astype(F32)).sum(-1) + jnp.float32(prior0)
    lse = jnp.logaddexp(lse_s, lo_r)
    m_all = jnp.maximum(m_s, lo_r)
    eb_r = jnp.exp(lo_r - m_all).astype(BF).astype(F32)
    s_bs = jnp.exp(lse_w - m_all)
    alpha = eb_r / (s_bs + eb_r)
    if os.environ.get("TNW", "0") == "1":
        # TNW=1 (агент хвоста, 24.11): w̄ = (1−α)·w̄_s + α·wr не матеріалізується тут (84 МБ f32 запису+читання),
        # а рахується тим самим виразом у bwd, злитим з dh — побітово те саме
        w_bar = (wbar_s, alpha)
    else:
        w_bar = (jnp.float32(1.0) - alpha)[:, None] * wbar_s + alpha[:, None] * wr.astype(F32)
    if k > 0:
        # 06.12 (OOB trn_1206_1411, MODULE 11676… = txt.tail_fast, Pool-інструкції 2904–3310 = рядки 896/897):
        # рядок tv_all з NaN дає argmax, що на trn2 повертає n (нема елемента == max) → take_along_axis за межею →
        # «scatter/gather out-of-bound» і зависання колективів. NaN → -1e30 і j у [0, n-1]: для скінченних рядків
        # побітово те саме (NaN там нема, j завжди < n); для зіпсованого рядка — валідний індекс замість OOB.
        cur = jnp.where(jnp.isnan(tv_all), jnp.float32(-1e30), tv_all)
        tvs, tis = [], []
        cols = jnp.arange(cur.shape[1], dtype=jnp.int32)[None, :]
        ti32 = ti_all.astype(jnp.int32)
        for _ in range(k):
            j = jnp.clip(jnp.argmax(cur, axis=-1).astype(jnp.int32), 0, cur.shape[1] - 1)
            tvs.append(jnp.take_along_axis(cur, j[:, None], 1)[:, 0])
            tis.append(jnp.take_along_axis(ti32, j[:, None], 1)[:, 0])
            cur = jnp.where(cols == j[:, None], jnp.float32(-1e30), cur)
        tv = jnp.stack(tvs, axis=-1)
        # 06.12 (trn_1206_1612, MODULE 11309…, Pool I-2341…2344 = ce.py:850 → bwd Wb[ti]): для NaN-рядка логітів
        # nc_find_index8 повертає сміттєвий номер → вибірка рядків голови у bwd поза межами. Валідні ti ∈ [0, K-1] — без змін.
        ti = jnp.clip(jnp.stack(tis, axis=-1), 0, K - 1)
    else:
        tv = jnp.zeros((hb.shape[0], 0), F32)
        ti = jnp.zeros((hb.shape[0], 0), jnp.int32)
    is_r = y == K
    if ly_k is not None:
        ly_s = ly_k
    else:
        _yi = jnp.minimum(y, K - 1)
        if nki_active() and os.environ.get("TNS", "0") == "3" and hb.shape[0] % 256 == 0 and hb.shape[1] % 512 == 0:
            from trn import fish_nki as _fk_s
            Wy = _fk_s.gather_rows[2](Wb, _yi.reshape(-1, 1).astype(jnp.int32))
        else:
            Wy = Wb[_yi]
        ly_s = (hb.astype(F32) * Wy.astype(F32)).sum(-1)
    ly = jnp.where(is_r, lo_r, ly_s)
    return (lse, ly, tv, ti), (Wb, wr, y, ti, w_bar, jnp.zeros((), h.dtype),
                               jnp.zeros((), Ws_short.dtype), jnp.zeros((), w_rare.dtype))


def _chunk_ce_top_frozen_w_nki_bwd(prior0, k, res, g):
    Wb, wr, y, ti, w_bar, hz, wz, wrz = res
    g_lse, g_ly, g_tv = g[0], g[1], g[2].astype(F32)
    K = Wb.shape[0]
    if isinstance(w_bar, tuple):        # TNW=1
        wbar_s, alpha = w_bar
        w_bar = (jnp.float32(1.0) - alpha)[:, None] * wbar_s + alpha[:, None] * wr.astype(F32)
    if (os.environ.get("TNS", "0") == "3" and os.environ.get("TNK", "0") == "1" and k > 0 and hz.dtype == BF
            and w_bar.shape[0] % 256 == 0):
        # TNK=1 (агент хвоста, 24.11): той самий dh одним NKI-ядром (рядки W непрямим DMA), побітово як нижче
        kb = _get_kernels()[7]
        N_, D_ = w_bar.shape
        is_r = y == K
        col = lambda a: a.astype(F32).reshape(N_, 1)
        dh = kb[2](Wb, jnp.broadcast_to(wr.astype(BF)[None, :], (128, D_)), w_bar.astype(F32),
                   jnp.minimum(y, K - 1).astype(jnp.int32).reshape(N_, 1), col(is_r), col(g_lse), col(g_ly),
                   ti.astype(jnp.int32), g_tv)
        return (dh, jnp.broadcast_to(wz, Wb.shape), jnp.broadcast_to(wrz, wr.shape), None)
    dh = g_lse[:, None].astype(F32) * w_bar
    is_r = y == K
    Wy = jnp.where(is_r[:, None], wr[None, :], Wb[jnp.minimum(y, K - 1)])
    dh = dh + g_ly[:, None].astype(F32) * Wy.astype(F32)
    if k > 0:
        for j in range(ti.shape[1]):
            dh = dh + g_tv[:, j:j + 1] * Wb[ti[:, j]].astype(F32)
    return (dh.astype(hz.dtype), jnp.broadcast_to(wz, Wb.shape), jnp.broadcast_to(wrz, wr.shape), None)


_chunk_ce_top_frozen_w_nki_impl.defvjp(_chunk_ce_top_frozen_w_nki_fwd, _chunk_ce_top_frozen_w_nki_bwd)


def chunk_ce_top_frozen_w_nki(h, Ws_short, w_rare, prior0, y, k):
    N, D = h.shape
    K = Ws_short.shape[0]
    if nki_active() and N % 256 == 0 and D % 512 == 0 and K % 512 == 0 and 0 <= k <= 8:
        return _chunk_ce_top_frozen_w_nki_impl(h, Ws_short, w_rare, prior0, y, k)
    from . import ce as _ce
    return _ce.chunk_ce_top_frozen_w(h, Ws_short, w_rare, prior0, y, k)


# ------------------------------------------------------------------ CE з готовим W.T (tail_ce_wt, TNS=2)
# Голова заморожена → W.T (і рядки/транспонування короткого словника) рахуються раз поза кроком (trn/meshstep2);
# ядра беруть W.T тайлами через DMA замість транспонувань W на PE. Математика й порядок операцій ті самі.

def _kernels_t():
    ks = _get_kernels()
    assert len(ks) >= 6, "tail_ce_wt потребує TNS=2 (tail_nki_static)"
    return ks


@functools.partial(jax.custom_vjp, nondiff_argnums=(5,))
def _ce_fw_t_impl(h, W, WT, b, y, ch):
    return _ce_fw_t_fwd(h, W, WT, b, y, ch)[0]


def _ce_fw_t_fwd(h, W, WT, b, y, ch):
    ce_t = _kernels_t()[4]
    hb, Wb, bf = h.astype(BF), W.astype(BF), b.astype(F32)
    lse_2d, w_bar = ce_t[2](hb, Wb, WT.astype(BF), bf[None, :])
    lse = lse_2d[:, 0]
    Wy = Wb[y]
    ly = (hb.astype(F32) * Wy.astype(F32)).sum(-1) + bf[y]
    return (lse, ly), (w_bar, Wy, jnp.zeros((), h.dtype), jnp.zeros((), W.dtype), jnp.zeros((), WT.dtype),
                       jnp.zeros((), b.dtype), W.shape, WT.shape, b.shape)


def _ce_fw_t_bwd(ch, res, g):
    w_bar, Wy, hz, wz, wtz, bz, w_sh, wt_sh, b_sh = res
    g_lse, g_ly = g
    dh = g_lse[:, None].astype(F32) * w_bar + g_ly[:, None].astype(F32) * Wy.astype(F32)
    return (dh.astype(hz.dtype), jnp.broadcast_to(wz, w_sh), jnp.broadcast_to(wtz, wt_sh), jnp.broadcast_to(bz, b_sh), None)


_ce_fw_t_impl.defvjp(_ce_fw_t_fwd, _ce_fw_t_bwd)


def chunk_ce_frozen_w_nki_t(h, W, WT, b, y, ch):
    N, D = h.shape
    V = W.shape[0]
    if nki_active() and N % 256 == 0 and D % 512 == 0 and V >= 512 and V % 128 == 0 and WT.shape == (D, V):
        return _ce_fw_t_impl(h, W, WT, b, y, ch)
    return chunk_ce_frozen_w_nki(h, W, b, y, ch)


@functools.partial(jax.custom_vjp, nondiff_argnums=(4, 6))
def _ce_top_t_impl(h, Ws_short, Ws_T, w_rare, prior0, y, k):
    return _ce_top_t_fwd(h, Ws_short, Ws_T, w_rare, prior0, y, k)[0]


def _ce_top_t_fwd(h, Ws_short, Ws_T, w_rare, prior0, y, k):
    short_t = _kernels_t()[5]
    out, res = _chunk_ce_top_frozen_w_nki_fwd(h, Ws_short, w_rare, prior0, y, k,
                                              _kernel=(lambda hb, Wb: _kernels_t()[11][2](hb, Wb, Ws_T.astype(BF), y.astype(F32)[:, None]))
                                              if os.environ.get("TNJ", "0") == "1" else
                                              (lambda hb, Wb: short_t[2](hb, Wb, Ws_T.astype(BF))))
    return out, (res, jnp.zeros((), Ws_T.dtype), Ws_T.shape)


def _ce_top_t_bwd(prior0, k, res, g):
    res0, wtz, wt_sh = res
    dh, dws, dwr, _ = _chunk_ce_top_frozen_w_nki_bwd(prior0, k, res0, g)
    return dh, dws, jnp.broadcast_to(wtz, wt_sh), dwr, None


_ce_top_t_impl.defvjp(_ce_top_t_fwd, _ce_top_t_bwd)


def chunk_ce_top_frozen_w_nki_t(h, Ws_short, Ws_T, w_rare, prior0, y, k):
    N, D = h.shape
    K = Ws_short.shape[0]
    if (nki_active() and N % 256 == 0 and D % 512 == 0 and K % 512 == 0 and 0 <= k <= 8
            and Ws_T.shape == (D, K)):
        return _ce_top_t_impl(h, Ws_short, Ws_T, w_rare, prior0, y, k)
    return chunk_ce_top_frozen_w_nki(h, Ws_short, w_rare, prior0, y, k)


# --tail_ce_nr: рідкісна CE лише по рядках поза коротким словником (W_nr = W[nr_ids], nr_ids — усі ids, крім sv_ids;
# кошик V-1 лишається з маскою −1e4). Рядки короткого словника мають маску −1e4: exp(lo − 1e4 − m) = 0 точно у f32,
# тож lse і w_bar ті самі (без 8192 нульових доданків); ly — з повної W і повної маски, як було.

@functools.partial(jax.custom_vjp, nondiff_argnums=(7, 8))
def _ce_nr_impl(h, W, Wn, WnT, bn, b, y, ch, wy_is_pre=False):
    return _ce_nr_fwd(h, W, Wn, WnT, bn, b, y, ch, wy_is_pre)[0]


def _ce_nr_fwd(h, W, Wn, WnT, bn, b, y, ch, wy_is_pre=False):
    ce_t = _kernels_t()[4]
    hb, Wb, bf = h.astype(BF), W.astype(BF), b.astype(F32)
    lse_2d, w_bar = ce_t[2](hb, Wn.astype(BF), WnT.astype(BF), bn.astype(F32)[None, :])
    lse = lse_2d[:, 0]
    Wy = Wb if wy_is_pre else Wb[y]
    ly = (hb.astype(F32) * Wy.astype(F32)).sum(-1) + bf[y]
    z = lambda a: jnp.zeros((), a.dtype)
    return (lse, ly), (w_bar, Wy, z(h), (z(W), z(Wn), z(WnT), z(bn), z(b)), (W.shape, Wn.shape, WnT.shape, bn.shape, b.shape))


def _ce_nr_bwd(ch, wy_is_pre, res, g):
    w_bar, Wy, hz, zs, shs = res
    g_lse, g_ly = g
    dh = g_lse[:, None].astype(F32) * w_bar + g_ly[:, None].astype(F32) * Wy.astype(F32)
    return (dh.astype(hz.dtype),) + tuple(jnp.broadcast_to(zz, sh) for zz, sh in zip(zs, shs)) + (None,)


_ce_nr_impl.defvjp(_ce_nr_fwd, _ce_nr_bwd)


def chunk_ce_frozen_w_nki_nr(h, W, Wn, WnT, bn, b, y, ch, wy_is_pre=False):
    N, D = h.shape
    Vn = Wn.shape[0]
    if nki_active() and N % 256 == 0 and D % 512 == 0 and Vn >= 512 and Vn % 128 == 0 and WnT.shape == (D, Vn):
        return _ce_nr_impl(h, W, Wn, WnT, bn, b, y, ch, wy_is_pre)
    return chunk_ce_frozen_w_nki(h, W, b, y, ch)


# ------------------------------------------------------------------ TNF8=1: FP8 double_row Tail CE helpers & Rare NR

F8E = jnp.float8_e4m3


def pow2_scale(m, top=7):
    """2^(top - e) (e — показник frexp(m)): степінь 2, що переводить m у [2^(top-1), 2^top); 1 для m ≤ 0 / inf / NaN.
    05.12 (OOB trn_1205_2149): БЕЗ frexp/ldexp/bitcast. neuronx-cc 2.28 хибно компілює цілочисельні операції frexp
    (shift_right_arithmetic int32 → 0 у BIRSim після компіляції), тож frexp давав e = -126 і масштаб 2^133 = inf →
    1/(sx·su) = 0 → NaN у fwd_ffn8 → h = NaN (eval 45.8614) → argmax(NaN) → OOB у tail_nki:896. bitcast int→f32 теж
    компілюється як числове перетворення. Тут лише множення на точні степені 2, порівняння і select: двійковий пошук
    показника (спершу зменшити, поки m·s ≥ 2^top, потім збільшити, поки m·s·2^j < 2^top). Результат побітово той самий,
    що й frexp/ldexp (перевірено BIRSim після neuronx-cc на 0, <0, inf, NaN, 1e-30 … 3e38)."""
    m = m.astype(F32)
    ok = (m > 0) & jnp.isfinite(m)
    ms = jnp.where(ok, m, F32(1.0))
    hi = F32(2.0 ** top)
    s = jnp.ones_like(ms)
    for j in (64, 32, 16, 8, 4, 2, 1):
        s = jnp.where(ms * s >= hi, s * F32(2.0 ** -j), s)
    for j in (64, 32, 16, 8, 4, 2, 1):
        s = jnp.where(ms * s * F32(2.0 ** j) < hi, s * F32(2.0 ** j), s)
    return jnp.where(ok, s, F32(1.0))


def _p2(m, top=7):
    """2^(top - e): power-of-2 scale mapping max m into [2^(top-1), 2^top) (див. pow2_scale)."""
    return pow2_scale(m, top)


def _q8_rows(x):
    """Per-row power-of-2 FP8 e4m3 quantization. -> (x8, 1/scale (N, 1) f32)."""
    s = _p2(jnp.max(jnp.abs(x), axis=-1, keepdims=True).astype(F32), 7)
    return (x.astype(F32) * s).astype(F8E), (F32(1.0) / s).astype(F32)


@functools.partial(jax.custom_vjp, nondiff_argnums=(8, 9))
def _ce_nr_f8_impl(h, W, Wn8, WnT8, isw_sc, bn, b, y, ch, wy_is_pre=False):
    return _ce_nr_f8_fwd(h, W, Wn8, WnT8, isw_sc, bn, b, y, ch, wy_is_pre)[0]


def _ce_nr_f8_fwd(h, W, Wn8, WnT8, isw_sc, bn, b, y, ch, wy_is_pre=False):
    ce_f8 = _kernels_t()[12]
    hb, Wb, bf = h.astype(BF), W.astype(BF), b.astype(F32)
    h8, ish = _q8_rows(hb)
    isw_v = isw_sc.astype(F32).reshape(())
    lse_2d, w_bar = ce_f8[2](h8.T, Wn8, WnT8, bn.astype(F32)[None, :],
                             (ish * isw_v).astype(F32), jnp.broadcast_to(isw_v, (128, 1)))
    lse = lse_2d[:, 0]
    Wy = Wb if wy_is_pre else Wb[y]
    ly = (hb.astype(F32) * Wy.astype(F32)).sum(-1) + bf[y]
    z = lambda a: jnp.zeros((), a.dtype)
    return (lse, ly), (w_bar, Wy, z(h),
                       (z(W), z(Wn8), z(WnT8), z(isw_sc), z(bn), z(b)),
                       (W.shape, Wn8.shape, WnT8.shape, isw_sc.shape, bn.shape, b.shape))


def _ce_nr_f8_bwd(ch, wy_is_pre, res, g):
    w_bar, Wy, hz, zs, shs = res
    g_lse, g_ly = g
    dh = g_lse[:, None].astype(F32) * w_bar + g_ly[:, None].astype(F32) * Wy.astype(F32)
    return (dh.astype(hz.dtype),) + tuple(jnp.broadcast_to(zz, sh) for zz, sh in zip(zs, shs)) + (None,)


_ce_nr_f8_impl.defvjp(_ce_nr_f8_fwd, _ce_nr_f8_bwd)


def chunk_ce_frozen_w_nki_nr_f8(h, W, Wn8, WnT8, isw_sc, bn, b, y, ch, wy_is_pre=False):
    N, D = h.shape
    if Wn8.ndim == 3:
        Vn = Wn8.shape[0] * Wn8.shape[1]
        wt_ok = (Wn8.shape[1] == 256 and WnT8.shape == (Wn8.shape[0], D, 256))
    else:
        Vn = Wn8.shape[0]
        wt_ok = (WnT8.shape == (D, Vn))
    if (nki_active() and os.environ.get("TNS", "0") == "3"
            and N % 256 == 0 and D % 512 == 0 and Vn >= 512 and Vn % 128 == 0 and wt_ok):
        return _ce_nr_f8_impl(h, W, Wn8, WnT8, isw_sc, bn, b, y, ch, wy_is_pre)
    return chunk_ce_frozen_w_nki(h, W, b, y, ch)


DW_RARE_F8_SCALE = 16384.0 if os.environ.get("RHU", "0") == "1" else 65536.0


@functools.partial(jax.custom_vjp, nondiff_argnums=(6,))
def _ce_full_f8_impl(h, W_grad_tag, W8, isw_sc, b, y, ch):
    return _ce_full_f8_fwd(h, W_grad_tag, W8, isw_sc, b, y, ch)[0]


def _ce_full_f8_fwd(h, W_grad_tag, W8, isw_sc, b, y, ch):
    ks = _kernels_t()
    ce_save, tr_f8 = ks[15], ks[18]
    hb, bf = h.astype(BF), b.astype(F32)
    h8, ish = _q8_rows(hb)
    isw_v = isw_sc.astype(F32).reshape(())
    WT8 = tr_f8[2](W8)
    lse_2d, w_bar, e8_all, m_all = ce_save[2](
        h8.T, W8, WT8, bf[None, :], (ish * isw_v).astype(F32), jnp.broadcast_to(isw_v, (128, 1))
    )
    lse = lse_2d[:, 0]
    if nki_active() and os.environ.get("TNS", "0") == "3" and h.shape[0] % 256 == 0 and h.shape[1] % 512 == 0:
        from trn import fish_nki as _fk_w
        Wy = (_fk_w.gather_rows[2](W8, y.astype(jnp.int32).reshape(-1, 1)).astype(F32) * isw_v).astype(BF)
    else:
        Wy = (W8[y].astype(F32) * isw_v).astype(BF)
    ly = (hb.astype(F32) * Wy.astype(F32)).sum(-1) + bf[y]
    z = lambda a: jnp.zeros((), a.dtype)
    return (lse, ly), (
        h8, ish, lse, w_bar, Wy, e8_all, m_all, y,
        z(h), z(W_grad_tag), (z(W8), z(isw_sc), z(b)), (W8.shape, isw_sc.shape, b.shape),
    )


def _ce_full_f8_bwd(ch, res, g):
    h8, ish, lse, w_bar, Wy, e8_all, m_all, y, hz, wz, zs, shs = res
    g_lse, g_ly = g[0].astype(F32), g[1].astype(F32)
    dh = (g_lse[:, None] * w_bar + g_ly[:, None] * Wy.astype(F32)).astype(hz.dtype)
    ish1 = ish[:, 0]
    s_g = _p2(jnp.max((jnp.abs(g_lse) + jnp.abs(g_ly)) * ish1), 12)
    ish_sg = (ish1 * s_g).astype(F32)
    out_f8 = int(wz.dtype == jnp.float8_e5m2)
    sc_out = F32(DW_RARE_F8_SCALE) if out_f8 else F32(1.0)
    isg_128 = jnp.broadcast_to((sc_out / s_g).astype(F32), (128, 1))
    glse_s = (g_lse * ish_sg * F32(1.0 / 128.0))[:, None]
    gly_s = (g_ly * ish_sg)[:, None]
    dw_k = _kernels_t()[16]
    dW_rare = dw_k[2](h8, e8_all, m_all, (-lse)[:, None], glse_s, y.astype(F32)[:, None], gly_s, isg_128, out_f8)
    return (dh, dW_rare.astype(wz.dtype)) + tuple(jnp.broadcast_to(zz, sh) for zz, sh in zip(zs, shs)) + (None,)


_ce_full_f8_impl.defvjp(_ce_full_f8_fwd, _ce_full_f8_bwd)


def chunk_ce_unfrozen_w_nki_f8(h, W_grad_tag, W8, isw_sc, b, y, ch):
    """TNF8=1 + RHC=0 (100% unfrozen 131K head): 1-pass saved-e8r Rare CE + 1-matmul FP8 dW_rare (0 OOM!)."""
    N, D = h.shape
    V = W8.shape[0]
    if (nki_active() and os.environ.get("TNS", "0") == "3"
            and N % 256 == 0 and D % 512 == 0 and V >= 1024 and V % 256 == 0):
        return _ce_full_f8_impl(h, W_grad_tag, W8, isw_sc, b, y, ch)
    from . import ce as _ce
    return _ce.chunk_ce(h, W_grad_tag, b, y, ch)


def sum_w_e5m2_nki(x_wm, M, W_in, scale):
    """LNC=2 zero-HBM-intermediate sum of (W_in*M, D) float8_e5m2 -> (M, D) bfloat16."""
    if nki_active() and os.environ.get("TNS", "0") == "3" and x_wm.shape[1] % 256 == 0 and M >= 128:
        return _kernels_t()[17][2](x_wm, int(M), int(W_in), float(scale))
    return (jnp.sum(x_wm.reshape(int(W_in), int(M), -1).astype(F32), axis=0) * F32(scale)).astype(BF)
