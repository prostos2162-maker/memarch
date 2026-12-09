"""RBW=1: NKI-ядро ЗВОРОТНОГО проходу поблокового Flash-RoPE Read стовбура (пара до trunk_nki.nki_rope_read_v5_blk).

Та сама математика, що _rope_blk_ref_out (вікно W без зміщення + далекі ключі зі зміщенням bm[q, own[k]]), але без
щільної f32 XLA-матриці Q×T: оцінки перераховуються в SBUF з m, 1/l ядра вперед (FlashAttention-2), множники PE — bf16
з f32-накопиченням. Виходи: dq (H·Q, hd) f32 (уже × q_scale), dk/dv по ключах [0, K_tot) (H·K_tot, hd) f32 і
dbm (H·Q, A_cols) f32 — градієнт маршрутних зміщень (= Σ dS далеких ключів кожного якоря: множення dSᵀ на one-hot
own_rel ключового блока, додане в SBUF-накопичувач рядка за динамічним стовпцем a_base блока)."""
from . import nki_serial

_K = None


def get():
    global _K
    if _K is not None:
        return _K
    import nki
    import nki.language as nl
    import nki.isa as nisa

    @nki_serial.serial
    @nki.jit
    def nki_rope_read_bwd_blk(qr_blk, kr_full, v_full, bm_blk_flat, a_base_i32, own_rel_u32, own_col_f32,
                              do_blk, m_blk, il_blk, D_blk,
                              H: int, Q: int, T_kv: int, q_global_off: int, A_cols: int, W: int, q_scale: float):
        HQ, hd = qr_blk.shape
        n_prgs = nl.num_programs(0)
        prg_id = nl.program_id(0)
        BK = 512
        R = Q // 128
        nb_k = 4
        n_d128 = hd // 128
        H_loc = H // n_prgs
        nk_cur = ((q_global_off + Q - 1) // BK) + 1
        K_tot = nk_cur * BK
        has_far_blk = (q_global_off + Q - 1 >= W)

        dq_out = nl.ndarray((HQ, hd), dtype=nl.float32, buffer=nl.shared_hbm)
        dk_out = nl.ndarray((H * K_tot, hd), dtype=nl.float32, buffer=nl.shared_hbm)
        dv_out = nl.ndarray((H * K_tot, hd), dtype=nl.float32, buffer=nl.shared_hbm)
        dbm_out = nl.ndarray((HQ, A_cols), dtype=nl.float32, buffer=nl.shared_hbm)

        row_iota = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.iota(dst=row_iota, pattern=[[1, 1]], offset=0, channel_multiplier=1)
        zero_b = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=zero_b, value=0.0)
        col_iota = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
        nisa.iota(dst=col_iota, pattern=[[1, BK]], offset=0, channel_multiplier=0)

        for lh in range(H_loc):
            h_idx = prg_id * H_loc + lh
            q_h_base = h_idx * Q
            k_h_base = h_idx * T_kv

            # --- запити, dO, m, 1/l, D цього блока
            Q_T = nl.ndarray((128, R, n_d128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
            dO_T = nl.ndarray((128, R, n_d128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
            Q_s = nl.ndarray((128, R, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
            dO_r = nl.ndarray((128, R, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
            neg_m = nl.ndarray((128, R), dtype=nl.float32, buffer=nl.sbuf)
            il_r = nl.ndarray((128, R), dtype=nl.float32, buffer=nl.sbuf)
            D_r = nl.ndarray((128, R), dtype=nl.float32, buffer=nl.sbuf)
            for r in nl.affine_range(R):
                q0 = q_h_base + r * 128
                q_row = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=q_row, src=qr_blk[q0:q0 + 128, :])
                nisa.activation(dst=Q_s[0:128, r, 0:hd], op=nl.copy, data=q_row, scale=q_scale)
                nisa.dma_copy(dst=dO_r[0:128, r, 0:hd], src=do_blk[q0:q0 + 128, :])
                for dt in nl.affine_range(n_d128):
                    tp = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                    nisa.nc_transpose(dst=tp, data=Q_s[0:128, r, dt * 128:(dt + 1) * 128])
                    nisa.tensor_copy(dst=Q_T[0:128, r, dt, 0:128], src=tp, engine=nisa.scalar_engine)
                    tp2 = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                    nisa.nc_transpose(dst=tp2, data=dO_r[0:128, r, dt * 128:(dt + 1) * 128])
                    nisa.tensor_copy(dst=dO_T[0:128, r, dt, 0:128], src=tp2, engine=nisa.vector_engine)
                mt = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.dma_copy(dst=mt, src=m_blk[q0:q0 + 128, :])
                nisa.tensor_scalar(dst=neg_m[0:128, r:r + 1], data=mt, op0=nl.multiply, operand0=-1.0)
                nisa.dma_copy(dst=il_r[0:128, r:r + 1], src=il_blk[q0:q0 + 128, :])
                nisa.dma_copy(dst=D_r[0:128, r:r + 1], src=D_blk[q0:q0 + 128, :])

            dq_acc = nl.ndarray((128, R, hd), dtype=nl.float32, buffer=nl.sbuf)
            nisa.memset(dst=dq_acc, value=0.0)
            if has_far_blk:
                dbm_acc = nl.ndarray((128, R * A_cols), dtype=nl.float32, buffer=nl.sbuf)
                nisa.memset(dst=dbm_acc, value=0.0)
                BM_k = nl.ndarray((128, R, 512), dtype=nl.float32, buffer=nl.sbuf)
                nisa.memset(dst=BM_k[0:128, 0:R, 511:512], value=-1e20)
                q_bm_sbuf = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
                nisa.memset(dst=q_bm_sbuf, value=q_h_base * A_cols)

            for ki in range(nk_cur):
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
                    # one-hot own_rel ключів (ключі на розділах): oh[k, c] = (own_rel[k] == c), c < 511
                    own_c = nl.ndarray((128, nb_k), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.dma_copy(dst=own_c, src=own_col_f32.ap(pattern=[[1, 128], [128, nb_k]], offset=k_off))
                    OH = nl.ndarray((128, nb_k, BK), dtype=nl.bfloat16, buffer=nl.sbuf)
                    for kb in nl.affine_range(nb_k):
                        nisa.tensor_scalar(dst=OH[0:128, kb, 0:BK], data=col_iota, op0=nl.equal,
                                           operand0=own_c[0:128, kb:kb + 1])

                K_T = nl.ndarray((128, n_d128, BK), dtype=nl.bfloat16, buffer=nl.sbuf)
                V_T = nl.ndarray((128, n_d128, BK), dtype=nl.bfloat16, buffer=nl.sbuf)
                K_r = nl.ndarray((128, nb_k, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                for kb in nl.affine_range(nb_k):
                    nisa.dma_copy(dst=K_r[0:128, kb, 0:hd], src=kr_full[k_idx + kb * 128:k_idx + (kb + 1) * 128, :])
                    v_row = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.dma_copy(dst=v_row, src=v_full[k_idx + kb * 128:k_idx + (kb + 1) * 128, :])
                    for dt in nl.affine_range(n_d128):
                        tp = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                        nisa.nc_transpose(dst=tp, data=K_r[0:128, kb, dt * 128:(dt + 1) * 128])
                        nisa.tensor_copy(dst=K_T[0:128, dt, kb * 128:(kb + 1) * 128], src=tp, engine=nisa.scalar_engine)
                        tv = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                        nisa.nc_transpose(dst=tv, data=v_row[0:128, dt * 128:(dt + 1) * 128])
                        nisa.tensor_copy(dst=V_T[0:128, dt, kb * 128:(kb + 1) * 128], src=tv, engine=nisa.vector_engine)

                dk_acc = nl.ndarray((128, nb_k, hd), dtype=nl.float32, buffer=nl.sbuf)
                dv_acc = nl.ndarray((128, nb_k, hd), dtype=nl.float32, buffer=nl.sbuf)
                nisa.memset(dst=dk_acc, value=0.0)
                nisa.memset(dst=dv_acc, value=0.0)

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
                    for dt in nl.affine_range(n_d128):
                        nisa.nc_matmul(dst=s_p, stationary=Q_T[0:128, r, dt, 0:128], moving=K_T[0:128, dt, 0:k_sub])

                    b_win_hi = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=b_win_hi, data=row_iota, op0=nl.add, operand0=float(q_min_r - k_off))
                    b_far_hi = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=b_far_hi, data=b_win_hi, op0=nl.subtract, operand0=float(W))
                    if all_valid_win:
                        s_all = s_p
                    elif pure_win:
                        s_all = nl.ndarray((128, k_sub), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.range_select(dst=s_all, on_true_tile=s_p,
                                          comp_op0=nl.greater_equal, comp_op1=nl.less_equal,
                                          bound0=zero_b, bound1=b_win_hi,
                                          range_start=0, on_false_value=-3.4028235e+38)
                    else:
                        bias_r = nl.ndarray((128, k_sub), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.nc_n_gather(dst=bias_r, data=BM_k[0:128, r, 0:512], indices=own_k[0:128, 0:k_sub])
                        s_wb = nl.ndarray((128, k_sub), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_tensor(dst=s_wb, data1=s_p, data2=bias_r, op=nl.add)
                        if pure_far:
                            s_all = s_wb
                        else:
                            s_far = nl.ndarray((128, k_sub), dtype=nl.float32, buffer=nl.sbuf)
                            nisa.range_select(dst=s_far, on_true_tile=s_wb,
                                              comp_op0=nl.greater_equal, comp_op1=nl.less_equal,
                                              bound0=zero_b, bound1=b_far_hi,
                                              range_start=0, on_false_value=-3.4028235e+38)
                            s_win = nl.ndarray((128, k_sub), dtype=nl.float32, buffer=nl.sbuf)
                            nisa.range_select(dst=s_win, on_true_tile=s_p,
                                              comp_op0=nl.greater, comp_op1=nl.less_equal,
                                              bound0=b_far_hi, bound1=b_win_hi,
                                              range_start=0, on_false_value=-3.4028235e+38)
                            s_all = nl.ndarray((128, k_sub), dtype=nl.float32, buffer=nl.sbuf)
                            nisa.tensor_tensor(dst=s_all, data1=s_far, data2=s_win, op=nl.maximum)

                    # P = exp(s − m)·(1/l)
                    e_s = nl.ndarray((128, k_sub), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation(dst=e_s, op=nl.exp, data=s_all, bias=neg_m[0:128, r:r + 1])
                    P_b = nl.ndarray((128, k_sub), dtype=nl.bfloat16, buffer=nl.sbuf)
                    P_f = nl.ndarray((128, k_sub), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=P_f, data=e_s, op0=nl.multiply, operand0=il_r[0:128, r:r + 1])
                    nisa.tensor_copy(dst=P_b, src=P_f, engine=nisa.gpsimd_engine)
                    # dP = dO·Vᵀ ; dS = P·(dP − D)
                    dp = nl.ndarray((128, k_sub), dtype=nl.float32, buffer=nl.psum)
                    for dt in nl.affine_range(n_d128):
                        nisa.nc_matmul(dst=dp, stationary=dO_T[0:128, r, dt, 0:128], moving=V_T[0:128, dt, 0:k_sub])
                    dS_b = nl.ndarray((128, k_sub), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.scalar_tensor_tensor(dst=dS_b, data=dp, op0=nl.subtract, operand0=D_r[0:128, r:r + 1],
                                              op1=nl.multiply, operand1=P_f)
                    far_part = (not pure_win)
                    if far_part and not pure_far:
                        fmask = nl.ndarray((128, k_sub), dtype=nl.bfloat16, buffer=nl.sbuf)
                        nisa.tensor_scalar(dst=fmask, data=col_iota[0:128, 0:k_sub], op0=nl.less_equal,
                                           operand0=b_far_hi)
                        dSf_b = nl.ndarray((128, k_sub), dtype=nl.bfloat16, buffer=nl.sbuf)
                        nisa.tensor_tensor(dst=dSf_b, data1=dS_b, data2=fmask, op=nl.multiply)
                    else:
                        dSf_b = dS_b

                    dq_ps = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.psum)
                    if far_part:
                        dbm_ps = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.psum)
                    for kb in range(nb_sub):
                        c0 = kb * 128
                        dv_ps = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.psum)
                        nisa.nc_matmul(dst=dv_ps, stationary=P_b[0:128, c0:c0 + 128], moving=dO_r[0:128, r, 0:hd])
                        nisa.tensor_tensor(dst=dv_acc[0:128, kb, 0:hd], data1=dv_acc[0:128, kb, 0:hd], data2=dv_ps, op=nl.add)
                        dk_ps = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.psum)
                        nisa.nc_matmul(dst=dk_ps, stationary=dS_b[0:128, c0:c0 + 128], moving=Q_s[0:128, r, 0:hd])
                        nisa.tensor_tensor(dst=dk_acc[0:128, kb, 0:hd], data1=dk_acc[0:128, kb, 0:hd], data2=dk_ps, op=nl.add)
                        tpd = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                        nisa.nc_transpose(dst=tpd, data=dS_b[0:128, c0:c0 + 128])
                        dST = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                        nisa.tensor_copy(dst=dST, src=tpd, engine=nisa.scalar_engine)
                        nisa.nc_matmul(dst=dq_ps, stationary=dST, moving=K_r[0:128, kb, 0:hd])
                        if far_part:
                            if pure_far:
                                dSfT = dST
                            else:
                                tpf = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                                nisa.nc_transpose(dst=tpf, data=dSf_b[0:128, c0:c0 + 128])
                                dSfT = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                                nisa.tensor_copy(dst=dSfT, src=tpf, engine=nisa.vector_engine)
                            nisa.nc_matmul(dst=dbm_ps, stationary=dSfT, moving=OH[0:128, kb, 0:BK])
                    nisa.tensor_tensor(dst=dq_acc[0:128, r, 0:hd], data1=dq_acc[0:128, r, 0:hd], data2=dq_ps, op=nl.add)
                    if far_part:
                        dst_ap = dbm_acc.ap(pattern=[[R * A_cols, 128], [1, 511]], offset=r * A_cols,
                                            scalar_offset=ab_1, indirect_dim=1)
                        nisa.tensor_tensor(dst=dst_ap, data1=dst_ap, data2=dbm_ps[0:128, 0:511], op=nl.add)

                for kb in nl.affine_range(nb_k):
                    o0 = h_idx * K_tot + k_off + kb * 128
                    nisa.dma_copy(dst=dk_out[o0:o0 + 128, :], src=dk_acc[0:128, kb, 0:hd])
                    nisa.dma_copy(dst=dv_out[o0:o0 + 128, :], src=dv_acc[0:128, kb, 0:hd])

            for r in nl.affine_range(R):
                q0 = q_h_base + r * 128
                nisa.dma_copy(dst=dq_out[q0:q0 + 128, :], src=dq_acc[0:128, r, 0:hd])
                if has_far_blk:
                    nisa.dma_copy(dst=dbm_out[q0:q0 + 128, :], src=dbm_acc[0:128, r * A_cols:(r + 1) * A_cols])
                else:
                    zt = nl.ndarray((128, A_cols), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.memset(dst=zt, value=0.0)
                    nisa.dma_copy(dst=dbm_out[q0:q0 + 128, :], src=zt)
        return dq_out, dk_out, dv_out, dbm_out

    _K = (nki_rope_read_bwd_blk,)
    return _K


_K2 = None


def get_v2():
    """RBF=2 / RT4=1: LNC=2 NKI-ядра без транспонувань (dx/dW e5m2) та компактного Top-4 RoPE (A=2048, K=4)."""
    global _K2
    if _K2 is not None:
        return _K2
    import nki
    import nki.language as nl
    import nki.isa as nisa

    @nki_serial.serial
    @nki.jit
    def nki_dx_e5m2(g_bf, w_bf, scale_1, inv_1):
        """LNC=2 T-sharded ZERO-W-TRANSPOSE double_row FP8 dx = (g * scale) @ W * inv!"""
        T, N = g_bf.shape
        _, K = w_bf.shape
        n_prgs = nl.num_programs(0); prg_id = nl.program_id(0)
        T_loc = T // n_prgs; t_off = prg_id * T_loc
        n_n256 = N // 256
        BK = 512; NK = K // BK
        BT = 128; NT_loc = T_loc // BT

        dx_out = nl.ndarray((T, K), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        sc_s = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        inv_s = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc_s, src=scale_1.ap(pattern=[[0, 128], [1, 1]], offset=0))
        nisa.dma_copy(dst=inv_s, src=inv_1.ap(pattern=[[0, 128], [1, 1]], offset=0))

        W_e = nl.ndarray((128, n_n256, 2, NK, BK), dtype=nl.float8_e5m2, buffer=nl.sbuf)
        for ni in nl.affine_range(n_n256):
            r0 = ni * 256
            for kb in nl.affine_range(NK):
                c0 = kb * BK
                w0 = nl.ndarray((128, BK), dtype=nl.bfloat16, buffer=nl.sbuf)
                w1 = nl.ndarray((128, BK), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=w0, src=w_bf[r0:r0 + 128, c0:c0 + BK])
                nisa.dma_copy(dst=w1, src=w_bf[r0 + 128:r0 + 256, c0:c0 + BK])
                nisa.tensor_copy(dst=W_e[0:128, ni, 0, kb, 0:BK], src=w0, engine=nisa.vector_engine)
                nisa.tensor_copy(dst=W_e[0:128, ni, 1, kb, 0:BK], src=w1, engine=nisa.scalar_engine)

        for ti in nl.sequential_range(NT_loc):
            t0 = t_off + ti * BT
            G_T = nl.ndarray((128, n_n256, 2, 128), dtype=nl.float8_e5m2, buffer=nl.sbuf)
            for ni in nl.affine_range(n_n256):
                c0 = ni * 256
                g0 = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                g1 = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=g0, src=g_bf[t0:t0 + 128, c0:c0 + 128])
                nisa.dma_copy(dst=g1, src=g_bf[t0:t0 + 128, c0 + 128:c0 + 256])
                tp0 = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                tp1 = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                nisa.nc_transpose(dst=tp0, data=g0)
                nisa.nc_transpose(dst=tp1, data=g1)
                nisa.activation(dst=G_T[0:128, ni, 0, 0:128], op=nl.copy, data=tp0, scale=sc_s)
                nisa.activation(dst=G_T[0:128, ni, 1, 0:128], op=nl.copy, data=tp1, scale=sc_s)
            for kb in nl.affine_range(NK):
                ps = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.psum)
                for ni in nl.affine_range(n_n256):
                    nisa.nc_matmul(dst=ps, stationary=G_T[0:128, ni, 0:2, 0:128],
                                   moving=W_e[0:128, ni, 0:2, kb, 0:BK],
                                   perf_mode=nisa.matmul_perf_mode.double_row)
                out_t = nl.ndarray((128, BK), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.activation(dst=out_t, op=nl.copy, data=ps, scale=inv_s)
                nisa.dma_copy(dst=dx_out[t0:t0 + 128, kb * BK:(kb + 1) * BK], src=out_t)
        return dx_out

    @nki_serial.serial
    @nki.jit
    def nki_dw_e5m2_v4(g_bf, x_bf, scale_1, inv_1):
        """LNC=2 N-sharded ZERO-TRANSPOSE PSUM-accumulated balanced double_row FP8 dW = (g * scale)^T @ x * inv!"""
        T, N = g_bf.shape
        _, K = x_bf.shape
        n_prgs = nl.num_programs(0); prg_id = nl.program_id(0)
        N_loc = N // n_prgs; n_off = prg_id * N_loc
        BN = 128; NN_loc = N_loc // BN
        BK = 512; NK = K // BK
        T_CHUNK = 1024
        NC = T // T_CHUNK

        dw_out = nl.ndarray((N, K), dtype=nl.float32, buffer=nl.shared_hbm)
        sc_s = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        inv_s = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc_s, src=scale_1.ap(pattern=[[0, 128], [1, 1]], offset=0))
        nisa.dma_copy(dst=inv_s, src=inv_1.ap(pattern=[[0, 128], [1, 1]], offset=0))

        NG = 1
        for cand in (10, 8, 6, 5, 4, 3, 2, 1):
            if NN_loc % cand == 0 and cand * NK <= 52:
                NG = cand
                break

        for grp in nl.sequential_range(NN_loc // NG):
            n_grp0 = n_off + grp * NG * BN
            dw_acc = nl.ndarray((128, NG, NK, BK), dtype=nl.float32, buffer=nl.sbuf)
            nisa.memset(dst=dw_acc, value=0.0)

            for ci in nl.sequential_range(NC):
                t_c0 = ci * T_CHUNK
                X_e = nl.ndarray((128, 4, NK, 2, BK), dtype=nl.float8_e5m2, buffer=nl.sbuf)
                for s4 in nl.affine_range(4):
                    t0 = t_c0 + s4 * 256
                    for kb in nl.affine_range(NK):
                        c0 = kb * BK
                        x0 = nl.ndarray((128, BK), dtype=nl.bfloat16, buffer=nl.sbuf)
                        x1 = nl.ndarray((128, BK), dtype=nl.bfloat16, buffer=nl.sbuf)
                        nisa.dma_copy(dst=x0, src=x_bf[t0:t0 + 128, c0:c0 + BK])
                        nisa.dma_copy(dst=x1, src=x_bf[t0 + 128:t0 + 256, c0:c0 + BK])
                        nisa.tensor_copy(dst=X_e[0:128, s4, kb, 0, 0:BK], src=x0, engine=nisa.vector_engine)
                        nisa.tensor_copy(dst=X_e[0:128, s4, kb, 1, 0:BK], src=x1, engine=nisa.vector_engine)

                for gi in nl.affine_range(NG):
                    nc0 = n_grp0 + gi * BN
                    G_e = nl.ndarray((128, 4, 2, BN), dtype=nl.float8_e5m2, buffer=nl.sbuf)
                    for s4 in nl.affine_range(4):
                        t0 = t_c0 + s4 * 256
                        g0 = nl.ndarray((128, BN), dtype=nl.bfloat16, buffer=nl.sbuf)
                        g1 = nl.ndarray((128, BN), dtype=nl.bfloat16, buffer=nl.sbuf)
                        nisa.dma_copy(dst=g0, src=g_bf[t0:t0 + 128, nc0:nc0 + BN])
                        nisa.dma_copy(dst=g1, src=g_bf[t0 + 128:t0 + 256, nc0:nc0 + BN])
                        nisa.activation(dst=G_e[0:128, s4, 0, 0:BN], op=nl.copy, data=g0, scale=sc_s)
                        nisa.activation(dst=G_e[0:128, s4, 1, 0:BN], op=nl.copy, data=g1, scale=sc_s)
                    for kb in nl.affine_range(NK):
                        ps = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.psum)
                        for s4 in nl.affine_range(4):
                            nisa.nc_matmul(dst=ps, stationary=G_e[0:128, s4, 0:2, 0:BN],
                                           moving=X_e[0:128, s4, kb, 0:2, 0:BK],
                                           perf_mode=nisa.matmul_perf_mode.double_row)
                        nisa.tensor_tensor(dst=dw_acc[0:128, gi, kb, 0:BK],
                                           data1=dw_acc[0:128, gi, kb, 0:BK], data2=ps, op=nl.add)

            for gi in nl.affine_range(NG):
                nr0 = n_grp0 + gi * BN
                for kb in nl.affine_range(NK):
                    out_t = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation(dst=out_t, op=nl.copy, data=dw_acc[0:128, gi, kb, 0:BK], scale=inv_s)
                    nisa.dma_copy(dst=dw_out[nr0:nr0 + BN, kb * BK:(kb + 1) * BK], src=out_t)
        return dw_out

    @nki_serial.serial
    @nki.jit
    def nki_rope_route_top4_v3(
        q0_full, kl_la, nx_f32,
        H: int, T: int, A: int, L: int, K: int,
        use_rgrad: int, rgrad_scale: float, q_scale: float, fp8: int = 0,
    ):
        """RT4=1: LNC=2 bf16 (fp8=0) or FP8 e5m2 double_row + dma_transpose + causal ac-skip (fp8=1)."""
        HT, hd = q0_full.shape
        n_prgs = nl.num_programs(0); prg_id = nl.program_id(0)
        H_loc = H // n_prgs; h_off = prg_id * H_loc
        n_d128 = hd // 128
        R = 4; NQ_512 = T // 512; AC = A // 512
        use_f8 = bool(fp8 and hd == 256)
        _MPM = nisa.matmul_perf_mode

        top_a_out = nl.ndarray((HT, K), dtype=nl.uint32, buffer=nl.shared_hbm)
        top_s_out = nl.ndarray((HT, K), dtype=nl.float32, buffer=nl.shared_hbm)

        row_iota = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.iota(dst=row_iota, pattern=[[1, 1]], offset=0, channel_multiplier=1)
        nx_s = nl.ndarray((128, A), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=nx_s, src=nx_f32.ap(pattern=[[0, 128], [1, A]], offset=0))
        neg_a = nl.ndarray((128, A), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=neg_a, value=-1e20)
        sent_k = nl.ndarray((128, K), dtype=nl.uint32, buffer=nl.sbuf)
        nisa.memset(dst=sent_k, value=65535)
        neg_k = nl.ndarray((128, K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=neg_k, value=-1e20)
        zero_k = nl.ndarray((128, K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=zero_k, value=0.0)

        for lh in nl.sequential_range(H_loc):
            h_idx = h_off + lh; q_h_base = h_idx * T; kl_h_base = h_idx * L * A
            KL_T_all = nl.ndarray((128, AC, L, n_d128, 512), dtype=nl.float8_e5m2 if use_f8 else nl.bfloat16, buffer=nl.sbuf)
            for ac in nl.affine_range(AC):
                a0 = ac * 512
                for l in nl.affine_range(L):
                    kl_base = kl_h_base + l * A + a0
                    for kb in nl.affine_range(4):
                        k_row = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                        nisa.dma_copy(dst=k_row, src=kl_la[kl_base + kb * 128:kl_base + (kb + 1) * 128, :])
                        for dt in nl.affine_range(n_d128):
                            if use_f8:
                                kt_b = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                                nisa.dma_transpose(dst=kt_b, src=k_row[0:128, dt * 128:(dt + 1) * 128])
                                nisa.tensor_copy(dst=KL_T_all[0:128, ac, l, dt, kb * 128:(kb + 1) * 128], src=kt_b, engine=nisa.scalar_engine)
                            else:
                                tp = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                                nisa.nc_transpose(dst=tp, data=k_row[0:128, dt * 128:(dt + 1) * 128])
                                nisa.tensor_copy(dst=KL_T_all[0:128, ac, l, dt, kb * 128:(kb + 1) * 128], src=tp, engine=nisa.scalar_engine)

            def _do_q512(qi_512, ac_eff):
                q_loc = qi_512 * 512; q_idx = q_h_base + q_loc
                a_eff = ac_eff * 512
                Q0_T = nl.ndarray((128, R, n_d128, 128), dtype=nl.float8_e5m2 if use_f8 else nl.bfloat16, buffer=nl.sbuf)
                for r in nl.affine_range(R):
                    q_row = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.dma_copy(dst=q_row, src=q0_full[q_idx + r * 128:q_idx + (r + 1) * 128, :])
                    for dt in nl.affine_range(n_d128):
                        if use_f8:
                            qt_b = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                            nisa.dma_transpose(dst=qt_b, src=q_row[0:128, dt * 128:(dt + 1) * 128])
                            nisa.activation(dst=Q0_T[0:128, r, dt, 0:128], op=nl.copy, data=qt_b, scale=q_scale)
                        else:
                            tp = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                            nisa.nc_transpose(dst=tp, data=q_row[0:128, dt * 128:(dt + 1) * 128])
                            nisa.activation(dst=Q0_T[0:128, r, dt, 0:128], op=nl.copy, data=tp, scale=q_scale)

                s_a = nl.ndarray((128, R, a_eff), dtype=nl.float32, buffer=nl.sbuf)
                for ac in range(ac_eff):
                    a0 = ac * 512
                    for l in range(L):
                        for r in nl.affine_range(R):
                            s_p = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.psum)
                            if use_f8:
                                nisa.nc_matmul(dst=s_p, stationary=Q0_T[0:128, r, 0:2, 0:128],
                                               moving=KL_T_all[0:128, ac, l, 0:2, 0:512], perf_mode=_MPM.double_row)
                            else:
                                for dt in nl.affine_range(n_d128):
                                    nisa.nc_matmul(dst=s_p, stationary=Q0_T[0:128, r, dt, 0:128],
                                                   moving=KL_T_all[0:128, ac, l, dt, 0:512])
                            if l == 0:
                                nisa.tensor_copy(dst=s_a[0:128, r, a0:a0 + 512], src=s_p, engine=nisa.scalar_engine)
                            else:
                                nisa.tensor_tensor(dst=s_a[0:128, r, a0:a0 + 512],
                                                   data1=s_a[0:128, r, a0:a0 + 512], data2=s_p, op=nl.maximum)

                for r in nl.affine_range(R):
                    qi_r = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=qi_r, data=row_iota, op0=nl.add, operand0=float(q_loc + r * 128))
                    ok_m = nl.ndarray((128, a_eff), dtype=nl.uint8, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=ok_m, data=nx_s[0:128, 0:a_eff], op0=nl.less_equal, operand0=qi_r)
                    sa_r = nl.ndarray((128, a_eff), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=sa_r, src=neg_a[0:128, 0:a_eff], engine=nisa.scalar_engine)
                    nisa.tensor_copy_predicated(dst=sa_r, src=s_a[0:128, r, 0:a_eff], predicate=ok_m)

                    top8_v = nl.ndarray((128, 8), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.max8(dst=top8_v, src=sa_r)
                    top8_i = nl.ndarray((128, 8), dtype=nl.uint32, buffer=nl.sbuf)
                    nisa.nc_find_index8(dst=top8_i, data=sa_r, vals=top8_v)

                    tk_v = nl.ndarray((128, K), dtype=nl.float32, buffer=nl.sbuf)
                    tk_i = nl.ndarray((128, K), dtype=nl.uint32, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=tk_v, src=top8_v[0:128, 0:K], engine=nisa.scalar_engine)
                    nisa.tensor_copy(dst=tk_i, src=top8_i[0:128, 0:K], engine=nisa.scalar_engine)
                    val_k = nl.ndarray((128, K), dtype=nl.uint8, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=val_k, data=tk_v, op0=nl.greater, operand0=-1e19)

                    ta_fin = nl.ndarray((128, K), dtype=nl.uint32, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=ta_fin, src=sent_k, engine=nisa.scalar_engine)
                    nisa.tensor_copy_predicated(dst=ta_fin, src=tk_i, predicate=val_k)
                    ts_fin = nl.ndarray((128, K), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=ts_fin, src=neg_k, engine=nisa.scalar_engine)
                    if use_rgrad == 0:
                        nisa.tensor_copy_predicated(dst=ts_fin, src=zero_k, predicate=val_k)
                    elif rgrad_scale == 1.0:
                        nisa.tensor_copy_predicated(dst=ts_fin, src=tk_v, predicate=val_k)
                    else:
                        tv_sc = nl.ndarray((128, K), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.activation(dst=tv_sc, op=nl.copy, data=tk_v, scale=rgrad_scale)
                        nisa.tensor_copy_predicated(dst=ts_fin, src=tv_sc, predicate=val_k)

                    nisa.dma_copy(dst=top_a_out[q_idx + r * 128:q_idx + (r + 1) * 128, :], src=ta_fin)
                    nisa.dma_copy(dst=top_s_out[q_idx + r * 128:q_idx + (r + 1) * 128, :], src=ts_fin)

            if use_f8 and NQ_512 > AC:
                # Exact causal theorem: nx[a] >= a + 1 -> for qi_512 < AC-1, anchors a >= (qi_512+1)*512 are 100% future!
                for qi_e in range(AC - 1):
                    _do_q512(qi_e, qi_e + 1)
                for qi_512 in nl.sequential_range(AC - 1, NQ_512):
                    _do_q512(qi_512, AC)
            else:
                for qi_512 in nl.sequential_range(NQ_512):
                    _do_q512(qi_512, AC)
        return top_a_out, top_s_out

    @nki_serial.serial
    @nki.jit
    def nki_rope_read_top4_fwd_v2(
        qr_blk, kr_full, v_full, top_a_blk, top_s_blk, own_eff_f32, ok_far_f32,
        H: int, Q: int, T_kv: int, q_global_off: int, W: int, K: int, h_p0: int, h_p1: int,
        q_scale: float, save_ml: int = 0, pv_bf16: int = 0,
    ):
        """RT4=1: LNC=2 поблокове (Q=2048, R=16) ядро Flash-RoPE Read FWD з CONSTANT-BOUND nl.sequential_range:
        ~1 MB NEFF (10x менше BIR!), 0 GPSIMD, 0 671MB bm, 2x менше K/V DMA; h_p0<0 без ptr, pv_bf16=1 — BF16 e@V!"""
        HQ, hd = qr_blk.shape
        n_prgs = nl.num_programs(0); prg_id = nl.program_id(0)
        BK = 512; nb_k = 4; n_d128 = hd // 128
        R = Q // 128
        nk_cur = ((q_global_off + Q - 1) // BK) + 1
        nk_pf = max(0, (q_global_off - W + 1) // BK)   # ALL ki < nk_pf are 100% pure_far for ALL r in 0..R-1!
        has_far_blk = (q_global_off + Q - 1 >= W)
        use_f8 = bool(pv_bf16 == 2 and hd == 256)
        _MPM = nisa.matmul_perf_mode

        has_ptr = (h_p0 >= 0 and h_p1 >= 0)
        non_ptr = [h for h in range(H) if (not has_ptr or (h != h_p0 and h != h_p1))]
        half_np = len(non_ptr) // n_prgs
        my_non_ptr = non_ptr[prg_id * half_np:(prg_id + 1) * half_np]
        my_ptr_h = h_p0 if prg_id == 0 else h_p1
        my_ptr_slot = prg_id

        o_bf16 = nl.ndarray((HQ, hd), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        far_m_out = nl.ndarray((H * 128, R), dtype=nl.float32, buffer=nl.shared_hbm)
        p_far_out = nl.ndarray((2 * 128, R), dtype=nl.float32, buffer=nl.shared_hbm)
        j_far_out = nl.ndarray((2 * 128, R), dtype=nl.float32, buffer=nl.shared_hbm)
        if save_ml:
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
        neg_512 = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=neg_512, value=-1e20)
        zero_512 = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=zero_512, value=0.0)

        def run_one_head(h_idx, is_ptr: bool):
            q_h_base = h_idx * Q
            k_h_base = h_idx * T_kv

            Q_T = nl.ndarray((128, R, n_d128, 128), dtype=nl.float8_e5m2 if use_f8 else nl.bfloat16, buffer=nl.sbuf)
            TA = nl.ndarray((128, R, K), dtype=nl.float32, buffer=nl.sbuf)
            TS = nl.ndarray((128, R, K), dtype=nl.float32, buffer=nl.sbuf)
            for r in nl.affine_range(R):
                q0 = q_h_base + r * 128
                q_row = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=q_row, src=qr_blk[q0:q0 + 128, :])
                for dt in nl.affine_range(n_d128):
                    if use_f8:
                        qt_b = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                        nisa.dma_transpose(dst=qt_b, src=q_row[0:128, dt * 128:(dt + 1) * 128])
                        if q_scale == 1.0:
                            nisa.tensor_copy(dst=Q_T[0:128, r, dt, 0:128], src=qt_b, engine=nisa.scalar_engine)
                        else:
                            nisa.activation(dst=Q_T[0:128, r, dt, 0:128], op=nl.copy, data=qt_b, scale=q_scale)
                    else:
                        tp = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                        nisa.nc_transpose(dst=tp, data=q_row[0:128, dt * 128:(dt + 1) * 128])
                        if q_scale == 1.0:
                            nisa.tensor_copy(dst=Q_T[0:128, r, dt, 0:128], src=tp, engine=nisa.scalar_engine)
                        else:
                            nisa.activation(dst=Q_T[0:128, r, dt, 0:128], op=nl.copy, data=tp, scale=q_scale)
                if has_far_blk:
                    nisa.dma_copy(dst=TA[0:128, r, 0:K], src=top_a_blk[q0:q0 + 128, :])
                    nisa.dma_copy(dst=TS[0:128, r, 0:K], src=top_s_blk[q0:q0 + 128, :])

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

            # Part A: Pure-far key blocks ki = 0..nk_pf-1 (CONSTANT-BOUND hardware loops -> 1 copy in BIR!)
            if nk_pf > 0:
                if is_ptr:
                    k_off_f = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.memset(dst=k_off_f, value=-1.0)
                for ki in nl.sequential_range(nk_pf):
                    k_off = ki * BK
                    k_idx = k_h_base + k_off
                    own_k = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.dma_copy(dst=own_k, src=own_eff_f32.ap(pattern=[[0, 128], [1, BK]], offset=k_off))
                    if is_ptr:
                        ok_k = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.dma_copy(dst=ok_k, src=ok_far_f32.ap(pattern=[[0, 128], [1, BK]], offset=k_off))
                    K_T = nl.ndarray((128, n_d128, BK), dtype=nl.float8_e5m2 if use_f8 else nl.bfloat16, buffer=nl.sbuf)
                    v_dt = nl.float8_e5m2 if use_f8 else (nl.bfloat16 if pv_bf16 else nl.float32)
                    V_s = nl.ndarray((128, nb_k, hd), dtype=v_dt, buffer=nl.sbuf)
                    for kb in nl.affine_range(nb_k):
                        k_row = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                        nisa.dma_copy(dst=k_row, src=kr_full[k_idx + kb * 128:k_idx + (kb + 1) * 128, :])
                        for dt in nl.affine_range(n_d128):
                            if use_f8:
                                kt_b = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                                nisa.dma_transpose(dst=kt_b, src=k_row[0:128, dt * 128:(dt + 1) * 128])
                                nisa.tensor_copy(dst=K_T[0:128, dt, kb * 128:(kb + 1) * 128], src=kt_b, engine=nisa.scalar_engine)
                            else:
                                tp = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                                nisa.nc_transpose(dst=tp, data=k_row[0:128, dt * 128:(dt + 1) * 128])
                                nisa.tensor_copy(dst=K_T[0:128, dt, kb * 128:(kb + 1) * 128], src=tp, engine=nisa.scalar_engine)
                        if pv_bf16 == 1:
                            nisa.dma_copy(dst=V_s[0:128, kb, 0:hd], src=v_full[k_idx + kb * 128:k_idx + (kb + 1) * 128, :])
                        else:
                            v_bf = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                            nisa.dma_copy(dst=v_bf, src=v_full[k_idx + kb * 128:k_idx + (kb + 1) * 128, :])
                            nisa.tensor_copy(dst=V_s[0:128, kb, 0:hd], src=v_bf, engine=nisa.scalar_engine)

                    for r in nl.sequential_range(R):
                        s_p = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.psum)
                        if use_f8:
                            nisa.nc_matmul(dst=s_p, stationary=Q_T[0:128, r, 0:2, 0:128],
                                           moving=K_T[0:128, 0:2, 0:BK], perf_mode=_MPM.double_row)
                        else:
                            for dt in nl.affine_range(n_d128):
                                nisa.nc_matmul(dst=s_p, stationary=Q_T[0:128, r, dt, 0:128], moving=K_T[0:128, dt, 0:BK])
                        s_wb = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_copy(dst=s_wb, src=neg_512, engine=nisa.scalar_engine)
                        for kk in range(K):
                            eq_k = nl.ndarray((128, BK), dtype=nl.uint8, buffer=nl.sbuf)
                            nisa.tensor_scalar(dst=eq_k, data=own_k, op0=nl.equal, operand0=TA[0:128, r, kk:kk + 1])
                            s_cand = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
                            nisa.activation(dst=s_cand, op=nl.copy, data=s_p, bias=TS[0:128, r, kk:kk + 1])
                            nisa.tensor_copy_predicated(dst=s_wb, src=s_cand, predicate=eq_k)
                        mc = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_reduce(dst=mc, op=nl.maximum, data=s_wb, axis=1)

                        m_new = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_tensor(dst=m_new, data1=m_acc[0:128, r:r + 1], data2=mc, op=nl.maximum)
                        neg_m_new = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_scalar(dst=neg_m_new, data=m_new, op0=nl.multiply, operand0=-1.0)
                        a_old = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.activation(dst=a_old, op=nl.exp, data=m_acc[0:128, r:r + 1], bias=neg_m_new)
                        nisa.tensor_copy(dst=m_acc[0:128, r:r + 1], src=m_new, engine=nisa.scalar_engine)

                        e_dt = nl.bfloat16 if (pv_bf16 and not is_ptr) else nl.float32
                        e_s = nl.ndarray((128, BK), dtype=e_dt, buffer=nl.sbuf)
                        sc_l = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.activation_reduce(dst=e_s, op=nl.exp, data=s_wb, bias=neg_m_new,
                                               reduce_op=nl.add, reduce_res=sc_l)
                        nisa.tensor_scalar(dst=l_acc[0:128, r:r + 1], data=l_acc[0:128, r:r + 1],
                                           op0=nl.multiply, operand0=a_old, op1=nl.add, operand1=sc_l)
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
                            nisa.tensor_copy(dst=ic_b, src=zero_512, engine=nisa.scalar_engine)
                            nisa.tensor_copy_predicated(dst=ic_b, src=col_iota_p1, predicate=eq_b)
                            k_loc = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                            nisa.tensor_reduce(dst=k_loc, op=nl.maximum, data=ic_b, axis=1)
                            j_cand = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                            nisa.tensor_tensor(dst=j_cand, data1=k_loc, data2=k_off_f, op=nl.add)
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
                            e_mm = nl.ndarray((128, BK), dtype=nl.bfloat16, buffer=nl.sbuf)
                            nisa.activation(dst=e_mm, op=nl.copy, data=e_s, scale=16.0)
                            e_T = nl.ndarray((128, nb_k, 128), dtype=nl.float8_e5m2, buffer=nl.sbuf)
                            for kb_i in nl.affine_range(nb_k):
                                et_b = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                                nisa.dma_transpose(dst=et_b, src=e_mm[0:128, kb_i * 128:(kb_i + 1) * 128])
                                nisa.tensor_copy(dst=e_T[0:128, kb_i, 0:128], src=et_b, engine=nisa.scalar_engine)
                            o_p = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.psum)
                            nisa.nc_matmul(dst=o_p, stationary=e_T[0:128, 0:2, 0:128], moving=V_s[0:128, 0:2, 0:hd], perf_mode=_MPM.double_row)
                            nisa.nc_matmul(dst=o_p, stationary=e_T[0:128, 2:4, 0:128], moving=V_s[0:128, 2:4, 0:hd], perf_mode=_MPM.double_row)
                        else:
                            if pv_bf16 and is_ptr:
                                e_mm = nl.ndarray((128, BK), dtype=nl.bfloat16, buffer=nl.sbuf)
                                nisa.tensor_copy(dst=e_mm, src=e_s, engine=nisa.scalar_engine)
                            else:
                                e_mm = e_s
                            e_T = nl.ndarray((128, nb_k, 128), dtype=v_dt, buffer=nl.sbuf)
                            for kb_i in nl.affine_range(nb_k):
                                tp = nl.ndarray((128, 128), dtype=v_dt, buffer=nl.psum)
                                nisa.nc_transpose(dst=tp, data=e_mm[0:128, kb_i * 128:(kb_i + 1) * 128])
                                nisa.tensor_copy(dst=e_T[0:128, kb_i, 0:128], src=tp, engine=nisa.scalar_engine)
                            o_p = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.psum)
                            for kb_i in nl.affine_range(nb_k):
                                nisa.nc_matmul(dst=o_p, stationary=e_T[0:128, kb_i, 0:128], moving=V_s[0:128, kb_i, 0:hd])
                        nisa.scalar_tensor_tensor(dst=o_acc[0:128, r, 0:hd], data=o_acc[0:128, r, 0:hd],
                                                  op0=nl.multiply, operand0=a_old, op1=nl.add, operand1=o_p)
                    if is_ptr:
                        nisa.tensor_scalar(dst=k_off_f, data=k_off_f, op0=nl.add, operand0=float(BK))

            # Part B: At most 5 diagonal/border key blocks ki = nk_pf .. nk_cur-1!
            for ki in range(nk_pf, nk_cur):
                k_off = ki * BK
                k_idx = k_h_base + k_off
                blk_pure_win = (k_off > q_global_off + Q - 1 - W)
                if not blk_pure_win:
                    own_k = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.dma_copy(dst=own_k, src=own_eff_f32.ap(pattern=[[0, 128], [1, BK]], offset=k_off))
                    if is_ptr:
                        ok_k = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.dma_copy(dst=ok_k, src=ok_far_f32.ap(pattern=[[0, 128], [1, BK]], offset=k_off))
                K_T = nl.ndarray((128, n_d128, BK), dtype=nl.float8_e5m2 if use_f8 else nl.bfloat16, buffer=nl.sbuf)
                v_dt = nl.float8_e5m2 if use_f8 else (nl.bfloat16 if pv_bf16 else nl.float32)
                V_s = nl.ndarray((128, nb_k, hd), dtype=v_dt, buffer=nl.sbuf)
                for kb in nl.affine_range(nb_k):
                    k_row = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.dma_copy(dst=k_row, src=kr_full[k_idx + kb * 128:k_idx + (kb + 1) * 128, :])
                    for dt in nl.affine_range(n_d128):
                        if use_f8:
                            kt_b = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                            nisa.dma_transpose(dst=kt_b, src=k_row[0:128, dt * 128:(dt + 1) * 128])
                            nisa.tensor_copy(dst=K_T[0:128, dt, kb * 128:(kb + 1) * 128], src=kt_b, engine=nisa.scalar_engine)
                        else:
                            tp = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                            nisa.nc_transpose(dst=tp, data=k_row[0:128, dt * 128:(dt + 1) * 128])
                            nisa.tensor_copy(dst=K_T[0:128, dt, kb * 128:(kb + 1) * 128], src=tp, engine=nisa.scalar_engine)
                    if pv_bf16 == 1:
                        nisa.dma_copy(dst=V_s[0:128, kb, 0:hd], src=v_full[k_idx + kb * 128:k_idx + (kb + 1) * 128, :])
                    else:
                        v_bf = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                        nisa.dma_copy(dst=v_bf, src=v_full[k_idx + kb * 128:k_idx + (kb + 1) * 128, :])
                        nisa.tensor_copy(dst=V_s[0:128, kb, 0:hd], src=v_bf, engine=nisa.scalar_engine)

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
                    else:
                        s_wb = nl.ndarray((128, k_sub), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_copy(dst=s_wb, src=neg_512[0:128, 0:k_sub], engine=nisa.scalar_engine)
                        for kk in range(K):
                            eq_k = nl.ndarray((128, k_sub), dtype=nl.uint8, buffer=nl.sbuf)
                            nisa.tensor_scalar(dst=eq_k, data=own_k[0:128, 0:k_sub], op0=nl.equal, operand0=TA[0:128, r, kk:kk + 1])
                            s_cand = nl.ndarray((128, k_sub), dtype=nl.float32, buffer=nl.sbuf)
                            nisa.activation(dst=s_cand, op=nl.copy, data=s_p, bias=TS[0:128, r, kk:kk + 1])
                            nisa.tensor_copy_predicated(dst=s_wb, src=s_cand, predicate=eq_k)
                        if pure_far:
                            s_all = s_wb
                            mc = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                            nisa.tensor_reduce(dst=mc, op=nl.maximum, data=s_all, axis=1)
                        else:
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

                    e_s = nl.ndarray((128, k_sub), dtype=nl.float32, buffer=nl.sbuf)
                    sc_l = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation_reduce(dst=e_s, op=nl.exp, data=s_all, bias=neg_m_new,
                                           reduce_op=nl.add, reduce_res=sc_l)
                    nisa.tensor_scalar(dst=l_acc[0:128, r:r + 1], data=l_acc[0:128, r:r + 1],
                                       op0=nl.multiply, operand0=a_old, op1=nl.add, operand1=sc_l)

                    if pure_win:
                        if has_far_blk:
                            nisa.tensor_tensor(dst=l_far[0:128, r:r + 1], data1=l_far[0:128, r:r + 1], data2=a_old, op=nl.multiply)
                            if is_ptr:
                                nisa.tensor_tensor(dst=mf_acc[0:128, r:r + 1], data1=mf_acc[0:128, r:r + 1], data2=a_old, op=nl.multiply)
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
                            nisa.tensor_copy(dst=ic_b, src=zero_512, engine=nisa.scalar_engine)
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
                            nisa.tensor_copy(dst=ic_b, src=zero_512[0:128, 0:k_sub], engine=nisa.scalar_engine)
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
                        e_mm_b = nl.ndarray((128, k_sub), dtype=nl.bfloat16, buffer=nl.sbuf)
                        nisa.activation(dst=e_mm_b, op=nl.copy, data=e_s, scale=16.0)
                        e_T = nl.ndarray((128, nb_sub, 128), dtype=nl.float8_e5m2, buffer=nl.sbuf)
                        for kb_i in range(nb_sub):
                            et_b = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                            nisa.dma_transpose(dst=et_b, src=e_mm_b[0:128, kb_i * 128:(kb_i + 1) * 128])
                            nisa.tensor_copy(dst=e_T[0:128, kb_i, 0:128], src=et_b, engine=nisa.scalar_engine)
                        o_p = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.psum)
                        kb_i = 0
                        while kb_i + 2 <= nb_sub:
                            nisa.nc_matmul(dst=o_p, stationary=e_T[0:128, kb_i:kb_i + 2, 0:128],
                                           moving=V_s[0:128, kb_i:kb_i + 2, 0:hd], perf_mode=_MPM.double_row)
                            kb_i += 2
                        if kb_i < nb_sub:
                            nisa.nc_matmul(dst=o_p, stationary=e_T[0:128, kb_i, 0:128], moving=V_s[0:128, kb_i, 0:hd])
                    else:
                        if pv_bf16:
                            e_mm_b = nl.ndarray((128, k_sub), dtype=nl.bfloat16, buffer=nl.sbuf)
                            nisa.tensor_copy(dst=e_mm_b, src=e_s, engine=nisa.scalar_engine)
                        else:
                            e_mm_b = e_s
                        e_T = nl.ndarray((128, nb_sub, 128), dtype=v_dt, buffer=nl.sbuf)
                        for kb_i in nl.affine_range(nb_sub):
                            tp = nl.ndarray((128, 128), dtype=v_dt, buffer=nl.psum)
                            nisa.nc_transpose(dst=tp, data=e_mm_b[0:128, kb_i * 128:(kb_i + 1) * 128])
                            nisa.tensor_copy(dst=e_T[0:128, kb_i, 0:128], src=tp, engine=nisa.scalar_engine)
                        o_p = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.psum)
                        for kb_i in nl.affine_range(nb_sub):
                            nisa.nc_matmul(dst=o_p, stationary=e_T[0:128, kb_i, 0:128], moving=V_s[0:128, kb_i, 0:hd])
                    nisa.scalar_tensor_tensor(dst=o_acc[0:128, r, 0:hd], data=o_acc[0:128, r, 0:hd],
                                              op0=nl.multiply, operand0=a_old, op1=nl.add, operand1=o_p)

            fm_h = nl.ndarray((128, R), dtype=nl.float32, buffer=nl.sbuf)
            if is_ptr:
                pf_h = nl.ndarray((128, R), dtype=nl.float32, buffer=nl.sbuf)
                jf_h = nl.ndarray((128, R), dtype=nl.float32, buffer=nl.sbuf)
            for r in nl.affine_range(R):
                q0 = q_h_base + r * 128
                inv_l = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.reciprocal(dst=inv_l, data=l_acc[0:128, r:r + 1])
                ob = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                if use_f8:
                    inv_lo = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=inv_lo, data=inv_l, op0=nl.multiply, operand0=1.0 / 16.0)
                    nisa.activation(dst=ob, op=nl.copy, data=o_acc[0:128, r, 0:hd], scale=inv_lo)
                else:
                    nisa.activation(dst=ob, op=nl.copy, data=o_acc[0:128, r, 0:hd], scale=inv_l)
                nisa.dma_copy(dst=o_bf16[q0:q0 + 128, :], src=ob)
                if save_ml:
                    nisa.dma_copy(dst=m_out[q0:q0 + 128, :], src=m_acc[0:128, r:r + 1])
                    nisa.dma_copy(dst=il_out[q0:q0 + 128, :], src=inv_l)
                nisa.tensor_tensor(dst=fm_h[0:128, r:r + 1], data1=l_far[0:128, r:r + 1], data2=inv_l, op=nl.multiply)
                if is_ptr:
                    val_m = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=val_m, data=mf_acc[0:128, r:r + 1], op0=nl.greater, operand0=0.0)
                    pf_r = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=pf_r, data1=mf_acc[0:128, r:r + 1], data2=inv_l, op=nl.multiply)
                    nisa.tensor_tensor(dst=pf_h[0:128, r:r + 1], data1=pf_r, data2=val_m, op=nl.multiply)
                    nisa.tensor_tensor(dst=jf_h[0:128, r:r + 1], data1=jf_acc[0:128, r:r + 1], data2=val_m, op=nl.multiply)

            nisa.dma_copy(dst=far_m_out[h_idx * 128:(h_idx + 1) * 128, 0:R], src=fm_h)
            if is_ptr:
                nisa.dma_copy(dst=p_far_out[my_ptr_slot * 128:(my_ptr_slot + 1) * 128, 0:R], src=pf_h)
                nisa.dma_copy(dst=j_far_out[my_ptr_slot * 128:(my_ptr_slot + 1) * 128, 0:R], src=jf_h)

        for h_i in my_non_ptr:
            run_one_head(h_i, False)
        if has_ptr:
            run_one_head(my_ptr_h, True)
        else:
            z_pr = nl.ndarray((128, R), dtype=nl.float32, buffer=nl.sbuf)
            nisa.memset(dst=z_pr, value=0.0)
            nisa.dma_copy(dst=p_far_out[my_ptr_slot * 128:(my_ptr_slot + 1) * 128, 0:R], src=z_pr)
            nisa.dma_copy(dst=j_far_out[my_ptr_slot * 128:(my_ptr_slot + 1) * 128, 0:R], src=z_pr)
        if save_ml:
            return o_bf16, far_m_out, p_far_out, j_far_out, m_out, il_out
        return o_bf16, far_m_out, p_far_out, j_far_out

    @nki_serial.serial
    @nki.jit
    def nki_rope_read_top4_bwd_v3(
        qr_blk, kr_full, v_full, top_a_blk, top_s_blk, own_eff_f32,
        do_blk, m_blk, il_blk, D_blk,
        H: int, Q: int, T_kv: int, q_global_off: int, W: int, K: int, q_scale: float,
    ):
        """RT4=1: LNC=2 поблокове (Q=2048, R=16) ядро Flash-RoPE Read BWD з CONSTANT-BOUND nl.sequential_range:
        ~1 MB NEFF (14x менше BIR!), SBUF ~7 MB (Q_s_all & dO_r_all resident ONCE!), 0 GPSIMD, 0 671MB dbm!"""
        HQ, hd = qr_blk.shape
        n_prgs = nl.num_programs(0); prg_id = nl.program_id(0)
        H_loc = H // n_prgs; h_off = prg_id * H_loc
        BK = 512; nb_k = 4; n_d256 = hd // 256
        R = Q // 128
        nk_cur = ((q_global_off + Q - 1) // BK) + 1
        K_tot = nk_cur * BK
        nk_pf = max(0, (q_global_off - W + 1) // BK)

        dq_out = nl.ndarray((HQ, hd), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        dk_out = nl.ndarray((H * K_tot, hd), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        dv_out = nl.ndarray((H * K_tot, hd), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        dts_out = nl.ndarray((HQ, K), dtype=nl.float32, buffer=nl.shared_hbm)

        row_iota = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.iota(dst=row_iota, pattern=[[1, 1]], offset=0, channel_multiplier=1)
        zero_b = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=zero_b, value=0.0)
        col_iota = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
        nisa.iota(dst=col_iota, pattern=[[1, BK]], offset=0, channel_multiplier=0)
        neg_512 = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=neg_512, value=-1e20)
        zero_512 = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=zero_512, value=0.0)

        for lh in nl.sequential_range(H_loc):
            h_idx = h_off + lh; q_h_base = h_idx * Q; k_h_base = h_idx * T_kv

            # Preload ALL Q/dO for this block ONCE in SBUF (~3.2 MB total -> ZERO repeated Q/dO DMA in ki loop!)
            Q_T_all = nl.ndarray((128, R, n_d256, 2, 128), dtype=nl.float8_e5m2, buffer=nl.sbuf)
            dO_T_all = nl.ndarray((128, R, n_d256, 2, 128), dtype=nl.float8_e5m2, buffer=nl.sbuf)
            Q_s_all = nl.ndarray((128, R, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
            dO_r_all = nl.ndarray((128, R, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
            neg_m_all = nl.ndarray((128, R), dtype=nl.float32, buffer=nl.sbuf)
            il_all = nl.ndarray((128, R), dtype=nl.float32, buffer=nl.sbuf)
            D_all = nl.ndarray((128, R), dtype=nl.float32, buffer=nl.sbuf)
            TA_all = nl.ndarray((128, R, K), dtype=nl.float32, buffer=nl.sbuf)
            TS_all = nl.ndarray((128, R, K), dtype=nl.float32, buffer=nl.sbuf)
            for r in nl.affine_range(R):
                q0 = q_h_base + r * 128
                q_row = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=q_row, src=qr_blk[q0:q0 + 128, :])
                nisa.activation(dst=Q_s_all[0:128, r, 0:hd], op=nl.copy, data=q_row, scale=q_scale)
                nisa.dma_copy(dst=dO_r_all[0:128, r, 0:hd], src=do_blk[q0:q0 + 128, :])
                for d2 in nl.affine_range(n_d256):
                    tp0 = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                    tp1 = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                    nisa.nc_transpose(dst=tp0, data=Q_s_all[0:128, r, d2 * 256:d2 * 256 + 128])
                    nisa.nc_transpose(dst=tp1, data=Q_s_all[0:128, r, d2 * 256 + 128:(d2 + 1) * 256])
                    nisa.tensor_copy(dst=Q_T_all[0:128, r, d2, 0, 0:128], src=tp0, engine=nisa.scalar_engine)
                    nisa.tensor_copy(dst=Q_T_all[0:128, r, d2, 1, 0:128], src=tp1, engine=nisa.scalar_engine)
                    td0 = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                    td1 = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                    nisa.nc_transpose(dst=td0, data=dO_r_all[0:128, r, d2 * 256:d2 * 256 + 128])
                    nisa.nc_transpose(dst=td1, data=dO_r_all[0:128, r, d2 * 256 + 128:(d2 + 1) * 256])
                    nisa.tensor_copy(dst=dO_T_all[0:128, r, d2, 0, 0:128], src=td0, engine=nisa.scalar_engine)
                    nisa.tensor_copy(dst=dO_T_all[0:128, r, d2, 1, 0:128], src=td1, engine=nisa.scalar_engine)
                mt = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.dma_copy(dst=mt, src=m_blk[q0:q0 + 128, :])
                nisa.tensor_scalar(dst=neg_m_all[0:128, r:r + 1], data=mt, op0=nl.multiply, operand0=-1.0)
                nisa.dma_copy(dst=il_all[0:128, r:r + 1], src=il_blk[q0:q0 + 128, :])
                nisa.dma_copy(dst=D_all[0:128, r:r + 1], src=D_blk[q0:q0 + 128, :])
                nisa.dma_copy(dst=TA_all[0:128, r, 0:K], src=top_a_blk[q0:q0 + 128, :])
                nisa.dma_copy(dst=TS_all[0:128, r, 0:K], src=top_s_blk[q0:q0 + 128, :])

            dq_acc = nl.ndarray((128, R, hd), dtype=nl.float32, buffer=nl.sbuf)
            dts_acc = nl.ndarray((128, R, K), dtype=nl.float32, buffer=nl.sbuf)
            nisa.memset(dst=dq_acc, value=0.0)
            nisa.memset(dst=dts_acc, value=0.0)

            def _load_kv(k_off, k_idx):
                own_k = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
                nisa.dma_copy(dst=own_k, src=own_eff_f32.ap(pattern=[[0, 128], [1, BK]], offset=k_off))
                K_T = nl.ndarray((128, n_d256, 2, BK), dtype=nl.float8_e5m2, buffer=nl.sbuf)
                V_T = nl.ndarray((128, n_d256, 2, BK), dtype=nl.float8_e5m2, buffer=nl.sbuf)
                K_r = nl.ndarray((128, nb_k, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                for kb in nl.affine_range(nb_k):
                    nisa.dma_copy(dst=K_r[0:128, kb, 0:hd], src=kr_full[k_idx + kb * 128:k_idx + (kb + 1) * 128, :])
                    v_row = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.dma_copy(dst=v_row, src=v_full[k_idx + kb * 128:k_idx + (kb + 1) * 128, :])
                    for d2 in nl.affine_range(n_d256):
                        tp0 = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                        tp1 = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                        nisa.nc_transpose(dst=tp0, data=K_r[0:128, kb, d2 * 256:d2 * 256 + 128])
                        nisa.nc_transpose(dst=tp1, data=K_r[0:128, kb, d2 * 256 + 128:(d2 + 1) * 256])
                        nisa.tensor_copy(dst=K_T[0:128, d2, 0, kb * 128:(kb + 1) * 128], src=tp0, engine=nisa.scalar_engine)
                        nisa.tensor_copy(dst=K_T[0:128, d2, 1, kb * 128:(kb + 1) * 128], src=tp1, engine=nisa.scalar_engine)
                        tv0 = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                        tv1 = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                        nisa.nc_transpose(dst=tv0, data=v_row[0:128, d2 * 256:d2 * 256 + 128])
                        nisa.nc_transpose(dst=tv1, data=v_row[0:128, d2 * 256 + 128:(d2 + 1) * 256])
                        nisa.tensor_copy(dst=V_T[0:128, d2, 0, kb * 128:(kb + 1) * 128], src=tv0, engine=nisa.scalar_engine)
                        nisa.tensor_copy(dst=V_T[0:128, d2, 1, kb * 128:(kb + 1) * 128], src=tv1, engine=nisa.scalar_engine)
                return own_k, K_T, V_T, K_r

            def _store_dkv(k_off, dk_acc, dv_acc):
                for kb in nl.affine_range(nb_k):
                    o0 = h_idx * K_tot + k_off + kb * 128
                    dk_b = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                    dv_b = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=dk_b, src=dk_acc[0:128, kb, 0:hd], engine=nisa.scalar_engine)
                    nisa.tensor_copy(dst=dv_b, src=dv_acc[0:128, kb, 0:hd], engine=nisa.scalar_engine)
                    nisa.dma_copy(dst=dk_out[o0:o0 + 128, :], src=dk_b)
                    nisa.dma_copy(dst=dv_out[o0:o0 + 128, :], src=dv_b)

            # Part A: Pure-far key blocks ki = 0..nk_pf-1 (CONSTANT-BOUND hardware loops -> 1 copy in BIR!)
            if nk_pf > 0:
                for ki in nl.sequential_range(nk_pf):
                    k_off = ki * BK; k_idx = k_h_base + k_off
                    own_k, K_T, V_T, K_r = _load_kv(k_off, k_idx)
                    dk_acc = nl.ndarray((128, nb_k, hd), dtype=nl.float32, buffer=nl.sbuf)
                    dv_acc = nl.ndarray((128, nb_k, hd), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.memset(dst=dk_acc, value=0.0)
                    nisa.memset(dst=dv_acc, value=0.0)

                    for r in nl.sequential_range(R):
                        s_p = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.psum)
                        for d2 in nl.affine_range(n_d256):
                            nisa.nc_matmul(dst=s_p, stationary=Q_T_all[0:128, r, d2, 0:2, 0:128],
                                           moving=K_T[0:128, d2, 0:2, 0:BK],
                                           perf_mode=nisa.matmul_perf_mode.double_row)
                        eq_all = nl.ndarray((128, K, BK), dtype=nl.uint8, buffer=nl.sbuf)
                        s_wb = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_copy(dst=s_wb, src=neg_512, engine=nisa.scalar_engine)
                        for kk in range(K):
                            nisa.tensor_scalar(dst=eq_all[0:128, kk, 0:BK], data=own_k,
                                               op0=nl.equal, operand0=TA_all[0:128, r, kk:kk + 1])
                            s_k = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
                            nisa.activation(dst=s_k, op=nl.copy, data=s_p, bias=TS_all[0:128, r, kk:kk + 1])
                            nisa.tensor_copy_predicated(dst=s_wb, src=s_k, predicate=eq_all[0:128, kk, 0:BK])

                        e_s = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.activation(dst=e_s, op=nl.exp, data=s_wb, bias=neg_m_all[0:128, r:r + 1])
                        P_f = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.activation(dst=P_f, op=nl.copy, data=e_s, scale=il_all[0:128, r:r + 1])
                        P_b = nl.ndarray((128, BK), dtype=nl.bfloat16, buffer=nl.sbuf)
                        nisa.tensor_copy(dst=P_b, src=P_f, engine=nisa.scalar_engine)

                        dp = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.psum)
                        for d2 in nl.affine_range(n_d256):
                            nisa.nc_matmul(dst=dp, stationary=dO_T_all[0:128, r, d2, 0:2, 0:128],
                                           moving=V_T[0:128, d2, 0:2, 0:BK],
                                           perf_mode=nisa.matmul_perf_mode.double_row)
                        dS_f = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.scalar_tensor_tensor(dst=dS_f, data=dp, op0=nl.subtract, operand0=D_all[0:128, r:r + 1],
                                                  op1=nl.multiply, operand1=P_f)
                        dS_b = nl.ndarray((128, BK), dtype=nl.bfloat16, buffer=nl.sbuf)
                        nisa.tensor_copy(dst=dS_b, src=dS_f, engine=nisa.scalar_engine)

                        for kk in range(K):
                            ds_k = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
                            nisa.tensor_copy(dst=ds_k, src=zero_512, engine=nisa.scalar_engine)
                            nisa.tensor_copy_predicated(dst=ds_k, src=dS_f, predicate=eq_all[0:128, kk, 0:BK])
                            red = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                            if kk < 2:
                                ds_dum = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
                                nisa.activation_reduce(dst=ds_dum, op=nl.copy, data=ds_k, reduce_op=nl.add, reduce_res=red)
                            else:
                                nisa.tensor_reduce(dst=red, op=nl.add, data=ds_k, axis=1)
                            nisa.tensor_tensor(dst=dts_acc[0:128, r, kk:kk + 1],
                                               data1=dts_acc[0:128, r, kk:kk + 1], data2=red, op=nl.add)

                        dq_ps = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.psum)
                        for kb in nl.affine_range(nb_k):
                            c0 = kb * 128
                            dv_ps = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.psum)
                            nisa.nc_matmul(dst=dv_ps, stationary=P_b[0:128, c0:c0 + 128], moving=dO_r_all[0:128, r, 0:hd])
                            nisa.tensor_tensor(dst=dv_acc[0:128, kb, 0:hd], data1=dv_acc[0:128, kb, 0:hd], data2=dv_ps, op=nl.add)
                            dk_ps = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.psum)
                            nisa.nc_matmul(dst=dk_ps, stationary=dS_b[0:128, c0:c0 + 128], moving=Q_s_all[0:128, r, 0:hd])
                            nisa.tensor_tensor(dst=dk_acc[0:128, kb, 0:hd], data1=dk_acc[0:128, kb, 0:hd], data2=dk_ps, op=nl.add)
                            tpd = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                            nisa.nc_transpose(dst=tpd, data=dS_b[0:128, c0:c0 + 128])
                            dST = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                            nisa.tensor_copy(dst=dST, src=tpd, engine=nisa.scalar_engine)
                            nisa.nc_matmul(dst=dq_ps, stationary=dST, moving=K_r[0:128, kb, 0:hd])
                        nisa.tensor_tensor(dst=dq_acc[0:128, r, 0:hd], data1=dq_acc[0:128, r, 0:hd], data2=dq_ps, op=nl.add)
                    _store_dkv(k_off, dk_acc, dv_acc)

            # Part B: At most 5 diagonal/border key blocks ki = nk_pf .. nk_cur-1!
            for ki in range(nk_pf, nk_cur):
                k_off = ki * BK; k_idx = k_h_base + k_off
                own_k, K_T, V_T, K_r = _load_kv(k_off, k_idx)
                dk_acc = nl.ndarray((128, nb_k, hd), dtype=nl.float32, buffer=nl.sbuf)
                dv_acc = nl.ndarray((128, nb_k, hd), dtype=nl.float32, buffer=nl.sbuf)
                nisa.memset(dst=dk_acc, value=0.0)
                nisa.memset(dst=dv_acc, value=0.0)

                for r in range(R):
                    q_min_r = q_global_off + r * 128
                    q_max_r = q_min_r + 127
                    if k_off > q_max_r:
                        continue
                    pure_far = (k_off + BK - 1 <= q_min_r - W)
                    pure_win = (k_off > q_max_r - W)
                    nb_sub = min(4, (q_max_r - k_off) // 128 + 1) if (k_off + BK - 1 > q_max_r) else 4
                    k_sub = nb_sub * 128

                    s_p = nl.ndarray((128, k_sub), dtype=nl.float32, buffer=nl.psum)
                    for d2 in nl.affine_range(n_d256):
                        nisa.nc_matmul(dst=s_p, stationary=Q_T_all[0:128, r, d2, 0:2, 0:128],
                                       moving=K_T[0:128, d2, 0:2, 0:k_sub],
                                       perf_mode=nisa.matmul_perf_mode.double_row)

                    far_part = not pure_win
                    if pure_win:
                        b_win_hi = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_scalar(dst=b_win_hi, data=row_iota, op0=nl.add, operand0=float(q_min_r - k_off))
                        s_all = nl.ndarray((128, k_sub), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.range_select(dst=s_all, on_true_tile=s_p, comp_op0=nl.greater_equal, comp_op1=nl.less_equal,
                                          bound0=zero_b, bound1=b_win_hi, range_start=0, on_false_value=-3.4028235e+38)
                    else:
                        eq_all = nl.ndarray((128, K, k_sub), dtype=nl.uint8, buffer=nl.sbuf)
                        s_wb = nl.ndarray((128, k_sub), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_copy(dst=s_wb, src=neg_512[0:128, 0:k_sub], engine=nisa.scalar_engine)
                        for kk in range(K):
                            nisa.tensor_scalar(dst=eq_all[0:128, kk, 0:k_sub], data=own_k[0:128, 0:k_sub],
                                               op0=nl.equal, operand0=TA_all[0:128, r, kk:kk + 1])
                            s_k = nl.ndarray((128, k_sub), dtype=nl.float32, buffer=nl.sbuf)
                            nisa.activation(dst=s_k, op=nl.copy, data=s_p, bias=TS_all[0:128, r, kk:kk + 1])
                            nisa.tensor_copy_predicated(dst=s_wb, src=s_k, predicate=eq_all[0:128, kk, 0:k_sub])
                        if pure_far:
                            s_all = s_wb
                        else:
                            b_win_hi = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                            nisa.tensor_scalar(dst=b_win_hi, data=row_iota, op0=nl.add, operand0=float(q_min_r - k_off))
                            b_far_hi = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                            nisa.tensor_scalar(dst=b_far_hi, data=b_win_hi, op0=nl.subtract, operand0=float(W))
                            s_far = nl.ndarray((128, k_sub), dtype=nl.float32, buffer=nl.sbuf)
                            nisa.range_select(dst=s_far, on_true_tile=s_wb, comp_op0=nl.greater_equal, comp_op1=nl.less_equal,
                                              bound0=zero_b, bound1=b_far_hi, range_start=0, on_false_value=-3.4028235e+38)
                            s_win = nl.ndarray((128, k_sub), dtype=nl.float32, buffer=nl.sbuf)
                            nisa.range_select(dst=s_win, on_true_tile=s_p, comp_op0=nl.greater, comp_op1=nl.less_equal,
                                              bound0=b_far_hi, bound1=b_win_hi, range_start=0, on_false_value=-3.4028235e+38)
                            s_all = nl.ndarray((128, k_sub), dtype=nl.float32, buffer=nl.sbuf)
                            nisa.tensor_tensor(dst=s_all, data1=s_far, data2=s_win, op=nl.maximum)

                    e_s = nl.ndarray((128, k_sub), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation(dst=e_s, op=nl.exp, data=s_all, bias=neg_m_all[0:128, r:r + 1])
                    P_f = nl.ndarray((128, k_sub), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation(dst=P_f, op=nl.copy, data=e_s, scale=il_all[0:128, r:r + 1])
                    P_b = nl.ndarray((128, k_sub), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=P_b, src=P_f, engine=nisa.scalar_engine)

                    dp = nl.ndarray((128, k_sub), dtype=nl.float32, buffer=nl.psum)
                    for d2 in nl.affine_range(n_d256):
                        nisa.nc_matmul(dst=dp, stationary=dO_T_all[0:128, r, d2, 0:2, 0:128],
                                       moving=V_T[0:128, d2, 0:2, 0:k_sub],
                                       perf_mode=nisa.matmul_perf_mode.double_row)
                    dS_f = nl.ndarray((128, k_sub), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.scalar_tensor_tensor(dst=dS_f, data=dp, op0=nl.subtract, operand0=D_all[0:128, r:r + 1],
                                              op1=nl.multiply, operand1=P_f)
                    dS_b = nl.ndarray((128, k_sub), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=dS_b, src=dS_f, engine=nisa.scalar_engine)

                    if far_part:
                        if pure_far:
                            dSf_f = dS_f
                        else:
                            fmask = nl.ndarray((128, k_sub), dtype=nl.float32, buffer=nl.sbuf)
                            nisa.tensor_scalar(dst=fmask, data=col_iota[0:128, 0:k_sub], op0=nl.less_equal, operand0=b_far_hi)
                            dSf_f = nl.ndarray((128, k_sub), dtype=nl.float32, buffer=nl.sbuf)
                            nisa.tensor_tensor(dst=dSf_f, data1=dS_f, data2=fmask, op=nl.multiply)
                        for kk in range(K):
                            ds_k = nl.ndarray((128, k_sub), dtype=nl.float32, buffer=nl.sbuf)
                            nisa.tensor_copy(dst=ds_k, src=zero_512[0:128, 0:k_sub], engine=nisa.scalar_engine)
                            nisa.tensor_copy_predicated(dst=ds_k, src=dSf_f, predicate=eq_all[0:128, kk, 0:k_sub])
                            red = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                            nisa.tensor_reduce(dst=red, op=nl.add, data=ds_k, axis=1)
                            nisa.tensor_tensor(dst=dts_acc[0:128, r, kk:kk + 1],
                                               data1=dts_acc[0:128, r, kk:kk + 1], data2=red, op=nl.add)

                    dq_ps = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.psum)
                    for kb in range(nb_sub):
                        c0 = kb * 128
                        dv_ps = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.psum)
                        nisa.nc_matmul(dst=dv_ps, stationary=P_b[0:128, c0:c0 + 128], moving=dO_r_all[0:128, r, 0:hd])
                        nisa.tensor_tensor(dst=dv_acc[0:128, kb, 0:hd], data1=dv_acc[0:128, kb, 0:hd], data2=dv_ps, op=nl.add)
                        dk_ps = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.psum)
                        nisa.nc_matmul(dst=dk_ps, stationary=dS_b[0:128, c0:c0 + 128], moving=Q_s_all[0:128, r, 0:hd])
                        nisa.tensor_tensor(dst=dk_acc[0:128, kb, 0:hd], data1=dk_acc[0:128, kb, 0:hd], data2=dk_ps, op=nl.add)
                        tpd = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                        nisa.nc_transpose(dst=tpd, data=dS_b[0:128, c0:c0 + 128])
                        dST = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                        nisa.tensor_copy(dst=dST, src=tpd, engine=nisa.scalar_engine)
                        nisa.nc_matmul(dst=dq_ps, stationary=dST, moving=K_r[0:128, kb, 0:hd])
                    nisa.tensor_tensor(dst=dq_acc[0:128, r, 0:hd], data1=dq_acc[0:128, r, 0:hd], data2=dq_ps, op=nl.add)
                _store_dkv(k_off, dk_acc, dv_acc)

            for r in nl.affine_range(R):
                q0 = q_h_base + r * 128
                dq_b = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.activation(dst=dq_b, op=nl.copy, data=dq_acc[0:128, r, 0:hd], scale=q_scale)
                nisa.dma_copy(dst=dq_out[q0:q0 + 128, :], src=dq_b)
                nisa.dma_copy(dst=dts_out[q0:q0 + 128, :], src=dts_acc[0:128, r, 0:K])

        return dq_out, dk_out, dv_out, dts_out

    _K2 = (nki_dx_e5m2, nki_dw_e5m2_v4, nki_rope_route_top4_v3, nki_rope_read_top4_fwd_v2, nki_rope_read_top4_bwd_v3)
    return _K2
