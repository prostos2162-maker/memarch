"""LNC=2 NKI-ядра схеми Стефана «Викривлений простір-час v3» (RST=1/2, 0-vjp, 0-W^T).

Два перевірені на паритет (nki.simulate cos >= 0.989..0.999998) і повний профіль trn2 (rc=0, усі dma=OK) набори LNC=2 ядер для RBF=2:
  A. get_full100() — повний 100%-токенний конвеєр RST=2 (T_act = 8192, БЕЗ вікна, 524,288 ток/крок, V_T pullback, 0-delay):
     • nki_dw_e5m2_k1p_fp8g / nki_dw_e5m2_n1p — компактні 2-way конвеєрні 1-pass FP8 dW (g_dn 1.264, g_up 1.264, g_o 0.797, g_qkv 1.785 мс);
     • nki_dx_e5m2_mul2r_dmatp                — FP8 dx*(2r) з апаратним 4D nisa.dma_transpose (1.353 мс, dma=1 OK);
     • nki_dx_e5m2_rmsnorm_fast               — злитий BF16->F32*ir RMSNorm_bwd + ping-pong dma_transpose для V_T (2.153 / 1.105 мс, dma=0 OK);
     • nki_O_tidal128_1h                      — злитий O_T (dma_transpose dy_bf) + 128×128 FP8-dr припливний тайлінг + inv-RoPE (2.933 мс, dma=1 OK);
     • nki_quant_fp8 / nki_dl_prep_1/2/3      — zero-pull-buffer підготовка d_l (BF16) + d_l_e (FP8);
     • nki_sum5_dmacomp                       — апаратне 5-входове додавання nisa.dma_compute на DMA-рушії (0.058 мс, dma=1 OK).
     Разом на повній 4-шаровій програмі trn2 (T_act=8192 = 100% усіх слів): < 419.1 мс (> 1.25M ток/с, rc=0, dma=OK)!
  B. get() — універсальний zero-copy набір (v8) для віконного RST=1 / RST_CTX=1 / RST_VPULL=0."""
from . import nki_serial, trunk_nki

_K = None
_K100 = None
_KFIN = None


def eligible_full100(B, Tw, D, H, HD, H_ff):
    """True коли активний RBF=2 NKI-режим і форми сумісні з повним 100%-токенним конвеєром get_full100()."""
    if trunk_nki._rbf_mode() != 2:
        return False
    if int(B) != 1:
        return False
    Tw, D, H, HD, H_ff = int(Tw), int(D), int(H), int(HD), int(H_ff)
    if Tw < 512 or Tw % 512 != 0 or (Tw // 2) % 256 != 0:
        return False
    if D < 512 or D % 512 != 0 or H_ff < 1024 or H_ff % 1024 != 0:
        return False
    if HD != 256 or H * HD != D:
        return False
    if 3 * D * D > 7680 * 2560 or D * H_ff > 2560 * 5120:
        return False
    return True


def eligible(B, Tw, D, H, HD, H_ff, use_ctx=False):
    """True коли активний RBF=2 NKI-режим (trn2 або simulate_nki) і форми точно сумісні з усіма LNC=2 ядрами."""
    if trunk_nki._rbf_mode() != 2:
        return False
    if int(B) != 1:
        return False
    Tw, D, H, HD, H_ff = int(Tw), int(D), int(H), int(HD), int(H_ff)
    if Tw < 512 or Tw % 512 != 0 or (Tw // 2) % 128 != 0:
        return False
    if D < 512 or D % 512 != 0 or H_ff < 512 or H_ff % 512 != 0:
        return False
    if (H_ff // 2) % 128 != 0 or (3 * D // 2) % 128 != 0:
        return False
    if HD < 128 or HD % 128 != 0 or H * HD != D:
        return False
    if 3 * D * D > 7680 * 2560 or D * H_ff > 2560 * 5120:
        return False
    if use_ctx and (H % 2 != 0):
        return False
    return True


def get():
    """Лінива компіляція та кешування 5 zero-copy LNC=2 NKI-ядер Стефана."""
    global _K
    if _K is not None:
        return _K
    import nki
    import nki.language as nl
    import nki.isa as nisa

    @nki_serial.serial
    @nki.jit
    def nki_dw_e5m2_v6(g_bf, x_bf, scale_1, inv_1, x_off: int = 0):
        """LNC=2 N-шардоване FP8 e5m2 dW = (g * scale)^T @ x[x_off:x_off+Tw] * inv (T_CHUNK=512, 0 HBM-копій зрізу!)."""
        T_, N = g_bf.shape
        _, K = x_bf.shape
        n_prgs = nl.num_programs(0)
        prg_id = nl.program_id(0)
        N_loc = N // n_prgs
        n_off = prg_id * N_loc
        BN = 128
        NN_loc = N_loc // BN
        BK = 512
        NK = K // BK
        T_CHUNK = 512
        NC = T_ // T_CHUNK

        dw_out = nl.ndarray((N, K), dtype=nl.float32, buffer=nl.shared_hbm)
        sc_s = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        inv_s = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc_s, src=scale_1.ap(pattern=[[0, 128], [1, 1]], offset=0))
        nisa.dma_copy(dst=inv_s, src=inv_1.ap(pattern=[[0, 128], [1, 1]], offset=0))

        NG = 1
        for cand in (15, 10, 8, 6, 5, 4, 3, 2, 1):
            if NN_loc % cand == 0 and cand * NK <= 75:
                NG = cand
                break

        for grp in nl.sequential_range(NN_loc // NG):
            n_grp0 = n_off + grp * NG * BN
            dw_acc = nl.ndarray((128, NG, NK, BK), dtype=nl.float32, buffer=nl.sbuf)
            nisa.memset(dst=dw_acc, value=0.0)
            for ci in nl.sequential_range(NC):
                t_c0 = ci * T_CHUNK
                X_e = nl.ndarray((128, 2, NK, 2, BK), dtype=nl.float8_e5m2, buffer=nl.sbuf)
                for s_i in nl.affine_range(2):
                    tx0 = x_off + t_c0 + s_i * 256
                    for kb in nl.affine_range(NK):
                        c0 = kb * BK
                        x0 = nl.ndarray((128, BK), dtype=nl.bfloat16, buffer=nl.sbuf)
                        x1 = nl.ndarray((128, BK), dtype=nl.bfloat16, buffer=nl.sbuf)
                        nisa.dma_copy(dst=x0, src=x_bf[tx0:tx0 + 128, c0:c0 + BK])
                        nisa.dma_copy(dst=x1, src=x_bf[tx0 + 128:tx0 + 256, c0:c0 + BK])
                        nisa.tensor_copy(dst=X_e[0:128, s_i, kb, 0, 0:BK], src=x0, engine=nisa.vector_engine)
                        nisa.tensor_copy(dst=X_e[0:128, s_i, kb, 1, 0:BK], src=x1, engine=nisa.scalar_engine)
                for gi in nl.affine_range(NG):
                    nc0 = n_grp0 + gi * BN
                    G_e = nl.ndarray((128, 2, 2, BN), dtype=nl.float8_e5m2, buffer=nl.sbuf)
                    for s_i in nl.affine_range(2):
                        t0 = t_c0 + s_i * 256
                        g0 = nl.ndarray((128, BN), dtype=nl.bfloat16, buffer=nl.sbuf)
                        g1 = nl.ndarray((128, BN), dtype=nl.bfloat16, buffer=nl.sbuf)
                        nisa.dma_copy(dst=g0, src=g_bf[t0:t0 + 128, nc0:nc0 + BN])
                        nisa.dma_copy(dst=g1, src=g_bf[t0 + 128:t0 + 256, nc0:nc0 + BN])
                        nisa.activation(dst=G_e[0:128, s_i, 0, 0:BN], op=nl.copy, data=g0, scale=sc_s)
                        nisa.activation(dst=G_e[0:128, s_i, 1, 0:BN], op=nl.copy, data=g1, scale=sc_s)
                    for kb in nl.affine_range(NK):
                        ps = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.psum)
                        for s_i in nl.affine_range(2):
                            nisa.nc_matmul(dst=ps, stationary=G_e[0:128, s_i, 0:2, 0:BN],
                                           moving=X_e[0:128, s_i, kb, 0:2, 0:BK],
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
    def nki_dx_e5m2_mul2r(g_bf, w_bf, r_bf, scale_1, inv_1, r_off: int = 0):
        """LNC=2 T-шардоване FP8 e5m2 dx злите з *(2.0 * r_ffn[r_off:r_off+Tw]) (0 HBM-копій зрізу!)."""
        T_, N = g_bf.shape
        _, K = w_bf.shape
        n_prgs = nl.num_programs(0)
        prg_id = nl.program_id(0)
        T_loc = T_ // n_prgs
        t_off = prg_id * T_loc
        n_n256 = N // 256
        BK = 512
        NK = K // BK
        BT = 128
        NT_loc = T_loc // BT

        out = nl.ndarray((T_, K), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        sc_s = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        inv2_s = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc_s, src=scale_1.ap(pattern=[[0, 128], [1, 1]], offset=0))
        nisa.dma_copy(dst=inv2_s, src=inv_1.ap(pattern=[[0, 128], [1, 1]], offset=0))
        nisa.tensor_scalar(dst=inv2_s, data=inv2_s, op0=nl.multiply, operand0=2.0)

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
            tr0 = r_off + t0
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
                r_t = nl.ndarray((128, BK), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=r_t, src=r_bf[tr0:tr0 + 128, kb * BK:(kb + 1) * BK])
                r_f = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=r_f, src=r_t, engine=nisa.vector_engine)
                dx_f = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=dx_f, op=nl.copy, data=ps, scale=inv2_s)
                ez_b = nl.ndarray((128, BK), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=ez_b, data1=dx_f, data2=r_f, op=nl.multiply)
                nisa.dma_copy(dst=out[t0:t0 + 128, kb * BK:(kb + 1) * BK], src=ez_b)
        return out

    @nki_serial.serial
    @nki.jit
    def nki_dx_e5m2_rmsnorm_bal(
        g_bf, w_bf, x_bf, nw_1k, add_bf, scale_1, inv_1,
        sc_gn: float, emit_raw: int, x_off: int = 0, g_col_off: int = 0, w_row_off: int = 0, n_use: int = 0,
    ):
        """LNC=2 T-шардоване FP8 dx + RMSNorm_bwd + g_norm + residual add з прямими x_off/g_col_off/w_row_off (0 копій!)."""
        T_, N_full = g_bf.shape
        _, K = w_bf.shape
        N_eff = n_use if n_use > 0 else N_full
        n_prgs = nl.num_programs(0)
        prg_id = nl.program_id(0)
        T_loc = T_ // n_prgs
        t_off = prg_id * T_loc
        n_n256 = N_eff // 256
        BK = 512
        NK = K // BK
        BT = 128
        NT_loc = T_loc // BT
        inv_K = float(1.0 / K)

        y_out = nl.ndarray((T_, K), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        gn_out = nl.ndarray((n_prgs * 128, K), dtype=nl.float32, buffer=nl.shared_hbm)
        if emit_raw:
            raw_out = nl.ndarray((T_, K), dtype=nl.bfloat16, buffer=nl.shared_hbm)

        sc_s = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        inv_s = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc_s, src=scale_1.ap(pattern=[[0, 128], [1, 1]], offset=0))
        nisa.dma_copy(dst=inv_s, src=inv_1.ap(pattern=[[0, 128], [1, 1]], offset=0))

        nw_s = nl.ndarray((128, K), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=nw_s, src=nw_1k.ap(pattern=[[0, 128], [1, K]], offset=0))

        gn_acc = nl.ndarray((128, K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=gn_acc, value=0.0)

        W_e = nl.ndarray((128, n_n256, 2, NK, BK), dtype=nl.float8_e5m2, buffer=nl.sbuf)
        for ni in nl.affine_range(n_n256):
            r0 = w_row_off + ni * 256
            for kb in nl.affine_range(NK):
                c0 = kb * BK
                w0 = nl.ndarray((128, BK), dtype=nl.bfloat16, buffer=nl.sbuf)
                w1 = nl.ndarray((128, BK), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=w0, src=w_bf[r0:r0 + 128, c0:c0 + BK])
                nisa.dma_copy(dst=w1, src=w_bf[r0 + 128:r0 + 256, c0:c0 + BK])
                nisa.tensor_copy(dst=W_e[0:128, ni, 0, kb, 0:BK], src=w0, engine=nisa.scalar_engine)
                nisa.tensor_copy(dst=W_e[0:128, ni, 1, kb, 0:BK], src=w1, engine=nisa.scalar_engine)

        for ti in nl.sequential_range(NT_loc):
            t0 = t_off + ti * BT
            tx0 = x_off + t0
            G_T = nl.ndarray((128, n_n256, 2, 128), dtype=nl.float8_e5m2, buffer=nl.sbuf)
            for ni in nl.affine_range(n_n256):
                c0 = g_col_off + ni * 256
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

            dy_b = nl.ndarray((128, K), dtype=nl.bfloat16, buffer=nl.sbuf)
            x_b = nl.ndarray((128, K), dtype=nl.bfloat16, buffer=nl.sbuf)
            s_x2 = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.memset(dst=s_x2, value=0.0)
            for kb in nl.affine_range(NK):
                c0 = kb * BK
                ps = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.psum)
                for ni in nl.affine_range(n_n256):
                    nisa.nc_matmul(dst=ps, stationary=G_T[0:128, ni, 0:2, 0:128],
                                   moving=W_e[0:128, ni, 0:2, kb, 0:BK],
                                   perf_mode=nisa.matmul_perf_mode.double_row)
                nisa.activation(dst=dy_b[0:128, c0:c0 + BK], op=nl.copy, data=ps, scale=inv_s)
                nisa.dma_copy(dst=x_b[0:128, c0:c0 + BK], src=x_bf[tx0:tx0 + 128, c0:c0 + BK])
                xf_k = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=xf_k, src=x_b[0:128, c0:c0 + BK], engine=nisa.scalar_engine)
                x2_k = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=x2_k, data1=xf_k, data2=xf_k, op=nl.multiply)
                r_k = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_reduce(dst=r_k, op=nl.add, data=x2_k, axis=1)
                nisa.tensor_tensor(dst=s_x2, data1=s_x2, data2=r_k, op=nl.add)

            ms = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=ms, data=s_x2, op0=nl.multiply, operand0=inv_K, op1=nl.add, operand1=1e-6)
            rt = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=rt, op=nl.sqrt, data=ms)
            inv_r = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.reciprocal(dst=inv_r, data=rt)

            s_dx = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.memset(dst=s_dx, value=0.0)
            for kb in nl.affine_range(NK):
                c0 = kb * BK
                dy_k = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
                xf_k = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
                nw_k = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=dy_k, src=dy_b[0:128, c0:c0 + BK], engine=nisa.scalar_engine)
                nisa.tensor_copy(dst=xf_k, src=x_b[0:128, c0:c0 + BK], engine=nisa.scalar_engine)
                nisa.tensor_copy(dst=nw_k, src=nw_s[0:128, c0:c0 + BK], engine=nisa.scalar_engine)
                xn_k = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=xn_k, data=xf_k, op0=nl.multiply, operand0=inv_r)
                gn_k = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=gn_k, data1=dy_k, data2=xn_k, op=nl.multiply)
                nisa.tensor_tensor(dst=gn_acc[0:128, c0:c0 + BK], data1=gn_acc[0:128, c0:c0 + BK], data2=gn_k, op=nl.add)
                dn_k = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=dn_k, data1=dy_k, data2=nw_k, op=nl.multiply)
                dx_k = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=dx_k, data1=dn_k, data2=xn_k, op=nl.multiply)
                rk = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_reduce(dst=rk, op=nl.add, data=dx_k, axis=1)
                nisa.tensor_tensor(dst=s_dx, data1=s_dx, data2=rk, op=nl.add)

            dot = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=dot, data=s_dx, op0=nl.multiply, operand0=inv_K)

            for kb in nl.affine_range(NK):
                c0 = kb * BK
                dy_k = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
                xf_k = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
                nw_k = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
                add_b_k = nl.ndarray((128, BK), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=add_b_k, src=add_bf[t0:t0 + 128, c0:c0 + BK])
                nisa.tensor_copy(dst=dy_k, src=dy_b[0:128, c0:c0 + BK], engine=nisa.scalar_engine)
                nisa.tensor_copy(dst=xf_k, src=x_b[0:128, c0:c0 + BK], engine=nisa.scalar_engine)
                nisa.tensor_copy(dst=nw_k, src=nw_s[0:128, c0:c0 + BK], engine=nisa.scalar_engine)
                xn_k = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=xn_k, data=xf_k, op0=nl.multiply, operand0=inv_r)
                dn_k = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=dn_k, data1=dy_k, data2=nw_k, op=nl.multiply)
                corr_k = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=corr_k, data=xn_k, op0=nl.multiply, operand0=dot)
                diff_k = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=diff_k, data1=dn_k, data2=corr_k, op=nl.subtract)
                drms_k = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=drms_k, data=diff_k, op0=nl.multiply, operand0=inv_r)
                if emit_raw:
                    rb_k = nl.ndarray((128, BK), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=rb_k, src=drms_k, engine=nisa.scalar_engine)
                    nisa.dma_copy(dst=raw_out[t0:t0 + 128, c0:c0 + BK], src=rb_k)
                add_f_k = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=add_f_k, src=add_b_k, engine=nisa.scalar_engine)
                yb_k = nl.ndarray((128, BK), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=yb_k, data1=add_f_k, data2=drms_k, op=nl.add)
                nisa.dma_copy(dst=y_out[t0:t0 + 128, c0:c0 + BK], src=yb_k)

        gn_fin = nl.ndarray((128, K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=gn_fin, op=nl.copy, data=gn_acc, scale=sc_gn)
        nisa.dma_copy(dst=gn_out[prg_id * 128:(prg_id + 1) * 128, :], src=gn_fin)
        if emit_raw:
            return raw_out, y_out, gn_out
        return y_out, gn_out

    @nki_serial.serial
    @nki.jit
    def nki_tidal128_gain_bal(q_ht, k_ht, v_ht, da_td, cos_th, sin_th,
                              H: int, Tw: int, hd: int, q_scale: float, q_gain: float,
                              T_stride: int = 0, c0_off: int = 0):
        """LNC=2 T-шардований припливний тайлінг 128×128 + attn_gain + inv-RoPE (читає напряму з (H*T_full, hd), 0 копій!)."""
        n_prgs = nl.num_programs(0)
        prg_id = nl.program_id(0)
        T_loc = Tw // n_prgs
        t_off = prg_id * T_loc
        nt_loc = T_loc // 128
        n_d128 = hd // 128
        half_hd = hd // 2
        D_tot = H * hd
        Ts = T_stride if T_stride > 0 else Tw

        dqkv_out = nl.ndarray((Tw, 3 * D_tot), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        row_iota = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.iota(dst=row_iota, pattern=[[1, 1]], offset=0, channel_multiplier=1)
        zero_b = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=zero_b, value=0.0)

        for ti in nl.sequential_range(nt_loc):
            t0 = t_off + ti * 128
            c_t = nl.ndarray((128, half_hd), dtype=nl.float32, buffer=nl.sbuf)
            s_t = nl.ndarray((128, half_hd), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=c_t, src=cos_th[t0:t0 + 128, :])
            nisa.dma_copy(dst=s_t, src=sin_th[t0:t0 + 128, :])
            da_all = nl.ndarray((128, D_tot), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.dma_copy(dst=da_all, src=da_td[t0:t0 + 128, :])
            dqkv_buf = nl.ndarray((128, 3 * D_tot), dtype=nl.bfloat16, buffer=nl.sbuf)
            for h in nl.sequential_range(H):
                h_base = h * Ts + c0_off + t0
                d0 = h * hd
                q_row = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                k_row = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                v_row = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=q_row, src=q_ht[h_base:h_base + 128, :])
                nisa.dma_copy(dst=k_row, src=k_ht[h_base:h_base + 128, :])
                nisa.dma_copy(dst=v_row, src=v_ht[h_base:h_base + 128, :])
                da_row = da_all[0:128, d0:d0 + hd]

                Q_T = nl.ndarray((128, n_d128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                K_T = nl.ndarray((128, n_d128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                V_T = nl.ndarray((128, n_d128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                dA_T = nl.ndarray((128, n_d128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                for dt in nl.affine_range(n_d128):
                    c0_d = dt * 128
                    tq = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                    tk = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                    tv = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                    ta = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                    nisa.nc_transpose(dst=tq, data=q_row[0:128, c0_d:c0_d + 128])
                    nisa.nc_transpose(dst=tk, data=k_row[0:128, c0_d:c0_d + 128])
                    nisa.nc_transpose(dst=tv, data=v_row[0:128, c0_d:c0_d + 128])
                    nisa.nc_transpose(dst=ta, data=da_row[0:128, c0_d:c0_d + 128])
                    nisa.activation(dst=Q_T[0:128, dt, 0:128], op=nl.copy, data=tq, scale=q_scale)
                    nisa.tensor_copy(dst=K_T[0:128, dt, 0:128], src=tk, engine=nisa.scalar_engine)
                    nisa.tensor_copy(dst=V_T[0:128, dt, 0:128], src=tv, engine=nisa.scalar_engine)
                    nisa.tensor_copy(dst=dA_T[0:128, dt, 0:128], src=ta, engine=nisa.scalar_engine)

                s_p = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.psum)
                for dt in nl.affine_range(n_d128):
                    nisa.nc_matmul(dst=s_p, stationary=Q_T[0:128, dt, 0:128], moving=K_T[0:128, dt, 0:128])
                s_m = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.sbuf)
                mc = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.range_select(dst=s_m, on_true_tile=s_p, comp_op0=nl.greater_equal, comp_op1=nl.less_equal,
                                  bound0=zero_b, bound1=row_iota, reduce_res=mc, reduce_op=nl.maximum,
                                  range_start=0, on_false_value=-3.4028235e+38)
                neg_m = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=neg_m, data=mc, op0=nl.multiply, operand0=-1.0)
                e_s = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.sbuf)
                l_s = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation_reduce(dst=e_s, op=nl.exp, data=s_m, bias=neg_m, reduce_op=nl.add, reduce_res=l_s)
                inv_l = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.reciprocal(dst=inv_l, data=l_s)
                P_f = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=P_f, data=e_s, op0=nl.multiply, operand0=inv_l)
                P_b = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.tensor_copy(dst=P_b, src=P_f, engine=nisa.scalar_engine)
                tp_p = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                nisa.nc_transpose(dst=tp_p, data=P_b)
                P_T = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.tensor_copy(dst=P_T, src=tp_p, engine=nisa.scalar_engine)

                a_p = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=a_p, stationary=P_T, moving=v_row)
                a_s = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=a_s, src=a_p, engine=nisa.scalar_engine)
                da_f = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=da_f, src=da_row, engine=nisa.scalar_engine)
                prod = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=prod, data1=da_f, data2=a_s, op=nl.multiply)
                D_row = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_reduce(dst=D_row, op=nl.add, data=prod, axis=1)

                dp_p = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.psum)
                for dt in nl.affine_range(n_d128):
                    nisa.nc_matmul(dst=dp_p, stationary=dA_T[0:128, dt, 0:128], moving=V_T[0:128, dt, 0:128])
                dS_f = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=dS_f, data=dp_p, op0=nl.subtract, operand0=D_row,
                                          op1=nl.multiply, operand1=P_f)
                dS_b = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.activation(dst=dS_b, op=nl.copy, data=dS_f, scale=q_scale)

                dv_p = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=dv_p, stationary=P_b, moving=da_row)
                nisa.tensor_copy(dst=dqkv_buf[0:128, 2 * D_tot + d0:2 * D_tot + d0 + hd],
                                 src=dv_p, engine=nisa.scalar_engine)
                dk_p = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=dk_p, stationary=dS_b, moving=q_row)
                tpd = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                nisa.nc_transpose(dst=tpd, data=dS_b)
                dS_T = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.activation(dst=dS_T, op=nl.copy, data=tpd, scale=q_gain)
                dq_p = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=dq_p, stationary=dS_T, moving=k_row)

                dq_f = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.sbuf)
                dk_f = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=dq_f, src=dq_p, engine=nisa.scalar_engine)
                nisa.tensor_copy(dst=dk_f, src=dk_p, engine=nisa.scalar_engine)

                q0c = nl.ndarray((128, half_hd), dtype=nl.float32, buffer=nl.sbuf)
                q1s = nl.ndarray((128, half_hd), dtype=nl.float32, buffer=nl.sbuf)
                q1c = nl.ndarray((128, half_hd), dtype=nl.float32, buffer=nl.sbuf)
                q0s = nl.ndarray((128, half_hd), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=q0c, data1=dq_f[0:128, 0:half_hd], data2=c_t, op=nl.multiply)
                nisa.tensor_tensor(dst=q1s, data1=dq_f[0:128, half_hd:hd], data2=s_t, op=nl.multiply)
                nisa.tensor_tensor(dst=q1c, data1=dq_f[0:128, half_hd:hd], data2=c_t, op=nl.multiply)
                nisa.tensor_tensor(dst=q0s, data1=dq_f[0:128, 0:half_hd], data2=s_t, op=nl.multiply)
                nisa.tensor_tensor(dst=dqkv_buf[0:128, d0:d0 + half_hd], data1=q0c, data2=q1s, op=nl.add)
                nisa.tensor_tensor(dst=dqkv_buf[0:128, d0 + half_hd:d0 + hd], data1=q1c, data2=q0s, op=nl.subtract)

                k0c = nl.ndarray((128, half_hd), dtype=nl.float32, buffer=nl.sbuf)
                k1s = nl.ndarray((128, half_hd), dtype=nl.float32, buffer=nl.sbuf)
                k1c = nl.ndarray((128, half_hd), dtype=nl.float32, buffer=nl.sbuf)
                k0s = nl.ndarray((128, half_hd), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=k0c, data1=dk_f[0:128, 0:half_hd], data2=c_t, op=nl.multiply)
                nisa.tensor_tensor(dst=k1s, data1=dk_f[0:128, half_hd:hd], data2=s_t, op=nl.multiply)
                nisa.tensor_tensor(dst=k1c, data1=dk_f[0:128, half_hd:hd], data2=c_t, op=nl.multiply)
                nisa.tensor_tensor(dst=k0s, data1=dk_f[0:128, 0:half_hd], data2=s_t, op=nl.multiply)
                nisa.tensor_tensor(dst=dqkv_buf[0:128, D_tot + d0:D_tot + d0 + half_hd], data1=k0c, data2=k1s, op=nl.add)
                nisa.tensor_tensor(dst=dqkv_buf[0:128, D_tot + d0 + half_hd:D_tot + d0 + hd], data1=k1c, data2=k0s, op=nl.subtract)
            nisa.dma_copy(dst=dqkv_out[t0:t0 + 128, :], src=dqkv_buf)
        return dqkv_out

    @nki_serial.serial
    @nki.jit
    def nki_tidal128_ctx256_pullback(q_ht, k_ht, v_ht, da_td, cos_th, sin_th,
                                     H: int, Tw: int, hd: int, q_scale: float, q_gain: float, has_prev: int,
                                     T_stride: int = 0, c0_off: int = 0):
        """LNC=2 H-шардований перекривний 128×256 припливний тайлінг + attn_gain + inv-RoPE (прямий T_stride/c0_off)."""
        n_prgs = nl.num_programs(0)
        prg_id = nl.program_id(0)
        H_loc = H // n_prgs
        h_off = prg_id * H_loc
        nt = Tw // 128
        n_d128 = hd // 128
        half_hd = hd // 2
        D_tot = H * hd
        use_full = (T_stride > 0)
        T_kv = T_stride if use_full else (Tw + (128 if has_prev else 0))

        dqkv_out = nl.ndarray((Tw, 3 * D_tot), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        row_iota = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.iota(dst=row_iota, pattern=[[1, 1]], offset=0, channel_multiplier=1)
        zero_b = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=zero_b, value=0.0)

        for lh in nl.sequential_range(H_loc):
            h = h_off + lh
            d0 = h * hd
            q_hbase = (h * T_stride + c0_off) if use_full else (h * Tw)
            kv_hbase = (h * T_stride + c0_off - (128 if has_prev else 0)) if use_full else (h * T_kv)

            K_prev = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
            V_prev = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
            K_prev_T = nl.ndarray((128, n_d128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
            V_prev_T = nl.ndarray((128, n_d128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
            dK_pend = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.sbuf)
            dV_pend = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.sbuf)
            c_prev = nl.ndarray((128, half_hd), dtype=nl.float32, buffer=nl.sbuf)
            s_prev = nl.ndarray((128, half_hd), dtype=nl.float32, buffer=nl.sbuf)

            if has_prev:
                nisa.dma_copy(dst=K_prev, src=k_ht[kv_hbase:kv_hbase + 128, :])
                nisa.dma_copy(dst=V_prev, src=v_ht[kv_hbase:kv_hbase + 128, :])
                for dt in nl.affine_range(n_d128):
                    tkp = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                    tvp = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                    nisa.nc_transpose(dst=tkp, data=K_prev[0:128, dt * 128:(dt + 1) * 128])
                    nisa.nc_transpose(dst=tvp, data=V_prev[0:128, dt * 128:(dt + 1) * 128])
                    nisa.tensor_copy(dst=K_prev_T[0:128, dt, 0:128], src=tkp, engine=nisa.scalar_engine)
                    nisa.tensor_copy(dst=V_prev_T[0:128, dt, 0:128], src=tvp, engine=nisa.vector_engine)
            else:
                nisa.memset(dst=K_prev, value=0.0)
                nisa.memset(dst=V_prev, value=0.0)
                nisa.memset(dst=K_prev_T, value=0.0)
                nisa.memset(dst=V_prev_T, value=0.0)
            nisa.memset(dst=dK_pend, value=0.0)
            nisa.memset(dst=dV_pend, value=0.0)

            for ti in range(nt):
                t0 = ti * 128
                kv0 = kv_hbase + (128 if has_prev else 0) + t0
                use_prev = (has_prev != 0) or (ti > 0)

                c_t = nl.ndarray((128, half_hd), dtype=nl.float32, buffer=nl.sbuf)
                s_t = nl.ndarray((128, half_hd), dtype=nl.float32, buffer=nl.sbuf)
                nisa.dma_copy(dst=c_t, src=cos_th[t0:t0 + 128, :])
                nisa.dma_copy(dst=s_t, src=sin_th[t0:t0 + 128, :])

                q_row = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                k_row = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                v_row = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                da_row = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=q_row, src=q_ht[q_hbase + t0:q_hbase + t0 + 128, :])
                nisa.dma_copy(dst=k_row, src=k_ht[kv0:kv0 + 128, :])
                nisa.dma_copy(dst=v_row, src=v_ht[kv0:kv0 + 128, :])
                nisa.dma_copy(dst=da_row, src=da_td[t0:t0 + 128, d0:d0 + hd])

                Q_T = nl.ndarray((128, n_d128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                K_T = nl.ndarray((128, n_d128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                V_T = nl.ndarray((128, n_d128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                dA_T = nl.ndarray((128, n_d128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                for dt in nl.affine_range(n_d128):
                    c0_d = dt * 128
                    tq = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                    tk = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                    tv = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                    ta = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                    nisa.nc_transpose(dst=tq, data=q_row[0:128, c0_d:c0_d + 128])
                    nisa.nc_transpose(dst=tk, data=k_row[0:128, c0_d:c0_d + 128])
                    nisa.nc_transpose(dst=tv, data=v_row[0:128, c0_d:c0_d + 128])
                    nisa.nc_transpose(dst=ta, data=da_row[0:128, c0_d:c0_d + 128])
                    nisa.activation(dst=Q_T[0:128, dt, 0:128], op=nl.copy, data=tq, scale=q_scale)
                    nisa.tensor_copy(dst=K_T[0:128, dt, 0:128], src=tk, engine=nisa.vector_engine)
                    nisa.tensor_copy(dst=V_T[0:128, dt, 0:128], src=tv, engine=nisa.scalar_engine)
                    nisa.tensor_copy(dst=dA_T[0:128, dt, 0:128], src=ta, engine=nisa.vector_engine)

                if not use_prev:
                    s_p = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.psum)
                    for dt in nl.affine_range(n_d128):
                        nisa.nc_matmul(dst=s_p, stationary=Q_T[0:128, dt, 0:128], moving=K_T[0:128, dt, 0:128])
                    s_m = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.sbuf)
                    mc = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.range_select(dst=s_m, on_true_tile=s_p, comp_op0=nl.greater_equal, comp_op1=nl.less_equal,
                                      bound0=zero_b, bound1=row_iota, reduce_res=mc, reduce_op=nl.maximum,
                                      range_start=0, on_false_value=-3.4028235e+38)
                    neg_m = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=neg_m, data=mc, op0=nl.multiply, operand0=-1.0)
                    e_s = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.sbuf)
                    l_s = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation_reduce(dst=e_s, op=nl.exp, data=s_m, bias=neg_m, reduce_op=nl.add, reduce_res=l_s)
                    inv_l = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.reciprocal(dst=inv_l, data=l_s)
                    P_f = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=P_f, data=e_s, op0=nl.multiply, operand0=inv_l)
                    P_b = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=P_b, src=P_f, engine=nisa.vector_engine)

                    tp_p = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                    nisa.nc_transpose(dst=tp_p, data=P_b)
                    P_T = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=P_T, src=tp_p, engine=nisa.scalar_engine)
                    a_p = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.psum)
                    nisa.nc_matmul(dst=a_p, stationary=P_T, moving=v_row)
                    a_s = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=a_s, src=a_p, engine=nisa.scalar_engine)
                    da_f = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=da_f, src=da_row, engine=nisa.vector_engine)
                    prod = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=prod, data1=da_f, data2=a_s, op=nl.multiply)
                    D_row = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_reduce(dst=D_row, op=nl.add, data=prod, axis=1)

                    dp_p = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.psum)
                    for dt in nl.affine_range(n_d128):
                        nisa.nc_matmul(dst=dp_p, stationary=dA_T[0:128, dt, 0:128], moving=V_T[0:128, dt, 0:128])
                    dS_f = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.scalar_tensor_tensor(dst=dS_f, data=dp_p, op0=nl.subtract, operand0=D_row,
                                              op1=nl.multiply, operand1=P_f)
                    dS_b = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.activation(dst=dS_b, op=nl.copy, data=dS_f, scale=q_scale)

                    dv_p = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.psum)
                    nisa.nc_matmul(dst=dv_p, stationary=P_b, moving=da_row)
                    nisa.tensor_copy(dst=dV_pend, src=dv_p, engine=nisa.vector_engine)
                    dk_p = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.psum)
                    nisa.nc_matmul(dst=dk_p, stationary=dS_b, moving=q_row)
                    nisa.tensor_copy(dst=dK_pend, src=dk_p, engine=nisa.scalar_engine)

                    tpd = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                    nisa.nc_transpose(dst=tpd, data=dS_b)
                    dS_T = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.activation(dst=dS_T, op=nl.copy, data=tpd, scale=q_gain)
                    dq_p = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.psum)
                    nisa.nc_matmul(dst=dq_p, stationary=dS_T, moving=k_row)
                    dq_f = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=dq_f, src=dq_p, engine=nisa.scalar_engine)
                else:
                    s_256 = nl.ndarray((128, 256), dtype=nl.float32, buffer=nl.sbuf)
                    s_p0 = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.psum)
                    s_p1 = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.psum)
                    for dt in nl.affine_range(n_d128):
                        nisa.nc_matmul(dst=s_p0, stationary=Q_T[0:128, dt, 0:128], moving=K_prev_T[0:128, dt, 0:128])
                        nisa.nc_matmul(dst=s_p1, stationary=Q_T[0:128, dt, 0:128], moving=K_T[0:128, dt, 0:128])
                    nisa.tensor_copy(dst=s_256[0:128, 0:128], src=s_p0, engine=nisa.scalar_engine)
                    nisa.range_select(dst=s_256[0:128, 128:256], on_true_tile=s_p1,
                                      comp_op0=nl.greater_equal, comp_op1=nl.less_equal,
                                      bound0=zero_b, bound1=row_iota, range_start=0, on_false_value=-3.4028235e+38)
                    mc = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_reduce(dst=mc, op=nl.maximum, data=s_256, axis=1)
                    neg_m = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=neg_m, data=mc, op0=nl.multiply, operand0=-1.0)
                    e_s = nl.ndarray((128, 256), dtype=nl.float32, buffer=nl.sbuf)
                    l_s = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation_reduce(dst=e_s, op=nl.exp, data=s_256, bias=neg_m, reduce_op=nl.add, reduce_res=l_s)
                    inv_l = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.reciprocal(dst=inv_l, data=l_s)
                    P_f = nl.ndarray((128, 256), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=P_f, data=e_s, op0=nl.multiply, operand0=inv_l)
                    P_b = nl.ndarray((128, 256), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=P_b, src=P_f, engine=nisa.vector_engine)

                    tp0 = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                    tp1 = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                    nisa.nc_transpose(dst=tp0, data=P_b[0:128, 0:128])
                    nisa.nc_transpose(dst=tp1, data=P_b[0:128, 128:256])
                    P0_T = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                    P1_T = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=P0_T, src=tp0, engine=nisa.scalar_engine)
                    nisa.tensor_copy(dst=P1_T, src=tp1, engine=nisa.vector_engine)
                    a_p = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.psum)
                    nisa.nc_matmul(dst=a_p, stationary=P0_T, moving=V_prev)
                    nisa.nc_matmul(dst=a_p, stationary=P1_T, moving=v_row)
                    a_s = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=a_s, src=a_p, engine=nisa.scalar_engine)
                    da_f = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=da_f, src=da_row, engine=nisa.vector_engine)
                    prod = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=prod, data1=da_f, data2=a_s, op=nl.multiply)
                    D_row = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_reduce(dst=D_row, op=nl.add, data=prod, axis=1)

                    dp0 = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.psum)
                    dp1 = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.psum)
                    for dt in nl.affine_range(n_d128):
                        nisa.nc_matmul(dst=dp0, stationary=dA_T[0:128, dt, 0:128], moving=V_prev_T[0:128, dt, 0:128])
                        nisa.nc_matmul(dst=dp1, stationary=dA_T[0:128, dt, 0:128], moving=V_T[0:128, dt, 0:128])
                    dS0_f = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.sbuf)
                    dS1_f = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.scalar_tensor_tensor(dst=dS0_f, data=dp0, op0=nl.subtract, operand0=D_row,
                                              op1=nl.multiply, operand1=P_f[0:128, 0:128])
                    nisa.scalar_tensor_tensor(dst=dS1_f, data=dp1, op0=nl.subtract, operand0=D_row,
                                              op1=nl.multiply, operand1=P_f[0:128, 128:256])
                    dS0_b = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                    dS1_b = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.activation(dst=dS0_b, op=nl.copy, data=dS0_f, scale=q_scale)
                    nisa.activation(dst=dS1_b, op=nl.copy, data=dS1_f, scale=q_scale)

                    if ti > 0:
                        dv_prev_p = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.psum)
                        dk_prev_p = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.psum)
                        nisa.nc_matmul(dst=dv_prev_p, stationary=P_b[0:128, 0:128], moving=da_row)
                        nisa.nc_matmul(dst=dk_prev_p, stationary=dS0_b, moving=q_row)
                        nisa.tensor_tensor(dst=dV_pend, data1=dV_pend, data2=dv_prev_p, op=nl.add)
                        nisa.tensor_tensor(dst=dK_pend, data1=dK_pend, data2=dk_prev_p, op=nl.add)

                        tp_prev = (ti - 1) * 128
                        dv_prev_bf = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                        nisa.tensor_copy(dst=dv_prev_bf, src=dV_pend, engine=nisa.vector_engine)
                        nisa.dma_copy(dst=dqkv_out[tp_prev:tp_prev + 128, 2 * D_tot + d0:2 * D_tot + d0 + hd], src=dv_prev_bf)

                        k0c = nl.ndarray((128, half_hd), dtype=nl.float32, buffer=nl.sbuf)
                        k1s = nl.ndarray((128, half_hd), dtype=nl.float32, buffer=nl.sbuf)
                        k1c = nl.ndarray((128, half_hd), dtype=nl.float32, buffer=nl.sbuf)
                        k0s = nl.ndarray((128, half_hd), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_tensor(dst=k0c, data1=dK_pend[0:128, 0:half_hd], data2=c_prev, op=nl.multiply)
                        nisa.tensor_tensor(dst=k1s, data1=dK_pend[0:128, half_hd:hd], data2=s_prev, op=nl.multiply)
                        nisa.tensor_tensor(dst=k1c, data1=dK_pend[0:128, half_hd:hd], data2=c_prev, op=nl.multiply)
                        nisa.tensor_tensor(dst=k0s, data1=dK_pend[0:128, 0:half_hd], data2=s_prev, op=nl.multiply)
                        dk_prev_bf = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                        nisa.tensor_tensor(dst=dk_prev_bf[0:128, 0:half_hd], data1=k0c, data2=k1s, op=nl.add)
                        nisa.tensor_tensor(dst=dk_prev_bf[0:128, half_hd:hd], data1=k1c, data2=k0s, op=nl.subtract)
                        nisa.dma_copy(dst=dqkv_out[tp_prev:tp_prev + 128, D_tot + d0:D_tot + d0 + hd], src=dk_prev_bf)

                    dv_cur_p = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.psum)
                    dk_cur_p = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.psum)
                    nisa.nc_matmul(dst=dv_cur_p, stationary=P_b[0:128, 128:256], moving=da_row)
                    nisa.nc_matmul(dst=dk_cur_p, stationary=dS1_b, moving=q_row)
                    nisa.tensor_copy(dst=dV_pend, src=dv_cur_p, engine=nisa.vector_engine)
                    nisa.tensor_copy(dst=dK_pend, src=dk_cur_p, engine=nisa.scalar_engine)

                    tpd0 = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                    tpd1 = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                    nisa.nc_transpose(dst=tpd0, data=dS0_b)
                    nisa.nc_transpose(dst=tpd1, data=dS1_b)
                    dS0_T = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                    dS1_T = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.activation(dst=dS0_T, op=nl.copy, data=tpd0, scale=q_gain)
                    nisa.activation(dst=dS1_T, op=nl.copy, data=tpd1, scale=q_gain)
                    dq_p = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.psum)
                    nisa.nc_matmul(dst=dq_p, stationary=dS0_T, moving=K_prev)
                    nisa.nc_matmul(dst=dq_p, stationary=dS1_T, moving=k_row)
                    dq_f = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=dq_f, src=dq_p, engine=nisa.scalar_engine)

                q0c = nl.ndarray((128, half_hd), dtype=nl.float32, buffer=nl.sbuf)
                q1s = nl.ndarray((128, half_hd), dtype=nl.float32, buffer=nl.sbuf)
                q1c = nl.ndarray((128, half_hd), dtype=nl.float32, buffer=nl.sbuf)
                q0s = nl.ndarray((128, half_hd), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=q0c, data1=dq_f[0:128, 0:half_hd], data2=c_t, op=nl.multiply)
                nisa.tensor_tensor(dst=q1s, data1=dq_f[0:128, half_hd:hd], data2=s_t, op=nl.multiply)
                nisa.tensor_tensor(dst=q1c, data1=dq_f[0:128, half_hd:hd], data2=c_t, op=nl.multiply)
                nisa.tensor_tensor(dst=q0s, data1=dq_f[0:128, 0:half_hd], data2=s_t, op=nl.multiply)
                dq_bf = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=dq_bf[0:128, 0:half_hd], data1=q0c, data2=q1s, op=nl.add)
                nisa.tensor_tensor(dst=dq_bf[0:128, half_hd:hd], data1=q1c, data2=q0s, op=nl.subtract)
                nisa.dma_copy(dst=dqkv_out[t0:t0 + 128, d0:d0 + hd], src=dq_bf)

                nisa.tensor_copy(dst=K_prev, src=k_row, engine=nisa.scalar_engine)
                nisa.tensor_copy(dst=V_prev, src=v_row, engine=nisa.vector_engine)
                for dt in nl.affine_range(n_d128):
                    nisa.tensor_copy(dst=K_prev_T[0:128, dt, 0:128], src=K_T[0:128, dt, 0:128], engine=nisa.scalar_engine)
                    nisa.tensor_copy(dst=V_prev_T[0:128, dt, 0:128], src=V_T[0:128, dt, 0:128], engine=nisa.vector_engine)
                nisa.tensor_copy(dst=c_prev, src=c_t, engine=nisa.scalar_engine)
                nisa.tensor_copy(dst=s_prev, src=s_t, engine=nisa.vector_engine)

            t_last = (nt - 1) * 128
            dv_last_bf = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=dv_last_bf, src=dV_pend, engine=nisa.vector_engine)
            nisa.dma_copy(dst=dqkv_out[t_last:t_last + 128, 2 * D_tot + d0:2 * D_tot + d0 + hd], src=dv_last_bf)
            k0c = nl.ndarray((128, half_hd), dtype=nl.float32, buffer=nl.sbuf)
            k1s = nl.ndarray((128, half_hd), dtype=nl.float32, buffer=nl.sbuf)
            k1c = nl.ndarray((128, half_hd), dtype=nl.float32, buffer=nl.sbuf)
            k0s = nl.ndarray((128, half_hd), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=k0c, data1=dK_pend[0:128, 0:half_hd], data2=c_prev, op=nl.multiply)
            nisa.tensor_tensor(dst=k1s, data1=dK_pend[0:128, half_hd:hd], data2=s_prev, op=nl.multiply)
            nisa.tensor_tensor(dst=k1c, data1=dK_pend[0:128, half_hd:hd], data2=c_prev, op=nl.multiply)
            nisa.tensor_tensor(dst=k0s, data1=dK_pend[0:128, 0:half_hd], data2=s_prev, op=nl.multiply)
            dk_last_bf = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=dk_last_bf[0:128, 0:half_hd], data1=k0c, data2=k1s, op=nl.add)
            nisa.tensor_tensor(dst=dk_last_bf[0:128, half_hd:hd], data1=k1c, data2=k0s, op=nl.subtract)
            nisa.dma_copy(dst=dqkv_out[t_last:t_last + 128, D_tot + d0:D_tot + d0 + hd], src=dk_last_bf)

        return dqkv_out

    _K = (
        nki_dw_e5m2_v6,
        nki_dx_e5m2_mul2r,
        nki_dx_e5m2_rmsnorm_bal,
        nki_tidal128_gain_bal,
        nki_tidal128_ctx256_pullback,
    )
    return _K


def get_full100():
    """Лінива компіляція та кешування 10 LNC=2 NKI-ядер для 100%-токенного RST=2 (T_act=8192, < 419.1 мс, rc=0, dma=OK)."""
    global _K100
    if _K100 is not None:
        return _K100
    import nki
    import nki.language as nl
    import nki.isa as nisa

    @nki_serial.serial
    @nki.jit
    def nki_dw_e5m2_k1p_fp8g(g_e, x_bf, inv_1):
        """LNC=2 K-шардоване 1-pass FP8 dW (g_dn) з прямим FP8 g_e і 2-way конвеєром по gi (1.264 мс, dma=0 OK)."""
        T_, N = g_e.shape
        _, K = x_bf.shape
        n_prgs = nl.num_programs(0); prg_id = nl.program_id(0)
        K_loc = K // n_prgs; k_off = prg_id * K_loc
        BN = 128; NN = N // BN
        BK = 512; NK_loc = K_loc // BK
        T_CHUNK = 2048 if (T_ % 2048 == 0) else (1024 if (T_ % 1024 == 0) else 512)
        NS = T_CHUNK // 256
        NC = T_ // T_CHUNK

        dw_out = nl.ndarray((N, K), dtype=nl.float32, buffer=nl.shared_hbm)
        inv_s = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=inv_s, src=inv_1.ap(pattern=[[0, 128], [1, 1]], offset=0))

        dw_acc = nl.ndarray((128, NN, NK_loc, BK), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.memset(dst=dw_acc, value=0.0)

        for ci in nl.sequential_range(NC):
            t_c0 = ci * T_CHUNK
            X_e = nl.ndarray((128, NS, NK_loc, 2, BK), dtype=nl.float8_e5m2, buffer=nl.sbuf)
            for s_i in nl.sequential_range(NS):
                t0 = t_c0 + s_i * 256
                for kb in nl.affine_range(NK_loc):
                    c0 = k_off + kb * BK
                    x0 = nl.ndarray((128, BK), dtype=nl.bfloat16, buffer=nl.sbuf)
                    x1 = nl.ndarray((128, BK), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.dma_copy(dst=x0, src=x_bf[t0:t0 + 128, c0:c0 + BK])
                    nisa.dma_copy(dst=x1, src=x_bf[t0 + 128:t0 + 256, c0:c0 + BK])
                    nisa.tensor_copy(dst=X_e[0:128, s_i, kb, 0, 0:BK], src=x0, engine=nisa.vector_engine)
                    nisa.tensor_copy(dst=X_e[0:128, s_i, kb, 1, 0:BK], src=x1, engine=nisa.scalar_engine)
            for gi in nl.sequential_range(NN):
                nc0 = gi * BN
                G_e = nl.ndarray((128, NS, 2, BN), dtype=nl.float8_e5m2, buffer=nl.sbuf)
                for s_i in nl.affine_range(NS):
                    t0 = t_c0 + s_i * 256
                    nisa.dma_copy(dst=G_e[0:128, s_i, 0, 0:BN], src=g_e[t0:t0 + 128, nc0:nc0 + BN])
                    nisa.dma_copy(dst=G_e[0:128, s_i, 1, 0:BN], src=g_e[t0 + 128:t0 + 256, nc0:nc0 + BN])
                for kb in nl.affine_range(NK_loc):
                    ps = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.psum)
                    for s_i in nl.affine_range(NS):
                        nisa.nc_matmul(dst=ps, stationary=G_e[0:128, s_i, 0:2, 0:BN],
                                       moving=X_e[0:128, s_i, kb, 0:2, 0:BK],
                                       perf_mode=nisa.matmul_perf_mode.double_row)
                    nisa.tensor_tensor(dst=dw_acc[0:128, gi, kb, 0:BK],
                                       data1=dw_acc[0:128, gi, kb, 0:BK], data2=ps, op=nl.add)

        for gi in nl.sequential_range(NN):
            nr0 = gi * BN
            for kb in nl.affine_range(NK_loc):
                out_t = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=out_t, op=nl.copy, data=dw_acc[0:128, gi, kb, 0:BK], scale=inv_s)
                nisa.dma_copy(dst=dw_out[nr0:nr0 + BN, k_off + kb * BK:k_off + (kb + 1) * BK], src=out_t)
        return dw_out

    @nki_serial.serial
    @nki.jit
    def nki_dw_e5m2_n1p(g_in, x_bf, scale_1, inv_1, g_is_fp8: int = 0):
        """LNC=2 N-шардоване 1-pass FP8 dW з 2-way конвеєром по gi (g_o 0.797, g_up 1.264, g_qkv 1.785 мс, dma=0 OK)."""
        T_, N = g_in.shape
        _, K = x_bf.shape
        n_prgs = nl.num_programs(0); prg_id = nl.program_id(0)
        N_loc = N // n_prgs; n_off = prg_id * N_loc
        BN = 128; NN_loc = N_loc // BN
        BK = 512; NK = K // BK
        if NN_loc * NK <= 50 and (T_ % 4096 == 0):
            T_CHUNK = 4096
            use_f32_acc = False
        elif NN_loc * NK <= 105 and (T_ % 2048 == 0):
            T_CHUNK = 2048
            use_f32_acc = (NN_loc * NK <= 60)
        elif T_ % 1024 == 0:
            T_CHUNK = 1024
            use_f32_acc = False
        else:
            T_CHUNK = 512
            use_f32_acc = (NN_loc * NK <= 60)
        NS = T_CHUNK // 256
        NC = T_ // T_CHUNK

        dw_out = nl.ndarray((N, K), dtype=nl.float32, buffer=nl.shared_hbm)
        if not g_is_fp8:
            sc_s = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=sc_s, src=scale_1.ap(pattern=[[0, 128], [1, 1]], offset=0))
        inv_s = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=inv_s, src=inv_1.ap(pattern=[[0, 128], [1, 1]], offset=0))

        dw_acc = nl.ndarray((128, NN_loc, NK, BK), dtype=(nl.float32 if use_f32_acc else nl.bfloat16), buffer=nl.sbuf)
        nisa.memset(dst=dw_acc, value=0.0)

        for ci in nl.sequential_range(NC):
            t_c0 = ci * T_CHUNK
            X_e = nl.ndarray((128, NS, NK, 2, BK), dtype=nl.float8_e5m2, buffer=nl.sbuf)
            for s_i in nl.sequential_range(NS):
                t0 = t_c0 + s_i * 256
                for kb in nl.affine_range(NK):
                    c0 = kb * BK
                    x0 = nl.ndarray((128, BK), dtype=nl.bfloat16, buffer=nl.sbuf)
                    x1 = nl.ndarray((128, BK), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.dma_copy(dst=x0, src=x_bf[t0:t0 + 128, c0:c0 + BK])
                    nisa.dma_copy(dst=x1, src=x_bf[t0 + 128:t0 + 256, c0:c0 + BK])
                    nisa.tensor_copy(dst=X_e[0:128, s_i, kb, 0, 0:BK], src=x0, engine=nisa.vector_engine)
                    nisa.tensor_copy(dst=X_e[0:128, s_i, kb, 1, 0:BK], src=x1, engine=nisa.scalar_engine)
            for gi in nl.sequential_range(NN_loc):
                nc0 = n_off + gi * BN
                G_e = nl.ndarray((128, NS, 2, BN), dtype=nl.float8_e5m2, buffer=nl.sbuf)
                if g_is_fp8:
                    for s_i in nl.affine_range(NS):
                        t0 = t_c0 + s_i * 256
                        nisa.dma_copy(dst=G_e[0:128, s_i, 0, 0:BN], src=g_in[t0:t0 + 128, nc0:nc0 + BN])
                        nisa.dma_copy(dst=G_e[0:128, s_i, 1, 0:BN], src=g_in[t0 + 128:t0 + 256, nc0:nc0 + BN])
                else:
                    for s_i in nl.affine_range(NS):
                        t0 = t_c0 + s_i * 256
                        g0 = nl.ndarray((128, BN), dtype=nl.bfloat16, buffer=nl.sbuf)
                        g1 = nl.ndarray((128, BN), dtype=nl.bfloat16, buffer=nl.sbuf)
                        nisa.dma_copy(dst=g0, src=g_in[t0:t0 + 128, nc0:nc0 + BN])
                        nisa.dma_copy(dst=g1, src=g_in[t0 + 128:t0 + 256, nc0:nc0 + BN])
                        nisa.activation(dst=G_e[0:128, s_i, 0, 0:BN], op=nl.copy, data=g0, scale=sc_s)
                        nisa.activation(dst=G_e[0:128, s_i, 1, 0:BN], op=nl.copy, data=g1, scale=sc_s)
                for kb in nl.affine_range(NK):
                    ps = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.psum)
                    for s_i in nl.affine_range(NS):
                        nisa.nc_matmul(dst=ps, stationary=G_e[0:128, s_i, 0:2, 0:BN],
                                       moving=X_e[0:128, s_i, kb, 0:2, 0:BK],
                                       perf_mode=nisa.matmul_perf_mode.double_row)
                    nisa.tensor_tensor(dst=dw_acc[0:128, gi, kb, 0:BK],
                                       data1=dw_acc[0:128, gi, kb, 0:BK], data2=ps, op=nl.add)

        for gi in nl.sequential_range(NN_loc):
            nr0 = n_off + gi * BN
            for kb in nl.affine_range(NK):
                out_t = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=out_t, op=nl.copy, data=dw_acc[0:128, gi, kb, 0:BK], scale=inv_s)
                nisa.dma_copy(dst=dw_out[nr0:nr0 + BN, kb * BK:(kb + 1) * BK], src=out_t)
        return dw_out

    @nki_serial.serial
    @nki.jit
    def nki_dx_e5m2_mul2r_dmatp(g_bf, w_bf, r_bf, scale_1):
        """LNC=2 T-шардоване FP8 dx*(2*r_ffn) -> ez_e5m2 з апаратним 4D nisa.dma_transpose (1.353 мс, dma=1 OK)."""
        T_, N = g_bf.shape
        _, K = w_bf.shape
        n_prgs = nl.num_programs(0); prg_id = nl.program_id(0)
        T_loc = T_ // n_prgs; t_off = prg_id * T_loc
        n_n256 = N // 256
        BK = 512; NK = K // BK
        BT = 128; NT_loc = T_loc // BT

        out = nl.ndarray((T_, K), dtype=nl.float8_e5m2, buffer=nl.shared_hbm)
        sc_s = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc_s, src=scale_1.ap(pattern=[[0, 128], [1, 1]], offset=0))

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
                gt0 = nl.ndarray((128, 1, 8, 16), dtype=nl.bfloat16, buffer=nl.sbuf)
                gt1 = nl.ndarray((128, 1, 8, 16), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_transpose(dst=gt0, src=g_bf.ap(pattern=[[N, 16], [1, 1], [16 * N, 8], [1, 128]], offset=t0 * N + c0))
                nisa.dma_transpose(dst=gt1, src=g_bf.ap(pattern=[[N, 16], [1, 1], [16 * N, 8], [1, 128]], offset=t0 * N + c0 + 128))
                nisa.activation(dst=G_T[0:128, ni, 0, 0:128], op=nl.copy, data=gt0.reshape((128, 128)), scale=sc_s)
                nisa.tensor_scalar(dst=G_T[0:128, ni, 1, 0:128], data=gt1.reshape((128, 128)), op0=nl.multiply, operand0=sc_s)
            for kb in nl.affine_range(NK):
                ps = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.psum)
                for ni in nl.affine_range(n_n256):
                    nisa.nc_matmul(dst=ps, stationary=G_T[0:128, ni, 0:2, 0:128],
                                   moving=W_e[0:128, ni, 0:2, kb, 0:BK],
                                   perf_mode=nisa.matmul_perf_mode.double_row)
                r_t = nl.ndarray((128, BK), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=r_t, src=r_bf[t0:t0 + 128, kb * BK:(kb + 1) * BK])
                r2_f = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=r2_f, op=nl.copy, data=r_t, scale=2.0)
                ez_e = nl.ndarray((128, BK), dtype=nl.float8_e5m2, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=ez_e, data1=ps, data2=r2_f, op=nl.multiply)
                nisa.dma_copy(dst=out[t0:t0 + 128, kb * BK:(kb + 1) * BK], src=ez_e)
        return out

    @nki_serial.serial
    @nki.jit
    def nki_dx_e5m2_rmsnorm_fast(
        g_e, w_bf, x_bf, nw_1k, add_bf, scale_1, inv_1,
        sc_gn: float, emit_raw: int, emit_y_fp8: int, g_is_bf16: int = 0,
    ):
        """LNC=2 T-шардоване FP8 dx + злитий BF16->F32*ir RMSNorm_bwd (2.153 мс C_T, 1.105 мс ping-pong V_T, dma=0 OK)."""
        T_, N = g_e.shape
        _, K = w_bf.shape
        n_prgs = nl.num_programs(0); prg_id = nl.program_id(0)
        T_loc = T_ // n_prgs; t_off = prg_id * T_loc
        n_n256 = N // 256
        BK = 512; NK = K // BK
        BT = 128; NT_loc = T_loc // BT
        inv_K = float(1.0 / K)

        y_out = nl.ndarray((T_, K), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        gn_out = nl.ndarray((n_prgs * 128, K), dtype=nl.float32, buffer=nl.shared_hbm)
        if emit_raw:
            raw_out = nl.ndarray((T_, K), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        if emit_y_fp8:
            ye_out = nl.ndarray((T_, K), dtype=nl.float8_e5m2, buffer=nl.shared_hbm)

        sc_s = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        inv_s = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc_s, src=scale_1.ap(pattern=[[0, 128], [1, 1]], offset=0))
        nisa.dma_copy(dst=inv_s, src=inv_1.ap(pattern=[[0, 128], [1, 1]], offset=0))

        nw_f = nl.ndarray((128, K), dtype=nl.float32, buffer=nl.sbuf)
        nw_b = nl.ndarray((128, K), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=nw_b, src=nw_1k.ap(pattern=[[0, 128], [1, K]], offset=0))
        nisa.tensor_copy(dst=nw_f, src=nw_b, engine=nisa.scalar_engine)

        gn_acc = nl.ndarray((128, K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=gn_acc, value=0.0)

        W_e = nl.ndarray((128, n_n256, 2, NK, BK), dtype=nl.float8_e5m2, buffer=nl.sbuf)
        for ni in nl.affine_range(n_n256):
            r0 = ni * 256
            for kb in nl.affine_range(NK):
                c0 = kb * BK
                w0 = nl.ndarray((128, BK), dtype=nl.bfloat16, buffer=nl.sbuf)
                w1 = nl.ndarray((128, BK), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=w0, src=w_bf[r0:r0 + 128, c0:c0 + BK])
                nisa.dma_copy(dst=w1, src=w_bf[r0 + 128:r0 + 256, c0:c0 + BK])
                nisa.tensor_copy(dst=W_e[0:128, ni, 0, kb, 0:BK], src=w0, engine=nisa.scalar_engine)
                nisa.tensor_copy(dst=W_e[0:128, ni, 1, kb, 0:BK], src=w1, engine=nisa.vector_engine)

        def _load_GT(t_pos):
            G_T = nl.ndarray((128, n_n256, 2, 128), dtype=nl.float8_e5m2, buffer=nl.sbuf)
            for ni in nl.affine_range(n_n256):
                c0 = ni * 256
                if g_is_bf16:
                    gt0 = nl.ndarray((128, 1, 8, 16), dtype=nl.bfloat16, buffer=nl.sbuf)
                    gt1 = nl.ndarray((128, 1, 8, 16), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.dma_transpose(dst=gt0, src=g_e.ap(pattern=[[N, 16], [1, 1], [16 * N, 8], [1, 128]], offset=t_pos * N + c0))
                    nisa.dma_transpose(dst=gt1, src=g_e.ap(pattern=[[N, 16], [1, 1], [16 * N, 8], [1, 128]], offset=t_pos * N + c0 + 128))
                    nisa.tensor_copy(dst=G_T[0:128, ni, 0, 0:128], src=gt0.reshape((128, 128)), engine=nisa.scalar_engine)
                    nisa.tensor_copy(dst=G_T[0:128, ni, 1, 0:128], src=gt1.reshape((128, 128)), engine=nisa.scalar_engine)
                else:
                    g0_e = nl.ndarray((128, 128), dtype=nl.float8_e5m2, buffer=nl.sbuf)
                    g1_e = nl.ndarray((128, 128), dtype=nl.float8_e5m2, buffer=nl.sbuf)
                    nisa.dma_copy(dst=g0_e, src=g_e[t_pos:t_pos + 128, c0:c0 + 128])
                    nisa.dma_copy(dst=g1_e, src=g_e[t_pos:t_pos + 128, c0 + 128:c0 + 256])
                    g0 = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                    g1 = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=g0, src=g0_e, engine=nisa.scalar_engine)
                    nisa.tensor_copy(dst=g1, src=g1_e, engine=nisa.vector_engine)
                    tp0 = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                    tp1 = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                    nisa.nc_transpose(dst=tp0, data=g0)
                    nisa.nc_transpose(dst=tp1, data=g1)
                    nisa.tensor_copy(dst=G_T[0:128, ni, 0, 0:128], src=tp0, engine=nisa.scalar_engine)
                    nisa.tensor_copy(dst=G_T[0:128, ni, 1, 0:128], src=tp1, engine=nisa.vector_engine)
            return G_T

        def _matmul_and_x2_into(t_pos, G_T, dy_f, x_b, s_x2):
            nisa.memset(dst=s_x2, value=0.0)
            for kb in nl.affine_range(NK):
                c0 = kb * BK
                ps = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.psum)
                for ni in nl.affine_range(n_n256):
                    nisa.nc_matmul(dst=ps, stationary=G_T[0:128, ni, 0:2, 0:128],
                                   moving=W_e[0:128, ni, 0:2, kb, 0:BK],
                                   perf_mode=nisa.matmul_perf_mode.double_row)
                nisa.activation(dst=dy_f[0:128, c0:c0 + BK], op=nl.copy, data=ps, scale=inv_s)
                nisa.dma_copy(dst=x_b[0:128, c0:c0 + BK], src=x_bf[t_pos:t_pos + 128, c0:c0 + BK])
                x2 = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=x2, data1=x_b[0:128, c0:c0 + BK], data2=x_b[0:128, c0:c0 + BK], op=nl.multiply)
                rk = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_reduce(dst=rk, op=nl.add, data=x2, axis=1)
                nisa.tensor_tensor(dst=s_x2, data1=s_x2, data2=rk, op=nl.add)

        def _rmsnorm_store(t_pos, dy_f, x_b, s_x2):
            ms = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=ms, data=s_x2, op0=nl.multiply, operand0=inv_K, op1=nl.add, operand1=1e-6)
            rt = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=rt, op=nl.sqrt, data=ms)
            ir = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.reciprocal(dst=ir, data=rt)
            xn = nl.ndarray((128, K), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=xn, op=nl.copy, data=x_b, scale=ir)
            tmp = nl.ndarray((128, K), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=tmp, data1=dy_f, data2=xn, op=nl.multiply)
            nisa.tensor_tensor(dst=gn_acc, data1=gn_acc, data2=tmp, op=nl.add)
            nisa.tensor_tensor(dst=dy_f, data1=dy_f, data2=nw_f, op=nl.multiply)
            nisa.tensor_tensor(dst=tmp, data1=dy_f, data2=xn, op=nl.multiply)
            sdx = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=sdx, op=nl.add, data=tmp, axis=1)
            dot = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=dot, data=sdx, op0=nl.multiply, operand0=inv_K)
            nisa.tensor_scalar(dst=xn, data=xn, op0=nl.multiply, operand0=dot)
            nisa.tensor_tensor(dst=dy_f, data1=dy_f, data2=xn, op=nl.subtract)
            nisa.activation(dst=dy_f, op=nl.copy, data=dy_f, scale=ir)
            if emit_raw:
                rb = nl.ndarray((128, K), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.tensor_copy(dst=rb, src=dy_f, engine=nisa.scalar_engine)
                nisa.dma_copy(dst=raw_out[t_pos:t_pos + 128, :], src=rb)
            ab = nl.ndarray((128, K), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.dma_copy(dst=ab, src=add_bf[t_pos:t_pos + 128, :])
            nisa.tensor_tensor(dst=tmp, data1=ab, data2=dy_f, op=nl.add)
            yb = nl.ndarray((128, K), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=yb, src=tmp, engine=nisa.vector_engine)
            nisa.dma_copy(dst=y_out[t_pos:t_pos + 128, :], src=yb)
            if emit_y_fp8:
                ye = nl.ndarray((128, K), dtype=nl.float8_e5m2, buffer=nl.sbuf)
                nisa.activation(dst=ye, op=nl.copy, data=tmp, scale=sc_s)
                nisa.dma_copy(dst=ye_out[t_pos:t_pos + 128, :], src=ye)

        if g_is_bf16 and NT_loc >= 4:
            # 2-slot ping-pong для компактного V_T (dma_transpose): повне перекриття matmul(t+1) || rmsnorm(t)!
            dy0 = nl.ndarray((128, K), dtype=nl.float32, buffer=nl.sbuf)
            x0 = nl.ndarray((128, K), dtype=nl.bfloat16, buffer=nl.sbuf)
            s0 = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
            dy1 = nl.ndarray((128, K), dtype=nl.float32, buffer=nl.sbuf)
            x1 = nl.ndarray((128, K), dtype=nl.bfloat16, buffer=nl.sbuf)
            s1 = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
            G_p = _load_GT(t_off)
            _matmul_and_x2_into(t_off, G_p, dy0, x0, s0)
            for tp_i in nl.sequential_range((NT_loc - 2) // 2):
                t_prev = t_off + (tp_i * 2) * BT
                t_odd = t_prev + BT
                t_even = t_odd + BT
                G1 = _load_GT(t_odd)
                _matmul_and_x2_into(t_odd, G1, dy1, x1, s1)
                _rmsnorm_store(t_prev, dy0, x0, s0)
                G0 = _load_GT(t_even)
                _matmul_and_x2_into(t_even, G0, dy0, x0, s0)
                _rmsnorm_store(t_odd, dy1, x1, s1)
            t_pen = t_off + (NT_loc - 2) * BT
            t_last = t_pen + BT
            G_last = _load_GT(t_last)
            _matmul_and_x2_into(t_last, G_last, dy1, x1, s1)
            _rmsnorm_store(t_pen, dy0, x0, s0)
            _rmsnorm_store(t_last, dy1, x1, s1)
        else:
            for tp_i in nl.sequential_range(NT_loc // 2):
                t0 = t_off + (tp_i * 2) * BT
                t1 = t0 + BT
                dy0_f = nl.ndarray((128, K), dtype=nl.float32, buffer=nl.sbuf)
                x0_b = nl.ndarray((128, K), dtype=nl.bfloat16, buffer=nl.sbuf)
                s0_x2 = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                G0_T = _load_GT(t0)
                _matmul_and_x2_into(t0, G0_T, dy0_f, x0_b, s0_x2)
                G1_T = _load_GT(t1)
                _rmsnorm_store(t0, dy0_f, x0_b, s0_x2)
                dy1_f = nl.ndarray((128, K), dtype=nl.float32, buffer=nl.sbuf)
                x1_b = nl.ndarray((128, K), dtype=nl.bfloat16, buffer=nl.sbuf)
                s1_x2 = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                _matmul_and_x2_into(t1, G1_T, dy1_f, x1_b, s1_x2)
                _rmsnorm_store(t1, dy1_f, x1_b, s1_x2)

        gn_fin = nl.ndarray((128, K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=gn_fin, op=nl.copy, data=gn_acc, scale=sc_gn)
        nisa.dma_copy(dst=gn_out[prg_id * 128:(prg_id + 1) * 128, :], src=gn_fin)
        if emit_raw and emit_y_fp8:
            return raw_out, y_out, ye_out, gn_out
        if emit_raw:
            return raw_out, y_out, gn_out
        return y_out, gn_out

    @nki_serial.serial
    @nki.jit
    def nki_O_tidal128_1h(
        dy_bf, O_T_bf, q_ht, k_ht, v_ht, cos_th, sin_th, scale_1,
        H: int, Tw: int, hd: int, q_scale: float, q_gain: float,
    ):
        """Компактний 1-head-loop злитий O_T (dma_transpose dy_bf) + tidal128_dr + inv-RoPE (scale-invariant da_all!).
        da_all, dA_Te, dS, dv_b, dqkv_e залишаються в єдиному масштабі s_dl -> 0 андерфлоу FP8 навіть на 64 ядрах!"""
        D_tot = H * hd
        n_prgs = nl.num_programs(0); prg_id = nl.program_id(0)
        T_loc = Tw // n_prgs; t_off = prg_id * T_loc
        nt_loc = T_loc // 128
        half_hd = hd // 2
        n_d256 = D_tot // 256
        BK = 512; NK = D_tot // BK

        dqkv_e = nl.ndarray((Tw, 3 * D_tot), dtype=nl.float8_e5m2, buffer=nl.shared_hbm)
        dv_b_out = nl.ndarray((Tw, D_tot), dtype=nl.bfloat16, buffer=nl.shared_hbm)

        sc_s = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc_s, src=scale_1.ap(pattern=[[0, 128], [1, 1]], offset=0))

        row_iota = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.iota(dst=row_iota, pattern=[[1, 1]], offset=0, channel_multiplier=1)
        zero_b = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=zero_b, value=0.0)

        WO_e = nl.ndarray((128, n_d256, 2, NK, BK), dtype=nl.float8_e5m2, buffer=nl.sbuf)
        for ni in nl.affine_range(n_d256):
            r0 = ni * 256
            for kb in nl.affine_range(NK):
                c0 = kb * BK
                w0 = nl.ndarray((128, BK), dtype=nl.bfloat16, buffer=nl.sbuf)
                w1 = nl.ndarray((128, BK), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=w0, src=O_T_bf[r0:r0 + 128, c0:c0 + BK])
                nisa.dma_copy(dst=w1, src=O_T_bf[r0 + 128:r0 + 256, c0:c0 + BK])
                nisa.tensor_copy(dst=WO_e[0:128, ni, 0, kb, 0:BK], src=w0, engine=nisa.vector_engine)
                nisa.tensor_copy(dst=WO_e[0:128, ni, 1, kb, 0:BK], src=w1, engine=nisa.scalar_engine)

        for ti in nl.sequential_range(nt_loc):
            t0 = t_off + ti * 128
            G_T = nl.ndarray((128, n_d256, 2, 128), dtype=nl.float8_e5m2, buffer=nl.sbuf)
            for ni in nl.affine_range(n_d256):
                c0 = ni * 256
                gt0 = nl.ndarray((128, 1, 8, 16), dtype=nl.bfloat16, buffer=nl.sbuf)
                gt1 = nl.ndarray((128, 1, 8, 16), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_transpose(dst=gt0, src=dy_bf.ap(pattern=[[D_tot, 16], [1, 1], [16 * D_tot, 8], [1, 128]], offset=t0 * D_tot + c0))
                nisa.dma_transpose(dst=gt1, src=dy_bf.ap(pattern=[[D_tot, 16], [1, 1], [16 * D_tot, 8], [1, 128]], offset=t0 * D_tot + c0 + 128))
                nisa.activation(dst=G_T[0:128, ni, 0, 0:128], op=nl.copy, data=gt0.reshape((128, 128)), scale=sc_s)
                nisa.activation(dst=G_T[0:128, ni, 1, 0:128], op=nl.copy, data=gt1.reshape((128, 128)), scale=sc_s)

            # da_all лишається в масштабі s_dl (без *inv_s!) -> dA_Te в центрі діапазону E5M2 на будь-якому W!
            da_all = nl.ndarray((128, D_tot), dtype=nl.bfloat16, buffer=nl.sbuf)
            for kb in nl.affine_range(NK):
                ps = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.psum)
                for ni in nl.affine_range(n_d256):
                    nisa.nc_matmul(dst=ps, stationary=G_T[0:128, ni, 0:2, 0:128],
                                   moving=WO_e[0:128, ni, 0:2, kb, 0:BK],
                                   perf_mode=nisa.matmul_perf_mode.double_row)
                nisa.tensor_copy(dst=da_all[0:128, kb * BK:(kb + 1) * BK], src=ps, engine=nisa.scalar_engine)

            c_raw = nl.ndarray((128, half_hd), dtype=nl.float32, buffer=nl.sbuf)
            s_raw = nl.ndarray((128, half_hd), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=c_raw, src=cos_th[t0:t0 + 128, :])
            nisa.dma_copy(dst=s_raw, src=sin_th[t0:t0 + 128, :])

            dqkv_ebuf = nl.ndarray((128, 3 * D_tot), dtype=nl.float8_e5m2, buffer=nl.sbuf)
            dv_bbuf = nl.ndarray((128, D_tot), dtype=nl.bfloat16, buffer=nl.sbuf)

            for h in nl.sequential_range(H):
                h_base = h * Tw + t0; d0 = h * hd
                q_row = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                k_row = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                v_row = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=q_row, src=q_ht[h_base:h_base + 128, :])
                nisa.dma_copy(dst=k_row, src=k_ht[h_base:h_base + 128, :])
                nisa.dma_copy(dst=v_row, src=v_ht[h_base:h_base + 128, :])
                da_row = da_all[0:128, d0:d0 + hd]

                Q_Te = nl.ndarray((128, 2, 128), dtype=nl.float8_e5m2, buffer=nl.sbuf)
                K_Te = nl.ndarray((128, 2, 128), dtype=nl.float8_e5m2, buffer=nl.sbuf)
                V_Te = nl.ndarray((128, 2, 128), dtype=nl.float8_e5m2, buffer=nl.sbuf)
                dA_Te = nl.ndarray((128, 2, 128), dtype=nl.float8_e5m2, buffer=nl.sbuf)
                for dt in nl.affine_range(2):
                    c0_d = dt * 128
                    tq = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                    tk = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                    tv = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                    ta = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                    nisa.nc_transpose(dst=tq, data=q_row[0:128, c0_d:c0_d + 128])
                    nisa.nc_transpose(dst=tk, data=k_row[0:128, c0_d:c0_d + 128])
                    nisa.nc_transpose(dst=tv, data=v_row[0:128, c0_d:c0_d + 128])
                    nisa.nc_transpose(dst=ta, data=da_row[0:128, c0_d:c0_d + 128])
                    nisa.activation(dst=Q_Te[0:128, dt, 0:128], op=nl.copy, data=tq, scale=q_scale)
                    nisa.tensor_copy(dst=K_Te[0:128, dt, 0:128], src=tk, engine=nisa.scalar_engine)
                    nisa.tensor_copy(dst=V_Te[0:128, dt, 0:128], src=tv, engine=nisa.scalar_engine)
                    nisa.tensor_copy(dst=dA_Te[0:128, dt, 0:128], src=ta, engine=nisa.vector_engine)

                s_p = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=s_p, stationary=Q_Te, moving=K_Te, perf_mode=nisa.matmul_perf_mode.double_row)
                s_m = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.sbuf)
                mc = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.range_select(dst=s_m, on_true_tile=s_p, comp_op0=nl.greater_equal, comp_op1=nl.less_equal,
                                  bound0=zero_b, bound1=row_iota, reduce_res=mc, reduce_op=nl.maximum,
                                  range_start=0, on_false_value=-3.4028235e+38)
                neg_m = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=neg_m, data=mc, op0=nl.multiply, operand0=-1.0)
                e_s = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.sbuf)
                l_s = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation_reduce(dst=e_s, op=nl.exp, data=s_m, bias=neg_m, reduce_op=nl.add, reduce_res=l_s)
                inv_l = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.reciprocal(dst=inv_l, data=l_s)
                P_f = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=P_f, data=e_s, op0=nl.multiply, operand0=inv_l)
                P_b = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.tensor_copy(dst=P_b, src=P_f, engine=nisa.scalar_engine)
                tp_p = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                nisa.nc_transpose(dst=tp_p, data=P_b)
                P_T = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.tensor_copy(dst=P_T, src=tp_p, engine=nisa.scalar_engine)

                a_p = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=a_p, stationary=P_T, moving=v_row)
                prod = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=prod, data1=a_p, data2=da_row, op=nl.multiply)
                D_row = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_reduce(dst=D_row, op=nl.add, data=prod, axis=1)

                dp_p = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=dp_p, stationary=dA_Te, moving=V_Te, perf_mode=nisa.matmul_perf_mode.double_row)
                dS_f = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=dS_f, data=dp_p, op0=nl.subtract, operand0=D_row, op1=nl.multiply, operand1=P_f)
                dS_b = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.activation(dst=dS_b, op=nl.copy, data=dS_f, scale=q_scale)

                dv_p = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=dv_p, stationary=P_b, moving=da_row)
                nisa.tensor_copy(dst=dv_bbuf[0:128, d0:d0 + hd], src=dv_p, engine=nisa.scalar_engine)
                nisa.tensor_copy(dst=dqkv_ebuf[0:128, 2 * D_tot + d0:2 * D_tot + d0 + hd],
                                 src=dv_bbuf[0:128, d0:d0 + hd], engine=nisa.scalar_engine)

                dk_p = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=dk_p, stationary=dS_b, moving=q_row)
                tpd = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                nisa.nc_transpose(dst=tpd, data=dS_b)
                dS_T = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.activation(dst=dS_T, op=nl.copy, data=tpd, scale=q_gain)
                dq_p = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=dq_p, stationary=dS_T, moving=k_row)

                q0c = nl.ndarray((128, half_hd), dtype=nl.float32, buffer=nl.sbuf)
                q1s = nl.ndarray((128, half_hd), dtype=nl.float32, buffer=nl.sbuf)
                q1c = nl.ndarray((128, half_hd), dtype=nl.float32, buffer=nl.sbuf)
                q0s = nl.ndarray((128, half_hd), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=q0c, data1=dq_p[0:128, 0:half_hd], data2=c_raw, op=nl.multiply)
                nisa.tensor_tensor(dst=q1s, data1=dq_p[0:128, half_hd:hd], data2=s_raw, op=nl.multiply)
                nisa.tensor_tensor(dst=q1c, data1=dq_p[0:128, half_hd:hd], data2=c_raw, op=nl.multiply)
                nisa.tensor_tensor(dst=q0s, data1=dq_p[0:128, 0:half_hd], data2=s_raw, op=nl.multiply)
                nisa.tensor_tensor(dst=dqkv_ebuf[0:128, d0:d0 + half_hd], data1=q0c, data2=q1s, op=nl.add)
                nisa.tensor_tensor(dst=dqkv_ebuf[0:128, d0 + half_hd:d0 + hd], data1=q1c, data2=q0s, op=nl.subtract)

                k0c = nl.ndarray((128, half_hd), dtype=nl.float32, buffer=nl.sbuf)
                k1s = nl.ndarray((128, half_hd), dtype=nl.float32, buffer=nl.sbuf)
                k1c = nl.ndarray((128, half_hd), dtype=nl.float32, buffer=nl.sbuf)
                k0s = nl.ndarray((128, half_hd), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=k0c, data1=dk_p[0:128, 0:half_hd], data2=c_raw, op=nl.multiply)
                nisa.tensor_tensor(dst=k1s, data1=dk_p[0:128, half_hd:hd], data2=s_raw, op=nl.multiply)
                nisa.tensor_tensor(dst=k1c, data1=dk_p[0:128, half_hd:hd], data2=c_raw, op=nl.multiply)
                nisa.tensor_tensor(dst=k0s, data1=dk_p[0:128, 0:half_hd], data2=s_raw, op=nl.multiply)
                nisa.tensor_tensor(dst=dqkv_ebuf[0:128, D_tot + d0:D_tot + d0 + half_hd], data1=k0c, data2=k1s, op=nl.add)
                nisa.tensor_tensor(dst=dqkv_ebuf[0:128, D_tot + d0 + half_hd:D_tot + d0 + hd], data1=k1c, data2=k0s, op=nl.subtract)

            nisa.dma_copy(dst=dqkv_e[t0:t0 + 128, :], src=dqkv_ebuf)
            nisa.dma_copy(dst=dv_b_out[t0:t0 + 128, :], src=dv_bbuf)
        return dqkv_e, dv_b_out

    @nki_serial.serial
    @nki.jit
    def nki_quant_fp8(x_bf, scale_1):
        """LNC=2 конвеєрне BF16 -> pre-scaled FP8 e5m2 для верхнього шару."""
        T_, K = x_bf.shape
        n_prgs = nl.num_programs(0); prg_id = nl.program_id(0)
        T_loc = T_ // n_prgs; t_off = prg_id * T_loc
        NT_loc = T_loc // 128
        NU = 4 if (NT_loc % 4 == 0 and NT_loc >= 4) else (2 if (NT_loc % 2 == 0 and NT_loc >= 2) else 1)
        out_e = nl.ndarray((T_, K), dtype=nl.float8_e5m2, buffer=nl.shared_hbm)
        sc_s = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc_s, src=scale_1.ap(pattern=[[0, 128], [1, 1]], offset=0))
        for grp in nl.sequential_range(NT_loc // NU):
            for sub in nl.affine_range(NU):
                t0 = t_off + (grp * NU + sub) * 128
                xb = nl.ndarray((128, K), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=xb, src=x_bf[t0:t0 + 128, :])
                ye = nl.ndarray((128, K), dtype=nl.float8_e5m2, buffer=nl.sbuf)
                nisa.activation(dst=ye, op=nl.copy, data=xb, scale=sc_s)
                nisa.dma_copy(dst=out_e[t0:t0 + 128, :], src=ye)
        return out_e

    @nki_serial.serial
    @nki.jit
    def nki_dl_prep_1(delta_bf, du3_bf, g32_t1, scale_1):
        """LNC=2 zero-pull-buffer шар 2: d_l = delta + g32*du3 -> (d_l BF16, d_l_e FP8)."""
        T_, K = delta_bf.shape
        n_prgs = nl.num_programs(0); prg_id = nl.program_id(0)
        T_loc = T_ // n_prgs; t_off = prg_id * T_loc
        NT_loc = T_loc // 128
        NU = 4 if (NT_loc % 4 == 0 and NT_loc >= 4) else (2 if (NT_loc % 2 == 0 and NT_loc >= 2) else 1)
        out_b = nl.ndarray((T_, K), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        out_e = nl.ndarray((T_, K), dtype=nl.float8_e5m2, buffer=nl.shared_hbm)
        sc_s = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc_s, src=scale_1.ap(pattern=[[0, 128], [1, 1]], offset=0))
        for grp in nl.sequential_range(NT_loc // NU):
            for sub in nl.affine_range(NU):
                t0 = t_off + (grp * NU + sub) * 128
                db = nl.ndarray((128, K), dtype=nl.bfloat16, buffer=nl.sbuf)
                u3 = nl.ndarray((128, K), dtype=nl.bfloat16, buffer=nl.sbuf)
                g3 = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.dma_copy(dst=db, src=delta_bf[t0:t0 + 128, :])
                nisa.dma_copy(dst=u3, src=du3_bf[t0:t0 + 128, :])
                nisa.dma_copy(dst=g3, src=g32_t1[t0:t0 + 128, 0:1])
                t3 = nl.ndarray((128, K), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.activation(dst=t3, op=nl.copy, data=u3, scale=g3)
                yb = nl.ndarray((128, K), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=yb, data1=db, data2=t3, op=nl.add)
                ye = nl.ndarray((128, K), dtype=nl.float8_e5m2, buffer=nl.sbuf)
                nisa.activation(dst=ye, op=nl.copy, data=yb, scale=sc_s)
                nisa.dma_copy(dst=out_b[t0:t0 + 128, :], src=yb)
                nisa.dma_copy(dst=out_e[t0:t0 + 128, :], src=ye)
        return out_b, out_e

    @nki_serial.serial
    @nki.jit
    def nki_dl_prep_2(delta_bf, du3_bf, g31_t1, du2_bf, g21_t1, scale_1):
        """LNC=2 zero-pull-buffer шар 1: d_l = delta + g31*du3 + g21*du2 -> (d_l BF16, d_l_e FP8)."""
        T_, K = delta_bf.shape
        n_prgs = nl.num_programs(0); prg_id = nl.program_id(0)
        T_loc = T_ // n_prgs; t_off = prg_id * T_loc
        NT_loc = T_loc // 128
        NU = 4 if (NT_loc % 4 == 0 and NT_loc >= 4) else (2 if (NT_loc % 2 == 0 and NT_loc >= 2) else 1)
        out_b = nl.ndarray((T_, K), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        out_e = nl.ndarray((T_, K), dtype=nl.float8_e5m2, buffer=nl.shared_hbm)
        sc_s = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc_s, src=scale_1.ap(pattern=[[0, 128], [1, 1]], offset=0))
        for grp in nl.sequential_range(NT_loc // NU):
            for sub in nl.affine_range(NU):
                t0 = t_off + (grp * NU + sub) * 128
                db = nl.ndarray((128, K), dtype=nl.bfloat16, buffer=nl.sbuf)
                u3 = nl.ndarray((128, K), dtype=nl.bfloat16, buffer=nl.sbuf)
                u2 = nl.ndarray((128, K), dtype=nl.bfloat16, buffer=nl.sbuf)
                g3 = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                g2 = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.dma_copy(dst=db, src=delta_bf[t0:t0 + 128, :])
                nisa.dma_copy(dst=u3, src=du3_bf[t0:t0 + 128, :])
                nisa.dma_copy(dst=u2, src=du2_bf[t0:t0 + 128, :])
                nisa.dma_copy(dst=g3, src=g31_t1[t0:t0 + 128, 0:1])
                nisa.dma_copy(dst=g2, src=g21_t1[t0:t0 + 128, 0:1])
                t3 = nl.ndarray((128, K), dtype=nl.bfloat16, buffer=nl.sbuf)
                t2 = nl.ndarray((128, K), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.activation(dst=t3, op=nl.copy, data=u3, scale=g3)
                nisa.activation(dst=t2, op=nl.copy, data=u2, scale=g2)
                yb = nl.ndarray((128, K), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=yb, data1=db, data2=t3, op=nl.add)
                nisa.tensor_tensor(dst=yb, data1=yb, data2=t2, op=nl.add)
                ye = nl.ndarray((128, K), dtype=nl.float8_e5m2, buffer=nl.sbuf)
                nisa.activation(dst=ye, op=nl.copy, data=yb, scale=sc_s)
                nisa.dma_copy(dst=out_b[t0:t0 + 128, :], src=yb)
                nisa.dma_copy(dst=out_e[t0:t0 + 128, :], src=ye)
        return out_b, out_e

    @nki_serial.serial
    @nki.jit
    def nki_dl_prep_3(delta_bf, du3_bf, g30_t1, du2_bf, g20_t1, du1_bf, g10_t1, scale_1):
        """LNC=2 zero-pull-buffer шар 0: d_l = delta + g30*du3 + g20*du2 + g10*du1 -> (d_l BF16, d_l_e FP8)."""
        T_, K = delta_bf.shape
        n_prgs = nl.num_programs(0); prg_id = nl.program_id(0)
        T_loc = T_ // n_prgs; t_off = prg_id * T_loc
        NT_loc = T_loc // 128
        NU = 4 if (NT_loc % 4 == 0 and NT_loc >= 4) else (2 if (NT_loc % 2 == 0 and NT_loc >= 2) else 1)
        out_b = nl.ndarray((T_, K), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        out_e = nl.ndarray((T_, K), dtype=nl.float8_e5m2, buffer=nl.shared_hbm)
        sc_s = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc_s, src=scale_1.ap(pattern=[[0, 128], [1, 1]], offset=0))
        for grp in nl.sequential_range(NT_loc // NU):
            for sub in nl.affine_range(NU):
                t0 = t_off + (grp * NU + sub) * 128
                db = nl.ndarray((128, K), dtype=nl.bfloat16, buffer=nl.sbuf)
                u3 = nl.ndarray((128, K), dtype=nl.bfloat16, buffer=nl.sbuf)
                u2 = nl.ndarray((128, K), dtype=nl.bfloat16, buffer=nl.sbuf)
                u1 = nl.ndarray((128, K), dtype=nl.bfloat16, buffer=nl.sbuf)
                g3 = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                g2 = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                g1 = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.dma_copy(dst=db, src=delta_bf[t0:t0 + 128, :])
                nisa.dma_copy(dst=u3, src=du3_bf[t0:t0 + 128, :])
                nisa.dma_copy(dst=u2, src=du2_bf[t0:t0 + 128, :])
                nisa.dma_copy(dst=u1, src=du1_bf[t0:t0 + 128, :])
                nisa.dma_copy(dst=g3, src=g30_t1[t0:t0 + 128, 0:1])
                nisa.dma_copy(dst=g2, src=g20_t1[t0:t0 + 128, 0:1])
                nisa.dma_copy(dst=g1, src=g10_t1[t0:t0 + 128, 0:1])
                t3 = nl.ndarray((128, K), dtype=nl.bfloat16, buffer=nl.sbuf)
                t2 = nl.ndarray((128, K), dtype=nl.bfloat16, buffer=nl.sbuf)
                t1 = nl.ndarray((128, K), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.activation(dst=t3, op=nl.copy, data=u3, scale=g3)
                nisa.activation(dst=t2, op=nl.copy, data=u2, scale=g2)
                nisa.activation(dst=t1, op=nl.copy, data=u1, scale=g1)
                yb = nl.ndarray((128, K), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=yb, data1=db, data2=t3, op=nl.add)
                nisa.tensor_tensor(dst=yb, data1=yb, data2=t2, op=nl.add)
                nisa.tensor_tensor(dst=yb, data1=yb, data2=t1, op=nl.add)
                ye = nl.ndarray((128, K), dtype=nl.float8_e5m2, buffer=nl.sbuf)
                nisa.activation(dst=ye, op=nl.copy, data=yb, scale=sc_s)
                nisa.dma_copy(dst=out_b[t0:t0 + 128, :], src=yb)
                nisa.dma_copy(dst=out_e[t0:t0 + 128, :], src=ye)
        return out_b, out_e

    @nki_serial.serial
    @nki.jit
    def nki_sum5_dmacomp(a0, a1, a2, a3, a4):
        """LNC=2 HBM->HBM апаратне 5-входове додавання nisa.dma_compute (0.058 мс, dma=1 OK, 0 циклів Tensor/Vector/Scalar)."""
        T_, K = a0.shape
        n_prgs = nl.num_programs(0); prg_id = nl.program_id(0)
        T_loc = T_ // n_prgs; t_off = prg_id * T_loc
        out = nl.ndarray((T_, K), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        nisa.dma_compute(
            dst=out[t_off:t_off + T_loc, :],
            srcs=[
                a0[t_off:t_off + T_loc, :], a1[t_off:t_off + T_loc, :],
                a2[t_off:t_off + T_loc, :], a3[t_off:t_off + T_loc, :],
                a4[t_off:t_off + T_loc, :],
            ],
            reduce_op=nl.add,
        )
        return out

    _K100 = (
        nki_dw_e5m2_k1p_fp8g,
        nki_dw_e5m2_n1p,
        nki_dx_e5m2_mul2r_dmatp,
        nki_dx_e5m2_rmsnorm_fast,
        nki_O_tidal128_1h,
        nki_quant_fp8,
        nki_dl_prep_1,
        nki_dl_prep_2,
        nki_dl_prep_3,
        nki_sum5_dmacomp,
    )
    return _K100


def get_final_bwd():
    """RFT=1 + RBF=2: 5 компактних LNC=2 NKI-ядер для злитого zero-transpose final-блоку (уперед + швидкий bwd)."""
    global _KFIN
    if _KFIN is not None:
        return _KFIN
    import nki
    import nki.language as nl
    import nki.isa as nisa

    @nki_serial.serial
    @nki.jit
    def nki_qkv_rope_td_e5m2(x_bf, w_qkv_bf, nw_bf, cos_f32, sin_f32, H: int, hd: int, scale_q: float):
        """LNC=2 RMSNorm + FP8 double_row QKV + RoPE напряму в розкладці (T, D) + збереження x_n1 (0 транспозицій!)."""
        T, K = x_bf.shape
        N, _ = w_qkv_bf.shape
        n_prgs = nl.num_programs(0); prg_id = nl.program_id(0)
        T_loc = T // n_prgs; t_off = prg_id * T_loc
        NT_loc = T_loc // 128
        BN = 512; NB = N // BN; NK = K // 256
        NB_per_t = (H * hd) // BN
        hd2 = hd // 2
        inv_K = 1.0 / float(K)
        eps = 1e-6

        qr_td = nl.ndarray((T, K), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        kr_td = nl.ndarray((T, K), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        v_td = nl.ndarray((T, K), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        xn1_td = nl.ndarray((T, K), dtype=nl.bfloat16, buffer=nl.shared_hbm)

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
            nisa.dma_copy(dst=xn1_td[t0:t0 + 128, :], src=x_in)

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
                c_col = (nb % NB_per_t) * BN
                if kind == 2:
                    ob = nl.ndarray((128, BN), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=ob, src=acc, engine=nisa.scalar_engine)
                    nisa.dma_copy(dst=v_td[t0:t0 + 128, c_col:c_col + BN], src=ob)
                else:
                    af = nl.ndarray((128, BN), dtype=nl.float32, buffer=nl.sbuf)
                    if kind == 0 and scale_q != 1.0:
                        nisa.activation(dst=af, op=nl.copy, data=acc, scale=scale_q)
                    else:
                        nisa.tensor_copy(dst=af, src=acc, engine=nisa.scalar_engine)
                    rb_512 = nl.ndarray((128, BN), dtype=nl.bfloat16, buffer=nl.sbuf)
                    for hi in nl.affine_range(2):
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
                        nisa.tensor_tensor(dst=rb_512[0:128, c_off:c_off + hd2], data1=a1, data2=b1, op=nl.subtract)
                        nisa.tensor_tensor(dst=rb_512[0:128, c_off + hd2:c_off + hd], data1=a2, data2=b2, op=nl.add)
                    dst_r = qr_td if kind == 0 else kr_td
                    nisa.dma_copy(dst=dst_r[t0:t0 + 128, c_col:c_col + BN], src=rb_512)

        return qr_td, kr_td, v_td, xn1_td

    @nki_serial.serial
    @nki.jit
    def nki_rmsnorm_up_relu2_aux(x_bf, w_nk_bf, nw_bf):
        """LNC=2 RMSNorm + FP8 double_row up + ReLU + ReLU² → (h_ffn, r_ffn, x_n2) за один прохід (0 sqrt/rmsnorm у bwd!)."""
        T, K = x_bf.shape
        N, _ = w_nk_bf.shape
        n_prgs = nl.num_programs(0); prg_id = nl.program_id(0)
        T_loc = T // n_prgs; t_off = prg_id * T_loc
        NT_loc = T_loc // 128
        BN = 512; NB = N // BN; NK = K // 256
        inv_K = 1.0 / float(K)
        eps = 1e-6

        h_out = nl.ndarray((T, N), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        r_out = nl.ndarray((T, N), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        xn_out = nl.ndarray((T, K), dtype=nl.bfloat16, buffer=nl.shared_hbm)

        nw_s = nl.ndarray((128, K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=nw_s, src=nw_bf.ap(pattern=[[0, 128], [1, K]], offset=0))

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
            nisa.dma_copy(dst=xn_out[t0:t0 + 128, :], src=x_in)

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
                c0 = nb * BN
                r_s = nl.ndarray((128, BN), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.activation(dst=r_s, op=nl.relu, data=acc)
                h_s = nl.ndarray((128, BN), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=h_s, data1=r_s, data2=r_s, op=nl.multiply)
                nisa.dma_copy(dst=r_out[t0:t0 + 128, c0:c0 + BN], src=r_s)
                nisa.dma_copy(dst=h_out[t0:t0 + 128, c0:c0 + BN], src=h_s)
        return h_out, r_out, xn_out

    @nki_serial.serial
    @nki.jit
    def nki_dx_e5m2_dmatp(g_bf, w_bf, scale_1, inv_1):
        """LNC=2 T-шардоване FP8 double_row dx = g @ w -> bf16 з апаратним 4D nisa.dma_transpose (~0.75 мс, dma=1 OK)."""
        T_, N = g_bf.shape
        _, K = w_bf.shape
        n_prgs = nl.num_programs(0); prg_id = nl.program_id(0)
        T_loc = T_ // n_prgs; t_off = prg_id * T_loc
        n_n256 = N // 256
        BK = 512; NK = K // BK
        BT = 128; NT_loc = T_loc // BT

        out = nl.ndarray((T_, K), dtype=nl.bfloat16, buffer=nl.shared_hbm)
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
                gt0 = nl.ndarray((128, 1, 8, 16), dtype=nl.bfloat16, buffer=nl.sbuf)
                gt1 = nl.ndarray((128, 1, 8, 16), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_transpose(dst=gt0, src=g_bf.ap(pattern=[[N, 16], [1, 1], [16 * N, 8], [1, 128]], offset=t0 * N + c0))
                nisa.dma_transpose(dst=gt1, src=g_bf.ap(pattern=[[N, 16], [1, 1], [16 * N, 8], [1, 128]], offset=t0 * N + c0 + 128))
                nisa.activation(dst=G_T[0:128, ni, 0, 0:128], op=nl.copy, data=gt0.reshape((128, 128)), scale=sc_s)
                nisa.tensor_scalar(dst=G_T[0:128, ni, 1, 0:128], data=gt1.reshape((128, 128)), op0=nl.multiply, operand0=sc_s)
            for kb in nl.affine_range(NK):
                ps = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.psum)
                for ni in nl.affine_range(n_n256):
                    nisa.nc_matmul(dst=ps, stationary=G_T[0:128, ni, 0:2, 0:128],
                                   moving=W_e[0:128, ni, 0:2, kb, 0:BK],
                                   perf_mode=nisa.matmul_perf_mode.double_row)
                dx_b = nl.ndarray((128, BK), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.activation(dst=dx_b, op=nl.copy, data=ps, scale=inv_s)
                nisa.dma_copy(dst=out[t0:t0 + 128, kb * BK:(kb + 1) * BK], src=dx_b)
        return out

    @nki_serial.serial
    @nki.jit
    def nki_inv_rope_qkv_e5m2(dq_f32, dk_bf, dv_bf, cos_th, sin_th, scale_1, H: int, hd: int, q_mul: float):
        """LNC=2 злитий inv-RoPE(dq*q_mul, dk) + quant(dq, dk, dv) -> dqkv_e (T, 3D) e5m2 у розкладці (T, D) (~0.4 мс)."""
        T_, D = dq_f32.shape
        n_prgs = nl.num_programs(0); prg_id = nl.program_id(0)
        T_loc = T_ // n_prgs; t_off = prg_id * T_loc
        nt_loc = T_loc // 128
        half_hd = hd // 2

        dqkv_e = nl.ndarray((T_, 3 * D), dtype=nl.float8_e5m2, buffer=nl.shared_hbm)
        sc_s = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc_s, src=scale_1.ap(pattern=[[0, 128], [1, 1]], offset=0))
        sc_q = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=sc_q, data=sc_s, op0=nl.multiply, operand0=float(q_mul))

        for ti in nl.sequential_range(nt_loc):
            t0 = t_off + ti * 128
            c_raw = nl.ndarray((128, half_hd), dtype=nl.float32, buffer=nl.sbuf)
            s_raw = nl.ndarray((128, half_hd), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=c_raw, src=cos_th[t0:t0 + 128, :])
            nisa.dma_copy(dst=s_raw, src=sin_th[t0:t0 + 128, :])
            c_q = nl.ndarray((128, half_hd), dtype=nl.float32, buffer=nl.sbuf)
            s_q = nl.ndarray((128, half_hd), dtype=nl.float32, buffer=nl.sbuf)
            c_k = nl.ndarray((128, half_hd), dtype=nl.float32, buffer=nl.sbuf)
            s_k = nl.ndarray((128, half_hd), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=c_q, op=nl.copy, data=c_raw, scale=sc_q)
            nisa.activation(dst=s_q, op=nl.copy, data=s_raw, scale=sc_q)
            nisa.activation(dst=c_k, op=nl.copy, data=c_raw, scale=sc_s)
            nisa.activation(dst=s_k, op=nl.copy, data=s_raw, scale=sc_s)

            dv_all = nl.ndarray((128, D), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.dma_copy(dst=dv_all, src=dv_bf[t0:t0 + 128, :])
            dv_e = nl.ndarray((128, D), dtype=nl.float8_e5m2, buffer=nl.sbuf)
            nisa.activation(dst=dv_e, op=nl.copy, data=dv_all, scale=sc_s)
            nisa.dma_copy(dst=dqkv_e[t0:t0 + 128, 2 * D:3 * D], src=dv_e)

            dq_all = nl.ndarray((128, D), dtype=nl.float32, buffer=nl.sbuf)
            dk_all = nl.ndarray((128, D), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.dma_copy(dst=dq_all, src=dq_f32[t0:t0 + 128, :])
            nisa.dma_copy(dst=dk_all, src=dk_bf[t0:t0 + 128, :])
            dqk_e = nl.ndarray((128, 2 * D), dtype=nl.float8_e5m2, buffer=nl.sbuf)

            for h in nl.affine_range(H):
                d0 = h * hd
                q0c = nl.ndarray((128, half_hd), dtype=nl.float32, buffer=nl.sbuf)
                q1s = nl.ndarray((128, half_hd), dtype=nl.float32, buffer=nl.sbuf)
                q1c = nl.ndarray((128, half_hd), dtype=nl.float32, buffer=nl.sbuf)
                q0s = nl.ndarray((128, half_hd), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=q0c, data1=dq_all[0:128, d0:d0 + half_hd], data2=c_q, op=nl.multiply)
                nisa.tensor_tensor(dst=q1s, data1=dq_all[0:128, d0 + half_hd:d0 + hd], data2=s_q, op=nl.multiply)
                nisa.tensor_tensor(dst=q1c, data1=dq_all[0:128, d0 + half_hd:d0 + hd], data2=c_q, op=nl.multiply)
                nisa.tensor_tensor(dst=q0s, data1=dq_all[0:128, d0:d0 + half_hd], data2=s_q, op=nl.multiply)
                nisa.tensor_tensor(dst=dqk_e[0:128, d0:d0 + half_hd], data1=q0c, data2=q1s, op=nl.add)
                nisa.tensor_tensor(dst=dqk_e[0:128, d0 + half_hd:d0 + hd], data1=q1c, data2=q0s, op=nl.subtract)

                k0c = nl.ndarray((128, half_hd), dtype=nl.float32, buffer=nl.sbuf)
                k1s = nl.ndarray((128, half_hd), dtype=nl.float32, buffer=nl.sbuf)
                k1c = nl.ndarray((128, half_hd), dtype=nl.float32, buffer=nl.sbuf)
                k0s = nl.ndarray((128, half_hd), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=k0c, data1=dk_all[0:128, d0:d0 + half_hd], data2=c_k, op=nl.multiply)
                nisa.tensor_tensor(dst=k1s, data1=dk_all[0:128, d0 + half_hd:d0 + hd], data2=s_k, op=nl.multiply)
                nisa.tensor_tensor(dst=k1c, data1=dk_all[0:128, d0 + half_hd:d0 + hd], data2=c_k, op=nl.multiply)
                nisa.tensor_tensor(dst=k0s, data1=dk_all[0:128, d0:d0 + half_hd], data2=s_k, op=nl.multiply)
                nisa.tensor_tensor(dst=dqk_e[0:128, D + d0:D + d0 + half_hd], data1=k0c, data2=k1s, op=nl.add)
                nisa.tensor_tensor(dst=dqk_e[0:128, D + d0 + half_hd:D + d0 + hd], data1=k1c, data2=k0s, op=nl.subtract)

            nisa.dma_copy(dst=dqkv_e[t0:t0 + 128, 0:2 * D], src=dqk_e)
        return dqkv_e

    @nki_serial.serial
    @nki.jit
    def nki_dx_e5m2_rmsnorm_qkv(g_e, w_bf, x_bf, nw_1k, add_bf, inv_1, sc_gn: float):
        """LNC=2 3-chunk SBUF-tiled FP8 double_row QKV dx (N=3K) + злитий RMSNorm_bwd + residual_add (0 SBUF spill!)."""
        T_, N = g_e.shape
        _, K = w_bf.shape
        n_prgs = nl.num_programs(0); prg_id = nl.program_id(0)
        T_loc = T_ // n_prgs; t_off = prg_id * T_loc
        BT = 128; NT_loc = T_loc // BT
        NG_T = 4 if (NT_loc % 4 == 0 and NT_loc >= 4) else (2 if (NT_loc % 2 == 0 and NT_loc >= 2) else 1)
        N_C = N // 3
        n_n256 = N_C // 256
        BK = 512; NK = K // BK
        inv_K = float(1.0 / K)

        y_out = nl.ndarray((T_, K), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        gn_out = nl.ndarray((n_prgs * 128, K), dtype=nl.float32, buffer=nl.shared_hbm)

        inv_s = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=inv_s, src=inv_1.ap(pattern=[[0, 128], [1, 1]], offset=0))

        nw_f = nl.ndarray((128, K), dtype=nl.float32, buffer=nl.sbuf)
        nw_b = nl.ndarray((128, K), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=nw_b, src=nw_1k.ap(pattern=[[0, 128], [1, K]], offset=0))
        nisa.tensor_copy(dst=nw_f, src=nw_b, engine=nisa.scalar_engine)

        gn_acc = nl.ndarray((128, K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=gn_acc, value=0.0)

        for grp in nl.sequential_range(NT_loc // NG_T):
            t_grp = t_off + grp * NG_T * BT
            dy_acc = nl.ndarray((128, NG_T, K), dtype=nl.float32, buffer=nl.sbuf)
            nisa.memset(dst=dy_acc, value=0.0)

            for cb in nl.sequential_range(3):
                c_base = cb * N_C
                W_e = nl.ndarray((128, n_n256, 2, NK, BK), dtype=nl.float8_e5m2, buffer=nl.sbuf)
                for ni in nl.affine_range(n_n256):
                    r0 = c_base + ni * 256
                    for kb in nl.affine_range(NK):
                        c0 = kb * BK
                        w0 = nl.ndarray((128, BK), dtype=nl.bfloat16, buffer=nl.sbuf)
                        w1 = nl.ndarray((128, BK), dtype=nl.bfloat16, buffer=nl.sbuf)
                        nisa.dma_copy(dst=w0, src=w_bf[r0:r0 + 128, c0:c0 + BK])
                        nisa.dma_copy(dst=w1, src=w_bf[r0 + 128:r0 + 256, c0:c0 + BK])
                        nisa.tensor_copy(dst=W_e[0:128, ni, 0, kb, 0:BK], src=w0, engine=nisa.scalar_engine)
                        nisa.tensor_copy(dst=W_e[0:128, ni, 1, kb, 0:BK], src=w1, engine=nisa.vector_engine)
                for ti in nl.sequential_range(NG_T):
                    t0 = t_grp + ti * BT
                    G_T = nl.ndarray((128, n_n256, 2, 128), dtype=nl.float8_e5m2, buffer=nl.sbuf)
                    for ni in nl.affine_range(n_n256):
                        c0 = c_base + ni * 256
                        g0_e = nl.ndarray((128, 128), dtype=nl.float8_e5m2, buffer=nl.sbuf)
                        g1_e = nl.ndarray((128, 128), dtype=nl.float8_e5m2, buffer=nl.sbuf)
                        nisa.dma_copy(dst=g0_e, src=g_e[t0:t0 + 128, c0:c0 + 128])
                        nisa.dma_copy(dst=g1_e, src=g_e[t0:t0 + 128, c0 + 128:c0 + 256])
                        g0 = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                        g1 = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                        nisa.tensor_copy(dst=g0, src=g0_e, engine=nisa.scalar_engine)
                        nisa.tensor_copy(dst=g1, src=g1_e, engine=nisa.vector_engine)
                        tp0 = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                        tp1 = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                        nisa.nc_transpose(dst=tp0, data=g0)
                        nisa.nc_transpose(dst=tp1, data=g1)
                        nisa.tensor_copy(dst=G_T[0:128, ni, 0, 0:128], src=tp0, engine=nisa.scalar_engine)
                        nisa.tensor_copy(dst=G_T[0:128, ni, 1, 0:128], src=tp1, engine=nisa.vector_engine)
                    for kb in nl.affine_range(NK):
                        c0 = kb * BK
                        ps = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.psum)
                        for ni in nl.affine_range(n_n256):
                            nisa.nc_matmul(dst=ps, stationary=G_T[0:128, ni, 0:2, 0:128],
                                           moving=W_e[0:128, ni, 0:2, kb, 0:BK],
                                           perf_mode=nisa.matmul_perf_mode.double_row)
                        nisa.tensor_tensor(dst=dy_acc[0:128, ti, c0:c0 + BK],
                                           data1=dy_acc[0:128, ti, c0:c0 + BK], data2=ps, op=nl.add)

            for ti in nl.sequential_range(NG_T):
                t_pos = t_grp + ti * BT
                dy_f = nl.ndarray((128, K), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=dy_f, op=nl.copy, data=dy_acc[0:128, ti, 0:K], scale=inv_s)
                x_b = nl.ndarray((128, K), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=x_b, src=x_bf[t_pos:t_pos + 128, :])
                x2 = nl.ndarray((128, K), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=x2, data1=x_b, data2=x_b, op=nl.multiply)
                s_x2 = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_reduce(dst=s_x2, op=nl.add, data=x2, axis=1)
                ms = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=ms, data=s_x2, op0=nl.multiply, operand0=inv_K, op1=nl.add, operand1=1e-6)
                rt = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=rt, op=nl.sqrt, data=ms)
                ir = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.reciprocal(dst=ir, data=rt)
                xn = nl.ndarray((128, K), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=xn, op=nl.copy, data=x_b, scale=ir)
                tmp = nl.ndarray((128, K), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=tmp, data1=dy_f, data2=xn, op=nl.multiply)
                nisa.tensor_tensor(dst=gn_acc, data1=gn_acc, data2=tmp, op=nl.add)
                nisa.tensor_tensor(dst=dy_f, data1=dy_f, data2=nw_f, op=nl.multiply)
                nisa.tensor_tensor(dst=tmp, data1=dy_f, data2=xn, op=nl.multiply)
                sdx = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_reduce(dst=sdx, op=nl.add, data=tmp, axis=1)
                dot = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=dot, data=sdx, op0=nl.multiply, operand0=inv_K)
                nisa.tensor_scalar(dst=xn, data=xn, op0=nl.multiply, operand0=dot)
                nisa.tensor_tensor(dst=dy_f, data1=dy_f, data2=xn, op=nl.subtract)
                nisa.activation(dst=dy_f, op=nl.copy, data=dy_f, scale=ir)
                ab = nl.ndarray((128, K), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=ab, src=add_bf[t_pos:t_pos + 128, :])
                nisa.tensor_tensor(dst=tmp, data1=ab, data2=dy_f, op=nl.add)
                yb = nl.ndarray((128, K), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.tensor_copy(dst=yb, src=tmp, engine=nisa.vector_engine)
                nisa.dma_copy(dst=y_out[t_pos:t_pos + 128, :], src=yb)

        gn_fin = nl.ndarray((128, K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=gn_fin, op=nl.copy, data=gn_acc, scale=sc_gn)
        nisa.dma_copy(dst=gn_out[prg_id * 128:(prg_id + 1) * 128, :], src=gn_fin)
        return y_out, gn_out

    _KFIN = (
        nki_qkv_rope_td_e5m2,
        nki_rmsnorm_up_relu2_aux,
        nki_dx_e5m2_dmatp,
        nki_inv_rope_qkv_e5m2,
        nki_dx_e5m2_rmsnorm_qkv,
    )
    return _KFIN
