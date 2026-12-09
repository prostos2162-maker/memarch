"""Статичні варіанти NKI-ядер хвоста (згенеровано з tail_nki._get_kernels скриптом mk_static.py; прапорець TNS=1):
та сама математика й порядок операцій, але цикли nl.sequential_range замість nl.fori_loop і прямі зрізи замість
непрямого DMA (.ap scalar_offset) — як trunk_nki: без втрат непрямого DMA і з повною вимірюваністю у perf_sim."""
import os

from . import nki_serial

_KERNELS = None
# TNS=2: ті самі ядра + перерозподіл роботи між рушіями (та сама математика): dk/dv накопичуються в PSUM замість
# додавань у SBUF; копії PSUM→SBUF транспонувань частково на ACT; bf16→f32 перетворення на GpSimd.
_V2 = False
_V3 = False
_ENVK = None


def _get_kernels():
    global _KERNELS, _V2, _V3, _ENVK
    v2 = os.environ.get("TNS", "0") in ("2", "3")
    envk = tuple(os.environ.get(k, "") for k in ("TNA", "TNE", "TNAT", "TNL", "TNI", "TNT", "TNB", "TN8", "TN8_WS", "TNV", "TND", "TNZ", "TNF", "TNF8", "RFE", "RHYP"))     # нові прапорці — у ключі кешу ядер
    if _KERNELS is not None and _V2 == v2 and _V3 == (os.environ.get("TNS", "0") == "3") and _ENVK == envk:
        return _KERNELS
    _ENVK = envk
    _V2 = v2
    _V3 = os.environ.get("TNS", "0") == "3"
    import nki
    import nki.language as nl
    import nki.isa as nisa
    _ACT = dict(engine=nisa.scalar_engine) if _V2 else {}
    # TNP=1: dk/dv накопичуються в PSUM (perf_sim v5: розливи PSUM, повільніше — типово вимкнено)
    _PS = _V2 and os.environ.get("TNP", "0") == "1" and not _V3
    _QG = int(os.environ.get("TNG", "4"))       # TNS=3: плиток запитів у групі накопичення dv/dk
    _CX = os.environ.get("TNX", "0") == "1"     # TNX=1: усі bf16-транспонування ядер — DMA-рушієм (побітово), не PE
    # TNA=1 (точність: bf16-множники PE з f32-накопиченням, як у FlashAttention-2): P·V уперед (e і V у bf16, l = Σ тих
    # самих округлених e), назад dv = Pᵀ·dO, dk = dSᵀ·Q, dq = dS·K з bf16 P/dS/dO/Q/K. Softmax, m, l, D, s, dp — f32.
    _ABF = _V3 and os.environ.get("TNA", "0") in ("1", "2")     # TNA=1 — лише уперед (P·V); TNA=2 — і назад
    _AB = _V3 and os.environ.get("TNA", "0") == "2"
    # TNE=1 (побітово): у крайових плитках запитів назад — лише 128-підблоки ключів, де є хоч одна пара в межах вікна
    # (решта має p = dS = 0 точно; їх внески — точні нулі, тож результат той самий)
    _ES = _V3 and os.environ.get("TNE", "0") == "1"
    _ADT = os.environ.get("TNAT", "0") == "1"
    _WB = os.environ.get("TNB", "0") == "1"   # TNB=1: w̄ короткої CE (градієнт) виходить з ядра в bf16 (точність!)
    _VT = os.environ.get("TNV", "0") == "1"
    # TND=1 (з TNL, побітово): dq накопичується в SBUF-тайлах (по плитці запитів) замість HBM-читання-додавання-запису
    # на кожен блок ключів; плитка пишеться в HBM один раз, коли всі ключі ≤ її запитів пройдено. Цикл блоків розгорнуто.
    _DR = _V3 and os.environ.get("TND", "0") == "1" and os.environ.get("TNL", "0") == "1"
    # TNZ=1 (з TND і TNA=2, побітово): q, dO, m, 1/l, D і їх транспонування — раз на плитку запитів (кеш у SBUF на час
    # її життя в кільці dq), а не на кожен із ~5 блоків ключів
    _QC = _DR and os.environ.get("TNZ", "0") == "1" and os.environ.get("TNA", "0") == "2"     # TNV=1: dv^T/dk^T ширшими матмулами (потребує TNA=2)
    _LTT = _V3 and os.environ.get("TNT", "0") == "1"   # TNT=1: виходи bwd (BH·hd, T)
    _LT = _V3 and os.environ.get("TNL", "0") == "1" and not _LTT
    _LI = _V3 and os.environ.get("TNI", "0") == "1"   # TNI=1: входи/виходи уваги (T, H·hd) без доповнень   # TNL=1: виходи bwd у розкладці (T, H·hd)     # TNA: транспонування dS — DMA-рушієм (інакше PE, bf16)
    _F8_2C_ON = (os.environ.get("RFE", "0") == "1" and os.environ.get("RHYP", "0") == "1")
    _GP = {}     # GpSimd на trn2 у ~10–15 разів повільніший за DVE на поелементних (perf_sim v4) — лишаємо DVE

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

        for _lh in nl.sequential_range(H_loc):
            h_idx = h_off + _lh
            q_head = h_idx * T
            k_head = h_idx * T_pad
            nisa.memset(dst=g_off_sbuf, value=0.0)

            for _gi in nl.sequential_range(T // BK):
                g_off = _gi * BK
                q_idx = q_head + g_off
                k_idx = k_head + g_off

                Q_T = nl.ndarray((128, R, n_d128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                for r in nl.affine_range(R):
                    q_row = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.dma_copy(dst=q_row, src=q_eff[q_idx + r * 128:q_idx + r * 128 + 128, 0:0 + hd])
                    for dt in nl.affine_range(n_d128):
                        if _CX:      # TNX=1: транспонування bf16 DMA-рушієм (побітово), PE вільний для множень
                            nisa.dma_transpose(dst=Q_T[0:128, r, dt, 0:128], src=q_row[0:128, dt * 128:(dt + 1) * 128])
                        else:
                            tp = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                            nisa.nc_transpose(dst=tp, data=q_row[0:128, dt * 128:(dt + 1) * 128])
                            nisa.tensor_copy(dst=Q_T[0:128, r, dt, 0:128], src=tp, **_ACT)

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
                        nisa.dma_copy(dst=k_row, src=k_pad[k_idx + (dk * BK + kb * 128):k_idx + (dk * BK + kb * 128) + 128, 0:0 + hd])
                        for dt in nl.affine_range(n_d128):
                            if _CX:      # TNX=1: транспонування bf16 DMA-рушієм (побітово), PE вільний для множень
                                nisa.dma_transpose(dst=K_T[0:128, dt, kb * 128:(kb + 1) * 128], src=k_row[0:128, dt * 128:(dt + 1) * 128])
                            else:
                                tp = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                                nisa.nc_transpose(dst=tp, data=k_row[0:128, dt * 128:(dt + 1) * 128])
                                nisa.tensor_copy(dst=K_T[0:128, dt, kb * 128:(kb + 1) * 128], src=tp, **_ACT)
                        v_bf = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                        nisa.dma_copy(dst=v_bf, src=v_pad[k_idx + (dk * BK + kb * 128):k_idx + (dk * BK + kb * 128) + 128, 0:0 + hd])
                        nisa.tensor_copy(dst=V_f32[0:128, kb, 0:hd], src=v_bf, **_GP)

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
                    nisa.dma_copy(dst=o_f32[q_idx + r * 128:q_idx + r * 128 + 128, 0:0 + hd], src=of)
                    nisa.dma_copy(dst=o_bf16[q_idx + r * 128:q_idx + r * 128 + 128, 0:0 + hd], src=ob)
                    nisa.dma_copy(dst=m_out[q_idx + r * 128:q_idx + r * 128 + 128, 0:0 + 1], src=m_acc[0:128, r:r + 1])
                    nisa.dma_copy(dst=inv_l_out[q_idx + r * 128:q_idx + r * 128 + 128, 0:0 + 1], src=inv_l)

                nisa.tensor_scalar(dst=g_off_sbuf, data=g_off_sbuf, op0=nl.add, operand0=float(BK))


        return o_bf16, o_f32, m_out, inv_l_out

    @nki_serial.serial      # паралельні потоки run_jobs: трасування NKI — глобальний стан (nki_serial)
    @nki.jit
    def nki_local_attn_bwd_all(q_pad, k, v, m_pad, inv_l_pad, D_pad, do_pad, H: int, T: int, window: int):
        """LNC=2 Local Flash-Attention BWD для всіх H голів (100% f32 dv/dq/dk, без розливів s/p/dp/ds)."""
        if _LI:
            HT, hd = H * T, k.shape[1] // H
        else:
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

        if _LTT:
            dq_out = nl.ndarray((H * hd, T), dtype=nl.float32, buffer=nl.shared_hbm)
            dk_out = nl.ndarray((H * hd, T), dtype=nl.bfloat16, buffer=nl.shared_hbm)
            dv_out = nl.ndarray((H * hd, T), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        elif _LT:      # TNL=1: виходи одразу в розкладці (T, H·hd) — як їх бере матмул QKV назад (без DMA-перестановок у XLA)
            dq_out = nl.ndarray((T, H * hd), dtype=nl.float32, buffer=nl.shared_hbm)
            dk_out = nl.ndarray((T, H * hd), dtype=nl.bfloat16, buffer=nl.shared_hbm)
            dv_out = nl.ndarray((T, H * hd), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        else:
            dq_out = nl.ndarray((HT_pad, hd), dtype=nl.float32, buffer=nl.shared_hbm)
            dk_out = nl.ndarray((HT, hd), dtype=nl.bfloat16, buffer=nl.shared_hbm)
            dv_out = nl.ndarray((HT, hd), dtype=nl.bfloat16, buffer=nl.shared_hbm)

        row_iota = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.iota(dst=row_iota, pattern=[[1, 1]], offset=0, channel_multiplier=1)

        z_tile = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=z_tile, value=0.0)

        if _LTT:
            z_t = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.sbuf)
            nisa.memset(dst=z_t, value=0.0)
            for _lz in nl.sequential_range(H_loc * hd // 128):
                for _zi in nl.sequential_range(T // 512):
                    nisa.dma_copy(dst=dq_out[h_off * hd + _lz * 128:h_off * hd + _lz * 128 + 128, _zi * 512:_zi * 512 + 512], src=z_t)
        elif _DR:
            pass             # TND: кожна плитка dq пишеться рівно раз — без обнулення
        elif _LT:
            for _lz in nl.sequential_range(H_loc):
                for _zi in nl.sequential_range(T // 128):
                    nisa.dma_copy(dst=dq_out[_zi * 128:_zi * 128 + 128, (h_off + _lz) * hd:(h_off + _lz + 1) * hd], src=z_tile)
        else:
          for _zi in nl.sequential_range(H_loc * T_pad // 128):
            t_off = h_off * T_pad + _zi * 128
            nisa.dma_copy(dst=dq_out[t_off + 0:t_off + 0 + 128, 0:0 + hd], src=z_tile)


        for _lh in nl.sequential_range(H_loc):
            h_idx = h_off + _lh
            q_head = h_idx * T_pad
            k_head = h_idx * T

            ring = {}
            qcache = {}
            for _ki in (range(T // BK) if _DR else nl.sequential_range(T // BK)):
                k_off = _ki * BK
                q_idx = q_head + k_off
                k_idx = k_head + k_off

                K_T = nl.ndarray((128, n_d128, BK), dtype=nl.bfloat16, buffer=nl.sbuf)
                V_T = nl.ndarray((128, n_d128, BK), dtype=nl.bfloat16, buffer=nl.sbuf)
                K_f32 = nl.ndarray((128, nb_k, hd), dtype=nl.bfloat16 if _AB else nl.float32, buffer=nl.sbuf)
                for kb in nl.affine_range(nb_k):
                    k_row = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                    k_src = (k[k_off + kb * 128:k_off + kb * 128 + 128, h_idx * hd:(h_idx + 1) * hd] if _LI
                             else k[k_idx + kb * 128:k_idx + kb * 128 + 128, 0:0 + hd])
                    nisa.dma_copy(dst=k_row, src=k_src)
                    if _AB:
                        nisa.dma_copy(dst=K_f32[0:128, kb, 0:hd], src=k_src)
                    else:
                        nisa.tensor_copy(dst=K_f32[0:128, kb, 0:hd], src=k_row, **_GP)
                    v_row = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.dma_copy(dst=v_row, src=(v[k_off + kb * 128:k_off + kb * 128 + 128, h_idx * hd:(h_idx + 1) * hd] if _LI
                                                  else v[k_idx + kb * 128:k_idx + kb * 128 + 128, 0:0 + hd]))
                    for dt in nl.affine_range(n_d128):
                        if _CX:      # TNX=1: транспонування bf16 DMA-рушієм (побітово), PE вільний для множень
                            nisa.dma_transpose(dst=K_T[0:128, dt, kb * 128:(kb + 1) * 128], src=k_row[0:128, dt * 128:(dt + 1) * 128])
                        else:
                            tp_k = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                            nisa.nc_transpose(dst=tp_k, data=k_row[0:128, dt * 128:(dt + 1) * 128])
                            nisa.tensor_copy(dst=K_T[0:128, dt, kb * 128:(kb + 1) * 128], src=tp_k, **_ACT)
                        if _CX:      # TNX=1: транспонування bf16 DMA-рушієм (побітово), PE вільний для множень
                            nisa.dma_transpose(dst=V_T[0:128, dt, kb * 128:(kb + 1) * 128], src=v_row[0:128, dt * 128:(dt + 1) * 128])
                        else:
                            tp_v = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                            nisa.nc_transpose(dst=tp_v, data=v_row[0:128, dt * 128:(dt + 1) * 128])
                            nisa.tensor_copy(dst=V_T[0:128, dt, kb * 128:(kb + 1) * 128], src=tp_v, **_ACT)

                if _PS:
                    dk_ps = [nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.psum) for _ in range(nb_k)]
                    dv_ps = [nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.psum) for _ in range(nb_k)]
                else:
                    dk_acc = nl.ndarray((128, nb_k, hd), dtype=nl.float32, buffer=nl.sbuf)
                    dv_acc = nl.ndarray((128, nb_k, hd), dtype=nl.float32, buffer=nl.sbuf)
                    if _VT and _AB:
                        dvT_acc = nl.ndarray((128, n_d128, BK), dtype=nl.float32, buffer=nl.sbuf)
                        dkT_acc = nl.ndarray((128, n_d128, BK), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.memset(dst=dvT_acc, value=0.0)
                        nisa.memset(dst=dkT_acc, value=0.0)
                    nisa.memset(dst=dk_acc, value=0.0)
                    nisa.memset(dst=dv_acc, value=0.0)

                # TNS=3: групи по QG плиток запитів; плитки правого доповнення (il = 0 → p = ds = 0) пропущено
                n_q_eff = min(n_q_win, (T - k_off) // 128) if _V3 else 0
                for g0 in range(0, n_q_eff, _QG):
                    grp = list(range(g0, min(g0 + _QG, n_q_eff)))
                    P_l, DS_l, DO_l, Q_l, KB_l = [], [], [], [], []
                    for dq_i in grp:
                        q_rel = dq_i * 128
                        # дійсні 128-підблоки ключів [kb_lo, kb_hi): ключ kb·128+j дійсний для запиту q_rel+i,
                        # якщо q_rel + i − window < kb·128 + j ≤ q_rel + i
                        kb_lo, kb_hi = 0, nb_k
                        if _ES:
                            kb_hi = min(nb_k, dq_i + 1)
                            kb_lo = max(0, dq_i - window // 128)
                        c0, c1 = kb_lo * 128, kb_hi * 128
                        _jq = (k_off + q_rel) // 128
                        _hit = _QC and _jq in qcache
                        if _hit:     # TNZ: плитка запитів уже завантажена й транспонована на попередньому блоці ключів
                            q_bf, do_bf, q_T, do_T, m_q, inv_l_q, D_q, neg_m = qcache[_jq]
                            q_f32, do_f32 = q_bf, do_bf
                        else:
                            q_bf = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                            do_bf = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                            if _LI:      # q, dO: (T, H·hd); m, 1/l, D: (H·T, 1) — без доповнень (запити ≥ T тут не трапляються)
                                _rq = k_off + q_rel
                                nisa.dma_copy(dst=q_bf, src=q_pad[_rq:_rq + 128, h_idx * hd:(h_idx + 1) * hd])
                                nisa.dma_copy(dst=do_bf, src=do_pad[_rq:_rq + 128, h_idx * hd:(h_idx + 1) * hd])
                                _rs = h_idx * T + _rq
                            else:
                                nisa.dma_copy(dst=q_bf, src=q_pad[q_idx + q_rel:q_idx + q_rel + 128, 0:0 + hd])
                                nisa.dma_copy(dst=do_bf, src=do_pad[q_idx + q_rel:q_idx + q_rel + 128, 0:0 + hd])
                                _rs = q_idx + q_rel
                            if _AB:
                                q_f32, do_f32 = q_bf, do_bf      # TNA: bf16-множники dk/dv
                            else:
                                q_f32 = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.sbuf)
                                do_f32 = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.sbuf)
                                nisa.tensor_copy(dst=q_f32, src=q_bf, **_GP)
                                nisa.tensor_copy(dst=do_f32, src=do_bf, **_GP)

                            m_q = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                            inv_l_q = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                            D_q = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                            nisa.dma_copy(dst=m_q, src=m_pad[_rs:_rs + 128, 0:0 + 1])
                            nisa.dma_copy(dst=inv_l_q, src=inv_l_pad[_rs:_rs + 128, 0:0 + 1])
                            nisa.dma_copy(dst=D_q, src=D_pad[_rs:_rs + 128, 0:0 + 1])

                            q_T = nl.ndarray((128, n_d128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                            do_T = nl.ndarray((128, n_d128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                            for dt in nl.affine_range(n_d128):
                                if _CX:      # TNX=1: транспонування bf16 DMA-рушієм (побітово), PE вільний для множень
                                    nisa.dma_transpose(dst=q_T[0:128, dt, 0:128], src=q_bf[0:128, dt * 128:(dt + 1) * 128])
                                else:
                                    tp_q = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                                    nisa.nc_transpose(dst=tp_q, data=q_bf[0:128, dt * 128:(dt + 1) * 128])
                                    nisa.tensor_copy(dst=q_T[0:128, dt, 0:128], src=tp_q, **_ACT)
                                if _CX:      # TNX=1: транспонування bf16 DMA-рушієм (побітово), PE вільний для множень
                                    nisa.dma_transpose(dst=do_T[0:128, dt, 0:128], src=do_bf[0:128, dt * 128:(dt + 1) * 128])
                                else:
                                    tp_do = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                                    nisa.nc_transpose(dst=tp_do, data=do_bf[0:128, dt * 128:(dt + 1) * 128])
                                    nisa.tensor_copy(dst=do_T[0:128, dt, 0:128], src=tp_do, **_ACT)

                            if _QC:
                                neg_m = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                                nisa.activation(dst=neg_m, op=nl.log, data=inv_l_q)
                                nisa.tensor_tensor(dst=neg_m, data1=neg_m, data2=m_q, op=nl.subtract)
                                qcache[_jq] = (q_bf, do_bf, q_T, do_T, m_q, inv_l_q, D_q, neg_m)
                        s_p = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.psum)
                        for dt in nl.affine_range(n_d128):
                            nisa.nc_matmul(dst=s_p[0:128, c0:c1], stationary=q_T[0:128, dt, 0:128], moving=K_T[0:128, dt, c0:c1])
                        is_edge = (dq_i < nb_k) or (dq_i >= window // 128)
                        s_s = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
                        if is_edge:
                            b0 = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                            b1 = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                            nisa.tensor_scalar(dst=b0, data=row_iota, op0=nl.add, operand0=float(q_rel - window - c0))
                            nisa.tensor_scalar(dst=b1, data=row_iota, op0=nl.add, operand0=float(q_rel - c0))
                            nisa.range_select(dst=s_s[0:128, c0:c1], on_true_tile=s_p[0:128, c0:c1],
                                              comp_op0=nl.greater, comp_op1=nl.less_equal,
                                              bound0=b0, bound1=b1,
                                              range_start=0, on_false_value=-3.4028235e+38)
                        else:
                            nisa.tensor_copy(dst=s_s[0:128, c0:c1], src=s_p[0:128, c0:c1])

                        if not _QC:
                            neg_m = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                        p_s = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
                        if _AB:
                            # p = exp(s − m − ln l) одним ACT (замість exp і множення на 1/l)
                            if not _QC:
                                nisa.activation(dst=neg_m, op=nl.log, data=inv_l_q)
                                nisa.tensor_tensor(dst=neg_m, data1=neg_m, data2=m_q, op=nl.subtract)
                            nisa.activation(dst=p_s[0:128, c0:c1], op=nl.exp, data=s_s[0:128, c0:c1], bias=neg_m)
                            p_b = nl.ndarray((128, BK), dtype=nl.bfloat16, buffer=nl.sbuf)
                            nisa.tensor_copy(dst=p_b[0:128, c0:c1], src=p_s[0:128, c0:c1], **_ACT)
                        else:
                            nisa.tensor_scalar(dst=neg_m, data=m_q, op0=nl.multiply, operand0=-1.0)
                            nisa.activation(dst=p_s[0:128, c0:c1], op=nl.exp, data=s_s[0:128, c0:c1], bias=neg_m)
                            nisa.tensor_scalar(dst=p_s[0:128, c0:c1], data=p_s[0:128, c0:c1], op0=nl.multiply, operand0=inv_l_q, **_GP)


                        dp_p = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.psum)
                        for dt in nl.affine_range(n_d128):
                            nisa.nc_matmul(dst=dp_p[0:128, c0:c1], stationary=do_T[0:128, dt, 0:128], moving=V_T[0:128, dt, c0:c1])

                        ds_s = nl.ndarray((128, BK), dtype=nl.bfloat16 if _AB else nl.float32, buffer=nl.sbuf)
                        nisa.scalar_tensor_tensor(dst=ds_s[0:128, c0:c1], data=dp_p[0:128, c0:c1], op0=nl.subtract, operand0=D_q,
                                                  op1=nl.multiply, operand1=p_s[0:128, c0:c1])


                        ds_T = nl.ndarray((128, nb_k, 128), dtype=nl.bfloat16 if _AB else nl.float32, buffer=nl.sbuf)
                        for kb in (range(kb_lo, kb_hi) if _ES else nl.affine_range(nb_k)):
                            if _AB and _CX and _ADT:
                                nisa.dma_transpose(dst=ds_T[0:128, kb, 0:128], src=ds_s[0:128, kb * 128:(kb + 1) * 128])
                                continue
                            tp_ds = nl.ndarray((128, 128), dtype=nl.bfloat16 if _AB else nl.float32, buffer=nl.psum)
                            nisa.nc_transpose(dst=tp_ds, data=ds_s[0:128, kb * 128:(kb + 1) * 128])
                            nisa.tensor_copy(dst=ds_T[0:128, kb, 0:128], src=tp_ds)
                        if _LTT:     # dq^T[d, q] = Σ_k K[k, d]·dS^T[k, q] — та сама сума по k, транспонований вихід
                            _rq = k_off + q_rel
                            for c in range(n_d128):
                                dqT_p = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.psum)
                                for kb in (range(kb_lo, kb_hi) if _ES else nl.affine_range(nb_k)):
                                    nisa.nc_matmul(dst=dqT_p, stationary=K_f32[0:128, kb, c * 128:(c + 1) * 128],
                                                   moving=ds_T[0:128, kb, 0:128])
                                dqT_cur = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.sbuf)
                                dqT_sl = dq_out[h_idx * hd + c * 128:h_idx * hd + c * 128 + 128, _rq:_rq + 128]
                                nisa.dma_copy(dst=dqT_cur, src=dqT_sl)
                                nisa.tensor_tensor(dst=dqT_cur, data1=dqT_cur, data2=dqT_p, op=nl.add)
                                nisa.dma_copy(dst=dqT_sl, src=dqT_cur)
                        dq_p = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.psum)
                        for kb in ((range(kb_lo, kb_hi) if _ES else nl.affine_range(nb_k)) if not _LTT else ()):
                            nisa.nc_matmul(dst=dq_p, stationary=ds_T[0:128, kb, 0:128], moving=K_f32[0:128, kb, 0:hd])

                        dq_cur = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.sbuf)
                        if _LTT:
                            pass
                        elif _DR:
                            _j = (k_off + q_rel) // 128
                            if _j not in ring:
                                ring[_j] = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.sbuf)
                                nisa.tensor_copy(dst=ring[_j], src=dq_p)
                            else:
                                nisa.tensor_tensor(dst=ring[_j], data1=ring[_j], data2=dq_p, op=nl.add)
                        else:
                            if _LT:
                                _r0 = k_off + q_rel
                                dq_sl = dq_out[_r0:_r0 + 128, h_idx * hd:(h_idx + 1) * hd]
                            else:
                                dq_sl = dq_out[q_idx + q_rel:q_idx + q_rel + 128, 0:0 + hd]
                            nisa.dma_copy(dst=dq_cur, src=dq_sl)
                            nisa.tensor_tensor(dst=dq_cur, data1=dq_cur, data2=dq_p, op=nl.add)
                            nisa.dma_copy(dst=dq_sl, src=dq_cur)
                        P_l.append(p_b if _AB else p_s)
                        DS_l.append(ds_s)
                        DO_l.append(do_f32)
                        Q_l.append(q_f32)
                        KB_l.append((kb_lo, kb_hi))
                    if _VT and _AB:
                        # найширша плитка першою: діапазони в групі вкладені, тож перший запис PSUM покриває об'єднання
                        order = sorted(range(len(grp)), key=lambda t: -(KB_l[t][1] - KB_l[t][0]))
                        u0, u1 = KB_l[order[0]][0] * 128, KB_l[order[0]][1] * 128
                        for c in range(n_d128):
                            for P_src, M_src, acc in ((DO_l, P_l, dvT_acc), (Q_l, DS_l, dkT_acc)):
                                tp = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.psum)
                                for t in order:
                                    a0, a1 = KB_l[t][0] * 128, KB_l[t][1] * 128
                                    nisa.nc_matmul(dst=tp[0:128, a0:a1], stationary=P_src[t][0:128, c * 128:(c + 1) * 128],
                                                   moving=M_src[t][0:128, a0:a1])
                                nisa.tensor_tensor(dst=acc[0:128, c, u0:u1], data1=acc[0:128, c, u0:u1], data2=tp[0:128, u0:u1],
                                                   op=nl.add)
                    for kb in ((range(nb_k) if _ES else nl.affine_range(nb_k)) if not (_VT and _AB) else ()):
                        ts = [t for t in range(len(grp)) if KB_l[t][0] <= kb < KB_l[t][1]] if _ES else range(len(grp))
                        if len(ts) == 0:
                            continue
                        dv_p = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.psum)
                        for t in ts:
                            nisa.nc_matmul(dst=dv_p, stationary=P_l[t][0:128, kb * 128:(kb + 1) * 128], moving=DO_l[t])
                        nisa.tensor_tensor(dst=dv_acc[0:128, kb, 0:hd], data1=dv_acc[0:128, kb, 0:hd], data2=dv_p, op=nl.add)
                        dk_p = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.psum)
                        for t in ts:
                            nisa.nc_matmul(dst=dk_p, stationary=DS_l[t][0:128, kb * 128:(kb + 1) * 128], moving=Q_l[t])
                        nisa.tensor_tensor(dst=dk_acc[0:128, kb, 0:hd], data1=dk_acc[0:128, kb, 0:hd], data2=dk_p, op=nl.add)

                for dq_i in range(0 if _V3 else n_q_win):
                    q_rel = dq_i * 128
                    if _V3 and k_off + q_rel >= T:
                        break       # TNS=3: запити правого доповнення (il = 0 → p = ds = 0): внесок точно 0
                    q_bf = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                    do_bf = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.dma_copy(dst=q_bf, src=q_pad[q_idx + q_rel:q_idx + q_rel + 128, 0:0 + hd])
                    nisa.dma_copy(dst=do_bf, src=do_pad[q_idx + q_rel:q_idx + q_rel + 128, 0:0 + hd])
                    q_f32 = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.sbuf)
                    do_f32 = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=q_f32, src=q_bf, **_GP)
                    nisa.tensor_copy(dst=do_f32, src=do_bf, **_GP)

                    m_q = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    inv_l_q = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    D_q = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.dma_copy(dst=m_q, src=m_pad[q_idx + q_rel:q_idx + q_rel + 128, 0:0 + 1])
                    nisa.dma_copy(dst=inv_l_q, src=inv_l_pad[q_idx + q_rel:q_idx + q_rel + 128, 0:0 + 1])
                    nisa.dma_copy(dst=D_q, src=D_pad[q_idx + q_rel:q_idx + q_rel + 128, 0:0 + 1])

                    q_T = nl.ndarray((128, n_d128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                    do_T = nl.ndarray((128, n_d128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                    for dt in nl.affine_range(n_d128):
                        if _CX:      # TNX=1: транспонування bf16 DMA-рушієм (побітово), PE вільний для множень
                            nisa.dma_transpose(dst=q_T[0:128, dt, 0:128], src=q_bf[0:128, dt * 128:(dt + 1) * 128])
                        else:
                            tp_q = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                            nisa.nc_transpose(dst=tp_q, data=q_bf[0:128, dt * 128:(dt + 1) * 128])
                            nisa.tensor_copy(dst=q_T[0:128, dt, 0:128], src=tp_q, **_ACT)
                        if _CX:      # TNX=1: транспонування bf16 DMA-рушієм (побітово), PE вільний для множень
                            nisa.dma_transpose(dst=do_T[0:128, dt, 0:128], src=do_bf[0:128, dt * 128:(dt + 1) * 128])
                        else:
                            tp_do = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                            nisa.nc_transpose(dst=tp_do, data=do_bf[0:128, dt * 128:(dt + 1) * 128])
                            nisa.tensor_copy(dst=do_T[0:128, dt, 0:128], src=tp_do, **_ACT)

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
                    nisa.tensor_scalar(dst=p_s, data=p_s, op0=nl.multiply, operand0=inv_l_q, **_GP)

                    for kb in nl.affine_range(nb_k):
                        dv_p = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.psum)
                        if _PS:
                            nisa.nc_matmul(dst=dv_ps[kb], stationary=p_s[0:128, kb * 128:(kb + 1) * 128], moving=do_f32)
                            continue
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
                        if _PS:
                            nisa.nc_matmul(dst=dk_ps[kb], stationary=ds_s[0:128, kb * 128:(kb + 1) * 128], moving=q_f32)
                            continue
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
                    nisa.dma_copy(dst=dq_cur, src=dq_out[q_idx + q_rel:q_idx + q_rel + 128, 0:0 + hd])
                    nisa.tensor_tensor(dst=dq_cur, data1=dq_cur, data2=dq_p, op=nl.add)
                    nisa.dma_copy(dst=dq_out[q_idx + q_rel:q_idx + q_rel + 128, 0:0 + hd], src=dq_cur)

                for kb in nl.affine_range(nb_k):
                    dk_b = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                    dv_b = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                    if _VT and _AB:
                        for c in range(n_d128):
                            for accT, dst_b in ((dkT_acc, dk_b), (dvT_acc, dv_b)):
                                tb = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                                nisa.tensor_copy(dst=tb, src=accT[0:128, c, kb * 128:(kb + 1) * 128])
                                nisa.dma_transpose(dst=dst_b[0:128, c * 128:(c + 1) * 128], src=tb)
                    else:
                        nisa.tensor_copy(dst=dk_b, src=dk_ps[kb] if _PS else dk_acc[0:128, kb, 0:hd])
                        nisa.tensor_copy(dst=dv_b, src=dv_ps[kb] if _PS else dv_acc[0:128, kb, 0:hd], **_ACT)
                    if _LTT:
                        _r0 = k_off + kb * 128
                        for c in range(n_d128):
                            for src_b, dst_t in ((dk_b, dk_out), (dv_b, dv_out)):
                                tT = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                                nisa.dma_transpose(dst=tT, src=src_b[0:128, c * 128:(c + 1) * 128])
                                nisa.dma_copy(dst=dst_t[h_idx * hd + c * 128:h_idx * hd + c * 128 + 128, _r0:_r0 + 128], src=tT)
                    elif _LT:
                        _r0 = k_off + kb * 128
                        nisa.dma_copy(dst=dk_out[_r0:_r0 + 128, h_idx * hd:(h_idx + 1) * hd], src=dk_b)
                        nisa.dma_copy(dst=dv_out[_r0:_r0 + 128, h_idx * hd:(h_idx + 1) * hd], src=dv_b)
                    else:
                        nisa.dma_copy(dst=dk_out[k_idx + kb * 128:k_idx + kb * 128 + 128, 0:0 + hd], src=dk_b)
                        nisa.dma_copy(dst=dv_out[k_idx + kb * 128:k_idx + kb * 128 + 128, 0:0 + hd], src=dv_b)

                if _DR:      # плитки запитів, для яких усі ключі ≤ запиту вже пройдено — у HBM
                    for _j in sorted(ring):
                        if _j * 128 < k_off + BK:
                            nisa.dma_copy(dst=dq_out[_j * 128:_j * 128 + 128, h_idx * hd:(h_idx + 1) * hd], src=ring.pop(_j))
                            qcache.pop(_j, None)
            for _j in sorted(ring) if _DR else ():
                nisa.dma_copy(dst=dq_out[_j * 128:_j * 128 + 128, h_idx * hd:(h_idx + 1) * hd], src=ring.pop(_j))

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

        for _gi in nl.sequential_range(N_loc // (R * 128)):
            g_off = n_off + _gi * (R * 128)
            h_T = nl.ndarray((128, R, n_d128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
            for r in nl.affine_range(R):
                h_row = nl.ndarray((128, D), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=h_row, src=h[g_off + r * 128:g_off + r * 128 + 128, 0:0 + D])
                for dt in nl.affine_range(n_d128):
                    if _CX:      # TNX=1: транспонування bf16 DMA-рушієм (побітово), PE вільний для множень
                        nisa.dma_transpose(dst=h_T[0:128, r, dt, 0:128], src=h_row[0:128, dt * 128:(dt + 1) * 128])
                    else:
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

            for _vi in nl.sequential_range(n_v_full):
                v_off = _vi * BV
                W_s = nl.ndarray((128, nb_v, D), dtype=nl.bfloat16, buffer=nl.sbuf)
                W_T = nl.ndarray((128, n_d128, BV), dtype=nl.bfloat16, buffer=nl.sbuf)
                for kv in nl.affine_range(nb_v):
                    nisa.dma_copy(dst=W_s[0:128, kv, 0:D],
                                  src=W[v_off + kv * 128:v_off + kv * 128 + 128, 0:0 + D])
                    for dt in nl.affine_range(n_d128):
                        if _CX:      # TNX=1: транспонування bf16 DMA-рушієм (побітово), PE вільний для множень
                            nisa.dma_transpose(dst=W_T[0:128, dt, kv * 128:(kv + 1) * 128], src=W_s[0:128, kv, dt * 128:(dt + 1) * 128])
                        else:
                            tp = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                            nisa.nc_transpose(dst=tp, data=W_s[0:128, kv, dt * 128:(dt + 1) * 128])
                            nisa.tensor_copy(dst=W_T[0:128, dt, kv * 128:(kv + 1) * 128], src=tp)

                b_tile = nl.ndarray((128, BV), dtype=nl.float32, buffer=nl.sbuf)
                nisa.dma_copy(dst=b_q[0:1, 0:BV],
                              src=b[0:1, v_off:v_off + BV])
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
                        if _CX:      # TNX=1: транспонування bf16 DMA-рушієм (побітово), PE вільний для множень
                            nisa.dma_transpose(dst=ecb_T[0:128, kv, 0:128], src=ecb[0:128, kv * 128:(kv + 1) * 128])
                        else:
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


            if rem_v > 0:
                v_off = n_v_full * BV
                nb_r = rem_v // 128
                W_s = nl.ndarray((128, nb_r, D), dtype=nl.bfloat16, buffer=nl.sbuf)
                W_T = nl.ndarray((128, n_d128, rem_v), dtype=nl.bfloat16, buffer=nl.sbuf)
                for kv in nl.affine_range(nb_r):
                    nisa.dma_copy(dst=W_s[0:128, kv, 0:D], src=W[v_off + kv * 128:v_off + (kv + 1) * 128, 0:D])
                    for dt in nl.affine_range(n_d128):
                        if _CX:      # TNX=1: транспонування bf16 DMA-рушієм (побітово), PE вільний для множень
                            nisa.dma_transpose(dst=W_T[0:128, dt, kv * 128:(kv + 1) * 128], src=W_s[0:128, kv, dt * 128:(dt + 1) * 128])
                        else:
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
                        if _CX:      # TNX=1: транспонування bf16 DMA-рушієм (побітово), PE вільний для множень
                            nisa.dma_transpose(dst=ecb_T[0:128, kv, 0:128], src=ecb[0:128, kv * 128:(kv + 1) * 128])
                        else:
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
                nisa.dma_copy(dst=out_lse[g_off + r * 128:g_off + r * 128 + 128, 0:0 + 1], src=log_s)
                inv_sw = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.reciprocal(dst=inv_sw, data=s_w[0:128, r:r + 1])
                for j in nl.affine_range(n_d512):
                    wb = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=wb, data=w_acc[0:128, r, j, 0:512], op0=nl.multiply, operand0=inv_sw)
                    nisa.dma_copy(dst=out_wbar[g_off + r * 128:g_off + r * 128 + 128, j * 512:j * 512 + 512], src=wb)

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

        for _gi in nl.sequential_range(N_loc // (R * 128)):
            g_off = n_off + _gi * (R * 128)
            h_T = nl.ndarray((128, R, n_d128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
            for r in nl.affine_range(R):
                h_row = nl.ndarray((128, D), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=h_row, src=h[g_off + r * 128:g_off + r * 128 + 128, 0:0 + D])
                for dt in nl.affine_range(n_d128):
                    if _CX:      # TNX=1: транспонування bf16 DMA-рушієм (побітово), PE вільний для множень
                        nisa.dma_transpose(dst=h_T[0:128, r, dt, 0:128], src=h_row[0:128, dt * 128:(dt + 1) * 128])
                    else:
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
                        if _CX:      # TNX=1: транспонування bf16 DMA-рушієм (побітово), PE вільний для множень
                            nisa.dma_transpose(dst=W_T[0:128, dt, kv * 128:(kv + 1) * 128], src=W_s[0:128, kv, dt * 128:(dt + 1) * 128])
                        else:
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
                        if _CX:      # TNX=1: транспонування bf16 DMA-рушієм (побітово), PE вільний для множень
                            nisa.dma_transpose(dst=ecb_T[0:128, kv, 0:128], src=ecb[0:128, kv * 128:(kv + 1) * 128])
                        else:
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
                nisa.dma_copy(dst=out_m[g_off + r * 128:g_off + r * 128 + 128, 0:0 + 1], src=m_acc[0:128, r:r + 1])
                log_s = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=log_s, op=nl.log, data=s_lse[0:128, r:r + 1])
                nisa.tensor_tensor(dst=log_s, data1=log_s, data2=m_acc[0:128, r:r + 1], op=nl.add)
                nisa.dma_copy(dst=out_lse[g_off + r * 128:g_off + r * 128 + 128, 0:0 + 1], src=log_s)
                log_sw = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=log_sw, op=nl.log, data=s_w[0:128, r:r + 1])
                nisa.tensor_tensor(dst=log_sw, data1=log_sw, data2=m_acc[0:128, r:r + 1], op=nl.add)
                nisa.dma_copy(dst=out_lse_w[g_off + r * 128:g_off + r * 128 + 128, 0:0 + 1], src=log_sw)
                inv_sw = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.reciprocal(dst=inv_sw, data=s_w[0:128, r:r + 1])
                for j in nl.affine_range(n_d512):
                    wb = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=wb, data=w_acc[0:128, r, j, 0:512], op0=nl.multiply, operand0=inv_sw)
                    nisa.dma_copy(dst=out_wbar[g_off + r * 128:g_off + r * 128 + 128, j * 512:j * 512 + 512], src=wb)
                nisa.dma_copy(dst=out_topv[g_off + r * 128:g_off + r * 128 + 128, 0:0 + n_top], src=top_v[0:128, r, 0:n_top])
                nisa.dma_copy(dst=out_topi[g_off + r * 128:g_off + r * 128 + 128, 0:0 + n_top], src=top_i[0:128, r, 0:n_top])

        return out_m, out_lse, out_lse_w, out_wbar, out_topv, out_topi

    @nki_serial.serial      # паралельні потоки run_jobs: трасування NKI — глобальний стан (nki_serial)
    @nki.jit
    def nki_ce_onepass_t(h, W, WT, b):
        """(WT = W.T заздалегідь, без транспонувань W на PE) LNC=2 однопрохідний потоковий Flash-CE (для рідкісної частини: W читається раз)."""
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

        for _gi in nl.sequential_range(N_loc // (R * 128)):
            g_off = n_off + _gi * (R * 128)
            h_T = nl.ndarray((128, R, n_d128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
            for r in nl.affine_range(R):
                h_row = nl.ndarray((128, D), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=h_row, src=h[g_off + r * 128:g_off + r * 128 + 128, 0:0 + D])
                for dt in nl.affine_range(n_d128):
                    if _CX:      # TNX=1: транспонування bf16 DMA-рушієм (побітово), PE вільний для множень
                        nisa.dma_transpose(dst=h_T[0:128, r, dt, 0:128], src=h_row[0:128, dt * 128:(dt + 1) * 128])
                    else:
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

            for _vi in nl.sequential_range(n_v_full):
                v_off = _vi * BV
                W_s = nl.ndarray((128, nb_v, D), dtype=nl.bfloat16, buffer=nl.sbuf)
                W_T = nl.ndarray((128, n_d128, BV), dtype=nl.bfloat16, buffer=nl.sbuf)
                for kv in nl.affine_range(nb_v):
                    nisa.dma_copy(dst=W_s[0:128, kv, 0:D],
                                  src=W[v_off + kv * 128:v_off + kv * 128 + 128, 0:0 + D])
                for dt in nl.affine_range(n_d128):
                    nisa.dma_copy(dst=W_T[0:128, dt, 0:BV], src=WT[dt * 128:(dt + 1) * 128, v_off:v_off + BV])

                b_tile = nl.ndarray((128, BV), dtype=nl.float32, buffer=nl.sbuf)
                nisa.dma_copy(dst=b_q[0:1, 0:BV],
                              src=b[0:1, v_off:v_off + BV])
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
                        if _CX:      # TNX=1: транспонування bf16 DMA-рушієм (побітово), PE вільний для множень
                            nisa.dma_transpose(dst=ecb_T[0:128, kv, 0:128], src=ecb[0:128, kv * 128:(kv + 1) * 128])
                        else:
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


            if rem_v > 0:
                v_off = n_v_full * BV
                nb_r = rem_v // 128
                W_s = nl.ndarray((128, nb_r, D), dtype=nl.bfloat16, buffer=nl.sbuf)
                W_T = nl.ndarray((128, n_d128, rem_v), dtype=nl.bfloat16, buffer=nl.sbuf)
                for kv in nl.affine_range(nb_r):
                    nisa.dma_copy(dst=W_s[0:128, kv, 0:D], src=W[v_off + kv * 128:v_off + (kv + 1) * 128, 0:D])
                for dt in nl.affine_range(n_d128):
                    nisa.dma_copy(dst=W_T[0:128, dt, 0:rem_v], src=WT[dt * 128:(dt + 1) * 128, v_off:v_off + rem_v])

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
                        if _CX:      # TNX=1: транспонування bf16 DMA-рушієм (побітово), PE вільний для множень
                            nisa.dma_transpose(dst=ecb_T[0:128, kv, 0:128], src=ecb[0:128, kv * 128:(kv + 1) * 128])
                        else:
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
                nisa.dma_copy(dst=out_lse[g_off + r * 128:g_off + r * 128 + 128, 0:0 + 1], src=log_s)
                inv_sw = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.reciprocal(dst=inv_sw, data=s_w[0:128, r:r + 1])
                for j in nl.affine_range(n_d512):
                    wb = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=wb, data=w_acc[0:128, r, j, 0:512], op0=nl.multiply, operand0=inv_sw)
                    nisa.dma_copy(dst=out_wbar[g_off + r * 128:g_off + r * 128 + 128, j * 512:j * 512 + 512], src=wb)

        return out_lse, out_wbar

    @nki_serial.serial      # паралельні потоки run_jobs: трасування NKI — глобальний стан (nki_serial)
    @nki.jit
    def nki_short_ce_top8_t(h, W, WT):
        """(WT = W.T заздалегідь, без транспонувань W на PE) LNC=2 однопрохідний Flash-CE + поблоковий f32 top-8 (max8 + nc_find_index8) для короткого словника."""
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
        out_wbar = nl.ndarray((N, D), dtype=nl.bfloat16 if _WB else nl.float32, buffer=nl.shared_hbm)
        out_topv = nl.ndarray((N, n_top), dtype=nl.float32, buffer=nl.shared_hbm)
        out_topi = nl.ndarray((N, n_top), dtype=nl.uint32, buffer=nl.shared_hbm)

        for _gi in nl.sequential_range(N_loc // (R * 128)):
            g_off = n_off + _gi * (R * 128)
            h_T = nl.ndarray((128, R, n_d128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
            for r in nl.affine_range(R):
                h_row = nl.ndarray((128, D), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=h_row, src=h[g_off + r * 128:g_off + r * 128 + 128, 0:0 + D])
                for dt in nl.affine_range(n_d128):
                    if _CX:      # TNX=1: транспонування bf16 DMA-рушієм (побітово), PE вільний для множень
                        nisa.dma_transpose(dst=h_T[0:128, r, dt, 0:128], src=h_row[0:128, dt * 128:(dt + 1) * 128])
                    else:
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
                    nisa.dma_copy(dst=W_T[0:128, dt, 0:BV], src=WT[dt * 128:(dt + 1) * 128, v_off:v_off + BV])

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
                        if _CX:      # TNX=1: транспонування bf16 DMA-рушієм (побітово), PE вільний для множень
                            nisa.dma_transpose(dst=ecb_T[0:128, kv, 0:128], src=ecb[0:128, kv * 128:(kv + 1) * 128])
                        else:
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
                nisa.dma_copy(dst=out_m[g_off + r * 128:g_off + r * 128 + 128, 0:0 + 1], src=m_acc[0:128, r:r + 1])
                log_s = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=log_s, op=nl.log, data=s_lse[0:128, r:r + 1])
                nisa.tensor_tensor(dst=log_s, data1=log_s, data2=m_acc[0:128, r:r + 1], op=nl.add)
                nisa.dma_copy(dst=out_lse[g_off + r * 128:g_off + r * 128 + 128, 0:0 + 1], src=log_s)
                log_sw = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=log_sw, op=nl.log, data=s_w[0:128, r:r + 1])
                nisa.tensor_tensor(dst=log_sw, data1=log_sw, data2=m_acc[0:128, r:r + 1], op=nl.add)
                nisa.dma_copy(dst=out_lse_w[g_off + r * 128:g_off + r * 128 + 128, 0:0 + 1], src=log_sw)
                inv_sw = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.reciprocal(dst=inv_sw, data=s_w[0:128, r:r + 1])
                for j in nl.affine_range(n_d512):
                    wb = nl.ndarray((128, 512), dtype=nl.bfloat16 if _WB else nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=wb, data=w_acc[0:128, r, j, 0:512], op0=nl.multiply, operand0=inv_sw)
                    nisa.dma_copy(dst=out_wbar[g_off + r * 128:g_off + r * 128 + 128, j * 512:j * 512 + 512], src=wb)
                nisa.dma_copy(dst=out_topv[g_off + r * 128:g_off + r * 128 + 128, 0:0 + n_top], src=top_v[0:128, r, 0:n_top])
                nisa.dma_copy(dst=out_topi[g_off + r * 128:g_off + r * 128 + 128, 0:0 + n_top], src=top_i[0:128, r, 0:n_top])

        return out_m, out_lse, out_lse_w, out_wbar, out_topv, out_topi

    @nki_serial.serial      # паралельні потоки run_jobs: трасування NKI — глобальний стан (nki_serial)
    @nki.jit
    def nki_local_attn_fwd_2p(q_eff, k_pad, v_pad, H: int, T: int, window: int):
        """TNS=3: та сама локальна увага FWD (повний f32 softmax і P·V), але у два проходи по блоках ключів групи:
        1) лише рядкові максимуми m (та сама range_select-редукція, що в nki_local_attn_fwd_all);
        2) s^T = K·Q^T − m (зсув додається на PE множенням на рядок одиниць), e^T = exp(s^T) одразу з PSUM, P·V і
           l = Σ e накопичуються в PSUM (V доповнено стовпцем одиниць) — без перемасштабувань і без транспонувань e.
        Блоки ключів, що цілком припадають на ліве доповнення (початок послідовності), пропускаються (їх внесок 0).
        Виходи ті самі: o_bf16, o_f32, m, 1/l."""
        if _LI:
            HT, hd = H * T, q_eff.shape[1] // H
        else:
            HT, hd = q_eff.shape
        T_pad = T + window
        n_prgs = nl.num_programs(0)
        prg_id = nl.program_id(0)
        H_loc = H // n_prgs
        h_off = prg_id * H_loc

        BK = 512
        R = BK // 128
        nb_k = BK // 128
        n_d128 = hd // 128
        n_w_blks = window // BK + 1
        _F8_2C = bool(_F8_2C_ON and hd == 256)
        hd1 = (hd + 16) if _F8_2C else (hd + 1)
        _MPM_2C = nisa.matmul_perf_mode
        _qkv_dt = nl.float8_e5m2 if _F8_2C else nl.bfloat16
        _v_dt = nl.float8_e5m2 if _F8_2C else (nl.bfloat16 if _ABF else nl.float32)

        if _LI:
            o_bf16 = nl.ndarray((T, H * hd), dtype=nl.bfloat16, buffer=nl.shared_hbm)
            o_f32 = nl.ndarray((T, H * hd), dtype=nl.float32, buffer=nl.shared_hbm)
        else:
            o_bf16 = nl.ndarray((HT, hd), dtype=nl.bfloat16, buffer=nl.shared_hbm)
            o_f32 = nl.ndarray((HT, hd), dtype=nl.float32, buffer=nl.shared_hbm)
        m_out = nl.ndarray((HT, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        inv_l_out = nl.ndarray((HT, 1), dtype=nl.float32, buffer=nl.shared_hbm)

        row_iota = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.iota(dst=row_iota, pattern=[[1, 1]], offset=0, channel_multiplier=1)
        ones_row = nl.ndarray((1, 128), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=ones_row, value=1.0)

        for _lh in nl.sequential_range(H_loc):
            h_idx = h_off + _lh
            q_head = h_idx * T
            k_head = h_idx * T_pad

            for _gi in nl.sequential_range(T // BK):
                g_off = _gi * BK
                q_idx = q_head + g_off
                k_idx = k_head + g_off
                # блок dk має хоч один справжній ключ, якщо window − g_off − dk·BK < BK
                blocks = [dk for dk in range(n_w_blks) if window - g_off - dk * BK < BK]

                Q_T = nl.ndarray((128, n_d128, BK), dtype=nl.bfloat16, buffer=nl.sbuf)
                for r in nl.affine_range(R):
                    q_row = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                    if _LI:
                        nisa.dma_copy(dst=q_row, src=q_eff[g_off + r * 128:g_off + r * 128 + 128, h_idx * hd:(h_idx + 1) * hd])
                    else:
                        nisa.dma_copy(dst=q_row, src=q_eff[q_idx + r * 128:q_idx + r * 128 + 128, 0:hd])
                    for dt in nl.affine_range(n_d128):
                        if _CX:      # TNX=1: транспонування bf16 DMA-рушієм (побітово), PE вільний для множень
                            nisa.dma_transpose(dst=Q_T[0:128, dt, r * 128:(r + 1) * 128], src=q_row[0:128, dt * 128:(dt + 1) * 128])
                        else:
                            tp = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                            nisa.nc_transpose(dst=tp, data=q_row[0:128, dt * 128:(dt + 1) * 128])
                            nisa.tensor_copy(dst=Q_T[0:128, dt, r * 128:(r + 1) * 128], src=tp, **_ACT)

                K_T_all = nl.ndarray((128, n_w_blks, n_d128, BK), dtype=nl.bfloat16, buffer=nl.sbuf)
                V_all = nl.ndarray((128, n_w_blks, nb_k, hd1), dtype=nl.bfloat16 if _ABF else nl.float32, buffer=nl.sbuf)
                for dk in blocks:
                    for kb in nl.affine_range(nb_k):
                        k0 = k_idx + dk * BK + kb * 128
                        k_row = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                        if _LI:      # позиція ключа t0 = g_off + dk·BK + kb·128 − window; t < 0 — нулі (як доповнення)
                            t0 = g_off + dk * BK + kb * 128 - window
                            if t0 < 0:
                                nisa.memset(dst=k_row, value=0.0)
                            if t0 + 128 > 0:
                                j0 = max(0, -t0)
                                nisa.dma_copy(dst=k_row[j0:128, 0:hd], src=k_pad[t0 + j0:t0 + 128, h_idx * hd:(h_idx + 1) * hd])
                        else:
                            nisa.dma_copy(dst=k_row, src=k_pad[k0:k0 + 128, :])
                        for dt in nl.affine_range(n_d128):
                            if _CX:      # TNX=1: транспонування bf16 DMA-рушієм (побітово), PE вільний для множень
                                nisa.dma_transpose(dst=K_T_all[0:128, dk, dt, kb * 128:(kb + 1) * 128], src=k_row[0:128, dt * 128:(dt + 1) * 128])
                            else:
                                tp = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                                nisa.nc_transpose(dst=tp, data=k_row[0:128, dt * 128:(dt + 1) * 128])
                                nisa.tensor_copy(dst=K_T_all[0:128, dk, dt, kb * 128:(kb + 1) * 128], src=tp, **_ACT)
                        if _LI:
                            v_bf = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                            if t0 < 0:
                                nisa.memset(dst=v_bf, value=0.0)
                            if t0 + 128 > 0:
                                nisa.dma_copy(dst=v_bf[j0:128, 0:hd], src=v_pad[t0 + j0:t0 + 128, h_idx * hd:(h_idx + 1) * hd])
                            nisa.tensor_copy(dst=V_all[0:128, dk, kb, 0:hd], src=v_bf)
                        elif _ABF:
                            nisa.dma_copy(dst=V_all[0:128, dk, kb, 0:hd], src=v_pad[k0:k0 + 128, :])
                        else:
                            v_bf = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                            nisa.dma_copy(dst=v_bf, src=v_pad[k0:k0 + 128, :])
                            nisa.tensor_copy(dst=V_all[0:128, dk, kb, 0:hd], src=v_bf)
                        nisa.memset(dst=V_all[0:128, dk, kb, hd:hd1], value=1.0)     # стовпець одиниць: l = Σ e

                # ---- прохід 1: рядкові максимуми (ті самі межі, що в nki_local_attn_fwd_all)
                mc_all = nl.ndarray((128, R, n_w_blks), dtype=nl.float32, buffer=nl.sbuf)
                for dk in blocks:
                    for r in (range(R) if _ES else nl.affine_range(R)):
                        # TNE: підблоки ключів x = dk·nb_k + kb, для яких 0 ≤ x − r ≤ window/128 (інакше маска цілком)
                        c0, c1 = 0, BK
                        if _ES:
                            kb_lo = max(0, r - dk * nb_k)
                            kb_hi = min(nb_k, r + window // 128 - dk * nb_k + 1)
                            c0, c1 = kb_lo * 128, kb_hi * 128
                        s_p = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.psum)
                        for dt in nl.affine_range(n_d128):
                            nisa.nc_matmul(dst=s_p[0:128, c0:c1], stationary=Q_T[0:128, dt, r * 128:(r + 1) * 128],
                                           moving=K_T_all[0:128, dk, dt, c0:c1])
                        b0 = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_scalar(dst=b0, data=row_iota, op0=nl.add, operand0=float(r * 128 - dk * BK - c0),
                                           op1=nl.maximum, operand1=float(window - 1 - g_off - dk * BK - c0))
                        b1 = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_scalar(dst=b1, data=row_iota, op0=nl.add, operand0=float(r * 128 + window - dk * BK - c0))
                        s_s = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.range_select(dst=s_s[0:128, c0:c1], on_true_tile=s_p[0:128, c0:c1],
                                          comp_op0=nl.greater, comp_op1=nl.less_equal,
                                          bound0=b0, bound1=b1,
                                          reduce_res=mc_all[0:128, r, dk:dk + 1], reduce_op=nl.maximum,
                                          range_start=0, on_false_value=-3.4028235e+38)
                m_r = nl.ndarray((128, R), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_reduce(dst=m_r, op=nl.maximum, data=mc_all[0:128, 0:R, blocks[0]:n_w_blks], axis=2)
                negm_row = nl.ndarray((1, BK), dtype=nl.float32, buffer=nl.sbuf)
                for r in nl.affine_range(R):
                    tpm = nl.ndarray((1, 128), dtype=nl.float32, buffer=nl.psum)
                    nisa.nc_transpose(dst=tpm, data=m_r[0:128, r:r + 1])
                    nisa.tensor_scalar(dst=negm_row[0:1, r * 128:(r + 1) * 128], data=tpm, op0=nl.multiply, operand0=-1.0)

                # ---- прохід 2: e^T = exp(K·Q^T − m) з PSUM; P·V і l = Σ e — накопичення в PSUM
                o_ps = [nl.ndarray((128, hd1), dtype=nl.float32, buffer=nl.psum) for _ in range(R)]
                for dk in blocks:
                    for kb in range(nb_k):
                        thr = window - g_off - dk * BK - kb * 128        # ключ рядка j справжній, якщо j ≥ thr
                        if thr >= 128:
                            continue                                     # цілком ліве доповнення: внесок 0
                        x_kb = dk * nb_k + kb
                        r_lo, r_hi = 0, R
                        if _ES:      # TNE: плитки запитів r з 0 ≤ x − r ≤ window/128
                            r_lo, r_hi = max(0, x_kb - window // 128), min(R, x_kb + 1)
                        q0, q1 = r_lo * 128, r_hi * 128
                        st_p = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.psum)
                        for dt in nl.affine_range(n_d128):
                            nisa.nc_matmul(dst=st_p[0:128, q0:q1], stationary=K_T_all[0:128, dk, dt, kb * 128:(kb + 1) * 128],
                                           moving=Q_T[0:128, dt, q0:q1])
                        nisa.nc_matmul(dst=st_p[0:128, q0:q1], stationary=ones_row[0:1, 0:128], moving=negm_row[0:1, q0:q1])
                        e_T = nl.ndarray((128, BK), dtype=nl.bfloat16 if _ABF else nl.float32, buffer=nl.sbuf)
                        if dk == 0 or dk == n_w_blks - 1 or thr > 0:
                            # запит qi дійсний для ключа kj = kb·128 + j, якщо dk·BK + kj − window ≤ qi ≤ dk·BK + kj − 1
                            b0 = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                            nisa.tensor_scalar(dst=b0, data=row_iota, op0=nl.add,
                                               operand0=float(dk * BK + kb * 128 - window - 1 - q0))
                            b1 = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                            if thr > 0:
                                mk = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                                nisa.tensor_scalar(dst=mk, data=row_iota, op0=nl.greater_equal, operand0=float(thr))
                                # b1 = (iota + dk·BK + kb·128) · mk − 1  (рядки доповнення: b1 = −1 → нічого)
                                nisa.tensor_scalar(dst=b1, data=row_iota, op0=nl.add, operand0=float(dk * BK + kb * 128))
                                nisa.tensor_tensor(dst=b1, data1=b1, data2=mk, op=nl.multiply)
                                nisa.tensor_scalar(dst=b1, data=b1, op0=nl.subtract, operand0=1.0 + q0)
                            else:
                                nisa.tensor_scalar(dst=b1, data=row_iota, op0=nl.add, operand0=float(dk * BK + kb * 128 - 1 - q0))
                            s_m = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
                            nisa.range_select(dst=s_m[0:128, q0:q1], on_true_tile=st_p[0:128, q0:q1],
                                              comp_op0=nl.greater, comp_op1=nl.less_equal,
                                              bound0=b0, bound1=b1,
                                              range_start=0, on_false_value=-3.4028235e+38)
                            nisa.activation(dst=e_T[0:128, q0:q1], op=nl.exp, data=s_m[0:128, q0:q1])
                        else:
                            nisa.activation(dst=e_T[0:128, q0:q1], op=nl.exp, data=st_p[0:128, q0:q1])
                        for r in (range(r_lo, r_hi) if _ES else nl.affine_range(R)):
                            nisa.nc_matmul(dst=o_ps[r], stationary=e_T[0:128, r * 128:(r + 1) * 128],
                                           moving=V_all[0:128, dk, kb, 0:hd1])

                for r in nl.affine_range(R):
                    inv_l = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.reciprocal(dst=inv_l, data=o_ps[r][0:128, hd:hd + 1])
                    of = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=of, data=o_ps[r][0:128, 0:hd], op0=nl.multiply, operand0=inv_l)
                    ob = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=ob, src=of, **_ACT)
                    if _LI:
                        _r0 = g_off + r * 128
                        nisa.dma_copy(dst=o_f32[_r0:_r0 + 128, h_idx * hd:(h_idx + 1) * hd], src=of)
                        nisa.dma_copy(dst=o_bf16[_r0:_r0 + 128, h_idx * hd:(h_idx + 1) * hd], src=ob)
                    else:
                        nisa.dma_copy(dst=o_f32[q_idx + r * 128:q_idx + r * 128 + 128, 0:hd], src=of)
                        nisa.dma_copy(dst=o_bf16[q_idx + r * 128:q_idx + r * 128 + 128, 0:hd], src=ob)
                    nisa.dma_copy(dst=m_out[q_idx + r * 128:q_idx + r * 128 + 128, 0:1], src=m_r[0:128, r:r + 1])
                    nisa.dma_copy(dst=inv_l_out[q_idx + r * 128:q_idx + r * 128 + 128, 0:1], src=inv_l)

        return o_bf16, o_f32, m_out, inv_l_out

    _F8 = os.environ.get("TN8", "0") == "1"      # TN8=1: w̄ рідкісної CE — fp8 double_row (точність!)
    _F8W = float(os.environ.get("TN8_WS", "64"))   # масштаб W перед fp8 (степінь 2; |W|·масштаб < 240)
    _F8E = 128.0                                    # масштаб e ∈ (0, 1] перед fp8
    _CG = int(os.environ.get("TNC", "1"))       # TNC>1: рідкісна CE групами по TNC блоків словника (одне перемасштабування на групу)
    _CR = int(os.environ.get("TNR", "0"))       # TNC>1: рядкових плиток у групі (0 — як було: 6/5/4/2/1)

    @nki_serial.serial      # паралельні потоки run_jobs: трасування NKI — глобальний стан (nki_serial)
    @nki.jit
    def nki_ce_onepass_tg(h, W, WT, b):
        """TNC>1: той самий потоковий Flash-CE (WT = W.T заздалегідь), але онлайн-softmax іде групами по G блоків
        словника (512·G стовпців): один максимум, одне перемасштабування w_acc/s_lse/s_w на групу, а внесок
        ecb·W усієї групи накопичується в PSUM (f32) — та сама математика (точний максимум групи), у G разів менше
        поелементних f32-операцій над w_acc і коротший ланцюг залежностей m→a_old→w_acc."""
        N, D = h.shape
        V, _ = W.shape
        n_prgs = nl.num_programs(0)
        prg_id = nl.program_id(0)
        N_loc = N // n_prgs
        n_off = prg_id * N_loc

        BV = 512
        G = _CG
        n_d128 = D // 128
        n_d512 = D // 512
        GB = G * BV
        n_g = V // GB
        n_left = (V - n_g * GB) // BV
        rem_v = V - n_g * GB - n_left * BV

        n_r_tot = N_loc // 128
        R = 1
        for cand_r in ((_CR,) if _CR > 0 else (6, 5, 4, 2, 1)):
            if n_r_tot % cand_r == 0:
                R = cand_r
                break

        out_lse = nl.ndarray((N, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        out_wbar = nl.ndarray((N, D), dtype=nl.float32, buffer=nl.shared_hbm)

        for _gi in nl.sequential_range(N_loc // (R * 128)):
            g_off = n_off + _gi * (R * 128)
            h_T = nl.ndarray((128, R, n_d128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
            for r in nl.affine_range(R):
                h_row = nl.ndarray((128, D), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=h_row, src=h[g_off + r * 128:g_off + r * 128 + 128, 0:0 + D])
                for dt in nl.affine_range(n_d128):
                    if _CX:      # TNX=1: транспонування bf16 DMA-рушієм (побітово), PE вільний для множень
                        nisa.dma_transpose(dst=h_T[0:128, r, dt, 0:128], src=h_row[0:128, dt * 128:(dt + 1) * 128])
                    else:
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

            def blk(v_off, widths):
                tot = sum(widths)
                nkv = tot // 128
                W_s = nl.ndarray((128, nkv, D), dtype=nl.bfloat16, buffer=nl.sbuf)
                W_T = nl.ndarray((128, n_d128, tot), dtype=nl.bfloat16, buffer=nl.sbuf)
                for kv in nl.affine_range(nkv):
                    nisa.dma_copy(dst=W_s[0:128, kv, 0:D],
                                  src=W[v_off + kv * 128:v_off + kv * 128 + 128, 0:0 + D])
                if _F8:
                    W_s8 = nl.ndarray((128, nkv, D), dtype=nl.float8_e4m3, buffer=nl.sbuf)
                    for kv in nl.affine_range(nkv):
                        nisa.tensor_scalar(dst=W_s8[0:128, kv, 0:D], data=W_s[0:128, kv, 0:D], op0=nl.multiply,
                                           operand0=_F8W)
                for dt in nl.affine_range(n_d128):
                    nisa.dma_copy(dst=W_T[0:128, dt, 0:tot], src=WT[dt * 128:(dt + 1) * 128, v_off:v_off + tot])
                b_q = nl.ndarray((32, tot), dtype=nl.float32, buffer=nl.sbuf)
                nisa.memset(dst=b_q, value=0.0)
                nisa.dma_copy(dst=b_q[0:1, 0:tot], src=b[0:1, v_off:v_off + tot])
                b_tile = nl.ndarray((128, tot), dtype=nl.float32, buffer=nl.sbuf)
                for q in nl.affine_range(4):
                    nisa.nc_stream_shuffle(dst=b_tile[q * 32:(q + 1) * 32, 0:tot], src=b_q, shuffle_mask=[0] * 32)

                for r in nl.affine_range(R):
                    lo_s = nl.ndarray((128, tot), dtype=nl.float32, buffer=nl.sbuf)
                    c0 = 0
                    for wdt in widths:
                        lo_p = nl.ndarray((128, wdt), dtype=nl.float32, buffer=nl.psum)
                        for dt in nl.affine_range(n_d128):
                            nisa.nc_matmul(dst=lo_p, stationary=h_T[0:128, r, dt, 0:128],
                                           moving=W_T[0:128, dt, c0:c0 + wdt])
                        nisa.tensor_tensor(dst=lo_s[0:128, c0:c0 + wdt], data1=lo_p, data2=b_tile[0:128, c0:c0 + wdt],
                                           op=nl.add)
                        c0 += wdt

                    mc = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_reduce(dst=mc, op=nl.maximum, data=lo_s, axis=1, keepdims=True)
                    m_new = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=m_new, data1=m_acc[0:128, r:r + 1], data2=mc, op=nl.maximum)
                    neg_m_new = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=neg_m_new, data=m_new, op0=nl.multiply, operand0=-1.0)
                    a_old = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation(dst=a_old, op=nl.exp, data=m_acc[0:128, r:r + 1], bias=neg_m_new)
                    nisa.tensor_copy(dst=m_acc[0:128, r:r + 1], src=m_new)

                    ec = nl.ndarray((128, tot), dtype=nl.float32, buffer=nl.sbuf)
                    sc_f32 = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation_reduce(dst=ec, op=nl.exp, data=lo_s, bias=neg_m_new,
                                           reduce_op=nl.add, reduce_res=sc_f32)
                    ecb = nl.ndarray((128, tot), dtype=nl.bfloat16, buffer=nl.sbuf)
                    sc_b = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    if _F8:      # e8 = fp8(e·128); s_w — сума саме цих e8; bf16-копія точна (fp8 ⊂ bf16) — для транспонування
                        e8r = nl.ndarray((128, tot), dtype=nl.float8_e4m3, buffer=nl.sbuf)
                        nisa.tensor_scalar(dst=e8r, data=ec, op0=nl.multiply, operand0=_F8E)
                        nisa.tensor_reduce(dst=sc_b, op=nl.add, data=e8r, axis=1, keepdims=True)
                        nisa.tensor_copy(dst=ecb, src=e8r)
                    else:
                        nisa.tensor_copy(dst=ecb, src=ec)
                        nisa.tensor_reduce(dst=sc_b, op=nl.add, data=ecb, axis=1, keepdims=True)

                    nisa.tensor_scalar(dst=s_lse[0:128, r:r + 1], data=s_lse[0:128, r:r + 1],
                                       op0=nl.multiply, operand0=a_old, op1=nl.add, operand1=sc_f32)
                    nisa.tensor_scalar(dst=s_w[0:128, r:r + 1], data=s_w[0:128, r:r + 1],
                                       op0=nl.multiply, operand0=a_old, op1=nl.add, operand1=sc_b)

                    ecb_T = nl.ndarray((128, nkv, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                    for kv in nl.affine_range(nkv):
                        if _CX:
                            nisa.dma_transpose(dst=ecb_T[0:128, kv, 0:128], src=ecb[0:128, kv * 128:(kv + 1) * 128])
                        else:
                            if _CX:      # TNX=1: транспонування bf16 DMA-рушієм (побітово), PE вільний для множень
                                nisa.dma_transpose(dst=ecb_T[0:128, kv, 0:128], src=ecb[0:128, kv * 128:(kv + 1) * 128])
                            else:
                                tp = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                                nisa.nc_transpose(dst=tp, data=ecb[0:128, kv * 128:(kv + 1) * 128])
                                nisa.tensor_copy(dst=ecb_T[0:128, kv, 0:128], src=tp, **_ACT)
                    if _F8:
                        e8T = nl.ndarray((128, nkv, 128), dtype=nl.float8_e4m3, buffer=nl.sbuf)
                        nisa.tensor_copy(dst=e8T, src=ecb_T)
                    for j in nl.affine_range(n_d512):
                        wc_p = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.psum)
                        if _F8:
                            for kp in nl.affine_range(nkv // 2):
                                nisa.nc_matmul(dst=wc_p, stationary=e8T[0:128, 2 * kp:2 * kp + 2, 0:128],
                                               moving=W_s8[0:128, 2 * kp:2 * kp + 2, j * 512:(j + 1) * 512],
                                               perf_mode=nisa.matmul_perf_mode.double_row)
                        for kv in (nl.affine_range(nkv) if not _F8 else ()):
                            nisa.nc_matmul(dst=wc_p, stationary=ecb_T[0:128, kv, 0:128],
                                           moving=W_s[0:128, kv, j * 512:(j + 1) * 512])
                        nisa.scalar_tensor_tensor(dst=w_acc[0:128, r, j, 0:512], data=w_acc[0:128, r, j, 0:512],
                                                  op0=nl.multiply, operand0=a_old, op1=nl.add, operand1=wc_p)

            for _vi in nl.sequential_range(n_g):
                blk(_vi * GB, [BV] * G)
            for k in range(n_left):
                blk(n_g * GB + k * BV, [BV])
            if rem_v > 0:
                blk(n_g * GB + n_left * BV, [rem_v])

            for r in nl.affine_range(R):
                log_s = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=log_s, op=nl.log, data=s_lse[0:128, r:r + 1])
                nisa.tensor_tensor(dst=log_s, data1=log_s, data2=m_acc[0:128, r:r + 1], op=nl.add)
                nisa.dma_copy(dst=out_lse[g_off + r * 128:g_off + r * 128 + 128, 0:0 + 1], src=log_s)
                inv_sw = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.reciprocal(dst=inv_sw, data=s_w[0:128, r:r + 1])
                if _F8:
                    nisa.tensor_scalar(dst=inv_sw, data=inv_sw, op0=nl.multiply, operand0=1.0 / _F8W)
                for j in nl.affine_range(n_d512):
                    wb = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=wb, data=w_acc[0:128, r, j, 0:512], op0=nl.multiply, operand0=inv_sw)
                    nisa.dma_copy(dst=out_wbar[g_off + r * 128:g_off + r * 128 + 128, j * 512:j * 512 + 512], src=wb)

        return out_lse, out_wbar

    @nki_serial.serial
    @nki.jit
    def nki_ce_top_bwd(Wb, wr_b, w_bar, yc, isr, gl, gy, ti, gtv):
        """TNK=1: dh короткої CE назад тими самими f32-кроками, що XLA (dh = gl·w̄; += gy·W_y; += gtv_j·W[ti_j]),
        рядки W — непрямим DMA цілими рядками (замість XLA-вибірок дрібними дескрипторами). Wy для рідкісних — wr:
        gy·isr і gy·(1−isr) точні (isr ∈ {0, 1}), зайвий доданок — точний нуль. Вихід bf16."""
        N, D = w_bar.shape
        kk = ti.shape[1]
        n_prgs = nl.num_programs(0)
        prg_id = nl.program_id(0)
        N_loc = N // n_prgs
        n_off = prg_id * N_loc
        dh_out = nl.ndarray((N, D), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        wr_s = nl.ndarray((128, D), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=wr_s, src=wr_b[0:128, 0:D])
        for _t in nl.sequential_range(N_loc // 128):
            r0 = n_off + _t * 128
            yi = nl.ndarray((128, 1), dtype=nl.int32, buffer=nl.sbuf)
            nisa.dma_copy(dst=yi, src=yc[r0:r0 + 128, 0:1])
            tii = nl.ndarray((128, kk), dtype=nl.int32, buffer=nl.sbuf)
            nisa.dma_copy(dst=tii, src=ti[r0:r0 + 128, 0:kk])
            sc = nl.ndarray((128, 3 + kk), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=sc[0:128, 0:1], src=gl[r0:r0 + 128, 0:1])
            nisa.dma_copy(dst=sc[0:128, 1:2], src=gy[r0:r0 + 128, 0:1])
            nisa.dma_copy(dst=sc[0:128, 2:3], src=isr[r0:r0 + 128, 0:1])
            nisa.dma_copy(dst=sc[0:128, 3:3 + kk], src=gtv[r0:r0 + 128, 0:kk])
            gyr = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
            gys = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=gyr, data1=sc[0:128, 1:2], data2=sc[0:128, 2:3], op=nl.multiply)
            nisa.tensor_tensor(dst=gys, data1=sc[0:128, 1:2], data2=gyr, op=nl.subtract)
            wb = nl.ndarray((128, D), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=wb, src=w_bar[r0:r0 + 128, 0:D])
            dh = nl.ndarray((128, D), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=dh, data=wb, op0=nl.multiply, operand0=sc[0:128, 0:1])
            wy = nl.ndarray((128, D), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.dma_copy(dst=wy, src=Wb.ap(pattern=[[D, 128], [1, D]], offset=0, vector_offset=yi, indirect_dim=0))
            nisa.scalar_tensor_tensor(dst=dh, data=wy, op0=nl.multiply, operand0=gys, op1=nl.add, operand1=dh)
            nisa.scalar_tensor_tensor(dst=dh, data=wr_s, op0=nl.multiply, operand0=gyr, op1=nl.add, operand1=dh)
            for j in range(kk):
                wj = nl.ndarray((128, D), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=wj, src=Wb.ap(pattern=[[D, 128], [1, D]], offset=0, vector_offset=tii[0:128, j:j + 1],
                                                indirect_dim=0))
                nisa.scalar_tensor_tensor(dst=dh, data=wj, op0=nl.multiply, operand0=sc[0:128, 3 + j:4 + j],
                                          op1=nl.add, operand1=dh)
            dhb = nl.ndarray((128, D), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=dhb, src=dh)
            nisa.dma_copy(dst=dh_out[r0:r0 + 128, 0:D], src=dhb)
        return dh_out

    @nki_serial.serial
    @nki.jit
    def nki_lin_bwd_dx(g, W):
        """TNQ=1: dx = g @ W (g (N, J) bf16, W (J, D) bf16) з f32-накопиченням у PSUM по J-плитках 128 по порядку;
        g^T — DMA-транспонуваннями, W — тайлами (j128, 512), кожен тайл — для 4 плиток рядків. Вихід f32."""
        N, J = g.shape
        _, D = W.shape
        n_prgs = nl.num_programs(0)
        prg_id = nl.program_id(0)
        N_loc = N // n_prgs
        n_off = prg_id * N_loc
        RG = 4
        nj = J // 128
        nd = D // 512
        out = nl.ndarray((N, D), dtype=nl.float32, buffer=nl.shared_hbm)
        for _g in nl.sequential_range(N_loc // (RG * 128)):
            r0 = n_off + _g * RG * 128
            GT = nl.ndarray((128, nj, RG * 128), dtype=nl.bfloat16, buffer=nl.sbuf)
            for r in nl.affine_range(RG):
                g_row = nl.ndarray((128, J), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=g_row, src=g[r0 + r * 128:r0 + r * 128 + 128, 0:J])
                for j in nl.affine_range(nj):
                    nisa.dma_transpose(dst=GT[0:128, j, r * 128:(r + 1) * 128], src=g_row[0:128, j * 128:(j + 1) * 128])
            for c in nl.affine_range(nd):
                ps = [nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.psum) for _ in range(RG)]
                for j in range(nj):
                    wt = nl.ndarray((128, 512), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.dma_copy(dst=wt, src=W[j * 128:(j + 1) * 128, c * 512:(c + 1) * 512])
                    for r in range(RG):
                        nisa.nc_matmul(dst=ps[r], stationary=GT[0:128, j, r * 128:(r + 1) * 128], moving=wt)
                for r in range(RG):
                    o_s = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=o_s, src=ps[r])
                    nisa.dma_copy(dst=out[r0 + r * 128:r0 + r * 128 + 128, c * 512:(c + 1) * 512], src=o_s)
        return out

    @nki_serial.serial
    @nki.jit
    def nki_rope_rows(x, cs):
        """TNR=1: RoPE (половинки вимірів) у розкладці (T, H·hd): y1 = x1·c − x2·s, y2 = x1·s + x2·c у f32 → bf16,
        ті самі окремі f32-операції, що prims.rope_half. cs (T, hd) f32 = [cos | sin]."""
        N, HD = x.shape
        hd2 = cs.shape[1] // 2
        hd = 2 * hd2
        Hh = HD // hd
        n_prgs = nl.num_programs(0)
        prg_id = nl.program_id(0)
        N_loc = N // n_prgs
        n_off = prg_id * N_loc
        out = nl.ndarray((N, HD), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        for _t in nl.sequential_range(N_loc // 128):
            r0 = n_off + _t * 128
            xb = nl.ndarray((128, HD), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.dma_copy(dst=xb, src=x[r0:r0 + 128, 0:HD])
            c_s = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=c_s, src=cs[r0:r0 + 128, 0:hd])
            yb = nl.ndarray((128, HD), dtype=nl.bfloat16, buffer=nl.sbuf)
            for h in nl.affine_range(Hh):
                x1 = nl.ndarray((128, hd2), dtype=nl.float32, buffer=nl.sbuf)
                x2 = nl.ndarray((128, hd2), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=x1, src=xb[0:128, h * hd:h * hd + hd2])
                nisa.tensor_copy(dst=x2, src=xb[0:128, h * hd + hd2:(h + 1) * hd], **_ACT)
                a = nl.ndarray((128, hd2), dtype=nl.float32, buffer=nl.sbuf)
                b = nl.ndarray((128, hd2), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=a, data1=x1, data2=c_s[0:128, 0:hd2], op=nl.multiply)
                nisa.tensor_tensor(dst=b, data1=x2, data2=c_s[0:128, hd2:hd], op=nl.multiply)
                nisa.tensor_tensor(dst=yb[0:128, h * hd:h * hd + hd2], data1=a, data2=b, op=nl.subtract)
                a2 = nl.ndarray((128, hd2), dtype=nl.float32, buffer=nl.sbuf)
                b2 = nl.ndarray((128, hd2), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=a2, data1=x1, data2=c_s[0:128, hd2:hd], op=nl.multiply)
                nisa.tensor_tensor(dst=b2, data1=x2, data2=c_s[0:128, 0:hd2], op=nl.multiply)
                nisa.tensor_tensor(dst=yb[0:128, h * hd + hd2:(h + 1) * hd], data1=a2, data2=b2, op=nl.add)
            nisa.dma_copy(dst=out[r0:r0 + 128, 0:HD], src=yb)
        return out

    @nki_serial.serial
    @nki.jit
    def nki_take_i32(tab, idx):
        """TNY=1: out[i] = tab[idx[i]] (int32) непрямим DMA — замість XLA-вибірки one-hot матмулами по таблиці V."""
        N = idx.shape[0]
        n_prgs = nl.num_programs(0)
        prg_id = nl.program_id(0)
        N_loc = N // n_prgs
        n_off = prg_id * N_loc
        out = nl.ndarray((N, 1), dtype=nl.int32, buffer=nl.shared_hbm)
        for _t in nl.sequential_range(N_loc // 128):
            r0 = n_off + _t * 128
            ii = nl.ndarray((128, 1), dtype=nl.int32, buffer=nl.sbuf)
            nisa.dma_copy(dst=ii, src=idx[r0:r0 + 128, 0:1])
            vv = nl.ndarray((128, 1), dtype=nl.int32, buffer=nl.sbuf)
            nisa.dma_copy(dst=vv, src=tab.ap(pattern=[[1, 128], [1, 1]], offset=0, vector_offset=ii, indirect_dim=0))
            nisa.dma_copy(dst=out[r0:r0 + 128, 0:1], src=vv)
        return out

    @nki_serial.serial      # паралельні потоки run_jobs: трасування NKI — глобальний стан (nki_serial)
    @nki.jit
    def nki_short_ce_top8_ty(h, W, WT, ys):
        """(WT = W.T заздалегідь, без транспонувань W на PE) LNC=2 однопрохідний Flash-CE + поблоковий f32 top-8 (max8 + nc_find_index8) для короткого словника."""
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
        out_wbar = nl.ndarray((N, D), dtype=nl.bfloat16 if _WB else nl.float32, buffer=nl.shared_hbm)
        out_topv = nl.ndarray((N, n_top), dtype=nl.float32, buffer=nl.shared_hbm)
        out_topi = nl.ndarray((N, n_top), dtype=nl.uint32, buffer=nl.shared_hbm)
        out_ly = nl.ndarray((N, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        iota_c = nl.ndarray((128, BV), dtype=nl.float32, buffer=nl.sbuf)
        nisa.iota(dst=iota_c, pattern=[[1, BV]], offset=0, channel_multiplier=0)

        for _gi in nl.sequential_range(N_loc // (R * 128)):
            g_off = n_off + _gi * (R * 128)
            h_T = nl.ndarray((128, R, n_d128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
            for r in nl.affine_range(R):
                h_row = nl.ndarray((128, D), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=h_row, src=h[g_off + r * 128:g_off + r * 128 + 128, 0:0 + D])
                for dt in nl.affine_range(n_d128):
                    if _CX:      # TNX=1: транспонування bf16 DMA-рушієм (побітово), PE вільний для множень
                        nisa.dma_transpose(dst=h_T[0:128, r, dt, 0:128], src=h_row[0:128, dt * 128:(dt + 1) * 128])
                    else:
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
            ly_acc = nl.ndarray((128, R), dtype=nl.float32, buffer=nl.sbuf)
            nisa.memset(dst=ly_acc, value=0.0)
            ys_t = nl.ndarray((128, R), dtype=nl.float32, buffer=nl.sbuf)
            for r in nl.affine_range(R):
                nisa.dma_copy(dst=ys_t[0:128, r:r + 1], src=ys[g_off + r * 128:g_off + r * 128 + 128, 0:1])

            for v in range(n_v):
                v_off = v * BV
                W_s = nl.ndarray((128, nb_v, D), dtype=nl.bfloat16, buffer=nl.sbuf)
                W_T = nl.ndarray((128, n_d128, BV), dtype=nl.bfloat16, buffer=nl.sbuf)
                for kv in nl.affine_range(nb_v):
                    nisa.dma_copy(dst=W_s[0:128, kv, 0:D],
                                  src=W[v_off + kv * 128:v_off + (kv + 1) * 128, 0:D])
                for dt in nl.affine_range(n_d128):
                    nisa.dma_copy(dst=W_T[0:128, dt, 0:BV], src=WT[dt * 128:(dt + 1) * 128, v_off:v_off + BV])

                for r in nl.affine_range(R):
                    lo_p = nl.ndarray((128, BV), dtype=nl.float32, buffer=nl.psum)
                    for dt in nl.affine_range(n_d128):
                        nisa.nc_matmul(dst=lo_p, stationary=h_T[0:128, r, dt, 0:128], moving=W_T[0:128, dt, 0:BV])
                    lo_s = nl.ndarray((128, BV), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=lo_s, src=lo_p)

                    # TNJ: логіт цілі з того самого lo (один збіг стовпця, решта — точні нулі)
                    eqm = nl.ndarray((128, BV), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=eqm, data=iota_c, op0=nl.add, operand0=float(v_off), op1=nl.equal,
                                       operand1=ys_t[0:128, r:r + 1])
                    lyp = nl.ndarray((128, BV), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=lyp, data1=lo_s, data2=eqm, op=nl.multiply)
                    lyc = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_reduce(dst=lyc, op=nl.add, data=lyp, axis=1, keepdims=True)
                    nisa.tensor_tensor(dst=ly_acc[0:128, r:r + 1], data1=ly_acc[0:128, r:r + 1], data2=lyc, op=nl.add)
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
                        if _CX:      # TNX=1: транспонування bf16 DMA-рушієм (побітово), PE вільний для множень
                            nisa.dma_transpose(dst=ecb_T[0:128, kv, 0:128], src=ecb[0:128, kv * 128:(kv + 1) * 128])
                        else:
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
                nisa.dma_copy(dst=out_m[g_off + r * 128:g_off + r * 128 + 128, 0:0 + 1], src=m_acc[0:128, r:r + 1])
                log_s = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=log_s, op=nl.log, data=s_lse[0:128, r:r + 1])
                nisa.tensor_tensor(dst=log_s, data1=log_s, data2=m_acc[0:128, r:r + 1], op=nl.add)
                nisa.dma_copy(dst=out_lse[g_off + r * 128:g_off + r * 128 + 128, 0:0 + 1], src=log_s)
                log_sw = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=log_sw, op=nl.log, data=s_w[0:128, r:r + 1])
                nisa.tensor_tensor(dst=log_sw, data1=log_sw, data2=m_acc[0:128, r:r + 1], op=nl.add)
                nisa.dma_copy(dst=out_lse_w[g_off + r * 128:g_off + r * 128 + 128, 0:0 + 1], src=log_sw)
                inv_sw = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.reciprocal(dst=inv_sw, data=s_w[0:128, r:r + 1])
                for j in nl.affine_range(n_d512):
                    wb = nl.ndarray((128, 512), dtype=nl.bfloat16 if _WB else nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=wb, data=w_acc[0:128, r, j, 0:512], op0=nl.multiply, operand0=inv_sw)
                    nisa.dma_copy(dst=out_wbar[g_off + r * 128:g_off + r * 128 + 128, j * 512:j * 512 + 512], src=wb)
                nisa.dma_copy(dst=out_topv[g_off + r * 128:g_off + r * 128 + 128, 0:0 + n_top], src=top_v[0:128, r, 0:n_top])
                nisa.dma_copy(dst=out_topi[g_off + r * 128:g_off + r * 128 + 128, 0:0 + n_top], src=top_i[0:128, r, 0:n_top])
                nisa.dma_copy(dst=out_ly[g_off + r * 128:g_off + r * 128 + 128, 0:1], src=ly_acc[0:128, r:r + 1])

        return out_m, out_lse, out_lse_w, out_wbar, out_topv, out_topi, out_ly

    @nki_serial.serial      # паралельні потоки run_jobs: трасування NKI — глобальний стан (nki_serial)
    @nki.jit
    def nki_local_attn_fwd_2c(q_eff, k_pad, v_pad, H: int, T: int, window: int):
        """TNS=3: та сама локальна увага FWD (повний f32 softmax і P·V), але у два проходи по блоках ключів групи:
        1) лише рядкові максимуми m (та сама range_select-редукція, що в nki_local_attn_fwd_all);
        2) s^T = K·Q^T − m (зсув додається на PE множенням на рядок одиниць), e^T = exp(s^T) одразу з PSUM, P·V і
           l = Σ e накопичуються в PSUM (V доповнено стовпцем одиниць) — без перемасштабувань і без транспонувань e.
        Блоки ключів, що цілком припадають на ліве доповнення (початок послідовності), пропускаються (їх внесок 0).
        Виходи ті самі: o_bf16, o_f32, m, 1/l."""
        if _LI:
            HT, hd = H * T, q_eff.shape[1] // H
        else:
            HT, hd = q_eff.shape
        T_pad = T + window
        n_prgs = nl.num_programs(0)
        prg_id = nl.program_id(0)
        H_loc = H // n_prgs
        h_off = prg_id * H_loc

        BK = 512
        R = BK // 128
        nb_k = BK // 128
        n_d128 = hd // 128
        n_w_blks = window // BK + 1
        _F8_2C = bool(_F8_2C_ON and hd == 256)
        hd1 = (hd + 16) if _F8_2C else (hd + 1)
        _MPM_2C = nisa.matmul_perf_mode
        _qkv_dt = nl.float8_e5m2 if _F8_2C else nl.bfloat16
        _v_dt = nl.float8_e5m2 if _F8_2C else (nl.bfloat16 if _ABF else nl.float32)

        if _LI:
            o_bf16 = nl.ndarray((T, H * hd), dtype=nl.bfloat16, buffer=nl.shared_hbm)
            o_f32 = nl.ndarray((T, H * hd), dtype=nl.float32, buffer=nl.shared_hbm)
        else:
            o_bf16 = nl.ndarray((HT, hd), dtype=nl.bfloat16, buffer=nl.shared_hbm)
            o_f32 = nl.ndarray((HT, hd), dtype=nl.float32, buffer=nl.shared_hbm)
        m_out = nl.ndarray((HT, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        inv_l_out = nl.ndarray((HT, 1), dtype=nl.float32, buffer=nl.shared_hbm)

        row_iota = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.iota(dst=row_iota, pattern=[[1, 1]], offset=0, channel_multiplier=1)
        ones_row = nl.ndarray((1, 128), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=ones_row, value=1.0)

        for _lh in nl.sequential_range(H_loc):
            h_idx = h_off + _lh
            q_head = h_idx * T
            k_head = h_idx * T_pad

            KTc, Vc = {}, {}      # TNF: блоки ключів/значень (вже транспоновані) — спільні для сусідніх груп запитів
            for _gi in range(T // BK):
                for _old in [x for x in KTc if x < _gi]:
                    KTc.pop(_old); Vc.pop(_old)
                g_off = _gi * BK
                q_idx = q_head + g_off
                k_idx = k_head + g_off
                # блок dk має хоч один справжній ключ, якщо window − g_off − dk·BK < BK
                blocks = [dk for dk in range(n_w_blks) if window - g_off - dk * BK < BK]

                Q_T = nl.ndarray((128, n_d128, BK), dtype=_qkv_dt, buffer=nl.sbuf)
                for r in nl.affine_range(R):
                    q_row = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                    if _LI:
                        nisa.dma_copy(dst=q_row, src=q_eff[g_off + r * 128:g_off + r * 128 + 128, h_idx * hd:(h_idx + 1) * hd])
                    else:
                        nisa.dma_copy(dst=q_row, src=q_eff[q_idx + r * 128:q_idx + r * 128 + 128, 0:hd])
                    for dt in nl.affine_range(n_d128):
                        if _CX and not _F8_2C:      # TNX=1: транспонування bf16 DMA-рушієм (побітово), PE вільний для множень
                            nisa.dma_transpose(dst=Q_T[0:128, dt, r * 128:(r + 1) * 128], src=q_row[0:128, dt * 128:(dt + 1) * 128])
                        else:
                            tp = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                            nisa.nc_transpose(dst=tp, data=q_row[0:128, dt * 128:(dt + 1) * 128])
                            nisa.tensor_copy(dst=Q_T[0:128, dt, r * 128:(r + 1) * 128], src=tp, **_ACT)

                for dk in blocks:
                    if _gi + dk in KTc:
                        continue
                    KTc[_gi + dk] = nl.ndarray((128, n_d128, BK), dtype=_qkv_dt, buffer=nl.sbuf)
                    Vc[_gi + dk] = nl.ndarray((128, nb_k, hd1), dtype=_v_dt, buffer=nl.sbuf)
                    for kb in nl.affine_range(nb_k):
                        k0 = k_idx + dk * BK + kb * 128
                        k_row = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                        if _LI:      # позиція ключа t0 = g_off + dk·BK + kb·128 − window; t < 0 — нулі (як доповнення)
                            t0 = g_off + dk * BK + kb * 128 - window
                            if t0 < 0:
                                nisa.memset(dst=k_row, value=0.0)
                            if t0 + 128 > 0:
                                j0 = max(0, -t0)
                                nisa.dma_copy(dst=k_row[j0:128, 0:hd], src=k_pad[t0 + j0:t0 + 128, h_idx * hd:(h_idx + 1) * hd])
                        else:
                            nisa.dma_copy(dst=k_row, src=k_pad[k0:k0 + 128, :])
                        for dt in nl.affine_range(n_d128):
                            if _CX and not _F8_2C:      # TNX=1: транспонування bf16 DMA-рушієм (побітово), PE вільний для множень
                                nisa.dma_transpose(dst=KTc[_gi + dk][0:128, dt, kb * 128:(kb + 1) * 128], src=k_row[0:128, dt * 128:(dt + 1) * 128])
                            else:
                                tp = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                                nisa.nc_transpose(dst=tp, data=k_row[0:128, dt * 128:(dt + 1) * 128])
                                nisa.tensor_copy(dst=KTc[_gi + dk][0:128, dt, kb * 128:(kb + 1) * 128], src=tp, **_ACT)
                        if _LI:
                            v_bf = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                            if t0 < 0:
                                nisa.memset(dst=v_bf, value=0.0)
                            if t0 + 128 > 0:
                                nisa.dma_copy(dst=v_bf[j0:128, 0:hd], src=v_pad[t0 + j0:t0 + 128, h_idx * hd:(h_idx + 1) * hd])
                            nisa.tensor_copy(dst=Vc[_gi + dk][0:128, kb, 0:hd], src=v_bf)
                        elif _ABF and not _F8_2C:
                            nisa.dma_copy(dst=Vc[_gi + dk][0:128, kb, 0:hd], src=v_pad[k0:k0 + 128, :])
                        else:
                            v_bf = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                            nisa.dma_copy(dst=v_bf, src=v_pad[k0:k0 + 128, :])
                            nisa.tensor_copy(dst=Vc[_gi + dk][0:128, kb, 0:hd], src=v_bf)
                        nisa.memset(dst=Vc[_gi + dk][0:128, kb, hd:hd1], value=1.0)     # стовпець одиниць: l = Σ e

                # ---- прохід 1: рядкові максимуми (ті самі межі, що в nki_local_attn_fwd_all)
                mc_all = nl.ndarray((128, R, n_w_blks), dtype=nl.float32, buffer=nl.sbuf)
                for dk in blocks:
                    for r in (range(R) if _ES else nl.affine_range(R)):
                        # TNE: підблоки ключів x = dk·nb_k + kb, для яких 0 ≤ x − r ≤ window/128 (інакше маска цілком)
                        c0, c1 = 0, BK
                        if _ES:
                            kb_lo = max(0, r - dk * nb_k)
                            kb_hi = min(nb_k, r + window // 128 - dk * nb_k + 1)
                            c0, c1 = kb_lo * 128, kb_hi * 128
                        s_p = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.psum)
                        if _F8_2C:
                            nisa.nc_matmul(dst=s_p[0:128, c0:c1], stationary=Q_T[0:128, 0:2, r * 128:(r + 1) * 128],
                                           moving=KTc[_gi + dk][0:128, 0:2, c0:c1], perf_mode=_MPM_2C.double_row)
                        else:
                            for dt in nl.affine_range(n_d128):
                                nisa.nc_matmul(dst=s_p[0:128, c0:c1], stationary=Q_T[0:128, dt, r * 128:(r + 1) * 128],
                                               moving=KTc[_gi + dk][0:128, dt, c0:c1])
                        b0 = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_scalar(dst=b0, data=row_iota, op0=nl.add, operand0=float(r * 128 - dk * BK - c0),
                                           op1=nl.maximum, operand1=float(window - 1 - g_off - dk * BK - c0))
                        b1 = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_scalar(dst=b1, data=row_iota, op0=nl.add, operand0=float(r * 128 + window - dk * BK - c0))
                        s_s = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.range_select(dst=s_s[0:128, c0:c1], on_true_tile=s_p[0:128, c0:c1],
                                          comp_op0=nl.greater, comp_op1=nl.less_equal,
                                          bound0=b0, bound1=b1,
                                          reduce_res=mc_all[0:128, r, dk:dk + 1], reduce_op=nl.maximum,
                                          range_start=0, on_false_value=-3.4028235e+38)
                m_r = nl.ndarray((128, R), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_reduce(dst=m_r, op=nl.maximum, data=mc_all[0:128, 0:R, blocks[0]:n_w_blks], axis=2)
                negm_row = nl.ndarray((1, BK), dtype=nl.float32, buffer=nl.sbuf)
                for r in nl.affine_range(R):
                    tpm = nl.ndarray((1, 128), dtype=nl.float32, buffer=nl.psum)
                    nisa.nc_transpose(dst=tpm, data=m_r[0:128, r:r + 1])
                    if _F8_2C:
                        # +ln(16) scales exp(s-m) by 16x into [0,16] in e5m2 (zero subnormals, zero extra ops!)
                        nisa.tensor_scalar(dst=negm_row[0:1, r * 128:(r + 1) * 128], data=tpm,
                                           op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=2.772588722239781)
                    else:
                        nisa.tensor_scalar(dst=negm_row[0:1, r * 128:(r + 1) * 128], data=tpm, op0=nl.multiply, operand0=-1.0)

                # ---- прохід 2: e^T = exp(K·Q^T − m) з PSUM; P·V і l = Σ e — накопичення в PSUM
                o_ps = [nl.ndarray((128, hd1), dtype=nl.float32, buffer=nl.psum) for _ in range(R)]
                if _F8_2C:
                    for dk in blocks:
                        for kp in range(nb_k // 2):
                            kb0, kb1 = kp * 2, kp * 2 + 1
                            e_pair = nl.ndarray((128, 2, BK), dtype=nl.float8_e5m2, buffer=nl.sbuf)
                            r_rng = [(0, 0), (0, 0)]
                            for slot, kb in enumerate((kb0, kb1)):
                                thr = window - g_off - dk * BK - kb * 128
                                if thr >= 128:
                                    continue
                                x_kb = dk * nb_k + kb
                                r_lo, r_hi = (max(0, x_kb - window // 128), min(R, x_kb + 1)) if _ES else (0, R)
                                if r_lo >= r_hi:
                                    continue
                                r_rng[slot] = (r_lo, r_hi)
                                q0, q1 = r_lo * 128, r_hi * 128
                                st_p = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.psum)
                                nisa.nc_matmul(dst=st_p[0:128, q0:q1],
                                               stationary=KTc[_gi + dk][0:128, 0:2, kb * 128:(kb + 1) * 128],
                                               moving=Q_T[0:128, 0:2, q0:q1], perf_mode=_MPM_2C.double_row)
                                nisa.nc_matmul(dst=st_p[0:128, q0:q1], stationary=ones_row[0:1, 0:128], moving=negm_row[0:1, q0:q1])
                                if dk == 0 or dk == n_w_blks - 1 or thr > 0:
                                    b0 = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                                    nisa.tensor_scalar(dst=b0, data=row_iota, op0=nl.add,
                                                       operand0=float(dk * BK + kb * 128 - window - 1 - q0))
                                    b1 = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                                    if thr > 0:
                                        mk = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                                        nisa.tensor_scalar(dst=mk, data=row_iota, op0=nl.greater_equal, operand0=float(thr))
                                        nisa.tensor_scalar(dst=b1, data=row_iota, op0=nl.add, operand0=float(dk * BK + kb * 128))
                                        nisa.tensor_tensor(dst=b1, data1=b1, data2=mk, op=nl.multiply)
                                        nisa.tensor_scalar(dst=b1, data=b1, op0=nl.subtract, operand0=1.0 + q0)
                                    else:
                                        nisa.tensor_scalar(dst=b1, data=row_iota, op0=nl.add, operand0=float(dk * BK + kb * 128 - 1 - q0))
                                    s_m = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
                                    nisa.range_select(dst=s_m[0:128, q0:q1], on_true_tile=st_p[0:128, q0:q1],
                                                      comp_op0=nl.greater, comp_op1=nl.less_equal,
                                                      bound0=b0, bound1=b1, range_start=0, on_false_value=-3.4028235e+38)
                                    nisa.activation(dst=e_pair[0:128, slot, q0:q1], op=nl.exp, data=s_m[0:128, q0:q1])
                                else:
                                    nisa.activation(dst=e_pair[0:128, slot, q0:q1], op=nl.exp, data=st_p[0:128, q0:q1])
                            (rl0, rh0), (rl1, rh1) = r_rng
                            for r in range(R):
                                in0 = (rl0 <= r < rh0)
                                in1 = (rl1 <= r < rh1)
                                if in0 and in1:
                                    nisa.nc_matmul(dst=o_ps[r],
                                                   stationary=e_pair[0:128, 0:2, r * 128:(r + 1) * 128],
                                                   moving=Vc[_gi + dk][0:128, kb0:kb0 + 2, 0:hd1],
                                                   perf_mode=_MPM_2C.double_row)
                                elif in0:
                                    nisa.nc_matmul(dst=o_ps[r],
                                                   stationary=e_pair[0:128, 0, r * 128:(r + 1) * 128],
                                                   moving=Vc[_gi + dk][0:128, kb0, 0:hd1])
                                elif in1:
                                    nisa.nc_matmul(dst=o_ps[r],
                                                   stationary=e_pair[0:128, 1, r * 128:(r + 1) * 128],
                                                   moving=Vc[_gi + dk][0:128, kb1, 0:hd1])
                else:
                    for dk in blocks:
                        for kb in range(nb_k):
                            thr = window - g_off - dk * BK - kb * 128        # ключ рядка j справжній, якщо j ≥ thr
                            if thr >= 128:
                                continue                                     # цілком ліве доповнення: внесок 0
                            x_kb = dk * nb_k + kb
                            r_lo, r_hi = 0, R
                            if _ES:      # TNE: плитки запитів r з 0 ≤ x − r ≤ window/128
                                r_lo, r_hi = max(0, x_kb - window // 128), min(R, x_kb + 1)
                            q0, q1 = r_lo * 128, r_hi * 128
                            st_p = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.psum)
                            for dt in nl.affine_range(n_d128):
                                nisa.nc_matmul(dst=st_p[0:128, q0:q1], stationary=KTc[_gi + dk][0:128, dt, kb * 128:(kb + 1) * 128],
                                               moving=Q_T[0:128, dt, q0:q1])
                            nisa.nc_matmul(dst=st_p[0:128, q0:q1], stationary=ones_row[0:1, 0:128], moving=negm_row[0:1, q0:q1])
                            e_T = nl.ndarray((128, BK), dtype=nl.bfloat16 if _ABF else nl.float32, buffer=nl.sbuf)
                            if dk == 0 or dk == n_w_blks - 1 or thr > 0:
                                # запит qi дійсний для ключа kj = kb·128 + j, якщо dk·BK + kj − window ≤ qi ≤ dk·BK + kj − 1
                                b0 = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                                nisa.tensor_scalar(dst=b0, data=row_iota, op0=nl.add,
                                                   operand0=float(dk * BK + kb * 128 - window - 1 - q0))
                                b1 = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                                if thr > 0:
                                    mk = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                                    nisa.tensor_scalar(dst=mk, data=row_iota, op0=nl.greater_equal, operand0=float(thr))
                                    # b1 = (iota + dk·BK + kb·128) · mk − 1  (рядки доповнення: b1 = −1 → нічого)
                                    nisa.tensor_scalar(dst=b1, data=row_iota, op0=nl.add, operand0=float(dk * BK + kb * 128))
                                    nisa.tensor_tensor(dst=b1, data1=b1, data2=mk, op=nl.multiply)
                                    nisa.tensor_scalar(dst=b1, data=b1, op0=nl.subtract, operand0=1.0 + q0)
                                else:
                                    nisa.tensor_scalar(dst=b1, data=row_iota, op0=nl.add, operand0=float(dk * BK + kb * 128 - 1 - q0))
                                s_m = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
                                nisa.range_select(dst=s_m[0:128, q0:q1], on_true_tile=st_p[0:128, q0:q1],
                                                  comp_op0=nl.greater, comp_op1=nl.less_equal,
                                                  bound0=b0, bound1=b1,
                                                  range_start=0, on_false_value=-3.4028235e+38)
                                nisa.activation(dst=e_T[0:128, q0:q1], op=nl.exp, data=s_m[0:128, q0:q1])
                            else:
                                nisa.activation(dst=e_T[0:128, q0:q1], op=nl.exp, data=st_p[0:128, q0:q1])
                            for r in (range(r_lo, r_hi) if _ES else nl.affine_range(R)):
                                nisa.nc_matmul(dst=o_ps[r], stationary=e_T[0:128, r * 128:(r + 1) * 128],
                                               moving=Vc[_gi + dk][0:128, kb, 0:hd1])

                for r in nl.affine_range(R):
                    inv_l = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.reciprocal(dst=inv_l, data=o_ps[r][0:128, hd:hd + 1])
                    of = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=of, data=o_ps[r][0:128, 0:hd], op0=nl.multiply, operand0=inv_l)
                    ob = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=ob, src=of, **_ACT)
                    if _LI:
                        _r0 = g_off + r * 128
                        nisa.dma_copy(dst=o_f32[_r0:_r0 + 128, h_idx * hd:(h_idx + 1) * hd], src=of)
                        nisa.dma_copy(dst=o_bf16[_r0:_r0 + 128, h_idx * hd:(h_idx + 1) * hd], src=ob)
                    else:
                        nisa.dma_copy(dst=o_f32[q_idx + r * 128:q_idx + r * 128 + 128, 0:hd], src=of)
                        nisa.dma_copy(dst=o_bf16[q_idx + r * 128:q_idx + r * 128 + 128, 0:hd], src=ob)
                    nisa.dma_copy(dst=m_out[q_idx + r * 128:q_idx + r * 128 + 128, 0:1], src=m_r[0:128, r:r + 1])
                    if _F8_2C:
                        inv_l_real = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_scalar(dst=inv_l_real, data=inv_l, op0=nl.multiply, operand0=16.0)
                        nisa.dma_copy(dst=inv_l_out[q_idx + r * 128:q_idx + r * 128 + 128, 0:1], src=inv_l_real)
                    else:
                        nisa.dma_copy(dst=inv_l_out[q_idx + r * 128:q_idx + r * 128 + 128, 0:1], src=inv_l)

        return o_bf16, o_f32, m_out, inv_l_out

    # ------------------------------------------------------------------ TNF8=1: FP8 double_row Tail CE kernels (ks[12..14])
    _MPM = nisa.matmul_perf_mode

    @nki_serial.serial
    @nki.jit
    def nki_ce_onepass_tg_f8(hT8, W8, WT8, b, ish_isw, isw_sc):
        """TNF8=1: LNC=2 grid=[2] FP8 double_row Rare Flash-CE (lo + wbar, dma_transpose on ecb, G=2 -> 20.4ms).
        Supports both 2D (V, D)/(D, V) and 256-block-tiled 3D (V//256, 256, D)/(V//256, D, 256) for 0.05ms ce_inc."""
        D, N = hT8.shape
        is_3d = (len(W8.shape) == 3)
        V = W8.shape[0] * 256 if is_3d else W8.shape[0]
        n_prgs = nl.num_programs(0)
        prg_id = nl.program_id(0)
        N_loc = N // n_prgs
        n_off = prg_id * N_loc

        BV, G = 512, 2
        n_d256, n_d512 = D // 256, D // 512
        GB = G * BV
        n_g = V // GB
        n_left = (V - n_g * GB) // BV
        rem_v = V - n_g * GB - n_left * BV

        n_r_tot = N_loc // 128
        R = 1
        for cand_r in (6, 5, 4, 3, 2, 1):
            if n_r_tot % cand_r == 0:
                R = cand_r
                break

        out_lse = nl.ndarray((N, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        out_wbar = nl.ndarray((N, D), dtype=nl.float32, buffer=nl.shared_hbm)
        isw_v = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=isw_v, src=isw_sc[0:128, 0:1])

        for _gi in nl.sequential_range(N_loc // (R * 128)):
            g_off = n_off + _gi * (R * 128)
            h_T = nl.ndarray((128, n_d256, 2, R * 128), dtype=nl.float8_e4m3, buffer=nl.sbuf)
            for dt in nl.affine_range(n_d256):
                for p2 in nl.affine_range(2):
                    nisa.dma_copy(dst=h_T[0:128, dt, p2, 0:R * 128],
                                  src=hT8[dt * 256 + p2 * 128:dt * 256 + (p2 + 1) * 128, g_off:g_off + R * 128])
            ish_r = nl.ndarray((128, R), dtype=nl.float32, buffer=nl.sbuf)
            for r in nl.affine_range(R):
                nisa.dma_copy(dst=ish_r[0:128, r:r + 1], src=ish_isw[g_off + r * 128:g_off + (r + 1) * 128, 0:1])

            m_acc = nl.ndarray((128, R), dtype=nl.float32, buffer=nl.sbuf)
            s_lse = nl.ndarray((128, R), dtype=nl.float32, buffer=nl.sbuf)
            s_w = nl.ndarray((128, R), dtype=nl.float32, buffer=nl.sbuf)
            w_acc = nl.ndarray((128, R, n_d512, 512), dtype=nl.float32, buffer=nl.sbuf)
            nisa.memset(dst=m_acc, value=-1e20)
            nisa.memset(dst=s_lse, value=0.0)
            nisa.memset(dst=s_w, value=0.0)
            nisa.memset(dst=w_acc, value=0.0)

            def blk(v_off, widths):
                tot = sum(widths)
                nkv = tot // 128
                nkv2 = nkv // 2
                W_s8 = nl.ndarray((128, nkv2, 2, D), dtype=nl.float8_e4m3, buffer=nl.sbuf)
                W_T8 = nl.ndarray((128, n_d256, 2, tot), dtype=nl.float8_e4m3, buffer=nl.sbuf)
                if is_3d:
                    b0 = v_off // 256
                    for kp in nl.affine_range(nkv2):
                        for p2 in nl.affine_range(2):
                            nisa.dma_copy(dst=W_s8[0:128, kp, p2, 0:D],
                                          src=W8[b0 + kp, p2 * 128:(p2 + 1) * 128, 0:D])
                    for dt in nl.affine_range(n_d256):
                        for p2 in nl.affine_range(2):
                            for kp in nl.affine_range(nkv2):
                                nisa.dma_copy(dst=W_T8[0:128, dt, p2, kp * 256:(kp + 1) * 256],
                                              src=WT8[b0 + kp, dt * 256 + p2 * 128:dt * 256 + (p2 + 1) * 128, 0:256])
                else:
                    for kp in nl.affine_range(nkv2):
                        for p2 in nl.affine_range(2):
                            nisa.dma_copy(dst=W_s8[0:128, kp, p2, 0:D],
                                          src=W8[v_off + kp * 256 + p2 * 128:v_off + kp * 256 + (p2 + 1) * 128, 0:D])
                    for dt in nl.affine_range(n_d256):
                        for p2 in nl.affine_range(2):
                            nisa.dma_copy(dst=W_T8[0:128, dt, p2, 0:tot],
                                          src=WT8[dt * 256 + p2 * 128:dt * 256 + (p2 + 1) * 128, v_off:v_off + tot])
                b_q = nl.ndarray((32, tot), dtype=nl.float32, buffer=nl.sbuf)
                nisa.memset(dst=b_q, value=0.0)
                nisa.dma_copy(dst=b_q[0:1, 0:tot], src=b[0:1, v_off:v_off + tot])
                b_tile = nl.ndarray((128, tot), dtype=nl.float32, buffer=nl.sbuf)
                for q in nl.affine_range(4):
                    nisa.nc_stream_shuffle(dst=b_tile[q * 32:(q + 1) * 32, 0:tot], src=b_q, shuffle_mask=[0] * 32)

                # Pass 1: lo_p (Tensor) + online softmax + dma_transpose (Vector/DMA) pipelined across all R tiles!
                e8T_all = nl.ndarray((128, R, nkv2, 2, 128), dtype=nl.float8_e4m3, buffer=nl.sbuf)
                a_old_all = nl.ndarray((128, R), dtype=nl.float32, buffer=nl.sbuf)
                for r in nl.affine_range(R):
                    lo_s = nl.ndarray((128, tot), dtype=nl.float32, buffer=nl.sbuf)
                    c0 = 0
                    for wdt in widths:
                        lo_p = nl.ndarray((128, wdt), dtype=nl.float32, buffer=nl.psum)
                        for dt in nl.affine_range(n_d256):
                            nisa.nc_matmul(dst=lo_p, stationary=h_T[0:128, dt, :, r * 128:(r + 1) * 128],
                                           moving=W_T8[0:128, dt, :, c0:c0 + wdt], perf_mode=_MPM.double_row)
                        nisa.scalar_tensor_tensor(dst=lo_s[0:128, c0:c0 + wdt], data=lo_p,
                                                  op0=nl.multiply, operand0=ish_r[0:128, r:r + 1],
                                                  op1=nl.add, operand1=b_tile[0:128, c0:c0 + wdt])
                        c0 += wdt

                    mc = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_reduce(dst=mc, op=nl.maximum, data=lo_s, axis=1, keepdims=True)
                    m_new = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=m_new, data1=m_acc[0:128, r:r + 1], data2=mc, op=nl.maximum)
                    neg_m_new = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=neg_m_new, data=m_new, op0=nl.multiply, operand0=-1.0)
                    a_old = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation(dst=a_old, op=nl.exp, data=m_acc[0:128, r:r + 1], bias=neg_m_new)
                    nisa.tensor_copy(dst=m_acc[0:128, r:r + 1], src=m_new)
                    nisa.tensor_copy(dst=a_old_all[0:128, r:r + 1], src=a_old)

                    ec = nl.ndarray((128, tot), dtype=nl.float32, buffer=nl.sbuf)
                    sc_f32 = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation_reduce(dst=ec, op=nl.exp, data=lo_s, bias=neg_m_new,
                                           reduce_op=nl.add, reduce_res=sc_f32)
                    e8r = nl.ndarray((128, tot), dtype=nl.float8_e4m3, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=e8r, data=ec, op0=nl.multiply, operand0=128.0)
                    sc_b = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_reduce(dst=sc_b, op=nl.add, data=e8r, axis=1, keepdims=True)
                    ecb = nl.ndarray((128, tot), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=ecb, src=e8r)

                    nisa.tensor_scalar(dst=s_lse[0:128, r:r + 1], data=s_lse[0:128, r:r + 1],
                                       op0=nl.multiply, operand0=a_old, op1=nl.add, operand1=sc_f32)
                    nisa.tensor_scalar(dst=s_w[0:128, r:r + 1], data=s_w[0:128, r:r + 1],
                                       op0=nl.multiply, operand0=a_old, op1=nl.add, operand1=sc_b)

                    ecb_T = nl.ndarray((128, nkv2, 2, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                    for kp in nl.affine_range(nkv2):
                        for p2 in nl.affine_range(2):
                            kv = kp * 2 + p2
                            nisa.dma_transpose(dst=ecb_T[0:128, kp, p2, 0:128], src=ecb[0:128, kv * 128:(kv + 1) * 128])
                    nisa.tensor_copy(dst=e8T_all[0:128, r, 0:nkv2, 0:2, 0:128], src=ecb_T)

                # Pass 2: w_bar matmul & update pipelined across all R tiles (W_s8 prefetched in Pass 1!)
                for r in nl.affine_range(R):
                    for j in nl.affine_range(n_d512):
                        wc_p = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.psum)
                        for kp in nl.affine_range(nkv2):
                            nisa.nc_matmul(dst=wc_p, stationary=e8T_all[0:128, r, kp, :, 0:128],
                                           moving=W_s8[0:128, kp, :, j * 512:(j + 1) * 512],
                                           perf_mode=_MPM.double_row)
                        nisa.scalar_tensor_tensor(dst=w_acc[0:128, r, j, 0:512], data=w_acc[0:128, r, j, 0:512],
                                                  op0=nl.multiply, operand0=a_old_all[0:128, r:r + 1], op1=nl.add, operand1=wc_p)

            for _vi in nl.sequential_range(n_g):
                blk(_vi * GB, [BV] * G)
            for k in range(n_left):
                blk(n_g * GB + k * BV, [BV])
            if rem_v > 0:
                blk(n_g * GB + n_left * BV, [rem_v])

            for r in nl.affine_range(R):
                log_s = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=log_s, op=nl.log, data=s_lse[0:128, r:r + 1])
                nisa.tensor_tensor(dst=log_s, data1=log_s, data2=m_acc[0:128, r:r + 1], op=nl.add)
                nisa.dma_copy(dst=out_lse[g_off + r * 128:g_off + r * 128 + 128, 0:1], src=log_s)
                inv_sw = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.reciprocal(dst=inv_sw, data=s_w[0:128, r:r + 1])
                nisa.tensor_tensor(dst=inv_sw, data1=inv_sw, data2=isw_v, op=nl.multiply)
                for j in nl.affine_range(n_d512):
                    wb = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=wb, data=w_acc[0:128, r, j, 0:512], op0=nl.multiply, operand0=inv_sw)
                    nisa.dma_copy(dst=out_wbar[g_off + r * 128:g_off + r * 128 + 128, j * 512:j * 512 + 512], src=wb)
        return out_lse, out_wbar

    @nki_serial.serial
    @nki.jit
    def nki_short_ce_top8_f8(hT8, W8, WT8, ys, ish_isw, isw_sc):
        """TNF8=1: LNC=2 grid=[2] FP8 double_row Short Flash-CE + top-8 + G=2 online-softmax (sg03=5.24ms, -0.70ms!)."""
        D, N = hT8.shape
        K = W8.shape[0]
        n_prgs = nl.num_programs(0)
        prg_id = nl.program_id(0)
        N_loc = N // n_prgs
        n_off = prg_id * N_loc

        BV = 512
        G = 2 if (K % 1024 == 0) else 1
        GB = G * BV
        nb_g2 = GB // 256
        n_d256 = D // 256
        n_d512 = D // 512
        n_v = K // BV
        n_g = K // GB
        n_top = n_v * 8
        R = 4 if ((N_loc // 128) % 4 == 0) else (2 if ((N_loc // 128) % 2 == 0) else 1)

        wb_dt = nl.bfloat16 if _WB else nl.float32
        out_m = nl.ndarray((N, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        out_lse = nl.ndarray((N, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        out_lse_w = nl.ndarray((N, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        out_wbar = nl.ndarray((N, D), dtype=wb_dt, buffer=nl.shared_hbm)
        out_topv = nl.ndarray((N, n_top), dtype=nl.float32, buffer=nl.shared_hbm)
        out_topi = nl.ndarray((N, n_top), dtype=nl.uint32, buffer=nl.shared_hbm)

        isw_v = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=isw_v, src=isw_sc[0:128, 0:1])

        for _gi in nl.sequential_range(N_loc // (R * 128)):
            g_off = n_off + _gi * (R * 128)
            h_T = nl.ndarray((128, n_d256, 2, R * 128), dtype=nl.float8_e4m3, buffer=nl.sbuf)
            for dt in nl.affine_range(n_d256):
                for p2 in nl.affine_range(2):
                    nisa.dma_copy(dst=h_T[0:128, dt, p2, 0:R * 128],
                                  src=hT8[dt * 256 + p2 * 128:dt * 256 + (p2 + 1) * 128, g_off:g_off + R * 128])
            ish_r = nl.ndarray((128, R), dtype=nl.float32, buffer=nl.sbuf)
            for r in nl.affine_range(R):
                nisa.dma_copy(dst=ish_r[0:128, r:r + 1], src=ish_isw[g_off + r * 128:g_off + (r + 1) * 128, 0:1])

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

            for vg in nl.sequential_range(n_g):
                v_off = vg * GB
                W_T8 = nl.ndarray((128, n_d256, 2, GB), dtype=nl.float8_e4m3, buffer=nl.sbuf)
                for dt in nl.affine_range(n_d256):
                    for p2 in nl.affine_range(2):
                        nisa.dma_copy(dst=W_T8[0:128, dt, p2, 0:GB],
                                      src=WT8[dt * 256 + p2 * 128:dt * 256 + (p2 + 1) * 128, v_off:v_off + GB])
                e8T_all = nl.ndarray((128, R, nb_g2, 2, 128), dtype=nl.float8_e4m3, buffer=nl.sbuf)
                a_old_all = nl.ndarray((128, R), dtype=nl.float32, buffer=nl.sbuf)
                for r in nl.affine_range(R):
                    lo_s = nl.ndarray((128, GB), dtype=nl.float32, buffer=nl.sbuf)
                    for g in nl.affine_range(G):
                        c0 = g * BV
                        lo_p = nl.ndarray((128, BV), dtype=nl.float32, buffer=nl.psum)
                        for dt in nl.affine_range(n_d256):
                            nisa.nc_matmul(dst=lo_p, stationary=h_T[0:128, dt, :, r * 128:(r + 1) * 128],
                                           moving=W_T8[0:128, dt, :, c0:c0 + BV], perf_mode=_MPM.double_row)
                        nisa.activation(dst=lo_s[0:128, c0:c0 + BV], op=nl.copy, data=lo_p, scale=ish_r[0:128, r:r + 1])

                    m_new = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=m_new, src=m_acc[0:128, r:r + 1], engine=nisa.scalar_engine)
                    for g in nl.affine_range(G):
                        c0 = g * BV
                        v_idx = vg * G + g
                        tv8 = nl.ndarray((128, 8), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.max8(dst=tv8, src=lo_s[0:128, c0:c0 + BV])
                        ti8 = nl.ndarray((128, 8), dtype=nl.uint32, buffer=nl.sbuf)
                        nisa.nc_find_index8(dst=ti8, data=lo_s[0:128, c0:c0 + BV], vals=tv8)
                        nisa.tensor_copy(dst=top_v[0:128, r, v_idx * 8:(v_idx + 1) * 8], src=tv8, engine=nisa.scalar_engine)
                        nisa.tensor_scalar(dst=top_i[0:128, r, v_idx * 8:(v_idx + 1) * 8], data=ti8, op0=nl.add, operand0=v_off + c0)
                        nisa.tensor_tensor(dst=m_new, data1=m_new, data2=tv8[0:128, 0:1], op=nl.maximum)

                    neg_m_new = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=neg_m_new, data=m_new, op0=nl.multiply, operand0=-1.0)
                    a_old = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation(dst=a_old, op=nl.exp, data=m_acc[0:128, r:r + 1], bias=neg_m_new)
                    nisa.tensor_copy(dst=m_acc[0:128, r:r + 1], src=m_new, engine=nisa.scalar_engine)
                    nisa.tensor_copy(dst=a_old_all[0:128, r:r + 1], src=a_old, engine=nisa.scalar_engine)

                    ec = nl.ndarray((128, GB), dtype=nl.float32, buffer=nl.sbuf)
                    sc_f32 = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation_reduce(dst=ec, op=nl.exp, data=lo_s, bias=neg_m_new,
                                           reduce_op=nl.add, reduce_res=sc_f32)
                    e8r = nl.ndarray((128, GB), dtype=nl.float8_e4m3, buffer=nl.sbuf)
                    nisa.activation(dst=e8r, op=nl.copy, data=ec, scale=128.0)
                    sc_b = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_reduce(dst=sc_b, op=nl.add, data=e8r, axis=1, keepdims=True)
                    ecb = nl.ndarray((128, GB), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=ecb, src=e8r, engine=nisa.scalar_engine)

                    nisa.tensor_scalar(dst=s_lse[0:128, r:r + 1], data=s_lse[0:128, r:r + 1],
                                       op0=nl.multiply, operand0=a_old, op1=nl.add, operand1=sc_f32)
                    nisa.tensor_scalar(dst=s_w[0:128, r:r + 1], data=s_w[0:128, r:r + 1],
                                       op0=nl.multiply, operand0=a_old, op1=nl.add, operand1=sc_b)

                    ecb_T = nl.ndarray((128, nb_g2, 2, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                    for kp in nl.affine_range(nb_g2):
                        for p2 in nl.affine_range(2):
                            kv = kp * 2 + p2
                            nisa.dma_transpose(dst=ecb_T[0:128, kp, p2, 0:128], src=ecb[0:128, kv * 128:(kv + 1) * 128])
                    nisa.tensor_copy(dst=e8T_all[0:128, r, 0:nb_g2, 0:2, 0:128], src=ecb_T, engine=nisa.scalar_engine)

                W_s8 = nl.ndarray((128, nb_g2, 2, D), dtype=nl.float8_e4m3, buffer=nl.sbuf)
                for kp in nl.affine_range(nb_g2):
                    for p2 in nl.affine_range(2):
                        nisa.dma_copy(dst=W_s8[0:128, kp, p2, 0:D],
                                      src=W8[v_off + kp * 256 + p2 * 128:v_off + kp * 256 + (p2 + 1) * 128, 0:D])
                for r in nl.affine_range(R):
                    for j in nl.affine_range(n_d512):
                        wc_p = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.psum)
                        for kp in nl.affine_range(nb_g2):
                            nisa.nc_matmul(dst=wc_p, stationary=e8T_all[0:128, r, kp, :, 0:128],
                                           moving=W_s8[0:128, kp, :, j * 512:(j + 1) * 512],
                                           perf_mode=_MPM.double_row)
                        nisa.scalar_tensor_tensor(dst=w_acc[0:128, r, j, 0:512], data=w_acc[0:128, r, j, 0:512],
                                                  op0=nl.multiply, operand0=a_old_all[0:128, r:r + 1], op1=nl.add, operand1=wc_p)

            for r in nl.affine_range(R):
                nisa.dma_copy(dst=out_m[g_off + r * 128:g_off + r * 128 + 128, 0:1], src=m_acc[0:128, r:r + 1])
                log_s = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=log_s, op=nl.log, data=s_lse[0:128, r:r + 1])
                nisa.tensor_tensor(dst=log_s, data1=log_s, data2=m_acc[0:128, r:r + 1], op=nl.add)
                nisa.dma_copy(dst=out_lse[g_off + r * 128:g_off + r * 128 + 128, 0:1], src=log_s)
                log_sw = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=log_sw, op=nl.log, data=s_w[0:128, r:r + 1])
                nisa.tensor_tensor(dst=log_sw, data1=log_sw, data2=m_acc[0:128, r:r + 1], op=nl.add)
                nisa.tensor_scalar(dst=log_sw, data=log_sw, op0=nl.subtract, operand0=4.852030263919617)
                nisa.dma_copy(dst=out_lse_w[g_off + r * 128:g_off + r * 128 + 128, 0:1], src=log_sw)
                inv_sw = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.reciprocal(dst=inv_sw, data=s_w[0:128, r:r + 1])
                nisa.tensor_tensor(dst=inv_sw, data1=inv_sw, data2=isw_v, op=nl.multiply)
                for j in nl.affine_range(n_d512):
                    wb = nl.ndarray((128, 512), dtype=wb_dt, buffer=nl.sbuf)
                    nisa.activation(dst=wb, op=nl.copy, data=w_acc[0:128, r, j, 0:512], scale=inv_sw)
                    nisa.dma_copy(dst=out_wbar[g_off + r * 128:g_off + r * 128 + 128, j * 512:j * 512 + 512], src=wb)
                nisa.dma_copy(dst=out_topv[g_off + r * 128:g_off + r * 128 + 128, 0:n_top], src=top_v[0:128, r, 0:n_top])
                nisa.dma_copy(dst=out_topi[g_off + r * 128:g_off + r * 128 + 128, 0:n_top], src=top_i[0:128, r, 0:n_top])
        return out_m, out_lse, out_lse_w, out_wbar, out_topv, out_topi

    @nki_serial.serial
    @nki.jit
    def nki_short_ce_dws_f8(h8, hT8, WT8, ish_isw, isg_sc, neg_lse, g_lse_s, y_f, g_ly_s, ti_f, g_tv_s, skip_sparse: int = 0):
        """TNF8=1: LNC=2 grid=[2] FUSED FP8 double_row Short CE dWs = G.T @ h (pre-scaled g_lse_s/g_ly_s/g_tv_s!).
        ZERO HBM spill of lo or G_c; skip_sparse=1 omits the 5 dense one-hot Vector0 scans (added via exact F32 scatter outside)."""
        N, D = h8.shape
        K = WT8.shape[1]
        Ktop = ti_f.shape[1]
        n_prgs = nl.num_programs(0)
        prg_id = nl.program_id(0)
        K_loc = K // n_prgs
        k_off = prg_id * K_loc

        BV = 512
        NBV = BV // 128
        n_d256 = D // 256
        n_d512 = D // 512
        NT2 = N // 256

        dWs = nl.ndarray((K, D), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        if not skip_sparse:
            iota_c = nl.ndarray((128, BV), dtype=nl.float32, buffer=nl.sbuf)
            nisa.iota(dst=iota_c, pattern=[[1, BV]], offset=0, channel_multiplier=0)
        isg_v = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=isg_v, src=isg_sc[0:128, 0:1])

        for v in nl.sequential_range(K_loc // BV):
            v_off = k_off + v * BV
            W_T8 = nl.ndarray((128, n_d256, 2, BV), dtype=nl.float8_e4m3, buffer=nl.sbuf)
            for dt in nl.affine_range(n_d256):
                for p2 in nl.affine_range(2):
                    nisa.dma_copy(dst=W_T8[0:128, dt, p2, 0:BV],
                                  src=WT8[dt * 256 + p2 * 128:dt * 256 + (p2 + 1) * 128, v_off:v_off + BV])
            if not skip_sparse:
                col_v = nl.ndarray((128, BV), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=col_v, data=iota_c, op0=nl.add, operand0=float(v_off))

            dw_acc = nl.ndarray((128, NBV, n_d512, 512), dtype=nl.float32, buffer=nl.sbuf)
            nisa.memset(dst=dw_acc, value=0.0)

            SG = 8 if (NT2 % 8 == 0) else (4 if (NT2 % 4 == 0) else 1)
            for tg in nl.sequential_range(NT2 // SG):
                hr_g = nl.ndarray((128, SG, 2, D), dtype=nl.float8_e4m3, buffer=nl.sbuf)
                G8_g = nl.ndarray((128, SG, 2, BV), dtype=nl.float8_e5m2, buffer=nl.sbuf)
                for s in nl.sequential_range(SG):
                    n0 = (tg * SG + s) * 256
                    ht = nl.ndarray((128, n_d256, 2, 256), dtype=nl.float8_e4m3, buffer=nl.sbuf)
                    for dt in nl.affine_range(n_d256):
                        for p2 in nl.affine_range(2):
                            nisa.dma_copy(dst=ht[0:128, dt, p2, 0:256],
                                          src=hT8[dt * 256 + p2 * 128:dt * 256 + (p2 + 1) * 128, n0:n0 + 256])
                    for r in nl.affine_range(2):
                        nisa.dma_copy(dst=hr_g[0:128, s, r, 0:D], src=h8[n0 + r * 128:n0 + (r + 1) * 128, 0:D])

                    for r in nl.affine_range(2):
                        rn = n0 + r * 128
                        lo_p = nl.ndarray((128, BV), dtype=nl.float32, buffer=nl.psum)
                        for dt in nl.affine_range(n_d256):
                            nisa.nc_matmul(dst=lo_p, stationary=ht[0:128, dt, :, r * 128:(r + 1) * 128],
                                           moving=W_T8[0:128, dt, :, 0:BV], perf_mode=_MPM.double_row)
                        ish_r = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                        nlse_r = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                        glse_r = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.dma_copy(dst=ish_r, src=ish_isw[rn:rn + 128, 0:1])
                        nisa.dma_copy(dst=nlse_r, src=neg_lse[rn:rn + 128, 0:1])
                        nisa.dma_copy(dst=glse_r, src=g_lse_s[rn:rn + 128, 0:1])

                        lo_s = nl.ndarray((128, BV), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.activation(dst=lo_s, op=nl.copy, data=lo_p, scale=ish_r)
                        ps_ = nl.ndarray((128, BV), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.activation(dst=ps_, op=nl.exp, data=lo_s, bias=nlse_r)
                        Gs = nl.ndarray((128, BV), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.activation(dst=Gs, op=nl.copy, data=ps_, scale=glse_r)

                        if not skip_sparse:
                            yr = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                            gyr = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                            nisa.dma_copy(dst=yr, src=y_f[rn:rn + 128, 0:1])
                            nisa.dma_copy(dst=gyr, src=g_ly_s[rn:rn + 128, 0:1])
                            eqy = nl.ndarray((128, BV), dtype=nl.float32, buffer=nl.sbuf)
                            nisa.tensor_scalar(dst=eqy, data=col_v, op0=nl.equal, operand0=yr)
                            nisa.scalar_tensor_tensor(dst=Gs, data=eqy, op0=nl.multiply, operand0=gyr, op1=nl.add, operand1=Gs)

                            if Ktop > 0:
                                tir = nl.ndarray((128, Ktop), dtype=nl.float32, buffer=nl.sbuf)
                                gtvr = nl.ndarray((128, Ktop), dtype=nl.float32, buffer=nl.sbuf)
                                nisa.dma_copy(dst=tir, src=ti_f[rn:rn + 128, 0:Ktop])
                                nisa.dma_copy(dst=gtvr, src=g_tv_s[rn:rn + 128, 0:Ktop])
                                for kk in range(Ktop):
                                    eqk = nl.ndarray((128, BV), dtype=nl.float32, buffer=nl.sbuf)
                                    nisa.tensor_scalar(dst=eqk, data=col_v, op0=nl.equal, operand0=tir[0:128, kk:kk + 1])
                                    nisa.scalar_tensor_tensor(dst=Gs, data=eqk, op0=nl.multiply,
                                                              operand0=gtvr[0:128, kk:kk + 1], op1=nl.add, operand1=Gs)
                            nisa.tensor_copy(dst=G8_g[0:128, s, r, 0:BV], src=Gs, engine=nisa.scalar_engine)
                        else:
                            nisa.tensor_copy(dst=G8_g[0:128, s, r, 0:BV], src=Gs, engine=nisa.vector_engine)

                for b in nl.affine_range(NBV):
                    for j in nl.affine_range(n_d512):
                        dp = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.psum)
                        for s in nl.affine_range(SG):
                            nisa.nc_matmul(dst=dp, stationary=G8_g[0:128, s, :, b * 128:(b + 1) * 128],
                                           moving=hr_g[0:128, s, :, j * 512:(j + 1) * 512], perf_mode=_MPM.double_row)
                        nisa.tensor_tensor(dst=dw_acc[0:128, b, j, 0:512], data1=dw_acc[0:128, b, j, 0:512], data2=dp, op=nl.add)

            for b in nl.affine_range(NBV):
                for j in nl.affine_range(n_d512):
                    out_b = nl.ndarray((128, 512), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.activation(dst=out_b, op=nl.copy, data=dw_acc[0:128, b, j, 0:512], scale=isg_v)
                    nisa.dma_copy(dst=dWs[v_off + b * 128:v_off + (b + 1) * 128, j * 512:(j + 1) * 512], src=out_b)
        return dWs

    @nki_serial.serial
    @nki.jit
    def nki_ce_onepass_tg_f8_save(hT8, W8, WT8, b, ish_isw, isw_sc):
        """TNF8=1 + RHC=0 (100% unfrozen 131K head): LNC=2 grid=[2] FP8 double_row Rare Flash-CE
        saving already-computed e8r (N, V) e4m3 + m_new (N, n_blks) f32 for 1-matmul nki_rare_ce_dw_f8!"""
        D, N = hT8.shape
        V = W8.shape[0]
        n_prgs = nl.num_programs(0)
        prg_id = nl.program_id(0)
        N_loc = N // n_prgs
        n_off = prg_id * N_loc

        BV, G = 512, 2
        n_d256, n_d512 = D // 256, D // 512
        GB = G * BV
        n_g = V // GB
        n_left = (V - n_g * GB) // BV
        rem_v = V - n_g * GB - n_left * BV
        n_blks = n_g + n_left + (1 if rem_v > 0 else 0)

        n_r_tot = N_loc // 128
        R = 1
        for cand_r in (6, 5, 4, 3, 2, 1):
            if n_r_tot % cand_r == 0:
                R = cand_r
                break

        out_lse = nl.ndarray((N, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        out_wbar = nl.ndarray((N, D), dtype=nl.float32, buffer=nl.shared_hbm)
        out_e8 = nl.ndarray((N, V), dtype=nl.float8_e4m3, buffer=nl.shared_hbm)
        out_m = nl.ndarray((N, n_blks), dtype=nl.float32, buffer=nl.shared_hbm)
        isw_v = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=isw_v, src=isw_sc[0:128, 0:1])

        for _gi in nl.sequential_range(N_loc // (R * 128)):
            g_off = n_off + _gi * (R * 128)
            h_T = nl.ndarray((128, n_d256, 2, R * 128), dtype=nl.float8_e4m3, buffer=nl.sbuf)
            for dt in nl.affine_range(n_d256):
                for p2 in nl.affine_range(2):
                    nisa.dma_copy(dst=h_T[0:128, dt, p2, 0:R * 128],
                                  src=hT8[dt * 256 + p2 * 128:dt * 256 + (p2 + 1) * 128, g_off:g_off + R * 128])
            ish_r = nl.ndarray((128, R), dtype=nl.float32, buffer=nl.sbuf)
            for r in nl.affine_range(R):
                nisa.dma_copy(dst=ish_r[0:128, r:r + 1], src=ish_isw[g_off + r * 128:g_off + (r + 1) * 128, 0:1])

            m_acc = nl.ndarray((128, R), dtype=nl.float32, buffer=nl.sbuf)
            s_lse = nl.ndarray((128, R), dtype=nl.float32, buffer=nl.sbuf)
            s_w = nl.ndarray((128, R), dtype=nl.float32, buffer=nl.sbuf)
            w_acc = nl.ndarray((128, R, n_d512, 512), dtype=nl.float32, buffer=nl.sbuf)
            m_buf = nl.ndarray((128, R, n_blks), dtype=nl.float32, buffer=nl.sbuf)
            nisa.memset(dst=m_acc, value=-1e20)
            nisa.memset(dst=s_lse, value=0.0)
            nisa.memset(dst=s_w, value=0.0)
            nisa.memset(dst=w_acc, value=0.0)

            def blk(v_off, widths, blk_idx):
                tot = sum(widths)
                nkv = tot // 128
                nkv2 = nkv // 2
                W_s8 = nl.ndarray((128, nkv2, 2, D), dtype=nl.float8_e4m3, buffer=nl.sbuf)
                W_T8 = nl.ndarray((128, n_d256, 2, tot), dtype=nl.float8_e4m3, buffer=nl.sbuf)
                for kp in nl.affine_range(nkv2):
                    for p2 in nl.affine_range(2):
                        nisa.dma_copy(dst=W_s8[0:128, kp, p2, 0:D],
                                      src=W8[v_off + kp * 256 + p2 * 128:v_off + kp * 256 + (p2 + 1) * 128, 0:D])
                for dt in nl.affine_range(n_d256):
                    for p2 in nl.affine_range(2):
                        nisa.dma_copy(dst=W_T8[0:128, dt, p2, 0:tot],
                                      src=WT8[dt * 256 + p2 * 128:dt * 256 + (p2 + 1) * 128, v_off:v_off + tot])
                b_q = nl.ndarray((32, tot), dtype=nl.float32, buffer=nl.sbuf)
                nisa.memset(dst=b_q, value=0.0)
                nisa.dma_copy(dst=b_q[0:1, 0:tot], src=b[0:1, v_off:v_off + tot])
                b_tile = nl.ndarray((128, tot), dtype=nl.float32, buffer=nl.sbuf)
                for q in nl.affine_range(4):
                    nisa.nc_stream_shuffle(dst=b_tile[q * 32:(q + 1) * 32, 0:tot], src=b_q, shuffle_mask=[0] * 32)

                e8T_all = nl.ndarray((128, R, nkv2, 2, 128), dtype=nl.float8_e4m3, buffer=nl.sbuf)
                a_old_all = nl.ndarray((128, R), dtype=nl.float32, buffer=nl.sbuf)
                for r in nl.affine_range(R):
                    lo_s = nl.ndarray((128, tot), dtype=nl.float32, buffer=nl.sbuf)
                    c0 = 0
                    for wdt in widths:
                        lo_p = nl.ndarray((128, wdt), dtype=nl.float32, buffer=nl.psum)
                        for dt in nl.affine_range(n_d256):
                            nisa.nc_matmul(dst=lo_p, stationary=h_T[0:128, dt, :, r * 128:(r + 1) * 128],
                                           moving=W_T8[0:128, dt, :, c0:c0 + wdt], perf_mode=_MPM.double_row)
                        nisa.scalar_tensor_tensor(dst=lo_s[0:128, c0:c0 + wdt], data=lo_p,
                                                  op0=nl.multiply, operand0=ish_r[0:128, r:r + 1],
                                                  op1=nl.add, operand1=b_tile[0:128, c0:c0 + wdt])
                        c0 += wdt

                    mc = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_reduce(dst=mc, op=nl.maximum, data=lo_s, axis=1, keepdims=True)
                    m_new = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=m_new, data1=m_acc[0:128, r:r + 1], data2=mc, op=nl.maximum)
                    neg_m_new = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=neg_m_new, data=m_new, op0=nl.multiply, operand0=-1.0)
                    a_old = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation(dst=a_old, op=nl.exp, data=m_acc[0:128, r:r + 1], bias=neg_m_new)
                    nisa.tensor_copy(dst=m_acc[0:128, r:r + 1], src=m_new)
                    nisa.tensor_copy(dst=m_buf[0:128, r, blk_idx:blk_idx + 1], src=m_new)
                    nisa.tensor_copy(dst=a_old_all[0:128, r:r + 1], src=a_old)

                    ec = nl.ndarray((128, tot), dtype=nl.float32, buffer=nl.sbuf)
                    sc_f32 = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation_reduce(dst=ec, op=nl.exp, data=lo_s, bias=neg_m_new,
                                           reduce_op=nl.add, reduce_res=sc_f32)
                    e8r = nl.ndarray((128, tot), dtype=nl.float8_e4m3, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=e8r, data=ec, op0=nl.multiply, operand0=128.0)
                    nisa.dma_copy(dst=out_e8[g_off + r * 128:g_off + (r + 1) * 128, v_off:v_off + tot], src=e8r)
                    sc_b = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_reduce(dst=sc_b, op=nl.add, data=e8r, axis=1, keepdims=True)
                    ecb = nl.ndarray((128, tot), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=ecb, src=e8r)

                    nisa.tensor_scalar(dst=s_lse[0:128, r:r + 1], data=s_lse[0:128, r:r + 1],
                                       op0=nl.multiply, operand0=a_old, op1=nl.add, operand1=sc_f32)
                    nisa.tensor_scalar(dst=s_w[0:128, r:r + 1], data=s_w[0:128, r:r + 1],
                                       op0=nl.multiply, operand0=a_old, op1=nl.add, operand1=sc_b)

                    ecb_T = nl.ndarray((128, nkv2, 2, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                    for kp in nl.affine_range(nkv2):
                        for p2 in nl.affine_range(2):
                            kv = kp * 2 + p2
                            nisa.dma_transpose(dst=ecb_T[0:128, kp, p2, 0:128], src=ecb[0:128, kv * 128:(kv + 1) * 128])
                    nisa.tensor_copy(dst=e8T_all[0:128, r, 0:nkv2, 0:2, 0:128], src=ecb_T)

                for r in nl.affine_range(R):
                    for j in nl.affine_range(n_d512):
                        wc_p = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.psum)
                        for kp in nl.affine_range(nkv2):
                            nisa.nc_matmul(dst=wc_p, stationary=e8T_all[0:128, r, kp, :, 0:128],
                                           moving=W_s8[0:128, kp, :, j * 512:(j + 1) * 512],
                                           perf_mode=_MPM.double_row)
                        nisa.scalar_tensor_tensor(dst=w_acc[0:128, r, j, 0:512], data=w_acc[0:128, r, j, 0:512],
                                                  op0=nl.multiply, operand0=a_old_all[0:128, r:r + 1], op1=nl.add, operand1=wc_p)

            for _vi in nl.sequential_range(n_g):
                blk(_vi * GB, [BV] * G, _vi)
            for k in range(n_left):
                blk(n_g * GB + k * BV, [BV], n_g + k)
            if rem_v > 0:
                blk(n_g * GB + n_left * BV, [rem_v], n_g + n_left)

            for r in nl.affine_range(R):
                nisa.dma_copy(dst=out_m[g_off + r * 128:g_off + (r + 1) * 128, 0:n_blks], src=m_buf[0:128, r, 0:n_blks])
                log_s = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=log_s, op=nl.log, data=s_lse[0:128, r:r + 1])
                nisa.tensor_tensor(dst=log_s, data1=log_s, data2=m_acc[0:128, r:r + 1], op=nl.add)
                nisa.dma_copy(dst=out_lse[g_off + r * 128:g_off + (r + 1) * 128, 0:1], src=log_s)
                inv_sw = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.reciprocal(dst=inv_sw, data=s_w[0:128, r:r + 1])
                nisa.tensor_tensor(dst=inv_sw, data1=inv_sw, data2=isw_v, op=nl.multiply)
                for j in nl.affine_range(n_d512):
                    wb = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=wb, data=w_acc[0:128, r, j, 0:512], op0=nl.multiply, operand0=inv_sw)
                    nisa.dma_copy(dst=out_wbar[g_off + r * 128:g_off + (r + 1) * 128, j * 512:(j + 1) * 512], src=wb)
        return out_lse, out_wbar, out_e8, out_m

    @nki_serial.serial
    @nki.jit
    def nki_rare_ce_dw_f8(h8, e8_all, m_all, neg_lse, g_lse_s, y_f, g_ly_s, isg_sc, out_f8: int = 0):
        """TNF8=1 + RHC=0 (100% unfrozen 131K head): LNC=2 grid=[2] 1-matmul FP8 double_row Rare CE dW = G8.T @ h8!
        out_f8=1 emits float8_e5m2 (336MB instead of 672MB BF16 for 2x faster all_to_all!)."""
        N, D = h8.shape
        V = e8_all.shape[1]
        n_prgs = nl.num_programs(0)
        prg_id = nl.program_id(0)

        BV, G = 512, 2
        GB = G * BV
        n_g = V // GB
        n_left = (V - n_g * GB) // BV
        rem_v = V - n_g * GB - n_left * BV
        n_d512 = D // 512
        NT2 = N // 256

        dW_dt = nl.float8_e5m2 if out_f8 else nl.bfloat16
        dW = nl.ndarray((V, D), dtype=dW_dt, buffer=nl.shared_hbm)
        isg_v = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=isg_v, src=isg_sc[0:128, 0:1])

        # Resident h8 & per-token vectors loaded ONCE (~6.6MB for N=2560, D=2560 -> 0 HBM re-reads across all 131K rows!)
        h_res = nl.ndarray((128, NT2, 2, D), dtype=nl.float8_e4m3, buffer=nl.sbuf)
        nlse_res = nl.ndarray((128, NT2, 2), dtype=nl.float32, buffer=nl.sbuf)
        glse_res = nl.ndarray((128, NT2, 2), dtype=nl.float32, buffer=nl.sbuf)
        yf_res = nl.ndarray((128, NT2, 2), dtype=nl.float32, buffer=nl.sbuf)
        gly_res = nl.ndarray((128, NT2, 2), dtype=nl.float32, buffer=nl.sbuf)
        for t2 in nl.affine_range(NT2):
            for r in nl.affine_range(2):
                rn = t2 * 256 + r * 128
                nisa.dma_copy(dst=h_res[0:128, t2, r, 0:D], src=h8[rn:rn + 128, 0:D])
                nisa.dma_copy(dst=nlse_res[0:128, t2, r:r + 1], src=neg_lse[rn:rn + 128, 0:1])
                nisa.dma_copy(dst=glse_res[0:128, t2, r:r + 1], src=g_lse_s[rn:rn + 128, 0:1])
                nisa.dma_copy(dst=yf_res[0:128, t2, r:r + 1], src=y_f[rn:rn + 128, 0:1])
                nisa.dma_copy(dst=gly_res[0:128, t2, r:r + 1], src=g_ly_s[rn:rn + 128, 0:1])

        iota_512 = nl.ndarray((128, BV), dtype=nl.float32, buffer=nl.sbuf)
        nisa.iota(dst=iota_512, pattern=[[1, BV]], offset=0, channel_multiplier=0)

        def _do_chunk(v_off, width, blk_idx):
            nbv = width // 128
            col_v = nl.ndarray((128, width), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=col_v, data=iota_512[0:128, 0:width], op0=nl.add, operand0=float(v_off))
            G8_all = nl.ndarray((128, NT2, 2, width), dtype=nl.float8_e5m2, buffer=nl.sbuf)
            for t2 in nl.affine_range(NT2):
                for r in nl.affine_range(2):
                    rn = t2 * 256 + r * 128
                    mb = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.dma_copy(dst=mb, src=m_all[rn:rn + 128, blk_idx:blk_idx + 1])
                    ep = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation(dst=ep, op=nl.exp, data=mb, bias=nlse_res[0:128, t2, r:r + 1])
                    sc_b = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=sc_b, data1=glse_res[0:128, t2, r:r + 1], data2=ep, op=nl.multiply)

                    e8_b = nl.ndarray((128, width), dtype=nl.float8_e4m3, buffer=nl.sbuf)
                    nisa.dma_copy(dst=e8_b, src=e8_all[rn:rn + 128, v_off:v_off + width])
                    Gs = nl.ndarray((128, width), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation(dst=Gs, op=nl.copy, data=e8_b, scale=sc_b)

                    eqy = nl.ndarray((128, width), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=eqy, data=col_v, op0=nl.equal, operand0=yf_res[0:128, t2, r:r + 1])
                    nisa.scalar_tensor_tensor(dst=Gs, data=eqy, op0=nl.multiply,
                                              operand0=gly_res[0:128, t2, r:r + 1], op1=nl.add, operand1=Gs)
                    nisa.tensor_copy(dst=G8_all[0:128, t2, r, 0:width], src=Gs, engine=nisa.scalar_engine)

            for b in nl.affine_range(nbv):
                for j in nl.affine_range(n_d512):
                    dp = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.psum)
                    for t2 in nl.affine_range(NT2):
                        nisa.nc_matmul(dst=dp, stationary=G8_all[0:128, t2, :, b * 128:(b + 1) * 128],
                                       moving=h_res[0:128, t2, :, j * 512:(j + 1) * 512], perf_mode=_MPM.double_row)
                    out_b = nl.ndarray((128, 512), dtype=dW_dt, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=out_b, data=dp, op0=nl.multiply, operand0=isg_v)
                    nisa.dma_copy(dst=dW[v_off + b * 128:v_off + (b + 1) * 128, j * 512:(j + 1) * 512], src=out_b)

        # Evenly shard full GB=1024 blocks across LNC=2 NCs
        g_loc = n_g // n_prgs
        g0_nc = prg_id * g_loc
        for gi in nl.sequential_range(g_loc):
            bi = g0_nc + gi
            v0 = bi * GB
            for sub in range(G):
                _do_chunk(v0 + sub * BV, BV, bi)
        # Split remaining n_left*BV + rem_v evenly across NCs (e.g. rem_v=256 -> 128 per NC!)
        if n_left > 0:
            bv_loc = BV // n_prgs
            for k in range(n_left):
                _do_chunk(n_g * GB + k * BV + prg_id * bv_loc, bv_loc, n_g + k)
        if rem_v > 0:
            rem_loc = rem_v // n_prgs
            _do_chunk(n_g * GB + n_left * BV + prg_id * rem_loc, rem_loc, n_g + n_left)
        return dW

    @nki_serial.serial
    @nki.jit
    def nki_sum_w_e5m2(x_wm, M: int, W_in: int, scale: float):
        """LNC=2 grid=[2] zero-HBM-intermediate sum of (W_in*M, D) float8_e5m2 -> (M, D) bfloat16."""
        WM, D = x_wm.shape
        n_prgs = nl.num_programs(0)
        prg_id = nl.program_id(0)
        D_loc = D // n_prgs
        d_off = prg_id * D_loc
        n_m128 = M // 128
        rem_m = M - n_m128 * 128

        out = nl.ndarray((M, D), dtype=nl.bfloat16, buffer=nl.shared_hbm)

        def _do_rows(m0, bm):
            acc = nl.ndarray((bm, D_loc), dtype=nl.float32, buffer=nl.sbuf)
            nisa.memset(dst=acc, value=0.0)
            for wi in nl.sequential_range(W_in):
                t_e = nl.ndarray((bm, D_loc), dtype=nl.float8_e5m2, buffer=nl.sbuf)
                nisa.dma_copy(dst=t_e, src=x_wm[wi * M + m0:wi * M + m0 + bm, d_off:d_off + D_loc])
                t_f = nl.ndarray((bm, D_loc), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=t_f, src=t_e, engine=nisa.scalar_engine)
                nisa.tensor_tensor(dst=acc, data1=acc, data2=t_f, op=nl.add)
            out_b = nl.ndarray((bm, D_loc), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=out_b, data=acc, op0=nl.multiply, operand0=scale)
            nisa.dma_copy(dst=out[m0:m0 + bm, d_off:d_off + D_loc], src=out_b)

        for mi in nl.sequential_range(n_m128):
            _do_rows(mi * 128, 128)
        if rem_m > 0:
            _do_rows(n_m128 * 128, rem_m)
        return out

    @nki_serial.serial
    @nki.jit
    def nki_transpose_f8(W8):
        """LNC=2 grid=[2] 3-engine balanced transpose (V, D) e4m3 -> (D, V) e4m3 (~1.2ms, replaces 10.6ms headT8 all_gather!)."""
        V, D = W8.shape
        n_prgs = nl.num_programs(0)
        prg_id = nl.program_id(0)
        V_loc = V // n_prgs
        v_base = prg_id * V_loc
        BV = 512
        n_bv = V_loc // BV
        rem_v = V_loc - n_bv * BV
        n_bd = D // 512

        WT8 = nl.ndarray((D, V), dtype=nl.float8_e4m3, buffer=nl.shared_hbm)

        def _do_v(v0, bv):
            nb_v = bv // 128
            for di in nl.affine_range(n_bd):
                d0 = di * 512
                wt8 = nl.ndarray((128, 4, bv), dtype=nl.float8_e4m3, buffer=nl.sbuf)
                for rv in nl.affine_range(nb_v):
                    w_e = nl.ndarray((128, 512), dtype=nl.float8_e4m3, buffer=nl.sbuf)
                    nisa.dma_copy(dst=w_e, src=W8[v0 + rv * 128:v0 + (rv + 1) * 128, d0:d0 + 512])
                    w_bf = nl.ndarray((128, 512), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=w_bf, src=w_e, engine=nisa.vector_engine)
                    for s in nl.affine_range(4):
                        tp = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                        nisa.nc_transpose(dst=tp, data=w_bf[0:128, s * 128:(s + 1) * 128])
                        nisa.tensor_copy(dst=wt8[0:128, s, rv * 128:(rv + 1) * 128], src=tp, engine=nisa.scalar_engine)
                for s in nl.affine_range(4):
                    nisa.dma_copy(dst=WT8[d0 + s * 128:d0 + (s + 1) * 128, v0:v0 + bv], src=wt8[0:128, s, 0:bv])

        for vi in nl.sequential_range(n_bv):
            _do_v(v_base + vi * BV, BV)
        if rem_v > 0:
            _do_v(v_base + n_bv * BV, rem_v)
        return WT8

    @nki_serial.serial
    @nki.jit
    def nki_local_attn_bwd_f8(q_td, k_td, v_td, m_ht, inv_l_ht, D_ht, do_td, s_da_1, inv_da_1, H: int, T: int, window: int):
        """RFT=1+RHYP=1: LNC=2 grid=[2] FP8 e5m2 double_row Local Flash-Attention BWD (ALL 5 matmuls 2x PE, dma_transpose,
        ring dq, qcache, direct (T, H*hd) layout!)."""
        hd = k_td.shape[1] // H
        n_prgs = nl.num_programs(0)
        prg_id = nl.program_id(0)
        H_loc = H // n_prgs
        h_off = prg_id * H_loc
        BK = 512
        nb_k = 4
        n_q_win = (window + BK) // 128

        dq_out = nl.ndarray((T, H * hd), dtype=nl.float32, buffer=nl.shared_hbm)
        dk_out = nl.ndarray((T, H * hd), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        dv_out = nl.ndarray((T, H * hd), dtype=nl.bfloat16, buffer=nl.shared_hbm)

        s_da = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        inv_da = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=s_da, src=s_da_1.ap(pattern=[[0, 128], [1, 1]], offset=0))
        nisa.dma_copy(dst=inv_da, src=inv_da_1.ap(pattern=[[0, 128], [1, 1]], offset=0))
        inv_dv = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=inv_dv, data=inv_da, op0=nl.multiply, operand0=1.0 / 16.0)

        row_iota = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.iota(dst=row_iota, pattern=[[1, 1]], offset=0, channel_multiplier=1)

        for _lh in nl.sequential_range(H_loc):
            h_idx = h_off + _lh
            ring = {}
            qcache = {}
            for _ki in range(T // BK):
                k_off = _ki * BK
                K_T8 = nl.ndarray((128, 2, BK), dtype=nl.float8_e5m2, buffer=nl.sbuf)
                V_T8 = nl.ndarray((128, 2, BK), dtype=nl.float8_e5m2, buffer=nl.sbuf)
                K_8 = nl.ndarray((128, nb_k, hd), dtype=nl.float8_e5m2, buffer=nl.sbuf)
                for kb in nl.affine_range(nb_k):
                    k_row = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                    v_row = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.dma_copy(dst=k_row, src=k_td[k_off + kb * 128:k_off + (kb + 1) * 128, h_idx * hd:(h_idx + 1) * hd])
                    nisa.dma_copy(dst=v_row, src=v_td[k_off + kb * 128:k_off + (kb + 1) * 128, h_idx * hd:(h_idx + 1) * hd])
                    nisa.tensor_copy(dst=K_8[0:128, kb, 0:hd], src=k_row, engine=nisa.vector_engine)
                    for dt in nl.affine_range(2):
                        tp_k = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                        tp_v = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                        nisa.nc_transpose(dst=tp_k, data=k_row[0:128, dt * 128:(dt + 1) * 128])
                        nisa.nc_transpose(dst=tp_v, data=v_row[0:128, dt * 128:(dt + 1) * 128])
                        nisa.tensor_copy(dst=K_T8[0:128, dt, kb * 128:(kb + 1) * 128], src=tp_k, engine=nisa.scalar_engine)
                        nisa.tensor_copy(dst=V_T8[0:128, dt, kb * 128:(kb + 1) * 128], src=tp_v, engine=nisa.vector_engine)

                dvT_acc = nl.ndarray((128, 2, BK), dtype=nl.float32, buffer=nl.sbuf)
                dkT_acc = nl.ndarray((128, 2, BK), dtype=nl.float32, buffer=nl.sbuf)
                nisa.memset(dst=dvT_acc, value=0.0)
                nisa.memset(dst=dkT_acc, value=0.0)

                n_q_eff = min(n_q_win, (T - k_off) // 128)
                for g0 in range(0, n_q_eff, _QG):
                    grp = list(range(g0, min(g0 + _QG, n_q_eff)))
                    n_g = len(grp)
                    P_g = nl.ndarray((128, n_g, BK), dtype=nl.float8_e5m2, buffer=nl.sbuf)
                    DS_g = nl.ndarray((128, n_g, BK), dtype=nl.float8_e5m2, buffer=nl.sbuf)
                    DO_g = nl.ndarray((128, n_g, hd), dtype=nl.float8_e5m2, buffer=nl.sbuf)
                    Q_g = nl.ndarray((128, n_g, hd), dtype=nl.float8_e5m2, buffer=nl.sbuf)
                    KB_l = []
                    for ti, dq_i in enumerate(grp):
                        q_rel = dq_i * 128
                        kb_lo = max(0, dq_i - window // 128)
                        kb_hi = min(nb_k, dq_i + 1)
                        c0, c1 = kb_lo * 128, kb_hi * 128
                        _jq = (k_off + q_rel) // 128
                        if _jq in qcache:
                            q_8, do_s8, q_T8, do_T8, D_qs, neg_m = qcache[_jq]
                        else:
                            _rq = k_off + q_rel
                            _rs = h_idx * T + _rq
                            q_bf = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                            do_bf = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                            nisa.dma_copy(dst=q_bf, src=q_td[_rq:_rq + 128, h_idx * hd:(h_idx + 1) * hd])
                            nisa.dma_copy(dst=do_bf, src=do_td[_rq:_rq + 128, h_idx * hd:(h_idx + 1) * hd])
                            q_8 = nl.ndarray((128, hd), dtype=nl.float8_e5m2, buffer=nl.sbuf)
                            do_s8 = nl.ndarray((128, hd), dtype=nl.float8_e5m2, buffer=nl.sbuf)
                            nisa.tensor_copy(dst=q_8, src=q_bf, engine=nisa.vector_engine)
                            nisa.activation(dst=do_s8, op=nl.copy, data=do_bf, scale=s_da)
                            q_T8 = nl.ndarray((128, 2, 128), dtype=nl.float8_e5m2, buffer=nl.sbuf)
                            do_T8 = nl.ndarray((128, 2, 128), dtype=nl.float8_e5m2, buffer=nl.sbuf)
                            for dt in nl.affine_range(2):
                                tp_q = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                                tp_do = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                                nisa.nc_transpose(dst=tp_q, data=q_bf[0:128, dt * 128:(dt + 1) * 128])
                                nisa.nc_transpose(dst=tp_do, data=do_bf[0:128, dt * 128:(dt + 1) * 128])
                                nisa.tensor_copy(dst=q_T8[0:128, dt, 0:128], src=tp_q, engine=nisa.vector_engine)
                                nisa.activation(dst=do_T8[0:128, dt, 0:128], op=nl.copy, data=tp_do, scale=s_da)
                            m_q = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                            il_q = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                            D_q = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                            nisa.dma_copy(dst=m_q, src=m_ht[_rs:_rs + 128, 0:1])
                            nisa.dma_copy(dst=il_q, src=inv_l_ht[_rs:_rs + 128, 0:1])
                            nisa.dma_copy(dst=D_q, src=D_ht[_rs:_rs + 128, 0:1])
                            D_qs = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                            nisa.tensor_tensor(dst=D_qs, data1=D_q, data2=s_da, op=nl.multiply)
                            neg_m = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                            nisa.activation(dst=neg_m, op=nl.log, data=il_q)
                            nisa.tensor_tensor(dst=neg_m, data1=neg_m, data2=m_q, op=nl.subtract)
                            nisa.tensor_scalar(dst=neg_m, data=neg_m, op0=nl.add, operand0=2.772588722239781)
                            qcache[_jq] = (q_8, do_s8, q_T8, do_T8, D_qs, neg_m)
                        nisa.tensor_copy(dst=Q_g[0:128, ti, 0:hd], src=q_8, engine=nisa.vector_engine)
                        nisa.tensor_copy(dst=DO_g[0:128, ti, 0:hd], src=do_s8, engine=nisa.scalar_engine)
                        KB_l.append((kb_lo, kb_hi))

                        s_p = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.psum)
                        dp_p = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.psum)
                        nisa.nc_matmul(dst=s_p[0:128, c0:c1], stationary=q_T8,
                                       moving=K_T8[0:128, 0:2, c0:c1], perf_mode=_MPM.double_row)
                        nisa.nc_matmul(dst=dp_p[0:128, c0:c1], stationary=do_T8,
                                       moving=V_T8[0:128, 0:2, c0:c1], perf_mode=_MPM.double_row)
                        is_edge = (dq_i < nb_k) or (dq_i >= window // 128)
                        p_s = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
                        if is_edge:
                            b0 = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                            b1 = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                            nisa.tensor_scalar(dst=b0, data=row_iota, op0=nl.add, operand0=float(q_rel - window - c0))
                            nisa.tensor_scalar(dst=b1, data=row_iota, op0=nl.add, operand0=float(q_rel - c0))
                            s_s = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.sbuf)
                            nisa.range_select(dst=s_s[0:128, c0:c1], on_true_tile=s_p[0:128, c0:c1],
                                              comp_op0=nl.greater, comp_op1=nl.less_equal,
                                              bound0=b0, bound1=b1, range_start=0, on_false_value=-3.4028235e+38)
                            nisa.activation(dst=p_s[0:128, c0:c1], op=nl.exp, data=s_s[0:128, c0:c1], bias=neg_m)
                        else:
                            nisa.activation(dst=p_s[0:128, c0:c1], op=nl.exp, data=s_p[0:128, c0:c1], bias=neg_m)
                        if c0 > 0 or c1 < BK:
                            nisa.memset(dst=P_g[0:128, ti, 0:BK], value=0.0)
                            nisa.memset(dst=DS_g[0:128, ti, 0:BK], value=0.0)
                        nisa.tensor_copy(dst=P_g[0:128, ti, c0:c1], src=p_s[0:128, c0:c1])

                        ds_b = nl.ndarray((128, BK), dtype=nl.bfloat16, buffer=nl.sbuf)
                        nisa.scalar_tensor_tensor(dst=ds_b[0:128, c0:c1], data=dp_p[0:128, c0:c1],
                                                  op0=nl.subtract, operand0=D_qs, op1=nl.multiply, operand1=p_s[0:128, c0:c1])
                        nisa.tensor_copy(dst=DS_g[0:128, ti, c0:c1], src=ds_b[0:128, c0:c1], engine=nisa.scalar_engine)

                        ds_T8 = nl.ndarray((128, nb_k, 128), dtype=nl.float8_e5m2, buffer=nl.sbuf)
                        for kb in range(kb_lo, kb_hi):
                            tp_ds = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                            nisa.nc_transpose(dst=tp_ds, data=ds_b[0:128, kb * 128:(kb + 1) * 128])
                            nisa.tensor_copy(dst=ds_T8[0:128, kb, 0:128], src=tp_ds,
                                             engine=(nisa.scalar_engine if (kb % 2 == 0) else nisa.vector_engine))
                        dq_p = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.psum)
                        kb_c = kb_lo
                        while kb_c + 2 <= kb_hi:
                            nisa.nc_matmul(dst=dq_p, stationary=ds_T8[0:128, kb_c:kb_c + 2, 0:128],
                                           moving=K_8[0:128, kb_c:kb_c + 2, 0:hd], perf_mode=_MPM.double_row)
                            kb_c += 2
                        if kb_c < kb_hi:
                            nisa.nc_matmul(dst=dq_p, stationary=ds_T8[0:128, kb_c, 0:128],
                                           moving=K_8[0:128, kb_c, 0:hd])
                        if _jq not in ring:
                            ring[_jq] = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.sbuf)
                            nisa.tensor_copy(dst=ring[_jq], src=dq_p)
                        else:
                            nisa.tensor_tensor(dst=ring[_jq], data1=ring[_jq], data2=dq_p, op=nl.add)

                    pairs = [(pi, min(KB_l[pi][0], KB_l[pi + 1][0]) * 128, max(KB_l[pi][1], KB_l[pi + 1][1]) * 128)
                             for pi in range(0, n_g - 1, 2)]
                    pairs.sort(key=lambda x: -(x[2] - x[1]))
                    has_odd = (n_g % 2 == 1)
                    u0 = min([p_[1] for p_ in pairs] + ([KB_l[-1][0] * 128] if has_odd else []))
                    u1 = max([p_[2] for p_ in pairs] + ([KB_l[-1][1] * 128] if has_odd else []))
                    for c in range(2):
                        for src_g, mov_g, acc in ((DO_g, P_g, dvT_acc), (Q_g, DS_g, dkT_acc)):
                            tp = nl.ndarray((128, BK), dtype=nl.float32, buffer=nl.psum)
                            for pi, a0, a1 in pairs:
                                nisa.nc_matmul(dst=tp[0:128, a0:a1],
                                               stationary=src_g[0:128, pi:pi + 2, c * 128:(c + 1) * 128],
                                               moving=mov_g[0:128, pi:pi + 2, a0:a1], perf_mode=_MPM.double_row)
                            if has_odd:
                                pi = n_g - 1
                                a0, a1 = KB_l[pi][0] * 128, KB_l[pi][1] * 128
                                nisa.nc_matmul(dst=tp[0:128, a0:a1],
                                               stationary=src_g[0:128, pi, c * 128:(c + 1) * 128],
                                               moving=mov_g[0:128, pi, a0:a1])
                            nisa.tensor_tensor(dst=acc[0:128, c, u0:u1], data1=acc[0:128, c, u0:u1],
                                               data2=tp[0:128, u0:u1], op=nl.add)

                for kb in nl.affine_range(nb_k):
                    dk_b = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                    dv_b = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                    for c in range(2):
                        tp_k = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.psum)
                        tp_v = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.psum)
                        nisa.nc_transpose(dst=tp_k, data=dkT_acc[0:128, c, kb * 128:(kb + 1) * 128])
                        nisa.nc_transpose(dst=tp_v, data=dvT_acc[0:128, c, kb * 128:(kb + 1) * 128])
                        nisa.activation(dst=dk_b[0:128, c * 128:(c + 1) * 128], op=nl.copy, data=tp_k, scale=inv_dv)
                        nisa.activation(dst=dv_b[0:128, c * 128:(c + 1) * 128], op=nl.copy, data=tp_v, scale=inv_dv)
                    _r0 = k_off + kb * 128
                    nisa.dma_copy(dst=dk_out[_r0:_r0 + 128, h_idx * hd:(h_idx + 1) * hd], src=dk_b)
                    nisa.dma_copy(dst=dv_out[_r0:_r0 + 128, h_idx * hd:(h_idx + 1) * hd], src=dv_b)

                for _j in sorted(ring):
                    if _j * 128 < k_off + BK:
                        dq_s = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.activation(dst=dq_s, op=nl.copy, data=ring.pop(_j), scale=inv_dv)
                        nisa.dma_copy(dst=dq_out[_j * 128:_j * 128 + 128, h_idx * hd:(h_idx + 1) * hd], src=dq_s)
                        qcache.pop(_j, None)
            for _j in sorted(ring):
                dq_s = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=dq_s, op=nl.copy, data=ring.pop(_j), scale=inv_dv)
                nisa.dma_copy(dst=dq_out[_j * 128:_j * 128 + 128, h_idx * hd:(h_idx + 1) * hd], src=dq_s)
        return dq_out, dk_out, dv_out

    @nki_serial.serial
    @nki.jit
    def nki_local_attn_fwd_f8(q_td, k_td, v_td, H: int, T: int, window: int):
        """RFT=1+RHYP=1: LNC=2 grid=[2] 1-pass FP8 e5m2 double_row Local Flash-Attention FWD with K/V SBUF cache
        (1x Q@K^T + 1x P@V in 2x PE = 3x fewer PE cycles than 2-pass BF16, direct (T, H*hd) layout!)."""
        hd = q_td.shape[1] // H
        n_prgs = nl.num_programs(0)
        prg_id = nl.program_id(0)
        H_loc = H // n_prgs
        h_off = prg_id * H_loc
        BK = 512
        R = 4
        nb_k = 4
        n_w_blks = window // BK + 1

        o_bf16 = nl.ndarray((T, H * hd), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        o_f32 = nl.ndarray((T, H * hd), dtype=nl.float32, buffer=nl.shared_hbm)
        m_out = nl.ndarray((H * T, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        inv_l_out = nl.ndarray((H * T, 1), dtype=nl.float32, buffer=nl.shared_hbm)

        row_iota = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.iota(dst=row_iota, pattern=[[1, 1]], offset=0, channel_multiplier=1)

        for _lh in nl.sequential_range(H_loc):
            h_idx = h_off + _lh
            q_head = h_idx * T
            KTc, Vc = {}, {}
            for _gi in range(T // BK):
                for _old in [x for x in KTc if x < _gi]:
                    KTc.pop(_old); Vc.pop(_old)
                g_off = _gi * BK
                q_idx = q_head + g_off
                blocks = [dk for dk in range(n_w_blks) if window - g_off - dk * BK < BK]

                Q_T8 = nl.ndarray((128, R, 2, 128), dtype=nl.float8_e5m2, buffer=nl.sbuf)
                for r in nl.affine_range(R):
                    q_row = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.dma_copy(dst=q_row, src=q_td[g_off + r * 128:g_off + (r + 1) * 128, h_idx * hd:(h_idx + 1) * hd])
                    for dt in nl.affine_range(2):
                        qt_b = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                        nisa.dma_transpose(dst=qt_b, src=q_row[0:128, dt * 128:(dt + 1) * 128])
                        nisa.tensor_copy(dst=Q_T8[0:128, r, dt, 0:128], src=qt_b, engine=nisa.scalar_engine)

                for dk in blocks:
                    if _gi + dk in KTc:
                        continue
                    KTc[_gi + dk] = nl.ndarray((128, 2, BK), dtype=nl.float8_e5m2, buffer=nl.sbuf)
                    Vc[_gi + dk] = nl.ndarray((128, nb_k, hd), dtype=nl.float8_e5m2, buffer=nl.sbuf)
                    for kb in nl.affine_range(nb_k):
                        t0 = g_off + dk * BK + kb * 128 - window
                        k_row = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                        v_row = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                        if t0 < 0:
                            nisa.memset(dst=k_row, value=0.0)
                            nisa.memset(dst=v_row, value=0.0)
                        if t0 + 128 > 0:
                            j0 = max(0, -t0)
                            nisa.dma_copy(dst=k_row[j0:128, 0:hd], src=k_td[t0 + j0:t0 + 128, h_idx * hd:(h_idx + 1) * hd])
                            nisa.dma_copy(dst=v_row[j0:128, 0:hd], src=v_td[t0 + j0:t0 + 128, h_idx * hd:(h_idx + 1) * hd])
                        nisa.tensor_copy(dst=Vc[_gi + dk][0:128, kb, 0:hd], src=v_row, engine=nisa.vector_engine)
                        for dt in nl.affine_range(2):
                            kt_b = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                            nisa.dma_transpose(dst=kt_b, src=k_row[0:128, dt * 128:(dt + 1) * 128])
                            nisa.tensor_copy(dst=KTc[_gi + dk][0:128, dt, kb * 128:(kb + 1) * 128], src=kt_b, engine=nisa.scalar_engine)

                m_acc = nl.ndarray((128, R), dtype=nl.float32, buffer=nl.sbuf)
                l_acc = nl.ndarray((128, R), dtype=nl.float32, buffer=nl.sbuf)
                o_acc = nl.ndarray((128, R, hd), dtype=nl.float32, buffer=nl.sbuf)
                nisa.memset(dst=m_acc, value=-1e20)
                nisa.memset(dst=l_acc, value=0.0)
                nisa.memset(dst=o_acc, value=0.0)

                for dk in blocks:
                    for r in range(R):
                        kb_lo = max(0, r - dk * nb_k)
                        kb_hi = min(nb_k, r + window // 128 - dk * nb_k + 1)
                        if kb_lo >= kb_hi:
                            continue
                        c0, c1 = kb_lo * 128, kb_hi * 128
                        nb_sub = kb_hi - kb_lo
                        k_sub = c1 - c0
                        k_sub_real = g_off + dk * BK + c0 - window
                        q_min = g_off + r * 128
                        q_max = q_min + 127
                        all_valid = (k_sub_real >= 0) and (k_sub_real > q_max - window) and (k_sub_real + k_sub - 1 <= q_min)

                        s_p = nl.ndarray((128, k_sub), dtype=nl.float32, buffer=nl.psum)
                        nisa.nc_matmul(dst=s_p, stationary=Q_T8[0:128, r, 0:2, 0:128],
                                       moving=KTc[_gi + dk][0:128, 0:2, c0:c1], perf_mode=_MPM.double_row)
                        mc = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                        if all_valid:
                            nisa.tensor_reduce(dst=mc, op=nl.maximum, data=s_p, axis=1)
                            s_in = s_p
                        else:
                            b0 = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                            nisa.tensor_scalar(dst=b0, data=row_iota, op0=nl.add, operand0=float(r * 128 - dk * BK - c0),
                                               op1=nl.maximum, operand1=float(window - 1 - g_off - dk * BK - c0))
                            b1 = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                            nisa.tensor_scalar(dst=b1, data=row_iota, op0=nl.add, operand0=float(r * 128 + window - dk * BK - c0))
                            s_s = nl.ndarray((128, k_sub), dtype=nl.float32, buffer=nl.sbuf)
                            nisa.range_select(dst=s_s, on_true_tile=s_p, comp_op0=nl.greater, comp_op1=nl.less_equal,
                                              bound0=b0, bound1=b1, reduce_res=mc, reduce_op=nl.maximum,
                                              range_start=0, on_false_value=-3.4028235e+38)
                            s_in = s_s

                        m_new = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_tensor(dst=m_new, data1=m_acc[0:128, r:r + 1], data2=mc, op=nl.maximum)
                        neg_m = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_scalar(dst=neg_m, data=m_new, op0=nl.multiply, operand0=-1.0)
                        a_old = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.activation(dst=a_old, op=nl.exp, data=m_acc[0:128, r:r + 1], bias=neg_m)
                        nisa.tensor_copy(dst=m_acc[0:128, r:r + 1], src=m_new, engine=nisa.scalar_engine)

                        e_s = nl.ndarray((128, k_sub), dtype=nl.float32, buffer=nl.sbuf)
                        sc_l = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.activation_reduce(dst=e_s, op=nl.exp, data=s_in, bias=neg_m,
                                               reduce_op=nl.add, reduce_res=sc_l)
                        nisa.tensor_scalar(dst=l_acc[0:128, r:r + 1], data=l_acc[0:128, r:r + 1],
                                           op0=nl.multiply, operand0=a_old, op1=nl.add, operand1=sc_l)

                        e_b = nl.ndarray((128, k_sub), dtype=nl.bfloat16, buffer=nl.sbuf)
                        nisa.activation(dst=e_b, op=nl.copy, data=e_s, scale=16.0)
                        e_T8 = nl.ndarray((128, nb_sub, 128), dtype=nl.float8_e5m2, buffer=nl.sbuf)
                        for kb_i in range(nb_sub):
                            et_b = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                            nisa.dma_transpose(dst=et_b, src=e_b[0:128, kb_i * 128:(kb_i + 1) * 128])
                            nisa.tensor_copy(dst=e_T8[0:128, kb_i, 0:128], src=et_b, engine=nisa.scalar_engine)

                        o_p = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.psum)
                        kb_i = 0
                        while kb_i + 2 <= nb_sub:
                            nisa.nc_matmul(dst=o_p, stationary=e_T8[0:128, kb_i:kb_i + 2, 0:128],
                                           moving=Vc[_gi + dk][0:128, kb_lo + kb_i:kb_lo + kb_i + 2, 0:hd],
                                           perf_mode=_MPM.double_row)
                            kb_i += 2
                        if kb_i < nb_sub:
                            nisa.nc_matmul(dst=o_p, stationary=e_T8[0:128, kb_i, 0:128],
                                           moving=Vc[_gi + dk][0:128, kb_lo + kb_i, 0:hd])
                        nisa.scalar_tensor_tensor(dst=o_acc[0:128, r, 0:hd], data=o_acc[0:128, r, 0:hd],
                                                  op0=nl.multiply, operand0=a_old, op1=nl.add, operand1=o_p)

                for r in nl.affine_range(R):
                    inv_l = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.reciprocal(dst=inv_l, data=l_acc[0:128, r:r + 1])
                    inv_lo = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=inv_lo, data=inv_l, op0=nl.multiply, operand0=1.0 / 16.0)
                    of = nl.ndarray((128, hd), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation(dst=of, op=nl.copy, data=o_acc[0:128, r, 0:hd], scale=inv_lo)
                    ob = nl.ndarray((128, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=ob, src=of, engine=nisa.scalar_engine)
                    _r0 = g_off + r * 128
                    nisa.dma_copy(dst=o_f32[_r0:_r0 + 128, h_idx * hd:(h_idx + 1) * hd], src=of)
                    nisa.dma_copy(dst=o_bf16[_r0:_r0 + 128, h_idx * hd:(h_idx + 1) * hd], src=ob)
                    nisa.dma_copy(dst=m_out[q_idx + r * 128:q_idx + (r + 1) * 128, 0:1], src=m_acc[0:128, r:r + 1])
                    nisa.dma_copy(dst=inv_l_out[q_idx + r * 128:q_idx + (r + 1) * 128, 0:1], src=inv_l)
        return o_bf16, o_f32, m_out, inv_l_out

    _KERNELS = (nki_local_attn_fwd_all, nki_local_attn_bwd_all, nki_ce_onepass_dyn, nki_short_ce_top8_kernel,
                nki_ce_onepass_tg if (_CG > 1 or _CX) else nki_ce_onepass_t, nki_short_ce_top8_t, (nki_local_attn_fwd_2c if os.environ.get("TNF", "0") == "1" else nki_local_attn_fwd_2p), nki_ce_top_bwd, nki_lin_bwd_dx, nki_rope_rows, nki_take_i32, nki_short_ce_top8_ty,
                nki_ce_onepass_tg_f8, nki_short_ce_top8_f8, nki_short_ce_dws_f8,
                nki_ce_onepass_tg_f8_save, nki_rare_ce_dw_f8, nki_sum_w_e5m2,
                nki_transpose_f8, nki_local_attn_bwd_f8, nki_local_attn_fwd_f8)
    return _KERNELS
