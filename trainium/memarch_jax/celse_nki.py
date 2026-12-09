"""Злите NKI-ядро CE-оцінок ptr (чесний LNC=2): для кожного чанка словника c і рядка n — m = max_v z,
s = Σ_v exp(z − m), z = h·W_cᵀ (bf16·bf16, f32-накопичення в PSUM).

Виправлення LNC=2 (23.11):
  • Шардування чанків словника NC по логічних ядрах через nl.program_id(0) / nl.num_programs(0) (сітка [2]):
    NC0 рахує чанки 0..NC//2−1, NC1 рахує NC//2..NC−1 — нуль гонки запису в shared_hbm, удвічі менше
    читання WT і вдвічі менше обчислень (10.50 мс → 5.26 мс у perfsim).
  • Суцільна розкладка виходів (NC, 128, N//128) замість (NC, N, 1) — прибирає DMA 128×1."""
import os
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
import jax
import jax.numpy as jnp
import numpy as np
import nki, nki.language as nl, nki.isa as nisa
from . import nki_serial

TN = 456   # стовпців на одне множення (16416 = 36·456; ≤ 512 f32 = один банк PSUM)


@nki_serial.serial      # паралельні потоки run_jobs: трасування NKI — глобальний стан (nki_serial)
@nki.jit
def ce_ms2(hT, WT):
    """Однопрохідне LNC=2 (RCE=2): логіти лишаються в PSUM; на кожен блок TN — m_b = max (DVE, прямо з PSUM) і
    s_b = Σ exp(z − m_b) (ACT, прямо з PSUM, f32-сума); наприкінці рядка-тайла M = max m_b, s = Σ s_b·exp(m_b − M).
    Повертає суцільні тайли (NC, 128, N//128) для M і s без 128×1 DMA і без гонки між ядрами LNC=2."""
    D, N = hT.shape
    NC, _, C = WT.shape
    NR = N // 128
    n_prgs = nl.num_programs(0)
    prg_id = nl.program_id(0)
    nc_loc = NC // n_prgs
    c_off = prg_id * nc_loc
    use_hyp = (os.environ.get("RHYP", "0") == "1" and NR % 2 == 0 and C >= 512)
    tn = 512 if use_hyp else TN
    NT_full = C // tn
    rem_c = C - NT_full * tn
    NT = NT_full + (1 if rem_c > 0 else 0)

    m_out = nl.ndarray((NC, 128, NR), dtype=nl.float32, buffer=nl.shared_hbm)
    s_out = nl.ndarray((NC, 128, NR), dtype=nl.float32, buffer=nl.shared_hbm)
    for lc in nl.sequential_range(nc_loc):
        c = c_off + lc
        wb = nl.ndarray((128, C), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=wb, src=WT[c])
        m_all = nl.ndarray((128, NR), dtype=nl.float32, buffer=nl.sbuf)
        s_all = nl.ndarray((128, NR), dtype=nl.float32, buffer=nl.sbuf)
        if use_hyp:
            # RHYP=1: TN=512 (33 vs 36 tiles) + 2-row rt0/rt1 PSUM double-buffering with independent bf16 e0/e1
            # (100% exact full-131K vocab F32 reduce_res=sb; eliminates RAW bubbles across Tensor0/Vector0/Scalar0!)
            for rt2 in nl.affine_range(NR // 2):
                r0, r1 = rt2 * 2, rt2 * 2 + 1
                hb0 = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                hb1 = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=hb0, src=hT[:, r0 * 128:(r0 + 1) * 128])
                nisa.dma_copy(dst=hb1, src=hT[:, r1 * 128:(r1 + 1) * 128])
                nmb0 = nl.ndarray((128, NT), dtype=nl.float32, buffer=nl.sbuf)
                nmb1 = nl.ndarray((128, NT), dtype=nl.float32, buffer=nl.sbuf)
                sb0 = nl.ndarray((128, NT), dtype=nl.float32, buffer=nl.sbuf)
                sb1 = nl.ndarray((128, NT), dtype=nl.float32, buffer=nl.sbuf)
                e0 = nl.ndarray((128, tn), dtype=nl.bfloat16, buffer=nl.sbuf)
                e1 = nl.ndarray((128, tn), dtype=nl.bfloat16, buffer=nl.sbuf)
                for t in nl.affine_range(NT_full):
                    ps0 = nl.ndarray((128, tn), dtype=nl.float32, buffer=nl.psum)
                    ps1 = nl.ndarray((128, tn), dtype=nl.float32, buffer=nl.psum)
                    nisa.nc_matmul(dst=ps0, stationary=hb0, moving=wb[:, t * tn:(t + 1) * tn])
                    nisa.nc_matmul(dst=ps1, stationary=hb1, moving=wb[:, t * tn:(t + 1) * tn])
                    nisa.tensor_reduce(dst=nmb0[:, t:t + 1], op=nl.maximum, data=ps0, axis=1, negate=True)
                    nisa.tensor_reduce(dst=nmb1[:, t:t + 1], op=nl.maximum, data=ps1, axis=1, negate=True)
                    nisa.activation_reduce(dst=e0, op=nl.exp, data=ps0, reduce_op=nl.add, reduce_res=sb0[:, t:t + 1],
                                           bias=nmb0[:, t:t + 1])
                    nisa.activation_reduce(dst=e1, op=nl.exp, data=ps1, reduce_op=nl.add, reduce_res=sb1[:, t:t + 1],
                                           bias=nmb1[:, t:t + 1])
                if rem_c > 0:
                    c0 = NT_full * tn
                    ps0 = nl.ndarray((128, rem_c), dtype=nl.float32, buffer=nl.psum)
                    ps1 = nl.ndarray((128, rem_c), dtype=nl.float32, buffer=nl.psum)
                    nisa.nc_matmul(dst=ps0, stationary=hb0, moving=wb[:, c0:C])
                    nisa.nc_matmul(dst=ps1, stationary=hb1, moving=wb[:, c0:C])
                    nisa.tensor_reduce(dst=nmb0[:, NT_full:NT_full + 1], op=nl.maximum, data=ps0, axis=1, negate=True)
                    nisa.tensor_reduce(dst=nmb1[:, NT_full:NT_full + 1], op=nl.maximum, data=ps1, axis=1, negate=True)
                    er0 = nl.ndarray((128, rem_c), dtype=nl.bfloat16, buffer=nl.sbuf)
                    er1 = nl.ndarray((128, rem_c), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.activation_reduce(dst=er0, op=nl.exp, data=ps0, reduce_op=nl.add,
                                           reduce_res=sb0[:, NT_full:NT_full + 1], bias=nmb0[:, NT_full:NT_full + 1])
                    nisa.activation_reduce(dst=er1, op=nl.exp, data=ps1, reduce_op=nl.add,
                                           reduce_res=sb1[:, NT_full:NT_full + 1], bias=nmb1[:, NT_full:NT_full + 1])
                for ri, nmb, sb in ((r0, nmb0, sb0), (r1, nmb1, sb1)):
                    nM = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_reduce(dst=nM, op=nl.minimum, data=nmb, axis=1)
                    w = nl.ndarray((128, NT), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation(dst=w, op=nl.exp, data=nmb, bias=nM, scale=-1.0)
                    ws = nl.ndarray((128, NT), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=ws, data1=w, data2=sb, op=nl.multiply)
                    nisa.tensor_reduce(dst=s_all[:, ri:ri + 1], op=nl.add, data=ws, axis=1)
                    nisa.tensor_scalar(dst=m_all[:, ri:ri + 1], data=nM, op0=nl.multiply, operand0=-1.0)
        else:
            for rt in nl.affine_range(NR):
                hb = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=hb, src=hT[:, rt * 128:(rt + 1) * 128])
                nmb = nl.ndarray((128, NT), dtype=nl.float32, buffer=nl.sbuf)     # −m_b
                sb = nl.ndarray((128, NT), dtype=nl.float32, buffer=nl.sbuf)      # s_b
                for t in nl.affine_range(NT):
                    ps = nl.ndarray((128, TN), dtype=nl.float32, buffer=nl.psum)
                    nisa.nc_matmul(dst=ps, stationary=hb, moving=wb[:, t * TN:(t + 1) * TN])
                    nisa.tensor_reduce(dst=nmb[:, t:t + 1], op=nl.maximum, data=ps, axis=1, negate=True)
                    e = nl.ndarray((128, TN), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation_reduce(dst=e, op=nl.exp, data=ps, reduce_op=nl.add, reduce_res=sb[:, t:t + 1],
                                           bias=nmb[:, t:t + 1])
                nM = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)       # −M = min(−m_b)
                nisa.tensor_reduce(dst=nM, op=nl.minimum, data=nmb, axis=1)
                w = nl.ndarray((128, NT), dtype=nl.float32, buffer=nl.sbuf)       # exp(m_b − M) = exp(−(−m_b) + (−M))
                nisa.activation(dst=w, op=nl.exp, data=nmb, bias=nM, scale=-1.0)
                ws = nl.ndarray((128, NT), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=ws, data1=w, data2=sb, op=nl.multiply)
                nisa.tensor_reduce(dst=s_all[:, rt:rt + 1], op=nl.add, data=ws, axis=1)
                nisa.tensor_scalar(dst=m_all[:, rt:rt + 1], data=nM, op0=nl.multiply, operand0=-1.0)
        nisa.dma_copy(dst=m_out[c], src=m_all)
        nisa.dma_copy(dst=s_out[c], src=s_all)
    return m_out, s_out


def ce_lse_nki(hT, WT):
    """Виклик LNC=2 ядра ce_ms2[2] і перетворення (NC, 128, NR) → lse (NC, N) у f32."""
    from . import trunk_nki as _tr_nki
    NC = WT.shape[0]
    N = hT.shape[1]
    grid = 2 if NC % 2 == 0 else 1
    if _tr_nki.sim_active():
        NR = N // 128
        out_spec = (
            jax.ShapeDtypeStruct((NC, 128, NR), jnp.float32),
            jax.ShapeDtypeStruct((NC, 128, NR), jnp.float32),
        )
        def _sim_ce(h_a, w_a):
            m_o, s_o = nki.simulate(ce_ms2[grid])(np.asarray(h_a), np.asarray(w_a))
            return np.asarray(m_o, np.float32), np.asarray(s_o, np.float32)
        m_k, s_k = jax.pure_callback(_sim_ce, out_spec, hT, WT)
    else:
        m_k, s_k = ce_ms2[grid](hT, WT)
    return (jnp.log(s_k) + m_k).transpose(0, 2, 1).reshape(NC, N)
