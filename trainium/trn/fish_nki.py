"""NKI-ядра фішки (MoE на слово) для шару 0 — та сама математика, що fishsplit.apply2_fwd_with_r1 / bwd.

fwd_ffn (LNC=2, сітка [2]: фізичне ядро p рахує фішку p з двох фішок логічного ядра):
    a = xe·up (f32 PSUM) → r1 = relu(a)→bf16 → r2 = r1·r1 (bf16) → ye = r2·down (f32 PSUM) → y = ye·gw
  Вхід xT (El, d, N) bf16 (токени — вільна вісь), up (El, d, HF), down (El, HF, d), gwT (El, 128, N/128) f32
  (стовпець t — ваги токенів t·128 … t·128+127). Вихід y, ye (El, N, d) f32, r1T (El, HF, N) bf16.
  Плитка токенів TT; aᵀ рахується з up стаціонарним (128 d × 128 hf), тож r2ᵀ одразу має hf на розділах —
  стаціонарний операнд другого множення (без транспонування)."""
import os
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
import nki
import nki.language as nl
import nki.isa as nisa

from memarch_jax import nki_serial

TT = int(os.environ.get("FISH_NKI_TT", "512"))     # токенів на плитку (рухомий операнд першого множення)
DB = 512                                            # стовпців d на банк PSUM (f32)
BANKS = 8                                           # банків PSUM на розділ


@nki_serial.serial
@nki.jit
def fwd_ffn(xT, up, down, gwT):
    El, D, N = xT.shape
    HF = up.shape[2]
    KD, KH, ND = D // 128, HF // 128, D // DB
    NTT, SUB = N // TT, TT // 128
    GD = max(g_ for g_ in range(1, ND + 1) if ND % g_ == 0 and SUB * g_ <= BANKS)   # блоків d за прохід по hf
    y = nl.ndarray((El, N, D), dtype=nl.float32, buffer=nl.shared_hbm)
    ye = nl.ndarray((El, N, D), dtype=nl.float32, buffer=nl.shared_hbm)
    r1T = nl.ndarray((El, HF, N), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    e = nl.program_id(0)
    for t in nl.sequential_range(NTT):
        n0 = t * TT
        xs = nl.ndarray((128, KD, TT), dtype=nl.bfloat16, buffer=nl.sbuf)
        for k in nl.affine_range(KD):
            nisa.dma_copy(dst=xs[:, k, :], src=xT[e, k * 128:(k + 1) * 128, n0:n0 + TT])
        r2 = nl.ndarray((128, KH, TT), dtype=nl.bfloat16, buffer=nl.sbuf)
        HG = int(os.environ.get("FISH_NKI_HG", "4"))                                                                     # h-блоків разом (4 банки PSUM)
        for hg in nl.affine_range(KH // HG):
            ub = nl.ndarray((128, KD, HG * 128), dtype=nl.bfloat16, buffer=nl.sbuf)
            for k in nl.affine_range(KD):
                nisa.dma_copy(dst=ub[:, k, :], src=up[e, k * 128:(k + 1) * 128, hg * HG * 128:(hg + 1) * HG * 128])
            ps = nl.ndarray((128, HG, TT), dtype=nl.float32, buffer=nl.psum)
            for k in nl.affine_range(KD):
                for hh in nl.affine_range(HG):
                    nisa.nc_matmul(dst=ps[:, hh, :], stationary=ub[:, k, hh * 128:(hh + 1) * 128], moving=xs[:, k, :])
            for hh in nl.affine_range(HG):
                h = hg * HG + hh
                a_b = nl.ndarray((128, TT), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.tensor_copy(dst=a_b, src=ps[:, hh, :])                           # a → bf16 (як .astype(cdt))
                r1b = nl.ndarray((128, TT), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=r1b, data=a_b, op0=nl.maximum, operand0=0.0)  # relu
                nisa.dma_copy(dst=r1T[e, h * 128:(h + 1) * 128, n0:n0 + TT], src=r1b)
                nisa.tensor_tensor(dst=r2[:, h, :], data1=r1b, data2=r1b, op=nl.multiply)
        g = nl.ndarray((128, SUB), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=g, src=gwT[e, :, t * SUB:(t + 1) * SUB])
        gd = BANKS // SUB if os.environ.get("FISH_NKI_P2", "1") == "1" else GD
        passes, c_ = [], 0
        while c_ < ND:                                   # проходи по hf: блоки d групами ≤ gd (статично)
            passes.append((c_, min(gd, ND - c_)))
            c_ += gd
        for (b0, nb) in passes:
            po = nl.ndarray((128, SUB, nb, DB), dtype=nl.float32, buffer=nl.psum)
            for h in nl.affine_range(KH):
                dnb = nl.ndarray((128, nb, DB), dtype=nl.bfloat16, buffer=nl.sbuf)
                for j in nl.affine_range(nb):
                    nisa.dma_copy(dst=dnb[:, j, :], src=down[e, h * 128:(h + 1) * 128, (b0 + j) * DB:(b0 + j + 1) * DB])
                for s_ in nl.affine_range(SUB):
                    for j in nl.affine_range(nb):
                        nisa.nc_matmul(dst=po[:, s_, j, :], stationary=r2[:, h, s_ * 128:(s_ + 1) * 128],
                                       moving=dnb[:, j, :])
            for s_ in nl.affine_range(SUB):
                for j in nl.affine_range(nb):
                    c0 = (b0 + j) * DB
                    yes = nl.ndarray((128, DB), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=yes, src=po[:, s_, j, :])
                    nisa.dma_copy(dst=ye[e, n0 + s_ * 128:n0 + (s_ + 1) * 128, c0:c0 + DB], src=yes)
                    ys = nl.ndarray((128, DB), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=ys, data=yes, op0=nl.multiply, operand0=g[:, s_:s_ + 1])
                    nisa.dma_copy(dst=y[e, n0 + s_ * 128:n0 + (s_ + 1) * 128, c0:c0 + DB], src=ys)
    return y, ye, r1T


@nki_serial.serial
@nki.jit
def fwd_ffn_tm(xT, up, down, gwT):
    """Варіант з r1 у розкладці токенами вперед (El, N, HF), як у XLA-шляху: перше множення — x стаціонарний
    (128 d × 128 токенів, повторно для CG шматків hf поспіль), up рухомий (128 d × 512 hf); r2ᵀ для другого
    множення — транспонуванням на PE (128×128)."""
    El, D, N = xT.shape
    HF = up.shape[2]
    KD, KH, ND = D // 128, HF // 128, D // DB
    NTT, SUB = N // TT, TT // 128
    HC = HF // 512
    CG = int(os.environ.get("FISH_NKI_CG", "8"))      # шматків hf (по 512) на групу (банків PSUM)
    y = nl.ndarray((El, N, D), dtype=nl.float32, buffer=nl.shared_hbm)
    ye = nl.ndarray((El, N, D), dtype=nl.float32, buffer=nl.shared_hbm)
    r1o = nl.ndarray((El, N, HF), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    e = nl.program_id(0)
    groups, c_ = [], 0
    while c_ < HC:
        groups.append((c_, min(CG, HC - c_)))
        c_ += CG
    for t in nl.sequential_range(NTT):
        n0 = t * TT
        xs = nl.ndarray((128, KD, TT), dtype=nl.bfloat16, buffer=nl.sbuf)
        for k in nl.affine_range(KD):
            nisa.dma_copy(dst=xs[:, k, :], src=xT[e, k * 128:(k + 1) * 128, n0:n0 + TT])
        r2 = nl.ndarray((128, KH, TT), dtype=nl.bfloat16, buffer=nl.sbuf)      # r2ᵀ: hf на розділах
        for (c0, nc) in groups:
            ub = nl.ndarray((128, KD, nc * 512), dtype=nl.bfloat16, buffer=nl.sbuf)
            for k in nl.affine_range(KD):
                nisa.dma_copy(dst=ub[:, k, :], src=up[e, k * 128:(k + 1) * 128, c0 * 512:(c0 + nc) * 512])
            for s_ in nl.affine_range(SUB):
                ps = nl.ndarray((128, nc, 512), dtype=nl.float32, buffer=nl.psum)
                for k in nl.affine_range(KD):
                    for c in nl.affine_range(nc):
                        nisa.nc_matmul(dst=ps[:, c, :], stationary=xs[:, k, s_ * 128:(s_ + 1) * 128],
                                       moving=ub[:, k, c * 512:(c + 1) * 512])
                for c in nl.affine_range(nc):
                    a_b = nl.ndarray((128, 512), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=a_b, src=ps[:, c, :])
                    r1b = nl.ndarray((128, 512), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=r1b, data=a_b, op0=nl.maximum, operand0=0.0)
                    nisa.dma_copy(dst=r1o[e, n0 + s_ * 128:n0 + (s_ + 1) * 128, (c0 + c) * 512:(c0 + c + 1) * 512],
                                  src=r1b)
                    r2b = nl.ndarray((128, 512), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=r2b, data1=r1b, data2=r1b, op=nl.multiply)
                    for q in nl.affine_range(4):
                        pt = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                        nisa.nc_transpose(dst=pt, data=r2b[:, q * 128:(q + 1) * 128])
                        nisa.tensor_copy(dst=r2[:, (c0 + c) * 4 + q, s_ * 128:(s_ + 1) * 128], src=pt)
        g = nl.ndarray((128, SUB), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=g, src=gwT[e, :, t * SUB:(t + 1) * SUB])
        gd = BANKS // SUB
        passes, c_ = [], 0
        while c_ < ND:
            passes.append((c_, min(gd, ND - c_)))
            c_ += gd
        for (b0, nb) in passes:
            po = nl.ndarray((128, SUB, nb, DB), dtype=nl.float32, buffer=nl.psum)
            for h in nl.affine_range(KH):
                dnb = nl.ndarray((128, nb, DB), dtype=nl.bfloat16, buffer=nl.sbuf)
                for j in nl.affine_range(nb):
                    nisa.dma_copy(dst=dnb[:, j, :], src=down[e, h * 128:(h + 1) * 128, (b0 + j) * DB:(b0 + j + 1) * DB])
                for s_ in nl.affine_range(SUB):
                    for j in nl.affine_range(nb):
                        nisa.nc_matmul(dst=po[:, s_, j, :], stationary=r2[:, h, s_ * 128:(s_ + 1) * 128],
                                       moving=dnb[:, j, :])
            for s_ in nl.affine_range(SUB):
                for j in nl.affine_range(nb):
                    c0 = (b0 + j) * DB
                    yes = nl.ndarray((128, DB), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=yes, src=po[:, s_, j, :])
                    nisa.dma_copy(dst=ye[e, n0 + s_ * 128:n0 + (s_ + 1) * 128, c0:c0 + DB], src=yes)
                    ys = nl.ndarray((128, DB), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=ys, data=yes, op0=nl.multiply, operand0=g[:, s_:s_ + 1])
                    nisa.dma_copy(dst=y[e, n0 + s_ * 128:n0 + (s_ + 1) * 128, c0:c0 + DB], src=ys)
    return y, ye, r1o


HC = int(os.environ.get("FISH_NKI_HC", "512"))      # стовпців hf на шматок (рухомий операнд)
DG = int(os.environ.get("FISH_NKI_DG", "4"))
TP = int(os.environ.get("FISH_NKI_TP", "4"))        # плиток токенів разом у dr2 (банків PSUM)        # блоків d (по 128) на групу PSUM у d_up


@nki_serial.serial
@nki.jit
def bwd_dup(dyT, dnT, r1, rwT, xe):
    """Зворотний прохід шару 0 без dxe: dr2 = dy·downᵀ → da = bf16(dr2·rw)·2r1 → dup = xeᵀ·da (f32), усе в одному
    ядрі (da шматка hf лишається в SBUF, не йде окремим проходом перед d_up).
    Вхід (El = 2, сітка [2]): dyT (El, D, N) bf16, dnT (El, D, HF) bf16, r1 (El, N, HF) bf16,
    rwT (El, 128, N/128) f32 (вага рядка gw·межа; стовпець t — токени t·128…), xe (El, N, D) bf16.
    Вихід dup (El, D, HF) f32. Маски r1>0 немає: r1 ≥ 0, при r1 = 0 добуток уже 0."""
    El, D, N = dyT.shape
    HF = dnT.shape[2]
    KD, NT, NH = D // 128, N // 128, HF // HC
    dup = nl.ndarray((El, D, HF), dtype=nl.float32, buffer=nl.shared_hbm)
    e = nl.program_id(0)
    rw = nl.ndarray((128, NT), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=rw, src=rwT[e])
    groups, c_ = [], 0
    while c_ < KD:
        groups.append((c_, min(DG, KD - c_)))
        c_ += DG
    for hc in nl.sequential_range(NH):
        h0 = hc * HC
        dnb = nl.ndarray((128, KD, HC), dtype=nl.bfloat16, buffer=nl.sbuf)
        for k in nl.affine_range(KD):
            nisa.dma_copy(dst=dnb[:, k, :], src=dnT[e, k * 128:(k + 1) * 128, h0:h0 + HC])
        da_all = nl.ndarray((128, NT, HC), dtype=nl.bfloat16, buffer=nl.sbuf)
        for tp in nl.affine_range(NT // TP):
            dyt = nl.ndarray((128, KD, TP * 128), dtype=nl.bfloat16, buffer=nl.sbuf)
            for k in nl.affine_range(KD):
                nisa.dma_copy(dst=dyt[:, k, :], src=dyT[e, k * 128:(k + 1) * 128, tp * TP * 128:(tp + 1) * TP * 128])
            ps = nl.ndarray((128, TP, HC), dtype=nl.float32, buffer=nl.psum)
            for k in nl.affine_range(KD):
                for u in nl.affine_range(TP):      # TP незалежних накопичень поспіль — PE не чекає попереднього
                    nisa.nc_matmul(dst=ps[:, u, :], stationary=dyt[:, k, u * 128:(u + 1) * 128], moving=dnb[:, k, :])
            for u in nl.affine_range(TP):
                t = tp * TP + u
                r1t = nl.ndarray((128, HC), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=r1t, src=r1[e, t * 128:(t + 1) * 128, h0:h0 + HC])
                tb = nl.ndarray((128, HC), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=tb, data=ps[:, u, :], op0=nl.multiply, operand0=rw[:, t:t + 1])   # bf16(dr2·rw)
                r12 = nl.ndarray((128, HC), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=r12, data=r1t, op0=nl.multiply, operand0=2.0)            # 2·r1 (точно)
                nisa.tensor_tensor(dst=da_all[:, t, :], data1=tb, data2=r12, op=nl.multiply)
        for (g0, ng) in groups:
            po = nl.ndarray((128, ng, HC), dtype=nl.float32, buffer=nl.psum)
            for t in nl.affine_range(NT):
                xt = nl.ndarray((128, ng * 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=xt, src=xe[e, t * 128:(t + 1) * 128, g0 * 128:(g0 + ng) * 128])
                for j in nl.affine_range(ng):
                    nisa.nc_matmul(dst=po[:, j, :], stationary=xt[:, j * 128:(j + 1) * 128], moving=da_all[:, t, :])
            for j in nl.affine_range(ng):
                os_ = nl.ndarray((128, HC), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=os_, src=po[:, j, :])
                nisa.dma_copy(dst=dup[e, (g0 + j) * 128:(g0 + j + 1) * 128, h0:h0 + HC], src=os_)
    return dup


@nki_serial.serial
@nki.jit
def bwd_dup_da(dyT, dnT, r1, rwT, xe):
    """fish_nki_dx (30.11, розморожений стовбур, need_dh): як bwd_dup, але ще й віддає da (El, N, HF) bf16 —
    ті самі біти, що в SBUF ядра; dxe = da·upᵀ рахує XLA одним матмулом (замість XLA-шляху всього bwd).
    Далі — опис bwd_dup: зворотний прохід шару 0 без dxe: dr2 = dy·downᵀ → da = bf16(dr2·rw)·2r1 → dup = xeᵀ·da (f32), усе в одному
    ядрі (da шматка hf лишається в SBUF, не йде окремим проходом перед d_up).
    Вхід (El = 2, сітка [2]): dyT (El, D, N) bf16, dnT (El, D, HF) bf16, r1 (El, N, HF) bf16,
    rwT (El, 128, N/128) f32 (вага рядка gw·межа; стовпець t — токени t·128…), xe (El, N, D) bf16.
    Вихід dup (El, D, HF) f32. Маски r1>0 немає: r1 ≥ 0, при r1 = 0 добуток уже 0."""
    El, D, N = dyT.shape
    HF = dnT.shape[2]
    KD, NT, NH = D // 128, N // 128, HF // HC
    dup = nl.ndarray((El, D, HF), dtype=nl.float32, buffer=nl.shared_hbm)
    da_o = nl.ndarray((El, N, HF), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    e = nl.program_id(0)
    rw = nl.ndarray((128, NT), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=rw, src=rwT[e])
    groups, c_ = [], 0
    while c_ < KD:
        groups.append((c_, min(DG, KD - c_)))
        c_ += DG
    for hc in nl.sequential_range(NH):
        h0 = hc * HC
        dnb = nl.ndarray((128, KD, HC), dtype=nl.bfloat16, buffer=nl.sbuf)
        for k in nl.affine_range(KD):
            nisa.dma_copy(dst=dnb[:, k, :], src=dnT[e, k * 128:(k + 1) * 128, h0:h0 + HC])
        da_all = nl.ndarray((128, NT, HC), dtype=nl.bfloat16, buffer=nl.sbuf)
        for tp in nl.affine_range(NT // TP):
            dyt = nl.ndarray((128, KD, TP * 128), dtype=nl.bfloat16, buffer=nl.sbuf)
            for k in nl.affine_range(KD):
                nisa.dma_copy(dst=dyt[:, k, :], src=dyT[e, k * 128:(k + 1) * 128, tp * TP * 128:(tp + 1) * TP * 128])
            ps = nl.ndarray((128, TP, HC), dtype=nl.float32, buffer=nl.psum)
            for k in nl.affine_range(KD):
                for u in nl.affine_range(TP):      # TP незалежних накопичень поспіль — PE не чекає попереднього
                    nisa.nc_matmul(dst=ps[:, u, :], stationary=dyt[:, k, u * 128:(u + 1) * 128], moving=dnb[:, k, :])
            for u in nl.affine_range(TP):
                t = tp * TP + u
                r1t = nl.ndarray((128, HC), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=r1t, src=r1[e, t * 128:(t + 1) * 128, h0:h0 + HC])
                tb = nl.ndarray((128, HC), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=tb, data=ps[:, u, :], op0=nl.multiply, operand0=rw[:, t:t + 1])   # bf16(dr2·rw)
                r12 = nl.ndarray((128, HC), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=r12, data=r1t, op0=nl.multiply, operand0=2.0)            # 2·r1 (точно)
                nisa.tensor_tensor(dst=da_all[:, t, :], data1=tb, data2=r12, op=nl.multiply)
                nisa.dma_copy(dst=da_o[e, t * 128:(t + 1) * 128, h0:h0 + HC], src=da_all[:, t, :])
        for (g0, ng) in groups:
            po = nl.ndarray((128, ng, HC), dtype=nl.float32, buffer=nl.psum)
            for t in nl.affine_range(NT):
                xt = nl.ndarray((128, ng * 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=xt, src=xe[e, t * 128:(t + 1) * 128, g0 * 128:(g0 + ng) * 128])
                for j in nl.affine_range(ng):
                    nisa.nc_matmul(dst=po[:, j, :], stationary=xt[:, j * 128:(j + 1) * 128], moving=da_all[:, t, :])
            for j in nl.affine_range(ng):
                os_ = nl.ndarray((128, HC), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=os_, src=po[:, j, :])
                nisa.dma_copy(dst=dup[e, (g0 + j) * 128:(g0 + j + 1) * 128, h0:h0 + HC], src=os_)
    return dup, da_o


@nki_serial.serial
@nki.jit
def bwd_dup_ddn(dyT, dnT, r1, rwT, xe, right):
    """Як bwd_dup, плюс d_downᵀ = rightᵀ·r2 (right (El, N, D) bf16 — правий операнд d_down з XLA, fish_ddn_x1):
    вихід (dup, ddnT (El, D, HF) f32). r2 = r1·r1 рахується з тих самих плиток r1, що й da.
    Зворотний прохід шару 0 без dxe: dr2 = dy·downᵀ → da = bf16(dr2·rw)·2r1 → dup = xeᵀ·da (f32), усе в одному
    ядрі (da шматка hf лишається в SBUF, не йде окремим проходом перед d_up).
    Вхід (El = 2, сітка [2]): dyT (El, D, N) bf16, dnT (El, D, HF) bf16, r1 (El, N, HF) bf16,
    rwT (El, 128, N/128) f32 (вага рядка gw·межа; стовпець t — токени t·128…), xe (El, N, D) bf16.
    Вихід dup (El, D, HF) f32. Маски r1>0 немає: r1 ≥ 0, при r1 = 0 добуток уже 0."""
    El, D, N = dyT.shape
    HF = dnT.shape[2]
    KD, NT, NH = D // 128, N // 128, HF // HC
    dup = nl.ndarray((El, D, HF), dtype=nl.float32, buffer=nl.shared_hbm)
    ddnT = nl.ndarray((El, D, HF), dtype=nl.float32, buffer=nl.shared_hbm)
    e = nl.program_id(0)
    rw = nl.ndarray((128, NT), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=rw, src=rwT[e])
    groups, c_ = [], 0
    while c_ < KD:
        groups.append((c_, min(DG, KD - c_)))
        c_ += DG
    for hc in nl.sequential_range(NH):
        h0 = hc * HC
        dnb = nl.ndarray((128, KD, HC), dtype=nl.bfloat16, buffer=nl.sbuf)
        for k in nl.affine_range(KD):
            nisa.dma_copy(dst=dnb[:, k, :], src=dnT[e, k * 128:(k + 1) * 128, h0:h0 + HC])
        da_all = nl.ndarray((128, NT, HC), dtype=nl.bfloat16, buffer=nl.sbuf)
        r2_all = nl.ndarray((128, NT, HC), dtype=nl.bfloat16, buffer=nl.sbuf)
        for tp in nl.affine_range(NT // TP):
            dyt = nl.ndarray((128, KD, TP * 128), dtype=nl.bfloat16, buffer=nl.sbuf)
            for k in nl.affine_range(KD):
                nisa.dma_copy(dst=dyt[:, k, :], src=dyT[e, k * 128:(k + 1) * 128, tp * TP * 128:(tp + 1) * TP * 128])
            ps = nl.ndarray((128, TP, HC), dtype=nl.float32, buffer=nl.psum)
            for k in nl.affine_range(KD):
                for u in nl.affine_range(TP):      # TP незалежних накопичень поспіль — PE не чекає попереднього
                    nisa.nc_matmul(dst=ps[:, u, :], stationary=dyt[:, k, u * 128:(u + 1) * 128], moving=dnb[:, k, :])
            for u in nl.affine_range(TP):
                t = tp * TP + u
                r1t = nl.ndarray((128, HC), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=r1t, src=r1[e, t * 128:(t + 1) * 128, h0:h0 + HC])
                tb = nl.ndarray((128, HC), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=tb, data=ps[:, u, :], op0=nl.multiply, operand0=rw[:, t:t + 1])   # bf16(dr2·rw)
                r12 = nl.ndarray((128, HC), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=r12, data=r1t, op0=nl.multiply, operand0=2.0)            # 2·r1 (точно)
                nisa.tensor_tensor(dst=da_all[:, t, :], data1=tb, data2=r12, op=nl.multiply)
                nisa.tensor_tensor(dst=r2_all[:, t, :], data1=r1t, data2=r1t, op=nl.multiply)      # r2 = r1·r1 (bf16)
        for (g0, ng) in groups:
            po = nl.ndarray((128, ng, HC), dtype=nl.float32, buffer=nl.psum)
            for t in nl.affine_range(NT):
                xt = nl.ndarray((128, ng * 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=xt, src=xe[e, t * 128:(t + 1) * 128, g0 * 128:(g0 + ng) * 128])
                for j in nl.affine_range(ng):
                    nisa.nc_matmul(dst=po[:, j, :], stationary=xt[:, j * 128:(j + 1) * 128], moving=da_all[:, t, :])
            for j in nl.affine_range(ng):
                os_ = nl.ndarray((128, HC), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=os_, src=po[:, j, :])
                nisa.dma_copy(dst=dup[e, (g0 + j) * 128:(g0 + j + 1) * 128, h0:h0 + HC], src=os_)
        for (g0, ng) in groups:
            pc = nl.ndarray((128, ng, HC), dtype=nl.float32, buffer=nl.psum)
            for t in nl.affine_range(NT):
                rt = nl.ndarray((128, ng * 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=rt, src=right[e, t * 128:(t + 1) * 128, g0 * 128:(g0 + ng) * 128])
                for j in nl.affine_range(ng):
                    nisa.nc_matmul(dst=pc[:, j, :], stationary=rt[:, j * 128:(j + 1) * 128], moving=r2_all[:, t, :])
            for j in nl.affine_range(ng):
                oc = nl.ndarray((128, HC), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=oc, src=pc[:, j, :])
                nisa.dma_copy(dst=ddnT[e, (g0 + j) * 128:(g0 + j + 1) * 128, h0:h0 + HC], src=oc)
    return dup, ddnT


from nki.isa import matmul_perf_mode as _MPM


@nki_serial.serial
@nki.jit
def bwd_dup8(dyT8, dnT8, r1, rwT, xe8, sda, isx):
    """fish_bwd_f8: як bwd_dup, але обидва матмули у fp8 з подвійною швидкістю PE (perf_mode double_row, скорочення
    256 на інструкцію). Та сама арифметика, що fishsplit.dup_f8_ref:
      dr2 = dy8·dn8ᵀ (e4m3, f32 PSUM) → tb = bf16(dr2·rw') (rw' = rw/(s_t·s_dn)) → da = bf16(tb·2r1) → e5m2(da·S_da)
      dup = xe8ᵀ·da8 (f32 PSUM) · isx (isx = 1/(sx·S_da) по рядках d).
    Вхід: dyT8 (El, D, N) e4m3, dnT8 (El, D, HF) e4m3, r1 (El, N, HF) bf16, rwT (El, 128, N/128) f32,
    xe8 (El, N, D) e4m3, sda (El, 128, 1) f32 (S_da), isx (El, 128, D/128) f32. Вихід dup (El, D, HF) f32."""
    El, D, N = dyT8.shape
    HF = dnT8.shape[2]
    TP8 = TP
    KD, KD2, NT, NH = D // 128, D // 256, N // 128, HF // HC
    dup = nl.ndarray((El, D, HF), dtype=nl.float32, buffer=nl.shared_hbm)
    e = nl.program_id(0)
    rw = nl.ndarray((128, NT), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=rw, src=rwT[e])
    sd = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=sd, src=sda[e])
    ix = nl.ndarray((128, KD), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=ix, src=isx[e])
    groups, c_ = [], 0
    while c_ < KD:
        groups.append((c_, min(DG, KD - c_)))
        c_ += DG
    for hc in (nl.affine_range(NH) if os.environ.get("FISH_NKI_HCPAR", "1") == "1" else nl.sequential_range(NH)):
        h0 = hc * HC
        dnb = nl.ndarray((128, KD2, 2, HC), dtype=nl.float8_e4m3, buffer=nl.sbuf)
        for k in nl.affine_range(KD2):
            for r in nl.affine_range(2):
                nisa.dma_copy(dst=dnb[:, k, r, :], src=dnT8[e, k * 256 + r * 128:k * 256 + (r + 1) * 128, h0:h0 + HC])
        da8 = nl.ndarray((128, NT // 2, 2, HC), dtype=nl.float8_e5m2, buffer=nl.sbuf)
        for tp in nl.affine_range(NT // TP):
            dyt = nl.ndarray((128, KD2, 2, TP * 128), dtype=nl.float8_e4m3, buffer=nl.sbuf)
            for k in nl.affine_range(KD2):
                for r in nl.affine_range(2):
                    nisa.dma_copy(dst=dyt[:, k, r, :], src=dyT8[e, k * 256 + r * 128:k * 256 + (r + 1) * 128,
                                                                   tp * TP * 128:(tp + 1) * TP * 128])
            ps = nl.ndarray((128, TP, HC), dtype=nl.float32, buffer=nl.psum)
            for k in nl.affine_range(KD2):
                for u in nl.affine_range(TP):
                    nisa.nc_matmul(dst=ps[:, u, :], stationary=dyt[:, k, :, u * 128:(u + 1) * 128], moving=dnb[:, k, :, :],
                                   perf_mode=_MPM.double_row)
            for u in nl.affine_range(TP):
                t = tp * TP + u
                r1t = nl.ndarray((128, HC), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=r1t, src=r1[e, t * 128:(t + 1) * 128, h0:h0 + HC])
                tb = nl.ndarray((128, HC), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=tb, data=ps[:, u, :], op0=nl.multiply, operand0=rw[:, t:t + 1])
                r12 = nl.ndarray((128, HC), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=r12, data=r1t, op0=nl.multiply, operand0=2.0)
                dab = nl.ndarray((128, HC), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=dab, data1=tb, data2=r12, op=nl.multiply)
                nisa.tensor_scalar(dst=da8[:, t // 2, t % 2, :], data=dab, op0=nl.multiply, operand0=sd[:, 0:1])
        for (g0, ng) in groups:
            po = nl.ndarray((128, ng, HC), dtype=nl.float32, buffer=nl.psum)
            for t2 in nl.affine_range(NT // 2):
                xt = nl.ndarray((128, 2, ng * 128), dtype=nl.float8_e4m3, buffer=nl.sbuf)
                for r in nl.affine_range(2):
                    nisa.dma_copy(dst=xt[:, r, :], src=xe8[e, t2 * 256 + r * 128:t2 * 256 + (r + 1) * 128,
                                                           g0 * 128:(g0 + ng) * 128])
                for j in nl.affine_range(ng):
                    nisa.nc_matmul(dst=po[:, j, :], stationary=xt[:, :, j * 128:(j + 1) * 128], moving=da8[:, t2, :, :],
                                   perf_mode=_MPM.double_row)
            for j in nl.affine_range(ng):
                os_ = nl.ndarray((128, HC), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=os_, data=po[:, j, :], op0=nl.multiply, operand0=ix[:, g0 + j:g0 + j + 1])
                nisa.dma_copy(dst=dup[e, (g0 + j) * 128:(g0 + j + 1) * 128, h0:h0 + HC], src=os_)
    return dup


@nki_serial.serial
@nki.jit
def quant_e4m3(src, sc):
    """LNC=2 grid=[El] fast BF16->float8_e4m3 quantization (1 pass at HBM speed, ZERO XLA F32 cast!).
    src: (El, M, K) bf16 (M%128==0, K%512==0), sc: (El, 128, 1) f32 -> dst (El, M, K) float8_e4m3."""
    El, M, K = src.shape
    BK = 1024 if (K % 1024 == 0) else 512
    dst = nl.ndarray((El, M, K), dtype=nl.float8_e4m3, buffer=nl.shared_hbm)
    e = nl.program_id(0)
    sv = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=sv, src=sc[e])
    for m in nl.sequential_range(M // 128):
        m0 = m * 128
        for kb in nl.sequential_range(K // BK):
            k0 = kb * BK
            bf = nl.ndarray((128, BK), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.dma_copy(dst=bf, src=src[e, m0:m0 + 128, k0:k0 + BK])
            f8 = nl.ndarray((128, BK), dtype=nl.float8_e4m3, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=f8, data=bf, op0=nl.multiply, operand0=sv)
            nisa.dma_copy(dst=dst[e, m0:m0 + 128, k0:k0 + BK], src=f8)
    return dst


@nki_serial.serial
@nki.jit
def quant_transpose_e4m3(src, sc):
    """LNC=2 grid=[El] fused BF16->float8_e4m3 + transpose (El, M, K) -> (El, K, M) via PE nc_transpose + 512B bursts!
    ZERO XLA transpose, ZERO XLA F32 cast! M%512==0, K%512==0."""
    El, M, K = src.shape
    BM, BK = 512, 512
    dst = nl.ndarray((El, K, M), dtype=nl.float8_e4m3, buffer=nl.shared_hbm)
    e = nl.program_id(0)
    sv = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=sv, src=sc[e])
    for mb in nl.sequential_range(M // BM):
        m0 = mb * BM
        for kb in nl.sequential_range(K // BK):
            k0 = kb * BK
            # Buffer 4x (128, 512) output tiles -> 4 contiguous 64KB (512B-wide) HBM bursts!
            out_t = nl.ndarray((128, 4, BM), dtype=nl.float8_e4m3, buffer=nl.sbuf)
            for s in nl.affine_range(4):
                bf = nl.ndarray((128, BK), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=bf, src=src[e, m0 + s * 128:m0 + (s + 1) * 128, k0:k0 + BK])
                for q in nl.affine_range(4):
                    tp = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                    nisa.nc_transpose(dst=tp, data=bf[:, q * 128:(q + 1) * 128])
                    nisa.tensor_scalar(dst=out_t[:, q, s * 128:(s + 1) * 128], data=tp, op0=nl.multiply, operand0=sv)
            for q in nl.affine_range(4):
                nisa.dma_copy(dst=dst[e, k0 + q * 128:k0 + (q + 1) * 128, m0:m0 + BM], src=out_t[:, q, :])
    return dst


@nki_serial.serial
@nki.jit
def fwd_ffn8(xT8, up8, dn8, gwT, isxu_sc, isd_sc):
    """FF8=1: LNC=2 grid=[2] FP8 double_row Fish FFN forward (1-byte pre-quantized e4m3 inputs from quant_e4m3!).
    xT8: (El,D,N) e4m3, up8: (El,D,HF) e4m3, dn8: (El,HF,D) e4m3, gwT: (El,128,N//128) f32.
    -> y (El, N, D) bf16, ye (El, N, D) f32, r1o (El, N, HF) bf16."""
    El, D, N = xT8.shape
    HF = up8.shape[2]
    KD2, KH2, ND = D // 256, HF // 256, D // DB
    NTT, SUB = N // TT, TT // 128
    HC_ = HF // 512
    CG = 4
    y = nl.ndarray((El, N, D), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    ye = nl.ndarray((El, N, D), dtype=nl.float32, buffer=nl.shared_hbm)
    r1o = nl.ndarray((El, N, HF), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    e = nl.program_id(0)

    isxu = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    isdv = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=isxu, src=isxu_sc[e])
    nisa.dma_copy(dst=isdv, src=isd_sc[e])

    groups, c_ = [], 0
    while c_ < HC_:
        groups.append((c_, min(CG, HC_ - c_)))
        c_ += CG

    passes, d_ = [], 0
    gd = 1 if os.environ.get("RHYP", "0") == "1" else (BANKS // SUB)
    while d_ < ND:
        passes.append((d_, min(gd, ND - d_)))
        d_ += gd

    for t in nl.sequential_range(NTT):
        n0 = t * TT
        xs = nl.ndarray((128, KD2, 2, TT), dtype=nl.float8_e4m3, buffer=nl.sbuf)
        for k in nl.affine_range(KD2):
            for r in nl.affine_range(2):
                nisa.dma_copy(dst=xs[:, k, r, :], src=xT8[e, k * 256 + r * 128:k * 256 + (r + 1) * 128, n0:n0 + TT])

        r2 = nl.ndarray((128, KH2, 2, TT), dtype=nl.float8_e5m2, buffer=nl.sbuf)
        for (c0, nc) in groups:
            ub = nl.ndarray((128, KD2, 2, nc * 512), dtype=nl.float8_e4m3, buffer=nl.sbuf)
            for k in nl.affine_range(KD2):
                for r in nl.affine_range(2):
                    nisa.dma_copy(dst=ub[:, k, r, :], src=up8[e, k * 256 + r * 128:k * 256 + (r + 1) * 128,
                                                              c0 * 512:(c0 + nc) * 512])
            for s_ in nl.affine_range(SUB):
                ps = nl.ndarray((128, nc, 512), dtype=nl.float32, buffer=nl.psum)
                for k in nl.affine_range(KD2):
                    for c in nl.affine_range(nc):
                        nisa.nc_matmul(dst=ps[:, c, :],
                                       stationary=xs[:, k, :, s_ * 128:(s_ + 1) * 128],
                                       moving=ub[:, k, :, c * 512:(c + 1) * 512],
                                       perf_mode=_MPM.double_row)
                for c in nl.affine_range(nc):
                    r1b = nl.ndarray((128, 512), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.activation(dst=r1b, op=nl.relu, data=ps[:, c, :], scale=isxu)
                    nisa.dma_copy(dst=r1o[e, n0 + s_ * 128:n0 + (s_ + 1) * 128, (c0 + c) * 512:(c0 + c + 1) * 512],
                                  src=r1b)
                    r2b = nl.ndarray((128, 512), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=r2b, data1=r1b, data2=r1b, op=nl.multiply)
                    for q in nl.affine_range(4):
                        h_idx = (c0 + c) * 4 + q
                        r2t = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                        nisa.dma_transpose(dst=r2t, src=r2b[:, q * 128:(q + 1) * 128])
                        nisa.tensor_copy(dst=r2[:, h_idx // 2, h_idx % 2, s_ * 128:(s_ + 1) * 128], src=r2t,
                                         engine=nisa.scalar_engine)

        g = nl.ndarray((128, SUB), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=g, src=gwT[e, :, t * SUB:(t + 1) * SUB])
        for (b0, nb) in passes:
            po = nl.ndarray((128, SUB, nb, DB), dtype=nl.float32, buffer=nl.psum)
            for h2 in nl.affine_range(KH2):
                dnb = nl.ndarray((128, 2, nb, DB), dtype=nl.float8_e4m3, buffer=nl.sbuf)
                for r in nl.affine_range(2):
                    for j in nl.affine_range(nb):
                        nisa.dma_copy(dst=dnb[:, r, j, :], src=dn8[e, h2 * 256 + r * 128:h2 * 256 + (r + 1) * 128,
                                                                   (b0 + j) * DB:(b0 + j + 1) * DB])
                for s_ in nl.affine_range(SUB):
                    for j in nl.affine_range(nb):
                        nisa.nc_matmul(dst=po[:, s_, j, :],
                                       stationary=r2[:, h2, :, s_ * 128:(s_ + 1) * 128],
                                       moving=dnb[:, :, j, :],
                                       perf_mode=_MPM.double_row)
            for s_ in nl.affine_range(SUB):
                for j in nl.affine_range(nb):
                    c0 = (b0 + j) * DB
                    yes = nl.ndarray((128, DB), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation(dst=yes, op=nl.copy, data=po[:, s_, j, :], scale=isdv)
                    nisa.dma_copy(dst=ye[e, n0 + s_ * 128:n0 + (s_ + 1) * 128, c0:c0 + DB], src=yes)
                    ys = nl.ndarray((128, DB), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.activation(dst=ys, op=nl.copy, data=yes, scale=g[:, s_:s_ + 1])
                    nisa.dma_copy(dst=y[e, n0 + s_ * 128:n0 + (s_ + 1) * 128, c0:c0 + DB], src=ys)
    return y, ye, r1o


@nki_serial.serial
@nki.jit
def transpose_e5m2(src):
    """LNC=2 grid=[El] fast (El, N, HF) -> (El, HF, N) float8_e5m2 transpose via PE nc_transpose (~0.4ms, 0 dma_tp!)."""
    El, N, HF = src.shape
    BK = 512
    dst = nl.ndarray((El, HF, N), dtype=nl.float8_e5m2, buffer=nl.shared_hbm)
    e = nl.program_id(0)
    for n in nl.sequential_range(N // 128):
        n0 = n * 128
        for hb in nl.sequential_range(HF // BK):
            h0 = hb * BK
            f8 = nl.ndarray((128, BK), dtype=nl.float8_e5m2, buffer=nl.sbuf)
            nisa.dma_copy(dst=f8, src=src[e, n0:n0 + 128, h0:h0 + BK])
            bf = nl.ndarray((128, BK), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=bf, src=f8, engine=nisa.scalar_engine)
            for q in nl.affine_range(BK // 128):
                tp = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                nisa.nc_transpose(dst=tp, data=bf[:, q * 128:(q + 1) * 128])
                tr_8 = nl.ndarray((128, 128), dtype=nl.float8_e5m2, buffer=nl.sbuf)
                nisa.tensor_copy(dst=tr_8, src=tp, engine=nisa.scalar_engine)
                nisa.dma_copy(dst=dst[e, h0 + q * 128:h0 + (q + 1) * 128, n0:n0 + 128], src=tr_8)
    return dst


@nki_serial.serial
@nki.jit
def bwd_fish_f8(dyT8, dnT8, up, r1, rwT, xe8, rg8, sda, isx, isrg):
    """FB8=1: LNC=2 grid=[2] fused FP8 double_row Fish backward (~36ms, zero inner-loop transposes!).
    - Takes 1-byte pre-quantized dyT8 (El,D,N), dnT8 (El,D,HF), xe8 (El,N,D), rg8 (El,N,D)
    - Takes BF16 up (El,D,HF) directly (read ONCE in hc loop for fused dnorm_num = sum(up*dup)!)
    - Emits DIRECT BF16 (El,D,HF) dup, DIRECT BF16 (El,HF,D) ddn, da8_o (El,N,HF) e5m2, AND FUSED dnorm_num!"""
    El, D, N = dyT8.shape
    HF = dnT8.shape[2]
    KD, KD2, NT, NH = D // 128, D // 256, N // 128, HF // HC
    dup = nl.ndarray((El, D, HF), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    ddn = nl.ndarray((El, HF, D), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    da8_o = nl.ndarray((El, N, HF), dtype=nl.float8_e5m2, buffer=nl.shared_hbm)
    dnp_out = nl.ndarray((El, D, 1), dtype=nl.float32, buffer=nl.shared_hbm)
    e = nl.program_id(0)

    rw = nl.ndarray((128, NT), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=rw, src=rwT[e])
    sd = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    ix = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    ir = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=sd, src=sda[e])
    nisa.dma_copy(dst=ix, src=isx[e])
    nisa.dma_copy(dst=ir, src=isrg[e])
    # Wave Z4: fuse 2.0 * sd into rw ONCE outside NH loop (deletes 2x (128,512) Vector0 ops per tile!)
    sd2 = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=sd2, data=sd, op0=nl.multiply, operand0=2.0)
    rw2_sd = nl.ndarray((128, NT), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=rw2_sd, data=rw, op0=nl.multiply, operand0=sd2)

    dnp_acc = nl.ndarray((128, KD), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=dnp_acc, value=0.0)

    H2 = 2 if (os.environ.get("RHYP", "0") == "1" and NH % 2 == 0 and NT <= 64 and DG >= 2) else 1
    tp_use = TP
    dg_use = max(1, DG // H2)
    groups, c_ = [], 0
    while c_ < KD:
        groups.append((c_, min(dg_use, KD - c_)))
        c_ += dg_use

    for hc2 in nl.sequential_range(NH // H2):
        h0_base = hc2 * H2 * HC
        dnb = nl.ndarray((128, H2, KD2, 2, HC), dtype=nl.float8_e4m3, buffer=nl.sbuf)
        for hi in nl.affine_range(H2):
            hh0 = h0_base + hi * HC
            for k in nl.affine_range(KD2):
                for r in nl.affine_range(2):
                    nisa.dma_copy(dst=dnb[:, hi, k, r, :], src=dnT8[e, k * 256 + r * 128:k * 256 + (r + 1) * 128, hh0:hh0 + HC])

        da8 = nl.ndarray((128, H2, NT // 2, 2, HC), dtype=nl.float8_e5m2, buffer=nl.sbuf)
        r2_8 = nl.ndarray((128, H2, NT // 2, 2, HC), dtype=nl.float8_e5m2, buffer=nl.sbuf)
        for tp in nl.affine_range(NT // tp_use):
            dyt = nl.ndarray((128, KD2, 2, tp_use * 128), dtype=nl.float8_e4m3, buffer=nl.sbuf)
            for k in nl.affine_range(KD2):
                for r in nl.affine_range(2):
                    nisa.dma_copy(dst=dyt[:, k, r, :], src=dyT8[e, k * 256 + r * 128:k * 256 + (r + 1) * 128,
                                                               tp * tp_use * 128:(tp + 1) * tp_use * 128])
            ps = nl.ndarray((128, H2, tp_use, HC), dtype=nl.float32, buffer=nl.psum)
            for hi in nl.affine_range(H2):
                for k in nl.affine_range(KD2):
                    for u in nl.affine_range(tp_use):
                        nisa.nc_matmul(dst=ps[:, hi, u, :], stationary=dyt[:, k, :, u * 128:(u + 1) * 128],
                                       moving=dnb[:, hi, k, :, :], perf_mode=_MPM.double_row)
            for hi in nl.affine_range(H2):
                hh0 = h0_base + hi * HC
                for u in nl.affine_range(tp_use):
                    t = tp * tp_use + u
                    r1t = nl.ndarray((128, HC), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.dma_copy(dst=r1t, src=r1[e, t * 128:(t + 1) * 128, hh0:hh0 + HC])
                    tb = nl.ndarray((128, HC), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation(dst=tb, op=nl.copy, data=ps[:, hi, u, :], scale=rw2_sd[:, t:t + 1])
                    dab = nl.ndarray((128, HC), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=dab, data1=tb, data2=r1t, op=nl.multiply)
                    nisa.tensor_copy(dst=da8[:, hi, t // 2, t % 2, :], src=dab, engine=nisa.scalar_engine)
                    nisa.dma_copy(dst=da8_o[e, t * 128:(t + 1) * 128, hh0:hh0 + HC], src=da8[:, hi, t // 2, t % 2, :])
                    r2b = nl.ndarray((128, HC), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=r2b, data1=r1t, data2=r1t, op=nl.multiply)
                    nisa.tensor_copy(dst=r2_8[:, hi, t // 2, t % 2, :], src=r2b, engine=nisa.scalar_engine)

        for (g0, ng) in groups:
            po = nl.ndarray((128, H2, ng, HC), dtype=nl.float32, buffer=nl.psum)
            pc = nl.ndarray((128, H2, ng, HC), dtype=nl.float32, buffer=nl.psum)
            for t2 in nl.affine_range(NT // 2):
                xt = nl.ndarray((128, 2, ng * 128), dtype=nl.float8_e4m3, buffer=nl.sbuf)
                rt = nl.ndarray((128, 2, ng * 128), dtype=nl.float8_e4m3, buffer=nl.sbuf)
                for r in nl.affine_range(2):
                    nisa.dma_copy(dst=xt[:, r, :], src=xe8[e, t2 * 256 + r * 128:t2 * 256 + (r + 1) * 128,
                                                           g0 * 128:(g0 + ng) * 128])
                    nisa.dma_copy(dst=rt[:, r, :], src=rg8[e, t2 * 256 + r * 128:t2 * 256 + (r + 1) * 128,
                                                           g0 * 128:(g0 + ng) * 128])
                for hi in nl.affine_range(H2):
                    for j in nl.affine_range(ng):
                        nisa.nc_matmul(dst=po[:, hi, j, :], stationary=xt[:, :, j * 128:(j + 1) * 128],
                                       moving=da8[:, hi, t2, :, :], perf_mode=_MPM.double_row)
                        nisa.nc_matmul(dst=pc[:, hi, j, :], stationary=rt[:, :, j * 128:(j + 1) * 128],
                                       moving=r2_8[:, hi, t2, :, :], perf_mode=_MPM.double_row)
            for hi in nl.affine_range(H2):
                hh0 = h0_base + hi * HC
                for j in nl.affine_range(ng):
                    d_idx = g0 + j
                    os_ = nl.ndarray((128, HC), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation(dst=os_, op=nl.copy, data=po[:, hi, j, :], scale=ix)
                    os_b = nl.ndarray((128, HC), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=os_b, src=os_, engine=nisa.scalar_engine)
                    nisa.dma_copy(dst=dup[e, d_idx * 128:(d_idx + 1) * 128, hh0:hh0 + HC], src=os_b)
                    # FUSED dnorm numerator = sum_h (up * dup_f32) right in SBUF!
                    up_t = nl.ndarray((128, HC), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.dma_copy(dst=up_t, src=up[e, d_idx * 128:(d_idx + 1) * 128, hh0:hh0 + HC])
                    prod = nl.ndarray((128, HC), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=prod, data1=os_, data2=up_t, op=nl.multiply)
                    psum_d = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_reduce(dst=psum_d, op=nl.add, data=prod, axis=1, keepdims=True)
                    nisa.tensor_tensor(dst=dnp_acc[:, d_idx:d_idx + 1], data1=dnp_acc[:, d_idx:d_idx + 1], data2=psum_d, op=nl.add)

                    # Direct BF16 (El, HF, D) ddn output via 4x 128x128 PE nc_transpose (0.2ms, 0 dma_tp!)
                    oc_b = nl.ndarray((128, HC), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.activation(dst=oc_b, op=nl.copy, data=pc[:, hi, j, :], scale=ir)
                    for q in nl.affine_range(HC // 128):
                        oct_p = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                        nisa.nc_transpose(dst=oct_p, data=oc_b[:, q * 128:(q + 1) * 128])
                        oct_ = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
                        nisa.tensor_copy(dst=oct_, src=oct_p, engine=nisa.scalar_engine)
                        nisa.dma_copy(dst=ddn[e, hh0 + q * 128:hh0 + (q + 1) * 128, d_idx * 128:(d_idx + 1) * 128], src=oct_)

    for k in nl.affine_range(KD):
        nisa.dma_copy(dst=dnp_out[e, k * 128:(k + 1) * 128, 0:1], src=dnp_acc[:, k:k + 1])
    return dup, ddn, da8_o, dnp_out


@nki_serial.serial
@nki.jit
def bwd_dxe8(da8, upT8, isu_sc):
    """FB8=1: LNC=2 grid=[2] FP8 double_row dxe = da8 @ upT8 reading da8 (El, N, HF) DIRECTLY!
    ZERO HBM transpose of 152MB da8_o! Transposes 512-token chunks in-SBUF via PE nc_transpose (~0.25ms, 0 dma_tp!).
    da8: (El, N, HF) float8_e5m2, upT8: (El, HF, D) float8_e4m3, isu_sc: (El, 128, 1) f32 -> dxe (El, N, D) bf16."""
    El, N, HF = da8.shape
    D = upT8.shape[2]
    KH2, ND = HF // 256, D // DB
    NTT, SUB = N // TT, TT // 128
    dxe = nl.ndarray((El, N, D), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    e = nl.program_id(0)

    isuv = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=isuv, src=isu_sc[e])

    passes, d_ = [], 0
    gd = 1 if os.environ.get("RHYP", "0") == "1" else (BANKS // SUB)
    while d_ < ND:
        passes.append((d_, min(gd, ND - d_)))
        d_ += gd

    for t in nl.sequential_range(NTT):
        n0 = t * TT
        dat = nl.ndarray((128, KH2, 2, TT), dtype=nl.float8_e5m2, buffer=nl.sbuf)
        # Contiguous read of da8[e, n0+s*128:..., ...] + PE nc_transpose into (128_hf, KH2, 2, TT)!
        if os.environ.get("RHYP", "0") == "1" and KH2 % 2 == 0:
            KH4 = KH2 // 2
            for s_ in nl.affine_range(SUB):
                for h4 in nl.affine_range(KH4):
                    f8_row = nl.ndarray((128, 512), dtype=nl.float8_e5m2, buffer=nl.sbuf)
                    nisa.dma_copy(dst=f8_row, src=da8[e, n0 + s_ * 128:n0 + (s_ + 1) * 128, h4 * 512:(h4 + 1) * 512])
                    bf_row = nl.ndarray((128, 512), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=bf_row, src=f8_row, engine=nisa.vector_engine)
                    for q in nl.affine_range(4):
                        tp = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                        nisa.nc_transpose(dst=tp, data=bf_row[:, q * 128:(q + 1) * 128])
                        nisa.tensor_copy(dst=dat[:, h4 * 2 + q // 2, q % 2, s_ * 128:(s_ + 1) * 128], src=tp,
                                         engine=nisa.scalar_engine)
        else:
            for s_ in nl.affine_range(SUB):
                for h2 in nl.sequential_range(KH2):
                    f8_row = nl.ndarray((128, 256), dtype=nl.float8_e5m2, buffer=nl.sbuf)
                    nisa.dma_copy(dst=f8_row, src=da8[e, n0 + s_ * 128:n0 + (s_ + 1) * 128, h2 * 256:(h2 + 1) * 256])
                    bf_row = nl.ndarray((128, 256), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=bf_row, src=f8_row, engine=nisa.scalar_engine)
                    for r in nl.affine_range(2):
                        tp = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                        nisa.nc_transpose(dst=tp, data=bf_row[:, r * 128:(r + 1) * 128])
                        nisa.tensor_copy(dst=dat[:, h2, r, s_ * 128:(s_ + 1) * 128], src=tp, engine=nisa.scalar_engine)
        for (b0, nb) in passes:
            po = nl.ndarray((128, SUB, nb, DB), dtype=nl.float32, buffer=nl.psum)
            for h2 in nl.affine_range(KH2):
                upb = nl.ndarray((128, 2, nb, DB), dtype=nl.float8_e4m3, buffer=nl.sbuf)
                for r in nl.affine_range(2):
                    for j in nl.affine_range(nb):
                        nisa.dma_copy(dst=upb[:, r, j, :], src=upT8[e, h2 * 256 + r * 128:h2 * 256 + (r + 1) * 128,
                                                                    (b0 + j) * DB:(b0 + j + 1) * DB])
                for s_ in nl.affine_range(SUB):
                    for j in nl.affine_range(nb):
                        nisa.nc_matmul(dst=po[:, s_, j, :],
                                       stationary=dat[:, h2, :, s_ * 128:(s_ + 1) * 128],
                                       moving=upb[:, :, j, :],
                                       perf_mode=_MPM.double_row)
            for s_ in nl.affine_range(SUB):
                for j in nl.affine_range(nb):
                    c0 = (b0 + j) * DB
                    out_b = nl.ndarray((128, DB), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=out_b, data=po[:, s_, j, :], op0=nl.multiply, operand0=isuv)
                    nisa.dma_copy(dst=dxe[e, n0 + s_ * 128:n0 + (s_ + 1) * 128, c0:c0 + DB], src=out_b)
    return dxe


@nki_serial.serial
@nki.jit
def gather_rows(table, idx):
    """FRN=1: LNC=2 grid=[2] indirect-DMA row gather out[i] = table[idx[i, 0], :] (bit-exact, 0.34ms)."""
    M, D = table.shape
    N = idx.shape[0]
    n_prgs = nl.num_programs(0)
    prg_id = nl.program_id(0)
    N_loc = N // n_prgs
    n_off = prg_id * N_loc
    out = nl.ndarray((N, D), dtype=table.dtype, buffer=nl.shared_hbm)
    for _t in nl.sequential_range(N_loc // 128):
        r0 = n_off + _t * 128
        ii = nl.ndarray((128, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=ii, src=idx[r0:r0 + 128, 0:1])
        row = nl.ndarray((128, D), dtype=table.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=row, src=table.ap(pattern=[[D, 128], [1, D]], offset=0, vector_offset=ii, indirect_dim=0))
        nisa.dma_copy(dst=out[r0:r0 + 128, 0:D], src=row)
    return out


@nki_serial.serial
@nki.jit
def gather_add2(table, idx0, idx1, m0, m1):
    """FRN=1: LNC=2 grid=[2] indirect-DMA 2-slot masked gather-add in F32 (bit-exact, 0.36ms)."""
    M, D = table.shape
    N = idx0.shape[0]
    n_prgs = nl.num_programs(0)
    prg_id = nl.program_id(0)
    N_loc = N // n_prgs
    n_off = prg_id * N_loc
    out = nl.ndarray((N, D), dtype=nl.float32, buffer=nl.shared_hbm)
    for _t in nl.sequential_range(N_loc // 128):
        r0 = n_off + _t * 128
        i0 = nl.ndarray((128, 1), dtype=nl.int32, buffer=nl.sbuf)
        i1 = nl.ndarray((128, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=i0, src=idx0[r0:r0 + 128, 0:1])
        nisa.dma_copy(dst=i1, src=idx1[r0:r0 + 128, 0:1])
        w0 = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        w1 = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=w0, src=m0[r0:r0 + 128, 0:1])
        nisa.dma_copy(dst=w1, src=m1[r0:r0 + 128, 0:1])
        t0 = nl.ndarray((128, D), dtype=table.dtype, buffer=nl.sbuf)
        t1 = nl.ndarray((128, D), dtype=table.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=t0, src=table.ap(pattern=[[D, 128], [1, D]], offset=0, vector_offset=i0, indirect_dim=0))
        nisa.dma_copy(dst=t1, src=table.ap(pattern=[[D, 128], [1, D]], offset=0, vector_offset=i1, indirect_dim=0))
        acc = nl.ndarray((128, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=acc, data=t0, op0=nl.multiply, operand0=w0)
        nisa.scalar_tensor_tensor(dst=acc, data=t1, op0=nl.multiply, operand0=w1, op1=nl.add, operand1=acc)
        nisa.dma_copy(dst=out[r0:r0 + 128, 0:D], src=acc)
    return out


@nki_serial.serial
@nki.jit
def fwd_cumsum_center(xn, wf, wc):
    """FRN=1: LNC=2 grid=[2] exact F32 fish_center forward xf[t] = xn[t] - (sum_{s<=t} xn[s]*wf[s]) / wc[t] (0.68ms)."""
    N_, D_ = xn.shape
    n_prgs = nl.num_programs(0)
    prg_id = nl.program_id(0)
    D_loc = D_ // n_prgs
    d_off = prg_id * D_loc
    NT = N_ // 128
    out = nl.ndarray((N_, D_), dtype=nl.float32, buffer=nl.shared_hbm)
    ri = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    ci = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.sbuf)
    nisa.iota(dst=ri, pattern=[[1, 1]], offset=0, channel_multiplier=1)
    nisa.iota(dst=ci, pattern=[[1, 128]], offset=0, channel_multiplier=0)
    L32 = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=L32, data=ci, op0=nl.greater_equal, operand0=ri)
    ones32 = nl.ndarray((1, 128), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=ones32, value=1.0)
    DB_ = 256 if (D_loc % 256 == 0) else 128
    ND = D_loc // DB_
    pref = nl.ndarray((32, ND, DB_), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=pref, value=0.0)
    for t in range(NT):
        r0 = t * 128
        wfi = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        wci = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=wfi, src=wf[r0:r0 + 128, 0:1])
        nisa.dma_copy(dst=wci, src=wc[r0:r0 + 128, 0:1])
        inv_wc = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.reciprocal(dst=inv_wc, data=wci)
        neg_inv_wc = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=neg_inv_wc, data=inv_wc, op0=nl.multiply, operand0=-1.0)
        for j in nl.affine_range(ND):
            c0 = d_off + j * DB_
            xnt = nl.ndarray((128, DB_), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=xnt, src=xn[r0:r0 + 128, c0:c0 + DB_])
            xt = nl.ndarray((128, DB_), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=xt, data=xnt, op0=nl.multiply, operand0=wfi)
            ps = nl.ndarray((128, DB_), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=ps, stationary=L32, moving=xt)
            nisa.nc_matmul(dst=ps, stationary=ones32, moving=pref[0:1, j, 0:DB_])
            cs = nl.ndarray((128, DB_), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=cs, src=ps)
            nisa.nc_stream_shuffle(dst=pref[0:32, j, 0:DB_], src=cs[96:128, 0:DB_], shuffle_mask=[31] * 32)
            res = nl.ndarray((128, DB_), dtype=nl.float32, buffer=nl.sbuf)
            nisa.scalar_tensor_tensor(dst=res, data=cs, op0=nl.multiply, operand0=neg_inv_wc, op1=nl.add, operand1=xnt)
            nisa.dma_copy(dst=out[r0:r0 + 128, c0:c0 + DB_], src=res)
    return out


@nki_serial.serial
@nki.jit
def rev_cumsum_center(g, wc, wf):
    """FRN=1: LNC=2 grid=[2] exact F32 fish_center backward out[t] = g[t] + wf[t]*sum_{s>=t} (-g[s]/wc[s]) (0.68ms vs 20.9ms!)."""
    N_, D_ = g.shape
    n_prgs = nl.num_programs(0)
    prg_id = nl.program_id(0)
    D_loc = D_ // n_prgs
    d_off = prg_id * D_loc
    NT = N_ // 128
    out = nl.ndarray((N_, D_), dtype=nl.float32, buffer=nl.shared_hbm)
    ri = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    ci = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.sbuf)
    nisa.iota(dst=ri, pattern=[[1, 1]], offset=0, channel_multiplier=1)
    nisa.iota(dst=ci, pattern=[[1, 128]], offset=0, channel_multiplier=0)
    U32 = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=U32, data=ci, op0=nl.less_equal, operand0=ri)
    ones32 = nl.ndarray((1, 128), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=ones32, value=1.0)
    DB_ = 256 if (D_loc % 256 == 0) else 128
    ND = D_loc // DB_
    suf = nl.ndarray((1, ND, DB_), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=suf, value=0.0)
    for ti in range(NT):
        t = NT - 1 - ti
        r0 = t * 128
        wci = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        wfi = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=wci, src=wc[r0:r0 + 128, 0:1])
        nisa.dma_copy(dst=wfi, src=wf[r0:r0 + 128, 0:1])
        inv_wc = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.reciprocal(dst=inv_wc, data=wci)
        neg_inv_wc = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=neg_inv_wc, data=inv_wc, op0=nl.multiply, operand0=-1.0)
        for j in nl.affine_range(ND):
            c0 = d_off + j * DB_
            gt = nl.ndarray((128, DB_), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=gt, src=g[r0:r0 + 128, c0:c0 + DB_])
            xt = nl.ndarray((128, DB_), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=xt, data=gt, op0=nl.multiply, operand0=neg_inv_wc)
            ps = nl.ndarray((128, DB_), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=ps, stationary=U32, moving=xt)
            nisa.nc_matmul(dst=ps, stationary=ones32, moving=suf[0:1, j, 0:DB_])
            rc = nl.ndarray((128, DB_), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=rc, src=ps)
            nisa.tensor_copy(dst=suf[0:1, j, 0:DB_], src=rc[0:1, 0:DB_])
            res = nl.ndarray((128, DB_), dtype=nl.float32, buffer=nl.sbuf)
            nisa.scalar_tensor_tensor(dst=res, data=rc, op0=nl.multiply, operand0=wfi, op1=nl.add, operand1=gt)
            nisa.dma_copy(dst=out[r0:r0 + 128, c0:c0 + DB_], src=res)
    return out
