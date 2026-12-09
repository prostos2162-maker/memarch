"""RNK: NKI-ядра кроку Instinct для великих 2D-ваг kind="hs" (фішки fish.down / fish.up), та сама математика, що
instinct._upd_jnp_gg + _store (jnp-шлях з коробкою передач):

  mf  = m·β + g·(1−β)                                  (f32)
  rd  = sqrt(Σ_j mf² / C) + EPS                        (рядок)        gg = Σ g²
  now = Σ_i (mf/rd)² / R                               (стовпець)     col = cs > 0 ? cs : now,  cd = sqrt(col) + EPS
  r2d = sqrt(Σ_j (mf/rd/cd)² / C) + EPS                (рядок)
  upd = mf / rd / cd / r2d ;  w = p·wdmul − upd·lr_x  (lr_x — з коробкою передач від gg, рахується в JAX між ядрами)
  m', w' — стохастичне округлення до bf16: побітово та сама формула (x + r16) & 0xFFFF0000, але без цілочисельного
  додавання (перенос молодших 16 біт — порівнянням малих чисел, +ulp — додаванням у f32); r16 — з таблиць хеша.
Ділення — множенням на обернене (nisa.reciprocal): відмінність від jnp — округлення f32 (≲2 ulp f32).

Чотири ядра (кожне ділить роботу між двома ядрами логічного NC, LNC=2, за nl.program_id):
  rows1 (рядки): Σmf², Σg² → rd, gg (часткові по ядрах)       cols (стовпці): Σ(mf/rd)² (PE, f32) → now, cd
  rows2 (рядки): Σ(mf/rd/cd)² → r2d                            apply (рядки): p, m, g → p', m', Σp² (часткові)."""
import os

from . import nki_serial
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
try:
    import nki, nki.language as nl, nki.isa as nisa
except ImportError:   # без NKI (Windows) доступна лише jnp-емуляція ядер (RNK_EMU=1); make() потребує nki
    nki = nl = nisa = None

P = 128
EPS = 1e-8
NCORE = 2


def cw_of(C, even=False):
    for w in (2048, 1280, 1024, 640, 512, 256, 128):
        if C % w == 0 and (not even or (C // w) % NCORE == 0):
            return w
    raise ValueError(C)


def cw_p2(C):
    """Ширина плитки ядер P2: RNK_CW_<C>=w перевизначає cw_of(C) (w | C, w % 128 == 0)."""
    w = int(os.environ.get("RNK_CW_%d" % C, "0"))
    if w:
        assert C % w == 0 and w % 128 == 0, (C, w)
        return w
    return cw_of(C)


def p2_coln(C):
    """RNK_COLN (лише з RNK_P1): стовпцеві суми вузьких ваг (C ≤ 4096) рахує rows_rc, а не запис."""
    return os.environ.get("RNK_COLN", "0") == "1" and os.environ.get("RNK_P1", "0") == "1" and C <= 4096


def make(beta, jfix=None):
    """jfix — номер фішки, якщо m, g подаються складеними (El, R, C) (ядра статистик читають свій зріз без копії)."""
    beta = float(beta)
    omb = float(1.0 - beta)

    MF_ACT = os.environ.get("RNK_MFA", "1") == "1"
    R1B = os.environ.get("RNK_R1B", "0") == "1"
    RNG_HW = os.environ.get("RNK_RNGA", "0") != "0"
    OFS_K = int(os.environ.get("RNK_OFSK", "1"))   # 0 — зсув rt·(C // RT) (таблиця 2C); k — rt·k (таблиця C + RT·k)
    RNG_ENG = nisa.gpsimd_engine if os.environ.get("RNK_RNGA") == "g" else nisa.vector_engine
    BAL = os.environ.get("RNK_BAL", "0") == "1"
    TSLAB = os.environ.get("RNK_TSLAB", "0") == "1" and OFS_K > 0
    # RNK_B3=1: перерозподіл поелементних операцій між рушіями DVE / ACT / Pool (GpSimd простоював) без зміни
    # арифметики (ті самі округлення f32; редукції — на тих самих рушіях, у тому самому порядку). Рушії окремих операцій:
    # RNK_B3_MB (m·β у rows1/colrow), RNK_B3_WA (w32 + p·wd), RNK_B3_SW / RNK_B3_SM (SR w / m) — v | g.
    B3 = os.environ.get("RNK_B3", "0") == "1"
    _E3 = {"v": nisa.vector_engine, "g": nisa.gpsimd_engine, "a": nisa.scalar_engine} if nisa is not None else {}
    B3_MB = _E3.get(os.environ.get("RNK_B3_MB", "g"))
    B3_WA = _E3.get(os.environ.get("RNK_B3_WA", "g"))
    B3_SW = _E3.get(os.environ.get("RNK_B3_SW", "g"))
    B3_SM = _E3.get(os.environ.get("RNK_B3_SM", "v"))

    def _mf(dst, mt, gt):
        if MF_ACT:   # m·β на ACT (копія з множником) — розвантажує векторний рушій
            nisa.activation(dst=dst, op=nl.copy, data=mt, scale=beta)
        else:
            nisa.tensor_scalar(dst=dst, data=mt, op0=nl.multiply, operand0=beta)
        nisa.scalar_tensor_tensor(dst=dst, data=gt, op0=nl.multiply, operand0=omb, op1=nl.add, operand1=dst)

    DQ = os.environ.get("RNK_DQ", "0")

    def _dq(i):
        """Черга DMA: RNK_DQ=1 — HWDGE з чергуванням рушіїв sync / scalar (дві черги замість однієї)."""
        if DQ == "1":
            return dict(dge_mode=nisa.dge_mode.hwdge, engine=(nisa.engine.sync if i % 2 == 0 else nisa.engine.scalar))
        if DQ == "2":     # RNK_DQ=2: черги sync (HWDGE) / SWDGE на Pool (ACT зайнятий обчисленнями — не тригерить DMA)
            return dict(dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync) if i % 2 == 0 else dict(dge_mode=nisa.dge_mode.swdge)

        if DQ in ("3", "5"):     # усе — HWDGE з sync (5: крім записів apply_c, див. _dqa)
            return dict(dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
        if DQ == "4":     # усе — SWDGE (Pool)
            return dict(dge_mode=nisa.dge_mode.swdge)
        return {}

    def _dqa(i):
        """Черги DMA запису (apply_c): RNK_DQ=5 — sync / scalar по черзі (ACT у записі недовантажений), інакше як _dq2."""
        if DQ == "5":
            return dict(dge_mode=nisa.dge_mode.hwdge, engine=(nisa.engine.sync if i % 2 == 0 else nisa.engine.scalar))
        if os.environ.get("RNK_AMQ", "") == "g":     # RNK_AMQ=g: читання mfc і вікна SR у записі — SWDGE
            return dict(dge_mode=nisa.dge_mode.swdge)
        return _dq2(i)

    WQ = os.environ.get("RNK_WQ", "")
    WQ2 = os.environ.get("RNK_WQ2", "0") == "1"     # і дрібні записи rd, r2d — тією ж чергою

    def _dqw():
        """Черга запису mfc: RNK_WQ=s — scalar (HWDGE), g — SWDGE, інакше як _dq2(1)."""
        if WQ == "s":
            return dict(dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.scalar)
        if WQ == "g":
            return dict(dge_mode=nisa.dge_mode.swdge)
        return _dq2(1)

    def _dq2(i):
        """Додаткові черги для решти DMA проходів P2 — лише при RNK_DQ ≥ 2."""
        if _SWQ[0]:
            return dict(dge_mode=nisa.dge_mode.swdge)
        if DQ == "5":
            return dict(dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
        return _dq(i) if DQ in ("2", "3", "4") else {}

    def _sl(a, j, r0, c0, CW):
        return a[r0:r0 + P, c0:c0 + CW] if j is None else a[j, r0:r0 + P, c0:c0 + CW]

    def _load_mg(m, g, r0, c0, CW, j=jfix):
        mt = nl.ndarray((P, CW), dtype=nl.bfloat16, buffer=nl.sbuf)
        gt = nl.ndarray((P, CW), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=mt, src=_sl(m, j, r0, c0, CW), **_dq(0))
        nisa.dma_copy(dst=gt, src=_sl(g, j, r0, c0, CW),
                      **(dict(dge_mode=nisa.dge_mode.swdge) if os.environ.get("RNK_GQ", "") == "g" else _dq(1)))   # RNK_GQ=g: g — SWDGE
        return mt, gt

    def _rowfin(dst_hbm, acc, C, **kw):
        t = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=t, data=acc, op0=nl.multiply, operand0=1.0 / C)
        nisa.activation(dst=t, op=nl.sqrt, data=t)
        nisa.tensor_scalar(dst=t, data=t, op0=nl.add, operand0=EPS)
        nisa.dma_copy(dst=dst_hbm, src=t, **kw)

    def _mf_v(dst, mt, gt):
        nisa.tensor_scalar(dst=dst, data=mt, op0=nl.multiply, operand0=beta, engine=B3_MB if B3 else nisa.vector_engine)
        nisa.scalar_tensor_tensor(dst=dst, data=gt, op0=nl.multiply, operand0=omb, op1=nl.add, operand1=dst)

    @nki_serial.serial      # паралельні потоки run_jobs: трасування NKI — глобальний стан (nki_serial)
    @nki.jit
    def rows1(m, g):
        """→ rd (R,1), gg (NCORE,1) — частки Σg² по ядрах."""
        R, C = m.shape[-2:]
        RH, CW = R // P // NCORE, cw_of(C)
        pid = nl.program_id(0)
        rd_o = nl.ndarray((R, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        gg_o = nl.ndarray((NCORE, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        NCH = C // CW
        ggall = nl.ndarray((P, RH * NCH), dtype=nl.float32, buffer=nl.sbuf)
        ones = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=ones, value=1.0)
        for rt in nl.affine_range(RH):
            r0 = (pid * RH + rt) * P
            accall = nl.ndarray((P, NCH), dtype=nl.float32, buffer=nl.sbuf)
            for c in nl.affine_range(NCH):
                mt, gt = _load_mg(m, g, r0, c * CW, CW)
                mf = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
                sg = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
                if R1B:
                    # RNK_R1B: m·β і Σmf² — ACT, mf і Σg² — DVE (баланс рушіїв)
                    _mf(mf, mt, gt)
                    nisa.scalar_tensor_tensor(dst=sg, data=gt, op0=nl.multiply, operand0=1.0, op1=nl.multiply, operand1=gt,
                                              reduce_op=nl.add, reduce_res=ggall[:, rt * NCH + c:rt * NCH + c + 1])
                else:
                    _mf_v(mf, mt, gt)
                    nisa.activation_reduce(dst=sg, op=nl.square, data=gt, reduce_op=nl.add,
                                           reduce_res=ggall[:, rt * NCH + c:rt * NCH + c + 1])
                sq = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation_reduce(dst=sq, op=nl.square, data=mf, reduce_op=nl.add, reduce_res=accall[:, c:c + 1])
            acc = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=acc, op=nl.add, data=accall, axis=1)
            _rowfin(rd_o[r0:r0 + P, :], acc, C)
        ggp = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=ggp, op=nl.add, data=ggall, axis=1)
        gps = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=gps, stationary=ones, moving=ggp)
        ggs = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ggs, src=gps)
        nisa.dma_copy(dst=gg_o[pid:pid + 1, :], src=ggs)
        return rd_o, gg_o

    @nki_serial.serial      # паралельні потоки run_jobs: трасування NKI — глобальний стан (nki_serial)
    @nki.jit
    def rows1t(m, g, seeds, tab_w):
        """Як rows1 + таблиця випадкових бітів для SR (P, W) uint32 з апаратного ГВЧ GpSimd (XORWOW, засіяний seeds
        (P, 6) uint32 кроку) — GpSimd у rows1 простоює, тож таблиця генерується паралельно з проходом. tab_w — (1, W)
        будь-що: задає ширину W."""
        R, C = m.shape[-2:]
        RH, CW = R // P // NCORE, cw_of(C)
        pid = nl.program_id(0)
        rd_o = nl.ndarray((R, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        gg_o = nl.ndarray((NCORE, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        NCH = C // CW
        ggall = nl.ndarray((P, RH * NCH), dtype=nl.float32, buffer=nl.sbuf)
        ones = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=ones, value=1.0)
        TW = tab_w.shape[1]
        tab_o = nl.ndarray((P, TW), dtype=nl.uint32, buffer=nl.shared_hbm)
        sd = nl.ndarray((P, 6), dtype=nl.uint32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sd, src=seeds[pid])
        nisa.rand_set_state(src_seeds=sd, engine=nisa.gpsimd_engine)
        TB = 1024
        NTB = TW // TB
        TH = NTB // NCORE                       # W кратне NCORE·TB: кожне ядро генерує свою половину стовпців
        for tb in nl.sequential_range(TH):
            t0 = (pid * TH + tb) * TB
            tt = nl.ndarray((P, TB), dtype=nl.uint32, buffer=nl.sbuf)
            nisa.rng(dst=tt, engine=nisa.gpsimd_engine)
            nisa.dma_copy(dst=tab_o[:, t0:t0 + TB], src=tt)
        for rt in nl.affine_range(RH):
            r0 = (pid * RH + rt) * P
            accall = nl.ndarray((P, NCH), dtype=nl.float32, buffer=nl.sbuf)
            for c in nl.affine_range(NCH):
                mt, gt = _load_mg(m, g, r0, c * CW, CW)
                mf = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
                sg = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
                if R1B:
                    # RNK_R1B: m·β і Σmf² — ACT, mf і Σg² — DVE (баланс рушіїв)
                    _mf(mf, mt, gt)
                    nisa.scalar_tensor_tensor(dst=sg, data=gt, op0=nl.multiply, operand0=1.0, op1=nl.multiply, operand1=gt,
                                              reduce_op=nl.add, reduce_res=ggall[:, rt * NCH + c:rt * NCH + c + 1])
                else:
                    _mf_v(mf, mt, gt)
                    nisa.activation_reduce(dst=sg, op=nl.square, data=gt, reduce_op=nl.add,
                                           reduce_res=ggall[:, rt * NCH + c:rt * NCH + c + 1])
                sq = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation_reduce(dst=sq, op=nl.square, data=mf, reduce_op=nl.add, reduce_res=accall[:, c:c + 1])
            acc = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=acc, op=nl.add, data=accall, axis=1)
            _rowfin(rd_o[r0:r0 + P, :], acc, C)
        ggp = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=ggp, op=nl.add, data=ggall, axis=1)
        gps = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=gps, stationary=ones, moving=ggp)
        ggs = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ggs, src=gps)
        nisa.dma_copy(dst=gg_o[pid:pid + 1, :], src=ggs)
        return rd_o, gg_o, tab_o

    @nki_serial.serial      # паралельні потоки run_jobs: трасування NKI — глобальний стан (nki_serial)
    @nki.jit
    def cols(m, g, rd, cs):
        """rd (R,1), cs (1,C) → now (1,C), cd (1,C). Ядра ділять стовпці."""
        R, C = m.shape[-2:]
        RT, CW = R // P, cw_of(C, even=True)
        CH = C // CW // NCORE
        BW = max(w for w in (512, 384, 256, 128) if CW % w == 0)
        NB = CW // BW
        pid = nl.program_id(0)
        now_o = nl.ndarray((1, C), dtype=nl.float32, buffer=nl.shared_hbm)
        cd_o = nl.ndarray((1, C), dtype=nl.float32, buffer=nl.shared_hbm)
        ones = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=ones, value=1.0)
        ird = nl.ndarray((P, RT), dtype=nl.float32, buffer=nl.sbuf)
        for rt in nl.sequential_range(RT):
            nisa.dma_copy(dst=ird[:, rt:rt + 1], src=rd[rt * P:(rt + 1) * P, :])
        nisa.reciprocal(dst=ird, data=ird)
        for c in nl.sequential_range(CH):
            c0 = (pid * CH + c) * CW
            cps = nl.ndarray((1, CW), dtype=nl.float32, buffer=nl.psum)
            for rt in nl.sequential_range(RT):
                mt, gt = _load_mg(m, g, rt * P, c0, CW)
                mf = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
                _mf(mf, mt, gt)
                u = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=u, data=mf, op0=nl.multiply, operand0=ird[:, rt:rt + 1])
                nisa.tensor_tensor(dst=u, data1=u, data2=u, op=nl.multiply)
                for b in nl.static_range(NB):
                    nisa.nc_matmul(dst=cps[:, b * BW:(b + 1) * BW], stationary=ones, moving=u[:, b * BW:(b + 1) * BW])
            nw = nl.ndarray((1, CW), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=nw, data=cps, op0=nl.multiply, operand0=1.0 / R)
            nisa.dma_copy(dst=now_o[:, c0:c0 + CW], src=nw)
            cst = nl.ndarray((1, CW), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=cst, src=cs[:, c0:c0 + CW])
            pos = nl.ndarray((1, CW), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=pos, data=cst, op0=nl.greater, operand0=0.0)
            col = nl.ndarray((1, CW), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=col, data1=cst, data2=nw, op=nl.subtract)     # col = now + pos·(cs − now)
            nisa.tensor_tensor(dst=col, data1=col, data2=pos, op=nl.multiply)
            nisa.tensor_tensor(dst=col, data1=col, data2=nw, op=nl.add)
            nisa.activation(dst=col, op=nl.sqrt, data=col)
            nisa.tensor_scalar(dst=col, data=col, op0=nl.add, operand0=EPS)
            nisa.dma_copy(dst=cd_o[:, c0:c0 + CW], src=col)
        return now_o, cd_o

    @nki_serial.serial      # паралельні потоки run_jobs: трасування NKI — глобальний стан (nki_serial)
    @nki.jit
    def rows2(m, g, rd, icdb):
        """icdb (P,C) = 1/cd на всіх розділах → r2d (R,1)."""
        R, C = m.shape[-2:]
        RH, CW = R // P // NCORE, cw_of(C)
        pid = nl.program_id(0)
        r2_o = nl.ndarray((R, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        for rt in nl.sequential_range(RH):
            r0 = (pid * RH + rt) * P
            ir = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=ir, src=rd[r0:r0 + P, :])
            nisa.reciprocal(dst=ir, data=ir)
            acc = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.memset(dst=acc, value=0.0)
            for c in nl.sequential_range(C // CW):
                mt, gt = _load_mg(m, g, r0, c * CW, CW)
                ic = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
                nisa.dma_copy(dst=ic, src=icdb[:, c * CW:(c + 1) * CW])
                mf = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
                _mf(mf, mt, gt)
                u = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=u, data=mf, op0=nl.multiply, operand0=ir)
                nisa.tensor_tensor(dst=u, data1=u, data2=ic, op=nl.multiply)
                sq = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
                pa = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation_reduce(dst=sq, op=nl.square, data=u, reduce_op=nl.add, reduce_res=pa)
                nisa.tensor_tensor(dst=acc, data1=acc, data2=pa, op=nl.add)
            _rowfin(r2_o[r0:r0 + P, :], acc, C)
        return r2_o

    ENG = {"v": nisa.vector_engine, "g": nisa.gpsimd_engine}
    SR_ENG_M = os.environ.get("RNK_SRM", "v")
    SR_ENG_W = os.environ.get("RNK_SRW", "v")

    def _sr(dst_bf16, x32, r16, CW, eng="v"):
        """dst = bf16((bits(x) + r16) & 0xFFFF0000) — побітово, без цілочисельного додавання великих чисел."""
        e = ENG[eng]
        xi = x32.view(nl.uint32)
        lo = nl.ndarray((P, CW), dtype=nl.uint32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=lo, data=xi, op0=nl.bitwise_and, operand0=0xFFFF, engine=e)
        s = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=s, data1=lo, data2=r16, op=nl.add, engine=e)       # < 2¹⁷ — точно
        ef = ENG[os.environ.get("RNK_SRF", eng)]          # рушій для дійсних операцій (Pool не має цілих tensor_tensor)
        nisa.tensor_scalar(dst=s, data=s, op0=nl.greater_equal, operand0=65536.0, op1=nl.multiply, operand1=2.0 ** -7, engine=ef)
        eb = nl.ndarray((P, CW), dtype=nl.uint32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=eb, data=xi, op0=nl.bitwise_and, operand0=0xFF800000, engine=e)
        hi = nl.ndarray((P, CW), dtype=nl.uint32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=hi, data=xi, op0=nl.bitwise_and, operand0=0xFFFF0000, engine=e)
        nisa.tensor_tensor(dst=s, data1=s, data2=eb.view(nl.float32), op=nl.multiply, engine=ef)
        nisa.tensor_tensor(dst=dst_bf16, data1=s, data2=hi.view(nl.float32), op=nl.add, engine=ef)

    @nki_serial.serial      # паралельні потоки run_jobs: трасування NKI — глобальний стан (nki_serial)
    @nki.jit
    def apply(p, m, g, rd, r2d, icdb, hm, hw, am, aw, sc):
        """p, m, g (R,C) bf16; rd, r2d (R,1) f32; icdb (P,C) f32 = 1/cd; hm, hw (P,C) u32 < 2¹⁶; am, aw (R,1) u32 < 2¹⁶
        (r16 = h[рядок mod P, j] ^ a[рядок]); sc (P,2) f32 [wdmul, −lr_x]. → p', m' (R,C) bf16, pp (NCORE,1) = Σp²."""
        R, C = m.shape[-2:]
        RH, CW = R // P // NCORE, cw_of(C)
        pid = nl.program_id(0)
        p_o = nl.ndarray((R, C), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        m_o = nl.ndarray((R, C), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        pp_o = nl.ndarray((NCORE, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        scs = nl.ndarray((P, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=scs, src=sc)
        ppa = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=ppa, value=0.0)
        ones = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=ones, value=1.0)
        for c in nl.sequential_range(C // CW):
            c0 = c * CW
            ic = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=ic, src=icdb[:, c0:c0 + CW])
            hmt = nl.ndarray((P, CW), dtype=nl.uint32, buffer=nl.sbuf)
            hwt = nl.ndarray((P, CW), dtype=nl.uint32, buffer=nl.sbuf)
            nisa.dma_copy(dst=hmt, src=hm[:, c0:c0 + CW])
            nisa.dma_copy(dst=hwt, src=hw[:, c0:c0 + CW])
            for rt in nl.sequential_range(RH):
                r0 = (pid * RH + rt) * P
                pt = nl.ndarray((P, CW), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=pt, src=p[r0:r0 + P, c0:c0 + CW])
                mt, gt = _load_mg(m, g, r0, c0, CW)
                rv = nl.ndarray((P, 2), dtype=nl.float32, buffer=nl.sbuf)
                nisa.dma_copy(dst=rv[:, 0:1], src=rd[r0:r0 + P, :])
                nisa.dma_copy(dst=rv[:, 1:2], src=r2d[r0:r0 + P, :])
                nisa.reciprocal(dst=rv, data=rv)
                av = nl.ndarray((P, 2), dtype=nl.uint32, buffer=nl.sbuf)
                nisa.dma_copy(dst=av[:, 0:1], src=am[r0:r0 + P, :])
                nisa.dma_copy(dst=av[:, 1:2], src=aw[r0:r0 + P, :])
                mf = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
                _mf(mf, mt, gt)
                u = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
                if BAL:
                    # u = mf·(1/rd)·(1/r2d)·(1/cd): множник рядка — на ACT, стовпця — на Pool
                    rf = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=rf, data1=rv[:, 0:1], data2=rv[:, 1:2], op=nl.multiply)
                    nisa.tensor_tensor(dst=rf, data1=rf, data2=scs[:, 1:2], op=nl.multiply)     # ·(−lr_x)
                    nisa.activation(dst=u, op=nl.copy, data=mf, scale=rf)
                    nisa.tensor_tensor(dst=u, data1=u, data2=ic, op=nl.multiply, engine=nisa.gpsimd_engine)
                else:
                    nisa.tensor_scalar(dst=u, data=mf, op0=nl.multiply, operand0=rv[:, 0:1])
                    nisa.tensor_tensor(dst=u, data1=u, data2=ic, op=nl.multiply)
                    nisa.tensor_scalar(dst=u, data=u, op0=nl.multiply, operand0=rv[:, 1:2])
                pw = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
                pq = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation_reduce(dst=pw, op=nl.square, data=pt, reduce_op=nl.add, reduce_res=pq)
                nisa.tensor_tensor(dst=ppa, data1=ppa, data2=pq, op=nl.add)
                if MF_ACT:
                    nisa.activation(dst=pw, op=nl.copy, data=pt, scale=scs[:, 0:1])
                else:
                    nisa.tensor_scalar(dst=pw, data=pt, op0=nl.multiply, operand0=scs[:, 0:1])
                w32 = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
                if BAL:
                    nisa.tensor_tensor(dst=w32, data1=u, data2=pw, op=nl.add, engine=nisa.gpsimd_engine)
                else:
                    nisa.scalar_tensor_tensor(dst=w32, data=u, op0=nl.multiply, operand0=scs[:, 1:2], op1=nl.add, operand1=pw)
                r16 = nl.ndarray((P, CW), dtype=nl.uint32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=r16, data=hmt, op0=nl.bitwise_xor, operand0=av[:, 0:1])
                mo = nl.ndarray((P, CW), dtype=nl.bfloat16, buffer=nl.sbuf)
                _sr(mo, mf, r16, CW, SR_ENG_M)
                nisa.dma_copy(dst=m_o[r0:r0 + P, c0:c0 + CW], src=mo)
                r16w = nl.ndarray((P, CW), dtype=nl.uint32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=r16w, data=hwt, op0=nl.bitwise_xor, operand0=av[:, 1:2])
                wo = nl.ndarray((P, CW), dtype=nl.bfloat16, buffer=nl.sbuf)
                _sr(wo, w32, r16w, CW, SR_ENG_W)
                nisa.dma_copy(dst=p_o[r0:r0 + P, c0:c0 + CW], src=wo)
        pps = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=pps, stationary=ones, moving=ppa)
        ppo = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ppo, src=pps)
        nisa.dma_copy(dst=pp_o[pid:pid + 1, :], src=ppo)
        return p_o, m_o, pp_o

    def _sr2e(dst_bf16, x32, rq, CW, eng):
        """_sr2 на рушії eng; на Pool — у дійсній арифметиці f32 (16-бітні значення й суми < 2¹⁷ — точні)."""
        xh = x32.view(nl.uint16)
        if eng is nisa.vector_engine:
            up = nl.ndarray((P, CW), dtype=nl.uint16, buffer=nl.sbuf)
        else:
            up = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=up, data1=xh[:, 0:2 * CW:2], data2=rq, op=nl.greater, engine=eng)
        nisa.tensor_tensor(dst=dst_bf16.view(nl.uint16), data1=xh[:, 1:2 * CW:2], data2=up, op=nl.add, engine=eng)

    def _sr2(dst_bf16, x32, rq, CW):
        """Те саме SR двома векторними операціями над 16-бітними половинами f32 (little-endian: [2j] — молодші, [2j+1] —
        старші): перенос ⇔ молодші 16 біт > rq, rq = 2¹⁶ − 1 − r (uint16); біти bf16 = старші 16 біт + перенос
        (сума < 2¹⁷ — точна). Побітово (біти(x) + r) & 0xFFFF0000."""
        V = nisa.vector_engine
        xh = x32.view(nl.uint16)
        up = nl.ndarray((P, CW), dtype=nl.uint16, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=up, data1=xh[:, 0:2 * CW:2], data2=rq, op=nl.greater, engine=V)
        nisa.tensor_tensor(dst=dst_bf16.view(nl.uint16), data1=xh[:, 1:2 * CW:2], data2=up, op=nl.add, engine=V)

    DMASR_M = os.environ.get("RNK_DMASR", "0")     # 1 — SR-перенос у DMA в обох проходах; 2 — лише в записі (apply_c); 3 — лише в rows_rc
    ICH_M = os.environ.get("RNK_ICH", "0")      # 1 — усі ваги; 2 — лише вузькі (C ≤ 4096: широким SBUF потрібен під подвійний буфер mfr)
    MFALT = os.environ.get("RNK_MFALT", "0") == "1"
    TABH = os.environ.get("RNK_TABH", "0") == "1"
    P1 = os.environ.get("RNK_P1", "0") == "1"
    TABW = os.environ.get("RNK_TABW", "0") == "1"
    UALT = os.environ.get("RNK_UALT", "0") == "1"
    PSPL = int(os.environ.get("RNK_PSPL", "0"))
    GGPE = os.environ.get("RNK_GGPE", "0") == "1"
    GGQ = os.environ.get("RNK_GGQ", "0") == "1"
    MFCB = os.environ.get("RNK_MFCB", "0") == "1"
    MRN = os.environ.get("RNK_MRN", "0") == "1"
    MRN2 = os.environ.get("RNK_MRN", "0") in ("2", "3")     # 2: RN на парних плитках c, 3: на непарних
    MRN2_ODD = os.environ.get("RNK_MRN", "0") == "3"
    WADD = os.environ.get("RNK_WADD", "0") == "1"
    assert not MFCB or os.environ.get("RNK_P1", "0") == "1", "RNK_MFCB лише з RNK_P1"
    AQ = os.environ.get("RNK_AQ", "0") == "1"      # RNK_AQ: DMA запису широкої ваги в f1_apply — через SWDGE
    _coln = p2_coln      # rows_rc одним проходом по плитці (без буфера рядка mfr); з RNK_COL1 несумісний
    assert not (P1 and os.environ.get("RNK_COL1", "0") == "1"), "RNK_P1 несумісний з RNK_COL1"
    COL1 = os.environ.get("RNK_COL1", "0") == "1"   # стовпцеві Σ(mfc/rd)² — у проході 1 з того самого квадрата (ACT), а не в записі

    def _sr2_out(dst_hbm, x32, rq, CW, where="a"):
        """SR + запис у HBM. RNK_DMASR=1: додавання переносу робить DMA (dma_compute, f32 над цілими < 2¹⁷ — точно)
        під час запису — на DVE лише порівняння. Побітово те саме, що _sr2 + dma_copy."""
        if DMASR_M == "1" or (DMASR_M == "2" and where == "a") or (DMASR_M == "3" and where == "r"):
            V = nisa.vector_engine
            xh = x32.view(nl.uint16)
            up = nl.ndarray((P, CW), dtype=nl.uint16, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=up, data1=xh[:, 0:2 * CW:2], data2=rq, op=nl.greater, engine=V)
            nisa.dma_compute(dst=dst_hbm.view(nl.uint16), srcs=[xh[:, 1:2 * CW:2], up], reduce_op=nl.add)
        else:
            o = nl.ndarray((P, CW), dtype=nl.bfloat16, buffer=nl.sbuf)
            _sr2(o, x32, rq, CW)
            nisa.dma_copy(dst=dst_hbm, src=o)

    @nki_serial.serial      # паралельні потоки run_jobs: трасування NKI — глобальний стан (nki_serial)
    @nki.jit
    def apply2(p, m, g, rd, r2d, icdb, hmw, sc):
        # hmw: (P, 4C) uint16 — погляд на (P, 2C) uint32 таблиці хеша: [2k] → r для m, [2k+1] → r для w (SR: up ⇔ lo > r)
        """Як apply, але r16 — таблиця hmw (2, P, 2C) uint16 зі значеннями rq = 2¹⁶ − 1 − r (r — випадкові 16 біт;
        [m, w]); плитка рядків rt бере стовпці [rt·(C // RT) + j] (свій зсув вікна — без xor і без значень рядків).
        Цикл: смуга стовпців зовні (1/cd читається раз на смугу), плитки рядків усередині. → p', m', pp."""
        R, C = m.shape[-2:]
        RT = R // P
        RH, CW = RT // NCORE, cw_of(C)
        NCH = C // CW
        pid = nl.program_id(0)
        p_o = nl.ndarray((R, C), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        m_o = nl.ndarray((R, C), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        pp_o = nl.ndarray((NCORE, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        scs = nl.ndarray((P, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=scs, src=sc)
        ones = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=ones, value=1.0)
        ppall = nl.ndarray((P, RH * NCH), dtype=nl.float32, buffer=nl.sbuf)
        # множники рядків усіх плиток цього ядра: rf = (1/rd)·(1/r2d)·(−lr_x)
        rfa = nl.ndarray((P, RH), dtype=nl.float32, buffer=nl.sbuf)
        for rt in nl.affine_range(RH):
            r0 = (pid * RH + rt) * P
            rv = nl.ndarray((P, 2), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=rv[:, 0:1], src=rd[r0:r0 + P, :])
            nisa.dma_copy(dst=rv[:, 1:2], src=r2d[r0:r0 + P, :])
            nisa.reciprocal(dst=rv, data=rv)
            nisa.tensor_tensor(dst=rv[:, 0:1], data1=rv[:, 0:1], data2=rv[:, 1:2], op=nl.multiply, engine=nisa.vector_engine)
            nisa.tensor_tensor(dst=rfa[:, rt:rt + 1], data1=rv[:, 0:1], data2=scs[:, 1:2], op=nl.multiply, engine=nisa.vector_engine)
        for c in nl.affine_range(NCH):
            c0 = c * CW
            ic = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=ic, src=icdb[:, c0:c0 + CW])
            for rt in nl.affine_range(RH):
                rr = pid * RH + rt
                r0 = rr * P
                off = rr * OFS_K if OFS_K else rr * (C // RT)   # свій зсув вікна на кожну плитку рядків
                if RNG_HW:
                    # RNK_RNGA: випадкові біти — апаратний ГВЧ рушія (XORWOW, засіяний seed кроку), без таблиці в HBM
                    hr = nl.ndarray((P, CW), dtype=nl.uint32, buffer=nl.sbuf)
                    nisa.rng(dst=hr, engine=RNG_ENG)
                    hh = hr.view(nl.uint16)
                    hmt, hwt = hh[:, 0:2 * CW:2], hh[:, 1:2 * CW:2]
                else:
                    ht_ = nl.ndarray((P, 2 * CW), dtype=nl.uint16, buffer=nl.sbuf)
                    nisa.dma_copy(dst=ht_, src=hmw[:, 2 * (off + c0):2 * (off + c0 + CW)])
                    hmt, hwt = ht_[:, 0:2 * CW:2], ht_[:, 1:2 * CW:2]
                pt = nl.ndarray((P, CW), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=pt, src=p[r0:r0 + P, c0:c0 + CW])
                mt, gt = _load_mg(m, g, r0, c0, CW)
                mf = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=mf, op=nl.copy, data=mt, scale=beta)
                nisa.scalar_tensor_tensor(dst=mf, data=gt, op0=nl.multiply, operand0=omb, op1=nl.add, operand1=mf)
                u = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=u, op=nl.copy, data=mf, scale=rfa[:, rt:rt + 1])
                pw = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation_reduce(dst=pw, op=nl.square, data=pt, reduce_op=nl.add,
                                       reduce_res=ppall[:, rt * NCH + c:rt * NCH + c + 1])
                nisa.activation(dst=pw, op=nl.copy, data=pt, scale=scs[:, 0:1])
                w32 = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=w32, data1=u, data2=ic, op=nl.multiply, engine=nisa.vector_engine)
                nisa.tensor_tensor(dst=w32, data1=w32, data2=pw, op=nl.add, engine=nisa.vector_engine)
                mo = nl.ndarray((P, CW), dtype=nl.bfloat16, buffer=nl.sbuf)
                _sr2(mo, mf, hmt, CW)
                nisa.dma_copy(dst=m_o[r0:r0 + P, c0:c0 + CW], src=mo)
                wo = nl.ndarray((P, CW), dtype=nl.bfloat16, buffer=nl.sbuf)
                _sr2(wo, w32, hwt, CW)
                nisa.dma_copy(dst=p_o[r0:r0 + P, c0:c0 + CW], src=wo)
        ppa = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=ppa, op=nl.add, data=ppall, axis=1)
        pps = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=pps, stationary=ones, moving=ppa)
        ppo = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ppo, src=pps)
        nisa.dma_copy(dst=pp_o[pid:pid + 1, :], src=ppo)
        return p_o, m_o, pp_o

    @nki_serial.serial      # паралельні потоки run_jobs: трасування NKI — глобальний стан (nki_serial)
    @nki.jit
    def apply2b(p, m, g, rd, r2d, icdb, hmw, sc):
        """Пакетне apply2 для El складених фішок (El, R, C) — без копій зрізів/складання; rd, r2d (El,R,1), icdb (El,P,C),
        hmw (El, P, 4C) uint16, sc (El, P, 2). Решта — як apply2: як apply, але r16 — таблиця hmw (2, P, 2C) uint16 зі значеннями rq = 2¹⁶ − 1 − r (r — випадкові 16 біт;
        [m, w]); плитка рядків rt бере стовпці [rt·(C // RT) + j] (свій зсув вікна — без xor і без значень рядків).
        Цикл: смуга стовпців зовні (1/cd читається раз на смугу), плитки рядків усередині. → p', m', pp."""
        El, R, C = m.shape
        RT = R // P
        RH, CW = RT // NCORE, cw_of(C)
        NCH = C // CW
        pid = nl.program_id(0)
        p_o = nl.ndarray((El, R, C), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        m_o = nl.ndarray((El, R, C), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        pp_o = nl.ndarray((El, NCORE, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        ones = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=ones, value=1.0)
        for j in nl.static_range(El):
          scs = nl.ndarray((P, 2), dtype=nl.float32, buffer=nl.sbuf)
          nisa.dma_copy(dst=scs, src=sc[j])
          ppall = nl.ndarray((P, RH * NCH), dtype=nl.float32, buffer=nl.sbuf)
          # множники рядків усіх плиток цього ядра: rf = (1/rd)·(1/r2d)·(−lr_x)
          rfa = nl.ndarray((P, RH), dtype=nl.float32, buffer=nl.sbuf)
          for rt in nl.affine_range(RH):
              r0 = (pid * RH + rt) * P
              rv = nl.ndarray((P, 2), dtype=nl.float32, buffer=nl.sbuf)
              nisa.dma_copy(dst=rv[:, 0:1], src=rd[j, r0:r0 + P, :])
              nisa.dma_copy(dst=rv[:, 1:2], src=r2d[j, r0:r0 + P, :])
              nisa.reciprocal(dst=rv, data=rv)
              nisa.tensor_tensor(dst=rv[:, 0:1], data1=rv[:, 0:1], data2=rv[:, 1:2], op=nl.multiply, engine=nisa.vector_engine)
              nisa.tensor_tensor(dst=rfa[:, rt:rt + 1], data1=rv[:, 0:1], data2=scs[:, 1:2], op=nl.multiply, engine=nisa.vector_engine)
          for c in nl.affine_range(NCH):
              c0 = c * CW
              ic = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
              nisa.dma_copy(dst=ic, src=icdb[j, :, c0:c0 + CW])
              if TSLAB:   # RNK_TSLAB: одна смуга таблиці на всі плитки рядків ядра (вікна зсунуті на OFS_K)
                  SWD = CW + (RH - 1) * OFS_K
                  o0 = pid * RH * OFS_K
                  slab = nl.ndarray((P, 2 * SWD), dtype=nl.uint16, buffer=nl.sbuf)
                  nisa.dma_copy(dst=slab, src=hmw[j, :, 2 * (o0 + c0):2 * (o0 + c0 + SWD)])
              for rt in nl.affine_range(RH):
                  rr = pid * RH + rt
                  r0 = rr * P
                  off = rr * OFS_K if OFS_K else rr * (C // RT)   # свій зсув вікна на кожну плитку рядків
                  if RNG_HW:
                      # RNK_RNGA: випадкові біти — апаратний ГВЧ рушія (XORWOW, засіяний seed кроку), без таблиці в HBM
                      hr = nl.ndarray((P, CW), dtype=nl.uint32, buffer=nl.sbuf)
                      nisa.rng(dst=hr, engine=RNG_ENG)
                      hh = hr.view(nl.uint16)
                      hmt, hwt = hh[:, 0:2 * CW:2], hh[:, 1:2 * CW:2]
                  else:
                      if TSLAB:
                          hmt = slab[:, 2 * rt * OFS_K:2 * (rt * OFS_K + CW):2]
                          hwt = slab[:, 2 * rt * OFS_K + 1:2 * (rt * OFS_K + CW):2]
                      else:
                          ht_ = nl.ndarray((P, 2 * CW), dtype=nl.uint16, buffer=nl.sbuf)
                          nisa.dma_copy(dst=ht_, src=hmw[j, :, 2 * (off + c0):2 * (off + c0 + CW)])
                          hmt, hwt = ht_[:, 0:2 * CW:2], ht_[:, 1:2 * CW:2]
                  pt = nl.ndarray((P, CW), dtype=nl.bfloat16, buffer=nl.sbuf)
                  nisa.dma_copy(dst=pt, src=p[j, r0:r0 + P, c0:c0 + CW])
                  mt, gt = _load_mg(m, g, r0, c0, CW, j)
                  mf = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
                  nisa.activation(dst=mf, op=nl.copy, data=mt, scale=beta)
                  nisa.scalar_tensor_tensor(dst=mf, data=gt, op0=nl.multiply, operand0=omb, op1=nl.add, operand1=mf)
                  pw = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
                  nisa.activation_reduce(dst=pw, op=nl.square, data=pt, reduce_op=nl.add,
                                         reduce_res=ppall[:, rt * NCH + c:rt * NCH + c + 1])
                  nisa.activation(dst=pw, op=nl.copy, data=pt, scale=scs[:, 0:1])
                  w32 = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
                  if B3:
                      # (mf·rf)·(1/cd) однією операцією DVE (те саме округлення f32), + p·wd — на B3_WA
                      nisa.scalar_tensor_tensor(dst=w32, data=mf, op0=nl.multiply, operand0=rfa[:, rt:rt + 1],
                                                op1=nl.multiply, operand1=ic)
                      nisa.tensor_tensor(dst=w32, data1=w32, data2=pw, op=nl.add, engine=B3_WA)
                  else:
                      u = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
                      nisa.activation(dst=u, op=nl.copy, data=mf, scale=rfa[:, rt:rt + 1])
                      nisa.tensor_tensor(dst=w32, data1=u, data2=ic, op=nl.multiply, engine=nisa.vector_engine)
                      nisa.tensor_tensor(dst=w32, data1=w32, data2=pw, op=nl.add, engine=nisa.vector_engine)
                  mo = nl.ndarray((P, CW), dtype=nl.bfloat16, buffer=nl.sbuf)
                  if B3:
                      _sr2e(mo, mf, hmt, CW, B3_SM)
                  else:
                      _sr2(mo, mf, hmt, CW)
                  nisa.dma_copy(dst=m_o[j, r0:r0 + P, c0:c0 + CW], src=mo)
                  wo = nl.ndarray((P, CW), dtype=nl.bfloat16, buffer=nl.sbuf)
                  if B3:
                      _sr2e(wo, w32, hwt, CW, B3_SW)
                  else:
                      _sr2(wo, w32, hwt, CW)
                  nisa.dma_copy(dst=p_o[j, r0:r0 + P, c0:c0 + CW], src=wo)
          ppa = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
          nisa.tensor_reduce(dst=ppa, op=nl.add, data=ppall, axis=1)
          pps = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.psum)
          nisa.nc_matmul(dst=pps, stationary=ones, moving=ppa)
          ppo = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
          nisa.tensor_copy(dst=ppo, src=pps)
          nisa.dma_copy(dst=pp_o[j, pid:pid + 1, :], src=ppo)
        return p_o, m_o, pp_o

    @nki_serial.serial      # паралельні потоки run_jobs: трасування NKI — глобальний стан (nki_serial)
    @nki.jit
    def colrow(m, g, rd, cs):
        """Злиті cols + rows2: на смугу стовпців (усі рядки в SBUF як sq = (mf/rd)², ACT) — стовпцеві суми (PE, f32) →
        now, cd; далі Σ_j sq·(1/cd)² по рядках (DVE з накопиченням). Ядра ділять стовпці; рядкові суми — частки по ядрах.
        → now (1,C), cd (1,C), S (NCORE, R, 1): r2d = sqrt(ΣS/C)+EPS рахує JAX."""
        R, C = m.shape[-2:]
        RT = R // P
        CW = next(w for w in (512, 256, 128) if C % (w * NCORE) == 0 and RT * w * 4 <= int(os.environ.get("RNK_SQB", "160000")))
        CH = C // CW // NCORE
        BW = min(CW, 512)
        NB = CW // BW
        pid = nl.program_id(0)
        now_o = nl.ndarray((1, C), dtype=nl.float32, buffer=nl.shared_hbm)
        cd_o = nl.ndarray((1, C), dtype=nl.float32, buffer=nl.shared_hbm)
        s_o = nl.ndarray((NCORE, R, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        ones = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=ones, value=1.0)
        ones_r = nl.ndarray((1, P), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=ones_r, value=1.0)
        ird = nl.ndarray((P, RT), dtype=nl.float32, buffer=nl.sbuf)
        for rt in nl.sequential_range(RT):
            nisa.dma_copy(dst=ird[:, rt:rt + 1], src=rd[rt * P:(rt + 1) * P, :])
        nisa.reciprocal(dst=ird, data=ird)
        accall = nl.ndarray((P, RT, CH), dtype=nl.float32, buffer=nl.sbuf)
        for c in nl.sequential_range(CH):
            c0 = (pid * CH + c) * CW
            sq = nl.ndarray((P, RT, CW), dtype=nl.float32, buffer=nl.sbuf)
            cps = nl.ndarray((1, CW), dtype=nl.float32, buffer=nl.psum)
            for rt in nl.affine_range(RT):
                mt, gt = _load_mg(m, g, rt * P, c0, CW)
                mf = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
                if B3:
                    nisa.tensor_scalar(dst=mf, data=mt, op0=nl.multiply, operand0=beta, engine=B3_MB)
                else:
                    nisa.activation(dst=mf, op=nl.copy, data=mt, scale=beta)
                nisa.scalar_tensor_tensor(dst=mf, data=gt, op0=nl.multiply, operand0=omb, op1=nl.add, operand1=mf)
                nisa.activation(dst=sq[:, rt, :], op=nl.square, data=mf, scale=ird[:, rt:rt + 1])
                for b in nl.static_range(NB):
                    nisa.nc_matmul(dst=cps[:, b * BW:(b + 1) * BW], stationary=ones, moving=sq[:, rt, b * BW:(b + 1) * BW])
            nw = nl.ndarray((1, CW), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=nw, data=cps, op0=nl.multiply, operand0=1.0 / R)
            nisa.dma_copy(dst=now_o[:, c0:c0 + CW], src=nw)
            cst = nl.ndarray((1, CW), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=cst, src=cs[:, c0:c0 + CW])
            pos = nl.ndarray((1, CW), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=pos, data=cst, op0=nl.greater, operand0=0.0)
            col = nl.ndarray((1, CW), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=col, data1=cst, data2=nw, op=nl.subtract)
            nisa.tensor_tensor(dst=col, data1=col, data2=pos, op=nl.multiply)
            nisa.tensor_tensor(dst=col, data1=col, data2=nw, op=nl.add)
            nisa.activation(dst=col, op=nl.sqrt, data=col)
            nisa.tensor_scalar(dst=col, data=col, op0=nl.add, operand0=EPS)
            nisa.dma_copy(dst=cd_o[:, c0:c0 + CW], src=col)
            ic2 = nl.ndarray((1, CW), dtype=nl.float32, buffer=nl.sbuf)
            nisa.reciprocal(dst=ic2, data=col)
            nisa.tensor_tensor(dst=ic2, data1=ic2, data2=ic2, op=nl.multiply)
            icb = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
            for b in nl.static_range(NB):
                bps = nl.ndarray((P, BW), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=bps, stationary=ones_r, moving=ic2[:, b * BW:(b + 1) * BW])
                nisa.tensor_copy(dst=icb[:, b * BW:(b + 1) * BW], src=bps)
            for rt in nl.affine_range(RT):
                junk = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=junk, data=sq[:, rt, :], op0=nl.multiply, operand0=1.0, op1=nl.multiply,
                                          operand1=icb, reduce_op=nl.add, reduce_res=accall[:, rt, c:c + 1])
        acc = nl.ndarray((P, RT), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=acc, op=nl.add, data=accall, axis=2)
        for rt in nl.sequential_range(RT):
            nisa.dma_copy(dst=s_o[pid, rt * P:(rt + 1) * P, :], src=acc[:, rt:rt + 1])
        return now_o, cd_o, s_o

    # ---- RNK_MFS=1: mf = m·β + g·(1−β) рахується один раз (rows1b, пакетно на всі El фішок) і пишеться в HBM (f32);
    # colrow_mf / apply2b_mf читають mf замість m, g — без двох повторних обчислень mf (−4 операції DVE/ACT на елемент,
    # +4 Б/ел запису). Арифметика та сама (m·β на ACT — те саме округлення f32), редукції — ті самі й у тому ж порядку.
    def _rows1b_body(m, g, rd_o, gg_o, mf_o, El, R, C, pid):
        RH, CW = R // P // NCORE, cw_of(C)
        NCH = C // CW
        ones = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=ones, value=1.0)
        for j in nl.static_range(El):
            ggall = nl.ndarray((P, RH * NCH), dtype=nl.float32, buffer=nl.sbuf)
            for rt in nl.affine_range(RH):
                r0 = (pid * RH + rt) * P
                accall = nl.ndarray((P, NCH), dtype=nl.float32, buffer=nl.sbuf)
                for c in nl.affine_range(NCH):
                    mt, gt = _load_mg(m, g, r0, c * CW, CW, j)
                    mf = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
                    if MFS_MB == "a":
                        nisa.activation(dst=mf, op=nl.copy, data=mt, scale=beta)
                    else:
                        nisa.tensor_scalar(dst=mf, data=mt, op0=nl.multiply, operand0=beta, engine=nisa.vector_engine)
                    nisa.scalar_tensor_tensor(dst=mf, data=gt, op0=nl.multiply, operand0=omb, op1=nl.add, operand1=mf)
                    nisa.dma_copy(dst=mf_o[j, r0:r0 + P, c * CW:(c + 1) * CW], src=mf)
                    sg = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation_reduce(dst=sg, op=nl.square, data=gt, reduce_op=nl.add,
                                           reduce_res=ggall[:, rt * NCH + c:rt * NCH + c + 1])
                    sq = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation_reduce(dst=sq, op=nl.square, data=mf, reduce_op=nl.add, reduce_res=accall[:, c:c + 1])
                acc = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_reduce(dst=acc, op=nl.add, data=accall, axis=1)
                _rowfin(rd_o[j, r0:r0 + P, :], acc, C)
            ggp = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=ggp, op=nl.add, data=ggall, axis=1)
            gps = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=gps, stationary=ones, moving=ggp)
            ggs = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=ggs, src=gps)
            nisa.dma_copy(dst=gg_o[j, pid:pid + 1, :], src=ggs)

    MFS_MB = os.environ.get("RNK_MFS_MB", "a")
    CR_AFF = os.environ.get("RNK_CRA", "0") == "1"     # m·β у rows1b: a — ACT, v — DVE (як rows1)

    @nki_serial.serial
    @nki.jit
    def rows1b(m, g):
        """m, g (El,R,C) bf16 → rd (El,R,1), gg (El,NCORE,1), mf (El,R,C) f32."""
        El, R, C = m.shape
        pid = nl.program_id(0)
        rd_o = nl.ndarray((El, R, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        gg_o = nl.ndarray((El, NCORE, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        mf_o = nl.ndarray((El, R, C), dtype=nl.float32, buffer=nl.shared_hbm)
        _rows1b_body(m, g, rd_o, gg_o, mf_o, El, R, C, pid)
        return rd_o, gg_o, mf_o

    @nki_serial.serial
    @nki.jit
    def rows1bt(m, g, seeds, tab_w):
        """rows1b + таблиця бітів SR з ГВЧ GpSimd (як rows1t: той самий порядок генерації — ті самі біти)."""
        El, R, C = m.shape
        pid = nl.program_id(0)
        rd_o = nl.ndarray((El, R, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        gg_o = nl.ndarray((El, NCORE, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        mf_o = nl.ndarray((El, R, C), dtype=nl.float32, buffer=nl.shared_hbm)
        TW = tab_w.shape[1]
        tab_o = nl.ndarray((P, TW), dtype=nl.uint32, buffer=nl.shared_hbm)
        sd = nl.ndarray((P, 6), dtype=nl.uint32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sd, src=seeds[pid])
        nisa.rand_set_state(src_seeds=sd, engine=nisa.gpsimd_engine)
        TB = 1024
        NTB = TW // TB
        TH = NTB // NCORE
        for tb in nl.sequential_range(TH):
            t0 = (pid * TH + tb) * TB
            tt = nl.ndarray((P, TB), dtype=nl.uint32, buffer=nl.sbuf)
            nisa.rng(dst=tt, engine=nisa.gpsimd_engine)
            nisa.dma_copy(dst=tab_o[:, t0:t0 + TB], src=tt)
        _rows1b_body(m, g, rd_o, gg_o, mf_o, El, R, C, pid)
        return rd_o, gg_o, mf_o, tab_o

    @nki_serial.serial
    @nki.jit
    def colrow_mf(mfs, rd, cs):
        """Як colrow, але читає mf (El,R,C) f32 (зріз jfix) замість m, g."""
        R, C = mfs.shape[-2:]
        RT = R // P
        CW = next(w for w in (512, 256, 128) if C % (w * NCORE) == 0 and RT * w * 4 <= int(os.environ.get("RNK_SQB_MF", os.environ.get("RNK_SQB", "160000"))))
        CH = C // CW // NCORE
        BW = min(CW, 512)
        NB = CW // BW
        pid = nl.program_id(0)
        now_o = nl.ndarray((1, C), dtype=nl.float32, buffer=nl.shared_hbm)
        cd_o = nl.ndarray((1, C), dtype=nl.float32, buffer=nl.shared_hbm)
        s_o = nl.ndarray((NCORE, R, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        ones = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=ones, value=1.0)
        ones_r = nl.ndarray((1, P), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=ones_r, value=1.0)
        ird = nl.ndarray((P, RT), dtype=nl.float32, buffer=nl.sbuf)
        for rt in nl.sequential_range(RT):
            nisa.dma_copy(dst=ird[:, rt:rt + 1], src=rd[rt * P:(rt + 1) * P, :])
        nisa.reciprocal(dst=ird, data=ird)
        accall = nl.ndarray((P, RT, CH), dtype=nl.float32, buffer=nl.sbuf)
        for c in (nl.affine_range(CH) if CR_AFF else nl.sequential_range(CH)):   # RNK_CRA=1: смуги з перекриттям
            c0 = (pid * CH + c) * CW
            sq = nl.ndarray((P, RT, CW), dtype=nl.float32, buffer=nl.sbuf)
            cps = nl.ndarray((1, CW), dtype=nl.float32, buffer=nl.psum)
            for rt in nl.affine_range(RT):
                mf = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
                nisa.dma_copy(dst=mf, src=_sl(mfs, jfix, rt * P, c0, CW), **_dq(rt))
                nisa.activation(dst=sq[:, rt, :], op=nl.square, data=mf, scale=ird[:, rt:rt + 1])
                for b in nl.static_range(NB):
                    nisa.nc_matmul(dst=cps[:, b * BW:(b + 1) * BW], stationary=ones, moving=sq[:, rt, b * BW:(b + 1) * BW])
            nw = nl.ndarray((1, CW), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=nw, data=cps, op0=nl.multiply, operand0=1.0 / R)
            nisa.dma_copy(dst=now_o[:, c0:c0 + CW], src=nw)
            cst = nl.ndarray((1, CW), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=cst, src=cs[:, c0:c0 + CW])
            pos = nl.ndarray((1, CW), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=pos, data=cst, op0=nl.greater, operand0=0.0)
            col = nl.ndarray((1, CW), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=col, data1=cst, data2=nw, op=nl.subtract)
            nisa.tensor_tensor(dst=col, data1=col, data2=pos, op=nl.multiply)
            nisa.tensor_tensor(dst=col, data1=col, data2=nw, op=nl.add)
            nisa.activation(dst=col, op=nl.sqrt, data=col)
            nisa.tensor_scalar(dst=col, data=col, op0=nl.add, operand0=EPS)
            nisa.dma_copy(dst=cd_o[:, c0:c0 + CW], src=col)
            ic2 = nl.ndarray((1, CW), dtype=nl.float32, buffer=nl.sbuf)
            nisa.reciprocal(dst=ic2, data=col)
            nisa.tensor_tensor(dst=ic2, data1=ic2, data2=ic2, op=nl.multiply)
            icb = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
            for b in nl.static_range(NB):
                bps = nl.ndarray((P, BW), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=bps, stationary=ones_r, moving=ic2[:, b * BW:(b + 1) * BW])
                nisa.tensor_copy(dst=icb[:, b * BW:(b + 1) * BW], src=bps)
            for rt in nl.affine_range(RT):
                junk = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=junk, data=sq[:, rt, :], op0=nl.multiply, operand0=1.0, op1=nl.multiply,
                                          operand1=icb, reduce_op=nl.add, reduce_res=accall[:, rt, c:c + 1])
        acc = nl.ndarray((P, RT), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=acc, op=nl.add, data=accall, axis=2)
        for rt in nl.sequential_range(RT):
            nisa.dma_copy(dst=s_o[pid, rt * P:(rt + 1) * P, :], src=acc[:, rt:rt + 1])
        return now_o, cd_o, s_o

    MFS_U = os.environ.get("RNK_MFS_U", "a")    # u = mf·rf: a — ACT (як apply2b), v — злито в одну операцію DVE

    @nki_serial.serial
    @nki.jit
    def apply2b_mf(p, mfs, rd, r2d, icdb, hmw, sc):
        """Як apply2b, але mf (El,R,C) f32 з rows1b замість m, g."""
        El, R, C = mfs.shape
        RT = R // P
        RH, CW = RT // NCORE, cw_of(C)
        NCH = C // CW
        pid = nl.program_id(0)
        p_o = nl.ndarray((El, R, C), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        m_o = nl.ndarray((El, R, C), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        pp_o = nl.ndarray((El, NCORE, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        ones = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=ones, value=1.0)
        for j in nl.static_range(El):
          scs = nl.ndarray((P, 2), dtype=nl.float32, buffer=nl.sbuf)
          nisa.dma_copy(dst=scs, src=sc[j])
          ppall = nl.ndarray((P, RH * NCH), dtype=nl.float32, buffer=nl.sbuf)
          rfa = nl.ndarray((P, RH), dtype=nl.float32, buffer=nl.sbuf)
          for rt in nl.affine_range(RH):
              r0 = (pid * RH + rt) * P
              rv = nl.ndarray((P, 2), dtype=nl.float32, buffer=nl.sbuf)
              nisa.dma_copy(dst=rv[:, 0:1], src=rd[j, r0:r0 + P, :])
              nisa.dma_copy(dst=rv[:, 1:2], src=r2d[j, r0:r0 + P, :])
              nisa.reciprocal(dst=rv, data=rv)
              nisa.tensor_tensor(dst=rv[:, 0:1], data1=rv[:, 0:1], data2=rv[:, 1:2], op=nl.multiply, engine=nisa.vector_engine)
              nisa.tensor_tensor(dst=rfa[:, rt:rt + 1], data1=rv[:, 0:1], data2=scs[:, 1:2], op=nl.multiply, engine=nisa.vector_engine)
          for c in nl.affine_range(NCH):
              c0 = c * CW
              ic = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
              nisa.dma_copy(dst=ic, src=icdb[j, :, c0:c0 + CW])
              if TSLAB:   # RNK_TSLAB: одна смуга таблиці на всі плитки рядків ядра (вікна зсунуті на OFS_K)
                  SWD = CW + (RH - 1) * OFS_K
                  o0 = pid * RH * OFS_K
                  slab = nl.ndarray((P, 2 * SWD), dtype=nl.uint16, buffer=nl.sbuf)
                  nisa.dma_copy(dst=slab, src=hmw[j, :, 2 * (o0 + c0):2 * (o0 + c0 + SWD)])
              for rt in nl.affine_range(RH):
                  rr = pid * RH + rt
                  r0 = rr * P
                  off = rr * OFS_K if OFS_K else rr * (C // RT)
                  if TSLAB:
                      hmt = slab[:, 2 * rt * OFS_K:2 * (rt * OFS_K + CW):2]
                      hwt = slab[:, 2 * rt * OFS_K + 1:2 * (rt * OFS_K + CW):2]
                  else:
                      ht_ = nl.ndarray((P, 2 * CW), dtype=nl.uint16, buffer=nl.sbuf)
                      nisa.dma_copy(dst=ht_, src=hmw[j, :, 2 * (off + c0):2 * (off + c0 + CW)])
                      hmt, hwt = ht_[:, 0:2 * CW:2], ht_[:, 1:2 * CW:2]
                  pt = nl.ndarray((P, CW), dtype=nl.bfloat16, buffer=nl.sbuf)
                  nisa.dma_copy(dst=pt, src=p[j, r0:r0 + P, c0:c0 + CW], **_dq(0))
                  mf = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
                  nisa.dma_copy(dst=mf, src=mfs[j, r0:r0 + P, c0:c0 + CW], **_dq(1))
                  pw = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
                  nisa.activation_reduce(dst=pw, op=nl.square, data=pt, reduce_op=nl.add,
                                         reduce_res=ppall[:, rt * NCH + c:rt * NCH + c + 1])
                  nisa.activation(dst=pw, op=nl.copy, data=pt, scale=scs[:, 0:1])
                  w32 = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
                  if MFS_U == "a":
                      u = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
                      nisa.activation(dst=u, op=nl.copy, data=mf, scale=rfa[:, rt:rt + 1])
                      nisa.tensor_tensor(dst=w32, data1=u, data2=ic, op=nl.multiply, engine=nisa.vector_engine)
                  else:
                      nisa.scalar_tensor_tensor(dst=w32, data=mf, op0=nl.multiply, operand0=rfa[:, rt:rt + 1],
                                                op1=nl.multiply, operand1=ic)
                  nisa.tensor_tensor(dst=w32, data1=w32, data2=pw, op=nl.add, engine=nisa.vector_engine)
                  mo = nl.ndarray((P, CW), dtype=nl.bfloat16, buffer=nl.sbuf)
                  _sr2(mo, mf, hmt, CW)
                  nisa.dma_copy(dst=m_o[j, r0:r0 + P, c0:c0 + CW], src=mo)
                  wo = nl.ndarray((P, CW), dtype=nl.bfloat16, buffer=nl.sbuf)
                  _sr2(wo, w32, hwt, CW)
                  nisa.dma_copy(dst=p_o[j, r0:r0 + P, c0:c0 + CW], src=wo)
          ppa = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
          nisa.tensor_reduce(dst=ppa, op=nl.add, data=ppall, axis=1)
          pps = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.psum)
          nisa.nc_matmul(dst=pps, stationary=ones, moving=ppa)
          ppo = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
          nisa.tensor_copy(dst=ppo, src=pps)
          nisa.dma_copy(dst=pp_o[j, pid:pid + 1, :], src=ppo)
        return p_o, m_o, pp_o

    make.mfs = (rows1b, rows1bt, colrow_mf, apply2b_mf)
    # ---- RNK_MFS=2: ще й SR m' (не залежить від статистик) — у проході rows1b (DVE там вільний), запис w — apply2b_w.
    # Біти SR — та сама таблиця (rngtab: той самий код генерації, що в rows1t) і ті самі вікна (b0 фішки + зсув плитки).
    @nki_serial.serial
    @nki.jit
    def rngtab(seeds, tab_w):
        """Таблиця бітів SR (P, W) uint32 з ГВЧ GpSimd — побітово та сама, що генерує rows1t."""
        TW = tab_w.shape[1]
        pid = nl.program_id(0)
        tab_o = nl.ndarray((P, TW), dtype=nl.uint32, buffer=nl.shared_hbm)
        sd = nl.ndarray((P, 6), dtype=nl.uint32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sd, src=seeds[pid])
        nisa.rand_set_state(src_seeds=sd, engine=nisa.gpsimd_engine)
        TB = 1024
        NTB = TW // TB
        TH = NTB // NCORE
        for tb in nl.sequential_range(TH):
            t0 = (pid * TH + tb) * TB
            tt = nl.ndarray((P, TB), dtype=nl.uint32, buffer=nl.sbuf)
            nisa.rng(dst=tt, engine=nisa.gpsimd_engine)
            nisa.dma_copy(dst=tab_o[:, t0:t0 + TB], src=tt)
        return tab_o

    _R1S = {}

    def rows1bs(b0s):
        """rows1b + SR m' (El,R,C) bf16; b0s — статичні зсуви вікон таблиці (у стовпцях uint32) по фішках j.
        hmw — уся таблиця (P, W) uint32 (16-бітні половини — поглядом плитки в SBUF: [2k] молодші — r для m)."""
        b0s = tuple(int(b) for b in b0s)
        if b0s in _R1S:
            return _R1S[b0s]

        @nki_serial.serial
        @nki.jit
        def rows1bs_k(m, g, hmw):
            El, R, C = m.shape
            RT = R // P
            RH, CW = RT // NCORE, cw_of(C)
            NCH = C // CW
            pid = nl.program_id(0)
            rd_o = nl.ndarray((El, R, 1), dtype=nl.float32, buffer=nl.shared_hbm)
            gg_o = nl.ndarray((El, NCORE, 1), dtype=nl.float32, buffer=nl.shared_hbm)
            mf_o = nl.ndarray((El, R, C), dtype=nl.float32, buffer=nl.shared_hbm)
            m_o = nl.ndarray((El, R, C), dtype=nl.bfloat16, buffer=nl.shared_hbm)
            ones = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.memset(dst=ones, value=1.0)
            for j in nl.static_range(El):
                b0 = b0s[j]
                ggall = nl.ndarray((P, RH * NCH), dtype=nl.float32, buffer=nl.sbuf)
                if TSLAB:
                    # RNK_TSLAB: смуги стовпців зовні, одна смуга таблиці на всі плитки рядків ядра (вікна зсунуті на OFS_K)
                    acc3 = nl.ndarray((P, RH, NCH), dtype=nl.float32, buffer=nl.sbuf)
                    SWD = CW + (RH - 1) * OFS_K
                    for c in nl.affine_range(NCH):
                        c0 = c * CW
                        s32 = nl.ndarray((P, SWD), dtype=nl.uint32, buffer=nl.sbuf)
                        o0 = b0 + pid * RH * OFS_K
                        nisa.dma_copy(dst=s32, src=hmw[:, o0 + c0:o0 + c0 + SWD])
                        s16 = s32.view(nl.uint16)
                        for rt in nl.affine_range(RH):
                            r0 = (pid * RH + rt) * P
                            mt, gt = _load_mg(m, g, r0, c0, CW, j)
                            mf = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
                            if MFS_MB == "a":
                                nisa.activation(dst=mf, op=nl.copy, data=mt, scale=beta)
                            else:
                                nisa.tensor_scalar(dst=mf, data=mt, op0=nl.multiply, operand0=beta, engine=nisa.vector_engine)
                            nisa.scalar_tensor_tensor(dst=mf, data=gt, op0=nl.multiply, operand0=omb, op1=nl.add, operand1=mf)
                            nisa.dma_copy(dst=mf_o[j, r0:r0 + P, c0:c0 + CW], src=mf)
                            mo = nl.ndarray((P, CW), dtype=nl.bfloat16, buffer=nl.sbuf)
                            _sr2(mo, mf, s16[:, 2 * rt * OFS_K:2 * (rt * OFS_K + CW):2], CW)
                            nisa.dma_copy(dst=m_o[j, r0:r0 + P, c0:c0 + CW], src=mo)
                            sg = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
                            nisa.activation_reduce(dst=sg, op=nl.square, data=gt, reduce_op=nl.add,
                                                   reduce_res=ggall[:, rt * NCH + c:rt * NCH + c + 1])
                            sq = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
                            nisa.activation_reduce(dst=sq, op=nl.square, data=mf, reduce_op=nl.add, reduce_res=acc3[:, rt, c:c + 1])
                    for rt in nl.affine_range(RH):
                        r0 = (pid * RH + rt) * P
                        acc = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_reduce(dst=acc, op=nl.add, data=acc3[:, rt, :], axis=1)
                        _rowfin(rd_o[j, r0:r0 + P, :], acc, C)
                for rt in ([] if TSLAB else nl.affine_range(RH)):
                    rr = pid * RH + rt
                    r0 = rr * P
                    off = b0 + (rr * OFS_K if OFS_K else rr * (C // RT))
                    accall = nl.ndarray((P, NCH), dtype=nl.float32, buffer=nl.sbuf)
                    for c in nl.affine_range(NCH):
                        c0 = c * CW
                        mt, gt = _load_mg(m, g, r0, c0, CW, j)
                        h32 = nl.ndarray((P, CW), dtype=nl.uint32, buffer=nl.sbuf)
                        nisa.dma_copy(dst=h32, src=hmw[:, off + c0:off + c0 + CW])
                        ht_ = h32.view(nl.uint16)
                        mf = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
                        if MFS_MB == "a":
                            nisa.activation(dst=mf, op=nl.copy, data=mt, scale=beta)
                        else:
                            nisa.tensor_scalar(dst=mf, data=mt, op0=nl.multiply, operand0=beta, engine=nisa.vector_engine)
                        nisa.scalar_tensor_tensor(dst=mf, data=gt, op0=nl.multiply, operand0=omb, op1=nl.add, operand1=mf)
                        nisa.dma_copy(dst=mf_o[j, r0:r0 + P, c0:c0 + CW], src=mf)
                        mo = nl.ndarray((P, CW), dtype=nl.bfloat16, buffer=nl.sbuf)
                        _sr2(mo, mf, ht_[:, 0:2 * CW:2], CW)
                        nisa.dma_copy(dst=m_o[j, r0:r0 + P, c0:c0 + CW], src=mo)
                        sg = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.activation_reduce(dst=sg, op=nl.square, data=gt, reduce_op=nl.add,
                                               reduce_res=ggall[:, rt * NCH + c:rt * NCH + c + 1])
                        sq = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.activation_reduce(dst=sq, op=nl.square, data=mf, reduce_op=nl.add, reduce_res=accall[:, c:c + 1])
                    acc = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_reduce(dst=acc, op=nl.add, data=accall, axis=1)
                    _rowfin(rd_o[j, r0:r0 + P, :], acc, C)
                ggp = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_reduce(dst=ggp, op=nl.add, data=ggall, axis=1)
                gps = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=gps, stationary=ones, moving=ggp)
                ggs = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=ggs, src=gps)
                nisa.dma_copy(dst=gg_o[j, pid:pid + 1, :], src=ggs)
            return rd_o, gg_o, mf_o, m_o

        _R1S[b0s] = rows1bs_k
        return rows1bs_k

    @nki_serial.serial
    @nki.jit
    def apply2b_w(p, mfs, rd, r2d, icdb, hmw, sc):
        """apply2b_mf без m' (m' уже записав rows1bs) → p', pp."""
        El, R, C = mfs.shape
        RT = R // P
        RH, CW = RT // NCORE, cw_of(C)
        NCH = C // CW
        pid = nl.program_id(0)
        p_o = nl.ndarray((El, R, C), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        pp_o = nl.ndarray((El, NCORE, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        ones = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=ones, value=1.0)
        for j in nl.static_range(El):
          scs = nl.ndarray((P, 2), dtype=nl.float32, buffer=nl.sbuf)
          nisa.dma_copy(dst=scs, src=sc[j])
          ppall = nl.ndarray((P, RH * NCH), dtype=nl.float32, buffer=nl.sbuf)
          rfa = nl.ndarray((P, RH), dtype=nl.float32, buffer=nl.sbuf)
          for rt in nl.affine_range(RH):
              r0 = (pid * RH + rt) * P
              rv = nl.ndarray((P, 2), dtype=nl.float32, buffer=nl.sbuf)
              nisa.dma_copy(dst=rv[:, 0:1], src=rd[j, r0:r0 + P, :])
              nisa.dma_copy(dst=rv[:, 1:2], src=r2d[j, r0:r0 + P, :])
              nisa.reciprocal(dst=rv, data=rv)
              nisa.tensor_tensor(dst=rv[:, 0:1], data1=rv[:, 0:1], data2=rv[:, 1:2], op=nl.multiply, engine=nisa.vector_engine)
              nisa.tensor_tensor(dst=rfa[:, rt:rt + 1], data1=rv[:, 0:1], data2=scs[:, 1:2], op=nl.multiply, engine=nisa.vector_engine)
          for c in nl.affine_range(NCH):
              c0 = c * CW
              ic = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
              nisa.dma_copy(dst=ic, src=icdb[j, :, c0:c0 + CW])
              if TSLAB:   # RNK_TSLAB: одна смуга таблиці на всі плитки рядків ядра (вікна зсунуті на OFS_K)
                  SWD = CW + (RH - 1) * OFS_K
                  o0 = pid * RH * OFS_K
                  slab = nl.ndarray((P, 2 * SWD), dtype=nl.uint16, buffer=nl.sbuf)
                  nisa.dma_copy(dst=slab, src=hmw[j, :, 2 * (o0 + c0):2 * (o0 + c0 + SWD)])
              for rt in nl.affine_range(RH):
                  rr = pid * RH + rt
                  r0 = rr * P
                  off = rr * OFS_K if OFS_K else rr * (C // RT)
                  if TSLAB:
                      hmt = slab[:, 2 * rt * OFS_K:2 * (rt * OFS_K + CW):2]
                      hwt = slab[:, 2 * rt * OFS_K + 1:2 * (rt * OFS_K + CW):2]
                  else:
                      ht_ = nl.ndarray((P, 2 * CW), dtype=nl.uint16, buffer=nl.sbuf)
                      nisa.dma_copy(dst=ht_, src=hmw[j, :, 2 * (off + c0):2 * (off + c0 + CW)])
                      hmt, hwt = ht_[:, 0:2 * CW:2], ht_[:, 1:2 * CW:2]
                  pt = nl.ndarray((P, CW), dtype=nl.bfloat16, buffer=nl.sbuf)
                  nisa.dma_copy(dst=pt, src=p[j, r0:r0 + P, c0:c0 + CW], **_dq(0))
                  mf = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
                  nisa.dma_copy(dst=mf, src=mfs[j, r0:r0 + P, c0:c0 + CW], **_dq(1))
                  pw = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
                  nisa.activation_reduce(dst=pw, op=nl.square, data=pt, reduce_op=nl.add,
                                         reduce_res=ppall[:, rt * NCH + c:rt * NCH + c + 1])
                  nisa.activation(dst=pw, op=nl.copy, data=pt, scale=scs[:, 0:1])
                  w32 = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
                  if MFS_U == "a":
                      u = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
                      nisa.activation(dst=u, op=nl.copy, data=mf, scale=rfa[:, rt:rt + 1])
                      nisa.tensor_tensor(dst=w32, data1=u, data2=ic, op=nl.multiply, engine=nisa.vector_engine)
                  else:
                      nisa.scalar_tensor_tensor(dst=w32, data=mf, op0=nl.multiply, operand0=rfa[:, rt:rt + 1],
                                                op1=nl.multiply, operand1=ic)
                  nisa.tensor_tensor(dst=w32, data1=w32, data2=pw, op=nl.add, engine=nisa.vector_engine)
                  wo = nl.ndarray((P, CW), dtype=nl.bfloat16, buffer=nl.sbuf)
                  _sr2(wo, w32, hwt, CW)
                  nisa.dma_copy(dst=p_o[j, r0:r0 + P, c0:c0 + CW], src=wo)
          ppa = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
          nisa.tensor_reduce(dst=ppa, op=nl.add, data=ppall, axis=1)
          pps = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.psum)
          nisa.nc_matmul(dst=pps, stationary=ones, moving=ppa)
          ppo = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
          nisa.tensor_copy(dst=ppo, src=pps)
          nisa.dma_copy(dst=pp_o[j, pid:pid + 1, :], src=ppo)
        return p_o, pp_o

    @nki_serial.serial
    @nki.jit
    def rngtab_lo(seeds, tab_w):
        """RNK_GLUE: як rngtab, плюс молодші 16 біт (P, W) uint16 тим самим ядром (замість and + convert у XLA)."""
        TW = tab_w.shape[1]
        pid = nl.program_id(0)
        tab_o = nl.ndarray((P, TW), dtype=nl.uint32, buffer=nl.shared_hbm)
        lo_o = nl.ndarray((P, TW), dtype=nl.uint16, buffer=nl.shared_hbm)
        sd = nl.ndarray((P, 6), dtype=nl.uint32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sd, src=seeds[pid])
        nisa.rand_set_state(src_seeds=sd, engine=nisa.gpsimd_engine)
        TB = 1024
        NTB = TW // TB
        TH = NTB // NCORE
        for tb in nl.sequential_range(TH):
            t0 = (pid * TH + tb) * TB
            tt = nl.ndarray((P, TB), dtype=nl.uint32, buffer=nl.sbuf)
            nisa.rng(dst=tt, engine=nisa.gpsimd_engine)
            nisa.dma_copy(dst=tab_o[:, t0:t0 + TB], src=tt)
            lo = nl.ndarray((P, TB), dtype=nl.uint16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=lo, src=tt.view(nl.uint16)[:, 0:2 * TB:2], engine=nisa.vector_engine)
            nisa.dma_copy(dst=lo_o[:, t0:t0 + TB], src=lo)
        return tab_o, lo_o

    make.rngtab_lo = rngtab_lo
    make.mfs2 = (rngtab, rows1bs, apply2b_w)
    # ---- RNK_P2=1: два проходи замість трьох. Коли cs > 0 (усі кроки, крім першого), cd = sqrt(cs) + EPS відоме ДО
    # проходу, тож r2d рахується в тому ж проході, що й rd: плитка рядків цілком у SBUF. Прохід 1 (rows_rc):
    # mf → rd; mfc = mf·(1/cd) (запис f32); r2d із Σ(mfc/rd)² (ACT); стовпцеві Σ(mfc/rd)² (PE) → now = ·cd²/R у JAX;
    # SR m' (таблиця, ті самі вікна). Прохід 2 (apply_c): w = p·wd + mfc·(1/rd·1/r2d·(−lr_x)) однією операцією DVE + SR w.
    # Та сама математика Instinct; інші лише порядок множень (mf·ic·rf замість mf·rf·ic) і підсумовування now — ≲1 ulp f32.
    _RC = {}
    JK = nl.bfloat16 if (nl is not None and os.environ.get("RNK_P2JK", "0") == "1") else (nl.float32 if nl is not None else None)   # RNK_P2JK: «сміттєві» виходи редукцій ACT — bf16 (менше SBUF; суми — ті самі, перевіряється побітово)

    def rows_rc(b0s):
        b0s = tuple(int(b) for b in b0s)
        if b0s in _RC:
            return _RC[b0s]

        def rows_rc_b(m, g, icb, hmw):
            """m, g (El,R,C) bf16; icb (El,P,C) f32 = 1/cd з cs; hmw (P,W) u32 — таблиця SR. → rd, r2d (El,R,1),
            gg (El,NCORE,1), colp (El,NCORE,C) = частки Σ_i (mfc/rd)², mfc (El,R,C) f32, m' (El,R,C) bf16."""
            El, R, C = m.shape
            RT = R // P
            RH, CW = RT // NCORE, cw_p2(C)
            NCH = C // CW
            BW = 512 if CW % 512 == 0 else (256 if CW % 256 == 0 else 128)
            NB = CW // BW
            pid = nl.program_id(0)
            rd_o = nl.ndarray((El, R, 1), dtype=nl.float32, buffer=nl.shared_hbm)
            r2_o = nl.ndarray((El, R, 1), dtype=nl.float32, buffer=nl.shared_hbm)
            gg_o = nl.ndarray((El, NCORE, 1), dtype=nl.float32, buffer=nl.shared_hbm)
            mf_o = nl.ndarray((El, R, C), dtype=nl.bfloat16 if MFCB else nl.float32, buffer=nl.shared_hbm)
            m_o = nl.ndarray((El, R, C), dtype=nl.bfloat16, buffer=nl.shared_hbm)
            CN = _coln(C)    # RNK_COLN: стовпцеві суми вузької ваги — тут (PE: Σ_i mfc²·ird², рядок mfc² — у SBUF)
            if COL1 or CN:
                c1_o = nl.ndarray((El, NCORE, P, C // P), dtype=nl.float32, buffer=nl.shared_hbm)   # [j, ядро, f, блок] → стовпець блок·128+f
            ones = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.memset(dst=ones, value=1.0)
            if GGPE:
                eye = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf)
                nisa.iota(dst=eye, pattern=[[1, P]], offset=0, channel_multiplier=-1)          # j − p
                nisa.tensor_scalar(dst=eye, data=eye, op0=nl.equal, operand0=0.0)
            for j in nl.static_range(El):
                b0 = b0s[j]
                ggall = nl.ndarray((P, RH * NCH), dtype=nl.float32, buffer=nl.sbuf)
                if GGPE:    # RNK_GGPE: Σg² на PE — Σ_блоків gᵀg (128×128) у PSUM, слід — раз на вагу
                    ggm = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.psum)
                if COL1 or CN:
                    cpa = nl.ndarray((P, C // P), dtype=nl.float32, buffer=nl.psum)    # Σ по плитках рядків — у PSUM (стовпці — по розділах)
                TH = TABH and hmw.dtype == nl.uint16 and (C <= 4096 or (P1 and TABW and C * 6 <= 150000))   # RNK_TABW: і широкі при P1 (SBUF вільний від mfr)
                ICH = ICH_M == "1" or (ICH_M == "2" and C <= 4096)
                if TH and not MRN:      # RNK_TABH: вікно таблиці SR ядра — у SBUF один раз на вагу (лише вузькі ваги, C ≤ 4096)
                    hwin = nl.ndarray((P, C + RH * OFS_K), dtype=nl.uint16, buffer=nl.sbuf)
                    o0 = b0 + pid * RH * OFS_K
                    nisa.dma_copy(dst=hwin, src=hmw[:, o0:o0 + C + RH * OFS_K], **_dq2(0))
                if ICH:     # RNK_ICH: 1/cd — у SBUF один раз на вагу (а не для кожної плитки рядків)
                    ich = nl.ndarray((P, C), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.dma_copy(dst=ich, src=(icb[j].broadcast(0, P) if icb.shape[1] == 1 else icb[j]), **_dq2(0))
                for rt in nl.affine_range(RH):
                    rr = pid * RH + rt
                    r0 = rr * P
                    off = b0 + rr * OFS_K
                    if not P1:
                        mfr = nl.ndarray((P, C), dtype=nl.float32, buffer=nl.sbuf)
                    accall = nl.ndarray((P, NCH), dtype=nl.float32, buffer=nl.sbuf)
                    s2all = nl.ndarray((P, NCH), dtype=nl.float32, buffer=nl.sbuf)
                    if CN:
                        s2row = nl.ndarray((P, C), dtype=nl.float32, buffer=nl.sbuf)
                    for c in (nl.static_range(NCH) if MFALT else nl.affine_range(NCH)):
                        c0 = c * CW
                        mt, gt = _load_mg(m, g, r0, c0, CW, j)
                        mf = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf) if P1 else mfr[:, c0:c0 + CW]
                        if MFALT and c % 2 == 1:   # RNK_MFALT: m·β по черзі ACT / DVE (те саме множення f32)
                            nisa.tensor_scalar(dst=mf, data=mt, op0=nl.multiply, operand0=beta, engine=nisa.vector_engine)
                        else:
                            nisa.activation(dst=mf, op=nl.copy, data=mt, scale=beta)
                        nisa.scalar_tensor_tensor(dst=mf, data=gt, op0=nl.multiply, operand0=omb, op1=nl.add, operand1=mf)
                        if MRN or (MRN2 and c % 2 == (1 if MRN2_ODD else 0)):     # RNK_MRN: m' — RN (ACT), без SR — НЕ побітово; =2 — лише частина плиток
                            mo = nl.ndarray((P, CW), dtype=nl.bfloat16, buffer=nl.sbuf)
                            nisa.activation(dst=mo, op=nl.copy, data=mf)
                            nisa.dma_copy(dst=m_o[j, r0:r0 + P, c0:c0 + CW], src=mo, **_dqw())
                        elif TH:
                            _sr2_out(m_o[j, r0:r0 + P, c0:c0 + CW], mf, hwin[:, rt * OFS_K + c0:rt * OFS_K + c0 + CW], CW, "r")
                        elif hmw.dtype == nl.uint16:    # RNK_P2LO: лише молодші 16 біт таблиці (2 Б/ел замість 4)
                            h16 = nl.ndarray((P, CW), dtype=nl.uint16, buffer=nl.sbuf)
                            nisa.dma_copy(dst=h16, src=hmw[:, off + c0:off + c0 + CW], **_dq2(0))
                            _sr2_out(m_o[j, r0:r0 + P, c0:c0 + CW], mf, h16, CW, "r")
                        else:
                            h32 = nl.ndarray((P, CW), dtype=nl.uint32, buffer=nl.sbuf)
                            nisa.dma_copy(dst=h32, src=hmw[:, off + c0:off + c0 + CW], **_dq2(0))
                            _sr2_out(m_o[j, r0:r0 + P, c0:c0 + CW], mf, h32.view(nl.uint16)[:, 0:2 * CW:2], CW, "r")
                        if GGPE:
                            for b in nl.static_range(CW // P):
                                nisa.nc_matmul(dst=ggm, stationary=gt[:, b * P:(b + 1) * P], moving=gt[:, b * P:(b + 1) * P])
                        else:
                            sg = nl.ndarray((P, CW), dtype=JK, buffer=nl.sbuf)
                            nisa.activation_reduce(dst=sg, op=nl.square, data=gt, reduce_op=nl.add,
                                                   reduce_res=ggall[:, rt * NCH + c:rt * NCH + c + 1])
                        sq = nl.ndarray((P, CW), dtype=JK, buffer=nl.sbuf)
                        nisa.activation_reduce(dst=sq, op=nl.square, data=mf, reduce_op=nl.add, reduce_res=accall[:, c:c + 1])
                        if P1:      # RNK_P1: mfc і Σmfc² — у тому ж проході (r2d = sqrt(Σmfc²·ird²/C) + EPS)
                            if ICH:
                                ic = ich[:, c0:c0 + CW]
                            else:
                                ic = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
                                nisa.dma_copy(dst=ic, src=(icb[j][:, c0:c0 + CW].broadcast(0, P) if icb.shape[1] == 1 else icb[j, :, c0:c0 + CW]), **_dq2(0))
                            mfc = nl.ndarray((P, CW), dtype=nl.bfloat16 if MFCB else nl.float32, buffer=nl.sbuf)   # RNK_MFCB: mfc у bf16 (RN) — НЕ побітово
                            if PSPL:    # RNK_PSPL=n: 1/n стовпців плитки множить Pool (простоює), решту — DVE; те саме множення f32
                                ws = (CW // PSPL) // 32 * 32
                                nisa.tensor_tensor(dst=mfc[:, 0:ws], data1=mf[:, 0:ws], data2=ic[:, 0:ws], op=nl.multiply,
                                                   engine=nisa.gpsimd_engine)
                                nisa.tensor_tensor(dst=mfc[:, ws:CW], data1=mf[:, ws:CW], data2=ic[:, ws:CW], op=nl.multiply)
                            else:
                                nisa.tensor_tensor(dst=mfc, data1=mf, data2=ic, op=nl.multiply)
                            nisa.dma_copy(dst=mf_o[j, r0:r0 + P, c0:c0 + CW], src=mfc, **_dqw())
                            sq2 = s2row[:, c0:c0 + CW] if CN else nl.ndarray((P, CW), dtype=JK, buffer=nl.sbuf)
                            nisa.activation_reduce(dst=sq2, op=nl.square, data=mfc, reduce_op=nl.add, reduce_res=s2all[:, c:c + 1])
                    acc = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_reduce(dst=acc, op=nl.add, data=accall, axis=1)
                    t = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=t, data=acc, op0=nl.multiply, operand0=1.0 / C)
                    nisa.activation(dst=t, op=nl.sqrt, data=t)
                    nisa.tensor_scalar(dst=t, data=t, op0=nl.add, operand0=EPS)
                    nisa.dma_copy(dst=rd_o[j, r0:r0 + P, :], src=t, **(_dqw() if WQ2 else _dq2(0)))
                    ird = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.reciprocal(dst=ird, data=t)
                    for c in nl.affine_range(0 if P1 else NCH):
                        c0 = c * CW
                        if ICH:
                            ic = ich[:, c0:c0 + CW]
                        else:
                            ic = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
                            nisa.dma_copy(dst=ic, src=(icb[j][:, c0:c0 + CW].broadcast(0, P) if icb.shape[1] == 1 else icb[j, :, c0:c0 + CW]), **_dq2(0))
                        mfc = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_tensor(dst=mfc, data1=mfr[:, c0:c0 + CW], data2=ic, op=nl.multiply)
                        nisa.dma_copy(dst=mf_o[j, r0:r0 + P, c0:c0 + CW], src=mfc, **_dqw())
                        sq2 = nl.ndarray((P, CW), dtype=nl.float32 if COL1 else JK, buffer=nl.sbuf)
                        nisa.activation_reduce(dst=sq2, op=nl.square, data=mfc, scale=ird, reduce_op=nl.add,
                                               reduce_res=s2all[:, c:c + 1])
                        if COL1:
                            for b in nl.static_range(CW // P):     # out[f] = Σ_k sq2[k, f] — блок стовпців як stationary
                                nisa.nc_matmul(dst=cpa[:, c0 // P + b:c0 // P + b + 1], stationary=sq2[:, b * P:(b + 1) * P],
                                               moving=ones)
                    s2 = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_reduce(dst=s2, op=nl.add, data=s2all, axis=1)
                    if P1:
                        nisa.tensor_scalar(dst=s2, data=s2, op0=nl.multiply, operand0=ird, op1=nl.multiply, operand1=ird)
                    if CN:
                        ird2 = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_tensor(dst=ird2, data1=ird, data2=ird, op=nl.multiply)
                        for b in nl.static_range(C // P):      # out[f] = Σ_k mfc²[k, f]·ird²[k]
                            nisa.nc_matmul(dst=cpa[:, b:b + 1], stationary=s2row[:, b * P:(b + 1) * P], moving=ird2)
                    _rowfin(r2_o[j, r0:r0 + P, :], s2, C, **(_dqw() if WQ2 else {}))
                if COL1 or CN:
                    cw1 = nl.ndarray((P, C // P), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation(dst=cw1, op=nl.copy, data=cpa)
                    nisa.dma_copy(dst=c1_o[j, pid], src=cw1, **_dq2(0))
                ggp = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
                if GGPE:    # діагональ: G·I, сума рядка
                    gsb = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=gsb, data1=ggm, data2=eye, op=nl.multiply)
                    nisa.tensor_reduce(dst=ggp, op=nl.add, data=gsb, axis=1)
                else:
                    nisa.tensor_reduce(dst=ggp, op=nl.add, data=ggall, axis=1)
                gps = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=gps, stationary=ones, moving=ggp)
                ggs = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=ggs, src=gps)
                nisa.dma_copy(dst=gg_o[j, pid:pid + 1, :], src=ggs, **_dq2(0))
            if COL1 or CN:
                return rd_o, r2_o, gg_o, mf_o, m_o, c1_o
            return rd_o, r2_o, gg_o, mf_o, m_o

        rows_rc_k = nki_serial.serial(nki.jit(rows_rc_b))
        rows_rc_k.body = rows_rc_b
        _RC[b0s] = rows_rc_k
        return rows_rc_k

    _RC2 = {}

    def rows_rc2(b0a, b0b):
        """RNK_P2M: rows_rc обох ваг (down, up) одним ядром — рушії не простоюють на межі двох ядер."""
        key = (tuple(int(b) for b in b0a), tuple(int(b) for b in b0b))
        if key not in _RC2:
            fa, fb = rows_rc(key[0]).body, rows_rc(key[1]).body

            def k2(m1, g1, i1, m2, g2, i2, hmw):
                return tuple(fa(m1, g1, i1, hmw)) + tuple(fb(m2, g2, i2, hmw))
            _RC2[key] = nki_serial.serial(nki.jit(k2))
        return _RC2[key]

    def apply_c_b(p, mfc, rd, r2d, hmw, sc):
        """p (El,R,C) bf16, mfc = mf·(1/cd) (El,R,C) f32 → p' = SR(p·wd + mfc·rf), pp (El,NCORE,1); hmw (El,P,2wl) u16."""
        El, R, C = mfc.shape
        RT = R // P
        RH, CW = RT // NCORE, cw_p2(C)
        NCH = C // CW
        pid = nl.program_id(0)
        p_o = nl.ndarray((El, R, C), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        pp_o = nl.ndarray((El, NCORE, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        col_o = nl.ndarray((El, NCORE, C), dtype=nl.float32, buffer=nl.shared_hbm)
        ones = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=ones, value=1.0)
        BW = 512 if CW % 512 == 0 else (256 if CW % 256 == 0 else 128)
        NB = CW // BW
        SWD = CW + (RH - 1) * OFS_K
        for j in nl.static_range(El):
          scs = nl.ndarray((P, 2), dtype=nl.float32, buffer=nl.sbuf)
          nisa.dma_copy(dst=scs, src=sc[j], **_dq2(0))
          ppall = nl.ndarray((P, RH * NCH), dtype=nl.float32, buffer=nl.sbuf)
          rfa = nl.ndarray((P, RH), dtype=nl.float32, buffer=nl.sbuf)
          ira = nl.ndarray((P, RH), dtype=nl.float32, buffer=nl.sbuf)
          for rt in nl.affine_range(RH):
              r0 = (pid * RH + rt) * P
              rv = nl.ndarray((P, 2), dtype=nl.float32, buffer=nl.sbuf)
              nisa.dma_copy(dst=rv[:, 0:1], src=rd[j, r0:r0 + P, :], **_dq2(0))
              nisa.dma_copy(dst=rv[:, 1:2], src=r2d[j, r0:r0 + P, :], **_dq2(0))
              nisa.reciprocal(dst=rv, data=rv)
              nisa.tensor_copy(dst=ira[:, rt:rt + 1], src=rv[:, 0:1])
              nisa.tensor_tensor(dst=rv[:, 0:1], data1=rv[:, 0:1], data2=rv[:, 1:2], op=nl.multiply, engine=nisa.vector_engine)
              nisa.tensor_tensor(dst=rfa[:, rt:rt + 1], data1=rv[:, 0:1], data2=scs[:, 1:2], op=nl.multiply, engine=nisa.vector_engine)
          for c in nl.affine_range(NCH):
              c0 = c * CW
              cps = nl.ndarray((1, CW), dtype=nl.float32, buffer=nl.psum)
              o0 = pid * RH * OFS_K
              slab = nl.ndarray((P, 2 * SWD), dtype=nl.uint16, buffer=nl.sbuf)
              nisa.dma_copy(dst=slab, src=(_hv(hmw)[:, 2 * (_AB0[0][j] + o0 + c0):2 * (_AB0[0][j] + o0 + c0 + SWD)] if _AB0[0] is not None else hmw[j, :, 2 * (o0 + c0):2 * (o0 + c0 + SWD)]), **_dqa(1))
              for rt in (nl.static_range(RH) if UALT else nl.affine_range(RH)):
                  r0 = (pid * RH + rt) * P
                  pt = nl.ndarray((P, CW), dtype=nl.bfloat16, buffer=nl.sbuf)
                  nisa.dma_copy(dst=pt, src=p[j, r0:r0 + P, c0:c0 + CW], **_dq2(0))
                  mf = nl.ndarray((P, CW), dtype=mfc.dtype, buffer=nl.sbuf)
                  nisa.dma_copy(dst=mf, src=mfc[j, r0:r0 + P, c0:c0 + CW], **_dqa(1))
                  if not _NOPP[0]:     # без Σp² (варіант для кроків без перерахунку rel — rel_every)
                      pw = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
                      nisa.activation_reduce(dst=pw, op=nl.square, data=pt, reduce_op=nl.add,
                                             reduce_res=ppall[:, rt * NCH + c:rt * NCH + c + 1])
                  if not (COL1 or _coln(C)):
                      sq = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
                      nisa.activation(dst=sq, op=nl.square, data=mf, scale=ira[:, rt:rt + 1])
                      for b in nl.static_range(NB):
                          nisa.nc_matmul(dst=cps[:, b * BW:(b + 1) * BW], stationary=ones, moving=sq[:, b * BW:(b + 1) * BW])
                  u = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
                  if UALT and rt % 2 == 1:    # RNK_UALT: mf·rf по черзі ACT / DVE (те саме множення f32)
                      nisa.tensor_scalar(dst=u, data=mf, op0=nl.multiply, operand0=rfa[:, rt:rt + 1], engine=nisa.vector_engine)
                  else:
                      nisa.activation(dst=u, op=nl.copy, data=mf, scale=rfa[:, rt:rt + 1])
                  w32 = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
                  if WADD:    # RNK_WADD: p·wd на ACT, додавання — DMA (dma_compute, f32), DVE лише порівнює для SR
                      pw2 = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
                      nisa.activation(dst=pw2, op=nl.copy, data=pt, scale=scs[:, 0:1])
                      nisa.dma_compute(dst=w32, srcs=[pw2, u], reduce_op=nl.add)
                  else:
                      nisa.scalar_tensor_tensor(dst=w32, data=pt, op0=nl.multiply, operand0=scs[:, 0:1], op1=nl.add, operand1=u)
                  _sr2_out(p_o[j, r0:r0 + P, c0:c0 + CW], w32, slab[:, 2 * rt * OFS_K + 1:2 * (rt * OFS_K + CW):2], CW)
              if not (COL1 or _coln(C)):
                  cw_ = nl.ndarray((1, CW), dtype=nl.float32, buffer=nl.sbuf)
                  nisa.tensor_copy(dst=cw_, src=cps)
                  nisa.dma_copy(dst=col_o[j, pid:pid + 1, c0:c0 + CW], src=cw_, **_dq2(0))
          ppa = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
          if _NOPP[0]:
              nisa.memset(dst=ppa, value=0.0)
          else:
              nisa.tensor_reduce(dst=ppa, op=nl.add, data=ppall, axis=1)
          pps = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.psum)
          nisa.nc_matmul(dst=pps, stationary=ones, moving=ppa)
          ppo = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
          nisa.tensor_copy(dst=ppo, src=pps)
          nisa.dma_copy(dst=pp_o[j, pid:pid + 1, :], src=ppo, **_dq2(0))
        if COL1 or _coln(C):
            return p_o, pp_o
        return p_o, pp_o, col_o

    apply_c = nki_serial.serial(nki.jit(apply_c_b))

    def apply_c2_b(p1, f1, rd1, r21, h1, s1, p2, f2, rd2, r22, h2, s2):
        return tuple(apply_c_b(p1, f1, rd1, r21, h1, s1)) + tuple(apply_c_b(p2, f2, rd2, r22, h2, s2))
    apply_c2 = nki_serial.serial(nki.jit(apply_c2_b))      # RNK_P2M: запис обох ваг одним ядром

    def _np(f):
        import functools as _ft

        @_ft.wraps(f)
        def w(*a, **k):
            _NOPP[0] = True
            try:
                return f(*a, **k)
            finally:
                _NOPP[0] = False
        return w
    apply_c_n = nki_serial.serial(nki.jit(_np(apply_c_b)))       # RNK_NOPP: без Σp² (pp = 0)
    apply_c2_n = nki_serial.serial(nki.jit(_np(apply_c2_b)))

    _AT = {}

    def apply_t(b0a, b0b=None, nopp=False):
        """RNK_GLUE: запис читає вікна SR зі спільної таблиці (P, W) uint32 за статичними зсувами b0 (без зрізів і
        concatenate у XLA). b0b — друга вага (об'єднаний запис down + up)."""
        key = (tuple(b0a), None if b0b is None else tuple(b0b), bool(nopp))
        if key in _AT:
            return _AT[key]
        import functools as _ft

        def _with(b0, f):
            @_ft.wraps(f)
            def w(*a, **k):
                _AB0[0], _NOPP[0] = b0, bool(nopp)
                try:
                    return f(*a, **k)
                finally:
                    _AB0[0], _NOPP[0] = None, False
            return w
        if b0b is None:
            k1 = _with(key[0], apply_c_b)
        else:
            fa, fb = _with(key[0], apply_c_b), _with(key[1], apply_c_b)

            def k1(p1, f1, rd1, r21, h, s1, p2, f2, rd2, r22, s2):
                return tuple(fa(p1, f1, rd1, r21, h, s1)) + tuple(fb(p2, f2, rd2, r22, h, s2))
        _AT[key] = nki_serial.serial(nki.jit(k1))
        return _AT[key]

    # ---- RNK_F1 (вузькі ваги, C <= 4096 - fish.down): один прохід по вагах замість двох. Коробці передач потрібна
    # лише сума g^2 - її дає легкий передпрохід gg_pass (читає тільки g, сума на PE); далі f1 за плиткою рядків тримає
    # mf рядка в SBUF: rd -> mfc, r2d -> rf -> w, обидва SR (біти m - молодші, w - старші половини того самого u32
    # таблиці, ті самі позиції, що в rows_rc/apply_c). Та сама арифметика, що RNK_P2 + P1 + COLN; mfc не йде в HBM.
    def gg_pass_b(g):
        El, R, C = g.shape
        RT = R // P
        RH, CW = RT // NCORE, cw_p2(C)
        NCH = C // CW
        pid = nl.program_id(0)
        gg_o = nl.ndarray((El, NCORE, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        ones = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=ones, value=1.0)
        eye = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf)
        nisa.iota(dst=eye, pattern=[[1, P]], offset=0, channel_multiplier=-1)
        nisa.tensor_scalar(dst=eye, data=eye, op0=nl.equal, operand0=0.0)
        for j in nl.static_range(El):
            ggm = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.psum)
            for rt in nl.affine_range(RH):
                r0 = (pid * RH + rt) * P
                for c in nl.affine_range(NCH):
                    c0 = c * CW
                    gt = nl.ndarray((P, CW), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.dma_copy(dst=gt, src=g[j, r0:r0 + P, c0:c0 + CW],
                                  **(dict(dge_mode=nisa.dge_mode.swdge) if GGQ else _dq2(0)))   # RNK_GGQ: окрема черга (SWDGE)
                    for b in nl.static_range(CW // P):
                        nisa.nc_matmul(dst=ggm, stationary=gt[:, b * P:(b + 1) * P], moving=gt[:, b * P:(b + 1) * P])
            gsb = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=gsb, data1=ggm, data2=eye, op=nl.multiply)
            ggp = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=ggp, op=nl.add, data=gsb, axis=1)
            gps = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=gps, stationary=ones, moving=ggp)
            ggs = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=ggs, src=gps)
            nisa.dma_copy(dst=gg_o[j, pid:pid + 1, :], src=ggs, **_dq2(0))
        return gg_o

    _F1 = {}

    def f1(b0s, nopp=False):
        key = (tuple(int(b) for b in b0s), bool(nopp))
        if key in _F1:
            return _F1[key]
        b0s_ = key[0]

        def f1_b(m, g, p, icb, hmw, sc):
            """m, g, p (El,R,C) bf16; icb (El,1,C) f32 = 1/cd; hmw (P,W) u32 - спільна таблиця SR; sc (El,P,2).
            -> p', m' (El,R,C) bf16, pp (El,NCORE,1), c1 (El,NCORE,P,C/P), rd, r2d (El,R,1)."""
            El, R, C = m.shape
            RT = R // P
            RH, CW = RT // NCORE, cw_p2(C)
            NCH = C // CW
            pid = nl.program_id(0)
            p_o = nl.ndarray((El, R, C), dtype=nl.bfloat16, buffer=nl.shared_hbm)
            m_o = nl.ndarray((El, R, C), dtype=nl.bfloat16, buffer=nl.shared_hbm)
            pp_o = nl.ndarray((El, NCORE, 1), dtype=nl.float32, buffer=nl.shared_hbm)
            c1_o = nl.ndarray((El, NCORE, P, C // P), dtype=nl.float32, buffer=nl.shared_hbm)
            rd_o = nl.ndarray((El, R, 1), dtype=nl.float32, buffer=nl.shared_hbm)
            r2_o = nl.ndarray((El, R, 1), dtype=nl.float32, buffer=nl.shared_hbm)
            ones = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.memset(dst=ones, value=1.0)
            hv = hmw.view(nl.uint16)
            WW = C + RH * OFS_K
            for j in nl.static_range(El):
                o0 = b0s_[j] + pid * RH * OFS_K
                hwin = nl.ndarray((P, 2 * WW), dtype=nl.uint16, buffer=nl.sbuf)
                nisa.dma_copy(dst=hwin, src=hv[:, 2 * o0:2 * (o0 + WW)], **_dq2(0))
                ich = nl.ndarray((P, C), dtype=nl.float32, buffer=nl.sbuf)
                nisa.dma_copy(dst=ich, src=icb[j].broadcast(0, P), **_dq2(0))
                scs = nl.ndarray((P, 2), dtype=nl.float32, buffer=nl.sbuf)
                nisa.dma_copy(dst=scs, src=sc[j], **_dq2(0))
                cpa = nl.ndarray((P, C // P), dtype=nl.float32, buffer=nl.psum)
                ppall = nl.ndarray((P, RH * NCH), dtype=nl.float32, buffer=nl.sbuf)
                for rt in nl.affine_range(RH):
                    rr = pid * RH + rt
                    r0 = rr * P
                    mfr = nl.ndarray((P, C), dtype=nl.float32, buffer=nl.sbuf)
                    accall = nl.ndarray((P, NCH), dtype=nl.float32, buffer=nl.sbuf)
                    s2all = nl.ndarray((P, NCH), dtype=nl.float32, buffer=nl.sbuf)
                    s2row = nl.ndarray((P, C), dtype=nl.float32, buffer=nl.sbuf)
                    for c in nl.affine_range(NCH):
                        c0 = c * CW
                        mt, gt = _load_mg(m, g, r0, c0, CW, j)
                        mf = mfr[:, c0:c0 + CW]
                        nisa.activation(dst=mf, op=nl.copy, data=mt, scale=beta)
                        nisa.scalar_tensor_tensor(dst=mf, data=gt, op0=nl.multiply, operand0=omb, op1=nl.add, operand1=mf)
                        _sr2_out(m_o[j, r0:r0 + P, c0:c0 + CW], mf,
                                 hwin[:, 2 * (rt * OFS_K + c0):2 * (rt * OFS_K + c0 + CW):2], CW, "r")
                        sq = nl.ndarray((P, CW), dtype=JK, buffer=nl.sbuf)
                        nisa.activation_reduce(dst=sq, op=nl.square, data=mf, reduce_op=nl.add, reduce_res=accall[:, c:c + 1])
                        nisa.tensor_tensor(dst=mf, data1=mf, data2=ich[:, c0:c0 + CW], op=nl.multiply)
                        nisa.activation_reduce(dst=s2row[:, c0:c0 + CW], op=nl.square, data=mf, reduce_op=nl.add,
                                               reduce_res=s2all[:, c:c + 1])
                    acc = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_reduce(dst=acc, op=nl.add, data=accall, axis=1)
                    t = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=t, data=acc, op0=nl.multiply, operand0=1.0 / C)
                    nisa.activation(dst=t, op=nl.sqrt, data=t)
                    nisa.tensor_scalar(dst=t, data=t, op0=nl.add, operand0=EPS)
                    nisa.dma_copy(dst=rd_o[j, r0:r0 + P, :], src=t, **_dq2(0))
                    ird = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.reciprocal(dst=ird, data=t)
                    s2 = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_reduce(dst=s2, op=nl.add, data=s2all, axis=1)
                    nisa.tensor_scalar(dst=s2, data=s2, op0=nl.multiply, operand0=ird, op1=nl.multiply, operand1=ird)
                    t2 = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=t2, data=s2, op0=nl.multiply, operand0=1.0 / C)
                    nisa.activation(dst=t2, op=nl.sqrt, data=t2)
                    nisa.tensor_scalar(dst=t2, data=t2, op0=nl.add, operand0=EPS)
                    nisa.dma_copy(dst=r2_o[j, r0:r0 + P, :], src=t2, **_dq2(0))
                    ird2 = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=ird2, data1=ird, data2=ird, op=nl.multiply)
                    for b in nl.static_range(C // P):
                        nisa.nc_matmul(dst=cpa[:, b:b + 1], stationary=s2row[:, b * P:(b + 1) * P], moving=ird2)
                    rv = nl.ndarray((P, 2), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=rv[:, 0:1], src=t)
                    nisa.tensor_copy(dst=rv[:, 1:2], src=t2)
                    nisa.reciprocal(dst=rv, data=rv)
                    rf = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=rf, data1=rv[:, 0:1], data2=rv[:, 1:2], op=nl.multiply, engine=nisa.vector_engine)
                    nisa.tensor_tensor(dst=rf, data1=rf, data2=scs[:, 1:2], op=nl.multiply, engine=nisa.vector_engine)
                    for c in nl.affine_range(NCH):
                        c0 = c * CW
                        pt = nl.ndarray((P, CW), dtype=nl.bfloat16, buffer=nl.sbuf)
                        nisa.dma_copy(dst=pt, src=p[j, r0:r0 + P, c0:c0 + CW], **_dq2(0))
                        if not nopp:
                            pw = nl.ndarray((P, CW), dtype=JK, buffer=nl.sbuf)
                            nisa.activation_reduce(dst=pw, op=nl.square, data=pt, reduce_op=nl.add,
                                                   reduce_res=ppall[:, rt * NCH + c:rt * NCH + c + 1])
                        u = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.activation(dst=u, op=nl.copy, data=mfr[:, c0:c0 + CW], scale=rf)
                        w32 = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.scalar_tensor_tensor(dst=w32, data=pt, op0=nl.multiply, operand0=scs[:, 0:1], op1=nl.add, operand1=u)
                        _sr2_out(p_o[j, r0:r0 + P, c0:c0 + CW], w32,
                                 hwin[:, 2 * (rt * OFS_K + c0) + 1:2 * (rt * OFS_K + c0 + CW):2], CW)
                cw1 = nl.ndarray((P, C // P), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=cw1, op=nl.copy, data=cpa)
                nisa.dma_copy(dst=c1_o[j, pid], src=cw1, **_dq2(0))
                ppa = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
                if nopp:
                    nisa.memset(dst=ppa, value=0.0)
                else:
                    nisa.tensor_reduce(dst=ppa, op=nl.add, data=ppall, axis=1)
                pps = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=pps, stationary=ones, moving=ppa)
                ppo = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=ppo, src=pps)
                nisa.dma_copy(dst=pp_o[j, pid:pid + 1, :], src=ppo, **_dq2(0))
            return p_o, m_o, pp_o, c1_o, rd_o, r2_o
        f1_k = nki_serial.serial(nki.jit(f1_b))
        f1_k.body = f1_b
        _F1[key] = f1_k
        return _F1[key]

    gg_pass = nki_serial.serial(nki.jit(gg_pass_b))
    _F1M = {}

    def gg_rows(b0u):
        """RNK_F1 + RNK_P2M: Σg² вузької ваги (PE) і rows_rc широкої одним ядром (рушії доповнюють один одного)."""
        key = ("gr", tuple(int(b) for b in b0u))
        if key not in _F1M:
            fr = rows_rc(key[1]).body

            def k(gd, mu, gu, iu, hlo):
                return (gg_pass_b(gd),) + tuple(fr(mu, gu, iu, hlo))
            _F1M[key] = nki_serial.serial(nki.jit(k))
        return _F1M[key]

    def f1_apply(b0d, b0u, nopp=False):
        """RNK_F1 + RNK_P2M: f1 вузької ваги і запис широкої (вікна зі спільної таблиці) одним ядром."""
        key = ("fa", tuple(int(b) for b in b0d), tuple(int(b) for b in b0u), bool(nopp))
        if key not in _F1M:
            ff = f1(key[1], nopp).body
            bu = key[2]

            def k(md, gd, pd, idd, tab, sd, pu, fu, rdu, r2u, su):
                o = tuple(ff(md, gd, pd, idd, tab, sd))
                _AB0[0], _NOPP[0], _SWQ[0] = bu, bool(nopp), AQ
                try:
                    o2 = tuple(apply_c_b(pu, fu, rdu, r2u, tab, su))
                finally:
                    _AB0[0], _NOPP[0], _SWQ[0] = None, False, False
                return o + o2
            _F1M[key] = nki_serial.serial(nki.jit(k))
        return _F1M[key]

    make.f1 = (gg_pass, f1)
    make.f1m = (gg_rows, f1_apply)
    make.p2 = (rows_rc, apply_c)
    make.p2m = (rows_rc2, apply_c2)
    make.p2n = (apply_c_n, apply_c2_n)
    make.p2t = apply_t
    return rows1, cols, rows2, apply, apply2, colrow, apply2b, rows1t


_CACHE = {}


def kernels(beta, j=None):
    key = (float(beta), j)
    if key not in _CACHE:
        _CACHE[key] = make(float(beta), j)
        _MFS[key] = make.mfs
        _MFS2[key] = make.mfs2
        _P2[key] = make.p2
        _P2M[key] = make.p2m
        _P2N[key] = make.p2n
        _P2T[key] = (make.rngtab_lo, make.p2t)
        _F1K[key] = make.f1
        _F1MK[key] = make.f1m
    return _CACHE[key]


_MFS = {}
_MFS2 = {}
_P2 = {}
_P2M = {}
_P2N = {}
_P2T = {}
_F1K = {}
_F1MK = {}


def kernels_f1m(beta, j=None):
    """RNK_F1 + RNK_P2M: (gg_rows(b0u), f1_apply(b0d, b0u, nopp))."""
    kernels(beta, j)
    return _F1MK[(float(beta), j)]


def kernels_f1(beta, j=None):
    """RNK_F1: (gg_pass, f1(b0s, nopp))."""
    kernels(beta, j)
    return _F1K[(float(beta), j)]
_NOPP = [False]
_SWQ = [False]     # RNK_AQ: тимчасово всі DMA тіла — SWDGE
_AB0 = [None]       # RNK_GLUE: статичні зсуви вікон таблиці SR для apply_c (None — таблиця вже складена по фішках)


def _hv(t):
    return t.view(nl.uint16)


def kernels_p2t(beta, j=None):
    """RNK_GLUE: (rngtab_lo, apply_t(b0a, b0b=None, nopp=False))."""
    kernels(beta, j)
    return _P2T[(float(beta), j)]


def kernels_p2n(beta, j=None):
    """RNK_NOPP: (apply_c без Σp², apply_c2 без Σp²)."""
    kernels(beta, j)
    return _P2N[(float(beta), j)]


def kernels_p2m(beta, j=None):
    """RNK_P2M: (rows_rc2(b0a, b0b), apply_c2)."""
    kernels(beta, j)
    return _P2M[(float(beta), j)]


def kernels_p2(beta, j=None):
    """RNK_P2: (rows_rc(b0s), apply_c)."""
    kernels(beta, j)
    return _P2[(float(beta), j)]


def kernels_mfs2(beta, j=None):
    """RNK_MFS=2: (rngtab, rows1bs(b0s), apply2b_w)."""
    kernels(beta, j)
    return _MFS2[(float(beta), j)]


def kernels_mfs(beta, j=None):
    """RNK_MFS: (rows1b, rows1bt, colrow_mf, apply2b_mf); colrow_mf читає зріз j складеного mf."""
    kernels(beta, j)
    return _MFS[(float(beta), j)]


# ---------------------------------------------------------------- емуляція ядер у jnp (RNK_EMU=1): лише перевірка
# інтеграції на CPU (ті самі входи/виходи й та сама арифметика f32, що в ядрах; самі ядра звірено в симуляторі NKI)
def _emu(beta, jfix=None):
    import jax, jax.numpy as jnp
    F = jnp.float32
    beta_f, omb_f = F(beta), F(1.0 - beta)

    def mf_of(m, g):
        return m.astype(F) * beta_f + g.astype(F) * omb_f

    def sel(a):
        return a if jfix is None else a[jfix]

    def rows1(m, g):
        m, g = sel(m), sel(g)
        mf = mf_of(m, g)
        rd = jnp.sqrt(jnp.sum(mf * mf, 1, keepdims=True) * F(1.0 / m.shape[1])) + F(EPS)
        gg = jnp.sum(g.astype(F) ** 2)
        return rd, jnp.stack([gg, F(0)])[:, None]

    def colrow(m, g, rd, cs):
        m, g = sel(m), sel(g)
        R, C = m.shape
        sq = (mf_of(m, g) * (F(1) / rd)) ** 2
        now = jnp.sum(sq, 0, keepdims=True) * F(1.0 / R)
        col = jnp.where(cs > 0, cs, now)
        cd = jnp.sqrt(col) + F(EPS)
        ic2 = (F(1) / cd) ** 2
        s = jnp.sum(sq * ic2, 1, keepdims=True)
        return now, cd, jnp.stack([s, jnp.zeros_like(s)])

    def _sr(x32, r):
        h = jax.lax.bitcast_convert_type(x32, jnp.uint16)              # (..., 2): [0] — молодші, [1] — старші
        up = (h[..., 0] > r).astype(jnp.uint16)
        return jax.lax.bitcast_convert_type(h[..., 1] + up, jnp.bfloat16)

    def apply2b(p, m, g, rd, r2d, icdb, hmw, sc):
        El, R, C = m.shape
        RT = R // P
        OFS_K = int(os.environ.get("RNK_OFSK", "1"))
        outs_p, outs_m, pps = [], [], []
        for j in range(El):
            mf = mf_of(m[j], g[j])
            rf = (F(1) / rd[j]) * (F(1) / r2d[j]) * sc[j][0, 1]
            u = mf * rf
            pw = p[j].astype(F) * sc[j][0, 0]
            w32 = u * icdb[j][0][None, :] + pw
            rows = jnp.arange(R)
            rt = rows // P
            off = rt * (OFS_K if OFS_K else C // RT)
            cols = off[:, None] + jnp.arange(C)[None, :]
            tab = hmw[j]                                           # (P, 2W) uint16
            rm = tab[rows[:, None] % P, 2 * cols]
            rw = tab[rows[:, None] % P, 2 * cols + 1]
            outs_m.append(_sr(mf, rm)); outs_p.append(_sr(w32, rw))
            pps.append(jnp.stack([jnp.sum(p[j].astype(F) ** 2), F(0)])[:, None])
        return jnp.stack(outs_p), jnp.stack(outs_m), jnp.stack(pps)

    def rows1t(m, g, seeds, tab_w):
        rd, gg = rows1(m, g)
        W_ = tab_w.shape[1]
        x = jnp.arange(P * W_, dtype=jnp.uint32).reshape(P, W_) ^ (seeds[0, :, :1] * jnp.uint32(0x9E3779B9))
        for _ in range(2):                              # емуляція: будь-які рівномірні біти (не ті самі, що ГВЧ)
            x = x ^ (x >> 16); x = x * jnp.uint32(0x7FEB352D); x = x ^ (x >> 15); x = x * jnp.uint32(0x846CA68B)
        return rd, gg, x

    def apply2(p, m, g, rd, r2d, icdb, hmw, sc):
        P2, M2, PP = apply2b(p[None], m[None], g[None], rd[None], r2d[None], icdb[None], hmw[None], sc[None])
        return P2[0], M2[0], PP[0]

    return None, None, None, None, apply2, colrow, apply2b, rows1, rows1t


if os.environ.get("RNK_EMU", "0") == "1":
    _kernels_hw = kernels

    def kernels(beta, j=None):     # noqa: F811
        e = _emu(beta, j)
        return (e[7],) + e[1:7] + (e[8],)


def _emu_p2(beta):
    """jnp-емуляція ядер RNK_P2 (rngtab, rows_rc, apply_c, об'єднані й без Σp²) — для траєкторії loss на CPU.
    Та сама арифметика й порядок операцій f32, що в ядрах (P1 / COLN — за прапорцями); біти SR — з тієї ж таблиці."""
    import jax, jax.numpy as jnp
    F = jnp.float32
    bf_, om_ = F(beta), F(1.0 - beta)
    OFS_K = int(os.environ.get("RNK_OFSK", "1"))
    P1 = os.environ.get("RNK_P1", "0") == "1"

    def _sr(x32, rq):
        h = jax.lax.bitcast_convert_type(x32, jnp.uint16)
        up = (h[..., 0] > rq).astype(jnp.uint16)
        return jax.lax.bitcast_convert_type(h[..., 1] + up, jnp.bfloat16)

    def rngtab(seeds, tab_w):
        W_ = tab_w.shape[1]
        x = jnp.arange(P * W_, dtype=jnp.uint32).reshape(P, W_) ^ (seeds[0, :, :1] * jnp.uint32(0x9E3779B9))
        for _ in range(2):
            x = x ^ (x >> 16); x = x * jnp.uint32(0x7FEB352D); x = x ^ (x >> 15); x = x * jnp.uint32(0x846CA68B)
        return x

    def rows_rc(b0s):
        def k(m, g, icb, hmw):
            El, R, C = m.shape
            lo = hmw if hmw.dtype == jnp.uint16 else (hmw & jnp.uint32(0xFFFF)).astype(jnp.uint16)
            rows = jnp.arange(R)
            rr = rows // P
            outs = [[] for _ in range(6)]
            for j in range(El):
                mf = m[j].astype(F) * bf_ + g[j].astype(F) * om_
                rd = jnp.sqrt(jnp.sum(mf * mf, 1, keepdims=True) * F(1.0 / C)) + F(EPS)
                ird = F(1) / rd
                mfc = mf * icb[j][0][None, :]
                if os.environ.get("RNK_MFCB", "0") == "1":      # RNK_MFCB: mfc у bf16 (RN)
                    mfc = mfc.astype(jnp.bfloat16).astype(F)
                if P1:
                    s2 = jnp.sum(mfc * mfc, 1, keepdims=True) * ird * ird
                else:
                    s2 = jnp.sum((mfc * ird) ** 2, 1, keepdims=True)
                r2d = jnp.sqrt(s2 * F(1.0 / C)) + F(EPS)
                cols = (b0s[j] + rr * OFS_K)[:, None] + jnp.arange(C)[None, :]
                _mrn = os.environ.get("RNK_MRN", "0")
                mo = mf.astype(jnp.bfloat16) if _mrn == "1" else _sr(mf, lo[rows[:, None] % P, cols])
                if _mrn in ("2", "3"):
                    _par = ((jnp.arange(C) // cw_p2(C)) % 2 == (1 if _mrn == "3" else 0))[None, :]
                    mo = jnp.where(_par, mf.astype(jnp.bfloat16), mo)
                gg = jnp.sum(g[j].astype(F) ** 2)
                outs[0].append(rd); outs[1].append(r2d); outs[2].append(jnp.stack([gg, F(0)])[:, None])
                outs[3].append(mfc); outs[4].append(mo)
                if p2_coln(C) or os.environ.get("RNK_COL1", "0") == "1":
                    col = jnp.sum(mfc * mfc * (ird * ird), 0) if p2_coln(C) else jnp.sum((mfc * ird) ** 2, 0)
                    c2 = jnp.stack([col, jnp.zeros_like(col)])                     # (NCORE, C)
                    outs[5].append(jnp.swapaxes(c2.reshape(2, C // P, P), -1, -2))  # (NCORE, P, C/P)
            res = tuple(jnp.stack(o) for o in outs[:5])
            return res + ((jnp.stack(outs[5]),) if outs[5] else ())
        return k

    def apply_c(p, mfc, rd, r2d, hmw, sc, nopp=False):
        El, R, C = mfc.shape
        rows = jnp.arange(R)
        rr = rows // P
        ps, pps, cols_ = [], [], []
        for j in range(El):
            ira = F(1) / rd[j]
            rf = (ira * (F(1) / r2d[j])) * sc[j][0, 1]
            u = mfc[j] * rf
            w32 = p[j].astype(F) * sc[j][0, 0] + u
            cc = (rr * OFS_K)[:, None] + jnp.arange(C)[None, :]
            rq = hmw[j][rows[:, None] % P, 2 * cc + 1]
            ps.append(_sr(w32, rq))
            pp = F(0) if nopp else jnp.sum(p[j].astype(F) ** 2)
            pps.append(jnp.stack([pp, F(0)])[:, None])
            col = jnp.sum((mfc[j] * ira) ** 2, 0)
            cols_.append(jnp.stack([col, jnp.zeros_like(col)]))
        out = (jnp.stack(ps), jnp.stack(pps))
        if os.environ.get("RNK_COL1", "0") == "1" or p2_coln(C):
            return out
        return out + (jnp.stack(cols_),)

    def rows_rc2(b0a, b0b):
        fa, fb = rows_rc(b0a), rows_rc(b0b)
        return lambda m1, g1, i1, m2, g2, i2, h: tuple(fa(m1, g1, i1, h)) + tuple(fb(m2, g2, i2, h))

    def apply_c2(*a, nopp=False):
        return tuple(apply_c(*a[:6], nopp=nopp)) + tuple(apply_c(*a[6:], nopp=nopp))
    return dict(rngtab=rngtab, rows_rc=rows_rc, apply_c=apply_c, rows_rc2=rows_rc2, apply_c2=apply_c2,
                apply_c_n=lambda *a: apply_c(*a, nopp=True), apply_c2_n=lambda *a: apply_c2(*a, nopp=True))


if os.environ.get("RNK_EMU", "0") == "1" and os.environ.get("RNK_P2", "0") == "1":
    def kernels_mfs2(beta, j=None):     # noqa: F811
        return (_emu_p2(beta)["rngtab"], None, None)

    def kernels_p2(beta, j=None):       # noqa: F811
        e = _emu_p2(beta)
        return (e["rows_rc"], e["apply_c"])

    def kernels_p2m(beta, j=None):      # noqa: F811
        e = _emu_p2(beta)
        return (e["rows_rc2"], e["apply_c2"])

    def kernels_p2n(beta, j=None):      # noqa: F811
        e = _emu_p2(beta)
        return (e["apply_c_n"], e["apply_c2_n"])

    def _emu_win(hmw, b0, R, C):
        # вікно спільної таблиці (P, W) u32 у вигляді (P, 2W') u16, як його читає _emu_p2.apply_c (2*c+1 — старші 16 біт)
        import jax.numpy as jnp
        W_ = C + (R // P) * int(os.environ.get("RNK_OFSK", "1"))
        t = hmw[:, b0:b0 + W_]
        return jnp.stack([(t & jnp.uint32(0xFFFF)).astype(jnp.uint16), (t >> 16).astype(jnp.uint16)], -1).reshape(P, 2 * W_)

    def _emu_apply_t(beta, b0, nopp):
        e = _emu_p2(beta)

        def k(p, mfc, rd, r2d, hmw, sc):
            El, R, C = mfc.shape
            return e["apply_c"](p, mfc, rd, r2d, [_emu_win(hmw, b0[j], R, C) for j in range(El)], sc, nopp=nopp)
        return k

    def _emu_gg(g):
        import jax.numpy as jnp
        s = jnp.sum(g.astype(jnp.float32) ** 2, (1, 2))
        return jnp.stack([s, jnp.zeros_like(s)], 1)[:, :, None]

    def _emu_f1(beta, b0s, nopp):
        e = _emu_p2(beta)

        def k(m, g, p, icb, hmw, sc):
            o = e["rows_rc"](b0s)(m, g, icb, hmw)
            assert len(o) == 6, "RNK_F1 потребує COLN або RNK_COL1"
            a = _emu_apply_t(beta, b0s, nopp)(p, o[3], o[0], o[1], hmw, sc)
            return a[0], o[4], a[1], o[5], o[0], o[1]
        return k

    def kernels_p2t(beta, j=None):      # noqa: F811
        import jax.numpy as jnp

        def rngtab_lo(seeds, tab_w):
            t = _emu_p2(beta)["rngtab"](seeds, tab_w)
            return t, (t & jnp.uint32(0xFFFF)).astype(jnp.uint16)

        def apply_t(b0a, b0b=None, nopp=False):
            fa = _emu_apply_t(beta, b0a, nopp)
            if b0b is None:
                return fa
            fb = _emu_apply_t(beta, b0b, nopp)
            return lambda p1, f1, rd1, r21, h, s1, p2, f2, rd2, r22, s2: (
                tuple(fa(p1, f1, rd1, r21, h, s1)) + tuple(fb(p2, f2, rd2, r22, h, s2)))
        return rngtab_lo, apply_t

    def kernels_f1(beta, j=None):       # noqa: F811
        return _emu_gg, lambda b0s, nopp=False: _emu_f1(beta, b0s, nopp)

    def kernels_f1m(beta, j=None):      # noqa: F811
        def gg_rows(b0u):
            fr = _emu_p2(beta)["rows_rc"](b0u)
            return lambda gd, mu, gu, iu, hlo: (_emu_gg(gd),) + tuple(fr(mu, gu, iu, hlo))

        def f1_apply(b0d, b0u, nopp=False):
            ff, fu_ = _emu_f1(beta, b0d, nopp), _emu_apply_t(beta, b0u, nopp)
            return lambda md, gd, pd, idd, tab, sd, pu, fu, rdu, r2u, su: (
                tuple(ff(md, gd, pd, idd, tab, sd)) + tuple(fu_(pu, fu, rdu, r2u, tab, su)))
        return gg_rows, f1_apply
