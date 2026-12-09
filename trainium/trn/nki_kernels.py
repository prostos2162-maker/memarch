"""Власні NKI-ядра (чернетка, НЕ запускалась: NKI є лише під Linux, на ПК перевірити нічим; перший запуск —
probe_trn.py на trn2, де кожне ядро спершу звіряється з numpy на малому вході, і лише тоді міряється).

API за пам'яттю з відкритих прикладів AWS (aws-neuron/nki-samples, tutorial matrix_multiplication, ліцензія MIT-0):
neuronxcc.nki / nki.language (nl) / nki.isa (nisa). Розміри плитки тензорного блока: стаціонарний операнд ≤128×128,
рухомий ≤128×512, скорочення по осі розділів (≤128).

Ядра:
  matmul_tiled(lhsT, rhs)            C[M,N] = lhsT[K,M]ᵀ · rhs[K,N]   — замір піку (bf16 / fp8) і базова цеглина
  fish_ffn(xT, up, down)             y[N,d] = relu(x·up)² · down       — множення фішки (MoE): обидва матмули + relu²
                                     без виходу проміжного (N,HF) у HBM (на XLA це 2 матмули + окремий запис 19456-
                                     широкого проміжного тензора: N·HF·2 байт туди й назад)
Зворотний прохід фішки і злите оновлення Instinct — наступні (після заміру, що саме гальмує)."""
import os as _os

# Сесія 5: обидва кандидати ПРОЙШЛИ CPU-симулятор (похибка 4.6e-5), на чипі — NCC_EVRF066: ядро зібране з LNC=1, а
# neuronx-cc на trn2 працює з LNC=2 (логічне ядро = 2 фізичні). Ставимо до першого виклику ядра.
_os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
_os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
NKI_ERR = ""
try:
    try:
        import neuronxcc.nki as nki
        import neuronxcc.nki.language as nl
        import neuronxcc.nki.isa as nisa  # noqa: F401
    except ImportError:                    # новіші SDK: NKI — окремий пакет `nki`
        import nki
        import nki.language as nl
        import nki.isa as nisa  # noqa: F401
    HAVE_NKI = True
except Exception as _e:  # noqa: BLE001
    HAVE_NKI = False
    NKI_ERR = f"{type(_e).__name__}: {_e}"

CANDIDATES = ()
if HAVE_NKI:
    # Сесія 4: на образі пакет `nki` 0.7.0 — НОВИЙ API. Старий запис `psum += nl.matmul(...)` не працює
    # (TypeError: += для NkiTensor). Повного опису інструкцій ще немає (probe зберігає його в nki_docs_full.txt),
    # тому нижче — два КАНДИДАТИ запису того самого плиткового матмулу; probe проганяє обидва в CPU-симуляторі
    # nki.simulate (чип не потрібен) і на чипі, і пише, який пройшов і з якою похибкою. НЕ перевірено.
    TM, TK, TN = 128, 128, 512        # плитка: стаціонарний ≤128×128, рухомий ≤128×512

    @nki.jit
    def mm_dst(lhsT, rhs):
        """Кандидат 1 (стиль «dst=»): явні буфери, копії DMA, nc_matmul накопичує в PSUM."""
        K, M = lhsT.shape
        _, N = rhs.shape
        result = nl.ndarray((M, N), dtype=lhsT.dtype, buffer=nl.shared_hbm)
        for m in nl.affine_range(M // TM):
            for n in nl.affine_range(N // TN):
                acc = nl.ndarray((TM, TN), dtype=nl.float32, buffer=nl.psum)
                for k in nl.affine_range(K // TK):
                    a = nl.ndarray((TK, TM), dtype=lhsT.dtype, buffer=nl.sbuf)
                    b = nl.ndarray((TK, TN), dtype=rhs.dtype, buffer=nl.sbuf)
                    nisa.dma_copy(dst=a, src=lhsT[k * TK:(k + 1) * TK, m * TM:(m + 1) * TM])
                    nisa.dma_copy(dst=b, src=rhs[k * TK:(k + 1) * TK, n * TN:(n + 1) * TN])
                    nisa.nc_matmul(dst=acc, stationary=a, moving=b)
                o = nl.ndarray((TM, TN), dtype=lhsT.dtype, buffer=nl.sbuf)
                nisa.tensor_copy(dst=o, src=acc)
                nisa.dma_copy(dst=result[m * TM:(m + 1) * TM, n * TN:(n + 1) * TN], src=o)
        return result

    @nki.jit
    def mm_lang(lhsT, rhs):
        """Кандидат 2 (мова nl, без +=): сума по плитках K тримається в SBUF fp32 через nl.add з явним записом."""
        K, M = lhsT.shape
        _, N = rhs.shape
        result = nl.ndarray((M, N), dtype=lhsT.dtype, buffer=nl.shared_hbm)
        for m in nl.affine_range(M // TM):
            for n in nl.affine_range(N // TN):
                acc = nl.zeros((TM, TN), dtype=nl.float32, buffer=nl.sbuf)
                for k in nl.sequential_range(K // TK):
                    a = nl.load(lhsT[k * TK:(k + 1) * TK, m * TM:(m + 1) * TM])
                    b = nl.load(rhs[k * TK:(k + 1) * TK, n * TN:(n + 1) * TN])
                    # сесія 5: «nc_matmul dst dtype must be float32 on gen3» — результат матмулу завжди fp32
                    acc[...] = nl.add(acc, nl.matmul(a, b, transpose_x=True, dtype=nl.float32))
                o = nl.copy(acc, dtype=lhsT.dtype)             # одне округлення до типу виходу (bf16 / fp8)
                nl.store(result[m * TM:(m + 1) * TM, n * TN:(n + 1) * TN], value=o)
        return result

    CANDIDATES = ("mm_dst", "mm_lang")
