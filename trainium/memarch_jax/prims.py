"""Примітиви: RMSNorm як у torch, лінійний шар (емуляція autocast bf16), RoPE (ROPE_HALF), relu², bf16-політика."""
import jax
import jax.numpy as jnp
from jax import lax

EPS = 1.1920929e-07          # finfo(fp32).eps — opmath-епсилон aten для nn.RMSNorm(eps=None)


RMS_CAST_FIRST = False       # True: старий composite aten (cast до dtype x, потім ·w у bf16)


def rmsnorm(x, w, eps=EPS, cast_first=None):
    """За замовчуванням як злитий rms_norm torch 2.14 (перевірено на CPU побітово):
    y = (x.f32·rsqrt(mean(x.f32²)+eps)·w.f32).astype(x.dtype).  cast_first=True — варіант
    (x.f32·rsqrt(...)).astype(x.dtype)·w. Для f32-входу (memory) обидва варіанти однакові (вихід f32)."""
    cf = RMS_CAST_FIRST if cast_first is None else cast_first
    xf = x.astype(jnp.float32)
    _ms = ((jnp.sum(xf * xf, -1, keepdims=True) * jnp.float32(1.0 / xf.shape[-1])) if _os.environ.get("RSN", "0") == "1" else jnp.mean(xf * xf, -1, keepdims=True))   # RSN: чесне f32-зведення без FP32-dot downcast і зайвих інстансів
    y = xf * lax.rsqrt(_ms + eps)
    if cf:
        return y.astype(x.dtype) * w
    return (y * w.astype(jnp.float32)).astype(jnp.result_type(x.dtype, w.dtype))


def dump_proof_norm(x, w, u, eps=EPS):
    """fix14 F1 (--norm_dump_proj): фінальна norm без спільного вектора потоку («звалища» m) у будь-якому каналі.
    y = (x − (x·û)û)·rsqrt(mean(x²)+eps)·w, û = stop_grad(норм(u)); u — EMA напряму середнього h (opt.U, K1).
    Знаменник — по ПОВНОМУ x (масштаб/температура як у rmsnorm); u=0 (перший крок resume) → середнє по батчу."""
    xf = x.astype(jnp.float32)
    mean_x = lax.stop_gradient(xf.reshape(-1, xf.shape[-1]).mean(0))
    u = jnp.asarray(u, jnp.float32) if u is not None else mean_x
    u = jnp.where(jnp.sum(u * u) > 0, u, mean_x)
    uh = lax.stop_gradient(u * lax.rsqrt(jnp.sum(u * u) + 1e-30))
    y = xf * lax.rsqrt(jnp.mean(xf * xf, -1, keepdims=True) + eps)
    c = (y @ uh)[..., None]
    y = y - c * uh
    return (y * w.astype(jnp.float32)).astype(jnp.result_type(x.dtype, w.dtype))


def linear(x, W, out_dtype=None):
    """x @ W.T, W у розкладці torch (out, in). Вхід/вага приводяться до dtype x (bf16 → як autocast:
    f32-накопичення, bf16-вихід). У f32 — точність HIGHEST (паритет з torch CPU)."""
    dt = x.dtype
    y = lax.dot_general(x, W.astype(dt), (((x.ndim - 1,), (1,)), ((), ())),
                        precision=lax.Precision.HIGHEST, preferred_element_type=jnp.float32)
    return y.astype(out_dtype or dt)


@jax.custom_vjp
def _linear_xb(x, W):
    return linear(x, W)


def _linear_xb_fwd(x, W):
    return linear(x, W), (x, W)


def _linear_xb_bwd(res, g):
    """g — bf16 (вихід linear у bf16): добутки bf16×bf16 точні у f32, накопичення f32 — те саме значення, що автодиф
    (f32-перетворені bf16-операнди, HIGHEST), без f32-режиму PE; dW — так само (для заморожених W XLA його викидає)."""
    x, W = res
    gd = g.astype(x.dtype)
    dx = lax.dot_general(gd, W.astype(x.dtype), (((g.ndim - 1,), (0,)), ((), ())),
                         preferred_element_type=jnp.float32).astype(x.dtype)
    axes = tuple(range(x.ndim - 1))
    dW = lax.dot_general(gd, x, ((axes, axes), ((), ())), preferred_element_type=jnp.float32).astype(W.dtype)
    return dx, dW


_linear_xb.defvjp(_linear_xb_fwd, _linear_xb_bwd)


def linear_xb(x, W, out_dtype=None):
    """--tail_lin_bf16 (агент хвоста 24.11): уперед побітово як linear; назад для bf16 x/W/градієнта — bf16-входи PE
    з f32-накопиченням замість f32 HIGHEST над точно перетвореними bf16 (ті самі точні добутки). Інакше — linear."""
    if out_dtype is not None or x.dtype != jnp.bfloat16 or W.dtype != jnp.bfloat16:
        return linear(x, W, out_dtype)
    return _linear_xb(x, W)



def rope_cs(T, D, base=10000.0, offset=0, pcut=0.0):
    """cos, sin (T, D/2) у fp32 — як baseline.rope.
    pcut > 0 (p-RoPE, лише трос): частоти з довжиною хвилі 2π/inv > pcut слів не обертаються (inv = 0) — ці виміри
    стають незалежними від відстані, а решта за будь-якої далекої відстані має вже бачений розподіл фаз
    (довжина хвилі ≤ pcut ≪ найменша далека відстань навчання). 0 — як було, побітово."""
    inv = 1.0 / base ** (jnp.arange(0, D, 2, dtype=jnp.float32) / D)
    if pcut > 0:
        inv = jnp.where(2 * jnp.pi / inv <= pcut, inv, 0.0)
    ang = (jnp.arange(T, dtype=jnp.float32) + offset)[:, None] * inv[None]
    return jnp.cos(ang), jnp.sin(ang)


def rope_half(x, base=10000.0, t_axis=-2, pcut=0.0):
    """RoPE з ROPE_HALF=1: пари — половинки вимірів. x (..., T, D) (t_axis=-2) або (B, T, H, D) (t_axis=-3:
    рахунок до транспозиції в (B,H,T,D), без зайвих копій розкладки). Поелементно ті самі операції → побітово
    однаково для будь-якої розкладки. Рахунок у fp32, потім cast назад."""
    T, D = x.shape[t_axis], x.shape[-1]
    cos, sin = rope_cs(T, D, base, pcut=pcut)
    if t_axis == -3:                      # (T, D/2) → (T, 1, D/2) для мовлення по головах
        cos, sin = cos[:, None], sin[:, None]
    else:
        assert t_axis == -2, t_axis
    xf = x.astype(jnp.float32)
    x1, x2 = xf[..., :D // 2], xf[..., D // 2:]
    return jnp.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).astype(x.dtype)


def relu2(x):
    """relu(x)² у dtype входу (bf16 на TPU)."""
    r = jnp.maximum(x, 0)
    return r * r


def normalize(x, eps=1e-12, axis=-1):
    """F.normalize: x / max(‖x‖, eps)."""
    n = jnp.sqrt(jnp.sum(jnp.square(x.astype(jnp.float32)), axis, keepdims=True))
    return (x / jnp.maximum(n, eps).astype(x.dtype)).astype(x.dtype)


def sr_bf16(x, key):
    """Стохастичне округлення f32 → bf16 (додаємо випадкові 16 молодших біт і відкидаємо їх)."""
    bits = lax.bitcast_convert_type(x.astype(jnp.float32), jnp.uint32)
    r = jax.random.bits(key, x.shape, jnp.uint32) & jnp.uint32(0xFFFF)
    out = (bits + r) & jnp.uint32(0xFFFF0000)
    return lax.bitcast_convert_type(out, jnp.float32).astype(jnp.bfloat16)


def cast_tree(tree, dtype):
    """Приводить усі float-листки до dtype (BF16_ALL)."""
    return jax.tree_util.tree_map(lambda a: a.astype(dtype) if jnp.issubdtype(a.dtype, jnp.floating) else a, tree)


def cap_shared(hn, ratio, t0=256):
    """fix16: обмеження спільного вектора після фінальної norm, ПРИЧИННО. m_t = середнє hn по позиціях ≤ t,
    var_t = середнє |hn − m|² по позиціях ≤ t; якщо |m_t| > ratio·sqrt(var_t) — спільну складову стискаємо:
    out_t = hn_t − (1 − s_t)·m_t, s_t = ratio·sqrt(var_t)/|m_t|. Позиції < t0 і s_t ≥ 1 — побітово без змін."""
    hf = hn.astype(jnp.float32)
    T = hf.shape[-2]
    n = jnp.arange(1, T + 1, dtype=jnp.float32)[:, None]
    m = jnp.cumsum(hf, axis=-2) / n
    e2 = jnp.cumsum(jnp.sum(hf * hf, -1, keepdims=True), axis=-2) / n
    m2 = jnp.sum(m * m, -1, keepdims=True)
    var = jnp.maximum(e2 - m2, 0.0)
    s = jnp.minimum(1.0, ratio * jnp.sqrt(var + 1e-6) / jnp.sqrt(m2 + 1e-6))   # зсув під коренем: без inf-похідної в 0
    s = jnp.where((jnp.arange(T) >= t0)[:, None], s, 1.0)
    out = hf - m * (1.0 - s)
    return jnp.where(s < 1.0, out, hf).astype(hn.dtype)


# ---------------------------------------------------------------------------------------------------------------
# Trainium (16.11, сесія 3): neuronx-cc для trn2 НЕ підтримує операцію sort (NCC_EVRF029) і радить TopK.
# Нижче — заміни без sort з тією самою математикою, і перемикач циклів (while → розгорнутий python-цикл).
import os as _os

UNROLL = _os.environ.get("MEMARCH_UNROLL", "0") == "1"     # 1 — lax.map/scan розгортаються (у графі немає while)


def quantile(x, q):
    """jnp.quantile(x, q) (лінійна інтерполяція) для 1-D x без sort: потрібні лише два сусідні порядкові значення —
    беремо їх із top_k. q ≥ 0.5 → верхні k = n − floor(q·(n−1)) значень; q < 0.5 → те саме для −x."""
    x = x.reshape(-1).astype(jnp.float32)
    n = x.shape[0]
    q = float(q)
    if q < 0.5:
        return -quantile(-x, 1.0 - q)
    pos = q * (n - 1)
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    fr = jnp.float32(pos - lo)
    k = n - lo                                   # зростаючий номер lo = спадний номер n−1−lo = k−1
    v = lax.top_k(x, k)[0]
    a_lo = v[k - 1]
    a_hi = v[k - 2] if hi > lo else a_lo
    return a_lo * (1 - fr) + a_hi * fr


def quantile_skip0(sr, q):
    """= quantile(sr[:, 1:].reshape(-1), q) побітово (q ≥ 0.5), але top_k іде по повних B·T елементах: стовпець 0 замінено
    найменшим числом. 06.12: на 8191 елементі neuronx-cc читав 1024-шматками на 4 байти за край (BIRSim NCC_ISIM019
    Uninitialized read у _fwd_a_loc) — поріг якорів rope_tau рахувався зі сміттям пам'яті."""
    sr = sr.astype(jnp.float32)
    B, T = sr.shape
    n, q = B * (T - 1), float(q)
    if q < 0.5 or n > 100_000:
        return quantile(sr[:, 1:].reshape(-1)[:100_000], q)
    x = jnp.where(jnp.arange(T)[None, :] == 0, jnp.float32(-3e38), sr).reshape(-1)
    pos = q * (n - 1)
    lo = int(pos)
    fr = jnp.float32(pos - lo)
    k = n - lo
    v = lax.top_k(x, k)[0]
    a_lo = v[k - 1]
    a_hi = v[k - 2] if min(lo + 1, n - 1) > lo else a_lo
    return a_lo * (1 - fr) + a_hi * fr


def _order_key_u32(x):
    """f32 → uint32, що зберігає порядок (−inf < … < −0 < +0 < … < +inf): додатні — встановити біт знака,
    від'ємні — інвертувати всі біти."""
    u = lax.bitcast_convert_type(x.astype(jnp.float32), jnp.uint32)
    neg = (u >> jnp.uint32(31)) == jnp.uint32(1)
    return jnp.where(neg, ~u, u | jnp.uint32(0x80000000))


def _key_to_f32(k):
    """Обернене до _order_key_u32 для КАНДИДАТІВ пошуку (будь-які 32 біти): ключі, що потрапляють на NaN, замінюються
    на +inf (вище за +inf) / −inf (нижче за −inf) — порівняння «x ≥ поріг» лишається монотонним. Лише побітові
    операції й порівняння малих чисел (< 2²⁴) — точні навіть там, де ціле порівнюється через f32."""
    top = (k >> jnp.uint32(31)) == jnp.uint32(1)
    bits = jnp.where(top, k & jnp.uint32(0x7FFFFFFF), ~k)
    expo = (bits >> jnp.uint32(23)) & jnp.uint32(0xFF)
    nan = (expo == jnp.uint32(0xFF)) & ((bits & jnp.uint32(0x7FFFFF)) != jnp.uint32(0))
    bits = jnp.where(nan, jnp.where(top, jnp.uint32(0x7F800000), jnp.uint32(0xFF800000)), bits)
    return lax.bitcast_convert_type(bits, jnp.float32)


def kth_largest(x, k):
    """k-те найбільше значення по останній осі (точне значення елемента) БЕЗ top_k/sort: побітовий пошук ключа від
    старшого біта (32 кроки «скільки x ≥ поріг»). Порівняння — у f32 (рідні для рушія), цілі — лише малі лічильники.
    x (..., n) f32 без NaN; k ≥ 1 (python int або масив (...,)). → (...,) f32. Сесія 12."""
    x = x.astype(jnp.float32)
    ans = jnp.zeros(x.shape[:-1], jnp.uint32)
    k = jnp.asarray(k, jnp.int32)
    if _os.environ.get("RKX", "0") == "1":
        # RKX: той самий найбільший ключ K з #(x ≥ K) ≥ k, але по 4 біти за крок (15 кандидатів паралельно) —
        # 8 залежних кроків замість 32. #(x ≥ ·) не зростає з ключем, тож число кандидатів j з cnt_j ≥ k — це
        # саме найбільше таке j: та сама відповідь, що й побітовий жадібний пошук (побітово).
        _nb = 4                                          # бітів за крок (4 → 8 кроків)
        js = jnp.arange(1, 1 << _nb, dtype=jnp.uint32)
        for b in range(32 - _nb, -1, -_nb):
            cand = ans[..., None] | (js << jnp.uint32(b))                                   # (..., 15)
            _ge = x[..., None, :] >= _key_to_f32(cand)[..., None]
            cnt = jnp.sum(_ge.astype(jnp.int32), axis=-1)
            jb = jnp.sum((cnt >= k[..., None] if k.ndim else cnt >= k).astype(jnp.uint32), axis=-1)
            ans = ans | (jb << jnp.uint32(b))
        return _key_to_f32(ans)
    for b in range(31, -1, -1):
        cand = ans | jnp.uint32(1 << b)
        cnt = jnp.sum((x >= _key_to_f32(cand)[..., None]).astype(jnp.int32), axis=-1)
        ans = jnp.where(cnt >= k, cand, ans)
    return _key_to_f32(ans)


def topk_mask(x, k):
    """Маска позицій, які бере lax.top_k(x, k) по останній осі (k найбільших; серед рівних — менші номери першими,
    як у XLA TopK), без top_k/sort (trn2: top_k рядка 8192 → 2048 ≈ 7 мс). x (..., n) f32 без NaN. Сесія 12."""
    x = x.astype(jnp.float32)
    t = kth_largest(x, k)[..., None]
    gt = x > t
    eq = x == t
    need = k - jnp.sum(gt.astype(jnp.int32), axis=-1, keepdims=True)
    return gt | (eq & (jnp.cumsum(eq.astype(jnp.int32), axis=-1) <= need))


def first_positions(keep, k):
    """= first_k_by_key((~keep)·T + pos, k) для k ≤ T: номери позицій keep=True за зростанням, далі позиції
    keep=False за зростанням — без top_k і без матриці (k, T): бінарний пошук по монотонному cumsum (O(k log T)).
    keep (B,T) bool → (B,k) int32."""
    B, T = keep.shape
    assert k <= T
    c = jnp.cumsum(keep.astype(jnp.int32), axis=1)                     # (B,T) включно
    d = jnp.cumsum((~keep).astype(jnp.int32), axis=1)
    cnt = c[:, -1:]                                                    # (B,1)
    if _os.environ.get("FPS", "0") == "1":       # FPS=1: розсіювання замість двійкового пошуку (побітово те саме)
        slot = jnp.where(keep, c - 1, cnt + d - 1)
        rows = jnp.arange(B, dtype=jnp.int32)[:, None]
        out = jnp.zeros((B, T), jnp.int32).at[rows, slot].set(
            jnp.broadcast_to(jnp.arange(T, dtype=jnp.int32)[None, :], (B, T)), unique_indices=True, mode="promise_in_bounds")
        return out[:, :k]
    a = jnp.arange(k, dtype=jnp.int32)[None, :]                        # (1,k)
    bits = int(T).bit_length()
    def _upper_bound(arr, target):
        pos = jnp.zeros((B, k), jnp.int32)
        if _os.environ.get("RFP", "0") == "1":
            # RFP: той самий пошук по 2 біти за крок (3 кандидати однією вибіркою): arr не спадає, тож кількість
            # кандидатів pos + j·step (j = 1..3) з arr[·−1] ≤ target — це саме те j, яке дали б два двійкові кроки
            js = jnp.arange(1, 4, dtype=jnp.int32)
            top = bits - 1
            if top % 2 == 0:              # непарна кількість бітів — старший біт окремим двійковим кроком
                cand = pos + (1 << top)
                val = jnp.take_along_axis(arr, jnp.minimum(cand - 1, T - 1), axis=1)
                pos = jnp.where((cand <= T) & (val <= target), cand, pos)
                top -= 1
            for bit in range(top - 1, -1, -2):
                step = 1 << bit
                cand = pos[:, :, None] + js[None, None, :] * step                       # (B,k,3)
                idx = jnp.minimum(cand - 1, T - 1).reshape(B, k * 3)
                val = jnp.take_along_axis(arr, idx, axis=1).reshape(B, k, 3)
                ok = (cand <= T) & (val <= (target if jnp.ndim(target) == 0 else jnp.broadcast_to(target, (B, k)))[:, :, None])
                pos = pos + jnp.sum(ok.astype(jnp.int32), axis=-1) * step
            return pos
        for bit in range(bits - 1, -1, -1):
            step = 1 << bit
            cand = pos + step
            inb = cand <= T
            idx = jnp.minimum(cand - 1, T - 1)
            val = jnp.take_along_axis(arr, idx, axis=1)
            pos = jnp.where(inb & (val <= target), cand, pos)
        return pos
    pk = _upper_bound(c, a)
    pn = _upper_bound(d, a - cnt)
    return jnp.where(a < cnt, pk, pn).astype(jnp.int32)


def first_positions_3(b0, b1, k):
    """1-D 3-кошиковий відбір без top_k: позиції b0 за зростанням, далі b1, далі ~(b0|b1).
    b0, b1 (N,) bool (не перетинаються) → (k,) int32 — побітово як top_k(4·b0 + 2·b1 − arange/N, k)[1]."""
    N = b0.shape[0]
    assert k <= N
    b2 = ~(b0 | b1)
    c0 = jnp.cumsum(b0.astype(jnp.int32))
    c1 = jnp.cumsum(b1.astype(jnp.int32))
    c2 = jnp.cumsum(b2.astype(jnp.int32))
    n0, n1 = c0[-1], c1[-1]
    if _os.environ.get("FPS", "0") == "1":
        # FPS=1 (агент хвоста, 24.11): та сама перестановка розсіюванням — кожна позиція i знає свій слот
        # (номер у своєму кошику + розміри попередніх); слоти унікальні, тож результат побітово той самий,
        # без 3·log2(N) вибірок (на trn2 — iota/one-hot матмули)
        slot = jnp.where(b0, c0 - 1, jnp.where(b1, n0 + c1 - 1, n0 + n1 + c2 - 1))
        out = jnp.zeros((N,), jnp.int32).at[slot].set(jnp.arange(N, dtype=jnp.int32), unique_indices=True,
                                                       mode="promise_in_bounds")
        return out[:k]
    a = jnp.arange(k, dtype=jnp.int32)
    bits = int(N).bit_length()

    def _ub(arr, target):
        pos = jnp.zeros((k,), jnp.int32)
        for bit in range(bits - 1, -1, -1):
            step = 1 << bit
            cand = pos + step
            inb = cand <= N
            idx = jnp.minimum(cand - 1, N - 1)
            pos = jnp.where(inb & (arr[idx] <= target), cand, pos)
        return pos

    if _os.environ.get("FP3", "0") == "1":
        # FP3=1 (агент хвоста, 24.11): ті самі три двійкові пошуки одночасно — одна вибірка (3·k) на біт замість трьох
        arr3 = jnp.stack([c0, c1, c2])                                        # (3, N)
        tgt = jnp.stack([a, a - n0, a - n0 - n1])                             # (3, k)
        pos = jnp.zeros((3, k), jnp.int32)
        for bit in range(bits - 1, -1, -1):
            step = 1 << bit
            cand = pos + step
            inb = cand <= N
            idx = jnp.minimum(cand - 1, N - 1)
            val = jnp.take_along_axis(arr3, idx, axis=1)
            pos = jnp.where(inb & (val <= tgt), cand, pos)
        p0, p1, p2 = pos[0], pos[1], pos[2]
    else:
        p0 = _ub(c0, a)
        p1 = _ub(c1, a - n0)
        p2 = _ub(c2, a - n0 - n1)
    return jnp.where(a < n0, p0, jnp.where(a < n0 + n1, p1, p2)).astype(jnp.int32)


def quantile_radix(x, q):
    """= quantile(x, q) побітово (ті самі два порядкові значення, та сама інтерполяція), без top_k: k-те найбільше
    — побітовим пошуком (kth_largest). Сесія 12."""
    x = x.reshape(-1).astype(jnp.float32)
    n = x.shape[0]
    q = float(q)
    if q < 0.5:
        return -quantile_radix(-x, 1.0 - q)
    pos = q * (n - 1)
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    fr = jnp.float32(pos - lo)
    k = n - lo
    a_lo = kth_largest(x, k)
    if hi > lo:
        gt = x > a_lo
        n_gt = jnp.sum(gt.astype(jnp.int32))
        a_next = jnp.min(jnp.where(gt, x, jnp.float32(jnp.inf)))
        a_hi = jnp.where(n_gt < (k - 1), a_lo, a_next)
    else:
        a_hi = a_lo
    return a_lo * (1 - fr) + a_hi * fr


def first_k_by_key(key, k):
    """jnp.argsort(key, -1)[..., :k] для УНІКАЛЬНИХ цілих ключів 0 ≤ key < 2²⁴ (точні у fp32) — через top_k(−key)."""
    return lax.top_k(-key.astype(jnp.float32), k)[1].astype(jnp.int32)


def loop_map(f, xs):
    """lax.map(f, xs); при UNROLL — python-цикл по першій осі + stack (той самий результат, без while у графі)."""
    if not UNROLL:
        return lax.map(f, xs)
    n = jax.tree_util.tree_leaves(xs)[0].shape[0]
    outs = [f(jax.tree_util.tree_map(lambda a: a[i], xs)) for i in range(n)]
    return jax.tree_util.tree_map(lambda *a: jnp.stack(a), *outs)


def loop_scan(f, init, xs):
    """lax.scan(f, init, xs); при UNROLL — python-цикл."""
    if not UNROLL:
        return lax.scan(f, init, xs)
    n = jax.tree_util.tree_leaves(xs)[0].shape[0]
    c, ys = init, []
    for i in range(n):
        c, y = f(c, jax.tree_util.tree_map(lambda a: a[i], xs))
        ys.append(y)
    return c, jax.tree_util.tree_map(lambda *a: jnp.stack(a), *ys)


def argmax(x, axis=-1):
    """jnp.argmax (перший індекс при рівних) БЕЗ reduce з двома операндами: neuronx-cc відхиляє його в частині
    графів (сесія 4, NCC_ISPP027 в Instinct). Тут два звичайні reduce: максимум, потім найменший індекс, де x == max."""
    axis = axis % x.ndim
    n = x.shape[axis]
    m = jnp.max(x, axis=axis, keepdims=True)
    shp = [1] * x.ndim
    shp[axis] = n
    io = jnp.arange(n, dtype=jnp.int32).reshape(shp)
    # 06.12 (hunt2): рядок з NaN (x == max ніде не true) давав n — індекс ПОЗА межами → take_along_axis/one_hot/scatter
    # на trn2 = «scatter/gather out-of-bound» + зависання колективів замість чистого NaN у loss. Обмеження до n-1:
    # для скінченних рядків побітово те саме.
    return jnp.minimum(jnp.min(jnp.where(x == m, io, n), axis=axis), n - 1).astype(jnp.int32)
