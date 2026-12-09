"""Вихід на словник шматками (chunk_ce з власним VJP, як _ChunkCE у full2.py), здивування легкої голови
(SURP_INGRAPH, _surp_lse_impl) і дворівневий короткий словник SHORT_V (_short_logp, один чіп).

Точки округлення: логіти шматка — fp32-накопичення bf16-множення БЕЗ округлення до bf16 (16.11, див. CE_LOGITS),
lse — у fp32; логіт правильного слова — fp32-скалярний добуток bf16-рядків; назад — bf16 G."""
from functools import partial
import os as _os_ce
import math
import os

from . import prims as _prims
import numpy as np
import jax
import jax.numpy as jnp

BF = jnp.bfloat16
F32 = jnp.float32


def _mm_bf16(a, b):
    """bf16 @ bf16 → bf16 (fp32-накопичення, одне округлення) — як torch-множення bf16-тензорів."""
    return jnp.dot(a, b, preferred_element_type=F32).astype(BF)


# 16.11 (fable52g) — ПРИЧИНА зламів 34014 / 34750 / 35750 (і всіх resume з ckpt 34000). Було: логіти = bf16-округлений
# вихід множення (як torch), і вперед, і у власному зворотному проході (перерахунок). На TPU ці два місця рахуються
# НЕоднаково: lse (вперед) — від округлених логітів, імовірності (назад) — від неокруглених (компілятор має право
# прибрати пару f32→bf16→f32 «з надлишковою точністю» і робить це не всюди). Тоді Σ_i p_i ≠ 1, і градієнт перестає
# бути градієнтом softmax: з'являється сила вздовж НУЛЬ-ПРОСТОРУ softmax (спільний зсув усіх логітів слова).
# У легкій голові (l_head0·l_head1) спільний зсув логітів = h4·(середній рядок l_head1); похибка округлення росте
# разом із зсувом (крок bf16 при |логіті| 40 — 0.25, при 1200 — 8, при 2150 — 16) → сила росте → зсув росте: петля.
# Докази (D:/ai/memarch_jax_g/stand/lh_*.py, чекпойнти 30000/34000/35250/35750):
#   • найбільше сингулярне l_head0: 5.6 → 9.8 (уже в «чистому» 34000) → 22.6 → 28.4, решта спектра 5.4 → 5.2;
#     спільний зсув логітів (rms) 79 → 1190 → 2150 за розкиду корисних логітів 2.5; light CE 3.7 → 11.8 → 21.9;
#   • сума рядків інерції l_head1 (у справжнього softmax ≡ 0): 0.0005 → 0.12 → 0.99;
#   • градієнт «lse від округлених, p від неокруглених» на стенді має cos +0.987 зі справжньою інерцією l_head0 з
#     ckpt 35250 і тягне моду ВГОРУ (−34.8); узгоджений градієнт (як на CPU) — cos −0.06 і тягне її ВНИЗ (+0.29).
#     Тому стенди на CPU/f32 злам не відтворювали ніколи.
# Тепер логіти — fp32-накопичення без округлення до bf16 в ОБОХ проходах (один і той самий вираз, прибирати нічого):
# градієнт точно узгоджений із втратою, а великий спільний зсув більше не з'їдає точність (fp32: 24 біти).
# CE_LOGITS=bf16 — старий шлях (A/B); CE_LOGITS=tpuA — лише для стенду: емуляція TPU (вперед округлено, назад ні).
CE_LOGITS = os.environ.get("CE_LOGITS", "f32")
assert CE_LOGITS in ("f32", "bf16", "tpuA"), CE_LOGITS


def _logits(hb, Wt, bwd=False):
    """Логіти шматка hb @ Wt (bf16-входи) → fp32. bwd — виклик із зворотного проходу (різниця лише в tpuA)."""
    z = jnp.dot(hb, Wt, preferred_element_type=F32)
    if CE_LOGITS == "f32":
        return z
    if CE_LOGITS == "bf16":
        return z.astype(BF).astype(F32)
    return z if bwd else jax.lax.reduce_precision(z, 8, 7)      # tpuA: bf16 = 8 біт порядку, 7 біт мантиси


def _gw(Gb, Wc):
    """Внесок шматка в dh: Gb @ Wc → fp32 (старий шлях — з округленням до bf16 на кожен шматок)."""
    z = jnp.dot(Gb, Wc, preferred_element_type=F32)
    return z.astype(BF).astype(F32) if CE_LOGITS == "bf16" else z


def _chunks(V, ch):
    return [(c0, min(c0 + ch, V)) for c0 in range(0, V, ch)]


def _lse(x, axis=-1):
    return jax.nn.logsumexp(x, axis=axis)


@partial(jax.custom_vjp, nondiff_argnums=(4,))
def chunk_ce(h, W, b, y, ch):
    """(lse, логіт правильного слова) для h @ Wᵀ + b шматками по ch слів. h (N,d), W (V,d), b (V,) fp32, y (N,) int.
    b — без градієнта в моделі (сталі зсуви), але VJP його рахує (як torch)."""
    return _chunk_ce_fwd(h, W, b, y, ch)[0]


# Блок слів (рядків h) для chunk_ce: при N > TOK рахуємо lse/логіт і VJP по блоках TOK слів (lax.map / scan),
# щоб у пам'яті жила одна матриця логітів (TOK, ch), а не (N, ch). Для кожного слова числа ТІ САМІ (lse слова не
# залежить від інших слів); dW/db накопичуються у fp32 по блоках і округлюються в bf16 один раз (та сама точка
# округлення, що й у одному великому множенні). Хвіст доповнюємо нулями з g=0 → внесок 0.
TOK = 8192


def _lse_rows(hb, Wb, bf, ch):
    lses = []
    for c0, c1 in _chunks(Wb.shape[0], ch):
        lo = _logits(hb, Wb[c0:c1].T) + bf[c0:c1]
        lses.append(_lse(lo, -1))
    return _lse(jnp.stack(lses, -1), -1)


def _ly_rows(hb, Wb, bf, y):
    return (hb.astype(F32) * Wb[y].astype(F32)).sum(-1) + bf[y]


def _blocks(x, nb, fill=0):
    """(N, ...) → (nb, TOK, ...) з доповненням хвоста."""
    pad = nb * TOK - x.shape[0]
    if pad:
        x = jnp.concatenate([x, jnp.full((pad,) + x.shape[1:], fill, x.dtype)])
    return x.reshape((nb, TOK) + x.shape[1:])


def _chunk_ce_fwd(h, W, b, y, ch):
    hb, Wb = h.astype(BF), W.astype(BF)
    bf = b.astype(F32)
    N = hb.shape[0]
    if N <= TOK:
        lse, ly = _lse_rows(hb, Wb, bf, ch), _ly_rows(hb, Wb, bf, y)
    else:                                                # блоки слів: одна (TOK, ch) матриця логітів за раз
        nb = -(-N // TOK)
        lse, ly = _prims.loop_map(lambda a: (_lse_rows(a[0], Wb, bf, ch), _ly_rows(a[0], Wb, bf, a[1])),
                              (_blocks(hb, nb), _blocks(y, nb)))
        lse, ly = lse.reshape(-1)[:N], ly.reshape(-1)[:N]
    return (lse, ly), (hb, Wb, bf, y, lse, h.dtype, W.dtype, b.dtype)


def _chunk_ce_fwd_vjp(h, W, b, y, ch):
    out, res = _chunk_ce_fwd(h, W, b, y, ch)
    hb, Wb, bf, y, lse, hd, wd, bd = res
    return out, (hb, Wb, bf, y, lse, jnp.zeros((), hd), jnp.zeros((), wd), jnp.zeros((), bd))


def _bwd_rows(hb, Wb, bf, y, lse, g_lse, g_ly, ch, ti=None, g_tv=None):
    """→ dh (n,d) fp32, dW (V,d) fp32 (ще без bf16-округлення), db (V,) fp32.
    ti/g_tv (n,k) (15.11, chunk_ce_top): котангенси top-k логітів додаються в G тих самих стовпців — без множень."""
    dh = jnp.zeros(hb.shape, F32)
    dW, db = [], []
    f32_eq = any(_os_ce.environ.get(f_, "0") not in ("0", "") for f_ in ("RBW", "RBF", "RT4", "RBS", "RQA", "RHC"))
    yf = y.astype(F32) if f32_eq else None
    tif = ti.astype(F32) if (f32_eq and g_tv is not None) else None
    for c0, c1 in _chunks(Wb.shape[0], ch):
        lo = _logits(hb, Wb[c0:c1].T, bwd=True) + bf[c0:c1]              # перерахунок — той самий вираз, що вперед
        if f32_eq:
            col = jnp.arange(c0, c1, dtype=F32)[None]
            hit = (col == yf[:, None]).astype(F32)
            G = g_lse[:, None] * jnp.exp(lo - lse[:, None]) + g_ly[:, None] * hit
            if g_tv is not None:
                for j in range(ti.shape[1]):
                    G = G + g_tv[:, j:j + 1] * (col == tif[:, j:j + 1]).astype(F32)
        else:
            col = jnp.arange(c0, c1)[None]
            hit = (col == y[:, None])
            G = g_lse[:, None] * jnp.exp(lo - lse[:, None]) + g_ly[:, None] * hit
            if g_tv is not None:
                for j in range(ti.shape[1]):
                    G = G + g_tv[:, j:j + 1] * (col == ti[:, j:j + 1])
        Gb = G.astype(BF)
        dh = dh + _gw(Gb, Wb[c0:c1])
        dW.append(jnp.dot(Gb.T, hb, preferred_element_type=F32))       # bf16-округлення — у викликача, один раз
        db.append(G.sum(0))
    return dh, jnp.concatenate(dW), jnp.concatenate(db)


def _chunk_ce_bwd(ch, res, g):
    hb, Wb, bf, y, lse, hz, wz, bz = res
    g_lse, g_ly = g
    N = hb.shape[0]
    if N <= TOK:
        dh, dW, db = _bwd_rows(hb, Wb, bf, y, lse, g_lse, g_ly, ch)
    else:                                                # блоки слів; dW/db — fp32-накопичення в carry
        nb = -(-N // TOK)
        xs = (_blocks(hb, nb), _blocks(y, nb), _blocks(lse, nb), _blocks(g_lse, nb), _blocks(g_ly, nb))

        def body(c, a):
            dh_b, dW_b, db_b = _bwd_rows(a[0], Wb, bf, a[1], a[2], a[3], a[4], ch)
            # dh блоку одразу в dtype h: той самий convert, але scan не пише fp32-стек (nb,TOK,d) (менше пам'яті й DUS)
            return (c[0] + dW_b, c[1] + db_b), dh_b.astype(hz.dtype)
        (dW, db), dh = _prims.loop_scan(body, (jnp.zeros(Wb.shape, F32), jnp.zeros(Wb.shape[:1], F32)), xs)
        dh = dh.reshape(-1, hb.shape[1])[:N]
    # bf16-округлення dW завжди (як Gbᵀ@hb у torch)
    return (dh.astype(hz.dtype), dW.astype(BF).astype(wz.dtype), db.astype(bz.dtype), None)


chunk_ce.defvjp(_chunk_ce_fwd_vjp, _chunk_ce_bwd)


# 15.11 (швидкість --inst_word --iw_rewrite): той самий chunk_ce, але прохід вперед ще й віддає k найбільших логітів
# стовпців < kmax (короткий словник без кошика) — top-k переписаної відповіді без другого множення h·Wsᵀ.
# Градієнт: chunk_ce + котангенси top-k логітів (15.11: переписана відповідь на top-k конкурентах) — у тому ж
# зворотному проході по шматках (додавання в G тих самих стовпців), без нових множень на словник.
def _topk_no_hlo(x, k):
    """Точний top-k циклом argmax (для малих k=1..8 на trn2, де neuronx-cc відхиляє HLO TopK)."""
    cur = jnp.where(jnp.isnan(x), jnp.asarray(-1e30, x.dtype), x)     # 06.12: NaN-рядок не дає argmax = n (OOB на trn2)
    vs, is_ = [], []
    cols = jnp.arange(x.shape[-1], dtype=jnp.int32)
    for _ in range(int(k)):
        idx = jnp.clip(jnp.argmax(cur, axis=-1).astype(jnp.int32), 0, x.shape[-1] - 1)
        val = jnp.take_along_axis(cur, idx[..., None], axis=-1)[..., 0]
        vs.append(val)
        is_.append(idx)
        cur = jnp.where(cols == idx[..., None], jnp.asarray(-1e30, cur.dtype), cur)
    return jnp.stack(vs, -1), jnp.stack(is_, -1)


def _lse_top_rows(hb, Wb, bf, ch, k, kmax):
    no_topk = any(_os_ce.environ.get(f_, "0") not in ("0", "") for f_ in ("RBW", "RBF", "RT4", "RBS", "RQA", "RHC", "TNH"))
    lses, tv, ti = [], [], []
    for c0, c1 in _chunks(Wb.shape[0], ch):
        lo = _logits(hb, Wb[c0:c1].T) + bf[c0:c1]
        lses.append(_lse(lo, -1))
        if c0 < kmax:
            lom = lo[:, :kmax - c0] if c1 > kmax else lo           # стовпці ≥ kmax (кошик) — не кандидати
            # 15.11: approx_max_k — апаратний TPU-пошук (top_k на TPU сортує, +~28 мс/крок); на CPU = точний.
            # Trainium (сесія 11): поза TPU approx_max_k опускається в ПОВНИЙ стабільний sort рядка (HLO sort —
            # neuronx-cc для trn2 його не підтримує, NCC_EVRF029) — тут точний top_k (або argmax-цикл на trn2)
            kk = min(k, lom.shape[-1])
            if jax.default_backend() == "tpu":
                v, i = jax.lax.approx_max_k(lom, kk, recall_target=0.95)
            elif no_topk:
                v, i = _topk_no_hlo(lom, kk)
            else:
                v, i = jax.lax.top_k(lom, kk)
            tv.append(v); ti.append(i + c0)
    v, i = jnp.concatenate(tv, -1), jnp.concatenate(ti, -1)
    if len(tv) > 1:
        v, j = _topk_no_hlo(v, k) if no_topk else jax.lax.top_k(v, k)
        i = jnp.take_along_axis(i, j, 1)
    return _lse(jnp.stack(lses, -1), -1), v, i


def _chunk_ce_top_fwd(h, W, b, y, ch, k, kmax):
    hb, Wb = h.astype(BF), W.astype(BF)
    bf = b.astype(F32)
    N = hb.shape[0]
    if N <= TOK:
        lse, tv, ti = _lse_top_rows(hb, Wb, bf, ch, k, kmax)
        ly = _ly_rows(hb, Wb, bf, y)
    else:
        nb = -(-N // TOK)
        lse, ly, tv, ti = _prims.loop_map(
            lambda a: (lambda r: (r[0], _ly_rows(a[0], Wb, bf, a[1]), r[1], r[2]))(_lse_top_rows(a[0], Wb, bf, ch, k, kmax)),
            (_blocks(hb, nb), _blocks(y, nb)))
        lse, ly = lse.reshape(-1)[:N], ly.reshape(-1)[:N]
        tv, ti = tv.reshape(-1, tv.shape[-1])[:N], ti.reshape(-1, ti.shape[-1])[:N]
    ti = ti.astype(jnp.int32)
    return (lse, ly, tv, ti), (hb, Wb, bf, y, lse, ti, jnp.zeros((), h.dtype), jnp.zeros((), W.dtype),
                               jnp.zeros((), b.dtype))


@partial(jax.custom_vjp, nondiff_argnums=(4, 5, 6))
def chunk_ce_top(h, W, b, y, ch, k, kmax):
    """(lse, логіт слова, top-k логітів стовпців < kmax (N,k) fp32, їхні номери (N,k)) — див. chunk_ce."""
    return _chunk_ce_top_fwd(h, W, b, y, ch, k, kmax)[0]


def _chunk_ce_top_bwd(ch, k, kmax, res, g):
    hb, Wb, bf, y, lse, ti, hz, wz, bz = res
    g_lse, g_ly, g_tv = g[0], g[1], g[2].astype(F32)
    N = hb.shape[0]
    if N <= TOK:
        dh, dW, db = _bwd_rows(hb, Wb, bf, y, lse, g_lse, g_ly, ch, ti, g_tv)
    else:
        nb = -(-N // TOK)
        xs = (_blocks(hb, nb), _blocks(y, nb), _blocks(lse, nb), _blocks(g_lse, nb), _blocks(g_ly, nb),
              _blocks(ti, nb), _blocks(g_tv, nb))

        def body(c, a):
            dh_b, dW_b, db_b = _bwd_rows(a[0], Wb, bf, a[1], a[2], a[3], a[4], ch, a[5], a[6])
            return (c[0] + dW_b, c[1] + db_b), dh_b.astype(hz.dtype)
        (dW, db), dh = _prims.loop_scan(body, (jnp.zeros(Wb.shape, F32), jnp.zeros(Wb.shape[:1], F32)), xs)
        dh = dh.reshape(-1, hb.shape[1])[:N]
    return (dh.astype(hz.dtype), dW.astype(BF).astype(wz.dtype), db.astype(bz.dtype), None)


chunk_ce_top.defvjp(_chunk_ce_top_fwd, _chunk_ce_top_bwd)


def chunk_ce_nb(h, W, y, ch):
    """chunk_ce без зсуву (b=None у torch): нульовий fp32-зсув дає ті самі числа."""
    return chunk_ce(h, W, jnp.zeros((W.shape[0],), F32), y, ch)


def surprise(lh, w0, W2, x, ch, vocab=None, vocab_loop=False):
    """Здивування легкої голови (SURP_INGRAPH): s (B,T) fp32, s[:,0]=1e4, s[:,1:] = lse − логіт слова x[:,1:].
    lh (B,T,d) — вихід l_norm; w0 (128,d), W2 (V,128). Без градієнта.
    vocab — None (W=1, уся таблиця) або dist.VocabShard (W2 — свої рядки, двоетапний lse)."""
    lh, w0, W2 = (jax.lax.stop_gradient(a) for a in (lh, w0, W2))
    B, T = x.shape
    a = lh[:, :T - 1]
    if a.dtype == BF:                                   # autocast: bf16-вихід лінійного шару
        h128 = jnp.dot(a, w0.astype(BF).T, preferred_element_type=F32)
    else:                                               # fp32-модель (тест): fp32-множення
        h128 = jnp.dot(a, w0.astype(a.dtype).T, precision="highest")
    hb = h128.reshape(B * (T - 1), -1).astype(BF)
    tg = x[:, 1:].reshape(-1)
    if vocab is not None:                               # нульовий зсув: lo + 0 і ly + 0 — ті самі числа
        lse, ly = vocab.ce(hb, W2, jnp.zeros((vocab.V,), F32), tg, ch)
        s = jnp.full((B, T), 1e4, F32)
        return s.at[:, 1:].set(jax.lax.stop_gradient(lse - ly).reshape(B, T - 1))
    Wb = W2.astype(BF)
    V = W2.shape[0]
    nc = max(1, (V + ch - 1) // ch)
    while nc > 1 and V % nc:
        nc -= 1
    if vocab_loop and nc >= 2:
        # ptr_copy: цикл по nc рівних чанках словника (131328 = 8·16416): W2 читається один раз, живий один чанк логітів
        if os.environ.get('RCE', '0') == '2' and hb.shape[1] == 128 and (V // nc) % 456 == 0 and CE_LOGITS == "f32":
            from . import tail_nki as _tnki, trunk_nki as _tr_nki
            if _tnki.nki_active() or _tr_nki.sim_active():
                # злите LNC=2 NKI-ядро: max і Σexp по чанку без виходу логітів з чипа; lse_c = log(s) + m (без гонки і 128×1 DMA)
                from . import celse_nki as _cn
                Nh = hb.shape[0]
                Np = (Nh + 127) // 128 * 128
                hT = jnp.pad(hb, ((0, Np - Nh), (0, 0))).T
                WT = jnp.swapaxes(Wb.reshape(nc, V // nc, -1), 1, 2)
                lses = _cn.ce_lse_nki(hT, WT)[:, :Nh]
            else:
                lses = _prims.loop_map(lambda Wc: _lse(_logits(hb, Wc.T), -1), Wb.reshape(nc, V // nc, -1))
        else:
            lses = _prims.loop_map(lambda Wc: _lse(_logits(hb, Wc.T), -1), Wb.reshape(nc, V // nc, -1))
        lse = _lse(jnp.moveaxis(lses, 0, -1), -1)
        ly = (hb.astype(F32) * Wb[tg].astype(F32)).sum(-1)
        s = jnp.full((B, T), 1e4, F32)
        return s.at[:, 1:].set((lse - ly).reshape(B, T - 1))
    N = hb.shape[0]
    bt = 1024
    chunks = _chunks(W2.shape[0], ch)
    if N > bt:
        nb = (N + bt - 1) // bt
        pad = nb * bt - N
        hb_b = (jnp.pad(hb, ((0, pad), (0, 0))) if pad else hb).reshape(nb, bt, -1)
        def _lse_blk(h_b):
            return _lse(jnp.stack([_lse(_logits(h_b, Wb[c0:c1].T), -1) for c0, c1 in chunks], -1), -1)
        lse = _prims.loop_map(_lse_blk, hb_b).reshape(-1)[:N]
    else:
        lse = _lse(jnp.stack([_lse(_logits(hb, Wb[c0:c1].T), -1)
                              for c0, c1 in chunks], -1), -1)
    ly = (hb.astype(F32) * Wb[tg].astype(F32)).sum(-1)
    s = jnp.full((B, T), 1e4, F32)
    return s.at[:, 1:].set((lse - ly).reshape(B, T - 1))


# ---------- дворівневий вихід SHORT_V ----------

def short_consts(counts, V, K, rare_cap=0.3):
    """Сталі короткого словника з частот (numpy), як буфери FullLM2 (full2.py:1310-1338)."""
    cnt = np.zeros(V, np.int64)
    if counts is not None:
        c0 = np.asarray(counts).astype(np.int64)[:V]
        cnt[:len(c0)] = c0
    top = np.argsort(-cnt, kind="stable")[:K]
    pos = np.full(V, K, np.int64)
    pos[top] = np.arange(K)
    bucket = V - 1
    assert cnt[bucket] == 0 and pos[bucket] == K, "останній рядок словника має бути порожнім"
    msk = (pos < K).astype(np.float32) * -1e4
    msk[bucket] = -1e4
    rare = 1 - cnt[top].sum() / max(cnt.sum(), 1) if cnt.sum() else 0.18
    rare = min(max(rare, 1e-3), 0.999)
    return dict(sv_ids=top.astype(np.int32), sv_pos=pos.astype(np.int32), sv_mask=msk, bucket=bucket, K=K,
                prior0=float(np.log(rare * K / (1 - rare))), rare_cap=rare_cap)


@jax.custom_vjp
def _take_rare_rows(h, idx):
    """Вибірка унікальних рядків слів, які повернув top_k."""
    return h[idx]


def _take_rare_rows_fwd(h, idx):
    n_selected = idx.shape[0]
    # Розсіюємо лише цілі індекси. Невибрані слова читають нульовий рядок.
    slot = jnp.full((h.shape[0],), n_selected, idx.dtype).at[idx].set(
        jnp.arange(n_selected, dtype=idx.dtype), unique_indices=True, mode="promise_in_bounds")
    return h[idx], slot


def _take_rare_rows_bwd(slot, grad):
    zero = jnp.zeros((1,) + grad.shape[1:], grad.dtype)
    return jnp.concatenate((zero + grad, zero), axis=0)[slot], None


_take_rare_rows.defvjp(_take_rare_rows_fwd, _take_rare_rows_bwd)


def rare_weights(rare, idx, prio, C0, lp_short):
    """RCW=1 (08.12): рідкісних цілей більше за місткість C → точне слово рахується лише на вибраних місцях (випадкових,
    meshstep2.sample_rare_idx). Вага w = (усіх рідкісних)/(вибраних) на доданку −log P(слово | рідкісне) робить градієнт
    незміщеним. Пріоритетні (голки) вибрані завжди: w = 1. Місця без вибору мають логарифм = lp_short, їхній доданок 0.
    → (w для градієнта, wv для ЗНАЧЕННЯ втрати: те саме матсподівання, що з місткістю C0 без ваги, тож очікування Instinct
    не стрибає), lp_short. Без переповнення w = wv = 1 точно."""
    pr = (prio.reshape(-1) > 0) if prio is not None else jnp.zeros(rare.shape, bool)
    b = (rare & ~pr).astype(F32)
    nb, hb, na = b.sum(), b[idx].sum(), (rare & pr).astype(F32).sum()
    # b[idx]: вибрані місця різні (host_rare_idx / sample_rare_idx / first_positions), тож сума = кількість вибраних
    hb = jnp.maximum(hb, 1.0)
    w = jnp.where(nb > hb, nb / hb, 1.0)
    wv = jnp.where(nb > hb, jnp.minimum(nb, jnp.maximum(float(C0) - na, 1.0)) / hb, jnp.minimum(1.0, jnp.maximum(float(C0) - na, 1.0) / hb))
    one = jnp.ones((), F32)
    sg = jax.lax.stop_gradient
    return sg(jnp.where(b > 0, w, one)), sg(jnp.where(b > 0, wv, one)), lp_short


def rare_weighted_nll(nll, rw, g, eq):
    """nll (B,T) суміші (1−g)·P + g·eq і rw = rare_weights → (nll з вагами: градієнт незміщений, значення за старим
    означенням; скільки ще додала б повна втрата, (B,T) без градієнта)."""
    w, wv, lps = (a.reshape(nll.shape) for a in rw)
    ps = (1 - g).astype(F32) * jnp.exp(lps.astype(F32)) + g.astype(F32) * eq.astype(F32)
    dl = nll + jnp.log(jnp.maximum(ps, 1e-30))                 # доданок точного слова; 0 на частих і невибраних місцях
    add = jax.lax.stop_gradient((wv - w) * dl)
    return nll + (w - 1.0) * dl + add, -add


def short_rare_capacity(n_rows, sc):
    """Місткість рідкісної частини короткого словника для n_rows слів."""
    return min(n_rows, -(-int(round(sc["rare_cap"] * n_rows)) // 256) * 256)


def _choose_nc(V, ch):
    """Дільник nc для V із чанком V//nc кратним 128, коли можливо (один scan без pftranspose усього W)."""
    nc0 = max(1, (V + ch - 1) // ch)
    if V % 128 == 0:
        m = V // 128
        for nc in range(nc0, m + 1):
            if m % nc == 0:
                return nc
        for nc in range(nc0 - 1, 0, -1):
            if m % nc == 0:
                return nc
    for nc in range(nc0, V + 1):
        if V % nc == 0:
            return nc
    return 1


def _onepass_rare_rows(hb, Wb, bf, y, ch):
    """Один потоковий прохід по чанках замороженої голови W: точний f32 lse + f32 w_bar = Σ(bf16(e)·W)/Σbf16(e).
    Нормування на Σbf16(e) у f32 гарантує Σp̃ = 1.0000000 (нульова сила вздовж нуль-простору softmax)."""
    N, d = hb.shape
    V = Wb.shape[0]
    Wy = Wb[y]
    ly = (hb.astype(F32) * Wy.astype(F32)).sum(-1) + bf[y]
    # 131328 = 9·14592 (14592 = 114·128): без HBM-розливів ecb у scan (21888 давало spill)
    nc = _choose_nc(V, ch)
    ch_e = V // nc
    if nc == 1:
        lo = _logits(hb, Wb.T) + bf[None, :]
        mc = jnp.max(lo, axis=-1)
        ec = jnp.exp(lo - mc[:, None])
        ecb = ec.astype(BF)
        lse = mc + jnp.log(jnp.sum(ec, axis=-1))
        if _os_ce.environ.get("TN8_EMU", "0") == "1":     # емуляція TN8=1 (CPU-траєкторії): fp8 e4m3 для e·128 і W·64
            f8 = jnp.float8_e4m3fn
            e8 = (ec * 128.0).astype(f8).astype(F32)
            W8 = (Wb.astype(F32) * 64.0).astype(f8).astype(F32)
            s_w = jnp.sum(e8, axis=-1)
            w_bar = jnp.dot(e8, W8, precision=jax.lax.Precision.HIGHEST) / s_w[:, None] / 64.0
            return lse, ly, w_bar, Wy
        s_w = jnp.sum(ecb.astype(F32), axis=-1)
        w_bar = jnp.dot(ecb, Wb, preferred_element_type=F32) / s_w[:, None]
        return lse, ly, w_bar, Wy
    # Розгорнуті чанки з dynamic_slice: кожен чанк отримує власний підграф із повним SBUF (без 48×512 spill)
    # і не дає neuronx-cc піднімати pftranspose на всю 641 MiB таблицю W!
    m = jnp.full((N,), -1e30, F32)
    s_lse = jnp.zeros((N,), F32)
    s_w = jnp.zeros((N,), F32)
    w_acc = jnp.zeros((N, d), F32)
    for c in range(nc):
        c0 = c * ch_e
        Wc = jax.lax.dynamic_slice(Wb, (jnp.int32(c0), jnp.int32(0)), (ch_e, d))
        bc = bf[c0:c0 + ch_e]
        lo = _logits(hb, Wc.T) + bc[None, :]                    # (N, ch_e) f32 row-major {1,0}
        mc = jnp.max(lo, axis=-1)
        ec = jnp.exp(lo - mc[:, None])
        ecb = ec.astype(BF)
        sc_f32 = jnp.sum(ec, axis=-1)
        if _os_ce.environ.get("TN8_EMU", "0") == "1":     # емуляція TN8=1 (CPU-траєкторії)
            f8 = jnp.float8_e4m3fn
            e8 = (ec * 128.0).astype(f8).astype(F32) / 128.0
            sc_b = jnp.sum(e8, axis=-1)
            wc = jnp.dot(e8, (Wc.astype(F32) * 64.0).astype(f8).astype(F32), precision=jax.lax.Precision.HIGHEST) / 64.0
        else:
            sc_b = jnp.sum(ecb.astype(F32), axis=-1)
            wc = jnp.dot(ecb, Wc, preferred_element_type=F32)       # (N, d) f32 — той самий Wc!
        m_new = jnp.maximum(m, mc)
        a_old = jnp.exp(m - m_new)
        a_new = jnp.exp(mc - m_new)
        s_lse = s_lse * a_old + sc_f32 * a_new
        s_w = s_w * a_old + sc_b * a_new
        w_acc = w_acc * a_old[:, None] + wc * a_new[:, None]
        m = m_new
    lse = m + jnp.log(s_lse)
    w_bar = w_acc / s_w[:, None]
    return lse, ly, w_bar, Wy


@partial(jax.custom_vjp, nondiff_argnums=(4,))
def chunk_ce_frozen_w(h, W, b, y, ch):
    """(lse, ly) для замороженого W: один прохід без перерахунку й без збереження логітів у HBM."""
    return _chunk_ce_frozen_fwd(h, W, b, y, ch)[0]


def _chunk_ce_frozen_fwd(h, W, b, y, ch):
    hb, Wb, bf = h.astype(BF), W.astype(BF), b.astype(F32)
    N = hb.shape[0]
    if N <= TOK:
        lse, ly, w_bar, Wy = _onepass_rare_rows(hb, Wb, bf, y, ch)
    else:
        nb = -(-N // TOK)
        lse, ly, w_bar, Wy = _prims.loop_map(
            lambda a: _onepass_rare_rows(a[0], Wb, bf, a[1], ch),
            (_blocks(hb, nb), _blocks(y, nb)),
        )
        lse, ly = lse.reshape(-1)[:N], ly.reshape(-1)[:N]
        w_bar, Wy = w_bar.reshape(-1, hb.shape[1])[:N], Wy.reshape(-1, hb.shape[1])[:N]
    return (lse, ly), (w_bar, Wy, jnp.zeros((), h.dtype), jnp.zeros((), W.dtype), jnp.zeros((), b.dtype),
                       W.shape, b.shape)


def _chunk_ce_frozen_bwd(ch, res, g):
    w_bar, Wy, hz, wz, bz, w_sh, b_sh = res
    g_lse, g_ly = g
    dh = g_lse[:, None].astype(F32) * w_bar + g_ly[:, None].astype(F32) * Wy.astype(F32)
    return (dh.astype(hz.dtype), jnp.broadcast_to(wz, w_sh), jnp.broadcast_to(bz, b_sh), None)


chunk_ce_frozen_w.defvjp(_chunk_ce_frozen_fwd, _chunk_ce_frozen_bwd)


_SHORT_BLK = 4096


def _onepass_short_blk(hb, Ws_short, w_rare, prior0, ys, k):
    """Один блок рядків короткого словника (K — степінь 2, без 8193) + 1 рядок кошика рідкісних."""
    K = Ws_short.shape[0]
    lo_s = _logits(hb, Ws_short.T)                              # (blk, K) f32, bs[:K] == 0
    lo_r = (hb.astype(F32) * w_rare.astype(F32)).sum(-1) + jnp.float32(prior0)
    if k > 0:
        kk = min(k, K)
        if jax.default_backend() == "tpu":
            tv, ti = jax.lax.approx_max_k(lo_s, kk, recall_target=0.95)
        else:
            tv, ti = jax.lax.top_k(lo_s, kk)
        ti = ti.astype(jnp.int32)
        m_s = tv[:, 0]                                          # максимум уже знайдено у top_k!
    else:
        tv = jnp.zeros((hb.shape[0], 0), F32)
        ti = jnp.zeros((hb.shape[0], 0), jnp.int32)
        m_s = jnp.max(lo_s, axis=-1)
    m = jnp.maximum(m_s, lo_r)
    e_s = jnp.exp(lo_s - m[:, None])
    e_r = jnp.exp(lo_r - m)
    lse = m + jnp.log(jnp.sum(e_s, axis=-1) + e_r)
    eb_s = e_s.astype(BF)
    eb_r = e_r.astype(BF)
    s_b = jnp.sum(eb_s.astype(F32), axis=-1) + eb_r.astype(F32)
    if _os_ce.environ.get("TNB_EMU", "0") == "1":
        # емуляція TNB=1 (лише для траєкторних тестів на CPU): w̄ короткої частини округлено до bf16, як з ядра
        s_bs = jnp.sum(eb_s.astype(F32), axis=-1)
        wbar_s = (jnp.dot(eb_s, Ws_short, preferred_element_type=F32) / s_bs[:, None]).astype(BF).astype(F32)
        alpha = eb_r.astype(F32) / (s_bs + eb_r.astype(F32))
        w_bar = (jnp.float32(1.0) - alpha)[:, None] * wbar_s + alpha[:, None] * w_rare.astype(F32)
    else:
        w_num = jnp.dot(eb_s, Ws_short, preferred_element_type=F32) + eb_r.astype(F32)[:, None] * w_rare.astype(F32)
        w_bar = w_num / s_b[:, None]
    is_r = ys == K
    ys_safe = jnp.minimum(ys, K - 1)
    ly = jnp.where(is_r, lo_r, jnp.take_along_axis(lo_s, ys_safe[:, None], 1)[:, 0])
    return lse, ly, tv, ti, w_bar


@partial(jax.custom_vjp, nondiff_argnums=(3, 5))
def chunk_ce_top_frozen_w(h, Ws_short, w_rare, prior0, y, k):
    """Короткий словник (K рядків) + кошик рідкісних w_rare для замороженого W: один прохід, без 8193 і масок."""
    return _chunk_ce_top_frozen_fwd(h, Ws_short, w_rare, prior0, y, k)[0]


def _chunk_ce_top_frozen_fwd(h, Ws_short, w_rare, prior0, y, k):
    hb = h.astype(BF)
    Wb = Ws_short.astype(BF)
    wr = w_rare.astype(BF)
    N, d = hb.shape
    blk = _SHORT_BLK
    if blk > 0 and N > blk and N % blk == 0:
        nb = N // blk
        outs = [_onepass_short_blk(hb[i * blk:(i + 1) * blk], Wb, wr, prior0, y[i * blk:(i + 1) * blk], k)
                for i in range(nb)]
        lse = jnp.concatenate([o[0] for o in outs], axis=0)
        ly = jnp.concatenate([o[1] for o in outs], axis=0)
        tv = jnp.concatenate([o[2] for o in outs], axis=0)
        ti = jnp.concatenate([o[3] for o in outs], axis=0)
        w_bar = jnp.concatenate([o[4] for o in outs], axis=0)
    else:
        lse, ly, tv, ti, w_bar = _onepass_short_blk(hb, Wb, wr, prior0, y, k)
    return (lse, ly, tv, ti), (Wb, wr, y, ti, w_bar, jnp.zeros((), h.dtype),
                               jnp.zeros((), Ws_short.dtype), jnp.zeros((), w_rare.dtype))


def _chunk_ce_top_frozen_bwd(prior0, k, res, g):
    Wb, wr, y, ti, w_bar, hz, wz, wrz = res
    g_lse, g_ly, g_tv = g[0], g[1], g[2].astype(F32)
    K = Wb.shape[0]
    N, d = w_bar.shape

    def bwd_blk(a):
        y_i, ti_i, wb_i, gl_i, gy_i, gt_i = a
        dh_i = gl_i[:, None].astype(F32) * wb_i
        is_r = y_i == K
        Wy = jnp.where(is_r[:, None], wr[None, :], Wb[jnp.minimum(y_i, K - 1)])
        dh_i = dh_i + gy_i[:, None].astype(F32) * Wy.astype(F32)
        if k > 0:
            for j in range(ti_i.shape[1]):
                dh_i = dh_i + gt_i[:, j:j + 1] * Wb[ti_i[:, j]].astype(F32)
        return dh_i.astype(hz.dtype)

    blk = _SHORT_BLK
    if blk > 0 and N > blk and N % blk == 0:
        nb = N // blk
        dh = jnp.concatenate([
            bwd_blk((y[i * blk:(i + 1) * blk], ti[i * blk:(i + 1) * blk], w_bar[i * blk:(i + 1) * blk],
                     g_lse[i * blk:(i + 1) * blk], g_ly[i * blk:(i + 1) * blk], g_tv[i * blk:(i + 1) * blk]))
            for i in range(nb)
        ], axis=0)
    else:
        dh = bwd_blk((y, ti, w_bar, g_lse, g_ly, g_tv))
    return (dh, jnp.broadcast_to(wz, Wb.shape), jnp.broadcast_to(wrz, wr.shape), None)


chunk_ce_top_frozen_w.defvjp(_chunk_ce_top_frozen_fwd, _chunk_ce_top_frozen_bwd)


@partial(jax.custom_vjp, nondiff_argnums=(3, 5, 6))
def _short_ce_top_rhc(h, Ws_short, w_rare, prior0, y, k, ch):
    """RHC=1: 1-pass NKI fwd+dh (без GPSIMD0 topk і без G@Ws) + точний bf16 dWs_short/dw_rare."""
    return _short_ce_top_rhc_fwd(h, Ws_short, w_rare, prior0, y, k, ch)[0]


def _short_ce_top_rhc_fwd(h, Ws_short, w_rare, prior0, y, k, ch, short_w8=None):
    from . import tail_nki
    hb = h.astype(BF)
    Wb = Ws_short.astype(BF)
    wr = w_rare.astype(BF)
    ks = tail_nki._get_kernels()
    f8_res = None
    use_f8 = (
        _os_ce.environ.get("TNF8", "0") == "1"
        and _os_ce.environ.get("TNS", "0") == "3"
        and len(ks) >= 15
        and hb.shape[0] % 256 == 0
        and hb.shape[1] % 512 == 0
        and Wb.shape[0] % 512 == 0
    )
    if use_f8:
        h8, ish = tail_nki._q8_rows(hb)
        hT8 = h8.T
        if short_w8 is not None:
            W8 = short_w8[0]
            isw = short_w8[1].astype(F32).reshape(())
            WT8 = ks[18][2](W8) if (len(ks) >= 19 and W8.shape[0] >= 1024 and W8.shape[0] % 256 == 0) else W8.T
        else:
            sw = tail_nki._p2(jnp.max(jnp.abs(Wb)).astype(F32), 7)
            isw = (F32(1.0) / sw).astype(F32)
            W8 = (Wb.astype(F32) * sw).astype(tail_nki.F8E)
            WT8 = W8.T
        ish_isw = (ish * isw).astype(F32)
        isw_128 = jnp.broadcast_to(isw, (128, 1))
        _kern = lambda hb_, Wb_: ks[13][2](hT8, W8, WT8, y.astype(F32)[:, None], ish_isw, isw_128)
        f8_res = (h8, hT8, WT8, ish, ish_isw)
    elif len(ks) >= 6:
        Wb_T = Wb.T
        _kern = ((lambda hb_, Wb_: ks[11][2](hb_, Wb_, Wb_T, y.astype(F32)[:, None]))
                 if _os_ce.environ.get("TNJ", "0") == "1"
                 else (lambda hb_, Wb_: ks[5][2](hb_, Wb_, Wb_T)))
    else:
        _kern = None
    out, res_nki = tail_nki._chunk_ce_top_frozen_w_nki_fwd(h, Ws_short, w_rare, prior0, y, k, _kernel=_kern)
    lse = out[0]
    lo_r = (hb.astype(F32) * wr.astype(F32)).sum(-1) + jnp.float32(prior0)
    return out, (hb, lse, lo_r, res_nki, f8_res)


@partial(jax.custom_vjp, nondiff_argnums=(3,))
def _take_short_rows_rhc(W, sv_ids, sv_pos, b_id):
    """RHC=1: вибірка (Ws_short, w_rare) з прямим gather у backward замість scatter_add по 131K."""
    return W[sv_ids], W[b_id]


def _take_short_rows_rhc_fwd(W, sv_ids, sv_pos, b_id):
    return (W[sv_ids], W[b_id]), (sv_pos, jnp.zeros((), W.dtype))


def _take_short_rows_rhc_bwd(b_id, res, g):
    sv_pos, wz = res
    dWs, dw_rare = g
    K, D = dWs.shape
    V = sv_pos.shape[0]
    slot = jnp.where(jnp.arange(V, dtype=jnp.int32) == jnp.int32(b_id), jnp.int32(K),
                     jnp.where(sv_pos < jnp.int32(K), sv_pos, jnp.int32(K + 1)))
    dW = jnp.concatenate([dWs.astype(wz.dtype), dw_rare.astype(wz.dtype)[None, :],
                          jnp.zeros((1, D), wz.dtype)], axis=0)[slot]
    return (dW, None, None)


_take_short_rows_rhc.defvjp(_take_short_rows_rhc_fwd, _take_short_rows_rhc_bwd)


def _short_ce_top_rhc_bwd(prior0, k, ch, res, g):
    from . import tail_nki
    hb, lse, lo_r, res_nki, f8_res = res
    Wb, wr, y, ti, _w_bar, hz, wz, wrz = res_nki
    g_lse, g_ly, g_tv = g[0].astype(F32), g[1].astype(F32), g[2].astype(F32)
    K = Wb.shape[0]
    dh = tail_nki._chunk_ce_top_frozen_w_nki_bwd(prior0, k, res_nki, g)[0]
    # Точні fp32-порівняння (усі цілі < 2^24, K=16384): уникають 25 мс GPSIMD0 на int32 == на trn2!
    yf = y.astype(F32)
    tif = ti.astype(F32)
    g_r = g_lse * jnp.exp(lo_r - lse) + jnp.where(yf == F32(K), g_ly, F32(0.0))
    dw_rare = jnp.dot(g_r.astype(BF), hb, preferred_element_type=F32).astype(BF).astype(wrz.dtype)
    if f8_res is not None:
        h8, hT8, WT8, ish, ish_isw = f8_res
        ish1 = ish[:, 0]
        g_abs = jnp.abs(g_lse) + jnp.abs(g_ly)
        if k > 0:
            g_abs = g_abs + jnp.sum(jnp.abs(g_tv), axis=-1)
        s_g = tail_nki._p2(jnp.max(g_abs * ish1), 12)
        ish_sg = (ish1 * s_g).astype(F32)
        isg_128 = jnp.broadcast_to((F32(1.0) / s_g).astype(F32), (128, 1))
        g_lse_s = (g_lse * ish_sg)[:, None]
        g_ly_s = (g_ly * ish_sg)[:, None]
        g_tv_s = (g_tv * ish_sg[:, None]) if k > 0 else g_tv
        dWs = tail_nki._get_kernels()[14][2](
            h8, hT8, WT8, ish_isw, isg_128, (-lse)[:, None], g_lse_s, yf[:, None], g_ly_s, tif, g_tv_s,
        ).astype(wz.dtype)
        return (dh.astype(hz.dtype), dWs, dw_rare, None)
    ch_b = 4096 if (K > 4096 and K % 4096 == 0) else min(int(ch), K)
    if K > ch_b and K % ch_b == 0:
        nc = K // ch_b
        W_ch = Wb.reshape(nc, ch_b, -1)
        c0s = jnp.arange(nc, dtype=F32) * F32(ch_b)

        def _dw_chunk(args):
            Wc, c0 = args
            lo_c = _logits(hb, Wc.T, bwd=True)
            col = c0 + jnp.arange(ch_b, dtype=F32)[None, :]
            G_c = g_lse[:, None] * jnp.exp(lo_c - lse[:, None]) + g_ly[:, None] * (col == yf[:, None]).astype(F32)
            if k > 0:
                for j in range(ti.shape[1]):
                    G_c = G_c + g_tv[:, j:j + 1] * (col == tif[:, j:j + 1]).astype(F32)
            return jnp.dot(G_c.astype(BF).T, hb, preferred_element_type=F32)

        dWs = _prims.loop_map(_dw_chunk, (W_ch, c0s)).reshape(K, -1).astype(BF).astype(wz.dtype)
    else:
        dW_parts = []
        for c0, c1 in _chunks(K, ch_b):
            lo_c = _logits(hb, Wb[c0:c1].T, bwd=True)
            col = jnp.arange(c0, c1, dtype=F32)[None, :]
            G_c = g_lse[:, None] * jnp.exp(lo_c - lse[:, None]) + g_ly[:, None] * (col == yf[:, None]).astype(F32)
            if k > 0:
                for j in range(ti.shape[1]):
                    G_c = G_c + g_tv[:, j:j + 1] * (col == tif[:, j:j + 1]).astype(F32)
            Gb_c = G_c.astype(BF)
            dW_parts.append(jnp.dot(Gb_c.T, hb, preferred_element_type=F32))
        dWs = jnp.concatenate(dW_parts, axis=0).astype(BF).astype(wz.dtype)
    return (dh.astype(hz.dtype), dWs, dw_rare, None)


_short_ce_top_rhc.defvjp(_short_ce_top_rhc_fwd, _short_ce_top_rhc_bwd)


@partial(jax.custom_vjp, nondiff_argnums=(5, 7, 8))
def _short_ce_top_rhc_w8(h, Ws_short, w_rare, W8_s, isw_sc, prior0, y, k, ch):
    """Variant reusing already-quantized W8_s + isw_sc from w8_full (skips redundant max+quant on short head)."""
    return _short_ce_top_rhc_fwd(h, Ws_short, w_rare, prior0, y, k, ch, short_w8=(W8_s, isw_sc))[0]


def _short_ce_top_rhc_w8_fwd(h, Ws_short, w_rare, W8_s, isw_sc, prior0, y, k, ch):
    out, res = _short_ce_top_rhc_fwd(h, Ws_short, w_rare, prior0, y, k, ch, short_w8=(W8_s, isw_sc))
    return out, (res, jnp.zeros((), W8_s.dtype), W8_s.shape, jnp.zeros((), isw_sc.dtype), isw_sc.shape)


def _short_ce_top_rhc_w8_bwd(prior0, k, ch, res, g):
    res0, w8z, w8_sh, iz, i_sh = res
    dh, dWs, dwr, _ = _short_ce_top_rhc_bwd(prior0, k, ch, res0, g)
    return (dh, dWs, dwr, jnp.broadcast_to(w8z, w8_sh), jnp.broadcast_to(iz, i_sh), None)


_short_ce_top_rhc_w8.defvjp(_short_ce_top_rhc_w8_fwd, _short_ce_top_rhc_w8_bwd)


def short_logp(h, W, y, sc, ch, vocab=None, prio=None, topk=0, want_lse=False, *,
               gather_bwd=False, rare_capacity=None, onepass=False, nki=False, rare_nki=None,
               w_t=None, short_w=None, short_t=None, nr=None, rare_idx=None, short_w_diff=None, wy_fn=None,
               rare_w_tag=None, short_w8=None, rare_w=False):
    """log P(y) дворівневого виходу. h (N,d), W (V,d) голова, y (N,) int, sc — short_consts.
    Короткий словник (K+1 рядків, один шматок) + повний словник на C=місткість місцях (рідкісні — першими).
    vocab=None — один чіп; dist.VocabShard — W лише свої рядки (як shard.short_logp_vocab: короткі рядки — psum
    своїх частин, рідкісні — all_gather h[idx] + двоетапний lse).
    rare_capacity — статична верхня межа, перевірена для всіх цілей до виклику. Для замороженого W вона
    прибирає лише рядки, які не мають внеску у втрату або градієнт за h."""
    K, N = sc["K"], h.shape[0]
    b = sc["bucket"]
    _tnf8_full = bool(
        _os_ce.environ.get("TNF8", "0") == "1"
        and _os_ce.environ.get("TNS", "0") == "3"
        and _os_ce.environ.get("RHC", "0") != "1"
        and rare_w_tag is not None
        and nr is not None and len(nr) == 2
    )
    ys = None
    if ((onepass or _os_ce.environ.get("RHC", "0") == "1" or _tnf8_full) and vocab is None and nki
            and _os_ce.environ.get("TNY", "0") == "1" and _os_ce.environ.get("TNS", "0") == "3" and N % 256 == 0):
        from . import tail_nki as _tn
        if _tn.nki_active():      # TNY=1 (агент хвоста, 24.11): та сама вибірка sv_pos[y] непрямим DMA
            ys = _tn._get_kernels()[10][2](jnp.asarray(sc["sv_pos"]).astype(jnp.int32).reshape(-1, 1),
                                           y.astype(jnp.int32).reshape(N, 1)).reshape(N)
    if ys is None:
        ys = jnp.asarray(sc["sv_pos"])[y]
    if onepass and vocab is None:
        # tail_ce_wt: рядки короткого словника W[sv_ids] (short_w), їх транспонування (short_t) і W.T (w_t) —
        # готові сталі замороженої голови (trn/meshstep2), ті самі значення; ядра без транспонувань W на PE
        Ws_short = W[jnp.asarray(sc["sv_ids"])] if short_w is None else short_w
        w_rare = W[b]
        # rare_nki=None — рідкісна частина як коротка (nki); True/False — окремий вибір (tail_ce_rare)
        rare_nki = nki if rare_nki is None else bool(rare_nki)
        if nki or rare_nki:
            from . import tail_nki
        short_fn = tail_nki.chunk_ce_top_frozen_w_nki if nki else chunk_ce_top_frozen_w
        rare_fn = tail_nki.chunk_ce_frozen_w_nki if rare_nki else chunk_ce_frozen_w
        if nki and short_t is not None:
            short_fn = lambda h_, Ws_, wr_, p0_, y_, k_: tail_nki.chunk_ce_top_frozen_w_nki_t(h_, Ws_, short_t, wr_, p0_, y_, k_)
        if rare_nki and w_t is not None:
            rare_fn = lambda h_, W_, b_, y_, ch_: tail_nki.chunk_ce_frozen_w_nki_t(h_, W_, w_t, b_, y_, ch_)
        if rare_nki and nr is not None:      # (W_nr, W_nr.T, маска W_nr) або TNF8 4-ка (W8, WT8, isw, маска)
            if len(nr) == 4:
                rare_fn = lambda h_, W_, b_, y_, ch_: tail_nki.chunk_ce_frozen_w_nki_nr_f8(h_, W_, nr[0], nr[1], nr[2], nr[3], b_, y_, ch_)
            else:
                rare_fn = lambda h_, W_, b_, y_, ch_: tail_nki.chunk_ce_frozen_w_nki_nr(h_, W_, nr[0], nr[1], nr[2], b_, y_, ch_)
        lse_s, ly_s, tv, ti = short_fn(h, Ws_short, w_rare, float(sc["prior0"]), ys, int(topk))
        if topk:
            top = (jnp.exp(jax.lax.stop_gradient(tv - lse_s[:, None])), jax.lax.stop_gradient(ti), Ws_short, tv)
        logp = ly_s - lse_s
        rare = ys == K
        C = short_rare_capacity(N, sc)
        if rare_capacity is not None:
            C = min(C, rare_capacity)
        if rare_idx is not None:
            # TNH=1 (агент хвоста, 24.11): ті самі індекси, пораховані на хості (ce.host_rare_idx) — префікс довжини C
            idx = jax.lax.stop_gradient(rare_idx.reshape(-1)[:C].astype(jnp.int32))
        elif prio is not None:
            pr = prio.reshape(-1) > 0
            idx = jax.lax.stop_gradient(_prims.first_positions_3(rare & pr, rare & (~pr), C))
        else:
            idx = jax.lax.stop_gradient(_prims.first_positions(rare[None], C)[0])
        hit = rare[idx]
        hr = _take_rare_rows(h, idx) if gather_bwd else h[idx]
        lse_r, ly_r = rare_fn(hr, W, jnp.asarray(sc["sv_mask"]), y[idx], ch)
        # 06.12: без scatter-add з можливими повторами (заповнювач позицій може збігатися з реальною): кожна позиція
        # бере свої влучні доданки порівнянням + сумою — побітово те саме, що logp[i] + v. N×C ≈ 21M елементів, частки мс.
        _v = jnp.where(hit, ly_r - lse_r, 0.0).astype(logp.dtype)
        _m = (idx[None, :] == jnp.arange(logp.shape[0], dtype=idx.dtype)[:, None]) & hit[None, :]
        logp = logp + jnp.sum(jnp.where(_m, _v[None, :], jnp.zeros((), logp.dtype)), axis=1)
        stats = {"rare_drop": (rare.sum() - hit.sum()).astype(F32) / N}
        if want_lse:
            stats["_lse_s"] = lse_s
        if topk:
            return logp, stats, top
        return logp, stats
    _use_rhc_short = (
        (_os_ce.environ.get("RHC", "0") == "1" or _tnf8_full)
        and vocab is None
        and nki
        and N <= TOK
        and N % 256 == 0
        and h.shape[1] % 512 == 0
        and K % 512 == 0
        and 0 <= int(topk) <= 8
    )
    if _use_rhc_short:
        from . import tail_nki as _tn_rhc
        _use_rhc_short = _tn_rhc.nki_active()
    if _use_rhc_short:
        if short_w_diff is not None:
            Ws_short, w_rare = short_w_diff
        else:
            Ws_short, w_rare = _take_short_rows_rhc(W, jnp.asarray(sc["sv_ids"]), jnp.asarray(sc["sv_pos"], jnp.int32), int(b))
        if short_w8 is not None:
            lse_s, ly_s, tv, ti = _short_ce_top_rhc_w8(h, Ws_short, w_rare, short_w8[0], short_w8[1],
                                                       float(sc["prior0"]), ys, int(topk), min(ch, K))
        else:
            lse_s, ly_s, tv, ti = _short_ce_top_rhc(h, Ws_short, w_rare, float(sc["prior0"]), ys, int(topk), min(ch, K))
        if topk:
            top = (jnp.exp(jax.lax.stop_gradient(tv - lse_s[:, None])), jax.lax.stop_gradient(ti), Ws_short, tv)
    else:
        if vocab is None:
            Ws = jnp.concatenate([W[jnp.asarray(sc["sv_ids"])], W[b:b + 1]])
        else:
            Ws = vocab.take_same(W, jnp.asarray(np.concatenate([sc["sv_ids"], [b]]).astype(np.int32)))
        bs = jnp.concatenate([jnp.zeros((K,), F32), jnp.full((1,), sc["prior0"], F32)])
        if topk:   # 15.11: top-k короткого словника з того ж проходу (для переписаної відповіді, див. short_topk)
            lse_s, ly_s, tv, ti = chunk_ce_top(h, Ws, bs, ys, min(ch, K + 1), int(topk), K)
            # (p top-k без градієнта, номери, Ws, сирі логіти top-k З градієнтом — для переписаної відповіді)
            top = (jnp.exp(jax.lax.stop_gradient(tv - lse_s[:, None])), jax.lax.stop_gradient(ti), Ws, tv)
        else:
            lse_s, ly_s = chunk_ce(h, Ws, bs, ys, min(ch, K + 1))
    logp = ly_s - lse_s
    lp_short = logp
    rare = ys == K
    C = C0 = short_rare_capacity(N, sc)
    if rare_capacity is not None:
        C = rare_capacity if (rare_idx is not None and rare_idx.size >= rare_capacity) else min(C, rare_capacity)
    if rare_idx is not None:
        idx = jax.lax.stop_gradient(rare_idx.reshape(-1)[:C].astype(jnp.int32))
    elif any(_os_ce.environ.get(f_, "0") not in ("0", "") for f_ in ("RBW", "RBF", "RT4", "RBS", "RQA", "RHC", "TNH")):
        # trn2 neuronx-cc не підтримує topk(k=2560) при розмороженій голові (onepass=False) → ті самі індекси first_positions!
        if prio is not None:
            pr = prio.reshape(-1) > 0
            idx = jax.lax.stop_gradient(_prims.first_positions_3(rare & pr, rare & (~pr), C))
        else:
            idx = jax.lax.stop_gradient(_prims.first_positions(rare[None], C)[0])
    else:
        key = rare.astype(F32) * 2 - jnp.arange(N, dtype=F32) / N
        if prio is not None:   # нагадування: відповіді — першими в місткості рідкісних (інакше лише log P(кошика), без слова)
            key = key + (rare & (prio.reshape(-1) > 0)).astype(F32) * 4
        idx = jax.lax.top_k(jax.lax.stop_gradient(key), C)[1]
    hit = rare[idx]
    hr = _take_rare_rows(h, idx) if gather_bwd else h[idx]
    if _tnf8_full and vocab is None:
        from . import tail_nki
        lse_r, ly_r = tail_nki.chunk_ce_unfrozen_w_nki_f8(
            hr, rare_w_tag, nr[0], nr[1], jnp.asarray(sc["sv_mask"]), y[idx], ch
        )
    elif _os_ce.environ.get("RHC", "0") == "1" and vocab is None:
        # RHC=1: короткий словник (16K + bucket = ~82% токенів) вчиться повністю, а рідкісна гілка (115K)
        # використовує 1-pass frozen-W NKI (точні lse/ly і dh без 105 мс 131K×2560 dense backward!).
        use_rnki = bool(nki if rare_nki is None else rare_nki)
        if use_rnki:
            from . import tail_nki
            if nr is not None:
                _y_r = y[idx]
                _W_r = jax.lax.stop_gradient(wy_fn(_y_r)) if wy_fn is not None else W
                _pre = wy_fn is not None
                if len(nr) == 4:
                    lse_r, ly_r = tail_nki.chunk_ce_frozen_w_nki_nr_f8(hr, _W_r, nr[0], nr[1], nr[2], nr[3], jnp.asarray(sc["sv_mask"]), _y_r, ch, wy_is_pre=_pre)
                else:
                    lse_r, ly_r = tail_nki.chunk_ce_frozen_w_nki_nr(hr, _W_r, nr[0], nr[1], nr[2], jnp.asarray(sc["sv_mask"]), _y_r, ch, wy_is_pre=_pre)
            elif w_t is not None:
                lse_r, ly_r = tail_nki.chunk_ce_frozen_w_nki_t(hr, W, w_t, jnp.asarray(sc["sv_mask"]), y[idx], ch)
            else:
                lse_r, ly_r = tail_nki.chunk_ce_frozen_w_nki(hr, W, jnp.asarray(sc["sv_mask"]), y[idx], ch)
        else:
            lse_r, ly_r = chunk_ce_frozen_w(hr, W, jnp.asarray(sc["sv_mask"]), y[idx], ch)
    else:
        vce = chunk_ce if vocab is None else vocab.ce
        lse_r, ly_r = vce(hr, W, jnp.asarray(sc["sv_mask"]), y[idx], ch)
    # 06.12: без scatter-add з можливими повторами (заповнювач позицій може збігатися з реальною): кожна позиція
    # бере свої влучні доданки порівнянням + сумою — побітово те саме, що logp[i] + v. N×C ≈ 21M елементів, частки мс.
    _v = jnp.where(hit, ly_r - lse_r, 0.0).astype(logp.dtype)
    _m = (idx[None, :] == jnp.arange(logp.shape[0], dtype=idx.dtype)[:, None]) & hit[None, :]
    logp = logp + jnp.sum(jnp.where(_m, _v[None, :], jnp.zeros((), logp.dtype)), axis=1)
    stats = {"rare_drop": (rare.sum() - hit.sum()).astype(F32) / N}
    if rare_w:
        stats["_rare_w"] = rare_weights(rare, idx, prio, C0, lp_short)
    if want_lse:   # 15.11 (--inst_word iw_random): lse короткого рівня З ГРАДІЄНТОМ — для log p_o = z_o − lse_s
        stats["_lse_s"] = lse_s
    if topk:
        return logp, stats, top
    return logp, stats


def short_only_logp(h, W, y_short_tok, sc, ch, vocab=None):
    """15.11: log P(слова) лише по короткому словнику (+кошик у lse), без рідкісної частини — для лідера short_top
    (він завжди з короткого словника). Дешевше за short_logp (немає повного словника на місткості рідкісних)."""
    K = sc["K"]
    b = sc["bucket"]
    if vocab is None:
        Ws = jnp.concatenate([W[jnp.asarray(sc["sv_ids"])], W[b:b + 1]])
    else:
        Ws = vocab.take_same(W, jnp.asarray(np.concatenate([sc["sv_ids"], [b]]).astype(np.int32)))
    bs = jnp.concatenate([jnp.zeros((K,), F32), jnp.full((1,), sc["prior0"], F32)])
    ys = jnp.asarray(sc["sv_pos"])[y_short_tok]
    lse_s, ly_s = chunk_ce(h, Ws, bs, ys, min(ch, K + 1))
    return ly_s - lse_s


def short_top(h, W, sc, ch, vocab=None):
    """15.11 (Instinct на словах): без градієнта — найбільша ймовірність короткого словника і її слово.
    h (N,d) → (p_top (N,) fp32, top_tok (N,) int32 — номер у повному словнику). Кошик «рідкісне» в lse є,
    але лідером бути не може. Ті самі множення, що в short_logp (XLA зливає однакові dot)."""
    K, N = sc["K"], h.shape[0]
    b = sc["bucket"]
    if vocab is None:
        Ws = jnp.concatenate([W[jnp.asarray(sc["sv_ids"])], W[b:b + 1]])
    else:
        Ws = vocab.take_same(W, jnp.asarray(np.concatenate([sc["sv_ids"], [b]]).astype(np.int32)))
    h, Ws = jax.lax.stop_gradient(h), jax.lax.stop_gradient(Ws)
    hb, Wb = h.astype(BF), Ws.astype(BF)
    mx, am, ls = [], [], []
    for c0, c1 in _chunks(K + 1, min(ch, K + 1)):
        lo = _logits(hb, Wb[c0:c1].T)
        if c1 > K:                                            # кошик: зсув prior0, лідером не рахується
            lo = lo.at[:, K - c0].add(jnp.float32(sc["prior0"]))
            lom = lo.at[:, K - c0].set(-1e30)
        else:
            lom = lo
        ls.append(_lse(lo, -1)); mx.append(lom.max(-1)); am.append(lom.argmax(-1) + c0)
    lse = _lse(jnp.stack(ls, -1), -1)
    mxa, ama = jnp.stack(mx, -1), jnp.stack(am, -1)
    j = mxa.argmax(-1)
    top_s = jnp.take_along_axis(ama, j[:, None], 1)[:, 0]
    p_top = jnp.exp(jnp.take_along_axis(mxa, j[:, None], 1)[:, 0] - lse)
    return p_top, jnp.asarray(sc["sv_ids"])[top_s].astype(jnp.int32)


def short_topk(h, W, sc, ch, k=4, vocab=None, with_ws=False):
    """15.11 (переписана відповідь): без градієнта — k найбільших імовірностей короткого словника і їхні слова
    (N,k) за спаданням. Кошик лідером/конкурентом не буває. with_ws=True — ще й рядки короткого словника Ws
    (K+1,d) З градієнтом: переписування рахує δ·h·(Ws[o]−Ws[c]) двома скалярними добутками на слово, без
    другого множення на весь словник (швидкість)."""
    K = sc["K"]
    b = sc["bucket"]
    if vocab is None:
        Ws_g = jnp.concatenate([W[jnp.asarray(sc["sv_ids"])], W[b:b + 1]])
    else:
        Ws_g = vocab.take_same(W, jnp.asarray(np.concatenate([sc["sv_ids"], [b]]).astype(np.int32)))
    h, Ws = jax.lax.stop_gradient(h), jax.lax.stop_gradient(Ws_g)
    hb, Wb = h.astype(BF), Ws.astype(BF)
    # 15.11: шматки ≤2048 стовпців по черзі (lax.map — живий лише один шматок f32[N,c]); раніше одним f32[N,K+1] +
    # дві повні копії .at[].add/.set — OOM на v6e. Поправка кошика — jnp.where по глобальному індексу стовпця;
    # доповнення останнього шматка — −1e30 (exp → 0 у lse, у top-k не потрапляє). Злиття lse/top-k — як раніше.
    c = min(ch, 2048, K + 1)
    n = -(-(K + 1) // c)
    kk = min(k, c)
    Wp = jnp.pad(Wb, ((0, n * c - (K + 1)), (0, 0))).reshape(n, c, Wb.shape[-1])

    def one(a):
        j, Wc = a
        col = j * c + jnp.arange(c)
        lo = _logits(hb, Wc.T)
        lo = jnp.where((col == K)[None, :], lo + jnp.float32(sc["prior0"]), lo)
        lo = jnp.where((col > K)[None, :], jnp.float32(-1e30), lo)
        lom = jnp.where((col >= K)[None, :], jnp.float32(-1e30), lo)
        vv, ii = jax.lax.top_k(lom, kk)
        return _lse(lo, -1), vv, ii + j * c
    ls, vs, ix = _prims.loop_map(one, (jnp.arange(n), Wp))          # (n,N), (n,N,kk), (n,N,kk)
    lse = _lse(jnp.moveaxis(ls, 0, -1), -1)
    v = jnp.moveaxis(vs, 0, 1).reshape(vs.shape[1], -1)
    i = jnp.moveaxis(ix, 0, 1).reshape(ix.shape[1], -1)
    v2, j = jax.lax.top_k(v, k)
    i2 = jnp.take_along_axis(i, j, 1)
    if with_ws:
        return jnp.exp(v2 - lse[:, None]), i2.astype(jnp.int32), Ws_g
    return jnp.exp(v2 - lse[:, None]), jnp.asarray(sc["sv_ids"])[i2].astype(jnp.int32)


def light_head_aux(lh, w0, W2, y, ch, vocab=None, no_grad=False):
    """Допоміжна втрата легкої голови: mean(lse − ly) на кожному 4-му слові (градієнт іде в lh і l_head)."""
    a = lh[:, ::4]
    if a.dtype == BF:
        h4 = jnp.dot(a, w0.astype(BF).T, preferred_element_type=F32).astype(BF)
    else:
        h4 = jnp.dot(a, w0.astype(a.dtype).T, precision="highest")
    h4, y4 = h4.reshape(-1, h4.shape[-1]), y[:, ::4].reshape(-1)
    if no_grad and vocab is None and os.environ.get("RCE", "0") == "2" and h4.shape[1] == 128 and CE_LOGITS == "f32":
        from . import tail_nki as _tnki, trunk_nki as _tr_nki
        V = W2.shape[0]
        nc = max(1, (V + ch - 1) // ch)
        while nc > 1 and V % nc:
            nc -= 1
        if (nc >= 2 and (V // nc) % 456 == 0 and h4.shape[0] % 128 == 0
                and (_tnki.nki_active() or _tr_nki.sim_active())):
            from . import celse_nki as _cn
            hb = jax.lax.stop_gradient(h4.astype(BF))
            Wb = jax.lax.stop_gradient(W2.astype(BF))
            WT = jnp.swapaxes(Wb.reshape(nc, V // nc, -1), 1, 2)
            lse = _lse(_cn.ce_lse_nki(hb.T, WT), 0)
            ly = (hb.astype(F32) * Wb[y4].astype(F32)).sum(-1)
            return (lse - ly).mean()
    if vocab is None:
        lse, ly = chunk_ce_nb(h4, W2, y4, ch)
    else:
        lse, ly = vocab.ce(h4, W2, jnp.zeros((vocab.V,), F32), y4, ch)
    return (lse - ly).mean()


def host_rare_idx(y, sc, prio=None, C=None):
    """TNH=1: numpy-копія відбору місць рідкісної частини short_logp (onepass) для одного рядка слів y (T,):
    позиції rare∧prio за зростанням, далі rare∧¬prio, далі решта — побітово як prims.first_positions_3 /
    first_positions (результат для меншого C — префікс). → (C,) int32, C = short_rare_capacity(T, sc) за замовчуванням."""
    y = np.asarray(y).reshape(-1)
    N = y.shape[0]
    if C is None:
        C = short_rare_capacity(N, sc)
    rare = np.asarray(sc["sv_pos"])[y] == sc["K"]
    pr = (np.asarray(prio).reshape(-1) > 0) if prio is not None else np.zeros(N, bool)
    b0, b1 = rare & pr, rare & ~pr
    order = np.concatenate([np.nonzero(b0)[0], np.nonzero(b1)[0], np.nonzero(~(b0 | b1))[0]])
    return order[:C].astype(np.int32)
