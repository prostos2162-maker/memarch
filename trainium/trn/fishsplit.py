"""MoE-шар фішок, розрізаний на ТРИ види малих блоків (та сама математика, що fishki.moe_layer — паритет у тестах):

  route(w, h, x)                    роутер шару: нормування, центрування (skip_eos), softmax → top-k → gate,
                                    для кожної фішки e: її слова tok_e (cap), ваги gw_e (cap), входи xg_e = x̂[tok_e]
  apply(norm, up, down, xg, gw)     ОДНА фішка: y = relu((xg·norm)·up)² · down · gw      (cap, d) fp32
  combine(h, toks, ys)              h + Σ_e scatter_add(tok_e, y_e)

Навіщо (сесія 5): блок шару з E розгорнутими фішками компілюється довго й росте з E (6 фішок — 86 с вперед і
130 с назад; 110 фішок в одному блоці — не варіант), а блок ОДНІЄЇ фішки компілюється раз і працює для всіх
110 (усі фішки однакової форми). Крім того, блок фішки можна виконати на ядрі, де ЖИВУТЬ її ваги та її стан
Instinct: туди їдуть лише слова цієї фішки (cap×d), а не ваги (0.2 ГБ на фішку) — див. blockstep.FishPlacement."""
import math
from functools import partial

import jax
import jax.numpy as jnp
from jax import lax

F32 = jnp.float32


def cap_of(cfg, N, E):
    return min(N, int(math.ceil(cfg.fish_cap * N * int(cfg.fish_topk) / E)))


def route_stacked(w, h, x, cfg):
    """h (B,T,d); w (d,E); x (B,T) int (для маски EOS). → (xg (E,cap,d) f32, gw (E,cap), tok (E,cap) int32, aux,
    load (E,)). Математика — як початок fishki.moe_layer."""
    E = w.shape[-1]
    k = int(cfg.fish_topk)
    B, T, d = h.shape
    N = B * T
    cm = (x != cfg.rope_doc_eos) if getattr(cfg, "fish_center_skip_eos", False) else None
    xr = h.astype(F32).reshape(N, d)
    xn = (xr * lax.rsqrt(jnp.mean(xr * xr, -1, keepdims=True) + 1e-6))
    lg = xn @ w.astype(F32)
    pr = jax.nn.softmax(lg, -1)
    gv, gi = lax.top_k(pr, k)
    gv = gv / gv.sum(-1, keepdims=True)
    gate = jnp.zeros((N, E), F32).at[jnp.arange(N)[:, None], gi].set(gv)
    xf = xn
    if getattr(cfg, "fish_center", False):
        x3 = xn.reshape(B, T, d)
        wm = (jnp.ones((B, T), F32) if cm is None else cm.astype(F32))[..., None]
        mu = jnp.cumsum(x3 * wm, 1) / jnp.maximum(jnp.cumsum(wm, 1), 1.0)
        xf = (x3 - mu).reshape(N, d)
    if cm is not None:
        gate = gate * cm.reshape(N, 1).astype(F32)
    cap = cap_of(cfg, N, E)
    # Сесія 7: окремий top_k на кожну фішку (128 операцій) + 128 вибірок + 128 розсіювань — це і час кроку, і час
    # компіляції (fish_bwd 426 с). Тут усе одним пакетом: top_k по рядках (E, N) → ті самі слова й ваги, що давав
    # top_k кожного стовпця окремо; одна вибірка рядків на всі фішки.
    gw, tok = lax.top_k(gate.T, cap)                                    # (E, cap)
    tok = tok.astype(jnp.int32)
    xg = xf[tok.reshape(-1)].reshape(E, cap, d)                         # (E, cap, d)
    load = (gate > 0).astype(F32).mean(0) / k
    aux = E * jnp.sum(lax.stop_gradient(load) * pr.mean(0)) + 1e-3 * jnp.mean(jax.nn.logsumexp(lg, -1) ** 2)
    return xg, gw, tok, aux, load


def route(w, h, x, cfg):
    """Те саме, але кортежами по фішках (для blockstep: кожна фішка — окремий виклик блока на своєму ядрі)."""
    xg, gw, tok, aux, load = route_stacked(w, h, x, cfg)
    E = w.shape[-1]
    return tuple(xg[e] for e in range(E)), tuple(gw[e] for e in range(E)), tuple(tok[e] for e in range(E)), aux, load


def apply(norm, up, down, xg, gw, cdt):
    """Одна фішка на своїх словах. norm (d), up (d,HF), down (HF,d) у cdt; xg (cap,d) f32; gw (cap,) f32."""
    xe = (xg * norm.astype(F32)).astype(cdt)
    a = jnp.einsum("nd,dh->nh", xe, up.astype(cdt), preferred_element_type=F32).astype(cdt)
    ye = jnp.einsum("nh,hd->nd", jnp.square(jax.nn.relu(a)), down.astype(cdt), preferred_element_type=F32)
    return ye * gw[:, None]


def combine(h, toks, ys):
    B, T, d = h.shape
    out = jnp.zeros((B * T, d), F32)
    for tok, y in zip(toks, ys):
        out = out.at[tok].add(y)
    return h + out.reshape(B, T, d).astype(h.dtype)


def combine_stacked(h, tok, y):
    """h + розсіювання всіх фішок ОДНІЄЮ операцією. tok (E,cap), y (E,cap,d) f32. (Порядок додавання слів, що
    потрапили до кількох фішок, інший, ніж у циклі по фішках — різниця на рівні округлення fp32.)"""
    B, T, d = h.shape
    out = jnp.zeros((B * T, d), F32).at[tok.reshape(-1)].add(y.reshape(-1, d))
    return h + out.reshape(B, T, d).astype(h.dtype)


def combine_bwd(dh, toks):
    """VJP combine (лінійний, без перерахунку): dh (B,T,d) → (dh_in = dh, dys: E×(cap,d) f32)."""
    B, T, d = dh.shape
    g = dh.astype(F32).reshape(B * T, d)
    return dh, tuple(g[tok] for tok in toks)


# ------------------------------------------------------------------------------------------------- v2 (сесія 10)
# Сесія 9: fish_route_bwd 67 мс при прямому проході 6.5 мс; у fish_fwd ~70 мс поза множеннями. Зворотний прохід
# вибірки рядків xf[tok] і збирання combine — це РОЗСІЮВАННЯ (scatter-add 16384 рядків × 2560 f32 з повторами
# індексів), а top_k і .at[].set дають ще розсіювання скалярів. Тут — ті самі числа без жодного розсіювання:
#   • слово n має рівно k виборів gi[n,·]; місце слова в плоскому буфері фішок slot[n,j] = gi·cap + позиція n у
#     tok[gi] (або −1, якщо місткість його відкинула) — збирання рядків tok[gi] (N·k × cap цілих) і порівняння;
#   • combine: out[n] = Σ_j buf[slot[n,j]] — k збирань рядків (N рядків), а не розсіювання E·cap рядків; сума двох
#     доданків у f32 комутативна → побітово те саме, що scatter-add (місця з нульовим gate дають +0);
#   • VJP вибірки xf[tok]: dxf[n] = Σ_j dxg[slot[n,j]] — те саме збирання (рядки буфера, яких немає в slot, мають
#     нульовий котангенс: gate=0 ⇒ ye·0 ⇒ dxe=0; відкинуті місткістю слова в буфер не потрапили взагалі);
#   • VJP gw за gate: лише в місцях (n, gi[n,j]) — інші місця gate далі не читаються (gate будується з gv
#     порівнянням), тож відкинуті котангенси нічого не міняють;
#   • gv = pr[gi] і gate = «розкласти gv у стовпці gi» — порівнянням (N,k,E) і сумою, де ненульовий рівно один
#     доданок → побітово top_k-значення і .at[].set.
# Крім того, вхід фішки xe = (xg·norm).astype(bf16) рахується на ЯДРІ СЛІВ (norm усіх фішок — all_gather, 0.6 МБ):
# по мережі їде bf16 xe (ті самі біти, що apply рахувала на ядрі фішки), а не f32 xg — удвічі менше байтів.

def _topk_idx(x, k):
    return lax.top_k(lax.stop_gradient(x), k)[1].astype(jnp.int32)


def _frn_ok(N, d):
    if _os.environ.get("FRN", "0") != "1" or N % 256 != 0 or d % 256 != 0:
        return False
    from memarch_jax import tail_nki
    return tail_nki.nki_active()


@jax.custom_vjp
def _take_rows(xf, tok_flat, slot):
    """xf (N,d) → xf[tok_flat] (E·cap, d). VJP — збирання через slot (див. вище), без scatter-add."""
    if _frn_ok(tok_flat.shape[0], xf.shape[1]):
        from trn import fish_nki as _fk
        return _fk.gather_rows[2](xf, tok_flat.astype(jnp.int32).reshape(-1, 1))
    return xf[tok_flat]


def _take_rows_fwd(xf, tok_flat, slot):
    return _take_rows(xf, tok_flat, slot), (slot, xf.shape[0])


def _take_rows_bwd(res, g):
    slot, N = res
    out = None
    for j in range(slot.shape[1]):
        s = slot[:, j]
        r = jnp.where((s >= 0)[:, None], g[jnp.clip(s, 0, g.shape[0] - 1)], jnp.zeros((), g.dtype))
        out = r if out is None else out + r
    return out, None, None


_take_rows.defvjp(_take_rows_fwd, _take_rows_bwd)


@jax.custom_vjp
def _pick_gw(gate, gwv, gi, slot):
    """Значення top_k(gate.T, cap) (вже пораховані gwv) з VJP по gate лише в місцях (n, gi[n,j]) — збиранням."""
    return gwv


def _pick_gw_fwd(gate, gwv, gi, slot):
    return gwv, (gi, slot, gate.shape)


def _pick_gw_bwd(res, dgw):
    gi, slot, shp = res
    N, E = shp
    flat = dgw.reshape(-1)
    dg = jnp.where(slot >= 0, flat[jnp.clip(slot, 0, flat.shape[0] - 1)], 0.0)            # (N,k)
    oh = gi[:, :, None] == jnp.arange(E, dtype=jnp.int32)[None, None, :]                    # (N,k,E)
    dgate = jnp.sum(jnp.where(oh, dg[:, :, None], 0.0), 1)
    return dgate.astype(dgw.dtype), None, None, None


_pick_gw.defvjp(_pick_gw_fwd, _pick_gw_bwd)


def _cumsum_axis1(x, fast=False, chunk=128, mm=False):
    """Причинна сума вздовж осі 1; при fast=True (C=128) — 2-рівнева блокова сума замість scan довжиною T.
    mm=True (fish_cumsum_mm): сума всередині блоку — f32-матмулом з нижньотрикутною матрицею одиниць (точні добутки
    ·1, f32-накопичення; інший лише порядок сум) замість reduce_window."""
    T = x.shape[1]
    if not fast or T % chunk != 0 or T <= chunk:
        return jnp.cumsum(x, axis=1)
    B, d = x.shape[0], x.shape[2]
    M = T // chunk
    if mm:
        L = jnp.tril(jnp.ones((chunk, chunk), x.dtype))
        in_sum = jnp.einsum("ij,bmjd->bmid", L, x.reshape(B, M, chunk, d), precision=lax.Precision.HIGHEST,
                            preferred_element_type=x.dtype)
    else:
        in_sum = jnp.cumsum(x.reshape(B, M, chunk, d), axis=2)
    blk_tot = in_sum[:, :, -1, :]
    blk_off = jnp.concatenate([jnp.zeros((B, 1, d), x.dtype), jnp.cumsum(blk_tot[:, :-1, :], axis=1)], axis=1)
    return (in_sum + blk_off[:, :, None, :]).reshape(B, T, d)


def _route2_core(w, h, x, cfg, norms, bias=None):
    """Спільне ядро route2 з поверненням проміжків res для VJP без перерахунку вперед.
    bias (E,) f32 або None — 25.11 --fish_bal_lr (балансування без aux, як DeepSeek-V3): зсув логітів ЛИШЕ для вибору
    top-k фішок слова; ваги gate (gv) і весь градієнт — з незміщених pr. None — побітово як було."""
    E = w.shape[-1]
    k = int(cfg.fish_topk)
    B, T, d = h.shape
    N = B * T
    skip_eos = bool(getattr(cfg, "fish_center_skip_eos", False))
    cm = (x != cfg.rope_doc_eos) if skip_eos else jnp.ones((B, T), dtype=jnp.bool_)
    xr = h.astype(F32).reshape(N, d)
    inv_r = lax.rsqrt(jnp.mean(xr * xr, -1, keepdims=True) + 1e-6)
    xn = xr * inv_r
    if getattr(cfg, "fish_route_hw", False) and h.dtype == jnp.bfloat16 and w.dtype == jnp.bfloat16:
        # fish_route_hw: логіти = (h·w) у bf16-матмулі з f32-накопиченням (добутки bf16·bf16 точні), потім ×inv_r по рядку
        # (множник рядка комутує зі скороченням) — замість f32-матмулу xn·w. Та сама математика, інше лише f32-округлення.
        lg = lax.dot_general(h.reshape(N, d), w, (((1,), (0,)), ((), ())), preferred_element_type=F32) * inv_r
    else:
        lg = xn @ w.astype(F32)
    lg_m = lax.stop_gradient(jnp.max(lg, -1, keepdims=True))
    lg_ms = jnp.where(jnp.isfinite(lg_m), lg_m, 0.0)
    exp_lg = jnp.exp(lg - lg_ms)
    sum_exp = jnp.sum(exp_lg, -1, keepdims=True)
    pr = exp_lg / sum_exp
    lse = jnp.squeeze(jnp.log(jnp.abs(sum_exp)) + lg_ms, -1)
    if bias is None:
        gi = _topk_idx(pr, k)                                                # (N,k) — ті самі номери, що top_k
    else:
        gi = _topk_idx(lg + lax.stop_gradient(bias.astype(F32))[None, :], k)  # вибір за зміщеними логітами
    refill = int(getattr(cfg, "fish_refill", 0) or 0)
    if refill > 0:     # 25.11: відмовленим місткістю — наступна найкраща вільна фішка (див. refill_assign)
        sc_ = lg if bias is None else lg + lax.stop_gradient(bias.astype(F32))[None, :]
        gi = refill_assign(sc_, gi, cap_of(cfg, N, E), refill, cm.reshape(N))
    oh = gi[:, :, None] == jnp.arange(E, dtype=jnp.int32)[None, None, :]     # (N,k,E)
    gv_raw = jnp.sum(jnp.where(oh, pr[:, None, :], 0.0), -1)                 # = значення top_k (один доданок)
    s_gv = gv_raw.sum(-1, keepdims=True)
    # 06.12: якщо обидві обрані фішки мають pr = 0 у f32 (зміщений bias/refill вибір далеко від max логіта, різниця > ~87),
    # gv_raw / s_gv = 0/0 = NaN → рядок h NaN → tv_all NaN → argmax = INT32_MAX на trn2 → OOB у tail_nki:896.
    # Безпечний знаменник: при s_gv > 0 — побітово те саме; при s_gv == 0 — ваги 0 (слово без внеску фішок), без NaN.
    s_gv = jnp.where(s_gv > 0, s_gv, jnp.float32(1.0))
    gv = gv_raw / s_gv
    gate = jnp.sum(jnp.where(oh, gv[:, :, None], 0.0), 1)                    # = zeros.at[n, gi].set(gv)
    xf = xn
    wm_f = jnp.ones((B, T, 1), F32)
    wm_cum = jnp.ones((B, T, 1), F32)
    if getattr(cfg, "fish_center", False):
        fast_cs = bool(getattr(cfg, "fish_fast_cumsum", False))
        x3 = xn.reshape(B, T, d)
        wm_f = (jnp.ones((B, T), F32) if not skip_eos else cm.astype(F32))[..., None]
        wm_cum = jnp.maximum(_cumsum_axis1(wm_f, fast=fast_cs), 1.0)
        if B == 1 and _frn_ok(N, d):
            from trn import fish_nki as _fk
            xf = _fk.fwd_cumsum_center[2](xn, wm_f.reshape(N, 1), wm_cum.reshape(N, 1))
        else:
            mu = _cumsum_axis1(x3 * wm_f, fast=fast_cs, mm=bool(getattr(cfg, "fish_cumsum_mm", False))) / wm_cum
            xf = (x3 - mu).reshape(N, d)
    if skip_eos:
        gate = gate * cm.reshape(N, 1).astype(F32)
    cap = cap_of(cfg, N, E)
    gwv, tok = lax.top_k(lax.stop_gradient(gate).T, cap)                    # (E,cap)
    tok = tok.astype(jnp.int32)
    # місце слова у плоскому буфері: рядок tok[gi[n,j]] (cap номерів) порівнюється з n
    rows = tok[gi.reshape(-1)].reshape(N, k, cap)
    hit = rows == jnp.arange(N, dtype=jnp.int32)[:, None, None]
    pos = jnp.sum(jnp.where(hit, jnp.arange(1, cap + 1, dtype=jnp.int32)[None, None, :], 0), -1) - 1   # (N,k)
    slot = jnp.where(pos >= 0, gi * cap + pos, -1).astype(jnp.int32)
    slot = lax.stop_gradient(slot)
    gw = _pick_gw(gate, gwv, gi, slot)
    xg = _take_rows(xf, tok.reshape(-1), slot).reshape(E, cap, d)
    xe = xg if norms is None else (xg * norms[:, None, :].astype(F32)).astype(cfg.cdt)
    load = (gate > 0).astype(F32).mean(0) / k
    aux = E * jnp.sum(lax.stop_gradient(load) * pr.mean(0)) + 1e-3 * jnp.mean(lse ** 2)
    res = (xf, pr, lse, gi, gv, s_gv, inv_r, load[None], wm_f, wm_cum, cm)
    return (xe, gw, tok, slot, aux, load), res


def route2(w, h, x, cfg, norms, bias=None):
    """Як route_stacked (та сама математика), але без розсіювань і з xe на ядрі слів.
    norms (E,d) f32 — norm усіх фішок шару. → xe (E,cap,d) cdt, gw (E,cap) f32, tok (E,cap) i32,
    slot (N,k) i32, aux, load (E,). bias — див. _route2_core."""
    out, _ = _route2_core(w, h, x, cfg, norms, bias)
    return out


def route2_with_res(w, h, x, cfg, norms, bias=None):
    """Повертає дані маршрутизації й проміжки для VJP. norms=None залишає входи фішок у f32 до нормування."""
    return _route2_core(w, h, x, cfg, norms, bias)


import os as _os
REFILL_PULL = _os.environ.get("FISH_REFILL_MODE", "pull") == "pull"   # pull | push (див. refill_assign)


def _accept_top(P, quota, cap):
    """P (N,E) пріоритети запитів (−inf — немає запиту); quota (E,) i32 ≤ cap — скільки місць фішка ще дає.
    → маска прийнятих (N,E): у кожної фішки — quota найбільших пріоритетів (поріг за top_k, без розсіювань)."""
    vals = lax.top_k(P.T, cap)[0]                                             # (E,cap) за спаданням
    qi = jnp.clip(quota - 1, 0, cap - 1)
    thr = jnp.take_along_axis(vals, qi[:, None], 1)[:, 0]                     # quota-те значення
    return (P >= thr[None, :]) & (quota[None, :] > 0) & jnp.isfinite(P)


_SENT = -1e30     # скінченний «немає запиту» (нижче за будь-який логіт вибору); жодних ±inf у refill (див. refill_assign)


def _accept_top_m(P, M, quota, cap):
    """Як _accept_top, але запити задано маскою M (N,E) bool, а не −inf: P поза M → _SENT (скінченне), прийнято лише
    в межах M. Не покладається на −inf/isfinite/порядок −inf у top_k (на trn2 це ламається, див. refill_assign)."""
    Ps = jnp.where(M, P, jnp.float32(_SENT))
    vals = lax.top_k(Ps.T, cap)[0]                                            # (E,cap) за спаданням
    qi = jnp.clip(quota - 1, 0, cap - 1)
    thr = jnp.take_along_axis(vals, qi[:, None], 1)[:, 0]
    return M & (Ps >= thr[None, :]) & (quota[None, :] > 0)


def refill_assign(score, gi, cap, rounds, valid):
    """26.11: та сама математика, що refill_assign_inf (побітово ті самі gi на CPU), але БЕЗ −inf: маски запитів —
    булеві, «немає» — скінченне _SENT, придатність кандидата — з маски avail за його номером, а не isfinite(значення).
    Причина: на trn2 версія з −inf була побітовим no-op (крок 53600+ trn_1126_1536 == trn_1124_2329 без refill):
    neuronx-cc не тримає IEEE −inf у цьому ланцюжку (TopK на −inf-даних / насичення −inf → −FLT_MAX робить
    isfinite істинним — тоді used = N у недовантажених фішок, free = 0, жодного дозаповнення; відтворено на CPU)."""
    score = lax.stop_gradient(score).astype(F32)
    N, E = score.shape
    k = gi.shape[1]
    ar = jnp.arange(E, dtype=jnp.int32)
    sent = jnp.float32(_SENT)

    def _kmax(v):                                                          # max по осі k без reduce (його init — −inf)
        out = v[:, 0]
        for j in range(1, v.shape[1]):
            out = jnp.maximum(out, v[:, j])
        return out

    def onehot(g):
        return g[:, :, None] == ar[None, None, :]                             # (N,k,E)

    sc_g = jnp.take_along_axis(score, gi, 1)                                  # (N,k)
    req = onehot(gi) & valid[:, None, None]
    M = jnp.any(req, 1)                                                       # (N,E) є запит пари
    P = _kmax(jnp.where(req, sc_g[:, :, None], sent))
    acc = _accept_top_m(P, M, jnp.full((E,), cap, jnp.int32), cap)
    ok = jnp.any(onehot(gi) & acc[:, None, :], -1) & valid[:, None]           # (N,k)
    used = jnp.sum(acc, 0).astype(jnp.int32)
    held = jnp.any(onehot(gi) & ok[:, :, None], 1)
    for _ in range(int(rounds)):
        need = valid[:, None] & ~ok
        free = jnp.maximum(cap - used, 0)
        avail = (free > 0)[None, :] & ~held
        if REFILL_PULL:
            Mp = avail & jnp.any(need, 1)[:, None]
            avail = avail & _accept_top_m(score, Mp, free, cap)
        cand = lax.top_k(jnp.where(avail, score, sent), k)                     # (N,k)
        rank = jnp.clip(jnp.cumsum(need.astype(jnp.int32), 1) - 1, 0, k - 1)
        cg = jnp.take_along_axis(cand[1].astype(jnp.int32), rank, 1)
        cg = jnp.clip(cg, 0, E - 1)
        cv = jnp.take_along_axis(score, cg, 1)                                # значення — за номером, не з top_k
        try_ = need & jnp.take_along_axis(avail, cg, 1)                       # кандидат справді вільний
        reqn = onehot(cg) & try_[:, :, None]
        Mn = jnp.any(reqn, 1)
        Pn = _kmax(jnp.where(reqn, cv[:, :, None], sent))
        accn = _accept_top_m(Pn, Mn, free, cap)
        okn = jnp.any(reqn & accn[:, None, :], -1)
        gi = jnp.where(okn, cg, gi)
        ok = ok | okn
        used = used + jnp.sum(accn, 0).astype(jnp.int32)
        held = held | jnp.any(onehot(cg) & okn[:, :, None], 1)
    return lax.stop_gradient(gi)


def refill_assign_inf(score, gi, cap, rounds, valid):
    """25.11 (стара версія з −inf; на trn2 — no-op, лишена для звірки в тестах) --fish_refill R: слова, яким місткість ядра відмовила, дістають НАСТУПНУ найкращу фішку з вільними місцями
    (R раундів). Кожне слово — так само 2 РІЗНІ фішки (MoE на слово, top-2 зберігається), місць на ядрі E·cap = N·k —
    тобто загалом місця є для всіх; губляться лише ті, кому не вистачило за R раундів.
    score (N,E) f32 — пріоритет (логіти вибору); gi (N,k) — початковий вибір; valid (N,) bool — слова, що беруть місця.
    → gi' (N,k). Пари, що так і не знайшли місця, лишаються з початковою фішкою (далі — як раніше, місткість)."""
    score = lax.stop_gradient(score)
    N, E = score.shape
    k = gi.shape[1]
    ar = jnp.arange(E, dtype=jnp.int32)
    ninf = jnp.float32(-jnp.inf)

    def onehot(g):
        return g[:, :, None] == ar[None, None, :]                             # (N,k,E)

    sc_g = jnp.take_along_axis(score, gi, 1)                                  # (N,k)
    req = onehot(gi) & valid[:, None, None]
    P = jnp.max(jnp.where(req, sc_g[:, :, None], ninf), 1)                    # (N,E): пара (слово, фішка)
    acc = _accept_top(P, jnp.full((E,), cap, jnp.int32), cap)
    ok = jnp.any(onehot(gi) & acc[:, None, :], -1) & valid[:, None]           # (N,k)
    used = jnp.sum(acc, 0).astype(jnp.int32)
    held = jnp.any(onehot(gi) & ok[:, :, None], 1)                            # (N,E) фішки, вже взяті словом
    for _ in range(int(rounds)):
        need = valid[:, None] & ~ok
        free = jnp.maximum(cap - used, 0)
        avail = (free > 0)[None, :] & ~held
        if REFILL_PULL:
            # «тягне фішка»: кожна вільна фішка бере free найкращих для неї слів серед тих, кому бракує місця;
            # слово з кількох запрошень лишає найкращі (скільки бракує) — без «стада» на одну найкращу вільну
            pull = _accept_top(jnp.where(avail & jnp.any(need, 1)[:, None], score, ninf), free, cap)
            avail = avail & pull
        cand = lax.top_k(jnp.where(avail, score, ninf), k)                     # (N,k) найкращі вільні
        rank = jnp.clip(jnp.cumsum(need.astype(jnp.int32), 1) - 1, 0, k - 1)
        cg = jnp.take_along_axis(cand[1].astype(jnp.int32), rank, 1)
        cv = jnp.take_along_axis(cand[0], rank, 1)
        try_ = need & jnp.isfinite(cv)
        reqn = onehot(cg) & try_[:, :, None]
        Pn = jnp.max(jnp.where(reqn, cv[:, :, None], ninf), 1)
        accn = _accept_top(Pn, free, cap)
        okn = jnp.any(reqn & accn[:, None, :], -1)
        gi = jnp.where(okn, cg, gi)
        ok = ok | okn
        used = used + jnp.sum(accn & jnp.any(reqn, 1), 0).astype(jnp.int32)
        held = held | jnp.any(onehot(cg) & okn[:, :, None], 1)
    return lax.stop_gradient(gi)


def bal_update(bias, load, lr):
    """--fish_bal_lr: крок зміщення вибору фішок за навантаженням кроку (середнє по ядрах). load (E,) — частка слотів
    фішки (Σ ≤ 1), ціль — рівна частка Σload/E. Перевантажена фішка → bias −lr, недовантажена → +lr (знак, як
    DeepSeek-V3 «aux-loss-free»); бітово стабільно, без градієнта. Середнє bias тримається 0 (зсув усіх логітів на
    сталу вибір не змінює — без дрейфу)."""
    load = load.astype(F32)
    tgt = jnp.sum(load) / jnp.float32(load.shape[0])
    b = bias.astype(F32) + jnp.float32(lr) * jnp.sign(tgt - load)
    return b - jnp.mean(b)


def route2_bwd(w, h, norms, cfg, rres, dxe_b, dgw_b, daux, *, need_dh=True, skip_dnorm=False):
    """Аналітичний VJP роутера. При need_dh=False або skip_dnorm=True можна не рахувати d_norms на ядрі слів."""
    E = w.shape[-1]
    k = int(cfg.fish_topk)
    B, T, d = h.shape
    N = B * T
    cap = cap_of(cfg, N, E)
    tok, slot, xf, pr, lse, gi, gv, s_gv, inv_r, load_2d, wm_f, wm_cum, cm = rres
    load = load_2d[0]
    d_norms = None
    dxe_f = None
    if dxe_b is not None:
        dxe_f = dxe_b.astype(F32)
        if not skip_dnorm:
            xg = xf[tok.reshape(-1)].reshape(E, cap, d)
            d_norms = jnp.sum(dxe_f * xg, axis=1)
    if need_dh:
        d_xg = (dxe_f * norms[:, None, :]).reshape(E * cap, d)
        if k == 2 and _frn_ok(N, d):
            from trn import fish_nki as _fk
            s0, s1 = slot[:, 0], slot[:, 1]
            i0 = jnp.clip(s0, 0, E * cap - 1).astype(jnp.int32).reshape(N, 1)
            i1 = jnp.clip(s1, 0, E * cap - 1).astype(jnp.int32).reshape(N, 1)
            m0 = (s0 >= 0).astype(F32).reshape(N, 1)
            m1 = (s1 >= 0).astype(F32).reshape(N, 1)
            d_xf = _fk.gather_add2[2](d_xg, i0, i1, m0, m1)
        else:
            d_xf = None
            for j in range(k):
                s = slot[:, j]
                r = jnp.where((s >= 0)[:, None], d_xg[jnp.clip(s, 0, E * cap - 1)], 0.0)
                d_xf = r if d_xf is None else d_xf + r

        if getattr(cfg, "fish_center", False):
            if B == 1 and _frn_ok(N, d):
                from trn import fish_nki as _fk
                d_xn_xf = _fk.rev_cumsum_center[2](d_xf, wm_cum.reshape(N, 1), wm_f.reshape(N, 1))
            else:
                fast_cs = bool(getattr(cfg, "fish_fast_cumsum", False))
                g = d_xf.reshape(B, T, d)
                rc = _cumsum_axis1((-g / wm_cum)[:, ::-1, :], fast=fast_cs)[:, ::-1, :]
                d_xn_xf = (g + rc * wm_f).reshape(N, d)
        else:
            d_xn_xf = d_xf

    flat = dgw_b.reshape(-1)
    dg = jnp.where(slot >= 0, flat[jnp.clip(slot, 0, flat.shape[0] - 1)], 0.0)
    if getattr(cfg, "fish_center_skip_eos", False):
        dg = dg * cm.reshape(N, 1).astype(F32)
    d_gv_raw = (dg - jnp.sum(dg * gv, -1, keepdims=True)) / s_gv
    oh = gi[:, :, None] == jnp.arange(E, dtype=jnp.int32)[None, None, :]
    d_pr = jnp.sum(jnp.where(oh, d_gv_raw[:, :, None], 0.0), 1)
    d_pr = d_pr + (daux * E / N) * lax.stop_gradient(load)[None, :]
    d_lg = pr * (d_pr - jnp.sum(d_pr * pr, -1, keepdims=True) + ((daux * 2e-3 / N) * lse)[:, None])

    xr = h.astype(F32).reshape(N, d)
    xn = xr * inv_r
    if _os.environ.get("FRN", "0") == "1" and w.dtype == jnp.bfloat16:
        d_w = lax.dot_general(xn.astype(jnp.bfloat16), d_lg.astype(jnp.bfloat16),
                              (((0,), (0,)), ((), ())), preferred_element_type=F32).astype(w.dtype)
    else:
        d_w = (xn.T @ d_lg).astype(w.dtype)
    if not need_dh:
        return d_w, None, d_norms
    if _os.environ.get("FRN", "0") == "1" and w.dtype == jnp.bfloat16:
        d_xn = d_xn_xf + lax.dot_general(d_lg.astype(jnp.bfloat16), w,
                                         (((1,), (1,)), ((), ())), preferred_element_type=F32)
    else:
        d_xn = d_xn_xf + d_lg @ w.astype(F32).T
    c = jnp.mean(d_xn * xn, -1, keepdims=True)
    d_h = (inv_r * (d_xn - c * xn)).reshape(B, T, d).astype(h.dtype)
    return d_w, d_h, d_norms


def _apply2_bwd_core(up, down, xe, gw, r1, dy, cdt, bf16_bwd, free_dgw):
    """Спільний зворотний прохід apply2 за вже порахованим r1 = relu(xe · up)."""
    up_c = up.astype(cdt)
    dn_c = down.astype(cdt)
    r2 = r1 * r1
    dy_f = dy.astype(F32)
    mask = (r1 > 0)
    if bf16_bwd:
        dye_c = (dy_f * gw[:, None]).astype(cdt)
        ddn = lax.dot_general(r2, dye_c, (((0,), (0,)), ((), ())), preferred_element_type=F32).astype(down.dtype)
        if free_dgw:
            dr2_raw = lax.dot_general(dy.astype(cdt), dn_c, (((1,), (1,)), ((), ())), preferred_element_type=F32)
            dgw = jnp.sum(dr2_raw * r2.astype(F32), axis=-1)
            dr2 = (dr2_raw * gw[:, None]).astype(cdt)
        else:
            ye = lax.dot_general(r2, dn_c, (((1,), (0,)), ((), ())), preferred_element_type=F32)
            dgw = jnp.sum(dy_f * ye, axis=-1)
            dr2 = lax.dot_general(dye_c, dn_c, (((1,), (1,)), ((), ())), preferred_element_type=F32).astype(cdt)
        da = jnp.where(mask, dr2 * (jnp.asarray(2, cdt) * r1), jnp.asarray(0, cdt))
        dup = lax.dot_general(xe, da, (((0,), (0,)), ((), ())), preferred_element_type=F32).astype(up.dtype)
        dxe = lax.dot_general(da, up_c, (((1,), (1,)), ((), ())), preferred_element_type=F32).astype(xe.dtype)
    else:
        dye = dy_f * gw[:, None]
        ddn = lax.dot_general(r2.astype(F32), dye, (((0,), (0,)), ((), ())),
                              preferred_element_type=F32).astype(down.dtype)
        if free_dgw:
            dr2_raw = lax.dot_general(dy_f, dn_c.astype(F32), (((1,), (1,)), ((), ())), preferred_element_type=F32)
            dgw = jnp.sum(dr2_raw * r2.astype(F32), axis=-1)
            dr2 = dr2_raw * gw[:, None]
        else:
            ye = lax.dot_general(r2, dn_c, (((1,), (0,)), ((), ())), preferred_element_type=F32)
            dgw = jnp.sum(dy_f * ye, axis=-1)
            dr2 = lax.dot_general(dye, dn_c.astype(F32), (((1,), (1,)), ((), ())), preferred_element_type=F32)
        dr2_c = dr2.astype(cdt)
        da = jnp.where(mask, dr2_c * (jnp.asarray(2, cdt) * r1), jnp.asarray(0, cdt)).astype(F32)
        dup = lax.dot_general(xe.astype(F32), da, (((0,), (0,)), ((), ())), preferred_element_type=F32).astype(up.dtype)
        dxe = lax.dot_general(da, up_c.astype(F32), (((1,), (1,)), ((), ())), preferred_element_type=F32).astype(xe.dtype)
    return dup, ddn, dxe, dgw


@partial(jax.custom_vjp, nondiff_argnums=(4, 5, 6))
def _apply2_vjp(up, down, xe, gw, cdt, bf16_bwd, free_dgw):
    a = lax.dot_general(xe, up.astype(cdt), (((1,), (0,)), ((), ())), preferred_element_type=F32).astype(cdt)
    ye = lax.dot_general(jnp.square(jax.nn.relu(a)), down.astype(cdt), (((1,), (0,)), ((), ())),
                         preferred_element_type=F32)
    return ye * gw[:, None]


def _apply2_fwd(up, down, xe, gw, cdt, bf16_bwd, free_dgw):
    return _apply2_vjp(up, down, xe, gw, cdt, bf16_bwd, free_dgw), (up, down, xe, gw)


def _apply2_bwd(cdt, bf16_bwd, free_dgw, res, dy):
    up, down, xe, gw = res
    a = lax.dot_general(xe, up.astype(cdt), (((1,), (0,)), ((), ())), preferred_element_type=F32).astype(cdt)
    return _apply2_bwd_core(up, down, xe, gw, jax.nn.relu(a), dy, cdt, bf16_bwd, free_dgw)


_apply2_vjp.defvjp(_apply2_fwd, _apply2_bwd)


def apply2(up, down, xe, gw, cdt, bf16_bwd=False, free_dgw=True):
    """Одна фішка на вже нормованому вході xe (cdt): y = relu(xe·up)²·down·gw (f32) — як apply без кроку norm."""
    return _apply2_vjp(up, down, xe, gw, cdt, bool(bf16_bwd), bool(free_dgw))


F8 = jnp.float8_e4m3


def q8(x, axis):
    """fp8 e4m3 (Neuron: max 240) з масштабом-степенем 2 уздовж осі axis (max → [64,128)). → (x8, 1/scale) f32."""
    m = jnp.max(jnp.abs(x.astype(F32)), axis=axis, keepdims=True)
    from memarch_jax.tail_nki import pow2_scale        # 05.12: frexp хибно компілюється на Neuron (див. pow2_scale)
    s = pow2_scale(m, 7)
    return (x.astype(F32) * s).astype(F8), 1.0 / s


def mm_f8(x, w):
    """x (n,k) · w (k,m) у fp8 e4m3: масштаб рядка x і стовпця w (комутують зі скороченням по k), накопичення f32."""
    x8, ix = q8(x, 1)
    w8, iw = q8(w, 0)
    return lax.dot_general(x8, w8, (((1,), (0,)), ((), ())), preferred_element_type=F32) * ix * iw


F8G = jnp.float8_e5m2


def _p2(m, top):
    """2^(top - e): степінь 2, що переводить max m у [2^(top-1), 2^top). 05.12: без frexp (див. tail_nki.pow2_scale)."""
    from memarch_jax.tail_nki import pow2_scale
    return pow2_scale(m, top)


def dup_f8_scales(up, down, xe, dy, rw):
    """Масштаби fish_bwd_f8 (усі — степені 2, дешеві редукції без N·hf):
    s_t (n,1) — рядки dy (e4m3), s_dn — увесь down (e4m3), sx (1,d) — стовпці xe (e4m3),
    S_da — da (e5m2) з межі Коші–Шварца |da| ≤ max_t(rw·‖dy_t‖)·max_h‖dn_h‖·2·max_t‖xe_t‖·max_h‖up_h‖."""
    dyf, dnf, xef, upf = dy.astype(F32), down.astype(F32), xe.astype(F32), up.astype(F32)
    s_t = _p2(jnp.max(jnp.abs(dyf), axis=1, keepdims=True), 7)
    s_dn = _p2(jnp.max(jnp.abs(dnf)), 7)
    sx = _p2(jnp.max(jnp.abs(xef), axis=0, keepdims=True), 7)
    b = (jnp.max(jnp.abs(rw) * jnp.sqrt(jnp.sum(dyf * dyf, 1))) * jnp.max(jnp.sqrt(jnp.sum(dnf * dnf, 1)))
         * 2 * jnp.max(jnp.sqrt(jnp.sum(xef * xef, 1))) * jnp.max(jnp.sqrt(jnp.sum(upf * upf, 0))))
    S_da = _p2(b, 15)
    return s_t, s_dn, sx, S_da


def dup_f8_ref(up, down, xe, r1, dy, rw, cdt):
    """fish_bwd_f8 (XLA-еталон тієї самої арифметики, що NKI-ядро bwd_dup з fp8): dr2 = dy·downᵀ у fp8 e4m3
    (масштаб рядка dy і всього down), da = bf16(bf16(dr2·rw)·2r1) → e5m2 (масштаб S_da), d_up = xeᵀ·da у fp8
    (xe — e4m3 з масштабом стовпця). Накопичення f32. → dup_f (d, hf) f32."""
    s_t, s_dn, sx, S_da = dup_f8_scales(up, down, xe, dy, rw)
    dy8 = (dy.astype(F32) * s_t).astype(F8)
    dn8 = (down.astype(F32) * s_dn).astype(F8)
    dr2 = lax.dot_general(dy8, dn8, (((1,), (1,)), ((), ())), preferred_element_type=F32)
    tb = (dr2 * (rw[:, None] / (s_t * s_dn))).astype(cdt)
    da = tb * (jnp.asarray(2, cdt) * r1)
    da8 = (da.astype(F32) * S_da).astype(F8G)
    xe8 = (xe.astype(F32) * sx).astype(F8)
    dup = lax.dot_general(xe8, da8, (((0,), (0,)), ((), ())), preferred_element_type=F32)
    return dup / (sx.reshape(-1, 1) * S_da)


def apply2_fwd_with_r1(up, down, xe, gw, cdt, *, return_ye=False, f8=0):
    """Повертає (y, relu(a)) і, за запитом, вихід фішки до множення на вагу.
    f8 (fish_fwd_f8): біт 1 — xe·up у fp8, біт 2 — r2·down у fp8 (масштаби рядків/стовпців, накопичення f32)."""
    if f8 & 1:
        a = mm_f8(xe, up).astype(cdt)
    else:
        a = lax.dot_general(xe, up.astype(cdt), (((1,), (0,)), ((), ())), preferred_element_type=F32).astype(cdt)
    r1 = jax.nn.relu(a)
    if f8 & 2:
        ye = mm_f8(r1 * r1, down)
    else:
        ye = lax.dot_general(r1 * r1, down.astype(cdt), (((1,), (0,)), ((), ())), preferred_element_type=F32)
    out = ye * gw[:, None]
    return (out, r1, ye) if return_ye else (out, r1)


def apply2_bwd_with_r1(up, down, xe, gw, r1, dy, cdt, bf16_bwd=False, free_dgw=True):
    """Зворотний прохід apply2 за збереженим r1 = relu(a) — ті самі біти, без перерахунку xe·up."""
    return _apply2_bwd_core(up, down, xe, gw, r1, dy, cdt, bool(bf16_bwd), bool(free_dgw))


def split_f32_bf16x3(v):
    """Точний розклад f32 → hi+mid+lo (bf16): кожен залишок обчислюється в f32 без втрат, сума трьох = v."""
    hi = v.astype(jnp.bfloat16)
    r = v - hi.astype(F32)
    mid = r.astype(jnp.bfloat16)
    lo = (r - mid.astype(F32)).astype(jnp.bfloat16)
    return hi, mid, lo


def apply2_bwd_full_precision(up, down, xe, gw, r1, dy, cdt, scale=None, *, ye=None, ddn_x3=False, dnorm_of=None,
                              ddn_parts=3, hchunks=1, da_fold=False, skip_dup=False, dup_f8=False):
    """VJP з акумуляцією f32 і винесенням множника межі за матмул d_r2.

    dy має тип вхідного котангенса, scale — f32-множник на рядок після all_to_all.
    r1=None — відновити relu(xe·up); інакше використати збережену активацію.
    Збережене ye дає dgw напряму, без читання широкого d_r2 для редукції.
    """
    up_c, dn_c = up.astype(cdt), down.astype(cdt)
    if r1 is None:
        a = lax.dot_general(xe, up_c, (((1,), (0,)), ((), ())), preferred_element_type=F32)
        r1 = jax.nn.relu(a.astype(cdt))
    r2_f = (r1 * r1).astype(F32)
    native_bf16 = dy.dtype == dn_c.dtype == jnp.bfloat16
    dy_f = dy.astype(F32)
    if scale is not None:
        dy_f = dy_f * scale[:, None]
    if native_bf16 and scale is not None:
        # Розносимо два множники рядка між операндами. Обидва містять
        # результати f32-множень, тож Neuron не звужує d_down до bf16
        # через bf16-походження одного з операндів.
        ddn_left = r2_f * gw[:, None]
        ddn_right = dy_f
    else:
        ddn_left = r2_f
        ddn_right = dy_f * gw[:, None]
    if ddn_x3 and cdt == jnp.bfloat16:
        # r1·r1 обчислено в bf16, тож r2 точно bf16. Увесь f32-множник рядка йде у правий операнд,
        # який точно розкладається на три bf16; добутки bf16·bf16 точні у f32, накопичення f32.
        right = dy_f * gw[:, None]
        r2_b = r1 * r1
        dims = (((0,), (0,)), ((), ()))
        hi, mid, lo = split_f32_bf16x3(right)
        if ddn_parts == 8:
            # fish_ddn_f8lo: hi (bf16) × r2 (bf16) + lo × r2 у fp8 e4m3 (вдвічі швидший прохід PE), накопичення f32.
            # lo ≤ 2^-9·|right|, тож похибка fp8 (2^-4 відносно на кожен множник) дає ≈2^-12 відносно на доданок
            # (x1 — 2^-9, x2 — 2^-17). Масштаби — степені 2 від max (точне множення/ділення), без переповнення fp8.
            F8 = jnp.float8_e4m3
            lo_f = right - hi.astype(F32)
            def p2(m):                                   # 2^(7-e): max → [64,128) ≤ 240 (межа e4m3)
                from memarch_jax.tail_nki import pow2_scale     # 05.12: без frexp
                return pow2_scale(m, 7)
            s_l = p2(jnp.max(jnp.abs(lo_f)))
            s_r = p2(jnp.max(r1).astype(F32) ** 2)
            lo8 = (lo_f * s_l).astype(F8)
            r8 = (r2_b.astype(F32) * s_r).astype(F8)
            ddn = (lax.dot_general(r8, lo8, dims, preferred_element_type=F32) * (1.0 / (s_l * s_r))
                   + lax.dot_general(r2_b, hi, dims, preferred_element_type=F32)).astype(down.dtype)
        elif ddn_parts == 1:
            # fish_ddn_x1: правий операнд одним bf16 (RNE, 2^-9 відносно на доданок), накопичення f32 — один матмул
            ddn = lax.dot_general(r2_b, hi, dims, preferred_element_type=F32).astype(down.dtype)
        elif ddn_parts == 2:
            # fish_ddn_x2: правий операнд = hi + (решта→bf16) — 16 біт мантиси (відносно ≤2^-17 на доданок),
            # накопичення f32; без f32-матмулу на чипі (2 bf16-проходи замість ~4)
            lo2 = (right - hi.astype(F32)).astype(jnp.bfloat16)
            ddn = (lax.dot_general(r2_b, lo2, dims, preferred_element_type=F32)
                   + lax.dot_general(r2_b, hi, dims, preferred_element_type=F32)).astype(down.dtype)
        else:
            ddn = (lax.dot_general(r2_b, lo, dims, preferred_element_type=F32)
                   + lax.dot_general(r2_b, mid, dims, preferred_element_type=F32)
                   + lax.dot_general(r2_b, hi, dims, preferred_element_type=F32)).astype(down.dtype)
    else:
        ddn = lax.dot_general(ddn_left, ddn_right, (((0,), (0,)), ((), ())),
                              preferred_element_type=F32).astype(down.dtype)

    if dup_f8 and dnorm_of is not None and ye is not None:
        # fish_bwd_f8 (XLA-шлях; на чипі з fish_nki_dup — те саме в NKI-ядрі): d_up у fp8
        rw = gw if scale is None else gw * scale
        dup_f = dup_f8_ref(up, down, xe, r1, dy, rw, cdt)
        nrm = dnorm_of.astype(F32)
        dnp = jnp.sum(up.astype(F32) * dup_f, axis=-1)
        return dup_f.astype(up.dtype), ddn, jnp.where(nrm != 0, dnp / jnp.where(nrm != 0, nrm, 1.0), 0.0),             jnp.sum(dy_f * ye, axis=-1)
    if skip_dup:
        # fish_nki_dup: d_up (і з ним градієнт norm) рахує NKI-ядро trn/fish_nki.bwd_dup; тут лише d_down і dgw
        assert ye is not None
        return None, ddn, None, jnp.sum(dy_f * ye, axis=-1)
    if hchunks > 1 and native_bf16 and ye is not None and up.shape[1] % hchunks == 0:
        # fish_bwd_hchunks: dr2 → da → dup шматками по hf (стовпці незалежні: ті самі біти), щоб поелементне da шматка i
        # ішло під матмулами шматка i+1, а не окремим проходом перед d_up.
        row_weight = gw if scale is None else gw * scale
        hc = up.shape[1] // hchunks
        dups = []
        for c in range(hchunks):
            sl = slice(c * hc, (c + 1) * hc)
            dr2c = lax.dot_general(dy, dn_c[sl], (((1,), (1,)), ((), ())), preferred_element_type=F32) * row_weight[:, None]
            r1c = r1[:, sl]
            dac = jnp.where(r1c > 0, dr2c.astype(cdt) * (jnp.asarray(2, cdt) * r1c), jnp.asarray(0, cdt))
            dups.append(lax.dot_general(xe, dac, (((0,), (0,)), ((), ())), preferred_element_type=F32))
        dup_f = jnp.concatenate(dups, axis=1)
        dgw = jnp.sum(dy_f * ye, axis=-1)
        dup = dup_f.astype(up.dtype)
        if dnorm_of is not None:
            nrm = dnorm_of.astype(F32)
            dnp = jnp.sum(up.astype(F32) * dup_f, axis=-1)
            return dup, ddn, jnp.where(nrm != 0, dnp / jnp.where(nrm != 0, nrm, 1.0), 0.0), dgw
        raise NotImplementedError("fish_bwd_hchunks: лише шар 0 (dnorm_of)")

    if da_fold and native_bf16 and ye is not None and dnorm_of is not None:
        # fish_da_fold: множник рядка (gw·межа) — у dy ДО матмулу (bf16(dy·rw), одне округлення 2^-9), без маски
        # (r1 ≥ 0: при r1 = 0 добуток уже 0) — da = bf16(dr2')·2r1 без окремих проходів N·hf.
        row_weight = gw if scale is None else gw * scale
        dyw = (dy.astype(F32) * row_weight[:, None]).astype(cdt)       # dy_f уже містить межу
        dr2b = lax.dot_general(dyw, dn_c, (((1,), (1,)), ((), ())), preferred_element_type=F32).astype(cdt)
        da = dr2b * (jnp.asarray(2, cdt) * r1)
        dup_f = lax.dot_general(xe, da, (((0,), (0,)), ((), ())), preferred_element_type=F32)
        dgw = jnp.sum(dy_f * ye, axis=-1)
        nrm = dnorm_of.astype(F32)
        dnp = jnp.sum(up.astype(F32) * dup_f, axis=-1)
        return dup_f.astype(up.dtype), ddn, jnp.where(nrm != 0, dnp / jnp.where(nrm != 0, nrm, 1.0), 0.0), dgw

    if native_bf16:
        # Масштаб рядка комутує зі скороченням по каналах. Самі dy і down вже
        # мають cdt; множник межі, вага, акумуляція та dgw залишаються f32.
        dr2_raw = lax.dot_general(dy, dn_c, (((1,), (1,)), ((), ())), preferred_element_type=F32)
        row_weight = gw if scale is None else gw * scale
        dr2 = dr2_raw * row_weight[:, None]
    else:
        dr2_raw = lax.dot_general(dy_f, dn_c.astype(F32), (((1,), (1,)), ((), ())), preferred_element_type=F32)
        dr2 = dr2_raw * gw[:, None]

    if ye is None:
        dgw = jnp.sum(dr2_raw * r2_f, axis=-1)
        if native_bf16 and scale is not None:
            dgw = dgw * scale
    else:
        dgw = jnp.sum(dy_f * ye, axis=-1)

    # da, xe та up_c вже мають cdt. Матмули читають ці самі біти й акумулюють у f32.
    da = jnp.where(r1 > 0, dr2.astype(cdt) * (jnp.asarray(2, cdt) * r1), jnp.asarray(0, cdt))
    dup_f = lax.dot_general(xe, da, (((0,), (0,)), ((), ())), preferred_element_type=F32)
    dup = dup_f.astype(up.dtype)
    if dnorm_of is not None:
        # fish_dnorm_dup (шар 0, need_dh=False, norm на ядрі фішки): dxe потрібен ЛИШЕ для градієнта norm,
        # dnorm[d] = Σ_n xg[n,d]·dxe[n,d]. Оскільки xe = xg·norm (з округленням до cdt), Σ_n xe[n,d]·(da·upᵀ)[n,d] =
        # Σ_h up[d,h]·dup[d,h] — без матмулу da·upᵀ (n·hf·d MAC). dnorm = Σ_h up·dup_f32 / norm. Округлення: тут xe→cdt
        # (2^-9 відносно, ∝|xg·norm|, тож ділення на norm його не підсилює), в еталоні dxe→cdt — той самий порядок.
        nrm = dnorm_of.astype(F32)
        dnp = jnp.sum(up.astype(F32) * dup_f, axis=-1)
        return dup, ddn, jnp.where(nrm != 0, dnp / jnp.where(nrm != 0, nrm, 1.0), 0.0), dgw
    dxe = lax.dot_general(da, up_c, (((1,), (1,)), ((), ())), preferred_element_type=F32).astype(xe.dtype)
    return dup, ddn, dxe, dgw


def pack_vec_rows(mat, vec):
    """Пакує f32 vec (B0, cap) у додаткові рядки до mat (B0, cap, d) у mat.dtype для злиття all_to_all.
    Також приймає (El, W, cap, d) і (El, W, cap) → (El, W·(cap+rows), d). → (packed, rows)."""
    in_4d = (mat.ndim == 4)
    if in_4d:
        El, W, cap, d = mat.shape
        mat2 = mat.reshape(El * W, cap, d)
        vec2 = vec.reshape(El * W, cap)
    else:
        El, W = 1, 1
        cap, d = mat.shape[1], mat.shape[2]
        mat2, vec2 = mat, vec
    B0 = mat2.shape[0]
    dt = mat.dtype
    vf = vec2 if dt == F32 else lax.bitcast_convert_type(vec2, dt).reshape(B0, cap * 2)
    rows = (vf.shape[1] + d - 1) // d
    pad = rows * d - vf.shape[1]
    if pad:
        vf = jnp.pad(vf, ((0, 0), (0, pad)))
    out = jnp.concatenate([mat2, vf.reshape(B0, rows, d)], axis=1)
    if in_4d:
        out = out.reshape(El, W * (cap + rows), d)
    return out, rows


def unpack_vec_rows(packed, cap, rows, from_01=True):
    """Розпаковує (mat, vec_f32) після all_to_all (from_01: (El, W·(cap+rows), d) → (El, W·cap, d), (El, W·cap);
    інакше (E, cap+rows, d) → (E, cap, d), (E, cap))."""
    dt = packed.dtype
    if from_01:
        El, tot, d = packed.shape
        step = cap + rows
        W = tot // step
        p4 = packed.reshape(El, W, step, d)
        mat = p4[:, :, :cap, :].reshape(El, W * cap, d)
        if dt == F32:
            return mat, p4[:, :, cap:, :].reshape(El, W, rows * d)[:, :, :cap].reshape(El, W * cap)
        # bitcast усіх рядків вектора (rows·d/2 пар bf16) і лише потім зріз [:cap] — побітово те саме, що зріз і потім
        # bitcast, але neuronx-cc 2.28 на «зріз → reshape (…, 2) → bitcast» у fish_fwd_full падає з NCC_IINL902
        # (Tensorizer/InferNonlocalTensors: tuple index out of range, 22.11)
        vf = lax.bitcast_convert_type(p4[:, :, cap:, :].reshape(El, W, rows * d // 2, 2), F32)
        return mat, vf[:, :, :cap].reshape(El, W * cap)
    E, _, d = packed.shape
    mat = packed[:, :cap, :]
    if dt == F32:
        return mat, packed[:, cap:, :].reshape(E, rows * d)[:, :cap]
    vf = lax.bitcast_convert_type(packed[:, cap:, :].reshape(E, rows * d // 2, 2), F32)   # див. гілку from_01
    return mat, vf[:, :cap]


def combine2_out(buf, slot):
    """Σ_j buf[slot[n,j]] (buf (E·cap, d) f32) → (N, d) f32 — дельта фішок на слово (до додавання до h)."""
    if slot.shape[1] == 2 and _frn_ok(slot.shape[0], buf.shape[1]):
        from trn import fish_nki as _fk
        N_ = slot.shape[0]
        s0, s1 = slot[:, 0], slot[:, 1]
        i0 = jnp.clip(s0, 0, buf.shape[0] - 1).astype(jnp.int32).reshape(N_, 1)
        i1 = jnp.clip(s1, 0, buf.shape[0] - 1).astype(jnp.int32).reshape(N_, 1)
        m0 = (s0 >= 0).astype(F32).reshape(N_, 1)
        m1 = (s1 >= 0).astype(F32).reshape(N_, 1)
        return _fk.gather_add2[2](buf, i0, i1, m0, m1)
    out = None
    for j in range(slot.shape[1]):
        s = slot[:, j]
        r = jnp.where((s >= 0)[:, None], buf[jnp.clip(s, 0, buf.shape[0] - 1)], 0.0)
        out = r if out is None else out + r
    return out


def combine2(h, buf, slot):
    """h + Σ_j buf[slot[n,j]] (buf (E·cap, d) f32) — k збирань рядків замість scatter-add."""
    B, T, d = h.shape
    return h + combine2_out(buf, slot).reshape(B, T, d).astype(h.dtype)


def out_cap(out, x, capr, cfg):
    """r22/r3 fish_out_cap (та сама математика, що fishki.moe_layer у memarch_jax r3): rms дельти на слово
    r = √(mean(δ²)+1e-30); межа c = cap·capr (capr — EMA середнього r); δ ← δ·min(c/r, 1)^p (r — без градієнта).
    Середнє r для EMA — по словах-зразках wn: не EOS (skip_eos), а з ref="mid" — ще й лише рядки, що НЕ починаються з
    EOS. out (N,d) f32, x (B,T) int, capr — скаляр f32 (0 → межі ще немає, δ без змін).
    → (out', s (N,) — множник слова (для зворотного проходу), num, den — Σ r·wn і Σ wn на цьому ядрі)."""
    eos = int(getattr(cfg, "rope_doc_eos", -1))
    r_ = jnp.sqrt(jnp.mean(out * out, -1) + 1e-30)
    cm = (x != eos) if getattr(cfg, "fish_center_skip_eos", False) else jnp.ones(x.shape, bool)
    if getattr(cfg, "fish_out_cap_ref", "all") == "mid" and eos >= 0:
        cm = cm & (x[:, :1] != eos)
    wn = cm.reshape(-1).astype(F32)
    num, den = lax.stop_gradient(jnp.sum(r_ * wn)), jnp.sum(wn)
    capf = float(getattr(cfg, "fish_out_cap", 0.0))
    if capf <= 0:
        return out, None, num, den
    capr = jnp.asarray(capr, F32)
    s_ = jnp.minimum(capf * capr / jnp.maximum(lax.stop_gradient(r_), 1e-12), 1.0)
    s_ = jnp.where(capr > 0, s_ ** float(getattr(cfg, "fish_out_cap_p", 1.0)), 1.0)
    s_ = lax.stop_gradient(s_)
    return out * s_[:, None], s_, num, den
