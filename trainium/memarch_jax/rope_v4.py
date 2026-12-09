"""Трос «v4» для Trainium: та сама математика, що rope.rope_attention(route="exact"), але БЕЗ збирання слів по
індексах і без масок розміру (запит × якір × слово).

Заміри на trn2 (сесія 7, одне ядро, T=8192): множення йдуть на піку (ffn 124 TFLOP/с), а блок із тросом — 5.0 с
(зібране читання) / 1.9 с (щільне) / 1.4 с (щільне + наближений hier-пошук), тобто весь стовбур. Гальмує не множення,
а поелементна робота: маски (запит, якір, слово) = 4×671 млн елементів на голову й вибірки по одному рядку.

Ідея v4 — усе рахувати у ПРОСТОРІ ЯКОРІВ, а в простір слів переходити одним рядковим збиранням:
  1. пошук (точний): оцінки запит×ланка одним множенням → max по ланках → оцінка кожного якоря s_a (H, Tq, A);
     top-K якорів — K проходів «максимум + поріг» (без top_k/sort);
  2. зсув для слів обраних якорів (rgrad) — це сама оцінка s_a обраного якоря; для необраних −inf: таблиця (H,Tq,A+1);
  3. слово j належить якорю own[j] (це вже є з anchors_from_surprise) → зсув слова = рядок own[j] тієї таблиці:
     одне збирання РЯДКІВ (як вибірка з таблиці слів — на trn2 це швидко), без жодної маски на (запит, якір, слово);
  4. одна щільна увага: оцінки q·k по всіх словах; вікно (останні win слів) — без зсуву; далекі слова (j ≤ i − win) —
     зі зсувом свого якоря (−inf, якщо якір не обрано / слово за межею span_cap); спільний softmax; P·v.
Вікно і спани не перетинаються (спан обрізається на i − win + 1), тож це рівно той самий спільний softmax, що в rope.py.

Обмеження (як у головному прогоні): route="exact", gather_cap не обрізає (типово K·span_cap), qmask немає
(rope_qfrac = 1), пошук у обернених векторах або без — обидва. Паритет з rope.py — tests/test_rope_v4.py."""
import math
import os

import jax
import jax.numpy as jnp
from jax import lax

from . import prims as _prims
from .rope import _links, next_anchor, _route_nxt

F32 = jnp.float32
NEG = -jnp.inf
import numpy as _np
def _rmax(x): return lax.top_k(x, 1)[0] if os.environ.get('RMX', '0') == '1' else jnp.max(x, axis=-1, keepdims=True)
def _RSM(): return os.environ.get('RSM', '0') == '1'
def _rsum(x): return jnp.sum(x, axis=-1)   # чесна f32-сума без FP32-dot downcast і зайвих інстансів (RSM утримує fsum_b у блоці)
def _RNC(): return os.environ.get('RNC', '0') == '1'   # RMX/RSM/RNC — під час трасування (perf_diag: обидва набори в одному процесі)
if _RNC() or os.environ.get('RBM', '0') == '1':
    from . import pred_const as _pred_const   # великі pred-константи → u8 (NCC_EMOD021 у плагіні neuron)
    _pred_const.install()
QB = int(os.environ.get("ROPE_V4_QB", "1024"))          # запитів на блок (пам'ять оцінок ланок: H·QB·A·L f32)
GATHER = os.environ.get("ROPE_V4_GATHER", "rows")       # "rows" — збирання рядків транспонованої таблиці | "elem"
PV_BF16 = os.environ.get("ROPE_V4_PV_BF16", "0") == "1"  # P·v у bf16 (швидше, але округлює ймовірності — НЕ та сама точність)


def _rope_ptr_prep(lval, lp_eff, ptr_ban, B, A, L):
    """Маска допустимих ланок для вказівника (без позиції 0 і заборонених токенів ptr_ban)."""
    lp_ok = lval & (lp_eff > 0)
    if ptr_ban is not None:
        ban_lp = jnp.take_along_axis(ptr_ban, lp_eff.reshape(B, A * L), axis=1).reshape(B, A, L)
        lp_ok = lp_ok & (~ban_lp)
    return lp_ok


def _rope_rtr_ptr_fast(q0b_rh, k0_rh, post, s_a_rh, sel_rh, apos_s, qi, W, lp_eff, lp_ok):
    """(j_rtr, s_rtr) форми (B,Hr,Q) без матеріалізації 5D тензора s (B,H,Q,A,L)."""
    B, Hr, Q, hd = q0b_rh.shape
    L = lp_eff.shape[-1]
    a_has = lp_ok.any(-1)[:, None, None, :]
    rtr_ok_a = lax.stop_gradient(sel_rh & a_has & (apos_s > 0)[:, None, None, :] & (apos_s[:, None, :] <= qi[None, :, None] - W + 1)[:, None])
    sa_r = lax.stop_gradient(jnp.where(rtr_ok_a, s_a_rh, jnp.float32(-1e9)))
    sa_max = jnp.max(sa_r, axis=-1)
    a_best = _prims.argmax(sa_r, axis=-1)
    a_flat = a_best.reshape(B, Hr * Q)
    lp_1 = jax.vmap(lambda tbl, idx: tbl[idx])(lp_eff, a_flat).reshape(B, Hr, Q, L)
    ok_1 = jax.vmap(lambda tbl, idx: tbl[idx])(lp_ok, a_flat).reshape(B, Hr, Q, L)
    q0f = lax.stop_gradient(q0b_rh.astype(F32))
    k0s = lax.stop_gradient(k0_rh)
    def _sc_l(l):
        kl_1 = jnp.take_along_axis(k0s, lp_1[..., l:l + 1], axis=2)
        sl = jnp.sum(q0f * kl_1.astype(F32), axis=-1)
        return sl * post if post != 1.0 else sl
    s_links = jnp.stack([_sc_l(l) for l in range(L)], axis=-1)
    s_l = jnp.where(ok_1, s_links, jnp.float32(-1e9))
    l_best = _prims.argmax(s_l, axis=-1)
    j_rtr = jnp.sum(jnp.where(jnp.arange(L, dtype=jnp.int32) == l_best[..., None], lp_1, 0), axis=-1)
    rtr_valid = (sa_max > jnp.float32(-1e8)) & ok_1.any(-1) & (j_rtr > 0)
    return jnp.where(rtr_valid, j_rtr, 0), jnp.where(rtr_valid, sa_max, jnp.float32(-1e9))


def _rope_rtr_ptr(s_5d, s_a, sel, apos_s, qi, W, lp_eff, lp_ok):
    """(j_rtr, s_rtr) форми (B,H,Q) з уже вибраних роутером якорів (без variadic reduce)."""
    B, H, Q, A, L = s_5d.shape
    a_has = lp_ok.any(-1)[:, None, None, :]
    rtr_ok_a = lax.stop_gradient(sel & a_has & (apos_s > 0)[:, None, None, :] & (apos_s[:, None, :] <= qi[None, :, None] - W + 1)[:, None])
    sa_r = lax.stop_gradient(jnp.where(rtr_ok_a, s_a, jnp.float32(-1e9)))
    sa_max = jnp.max(sa_r, axis=-1)
    a_best = _prims.argmax(sa_r, axis=-1)
    s_links = lax.stop_gradient(jnp.take_along_axis(s_5d, a_best[..., None, None], axis=3)[:, :, :, 0, :])
    a_flat = a_best.reshape(B, H * Q)
    lp_1 = jax.vmap(lambda tbl, idx: tbl[idx])(lp_eff, a_flat).reshape(B, H, Q, L)
    ok_1 = jax.vmap(lambda tbl, idx: tbl[idx])(lp_ok, a_flat).reshape(B, H, Q, L)
    s_l = jnp.where(ok_1, s_links, jnp.float32(-1e9))
    l_best = _prims.argmax(s_l, axis=-1)
    j_rtr = jnp.sum(jnp.where(jnp.arange(L, dtype=jnp.int32) == l_best[..., None], lp_1, 0), axis=-1)
    rtr_valid = (sa_max > jnp.float32(-1e8)) & ok_1.any(-1) & (j_rtr > 0)
    return jnp.where(rtr_valid, j_rtr, 0), jnp.where(rtr_valid, sa_max, jnp.float32(-1e9))


def rope_attention(qr, kr, qu, ku, v, own, apos, avalid, cfg, routed=None, qmask=None, docs=None, ptr_ban=None):
    """→ out (B,H,T,hd) у dtype v, share (скаляр), stats — як rope.rope_attention."""
    assert cfg.route == "exact" and routed is None and qmask is None, "v4: точний пошук, без спільного маршруту/qfrac"
    assert cfg.gather_cap is None or cfg.gather_cap >= cfg.K * cfg.span_cap, "v4 не обрізає зібрані слова"
    B, H, T, hd = qr.shape
    A = apos.shape[1]
    kk = min(cfg.K, A)
    W = cfg.win
    L = min(cfg.links, cfg.span_cap)
    if os.environ.get("RL4", "0") == "1" and L > 4:
        L = 4
    sc = 1.0 / math.sqrt(hd)
    q0, k0 = (qr, kr) if cfg.route_rot else (qu, ku)
    own_s, apos_s, avalid_s = lax.stop_gradient(own), lax.stop_gradient(apos), lax.stop_gradient(avalid)
    ptr_on = bool(getattr(cfg, "ptr_copy", False))

    # --- ланки якорів (перші L слів спану): ключі (B,H,A·L,hd), дійсність (B,A·L)
    kl, lval, lp_eff = _links(k0, own_s, apos_s, avalid_s, L)
    kl = kl.reshape(B, H, A * L, hd)
    lbias = jnp.where(lval, 0.0, NEG).astype(F32)                               # (B,A,L)
    lp_ok = _rope_ptr_prep(lval, lp_eff, ptr_ban, B, A, L) if ptr_on else None
    nx = _route_nxt(next_anchor(apos_s, avalid_s, T), apos_s, cfg)              # (B,A): з якого запиту якір відкритий
    doc_a = None if docs is None else jnp.take_along_axis(docs, apos_s, axis=1)  # (B,A) документ якоря
    # --- слово → рядок таблиці зсувів: свій якір, якщо слово в межах span_cap від нього; інакше рядок A (−inf)
    a_of = jnp.clip(own_s, 0, A - 1)
    off = jnp.arange(T, dtype=jnp.int32)[None] - jnp.take_along_axis(apos_s, a_of, axis=1)
    key_ok = (own_s >= 0) & (own_s < A) & (off >= 0) & (off < cfg.span_cap) & jnp.take_along_axis(avalid_s, a_of, axis=1)
    own_eff = jnp.where(key_ok, a_of, A)                                         # (B,T)

    QBc = int(getattr(cfg, "v4_qb", 0) or QB)
    NQ = (T + QBc - 1) // QBc if T > QBc else 1
    qb_sz = QBc if T > QBc else T
    T_pad = NQ * qb_sz
    padq = lambda t: jnp.moveaxis(jnp.pad(t, ((0, 0), (0, 0), (0, T_pad - T), (0, 0))).reshape(B, H, NQ, qb_sz, hd), 2, 0)
    tk = jnp.arange(T, dtype=jnp.int32)
    vf = v.astype(jnp.bfloat16) if PV_BF16 else v.astype(F32)

    def blk(elem, Tk=T):
        """Tk — скільки перших слів рядка можуть бути ключами цього блока запитів (причинність: ключ j ≤ запит i).
        Tk = T — усі (для циклу з однаковими формами); v4_prefix — лише (n+1)·Q перших (менше пам'яті й множень)."""
        n, qb, q0b = elem
        kr_, vf_, own_eff_, tk_ = kr[:, :, :Tk], vf[:, :, :Tk], own_eff[:, :Tk], tk[:Tk]
        qi = n * qb_sz + jnp.arange(qb_sz, dtype=jnp.int32)                     # (Q,)
        # 1) точний пошук: оцінка кожного якоря = max по його ланках
        s = jnp.einsum("bhmd,bhnd->bhmn", q0b, kl, preferred_element_type=F32,
                       precision=lax.Precision.HIGHEST) * sc                    # (B,H,Q,A·L)
        s_a = jnp.max(s.reshape(B, H, qb_sz, A, L) + lbias[:, None, None], axis=-1)   # (B,H,Q,A)
        ok = avalid_s[:, None, :] & (nx[:, None, :] <= qi[None, :, None])       # (B,Q,A)
        s_a = jnp.where(ok[:, None], s_a, NEG)
        cur = lax.stop_gradient(s_a)
        thr = jnp.full(cur.shape[:-1] + (1,), jnp.inf, F32)
        for _ in range(kk):                                                      # K-й найбільший без top_k/sort
            thr = jnp.max(cur, axis=-1, keepdims=True)
            cur = jnp.where(cur >= thr, NEG, cur)
        sel = (s_a >= thr) & (s_a > NEG)                                         # (B,H,Q,A) обрані якорі
        if doc_a is not None:      # як у rope.py: якір з іншого документа відпадає ПІСЛЯ вибору top-K (місце не заміщується)
            dq = jnp.take(docs, jnp.clip(qi, 0, T - 1), axis=1)                  # (B,Q)
            sel = sel & (doc_a[:, None, :] == dq[:, :, None])[:, None]
        sel = lax.stop_gradient(sel)
        # 2) зсув обраних якорів (rgrad: з градієнтом — це й є оцінка пошуку), решта −inf; + рядок A = −inf
        bm = jnp.where(sel, s_a * cfg.rgrad_scale if cfg.rgrad else jnp.zeros_like(s_a), NEG)
        bm = jnp.concatenate([bm, jnp.full((B, H, qb_sz, 1), NEG, F32)], -1)     # (B,H,Q,A+1)
        # 3) у простір слів
        if GATHER == "rows":
            bt = jnp.moveaxis(bm, -1, 1)                                         # (B,A+1,H,Q)
            g = jax.vmap(lambda t, i: t[i])(bt, own_eff_)                        # (B,Tk,H,Q) — збирання рядків
            bias = jnp.moveaxis(g, 1, -1)                                        # (B,H,Q,T)
        else:
            bias = jnp.take_along_axis(bm, jnp.broadcast_to(own_eff_[:, None, None, :], (B, H, qb_sz, Tk)), axis=-1)
        # 4) одна щільна увага зі спільним softmax
        S = jnp.einsum("bhmd,bhtd->bhmt", qb, kr_, preferred_element_type=F32, precision=lax.Precision.HIGHEST) * sc
        win = (tk_[None, :] <= qi[:, None]) & (qi[:, None] - tk_[None, :] < W)   # (Q,Tk)
        far = tk_[None, :] <= qi[:, None] - W
        lg = jnp.where(win[None, None], S, jnp.where(far[None, None], S + bias, NEG))
        qv = (qi < T)
        if getattr(cfg, "pv", "f32") == "ref":
            # сесія 10: як rope_read_v3 (Pallas) головного прогону на TPU — e = exp(lg − max) округлюється до bf16 лише
            # для множення на v (f32-накопичення), нормування — на f32-суму неокруглених e
            mx = jnp.max(lg, axis=-1, keepdims=True)
            e = jnp.exp(lg - mx)
            l = jnp.sum(e, axis=-1, keepdims=True)
            pg_sum = jnp.sum(jnp.where(far[None, None], e, 0.0), axis=-1) / l[..., 0]
            o = jnp.einsum("bhmt,bhtd->bhmd", e.astype(jnp.bfloat16), v[:, :, :Tk].astype(jnp.bfloat16),
                           preferred_element_type=F32) / l
            o = jnp.where(qv[None, None, :, None], o.astype(v.dtype), jnp.zeros((), v.dtype))
            share = lax.stop_gradient(jnp.where(qv[None, None, :], pg_sum, 0.0).sum())
            if not ptr_on:
                return o, share
            p_far_map = e / l
        else:
            p = jax.nn.softmax(lg, axis=-1)
            if not getattr(cfg, "share", True) and not ptr_on:           # діагностика (сесія 12): вартість частки троса
                pg_sum = jnp.zeros(p.shape[:-1], F32)
            else:
                pg_sum = jnp.sum(jnp.where(far[None, None], p, 0.0), axis=-1)        # частка троса (статистика)
            if PV_BF16:
                o = jnp.einsum("bhmt,bhtd->bhmd", p.astype(jnp.bfloat16), vf_, preferred_element_type=F32)
            else:
                o = jnp.einsum("bhmt,bhtd->bhmd", p, vf_, precision=lax.Precision.HIGHEST)
            o = jnp.where(qv[None, None, :, None], o.astype(v.dtype), jnp.zeros((), v.dtype))
            share = lax.stop_gradient(jnp.where(qv[None, None, :], pg_sum, 0.0).sum())
            if not ptr_on:
                return o, share
            p_far_map = p
        fm_c = lax.stop_gradient(jnp.where(qv[None, None, :], pg_sum, F32(0.0)))
        far_c = far[None, None] & (tk_[None, :] > 0)[None, None] & (lg > NEG * 0.5)
        if ptr_ban is not None:
            far_c = far_c & (~ptr_ban[:, None, None, :Tk])
        lg_fc = lax.stop_gradient(jnp.where(far_c, lg, jnp.float32(-1e9)))
        mf_c = jnp.max(lg_fc, axis=-1, keepdims=True)
        jf_c = jnp.max(jnp.where(lg_fc == mf_c, tk_, -1), axis=-1)
        f_ok = mf_c[..., 0] > jnp.float32(-1e8)
        pf_c = lax.stop_gradient(jnp.where(f_ok, jnp.take_along_axis(p_far_map, jnp.clip(jf_c, 0, Tk - 1)[..., None], axis=-1)[..., 0], F32(0.0)))
        jf_c = jnp.where(f_ok, jf_c, 0)
        jr_c, sr_c = _rope_rtr_ptr(s.reshape(B, H, qb_sz, A, L), s_a, sel, apos_s, qi, W, lp_eff, lp_ok)
        return o, share, (fm_c, jf_c, pf_c, jr_c, sr_c)

    if NQ == 1:
        res0 = blk((jnp.int32(0), padq(qr)[0], padq(q0)[0]))
        out = res0[0]
        sh = res0[1]
        ptr_raw = tuple(z[None] for z in res0[2]) if ptr_on else None
    elif getattr(cfg, "v4_prefix", False):
        # розгорнутий цикл: блок n бачить лише перші (n+1)·Q слів — у середньому вдвічі менше оцінок, масок і P·v
        qrb, q0b_ = padq(qr), padq(q0)
        outs, shs, ptrs = [], [], []
        for n in range(NQ):
            res_n = blk((jnp.int32(n), qrb[n], q0b_[n]), Tk=min(T, (n + 1) * qb_sz))
            outs.append(res_n[0])
            shs.append(res_n[1])
            if ptr_on:
                ptrs.append(res_n[2])
        out = jnp.concatenate(outs, axis=2)
        sh = sum(shs[1:], shs[0])
        ptr_raw = tuple(jnp.stack([ptrs[n][k] for n in range(NQ)], axis=0) for k in range(5)) if ptr_on else None
    else:
        res_m = _prims.loop_map(blk, (jnp.arange(NQ, dtype=jnp.int32), padq(qr), padq(q0)))
        o_m, sh_m = res_m[0], res_m[1]
        out = jnp.moveaxis(o_m, 0, 2).reshape(B, H, T_pad, hd)
        sh = sh_m.sum()
        ptr_raw = res_m[2] if ptr_on else None
    out = out[:, :, :T, :]
    share = lax.stop_gradient(sh / float(B * H * T))
    stats = {"rope_overflow": jnp.zeros((), F32), "_route": None}
    if ptr_on:
        unpad = lambda z: jnp.moveaxis(z, 0, 2).reshape(B, H, T_pad)[:, :, :T]
        stats["_ptr"] = tuple(unpad(z) for z in ptr_raw)
    return out, share, stats


# ------------------------------------------------------------------------------------------------ v5 (сесія 12)
# Та сама математика, що v4 (ті самі оцінки, той самий вибір якорів, той самий спільний softmax), менше поелементної
# роботи на тензорах (H, Q, T) — саме вона, а не множення, займає блок троса на trn2:
#   1. масштаб 1/√hd = 2⁻ᵏ (hd = 256 → 1/16) множиться на q ДО множень: множення на степінь двійки точне, тож оцінки
#      q·k·sc ПОБІТОВО ті самі, а проходи «×sc» по (H,Q,A·L) і (H,Q,T) зникають;
#   2. пошук без lbias: недійсна ланка якоря вказує на слово самого якоря (його перша ланка, завжди дійсна для
#      дійсного якоря) — максимум по ланках той самий побітово, а прохід «+lbias» по (H,Q,A·L) зникає; недійсний якір
#      і так закривається маскою ok;
#   3. ключі блока запитів n діляться на три зони: t < c_n = nQ − W + 1 — далекі для ВСІХ запитів блока (зсув свого
#      якоря, межа — у номері рядка таблиці зсувів: рядок A = −inf), t ≥ nQ + Q — майбутні для всіх (теж рядок A),
#      і смуга [c_n, nQ + Q) ширини Q + W − 1, де вікно/далеке/причинність залежать від запиту — лише тут маски.
#      Отже на (H,Q,T) лишається одне додавання S + зсув замість «+зсув, where, where»;
#   4. частка троса = (Σ далеких e)/l з уже порахованих сум softmax (сума далекої зони + мала смуга) — без окремого
#      проходу where(far, p)·sum по (H,Q,T) (сесія 11: стовбур із часткою 591 мс, «лише h» — 224 мс). Великий тензор
#      має тих самих споживачів, що в v4 без частки: e → (сума, ділення), p → множення на v. v5_nodiv=True —
#      ще й без ділення ймовірностей: o = (e·v)/l (споживачі e — сума і множення).
# Відмінність від v4 — лише порядок f32-сумування в l і в P·v (як між v3 і v4). Паритет — tests/test_trunk_fast.py.
def _exact_pow2(x):
    m = math.log2(x)
    return abs(m - round(m)) < 1e-12


def _max_last_idx(x):
    """RAM (виправлено): (max, найбільший індекс серед рівних max) по останній осі у f32 БЕЗ reverse і БЕЗ TopK —
    побітово те саме для n ≤ 2²⁴; зливається всередині блока без виносу в sg64, без dma128x1 і без int32 downcast."""
    n = x.shape[-1]
    m = jnp.max(x, axis=-1, keepdims=True)
    idx = jnp.arange(n, dtype=F32)
    k = jnp.max(jnp.where(x == m, idx, F32(-1.0)), axis=-1).astype(jnp.int32)
    return m, k


def _kth_distinct_casc(cur, kk):
    """RTK=6: kk-те найбільше РІЗНЕ значення (з NEG як завершальним значенням) — та сама відповідь, що й цикл
    «t = max cur; cur[cur ≥ t] = NEG» (для порівняння s ≥ thr — тотожно).
    Каскад рівнів top-kk: рівень бере top-kk серед cur < floor (floor — найменше з попереднього рівня), рахує нові
    різні значення; кожен рівень додає ≥ 1 різне, тож ≤ kk рівнів — kk−1 рівнів після першого розгорнуті статично
    (neuronx-cc не підтримує stablehlo.while); рядки, що вже завершились, рівні не змінюють."""
    lead = cur.shape[:-1] + (1,)

    def level(floor, cnt, thr, done):
        c = cur if floor is None else jnp.where(cur < floor, cur, NEG)
        v = lax.top_k(c, kk)[0]
        d = jnp.concatenate([jnp.ones(lead, bool), v[..., 1:] < v[..., :-1]], axis=-1)
        rank = cnt + jnp.cumsum(d.astype(jnp.int32), axis=-1)
        hit = d & (rank == kk)
        hv = jnp.max(jnp.where(hit, v, NEG), axis=-1, keepdims=True)
        last = v[..., kk - 1:kk]
        fin = jnp.any(hit, axis=-1, keepdims=True) | (last == NEG)
        upd = ~done
        thr = jnp.where(upd & fin, hv, thr)          # hit → його значення; NEG досягнуто без hit → NEG (hv = NEG)
        cnt = jnp.where(upd, cnt + jnp.sum(d.astype(jnp.int32), axis=-1, keepdims=True), cnt)
        floor_n = jnp.where(upd, last, floor if floor is not None else last)
        return floor_n, cnt, thr, done | fin

    st = level(None, jnp.zeros(lead, jnp.int32), jnp.full(lead, NEG, F32), jnp.zeros(lead, bool))
    for _ in range(kk - 1):
        st = level(*st)
    return st[2]


def rope_attention_v5(qr, kr, qu, ku, v, own, apos, avalid, cfg, routed=None, qmask=None, docs=None, ptr_ban=None):
    """→ out (B,H,T,hd) у dtype v, share (скаляр), stats — як rope_attention (v4)."""
    assert cfg.route == "exact" and routed is None and qmask is None, "v5: точний пошук, без спільного маршруту/qfrac"
    assert cfg.gather_cap is None or cfg.gather_cap >= cfg.K * cfg.span_cap, "v5 не обрізає зібрані слова"
    B, H, T, hd = qr.shape
    A = apos.shape[1]
    kk = min(cfg.K, A)
    W = cfg.win
    L = min(cfg.links, cfg.span_cap)
    if os.environ.get("RL4", "0") == "1" and L > 4:
        L = 4
    ptr_on = bool(getattr(cfg, "ptr_copy", False))
    ptr_rtr = ptr_on and bool(getattr(cfg, "ptr_rtr", True))
    raw_rh = getattr(cfg, "ptr_heads", ()) or ()
    rh = tuple(int(h) for h in raw_rh if int(h) >= 0)
    slice_rh = bool(ptr_on and rh and max(rh) < H and len(rh) < H)
    Hr = len(rh) if slice_rh else H
    _take_rh = (lambda z: jnp.stack([z[:, h] for h in rh], axis=1)) if slice_rh else (lambda z: z)
    sc = 1.0 / math.sqrt(hd)
    pow2_sc = _exact_pow2(sc)
    scl = (lambda t: t * jnp.asarray(sc, t.dtype)) if pow2_sc else (lambda t: t)
    post = 1.0 if pow2_sc else sc
    k0 = kr if cfg.route_rot else ku
    own_s, apos_s, avalid_s = lax.stop_gradient(own), lax.stop_gradient(apos), lax.stop_gradient(avalid)

    # --- ланки: недійсна → слово самого якоря (дублікат дійсної ланки не змінює максимум)
    lp = apos_s[:, :, None] + jnp.arange(L, dtype=jnp.int32)[None, None, :]
    in_b = lp < T
    lp_c = jnp.clip(lp, 0, T - 1)
    own_lp = jnp.take_along_axis(own_s, lp_c.reshape(B, A * L), axis=1).reshape(B, A, L)
    lval = in_b & avalid_s[:, :, None] & (own_lp == jnp.arange(A, dtype=jnp.int32)[None, :, None])
    lp_eff = jnp.where(lval, lp_c, jnp.clip(apos_s, 0, T - 1)[:, :, None])
    # Збираємо kl одразу у порядку (B, H, L, A, hd) без 160 MiB транспозиції (lp_l — крихітний int32)
    _rmx2 = ptr_on and os.environ.get("RMX2", "0") == "1"
    if _rmx2:
        # RMX2: ланки збираються одразу в порядку (L, A) (переставлено лише крихітний int32 lp) → s має форму (…,L,A) і
        # max по L — поелементний max суцільних шматків (L — старша вісь), без редукції по молодшій осі
        lp_g = jnp.moveaxis(lp_eff, 2, 1)                                         # (B,L,A)
    else:
        lp_g = lp_eff
    if ptr_on:   # ptr_copy: одне множення на всі A·L ланки (без 8-крокового циклу по L; trn2 sched −49M тактів)
        if os.environ.get('RKT', '0') == '1':
            # RKT: той самий збір рядків k0[b, :, lp, :] одним gather з 1-D індексом на батч (без індексних масивів
            # повного розміру H·A·L·hd, як у take_along_axis); індекси вже в межах [0, T) — побітово ті самі значення
            kl = jax.vmap(lambda kx, ix: jnp.take(kx, ix, axis=1, mode="clip"))(k0, lp_g.reshape(B, A * L))
        else:
            kl = jnp.take_along_axis(k0, lp_g.reshape(B, 1, A * L, 1), axis=2)  # (B,H,A·L,hd)
        kl_l = None
    else:
        lp_l = jnp.moveaxis(lp_eff, 2, 1)                                         # (B,L,A)
        kl_l = jnp.take_along_axis(k0, lp_l.reshape(B, 1, L * A, 1), axis=2).reshape(B, H, L, A, hd)
    k0_rh = _take_rh(k0) if ptr_rtr else None
    nx = _route_nxt(next_anchor(apos_s, avalid_s, T), apos_s, cfg)
    doc_a = None if docs is None else jnp.take_along_axis(docs, apos_s, axis=1)
    a_of = jnp.clip(own_s, 0, A - 1)
    off = jnp.arange(T, dtype=jnp.int32)[None] - jnp.take_along_axis(apos_s, a_of, axis=1)
    key_ok = (own_s >= 0) & (own_s < A) & (off >= 0) & (off < cfg.span_cap) & jnp.take_along_axis(avalid_s, a_of, axis=1)
    own_eff = jnp.where(key_ok, a_of, A)                                           # (B,T)
    lp_ok = _rope_ptr_prep(lval, lp_eff, ptr_ban, B, A, L) if ptr_rtr else None

    QBc = int(getattr(cfg, "v4_qb", 0) or QB)
    if (os.environ.get("RHYP", "0") == "1" and os.environ.get("RNR", "0") == "1"
            and os.environ.get("RRT", "0") == "1"
            and QBc == 1024 and T >= 2048 and T % 2048 == 0):
        QBc = 2048
    NQ = (T + QBc - 1) // QBc if T > QBc else 1
    Q = QBc if T > QBc else T
    T_pad = NQ * Q
    WB = Q + W - 1                                                                 # ширина смуги
    padq = lambda t: jnp.moveaxis(jnp.pad(t, ((0, 0), (0, 0), (0, T_pad - T), (0, 0))).reshape(B, H, NQ, Q, hd), 2, 0)
    # RT4=1 (з RNR=1): компактна точна top-K (K=4, A=2048 без зменшення якорів!) маршрутизація + єдине ядро
    # Flash-RoPE Read вперед/назад без 671 МБ bm/dbm і без nc_n_gather GPSIMD. Без RT4=1 — 0 рядків, побітово як було.
    if os.environ.get("RT4", "0") == "1" and os.environ.get("RNR", "0") == "1" and _rmx2 and post == 1.0 and T_pad == T:
        from . import trunk_nki as _tr_nki
        q0_raw = qr if cfg.route_rot else qu
        if _tr_nki.rope_top4_eligible(qr, kr, v, kl, A, W, L, kk, ptr_on, ptr_rtr, rh, getattr(cfg, "pv", "f32")):
            nx_f32 = jnp.where(avalid_s[0], nx[0].astype(F32), F32(1e9))[None, :]
            doc_a_i32 = doc_a[0].astype(jnp.int32) if doc_a is not None else jnp.zeros((A,), jnp.int32)
            docs_i32 = docs[0].astype(jnp.int32) if doc_a is not None else jnp.zeros((T,), jnp.int32)
            top_a_f32, top_s_f32 = _tr_nki.rope_route_top4_nki(
                q0_raw, kl, nx_f32, doc_a_i32, docs_i32,
                A, L, kk, bool(cfg.rgrad), float(cfg.rgrad_scale), doc_a is not None, float(sc),
            )
            own_eff_f32 = own_eff[0].astype(F32)[None, :]
            ok_f = jnp.arange(T, dtype=jnp.int32) > 0
            if ptr_ban is not None:
                ok_f = ok_f & (~ptr_ban[0])
            ok_far_f32 = ok_f.astype(F32)[None, :]
            out, fm_sum, j_far, p_far = _tr_nki.rope_read_top4_nki(
                qr, kr, v, top_a_f32, top_s_f32, own_eff_f32, ok_far_f32, W, kk, rh, float(sc),
            )
            share = fm_sum / float(B * H * T)
            stats = {"rope_overflow": jnp.zeros((), F32), "_route": None, "_ptr": (j_far, p_far)}
            return out, lax.stop_gradient(share), stats
    # RNR=1: LNC=2 поблокове f32 Flash-RoPE Read NKI-ядро (крок 1 маршрутизації — та сама точна XLA-формула по блоках,
    # кроки 2–4 — один каузальний прохід у SBUF із nisa.nc_n_gather на 1 блок Q: bm_blk ≈ 84 МБ звільняється одразу після
    # блока без bm_all 671 МБ і без копії bm_pad 839 МБ, нуль HBM-трафіку оцінок/e_f і нуль FP32-dot downcast)
    if os.environ.get("RNR", "0") == "1" and post == 1.0 and T_pad == T:
        from . import trunk_nki as _tr_nki
        q0_raw = qr if cfg.route_rot else qu
        if _tr_nki.rope_read_v5_eligible(qr, kr, v, A, W, ptr_on, ptr_rtr, rh, getattr(cfg, "pv", "f32"), own=own_s, Q=Q):
            use_nki_route = (
                os.environ.get("RRT", "0") == "1"
                and _rmx2
                and _tr_nki.rope_route_v5_eligible(q0_raw, kl, Q, A, L, kk)
            )
            qrb_r = padq(qr)
            q0bb_r = padq(q0_raw if use_nki_route else scl(q0_raw))
            a_base_all, own_rel_all, ok_far_all = _tr_nki.rope_read_v5_prep(own_s, own_eff, ptr_ban, A, T)
            if use_nki_route:
                nx_f32 = jnp.where(avalid_s[0], nx[0].astype(F32), F32(1e9))[None, :]
                doc_a_f32 = (doc_a[0].astype(F32)[None, :] if doc_a is not None else jnp.zeros((1, A), F32))
                docs_f32 = (docs[0].astype(F32) if doc_a is not None else None)
            def _route_blk(ni, q0b):
                if use_nki_route:
                    A_eff = min(A, Q) if (os.environ.get("RCP", "0") == "1" and ni == 0) else A
                    dq_f32 = (docs_f32[ni * Q:(ni + 1) * Q, None] if docs_f32 is not None else jnp.zeros((Q, 1), F32))
                    return _tr_nki.rope_route_v5_blk_nki(
                        q0b, kl, nx_f32, doc_a_f32, dq_f32,
                        A, A_eff, L, kk, ni * Q, bool(cfg.rgrad), float(cfg.rgrad_scale), doc_a is not None, float(sc),
                    )
                qi = ni * Q + jnp.arange(Q, dtype=jnp.int32)
                A_l = min(A, Q) if (os.environ.get("RCP", "0") == "1" and ni == 0) else A
                if _rmx2:
                    kl_n = kl if A_l == A else kl.reshape(B, H, L, A, -1)[:, :, :, :A_l].reshape(B, H, L * A_l, -1)
                else:
                    kl_n = kl if A_l == A else kl[:, :, :A_l * L]
                s = jnp.einsum("bhmd,bhnd->bhmn", q0b, kl_n, preferred_element_type=F32, precision=lax.Precision.HIGHEST)
                if _rmx2:
                    s_a = jnp.max(s.reshape(B, H, Q, L, A_l), axis=3)
                else:
                    s_a = jnp.max(s.reshape(B, H, Q, A_l, L), axis=-1)
                if A_l < A:
                    s_a = jnp.concatenate([s_a, jnp.full((B, H, Q, A - A_l), NEG, F32)], axis=-1)
                ok = avalid_s[:, None, :] & (nx[:, None, :] <= qi[None, :, None])
                s_a = jnp.where(ok[:, None], s_a, NEG)
                cur = lax.stop_gradient(s_a)
                thr = jnp.full(cur.shape[:-1] + (1,), jnp.inf, F32)
                for _ in range(kk):
                    thr = jnp.max(cur, axis=-1, keepdims=True)
                    cur = jnp.where(cur >= thr, NEG, cur)
                sel = (s_a >= thr) & (s_a > NEG)
                if doc_a is not None:
                    dq = jnp.take(docs, jnp.clip(qi, 0, T - 1), axis=1)
                    sel = sel & (doc_a[:, None, :] == dq[:, :, None])[:, None]
                sel = lax.stop_gradient(sel)
                return jnp.where(sel, s_a * cfg.rgrad_scale if cfg.rgrad else jnp.zeros_like(s_a), F32(-1e20))[0]
            outs_n, fm_sums, jf_n, pf_n = [], [], [], []
            fms_prev = None
            dummy_bm = jnp.zeros((1,), F32)
            for ni in range(NQ):
                has_far_blk = (ni + 1) * Q > W
                if has_far_blk:
                    q0b_i = q0bb_r[ni]
                    qrb_i = qrb_r[ni]
                    if fms_prev is not None:
                        # Нульова скалярна залежність (fms_prev >= 0 завжди → +0.0 точно): звільняє bm_blk (83.9 МБ)
                        # до старту блоку ni і не дає SplitFinder зливати всі NQ NKI-викликів в один гігантський підграф.
                        z_dep = lax.stop_gradient(jnp.where(fms_prev < F32(-1.0), F32(1.0), F32(0.0))).astype(q0b_i.dtype)
                        q0b_i = q0b_i + z_dep
                    bm_blk = _route_blk(ni, q0b_i)                                 # (H, Q, A) f32 — живе лише 1 блок!
                else:
                    # Для запитів q < W жоден ключ не є далеким → пропускаємо маршрутизацію (0% втрати)!
                    qrb_i = qrb_r[ni]
                    if fms_prev is not None:
                        z_dep = lax.stop_gradient(jnp.where(fms_prev < F32(-1.0), F32(1.0), F32(0.0))).astype(qrb_i.dtype)
                        qrb_i = qrb_i + z_dep
                    bm_blk = dummy_bm
                o_i, fms_i, j_i, p_i = _tr_nki.rope_read_v5_blk_nki(
                    qrb_i, kr, v, bm_blk,
                    a_base_all, own_rel_all, ok_far_all,
                    own_eff, ni * Q, A, W, rh, float(sc),
                )
                fms_prev = fms_i
                outs_n.append(o_i)
                fm_sums.append(fms_i)
                jf_n.append(j_i)
                pf_n.append(p_i)
            out = jnp.concatenate(outs_n, axis=2)
            share = sum(fm_sums[1:], fm_sums[0]) / float(B * H * T)
            ptr_out = (jnp.concatenate(jf_n, axis=2), jnp.concatenate(pf_n, axis=2))
            stats = {"rope_overflow": jnp.zeros((), F32), "_route": None, "_ptr": ptr_out}
            return out, lax.stop_gradient(share), stats
    qr_s = scl(qr)
    q0_s = qr_s if cfg.route_rot else scl(qu)
    tk = jnp.arange(T, dtype=jnp.int32)
    ref = getattr(cfg, "pv", "f32") == "ref"
    vf = v.astype(F32)
    # смуга: ключі t = nQ − W + 1 + j, j < WB → у доповнених масивах початок nQ (спереду W−1, ззаду T_pad−T)
    padk = lambda t: jnp.pad(t, ((0, 0), (0, 0), (W - 1, T_pad - T), (0, 0)))
    kr_p, v_p = padk(kr), padk(v if ref else vf)
    own_p = jnp.pad(own_eff, ((0, 0), (W - 1, T_pad - T)), constant_values=A)
    ban_p = jnp.pad(ptr_ban, ((0, 0), (W - 1, T_pad - T)), constant_values=True) if (ptr_on and ptr_ban is not None) else None
    ii = jnp.arange(Q, dtype=jnp.int32)[:, None]
    jj = jnp.arange(WB, dtype=jnp.int32)[None, :]
    win_b0 = (jj >= ii) & (jj <= ii + W - 1)                                       # (Q,WB) вікно (без меж рядка; без 2-D u8-констант)
    far_b = jj < ii                                                                # (Q,WB) далекі в смузі
    rows = lambda tab, idx: jnp.moveaxis(jax.vmap((lambda t, i: jnp.take(t, i, axis=0, mode='clip')) if os.environ.get('RIX', '0') == '1' else (lambda t, i: t[i]))(tab, idx), 1, -1)   # (B,A+1,H,Q)[(B,n)] → (B,H,Q,n)

    def mm(eq, a, b):
        if ref:
            return jnp.einsum(eq, a.astype(jnp.bfloat16), b.astype(jnp.bfloat16), preferred_element_type=F32)
        return jnp.einsum(eq, a, b, precision=lax.Precision.HIGHEST)

    def blk(elem, Tf=T):
        """Tf — скільки перших ключів може бути в далекій зоні блоків цього проходу (статично; далекі ключі t < c_n ≤
        (n_max−1)·Q для останнього блока групи n_max−1). Ключі ≥ Tf у далекій зоні завжди −inf — їх не рахуємо."""
        n, qb, q0b = elem
        qi = n * Q + jnp.arange(Q, dtype=jnp.int32)
        # 1) точний пошук (оцінки ланок циклом по L — побітово як max по A·L, без 640 MiB буфера s і без транспозиції kl)
        c_n = n * Q - W + 1
        if ptr_on:
            A_l = A
            if os.environ.get('RCP', '0') == '1' and Tf == 0:
                # RCP (лише блок 0, Tf=0 ⇔ n=0): дійсні якорі — суцільний префікс зі строго зростаючими позиціями
                # (anchors_from_surprise: key = (~keep)·T + pos), тож apos[a+1] ≥ a+1; ok = avalid & nx ≤ qi < Q
                # можливий лише для a ≤ Q−2 — решта якорів однаково стає NEG нижче (побітово те саме)
                A_l = min(A, Q)
            if _rmx2:
                kl_n = kl if A_l == A else kl.reshape(B, H, L, A, -1)[:, :, :, :A_l].reshape(B, H, L * A_l, -1)
            else:
                kl_n = kl if A_l == A else kl[:, :, :A_l * L]
            s = jnp.einsum("bhmd,bhnd->bhmn", q0b, kl_n, preferred_element_type=F32, precision=lax.Precision.HIGHEST)
            if post != 1.0:
                s = s * post
            if _rmx2:
                s_a = jnp.max(s.reshape(B, H, Q, L, A_l), axis=3)                           # (B,H,Q,A): max по старшій осі L
            else:
                s_a = jnp.max(s.reshape(B, H, Q, A_l, L), axis=-1)                          # (B,H,Q,A)
            if A_l < A:
                s_a = jnp.concatenate([s_a, jnp.full((B, H, Q, A - A_l), NEG, F32)], axis=-1)
        elif L > 1:
            def _lstep(l, acc):
                kl_i = lax.dynamic_slice_in_dim(kl_l, l, 1, axis=2)[:, :, 0]
                sl = jnp.einsum("bhmd,bhad->bhma", q0b, kl_i, preferred_element_type=F32, precision=lax.Precision.HIGHEST)
                if post != 1.0:
                    sl = sl * post
                return jnp.maximum(acc, sl)
            s_a = lax.fori_loop(0, L, _lstep, jnp.full((B, H, Q, A), NEG, F32))
        else:
            s_a = jnp.einsum("bhmd,bhad->bhma", q0b, kl_l[:, :, 0], preferred_element_type=F32, precision=lax.Precision.HIGHEST)
            if post != 1.0:
                s_a = s_a * post
        ok = avalid_s[:, None, :] & (nx[:, None, :] <= qi[None, :, None])
        s_a = jnp.where(ok[:, None], s_a, NEG)
        cur = lax.stop_gradient(s_a)
        thr = jnp.full(cur.shape[:-1] + (1,), jnp.inf, F32)
        if ptr_on and os.environ.get('RTK', '0') == '6' and kk <= cur.shape[-1]:
            thr = _kth_distinct_casc(cur, kk)
        else:
            for _ in range(kk):
                thr = jnp.max(cur, axis=-1, keepdims=True)
                cur = jnp.where(cur >= thr, NEG, cur)
        sel = (s_a >= thr) & (s_a > NEG)
        if doc_a is not None:
            dq = jnp.take(docs, jnp.clip(qi, 0, T - 1), axis=1)
            sel = sel & (doc_a[:, None, :] == dq[:, :, None])[:, None]
        sel = lax.stop_gradient(sel)
        if ptr_rtr:
            # Витяг роутер-вказівника лише по Hr головах без матеріалізації s (B,H,Q,A,L).
            j_rtr, s_rtr = _rope_rtr_ptr_fast(_take_rh(q0b), k0_rh, post, _take_rh(s_a), _take_rh(sel), apos_s, qi, W, lp_eff, lp_ok)
        bm = jnp.where(sel, s_a * cfg.rgrad_scale if cfg.rgrad else jnp.zeros_like(s_a), NEG)
        bt = jnp.moveaxis(jnp.concatenate([bm, jnp.full((B, H, Q, 1), NEG, F32)], -1), -1, 1)   # (B,A+1,H,Q)
        # 2) далека зона: t < c_n — зсув свого якоря; t ≥ c_n — рядок A (−inf); жодної маски (Q,T)
        if Tf > 0:
            own_far = jnp.where(tk[None, :Tf] < c_n, own_eff[:, :Tf], A)
            S = jnp.einsum("bhmd,bhtd->bhmt", qb, kr[:, :, :Tf], preferred_element_type=F32, precision=lax.Precision.HIGHEST)
            if post != 1.0:
                S = S * post
            lg_f = S + rows(bt, own_far)                                           # (B,H,Q,Tf)
        # 3) смуга [c_n, nQ+Q): вікно — S, далекі — S + зсув, майбутні/поза рядком — −inf
        kb = lax.dynamic_slice_in_dim(kr_p, n * Q, WB, axis=2)
        vb = lax.dynamic_slice_in_dim(v_p, n * Q, WB, axis=2)
        ob = lax.dynamic_slice_in_dim(own_p, n * Q, WB, axis=1)
        Sb = jnp.einsum("bhmd,bhjd->bhmj", qb, kb, preferred_element_type=F32, precision=lax.Precision.HIGHEST)
        if post != 1.0:
            Sb = Sb * post
        tj = c_n + jnp.arange(WB, dtype=jnp.int32)
        win_b = win_b0 & ((tj >= 0) & (tj < T))[None, :]
        lg_b = jnp.where(win_b[None, None], Sb, jnp.where(far_b[None, None], Sb + rows(bt, ob), NEG))
        # 4) спільний softmax (далека зона + смуга)
        mx = _rmax(lg_b)
        if Tf > 0:
            mx = jnp.maximum(_rmax(lg_f), mx)
        mx = lax.stop_gradient(mx)
        e_b = jnp.exp(lg_b - mx)
        s_b = _rsum(e_b)
        if Tf > 0:
            e_f = jnp.exp(lg_f - mx)
            s_f = _rsum(e_f)
        else:
            s_f = jnp.zeros_like(s_b)
        l = s_f + s_b
        fsum_b = None
        if _RSM():
            # RSM: PE-сума далекої частини смуги рахується тут і утримується в блоці нульовим бар'єром (fsum_b ≥ 0 →
            # +0.0 точно); інакше SplitFinder виносить цей dot (лише для статистики share/fm_out) у фінальний sg разом
            # з e_b усіх блоків → 8 підграфів, DMA ×6
            fsum_b = _rsum(jnp.where(far_b[None, None], e_b, 0.0))
            l = l + lax.stop_gradient(jnp.where(fsum_b < F32(-1.0), F32(1.0), F32(0.0)).sum())
        if ptr_on:
            # Ранній витяг максимумів e_b/e_f ДО ділення й P·V: не дає SplitFinder винести e_f (280 MiB/блок) у фінальний sg
            eb_p = _take_rh(e_b)
            fb_ok = far_b[None, None, :, :] & (tj > 0)[None, None, None, :] & (tj < T)[None, None, None, :]
            if ban_p is not None:
                ban_b = lax.dynamic_slice_in_dim(ban_p, n * Q, WB, axis=1)
                fb_ok = fb_ok & (~ban_b[:, None, None, :])
            eb_c = lax.stop_gradient(jnp.where(fb_ok, eb_p, F32(0.0)))
            if os.environ.get('RAM', '0') == '1':
                m_fb, k_fb = _max_last_idx(eb_c)
            else:
                m_fb = jnp.max(eb_c, axis=-1, keepdims=True)
                k_fb = jnp.max(jnp.where(eb_c == m_fb, jnp.arange(WB, dtype=jnp.int32), -1), axis=-1)
            j_fb = jnp.clip(c_n + k_fb, 0, T - 1)
            m_fb0 = m_fb[..., 0]
            if Tf > 0:
                ef_p = _take_rh(e_f)
                ff_ok = (tk[None, :Tf] > 0) & (tk[None, :Tf] < c_n)
                if ptr_ban is not None:
                    ff_ok = ff_ok & (~ptr_ban[:, :Tf])
                ef_c = lax.stop_gradient(jnp.where(ff_ok[:, None, None, :], ef_p, F32(0.0)))
                if os.environ.get('RAM', '0') == '1':
                    m_ff, k_ff = _max_last_idx(ef_c)
                else:
                    m_ff = jnp.max(ef_c, axis=-1, keepdims=True)
                    k_ff = jnp.max(jnp.where(ef_c == m_ff, tk[:Tf], -1), axis=-1)
                m_ff0 = m_ff[..., 0]
                use_ff = m_ff0 >= m_fb0
                mf_best = jnp.where(use_ff, m_ff0, m_fb0)
                j_far = jnp.where(use_ff, k_ff, j_fb)
            else:
                mf_best, j_far = m_fb0, j_fb
            # Нульовий бар'єр порядку (mf_best >= 0, j_far >= 0 завжди → +0.0 точно): утримує редукцію e_f всередині блока
            l = l + lax.stop_gradient(jnp.where((mf_best < F32(-1.0)) | (j_far < -2), F32(1.0), F32(0.0)).sum())
        vfar = (v if ref else vf)[:, :, :Tf]
        if ref or getattr(cfg, "v5_nodiv", False) or (ptr_on and os.environ.get('NDR', '0') == '1'):
            # без проходу ділення по (H,Q,T); "ref" — так рахували ядра TPU головного прогону (bf16(e)·v / l)
            o = mm("bhmj,bhjd->bhmd", e_b, vb)
            if Tf > 0:
                o = mm("bhmt,bhtd->bhmd", e_f, vfar) + o
            o = o / l[..., None]
        else:
            # як softmax у v4: e → (сума, ділення), p → множення (та сама будова споживачів великого тензора)
            li = l[..., None]
            o = mm("bhmj,bhjd->bhmd", e_b / li, vb)
            if Tf > 0:
                o = mm("bhmt,bhtd->bhmd", e_f / li, vfar) + o
        qv = qi < T
        o = jnp.where(qv[None, None, :, None], o.astype(v.dtype), jnp.zeros((), v.dtype))
        far_m = (s_f + (fsum_b if fsum_b is not None else _rsum(jnp.where(far_b[None, None], e_b, 0.0)))) / l
        share = lax.stop_gradient(jnp.where(qv[None, None, :], far_m, 0.0).sum())
        if not ptr_on:
            return o, share
        l_p = _take_rh(l)
        far_valid = mf_best > F32(0.0)
        p_far = lax.stop_gradient(jnp.where(far_valid, mf_best / l_p, F32(0.0)))
        j_far = jnp.where(far_valid, j_far, 0)
        if not ptr_rtr:
            return o, share, (j_far, p_far)
        fm_out = lax.stop_gradient(jnp.where(qv[None, None, :], _take_rh(far_m), F32(0.0)))
        return o, share, (fm_out, j_far, p_far, j_rtr, s_rtr)

    if NQ == 1:
        res0 = blk((jnp.int32(0), padq(qr_s)[0], padq(q0_s)[0]), Tf=0)       # усі ключі — у смузі
        out = res0[0]
        sh = res0[1]
        ptr_raw = tuple(z[None] for z in res0[2]) if ptr_on else None
    else:
        # групи блоків запитів: при NQ ≥ 4 і v5_groups == 1 розбиваємо на G=4 групи по 2 блоки (Tf = (n1-1)·Q > 0 —
        # побітово як G=1, −43% роботи далекої зони; loop_map тримає e_f локальним у циклі без злиття у фінальний sg)
        g_cfg = int(getattr(cfg, "v5_groups", 1) or 1)
        G = max(1, min(g_cfg if g_cfg > 1 else (min(NQ // 2, 4) if NQ >= 4 else 1), NQ))
        bounds = [round(NQ * g / G) for g in range(G + 1)]
        qrb, q0bb = padq(qr_s), padq(q0_s)
        outs, shs, ptrs = [], [], []
        for g in range(G):
            n0, n1 = bounds[g], bounds[g + 1]
            Tf = min(T, (n1 - 1) * Q)
            if n1 - n0 <= 2:
                o_g, sh_g, p_g = [], [], []
                for ni in range(n0, n1):
                    # Точний префікс блока ni: ключі ≥ ni·Q завжди ≥ c_n (у далекій зоні −inf); при ni=0 і ptr_on — Tf=0
                    Tf_i = min(T, ni * Q) if (ni > 0 or ptr_on) else Tf
                    r_n = blk(((ni if _RNC() else jnp.int32(ni)), qrb[ni], q0bb[ni]), Tf_i)
                    o_g.append(r_n[0])
                    sh_g.append(r_n[1])
                    if ptr_on:
                        p_g.append(r_n[2])
                outs.append(jnp.stack(o_g, 0))
                shs.append(sum(sh_g[1:], sh_g[0]))
                if ptr_on:
                    ptrs.append(tuple(jnp.stack([p_g[i][k] for i in range(len(p_g))], 0) for k in range(len(p_g[0]))))
            else:
                fn = lambda e, Tf=Tf: blk(e, Tf)
                res_m = _prims.loop_map(fn, (jnp.arange(n0, n1, dtype=jnp.int32), qrb[n0:n1], q0bb[n0:n1]))
                outs.append(res_m[0])
                shs.append(res_m[1].sum())
                if ptr_on:
                    ptrs.append(res_m[2])
        o_m = outs[0] if G == 1 else jnp.concatenate(outs, 0)
        out = jnp.moveaxis(o_m, 0, 2).reshape(B, H, T_pad, hd)
        sh = sum(shs[1:], shs[0])
        ptr_raw = (ptrs[0] if G == 1 else tuple(jnp.concatenate([ptrs[g][k] for g in range(G)], 0) for k in range(len(ptrs[0])))) if ptr_on else None
    out = out[:, :, :T, :]
    share = lax.stop_gradient(sh / float(B * H * T))
    stats = {"rope_overflow": jnp.zeros((), F32), "_route": None}
    if ptr_on:
        unpad = lambda z: jnp.moveaxis(z, 0, 2).reshape(B, Hr, T_pad)[:, :, :T]
        stats["_ptr"] = tuple(unpad(z) for z in ptr_raw)
    return out, share, stats
