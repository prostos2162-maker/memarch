"""Рефлекс впізнавання INDUCT=lock: «ключі й замки» на 1/2/3 слова (full2.py _induct_raw/_induct/forward).
induct_raw — на хості в numpy (CPU_PREP, ключі int64), решта — чисті jnp-функції."""
import os

import numpy as np
from . import prims as _prims
import jax
import jax.numpy as jnp

F32 = jnp.float32


def lock_bucket(counts, V):
    """Кошик рідкісності слова: clip(floor(log10(cnt+1)), 0, 6), cnt доповнено нулями до V."""
    cnt = np.asarray(counts).astype(np.int64)[:V]
    cnt = np.pad(cnt, (0, V - len(cnt)))
    return np.clip(np.floor(np.log10(cnt + 1)), 0, 6).astype(np.int64)


def induct_raw(x, V, bucket):
    """Хостова підготовка (numpy, без градієнта). x (B,T) int → cand (B,T,3), on (B,T,3) bool, bk (B,T), src (B,T,3).
    Для кожного ключа (слово / пара / трійка) — остання попередня поява; кандидат — слово після неї.
    Діє лише найдовший замок."""
    x = np.asarray(x).astype(np.int64)
    B, T = x.shape
    prev = np.concatenate([np.full((B, 1), V, np.int64), x[:, :-1]], 1)
    prev2 = np.concatenate([np.full((B, 2), V, np.int64), x[:, :-2]], 1)
    keys = (x, prev * (V + 1) + x, (prev2 * (V + 1) + prev) * (V + 1) + x)
    rows = np.arange(B)[:, None]
    cands, ons, srcs = [], [], []
    for key in keys:
        order = np.argsort(key, axis=1, kind="stable")    # однакові ключі — за позицією
        ks = np.take_along_axis(key, order, 1)
        ps = order
        same = np.concatenate([np.zeros((B, 1), bool), ks[:, 1:] == ks[:, :-1]], 1)
        lastp = np.concatenate([np.full((B, 1), -1, np.int64), ps[:, :-1]], 1)
        last = np.full((B, T), -1, np.int64)
        last[rows, ps] = np.where(same, lastp, -1)
        ok = last >= 0
        src = np.minimum(last + 1, T - 1)
        cand = np.take_along_axis(x, src, 1)
        cands.append(np.where(ok, cand, 0)); srcs.append(np.where(ok, src, 0)); ons.append(ok)
    for k in range(len(ons) - 1):                         # лише найдовший замок, що спрацював
        ons[k] = ons[k] & ~np.stack(ons[k + 1:], 0).any(0)
    bk = np.asarray(bucket)[np.minimum(x, len(bucket) - 1)]
    return np.stack(cands, -1), np.stack(ons, -1), bk, np.stack(srcs, -1)


def _sig(z):
    """sigmoid як torch на bf16: рахунок у fp32, одне округлення до dtype входу."""
    return jax.nn.sigmoid(z.astype(F32)).astype(z.dtype)


def induct_val(on, bk, lock_w):
    """Довіра замка: on·lock_w[k, bk] (fp32). lock_w заморожена (у consts) — використовується лише val≠0 і статистика."""
    lw = jax.lax.stop_gradient(lock_w).astype(F32)
    return on.astype(F32) * jnp.stack([lw[k][bk] for k in range(on.shape[-1])], -1)


def induct_in(h, val, src, ind_in_g, one_gather=False):
    """INDUCT_IN + INDUCT_POS у формі вибірки: h + Σ_k [val_k≠0]·σ(g_k)·h[src_k]. h — ще чисте emb(x) (B,T,d).
    Замки взаємовиключні (≤1 ненульовий доданок на рядок), тож уперед побітово як bmm-форма torch;
    градієнт — та сама математика (інший порядок fp32-сумування при розсипанні в h[src])."""
    g = _sig(ind_in_g[:val.shape[-1]])                              # у dtype параметра (bf16 при BF16_ALL)
    wsel = (val != 0).astype(F32) * g.astype(F32)                   # (B,T,k) fp32, як у torch
    if one_gather:
        # RIG: замки взаємовиключні (induct_raw: ons[k] &= ~ons[k+1:].any) → на рядок ≤1 ненульова вага; одна вибірка
        # рядка h[src_k*] замість K. Сума K доданків, де решта — ±0, дорівнює єдиному доданку (і +0 без замка) — побітово.
        nz = wsel != 0
        k_sel = jnp.max(jnp.where(nz, jnp.arange(val.shape[-1], dtype=jnp.int32), -1), axis=-1, keepdims=True)   # (B,T,1)
        anyk = k_sel >= 0
        kc = jnp.maximum(k_sel, 0)
        src_s = jnp.take_along_axis(src, kc, axis=-1)                              # (B,T,1)
        w_s = jnp.take_along_axis(wsel, kc, axis=-1)
        if __import__("os").environ.get("RIR", "0") == "1":
            # RIR: збір рядків h[b, src] (1-D індекс на батч) замість поелементного take_along_axis з індексом (B,T,d);
            # де замка немає (anyk = 0) — результат однаково замінюється нулем нижче; дійсні src у [0, T) — ті самі рядки
            hk = jax.vmap(lambda hb, sb: jnp.take(hb, sb, axis=0, mode="clip"))(h, src_s[..., 0])
        else:
            hk = jnp.take_along_axis(h, src_s, axis=1)                                 # (B,T,d)
        acc = jnp.where(anyk, w_s.astype(h.dtype).astype(F32) * hk.astype(F32), jnp.float32(0.0))
        return h + acc.astype(h.dtype)
    acc = 0.0
    for k in range(val.shape[-1]):
        hk = jnp.take_along_axis(h, src[..., k:k + 1], axis=1)      # (B,T,d)
        acc = acc + wsel[..., k:k + 1].astype(h.dtype).astype(F32) * hk.astype(F32)
    return h + acc.astype(h.dtype)


def _pick2(w, kk, bk):
    """w[kk, bk] (w (K,C), kk/bk (B,T) цілі) без gather: порівняння + сума (ненульовий рівно один доданок → побітово те саме
    значення). 06.12: VJP gather — scatter-add 8192 котангенсів з повторами в K·C комірок; BIRSim після neuronx-cc 2.28
    показав хибний ∂mix_w у модулі jit(tl) (relerr 0.63 проти CPU; той самий граф з матеріалізованими проміжками — точний),
    тож градієнт mix_w на trn2 був неправильний (див. також 27.11 про θ). Тут VJP — маскована сума по (B,T), без scatter."""
    wf = w.astype(F32)
    sk = kk[..., None, None] == jnp.arange(wf.shape[0], dtype=kk.dtype)[:, None]           # (B,T,K,1)
    sc = bk[..., None, None] == jnp.arange(wf.shape[1], dtype=bk.dtype)[None, :]           # (B,T,1,C)
    return jnp.sum(jnp.where(sk & sc, wf, 0.0), axis=(-2, -1))


def induct_mix(cand, on, bk, mix_w):
    """INDUCT_MIX: «легка голова перебиває». c1 (B,T) — кандидат замка, g (B,T) — вага суміші (dtype mix_w)."""
    anyon = on.any(-1)
    kk = _prims.argmax(on.astype(F32), -1)
    c1 = (cand * on).sum(-1)
    g = _sig(_pick2(mix_w, kk, bk).astype(mix_w.dtype)) * anyon.astype(mix_w.dtype)   # 06.12: без scatter у VJP
    mix_g = g.astype(F32).sum() / jnp.maximum(anyon.sum(), 1).astype(F32)
    return c1, g, {"mix_g": jax.lax.stop_gradient(mix_g)}


def mix_nll(logp, c1, g, y):
    """Головна втрата з сумішшю: Σ −log max((1−g)·P(y) + g·[c1=y], 1e-30). logp, c1, g, y — (B,T)."""
    py = jnp.exp(logp.astype(F32))
    p = (1 - g).astype(F32) * py + g.astype(F32) * (c1 == y).astype(F32)
    return -jnp.log(jnp.maximum(p, 1e-30)).sum()


def mix_gate_ctx(on, bk, mix_w, hn, u, on_lock=None, ptr_w=None):
    """--mix_ctx (copy_diag 18.11): вага суміші залежить від стану слова: g = σ(mix_w[k,bk] + hn·u)·[замок].
    u = 0 → те саме, що induct_mix (стала g за довжиною замка й кошиком). hn — вихід norm (B,T,d). argmax — без reduce
    з двома операндами (trn2, prims.argmax: той самий перший індекс при рівних)."""
    anyon = on.any(-1)
    kk = _prims.argmax(on.astype(F32), -1)
    zb = _pick2(mix_w, kk, bk)                     # 06.12: = mix_w[kk, bk] побітово, VJP без scatter (див. _pick2)
    if ptr_w is not None and on_lock is not None:
        # --ptr_gate_learn: кандидат лише від вказівника (замка не було) має свою довіру за кошиком, а не довіру 1-грам-замка
        newp = anyon & (~on_lock.any(-1))
        # 27.11: НЕ ptr_w[bk] — VJP вибірки з 7-вектора за (B,T) індексами є scatter-add 8192 котангенсів з повторами в
        # 7 комірок (єдиний scatter у градієнті θ; u вчиться через einsum). На trn2 θ за ~4.6k кроків не зрушили
        # (|θ|~1e-6 при |∂L/∂θ| у 13× rms ∂L/∂u на CPU). Порівняння + сума: ненульовий рівно один доданок → побітово
        # те саме значення; VJP — сума по (B,T) замаскованих котангенсів, без розсіювання (як fishsplit v2).
        pw = jnp.asarray(ptr_w).astype(F32)
        sel = bk[..., None] == jnp.arange(pw.shape[0], dtype=bk.dtype)
        zb = jnp.where(newp, jnp.sum(jnp.where(sel, pw, 0.0), -1), zb)
    z = zb + jnp.einsum("btd,d->bt", hn.astype(F32), u.astype(F32))
    return jax.nn.sigmoid(z) * anyon.astype(F32)


# ---------------------------------------------------------------- переписування з уваги та троса (ptr_copy)
PTR_BAN = 1      # токени-стоки (\n, ?, EOS), які не обираються як мета переписування
PTR_SKIP = 2     # розділювачі/пробіли/лапки, які пропускаються у пошуку змісту після знайденого місця
PTR_KV = 4       # розділювач ключ→значення (:, —, –), після якого одразу йде значення
PTR_WS = 8       # горизонтальні пробіли (' ', '\t') — 1-грам не несе змісту, можна підмінити різким вказівником
PTR_QMARK = 16   # знаки питання ('?', '? ') — ціль після питання зазвичай є початком питання
PTR_JOINER = 32  # безпробільні з'єднувачі у коді/JSON/шляхах ('.', '->', '::', '._', '_', '/')
PTR_QC = 64      # лапки/двокрапка у JSON/YAML (' "', '"', '":', ':', " '", "'")
PTR_PUNCT = 128  # чиста пунктуація/дужки — не підставляється як скопійований факт і в prev_fallback

PTR2_DOT = 1       # крапка наприкінці речення ('.', '.)', '.\n', ...) для заборони переносу next_heads через речення
PTR2_NL = 2        # токен містить перенос рядка '\n' (або EOS)
PTR2_SENT_STOP = 4 # розділювач речень/клауз ('\n', '.', '!', '?', ';', EOS — без ':'/'—')
PTR2_DIG_S = 8     # перший непробільний символ токена — цифра 0..9 (інваріантно до пробілу)
PTR2_DIG_E = 16    # останній символ токена — цифра 0..9 (для перевірки числа перед '.')
PTR2_LEAD_DOT = 32 # токен довжини >1 починається з '.' (для легкої перевірки адаптації без gather remap)
PTR2_LEAD_UND = 64 # токен довжини >1 починається з '_' (для легкої перевірки адаптації без gather remap)


def _as_tokenizer(tok_or_path):
    if isinstance(tok_or_path, (str, os.PathLike)):
        from tokenizers import Tokenizer
        return Tokenizer.from_file(str(tok_or_path))
    return tok_or_path


def build_ptr_flags(tok_or_path, V, eos=-1):
    """Будує таблицю uint8 (V,) властивостей токенів для витягу змісту та вибору позиції."""
    flags = np.zeros((int(V),), dtype=np.uint8)
    tok = _as_tokenizer(tok_or_path)
    if tok is not None:
        n_v = min(int(V), int(tok.get_vocab_size()))
        for tid in range(n_v):
            s = tok.decode([tid])
            f = 0
            if s == "" or s.strip(" \t\n\r?") == "":
                f |= PTR_BAN
            if s != "" and s.strip(" \t") == "":
                f |= PTR_WS
            if s == "" or s.strip(" \t\n\r:=\"'`—–") == "":
                f |= PTR_SKIP
            if (":" in s or "—" in s or "–" in s) and s.strip(" \t\n\r:=-—–\"'`") == "":
                f |= PTR_KV
            if "?" in s and s.strip(" \t\n\r?.,!;:") == "":
                f |= PTR_QMARK
            if s in (".", "->", "::", "._", "\"", "'", "/", "_") or (s != "" and s.endswith((".", "->", "::", "_", "/"))):
                f |= PTR_JOINER
            if s in (" \"", "\"", "\":", ":", " '", "'", ": "):
                f |= PTR_QC
            if s != "" and s.strip(" \t\n\r.,;:!?()[]{}<>\"'`—–-") == "":
                f |= PTR_PUNCT
            flags[tid] = f
    if 0 <= int(eos) < int(V):
        flags[int(eos)] |= (PTR_BAN | PTR_SKIP)
    return flags


def build_ptr_flags2(tok_or_path, V, eos=-1):
    """Будує допоміжні біти uint8 (V,) для меж речень/переносів рядка та цифр (PTR2_*)."""
    flags2 = np.zeros((int(V),), dtype=np.uint8)
    tok = _as_tokenizer(tok_or_path)
    if tok is not None:
        n_v = min(int(V), int(tok.get_vocab_size()))
        for tid in range(n_v):
            s = tok.decode([tid])
            f = 0
            if s in (".", ".)", ").", "?.", "!.", ".\n"):
                f |= PTR2_DOT
            if "\n" in s:
                f |= PTR2_NL
            if "\n" in s or s.strip() in (".", "!", "?", ";"):
                f |= PTR2_SENT_STOP
            sl = s.lstrip(" ")
            if sl and ("0" <= sl[0] <= "9"):
                f |= PTR2_DIG_S
            if s and ("0" <= s[-1] <= "9"):
                f |= PTR2_DIG_E
            if len(s) > 1 and s[0] == ".":
                f |= PTR2_LEAD_DOT
            if len(s) > 1 and s[0] == "_":
                f |= PTR2_LEAD_UND
            flags2[tid] = f
    if 0 <= int(eos) < int(V):
        flags2[int(eos)] |= (PTR2_NL | PTR2_SENT_STOP)
    return flags2


def build_ptr_remap(tok_or_path, V):
    """Будує компактну таблицю (3, V) int32 + (2,) [dot_id, under_id] для BPE-узгодження пробілу/'_'/' .'."""
    V = int(V)
    ident = np.arange(V, dtype=np.int32)
    remap = np.stack([ident.copy(), ident.copy(), ident.copy()], axis=0)
    ids_du = np.array([-1, -1], dtype=np.int32)
    tok = _as_tokenizer(tok_or_path)
    if tok is not None:
        n_v = min(V, int(tok.get_vocab_size()))
        s2id = {}
        dec = []
        for tid in range(n_v):
            s = tok.decode([tid])
            dec.append(s)
            if s not in s2id:
                s2id[s] = tid
        if "." in s2id:
            ids_du[0] = s2id["."]
        if "_" in s2id:
            ids_du[1] = s2id["_"]
        for tid, s in enumerate(dec):
            if len(s) > 1:
                if s[0] == " " and s[1:] in s2id:
                    remap[0, tid] = s2id[s[1:]]
                if s[0] == "_" and s[1:] in s2id:
                    remap[1, tid] = s2id[s[1:]]
                if s[0] == "." and s[1:] in s2id:
                    remap[2, tid] = s2id[s[1:]]
    return remap, ids_du


def ptr_adapt(cand, cur_tok, remap, is_joiner, dot_id, under_id):
    """Узгоджує BPE-префікс (' ', '_', '.') кандидата зі з'єднувачем у cur_tok."""
    c_i = jnp.clip(cand, 0, remap.shape[1] - 1)
    c_sw = remap[0, c_i]
    c1 = jnp.where(is_joiner & (c_sw != cand), c_sw, cand)
    c_su = remap[1, jnp.clip(c1, 0, remap.shape[1] - 1)]
    c1 = jnp.where(cur_tok == under_id, c_su, c1)
    c_sd = remap[2, jnp.clip(c1, 0, remap.shape[1] - 1)]
    return jnp.where(cur_tok == dot_id, c_sd, c1)


def _first_true_idx(mask, fallback):
    """Перший True уздовж останньої осі (без variadic reduce / sort на trn2)."""
    n = mask.shape[-1]
    idx = jnp.min(jnp.where(mask, jnp.arange(n, dtype=jnp.int32), n), axis=-1)
    return jnp.where(idx < n, idx, fallback)


def ptr_content_after(x, j, flags, force_next, remap=None, is_joiner=None, ids_du=None, return_kv=False, tok_nl=None, is_nl_x=None, x_flags=None):
    """Повертає (B,T) int32 — зміст після знайденого місця j (у прикладі — «Серет», а не «:» або ключ).
    x (B,T) int, j (B,T) int32, flags (V,) uint8, force_next (B,T) bool. За return_kv=True повертає (cand, kv_direct)."""
    B, T = x.shape
    offs = jnp.arange(8, dtype=jnp.int32)[None, None, :]
    ti = jnp.arange(T, dtype=jnp.int32)[None, :, None]
    idx = jnp.minimum(j[..., None] + offs, ti)
    f_arr = jnp.asarray(flags, jnp.uint8)
    xf_in = x_flags if x_flags is not None else f_arr[jnp.clip(x, 0, len(flags) - 1)]
    nl_seq = (is_nl_x if is_nl_x is not None else (jnp.asarray(tok_nl, bool)[jnp.clip(x, 0, len(flags) - 1)] if tok_nl is not None else None)) if return_kv else None
    if x_flags is not None and len(flags) <= (1 << 22):
        # Пакуємо x (22 біти) + xf (8 бітів) + nl (1 біт) в один uint32 → 1 gather(B,T,8) замість 3 повільних indirect_load
        pk = (x.astype(jnp.uint32) & jnp.uint32(0x3FFFFF)) | (xf_in.astype(jnp.uint32) << jnp.uint32(22))
        if nl_seq is not None:
            pk = pk | (nl_seq.astype(jnp.uint32) << jnp.uint32(30))
        wp = jax.vmap(lambda pr, ir: pr[ir])(pk, idx)
        w = (wp & jnp.uint32(0x3FFFFF)).astype(jnp.int32)
        wf = ((wp >> jnp.uint32(22)) & jnp.uint32(0xFF)).astype(jnp.uint8)
        w_nl = ((wp >> jnp.uint32(30)) & jnp.uint32(1)) != 0 if nl_seq is not None else None
    else:
        w = jax.vmap(lambda xr, ir: xr[ir])(x, idx)                            # (B, T, 8)
        wf = jax.vmap(lambda fr, ir: fr[ir])(xf_in, idx) if x_flags is not None else f_arr[jnp.clip(w, 0, len(flags) - 1)]
        w_nl = None
    w_skip = (wf & jnp.uint8(PTR_SKIP)) != 0
    w_kv = (wf & jnp.uint8(PTR_KV)) != 0

    t0 = w[..., 0]
    w0_ad = jnp.zeros((B, T), bool)
    if remap is not None and is_joiner is not None and ids_du is not None:
        w0_a = ptr_adapt(t0, x, remap, is_joiner, ids_du[0], ids_du[1])
        w0_ad = (~force_next) & (w0_a != t0)

    kv_m = w_kv[..., 1:4]                                                  # розділювач ключ→значення в +1..+3
    has_kv = kv_m.any(-1) & (~w_skip[..., 0]) & (~w0_ad)
    kv_off = _first_true_idx(kv_m, 0) + 2                                  # позиція одразу за ':' / '—'

    t_idx_1d = jnp.arange(T, dtype=jnp.int32)
    cur_tok = x
    prev_tok = jnp.concatenate([x[:, :1], x[:, :-1]], axis=1)
    need_adv = (force_next | w_skip[..., 0] | (t0 == cur_tok) | ((t_idx_1d[None, :] > 0) & (t0 == prev_tok))) & (~w0_ad)
    start_off = jnp.where(has_kv, kv_off, jnp.where(need_adv, 1, 0))

    cand_ok = (offs >= start_off[..., None]) & (~w_skip)
    best_off = _first_true_idx(cand_ok, jnp.minimum(start_off, 7))
    out = jnp.where(offs == best_off[..., None], w, 0).sum(-1)
    if not return_kv:
        return out
    x_is_kv = (xf_in & jnp.uint8(PTR_KV)) != 0
    x_is_skip = (xf_in & jnp.uint8(PTR_SKIP)) != 0
    kv_sh1 = jnp.concatenate([jnp.zeros((B, 1), bool), x_is_kv[:, :-1]], axis=1)
    if nl_seq is not None:
        prev_kv_tab = x_is_kv | (x_is_skip & (~nl_seq) & kv_sh1)
    else:
        prev_kv_tab = x_is_kv | (x_is_skip & kv_sh1)
    prev_kv = (j > 0) & jax.vmap(lambda pr, ir: pr[ir])(prev_kv_tab, jnp.maximum(j - 1, 0))
    kv_direct = w_kv[..., :4].any(-1) | prev_kv
    if nl_seq is not None:
        if w_nl is None:
            w_nl = jax.vmap(lambda nr, ir: nr[ir])(nl_seq, idx)
        kv_direct = kv_direct & (~(((offs <= best_off[..., None]) & w_nl).any(-1)))
    return out, kv_direct


def ptr_merge_cand(cand, on, c_ptr, on_ptr, keep_lit23=True, repl_1g=None):
    """Об'єднує канд/маску буквального замка (B,T,3) з кандидатом уваги/троса (B,T), зберігаючи one-hot на слоті."""
    has_any = on.any(-1)
    has23 = on[..., 1:].any(-1)
    if not keep_lit23:
        use_ptr = on_ptr
    elif repl_1g is None:
        use_ptr = (~has23) & on_ptr
    else:
        use_ptr = ((~has_any) | ((~has23) & repl_1g)) & on_ptr
    cand0 = jnp.where(use_ptr, c_ptr.astype(cand.dtype), cand[..., 0])
    on0 = jnp.where(use_ptr, True, on[..., 0])
    cand_mix = jnp.concatenate([cand0[..., None], cand[..., 1:]], axis=-1)
    if keep_lit23:
        on_mix = jnp.concatenate([on0[..., None], on[..., 1:]], axis=-1)
    else:
        on_mix = jnp.concatenate([on0[..., None], on[..., 1:] & (~use_ptr[..., None])], axis=-1)
    return cand_mix, on_mix
