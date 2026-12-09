"""«Фішки» (схема Стефана 11.11): важка частина = багато однакових невеликих FFN-шарів (relu², без уваги).
Увесь крок — тексти одного виду; текст іде через КОМБІНАЦІЮ фішок свого виду (порядок — дані кроку, без
перекомпіляцій для того самого розміру комбінації). Роутер (лінійний, за середнім станом після легких шарів)
вчиться вгадувати вид — у готовій моделі він вибирає набір фішок.
Шардування: ваги фішок порізані по d між чипами (FSDP); перед використанням вибрана фішка збирається all_gather
(«їздять ваги, а не слова»), градієнт повертається reduce_scatter (транспозиція all_gather)."""
import math

import jax
import jax.numpy as jnp
from jax import lax

F32 = jnp.float32


def pools(cfg):
    """Набори фішок за видом: own своїх + over спільних із сусіднім видом (кільце). → list[list[int]]."""
    K, NF, P = cfg.fish_kinds, cfg.fish_n, cfg.fish_pool
    own = NF // K
    over = max(0, P - own)
    return [list(range(own * k, own * k + own))[:P] + [(own * (k + 1) + j) % NF for j in range(over)]
            for k in range(K)]


def init(key, cfg):
    d, NF, HF = cfg.d, cfg.fish_n, cfg.fish_hf
    k1, k2 = jax.random.split(key)
    dt = cfg.cdt
    # по ОДНІЙ фішці (lax.map): інакше випадкові числа всіх 110 фішок разом (u32 + f32 + bf16) брали ~17 ГБ
    # тимчасової пам'яті на чип v6e-8 (tools/init_compile_check.py, 12.11)
    up = lax.map(lambda k: (jax.random.normal(k, (d, HF), F32) * d ** -0.5).astype(dt), jax.random.split(k1, NF))
    down = lax.map(lambda k: (jax.random.normal(k, (HF, d), F32) * HF ** -0.5 * 0.5).astype(dt), jax.random.split(k2, NF))
    return {"norm": jnp.ones((NF, d), dt), "up": up, "down": down}


def _center(xn):
    """fish_center (14.11, fw_s2): прибрати зі входу фішки спільний вектор потоку — каузальне середнє x̂ по
    попередніх словах рядка (cumsum/t, без зазирання вперед). Причина: на ck34000 |mean x̂|/rms x̂ = 0.42, а стовпці
    up усіх фішок дрейфнули проти цього вектора (a_mu = mean·up ≈ −6 при std решти 1.3) → relu² мертвий для 99.9%
    пар нейрон×слово, градієнта немає, фішки не вчаться. Вартість O(B·T·d) проти 2·d·HF матмулу (~1e-4)."""
    xf = xn.astype(F32)
    t = jnp.arange(1, xf.shape[1] + 1, dtype=F32)[None, :, None]
    return (xf - jnp.cumsum(xf, 1) / t).astype(xn.dtype)


def _one(norm, up, down, h, center=False):
    x = h.astype(F32)
    xn = (x * lax.rsqrt(jnp.mean(x * x, -1, keepdims=True) + 1e-6)).astype(h.dtype)
    if center:
        xn = _center(xn)
    xn = xn * norm.astype(h.dtype)
    a = jnp.einsum("btd,dh->bth", xn, up.astype(h.dtype), preferred_element_type=F32).astype(h.dtype)
    return h + jnp.einsum("bth,hd->btd", jnp.square(jax.nn.relu(a)), down.astype(h.dtype),
                          preferred_element_type=F32).astype(h.dtype)


def chain(pf, h, order, axis=None, remat=False, center=False):
    """h (B,T,d); order (C,) int — номери фішок цього кроку по черзі. axis — ім'я осі shard_map (ваги порізані по d)."""
    def step(h, i):
        up = lax.dynamic_index_in_dim(pf["up"], i, 0, keepdims=False)          # (d[/W], HF)
        down = lax.dynamic_index_in_dim(pf["down"], i, 0, keepdims=False)      # (HF[/W], d)
        norm = lax.dynamic_index_in_dim(pf["norm"], i, 0, keepdims=False)
        if axis is not None:                                                   # зібрати вибрану фішку з усіх чипів
            up = lax.all_gather(up, axis, axis=0, tiled=True)
            down = lax.all_gather(down, axis, axis=0, tiled=True)
        return _one(norm, up, down, h, center)
    if remat:
        step = jax.checkpoint(step, policy=None if remat is True else remat)
    for c in range(order.shape[0]):
        h = step(h, order[c])
    return h


def router_loss(w, lh, kind):
    """w (d,K); lh (B,T,d) (стан після легких шарів, нормований); kind (B,) int → (CE, точність)."""
    logits = jnp.einsum("bd,dk->bk", lax.stop_gradient(lh).astype(F32).mean(1), w.astype(F32))
    lp = jax.nn.log_softmax(logits, -1)
    ce = -jnp.take_along_axis(lp, kind[:, None], 1).mean()
    acc = (logits.argmax(-1) == kind).astype(F32).mean()
    return ce, acc, logits


# ---------------------------------------------------------------------------------------------------------------
# fish_moe (16.11, у головний код 18.11 r3): фішки як СПРАВЖНІ експерти MoE. Фішки (NF = M·E) розбиті на M шарів по E;
# у кожному шарі роутер (d,E) на КОЖНЕ слово: softmax → top-k → вихід = Σ gate·фішка(x̂). Gate множить вихід, тож
# роутер отримує градієнт мовної втрати. Баланс — Switch aux (E·Σ load·p̄) + z-loss. Мітки виду не потрібні.
# Диспетч статичний: кожна фішка бере до cap слів з найбільшим gate (lax.top_k по стовпцю), решта відкидається.
# Стенд, на якому це доведено (ПК, повна модель ckpt_v6_39000, стовбур заморожений): D:/ai/memarch/_tmp/r3.

def moe_init_router(key, cfg):
    M, E = cfg.fish_moe, cfg.fish_n // cfg.fish_moe
    return jax.random.normal(key, (M, cfg.d, E), F32) * 0.02


def moe_layer(pf, w, h, layer, cfg, axis=None, cm=None, capr=None, wref=None):
    """h (B,T,d); w (d,E) роутер шару; фішки шару — layer·E … layer·E+E-1 у стеку pf; cm (B,T) — слова, на яких фішки
    працюють (skip_eos: не EOS); capr — скаляр EMA середнього rms дельти шару (fish_out_cap); wref (B,T) — слова, з яких
    рахується середнє rms дельти для межі (None — як cm). → h, aux, (load (E,), dr, num, den): dr = num/den (локально),
    num/den — для точного середнього по чипах (pmean обох)."""
    E = w.shape[-1]
    k = int(cfg.fish_topk)
    B, T, d = h.shape
    N = B * T
    x = h.astype(F32).reshape(N, d)
    xn = (x * lax.rsqrt(jnp.mean(x * x, -1, keepdims=True) + 1e-6))
    lg = xn @ w.astype(F32)                                             # (N,E)
    pr = jax.nn.softmax(lg, -1)
    gv, gi = lax.top_k(pr, k)
    gv = gv / gv.sum(-1, keepdims=True)
    gate = jnp.zeros((N, E), F32).at[jnp.arange(N)[:, None], gi].set(gv)  # (N,E), k ненульових у рядку
    xf = xn
    if getattr(cfg, "fish_center", False):      # вхід фішки центровано, як у ckpt (каузальна середня по рядку, без EOS)
        x3 = xn.reshape(B, T, d)
        wm = (jnp.ones((B, T), F32) if cm is None else cm.astype(F32))[..., None]
        mu = jnp.cumsum(x3 * wm, 1) / jnp.maximum(jnp.cumsum(wm, 1), 1.0)
        xf = (x3 - mu).reshape(N, d)
    if cm is not None:                          # skip_eos: на EOS фішки нічого не додають
        gate = gate * cm.reshape(N, 1).astype(F32)
    cap = min(N, int(math.ceil(cfg.fish_cap * N * k / E)))
    out = jnp.zeros((N, d), F32)
    for e in range(E):
        i = layer * E + e
        up = pf["up"][i]
        down = pf["down"][i]
        if axis is not None:
            up = lax.all_gather(up, axis, axis=0, tiled=True)
            down = lax.all_gather(down, axis, axis=0, tiled=True)
        gw, tok = lax.top_k(gate[:, e], cap)                            # слова цієї фішки (gate=0 → внесок 0)
        xe = (xf[tok] * pf["norm"][i].astype(F32)).astype(h.dtype)
        a = jnp.einsum("nd,dh->nh", xe, up.astype(h.dtype), preferred_element_type=F32).astype(h.dtype)
        ye = jnp.einsum("nh,hd->nd", jnp.square(jax.nn.relu(a)), down.astype(h.dtype), preferred_element_type=F32)
        out = out.at[tok].add(ye * gw[:, None])
    # r22 fish_out_cap (гомеостаз виходу фішок на слово): rms(δ_t) ≤ cap·capr, capr — EMA (хост, train_tpu) середнього
    # rms δ по словах навчання (stats["fish_dr"]). Слова поза навчальним розподілом (рядок від EOS: relu² у 12–15×
    # більше, δ у ~4×) інакше давали fish_gain −0.47 на рядках від EOS. cap_p>1: δ_t = r·(c/r)^p — OOD-слова гасяться сильніше.
    r_ = jnp.sqrt(jnp.mean(out * out, -1) + 1e-30)                      # (N,)
    wn = (jnp.ones((N,), F32) if cm is None else cm.reshape(N).astype(F32)) if wref is None else wref.reshape(N).astype(F32)
    num, den = lax.stop_gradient(jnp.sum(r_ * wn)), jnp.sum(wn)
    dr = num / jnp.maximum(den, 1.0)
    capf = float(getattr(cfg, "fish_out_cap", 0.0))
    if capf > 0 and capr is not None:
        capr = jnp.asarray(capr, F32)
        s_ = jnp.minimum(capf * capr / jnp.maximum(lax.stop_gradient(r_), 1e-12), 1.0)
        s_ = jnp.where(capr > 0, s_ ** float(getattr(cfg, "fish_out_cap_p", 1.0)), 1.0)
        out = out * s_[:, None]
    load = (gate > 0).astype(F32).mean(0) / k
    aux = E * jnp.sum(lax.stop_gradient(load) * pr.mean(0)) + 1e-3 * jnp.mean(jax.nn.logsumexp(lg, -1) ** 2)
    return h + out.reshape(B, T, d).astype(h.dtype), aux, (load, dr, num, den)


def moe_stack(pf, wr, h, cfg, axis=None, remat=False, cm=None, capr=None, wref=None):
    """M шарів MoE підряд. capr (M,) або None. → h, aux, loads (M,E), (drs, nums, dens) (M,) кожне."""
    f = moe_layer
    if remat:
        f = jax.checkpoint(moe_layer, static_argnums=(3, 4, 5))
    aux, loads, drs, nums, dens = 0.0, [], [], [], []
    for m in range(wr.shape[0]):
        h, a, (ld, dr, nu, de) = f(pf, wr[m], h, m, cfg, axis, cm, None if capr is None else capr[m], wref)
        aux = aux + a
        loads.append(ld); drs.append(dr); nums.append(nu); dens.append(de)
    return h, aux, jnp.stack(loads), (jnp.stack(drs), jnp.stack(nums), jnp.stack(dens))
