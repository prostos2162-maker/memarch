"""Тести механізму ptr_copy (переписування з уваги у вікні та з троса):
1. Правило «зміст після знайденого місця» (induct.ptr_content_after, build_ptr_flags, ptr_merge_cand).
2. Паритет уваги вікна attn (dense_ref == block_ref == _block_attn_ptr == block_fast == block_attention/row_loop) та VJP-градієнтів.
3. Паритет троса rope (v3 == v4 == v5, v5_groups=1/2, NQ=1, row_loop=True, docs, ptr_ban) за виходом і _ptr.
4. Незмінність при ptr_copy=False та паритет model.loss_terms == MeshStep2 (trunk, trunk_h+side, tail, tail_compact, eval_loss, forward_backward) у f32 та bf16 при B=1 і B=2.
5. Синтетичне копіювання у вікні та на далекій відстані (dist > window через трос) + сумісність з tools/generate_trn.py (у т.ч. --no_fish без ckpt).

Запуск: PYTHONIOENCODING=utf-8 python tests/test_ptr_copy.py
"""
import dataclasses
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

TMP = r"D:\ai\memarch\_tmp\ptr_copy\tmp"
os.makedirs(TMP, exist_ok=True)
os.environ.setdefault("TMP", TMP)
os.environ.setdefault("TEMP", TMP)
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import ml_dtypes  # noqa: E402
import numpy as np  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

jax.config.update("jax_default_matmul_precision", "highest")

from memarch_jax import attn, induct, light, model, rope, rope_v4, train_tpu  # noqa: E402
from trn import bench_trn as bt, bench2, ckpt_trn as ck, main5, meshstep as ms, meshstep2 as ms2  # noqa: E402
from tools import generate_trn as gt  # noqa: E402


def _rel(a, b):
    a64 = np.asarray(a, np.float64)
    b64 = np.asarray(b, np.float64)
    return float(np.abs(a64 - b64).max() / (np.abs(b64).max() + 1e-30))


class _MockTok:
    def __init__(self, vocab):
        self._v = list(vocab)

    def get_vocab_size(self):
        return len(self._v)

    def decode(self, ids):
        return "".join(self._v[i] for i in ids)


def test_ptr_content_after():
    vocab = [
        "<pad>", "<bos>", "<eos>", " ", ":", " =", "=", " —", "«", "\"",
        "Річка", " Серет", "місто", "host", "cache", "port", "6379", "a", "b", "\n",
    ]
    V = len(vocab)
    tok = _MockTok(vocab)
    flags = induct.build_ptr_flags(tok, V, eos=2)
    assert (flags[3] & induct.PTR_BAN) != 0 and (flags[3] & induct.PTR_WS) != 0 and (flags[19] & induct.PTR_WS) == 0 and (flags[19] & induct.PTR_BAN) != 0 and (flags[2] & induct.PTR_BAN) != 0
    assert (flags[4] & induct.PTR_KV) != 0 and (flags[7] & induct.PTR_KV) != 0
    assert (flags[6] & induct.PTR_KV) == 0 and (flags[6] & induct.PTR_SKIP) != 0

    # Послідовність: Річка : " Серет " | host : cache | x = b | port : 6379
    seq = [10, 4, 9, 11, 13, 4, 3, 14, 17, 6, 18, 15, 4, 16, 10, 14, 17, 15]
    x = jnp.asarray([seq], jnp.int32)
    T = len(seq)
    j = jnp.asarray([[
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0,   # t=14 (токен Річка==seq[0]) → через ':' та '"' бере 11 (« Серет»)
        4,   # t=15 (host: cache) → через ':' та ' ' бере 14 («cache»)
        8,   # t=16 (a = b, '=' не PTR_KV і x[8]==x[16]) → перехід +1 на '=' (SKIP) → 18 ('b')
        12,  # t=17 (вказівник прямо на ':') → SKIP → 16 ('6379')
    ]], jnp.int32)
    force = jnp.zeros((1, T), bool)
    out = np.asarray(induct.ptr_content_after(x, j, flags, force))[0]
    assert out[14] == 11, (out[14], out)
    assert out[15] == 14, (out[15], out)
    assert out[16] == 18, (out[16], out)
    assert out[17] == 16, (out[17], out)

    # force_next=True на ключ ('host'=13 у поз.4) коли після нього немає ':' (приклад без двокрапки)
    seq2 = [13, 14, 15, 16, 17]
    out2 = np.asarray(induct.ptr_content_after(
        jnp.asarray([seq2], jnp.int32),
        jnp.asarray([[0, 0, 0, 0, 0]], jnp.int32),
        flags,
        jnp.asarray([[False, False, False, False, True]]),
    ))[0]
    assert out2[4] == 14, out2

    # ptr_merge_cand зберігає 2/3-граму та сильний 1-грам, якщо repl_1g=False, і замінює порожні / слабкі 1-грами при repl_1g=True
    cand = jnp.asarray([[[1, 2, 3], [4, 0, 0], [0, 0, 0]]], jnp.int32)
    on = jnp.asarray([[[True, False, True], [True, False, False], [False, False, False]]])
    c_ptr = jnp.asarray([[9, 10, 11]], jnp.int32)
    on_ptr = jnp.asarray([[True, True, True]])
    cm, om = induct.ptr_merge_cand(cand, on, c_ptr, on_ptr, keep_lit23=True, repl_1g=jnp.asarray([[False, False, False]]))
    assert np.array_equal(np.asarray(cm), np.asarray([[[1, 2, 3], [4, 0, 0], [11, 0, 0]]]))
    cm2, om2 = induct.ptr_merge_cand(cand, on, c_ptr, on_ptr, keep_lit23=True, repl_1g=jnp.asarray([[True, True, True]]))
    assert np.array_equal(np.asarray(cm2), np.asarray([[[1, 2, 3], [10, 0, 0], [11, 0, 0]]]))
    assert np.array_equal(np.asarray(om2), np.asarray(on | jnp.asarray([[[False, False, False], [False, False, False], [True, False, False]]])))

    # BPE-адаптація (build_ptr_remap / ptr_adapt), w0_adapts і нові прапорці
    avocab = ["<pad>", "<eos>", ".", "_", "?", " cache", "cache", "_limit", "limit", "retry", ":", " int", "self", "._"]
    atok = _MockTok(avocab)
    aflags = induct.build_ptr_flags(atok, len(avocab), eos=1)
    assert (aflags[4] & induct.PTR_QMARK) != 0
    assert (aflags[2] & induct.PTR_JOINER) != 0 and (aflags[3] & induct.PTR_JOINER) != 0
    assert (aflags[10] & induct.PTR_QC) != 0 and (aflags[2] & induct.PTR_PUNCT) != 0
    remap, du = induct.build_ptr_remap(atok, len(avocab))
    assert int(remap[0, 5]) == 6 and int(remap[1, 7]) == 8 and int(remap[2, 13]) == 3
    # '_limit: int' після 'retry_' — не перестрибувати ':', бо w0 адаптується до 'limit'
    aseq = jnp.asarray([[9, 7, 10, 11, 9, 3]], jnp.int32)
    ca_ad = induct.ptr_content_after(
        aseq, jnp.asarray([[0, 0, 0, 0, 0, 1]], jnp.int32), aflags, jnp.zeros((1, 6), bool),
        remap=jnp.asarray(remap), is_joiner=jnp.asarray((aflags[aseq] & induct.PTR_JOINER) != 0), ids_du=jnp.asarray(du),
    )
    ad_out = induct.ptr_adapt(ca_ad, aseq, jnp.asarray(remap), jnp.asarray((aflags[aseq] & induct.PTR_JOINER) != 0), int(du[0]), int(du[1]))
    assert int(ad_out[0, 5]) == 8, ad_out
    print("[test_ptr_content_after] OK")


def test_attn_ptr_parity():
    rng = np.random.default_rng(7)
    B, H, T, hd, W = 2, 4, 128, 32, 32
    q = jnp.asarray(rng.standard_normal((B, H, T, hd)) * 0.4, jnp.float32)
    k = jnp.asarray(rng.standard_normal((B, H, T, hd)) * 0.4, jnp.float32)
    v = jnp.asarray(rng.standard_normal((B, H, T, hd)) * 0.4, jnp.float32)
    ban = jnp.asarray(rng.random((B, T)) < 0.15)
    d = 6

    o_ref, p_ref = attn.dense_ref(q, k, v, W, ptr_min_dist=d, ptr_ban=ban)
    o_bref, p_bref = attn.block_ref(q, k, v, W, r=2, ptr_min_dist=d, ptr_ban=ban)
    o_b4, p_b4 = attn._block_attn_ptr(q, k, v, ban, W, 4, "f32", True, d)
    o_f0, p_f0 = attn.block_fast(q, k, v, W, r=2, pv="f32", nodiv=False, ptr_min_dist=d, ptr_ban=ban)
    o_f1, p_f1 = attn.local_attention(q, k, v, W, impl="trunk_fast_nd", ptr_min_dist=d, ptr_ban=ban)
    o_l2, p_l2 = attn.local_attention(q, k, v, W, impl="block2", ptr_min_dist=d, ptr_ban=ban)

    # При ptr_min_dist=0 повертається лише тензор без кортежу
    o_plain = attn.local_attention(q, k, v, W, impl="trunk_fast", ptr_min_dist=0)
    assert isinstance(o_plain, jax.Array) and _rel(o_plain, o_ref) < 1e-6

    for name, o_x, p_x in (
        ("block_ref", o_bref, p_bref),
        ("block3_ptr", o_b4, p_b4),
        ("block_fast", o_f0, p_f0),
        ("trunk_fast_nd", o_f1, p_f1),
        ("block2_loc", o_l2, p_l2),
    ):
        assert _rel(o_x, o_ref) < 1e-5, (name, _rel(o_x, o_ref))
        assert np.allclose(np.asarray(p_x[0]), np.asarray(p_ref[0]), atol=1e-4, rtol=1e-4), name
        assert np.allclose(np.asarray(p_x[1]), np.asarray(p_ref[1]), atol=1e-4, rtol=1e-4), name
        assert np.array_equal(np.asarray(p_x[2]), np.asarray(p_ref[2])), name

    # Паритет VJP-градієнтів _block_attn_ptr проти block_ref (з ptr_min_dist=0 для диференційованої гілки)
    w0 = jnp.asarray(rng.standard_normal(o_ref.shape), jnp.float32)
    def l_bref(qq, kk, vv):
        return (attn.block_ref(qq, kk, vv, W, r=4, ptr_min_dist=d, ptr_ban=ban)[0] * w0).sum()
    def l_ptr(qq, kk, vv):
        return (attn._block_attn_ptr(qq, kk, vv, ban, W, 4, "f32", True, d)[0] * w0).sum()
    g_ref = jax.grad(l_bref, argnums=(0, 1, 2))(q, k, v)
    g_ptr = jax.grad(l_ptr, argnums=(0, 1, 2))(q, k, v)
    for gi in range(3):
        assert _rel(g_ptr[gi], g_ref[gi]) < 1e-5, (gi, _rel(g_ptr[gi], g_ref[gi]))

    # Паритет зсунутого консенсусу ptr_cons між dense_ref / block_ref / block_fast / local_attention
    cons = ((1.0, 1.0, 1.0, 1.0), (1, 3), 0.7)
    o_cr, p_cr = attn.dense_ref(q, k, v, W, ptr_min_dist=d, ptr_ban=ban, ptr_cons=cons)
    o_cb, p_cb = attn.block_ref(q, k, v, W, r=2, ptr_min_dist=d, ptr_ban=ban, ptr_cons=cons)
    o_cf, p_cf = attn.block_fast(q, k, v, W, r=2, pv="f32", nodiv=False, ptr_min_dist=d, ptr_ban=ban, ptr_cons=cons)
    o_cl, p_cl = attn.local_attention(q, k, v, W, impl="trunk_fast_nd", ptr_min_dist=d, ptr_ban=ban, ptr_cons=cons)
    assert p_cr[1].shape == (B, 1, T) and _rel(o_cf, o_cr) < 1e-5
    for cname, px in (("block_ref", p_cb), ("block_fast", p_cf), ("trunk_fast_nd", p_cl)):
        assert np.allclose(np.asarray(px[0]), np.asarray(p_cr[0]), atol=1e-4, rtol=1e-4), ("cons h02", cname)
        assert np.allclose(np.asarray(px[1]), np.asarray(p_cr[1]), atol=1e-4, rtol=1e-4), ("cons p", cname)
        assert np.array_equal(np.asarray(px[2]), np.asarray(p_cr[2])), ("cons j", cname)

    # row_loop=True в light.block_attention при B=2
    cfg0 = bt.make_cfg("small", 2, T, 1, 4, dtype="f32", extra=dict(ptr_copy=True, ptr_min_dist=d))
    cfg0 = dataclasses.replace(cfg0, window=W, rope_win=W)
    blk = model.init_block(jax.random.PRNGKey(1), cfg0)
    h_in = jnp.asarray(rng.standard_normal((B, T, cfg0.d)) * 0.2, jnp.float32)
    qb, kb, vb = light.pre_attn(blk, h_in, cfg0)
    y_no, ptr_no = light.block_attention(qb, kb, vb, dataclasses.replace(cfg0, row_loop=False), False, ptr_min_dist=d, ptr_ban=ban)
    y_rl, ptr_rl = light.block_attention(qb, kb, vb, dataclasses.replace(cfg0, row_loop=True), False, ptr_min_dist=d, ptr_ban=ban)
    assert _rel(y_rl, y_no) < 1e-5
    for k_i in range(3):
        assert np.allclose(np.asarray(ptr_rl[k_i]), np.asarray(ptr_no[k_i]), atol=1e-5), k_i
    print("[test_attn_ptr_parity] OK")


def test_rope_ptr_parity():
    rng = np.random.default_rng(17)
    for T, qb in ((256, 64), (64, 64)):
        B, H, hd = 2, 4, 32
        W, A, K, L = 32, 12, 4, 4
        qr = jnp.asarray(rng.standard_normal((B, H, T, hd)) * 0.5, jnp.float32)
        kr = jnp.asarray(rng.standard_normal((B, H, T, hd)) * 0.5, jnp.float32)
        qu = jnp.asarray(rng.standard_normal((B, H, T, hd)) * 0.5, jnp.float32)
        ku = jnp.asarray(rng.standard_normal((B, H, T, hd)) * 0.5, jnp.float32)
        v = jnp.asarray(rng.standard_normal((B, H, T, hd)) * 0.5, jnp.float32)
        s_in = jnp.asarray(rng.uniform(0, 10, (B, T)), jnp.float32).at[:, 0].set(1e4)
        own, apos, avalid = rope.anchors_from_surprise(s_in, 5.5, A, top=True)
        docs = jnp.cumsum(jnp.asarray(rng.random((B, T)) < 0.03), axis=1, dtype=jnp.int32)
        ban = jnp.asarray(rng.random((B, T)) < 0.15)

        def mk_rc(read, groups=1, row_loop=False):
            return rope.RopeCfg(
                K=K, win=W, route="exact", links=L, span_cap=64, read=read, route_rot=False,
                v4_qb=qb, v5_groups=groups, row_loop=row_loop, ptr_copy=True, ptr_min_dist=6,
            )

        o3, sh3, st3 = rope.rope_attention(qr, kr, qu, ku, v, own, apos, avalid, mk_rc("v3"), docs=docs, ptr_ban=ban)
        o4, sh4, st4 = rope.rope_attention(qr, kr, qu, ku, v, own, apos, avalid, mk_rc("v4"), docs=docs, ptr_ban=ban)
        o5g1, sh5g1, st5g1 = rope.rope_attention(qr, kr, qu, ku, v, own, apos, avalid, mk_rc("v5", groups=1), docs=docs, ptr_ban=ban)
        o5g2, sh5g2, st5g2 = rope.rope_attention(qr, kr, qu, ku, v, own, apos, avalid, mk_rc("v5", groups=2), docs=docs, ptr_ban=ban)
        o5rl, sh5rl, st5rl = rope.rope_attention(qr, kr, qu, ku, v, own, apos, avalid, mk_rc("v5", groups=2, row_loop=True), docs=docs, ptr_ban=ban)

        p3, p4 = st3["_ptr"], st4["_ptr"]
        for name, ox, shx, stx in (
            ("v4", o4, sh4, st4),
            ("v5_g1", o5g1, sh5g1, st5g1),
            ("v5_g2", o5g2, sh5g2, st5g2),
            ("v5_rl", o5rl, sh5rl, st5rl),
        ):
            assert _rel(ox, o3) < 1e-5, (T, name, _rel(ox, o3))
            assert abs(float(shx) - float(sh3)) < 1e-5, (T, name, float(shx), float(sh3))
            px = stx["_ptr"]
            assert np.allclose(np.asarray(px[0]), np.asarray(p3[0]), atol=1e-4), (T, name, "far_m")
            assert np.allclose(np.asarray(px[2]), np.asarray(p3[2]), atol=1e-4), (T, name, "p_far")
            assert np.array_equal(np.asarray(px[1]), np.asarray(p3[1])), (T, name, "j_far")
            assert np.array_equal(np.asarray(px[3]), np.asarray(p4[3])), (T, name, "j_rtr vs v4")
            assert np.allclose(np.asarray(px[4]), np.asarray(p4[4]), atol=1e-4), (T, name, "s_rtr vs v4")

        # Без ptr_ban перевіряємо ще й повний паритет j_rtr/s_rtr з еталоном v3
        _, _, st3_nb = rope.rope_attention(qr, kr, qu, ku, v, own, apos, avalid, mk_rc("v3"), docs=docs, ptr_ban=None)
        _, _, st4_nb = rope.rope_attention(qr, kr, qu, ku, v, own, apos, avalid, mk_rc("v4"), docs=docs, ptr_ban=None)
        assert np.array_equal(np.asarray(st4_nb["_ptr"][3]), np.asarray(st3_nb["_ptr"][3])), (T, "j_rtr v3 vs v4 nb")
        assert np.allclose(np.asarray(st4_nb["_ptr"][4]), np.asarray(st3_nb["_ptr"][4]), atol=1e-4), (T, "s_rtr v3 vs v4 nb")
    print("[test_rope_ptr_parity] OK")


def _make_model_data(B, T, E, dtype, ptr_copy, tok=None, seed=0):
    extra = dict(rope_read="v4", **main5.cfg_extra(remind=False))
    extra.update(bench2.VARIANTS["t1f_tail_compact"])
    extra.update(mix_ctx=True, ptr_copy=ptr_copy, ptr_min_dist=6, rope_doc_eos=3)
    cfg = bt.make_cfg("small", B, T, 1, E, 0, 2, 1.0, dtype, "block", extra)
    rng = np.random.default_rng(seed + 1)
    counts = np.floor(1e7 / np.arange(1, cfg.V + 1) ** 1.1 * rng.uniform(0.5, 1.5, cfg.V)).astype(np.int64)
    counts[cfg.V - 1] = 0
    lt = rng.uniform(1.0, 4.0, (3, 7)).astype(np.float32)
    pflags = induct.build_ptr_flags(tok, cfg.V, eos=3) if ptr_copy else None
    consts = model.build_consts(cfg, counts, lt, ptr_flags=pflags)
    p = model.init_params(jax.random.PRNGKey(seed), cfg, lt)
    p["fish_moe_router"] = (jax.random.normal(jax.random.PRNGKey(seed + 5), p["fish_moe_router"].shape) * 0.5).astype(cfg.cdt)
    np_dt = ml_dtypes.bfloat16 if dtype == "bf16" else np.float32
    p["mix_u"] = (rng.standard_normal((cfg.d,)) * 0.2).astype(np_dt)
    tau = np.asarray([7.5, 2.5], np.float32)
    xy = np.minimum(rng.zipf(1.3, (B, T + 1)) + 4, cfg.V - 2).astype(np.int32)
    xy[:, 0] = 3
    c, on, bk, src = induct.induct_raw(xy[:, :-1], cfg.V, consts["lock_bucket"])
    prep = dict(
        cand=jnp.asarray(c, jnp.int32), on=jnp.asarray(on),
        bk=jnp.asarray(bk, jnp.int32), src=jnp.asarray(src, jnp.int32),
        first128=jnp.ones((B, T), jnp.int8),
    )
    return cfg, consts, p, jnp.asarray(tau), xy, prep


def test_meshstep2_and_disabled():
    for dtype, B, T in (("f32", 2, 256), ("bf16", 1, 256)):
        cfg_off, consts_off, p, tau, xy, prep = _make_model_data(B, T, 4, dtype, ptr_copy=False, seed=3)
        cfg_on, consts_on, _, _, _, _ = _make_model_data(B, T, 4, dtype, ptr_copy=True, seed=3)
        x_j = jnp.asarray(xy[:, :-1], jnp.int32)

        # ptr_copy=False: жодних ptr-полів у forward_trunk
        ts_off = model.forward_trunk(p, consts_off, x_j, prep, tau, cfg_off, train=False)
        assert "on_mix" not in ts_off and "ptr_frac" not in ts_off["stats"]

        # MeshStep2 parity з model.loss_terms при ptr_copy=True (split=0 tail і split=1 tail_compact)
        mesh = ms.make_mesh(jax.devices()[:1])
        rest = {k: v for k, v in p.items() if k not in ("fish", "fish_moe_router", "mix_u")}
        layers = [ms.put({k: p["fish"][k] for k in ms.FKEYS}, mesh, P(ms.AX))]
        routers = [ms.put(p["fish_moe_router"][0], mesh, P())]
        rest_m, tau_m, mixu_m = ms.put(rest, mesh, P()), ms.put(tau, mesh, P()), ms.put(p["mix_u"], mesh, P())
        xy_s, pr_s = ms.put(xy, mesh, P(ms.AX)), ms.put(prep, mesh, P(ms.AX))

        fn = lambda pp: model.train_loss(pp, consts_on, jnp.asarray(xy), prep, tau, cfg_on)
        (m_l, (m_tn, _, m_st)), m_gr = jax.value_and_grad(fn, has_aux=True)(p)
        assert "ptr_frac" in m_st and "mix_g_ctx" in m_st
        assert np.isfinite(float(m_l)) and np.isfinite(float(jnp.abs(m_gr["mix_u"]).max()))
        m_ev_terms, _, _, _ = model.loss_terms(p, consts_on, jnp.asarray(xy), prep, tau, cfg_on, train=False)

        st2 = ms2.MeshStep2(cfg_on, consts_on, mesh)
        for compact in (False, True):
            ev, _ = st2.eval_loss(rest_m, layers, routers, xy_s, pr_s, tau_m, fish=True, mix_u=mixu_m)
            fb = st2.forward_backward(rest_m, layers, routers, xy_s, pr_s, tau_m, mix_u=mixu_m,
                                      compact_tail_ce=compact)
            l2, _, _, _ = st2.unpack_logs(
                np.asarray(fb["tvec"]), np.asarray(fb["rvec"]),
                [np.asarray(a) for a in fb["avs"]], [np.asarray(l) for l in fb["loads"]],
            )
            tol = 5e-5 if dtype == "f32" else 5e-3
            assert abs(l2 - float(m_l)) < tol, (dtype, compact, l2, float(m_l))
            assert abs(float(np.asarray(ev[0])) - float(m_ev_terms["main"])) < tol, (dtype, float(ev[0]), float(m_ev_terms["main"]))
            gtol = 5e-4 if dtype == "f32" else 2e-2
            assert _rel(fb["grads"]["mix_u"], m_gr["mix_u"]) < gtol, (dtype, compact)
            assert _rel(fb["grads"]["routers"][0], m_gr["fish_moe_router"][0]) < gtol, (dtype, compact)

        # trunk_h + side збігається з trunk
        tr_a = st2.trunk(rest_m, xy_s, pr_s, tau_m)
        h_b, c1_b, g_b, on_b, rtn_b = st2.trunk_h(rest_m, xy_s, pr_s, tau_m)
        _, _, vec_b = st2.side(rest_m, h_b, xy_s, pr_s)
        assert _rel(h_b, tr_a[0]) < 1e-6 and np.array_equal(np.asarray(c1_b), np.asarray(tr_a[1]))
        assert np.array_equal(np.asarray(g_b), np.asarray(tr_a[2]))
        assert np.array_equal(np.asarray(on_b), np.asarray(tr_a[3]))
        nk_tr = len(st2.keys["trunk"])
        assert np.allclose(np.asarray(vec_b)[0, 0], np.asarray(tr_a[5])[0, 0], atol=1e-5)
        assert np.allclose(np.asarray(vec_b)[0, 1 + nk_tr:], np.asarray(tr_a[5])[0, 1 + nk_tr:], atol=1e-5)
    print("[test_meshstep2_and_disabled] OK")


def test_synthetic_copy_window_and_rope():
    """Штучна увага в останньому шарі light_b (вікно) та в тросі (dist > window): c1 == шуканий факт, без ':'."""
    vocab = ["<pad>", "<bos>", "<eos>", " ", ":", "keyA", "valA", "host", "cache07", "noise", "tokX", "tokY"]
    tok = _MockTok(vocab + [f"w{i}" for i in range(60)])
    V_real = tok.get_vocab_size()
    # Будуємо small модель з V>=V_real, window=32, rope_win=32, T=128
    extra = dict(rope_read="v5", **main5.cfg_extra(remind=False))
    extra.update(bench2.VARIANTS["t1f_tail_compact"])
    extra.update(V=4096, short_v=512, window=32, rope_win=32, rope_v4_qb=32,
                 ptr_copy=True, ptr_min_dist=6, rope_doc_eos=2)
    cfg = bt.make_cfg("small", 1, 128, 1, 4, 0, 2, 1.0, "f32", "block", extra)
    counts = np.floor(1e7 / np.arange(1, cfg.V + 1) ** 1.1).astype(np.int64)
    counts[cfg.V - 1] = 0
    lt = np.full((3, 7), 2.0, np.float32)
    consts = model.build_consts(cfg, counts, lt, ptr_flags=induct.build_ptr_flags(tok, cfg.V, eos=2))
    p = model.init_params(jax.random.PRNGKey(9), cfg, lt)

    # Занулюємо попередні змішування, крім emb, щоб сигнал emb→Q/K був чистим і контрольованим
    def _zero_tree(tr):
        return jax.tree_util.tree_map(lambda a: jnp.zeros_like(a), tr)
    p["light_a"] = _zero_tree(p["light_a"])
    p["final"] = _zero_tree(p["final"])
    p["ind_in_g"] = jnp.full_like(p["ind_in_g"], -30.0)
    p["prev_g"] = jnp.full_like(p["prev_g"], -30.0)
    d = cfg.d
    emb = jnp.zeros((cfg.V, d), jnp.float32)
    # Документ: в поз. 4..7 «host :   cache07» (відстань > 32 для t=120!) і у вікні в поз. 102..105 «keyA : valA»
    emb = emb.at[5].set(jax.nn.one_hot(0, d) * 6.0)   # keyA у вісь 0
    emb = emb.at[7].set(jax.nn.one_hot(1, d) * 6.0)   # host у вісь 1
    p["emb"] = emb

    # Випадок А: увага останнього шару light_b[1] (віконний, низькочастотний канал RoPE) Q[keyA]→K[keyA] у поз.102
    hd = d // cfg.heads
    ch_low = hd // 2 - 1
    p["light_b"] = _zero_tree(p["light_b"])
    qkv_lb1 = jnp.zeros_like(p["light_b"][1]["qkv"])
    qkv_lb1 = qkv_lb1.at[ch_low, 0].set(1.0)      # низькочастотний канал RoPE → exp збігається на 102 і 120
    qkv_lb1 = qkv_lb1.at[d + ch_low, 0].set(1.0)
    p["light_b"][1]["qkv"] = qkv_lb1
    p["light_b"][1]["n1"] = jnp.ones((d,), jnp.float32)
    p["light_b"][1]["n2"] = jnp.ones((d,), jnp.float32)

    seq = (12 + np.arange(128, dtype=np.int32))[None, :]
    seq[0, 0] = 2
    seq[0, 4:8] = [7, 4, 3, 8]       # host : ' ' cache07
    seq[0, 102:105] = [5, 4, 6]      # keyA : valA
    seq[0, 120] = 5                  # keyA → 1-грам буквально дає ':', ptr_copy має дати valA (6)
    seq[0, 121] = 7                  # host на далекій відстані (121 - 4 = 117 > W=32)

    c, on, bk, src = induct.induct_raw(seq, cfg.V, consts["lock_bucket"])
    prep = dict(cand=jnp.asarray(c, jnp.int32), on=jnp.asarray(on), bk=jnp.asarray(bk, jnp.int32), src=jnp.asarray(src, jnp.int32))
    tau = jnp.asarray([7.5, 1e6], jnp.float32)
    ts_w = model.forward_trunk(p, consts, jnp.asarray(seq), prep, tau, cfg, train=False)
    assert int(ts_w["c1"][0, 120]) == 6, ("window copy", int(ts_w["c1"][0, 120]))

    # Перевірка клаузного qban + lit_in_q у forward_trunk:
    # Питання "tokX tokY keyA ?" у позиціях 50..53 → 1-грамний/2-грамний збіг на 'tokX tokY keyA' у питанні баниться і перемагає факт у 102..105!
    seq_q = seq.copy()
    seq_q[0, 50:54] = [10, 11, 5, 12]   # 12 -> додамо '?' у словник через окремий тест або знайдемо qm
    tok_q = _MockTok(vocab + ["?"] + [f"w{i}" for i in range(59)])
    consts_q = model.build_consts(cfg, counts, lt, ptr_flags=induct.build_ptr_flags(tok_q, cfg.V, eos=2))
    seq_q[0, 50:54] = [10, 11, 5, 12]   # tokX tokY keyA ? (keyA перед '?')
    seq_q[0, 102:105] = [5, 4, 6]       # keyA : valA
    seq_q[0, 118:121] = [10, 11, 5]     # той самий початок 'tokX tokY keyA' → 3-грам веде в '?' у питанні (баниться lit_in_q)!
    cq, onq, bkq, srcq = induct.induct_raw(seq_q, cfg.V, consts_q["lock_bucket"])
    prepq = dict(cand=jnp.asarray(cq, jnp.int32), on=jnp.asarray(onq), bk=jnp.asarray(bkq, jnp.int32), src=jnp.asarray(srcq, jnp.int32))
    ts_q = model.forward_trunk(p, consts_q, jnp.asarray(seq_q), prepq, tau, cfg, train=False)
    assert int(ts_q["c1"][0, 120]) == 6, ("qban + lit_in_q bypasses question literal -> valA", int(ts_q["c1"][0, 120]))

    # Випадок Б: даємо високу surprise у поз.4 (якір троса, dist=117 > W=32) і увагу троса (низькочастотний канал RoPE + ptr_rtr=False)
    p2 = dict(p)
    p2["light_b"] = [dict(b) for b in p["light_b"]]
    qkv_lb0 = jnp.zeros_like(p2["light_b"][0]["qkv"])
    qkv_lb0 = qkv_lb0.at[ch_low, 1].set(8.0)          # низькочастотний канал RoPE для far-уваги без роутер-фолбека
    qkv_lb0 = qkv_lb0.at[d + ch_low, 1].set(8.0)
    p2["light_b"][0]["qkv"] = qkv_lb0
    p2["light_b"][0]["n1"] = jnp.ones((d,), jnp.float32)
    p2["light_b"][0]["n2"] = jnp.ones((d,), jnp.float32)
    # Прямий тест _light_rope з високою surprise на поз.4 ('host') і поз.10 (закриття спану) при порозі 5.0
    pos_r = jnp.arange(128)[None]
    sr_b = jnp.where((pos_r == 4) | (pos_r == 10), 20.0, 0.0).at[:, 0].set(1e4)
    rp = rope.anchors_from_surprise(sr_b, 5.0, max(1, round(128 * cfg.cap)), top=True)
    h_test = p2["emb"][jnp.asarray(seq)]
    _, st_rp = model._light_rope(p2["light_b"][0], h_test, cfg, False, rp, None, None, None,
                                 ptr_ban=jnp.zeros((1, 128), bool))
    c_rp, ok_rp, take_rp, _ = model._combine_ptr(cfg, jnp.asarray(seq), consts["ptr_flags"], None, st_rp["_ptr"])
    assert bool(ok_rp[0, 121]) and bool(take_rp[0, 121]), ("rope trigger", ok_rp[0, 121], take_rp[0, 121])
    assert int(c_rp[0, 121]) == 8, ("rope far copy -> cache07", int(c_rp[0, 121]))

    # Також перевіряємо прапорець ptr_rtr=True (роутер-фолбек на неротованому каналі)
    p3 = dict(p2)
    p3["light_b"] = [dict(b) for b in p2["light_b"]]
    p3["light_b"][0] = dict(p2["light_b"][0], qkv=jnp.zeros_like(qkv_lb0).at[0, 1].set(8.0).at[d, 1].set(8.0))
    cfg_rtr = dataclasses.replace(cfg, ptr_rtr=True)
    _, st_rtr = model._light_rope(p3["light_b"][0], h_test, cfg_rtr, False, rp, None, None, None,
                                  ptr_ban=jnp.zeros((1, 128), bool))
    c_rt, ok_rt, take_rt, _ = model._combine_ptr(cfg_rtr, jnp.asarray(seq), consts["ptr_flags"], None, st_rtr["_ptr"])
    assert bool(ok_rt[0, 121]) and bool(take_rt[0, 121]) and int(c_rt[0, 121]) == 8, ("rope rtr fallback", ok_rt[0, 121], c_rt[0, 121])
    print("[test_synthetic_copy_window_and_rope] OK")


def test_generate_trn_ptr_copy():
    """Перевірка tools/generate_trn.py з --ptr_copy та --no_fish без ckpt."""
    from tests import test_generate_trn as tgt
    base = os.path.join(TMP, "gen_ptr")
    init_dir, ckpt_dir, cfg, consts, p, tau, capr = tgt._make_synthetic_ckpts(base, dtype="bf16", E=8, T=128)
    rng = np.random.default_rng(29)
    xy = np.minimum(rng.zipf(1.3, (1, 129)) + 4, cfg.V - 2).astype(np.int32)
    xy[0, 0] = 3

    R = gt.Runner(ckpt=ckpt_dir, init=init_dir, dtype="bf16", ptr_copy=True, ptr_min_dist=6, ptr_diag=True, cache_experts=4)
    ev = R.eval_row(xy)
    mesh = ms.make_mesh(jax.devices()[:1])
    st2 = ms2.MeshStep2(R.cfg, R.consts, mesh)
    rest = {k: v for k, v in p.items() if k not in ("fish", "fish_moe_router", "mix_u")}
    c, on, bk, src = induct.induct_raw(xy[:, :-1], R.cfg.V, R.consts["lock_bucket"])
    prep = dict(cand=jnp.asarray(c, jnp.int32), on=jnp.asarray(on), bk=jnp.asarray(bk, jnp.int32),
                src=jnp.asarray(src, jnp.int32), first128=R._first128_jnp(xy[:, :-1]))
    ev2, _ = st2.eval_loss(
        ms.put(rest, mesh, P()),
        [ms.put({k: p["fish"][k] for k in ms.FKEYS}, mesh, P(ms.AX))],
        [ms.put(p["fish_moe_router"][0], mesh, P())],
        ms.put(xy, mesh, P(ms.AX)), ms.put(prep, mesh, P(ms.AX)), ms.put(jnp.asarray(tau), mesh, P()),
        fish=True, capr=[jnp.asarray(capr[0])], mix_u=ms.put(jnp.asarray(p["mix_u"]), mesh, P()),
    )
    assert abs(ev["loss"] - float(np.asarray(ev2[0]))) < 1e-6, (ev["loss"], float(np.asarray(ev2[0])))
    p_tok, info = R.next_p(xy[0, :32].tolist(), pad=1)
    assert abs(p_tok.sum() - 1.0) < 1e-5 and "c_lit" in info and "head_top1" in info and "dt_trunk" in info

    # --no_fish без ckpt/meta.json (лише init_dir)
    R_nf = gt.Runner(ckpt="", init=init_dir, dtype="bf16", no_fish=True, ptr_copy=True, ptr_diag=True)
    p_nf, info_nf = R_nf.next_p(xy[0, :32].tolist(), pad=1)
    assert abs(p_nf.sum() - 1.0) < 1e-5 and np.isfinite(info_nf["g"])
    print("[test_generate_trn_ptr_copy] OK")


if __name__ == "__main__":
    test_ptr_content_after()
    test_attn_ptr_parity()
    test_rope_ptr_parity()
    test_meshstep2_and_disabled()
    test_synthetic_copy_window_and_rope()
    test_generate_trn_ptr_copy()
    print("ALL PTR_COPY TESTS PASSED")
