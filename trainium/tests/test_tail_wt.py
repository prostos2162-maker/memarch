"""CPU-перевірка прапорців хвоста 23.11 (агент хвоста) у MeshStep2 на малій моделі, дві репліки:
  • tail_ce_wt + tail_ce_nr — лише інші входи ядер CE (готові сталі замороженої голови); на CPU ядра не активні,
    тож програма хвоста має збігатися з базовою (v3) ПОБІТОВО — перевірка проводки (rest + сталі, ключі, форми);
  • tail_qkv_bwd_bf16 — те саме злите множення назад з bf16-входами (точні) і f32-накопиченням: dh у межах
    округлення bf16, втрата побітово.
Ядра (TNS=2) перевіряються окремо через nki.simulate (_tmp/opus_tail/work/t_v2.py, t_wt.py, t_nr.py).
Запуск: python tests/test_tail_wt.py"""
import dataclasses
import os
import sys

os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=2"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import jax
import numpy as np
from jax.sharding import PartitionSpec as P

from memarch_jax import model
from trn import bench_trn as bt, hostprep, main5, meshstep as ms, meshstep2 as ms2
from trn.bench2 import VARIANTS, TAIL_OPTS_V3


def run():
    mesh = ms.make_mesh(jax.devices()[:2])
    root = bt.make_cfg("small", 1, E=4, dtype="bf16", extra=dict(rope_read="v4", **VARIANTS["s1f"], **main5.cfg_extra()))
    base = dataclasses.replace(root, final=2, remind_q=4, **TAIL_OPTS_V3)
    consts, lt = bt.make_consts(base)
    params = model.init_params(jax.random.PRNGKey(18), base, lt)
    put_s = lambda x: ms.put(x, mesh, P(ms.AX))
    put_r = lambda x: ms.put(x, mesh, P())
    rest = put_r({k: v for k, v in params.items() if k not in ("fish", "fish_moe_router")})
    tau = put_r(model.init_tau(base))
    rng = np.random.default_rng(23)
    xy = rng.integers(4, base.V - 1, (mesh.devices.size, base.T + 1), dtype=np.int32)
    xy[:, 0] = bt.EOS
    xy, rem, rem_y = hostprep.needles(xy, rng, p=1.0, n=base.remind_q, tok0=base.remind_tok0, dist=48)
    prep = hostprep.induct_parallel(xy[:, :-1], base.V, consts["lock_bucket"], threads=2)
    xy, prep = put_s(xy), put_s(dict(prep, rem=rem, rem_y=rem_y))
    ref = ms2.MeshStep2(base, consts, mesh)
    h, c1, g, rtn, _ = ref.trunk(rest, xy, prep, tau)
    args = (rest, h, c1, g, tau, rtn, xy, prep, ref.zeros_mix_u())
    out0 = [np.asarray(o) for o in ref.tail(*args)]
    outf0 = [np.asarray(o) for o in ref.tail_fast(*args)]
    for name, extra, exact in (("tail_ce_wt", dict(tail_ce_wt=True), True),
                               ("tail_ce_wt+nr", dict(tail_ce_wt=True, tail_ce_nr=True), True),
                               ("tail_qkv_bwd_bf16", dict(tail_qkv_bwd_bf16=True), False),
                               ("tail_lin_bf16", dict(tail_lin_bf16=True), False)):
        got = ms2.MeshStep2(dataclasses.replace(base, **extra), consts, mesh)
        assert (got._ce_extra is not None) == ("wt" in name)
        out1 = [np.asarray(o) for o in got.tail(*args)]
        outf1 = [np.asarray(o) for o in got.tail_fast(*args)]
        if exact:
            for a, b in zip(out0 + outf0, out1 + outf1):
                np.testing.assert_array_equal(a, b)
            print(f"{name}: tail і tail_fast побітово як v3 (проводка сталих голови)")
        else:
            np.testing.assert_array_equal(out0[1][:, :1], out1[1][:, :1])        # втрата
            np.testing.assert_array_equal(out0[2], out1[2])                      # tau
            d0, d1 = out0[0].astype(np.float32), out1[0].astype(np.float32)
            rel = np.abs(d1 - d0).max() / np.abs(d0).max()
            frac = float(np.mean(d1 != d0))
            print(f"{name}: втрата і tau побітово; dh rel {rel:.2e}, змінених елементів {frac:.4f}")
            assert rel < 1e-2


if __name__ == "__main__":
    run()
    print("OK")
