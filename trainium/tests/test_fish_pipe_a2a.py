"""--fish_pipe_a2a (обмін по експертах) і --fish_ddn_x3: паритет із наявним шляхом на CPU, W=2, El=2."""
import dataclasses
import os
import sys

os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=2"
os.environ["JAX_PLATFORMS"] = "cpu"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import jax
import numpy as np

from memarch_jax import model
from trn import bench_trn as bt, hostprep, main5, meshstep as ms, meshstep2 as ms2
from trn.bench2 import VARIANTS
from jax.sharding import PartitionSpec as P
from test_fish_fast_bwd import assert_same_bits, relative_error


def run(local_norm, save_ye, remat, cap_on):
    mesh = ms.make_mesh(jax.devices()[:2])
    cfg = bt.make_cfg("small", B=1, T=128, M=2, E=4, hf=96, dtype="bf16",
                      extra=dict(main5.cfg_extra(remind=False), **VARIANTS["t1f_tail_compact"]))
    cfg = dataclasses.replace(cfg, d=64, head_dim=32, V=512, short_v=128, ce_chunk=128,
                              fish_out_cap=1.5 if cap_on else 0.0, fish_out_cap_p=2.0, fish_out_cap_ref="mid",
                              fish_remat=remat, mix_ctx=True, fish_fast_bwd=True, fish_save_ye=save_ye,
                              fish_local_norm=local_norm)
    consts, lt = bt.make_consts(cfg)
    params = model.init_params(jax.random.PRNGKey(9), cfg, lt)
    rng = np.random.default_rng(79)
    xy = rng.integers(4, cfg.V - 1, (2, cfg.T + 1), dtype=np.int32)
    xy[:, cfg.T // 2] = bt.EOS
    prep = hostprep.induct_parallel(xy[:, :-1], cfg.V, consts["lock_bucket"], threads=2)
    xy, prep = ms.put(xy, mesh, P(ms.AX)), ms.put(prep, mesh, P(ms.AX))
    rest = ms.put({k: v for k, v in params.items() if k not in ("fish", "fish_moe_router")}, mesh, P())
    layer = ms.put({k: v[:4] for k, v in params["fish"].items()}, mesh, P(ms.AX))
    router = ms.put(params["fish_moe_router"][0].astype(cfg.cdt), mesh, P())
    tau = ms.put(model.init_tau(cfg), mesh, P())
    capr = ms.put(np.array([0.05], np.float32), mesh, P())
    ref = ms2.MeshStep2(cfg, consts, mesh)
    new = ms2.MeshStep2(dataclasses.replace(cfg, fish_pipe_a2a=True), consts, mesh)
    x3 = ms2.MeshStep2(dataclasses.replace(cfg, fish_ddn_x3=True), consts, mesh)
    h = ref.trunk_h(rest, xy, prep, tau)[0]
    dh = ms.put(rng.standard_normal(h.shape, dtype=np.float32).astype(h.dtype), mesh, P(ms.AX))
    for fw, bw in (("fish", "fish_bwd"), ("fish_first", "fish_bwd_first")):
        if getattr(ref, fw) is None:
            continue
        a = getattr(ref, fw)(layer, router, h, xy, capr)
        b = getattr(new, fw)(layer, router, h, xy, capr)
        assert_same_bits(b, a)
        ga = getattr(ref, bw)(layer, router, h, xy, dh, a[3])
        gb = getattr(new, bw)(layer, router, h, xy, dh, b[3])
        assert_same_bits(gb, ga)
        gx = getattr(x3, bw)(layer, router, h, xy, dh, a[3])
        same = [k for k in ga[0] if k != "down"]
        assert_same_bits([gx[0][k] for k in same] + list(gx[1:2]), [ga[0][k] for k in same] + list(ga[1:2])) \
            if bw == "fish_bwd_first" else None
        err = relative_error(gx[0]["down"], ga[0]["down"])
        print(f"{fw}: pipe bitwise OK; x3 d_down rel vs f32 {err:.2e}")
        assert err < 1e-2
    print(f"local_norm={local_norm} save_ye={save_ye} remat={remat} cap={cap_on} OK")


if __name__ == "__main__":
    run(True, True, False, True)
    run(False, False, True, True)
    run(True, False, False, False)
    print("OK")
