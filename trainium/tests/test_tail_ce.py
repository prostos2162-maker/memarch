"""Паритет CE хвоста для короткого словника, top-k і рідкісних слів."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import jax
import jax.numpy as jnp
import numpy as np

from memarch_jax import ce


def assert_same(expected, actual):
    for a, b in zip(jax.tree.leaves(expected), jax.tree.leaves(actual), strict=True):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def check(dtype):
    rng = np.random.default_rng(12)
    n, d, vocab, short, ch = 1900, 64, 48, 16, 17
    counts = np.r_[np.arange(short, 0, -1), np.zeros(vocab - short, np.int32)]
    sc = ce.short_consts(counts, vocab, short, rare_cap=0.92)
    h = jnp.asarray(rng.standard_normal((n, d)), dtype)
    w = jnp.asarray(rng.standard_normal((vocab, d)) * d ** -0.5, dtype)
    g = jnp.asarray(rng.standard_normal(n), jnp.float32)
    prio = jnp.asarray(rng.integers(0, 2, n, dtype=np.int8))

    def loss(gather, cap):
        def value(h, w, y):
            lp, stats, top = ce.short_logp(h, w, y, sc, ch, prio=prio, topk=3, want_lse=True,
                                          gather_bwd=gather, rare_capacity=cap)
            return (lp * g).sum() + (top[-1][:, 0] * g / 13).sum(), (lp, stats, top)
        return value

    modes = ((False, None), (True, None), (False, 1536), (True, 1536))
    fn = [loss(*mode) for mode in modes]
    frozen = [jax.jit(jax.value_and_grad(f, has_aux=True)) for f in fn]
    trainable = [jax.jit(jax.value_and_grad(fn[i], argnums=(0, 1), has_aux=True)) for i in (0, 1)]
    for count in (0, 1000, 1536, 1800):
        target = rng.integers(0, short, n, dtype=np.int32)
        target[rng.permutation(n)[:count]] = rng.integers(short, vocab - 1, count, dtype=np.int32)
        y = jnp.asarray(target)
        expected = frozen[0](h, w, y)
        candidates = frozen[1:] if count <= 1536 else frozen[1:2]
        for candidate in candidates:
            assert_same(expected, candidate(h, w, y))
        assert_same(trainable[0](h, w, y), trainable[1](h, w, y))
    print(f"{dtype}: точний паритет loss, logp, top-k, dh, статистик і dW для повної місткості")


if __name__ == "__main__":
    for dtype in (jnp.float32, jnp.bfloat16):
        check(dtype)
