"""Parity of the Trainium local-attention path in f32 and bf16."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import jax
import jax.numpy as jnp

from memarch_jax import attn


def relative_max(a, b):
    a, b = a.astype(jnp.float32), b.astype(jnp.float32)
    return float(jnp.max(jnp.abs(a - b)) / (jnp.max(jnp.abs(b)) + 1e-30))


def measure(impl, q, k, v, ct, window, split):
    def loss(q_, k_, v_):
        out = attn.local_attention(q_, k_, v_, window, impl, block_r=split)
        return (out.astype(jnp.float32) * ct.astype(jnp.float32)).sum(), out

    return jax.jit(jax.value_and_grad(loss, argnums=(0, 1, 2), has_aux=True))(q, k, v)


def main():
    # Production-shaped head dimension, sharp scores with underflow, and dense fallback.
    cases = ((128, 32, 256, 4, 1.0), (132, 44, 32, 4, 16.0), (62, 31, 32, 4, 1.0))
    for dtype in (jnp.float32, jnp.bfloat16):
        for length, window, head_dim, split, scale in cases:
            keys = jax.random.split(jax.random.PRNGKey(length), 4)
            shape = (2, 3, length, head_dim)
            q, k, v, ct = (jax.random.normal(key, shape) for key in keys)
            q, k = ((t * scale).astype(dtype) for t in (q, k))
            v = v.astype(dtype)
            ct = (ct * 1e-8).astype(dtype)
            (loss, out), grads = measure("block3", q, k, v, ct, window, split)
            (reference_loss, reference_out), reference_grads = measure("block2", q, k, v, ct, window, split)
            (_, dense_out), dense_grads = measure("dense", q, k, v, ct, window, split)
            loss_err = relative_max(loss, reference_loss)
            out_err = relative_max(out, reference_out)
            grad_err = max(relative_max(a, b) for a, b in zip(grads, reference_grads))
            dense_grad_err = max(relative_max(a, b) for a, b in zip(grads, dense_grads))
            print(f"{dtype.__name__} T={length} W={window} hd={head_dim}: "
                  f"loss {loss_err:.2e}, output {out_err:.2e}, gradient {grad_err:.2e}, "
                  f"gradient vs dense {dense_grad_err:.2e}")
            assert loss_err <= (3e-5 if dtype == jnp.float32 else 5e-3)
            assert max(out_err, relative_max(out, dense_out)) <= (3e-6 if dtype == jnp.float32 else 5e-3)
            assert grad_err <= (3e-4 if dtype == jnp.float32 else 5e-3)
            assert dense_grad_err <= (5e-6 if dtype == jnp.float32 else 2e-3)


if __name__ == "__main__":
    main()
