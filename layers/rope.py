import jax
import jax.numpy as jnp

class Rope:
    def __init__(self, d_head, max_seq_len):
        self.d_head = d_head

        theta = 10000 ** (-2 * (jnp.arange(d_head // 2)) / d_head)
        positions = jnp.arange(max_seq_len).reshape(-1, 1)
        self.cos = jnp.cos(positions * theta)
        self.sin = jnp.sin(positions * theta)

    def __call__(self, x, *, positions=None):
        if positions is None:
            positions = jnp.arange(x.shape[-2])
        cos = self.cos[positions]
        sin = self.sin[positions]
        x1, x2 = jnp.split(x, 2, axis=-1)
        return jnp.concatenate([
            x1 * cos - x2 * sin,
            x1 * sin + x2 * cos
        ], axis=-1)
