NOTEBOOK = {
    'id': '03', 'slug': 'broadcasting',
    'title': 'Broadcasting',
    'intro': (
        "Broadcasting aligns shapes from the RIGHT and expands length-1 axes for free. "
        "It's what makes `x - x.mean(-1, keepdims=True)` work — and it's also what let a "
        "`(63, 63)` mask silently blow up `(B, n, 1, 63)` scores into `(B, n, 63, 63)` in your "
        "KV cache. The skill: predict the output shape before running, every time."
    ),
    'sections': [
        {
            'md': ("## Part A — predict the broadcast shape\n\n"
                   "Rules: align right; each axis pair must be equal, or one of them 1 (which stretches); "
                   "missing leading axes count as 1. Store your PREDICTION as `np.array((...))` — "
                   "then verify with `np.broadcast_shapes` after the check."),
            'setup': None,
            'exercises': [
                {'id': '1', 'md': "Shapes `(3, 1, 5)` and `(4, 5)` — result shape?",
                 'starter': "out = ...   # TODO: np.array of predicted shape",
                 'solution': "out = np.array((3, 4, 5))"},
                {'id': '2', 'md': "Shapes `(8, 1)` and `(1, 7)` — result shape?",
                 'starter': "out = ...   # TODO",
                 'solution': "out = np.array((8, 7))"},
                {'id': '3', 'md': ("Shapes `(2, 3)` and `(3, 2)` — predict, then run. "
                                   "Not everything broadcasts."),
                 'starter': ("try:\n    print(np.broadcast_shapes((2, 3), (3, 2)))\n"
                             "except ValueError as e:\n    print('ValueError:', e)"),
                 'solution': ("try:\n    print(np.broadcast_shapes((2, 3), (3, 2)))\n"
                              "except ValueError as e:\n    print('ValueError:', e)"),
                 'no_check': True},
            ],
        },
        {
            'md': "## Part B — keepdims and normalization patterns",
            'setup': "L = jax.random.normal(jax.random.key(0), (4, 6))",
            'exercises': [
                {'id': '4', 'md': ("Row means twice: `out1` without keepdims → `(4,)`, "
                                   "`out2` with keepdims → `(4, 1)`. Only one of them can be "
                                   "subtracted from `L` the way you intend."),
                 'starter': "out1 = ...   # TODO\nout2 = ...   # TODO",
                 'solution': "out1 = L.mean(axis=-1)\nout2 = L.mean(axis=-1, keepdims=True)",
                 'targets': ('out1', 'out2')},
                {'id': '5', 'md': "Center each ROW of `L` to mean 0 (one line, no loops).",
                 'starter': "out = ...   # TODO",
                 'solution': "out = L - L.mean(axis=-1, keepdims=True)"},
                {'id': '6', 'md': "Standardize each COLUMN: subtract column mean, divide by column std.",
                 'starter': "out = ...   # TODO",
                 'solution': "out = (L - L.mean(axis=0)) / L.std(axis=0)"},
            ],
        },
        {
            'md': (
                "## Part C — the silent-expansion trap (your mask bug, reconstructed)\n\n"
                "Decode-time scores are `(B, n, 1, T)`; the training mask is `(T, T)`. "
                "`jnp.where(mask, -1e9, scores)` does not error — it broadcasts."
            ),
            'setup': ("T = 6\nmask = jnp.triu(jnp.ones((T, T)), k=1).astype(bool)\n"
                      "pos = 3\nscores = jax.random.normal(jax.random.key(1), (2, 3, 1, T))"),
            'exercises': [
                {'id': '7', 'md': ("Predict the shape of `jnp.where(mask, -1e9, scores)` and store it as "
                                   "`np.array((...))`. Work it out from the alignment rules — "
                                   "then be appropriately horrified."),
                 'starter': "out = ...   # TODO: predicted shape as np.array",
                 'solution': "out = np.array((2, 3, 6, 6))"},
                {'id': '8', 'md': ("Now do it right: mask the scores for query position `pos` using "
                                   "row `pos` of the mask, producing shape `(2, 3, 1, 6)` "
                                   "(use `-1e9` as the masked value)."),
                 'starter': "out = ...   # TODO",
                 'solution': "out = jnp.where(mask[pos][None, None, None, :], -1e9, scores)"},
            ],
        },
        {
            'md': "## Part D — deliberate broadcasting: pairwise patterns",
            'setup': ("pts = jax.random.normal(jax.random.key(2), (5, 2))\n"
                      "u = jnp.arange(3.0)\nw = jnp.arange(4.0)"),
            'exercises': [
                {'id': '9', 'md': "All pairwise differences of `pts`: shape `(5, 5, 2)` where `[i, j] = pts[i] - pts[j]`.",
                 'starter': "out = ...   # TODO",
                 'solution': "out = pts[:, None, :] - pts[None, :, :]"},
                {'id': '10', 'md': "Outer product of `u` and `w` via broadcasting (no einsum, no outer).",
                 'starter': "out = ...   # TODO",
                 'solution': "out = u[:, None] * w[None, :]"},
                {'id': '11', 'md': "Full euclidean distance matrix of `pts`, shape `(5, 5)`, one expression.",
                 'starter': "out = ...   # TODO",
                 'solution': "out = jnp.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1))"},
                {'id': '12', 'md': ("Per-sequence temperature: `logits` is `(4, 7)`, `temps` is `(4,)`. "
                                    "Divide each row by its own temperature. Note why `logits / temps` "
                                    "alone errors — the alignment is from the right."),
                 'starter': ("logits = jax.random.normal(jax.random.key(3), (4, 7))\n"
                             "temps = jnp.array([0.5, 1.0, 2.0, 4.0])\n"
                             "out = ...   # TODO"),
                 'solution': ("logits = jax.random.normal(jax.random.key(3), (4, 7))\n"
                              "temps = jnp.array([0.5, 1.0, 2.0, 4.0])\n"
                              "out = logits / temps[:, None]")},
            ],
        },
    ],
}
