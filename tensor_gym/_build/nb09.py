NOTEBOOK = {
    'id': '09', 'slug': 'bug_hunt',
    'title': 'Bug hunt (capstone II)',
    'intro': (
        "Every cell below RUNS WITHOUT ERROR and produces a wrong answer. Each is a bug that "
        "actually shipped — most of them in your own repo this month. Fix the code until the "
        "check passes. Don't just make it pass: name the failure mode out loud first."
    ),
    'sections': [
        {
            'md': "## Shared setup",
            'setup': (
                "B, T, C, N, J = 2, 5, 6, 3, 4\n"
                "x = jax.random.normal(jax.random.key(0), (B, T, C))\n"
                "W = jax.random.normal(jax.random.key(1), (N, C, J))\n"
                "mask = jnp.triu(jnp.ones((T, T)), k=1).astype(bool)\n"
                "scores4 = jax.random.normal(jax.random.key(2), (B, N, 1, T))\n"
                "theta = 10000 ** (-2 * jnp.arange(J // 2) / J)\n"
                "cos = jnp.cos(jnp.arange(T)[:, None] * theta)\n"
                "sin = jnp.sin(jnp.arange(T)[:, None] * theta)\n"
                "def rope(t, positions=None):\n"
                "    if positions is None:\n"
                "        positions = jnp.arange(t.shape[-2])\n"
                "    c, s = cos[positions], sin[positions]\n"
                "    t1, t2 = jnp.split(t, 2, axis=-1)\n"
                "    return jnp.concatenate([t1 * c - t2 * s, t1 * s + t2 * c], axis=-1)\n"
                "logits = jax.random.normal(jax.random.key(3), (4, 7))"
            ),
            'exercises': [
                {'id': '1', 'md': ("**The prefill sum.** Intent: the LAST position's per-head projection, "
                                   "shape `(B, N, J)`. This version sums all 5 positions instead."),
                 'starter': "out = jnp.einsum('btc,ncj->bnj', x, W)   # BUG",
                 'solution': "out = jnp.einsum('btc,ncj->bntj', x, W)[:, :, -1, :]"},
                {'id': '2', 'md': ("**The mask broadcast.** Intent: mask decode scores `(B, N, 1, T)` with "
                                   "visibility row for query position 3 → same shape out. This version "
                                   "silently produces `(B, N, T, T)`."),
                 'starter': "out = jnp.where(mask, -1e9, scores4)   # BUG",
                 'solution': "out = jnp.where(mask[jnp.array([3])], -1e9, scores4)"},
                {'id': '3', 'md': ("**The missing comma.** Intent: the last TIME step, axis kept → `(B, 1, C)`. "
                                   "This version slices the batch axis."),
                 'starter': "out = x[:-1:]   # BUG",
                 'solution': "out = x[:, -1:, :]"},
                {'id': '4', 'md': ("**The clamped gather.** Intent: the RoPE cos row for query position 4 "
                                   "(shape `(2,)`). This version pre-slices to the query's length 1, so the "
                                   "gather clamps to row 0 — silently."),
                 'starter': ("q_len = 1\nc = cos[:q_len]\nout = c[4]   # BUG"),
                 'solution': "out = cos[4]"},
                {'id': '5', 'md': ("**The discarded write.** Intent: `buf` with slot 2 set to 7. "
                                   "`.at[].set()` returns a new array — this one vanished."),
                 'starter': ("buf = jnp.zeros(5)\nbuf.at[2].set(7.0)   # BUG\nout = buf"),
                 'solution': ("buf = jnp.zeros(5)\nbuf = buf.at[2].set(7.0)\nout = buf")},
                {'id': '6', 'md': ("**The double rotation.** Intent: rotated keys for scoring. But this cache "
                                   "stored keys ALREADY rotated, then rotates again on read — offsets "
                                   "compound. (The bug your parity test caught for real.) Fix: store raw, "
                                   "rotate once."),
                 'starter': ("k_all = jnp.einsum('btc,ncj->bntj', x, W)\n"
                             "k_cached = rope(k_all)     # BUG: rotated before caching\n"
                             "out = rope(k_cached)       # ...and again on read"),
                 'solution': ("k_all = jnp.einsum('btc,ncj->bntj', x, W)\n"
                              "out = rope(k_all)")},
                {'id': '7', 'md': ("**The overflow.** Intent: log-probabilities of `logits * 200`, all finite. "
                                   "The naive formula overflows to `inf/nan`. Stabilize it."),
                 'starter': ("L = logits * 200\n"
                             "out = jnp.log(jnp.exp(L) / jnp.exp(L).sum(-1, keepdims=True))   # BUG"),
                 'solution': ("L = logits * 200\n"
                              "shifted = L - L.max(-1, keepdims=True)\n"
                              "out = shifted - jnp.log(jnp.exp(shifted).sum(-1, keepdims=True))")},
                {'id': '8', 'md': ("**The wrong axis.** Intent: LayerNorm over the FEATURE axis of `(B, T, C)`. "
                                   "This normalizes over time — plausible outputs, wrong model."),
                 'starter': ("mu = x.mean(axis=1, keepdims=True)                     # BUG\n"
                             "var = ((x - mu) ** 2).mean(axis=1, keepdims=True)      # BUG\n"
                             "out = (x - mu) / jnp.sqrt(var + 1e-9)"),
                 'solution': ("mu = x.mean(axis=-1, keepdims=True)\n"
                              "var = ((x - mu) ** 2).mean(axis=-1, keepdims=True)\n"
                              "out = (x - mu) / jnp.sqrt(var + 1e-9)")},
                {'id': '9', 'md': ("**The reshape head-split.** Intent: `(B, T, N*J)` → `(B, N, T, J)` with "
                                   "each head's features intact. Bare reshape regroups the buffer instead."),
                 'starter': ("xh = jax.random.normal(jax.random.key(4), (B, T, N * J))\n"
                             "out = xh.reshape(B, N, T, J)   # BUG"),
                 'solution': ("xh = jax.random.normal(jax.random.key(4), (B, T, N * J))\n"
                              "out = xh.reshape(B, T, N, J).transpose(0, 2, 1, 3)")},
                {'id': '10', 'md': ("**The truthiness trap.** Intent: `mode(None)` → `'no-cache'`, anything "
                                    "else (INCLUDING an empty dict) → `'cache'`. `not cache` conflates "
                                    "`None` with `{}` — your `if not cache:` bug."),
                 'starter': ("def mode(cache):\n"
                             "    return 'no-cache' if not cache else 'cache'   # BUG\n"
                             "out = np.array([mode(None), mode({}), mode({'k': 1})])"),
                 'solution': ("def mode(cache):\n"
                              "    return 'no-cache' if cache is None else 'cache'\n"
                              "out = np.array([mode(None), mode({}), mode({'k': 1})])")},
            ],
        },
    ],
}
