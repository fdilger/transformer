NOTEBOOK = {
    'id': '04', 'slug': 'reductions',
    'title': 'Reductions, softmax & take_along_axis',
    'intro': (
        "Reductions collapse axes; the bug surface is WHICH axis and whether the result keeps "
        "its rank. This notebook builds up the exact ops in your model: stable softmax, stable "
        "log-softmax (the fix from utils.py), LayerNorm, and cross-entropy via `take_along_axis`."
    ),
    'sections': [
        {
            'md': "## Part A — axis drills",
            'setup': "logits = jax.random.normal(jax.random.key(0), (4, 7))",
            'exercises': [
                {'id': '1', 'md': "Sum of everything in `logits` (a scalar).",
                 'starter': "out = ...   # TODO",
                 'solution': "out = logits.sum()"},
                {'id': '2', 'md': "Column sums → shape `(7,)`. (Which axis disappears?)",
                 'starter': "out = ...   # TODO",
                 'solution': "out = logits.sum(axis=0)"},
                {'id': '3', 'md': "Per-row max AND its index: `out1` the values `(4,)`, `out2` the argmax `(4,)`.",
                 'starter': "out1 = ...   # TODO\nout2 = ...   # TODO",
                 'solution': "out1 = logits.max(axis=-1)\nout2 = logits.argmax(axis=-1)",
                 'targets': ('out1', 'out2')},
                {'id': '4', 'md': ("Mean over ALL axes except heads: `h` is `(B, N, T, J)` = `(2, 3, 5, 4)`; "
                                   "produce per-head means, shape `(3,)`."),
                 'starter': ("h = jax.random.normal(jax.random.key(1), (2, 3, 5, 4))\n"
                             "out = ...   # TODO"),
                 'solution': ("h = jax.random.normal(jax.random.key(1), (2, 3, 5, 4))\n"
                              "out = h.mean(axis=(0, 2, 3))")},
            ],
        },
        {
            'md': ("## Part B — softmax and log-softmax, stable\n\n"
                   "Subtract the row max first: `exp` of anything ≥ ~90 overflows float32. "
                   "Your original `log_softmax` in utils.py skipped this — that was a real bug."),
            'setup': "big = logits * 200   # large enough to overflow a naive exp",
            'exercises': [
                {'id': '5', 'md': ("Stable softmax over the last axis of `big`, from scratch "
                                   "(no `jax.nn`). All outputs finite, rows sum to 1."),
                 'starter': "out = ...   # TODO",
                 'solution': ("shifted = big - big.max(axis=-1, keepdims=True)\n"
                              "out = jnp.exp(shifted) / jnp.exp(shifted).sum(axis=-1, keepdims=True)")},
                {'id': '6', 'md': ("Stable log-softmax from scratch. Hint: `log(exp(z)/sum) = z - log(sum)` — "
                                   "never exponentiate then log."),
                 'starter': "out = ...   # TODO",
                 'solution': ("shifted = big - big.max(axis=-1, keepdims=True)\n"
                              "out = shifted - jnp.log(jnp.exp(shifted).sum(axis=-1, keepdims=True))")},
            ],
        },
        {
            'md': ("## Part C — take_along_axis: reduce with indices\n\n"
                   "`take_along_axis(a, idx, axis)` gathers per-row elements chosen by an index array. "
                   "It's how your `crossentropy` in utils.py picks out the target token's log-prob."),
            'setup': "targets_ids = jnp.array([2, 0, 5, 1])",
            'exercises': [
                {'id': '7', 'md': ("Gather each row's max via its argmax with `take_along_axis` — the result "
                                   "must equal `logits.max(-1)`. Mind the index shape: it needs the axis kept."),
                 'starter': "idx = logits.argmax(axis=-1)\nout = ...   # TODO",
                 'solution': ("idx = logits.argmax(axis=-1)\n"
                              "out = jnp.take_along_axis(logits, idx[:, None], axis=-1)[:, 0]")},
                {'id': '8', 'md': ("Cross-entropy for integer targets, from scratch: mean over the batch of "
                                   "`-log_softmax(logits)[row, target]`. Use `jax.nn.log_softmax` + "
                                   "`take_along_axis`. Scalar out."),
                 'starter': "out = ...   # TODO",
                 'solution': ("lp = jax.nn.log_softmax(logits, axis=-1)\n"
                              "out = -jnp.take_along_axis(lp, targets_ids[:, None], axis=-1).mean()")},
            ],
        },
        {
            'md': "## Part D — normalization & masking patterns from your model",
            'setup': ("xln = jax.random.normal(jax.random.key(2), (2, 5, 8)) * 3 + 1\n"
                      "tok_vals = jax.random.normal(jax.random.key(3), (2, 6))\n"
                      "valid = jnp.array([[1, 1, 1, 1, 0, 0], [1, 1, 0, 0, 0, 0]], dtype=bool)"),
            'exercises': [
                {'id': '9', 'md': ("LayerNorm forward on `xln` over the LAST axis (eps `1e-9`, no gamma/beta): "
                                   "center, then divide by `sqrt(var + eps)`. This is your "
                                   "`normalization/layer_norm.py`."),
                 'starter': "out = ...   # TODO",
                 'solution': ("mu = xln.mean(axis=-1, keepdims=True)\n"
                              "var = ((xln - mu) ** 2).mean(axis=-1, keepdims=True)\n"
                              "out = (xln - mu) / jnp.sqrt(var + 1e-9)")},
                {'id': '10', 'md': ("Masked mean: average `tok_vals` over only the `valid` positions, "
                                    "per row → shape `(2,)`. (The padding-aware loss pattern.)"),
                 'starter': "out = ...   # TODO",
                 'solution': "out = (tok_vals * valid).sum(axis=-1) / valid.sum(axis=-1)"},
                {'id': '11', 'md': ("Token histogram: `ids` below contains token ids in `[0, 5)`. "
                                    "Count occurrences of each id → shape `(5,)`. "
                                    "(`jnp.bincount(..., length=5)` or the one-hot-sum trick.)"),
                 'starter': ("ids = jnp.array([0, 2, 2, 4, 1, 2, 0, 4, 4, 4])\n"
                             "out = ...   # TODO"),
                 'solution': ("ids = jnp.array([0, 2, 2, 4, 1, 2, 0, 4, 4, 4])\n"
                              "out = jnp.bincount(ids, length=5)")},
                {'id': '12', 'md': "Top-3 values of a vector, descending. (`jnp.sort` then slice — mind the order.)",
                 'starter': ("v = jax.random.normal(jax.random.key(4), (10,))\n"
                             "out = ...   # TODO"),
                 'solution': ("v = jax.random.normal(jax.random.key(4), (10,))\n"
                              "out = jnp.sort(v)[::-1][:3]")},
            ],
        },
    ],
}
