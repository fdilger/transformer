NOTEBOOK = {
    'id': '05', 'slug': 'gather_scatter_at',
    'title': 'Gather, scatter & .at[]',
    'intro': (
        "Reading with index arrays (gather) and functionally writing with `.at[]` (scatter) — "
        "the mechanics your KV cache runs on. Includes the two JAX out-of-bounds behaviors you "
        "met the hard way: gathers CLAMP, scatters DROP. Neither raises."
    ),
    'sections': [
        {
            'md': "## Part A — gathering rows\n\n`table` plays the role of an embedding matrix or a RoPE cos table.",
            'setup': "table = jnp.arange(50.0).reshape(10, 5)   # (vocab_or_positions, dim)",
            'exercises': [
                {'id': '1', 'md': "Rows for ids `[3, 3, 7]` → shape `(3, 5)`. Repeats are fine — it's a gather.",
                 'starter': "ids = jnp.array([3, 3, 7])\nout = ...   # TODO",
                 'solution': "ids = jnp.array([3, 3, 7])\nout = table[ids]"},
                {'id': '2', 'md': ("Your `Embedding` class does `one_hot @ table`. Show it's the same gather: "
                                   "`out1` via indexing, `out2` via `jax.nn.one_hot(ids, 10) @ table`."),
                 'starter': "ids = jnp.array([3, 3, 7])\nout1 = ...   # TODO\nout2 = ...   # TODO",
                 'solution': ("ids = jnp.array([3, 3, 7])\nout1 = table[ids]\n"
                              "out2 = jax.nn.one_hot(ids, 10) @ table"),
                 'targets': ('out1', 'out2')},
                {'id': '3', 'md': ("The decode-RoPE gather: fetch position 2's row but KEEP the row axis "
                                   "→ `(1, 5)`. Use an index ARRAY, not a slice — this is what works "
                                   "with a traced `pos` under jit."),
                 'starter': "out = ...   # TODO",
                 'solution': "out = table[jnp.array([2])]"},
                {'id': '4', 'md': "Paired indexing: the diagonal of `m` via two index arrays `m[rows, cols]`.",
                 'starter': ("m = jnp.arange(16.0).reshape(4, 4)\nout = ...   # TODO"),
                 'solution': ("m = jnp.arange(16.0).reshape(4, 4)\n"
                              "out = m[jnp.arange(4), jnp.arange(4)]")},
                {'id': '5', 'md': ("Out-of-bounds gather: `table[jnp.array([99])]`. Predict what comes back "
                                   "(NumPy would raise; JAX does not). Store it."),
                 'starter': "out = ...   # TODO: literally index with [99] and see",
                 'solution': "out = table[jnp.array([99])]"},
            ],
        },
        {
            'md': ("## Part B — functional writes with .at[]\n\n"
                   "`.at[idx].set(v)` returns a NEW array — the original is untouched. Forgetting to "
                   "reassign is a silent no-op (your cache did exactly this once)."),
            'setup': "buf = jnp.zeros((2, 3, 6, 4))   # a mini KV cache: (B, N, T, J)",
            'exercises': [
                {'id': '6', 'md': ("The cache write: `knew` is `(2, 3, 1, 4)` — one new token. Write it into "
                                   "time slot 2 of `buf`. Remember: the scalar index drops the time axis on "
                                   "the destination, so squeeze the value."),
                 'starter': ("knew = jax.random.normal(jax.random.key(1), (2, 3, 1, 4))\n"
                             "out = ...   # TODO: buf with slot 2 filled"),
                 'solution': ("knew = jax.random.normal(jax.random.key(1), (2, 3, 1, 4))\n"
                              "out = buf.at[:, :, 2, :].set(knew[:, :, 0, :])")},
                {'id': '7', 'md': ("Scatter-ADD with duplicate indices: start from `jnp.zeros(5)`, add 1 at "
                                   "indices `[1, 1, 3]` → `[0, 2, 0, 1, 0]`. (`.set` would lose one of the 1s.)"),
                 'starter': "z = jnp.zeros(5)\nout = ...   # TODO",
                 'solution': "z = jnp.zeros(5)\nout = z.at[jnp.array([1, 1, 3])].add(1.0)"},
                {'id': '8', 'md': ("Out-of-bounds scatter: set index 99 of `jnp.zeros(5)` to 5.0. "
                                   "Predict the result. (Contrast with the gather in A.5 — "
                                   "this is the asymmetry that can eat cache writes.)"),
                 'starter': "z = jnp.zeros(5)\nout = ...   # TODO",
                 'solution': "z = jnp.zeros(5)\nout = z.at[jnp.array([99])].set(5.0)"},
                {'id': '9', 'md': ("Ring-buffer write: window `W = 5`, logical position `pos = 13`. "
                                   "Write `9.0` at the WRAPPED slot of `ring` (which slot is that?)."),
                 'starter': "ring = jnp.zeros(5)\npos = 13\nout = ...   # TODO",
                 'solution': "ring = jnp.zeros(5)\npos = 13\nout = ring.at[pos % 5].set(9.0)"},
            ],
        },
        {
            'md': "## Part C — roll, build-a-one-hot, where",
            'setup': ("cache = jnp.arange(2 * 1 * 5 * 3.0).reshape(2, 1, 5, 3)"),
            'exercises': [
                {'id': '10', 'md': ("The sliding-window step from your sampler: roll `cache` left along the "
                                    "TIME axis (axis 2), then overwrite the last slot with `-1.0` everywhere."),
                 'starter': "out = ...   # TODO",
                 'solution': ("rolled = jnp.roll(cache, -1, axis=2)\n"
                              "out = rolled.at[:, :, -1, :].set(-1.0)")},
                {'id': '11', 'md': ("Build one-hot by hand: `ids` `(6,)` in vocab 4 → float `(6, 4)` via a "
                                    "broadcasted `==` comparison. Check equals `jax.nn.one_hot`."),
                 'starter': "ids = jnp.array([0, 3, 1, 1, 2, 0])\nout = ...   # TODO",
                 'solution': ("ids = jnp.array([0, 3, 1, 1, 2, 0])\n"
                              "out = (ids[:, None] == jnp.arange(4)[None, :]).astype(jnp.float32)")},
                {'id': '12', 'md': ("Conditional overwrite without `.at`: zero out all negative entries of `w` "
                                    "with `jnp.where` (the masking idiom from attention)."),
                 'starter': ("w = jax.random.normal(jax.random.key(2), (3, 4))\nout = ...   # TODO"),
                 'solution': ("w = jax.random.normal(jax.random.key(2), (3, 4))\n"
                              "out = jnp.where(w < 0, 0.0, w)")},
            ],
        },
    ],
}
