NOTEBOOK = {
    'id': '01', 'slug': 'indexing_slicing',
    'title': 'Indexing & slicing',
    'intro': (
        "Slicing bugs are silent: `x[:-1:]` sliced your batch axis instead of time, "
        "and a scalar index quietly drops an axis a later op needed. Every exercise "
        "here is checked by value, not just shape — run the cell, get ✓ or a diagnosis.\n\n"
        "Rule of thumb to internalize: **a scalar index removes the axis, a slice keeps it.**"
    ),
    'sections': [
        {
            'md': "## Part A — warmup on a (2, 3, 4) tensor\n\nThink of `a` as (batch, rows, cols).",
            'setup': "a = jnp.arange(24).reshape(2, 3, 4)\nprint(a)",
            'exercises': [
                {'id': '1', 'md': "Extract the scalar value `17` with a single index expression.",
                 'starter': "out = ...   # TODO",
                 'solution': "out = a[1, 1, 1]"},
                {'id': '2', 'md': "The last column of every row, both batches → shape `(2, 3)`.",
                 'starter': "out = ...   # TODO",
                 'solution': "out = a[:, :, -1]"},
                {'id': '3', 'md': "The middle row of each batch → shape `(2, 4)`.",
                 'starter': "out = ...   # TODO",
                 'solution': "out = a[:, 1, :]"},
                {'id': '4', 'md': "Reverse the *row* axis (batches and columns untouched).",
                 'starter': "out = ...   # TODO",
                 'solution': "out = a[:, ::-1, :]"},
                {'id': '5', 'md': "Every other column → shape `(2, 3, 2)`. Use `...` so it works for any rank.",
                 'starter': "out = ...   # TODO",
                 'solution': "out = a[..., ::2]"},
            ],
        },
        {
            'md': (
                "## Part B — scalar vs slice: the axis-dropping rule\n\n"
                "`a[:, 0, :]` → `(2, 4)` but `a[:, 0:1, :]` → `(2, 1, 4)`. Same data, different rank. "
                "This is why your KV-cache write needed `k[:, :, 0, :]` — the scalar `pos` index dropped "
                "the time axis on the destination, so the value had to lose its too."
            ),
            'setup': None,
            'exercises': [
                {'id': '6', 'md': "Row 0 of each batch, *dropping* the row axis → `(2, 4)`.",
                 'starter': "out = ...   # TODO",
                 'solution': "out = a[:, 0, :]"},
                {'id': '7', 'md': "Row 0 of each batch, *keeping* the row axis → `(2, 1, 4)`.",
                 'starter': "out = ...   # TODO",
                 'solution': "out = a[:, 0:1, :]"},
                {'id': '8', 'md': ("`kv` has shape `(2, 4, 1, 8)` — a single-token projection, `bntj` with t=1. "
                                   "Squeeze away exactly the time axis → `(2, 4, 8)`."),
                 'starter': ("kv = jax.random.normal(jax.random.key(0), (2, 4, 1, 8))\n"
                             "out = ...   # TODO"),
                 'solution': ("kv = jax.random.normal(jax.random.key(0), (2, 4, 1, 8))\n"
                              "out = kv[:, :, 0, :]")},
                {'id': '9', 'md': ("The missing-comma trap (this exact bug shipped in your sampler). "
                                   "For `x` of shape `(6, 7, 8)`: store the shape of `x[:-1:]` in `s1` "
                                   "and the shape of `x[:, :-1]` in `s2` — as `np.array(...)` of the shape tuple. "
                                   "Predict both before running."),
                 'starter': ("x = jnp.zeros((6, 7, 8))\n"
                             "s1 = ...   # TODO: np.array of x[:-1:].shape\n"
                             "s2 = ...   # TODO: np.array of x[:, :-1].shape"),
                 'solution': ("x = jnp.zeros((6, 7, 8))\n"
                              "s1 = np.array(x[:-1:].shape)\n"
                              "s2 = np.array(x[:, :-1].shape)"),
                 'targets': ('s1', 's2')},
            ],
        },
        {
            'md': (
                "## Part C — Ellipsis counts from the RIGHT\n\n"
                "`t[..., i, :]` always targets the *second-to-last* axis, whatever the rank. "
                "That's convenient — until the layout changes and the same expression silently "
                "indexes a different axis."
            ),
            'setup': ("bntj = jax.random.normal(jax.random.key(1), (2, 3, 5, 4))   # batch, heads, time, dim\n"
                      "btnj = jnp.swapaxes(bntj, 1, 2)                             # batch, time, heads, dim"),
            'exercises': [
                {'id': '10', 'md': ("Write a function `f(t)` that takes the first element of the LAST axis, "
                                    "for any rank. Apply it to both `a` (rank 3) and `bntj` (rank 4)."),
                 'starter': ("def f(t):\n    return ...   # TODO\n\nout1 = f(a)\nout2 = f(bntj)"),
                 'solution': ("def f(t):\n    return t[..., 0]\n\nout1 = f(a)\nout2 = f(bntj)"),
                 'targets': ('out1', 'out2')},
                {'id': '11', 'md': ("Compute `bntj[..., 2, :]` and `btnj[..., 2, :]`. Both run without error "
                                    "and give valid shapes — but do they select the same data? "
                                    "(This is why the cache layout choice mattered.)"),
                 'starter': ("out1 = ...   # TODO: bntj[..., 2, :]\nout2 = ...   # TODO: btnj[..., 2, :]"),
                 'solution': ("out1 = bntj[..., 2, :]\nout2 = btnj[..., 2, :]"),
                 'targets': ('out1', 'out2')},
                {'id': '12', 'md': ("Fix it: index `btnj` explicitly so it selects the SAME data as "
                                    "`bntj[..., 2, :]` (time step 2 for every head)."),
                 'starter': "out = ...   # TODO: explicit indexing on btnj",
                 'solution': "out = btnj[:, 2, :, :]"},
            ],
        },
        {
            'md': ("## Part D — inserting axes with `None`\n\n"
                   "`None` (aka `jnp.newaxis`) inserts a length-1 axis — the tool for setting up "
                   "broadcasts deliberately instead of by accident."),
            'setup': "v = jnp.arange(5.0)",
            'exercises': [
                {'id': '13', 'md': "Turn `v` of shape `(5,)` into shape `(1, 5, 1)`.",
                 'starter': "out = ...   # TODO",
                 'solution': "out = v[None, :, None]"},
                {'id': '14', 'md': ("Build the boolean visibility row for query position 40 in a 63-slot window "
                                    "(`True` where slot `j <= 40`), shaped `(1, 1, 1, 63)` so it broadcasts "
                                    "against scores of shape `(B, n, 1, 63)`."),
                 'starter': "out = ...   # TODO",
                 'solution': "out = (jnp.arange(63) <= 40)[None, None, None, :]"},
            ],
        },
        {
            'md': "## Part E — steps and out-of-bounds",
            'setup': None,
            'exercises': [
                {'id': '15', 'md': "Every other row of `a`, reversed: step `-2` on the row axis → `(2, 2, 4)`.",
                 'starter': "out = ...   # TODO",
                 'solution': "out = a[:, ::-2, :]"},
                {'id': '16', 'md': ("Predict before running: what does JAX do with `a[0, 5]` (row index 5 of 3)? "
                                    "NumPy raises `IndexError`. JAX does something quieter — and it's the "
                                    "reason OOB bugs in jitted code never announce themselves."),
                 'starter': ("print('jax   a[0, 5]    →', a[0, 5], '   (clamped to the last row — no error!)')\n"
                             "try:\n    np.asarray(a)[0, 5]\n"
                             "except IndexError:\n    print('numpy a[0, 5]    → IndexError')\n"
                             "print('jax   a[:, 5:99] → shape', a[:, 5:99].shape, '  (silently empty)')"),
                 'solution': ("print('jax   a[0, 5]    →', a[0, 5], '   (clamped to the last row — no error!)')\n"
                              "try:\n    np.asarray(a)[0, 5]\n"
                              "except IndexError:\n    print('numpy a[0, 5]    → IndexError')\n"
                              "print('jax   a[:, 5:99] → shape', a[:, 5:99].shape, '  (silently empty)')"),
                 'no_check': True},
            ],
        },
    ],
}
