NOTEBOOK = {
    'id': '02', 'slug': 'reshape_transpose',
    'title': 'Reshape & transpose',
    'intro': (
        "`reshape` regroups a flat sequence of values; `transpose` reorders axes and MOVES data. "
        "Confusing them produces correctly-shaped garbage — the classic case is splitting attention "
        "heads with a bare reshape. By the end you'll prove to yourself why `(B,T,C) → reshape → (B,N,T,J)` "
        "is wrong and `reshape → transpose` is right."
    ),
    'sections': [
        {
            'md': "## Part A — reshape mechanics (row-major order)",
            'setup': "r = jnp.arange(12)",
            'exercises': [
                {'id': '1', 'md': "Reshape `r` to `(3, 4)`.",
                 'starter': "out = ...   # TODO",
                 'solution': "out = r.reshape(3, 4)"},
                {'id': '2', 'md': ("Row-major intuition: after `r.reshape(3, 4)`, which values are in row 1? "
                                   "Extract that row. Predict before running."),
                 'starter': "out = ...   # TODO",
                 'solution': "out = r.reshape(3, 4)[1]"},
                {'id': '3', 'md': ("`reshape(4, 3)` vs `.T` on the `(3, 4)` matrix — both give shape `(4, 3)`. "
                                   "Compute both. They are NOT the same array."),
                 'starter': ("m = r.reshape(3, 4)\nout1 = ...   # TODO: reshape route\nout2 = ...   # TODO: transpose route"),
                 'solution': ("m = r.reshape(3, 4)\nout1 = m.reshape(4, 3)\nout2 = m.T"),
                 'targets': ('out1', 'out2')},
                {'id': '4', 'md': "Use `-1` to let reshape infer: `r` → shape `(2, ?)`.",
                 'starter': "out = ...   # TODO",
                 'solution': "out = r.reshape(2, -1)"},
            ],
        },
        {
            'md': (
                "## Part B — splitting attention heads (the real thing)\n\n"
                "`x` is `(B, T, C)` with `C = N*J`. The per-head layout you want is `(B, N, T, J)` — "
                "the `bntj` from your attention einsums."
            ),
            'setup': ("B, T, N, J = 2, 5, 3, 4\nC = N * J\n"
                      "x = jax.random.normal(jax.random.key(0), (B, T, C))"),
            'exercises': [
                {'id': '5', 'md': ("Split heads correctly: `(B, T, C)` → `(B, N, T, J)`. "
                                   "Two steps: reshape to separate N and J, then move axes."),
                 'starter': "out = ...   # TODO",
                 'solution': "out = x.reshape(B, T, N, J).transpose(0, 2, 1, 3)"},
                {'id': '6', 'md': ("Prove the naive way is wrong: compute `x.reshape(B, N, T, J)` and store "
                                   "whether it equals the correct split as a bool in `same` "
                                   "(`np.array(bool(...))`). Think about WHY: reshape regroups the flat "
                                   "buffer — it never moves anything."),
                 'starter': ("correct = x.reshape(B, T, N, J).transpose(0, 2, 1, 3)\n"
                             "naive = x.reshape(B, N, T, J)\n"
                             "same = ...   # TODO"),
                 'solution': ("correct = x.reshape(B, T, N, J).transpose(0, 2, 1, 3)\n"
                              "naive = x.reshape(B, N, T, J)\n"
                              "same = np.array(bool(jnp.allclose(correct, naive)))"),
                 'targets': ('same',)},
            ],
        },
        {
            'md': "## Part C — merging heads back",
            'setup': "h = x.reshape(B, T, N, J).transpose(0, 2, 1, 3)   # (B, N, T, J)",
            'exercises': [
                {'id': '7', 'md': ("Merge `h` back to `(B, T, C)`, recovering `x` exactly "
                                   "(transpose first, then reshape — the mirror image)."),
                 'starter': "out = ...   # TODO",
                 'solution': "out = h.transpose(0, 2, 1, 3).reshape(B, T, C)"},
                {'id': '8', 'md': "Use `jnp.moveaxis` to get a time-major view: `(B, N, T, J)` → `(T, B, N, J)`.",
                 'starter': "out = ...   # TODO",
                 'solution': "out = jnp.moveaxis(h, 2, 0)"},
            ],
        },
        {
            'md': ("## Part D — squeeze and expand\n\n"
                   "`squeeze()` with no axis removes ALL length-1 axes — including your batch axis "
                   "when B happens to be 1. Always name the axis."),
            'setup': "y = jax.random.normal(jax.random.key(1), (1, 63, 1, 8))",
            'exercises': [
                {'id': '9', 'md': "Remove axes 0 and 2 of `y` explicitly → `(63, 8)`.",
                 'starter': "out = ...   # TODO",
                 'solution': "out = jnp.squeeze(y, axis=(0, 2))"},
                {'id': '10', 'md': ("`y2` has shape `(1, 5, 1, 1)`. Remove ONLY the batch axis → `(5, 1, 1)` "
                                    "— the other 1s might be meaningful."),
                 'starter': "y2 = jnp.ones((1, 5, 1, 1))\nout = ...   # TODO",
                 'solution': "y2 = jnp.ones((1, 5, 1, 1))\nout = jnp.squeeze(y2, axis=0)"},
            ],
        },
        {
            'md': ("## Part E — flat index arithmetic\n\n"
                   "Row-major: for shape `(A, B, C)`, element `[i, j, k]` sits at flat position "
                   "`i*B*C + j*C + k`. Knowing this is what makes reshape predictable."),
            'setup': None,
            'exercises': [
                {'id': '11', 'md': ("For shape `(3, 4, 5)`: at what flat index does `[2, 1, 3]` live? "
                                    "Compute it by hand as `np.array(<int>)`; verify with "
                                    "`np.ravel_multi_index` if you like."),
                 'starter': "out = ...   # TODO",
                 'solution': "out = np.array(2 * 4 * 5 + 1 * 5 + 3)"},
                {'id': '12', 'md': ("Inverse: which multi-index `[i, j, k]` is flat position 37 in shape "
                                    "`(3, 4, 5)`? Store as `np.array([i, j, k])`. "
                                    "(`np.unravel_index` checks your arithmetic.)"),
                 'starter': "out = ...   # TODO",
                 'solution': "out = np.array([1, 3, 2])"},
            ],
        },
    ],
}
