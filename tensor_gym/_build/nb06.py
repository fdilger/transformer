NOTEBOOK = {
    'id': '06', 'slug': 'einsum',
    'title': 'einsum, from zero to attention',
    'intro': (
        "One rule explains all of einsum: an index that appears in the output is kept; an index "
        "that does not is **summed over**. Not squeezed — summed. That distinction produced a real "
        "bug in your KV cache (`->bnj` silently summing the time axis), so this notebook drills it "
        "hard, then rebuilds every einsum in your attention layer."
    ),
    'sections': [
        {
            'md': "## Part A — reading specs",
            'setup': ("A = jnp.arange(12.0).reshape(3, 4)\n"
                      "Bm = jnp.arange(20.0).reshape(4, 5)\n"
                      "S = jnp.arange(9.0).reshape(3, 3)"),
            'exercises': [
                {'id': '1', 'md': "Transpose `A` with einsum: `'ij->ji'`.",
                 'starter': "out = ...   # TODO",
                 'solution': "out = jnp.einsum('ij->ji', A)"},
                {'id': '2', 'md': "Row sums of `A`: which index disappears from the output?",
                 'starter': "out = ...   # TODO",
                 'solution': "out = jnp.einsum('ij->i', A)"},
                {'id': '3', 'md': "Total sum of `A` — empty output spec.",
                 'starter': "out = ...   # TODO",
                 'solution': "out = jnp.einsum('ij->', A)"},
                {'id': '4', 'md': "Trace of `S` (repeated index on ONE operand walks the diagonal).",
                 'starter': "out = ...   # TODO",
                 'solution': "out = jnp.einsum('ii->', S)"},
                {'id': '5', 'md': "Matmul `A @ Bm` as einsum. The shared index `j` is contracted.",
                 'starter': "out = ...   # TODO",
                 'solution': "out = jnp.einsum('ij,jk->ik', A, Bm)"},
                {'id': '6', 'md': "Batched matmul: `P` is `(2, 3, 4)`, `Q` is `(2, 4, 5)` → `(2, 3, 5)`. Batch index rides along.",
                 'starter': ("P = jax.random.normal(jax.random.key(0), (2, 3, 4))\n"
                             "Q = jax.random.normal(jax.random.key(1), (2, 4, 5))\n"
                             "out = ...   # TODO"),
                 'solution': ("P = jax.random.normal(jax.random.key(0), (2, 3, 4))\n"
                              "Q = jax.random.normal(jax.random.key(1), (2, 4, 5))\n"
                              "out = jnp.einsum('bij,bjk->bik', P, Q)")},
                {'id': '7', 'md': "Outer product of two vectors: `'i,j->ij'`.",
                 'starter': ("u = jnp.arange(3.0)\nw = jnp.arange(4.0)\nout = ...   # TODO"),
                 'solution': ("u = jnp.arange(3.0)\nw = jnp.arange(4.0)\n"
                              "out = jnp.einsum('i,j->ij', u, w)")},
            ],
        },
        {
            'md': (
                "## Part B — THE trap: omission means summation\n\n"
                "Dropping `t` from the output does not squeeze a length-1 axis — it sums over t, "
                "whatever its length. With `t=1` the two happen to coincide, which is exactly how "
                "the bug hides until prefill."
            ),
            'setup': ("xs = jax.random.normal(jax.random.key(2), (2, 5, 4))\n"
                      "W = jax.random.normal(jax.random.key(3), (4, 3))"),
            'exercises': [
                {'id': '8', 'md': ("Compute both: `out1 = einsum('btc,cj->bj')` (t omitted) and "
                                   "`out2 = einsum('btc,cj->btj')[:, 0]` (t kept, then sliced). "
                                   "With t=5 these differ — after the check, verify "
                                   "`out1 == out2-version.sum(axis=1)`."),
                 'starter': "out1 = ...   # TODO\nout2 = ...   # TODO",
                 'solution': ("out1 = jnp.einsum('btc,cj->bj', xs, W)\n"
                              "out2 = jnp.einsum('btc,cj->btj', xs, W)[:, 0]"),
                 'targets': ('out1', 'out2')},
                {'id': '9', 'md': ("Express \"the LAST position's projection, shape (2, 3)\" correctly — "
                                   "slice first OR keep t and index. Both fine; omission is not."),
                 'starter': "out = ...   # TODO",
                 'solution': "out = jnp.einsum('btc,cj->btj', xs, W)[:, -1]"},
            ],
        },
        {
            'md': (
                "## Part C — your attention layer, einsum by einsum\n\n"
                "These are the exact four specs from `layers/attention.py`, at toy size: "
                "B=2, T=5, C=6, N=3 heads, J=4 head-dim. Cells chain — make each ✓ before moving on."
            ),
            'setup': ("B, T, C, N, J = 2, 5, 6, 3, 4\n"
                      "x6 = jax.random.normal(jax.random.key(4), (B, T, C))\n"
                      "Wq3 = jax.random.normal(jax.random.key(5), (N, C, J))\n"
                      "Wk3 = jax.random.normal(jax.random.key(6), (N, C, J))\n"
                      "Wv3 = jax.random.normal(jax.random.key(7), (N, C, J))\n"
                      "Wo3 = jax.random.normal(jax.random.key(8), (N, J, C))"),
            'exercises': [
                {'id': '10', 'md': ("The projection `'btc,ncj->bntj'`: all heads at once, `(B, N, T, J)`. "
                                    "Convince yourself: `c` is contracted, `n` comes only from the weights."),
                 'starter': "qh = ...   # TODO (use Wq3)",
                 'solution': "qh = jnp.einsum('btc,ncj->bntj', x6, Wq3)",
                 'targets': ('qh',)},
                {'id': '11', 'md': ("Scores `'bntj,bnsj->bnts'` between `qh` and `kh`, scaled by `1/sqrt(J)`. "
                                    "Note: no transpose needed — naming `s` for key-time does it."),
                 'starter': ("kh = jnp.einsum('btc,ncj->bntj', x6, Wk3)\n"
                             "s = ...   # TODO"),
                 'solution': ("kh = jnp.einsum('btc,ncj->bntj', x6, Wk3)\n"
                              "s = jnp.einsum('bntj,bnsj->bnts', qh, kh) / jnp.sqrt(J)"),
                 'targets': ('s',)},
                {'id': '12', 'md': "Softmax the scores over KEY time (which axis?), then apply to values: `'bnts,bnsv->bntv'`.",
                 'starter': ("vh = jnp.einsum('btc,ncj->bntj', x6, Wv3)\n"
                             "att = jax.nn.softmax(s, axis=-1)\n"
                             "av = ...   # TODO"),
                 'solution': ("vh = jnp.einsum('btc,ncj->bntj', x6, Wv3)\n"
                              "att = jax.nn.softmax(s, axis=-1)\n"
                              "av = jnp.einsum('bnts,bnsv->bntv', att, vh)"),
                 'targets': ('av',)},
                {'id': '13', 'md': ("Output projection two ways, proving they're identical:\n"
                                    "`out` = `'bntv,nvk->btk'` on `av` and `Wo3`;\n"
                                    "`alt` = merge heads (`transpose` + `reshape` to `(B, T, N*J)`) then "
                                    "`@ Wo3.reshape(N*J, C)`."),
                 'starter': "out = ...   # TODO einsum route\nalt = ...   # TODO reshape route",
                 'solution': ("out = jnp.einsum('bntv,nvk->btk', av, Wo3)\n"
                              "alt = av.transpose(0, 2, 1, 3).reshape(B, T, N * J) @ Wo3.reshape(N * J, C)"),
                 'targets': ('out', 'alt')},
            ],
        },
        {
            'md': "## Part D — fluency",
            'setup': None,
            'exercises': [
                {'id': '14', 'md': "Three operands, one spec: `x (2,3) @ Y (3,4) @ Z (4,5)` → `(2, 5)` in a single einsum.",
                 'starter': ("xm = jax.random.normal(jax.random.key(9), (2, 3))\n"
                             "Y = jax.random.normal(jax.random.key(10), (3, 4))\n"
                             "Z = jax.random.normal(jax.random.key(11), (4, 5))\n"
                             "out = ...   # TODO"),
                 'solution': ("xm = jax.random.normal(jax.random.key(9), (2, 3))\n"
                              "Y = jax.random.normal(jax.random.key(10), (3, 4))\n"
                              "Z = jax.random.normal(jax.random.key(11), (4, 5))\n"
                              "out = jnp.einsum('ij,jk,kl->il', xm, Y, Z)")},
                {'id': '15', 'md': "Rewrite `(A @ Bm).T` as ONE einsum (no `.T`).",
                 'starter': "out = ...   # TODO",
                 'solution': "out = jnp.einsum('ij,jk->ki', A, Bm)"},
            ],
        },
    ],
}
