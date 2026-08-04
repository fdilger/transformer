NOTEBOOK = {
    'id': '07', 'slug': 'einops',
    'title': 'einops: shapes you can read',
    'intro': (
        "einops's `rearrange` is reshape+transpose with named axes — and it ERRORS on "
        "inconsistent shapes instead of silently regrouping, which kills the nb02 head-split "
        "bug class outright. `reduce` and `repeat` round it out. "
        "(Requires `pip install einops` — already present in your env.)"
    ),
    'sections': [
        {
            'md': "## Part A — rearrange basics",
            'setup': ("from einops import rearrange, reduce, repeat\n"
                      "B, T, N, J = 2, 5, 3, 4\nC = N * J\n"
                      "x = jax.random.normal(jax.random.key(0), (B, T, C))"),
            'exercises': [
                {'id': '1', 'md': "Time-major: `(B, T, C)` → `(T, B, C)` with a pattern, no axis numbers.",
                 'starter': "out = ...   # TODO",
                 'solution': "out = rearrange(x, 'b t c -> t b c')"},
                {'id': '2', 'md': ("THE head split, safely: `'b t (n j) -> b n t j'` with `n=N`. "
                                   "Verify it equals your nb02 `reshape(B,T,N,J).transpose(0,2,1,3)` — "
                                   "einops does both steps from one readable pattern."),
                 'starter': "out = ...   # TODO",
                 'solution': "out = rearrange(x, 'b t (n j) -> b n t j', n=N)"},
                {'id': '3', 'md': "Merge back: `(B, N, T, J)` → `(B, T, C)`, recovering `x` exactly.",
                 'starter': ("h = rearrange(x, 'b t (n j) -> b n t j', n=N)\nout = ...   # TODO"),
                 'solution': ("h = rearrange(x, 'b t (n j) -> b n t j', n=N)\n"
                              "out = rearrange(h, 'b n t j -> b t (n j)')")},
                {'id': '4', 'md': ("Why it's safer: run the WRONG split `'b (n t) c -> b n t c'` on `x` "
                                   "with `n=N` — predict: silent garbage or loud error? "
                                   "(t would have to be 5/3…)"),
                 'starter': ("try:\n    rearrange(x, 'b (n t) c -> b n t c', n=N)\n    print('no error!?')\n"
                             "except Exception as e:\n    print(type(e).__name__, '- einops checked the arithmetic')"),
                 'solution': ("try:\n    rearrange(x, 'b (n t) c -> b n t c', n=N)\n    print('no error!?')\n"
                              "except Exception as e:\n    print(type(e).__name__, '- einops checked the arithmetic')"),
                 'no_check': True},
            ],
        },
        {
            'md': "## Part B — reduce and repeat",
            'setup': "h4 = rearrange(x, 'b t (n j) -> b n t j', n=N)",
            'exercises': [
                {'id': '5', 'md': "Mean over heads in one pattern: `(B, N, T, J)` → `(B, T, J)`.",
                 'starter': "out = ...   # TODO",
                 'solution': "out = reduce(h4, 'b n t j -> b t j', 'mean')"},
                {'id': '6', 'md': "Global average pool: `(B, T, C)` → `(B, C)` via `reduce`.",
                 'starter': "out = ...   # TODO",
                 'solution': "out = reduce(x, 'b t c -> b c', 'mean')"},
                {'id': '7', 'md': ("Broadcast a causal mask to all batches/heads explicitly: "
                                   "`(T, T)` → `(B, N, T, T)` with `repeat` (b=B, n=N)."),
                 'starter': ("mask = jnp.triu(jnp.ones((T, T)), k=1).astype(bool)\nout = ...   # TODO"),
                 'solution': ("mask = jnp.triu(jnp.ones((T, T)), k=1).astype(bool)\n"
                              "out = repeat(mask, 'q k -> b n q k', b=B, n=N)")},
            ],
        },
        {
            'md': "## Part C — grouped-axis gymnastics",
            'setup': "img = jnp.arange(4 * 6 * 3.0).reshape(4, 6, 3)   # (H, W, C)",
            'exercises': [
                {'id': '8', 'md': "Flatten spatial dims: `(H, W, C)` → `(H*W, C)`.",
                 'starter': "out = ...   # TODO",
                 'solution': "out = rearrange(img, 'h w c -> (h w) c')"},
                {'id': '9', 'md': ("ViT-style patches: cut `img` into 2×2 patches and flatten each: "
                                   "`'(hp p1) (wp p2) c -> (hp wp) (p1 p2 c)'` with `p1=2, p2=2` → `(6, 12)`. "
                                   "Try writing THIS one with reshape/transpose to appreciate the pattern."),
                 'starter': "out = ...   # TODO",
                 'solution': "out = rearrange(img, '(hp p1) (wp p2) c -> (hp wp) (p1 p2 c)', p1=2, p2=2)"},
                {'id': '10', 'md': ("Mini capstone: project `x` with `Wbig` `(C, C)`, split heads, mean over "
                                    "heads, all with einops + `@` → `(B, T, J)`."),
                 'starter': ("Wbig = jax.random.normal(jax.random.key(1), (C, C))\nout = ...   # TODO"),
                 'solution': ("Wbig = jax.random.normal(jax.random.key(1), (C, C))\n"
                              "out = reduce(rearrange(x @ Wbig, 'b t (n j) -> b n t j', n=N),\n"
                              "             'b n t j -> b t j', 'mean')")},
            ],
        },
    ],
}
