NOTEBOOK = {
    'id': '08', 'slug': 'attention_shape_gym',
    'title': 'Attention shape gym (capstone I)',
    'intro': (
        "Rebuild your whole attention pipeline at toy size — full forward, then a KV-cache decode "
        "step, ending with the parity check between them: the same test that validated your real "
        "implementation. Cells CHAIN: each uses names from earlier solutions, so get each ✓ "
        "before moving on.\n\nDims: B=2, T=6, C=12, N=3 heads, J=4 head-dim."
    ),
    'sections': [
        {
            'md': "## Setup — weights, mask, RoPE (provided; read it, it's your repo in miniature)",
            'setup': (
                "B, T, C, N, J = 2, 6, 12, 3, 4\n"
                "kx, kq, kk, kv, ko = jax.random.split(jax.random.key(0), 5)\n"
                "x = jax.random.normal(kx, (B, T, C))\n"
                "wq = jax.random.normal(kq, (N, C, J)) / jnp.sqrt(C)\n"
                "wk = jax.random.normal(kk, (N, C, J)) / jnp.sqrt(C)\n"
                "wv = jax.random.normal(kv, (N, C, J)) / jnp.sqrt(C)\n"
                "wo = jax.random.normal(ko, (N, J, C)) / jnp.sqrt(N * J)\n"
                "mask = jnp.triu(jnp.ones((T, T)), k=1).astype(bool)\n"
                "theta = 10000 ** (-2 * jnp.arange(J // 2) / J)\n"
                "cos = jnp.cos(jnp.arange(T)[:, None] * theta)\n"
                "sin = jnp.sin(jnp.arange(T)[:, None] * theta)\n"
                "def rope(t, positions=None):\n"
                "    if positions is None:\n"
                "        positions = jnp.arange(t.shape[-2])\n"
                "    c, s = cos[positions], sin[positions]\n"
                "    t1, t2 = jnp.split(t, 2, axis=-1)\n"
                "    return jnp.concatenate([t1 * c - t2 * s, t1 * s + t2 * c], axis=-1)"
            ),
            'exercises': [
                {'id': '1', 'md': "Project q, k, v — all heads at once, `(B, N, T, J)` each.",
                 'starter': "q = ...   # TODO\nk = ...   # TODO\nv = ...   # TODO",
                 'solution': ("q = jnp.einsum('btc,ncj->bntj', x, wq)\n"
                              "k = jnp.einsum('btc,ncj->bntj', x, wk)\n"
                              "v = jnp.einsum('btc,ncj->bntj', x, wv)"),
                 'targets': ('q', 'k', 'v')},
                {'id': '2', 'md': "Rotate q and k (default positions = arange over time). Values stay unrotated — why?",
                 'starter': "q_rot = ...   # TODO\nk_rot = ...   # TODO",
                 'solution': "q_rot = rope(q)\nk_rot = rope(k)",
                 'targets': ('q_rot', 'k_rot')},
                {'id': '3', 'md': "Scores, scaled by `1/sqrt(J)` → `(B, N, T, T)`.",
                 'starter': "s = ...   # TODO",
                 'solution': "s = jnp.einsum('bntj,bnsj->bnts', q_rot, k_rot) / jnp.sqrt(J)",
                 'targets': ('s',)},
                {'id': '4', 'md': "Mask (`-inf` where `mask` is True) and softmax over key-time.",
                 'starter': "att = ...   # TODO",
                 'solution': "att = jax.nn.softmax(jnp.where(mask, -jnp.inf, s), axis=-1)",
                 'targets': ('att',)},
                {'id': '5', 'md': "Weighted values, then output projection → `y` of `(B, T, C)`. Full pass done.",
                 'starter': "y = ...   # TODO",
                 'solution': ("av = jnp.einsum('bnts,bnsv->bntv', att, v)\n"
                              "y = jnp.einsum('bntv,nvk->btk', av, wo)"),
                 'targets': ('y',)},
            ],
        },
        {
            'md': (
                "## Part B — one decode step against a KV cache\n\n"
                "The cache is prefilled with positions 0–1 for you (raw, UNROTATED keys — remember "
                "why). Your job: process position 2 as if generating."
            ),
            'setup': (
                "k_cache = jnp.zeros((B, N, T, J))\n"
                "v_cache = jnp.zeros((B, N, T, J))\n"
                "k_cache = k_cache.at[:, :, 0:2, :].set(jnp.einsum('btc,ncj->bntj', x[:, 0:2, :], wk))\n"
                "v_cache = v_cache.at[:, :, 0:2, :].set(jnp.einsum('btc,ncj->bntj', x[:, 0:2, :], wv))\n"
                "pos = 2\n"
                "x_step = x[:, pos:pos+1, :]   # the 'new token' (B, 1, C)"
            ),
            'exercises': [
                {'id': '6', 'md': ("Write position 2 into both caches: project `x_step` to k/v `(B, N, 1, J)` "
                                   "and store at time slot `pos` (mind the axis squeeze)."),
                 'starter': "k_cache = ...   # TODO\nv_cache = ...   # TODO",
                 'solution': (
                     "k_new = jnp.einsum('btc,ncj->bntj', x_step, wk)\n"
                     "v_new = jnp.einsum('btc,ncj->bntj', x_step, wv)\n"
                     "k_cache = k_cache.at[:, :, pos, :].set(k_new[:, :, 0, :])\n"
                     "v_cache = v_cache.at[:, :, pos, :].set(v_new[:, :, 0, :])"),
                 'targets': ('k_cache', 'v_cache')},
                {'id': '7', 'md': ("Decode attention weights `(B, N, 1, T)`: project+rotate the single query "
                                   "at position `pos` (`positions=jnp.array([pos])`!), rotate the WHOLE "
                                   "cache by slot index, score, scale, mask with ROW `pos` "
                                   "(`mask[jnp.array([pos])]`), softmax."),
                 'starter': "att_step = ...   # TODO",
                 'solution': (
                     "q_step = rope(jnp.einsum('btc,ncj->bntj', x_step, wq), positions=jnp.array([pos]))\n"
                     "s_step = jnp.einsum('bntj,bnsj->bnts', q_step, rope(k_cache)) / jnp.sqrt(J)\n"
                     "att_step = jax.nn.softmax(jnp.where(mask[jnp.array([pos])], -jnp.inf, s_step), axis=-1)"),
                 'targets': ('att_step',)},
                {'id': '8', 'md': ("Finish the step: weighted cached values + output projection → `y_step` "
                                   "`(B, 1, C)`. Then the payoff — it should equal `y[:, 2:3, :]` from your "
                                   "full pass. Same computation, 1/T of the work."),
                 'starter': "y_step = ...   # TODO",
                 'solution': ("av_step = jnp.einsum('bnts,bnsv->bntv', att_step, v_cache)\n"
                              "y_step = jnp.einsum('bntv,nvk->btk', av_step, wo)"),
                 'targets': ('y_step',)},
            ],
        },
        {
            'md': "## Part C — full incremental parity (the real test) + GQA teaser",
            'setup': None,
            'exercises': [
                {'id': '9', 'md': ("Run ALL T positions through your decode step in a loop, collecting each "
                                   "`y_step` into `y_inc` `(B, T, C)` — starting from EMPTY caches. "
                                   "If every shape habit above stuck, `y_inc` equals `y` to float precision. "
                                   "This is exactly the parity test that caught the double-rotation bug in "
                                   "your real cache."),
                 'starter': (
                     "kc = jnp.zeros((B, N, T, J))\nvc = jnp.zeros((B, N, T, J))\nsteps = []\n"
                     "for p in range(T):\n"
                     "    xs_p = x[:, p:p+1, :]\n"
                     "    ...   # TODO: write kv at p, query at p, mask row p, softmax, values, out-proj\n"
                     "    steps.append(...)\n"
                     "y_inc = jnp.concatenate(steps, axis=1)"),
                 'solution': (
                     "kc = jnp.zeros((B, N, T, J))\nvc = jnp.zeros((B, N, T, J))\nsteps = []\n"
                     "for p in range(T):\n"
                     "    xs_p = x[:, p:p+1, :]\n"
                     "    kc = kc.at[:, :, p, :].set(jnp.einsum('btc,ncj->bntj', xs_p, wk)[:, :, 0, :])\n"
                     "    vc = vc.at[:, :, p, :].set(jnp.einsum('btc,ncj->bntj', xs_p, wv)[:, :, 0, :])\n"
                     "    qp = rope(jnp.einsum('btc,ncj->bntj', xs_p, wq), positions=jnp.array([p]))\n"
                     "    sp = jnp.einsum('bntj,bnsj->bnts', qp, rope(kc)) / jnp.sqrt(J)\n"
                     "    ap = jax.nn.softmax(jnp.where(mask[jnp.array([p])], -jnp.inf, sp), axis=-1)\n"
                     "    steps.append(jnp.einsum('bntv,nvk->btk', jnp.einsum('bnts,bnsv->bntv', ap, vc), wo))\n"
                     "y_inc = jnp.concatenate(steps, axis=1)"),
                 'targets': ('y_inc',)},
                {'id': '10', 'md': ("GQA teaser: `k1` and `v1` below are SINGLE-head K/V `(B, 1, T, J)` shared "
                                    "by all N query heads. Compute attention output `(B, N, T, J)` — "
                                    "broadcast the shared head with `jnp.repeat` (or broadcasting) before "
                                    "the usual einsums, causal mask, no rope for simplicity."),
                 'starter': (
                     "k1 = jax.random.normal(jax.random.key(10), (B, 1, T, J))\n"
                     "v1 = jax.random.normal(jax.random.key(11), (B, 1, T, J))\n"
                     "out = ...   # TODO: q from ex 1 attends to the shared kv head"),
                 'solution': (
                     "k1 = jax.random.normal(jax.random.key(10), (B, 1, T, J))\n"
                     "v1 = jax.random.normal(jax.random.key(11), (B, 1, T, J))\n"
                     "ks = jnp.repeat(k1, N, axis=1)\nvs = jnp.repeat(v1, N, axis=1)\n"
                     "sg = jnp.einsum('bntj,bnsj->bnts', q, ks) / jnp.sqrt(J)\n"
                     "ag = jax.nn.softmax(jnp.where(mask, -jnp.inf, sg), axis=-1)\n"
                     "out = jnp.einsum('bnts,bnsv->bntv', ag, vs)"),
                 'targets': ('out',)},
            ],
        },
    ],
}
