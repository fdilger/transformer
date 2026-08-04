# tensor gym

109 self-checking exercises for thinking in slices, shapes, broadcasts, and einsums —
built around the actual bugs that shipped in this repo (the `x[:-1:]` batch slice, the
`->bnj` einsum sum, the mask broadcast, the double RoPE rotation, ...).

## How it works

Every exercise cell ends with a `check(...)` call that compares your answer — by shape,
then by value — against a precomputed answer key in `expected/`. You get an immediate
`✓` or a diagnostic (`shape mismatch: expected (2, 3), got (6,)`) that tells you what
kind of wrong you are without revealing the answer. `...` left in a TODO prints a
reminder instead of a cryptic error.

This is the same habit the repo's smoke/parity tests encode: never trust a tensor op
you haven't verified by value.

## The notebooks

| # | notebook | what it drills |
|---|----------|----------------|
| 01 | indexing_slicing | scalar-drops-axis vs slice-keeps-axis, the missing comma, `...` counts from the right, OOB clamping |
| 02 | reshape_transpose | row-major intuition, why head-splitting needs reshape *and* transpose, flat-index arithmetic |
| 03 | broadcasting | shape prediction, keepdims, the silent mask-expansion trap, pairwise patterns |
| 04 | reductions | axis drills, stable softmax/log-softmax, LayerNorm, cross-entropy via `take_along_axis` |
| 05 | gather_scatter_at | embedding/RoPE gathers, `.at[].set/add`, gathers clamp vs scatters drop, ring buffers, `jnp.roll` |
| 06 | einsum | reading specs, **omission = summation**, all four attention einsums rebuilt and cross-verified |
| 07 | einops | `rearrange`/`reduce`/`repeat`, the head split as a readable pattern, why einops errors where reshape stays silent |
| 08 | attention_shape_gym | capstone: full attention forward + a KV-cache decode step + the incremental parity test, at toy size |
| 09 | bug_hunt | ten cells that run clean and compute garbage — find and fix each (all real bugs) |

Do them in order the first time; 06 → 08 → 09 is the good stuff. In 08 the cells chain —
get each ✓ before moving on.

## Running

```bash
cd /Users/kolmogorov/fun/transformer/tensor_gym
jupyter lab            # or open the folder in VS Code
```

Needs `jax`, `numpy`, `einops`, `jupyter` — all present in the base miniconda env.
Notebooks force `jax_platforms=cpu`: these are drills, determinism beats Metal.

`solutions/` has a fully worked copy of every notebook. No peeking until the check has
beaten you at least twice.

## Regenerating

Notebooks, solutions, and `expected/*.npz` are all generated from `_build/nb0*.py`:

```bash
python _build/build.py
```

The build **executes every reference solution** to produce the answer key, so a broken
solution fails the build instead of shipping a wrong key. Note this overwrites the
`.ipynb` files — don't hand-edit those directly; edit `_build/` and rebuild.
