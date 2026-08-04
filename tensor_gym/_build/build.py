"""Generates the tensor gym notebooks + expected answers.

Each nbXX.py module defines NOTEBOOK = {id, slug, title, intro, sections}.
For every notebook this script emits:
  ../NN_slug.ipynb                 exercise notebook (TODOs + check calls)
  ../solutions/NN_slug_solutions.ipynb
  ../expected/nbNN.npz             expected values, produced by EXECUTING the
                                   reference solutions top-to-bottom

Because expected values come from running the solutions, a broken solution
fails the build instead of silently shipping a bad answer key.

Run with:  python _build/build.py   (from tensor_gym/)
"""
import importlib
import json
import pathlib
import sys

import numpy as np

BUILD = pathlib.Path(__file__).resolve().parent
ROOT = BUILD.parent
sys.path.insert(0, str(BUILD))

HDR_EX = """\
import jax, numpy as np
jax.config.update('jax_platforms', 'cpu')   # deterministic drills, no Metal quirks
import jax.numpy as jnp
from tensor_gym_check import check"""

HDR_SOL = """\
import sys, pathlib
sys.path.insert(0, str(pathlib.Path.cwd().parent))   # find tensor_gym_check
import jax, numpy as np
jax.config.update('jax_platforms', 'cpu')
import jax.numpy as jnp
from tensor_gym_check import check"""

EXEC_HDR = """\
import jax
jax.config.update('jax_platforms', 'cpu')
import jax.numpy as jnp
import numpy as np"""


def _src(s):
    lines = s.strip('\n').split('\n')
    return [l + '\n' for l in lines[:-1]] + [lines[-1]]


def _md(cid, s):
    return {"cell_type": "markdown", "id": cid, "metadata": {}, "source": _src(s)}


def _code(cid, s):
    return {"cell_type": "code", "execution_count": None, "id": cid,
            "metadata": {}, "outputs": [], "source": _src(s)}


def _notebook(cells):
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python",
                           "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def build_one(nb):
    nid, slug = nb['id'], nb['slug']
    ex_cells, sol_cells = [], []
    cid = iter(range(10_000))

    title_md = f"# {nid} · {nb['title']}\n\n{nb['intro']}"
    ex_cells.append(_md(f"{nid}-{next(cid)}", title_md))
    sol_cells.append(_md(f"{nid}-{next(cid)}", f"# {nid} · {nb['title']} — solutions"))
    ex_cells.append(_code(f"{nid}-{next(cid)}", HDR_EX))
    sol_cells.append(_code(f"{nid}-{next(cid)}", HDR_SOL))

    # namespace for generating expected values by running the solutions
    ns = {}
    exec(EXEC_HDR, ns)
    expected = {}
    n_ex = 0

    for sec in nb['sections']:
        ex_cells.append(_md(f"{nid}-{next(cid)}", sec['md']))
        sol_cells.append(_md(f"{nid}-{next(cid)}", sec['md']))
        if sec.get('setup'):
            ex_cells.append(_code(f"{nid}-{next(cid)}", sec['setup']))
            sol_cells.append(_code(f"{nid}-{next(cid)}", sec['setup']))
            exec(sec['setup'], ns)

        for ex in sec['exercises']:
            n_ex += 1
            eid = ex['id']
            prompt = f"**Exercise {nid}.{eid}** — {ex['md']}"
            ex_cells.append(_md(f"{nid}-{next(cid)}", prompt))
            sol_cells.append(_md(f"{nid}-{next(cid)}", prompt))

            targets = ex.get('targets', ('out',))
            if ex.get('no_check'):
                ex_cells.append(_code(f"{nid}-{next(cid)}", ex['starter']))
                sol_cells.append(_code(f"{nid}-{next(cid)}", ex['solution']))
                exec(ex['solution'], ns)
                continue

            args = ', '.join(targets)
            check_line = f"\n\ncheck('{nid}', '{eid}', {args})"
            ex_cells.append(_code(f"{nid}-{next(cid)}", ex['starter'] + check_line))
            sol_cells.append(_code(f"{nid}-{next(cid)}", ex['solution'] + check_line))

            try:
                exec(ex['solution'], ns)
            except Exception as e:
                raise RuntimeError(f"solution for {nid}.{eid} failed: {e}") from e
            expected[f'{eid}__n'] = np.asarray(len(targets))
            for i, t in enumerate(targets):
                try:
                    val = eval(t, ns)
                except Exception as e:
                    raise RuntimeError(f"target '{t}' missing after {nid}.{eid}: {e}") from e
                expected[f'{eid}__{i}'] = np.asarray(val)

    (ROOT / 'solutions').mkdir(exist_ok=True)
    (ROOT / 'expected').mkdir(exist_ok=True)
    with open(ROOT / f'{nid}_{slug}.ipynb', 'w') as f:
        json.dump(_notebook(ex_cells), f, indent=1)
    with open(ROOT / 'solutions' / f'{nid}_{slug}_solutions.ipynb', 'w') as f:
        json.dump(_notebook(sol_cells), f, indent=1)
    np.savez(ROOT / 'expected' / f'nb{nid}.npz', **expected)
    return n_ex


if __name__ == '__main__':
    total = 0
    for mod_name in ['nb01', 'nb02', 'nb03', 'nb04', 'nb05',
                     'nb06', 'nb07', 'nb08', 'nb09']:
        nb = importlib.import_module(mod_name).NOTEBOOK
        n = build_one(nb)
        total += n
        print(f"built {nb['id']} {nb['slug']:24s} {n:3d} exercises")
    print(f"\ntotal: {total} exercises")
