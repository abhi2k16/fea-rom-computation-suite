# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Interleave the online methods to reduce timing bias from changes in machine load.

Run after cubature_release_panel.py --prepare and optionally cubature_budgets.py.
The integration window here is a timing sample. Use cubature_online.py with
1280 steps for any accuracy claim about a complete release.
"""
import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np

from cubature_online import evaluator, integrate, load, time_force


def compare(folder, output, budgets, steps):
    common = load(folder / "common.npz")
    models = {}
    for label in ["full", "direct", "cubic", *map(str, budgets)]:
        path = folder / label if label.isdigit() else folder
        method = "direct" if label.isdigit() else label
        models[label] = evaluator(method, load(path / (method + ".npz")), common["K"])
    # Reverse each pair. In the second pair start at the middle of the list.
    names = list(models)
    rotated = names[len(names)//2:] + names[:len(names)//2]
    orders = [names, names[::-1], rotated, rotated[::-1]]
    report = dict(steps=steps, orders=orders, results={})
    for group, ids in [("R14", [13]), ("R1-R16", list(range(16)))]:
        results = report["results"][group] = {name: [] for name in names}
        states = np.ascontiguousarray(common["q0"][:, ids])
        for order in orders:
            for method in order:
                fn = models[method]
                seconds = time_force(fn, states)
                result = integrate(common, fn, steps, ids)
                results[method].append(dict(force_s=seconds, evaluations=result["evaluations"],
                                            integration_s=result["integration_s"]))
            output.write_text(json.dumps(report, indent=2))
            print(group, order, flush=True)
        for name, values in results.items():
            print(group, name, "median force ms", median(v["force_s"] for v in values)*1e3,
                  "median integration s", median(v["integration_s"] for v in values), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--budgets", type=int, nargs="*", default=[])
    parser.add_argument("--steps", type=int, default=8)
    compare(**vars(parser.parse_args()))
