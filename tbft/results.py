"""Prints a Markdown table per model from outputs/<task>/<model>/<run>/eval_t*/summary.json. Usage: results.py [folder ...]"""
import json
import sys
from pathlib import Path

for root in map(Path, sys.argv[1:] or sorted(map(str, Path("outputs").glob("*")))):
    for model in sorted(p for p in root.glob("*") if p.is_dir()):
        rows = [(p.parent.parent.name, json.load(open(p))) for p in sorted(model.glob("*/eval_t*/summary.json"))]
        if not rows:
            continue
        columns = [k for k in rows[0][1] if k not in ("model", "temperature", "n")]
        print(f"\n### {root.name}: {model.name}\n")
        if isinstance(rows[0][1][columns[0]], dict):
            print("Each cell: Avg@n / Pass@n\n")
        print("| run | t | n | " + " | ".join(columns) + " |\n|" + "---|" * (len(columns) + 3))
        key = columns[-1]
        value = lambda x: x["avg"] if isinstance(x, dict) else x  # noqa: E731
        for name, s in sorted(rows, key=lambda r: -value(r[1][key])):
            cells = [f"{s[c]['avg']:.2f} / {s[c]['pass']:.2f}" if isinstance(s[c], dict) else f"{s[c]:.2f}" for c in columns]
            print(f"| {name} | {s['temperature']} | {s['n']} | " + " | ".join(cells) + " |")
