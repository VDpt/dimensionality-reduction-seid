"""
Shared helpers for every script in this project.

* SEED      - one random seed for the whole project (results are reproducible)
* save_fig  - saves a figure into ./results (and shows it only if SHOW_PLOTS=1)
* record    - stores numbers in ./results/results.json so the report/README can quote them
"""
import json
import os
import warnings

import matplotlib

if os.environ.get("SHOW_PLOTS") != "1":      # default: save only, never block the terminal
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

SEED = 7
ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "results")
os.makedirs(RES, exist_ok=True)
JSON_PATH = os.path.join(RES, "results.json")

plt.rcParams.update({
    "figure.dpi": 130, "axes.grid": True, "grid.alpha": .25,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
})


def banner(text):
    print("\n" + "=" * 70 + f"\n{text}\n" + "=" * 70)


def save_fig(name):
    """Save the current figure as results/<name> (and show it if SHOW_PLOTS=1)."""
    plt.tight_layout()
    plt.savefig(os.path.join(RES, name))
    print(f"  [saved] results/{name}")
    if os.environ.get("SHOW_PLOTS") == "1":
        plt.show()
    plt.close()


def record(key, value, merge=False):
    """Write value into results/results.json (merge=True merges dictionaries)."""
    data = {}
    if os.path.exists(JSON_PATH):
        with open(JSON_PATH) as f:
            data = json.load(f)
    if merge and isinstance(data.get(key), dict):
        data[key].update(value)
    else:
        data[key] = value
    with open(JSON_PATH, "w") as f:
        json.dump(data, f, indent=2, default=str)
