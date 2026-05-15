"""Export figures from cached benchmark results to assets/figures/.

Reads results/vidore_v3_hr_k10/*.json (produced by augmentation_comparison.ipynb)
and runs the same visualization cells without requiring model or dataset loading.
"""

import json, math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

RESULTS_DIR = Path("results/vidore_v3_hr_k10")
FIG_DIR = Path("assets/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

DATASET_NAME = "vidore_v3_hr"
TOP_K = 10

CONFIGS = [
    {"name": "dense_baseline",         "rag": "dense"},
    {"name": "dense_hyde",             "rag": "dense"},
    {"name": "dense_resolver",         "rag": "dense"},
    {"name": "e2graph_baseline",       "rag": "e2graph"},
    {"name": "e2graph_hyde",           "rag": "e2graph"},
    {"name": "e2graph_resolver",       "rag": "e2graph"},
    {"name": "e2graph_dense_baseline", "rag": "e2graph_dense"},
    {"name": "e2graph_dense_hyde",     "rag": "e2graph_dense"},
    {"name": "e2graph_dense_resolver", "rag": "e2graph_dense"},
]


def avg(lst, label=""):
    valid = [x for x in lst if x is not None and not math.isnan(x)]
    return sum(valid) / len(valid) if valid else float("nan")


# ── Load cached results ───────────────────────────────────────────────────────
rows = []
for cfg in CONFIGS:
    name = cfg["name"]
    path = RESULTS_DIR / f"{name}.json"
    if not path.exists():
        print(f"  missing: {path}")
        continue
    data = json.loads(path.read_text(encoding="utf-8"))

    answers = data["dataset_answers"]["answers"]
    ragas = data["ragas"]

    scores = [v["scores"] for v in answers.values() if v.get("scores")]
    rows.append({
        "Config": name,
        "precision@k": avg([s.get("precision") for s in scores]),
        "recall":      avg([s.get("recall")    for s in scores]),
        "f1":          avg([s.get("f1")        for s in scores]),
        "ndcg":        avg([s.get("ndcg")      for s in scores]),
        "mrr":         avg([s.get("mrr")       for s in scores]),
        "hit_rate":    avg([s.get("hit_rate")  for s in scores]),
        "ctx_relevance": avg([x.get("context_relevance") for x in ragas]),
        "faithfulness":  avg([x.get("faithfulness")      for x in ragas]),
        "answer_correct": avg([x.get("answer_correctness") for x in ragas]),
    })
    print(f"  loaded: {name}")

df = pd.DataFrame(rows).set_index("Config")
print(df.round(3))

IR_COLS    = ["precision@k", "recall", "f1", "ndcg", "mrr", "hit_rate"]
RAGAS_COLS = ["ctx_relevance", "faithfulness", "answer_correct"]
ALL_COLS   = [c for c in IR_COLS + RAGAS_COLS if c in df.columns]

# ── 1. Heatmap ────────────────────────────────────────────────────────────────
fig_heat, ax_heat = plt.subplots(figsize=(14, max(3, len(df) * 0.9 + 1)))
sns.heatmap(
    df[ALL_COLS], ax=ax_heat, annot=True, fmt=".3f", cmap="YlGn",
    vmin=0, vmax=1, linewidths=0.5, cbar=True, annot_kws={"size": 9},
)
ax_heat.axvline(len(IR_COLS), color="white", linewidth=3)
ax_heat.set_title(f"All Metrics — {DATASET_NAME} (top_k={TOP_K})", fontsize=13)
ax_heat.tick_params(axis="x", rotation=40, labelsize=9)
ax_heat.tick_params(axis="y", rotation=0, labelsize=9)
plt.tight_layout()
fig_heat.savefig(FIG_DIR / "heatmap.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved heatmap.png")

# ── 2. Radar ──────────────────────────────────────────────────────────────────
n_met  = len(ALL_COLS)
angles = np.linspace(0, 2 * np.pi, n_met, endpoint=False).tolist() + [0]

fig_radar, ax_radar = plt.subplots(figsize=(8, 8), subplot_kw={"projection": "polar"})
ax_radar.set_theta_offset(np.pi / 2)
ax_radar.set_theta_direction(-1)
ax_radar.set_xticks(angles[:-1])
ax_radar.set_xticklabels(ALL_COLS, size=9)
ax_radar.set_ylim(0, 1)
ax_radar.set_yticks([0.25, 0.5, 0.75, 1.0])
ax_radar.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], size=7)

for i, (config, row) in enumerate(df[ALL_COLS].iterrows()):
    color = plt.cm.tab10.colors[i % 10]
    vals = row.tolist() + row.tolist()[:1]
    ax_radar.plot(angles, vals, color=color, linewidth=2, label=config)
    ax_radar.fill(angles, vals, color=color, alpha=0.1)

ax_radar.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15), fontsize=9)
ax_radar.set_title(f"Config Profiles — {DATASET_NAME} (top_k={TOP_K})", fontsize=13, pad=20)
plt.tight_layout()
fig_radar.savefig(FIG_DIR / "radar.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved radar.png")

# ── 3. Delta lollipop ─────────────────────────────────────────────────────────
_baselines = {"dense": "dense_baseline", "e2graph": "e2graph_baseline", "e2graph_dense": "e2graph_dense_baseline"}
_delta_rows = []
for cfg in CONFIGS:
    name, family = cfg["name"], cfg["rag"]
    base = _baselines[family]
    if name not in df.index or base not in df.index or name == base:
        continue
    delta = df.loc[name, ALL_COLS] - df.loc[base, ALL_COLS]
    _delta_rows.append({"name": name, **delta.to_dict()})

if _delta_rows:
    df_d = pd.DataFrame(_delta_rows).set_index("name")
    n = len(df_d)
    fig_lol, axes = plt.subplots(1, n, figsize=(max(10, n * 9), 5), sharey=False)
    if n == 1:
        axes = [axes]
    for ax, (aug, row) in zip(axes, df_d.iterrows()):
        c = ["#2ecc71" if v >= 0 else "#e74c3c" for v in row.values]
        ax.hlines(row.index, 0, row.values, colors=c, linewidth=2)
        ax.scatter(row.values, row.index, c=c, s=60, zorder=5)
        ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
        ax.set_title(aug, fontsize=11)
        ax.set_xlabel("delta vs baseline (green = improvement)", fontsize=9)
        ax.tick_params(axis="y", labelsize=9)
    fig_lol.suptitle(f"Augmentation Gain — {DATASET_NAME} (top_k={TOP_K})", fontsize=13)
    plt.tight_layout()
    fig_lol.savefig(FIG_DIR / "lollipop.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved lollipop.png")

print(f"\nAll figures saved to {FIG_DIR.resolve()}")
