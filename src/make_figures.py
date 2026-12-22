"""Render figures from the same run, including its held-out scores."""
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import RESULTS_JSON, FIG_DIR, ANALYSIS_DIR

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.linewidth": 0.8,
    "figure.dpi": 110,
})

COLORS = {
    "S1": "#1f77b4",
    "S2": "#d62728",
    "S3": "#2ca02c",
    "model": "#7f7f7f",
    "human": "#9467bd",
}
NAME = {
    "S1_threshold": "S1: confidence",
    "S2_two_dim": "S2: two-dim",
    "S3_ldt": "S3: uncertainty",
}

os.makedirs(FIG_DIR, exist_ok=True)


def fig1_pr_curve(r):
    """Figure 1: precision-recall curve of the shared XGBoost baseline."""
    with np.load(os.path.join(ANALYSIS_DIR, "predictions.npz")) as saved:
        yte, p = saved["labels"], saved["scores"]
    from sklearn.metrics import precision_recall_curve, average_precision_score
    prec, rec, _ = precision_recall_curve(yte, p)
    ap = average_precision_score(yte, p)

    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.plot(rec, prec, lw=1.6, color=COLORS["S1"])
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.25, lw=0.5)
    ax.text(0.55, 0.55, "AUPRC = %.3f" % ap, fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig1_pr_curve.png"), dpi=300)
    plt.close(fig)


def fig2_recall_capacity(r):
    """Figure 2: recall as a function of review capacity."""
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    caps = [c * 100 for c in r["capacity_ratios"]]
    for key, label in NAME.items():
        rows = r["strategies"][key]
        recall = [100 * m["recall"] for m in rows]
        ax.plot(caps, recall, marker="o", ms=4, lw=1.6, color=COLORS[key[:2]],
                label=label)
    ax.axhline(100 * r["model"]["pure_model_detected"] / r["dataset"]["n_fraud_test"],
               color=COLORS["model"], ls="--", lw=1.2, label="pure model (auto)")
    ax.axhline(100 * r["model"]["pure_human_detected"] / r["dataset"]["n_fraud_test"],
               color=COLORS["human"], ls=":", lw=1.2, label="pure human (review all)")
    ax.set_xlabel("Review capacity (share of test cases deferred, %)")
    ax.set_ylabel("Recall (%)")
    ax.set_xlim(0, 21)
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1, .5), fontsize=7)
    ax.grid(alpha=0.25, lw=0.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig2_recall_capacity.png"), dpi=300)
    plt.close(fig)


def fig3_cost(r):
    """Figure 3: total cost vs analyst unit cost at a fixed 5% capacity.

    At a fixed review capacity every strategy reviews the same number of
    cases, so the cost lines are parallel and differ only by the expected
    missed frauds. The figure is included to show cost magnitudes and the
    position of the two baselines, not as a sensitivity finding.
    """
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    c = r["cost_sensitivity"]
    ratios = c["cost_ratios"]
    for key, label in NAME.items():
        costs = [c["curves"][key]["costs"][str(x)] for x in ratios]
        ax.plot(ratios, costs, marker="s", ms=4, lw=1.6, color=COLORS[key[:2]],
                label=label)
    pm = [c["curves"]["pure_model"]["costs"][str(x)] for x in ratios]
    ph = [c["curves"]["pure_human"]["costs"][str(x)] for x in ratios]
    ax.plot(ratios, pm, color=COLORS["model"], ls="--", lw=1.2, label="pure model")
    ax.plot(ratios, ph, color=COLORS["human"], ls=":", lw=1.2, label="pure human")
    ax.set_xlabel("Analyst unit cost as a ratio of missed-fraud loss c")
    ax.set_ylabel("Total operational cost (normalised units)")
    ax.set_xlim(0, 0.52)
    ax.legend(frameon=False, loc="upper left", ncol=1)
    ax.grid(alpha=0.25, lw=0.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig3_cost.png"), dpi=300)
    plt.close(fig)


def fig4_robustness(r):
    """Figure 4: recall and amount capture vs the amount weight of S2."""
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    w = [d["w"] for d in r["robustness"]["w_sweep"]]
    rec = [100 * d["recall"] for d in r["robustness"]["w_sweep"]]
    ac = [100 * d["amount_capture_rate"] for d in r["robustness"]["w_sweep"]]
    fd = [d["fraud_deferred"] for d in r["robustness"]["w_sweep"]]
    ax.plot(w, rec, marker="o", ms=4, lw=1.6, color=COLORS["S2"],
            label="recall (equal count)")
    ax.plot(w, ac, marker="s", ms=4, lw=1.6, color=COLORS["S3"], ls="-.",
            label="amount-weighted capture")
    ax.set_xlabel("Amount weight w in the S2 composite score")
    ax.set_ylabel("Share at 5% capacity (%)")
    ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.25, lw=0.5)
    ax2 = ax.twinx()
    ax2.plot(w, fd, marker="x", ms=5, lw=1.2, color=COLORS["model"], ls="--")
    ax2.set_ylabel("Frauds deferred (count)", color=COLORS["model"])
    ax2.tick_params(axis="y", labelcolor=COLORS["model"])
    ax.legend(frameon=False, loc="lower left", ncol=1)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig4_robustness.png"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    with open(RESULTS_JSON, encoding="utf-8") as f:
        r = json.load(f)
    fig1_pr_curve(r)
    fig2_recall_capacity(r)
    fig3_cost(r)
    fig4_robustness(r)
    print("figures written to", FIG_DIR)
