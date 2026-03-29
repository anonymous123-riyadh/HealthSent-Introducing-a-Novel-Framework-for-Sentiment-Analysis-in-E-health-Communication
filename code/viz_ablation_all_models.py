# ============================================================
# viz_ablation_all_models.py
# Ablation visualizations across ALL models:
#   A) Composite two-panel trajectory (ribbon CI)
#   B) Box+strip pages per model (multi-page PDF)
# ============================================================

import os
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from scipy.stats import t

RESULTS_CSV = "gold_eval_groupcv_results_long_new_2.csv"
OUTDIR      = "ablation_all_models_viz"

plt.rcParams.update({
    "figure.dpi":       160,
    "savefig.dpi":      450,
    "font.size":        11,
    "axes.titlesize":   14,
    "axes.labelsize":   12,
    "legend.fontsize":  9,
    "xtick.labelsize":  10,
    "ytick.labelsize":  10,
})

STEP_ORDER = [("ST", 1, "+ST"), ("POS", 2, "+POS"), ("CONCEPT", 3, "+CON"), ("FACT", 4, "+FACT")]


# ============================================================
# Helpers
# ============================================================
def step_index(feat):
    s = str(feat); idx = 0
    for key, val, _ in STEP_ORDER:
        if key in s: idx = max(idx, val)
    return idx


def pretty_step(feat):
    s = str(feat)
    for key, _, label in reversed(STEP_ORDER):
        if key in s: return label
    return "BASE"


def sort_features_for_base(base, feats):
    keep = [f for f in feats if str(f).startswith(str(base))]
    return sorted(keep, key=lambda f: (step_index(f), str(f)))


def mean_ci(vals):
    vals = np.asarray(vals, float)[np.isfinite(np.asarray(vals, float))]
    n    = len(vals)
    mu   = float(np.mean(vals)) if n else np.nan
    if n < 2: return mu, np.nan, np.nan
    half = float(t.ppf(0.975, df=n - 1) * np.std(vals, ddof=1) / math.sqrt(n))
    return mu, mu - half, mu + half


def metric_label(metric):
    mapping = {"accuracy": "Accuracy", "acc": "Accuracy",
               "balanced_acc": "Balanced Accuracy", "macro_f1": "Macro F1"}
    return mapping.get(metric.lower(), metric)


def sort_clfs_by_final(sub, feats, metric):
    """Return classifiers sorted by mean performance on the final ablation step."""
    clfs = sorted(sub["clf"].unique())
    final_means = []
    for clf in clfs:
        g = sub[(sub["clf"] == clf) & (sub["feature"] == feats[-1])]
        final_means.append(float(np.mean(g[metric])) if len(g) else -1e9)
    return [c for _, c in sorted(zip(final_means, clfs), reverse=True)]


# ============================================================
# A) Composite two-panel trajectory with ribbon CI
# ============================================================
def _make_trajectory_ax(ax, df, base, metric, panel_letter, show_legend,
                         ci_style="ribbon", ci_top_k=3, ci_alpha=0.12):
    if metric not in df.columns:
        ax.axis("off")
        ax.text(0.5, 0.5, f"Missing column: {metric}", ha="center", va="center")
        return

    sub   = df[df["base"] == base].copy()
    feats = sort_features_for_base(base, sorted(sub["feature"].unique()))
    clfs  = sort_clfs_by_final(sub, feats, metric)

    if not feats or not clfs:
        ax.axis("off"); ax.text(0.5, 0.5, f"No data for base={base}", ha="center", va="center"); return

    xs = np.arange(len(feats))
    for rank, clf in enumerate(clfs):
        means, los, his = [], [], []
        for feat in feats:
            vals = sub[(sub["clf"] == clf) & (sub["feature"] == feat)][metric].values.astype(float)
            mu, lo, hi = mean_ci(vals)
            means.append(mu); los.append(lo); his.append(hi)
        means = np.asarray(means, float)
        los   = np.asarray(los,   float)
        his   = np.asarray(his,   float)
        ax.plot(xs, means, marker="o", linewidth=2, label=clf)
        if ci_style == "ribbon" and (ci_top_k is None or rank < ci_top_k):
            ok = np.isfinite(los) & np.isfinite(his)
            if np.any(ok):
                ax.fill_between(xs, los, his, where=ok, alpha=ci_alpha)

    ax.set_xticks(xs)
    ax.set_xticklabels([pretty_step(f) for f in feats])
    ax.set_xlabel("Ablation step"); ax.set_ylabel(metric_label(metric))
    ax.set_title(f"{panel_letter}  {metric_label(metric)}", loc="left", fontweight="bold")
    ax.grid(True, axis="y", alpha=0.25)
    if show_legend:
        ax.legend(loc="upper right", frameon=False)


def make_composite_two_panels(df, base, metric_a, metric_b, outdir):
    fig = plt.figure(figsize=(12.0, 5.2))
    gs  = fig.add_gridspec(1, 2, wspace=0.28)
    _make_trajectory_ax(fig.add_subplot(gs[0, 0]), df, base, metric_a, "A", show_legend=False)
    _make_trajectory_ax(fig.add_subplot(gs[0, 1]), df, base, metric_b, "B", show_legend=True)
    fig.suptitle(f"{base}: ablation trajectories — all models (mean ± 95% CI)", y=0.98, fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    stem = f"Composite_{base}_A-{metric_a}_B-{metric_b}"
    fig.savefig(os.path.join(outdir, f"{stem}.png"), bbox_inches="tight")
    fig.savefig(os.path.join(outdir, f"{stem}.pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"  Composite saved: {base}")


# ============================================================
# B) Box + strip pages (one page per model, multi-page PDF)
# ============================================================
def make_boxstrip_pages(df, base, metric, outdir):
    if metric not in df.columns: return

    sub   = df[df["base"] == base].copy()
    feats = sort_features_for_base(base, sorted(sub["feature"].unique()))
    clfs  = sort_clfs_by_final(sub, feats, metric)

    if not feats or not clfs: return

    out_pdf = os.path.join(outdir, f"BoxStripPages_{base}_{metric}.pdf")
    rng     = np.random.default_rng(0)

    with PdfPages(out_pdf) as pdf:
        for clf in clfs:
            gclf      = sub[sub["clf"] == clf]
            step_vals = [gclf[gclf["feature"] == f][metric].values.astype(float) for f in feats]

            fig = plt.figure(figsize=(9.8, 4.8))
            ax  = plt.gca()
            ax.boxplot(step_vals, positions=np.arange(len(feats)), widths=0.55,
                       showmeans=True, meanline=True, patch_artist=False)

            for i, vals in enumerate(step_vals):
                if len(vals) == 0: continue
                jitter = rng.normal(0, 0.05, size=len(vals))
                ax.scatter(np.full(len(vals), i) + jitter, vals, s=24, alpha=0.75)

            means = [np.mean(v) if len(v) else np.nan for v in step_vals]
            ax.plot(np.arange(len(feats)), means, marker="o", linewidth=2)

            ax.set_xticks(np.arange(len(feats)))
            ax.set_xticklabels([pretty_step(f) for f in feats])
            ax.set_xlabel("Ablation step"); ax.set_ylabel(metric_label(metric))
            ax.set_title(f"{base} — {clf}: ablation across folds (box + strip)")
            ax.grid(True, axis="y", alpha=0.25)
            plt.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)

    print(f"  BoxStrip PDF saved: {out_pdf}")


# ============================================================
# MAIN
# ============================================================
def main():
    os.makedirs(OUTDIR, exist_ok=True)

    candidates = [RESULTS_CSV,
                  "gold_eval_groupcv_results_long_new.csv",
                  "gold_eval_groupcv_results_long.csv"]
    path = next((p for p in candidates if os.path.exists(p)), None)
    if path is None:
        raise FileNotFoundError(f"Could not find results CSV. Tried: {candidates}")

    df = pd.read_csv(path)
    for c in ["fold", "base", "feature", "clf"]:
        if c not in df.columns: raise ValueError(f"Missing required column: {c}")

    df["fold"]    = pd.to_numeric(df["fold"], errors="coerce").astype("Int64")
    df["base"]    = df["base"].astype(str)
    df["feature"] = df["feature"].astype(str)
    df["clf"]     = df["clf"].astype(str)

    # Determine metric columns for Panel A (accuracy-type) and Panel B (macro-F1)
    acc_candidates = ["accuracy", "acc", "balanced_acc"]
    metric_a = next((c for c in acc_candidates if c in df.columns), None)
    metric_b = "macro_f1" if "macro_f1" in df.columns else None

    if metric_a is None:
        raise ValueError(f"No accuracy column found. Tried: {acc_candidates}")
    if metric_b is None:
        raise ValueError("No 'macro_f1' column found (needed for Panel B).")

    print(f"Panel A: {metric_a}  |  Panel B: {metric_b}")

    for base in sorted(df["base"].unique()):
        print(f"\n[{base}]")
        make_composite_two_panels(df, base, metric_a, metric_b, OUTDIR)
        make_boxstrip_pages(df, base, "macro_f1", OUTDIR)

    print(f"\nAll outputs saved to: {OUTDIR}")


if __name__ == "__main__":
    main()
