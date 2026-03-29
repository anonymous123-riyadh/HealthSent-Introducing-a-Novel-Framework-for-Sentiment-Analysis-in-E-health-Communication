# ============================================================
# viz_ablation_boxplot.py
# Boxplot + fold-trajectories + step-by-step gain text box.
# Works with the long CSV produced by train_pipeline.py.
# ============================================================

import os
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import t

RESULTS_CSV = "gold_eval_groupcv_results_long.csv"
OUTDIR      = "fig_stepgains_acc"

LADDER = {
    "BoW": ["BoW", "BoW + ST", "BoW + ST + POS", "BoW + ST + POS + CONCEPT", "BoW + ST + POS + CONCEPT + FACT"],
    "W2V": ["W2V", "W2V + ST", "W2V + ST + POS", "W2V + ST + POS + CONCEPT", "W2V + ST + POS + CONCEPT + FACT"],
    "C2V": ["C2V", "C2V + ST", "C2V + ST + POS", "C2V + ST + POS + CONCEPT", "C2V + ST + POS + CONCEPT + FACT"],
}


def ci95_mean(x):
    x  = np.asarray(x, dtype=float)
    n  = len(x)
    mu = float(np.mean(x)) if n else np.nan
    if n < 2:
        return mu, mu, mu
    sd   = float(np.std(x, ddof=1))
    half = float(t.ppf(0.975, df=n - 1) * sd / math.sqrt(n))
    return mu, mu - half, mu + half


def pick_classifier(df, base):
    prefs = {
        "BoW": ["SVM"],
        "W2V": ["SVM"],
        "C2V": ["VOTE(LR+SVM+RF+NB_GNB)", "SVM", "LR"],
    }
    avail = df[df["base"] == base]["clf"].unique().tolist()
    for c in prefs.get(base, []):
        if c in avail:
            return c
    # fallback: best mean macro_f1 on final (+FACT) step
    final_feat = LADDER[base][-1]
    sub = df[(df["base"] == base) & (df["feature"] == final_feat)]
    if sub.empty:
        raise ValueError(f"No rows for base={base}, feature={final_feat}")
    return sub.groupby("clf")["macro_f1"].mean().sort_values(ascending=False).index[0]


def plot_step_gains(df, base, clf, metric="acc"):
    ladder = LADDER[base]
    sub    = df[
        (df["base"] == base) & (df["clf"] == clf) & (df["feature"].isin(ladder))
    ][["fold", "feature", metric]].copy()

    piv = (sub.pivot_table(index="fold", columns="feature", values=metric, aggfunc="mean")
              .reindex(columns=ladder)
              .dropna(axis=0, how="any"))

    if piv.empty:
        raise ValueError(f"No complete folds for base={base}, clf={clf}. Check feature names in CSV.")

    x  = np.arange(1, len(ladder) + 1)
    nf = len(piv)

    step_stats = []
    for i in range(1, len(ladder)):
        prev, cur = ladder[i - 1], ladder[i]
        d  = (piv[cur] - piv[prev]).to_numpy()
        mu, lo, hi = ci95_mean(d)
        up = int((d > 0).sum())
        step_stats.append({"step_from": prev, "step_to": cur,
                           "delta_mean": mu, "ci_low": lo, "ci_high": hi,
                           "folds_up": up, "n_folds": nf})

    d_total = (piv[ladder[-1]] - piv[ladder[0]]).to_numpy()
    muT, loT, hiT = ci95_mean(d_total)
    upT = int((d_total > 0).sum())
    step_stats.append({"step_from": ladder[0], "step_to": ladder[-1],
                       "delta_mean": muT, "ci_low": loT, "ci_high": hiT,
                       "folds_up": upT, "n_folds": nf, "is_overall": True})

    fig = plt.figure(figsize=(12.5, 6.2))
    ax  = plt.gca()

    bp = ax.boxplot([piv[c].to_numpy() for c in ladder], positions=x, widths=0.55,
                    patch_artist=True, showfliers=False, whis=1.5)
    for box in bp["boxes"]:
        box.set_facecolor("#f0f0f0"); box.set_linewidth(1.8)
    for k in ["whiskers", "caps", "medians"]:
        for obj in bp[k]:
            obj.set_linewidth(1.6 if k != "medians" else 1.8)

    for _, row in piv.iterrows():
        y = row.to_numpy(dtype=float)
        ax.plot(x, y, linewidth=2.6, alpha=0.28)
        ax.scatter(x, y, s=90, alpha=0.9)

    ax.set_xticks(x)
    ax.set_xticklabels([base, "+ST", "+POS", "+CON", "+FACT"])
    ax.set_ylabel(metric)
    ax.grid(True, alpha=0.25)
    ax.set_title(f"{base} incremental ablation (fixed classifier = {clf}; {nf} folds)")

    short_to = {ladder[1]: "+ST", ladder[2]: "+POS", ladder[3]: "+CON", ladder[4]: "+FACT"}
    lines = []
    for s in step_stats:
        if s.get("is_overall", False):
            lines.append(
                f"Δoverall ({base}→+FACT): {s['delta_mean']:+.3f}  "
                f"(95% CI [{s['ci_low']:+.3f}, {s['ci_high']:+.3f}])   {s['folds_up']}/{nf}↑"
            )
        else:
            to_lab = short_to.get(s["step_to"], s["step_to"])
            lines.append(
                f"Δ{to_lab}: {s['delta_mean']:+.3f}  "
                f"(95% CI [{s['ci_low']:+.3f}, {s['ci_high']:+.3f}])   {s['folds_up']}/{nf}↑"
            )

    ax.text(0.02, 0.98, "\n".join(lines), transform=ax.transAxes,
            ha="left", va="top", fontsize=13,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="black", linewidth=1.8))

    plt.tight_layout()
    stem = f"Fig_incremental_boxstrip_stepgains_{base}_{metric}"
    png  = os.path.join(OUTDIR, f"{stem}.png")
    pdf  = os.path.join(OUTDIR, f"{stem}.pdf")
    fig.savefig(png, dpi=600, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return png, pdf, step_stats


def main():
    os.makedirs(OUTDIR, exist_ok=True)

    candidates = [RESULTS_CSV,
                  "gold_eval_groupcv_results_long_new.csv",
                  "gold_eval_groupcv_results_long_new_2.csv"]
    path = next((p for p in candidates if os.path.exists(p)), None)
    if path is None:
        raise FileNotFoundError(f"Could not find results CSV. Tried: {candidates}")

    df = pd.read_csv(path)
    for c in ["fold", "base", "feature", "clf", "acc"]:
        if c not in df.columns:
            raise ValueError(f"Missing required column: {c}")
    df["fold"]    = df["fold"].astype(int)
    df["base"]    = df["base"].astype(str)
    df["feature"] = df["feature"].astype(str)
    df["clf"]     = df["clf"].astype(str)

    all_stats = []
    for base in ["BoW", "W2V", "C2V"]:
        clf = pick_classifier(df, base)
        png, pdf, stats = plot_step_gains(df, base, clf, metric="acc")
        print(f"[OK] {base} (clf={clf})")
        print("  ", png)
        print("  ", pdf)
        all_stats.extend(stats)

    stats_df = pd.DataFrame(all_stats)
    stats_csv = os.path.join(OUTDIR, "incremental_step_gain_stats_acc.csv")
    stats_df.to_csv(stats_csv, index=False)
    print("\nSaved step-gain stats:", stats_csv)
    print(stats_df.to_string(index=False))


if __name__ == "__main__":
    main()
