# ============================================================
# viz_alt_methods.py
# Alternative visualizations: trajectory + CI, rank bump,
# best-per-base bar, dumbbell, and per-step forest plots.
# ============================================================

import os
from typing import List, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import t

RESULTS_CSV = "gold_eval_groupcv_results_long_new_2.csv"
OUTPUT_DIR  = "alt_viz_methods"

plt.rcParams["font.size"]       = 9
plt.rcParams["axes.titlesize"]  = 10
plt.rcParams["axes.labelsize"]  = 9
plt.rcParams["legend.fontsize"] = 8


# ============================================================
# Feature ladder
# ============================================================
class FeatureLadder:
    def __init__(self):
        self.ladders = {
            "BoW": ["BoW", "BoW + ST", "BoW + ST + POS", "BoW + ST + POS + CONCEPT", "BoW + ST + POS + CONCEPT + FACT"],
            "W2V": ["W2V", "W2V + ST", "W2V + ST + POS", "W2V + ST + POS + CONCEPT", "W2V + ST + POS + CONCEPT + FACT"],
            "C2V": ["C2V", "C2V + ST", "C2V + ST + POS", "C2V + ST + POS + CONCEPT", "C2V + ST + POS + CONCEPT + FACT"],
        }
        self.features, self.bases, self.labels = [], [], []
        for base, ladder in self.ladders.items():
            self.features.extend(ladder)
            self.bases.extend([base] * len(ladder))
            self.labels.extend([base] + ["+ST", "+POS", "+CON", "+FACT"])
        self.x_positions      = np.arange(len(self.features))
        self.divider_positions = [4.5, 9.5]

    def get_base_ladder(self, base):  return self.ladders.get(base, [])
    def get_final_feature(self, base): return self.ladders[base][-1] if base in self.ladders else ""


# ============================================================
# Stats
# ============================================================
def calculate_ci(values, confidence=0.95):
    values = np.asarray(values, dtype=float)
    n      = len(values)
    if n == 0: return np.nan, np.nan, np.nan
    mean   = np.mean(values)
    if n < 2: return mean, np.nan, np.nan
    margin = t.ppf((1 + confidence) / 2, df=n - 1) * np.std(values, ddof=1) / np.sqrt(n)
    return mean, mean - margin, mean + margin


# ============================================================
# Aggregator
# ============================================================
class ResultsAggregator:
    def __init__(self, df, metric):
        self.df     = df
        self.metric = metric
        self.aggregated = None

    def aggregate(self):
        rows = []
        for (base, feature, clf), g in self.df.groupby(["base", "feature", "clf"]):
            mean, lo, hi = calculate_ci(g[self.metric].values)
            rows.append({"base": base, "feature": feature, "clf": clf,
                         "n_folds": g["fold"].nunique(),
                         self.metric: mean, f"{self.metric}_low": lo, f"{self.metric}_high": hi})
        self.aggregated = pd.DataFrame(rows)
        return self.aggregated

    def get_top_classifiers(self, base, ladder, top_k=4):
        if self.aggregated is None: self.aggregate()
        ff  = ladder.get_final_feature(base)
        sub = self.aggregated[(self.aggregated["base"] == base) & (self.aggregated["feature"] == ff)]
        return sub.sort_values(self.metric, ascending=False).head(top_k)["clf"].tolist()


# ============================================================
# Main visualizations
# ============================================================
class AltVisualizations:
    def __init__(self, aggregator, ladder):
        self.agg    = aggregator.aggregated
        self.ladder = ladder
        self.metric = aggregator.metric

    def _dividers(self, ax):
        for pos in self.ladder.divider_positions:
            ax.axvline(pos, linestyle="--", linewidth=0.8, alpha=0.4, color="gray")

    def plot_trajectories(self, ax, classifiers):
        for clf in classifiers:
            y, lo, hi = [], [], []
            for base, feat in zip(self.ladder.bases, self.ladder.features):
                r = self.agg[(self.agg["base"] == base) & (self.agg["feature"] == feat) & (self.agg["clf"] == clf)]
                if r.empty:
                    y.append(np.nan); lo.append(np.nan); hi.append(np.nan)
                else:
                    row = r.iloc[0]
                    y.append(row[self.metric]); lo.append(row[f"{self.metric}_low"]); hi.append(row[f"{self.metric}_high"])
            ax.plot(self.ladder.x_positions, y, marker="o", linewidth=2, label=clf, markersize=5)
            mask = ~np.isnan(y) & ~np.isnan(lo) & ~np.isnan(hi)
            if np.any(mask):
                ax.vlines(self.ladder.x_positions[mask],
                          np.array(lo)[mask], np.array(hi)[mask], linewidth=0.8, alpha=0.5)
        self._dividers(ax)
        ax.set_xticks(self.ladder.x_positions)
        ax.set_xticklabels(self.ladder.labels, rotation=40, ha="right")
        ax.set_ylabel(self.metric); ax.set_title(f"Performance trajectories\n(mean ± 95% CI)")
        ax.grid(True, alpha=0.2, linestyle="--")
        ax.legend(fontsize=7, ncol=2, frameon=True)

    def plot_rank_bump(self, ax, classifiers):
        ranks = {clf: [] for clf in classifiers}
        for base, feat in zip(self.ladder.bases, self.ladder.features):
            sub = self.agg[(self.agg["base"] == base) & (self.agg["feature"] == feat) &
                           (self.agg["clf"].isin(classifiers))][["clf", self.metric]]
            if sub.empty:
                for clf in classifiers: ranks[clf].append(np.nan)
                continue
            sub  = sub.sort_values(self.metric, ascending=False).reset_index(drop=True)
            rk   = {row["clf"]: i + 1 for i, row in sub.iterrows()}
            for clf in classifiers: ranks[clf].append(rk.get(clf, np.nan))
        for clf in classifiers:
            ax.plot(self.ladder.x_positions, ranks[clf], marker="o", linewidth=1.5, markersize=4)
        self._dividers(ax)
        ax.set_xticks(self.ladder.x_positions)
        ax.set_xticklabels(self.ladder.labels, rotation=40, ha="right")
        ax.set_ylabel("Rank (1 = best)"); ax.set_title("Rank bump chart")
        ax.invert_yaxis(); ax.grid(True, alpha=0.2, linestyle="--")

    def plot_best_per_base(self, ax):
        bases = ["BoW", "W2V", "C2V"]
        vals, names = [], []
        for b in bases:
            ff  = self.ladder.get_final_feature(b)
            sub = self.agg[(self.agg["base"] == b) & (self.agg["feature"] == ff)].sort_values(self.metric, ascending=False)
            if not sub.empty:
                vals.append(sub.iloc[0][self.metric]); names.append(sub.iloc[0]["clf"])
            else:
                vals.append(np.nan); names.append("N/A")
        ax.bar(np.arange(3), vals, color=["skyblue", "lightgreen", "lightcoral"])
        ax.set_xticks(np.arange(3)); ax.set_xticklabels(bases)
        ax.set_ylabel(self.metric); ax.set_title("Best classifier per base\n(+FACT feature set)")
        ax.grid(True, axis="y", alpha=0.2, linestyle="--")
        for i, (v, n) in enumerate(zip(vals, names)):
            if not np.isnan(v):
                ax.text(i, v * 0.98, n, ha="center", va="top", fontsize=7, fontweight="bold")

    def plot_dumbbell(self, ax, base="BoW"):
        baseline = self.ladder.get_base_ladder(base)[0]
        final    = self.ladder.get_base_ladder(base)[-1]
        b0 = self.agg[(self.agg["base"] == base) & (self.agg["feature"] == baseline)][["clf", self.metric]]
        b1 = self.agg[(self.agg["base"] == base) & (self.agg["feature"] == final)][["clf", self.metric]]
        mrg = pd.merge(b0, b1, on="clf", suffixes=("_base", "_final"))
        mrg = mrg.sort_values(f"{self.metric}_final", ascending=True).reset_index(drop=True)
        for i, row in mrg.iterrows():
            ax.plot([row[f"{self.metric}_base"], row[f"{self.metric}_final"]], [i, i], linewidth=2, color="gray", alpha=0.7)
            ax.scatter([row[f"{self.metric}_base"], row[f"{self.metric}_final"]], [i, i], s=40, zorder=5)
        ax.set_yticks(np.arange(len(mrg))); ax.set_yticklabels(mrg["clf"].tolist())
        ax.set_xlabel(self.metric); ax.set_title(f"Dumbbell ({base}): baseline → +FACT")
        ax.grid(True, alpha=0.2, linestyle="--")

    def save_main_figure(self, classifiers, output_dir):
        fig = plt.figure(figsize=(12, 8))
        ax1 = plt.subplot(2, 2, 1); self.plot_trajectories(ax1, classifiers)
        ax2 = plt.subplot(2, 2, 2); self.plot_rank_bump(ax2, classifiers)
        ax3 = plt.subplot(2, 2, 3); self.plot_best_per_base(ax3)
        ax4 = plt.subplot(2, 2, 4); self.plot_dumbbell(ax4, base="BoW")
        fig.suptitle(f"Alternative visualizations — {self.metric}", fontsize=12, y=1.02)
        plt.tight_layout()
        for ext in ["png", "pdf"]:
            fig.savefig(os.path.join(output_dir, f"alternative_visualizations_{self.metric}.{ext}"),
                        dpi=300, bbox_inches="tight")
        plt.close(fig)
        print("Saved main figure.")


# ============================================================
# Delta / forest plot analysis
# ============================================================
STEP_PAIRS = [(0, 1, "+ST"), (1, 2, "+POS"), (2, 3, "+CON"), (3, 4, "+FACT"), (0, 4, "OVERALL")]


class DeltaAnalyzer:
    def __init__(self, df, metric, ladder):
        self.df     = df
        self.metric = metric
        self.ladder = ladder

    def calculate_deltas(self):
        rows = []
        for base, ladder_steps in self.ladder.ladders.items():
            for clf, g in self.df[self.df["base"] == base].groupby("clf"):
                piv = g.pivot_table(index="fold", columns="feature", values=self.metric, aggfunc="mean")
                if not set(ladder_steps).issubset(piv.columns): continue
                for i_s, i_e, step_name in STEP_PAIRS:
                    d = (piv[ladder_steps[i_e]] - piv[ladder_steps[i_s]]).dropna()
                    if len(d) == 0: continue
                    mean, lo, hi = calculate_ci(d.values)
                    pos = int((d.values > 0).sum())
                    rows.append({"base": base, "clf": clf, "step": step_name,
                                 "delta": mean, "ci_low": lo, "ci_high": hi,
                                 "n_folds": len(d), "positive_folds": pos,
                                 "positive_ratio": pos / len(d)})
        return pd.DataFrame(rows)

    def plot_forest(self, base, output_dir, top_n=6):
        deltas_df  = self.calculate_deltas()
        base_delta = deltas_df[deltas_df["base"] == base].copy()
        top_clfs   = base_delta[base_delta["step"] == "OVERALL"].nlargest(top_n, "delta")["clf"].tolist()
        filtered   = base_delta[base_delta["clf"].isin(top_clfs)]

        plot_data = []
        for clf in top_clfs:
            for step in ["+ST", "+POS", "+CON", "+FACT", "OVERALL"]:
                sd = filtered[(filtered["clf"] == clf) & (filtered["step"] == step)]
                if not sd.empty: plot_data.append(sd.iloc[0].to_dict())
        plot_df = pd.DataFrame(plot_data)

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.axvline(0, color="black", linewidth=0.8, alpha=0.7)
        y_pos = np.arange(len(plot_df))[::-1]
        for y, row in zip(y_pos, plot_df.itertuples()):
            ax.hlines(y, row.ci_low, row.ci_high, linewidth=2, color="steelblue", alpha=0.8)
            ax.scatter(row.delta, y, s=40, color="darkblue", zorder=5)
            ax.text(row.ci_high + 0.002, y, f"{row.positive_folds}/{row.n_folds}", va="center", fontsize=7)
        ax.set_yticks(y_pos)
        ax.set_yticklabels([f"{r.clf}  {r.step}" for r in plot_df.itertuples()], fontsize=8)
        ax.set_xlabel(f"Δ {self.metric}")
        ax.set_title(f"{base}: performance deltas between feature steps\n(mean ± 95% CI)")
        ax.grid(True, axis="x", alpha=0.2, linestyle="--")
        plt.tight_layout()
        for ext in ["png", "pdf"]:
            fig.savefig(os.path.join(output_dir, f"forest_deltas_{base}_{self.metric}.{ext}"),
                        dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"  Forest plot saved: {base}")
        return plot_df


# ============================================================
# MAIN
# ============================================================
def select_metric(df, preferred="macro_f1"):
    prefs = ["macro_f1", "balanced_acc", "weighted_f1", "micro_f1", "acc", "mcc", "kappa"]
    avail = [m for m in prefs if m in df.columns]
    if not avail: raise ValueError("No preferred metric found.")
    return preferred if preferred in avail else avail[0]


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    candidates = [RESULTS_CSV,
                  "gold_eval_groupcv_results_long_new.csv",
                  "gold_eval_groupcv_results_long.csv"]
    path = next((p for p in candidates if os.path.exists(p)), None)
    if path is None:
        raise FileNotFoundError(f"Could not find results CSV. Tried: {candidates}")

    df = pd.read_csv(path)
    for c in ["fold", "base", "feature", "clf"]:
        if c not in df.columns: raise ValueError(f"Missing column: {c}")
    df["fold"]    = df["fold"].astype(int)
    df["base"]    = df["base"].astype(str)
    df["feature"] = df["feature"].astype(str)
    df["clf"]     = df["clf"].astype(str)

    metric = select_metric(df)
    print(f"Using metric: {metric}")

    ladder     = FeatureLadder()
    aggregator = ResultsAggregator(df, metric)
    aggregator.aggregate()

    top_classifiers = sorted(set(
        c for base in ["BoW", "W2V", "C2V"]
        for c in aggregator.get_top_classifiers(base, ladder, top_k=4)
    ))
    print(f"Selected {len(top_classifiers)} classifiers: {top_classifiers}")

    viz = AltVisualizations(aggregator, ladder)
    viz.save_main_figure(top_classifiers, OUTPUT_DIR)

    print("Performing delta / forest analysis...")
    delta_analyzer = DeltaAnalyzer(df, metric, ladder)
    all_deltas     = delta_analyzer.calculate_deltas()
    all_deltas.to_csv(os.path.join(OUTPUT_DIR, f"all_step_deltas_{metric}.csv"), index=False)

    for base in ["BoW", "W2V", "C2V"]:
        result_df = delta_analyzer.plot_forest(base, OUTPUT_DIR, top_n=6)
        result_df.to_csv(os.path.join(OUTPUT_DIR, f"delta_results_{base}_{metric}.csv"), index=False)

    print(f"\nAll visualizations saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
