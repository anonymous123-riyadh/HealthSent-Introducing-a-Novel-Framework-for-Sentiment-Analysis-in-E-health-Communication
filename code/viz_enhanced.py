# ============================================================
# viz_enhanced.py
# Enhanced visualizations: waterfall, ridge density, radar,
# violin+swarm, gain matrix, annotated streamgraph.
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import t, gaussian_kde

RESULTS_CSV = "gold_eval_groupcv_results_long_new_2.csv"
OUTPUT_DIR  = "viz_enhanced"

plt.rcParams["font.size"]      = 9
plt.rcParams["axes.titlesize"] = 10
plt.rcParams["axes.labelsize"] = 9
sns.set_style("whitegrid")

LADDERS = {
    "BoW": ["BoW", "BoW + ST", "BoW + ST + POS", "BoW + ST + POS + CONCEPT", "BoW + ST + POS + CONCEPT + FACT"],
    "W2V": ["W2V", "W2V + ST", "W2V + ST + POS", "W2V + ST + POS + CONCEPT", "W2V + ST + POS + CONCEPT + FACT"],
    "C2V": ["C2V", "C2V + ST", "C2V + ST + POS", "C2V + ST + POS + CONCEPT", "C2V + ST + POS + CONCEPT + FACT"],
}
STAGE_LABELS = ["Baseline", "+ST", "+POS", "+CON", "+FACT"]


def top_clfs(df, base, metric, n=3):
    ff  = LADDERS[base][-1]
    sub = df[(df["base"] == base) & (df["feature"] == ff)]
    return sub.groupby("clf")[metric].mean().nlargest(n).index.tolist()


def mean_score(df, base, feature, clf, metric):
    sub = df[(df["base"] == base) & (df["feature"] == feature) & (df["clf"] == clf)]
    return sub[metric].mean() if not sub.empty else np.nan


# ============================================================
# 1) Waterfall chart
# ============================================================
class EnhancementVisualizer:
    def __init__(self, df, metric, output_dir):
        self.df  = df
        self.m   = metric
        self.out = output_dir

    def waterfall_chart(self, base, classifiers=None):
        ladder = LADDERS[base]
        if classifiers is None:
            classifiers = top_clfs(self.df, base, self.m, n=3)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))

        for idx, clf in enumerate(classifiers):
            y = np.array([mean_score(self.df, base, f, clf, self.m) for f in ladder])
            increases = np.diff(y)
            for i in range(len(increases)):
                color = "green" if increases[i] > 0 else "red"
                ax1.bar(i + 0.5 + idx * 0.2, increases[i], bottom=y[i],
                        width=0.2, color=color, alpha=0.7, label=clf if i == 0 else "")
            ax1.plot(np.arange(len(ladder)) + idx * 0.2, y, "o-", linewidth=1, alpha=0.5)

        ax1.set_xticks(np.arange(len(ladder)) + 0.3)
        ax1.set_xticklabels(STAGE_LABELS, rotation=45)
        ax1.set_ylabel(f"Δ {self.m}"); ax1.set_title(f"{base}: stepwise increases")
        ax1.legend()

        # Cumulative increase heatmap
        data = []
        for clf in classifiers:
            baseline = mean_score(self.df, base, ladder[0], clf, self.m)
            row = [mean_score(self.df, base, f, clf, self.m) - baseline for f in ladder[1:]]
            data.append(row)
        im = ax2.imshow(data, cmap="RdYlGn", aspect="auto")
        ax2.set_yticks(range(len(classifiers))); ax2.set_yticklabels(classifiers)
        ax2.set_xticks(range(len(STAGE_LABELS) - 1)); ax2.set_xticklabels(STAGE_LABELS[1:])
        ax2.set_title(f"{base}: cumulative increase heatmap")
        plt.colorbar(im, ax=ax2, label=f"Δ {self.m}")
        plt.tight_layout()
        plt.savefig(os.path.join(self.out, f"waterfall_{base}_{self.m}.png"), dpi=300, bbox_inches="tight")
        plt.close()

    def ridge_density(self, base):
        ladder = LADDERS[base]
        clfs   = top_clfs(self.df, base, self.m, n=6)
        fig, axes = plt.subplots(3, 2, figsize=(12, 10))
        axes = axes.flatten()
        x_range = np.linspace(0, 1, 200)
        colors  = plt.cm.Blues(np.linspace(0.3, 0.9, len(ladder)))

        for idx, clf in enumerate(clfs[:6]):
            ax  = axes[idx]
            all_dens = []
            for i, feat in enumerate(ladder):
                data = self.df[(self.df["base"] == base) & (self.df["feature"] == feat) &
                               (self.df["clf"] == clf)][self.m].values
                if len(data) > 1:
                    dens = gaussian_kde(data)(x_range)
                    all_dens.append(dens)
                    ax.fill_between(x_range, dens * 0.8, alpha=0.3, color=colors[i])
                    ax.plot(x_range, dens * 0.8, color=colors[i], linewidth=1)
            if len(all_dens) >= 2:
                peaks = [x_range[np.argmax(d)] for d in all_dens]
                for i in range(len(peaks) - 1):
                    if peaks[i + 1] > peaks[i]:
                        ax.annotate("", xy=(peaks[i + 1], 0.1), xytext=(peaks[i], 0.1),
                                    arrowprops=dict(arrowstyle="->", color="red", lw=2))
            ax.set_xlabel(self.m); ax.set_ylabel("Density")
            ax.set_title(f"{clf}\nDistribution shift")
        plt.suptitle(f"{base}: distribution evolution with feature additions", fontsize=12)
        plt.tight_layout()
        plt.savefig(os.path.join(self.out, f"ridge_distribution_{base}_{self.m}.png"), dpi=300, bbox_inches="tight")
        plt.close()

    def violin_swarm(self, base):
        ladder = LADDERS[base]
        clfs   = top_clfs(self.df, base, self.m, n=6)
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()

        for idx, clf in enumerate(clfs[:6]):
            ax     = axes[idx]
            stages = []
            labels = []
            for i, feat in enumerate(ladder):
                vals = self.df[(self.df["base"] == base) & (self.df["feature"] == feat) &
                               (self.df["clf"] == clf)][self.m].values
                if len(vals) > 0:
                    stages.append(vals)
                    labels.append(STAGE_LABELS[i])
            if not stages: continue
            parts = ax.violinplot(stages, showmeans=True, showmedians=True)
            for pc in parts["bodies"]:
                pc.set_facecolor("#D43F3A"); pc.set_alpha(0.7)
            for i, vals in enumerate(stages):
                jitter = np.random.normal(i + 1, 0.04, size=len(vals))
                ax.scatter(jitter, vals, alpha=0.6, s=20, color="black")
            means = [np.mean(v) for v in stages]
            for i in range(len(means) - 1):
                if means[i + 1] > means[i]:
                    gain = means[i + 1] - means[i]
                    ax.annotate(f"+{gain:.3f}", xy=(i + 1.5, means[i] + gain / 2),
                                xytext=(i + 1.5, means[i] + gain / 2 + 0.02),
                                ha="center", va="bottom",
                                arrowprops=dict(arrowstyle="->", color="green"),
                                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
            ax.set_xticks(range(1, len(labels) + 1)); ax.set_xticklabels(labels, rotation=45)
            ax.set_ylabel(self.m); ax.set_title(f"{clf}\nDistribution evolution")
            ax.grid(True, alpha=0.3)
        plt.suptitle(f"{base}: violin + swarm plots", fontsize=12, y=1.02)
        plt.tight_layout()
        plt.savefig(os.path.join(self.out, f"violin_swarm_{base}_{self.m}.png"), dpi=300, bbox_inches="tight")
        plt.close()

    def radar_comparison(self):
        bases  = ["BoW", "W2V", "C2V"]
        angles = np.linspace(0, 2 * np.pi, len(STAGE_LABELS), endpoint=False).tolist()
        angles += angles[:1]
        fig = plt.figure(figsize=(14, 10))

        imp_data = {}
        for base in bases:
            ladder   = LADDERS[base]
            baseline = {}
            for i, feat in enumerate(ladder):
                d = self.df[(self.df["base"] == base) & (self.df["feature"] == feat)][self.m]
                mean = d.mean() if not d.empty else np.nan
                if i == 0:
                    baseline["stage_0"] = {"mean": mean, "improvement": 0, "relative_improvement": 0}
                else:
                    delta = mean - baseline["stage_0"]["mean"]
                    rel   = delta / max(baseline["stage_0"]["mean"], 1e-9)
                    baseline[f"stage_{i}"] = {"mean": mean, "improvement": delta, "relative_improvement": rel}
            imp_data[base] = baseline

        for idx, base in enumerate(bases, 1):
            ax = fig.add_subplot(2, 2, idx, polar=True)
            vals = [max(0, imp_data[base].get(f"stage_{i}", {}).get("relative_improvement", 0))
                    for i in range(len(STAGE_LABELS))]
            vals += vals[:1]
            ax.plot(angles, vals, "o-", linewidth=2)
            ax.fill(angles, vals, alpha=0.25)
            ax.set_xticks(angles[:-1]); ax.set_xticklabels(STAGE_LABELS)
            ax.set_title(f"{base}: relative improvement radar", y=1.08)

        ax_comp = fig.add_subplot(2, 2, 4)
        x = np.arange(len(STAGE_LABELS) - 1)
        for i, base in enumerate(bases):
            ladder = LADDERS[base]
            b0 = mean_score(self.df, base, ladder[0], None, self.m)
            imps = []
            for feat in ladder[1:]:
                mn = self.df[(self.df["base"] == base) & (self.df["feature"] == feat)][self.m].mean()
                bm = self.df[(self.df["base"] == base) & (self.df["feature"] == ladder[0])][self.m].mean()
                imps.append(mn - bm)
            ax_comp.bar(x + i * 0.25, imps, 0.25, label=base, alpha=0.7)
        ax_comp.set_xlabel("Feature addition"); ax_comp.set_ylabel(f"Δ {self.m}")
        ax_comp.set_title("Absolute improvement comparison")
        ax_comp.set_xticks(x + 0.25); ax_comp.set_xticklabels(["+ST", "+POS", "+CON", "+FACT"])
        ax_comp.legend(); ax_comp.grid(True, alpha=0.3)

        plt.suptitle("Multi-perspective improvement analysis", fontsize=14, y=1.02)
        plt.tight_layout()
        plt.savefig(os.path.join(self.out, f"radar_comparison_{self.m}.png"), dpi=300, bbox_inches="tight")
        plt.close()

    def annotated_streamgraph(self, base):
        ladder = LADDERS[base]
        clfs   = top_clfs(self.df, base, self.m, n=5)
        fig, ax = plt.subplots(figsize=(12, 8))
        x = np.arange(len(ladder))
        y_base = np.zeros(len(ladder))

        for clf in clfs:
            y_vals = np.array([mean_score(self.df, base, f, clf, self.m) for f in ladder])
            ax.fill_between(x, y_base, y_base + y_vals, alpha=0.6, label=clf)
            for i in range(1, len(y_vals)):
                gain = y_vals[i] - y_vals[i - 1]
                if gain > 0.01:
                    ax.annotate(f"+{gain:.3f}", xy=(i, y_base[i] + y_vals[i]),
                                xytext=(i, y_base[i] + y_vals[i] + 0.02),
                                ha="center", va="bottom", fontsize=7,
                                arrowprops=dict(arrowstyle="->", color="green", lw=1))
            y_base += y_vals

        ax.set_xticks(x); ax.set_xticklabels(STAGE_LABELS)
        ax.set_ylabel(f"Cumulative {self.m}")
        ax.set_title(f"{base}: streamgraph with annotated improvements")
        ax.legend(loc="upper left"); ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(self.out, f"streamgraph_{base}_{self.m}.png"), dpi=300, bbox_inches="tight")
        plt.close()


# ============================================================
# 2) Gain matrix
# ============================================================
class GainMatrixVisualizer:
    def __init__(self, df, metric, output_dir):
        self.df  = df
        self.m   = metric
        self.out = output_dir

    def create_gain_matrix(self, base):
        ladder = LADDERS[base]
        clfs   = self.df[self.df["base"] == base]["clf"].unique()
        matrix_rows = []
        valid_clfs  = []
        for clf in clfs:
            b0 = self.df[(self.df["base"] == base) & (self.df["feature"] == ladder[0]) &
                         (self.df["clf"] == clf)][self.m]
            if b0.empty: continue
            row = [self.df[(self.df["base"] == base) & (self.df["feature"] == f) &
                           (self.df["clf"] == clf)][self.m].mean() - b0.mean()
                   if not self.df[(self.df["base"] == base) & (self.df["feature"] == f) &
                                  (self.df["clf"] == clf)].empty else np.nan
                   for f in ladder[1:]]
            matrix_rows.append(row)
            valid_clfs.append(clf)

        M = np.array(matrix_rows)
        feat_labels = ["+ST", "+POS", "+CON", "+FACT"]

        fig = plt.figure(figsize=(14, 10))

        ax1 = plt.subplot(2, 3, 1)
        im1 = ax1.imshow(M, cmap="RdYlGn", aspect="auto")
        ax1.set_title(f"{base}: absolute gain matrix")
        ax1.set_xticks(range(len(feat_labels))); ax1.set_xticklabels(feat_labels, rotation=45)
        ax1.set_yticks(range(len(valid_clfs))); ax1.set_yticklabels(valid_clfs, fontsize=7)
        plt.colorbar(im1, ax=ax1, label=f"Δ {self.m}")

        ax2 = plt.subplot(2, 3, 2)
        cum = np.nancumsum(M, axis=1)
        for i in range(len(valid_clfs)):
            ax2.plot(range(len(feat_labels)), cum[i], marker="o", label=valid_clfs[i] if i < 5 else "")
        ax2.set_title("Cumulative gain trajectories")
        ax2.set_xticks(range(len(feat_labels))); ax2.set_xticklabels(feat_labels)
        ax2.set_ylabel(f"Cumulative Δ {self.m}"); ax2.legend(fontsize=7); ax2.grid(True, alpha=0.3)

        ax3 = plt.subplot(2, 3, 3)
        bp = ax3.boxplot([M[:, i] for i in range(M.shape[1])], patch_artist=True)
        for patch, color in zip(bp["boxes"], ["lightblue", "lightgreen", "lightcoral", "lightyellow"]):
            patch.set_facecolor(color)
        ax3.set_title("Gain distribution by feature")
        ax3.set_xticks(range(1, len(feat_labels) + 1)); ax3.set_xticklabels(feat_labels)
        ax3.set_ylabel(f"Δ {self.m}"); ax3.grid(True, alpha=0.3)

        ax4 = plt.subplot(2, 3, 4)
        top_gainers = [(valid_clfs[np.nanargmax(M[:, i])], float(np.nanmax(M[:, i])))
                       for i in range(M.shape[1])]
        bars = ax4.bar(range(len(feat_labels)), [v for _, v in top_gainers], color=plt.cm.Set3(range(len(feat_labels))))
        ax4.set_title("Best gainer per feature")
        ax4.set_xticks(range(len(feat_labels))); ax4.set_xticklabels(feat_labels)
        for i, (bar, (name, h)) in enumerate(zip(bars, top_gainers)):
            ax4.text(bar.get_x() + bar.get_width() / 2, h, f"{name}\n{h:.3f}",
                     ha="center", va="bottom", fontsize=7)

        ax5 = plt.subplot(2, 3, 5)
        valid = M[~np.any(np.isnan(M), axis=1)]
        if valid.shape[0] > 1:
            corr = np.corrcoef(valid.T)
            im5  = ax5.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
            ax5.set_title("Gain correlation matrix")
            ax5.set_xticks(range(len(feat_labels))); ax5.set_yticks(range(len(feat_labels)))
            ax5.set_xticklabels(["ST", "POS", "CON", "FACT"]); ax5.set_yticklabels(["ST", "POS", "CON", "FACT"])
            for i in range(corr.shape[0]):
                for j in range(corr.shape[1]):
                    ax5.text(j, i, f"{corr[i,j]:.2f}", ha="center", va="center",
                             color="white" if abs(corr[i, j]) > 0.5 else "black")
            plt.colorbar(im5, ax=ax5)

        ax6 = plt.subplot(2, 3, 6)
        consistent = [(valid_clfs[i], float(np.mean(M[i, :]))) for i in range(M.shape[0]) if np.all(M[i, :] > 0)]
        if consistent:
            consistent.sort(key=lambda x: x[1], reverse=True)
            names = [n for n, _ in consistent[:5]]; scores = [s for _, s in consistent[:5]]
            ax6.barh(range(len(names)), scores, color="lightgreen")
            ax6.set_yticks(range(len(names))); ax6.set_yticklabels(names, fontsize=7)
            ax6.set_xlabel(f"Average Δ {self.m}"); ax6.set_title("Most consistent improvers")
        else:
            ax6.text(0.5, 0.5, "No consistently improving classifiers", ha="center", va="center", transform=ax6.transAxes)
            ax6.set_title("Most consistent improvers")

        plt.suptitle(f"{base}: comprehensive gain matrix", fontsize=14, y=1.02)
        plt.tight_layout()
        plt.savefig(os.path.join(self.out, f"gain_matrix_{base}_{self.m}.png"), dpi=300, bbox_inches="tight")
        plt.close()
        print(f"  Gain matrix saved: {base}")


# ============================================================
# MAIN
# ============================================================
def select_metric(df):
    prefs = ["macro_f1", "balanced_acc", "weighted_f1", "micro_f1", "acc", "mcc", "kappa"]
    avail = [m for m in prefs if m in df.columns]
    if not avail: raise ValueError("No preferred metric found.")
    return "acc" if "acc" in avail else avail[0]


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

    enhancer  = EnhancementVisualizer(df, metric, OUTPUT_DIR)
    gain_viz  = GainMatrixVisualizer(df, metric, OUTPUT_DIR)

    for base in ["BoW", "W2V", "C2V"]:
        print(f"Processing {base}...")
        enhancer.waterfall_chart(base)
        enhancer.violin_swarm(base)
        enhancer.annotated_streamgraph(base)
        gain_viz.create_gain_matrix(base)
        if base == "BoW":
            enhancer.ridge_density(base)

    enhancer.radar_comparison()

    print(f"\nAll enhanced visualizations saved to: {OUTPUT_DIR}")
    png_files = [f for f in os.listdir(OUTPUT_DIR) if f.endswith(".png")]
    print(f"Generated {len(png_files)} PNG files.")


if __name__ == "__main__":
    main()
