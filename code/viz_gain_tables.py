# ============================================================
# viz_gain_tables.py
# Computes per-step statistical gains (Cohen d, p-values, CI)
# and a compact publishable LaTeX/CSV table.
# ============================================================

import os
import math
import numpy as np
import pandas as pd
from scipy.stats import t, ttest_1samp

RESULTS_CSV = "gold_eval_groupcv_results_long.csv"
OUTDIR      = "publishable_tables"

LADDER = {
    "BoW": ["BoW", "BoW + ST", "BoW + ST + POS", "BoW + ST + POS + CONCEPT", "BoW + ST + POS + CONCEPT + FACT"],
    "W2V": ["W2V", "W2V + ST", "W2V + ST + POS", "W2V + ST + POS + CONCEPT", "W2V + ST + POS + CONCEPT + FACT"],
    "C2V": ["C2V", "C2V + ST", "C2V + ST + POS", "C2V + ST + POS + CONCEPT", "C2V + ST + POS + CONCEPT + FACT"],
}

PREFERRED_METRICS = ["macro_f1", "balanced_acc", "weighted_f1", "acc", "micro_f1"]


# ============================================================
# Stats helpers
# ============================================================
def ci95_mean(x):
    x  = np.asarray(x, dtype=float)
    n  = len(x)
    mu = float(np.mean(x)) if n else np.nan
    if n < 2:
        return mu, mu, mu
    sd   = float(np.std(x, ddof=1))
    half = float(t.ppf(0.975, df=n - 1) * sd / math.sqrt(n))
    return mu, mu - half, mu + half


def cohen_d_paired(d):
    d = np.asarray(d, dtype=float)
    if len(d) < 2:
        return np.nan
    sd = float(np.std(d, ddof=1))
    if sd == 0:
        m = float(np.mean(d))
        return np.inf if m > 0 else (-np.inf if m < 0 else 0.0)
    return float(np.mean(d) / sd)


def one_sample_p(d):
    d = np.asarray(d, dtype=float)
    if len(d) < 2:
        return np.nan
    return float(ttest_1samp(d, popmean=0.0, alternative="two-sided").pvalue)


def step_label(cur_feat, base):
    mapping = {
        LADDER[base][0]: base,
        LADDER[base][1]: "+ST",
        LADDER[base][2]: "+POS",
        LADDER[base][3]: "+CON",
        LADDER[base][4]: "+FACT",
    }
    return mapping.get(cur_feat, cur_feat)


def fmt_cell(mu, lo, hi, up, n):
    return f"{mu:+.3f} [{lo:+.3f}, {hi:+.3f}] ({up}/{n}↑)"


# ============================================================
# 1) Full gain table (all metrics, all steps)
# ============================================================
def compute_all_gains(df, metrics):
    group_cols = ["base", "clf"]
    if "task"       in df.columns: group_cols.append("task")
    if "use_silver" in df.columns: group_cols.append("use_silver")

    rows = []
    for key, g in df.groupby(group_cols):
        base = key[0]
        if base not in LADDER:
            continue
        ladder = LADDER[base]
        g = g[g["feature"].isin(ladder)].copy()
        if g.empty:
            continue

        for metric in metrics:
            if metric not in g.columns:
                continue
            piv = (g.pivot_table(index="fold", columns="feature", values=metric, aggfunc="mean")
                    .reindex(columns=ladder)
                    .dropna(axis=0, how="any"))
            if piv.empty:
                continue
            nf = len(piv)

            # Step deltas
            for i in range(1, len(ladder)):
                prev, cur = ladder[i - 1], ladder[i]
                d  = (piv[cur] - piv[prev]).to_numpy()
                mu, lo, hi = ci95_mean(d)
                up = int((d > 0).sum())
                row = {col: val for col, val in zip(group_cols, key)}
                row.update({
                    "metric": metric, "step": step_label(cur, base),
                    "delta_from": step_label(prev, base),
                    "delta_mean": mu, "delta_std": float(np.std(d, ddof=1)) if len(d) >= 2 else np.nan,
                    "ci95_low": lo, "ci95_high": hi,
                    "folds_up": up, "n_folds": nf,
                    "p_two_sided": one_sample_p(d), "cohen_d": cohen_d_paired(d),
                })
                rows.append(row)

            # Overall delta
            dT = (piv[ladder[-1]] - piv[ladder[0]]).to_numpy()
            muT, loT, hiT = ci95_mean(dT)
            upT = int((dT > 0).sum())
            row = {col: val for col, val in zip(group_cols, key)}
            row.update({
                "metric": metric, "step": "overall",
                "delta_from": step_label(ladder[0], base),
                "delta_mean": muT, "delta_std": float(np.std(dT, ddof=1)) if len(dT) >= 2 else np.nan,
                "ci95_low": loT, "ci95_high": hiT,
                "folds_up": upT, "n_folds": nf,
                "p_two_sided": one_sample_p(dT), "cohen_d": cohen_d_paired(dT),
            })
            rows.append(row)

    return pd.DataFrame(rows)


def save_gain_tables(gains, outdir):
    gains.to_csv(os.path.join(outdir, "all_step_and_overall_gains.csv"), index=False)

    pos            = gains[gains["delta_mean"] > 0].copy()
    pos_strict     = pos[pos["ci95_low"] > 0].copy()
    pos_consistent = pos[pos["folds_up"] >= (pos["n_folds"] // 2 + 1)].copy()
    pos_fact       = pos[pos["step"].isin(["+FACT", "overall"])].copy()

    T1 = pos.sort_values(["metric", "delta_mean", "folds_up"], ascending=[True, False, False]).reset_index(drop=True)
    idx = pos.groupby(["base", "metric", "step"])["delta_mean"].idxmax()
    T2  = pos.loc[idx].sort_values(["metric", "base", "step", "delta_mean"], ascending=[True, True, True, False]).reset_index(drop=True)
    T3  = (gains.groupby(["metric", "step"])
               .agg(mean_delta=("delta_mean", "mean"), median_delta=("delta_mean", "median"),
                    frac_positive=("delta_mean", lambda x: float(np.mean(np.asarray(x) > 0))),
                    n_configs=("delta_mean", "size"), mean_foldup=("folds_up", "mean"))
               .reset_index()
               .sort_values(["metric", "mean_delta"], ascending=[True, False]))
    T4  = (gains[gains["step"].eq("+FACT")]
               .groupby(["metric", "base", "clf"])
               .agg(mean_delta=("delta_mean", "mean"), median_delta=("delta_mean", "median"),
                    frac_pos=("delta_mean", lambda x: float(np.mean(np.asarray(x) > 0))),
                    mean_foldup=("folds_up", "mean"), mean_ci_low=("ci95_low", "mean"),
                    mean_ci_high=("ci95_high", "mean"), n_rows=("delta_mean", "size"))
               .reset_index()
               .sort_values(["metric", "base", "mean_delta"], ascending=[True, True, False]))

    for name, df_ in [("T1_positive_gains_all_steps", T1), ("T2_best_per_base_step", T2),
                       ("T3_step_aggregate_across_models", T3), ("T4_FACT_benefit_by_clf", T4),
                       ("Positive_strict_CI_gt0", pos_strict),
                       ("Positive_consistent_majority_folds", pos_consistent),
                       ("Positive_FACT_or_overall_only", pos_fact)]:
        df_.to_csv(os.path.join(outdir, f"{name}.csv"), index=False)

    print("Saved gain tables to:", outdir)


# ============================================================
# 2) Compact publishable table (macro-F1, LaTeX + CSV)
# ============================================================
def best_clf_for_base(df, base):
    final_feat = LADDER[base][-1]
    sub = df[(df["base"] == base) & (df["feature"] == final_feat)]
    if sub.empty:
        raise ValueError(f"No rows for base={base} and feature={final_feat}")
    return sub.groupby("clf")["macro_f1"].mean().sort_values(ascending=False).index[0]


def build_compact_table(df):
    rows = []
    for base in ["BoW", "W2V", "C2V"]:
        clf    = best_clf_for_base(df, base)
        ladder = LADDER[base]

        sub = df[(df["base"] == base) & (df["clf"] == clf) & (df["feature"].isin(ladder))][["fold", "feature", "macro_f1"]]
        piv = (sub.pivot_table(index="fold", columns="feature", values="macro_f1", aggfunc="mean")
                  .reindex(columns=ladder)
                  .dropna(axis=0, how="any"))
        if piv.empty:
            raise ValueError(f"No complete folds for base={base}, clf={clf}")
        n = len(piv)

        deltas = {}
        for i in range(1, len(ladder)):
            prev, cur = ladder[i - 1], ladder[i]
            d  = (piv[cur] - piv[prev]).to_numpy()
            mu, lo, hi = ci95_mean(d)
            up = int((d > 0).sum())
            lab = ["Δ+ST", "Δ+POS", "Δ+CON", "Δ+FACT"][i - 1]
            deltas[lab] = fmt_cell(mu, lo, hi, up, n)

        dT = (piv[ladder[-1]] - piv[ladder[0]]).to_numpy()
        mu, lo, hi = ci95_mean(dT)
        up = int((dT > 0).sum())
        deltas["Δoverall"] = fmt_cell(mu, lo, hi, up, n)

        final_vals = piv[ladder[-1]].to_numpy()
        rows.append({
            "Base": base,
            "Best classifier (by +FACT mean)": clf,
            "Final (+FACT) macro-F1 (mean±sd)": f"{float(np.mean(final_vals)):.3f}±{float(np.std(final_vals, ddof=1)):.3f}",
            **deltas,
        })

    return pd.DataFrame(rows)


def save_compact_table(small_table, outdir):
    csv_path = os.path.join(outdir, "Table_incremental_gains_macroF1_compact.csv")
    tex_path = os.path.join(outdir, "Table_incremental_gains_macroF1_compact.tex")
    small_table.to_csv(csv_path, index=False)

    latex = small_table.to_latex(index=False, escape=False, column_format="llcccccc")
    latex = latex.replace(
        "\\toprule",
        "\\toprule\n\\multicolumn{8}{l}{\\textit{Entries are paired $\\Delta$ macro-F1 across folds: "
        "mean [95\\% CI], with (\\# improved / \\# folds).}}\\\\\\n"
    )
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write(latex)

    print("Saved CSV:", csv_path)
    print("Saved LaTeX:", tex_path)


# ============================================================
# MAIN
# ============================================================
def main():
    os.makedirs(OUTDIR, exist_ok=True)

    candidates = [RESULTS_CSV,
                  "gold_eval_groupcv_results_long_new.csv",
                  "gold_eval_groupcv_results_long_new_2.csv"]
    path = next((p for p in candidates if os.path.exists(p)), None)
    if path is None:
        raise FileNotFoundError(f"Could not find results CSV. Tried: {candidates}")

    df = pd.read_csv(path)
    for c in ["fold", "base", "feature", "clf"]:
        if c not in df.columns:
            raise ValueError(f"Missing required column: {c}")
    df["fold"]    = df["fold"].astype(int)
    df["base"]    = df["base"].astype(str)
    df["feature"] = df["feature"].astype(str)
    df["clf"]     = df["clf"].astype(str)

    metrics = [m for m in PREFERRED_METRICS if m in df.columns]
    if not metrics:
        numeric = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c != "fold"]
        metrics = numeric[:3]
    print("Metrics used:", metrics)

    gains = compute_all_gains(df, metrics)
    save_gain_tables(gains, OUTDIR)

    if "macro_f1" in df.columns:
        small_table = build_compact_table(df)
        save_compact_table(small_table, OUTDIR)
        print("\nCompact table:")
        print(small_table.to_string(index=False))


if __name__ == "__main__":
    main()
