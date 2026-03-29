# ============================================================
# viz_metric_panels.py
# One small boxplot+strip panel per (base, metric), stitched
# into a per-base montage grid.
# ============================================================

import os
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import t
from PIL import Image

RESULTS_CSV = "gold_eval_groupcv_results_long.csv"
OUTDIR      = "metric_panels"

LADDER = {
    "BoW": ["BoW", "BoW + ST", "BoW + ST + POS", "BoW + ST + POS + CONCEPT", "BoW + ST + POS + CONCEPT + FACT"],
    "W2V": ["W2V", "W2V + ST", "W2V + ST + POS", "W2V + ST + POS + CONCEPT", "W2V + ST + POS + CONCEPT + FACT"],
    "C2V": ["C2V", "C2V + ST", "C2V + ST + POS", "C2V + ST + POS + CONCEPT", "C2V + ST + POS + CONCEPT + FACT"],
}
PREFERRED_METRICS = ["macro_f1", "balanced_acc", "weighted_f1", "micro_f1", "acc"]


def ci95_mean(x):
    x  = np.asarray(x, dtype=float)
    n  = len(x)
    mu = float(np.mean(x)) if n else np.nan
    if n < 2:
        return mu, mu, mu
    sd   = float(np.std(x, ddof=1))
    half = float(t.ppf(0.975, df=n - 1) * sd / math.sqrt(n))
    return mu, mu - half, mu + half


def step_labels(base):
    return [base, "+ST", "+POS", "+CON", "+FACT"]


def best_clf_by_final(df, base, metric):
    ladder      = LADDER[base]
    final_feat  = ladder[-1]
    sub = df[(df["base"] == base) & (df["feature"] == final_feat)]
    if sub.empty:
        sub = df[df["base"] == base]
    if metric not in sub.columns or sub.empty:
        return sub["clf"].value_counts().index[0]
    return sub.groupby("clf")[metric].mean().sort_values(ascending=False).index[0]


def plot_small_panel(df, base, metric, clf, outdir, rng):
    ladder = LADDER[base]
    sub    = df[(df["base"] == base) & (df["clf"] == clf) & (df["feature"].isin(ladder))][["fold", "feature", metric]].copy()
    piv    = (sub.pivot_table(index="fold", columns="feature", values=metric, aggfunc="mean")
                 .reindex(columns=ladder)
                 .dropna(axis=0, how="any"))
    if piv.empty:
        return None

    nf = len(piv)
    x  = np.arange(1, len(ladder) + 1)

    fig = plt.figure(figsize=(5.2, 3.6))
    ax  = plt.gca()

    bp = ax.boxplot([piv[c].to_numpy() for c in ladder], positions=x, widths=0.55,
                    patch_artist=False, showfliers=False, whis=1.5)
    for k in ["boxes", "whiskers", "caps", "medians"]:
        for obj in bp[k]:
            obj.set_linewidth(1.7)

    for _, row in piv.iterrows():
        y      = row.to_numpy(dtype=float)
        jitter = rng.normal(0, 0.035, size=len(x))
        ax.plot(x, y, linewidth=2.0, alpha=0.25)
        ax.scatter(x + jitter, y, s=40, alpha=0.85)

    lines = []
    for i in range(1, len(ladder)):
        prev, cur = ladder[i - 1], ladder[i]
        d  = (piv[cur] - piv[prev]).to_numpy()
        mu, lo, hi = ci95_mean(d)
        up = int((d > 0).sum())
        lines.append(f"Δ{step_labels(base)[i]}: {mu:+.3f} [{lo:+.3f},{hi:+.3f}] {up}/{nf}↑")
    dT = (piv[ladder[-1]] - piv[ladder[0]]).to_numpy()
    muT, loT, hiT = ci95_mean(dT)
    upT = int((dT > 0).sum())
    lines.append(f"Δoverall: {muT:+.3f} [{loT:+.3f},{hiT:+.3f}] {upT}/{nf}↑")

    ax.text(0.02, 0.98, "\n".join(lines), transform=ax.transAxes,
            ha="left", va="top", fontsize=9.5,
            bbox=dict(boxstyle="round,pad=0.25", linewidth=1.2, facecolor="white"))

    ax.set_xticks(x)
    ax.set_xticklabels(step_labels(base))
    ax.set_ylabel(metric)
    ax.set_title(f"{base} • {metric} • {clf}  ({nf} folds)")
    ax.grid(True, alpha=0.25)
    plt.tight_layout()

    stem = f"panel_{base}_{metric}".replace("/", "_").replace(" ", "")
    png  = os.path.join(outdir, f"{stem}.png")
    pdf  = os.path.join(outdir, f"{stem}.pdf")
    fig.savefig(png, dpi=450, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return png


def stitch_grid(image_paths, out_png, ncols=3, pad=18):
    imgs = [Image.open(p).convert("RGB") for p in image_paths]
    w    = max(im.width for im in imgs)
    h    = max(im.height for im in imgs)

    norm = []
    for im in imgs:
        canvas = Image.new("RGB", (w, h), (255, 255, 255))
        canvas.paste(im, ((w - im.width) // 2, (h - im.height) // 2))
        norm.append(canvas)

    nrows = math.ceil(len(norm) / ncols)
    grid  = Image.new("RGB", (ncols * w + (ncols + 1) * pad, nrows * h + (nrows + 1) * pad), (255, 255, 255))
    for idx, im in enumerate(norm):
        r, c = divmod(idx, ncols)
        grid.paste(im, (pad + c * (w + pad), pad + r * (h + pad)))

    grid.save(out_png)
    out_pdf = out_png.replace(".png", ".pdf")
    grid.convert("RGB").save(out_pdf)
    return out_png, out_pdf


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

    METRICS = [m for m in PREFERRED_METRICS if m in df.columns]
    if not METRICS:
        numeric = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c != "fold"]
        METRICS = numeric[:5]

    bases   = ["BoW", "W2V", "C2V"]
    primary = METRICS[0]
    chosen  = {b: best_clf_by_final(df, b, primary) for b in bases}
    print("Chosen classifier per base:", chosen)

    rng         = np.random.default_rng(42)
    panel_paths = []

    for b in bases:
        for m in METRICS:
            p = plot_small_panel(df, b, m, chosen[b], OUTDIR, rng)
            if p:
                panel_paths.append(p)

    for b in bases:
        ordered = []
        for m in METRICS:
            stem = f"panel_{b}_{m}".replace("/", "_").replace(" ", "")
            hit  = [p for p in panel_paths if os.path.basename(p).startswith(stem)]
            if hit:
                ordered.append(hit[0])
        if ordered:
            out_png, out_pdf = stitch_grid(ordered, os.path.join(OUTDIR, f"montage_{b}_metrics.png"), ncols=3)
            print("Saved:", out_png)
            print("Saved:", out_pdf)

    print("All figures saved in:", OUTDIR)


if __name__ == "__main__":
    main()
