#!/usr/bin/env python3
"""Paper figures from the results summaries (numbers are never typed by hand).

Usage:
    python3 -I scripts/paper_figures.py results/ext/summary.json results/t42/summary.json paper/figures \
        [--frontier results/frontier/summary.json]

Writes vector PDFs (and PNG previews) sized for IEEE two-column pages:
- scaling.pdf (full width): score vs parameters per family, main test (registered score)
  and Title 42, 95% intervals; the Title 42 panel marks the gpt-6.1-sol ceiling.
- types.pdf (full width): success per task type (T1 to T5) vs parameters, main test.
- transfer.pdf (one column): main vs Title 42 score per model, with y = x and y = 0.9 x
  (the X1 threshold on the point ratio; X1 itself uses the lower 95% bound).
- paging.pdf (one column): post hoc, Title 42 T2 and T3 success when the answer phrase is on
  page 1 of read_section vs a later page, one line per model.

Colors: five categorical slots in fixed family order (validated for color-vision deficiency
on white with the dataviz palette validator); each family also has its own marker, so no
figure depends on color alone.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

FAMILIES = ["Falcon-H1", "Gemma 3", "MobileLLM-R1", "Qwen2.5", "SmolLM2"]
COLOR = dict(zip(FAMILIES, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]))
MARKER = dict(zip(FAMILIES, ["o", "s", "^", "D", "v"]))
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3df"
COL_W, FULL_W = 3.5, 7.16      # IEEE column and page width, inches
TYPES = ["T1", "T2", "T3", "T4", "T5"]

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "figure.facecolor": "white", "axes.facecolor": "white", "pdf.fonttype": 42, "lines.linewidth": 1.2,
    "lines.markersize": 4.5,
})


def by_family(models):
    """{family: [(model_id, entry)] sorted by size}, families in fixed order."""
    out = {f: [] for f in FAMILIES}
    for mid, m in models.items():
        out[m["family"]].append((mid, m))
    return {f: sorted(v, key=lambda kv: kv[1]["params"]) for f, v in out.items() if v}


def size_axis(ax):
    ax.set_xscale("log")
    ticks = [1.35e8, 3.6e8, 1e9, 3e9, 7.6e9]
    ax.set_xticks(ticks)
    ax.set_xticklabels(["135M", "360M", "1B", "3B", "7.6B"])
    ax.minorticks_off()
    ax.set_xlabel("Parameters (log scale)")


def legend_handles():
    return [Line2D([], [], color=COLOR[f], marker=MARKER[f], markeredgecolor="white", markeredgewidth=0.6,
                   label=f) for f in FAMILIES]


def series(ax, pts, fam, err=None):
    xs = [p for p, _ in pts]
    ys = [y for _, y in pts]
    if err:
        lo = [y - e[0] for y, e in zip(ys, err)]
        hi = [e[1] - y for y, e in zip(ys, err)]
        ax.errorbar(xs, ys, yerr=[lo, hi], fmt="none", ecolor=COLOR[fam], elinewidth=0.8, capsize=1.5, alpha=0.7)
    ax.plot(xs, ys, color=COLOR[fam], marker=MARKER[fam], markeredgecolor="white", markeredgewidth=0.6)


def scaling(ext, t42):
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.5), sharey=True)
    panels = [("Main test (Titles 15, 18, 29)", ext["models"], lambda m: m["point"]["score"],
               lambda m: m["ci95"]["score"]),
              ("Unseen Title 42", t42["models"], lambda m: m["t42"]["score"], lambda m: m["t42_ci95"]["score"])]
    for ax, (title, models, val, ci) in zip(axes, panels):
        for fam, ms in by_family(models).items():
            series(ax, [(m["params"], val(m)) for _, m in ms], fam, [ci(m) for _, m in ms])
        size_axis(ax)
        ax.set_title(title, loc="left")
    fs = ext.get("frontier_score")
    if fs is not None:
        axes[0].axhline(fs, color=MUTED, linestyle="--", linewidth=0.8)
        axes[0].text(1.4e8, fs - 0.012, f"gpt-6.1-sol agent, same tools ({fs:.2f})", color=MUTED, fontsize=6.5, va="top")
    ce = t42.get("ceiling")
    if ce and ce.get("score") is not None:
        axes[1].axhline(ce["score"], color=MUTED, linestyle="--", linewidth=0.8)
        axes[1].text(1.4e8, ce["score"] - 0.012, f"gpt-6.1-sol, gold sections given ({ce['score']:.2f})",
                     color=MUTED, fontsize=6.5, va="top")
    for ax in axes:     # shared y, but each panel shows its own scale (reviewer read the right panel alone)
        ax.set_ylabel("Score (mean success, T2 to T5)")
        ax.tick_params(labelleft=True)
    axes[0].set_ylim(0.3, 1.0)
    axes[1].legend(handles=legend_handles(), loc="lower right", frameon=False)
    fig.tight_layout()
    return fig


def types(ext):
    fig, axes = plt.subplots(1, 5, figsize=(FULL_W, 1.9))   # own y-range per panel (Mandar, 2026-12-31)
    for ax, t in zip(axes, TYPES):
        for fam, ms in by_family(ext["models"]).items():
            series(ax, [(m["params"], m["point"][t]) for _, m in ms], fam)
        size_axis(ax)
        ax.set_xlabel("")
        ax.set_xticks([1.35e8, 1e9, 7.6e9])
        ax.set_xticklabels(["135M", "1B", "7.6B"])
        ax.set_title({"T1": "T1 next tool", "T2": "T2 single-section", "T3": "T3 multi-section",
                      "T4": "T4 exceptions", "T5": "T5 abstention"}[t], loc="left")
    for ax, t in zip(axes, TYPES):   # fit the data, pad 0.04, keep a span of at least 0.3 so flat types stay flat
        ys = [m["point"][t] for m in ext["models"].values()]
        lo, hi = min(ys) - 0.04, max(ys) + 0.04
        if hi - lo < 0.3:
            mid = (lo + hi) / 2
            lo, hi = mid - 0.15, mid + 0.15
        if hi > 1.02:
            lo, hi = lo - (hi - 1.02), 1.02
        ax.set_ylim(max(0.0, lo), hi)
    axes[0].set_ylabel("Success (main test)")
    fig.legend(handles=legend_handles(), loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0, 0.06, 1, 0.93))
    fig.text(0.5, 0.02, "Parameters (log scale)", ha="center", fontsize=8)
    return fig


def transfer(t42):
    fig, ax = plt.subplots(figsize=(COL_W, 2.9))
    lims = (0.3, 0.95)
    ax.plot(lims, lims, color=MUTED, linewidth=0.8)
    ax.plot(lims, [0.9 * v for v in lims], color=MUTED, linewidth=0.8, linestyle="--")
    ax.text(0.86, 0.875, "same score", color=MUTED, fontsize=6.5, rotation=38, ha="center")
    ax.text(0.86, 0.755, "90% of main", color=MUTED, fontsize=6.5, rotation=35, ha="center")
    for fam, ms in by_family(t42["models"]).items():
        ax.scatter([m["main"]["score"] for _, m in ms], [m["t42"]["score"] for _, m in ms], s=22,
                   color=COLOR[fam], marker=MARKER[fam], edgecolors="white", linewidths=0.6, zorder=3)
    ax.set_xlim(*lims)
    ax.set_ylim(*lims)
    ax.set_aspect("equal")
    ax.set_xlabel("Main-test score")
    ax.set_ylabel("Title 42 score")
    ax.legend(handles=[Line2D([], [], linestyle="none", color=COLOR[f], marker=MARKER[f], markeredgecolor="white",
                              label=f) for f in FAMILIES], loc="upper left", frameon=False)
    fig.tight_layout()
    return fig


def paging(t42):
    ph = t42["post_hoc_paging"]
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 2.4), sharey=True)
    for ax, t in zip(axes, ["T2", "T3"]):
        n = ph["t42_counts"][t]
        for fam, ms in by_family(t42["models"]).items():
            for mid, _ in ms:
                p = ph["t42"][mid][t]
                a, b = p.get("page 1", {}).get("success"), p.get("later page", {}).get("success")
                if a is None or b is None:
                    continue
                ax.plot([0, 1], [a, b], color=COLOR[fam], marker=MARKER[fam], markeredgecolor="white",
                        markeredgewidth=0.6, linewidth=0.9, alpha=0.9)
        ax.set_xticks([0, 1])
        ax.set_xticklabels([f"page 1\n(n={n['page 1']})", f"later\n(n={n['later page']})"])
        ax.set_xlim(-0.3, 1.3)
        ax.set_title(f"Title 42 {t}", loc="left")
        ax.grid(axis="x", visible=False)
    for ax in axes:     # shared y, but each panel shows its own scale (as in Figs. 1 and 2)
        ax.tick_params(labelleft=True)
    axes[0].set_ylabel("Success")
    axes[0].set_ylim(0, 1.0)
    fig.legend(handles=legend_handles(), loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    return fig


def main(argv):
    frontier = argv[argv.index("--frontier") + 1] if "--frontier" in argv else None
    argv = [a for i, a in enumerate(argv) if a != "--frontier" and (i == 0 or argv[i - 1] != "--frontier")]
    if len(argv) != 4:
        print(__doc__)
        return 2
    ext, t42 = json.load(open(argv[1])), json.load(open(argv[2]))
    if frontier:    # Fig. 1 left: the frontier agent's main-test score as a reference line
        ext = {**ext, "frontier_score": json.load(open(frontier))["frontier"]["point"]["score"]}
    out = Path(argv[3])
    out.mkdir(parents=True, exist_ok=True)
    for name, fig in [("scaling", scaling(ext, t42)), ("types", types(ext)), ("transfer", transfer(t42)),
                      ("paging", paging(t42))]:
        fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
        fig.savefig(out / f"{name}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(out / f"{name}.pdf")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
