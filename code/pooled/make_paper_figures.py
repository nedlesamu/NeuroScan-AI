"""
Generate 4 high-resolution figures (200 DPI) from the pooled summary and model workbooks (aggregates only)
for the paper's Data and Observations section, saved to results/summary/figures/.
USAGE: .venv/bin/python code/pooled/make_paper_figures.py
"""
import os
import numpy as np
import openpyxl
import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as patheffects
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

PROJECT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(PROJECT, "results")
OUT_DIR = os.path.join(RES, "summary", "figures")
os.makedirs(OUT_DIR, exist_ok=True)

HEIGHTS = [59, 69, 79, 89, 99, 109, 119]
INPUTS = ["3d"] + [f"z{h}" for h in HEIGHTS]
SHORT_X = ["3D"] + [f"z {h}" for h in HEIGHTS]

BLUE, ORANGE = "#2a78d6", "#d96b1c"
INK, INK_2, MUTED, GRID, AXIS = "#141413", "#4c4b47", "#7c7a74", "#e6e3dc", "#c5c1b8"
HEAT = ["#f5f9fe", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
HALO = [patheffects.withStroke(linewidth=3, foreground="white")]

plt.rcParams.update({
    "font.family": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 10.5,
    "text.color": INK,
    "axes.labelcolor": INK_2,
    "xtick.color": INK,
    "ytick.color": MUTED,
    "axes.edgecolor": AXIS,
    "savefig.dpi": 200,
    "savefig.facecolor": "white",
})


def load_model_trials(task, kind):
    folder = "2_class" if task == "2class" else "4_stages"
    tag = "2class" if task == "2class" else "4stages"
    path = os.path.join(RES, folder, f"NeuroScan_{tag}_{kind}.xlsx")
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    sm = list(wb["Summary"].iter_rows(values_only=True))
    hdr = list(sm[0])
    trials = [dict(zip(hdr, r)) for r in sm[1:8]]
    mean_r = dict(zip(hdr, sm[8]))
    sd_r = dict(zip(hdr, sm[9]))

    # Pooled confusion matrix (aggregates only)
    K = 2 if task == "2class" else 4
    cm = np.zeros((K, K), dtype=int)
    for t in range(1, 8):
        ws = wb[f"Trial {t}"]
        found, mat = False, []
        for row in ws.iter_rows(values_only=True):
            if not found:
                if row and row[0] and str(row[0]).startswith("Confusion matrix"):
                    found = True
            else:
                if len(mat) < K:
                    mat.append([int(row[1 + k]) for k in range(K)])
                else:
                    break
        cm += np.array(mat, dtype=int)
    wb.close()
    return trials, mean_r, sd_r, cm


def load_areas():
    wb = openpyxl.load_workbook(os.path.join(RES, "summary", "NeuroScan_summary.xlsx"), data_only=True)
    ws = wb["Slice height 4stages"]
    rows = list(ws.iter_rows(values_only=True))
    areas = {}
    for r in rows[2:9]:
        areas[int(r[0])] = float(r[1])
    wb.close()
    return areas


def clean_axes(ax):
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="both", length=0)
    ax.tick_params(axis="x", pad=7)


def fig1_boxplots(data):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.9))
    fig.subplots_adjust(top=0.77, bottom=0.14, left=0.07, right=0.98, wspace=0.18)
    fig.text(0.04, 0.945, "Figure 1. 3D whole-brain CNN vs. 2D single slices across 7 matched trials",
             fontsize=13.5, fontweight="bold", va="top")
    fig.text(0.04, 0.885, "Pooled dataset (10,019 people; 2,004 test people per trial). Boxes show IQR and median; dots show all 7 trials; dashed line = chance.",
             fontsize=9.8, color=INK_2, va="top")

    specs = [
        ("2class", "2-Class: CDR 0 vs. CDR 0.5+", 0.50, (0.45, 0.78)),
        ("4class", "4-Stage: CDR 0 / 0.5 / 1 / 2+", 0.25, (0.20, 0.60)),
    ]
    for ax, (task, sub, chance, ylim) in zip(axes, specs):
        clean_axes(ax)
        ax.set_title(sub, fontsize=11.5, fontweight="bold", pad=10, color=INK)
        vals = [[t["Balanced accuracy"] * 100 for t in data[task][k][0]] for k in INPUTS]
        bp = ax.boxplot(vals, positions=range(1, 9), widths=0.52, patch_artist=True,
                        medianprops=dict(color=INK, linewidth=1.8),
                        whiskerprops=dict(color=INK_2, linewidth=1.1),
                        capprops=dict(color=INK_2, linewidth=1.1),
                        showfliers=False)
        for i, patch in enumerate(bp["boxes"]):
            col = ORANGE if i == 0 else BLUE
            patch.set_facecolor(col)
            patch.set_alpha(0.25)
            patch.set_edgecolor(col)
            patch.set_linewidth(1.5)
        for i, v in enumerate(vals, 1):
            col = ORANGE if i == 1 else BLUE
            jit = np.linspace(-0.14, 0.14, len(v))
            ax.scatter(i + jit, v, s=22, color=col, edgecolor="white", linewidth=0.6, zorder=4)
            mean_v = float(np.mean(v))
            ax.text(i, max(v) + 1.1, f"{mean_v:.1f}%", ha="center", va="bottom",
                    fontsize=8.5, fontweight="bold" if i == 1 else "normal",
                    color=ORANGE if i == 1 else INK, path_effects=HALO, zorder=5)
        ax.axhline(chance * 100, color=MUTED, ls="--", lw=1.1, zorder=1)
        ax.text(8.45, chance * 100 + 0.6, f"Chance ({int(chance*100)}%)", ha="right", va="bottom",
                fontsize=8.5, color=MUTED)
        ax.set_xticks(range(1, 9), SHORT_X, fontsize=9.5)
        ax.set_ylim(ylim[0] * 100, ylim[1] * 100)
        ax.set_ylabel("Balanced accuracy (%)")
    path = os.path.join(OUT_DIR, "fig1_3d_vs_2d_boxplot.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def fig2_slice_height(data, areas):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.7))
    fig.subplots_adjust(top=0.77, bottom=0.14, left=0.07, right=0.93, wspace=0.28)
    fig.text(0.04, 0.945, "Figure 2. 2D balanced accuracy by axial slice height against brain area",
             fontsize=13.5, fontweight="bold", va="top")
    fig.text(0.04, 0.885, "Lower temporal/hippocampal slices (z 59, z 69) score highest among 2D slices; shaded area shows cross-sectional brain voxels.",
             fontsize=9.8, color=INK_2, va="top")

    x = np.arange(len(HEIGHTS))
    area_vals = [areas[h] / 1000.0 for h in HEIGHTS]
    specs = [
        ("2class", "2-Class (r = 0.527, p = 0.2239)", (60, 73)),
        ("4class", "4-Stage (r = 0.756, p = 0.0495)", (38, 54)),
    ]
    for ax, (task, sub, ylim) in zip(axes, specs):
        clean_axes(ax)
        ax.set_title(sub, fontsize=11, fontweight="bold", pad=10, color=INK)
        ax2 = ax.twinx()
        ax2.fill_between(x, 0, area_vals, color="#dfd9cc", alpha=0.55, zorder=1)
        ax2.set_ylim(0, 22)
        ax2.set_ylabel("Brain area (thousands of voxels)", color=MUTED, fontsize=9)
        ax2.tick_params(axis="y", colors=MUTED, length=0)
        for s in ("top", "right", "left", "bottom"):
            ax2.spines[s].set_visible(False)

        ax.set_zorder(ax2.get_zorder() + 1)
        ax.patch.set_visible(False)

        means = [data[task][f"z{h}"][1]["Balanced accuracy"] * 100 for h in HEIGHTS]
        sds = [data[task][f"z{h}"][2]["Balanced accuracy"] * 100 for h in HEIGHTS]
        m3d = data[task]["3d"][1]["Balanced accuracy"] * 100

        ax.axhline(m3d, color=ORANGE, ls="--", lw=1.7, zorder=3)
        ax.text(6.15, m3d + 0.35, f"3D whole brain: {m3d:.1f}%", ha="right", va="bottom",
                fontsize=9, fontweight="bold", color=ORANGE, path_effects=HALO)
        ax.errorbar(x, means, yerr=sds, fmt="-o", color=BLUE, ecolor=BLUE, elinewidth=1.3,
                    capsize=3.5, markersize=6, markeredgecolor="white", markeredgewidth=1.0, lw=2.0, zorder=4)
        ax.set_xticks(x, [f"z {h}" for h in HEIGHTS], fontsize=9.5)
        ax.set_ylim(*ylim)
        ax.set_ylabel("Balanced accuracy (%)")
    path = os.path.join(OUT_DIR, "fig2_slice_height_area.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def fig3_recall_by_stage(data):
    stages = [
        ("Recall NonDemented (CDR 0)", "NonDemented\n(CDR 0)"),
        ("Recall VeryMildDemented (CDR 0.5)", "VeryMild\n(CDR 0.5)"),
        ("Recall MildDemented (CDR 1)", "Mild\n(CDR 1)"),
        ("Recall ModerateDemented (CDR 2+)", "Moderate\n(CDR 2+)"),
    ]
    fig, ax = plt.subplots(figsize=(9.2, 4.9))
    fig.subplots_adjust(top=0.77, bottom=0.17, left=0.09, right=0.97)
    fig.text(0.04, 0.945, "Figure 3. 4-Stage recall by dementia stage: 3D whole brain vs. 2D slices",
             fontsize=13.5, fontweight="bold", va="top")
    fig.text(0.04, 0.885, "Share of each stage's test people classified correctly (mean of 7 trials ± SD; dots = individual trials). Extreme stages score highest.",
             fontsize=9.8, color=INK_2, va="top")
    clean_axes(ax)

    x = np.arange(len(stages))
    w = 0.34
    for i, (col_name, _) in enumerate(stages):
        v3 = np.array([t[col_name] * 100 for t in data["4class"]["3d"][0]])
        # Seed-averaged 2D across the 7 heights per trial
        v2 = np.array([np.mean([data["4class"][f"z{h}"][0][tr][col_name] * 100 for h in HEIGHTS]) for tr in range(7)])
        for offset, vals, color, lab in ((-w / 2, v3, ORANGE, "3D whole brain" if i == 0 else None),
                                         (w / 2, v2, BLUE, "2D mean of 7 slice heights" if i == 0 else None)):
            m, sd = vals.mean(), vals.std(ddof=1)
            ax.bar(i + offset, m, width=w * 0.9, color=color, alpha=0.88, label=lab, zorder=2)
            ax.errorbar(i + offset, m, yerr=sd, fmt="none", ecolor=INK, elinewidth=1.2, capsize=3.5, zorder=3)
            jit = np.linspace(-0.08, 0.08, len(vals))
            ax.scatter(i + offset + jit, vals, s=18, color=INK, edgecolor="white", linewidth=0.6, zorder=4)
            ax.text(i + offset, max(m + sd, vals.max()) + 1.8, f"{m:.1f}%", ha="center", va="bottom",
                    fontsize=9.5, fontweight="bold", color=color if offset < 0 else INK, path_effects=HALO, zorder=5)

    ax.axhline(25, color=MUTED, ls="--", lw=1.0, zorder=1)
    ax.text(3.48, 26.2, "Chance (25%)", ha="right", va="bottom", fontsize=8.8, color=MUTED)
    ax.set_xticks(x, [s[1] for s in stages], fontsize=10.5)
    ax.set_ylim(0, 92)
    ax.set_ylabel("Recall (%)")
    ax.legend(loc="upper right", frameon=False, fontsize=10)
    path = os.path.join(OUT_DIR, "fig3_recall_by_stage.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def fig4_confusion_3d(data):
    cm = data["4class"]["3d"][3]
    share = 100.0 * cm / cm.sum(axis=1, keepdims=True)
    short = ["NonDemented\n(CDR 0)", "VeryMild\n(CDR 0.5)", "Mild\n(CDR 1)", "Moderate\n(CDR 2+)"]

    fig, ax = plt.subplots(figsize=(7.6, 5.8))
    fig.subplots_adjust(top=0.78, left=0.22, right=0.95, bottom=0.14)
    fig.text(0.04, 0.95, "Figure 4. Where the mistakes go: 4-Stage 3D confusion matrix",
             fontsize=13.5, fontweight="bold", va="top")
    fig.text(0.04, 0.89, "All 7 trials pooled (14,028 test predictions). Each row sums to 100%; outlined diagonal cells are correct.",
             fontsize=9.8, color=INK_2, va="top")

    ax.imshow(share, cmap=LinearSegmentedColormap.from_list("heat", HEAT), vmin=0, vmax=100)
    for i in range(4):
        for j in range(4):
            v = share[i, j]
            ax.text(j, i, f"{v:.1f}%\n({cm[i, j]:,})", ha="center", va="center", fontsize=10.5,
                    fontweight="bold" if i == j else "normal",
                    color="white" if v > 50 else INK, linespacing=1.25)
    ax.set_xticks(range(4), short, fontsize=9.5)
    ax.set_yticks(range(4), short, fontsize=9.5)
    ax.set_xticks(np.arange(-0.5, 4), minor=True)
    ax.set_yticks(np.arange(-0.5, 4), minor=True)
    ax.grid(which="minor", color="white", linewidth=3)
    ax.tick_params(which="both", length=0, labelcolor=INK)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel("Predicted stage", fontsize=10.5, labelpad=8)
    ax.set_ylabel("Actual stage", fontsize=10.5, labelpad=8)
    path = os.path.join(OUT_DIR, "fig4_confusion_matrix_3d.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def main():
    data = {task: {k: load_model_trials(task, k) for k in INPUTS} for task in ("2class", "4class")}
    areas = load_areas()
    paths = [
        fig1_boxplots(data),
        fig2_slice_height(data, areas),
        fig3_recall_by_stage(data),
        fig4_confusion_3d(data),
    ]
    for p in paths:
        print("Saved:", os.path.relpath(p, PROJECT))


if __name__ == "__main__":
    main()
