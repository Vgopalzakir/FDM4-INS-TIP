"""make_figures.py -- draws Figures 1-8 and the graphical abstract from results/*.json.

    python make_figures.py        # after run_benchmarks.py; writes figures/*.png
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import fdm4_ins_tip as f

plt.rcParams.update({
    "font.family": "DejaVu Serif", "font.size": 9, "axes.titlesize": 9.5,
    "axes.labelsize": 9, "legend.fontsize": 7.5, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#52514e", "axes.linewidth": 0.8, "grid.color": "#d9d8d4",
    "grid.linewidth": 0.5, "lines.linewidth": 1.6, "savefig.dpi": 300,
    "mathtext.fontset": "dejavuserif",
})
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
CASE_STYLE = {"I": (BLUE, "o", "-"), "II": (ORANGE, "s", "--"),
              "III": (AQUA, "^", "-."), "IV": (YELLOW, "D", ":")}
CASE_LABEL = {"I": "Case I ($S=0$)", "II": "Case II ($S=Q$)",
              "III": "Case III ($S=Q_0X$)", "IV": "Case IV (MMS)"}
SEQ = ["#b6d3f2", "#7fb0e8", "#4a8edb", "#2a6fc0", "#123f7a"]   # light -> dark
MS = (0.5, 1.0, 1.5, 2.0, 3.0)
NS = (11, 21, 41, 81, 161, 321)
CONV = json.load(open("results/convergence.json"))
SWEEP = json.load(open("results/sweep.json"))
NOMETA = {"Software": None}


def fig_profiles():
    """Figure 1: exact profiles of the four benchmarks."""
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.5), sharex=True)
    X = np.linspace(0, 1, 401)
    for ax, c in zip(axs, ("I", "II", "III", "IV")):
        for M, col in zip(MS, SEQ):
            ax.plot(X, f.case(c, M)[1](X), color=col, lw=1.4, label="$M=%g$" % M)
        ax.set_title(CASE_LABEL[c])
        ax.set_xlabel("$X=x/L$")
        ax.grid(True)
    axs[0].set_ylabel(r"$\Theta(X)$")
    hd, lb = axs[0].get_legend_handles_labels()
    fig.legend(hd, lb, loc="lower center", ncol=5, frameon=False, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.1, 1, 1), pad=0.4)
    fig.savefig("figures/fig1_profiles.png", metadata=NOMETA)
    plt.close(fig)


def fig_convergence(M, num):
    """Figures 2-6: grid refinement at one value of M."""
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.75), sharex=True)
    h = np.array([1.0 / (N - 1) for N in NS])
    for ax, c in zip(axs, ("I", "II", "III", "IV")):
        r = CONV["%g|%s" % (M, c)]
        e4, e2, sat = np.array(r["e4inf"]), np.array(r["e2inf"]), r["saturated"]
        ok = ~np.array(sat)
        ax.loglog(h, e2, color=ORANGE, ls="--", marker="s", ms=4.5, label="FDM2")
        ax.loglog(h, e4, color=BLUE, ls="-", lw=1.2, label=None)
        ax.loglog(h[ok], e4[ok], ls="none", color=BLUE, marker="o", ms=5, label="FDM4")
        if (~ok).any():
            ax.loglog(h[~ok], e4[~ok], ls="none", marker="o", ms=5, mfc="white",
                      mec=BLUE, label="FDM4, round-off dominated")
        ax.loglog(h, np.array(r["trunc"]), color="#52514e", lw=0.8, ls=(0, (1, 1.5)),
                  label="FDM4, 40-digit solve")
        # slope guides anchored at the coarsest grid
        ax.loglog(h, e4[0] * (h / h[0]) ** 4 * 3, color="#9a9994", lw=0.7, ls="-",
                  label="reference slopes 4 and 2")
        ax.loglog(h, e2[0] * (h / h[0]) ** 2 * 3, color="#9a9994", lw=0.7, ls="-")
        ax.text(h[-1], e4[0] * (h[-1] / h[0]) ** 4 * 3, "4", fontsize=7, color="#52514e",
                ha="right", va="bottom")
        ax.text(h[-1], e2[0] * (h[-1] / h[0]) ** 2 * 3, "2", fontsize=7, color="#52514e",
                ha="right", va="bottom")
        ax.set_title(CASE_LABEL[c])
        ax.set_xlabel("$h$")
        ax.grid(True, which="major")
    axs[0].set_ylabel("max-norm error")
    hd, lb = axs[-1].get_legend_handles_labels()
    for ax in axs[:-1]:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in lb:
                hd.append(hh)
                lb.append(ll)
    fig.legend(hd, lb, loc="lower center", ncol=4, frameon=False, fontsize=7)
    fig.tight_layout(rect=(0, 0.13, 1, 1), pad=0.4)
    fig.savefig("figures/fig%d_convergence_M%s.png" % (num, str(M).replace(".", "p")),
                metadata=NOMETA)
    plt.close(fig)


def fig_sensitivity():
    """Figure 7: error versus M on the fixed grid N = 41."""
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    for c in ("I", "II", "III", "IV"):
        r = SWEEP["41|%s" % c]
        col, mk, ls = CASE_STYLE[c]
        ax.semilogy(r["M"], r["dbl"], color=col, ls=ls, lw=1.4, label=CASE_LABEL[c])
        ax.semilogy(r["M"][::5], r["dbl"][::5], color=col, marker=mk, ls="none", ms=4)
    ax.axvline(np.sqrt(0.5), color="#9a9994", lw=0.7)
    ax.text(np.sqrt(0.5) + 0.06, 2e-12, r"$M=\sqrt{Q}$", fontsize=7.5, color="#52514e")
    ax.set_xlabel("$M$")
    ax.set_ylabel("max-norm error, $N=41$")
    ax.grid(True)
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout(pad=0.4)
    fig.savefig("figures/fig7_sensitivity_N41.png", metadata=NOMETA)
    plt.close(fig)


def fig_fine_meshes():
    """Figure 8: error versus M on N = 81, 161, 321, 641."""
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.8), sharex=True)
    for ax, N in zip(axs.ravel(), (81, 161, 321, 641)):
        for c in ("I", "II", "III", "IV"):
            r = SWEEP["%d|%s" % (N, c)]
            col, mk, ls = CASE_STYLE[c]
            ax.semilogy(r["M"], r["trunc"], color=col, ls=ls, lw=1.3)
            ax.semilogy(r["M"], r["dbl"], color=col, marker=mk, ls="none", ms=2.6,
                        alpha=0.85)
        ax.set_title("$N=%d$  ($h=1/%d$)" % (N, N - 1))
        ax.grid(True)
    for ax in axs[1]:
        ax.set_xlabel("$M$")
    for ax in axs[:, 0]:
        ax.set_ylabel("max-norm error")
    handles = [plt.Line2D([], [], color=CASE_STYLE[c][0], ls=CASE_STYLE[c][2],
                          marker=CASE_STYLE[c][1], ms=3.5, label=CASE_LABEL[c])
               for c in ("I", "II", "III", "IV")]
    handles += [plt.Line2D([], [], color="#52514e", ls="-", label="line: 40-digit solve"),
                plt.Line2D([], [], color="#52514e", ls="none", marker="o", ms=3,
                           label="markers: double precision")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=7)
    fig.tight_layout(rect=(0, 0.09, 1, 1), pad=0.4)
    fig.savefig("figures/fig8_fine_meshes.png", metadata=NOMETA)
    plt.close(fig)


def graphical_abstract():
    fig = plt.figure(figsize=(9.0, 3.3))
    fig.suptitle("FDM4-INS-TIP: fourth-order finite differences for the insulated-tip fin, "
                 "with a proved $O(h^4)$ rate", fontsize=10.5, fontweight="bold", y=0.98)
    # panel 1: physical model
    a1 = fig.add_axes([0.02, 0.08, 0.28, 0.75])
    a1.axis("off")
    a1.set_xlim(0, 1.2)
    a1.set_ylim(0, 1)
    a1.add_patch(plt.Rectangle((0.05, 0.15), 0.08, 0.7, color="#9a9994", hatch="///",
                               fill=False))
    a1.add_patch(plt.Rectangle((0.13, 0.42), 0.85, 0.16, color="#b6d3f2", ec="#123f7a"))
    for x in np.linspace(0.2, 0.9, 6):
        a1.annotate("", (x, 0.75), (x, 0.6), arrowprops=dict(arrowstyle="->", color=ORANGE))
        a1.annotate("", (x, 0.25), (x, 0.4), arrowprops=dict(arrowstyle="->", color=ORANGE))
    a1.text(0.13, 0.92, r"$\Theta(0)=1$", fontsize=8.5, ha="center")
    a1.text(0.98, 0.92, r"$\Theta'(1)=0$ (insulated)", fontsize=8.5, ha="center")
    a1.text(0.55, 0.06, r"$\Theta''-M^2\Theta+S(X)=0$", fontsize=9, ha="center")
    a1.set_title("Model", fontsize=9.5)
    # panel 2: scheme
    a2 = fig.add_axes([0.33, 0.08, 0.30, 0.75])
    a2.axis("off")
    a2.set_xlim(0, 1)
    a2.set_ylim(0, 1)
    xs = np.linspace(0.1, 0.9, 5)
    a2.plot([0.03, 0.97], [0.72, 0.72], color="#52514e", lw=0.8)
    for x, w in zip(xs, ("-1", "16", "-30", "16", "-1")):
        a2.plot(x, 0.72, "o", color=BLUE, ms=8)
        a2.text(x, 0.8, w, ha="center", fontsize=8.5)
    a2.text(0.5, 0.55, "interior: 5-point, $O(h^4)$", ha="center", fontsize=8.5)
    a2.text(0.5, 0.42, "near-boundary rows: 6-point one-sided, $O(h^4)$", ha="center",
            fontsize=8.5)
    a2.text(0.5, 0.29, "insulated tip: 5-point one-sided, $O(h^4)$", ha="center",
            fontsize=8.5)
    a2.text(0.5, 0.12, "banded LU, bandwidths (4, 4): $O(N)$ work", ha="center", fontsize=8.5,
            bbox=dict(boxstyle="round", fc="white", ec="#9a9994"))
    a2.set_title("Scheme", fontsize=9.5)
    # panel 3: convergence (M = 1.5, Case I)
    a3 = fig.add_axes([0.71, 0.17, 0.27, 0.64])
    r = CONV["1.5|I"]
    h = np.array([1.0 / (N - 1) for N in NS])
    a3.loglog(h, r["e2inf"], color=ORANGE, ls="--", marker="s", ms=4, label="FDM2")
    a3.loglog(h, r["trunc"], color=BLUE, marker="o", ms=4, label="FDM4")
    a3.set_xlabel("$h$")
    a3.set_ylabel("max-norm error")
    a3.grid(True)
    a3.legend(frameon=False, fontsize=7.5)
    a3.set_title("Verified rate ($M=1.5$)", fontsize=9.5)
    fig.savefig("figures/graphical_abstract.png", metadata=NOMETA)
    plt.close(fig)


if __name__ == "__main__":
    fig_profiles()
    for k, M in enumerate(MS):
        fig_convergence(M, k + 2)
    fig_sensitivity()
    fig_fine_meshes()
    graphical_abstract()
