"""Two-column main figure and standalone appendix figures at manuscript size."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter, NullLocator

INK = "#1b303c"
TEAL = "#107277"
BLUE = "#265c89"
RUST = "#ad542c"
SOFT_INK = "#465260"
HOSTS = {"[[42,6,6]]": ("o", TEAL), "[[56,8,6]]": ("s", "#266aaf"),
         "[[70,10,6]]": ("^", "#a96119"), "[[98,14,6]]": ("D", "#834f94"),
         "[[66,6,8]]": ("v", "#5b6143")}
SCALE = 1e6


def interval(rows):
    return np.array([[r[key]*SCALE for r in rows] for key in ("mean_infidelity", "lo95", "hi95")])


def resource(rows, column):
    if column == 0:
        return np.array([r["conditional_discard"]*100 for r in rows])
    return np.array([r["active_qubit_ticks_per_T"]/1000 for r in rows])


# Representative Half-Gross thresholds (1=hard through 58=full soft), spaced
# cleanly along the sweep so error bars match Row 1's visual style.
HALF_GROSS_INDICES = (0, 8, 16, 24, 32, 40, 48, 57)
BB_MAX_INFIDELITY = 10e-6


def tradeoff(bb, half):
    fig, axes = plt.subplots(2, 2, figsize=(7.08, 5.42), sharey="row",
                             gridspec_kw=dict(left=.088, right=.988, bottom=.082, top=.802,
                                              hspace=.56, wspace=.18))
    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#d7dfe1", lw=.55)
        ax.tick_params(pad=2.5)

    # Row 1: Method 1 -- In-place code switching (log y in [0.7, 10] x 10^-6)
    for ax in axes[0]:
        ax.set_yscale("log")
        ax.set_ylim(.70, 11.4)
        ax.set_yticks([.7, 1, 2, 3, 5, 10], ["0.7", "1", "2", "3", "5", "10"])
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_minor_locator(NullLocator())
    axes[0, 0].set(xlim=(35.5, 83.8), xticks=[40, 50, 60, 70, 80])
    axes[0, 1].set_xscale("log")
    axes[0, 1].set(xlim=(4.3, 200), xticks=[5, 10, 20, 50, 100, 200],
                   xticklabels=["5", "10", "20", "50", "100", "200"])
    axes[0, 1].xaxis.set_minor_locator(NullLocator())

    for host, (marker, color) in HOSTS.items():
        rows = [r for r in bb if r["host"] == host and r["mean_infidelity"] <= BB_MAX_INFIDELITY]
        assert rows[0]["policy"] == "hard"
        y, lo, hi = interval(rows)
        for column, ax in enumerate(axes[0]):
            x = resource(rows, column)
            ax.errorbar(x, y, yerr=[y-lo, hi-y], fmt=marker+"-", color=color, lw=1.3,
                        ms=3.7, mew=.85, elinewidth=.9, capsize=2.6)
            ax.plot(x[0], y[0], marker=marker, ms=5.0, mfc="white", mec=color, ls="", mew=1.25, zorder=5)

    center_x = 0.5 * (axes[0, 0].get_position().x0 + axes[0, 1].get_position().x1)

    # Single figure-wide Hard / Soft marker legend at top center for all panels.
    policy_handles = [
        Line2D([], [], marker="o", color=INK, mfc="white", mec=INK, mew=1.3, ls="", ms=5.0,
               label="Hard postselection"),
        Line2D([], [], marker="o", color=INK, mfc=INK, mec=INK, ls="", ms=4.2,
               label="Soft postselection"),
    ]
    global_leg = fig.legend(handles=policy_handles, loc="upper center",
                            bbox_to_anchor=(center_x, 0.992), ncol=2,
                            columnspacing=1.8, handlelength=1.1, handletextpad=.45,
                            frameon=True, facecolor="#f4f7f8", edgecolor="#d1dbdd",
                            framealpha=1.0, fontsize=8.8)
    global_leg.get_frame().set_linewidth(0.7)

    # Row 1 host color legend directly under Method 1 banner.
    hosts = [Line2D([], [], marker=m, color=c, ls="-", ms=4.3, lw=1.3, label=h)
             for h, (m, c) in HOSTS.items()]
    fig.legend(handles=hosts, loc="upper center", bbox_to_anchor=(center_x, 0.880),
               ncol=5, columnspacing=1.15, handlelength=1.4, handletextpad=.4,
               frameon=False, fontsize=8.8)

    # Row 2: Method 2 -- Teleportation via homomorphic CNOTs (log y in [1.5, 3.5] x 10^-6)
    assert half[0]["policy"] == "hard" and len(half) == 58
    sampled = [half[i] for i in HALF_GROSS_INDICES]
    y_hg, lo_hg, hi_hg = interval(sampled)
    axes[1, 0].set(xlim=(92.15, 94.88), xticks=[92.5, 93, 93.5, 94, 94.5],
                   xticklabels=["92.5", "93", "93.5", "94", "94.5"])
    axes[1, 1].set_xscale("log")
    axes[1, 1].set(xlim=(38.5, 59.5), xticks=[40, 45, 50, 55],
                   xticklabels=["40", "45", "50", "55"])
    axes[1, 1].xaxis.set_minor_locator(NullLocator())
    for column, ax in enumerate(axes[1]):
        ax.set_yscale("log")
        ax.set_ylim(1.48, 3.65)
        ax.set_yticks([1.5, 2, 2.5, 3, 3.5], ["1.5", "2", "2.5", "3", "3.5"])
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_minor_locator(NullLocator())
        x_hg = resource(sampled, column)
        ax.errorbar(x_hg, y_hg, yerr=[y_hg-lo_hg, hi_hg-y_hg], fmt="o-", color=BLUE, lw=1.35,
                    ms=3.8, mew=.85, elinewidth=.95, capsize=2.6)
        ax.plot(x_hg[0], y_hg[0], marker="o", ms=5.2, mfc="white", mec=BLUE, ls="", mew=1.3, zorder=5)

    for ax in axes[:, 1]:
        ax.tick_params(labelleft=True)
    for ax in axes[:, 0]:
        ax.set_xlabel("Discard rate (% of heralded batches)")
        ax.set_ylabel(r"Mean infidelity ($\times 10^{-6}$)")
    for ax in axes[:, 1]:
        ax.set_xlabel(r"Active qubit-ticks / delivered T ($\times 10^3$)")
    for ax, label in zip(axes.flat, ["(a)", "(b)", "(c)", "(d)"]):
        ax.set_title(label, loc="left", fontsize=9.2, weight="bold", pad=4)

    # Full-width row banners synchronized verbatim with Figure 1 method names.
    fig.text(center_x, 0.916, "Method 1: In-place code switching (self-dual BB hosts)",
             ha="center", va="top", fontsize=9.8, weight="bold", color=INK)
    row2_top = axes[1, 0].get_position().y1
    fig.text(center_x, row2_top + 0.060,
             "Method 2: Teleportation via homomorphic CNOTs ([[72,12,6]] Half-Gross)",
             ha="center", va="top", fontsize=9.8, weight="bold", color=INK)
    return fig


def boundary(rows):
    fig, ax = plt.subplots(figsize=(3.45, 1.87))
    fig.subplots_adjust(left=.29, right=.975, bottom=.32, top=.96)
    ax.spines["left"].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#d5dfe1", lw=.55)
    ax.axhline(.52, color="#d5dfe1", lw=.65)
    for y, row, marker, color in zip([2,1,0], rows, ["o","s","D"], [TEAL,BLUE,RUST]):
        v, lo, hi = interval([row])
        ax.errorbar(v, y, xerr=[v-lo,hi-v], fmt=marker, ms=4.7, color=color,
                    lw=1.2, capsize=3.5)
        ax.annotate(f"{v[0]:.3f}", (v[0],y), xytext=(-12, 0) if y == 2 else (12, 0),
                    textcoords="offset points", ha="right" if y == 2 else "left",
                    va="center", fontsize=8.4, color=color)
    ax.set(yticks=[2,1,0], yticklabels=[r["rule"] for r in rows],
           xlim=(0,2.55), xticks=[0,.5,1,1.5,2,2.5], ylim=(-.44,2.5),
           xlabel=r"Infidelity or difference ($\times 10^{-6}$)")
    ax.tick_params(axis="y", length=0, pad=5)
    return fig


def gross_scan(rows):
    fig, axes = plt.subplots(1,2,figsize=(7.08,2.42))
    fig.subplots_adjust(left=.072,right=.99,bottom=.19,top=.88,wspace=.26)
    p = np.array([r["p"] for r in rows])*1e4
    ax,bx = axes
    # Format the survival-log axis in the conditional escape discard rate 1 - P(A | C).
    discard, lo, hi = [np.array([r[key] for r in rows]) for key in
                       ("conditional_discard","conditional_discard_lo95","conditional_discard_hi95")]
    transform = lambda d: -np.log10(1-d)
    y = transform(discard)
    ax.errorbar(p,y,yerr=[y-transform(lo),transform(hi)-y],fmt="o-",color=BLUE,
                lw=1.4,capsize=3,ms=4.2)
    ax.set(yticks=transform(np.array([0.0,.5,.9,.99,.999])),
           yticklabels=["0%","50%","90%","99%","99.9%"], ylim=(-.12,3.18))
    y,lo,hi = interval(rows)
    bx.errorbar(p,y,yerr=[y-lo,hi-y],fmt="o-",color=TEAL,lw=1.4,capsize=3,ms=4.2)
    bx.set_yscale("log")
    bx.set(ylim=(.0024,1.7),yticks=[.003,.01,.03,.1,.3,1],yticklabels=["0.003","0.01","0.03","0.1","0.3","1"])
    for a, title in zip(axes, ["(a)  Discard rate (% of heralded batches)", r"(b)  Mean infidelity ($\times10^{-6}$)"]):
        a.set_title(title,loc="left",weight="bold",fontsize=9.1)
        a.set_xscale("log")
        a.set(xticks=[1,2,5,10],xticklabels=["1","2","5","10"],xlabel=r"Physical error rate $p$ ($\times10^{-4}$)")
        a.xaxis.set_minor_locator(NullLocator())
        a.yaxis.set_minor_locator(NullLocator())
        a.grid(axis="y",color="#d7dfe1",lw=.55)
    return fig
