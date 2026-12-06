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


def tradeoff(bb, half):
    fig, axes = plt.subplots(2, 2, figsize=(7.08, 4.60), sharey="row",
                             gridspec_kw=dict(left=.088, right=.988, bottom=.095, top=.948,
                                              hspace=.40, wspace=.18))
    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#d7dfe1", lw=.55)
        ax.tick_params(pad=2.5)
    for ax in axes[0]:
        ax.set_yscale("log")
        ax.set_ylim(.46, 600)
        ax.set_yticks([.5, 1, 3, 10, 30, 100, 300], ["0.5", "1", "3", "10", "30", "100", "300"])
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_minor_locator(NullLocator())
    axes[0, 0].set(xlim=(29, 84.4), xticks=[30, 40, 50, 60, 70, 80])
    axes[0, 1].set_xscale("log")
    axes[0, 1].set(xlim=(3.8, 205), xticks=[5, 10, 20, 50, 100, 200],
                   xticklabels=["5", "10", "20", "50", "100", "200"])
    axes[0, 1].xaxis.set_minor_locator(NullLocator())
    for host, (marker, color) in HOSTS.items():
        rows = [r for r in bb if r["host"] == host]
        assert rows[0]["policy"] == "hard"
        y, lo, hi = interval(rows)
        for column, ax in enumerate(axes[0]):
            x = resource(rows, column)
            ax.errorbar(x, y, yerr=[y-lo, hi-y], fmt=marker+"-", color=color, lw=1.3,
                        ms=3.5, mew=.85, elinewidth=.85, capsize=2.6)
            ax.plot(x[0], y[0], marker=marker, ms=4.8, mfc="white", mec=color, ls="", mew=1.2, zorder=5)
    hosts = [Line2D([], [], marker=m, color=c, ls="-", ms=4, lw=1.3, label=h)
             for h, (m,c) in HOSTS.items()]
    axes[0, 0].legend(handles=hosts, title="BB hosts (a, b)", loc="upper right",
                      borderaxespad=.12, handlelength=1.35, handletextpad=.4, labelspacing=.22,
                      frameon=True, framealpha=1, edgecolor="none", facecolor="white",
                      fontsize=8.3, title_fontsize=8.3)
    axes[1, 0].set(xlim=(92.15,95.6), xticks=[92.5,93,93.5,94,94.5,95,95.5],
                   xticklabels=["92.5","93","93.5","94","94.5","95","95.5"])
    axes[1, 1].set(xlim=(38.3,66.6), xticks=[40,45,50,55,60,65])
    rows = [r for r in half if r["policy"] == "soft"]
    hard, = [r for r in half if r["policy"] == "full-hard"]
    for column, ax in enumerate(axes[1]):
        x = resource(rows, column)
        y, lo, hi = interval(rows)
        ax.fill_between(x, lo, hi, color=SOFT_INK, alpha=.18, ec="none")
        ax.plot(x, y, ".-", color=SOFT_INK, ms=2.8, lw=1.12)
        ax.plot(x[[0,-1]], y[[0,-1]], "o", color=SOFT_INK, ms=3.6)
        ax.annotate("Soft", (x[-1],y[-1]), xytext=(5, 7), textcoords="offset points",
                    fontsize=8.4, color=SOFT_INK)
        y, lo, hi = interval([hard])
        hx = resource([hard], column)
        ax.errorbar(hx, y, yerr=[y-lo, hi-y], fmt="D", color=INK, mfc="white", mew=1.3,
                    ms=5.0, elinewidth=1.1, capsize=3)
        ax.annotate("Full-hard", (hx[0], y[0]), xytext=(-1,-13), textcoords="offset points",
                    ha="right", va="center", color=INK, fontsize=8.2)
        ax.set(ylim=(1.65,3.25), yticks=[1.75,2,2.25,2.5,2.75,3,3.25],
               yticklabels=["1.75","2","2.25","2.5","2.75","3","3.25"])
    for ax in axes[:,1]:
        ax.tick_params(labelleft=True)
    for ax in axes[:,0]:
        ax.set_xlabel("Discard rate (% of heralded batches)")
        ax.set_ylabel(r"Mean infidelity ($\times 10^{-6}$)")
    for ax in axes[:,1]:
        ax.set_xlabel(r"Active qubit-ticks / delivered T ($\times 10^3$)")
    for ax, title in zip(axes.flat, ["(a)   In-place switching", "(b)   In-place switching",
                                     "(c)   Half-Gross hCNOT", "(d)   Half-Gross hCNOT"]):
        ax.set_title(title, loc="left", fontsize=9.3, weight="bold", pad=6)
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
    fig, axes = plt.subplots(1,2,figsize=(7.08,2.48))
    fig.subplots_adjust(left=.105,right=.985,bottom=.24,top=.85,wspace=.34)
    p = np.array([r["p"] for r in rows])*1e4
    ax,bx = axes
    # Format the survival-log axis in the original synchronous discard probability.
    discard, lo, hi = [np.array([r[key] for r in rows]) for key in
                       ("fresh_discard","discard_lo95","discard_hi95")]
    transform = lambda d: -np.log10(1-d)
    y = transform(discard)
    ax.errorbar(p,y,yerr=[y-transform(lo),transform(hi)-y],fmt="o-",color=BLUE,
                lw=1.4,capsize=3,ms=4.2)
    ax.set(yticks=transform(np.array([.5,.9,.99,.999,.9999])),
           yticklabels=["50%","90%","99%","99.9%","99.99%"], ylim=(.12,4.7))
    y,lo,hi = interval(rows)
    bx.errorbar(p,y,yerr=[y-lo,hi-y],fmt="o-",color=TEAL,lw=1.4,capsize=3,ms=4.2)
    bx.set_yscale("log")
    bx.set(ylim=(.0024,1.7),yticks=[.003,.01,.03,.1,.3,1],yticklabels=["0.003","0.01","0.03","0.1","0.3","1"])
    for a, title in zip(axes, ["(a)   Whole-batch discard", r"(b)   Mean infidelity ($\times10^{-6}$)"]):
        a.set_title(title,loc="left",weight="bold",fontsize=9.5)
        a.set_xscale("log")
        a.set(xticks=[1,2,5,10],xticklabels=["1","2","5","10"],xlabel=r"Physical error rate $p$ ($\times10^{-4}$)")
        a.xaxis.set_minor_locator(NullLocator())
        a.yaxis.set_minor_locator(NullLocator())
        a.grid(axis="y",color="#d7dfe1",lw=.55)
    return fig
