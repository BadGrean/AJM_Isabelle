"Wykresy manewrów: trasa, kurs zadany/rzeczywisty, ster, żagiel, prędkość, przechył, TWA"
import numpy as np
import matplotlib.pyplot as plt

MANEUVER_COLORS = {"tack": "tab:red", "gybe": "tab:purple", "turn": "tab:orange", "recover": "tab:gray"}


def _shade_maneuvers(ax, t, maneuvers):
    start = None
    for i, kind in enumerate(maneuvers + ["hold"]):
        prev = maneuvers[i - 1] if i else "hold"
        if kind != prev:
            if prev in MANEUVER_COLORS and start is not None:
                ax.axvspan(t[start], t[min(i, len(t) - 1)], color=MANEUVER_COLORS[prev], alpha=0.15, lw=0)
            start = i


def plot_maneuvers(yacht, helm, title=""):
    s = [o.state for o in yacht._outputStructureHistory]
    inp = yacht._inputStructureHistory
    t = np.array(yacht._timeHistory)
    log_t = np.array([row[0] for row in helm.log])
    psi_ref = np.rad2deg(np.unwrap([row[1] for row in helm.log]))
    maneuvers = [row[2] for row in helm.log]
    twa = np.array([row[3] for row in helm.log]) if len(helm.log[0]) > 3 else None

    fig = plt.figure(figsize=(13, 8))
    gs = fig.add_gridspec(4, 2, width_ratios=[1, 1.4])
    ax_map = fig.add_subplot(gs[:, 0])
    x = np.array([q.x for q in s]); y = np.array([q.y for q in s])
    ax_map.plot(x, y, color="tab:blue", lw=1.2)
    for kind, color in MANEUVER_COLORS.items():
        idx = [i for i, k in enumerate(maneuvers) if k == kind and i < len(x)]
        if idx:
            ax_map.plot(x[idx], y[idx], ".", color=color, ms=3, label=kind)
    ax_map.plot(x[0], y[0], "go", label="start")
    ax_map.annotate("", xy=(0.92, 0.80), xytext=(0.92, 0.95), xycoords="axes fraction",
                    arrowprops=dict(arrowstyle="->", lw=2, color="tab:green"))
    ax_map.text(0.90, 0.96, "wiatr", transform=ax_map.transAxes, ha="right", color="tab:green")
    ax_map.set_aspect("equal", "datalim"); ax_map.grid(alpha=0.3)
    ax_map.set_xlabel("x [m]"); ax_map.set_ylabel("y [m]"); ax_map.legend(loc="lower left", fontsize=8)
    ax_map.set_title(title or "trasa")

    ax = [fig.add_subplot(gs[i, 1]) for i in range(4)]
    ax[0].plot(t, np.rad2deg(np.unwrap([q.psi for q in s])), label="ψ")
    ax[0].plot(log_t, psi_ref, "--", label="ψ zadany")
    ax[0].set_ylabel("kurs [°]")
    if twa is not None:
        a2 = ax[0].twinx(); a2.plot(log_t, np.rad2deg(twa), color="tab:green", lw=0.8, alpha=0.7)
        a2.set_ylabel("TWA [°]", color="tab:green")
    ax[1].plot(t, [np.rad2deg(i.rudderAngle) for i in inp], label="ster")
    ax[1].plot(t, [np.rad2deg(i.sailAngle) for i in inp], label="żagiel (szot)")
    ax[1].set_ylabel("[°]")
    ax[2].plot(t, [q.u for q in s], label="u"); ax[2].plot(t, [q.v for q in s], label="v")
    ax[2].set_ylabel("prędkość [m/s]")
    ax[3].plot(t, [np.rad2deg(q.phi) for q in s], color="tab:brown")
    ax[3].set_ylabel("przechył [°]"); ax[3].set_xlabel("czas [s]")
    for a in ax:
        _shade_maneuvers(a, log_t, maneuvers)
        a.grid(alpha=0.3); a.set_xlim(t[0], t[-1])
        if a.get_legend_handles_labels()[0]:
            a.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    return fig, (ax_map, *ax)
