"""Publication figure: observation sharing into one example mmWave O-RU.

    python examples/plot_oru_graph.py --buildings data/dtla_buildings.geojson --out results
    python examples/plot_oru_graph.py --oru 23                       # pick the example O-RU (1-based ID)
    python examples/plot_oru_graph.py --buildings data/ucr_buildings.geojson \\
        --bbox 33.970067 -117.331924 33.975550 -117.323470 --no-inset

Notation: the n mmWave O-RUs are numbered k = 1..n (``oru_{k-1}`` in the env). The graph is read
from :class:`~oran_asm_sim.graph_env.ORanASMGraphEnv` (``env.nbr_idx``), i.e. exactly the graph the
agents use: O-RU k receives the shared observations of its ``--max-neighbors`` nearest O-RUs (within
``--radius``), its neighbourhood N(k).

The main panel zooms on one example O-RU k (``--oru``; default: the one nearest the centre of the
network) and draws the observations flowing into it from N(k); the other links of the graph are
drawn faintly for context. An inset shows the whole network and where the zoom window lies. Macro
O-RUs are always on and are not agents (no graph nodes).

Outputs <out>/<name>.pdf (vector, TrueType fonts) and .png, and prints caption facts.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from oran_asm_sim.config import PRESETS  # noqa: E402
from oran_asm_sim.graph_env import ORanASMGraphEnv  # noqa: E402
from plot_3d_geometry import load_footprints  # noqa: E402

C_NODE = "#c1121f"       # mmWave O-RU sites (same as the 3-D geometry figure)
C_HI = "#257de0"         # example O-RU k, N(k) and the flows into k
C_CTX = "#c4c4c4"        # other links of the graph
C_MACRO = "#4d4d4d"
C_BLD, C_BLD_EDGE = "#e4e2dc", "#d2cfc8"
C_TEXT, C_TEXT2 = "#191919", "#666666"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", default="dtla_full", choices=list(PRESETS))
    ap.add_argument("--buildings", default="data/dtla_buildings.geojson")
    ap.add_argument("--bbox", nargs=4, type=float, metavar=("S", "W", "N", "E"),
                    help="study area in degrees (default: the preset's); must match the --buildings file")
    ap.add_argument("--max-neighbors", type=int, default=6)
    ap.add_argument("--radius", type=float, default=None, help="neighbour radius [m]; default: none")
    ap.add_argument("--oru", type=int, default=None, help="example O-RU ID k (1-based); default: most central")
    ap.add_argument("--margin", type=float, default=110.0, help="zoom margin around k and N(k) [m]")
    ap.add_argument("--no-inset", action="store_true", help="no overview inset")
    ap.add_argument("--inset-loc", default="auto",
                    choices=("auto", "upper left", "upper right", "lower left", "lower right"))
    ap.add_argument("--inset-size", type=float, default=0.36, help="inset width as a fraction of the axes")
    ap.add_argument("--out", default="results")
    ap.add_argument("--name", default="oru_graph")
    ap.add_argument("--width", type=float, default=3.5, help="figure width [in] (IEEE: 3.5 / 7.16)")
    ap.add_argument("--font", default="serif")
    ap.add_argument("--fontsize", type=float, default=8.0)
    ap.add_argument("--dpi", type=int, default=400)
    a = ap.parse_args()

    if not os.path.exists(a.buildings):
        sys.exit(f"{a.buildings} not found. Run tools/fetch_osm_buildings.py first.")
    cfg = {k: dict(v) for k, v in PRESETS[a.preset].items()}
    cfg.setdefault("geometry", {})["buildings_geojson"] = a.buildings
    if a.bbox:
        cfg["geometry"]["bbox"] = tuple(a.bbox)
    cfg.setdefault("env", {}).update(seed=0, warmup_s=0.0)
    cfg.update(max_neighbors=a.max_neighbors, neighbor_radius_m=a.radius)
    env = ORanASMGraphEnv(cfg)
    sim, dep = env.core.sim, env.core.sim.dep
    xy = np.asarray(dep.site_xy, float)[env.oru_site]               # [n, 2]; row k-1 = O-RU k
    nbr = env.nbr_idx
    n = env.n_oru
    A = np.zeros((n, n), bool)                                       # A[r, s]: r receives from s
    for r in range(n):
        A[r, nbr[r][nbr[r] >= 0]] = True
    macro_xy = np.asarray(dep.site_xy, float)[np.unique(dep.sector_site[~sim.controllable])]

    k = (a.oru - 1) if a.oru else int(np.argmin(np.linalg.norm(xy - xy.mean(0), axis=1)))
    if not 0 <= k < n:
        sys.exit(f"--oru must be in 1..{n}")
    Nk = nbr[k][nbr[k] >= 0]
    pts = xy[np.r_[k, Nk]]
    (x0, y0), (x1, y1) = pts.min(0) - a.margin, pts.max(0) + a.margin
    side = max(x1 - x0, y1 - y0)                                     # square window
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    macro_all = np.vstack([xy, macro_xy])
    corners = {"upper left": (0, 1), "upper right": (1, 1), "lower left": (0, 0), "lower right": (1, 0)}
    lo, hi = np.asarray(dep.area_min), np.asarray(dep.area_max)
    iw = a.inset_size
    ih = iw * (hi[1] - lo[1]) / (hi[0] - lo[0])

    def under_inset(p, c, side_):
        """Points p [m] that fall under the inset (plus a label margin) in corner c."""
        rel = (p - [cx - side_ / 2, cy - side_ / 2]) / side_
        ux, uy = corners[c]
        mx, my = iw + 0.07, ih + 0.07
        return (np.abs(rel[:, 0] - ux) < mx) & (np.abs(rel[:, 1] - uy) < my)

    loc = None
    if not a.no_inset:
        cand = list(corners) if a.inset_loc == "auto" else [a.inset_loc]
        for _ in range(12):                                          # widen until a corner is free
            free = [c for c in cand if not under_inset(pts, c, side).any()]
            if free:
                loc = min(free, key=lambda c: int(under_inset(macro_all, c, side).sum()))
                break
            side *= 1.08
        if loc is None:
            loc = cand[0]
    x0, x1, y0, y1 = cx - side / 2, cx + side / 2, cy - side / 2, cy + side / 2

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker
    from matplotlib import patheffects
    from matplotlib.collections import LineCollection, PolyCollection
    from matplotlib.lines import Line2D
    from matplotlib.patches import FancyArrowPatch, Rectangle

    plt.rcParams.update({"font.family": a.font, "font.size": a.fontsize, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "axes.labelsize": a.fontsize, "legend.fontsize": a.fontsize - 1,
                         "xtick.labelsize": a.fontsize - 1, "ytick.labelsize": a.fontsize - 1,
                         "axes.edgecolor": "#9c9c9c", "axes.linewidth": 0.5,
                         "xtick.color": C_TEXT2, "ytick.color": C_TEXT2, "text.color": C_TEXT,
                         "mathtext.fontset": "dejavuserif" if a.font == "serif" else "dejavusans"})
    halo = [patheffects.withStroke(linewidth=2.5, foreground="white")]
    fig, ax = plt.subplots(figsize=(a.width, a.width))

    fps = load_footprints(a.buildings, dep, sim.cfg.geometry, (x0, x1, y0, y1))
    ax.add_collection(PolyCollection([p for p, _ in fps], facecolor=C_BLD, edgecolor=C_BLD_EDGE,
                                     linewidth=0.2, zorder=0, rasterized=True))

    # context: every other link, undirected and faint
    U = A | A.T
    into_k = lambda r, s: (r == k and A[k, s]) or (s == k and A[k, r])          # noqa: E731
    ctx = [(xy[r], xy[s]) for r, s in zip(*np.nonzero(np.triu(U))) if not into_k(r, s)]
    ax.add_collection(LineCollection(ctx, colors=C_CTX, linewidths=0.6, zorder=1))
    # the flows into k
    for s in Nk:
        ax.add_patch(FancyArrowPatch(xy[s], xy[k], color=C_HI, lw=1.4, zorder=4, shrinkA=4, shrinkB=6.5,
                                     arrowstyle="-|>,head_length=4,head_width=2"))
    # nodes, 2 px white ring
    ax.scatter(*macro_xy.T, s=40, marker="^", facecolor="white", edgecolor=C_MACRO, linewidth=0.9, zorder=3)
    other = np.setdiff1d(np.arange(n), np.r_[k, Nk])
    ax.scatter(*xy[other].T, s=20, c=C_NODE, edgecolor="white", linewidth=0.8, zorder=5)
    ax.scatter(*xy[Nk].T, s=24, c=C_HI, edgecolor="white", linewidth=0.8, zorder=5)
    ax.scatter(*xy[k], s=70, c=C_HI, edgecolor="white", linewidth=1.0, zorder=6)
    ang = np.sort(np.arctan2(*(xy[Nk] - xy[k])[:, ::-1].T)) if len(Nk) else np.array([0.0])
    gaps = np.diff(np.r_[ang, ang[0] + 2 * np.pi])
    g = int(np.argmax(gaps))
    phi = ang[g] + gaps[g] / 2                                       # bisector of the widest gap
    u = np.array([np.cos(phi), np.sin(phi)])
    ax.annotate(f"O-RU {k + 1}", xy[k], xytext=tuple(15 * u), textcoords="offset points",
                ha="left" if u[0] > 0.35 else "right" if u[0] < -0.35 else "center",
                va="bottom" if u[1] > 0.35 else "top" if u[1] < -0.35 else "center",
                fontsize=a.fontsize, fontweight="bold", color=C_TEXT, zorder=7, path_effects=halo)
    for s in Nk:                                                     # label each sender by its ID
        d = xy[s] - xy[k]
        d = d / max(np.linalg.norm(d), 1e-9)
        ax.annotate(str(s + 1), xy[s], xytext=tuple(9 * d), textcoords="offset points", ha="center",
                    va="center", fontsize=a.fontsize - 1, color=C_TEXT, zorder=7, path_effects=halo)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.set_xlabel("x east [m]")
    ax.set_ylabel("y north [m]")
    ax.tick_params(length=2, width=0.4)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))

    if loc is not None:
        w, h = iw, ih
        ux, uy = corners[loc]
        pad = 0.015
        ins = ax.inset_axes([pad if ux == 0 else 1 - w - pad, pad if uy == 0 else 1 - h - pad, w, h], zorder=8)
        ins.set_facecolor("white")
        ins.add_collection(LineCollection([(xy[r], xy[s]) for r, s in zip(*np.nonzero(np.triu(U)))],
                                          colors=C_CTX, linewidths=0.35))
        ins.scatter(*xy.T, s=3, c=C_NODE, lw=0)
        ins.scatter(*xy[np.r_[k, Nk]].T, s=4, c=C_HI, lw=0, zorder=3)
        ins.add_patch(Rectangle((x0, y0), side, side, fill=False, ec=C_TEXT, lw=0.7, zorder=4))
        ins.set_xlim(lo[0], hi[0])
        ins.set_ylim(lo[1], hi[1])
        ins.set_aspect("equal")
        ins.set_xticks([])
        ins.set_yticks([])
        for sp in ins.spines.values():
            sp.set_edgecolor("#9c9c9c")
            sp.set_linewidth(0.5)

    handles = [Line2D([], [], ls="", marker="o", ms=5, mfc=C_NODE, mec="white", label="mmWave O-RU (agent)"),
               Line2D([], [], ls="", marker="^", ms=6, mfc="white", mec=C_MACRO, label="macro O-RU (always on)"),
               Line2D([], [], color=C_HI, lw=1.4, marker="o", ms=5, mec="white",
                      label=rf"shared obs. $\mathcal{{N}}({k + 1})\rightarrow$ O-RU {k + 1}"),
               Line2D([], [], color=C_CTX, lw=1.0, label="other neighbour links")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False,
              handletextpad=0.4, columnspacing=1.0, borderaxespad=0.0)

    os.makedirs(a.out, exist_ok=True)
    for ext_ in ("pdf", "png"):
        f = os.path.join(a.out, f"{a.name}.{ext_}")
        fig.savefig(f, dpi=a.dpi, bbox_inches="tight", pad_inches=0.02)
        print("saved", f)

    d_k = np.linalg.norm(xy[Nk] - xy[k], axis=1)
    elen = np.linalg.norm(xy[:, None] - xy[None], axis=-1)[A]
    print(f"caption facts: n = {n} mmWave O-RUs (agents), {len(macro_xy)} macro O-RUs (not agents); each "
          f"O-RU receives the shared observations of its {a.max_neighbors} nearest O-RUs"
          + (f" within {a.radius:g} m" if a.radius else "")
          + f"; {int(np.triu(A & A.T).sum())} mutual pairs + {int((A & ~A.T).sum())} one-way links; "
          f"link length median {np.median(elen):.0f} m. Example O-RU {k + 1}: "
          f"N({k + 1}) = {{{', '.join(str(s + 1) for s in sorted(Nk))}}} at {d_k.min():.0f}-{d_k.max():.0f} m; "
          f"window {side:.0f} m x {side:.0f} m, {len(fps)} building footprints shown.")


if __name__ == "__main__":
    main()
