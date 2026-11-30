"""Publication figure: the graph VDN architecture with tensor shapes and parameter counts.

    python examples/plot_architecture.py --out results
    python examples/plot_architecture.py --hidden 128 --max-ues 64 --max-neighbors 4

The shapes and parameter counts are read from an instantiated GraphDRQNModule built with the
same settings as examples/train_gnn_vdn.py, so the figure matches the code. Notation: O-RU k of n,
UE j in H_k (associated UEs), neighbourhood N(k), three sectors s per O-RU, four sleep commands per
sector (ACTIVE, SM1, SM2, SM3).
Shapes are per O-RU and per decision step (batch and time axes omitted).
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

C_TEXT, C_TEXT2 = "#191919", "#666666"
C_MOD, C_MOD_EDGE = "#dbe9fb", "#257de0"      # trainable modules
C_DATA_EDGE = "#8c8c8c"                       # inputs / tensors
C_MP_BG = "#f4f4f4"                           # message-passing region (ablation)
C_ARROW = "#4d4d4d"


def build(a):
    import gymnasium as gym
    from oran_asm_sim.env import N_LEVELS
    from oran_asm_sim.graph_env import UE_FEATURES, ObsLayout
    from oran_asm_sim.vdn.gnn import GraphDRQNModule
    S = 3                                                    # sectors per O-RU
    # O-RU features as in ORanASMGraphEnv: EE, |H_k|/K, util per sector, cell state (4) + command one-hots
    oru_dim = 2 + S + (4 + N_LEVELS) * S
    lay = ObsLayout(max_ues=a.max_ues, ue_dim=len(UE_FEATURES) + S, oru_dim=oru_dim, max_neighbors=a.max_neighbors,
                    has_shared_copy=True)
    m = GraphDRQNModule(observation_space=gym.spaces.Box(-9, 9, (lay.obs_dim,), np.float32),
                        action_space=gym.spaces.MultiDiscrete([N_LEVELS] * S),
                        model_config=dict(double_q=True, dueling=True, epsilon=0.0, fc_dim=a.hidden, rnn_dim=a.hidden,
                                          enc_dim=a.hidden, max_seq_len=24, obs_layout=lay.to_dict()))
    return lay, m.net


def n_params(mod):
    return sum(p.numel() for p in mod.parameters())


def fmt_k(x):
    return f"{x / 1000:.1f}k" if x >= 1000 else str(x)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-ues", type=int, default=48)
    ap.add_argument("--max-neighbors", type=int, default=6)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--latency-ms", type=float, default=40.0)
    ap.add_argument("--out", default="results")
    ap.add_argument("--name", default="architecture")
    ap.add_argument("--width", type=float, default=7.16)
    ap.add_argument("--font", default="serif")
    ap.add_argument("--fontsize", type=float, default=7.0)
    ap.add_argument("--dpi", type=int, default=400)
    a = ap.parse_args()

    lay, net = build(a)
    K, F, Fo, M, d = lay.max_ues, lay.ue_dim, lay.oru_dim, lay.max_neighbors, a.hidden
    S, L_ = net.q.n_heads, net.q.n_actions
    phi, rho = net.enc.phi, net.enc.rho
    p_enc, p_msg = n_params(net.enc), n_params(net.msg)
    p_fc, p_rnn = n_params(net.q.fc), n_params(net.q.rnn)
    p_head = n_params(net.q.adv) + n_params(net.q.val)
    p_tot = n_params(net)
    d_in_rho = rho[0].in_features
    d_lin_in = net.q.fc[0].in_features

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

    plt.rcParams.update({"font.family": a.font, "font.size": a.fontsize, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "text.color": C_TEXT,
                         "mathtext.fontset": "dejavuserif" if a.font == "serif" else "dejavusans"})
    W, H = 100.0, 47.0
    fig = plt.figure(figsize=(a.width, a.width * H / W))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    fs, fs2 = a.fontsize, a.fontsize - 1

    def box(x, y, w, h, title, sub=None, kind="mod", z=3):
        fc, ec = (C_MOD, C_MOD_EDGE) if kind == "mod" else ("white", C_DATA_EDGE)
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8", fc=fc, ec=ec,
                                    lw=0.8, zorder=z))
        if sub:
            ax.text(x + w / 2, y + h - 1.9, title, ha="center", va="center", fontsize=fs, zorder=z + 1)
            ax.text(x + w / 2, y + (h - 3.0) / 2, sub, ha="center", va="center", fontsize=fs2, color=C_TEXT2,
                    zorder=z + 1, linespacing=1.15)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fs, zorder=z + 1)
        return dict(l=(x, y + h / 2), r=(x + w, y + h / 2), t=(x + w / 2, y + h), b=(x + w / 2, y))

    def op(x, y, sym, r=1.6, size=None):
        ax.add_patch(Circle((x, y), r, fc="white", ec=C_ARROW, lw=0.8, zorder=3))
        ax.text(x, y, sym, ha="center", va="center", fontsize=size or fs + 1, zorder=4)
        return dict(l=(x - r, y), r=(x + r, y), t=(x, y + r), b=(x, y - r))

    def arrow(p, q, shape=None, side="above", conn="arc3", dash=False, off=0.9):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>,head_length=3,head_width=1.6", color=C_ARROW, lw=0.7,
                                     connectionstyle=conn, shrinkA=0, shrinkB=0.5, zorder=2,
                                     ls=(0, (3, 2)) if dash else "-"))
        if shape:
            mx, my = (p[0] + q[0]) / 2, (p[1] + q[1]) / 2
            if side == "above":
                ax.text(mx, my + off, shape, ha="center", va="bottom", fontsize=fs2, color=C_TEXT2)
            elif side == "below":
                ax.text(mx, my - off, shape, ha="center", va="top", fontsize=fs2, color=C_TEXT2)
            elif side == "right":
                ax.text(mx + off, my, shape, ha="left", va="center", fontsize=fs2, color=C_TEXT2)
            else:
                ax.text(mx - off, my, shape, ha="right", va="center", fontsize=fs2, color=C_TEXT2)

    # ------------------------------------------------------------------ own observation, encoder
    def note(x, y, s, ha="center", va="center", color=C_TEXT2, size=None):
        ax.text(x, y, s, ha=ha, va=va, fontsize=size or fs2, color=color, zorder=5)

    yU, yO = 37.0, 28.0                                  # UE-set row, O-RU-feature row
    xS, xJ, xMax = 42.6, 58.0, 71.5                      # sum / concat column, h_k junction, max-pool column
    ax.text(1, 45.6, rf"O-RU $k$: own observation (fresh, {lay.local_dim} values)", fontsize=fs, va="center",
            fontweight="bold")
    ue = box(1, yU - 3.6, 17.5, 7.2, r"UE rows $j \in \mathcal{H}_k$",
             r"$x_j,\ s_{k,j},\ \gamma_{k,j}$" + f"\n+ sector one-hot ({S})", kind="data")
    oru = box(1, yO - 3.6, 17.5, 7.2, r"$\Phi(k)$, $U_{\mathrm{ThptLim}}$, state",
              rf"EE 1, $|\mathcal{{H}}_k|/K$ 1, util {S}" + f"\ncell state {4 * S}, command {4 * S}", kind="data")

    ax.add_patch(FancyBboxPatch((24.2, 23.0), 31.0, 20.2, boxstyle="round,pad=0,rounding_size=1.0", fc="none",
                                ec=C_MOD_EDGE, lw=0.7, ls=(0, (4, 2)), zorder=1))
    note(25.0, 42.0, f"DeepSet encoder ({fmt_k(p_enc)} params)", ha="left", color=C_MOD_EDGE)
    lam = box(26.0, yU - 3.6, 9.0, 7.2, r"$\lambda$ (per UE)",
              rf"{phi[0].in_features}$\to${phi[0].out_features}$\to${phi[2].out_features}" + "\nReLU")
    arrow(ue["r"], lam["l"])
    note(21.3, yU + 0.5, rf"$\leq${K}$\times${F}", va="bottom")
    sig = op(xS, yU, r"$\Sigma_j$")
    arrow(lam["r"], sig["l"], rf"$\leq${K}$\times${d}", off=0.5)
    cat1 = op(xS, yO, r"$\Vert$")
    arrow(sig["b"], cat1["t"], str(d), side="right", off=0.5)
    arrow(oru["r"], cat1["l"], str(Fo), off=0.5)
    rh = box(46.2, yO - 3.6, 8.2, 7.2, r"$\rho$", rf"{d_in_rho}$\to${rho[0].out_features}" + "\nReLU")
    arrow(cat1["r"], rh["l"], str(d_in_rho), off=0.5)

    # ------------------------------------------------------------------ message passing region
    yM = 10.5
    ax.add_patch(FancyBboxPatch((1, 2.5), 73.5, 17.5, boxstyle="round,pad=0,rounding_size=1.0", fc=C_MP_BG,
                                ec="#b4b4b4", lw=0.6, ls=(0, (4, 2)), zorder=0))
    ax.text(1.8, 18.7, "one-hop message passing (removed in the no-MP ablation)", fontsize=fs2,
            color=C_TEXT2, va="center", style="italic")
    nb = box(2.5, yM - 5.0, 16.0, 10.0, r"neighbours $k' \in \mathcal{N}(k)$",
             rf"shared obs., $\leq${M}$\times${lay.local_dim}" + "\n" + rf"stale by $\tau$ = {a.latency_ms:g} ms",
             kind="data")
    enc2 = box(25.5, yM - 3.6, 14.0, 7.2, "DeepSet encoder", "same weights")
    arrow(nb["r"], enc2["l"], rf"$\leq${M}$\times${lay.local_dim}", off=0.5)
    cat2 = op(xJ, yM, r"$\Vert$")
    arrow(enc2["r"], cat2["l"], r"$\tilde h_{k'}$: " + rf"$\leq${M}$\times${d}", off=0.5)
    note(xJ + 1.3, yM - 2.0, rf"$\leq${M}$\times${2 * d}", ha="right", va="top")
    # h_k junction: right to the Q-network, down to the messages
    ax.add_patch(Circle((xJ, yO), 0.45, fc=C_ARROW, ec="none", zorder=4))
    ax.plot([rh["r"][0], xJ], [yO, yO], color=C_ARROW, lw=0.7, zorder=2)
    note(xJ + 0.9, yO + 0.6, r"$h_k$: " + str(d), ha="left", va="bottom")
    arrow((xJ, yO), cat2["t"])
    note(xJ + 0.7, 23.0, r"$h_k$, per $k'$", ha="left")
    psi = box(60.3, yM - 3.6, 7.4, 7.2, r"$\psi$ (per $k'$)",
              rf"{net.msg[0].in_features}$\to${net.msg[0].out_features}" + "\nReLU")
    arrow(cat2["r"], psi["l"])
    note(psi["b"][0], psi["b"][1] - 0.6, f"{fmt_k(p_msg)}", va="top", color=C_MOD_EDGE)
    mx = op(xMax, yM, "max", r=1.9, size=fs - 0.5)
    arrow(psi["r"], mx["l"])
    note(xMax, yM - 2.4, r"over $\mathcal{N}(k)$", va="top")

    # ------------------------------------------------------------------ recurrent Q-network
    cat3 = op(xMax, yO, r"$\Vert$")
    arrow((xJ, yO), cat3["l"])
    arrow(mx["t"], cat3["b"])
    note(xMax + 0.7, 23.0, r"$m_k$: " + str(d), ha="left")
    lin = box(75.6, yO - 3.6, 6.8, 7.2, "Lin", rf"{d_lin_in}$\to${net.q.fc[0].out_features}" + "\nReLU")
    arrow(cat3["r"], lin["l"])
    note((cat3["r"][0] + lin["l"][0]) / 2, yO + 0.5, str(d_lin_in), va="bottom")
    rnn = box(84.6, yO - 3.6, 6.6, 7.2, "LSTM", rf"{net.q.rnn.input_size}$\to${net.q.rnn.hidden_size}")
    arrow(lin["r"], rnn["l"], str(d), off=0.5)
    ax.add_patch(FancyArrowPatch((rnn["t"][0] + 2.0, rnn["t"][1]), (rnn["t"][0] - 2.0, rnn["t"][1]),
                                 connectionstyle="arc3,rad=1.6", arrowstyle="-|>,head_length=3,head_width=1.6",
                                 color=C_ARROW, lw=0.7, zorder=2))
    note(rnn["t"][0], rnn["t"][1] + 4.4, r"$(h, c)_{t-1}$: " + f"{d}+{d}", va="bottom")
    hd = box(93.2, yO - 3.6, 6.6, 7.2, "dueling", f"V {d}$\\to${S}\nA {d}$\\to${S * L_}")
    arrow(rnn["r"], hd["l"], str(d), off=0.5)
    for b, p in ((lin, p_fc), (rnn, p_rnn), (hd, p_head)):
        note(b["b"][0], b["b"][1] - 0.6, f"{fmt_k(p)}", va="top", color=C_MOD_EDGE)

    # ------------------------------------------------------------------ outputs and mixer
    qs = box(76.0, 11.0, 23.8, 7.0, r"$Q_{k,s}(a_s)$: one head per sector",
             rf"{S}$\times${L_} = {S} sectors $\times$ {L_} commands" + "\n(ACTIVE, SM1, SM2, SM3)", kind="data")
    arrow((hd["b"][0], hd["b"][1] - 2.6), (hd["b"][0], qs["t"][1]))
    mix = box(76.0, 1.0, 23.8, 8.0, r"$Q_k = \Sigma_s\, Q_{k,s}$;  VDN: $Q_{\mathrm{tot}} = \Sigma_{k=1}^{n}\, Q_k$",
              "TD loss on the team reward\n" + r"(IQL ablation: TD per $k$ on $Q_k$)", kind="data")
    arrow(qs["b"], mix["t"])

    ax.text(1.0, -0.4, f"Shapes per O-RU and decision step (batch / time omitted); weights shared by all "
            f"$n$ O-RUs; blue numbers: parameter counts, {fmt_k(p_tot)} in total.", fontsize=fs2, color=C_TEXT2, va="top")

    os.makedirs(a.out, exist_ok=True)
    for ext_ in ("pdf", "png"):
        f = os.path.join(a.out, f"{a.name}.{ext_}")
        fig.savefig(f, dpi=a.dpi, bbox_inches="tight", pad_inches=0.03)
        print("saved", f)
    print(f"params: encoder {p_enc}, psi {p_msg}, Lin {p_fc}, LSTM {p_rnn}, heads {p_head}, total {p_tot}")


if __name__ == "__main__":
    main()
