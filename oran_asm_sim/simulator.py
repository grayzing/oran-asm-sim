"""Core system-level simulation engine (no RL dependencies).

Time structure
--------------
* one *decision step* (``env.decision_interval_s``, default 1 s) = the period
  during which the per-sector ASM command is held (Near-RT RIC loop);
* each step is resolved into ``env.n_mini`` scheduling mini-periods (default
  10 x 100 ms). In each mini-period: TVC mobility moves UEs, the large-scale
  channel / association are updated, FTP-3 traffic arrives, one fast-fading
  realisation per (UE, RBG) is drawn, the PF scheduler drains buffers and the
  per-sector energy is integrated with the ASM model.

Per-sector sleep command (action)
---------------------------------
0      : ACTIVE - the sector is on air (idle at signalling load between bursts).
1,2,3  : SMk - the sector is put to sleep in SMk ([USMAN25] Table I / VI; SM4 is
         out of scope). When sector i is commanded into SMk:

             L <- UEs served by i
             for u in L: hand u off to the on-air sector j != i with the best RSRP
             put i into SMk

         The hand-off happens at the start of the decision step; then i takes the
         Table I deactivation time (35.5 us / 0.5 ms / 5 ms) to reach SMk and stays
         there (off air, no SSB, P = P_SMk) while the command holds. A later
         ACTIVE command wakes it with the Table I activation time; during it the
         sector is attachable but cannot transmit. A different SMk' while asleep
         re-enters the new level (deactivation time of SMk').

Cell states (``sim.state``): 0 on, 1 deactivating, 2 asleep (in SM ``sim.sleep_level``),
3 activating. Sectors in 0 and 3 are *on air* (UEs can attach); 1 and 2 are not.

Heterogeneous network (``cfg.hetnet``, on by default)
-----------------------------------------------------
Sector tiers (``dep.sector_tier``): tier 0 is the always-on macro O-RU at the
centre (6 GHz, mu=1, 40 MHz, 49 dBm per sector), tier 1 the mmWave O-RUs around
it (35 GHz, mu=3, 100 MHz, 35 dBm per sector). Tiers sit on separate carriers, so
interference is intra-tier only; each tier has its own PRB grid, slot length,
noise per PRB and power model. Commands for non-controllable sectors (the macro)
are ignored: they are always 0. Cell selection is max RSRP (+ per-tier CRE offset).
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from .channel import LargeScaleChannel, link_rates, mimo_eigs, o2i_loss_db, sample_mimo_channel, db2lin
from .config import SimConfig
from .geometry import build_deployment
from .mobility import TVCMobility
from .power import ASM_TIMING, ORUPowerModel, SectorPowerModel
from .scheduler import pf_schedule
from .traffic import FTP3Traffic

ON, DEACT, SLEEP, ACT = 0, 1, 2, 3
STATE_NAMES = ("on", "deactivating", "asleep", "activating")
SLEEP_LEVELS = (1, 2, 3)                                    # SM1..SM3 (SM4 is out of scope)
T_DEACT = np.array([0.0] + [ASM_TIMING[k][0] for k in SLEEP_LEVELS])   # indexed by command 0..3
T_ACT = np.array([0.0] + [ASM_TIMING[k][2] for k in SLEEP_LEVELS])


class ORANSystemSimulator:
    def __init__(self, cfg: Optional[SimConfig] = None, seed: Optional[int] = None):
        self.cfg = cfg or SimConfig()
        self.tiers = self.cfg.tiers()
        self.dep = build_deployment(self.cfg.geometry, self.cfg.radio, hetnet=self.cfg.hetnet)
        r = self.cfg.radio
        self.S = self.dep.n_sectors
        self.n_tiers = len(self.tiers)
        st = self.sector_tier = np.asarray(self.dep.sector_tier, int)
        self.tier_masks = [st == t for t in range(self.n_tiers)]
        self.controllable = np.array([t.controllable for t in self.tiers])[st]          # [S]
        self.ctrl = np.where(self.controllable)[0]
        self.rsrp_offset = np.array([t.rsrp_offset_db for t in self.tiers])[st]
        e = self.cfg.env
        self.U = int(e.n_ues) if e.n_ues else int(round(e.ues_per_sector * self.S))
        # common RBG axis = the largest tier grid; a smaller grid is padded with 0-PRB RBGs
        self.B = max(t.radio.n_rbg for t in self.tiers)
        prb = np.zeros((self.n_tiers, self.B))
        for i, t in enumerate(self.tiers):
            nb = t.radio.n_rbg
            prb[i, :nb] = t.radio.rbg_size
            prb[i, nb - 1] = t.radio.n_prb - t.radio.rbg_size * (nb - 1)
        self.prb_per_rbg = prb[st]                                                   # [S, B]
        self.rbg_valid = self.prb_per_rbg > 0
        self.overhead = np.array([t.radio.overhead for t in self.tiers])[st]
        self.power = SectorPowerModel([ORUPowerModel(t.power, t.radio) for t in self.tiers], st)
        self.dt_mini = self.cfg.env.decision_interval_s / self.cfg.env.n_mini
        self.slots_per_mini = np.array([self.dt_mini / t.radio.slot_s * t.radio.tdd_dl_fraction
                                        for t in self.tiers])[st]                    # [S]
        self.p_ref_total = float(self.power.p_full.sum()) + self.dep.n_sites * self.cfg.power.site_overhead_w
        # Callables hook(sim, i_mini, acc), run at the end of every scheduling mini-period (also during
        # warm-up). ``acc`` holds the step's running accumulators (energy, served, served_sec, busy, ...)
        # over the (i_mini + 1) * dt_mini seconds elapsed so far. Used e.g. to snapshot observations
        # inside a decision step (observation-sharing latency, see graph_env.py).
        self.mini_hooks = []
        self.reset(seed)

    # ------------------------------------------------------------------ #
    def reset(self, seed: Optional[int] = None, start_hour: Optional[float] = None):
        self.rng = np.random.default_rng(seed)
        e, r = self.cfg.env, self.cfg.radio
        if start_hour is None:
            start_hour = self.rng.uniform(0, 24) if e.random_start else e.start_hour
        self.t = float(start_hour) * 3600.0
        self.mob = TVCMobility(self.cfg.mobility, self.dep, self.U, self.rng, r)
        self.traffic = FTP3Traffic(self.cfg.traffic, self.U, self.rng)
        self.chan = LargeScaleChannel(self.dep, [t.radio for t in self.tiers], self.U, self.rng)
        # O2I penetration is frequency dependent: one draw per tier carrier, shared indoor distance
        o2i = [o2i_loss_db(self.rng, self.U, t.radio.fc_ghz, self.mob.high_loss_bld, return_parts=True)
               for t in self.tiers]
        self.o2i_base_db = np.stack([b for b, _ in o2i], 1)                         # [U, n_tiers]
        self.o2i_din = o2i[0][1]
        self.k_los = db2lin(r.rician_k_los_db)

        U, S = self.U, self.S
        self.backlog = np.zeros(U)
        self.pf_avg = np.full(U, 1e6)
        self.serving = np.full(U, -1)
        self.prev_serving = np.full(U, -1)          # cell before the last HO (ping-pong detection)
        self.t_last_ho = np.full(U, -np.inf)
        self.ue_handovers = np.zeros(U, int)        # cumulative per-UE HO count (reset after warm-up)
        self.state = np.full(S, ON)
        self.last_actions = np.zeros(S, int)        # commands in force (always-on sectors: 0)
        self.timer = np.zeros(S)
        self.sleep_level = np.zeros(S, int)         # SM level being entered / held / left (0 when on)
        self.util = np.zeros(S)
        self.state_age = np.zeros(S)
        self.streams = np.full(S, float(r.max_layers))
        self.mod_bits = np.full(S, 6.0)
        self.wb_sinr_db = np.full(U, -10.0)
        self.G = None
        self.act_last = np.zeros(S)
        self.last = {}
        self.step_count = 0
        if e.warmup_s > 0:
            n = int(round(e.warmup_s / e.decision_interval_s))
            for _ in range(n):
                self.step(np.zeros(S, int))
            self.step_count = 0
            self.ue_handovers[:] = 0
        return self

    # ------------------------------------------------------------------ #
    def period_multiplier(self) -> float:
        return self.cfg.mobility.periods[self.mob.period].traffic_multiplier

    @property
    def on_air(self) -> np.ndarray:
        """[S] sectors UEs can attach to (on, or activating)."""
        return (self.state == ON) | (self.state == ACT)

    def _apply_actions(self, actions):
        a = np.asarray(actions, int).reshape(-1)
        assert a.shape[0] == self.S, f"expected {self.S} actions, got {a.shape[0]}"
        if np.any((a < 0) | (a > len(SLEEP_LEVELS))):
            raise ValueError(f"sleep commands must be 0 (ACTIVE) or 1..3 (SM1..SM3), got {np.unique(a)}")
        a = np.where(self.controllable, a, 0)          # always-on tiers (macro) ignore commands
        self.last_actions = a.copy()
        prev = self.state.copy()
        awake = self.on_air
        asleep = ~awake
        # ACTIVE -> SMk (also aborts a running activation), or SMk -> SMk'
        go = (a > 0) & (awake | (self.sleep_level != a))
        self.timer[go] = T_DEACT[a[go]]
        self.state[go] = DEACT
        self.sleep_level[go] = a[go]
        # SMk -> ACTIVE (an unfinished deactivation is completed first)
        wake = (a == 0) & asleep
        self.timer[wake] = T_ACT[self.sleep_level[wake]] + np.where(self.state[wake] == DEACT,
                                                                     self.timer[wake], 0.0)
        self.state[wake] = ACT
        self.state_age = np.where(self.state != prev, 0.0, self.state_age)

    # ------------------------------------------------------------------ #
    def _selection_metric(self, G, on=None):
        """Cell-selection metric [U,S]: RSRP per RE [dBm] + tier CRE offset for cells that
        are on and above ``rsrp_min_dbm``, -inf otherwise."""
        rsrp = 10 * np.log10(np.maximum(G / 12.0, 1e-30)) + 30
        ok = rsrp >= self.cfg.radio.rsrp_min_dbm
        if on is not None:
            ok &= on[None, :]
        return np.where(ok, rsrp + self.rsrp_offset[None, :], -np.inf)

    def _associate(self, G, acc=None, ues=None):
        """RSRP association with hysteresis. Only the UEs in the mask ``ues`` (default: all)
        are (re-)associated. Returns the number of handovers; if ``acc`` is given, the
        handover breakdown is accumulated into it:

        ho_mobility  serving cell still on, a neighbour is better by > hysteresis (or the
                     serving RSRP fell below ``rsrp_min_dbm``) - A3-style radio-triggered HO
        ho_forced    serving cell was put to sleep (SMk command) - ASM-induced hand-off
        ho_intra / ho_inter   target on the same / a different site
        ho_pingpong  HO back to the previous cell within ``ho_pingpong_window_s``
        rlf          connected UE lost all coverage (no cell above ``rsrp_min_dbm``)
        reconnect    UE in outage re-attached to a cell
        ho_out_sec / ho_in_sec  per-sector source / target counts
        """
        r = self.cfg.radio
        on = self.on_air
        metric = self._selection_metric(G, on)
        ar = np.arange(self.U)
        best = np.argmax(metric, 1)
        best_v = metric[ar, best]
        cur = self.serving
        cur_ok = (cur >= 0) & on[np.maximum(cur, 0)]
        cur_v = np.where(cur_ok, metric[ar, np.maximum(cur, 0)], -np.inf)
        keep = cur_ok & np.isfinite(cur_v) & (best_v < cur_v + r.ho_hysteresis_db)
        new = np.where(keep, cur, best)
        new = np.where(np.isfinite(metric[ar, new]), new, -1)
        if ues is not None:
            new = np.where(ues, new, cur)
        is_ho = (cur >= 0) & (new >= 0) & (new != cur)
        ho = int(is_ho.sum())
        if ho:
            src, dst = cur[is_ho], new[is_ho]
            pp = (dst == self.prev_serving[is_ho]) & \
                 (self.t - self.t_last_ho[is_ho] <= r.ho_pingpong_window_s)
            self.prev_serving[is_ho] = src
            self.t_last_ho[is_ho] = self.t
            self.ue_handovers[is_ho] += 1
        if acc is not None:
            acc["ho"] += ho
            if ho:
                forced = ~cur_ok[is_ho]
                site = self.dep.sector_site
                intra = site[src] == site[dst]
                acc["ho_forced"] += int(forced.sum())
                acc["ho_mobility"] += int((~forced).sum())
                acc["ho_intra"] += int(intra.sum())
                acc["ho_inter"] += int((~intra).sum())
                acc["ho_pingpong"] += int(pp.sum())
                acc["ho_out_sec"] += np.bincount(src, minlength=self.S)
                acc["ho_in_sec"] += np.bincount(dst, minlength=self.S)
            acc["rlf"] += int(np.sum((cur >= 0) & (new < 0)))
            acc["reconnect"] += int(np.sum((cur < 0) & (new >= 0)))
        self.serving = new
        return ho

    def _sleep_handoff(self, acc):
        """Hand off every UE of a sector that was just put to sleep to the on-air sector
        j != i with the best RSRP (the cell-selection metric, incl. the tier CRE offset).
        UEs with no on-air sector above ``rsrp_min_dbm`` lose their connection (RLF)."""
        if self.G is None:
            return 0
        cur = self.serving
        orphan = (cur >= 0) & ~self.on_air[np.maximum(cur, 0)]
        if not orphan.any():
            return 0
        return self._associate(self.G, acc, ues=orphan)

    # ------------------------------------------------------------------ #
    def step(self, actions) -> Dict[str, np.ndarray]:
        cfg, r, pw = self.cfg, self.cfg.radio, self.power
        S, U, B, dt = self.S, self.U, self.B, self.dt_mini
        P_idle = pw.p_idle                                          # [S]
        mix = cfg.power.transition_mix
        P_sm = np.stack([P_idle] + [pw.sleep_power[k] for k in SLEEP_LEVELS], 1)   # [S, 4]
        P_tr = mix * P_idle[:, None] + (1 - mix) * P_sm             # transition power per level
        ar_s = np.arange(S)

        acc = dict(energy=np.zeros(S), served=np.zeros(U), offered=np.zeros(U), dropped=0.0,
                   outage=0.0, qos=0.0, ho=0, busy=np.zeros(S), sleep_t=np.zeros(S),
                   occ=np.zeros((S, 6)), served_sec=np.zeros(S), blocked=0.0,
                   ho_mobility=0, ho_forced=0, ho_intra=0, ho_inter=0, ho_pingpong=0, rlf=0,
                   reconnect=0, ho_out_sec=np.zeros(S, int), ho_in_sec=np.zeros(S, int))
        # sleep commands: sectors put to sleep hand their UEs off first, then deactivate
        self._apply_actions(actions)
        self._sleep_handoff(acc)
        demand_mask = np.zeros(U, bool)

        ls_every = max(1, cfg.env.n_mini // max(1, cfg.env.ls_updates_per_step))
        for i_mini in range(cfg.env.n_mini):
            # ---------------- mobility + large-scale channel + association
            xy = self.mob.step(self.t, dt)
            geo_bld = self.dep.buildings is not None and r.los_model == "geometry"
            if geo_bld:   # indoor <=> inside an imported footprint; d_in = distance to facade
                indoor = self.dep.buildings.is_indoor(xy)
                d_in = np.minimum(self.dep.buildings.indoor_distance(xy), 30.0)
            else:
                indoor = self.mob.indoor
                d_in = self.o2i_din
            if i_mini % ls_every == 0 or self.G is None:
                o2i = self.o2i_base_db + 0.5 * d_in[:, None]                         # [U, n_tiers]
                extra = (np.where(indoor[:, None], o2i, 0.0)
                         + np.where(self.mob.in_car & ~indoor, self.mob.car_loss_db, 0.0)[:, None])
                self.G = self.chan.update(xy, extra)
                self._indoor = indoor
            G, indoor = self.G, self._indoor
            self._associate(G, acc)
            serv = self.serving
            cov = serv >= 0

            # ---------------- traffic
            n_files, bits = self.traffic.arrivals(self.t, dt, self.period_multiplier())
            acc["offered"] += bits
            acc["blocked"] += bits[~cov].sum()          # no connection -> session blocked
            n_files = np.where(cov, n_files, 0)
            self.backlog += np.where(cov, bits, 0.0)
            demand_mask |= self.backlog > 0

            # ---------------- interference (load-coupled, per-RBG activity)
            on = self.on_air
            act = np.where(on, np.maximum(self.util, cfg.power.signalling_load), 0.0)
            self.act_last = act
            mask = ((self.rng.random((S, B)) < act[:, None]) & self.rbg_valid).astype(float)
            sidx = np.maximum(serv, 0)
            s_tier = self.sector_tier[sidx]
            # interference only from sectors on the serving carrier (tiers use separate spectrum)
            Iub = np.zeros((U, B))
            fad = self.rng.exponential(1.0, (U, S, B)) if r.interference_fading else None
            for t, mt in enumerate(self.tier_masks):
                ut = s_tier == t
                if not ut.any():
                    continue
                if fad is not None:
                    Iub[ut] = np.einsum("us,sb,usb->ub", G[np.ix_(ut, mt)], mask[mt], fad[np.ix_(ut, mt)])
                else:
                    Iub[ut] = G[np.ix_(ut, mt)] @ mask[mt]
            g_srv = G[np.arange(U), sidx]
            own = g_srv[:, None] * mask[sidx]
            I = np.maximum(Iub - own, 0.0) + self.chan.noise_prb_w[sidx][:, None]
            valid = self.rbg_valid[sidx]
            rho = np.where(cov[:, None] & valid, g_srv[:, None] / I, 0.0)

            # ---------------- 2x2 SU-MIMO link abstraction (only for backlogged, covered UEs)
            self.wb_sinr_db = 10 * np.log10(np.maximum(rho.sum(1) / valid.sum(1), 1e-12))
            idx = np.where(cov & (self.backlog > 0))[0]
            rates = np.zeros((idx.size, B))
            rank = np.zeros(idx.size)
            mod = np.zeros((idx.size, B))
            if idx.size:
                k_lin = np.where(self.chan.los_sector[idx, sidx[idx]] & ~indoor[idx], self.k_los, 0.0)
                H = sample_mimo_channel(self.rng, idx.size, B, r.n_rx_ue, r.n_tx_ports, k_lin)
                si = sidx[idx]
                bits_slot, rank, mod = link_rates(rho[idx], mimo_eigs(H), r, self.prb_per_rbg[si],
                                                  overhead=self.overhead[si])
                rates = bits_slot * self.slots_per_mini[si][:, None]

            # ---------------- available service time (an activating sector serves once awake)
            frac = np.clip(self.timer / dt, 0.0, 1.0)              # transition share of this mini-period
            waking = self.state == ACT
            t_avail = np.where(on, np.where(waking, 1.0 - frac, 1.0), 0.0)

            # ---------------- PF scheduling
            served = np.zeros(U)
            busy = np.zeros(S)
            if idx.size:
                srv_i, busy, share = pf_schedule(serv[idx], rates, self.backlog[idx],
                                                 self.pf_avg[idx], t_avail, S, self.rng,
                                                 mini_s=dt, n_virtual=cfg.env.pf_virtual_slots)
                served[idx] = srv_i
                w = np.maximum(srv_i, 1e-9)
                num = np.bincount(serv[idx], weights=w, minlength=S)
                self.streams = np.where(num > 1e-6, np.bincount(serv[idx], weights=w * rank, minlength=S)
                                        / np.maximum(num, 1e-9), self.streams)
                vi = valid[idx]
                mod_u = (mod * vi).sum(1) / vi.sum(1)
                self.mod_bits = np.where(num > 1e-6, np.bincount(serv[idx], weights=w * mod_u, minlength=S)
                                         / np.maximum(num, 1e-9), self.mod_bits)
            busy = np.where(on, np.minimum(busy, t_avail), 0.0)
            self.backlog -= served
            beta = 1 - np.exp(-dt / 0.1)
            self.pf_avg = (1 - beta) * self.pf_avg + beta * served / dt
            over = np.maximum(self.backlog - cfg.traffic.max_buffer_bits, 0)
            acc["dropped"] += over.sum()
            self.backlog -= over
            acc["served"] += served
            acc["served_sec"] += np.bincount(serv[cov], weights=served[cov], minlength=S)

            # ---------------- energy integration (ON / DEACT -> SLEEP / SLEEP / ACT -> ON)
            idle = np.where(on, np.maximum(t_avail - busy, 0.0), 0.0)   # fraction of dt
            p_busy = pw.active(np.ones(S), self.streams, self.mod_bits)
            lvl = self.sleep_level
            P_tr_l, P_sm_l = P_tr[ar_s, lvl], P_sm[ar_s, lvl]
            e_on = dt * (busy * p_busy + idle * P_idle)
            e_deact = dt * (frac * P_tr_l + (1 - frac) * P_sm_l)
            e_act = e_on + dt * frac * P_tr_l
            st = self.state
            energy = np.select([st == ON, st == DEACT, st == SLEEP, st == ACT],
                               [e_on, e_deact, dt * P_sm_l, e_act])
            sleep_t = np.select([st == DEACT, st == SLEEP], [(1 - frac) * dt, np.full(S, dt)], 0.0)
            acc["energy"] += energy
            acc["busy"] += busy * dt
            acc["sleep_t"] += sleep_t
            occ_col = np.select([st == ON, st == DEACT, st == SLEEP], [0, 1, 1 + lvl], 5)
            acc["occ"] += np.eye(6)[occ_col] * dt     # on, deact, SM1, SM2, SM3, act

            in_tr = (st == DEACT) | (st == ACT)
            self.timer = np.where(in_tr, self.timer - dt, self.timer)
            done = in_tr & (self.timer <= 1e-9)
            self.state = np.where(done & (st == DEACT), SLEEP, st)
            self.state = np.where(done & (st == ACT), ON, self.state)
            self.sleep_level = np.where(self.state == ON, 0, self.sleep_level)
            self.state_age += dt

            self.util = busy

            # ---------------- QoS bookkeeping
            q_delay = np.where(self.backlog > 0, self.backlog / np.maximum(self.pf_avg, 1e3), 0.0)
            viol = cov & (self.backlog > 0) & (q_delay > cfg.traffic.delay_budget_s)
            acc["qos"] += viol.mean()
            acc["outage"] += (~cov).mean()
            self.t += dt
            for hook in self.mini_hooks:
                hook(self, i_mini, acc)

        n = cfg.env.n_mini
        T = cfg.env.decision_interval_s
        p_sector = acc["energy"] / T
        p_total = p_sector.sum() + self.dep.n_sites * cfg.power.site_overhead_w
        tput = acc["served"] / T
        dem = demand_mask & (self.serving >= 0)
        n_ue_sector = np.bincount(self.serving[self.serving >= 0], minlength=S)
        st, nt = self.sector_tier, self.n_tiers
        out = dict(
            time_s=self.t, hour=(self.t / 3600) % 24, period=self.mob.period,
            power_sector_w=p_sector, power_total_w=p_total, energy_j=p_total * T,
            power_ref_w=self.p_ref_total, power_norm=p_total / self.p_ref_total,
            offered_bps=acc["offered"].sum() / T, served_bps=tput.sum(),
            served_sector_bps=acc["served_sec"] / T,
            ue_offered_bps=acc["offered"] / T, ue_served_bps=tput,
            dropped_bits=acc["dropped"], drop_frac=acc["dropped"] / max(acc["offered"].sum(), 1.0),
            blocked_frac=acc["blocked"] / max(acc["offered"].sum(), 1.0),
            outage_frac=acc["outage"] / n, qos_violation_frac=acc["qos"] / n, handovers=acc["ho"],
            ho_mobility=acc["ho_mobility"], ho_forced=acc["ho_forced"],
            ho_intra_site=acc["ho_intra"], ho_inter_site=acc["ho_inter"],
            ho_pingpong=acc["ho_pingpong"], ho_pingpong_frac=acc["ho_pingpong"] / max(acc["ho"], 1),
            rlf=acc["rlf"], reconnects=acc["reconnect"],
            ho_rate_per_ue_s=acc["ho"] / (U * T),
            ho_out_sector=acc["ho_out_sec"], ho_in_sector=acc["ho_in_sec"],
            ue_tput_mean_bps=float(tput[dem].mean()) if dem.any() else 0.0,
            ue_tput_p5_bps=float(np.percentile(tput[dem], 5)) if dem.any() else 0.0,
            util_sector=acc["busy"] / T, sleep_frac_sector=acc["sleep_t"] / T,
            occupancy_sector=acc["occ"] / T,             # cols: on, deact, SM1, SM2, SM3, act
            # share of the controllable sectors' time spent asleep (SM1..SM3, excl. transitions)
            sleep_frac=float(acc["sleep_t"][self.controllable].sum() / max(self.controllable.sum() * T, 1e-9)),
            backlog_bits=self.backlog.sum(),
            n_ue_sector=n_ue_sector,
            state_sector=self.state.copy(),
            # per tier (HetNet: 0 = macro, 1 = mmWave)
            power_tier_w=np.bincount(st, weights=p_sector, minlength=nt),
            power_fixed_w=float(p_sector[~self.controllable].sum()),   # always-on (macro) sectors
            power_ctrl_w=float(p_sector[self.controllable].sum()),     # controllable (mmWave) sectors
            served_tier_bps=np.bincount(st, weights=acc["served_sec"] / T, minlength=nt),
            n_ue_tier=np.bincount(st, weights=n_ue_sector, minlength=nt),
        )
        self.last = out
        self.step_count += 1
        return out

    # ------------------------------------------------------------------ #
    def sector_offered_bps(self) -> np.ndarray:
        cov = self.serving >= 0
        lam = self.traffic.mean_offered_bps(self.t, self.period_multiplier())
        return np.bincount(self.serving[cov], weights=lam[cov], minlength=self.S)

    def sector_backlog(self) -> np.ndarray:
        cov = self.serving >= 0
        return np.bincount(self.serving[cov], weights=self.backlog[cov], minlength=self.S)

    def sector_mean_sinr_db(self) -> np.ndarray:
        cov = self.serving >= 0
        num = np.bincount(self.serving[cov], weights=self.wb_sinr_db[cov], minlength=self.S)
        cnt = np.bincount(self.serving[cov], minlength=self.S)
        return np.where(cnt > 0, num / np.maximum(cnt, 1), 0.0)

    def sinr_toward(self, ue_idx: np.ndarray, sec_idx: np.ndarray) -> np.ndarray:
        """Wideband SINR [dB] UE u would get from sector s under the current interference
        (for an un-served pair: as if s were on and serving u)."""
        if self.G is None:
            return np.full(len(ue_idx), -10.0)
        g = self.G[ue_idx, sec_idx]
        same = self.sector_tier[None, :] == self.sector_tier[sec_idx][:, None]      # co-channel sectors
        itot = (self.G[ue_idx] * same) @ self.act_last
        i = np.maximum(itot - g * self.act_last[sec_idx], 0.0) + self.chan.noise_prb_w[sec_idx]
        return 10 * np.log10(np.maximum(g / i, 1e-12))

    def best_sector_if_all_on(self) -> np.ndarray:
        """Sector each UE would pick if every cell were on (for coverage-aware policies)."""
        if self.G is None:
            return np.zeros(self.U, int)
        m = self._selection_metric(self.G)
        return np.where(np.isfinite(m).any(1), np.argmax(m, 1), np.argmax(self.G, 1))
