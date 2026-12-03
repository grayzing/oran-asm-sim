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

RAN slicing (``cfg.slicing``, off by default)
--------------------------------------------
UEs belong to eMBB / URLLC / mMTC (``sim.ue_slice``; all eMBB when slicing is off). Every sector
reserves a static share of its PRBs to each slice (:mod:`oran_asm_sim.slicing`); the PF scheduler
runs independently per (sector, slice) on that slice's PRBs only. The slices of a sector transmit
concurrently, so the sector is on air for the longest slice busy time, at a PRB load equal to the
summed shares of the slices still transmitting. URLLC packets are queued per UE (FIFO) and their
delivery latency is measured; mMTC reports the number of connected (attached) devices.
"""
from __future__ import annotations

from time import perf_counter
from typing import Dict, Optional

import numpy as np

from .channel import LargeScaleChannel, link_rates, mimo_eigs, o2i_loss_db, sample_mimo_channel, db2lin
from .config import SLICE_NAMES, SimConfig
from .geometry import build_deployment
from .mobility import TVCMobility
from .power import ASM_TIMING, ORUPowerModel, SectorPowerModel
from .scheduler import pf_schedule
from .slicing import (PacketFIFO, ServiceCurve, assign_slices, prb_counts, slice_rbg_prbs, slice_stats,
                      sliced_busy_energy)
from .traffic import EMBB, MMTC, URLLC, FTP3Traffic

ON, DEACT, SLEEP, ACT = 0, 1, 2, 3
STATE_NAMES = ("on", "deactivating", "asleep", "activating")
SLEEP_LEVELS = (1, 2, 3)                                    # SM1..SM3 (SM4 is out of scope)
T_DEACT = np.array([0.0] + [ASM_TIMING[k][0] for k in SLEEP_LEVELS])   # indexed by command 0..3
T_ACT = np.array([0.0] + [ASM_TIMING[k][2] for k in SLEEP_LEVELS])


class _NullClock:
    """No-op stage clock (default): ``step()`` calls ``lap`` at every stage boundary."""
    __slots__ = ()

    def lap(self, name):
        pass


class StageClock:
    """Accumulates wall time per simulator stage. Enable with ``sim.stage_times = {}``;
    ``step()`` then adds the seconds spent in each stage to that dict (see tools/bench)."""
    __slots__ = ("acc", "t")

    def __init__(self, acc):
        self.acc, self.t = acc, perf_counter()

    def lap(self, name):
        t = perf_counter()
        self.acc[name] = self.acc.get(name, 0.0) + (t - self.t)
        self.t = t


_NULL_CLOCK = _NullClock()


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
        self._setup_slicing()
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
        # Optional per-stage wall-time accumulator {stage: seconds} (None = off, zero overhead)
        self.stage_times = None
        self.reset(seed)

    def _setup_slicing(self):
        """Static per-tier PRB partition and per-UE slice membership."""
        sl, st = self.cfg.slicing, self.sector_tier
        self.K = len(SLICE_NAMES)
        self.slice_names = SLICE_NAMES
        self.slicing_enabled = bool(sl.enabled)
        prb_share, ue_share = sl.resolved_prb_share(), sl.resolved_ue_share()
        self.slice_prbs = np.stack([prb_counts(t.radio.n_prb, prb_share) for t in self.tiers])      # [tiers, K]
        rbg = np.stack([slice_rbg_prbs(t.radio.n_prb, t.radio.rbg_size, self.B, c)
                        for t, c in zip(self.tiers, self.slice_prbs)])                              # [tiers, K, B]
        tot = rbg.sum(1, keepdims=True)
        self.slice_rbg_frac = np.where(tot > 0, rbg / np.maximum(tot, 1), 0.0)[st]                  # [S, K, B]
        n_prb = np.array([t.radio.n_prb for t in self.tiers])
        self.slice_w = (self.slice_prbs / n_prb[:, None])[st]                                       # [S, K]
        self.ue_slice = assign_slices(self.U, ue_share)
        for k, name in enumerate(SLICE_NAMES):
            if (self.ue_slice == k).any():
                for t, tier in enumerate(self.tiers):
                    if self.slice_prbs[t, k] == 0:
                        raise ValueError(
                            f"slice {name} has UEs but gets 0 of the {tier.radio.n_prb} PRBs of tier "
                            f"{tier.name!r} (prb_share {prb_share[k]:g}); raise its prb_share or set its "
                            f"ue_share to 0")
        self.urllc_idx = np.where(self.ue_slice == URLLC)[0]
        self.mmtc_mask = self.ue_slice == MMTC
        self.embb_mask = self.ue_slice == EMBB
        self.slot_s_sector = np.array([t.radio.slot_s for t in self.tiers])[st]
        self.delay_budget_ue = np.where(self.mmtc_mask, sl.mmtc_delay_budget_s, self.cfg.traffic.delay_budget_s)

    # ------------------------------------------------------------------ #
    def reset(self, seed: Optional[int] = None, start_hour: Optional[float] = None):
        self.rng = np.random.default_rng(seed)
        e, r = self.cfg.env, self.cfg.radio
        if start_hour is None:
            start_hour = self.rng.uniform(0, 24) if e.random_start else e.start_hour
        self.t = float(start_hour) * 3600.0
        sl = self.cfg.slicing
        self.mob = TVCMobility(self.cfg.mobility, self.dep, self.U, self.rng, r, t_s=self.t,
                               static=self.mmtc_mask & sl.mmtc_static)
        self.traffic = FTP3Traffic(self.cfg.traffic, self.U, self.rng, self.ue_slice, sl)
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
        self.util = np.zeros(S)                     # PRB utilisation of the last mini-period
        self.util_slice = np.zeros((S, self.K))     # busy share of each slice's PRBs
        self.fifo = PacketFIFO(self.urllc_idx.size, self.cfg.slicing.urllc_max_queue_pkts,
                               self.cfg.slicing.urllc_packet_bits)
        self.state_age = np.zeros(S)
        self.streams = np.full(S, float(r.max_layers))
        self.mod_bits = np.full(S, 6.0)
        self.wb_sinr_db = np.full(U, -10.0)
        self.G = None
        self._rsrp_cache = None                     # (G, rsrp + CRE offset, rsrp >= rsrp_min)
        self._metric_cache = None                   # (G, on_air, selection metric)
        self._assoc_last = (None, None)             # (metric, serving) after the last full association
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
    def _rsrp_terms(self, G):
        """(RSRP + CRE offset, RSRP >= rsrp_min) for G; cached while ``self.G`` is unchanged
        (G only changes on a large-scale update, i.e. once per step by default)."""
        c = self._rsrp_cache
        if c is not None and c[0] is G:
            return c[1], c[2]
        rsrp = 10 * np.log10(np.maximum(G / 12.0, 1e-30)) + 30
        terms = (rsrp + self.rsrp_offset[None, :], rsrp >= self.cfg.radio.rsrp_min_dbm)
        if G is self.G:
            self._rsrp_cache = (G, *terms)
        return terms

    def _selection_metric(self, G, on=None):
        """Cell-selection metric [U,S]: RSRP per RE [dBm] + tier CRE offset for cells that
        are on and above ``rsrp_min_dbm``, -inf otherwise."""
        val, ok = self._rsrp_terms(G)
        if on is not None:
            ok = ok & on[None, :]
        return np.where(ok, val, -np.inf)

    def _assoc_metric(self, G, on):
        """``_selection_metric(G, on)``, memoised on (G, on-air set). Shared: do not modify."""
        c = self._metric_cache
        if c is not None and c[0] is G and np.array_equal(c[1], on):
            return c[2]
        m = self._selection_metric(G, on)
        if G is self.G:
            self._metric_cache = (G, on.copy(), m)
        return m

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
        metric = self._assoc_metric(G, on)
        if ues is None and metric is self._assoc_last[0] and self.serving is self._assoc_last[1]:
            # Same metric and nobody moved since the last full association: it is idempotent
            # (every UE sits on its argmax or a kept cell within hysteresis), so no HO/RLF events.
            return 0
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
        self._assoc_last = (metric, new) if ues is None and r.ho_hysteresis_db >= 0 else (None, None)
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
        zero_s, zero_si, one_si, five_si = np.zeros(S), np.zeros(S, int), np.ones(S, int), np.full(S, 5)
        clk = _NULL_CLOCK if self.stage_times is None else StageClock(self.stage_times)

        acc = dict(energy=np.zeros(S), served=np.zeros(U), offered=np.zeros(U), dropped=0.0,
                   outage=0.0, qos=0.0, ho=0, busy=np.zeros(S), sleep_t=np.zeros(S),
                   occ=np.zeros((S, 6)), served_sec=np.zeros(S), blocked=0.0,
                   ho_mobility=0, ho_forced=0, ho_intra=0, ho_inter=0, ho_pingpong=0, rlf=0,
                   reconnect=0, ho_out_sec=np.zeros(S, int), ho_in_sec=np.zeros(S, int),
                   dropped_ue=np.zeros(U), blocked_ue=np.zeros(U), busy_slice=np.zeros((S, self.K)),
                   qos_slice=np.zeros(self.K), urllc_lat=[], mmtc_conn=0.0)
        K, ui = self.K, self.urllc_idx
        # sleep commands: sectors put to sleep hand their UEs off first, then deactivate
        self._apply_actions(actions)
        self._sleep_handoff(acc)
        demand_mask = np.zeros(U, bool)
        clk.lap("actions")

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
            clk.lap("mobility")
            if i_mini % ls_every == 0 or self.G is None:
                o2i = self.o2i_base_db + 0.5 * d_in[:, None]                         # [U, n_tiers]
                extra = (np.where(indoor[:, None], o2i, 0.0)
                         + np.where(self.mob.in_car & ~indoor, self.mob.car_loss_db, 0.0)[:, None])
                self.G = self.chan.update(xy, extra)
                self._indoor = indoor
            G, indoor = self.G, self._indoor
            clk.lap("large_scale")
            self._associate(G, acc)
            serv = self.serving
            cov = serv >= 0
            clk.lap("association")

            # ---------------- traffic
            n_files, bits = self.traffic.arrivals(self.t, dt, self.period_multiplier())
            acc["offered"] += bits
            acc["blocked"] += bits[~cov].sum()          # no connection -> session blocked
            acc["blocked_ue"] += np.where(cov, 0.0, bits)
            n_files = np.where(cov, n_files, 0)
            add = np.where(cov, bits, 0.0)
            if ui.size:                                 # URLLC: per-packet FIFO, tail drop when full
                k_in = n_files[ui]
                ok = self.fifo.push(k_in, self.t)
                lost = (k_in - ok) * self.fifo.L
                add[ui] = ok * self.fifo.L
                acc["dropped"] += lost.sum()
                acc["dropped_ue"][ui] += lost
            self.backlog += add
            demand_mask |= self.backlog > 0
            clk.lap("traffic")

            # ---------------- interference (load-coupled, per-RBG activity)
            on = self.on_air
            act_k = np.maximum(self.util_slice, cfg.power.signalling_load)          # [S, K]
            # an RBG shared by slices is active with the PRB-weighted activity of its slices
            act_rbg = np.where(on[:, None], (self.slice_rbg_frac * act_k[:, :, None]).sum(1), 0.0)
            self.act_last = np.where(on, (self.slice_w * act_k).sum(1), 0.0)
            mask = ((self.rng.random((S, B)) < act_rbg) & self.rbg_valid).astype(float)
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
            clk.lap("interference")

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
                rates = rates * self.slice_rbg_frac[si, self.ue_slice[idx]]          # own slice's PRBs only

            # ---------------- available service time (an activating sector serves once awake)
            frac = np.clip(self.timer / dt, 0.0, 1.0)              # transition share of this mini-period
            waking = self.state == ACT
            t_avail = np.where(on, np.where(waking, 1.0 - frac, 1.0), 0.0)
            clk.lap("fading_link")

            # ---------------- PF scheduling
            # ---------------- PF scheduling, independently per (sector, slice) = virtual sector s*K+k
            served = np.zeros(U)
            busy_v = np.zeros(S * K)
            trace = [] if ui.size else None
            if idx.size:
                serv_v = serv[idx] * K + self.ue_slice[idx]
                vs, serv_c = np.unique(serv_v, return_inverse=True)      # only the populated virtual sectors
                srv_i, busy_c, share = pf_schedule(serv_c, rates, self.backlog[idx], self.pf_avg[idx],
                                                   t_avail[vs // K], vs.size, self.rng, mini_s=dt,
                                                   n_virtual=cfg.env.pf_virtual_slots, trace=trace)
                busy_v[vs] = busy_c
                serv_v = serv_c                         # ServiceCurve indexes the trace by compact id
                served[idx] = srv_i
                w = np.maximum(srv_i, 1e-9)
                num = np.bincount(serv[idx], weights=w, minlength=S)
                self.streams = np.where(num > 1e-6, np.bincount(serv[idx], weights=w * rank, minlength=S)
                                        / np.maximum(num, 1e-9), self.streams)
                vi = valid[idx]
                mod_u = (mod * vi).sum(1) / vi.sum(1)
                self.mod_bits = np.where(num > 1e-6, np.bincount(serv[idx], weights=w * mod_u, minlength=S)
                                         / np.maximum(num, 1e-9), self.mod_bits)
            b_sl = np.where(on[:, None], np.minimum(busy_v.reshape(S, K), t_avail[:, None]), 0.0)   # [S, K]
            util = (self.slice_w * b_sl).sum(1)                                     # PRB utilisation
            self.backlog -= served
            if ui.size:                                 # URLLC packet delivery times -> latency
                if idx.size:
                    row_of = np.full(U, -1)
                    row_of[idx] = np.arange(idx.size)
                    curve = ServiceCurve(trace, serv_v)
                else:
                    row_of, curve = None, None
                t0 = self.t

                def done_time(rows, amount):
                    u = ui[rows]
                    sec = serv[u]
                    # an activating sector serves after its transition: service starts at (1 - t_avail) dt
                    return t0 + (1.0 - t_avail[sec] + curve.time_of(row_of[u], amount)) * dt

                rows, lat = self.fifo.serve(served[ui], done_time)
                if rows.size:   # at least one slot (TTI) on the serving carrier
                    lat = np.maximum(lat, self.slot_s_sector[serv[ui[rows]]])
                acc["urllc_lat"].append(lat)
                self.backlog[ui] = self.fifo.backlog_bits()     # FIFO is the reference (no fp drift)
            beta = 1 - np.exp(-dt / 0.1)
            self.pf_avg = (1 - beta) * self.pf_avg + beta * served / dt
            over = np.maximum(self.backlog - cfg.traffic.max_buffer_bits, 0)
            over[ui] = 0.0                              # URLLC: bounded by its packet queue
            acc["dropped"] += over.sum()
            acc["dropped_ue"] += over
            self.backlog -= over
            acc["served"] += served
            acc["served_sec"] += np.bincount(serv[cov], weights=served[cov], minlength=S)
            clk.lap("scheduling")

            # ---------------- energy integration (ON / DEACT -> SLEEP / SLEEP / ACT -> ON)
            # slices transmit concurrently: load = shares of the slices still busy (1 without slicing)
            sig = cfg.power.signalling_load
            e_busy, tx = sliced_busy_energy(
                b_sl, self.slice_w, lambda ld: pw.active(np.maximum(ld, sig), self.streams, self.mod_bits))
            idle = np.where(on, np.maximum(t_avail - tx, 0.0), 0.0)     # fraction of dt
            lvl = self.sleep_level
            P_tr_l, P_sm_l = P_tr[ar_s, lvl], P_sm[ar_s, lvl]
            e_on = dt * (e_busy + idle * P_idle)
            e_deact = dt * (frac * P_tr_l + (1 - frac) * P_sm_l)
            e_act = e_on + dt * frac * P_tr_l
            st = self.state
            # st is one of ON=0, DEACT=1, SLEEP=2, ACT=3: pick per state
            energy = np.choose(st, [e_on, e_deact, dt * P_sm_l, e_act])
            sleep_t = np.choose(st, [zero_s, (1 - frac) * dt, np.full(S, dt), zero_s])
            acc["energy"] += energy
            acc["busy"] += util * dt
            acc["busy_slice"] += b_sl * dt
            acc["sleep_t"] += sleep_t
            occ_col = np.choose(st, [zero_si, one_si, 1 + lvl, five_si])
            acc["occ"][ar_s, occ_col] += dt           # cols: on, deact, SM1, SM2, SM3, act

            in_tr = (st == DEACT) | (st == ACT)
            self.timer = np.where(in_tr, self.timer - dt, self.timer)
            done = in_tr & (self.timer <= 1e-9)
            self.state = np.where(done & (st == DEACT), SLEEP, st)
            self.state = np.where(done & (st == ACT), ON, self.state)
            self.sleep_level = np.where(self.state == ON, 0, self.sleep_level)
            self.state_age += dt

            self.util = util
            self.util_slice = b_sl

            # ---------------- QoS bookkeeping
            q_delay = np.where(self.backlog > 0, self.backlog / np.maximum(self.pf_avg, 1e3), 0.0)
            viol = cov & (self.backlog > 0) & (q_delay > self.delay_budget_ue)
            if ui.size:                                 # URLLC: head-of-line packet older than its budget
                viol[ui] = cov[ui] & (self.fifo.hol_age(self.t + dt) > cfg.slicing.urllc_latency_budget_s)
            acc["qos"] += viol.mean()
            n_sl = np.bincount(self.ue_slice, minlength=K)
            acc["qos_slice"] += np.bincount(self.ue_slice, weights=viol, minlength=K) / np.maximum(n_sl, 1)
            acc["mmtc_conn"] += float(cov[self.mmtc_mask].sum())
            acc["outage"] += (~cov).mean()
            self.t += dt
            for hook in self.mini_hooks:
                hook(self, i_mini, acc)
            clk.lap("energy_qos")

        n = cfg.env.n_mini
        T = cfg.env.decision_interval_s
        p_sector = acc["energy"] / T
        p_total = p_sector.sum() + self.dep.n_sites * cfg.power.site_overhead_w
        tput = acc["served"] / T
        dem = demand_mask & (self.serving >= 0) & self.embb_mask              # eMBB user throughput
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
        out.update(self._slice_kpis(acc, T, n))
        self.last = out
        self.step_count += 1
        clk.lap("kpis")
        return out

    def _slice_kpis(self, acc, T, n) -> Dict:
        """Per-slice KPIs of the step (arrays in slice order eMBB, URLLC, mMTC)."""
        sl, K, S = self.cfg.slicing, self.K, self.S
        ue_sl = self.ue_slice
        by = lambda x: np.bincount(ue_sl, weights=x, minlength=K)       # noqa: E731
        off = by(acc["offered"])
        att = self.serving >= 0
        lat = np.concatenate(acc["urllc_lat"]) if acc["urllc_lat"] else np.zeros(0)
        ls = slice_stats(lat, sl.urllc_latency_budget_s)
        hol = self.fifo.hol_age(self.t)
        n_mmtc = int(self.mmtc_mask.sum())
        conn = int((att & self.mmtc_mask).sum())
        area_km2 = float(np.prod(self.dep.area_size)) / 1e6
        n_ue_ss = np.zeros((S, K), int)
        np.add.at(n_ue_ss, (self.serving[att], ue_sl[att]), 1)
        return dict(
            slicing_enabled=self.slicing_enabled,
            n_ue_slice=np.bincount(ue_sl, minlength=K),
            n_ue_slice_sector=n_ue_ss,                                     # attached UEs [S, K]
            offered_slice_bps=off / T, served_slice_bps=by(acc["served"]) / T,
            drop_frac_slice=by(acc["dropped_ue"]) / np.maximum(off, 1.0),
            blocked_frac_slice=by(acc["blocked_ue"]) / np.maximum(off, 1.0),
            qos_violation_frac_slice=acc["qos_slice"] / n,
            util_slice_sector=acc["busy_slice"] / T,                       # busy share of each slice's PRBs
            # URLLC: latency of the packets delivered in this step (NaN if none was delivered)
            urllc_latency_mean_s=ls["mean"], urllc_latency_p50_s=ls["p50"], urllc_latency_p99_s=ls["p99"],
            urllc_latency_max_s=ls["max"], urllc_latency_viol_frac=ls["viol"], urllc_pkts_delivered=ls["n"],
            urllc_latency_samples_s=lat,
            urllc_queued_pkts=int(self.fifo.cnt.sum()),
            urllc_hol_delay_max_s=float(hol.max()) if hol.size else 0.0,
            # mMTC: devices attached to a cell (RSRP >= rsrp_min on an on-air sector)
            mmtc_devices=n_mmtc, mmtc_connected=conn, mmtc_connected_mean=acc["mmtc_conn"] / n,
            mmtc_connected_frac=conn / n_mmtc if n_mmtc else float("nan"),
            mmtc_connected_per_km2=conn / area_km2,
        )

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
