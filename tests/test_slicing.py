"""RAN slicing: config, static PRB partition, sliced scheduling / energy, URLLC latency, mMTC connections."""
import json

import numpy as np
import pytest

from oran_asm_sim import ORanASMEnv, SimConfig
from oran_asm_sim.simulator import ORANSystemSimulator
from oran_asm_sim.slicing import (PacketFIFO, ServiceCurve, assign_slices, prb_counts, slice_rbg_prbs,
                                  sliced_busy_energy)

BASE = {"geometry": {"layout": "rings", "n_rings": 1}, "env": {"warmup_s": 2, "n_mini": 5, "start_hour": 12.0}}


def _sim(seed=0, **slicing):
    return ORANSystemSimulator(SimConfig.from_dict({**BASE, "slicing": slicing}), seed=seed)


def _run(sim, n):
    return [sim.step(np.zeros(sim.S, int)) for _ in range(n)]


# ---------------------------------------------------------------- config / partition
def test_config_validation():
    with pytest.raises(ValueError, match="sum"):
        _sim(enabled=True, prb_share=(0.6, 0.2, 0.1))
    with pytest.raises(ValueError, match="sum"):
        _sim(enabled=True, prb_share=(60, 20, 20))                 # percentages are not fractions
    with pytest.raises(ValueError, match="needs 3"):
        _sim(enabled=True, prb_share=(0.5, 0.5))
    with pytest.raises(ValueError, match="unknown slice"):
        _sim(enabled=True, prb_share={"eMBB": 0.5, "V2X": 0.5})
    with pytest.raises(ValueError, match="0 of the"):            # URLLC has UEs but no PRBs
        _sim(enabled=True, prb_share=(0.8, 0.0, 0.2))
    sim = _sim(enabled=True, prb_share={"eMBB": 0.6, "URLLC": 0.2, "mMTC": 0.2})
    assert sim.slice_prbs.sum(1).tolist() == [t.radio.n_prb for t in sim.tiers]


def test_prb_counts_and_rbg_split():
    assert prb_counts(273, (0.6, 0.2, 0.2)).tolist() == [164, 55, 54]     # 163.8 / 54.6 / 54.6
    assert prb_counts(106, (1 / 3, 1 / 3, 1 / 3)).tolist() == [36, 35, 35]
    assert prb_counts(66, (1.0, 0.0, 0.0)).tolist() == [66, 0, 0]
    for n, rbg, sh in [(273, 16, (0.6, 0.2, 0.2)), (106, 16, (1 / 3,) * 3), (66, 8, (0.5, 0.25, 0.25))]:
        c = prb_counts(n, sh)
        m = slice_rbg_prbs(n, rbg, 20, c)
        assert m.sum(1).tolist() == c.tolist()                            # every slice gets its PRBs
        per_rbg = np.minimum(rbg, np.maximum(n - rbg * np.arange(20), 0))
        assert np.array_equal(m.sum(0), per_rbg)                         # and they tile the grid
        # contiguous ranges in slice order: slice k's RBGs come after slice k-1's
        first = [np.nonzero(r)[0].min() for r in m if r.any()]
        assert first == sorted(first)
    assert np.bincount(assign_slices(10, (1 / 3,) * 3)).tolist() == [4, 3, 3]


def test_default_split_and_off_mode():
    on = _sim(enabled=True)
    assert np.bincount(on.ue_slice).tolist() == [on.U // 3 + (on.U % 3 > 0), on.U // 3 + (on.U % 3 > 1), on.U // 3]
    assert np.allclose(on.slice_w.sum(1), 1) and np.allclose(on.slice_w, 1 / 3, atol=0.01)
    off = _sim(enabled=False, prb_share=(0.9, 0.9, 0.9))                  # ignored when off
    assert (off.ue_slice == 0).all() and (off.slice_w[:, 0] == 1).all()
    m = _run(off, 2)[-1]
    assert m["mmtc_devices"] == 0 and m["urllc_pkts_delivered"] == 0 and np.isnan(m["urllc_latency_mean_s"])
    assert m["slicing_enabled"] is False and m["n_ue_slice"].tolist() == [off.U, 0, 0]


def test_enabled_with_unsliced_shares_matches_off():
    """The sliced code path with eMBB owning everything is the unsliced simulator, bit for bit."""
    a = _sim(seed=4, enabled=False)
    b = _sim(seed=4, enabled=True, prb_share=(1.0, 0.0, 0.0), ue_share=(1.0, 0.0, 0.0))
    rng = np.random.default_rng(0)
    for _ in range(6):
        act = rng.integers(0, 4, a.S)
        ma, mb = a.step(act), b.step(act)
        for k, v in ma.items():
            if k != "slicing_enabled" and isinstance(v, (float, int, np.ndarray)):
                assert np.array_equal(np.asarray(v), np.asarray(mb[k]), equal_nan=True), k
    assert np.array_equal(a.mob.xy, b.mob.xy) and np.array_equal(a.backlog, b.backlog)


# ---------------------------------------------------------------- building blocks
def test_sliced_busy_energy_hand_computed():
    p = lambda load: 100.0 + 100.0 * load                                 # noqa: E731
    e, tx = sliced_busy_energy(np.array([[1.0, 0, 0]]), np.array([[1.0, 0, 0]]), p)
    assert e[0] == pytest.approx(200.0) and tx[0] == 1.0
    # slice 0 busy 0.5 (share .5), slice 1 busy 0.2 (share .3), slice 2 idle:
    # [0, .2] load .8 -> .2 * 180 ; [.2, .5] load .5 -> .3 * 150
    e, tx = sliced_busy_energy(np.array([[0.5, 0.2, 0.0]]), np.array([[0.5, 0.3, 0.2]]), p)
    assert e[0] == pytest.approx(0.2 * 180 + 0.3 * 150) and tx[0] == 0.5


def test_service_curve_inversion():
    trace = [(np.array([0.0]), np.array([0.2]), np.array([20.0])),
             (np.array([0.2]), np.array([0.3]), np.array([30.0]))]
    c = ServiceCurve(trace, np.array([0]))
    t = c.time_of(np.zeros(4, int), np.array([10.0, 20.0, 35.0, 50.0 + 1e-9]))
    assert np.allclose(t, [0.1, 0.2, 0.2 + 15 / 30 * 0.3, 0.5])


def test_packet_fifo_latency_and_tail_drop():
    q = PacketFIFO(1, cap=2, pkt_bits=100.0)
    assert q.push(np.array([3]), 0.0).tolist() == [2]                    # cap 2: one dropped
    rows, lat = q.serve(np.array([150.0]), lambda r, a: 0.0 + a / 1000.0)  # 1000 b/s from t=0
    assert rows.tolist() == [0] and np.allclose(lat, [0.1])               # first packet at 100 bits
    assert q.cnt.tolist() == [1] and np.allclose(q.backlog_bits(), [50.0])
    assert np.allclose(q.hol_age(1.0), [1.0])
    assert q.push(np.array([1]), 1.0).tolist() == [1]
    rows, lat = q.serve(np.array([150.0]), lambda r, a: 1.0 + a / 1000.0)
    assert np.allclose(lat, [1.05 - 0.0, 1.15 - 1.0])                      # 50 bits, then 50 + 100
    assert q.cnt.tolist() == [0] and q.backlog_bits().tolist() == [0.0]
    rows, lat = q.serve(np.array([0.0]), lambda r, a: 9.0)
    assert rows.size == 0


# ---------------------------------------------------------------- simulator
def test_hard_isolation_unused_slice_prbs_stay_idle():
    """eMBB never borrows another slice's PRBs, even when they are idle and eMBB is backlogged."""
    sim = ORANSystemSimulator(SimConfig.from_dict({
        **BASE, "traffic": {"peak_rate_files_per_s": 20.0},
        "slicing": {"enabled": True, "prb_share": (0.5, 0.5, 0.0), "ue_share": (1.0, 0.0, 0.0)}}), seed=1)
    ms = _run(sim, 5)
    u = np.stack([m["util_slice_sector"] for m in ms])
    assert (u[..., 1:] == 0).all() and u[..., 0].max() > 0.9
    assert all(np.allclose(m["util_sector"], 0.5 * m["util_slice_sector"][:, 0]) for m in ms)


def test_urllc_latency_floor_and_packet_conservation():
    sim = _sim(seed=2, enabled=True)
    L, T = sim.cfg.slicing.urllc_packet_bits, sim.cfg.env.decision_interval_s
    q0 = int(sim.fifo.cnt.sum())
    ms = _run(sim, 8)
    lat = np.concatenate([m["urllc_latency_samples_s"] for m in ms])
    assert lat.size == sum(m["urllc_pkts_delivered"] for m in ms) > 100
    assert lat.min() >= sim.slot_s_sector.min() - 1e-12                   # at least one slot (TTI)
    assert np.allclose(sim.backlog[sim.urllc_idx], sim.fifo.backlog_bits())
    off = sum(m["offered_slice_bps"][1] for m in ms) * T
    blocked = sum(m["blocked_frac_slice"][1] * m["offered_slice_bps"][1] for m in ms) * T
    dropped = sum(m["drop_frac_slice"][1] * m["offered_slice_bps"][1] for m in ms) * T
    accepted_pkts = (off - blocked - dropped) / L
    assert accepted_pkts == pytest.approx(lat.size + ms[-1]["urllc_queued_pkts"] - q0, abs=1e-6)
    m = ms[-1]
    assert m["urllc_latency_p50_s"] <= m["urllc_latency_p99_s"] <= m["urllc_latency_max_s"]
    assert m["urllc_latency_viol_frac"] == pytest.approx(
        np.mean(m["urllc_latency_samples_s"] > sim.cfg.slicing.urllc_latency_budget_s))


def test_urllc_isolated_from_embb_saturation():
    sim = ORANSystemSimulator(SimConfig.from_dict({**BASE, "traffic": {"peak_rate_files_per_s": 30.0},
                                                   "slicing": {"enabled": True}}), seed=3)
    ms = _run(sim, 5)
    lat = np.concatenate([m["urllc_latency_samples_s"] for m in ms])
    assert np.mean([m["qos_violation_frac_slice"][0] for m in ms]) > 0.3   # eMBB is overloaded
    assert np.median(lat) <= sim.cfg.slicing.urllc_latency_budget_s       # URLLC is not


def test_mmtc_static_and_connected_count():
    sim = _sim(seed=5, enabled=True)
    xy0 = sim.mob.xy[sim.mmtc_mask].copy()
    ms = _run(sim, 4)
    assert np.array_equal(sim.mob.xy[sim.mmtc_mask], xy0)
    m = ms[-1]
    conn = int((sim.serving[sim.mmtc_mask] >= 0).sum())
    assert m["mmtc_devices"] == sim.mmtc_mask.sum() and m["mmtc_connected"] == conn
    assert m["n_ue_slice_sector"][:, 2].sum() == conn
    assert m["mmtc_connected_per_km2"] == pytest.approx(conn / (np.prod(sim.dep.area_size) / 1e6))
    mobile = _sim(seed=5, enabled=True, mmtc_static=False)
    _run(mobile, 30)
    assert not np.array_equal(mobile.mob.xy[mobile.mmtc_mask], xy0)


def test_env_info_and_gui_payload():
    env = ORanASMEnv({**BASE, "slicing": {"enabled": True}})
    env.reset(seed=0)
    _, _, _, _, info = env.step(np.zeros(env.S, int))
    for k in ("urllc_latency_mean_s", "urllc_latency_p99_s", "mmtc_connected", "mmtc_devices", "served_slice_bps"):
        assert k in info
    from oran_asm_sim.gui.server import VizSession
    s = VizSession(env, seed=0, start_hour=12.0)
    st = json.loads(json.dumps(s.static(), allow_nan=False))
    assert st["slicing"]["enabled"] and st["slicing"]["n_ue"] == np.bincount(env.sim.ue_slice).tolist()
    state = json.loads(json.dumps(s.step(1), allow_nan=False))             # NaN latency -> null
    assert state["ues"]["slice"] == env.sim.ue_slice.tolist()
    assert "mmtc_connected" in state["kpi"] and "urllc_latency_p99_s" in state["rows"][0]


def test_multi_agent_envs_run_with_slicing():
    from oran_asm_sim import ORanASMMultiAgentEnv
    from oran_asm_sim.graph_env import ORanASMGraphEnv
    for cls in (ORanASMMultiAgentEnv, ORanASMGraphEnv):
        env = cls({**BASE, "slicing": {"enabled": True}})
        obs, _ = env.reset(seed=0)
        for _ in range(2):
            obs, rew, *_ = env.step({a: np.ones(3, int) for a in env.agents})
        sp = env.observation_spaces[env.agents[0]]
        assert all(sp.contains(o) for o in obs.values()) and all(np.isfinite(r) for r in rew.values())
