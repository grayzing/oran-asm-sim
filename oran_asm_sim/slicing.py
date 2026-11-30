"""RAN slicing building blocks: static PRB partition, per-packet URLLC latency, sliced busy energy.

Slices (in this order everywhere): 0 = eMBB, 1 = URLLC, 2 = mMTC (:data:`config.SLICE_NAMES`).

PRB partition
-------------
Every sector reserves a contiguous PRB range to each slice (eMBB lowest, then URLLC, then mMTC),
sized by the largest-remainder rounding of ``prb_share * n_prb`` of its tier. An RBG straddling two
ranges is split by PRB count. A slice never uses another slice's PRBs (hard isolation, no policy).
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np


def prb_counts(n_prb: int, shares: Sequence[float]) -> np.ndarray:
    """Largest-remainder split of ``n_prb`` PRBs by ``shares`` (summing to 1). Ties go to the
    lower slice index. Returns int [K] summing to ``n_prb``."""
    s = np.asarray(shares, float)
    exact = s * n_prb
    c = np.floor(exact + 1e-9).astype(int)
    rem = n_prb - int(c.sum())
    if rem > 0:
        order = np.lexsort((np.arange(s.size), -(exact - c)))      # largest remainder first
        c[order[:rem]] += 1
    return c


def slice_rbg_prbs(n_prb: int, rbg_size: int, n_rbg_axis: int, counts: Sequence[int]) -> np.ndarray:
    """PRBs of each slice in each RBG, int [K, n_rbg_axis] (contiguous ranges, axis zero-padded)."""
    counts = np.asarray(counts, int)
    label = np.repeat(np.arange(counts.size), counts)               # slice of PRB p
    rbg = np.arange(n_prb) // rbg_size
    out = np.zeros((counts.size, n_rbg_axis), int)
    np.add.at(out, (label, rbg), 1)
    return out


def sliced_busy_energy(b: np.ndarray, w: np.ndarray, p_active) -> Tuple[np.ndarray, np.ndarray]:
    """Busy-time energy of sectors whose slices transmit concurrently from the start of the period.

    b [S, K]: share of the period each slice transmits on its PRBs; w [S, K]: each slice's PRB share.
    While the j busiest slices are still transmitting the PRB load is the sum of their shares.
    ``p_active(load [S]) -> [S]`` is the active-state power at that load.
    Returns (sum_j duration_j * P(load_j) [S], transmit time = max_k b_k [S])."""
    order = np.argsort(-b, axis=1, kind="stable")
    bs = np.take_along_axis(b, order, 1)
    ws = np.take_along_axis(w, order, 1)
    load = np.cumsum(ws, 1)
    dur = bs - np.concatenate([bs[:, 1:], np.zeros((b.shape[0], 1))], 1)
    e = np.zeros(b.shape[0])
    for j in range(b.shape[1]):
        if np.any(dur[:, j] > 0):          # a zero-length segment adds exactly 0
            e = e + dur[:, j] * p_active(load[:, j])
    return e, bs[:, 0]


class PacketFIFO:
    """Per-UE FIFO of fixed-size packets for latency measurement (one row per tracked UE).

    Holds the arrival time of every queued packet; ``head_done`` bits of the head packet are already
    delivered. Packets that do not fit into ``cap`` are dropped on arrival (tail drop)."""

    def __init__(self, n: int, cap: int, pkt_bits: float):
        if cap < 1:
            raise ValueError("packet queue capacity must be >= 1")
        self.n, self.cap, self.L = int(n), int(cap), float(pkt_bits)
        self.t_arr = np.zeros((self.n, self.cap))
        self.cnt = np.zeros(self.n, int)
        self.head_done = np.zeros(self.n)

    def backlog_bits(self) -> np.ndarray:
        return self.cnt * self.L - self.head_done

    def push(self, k: np.ndarray, t_now: float) -> np.ndarray:
        """Enqueue ``k`` [n] packets arriving at ``t_now``. Returns the accepted count [n]."""
        k = np.asarray(k, int)
        acc = np.minimum(k, self.cap - self.cnt)
        pos = np.arange(self.cap)[None, :]
        new = (pos >= self.cnt[:, None]) & (pos < (self.cnt + acc)[:, None])
        self.t_arr[new] = t_now
        self.cnt += acc
        return acc

    def serve(self, served_bits: np.ndarray, done_time) -> Tuple[np.ndarray, np.ndarray]:
        """Deliver ``served_bits`` [n] in FIFO order. ``done_time(rows [P], amount [P])`` returns the
        absolute time at which UE row ``rows`` had received ``amount`` bits in this service period.
        Returns (row [P], latency [P]) of every completed packet."""
        L = self.L
        tot = self.head_done + np.asarray(served_bits, float)
        k = np.minimum(np.floor(tot / L + 1e-6).astype(int), self.cnt)      # completed packets
        rows = np.repeat(np.arange(self.n), k)
        if rows.size:
            idx = np.arange(rows.size) - np.repeat(np.cumsum(k) - k, k)     # 0..k-1 within the row
            amount = (idx + 1) * L - self.head_done[rows]
            lat = done_time(rows, amount) - self.t_arr[rows, idx]
        else:
            lat = np.zeros(0)
        # drop the completed packets (shift left)
        src = np.minimum(np.arange(self.cap)[None, :] + k[:, None], self.cap - 1)
        self.t_arr = np.take_along_axis(self.t_arr, src, 1)
        self.cnt -= k
        self.head_done = np.where(self.cnt > 0, np.clip(tot - k * L, 0.0, L), 0.0)
        return rows, lat

    def hol_age(self, t_now: float) -> np.ndarray:
        """Age of the head-of-line packet [n] (0 for an empty queue)."""
        return np.where(self.cnt > 0, t_now - self.t_arr[:, 0], 0.0)


class ServiceCurve:
    """Piecewise-linear per-UE service inside one scheduling mini-period, from the passes of
    :func:`scheduler.pf_schedule` (``trace``): in pass p, UE u receives ``got_p[u]`` bits linearly
    over [start_p, start_p + dur_p] of its (virtual) sector's available time (fractions of the period)."""

    def __init__(self, trace: List[Tuple[np.ndarray, np.ndarray, np.ndarray]], serv_v: np.ndarray):
        self.start = np.stack([s[serv_v] for s, _, _ in trace], 1) if trace else np.zeros((serv_v.size, 0))
        self.dur = np.stack([d[serv_v] for _, d, _ in trace], 1) if trace else np.zeros((serv_v.size, 0))
        self.got = np.stack([g for _, _, g in trace], 1) if trace else np.zeros((serv_v.size, 0))
        self.cum = np.cumsum(self.got, 1)

    def time_of(self, rows: np.ndarray, amount: np.ndarray) -> np.ndarray:
        """Time (fraction of the period, from the start of service) at which UE ``rows`` had
        received ``amount`` bits; the end of its last service segment if ``amount`` exceeds it by
        rounding."""
        got, cum, st, du = self.got[rows], self.cum[rows], self.start[rows], self.dur[rows]
        if got.shape[1] == 0:
            return np.zeros(rows.size)
        served_any = got > 0
        last = np.where(served_any.any(1), got.shape[1] - 1 - np.argmax(served_any[:, ::-1], 1), 0)
        ar = np.arange(rows.size)
        t_end = st[ar, last] + du[ar, last]
        reach = served_any & (cum >= amount[:, None] - 1e-6 * np.maximum(1.0, amount[:, None]))
        has = reach.any(1)
        p = np.argmax(reach, 1)
        prev = np.where(p > 0, cum[ar, np.maximum(p - 1, 0)], 0.0)
        frac = np.clip((amount - prev) / np.maximum(got[ar, p], 1e-300), 0.0, 1.0)
        return np.where(has, st[ar, p] + frac * du[ar, p], t_end)


def assign_slices(n_ue: int, shares: Sequence[float]) -> np.ndarray:
    """Slice of every UE [U]: largest-remainder counts, assigned in contiguous index blocks (UE
    properties are drawn i.i.d., so the index carries no information)."""
    return np.repeat(np.arange(len(shares)), prb_counts(n_ue, shares))


def slice_stats(x: np.ndarray, budget: Optional[float] = None) -> dict:
    """Mean / p50 / p99 / max of latency samples (NaN when there are none) and the share above ``budget``."""
    if x.size == 0:
        nan = float("nan")
        return dict(mean=nan, p50=nan, p99=nan, max=nan, viol=nan, n=0)
    return dict(mean=float(x.mean()), p50=float(np.percentile(x, 50)), p99=float(np.percentile(x, 99)),
                max=float(x.max()), viol=float((x > budget).mean()) if budget is not None else float("nan"),
                n=int(x.size))
