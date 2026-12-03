"""Vectorised proportional-fair PRB (RBG) scheduler with buffer draining.

Each scheduling mini-period stands for many slots that share one sampled
fast-fading realisation. Within it the PF rule is emulated over a few virtual
slots: each RBG goes to the backlogged UE maximising r_{u,b} / T_u and the PF
averages T_u are updated, which yields PF time-sharing with multi-user
(frequency) diversity rather than a single winner. When a UE drains its
buffer part-way through the mini-period its RBGs are re-assigned by PF among the
remaining backlogged UEs (multi-pass "drain" loop). This yields both served bits
and the exact busy time of every sector, which the ASM energy accounting needs.
"""
from __future__ import annotations

import numpy as np


_SUBSET_FRAC = 0.85      # run the PF loop on the live rows only below this fraction of rows


class _Segments:
    """UEs grouped by serving (virtual) sector. The scheduler works on UEs sorted by sector
    (stable sort), so every per-sector reduction is a contiguous-segment ``reduceat`` instead of
    an unbuffered ``ufunc.at`` scatter. Per-sector max/min are exact; ``np.bincount`` sums
    each bin in array order, which a stable sort leaves unchanged within a bin, so results are
    bit-identical to the scatter formulation."""
    __slots__ = ("serv", "n_sec", "counts", "starts", "ids", "row_seg")

    def __init__(self, serv_sorted, n_sec):
        self.serv, self.n_sec = serv_sorted, n_sec
        cnt = np.bincount(serv_sorted, minlength=n_sec)
        self.ids = np.flatnonzero(cnt)                       # populated sectors
        self.counts = cnt[self.ids]
        self.starts = np.concatenate(([0], np.cumsum(self.counts)[:-1]))
        self.row_seg = np.repeat(np.arange(self.ids.size), self.counts)   # segment of each row

    def expand(self, seg):
        """Per-segment values [n_seg, ...] back to rows [U, ...]."""
        return seg.take(self.row_seg, axis=0)

    def full_min(self, v, fill):
        out = np.full(self.n_sec, fill)
        out[self.ids] = np.minimum.reduceat(v, self.starts)
        return out


def _pf_alloc(seg, rates, avg, active, n_virtual=8):
    """PF allocation over one mini-period, emulated with ``n_virtual`` virtual
    slots: in each, every RBG goes to argmax_u r_ub / T_u among the sector's
    active UEs and T_u (PF average, same units as ``rates``) is updated with the
    rate obtained. Rows of ``rates`` are sorted by sector (``seg``).
    Returns per-UE rate [U] and RBG-time share x [U,B]."""
    U, B = rates.shape
    ok = active[:, None] & (rates > 0)
    x = np.zeros((U, B))
    T = np.maximum(avg.astype(float), 1e-9)
    nv = max(n_virtual, 1)
    beta = 1.0 / nv
    if not ok.any():
        return x.sum(1), x
    # candidates' rates, -inf elsewhere: -inf / T stays -inf, so m below equals
    # where(ok, rates / T, -inf) exactly
    r_ok = np.where(ok, rates, -np.inf)
    # with a power-of-two number of slots, sum_i(w_i * beta) == beta * sum_i(w_i) exactly
    exact_scale = (nv & (nv - 1)) == 0
    m = np.empty((U, B))
    wr = np.empty((U, B))
    starts = seg.starts
    for _ in range(n_virtual):
        np.divide(r_ok, T[:, None], out=m)
        mx = np.maximum.reduceat(m, starts, axis=0)            # [n_seg, B]
        mx[mx == -np.inf] = np.inf                             # no candidate: nobody wins
        win = m >= seg.expand(mx)                              # (non-candidates hold -inf)
        # split exact ties evenly (rare: without ties w == win exactly, skip the division)
        cnt = np.add.reduceat(win, starts, axis=0, dtype=np.int64)
        if cnt.max() > 1:
            np.maximum(cnt, 1, out=cnt)
            w = win / seg.expand(cnt)
        else:
            w = win
        if exact_scale:
            x += w
        else:
            x += w * beta
        np.multiply(w, rates, out=wr)
        T = (1 - beta) * T + beta * wr.sum(1)
    if exact_scale:
        x *= beta
    return (x * rates).sum(1), x


def pf_schedule(serv, rates, backlog, pf_avg, t_avail, n_sec, rng=None, max_passes=4,
                mini_s=0.1, n_virtual=8, trace=None):
    """
    serv     [U] serving sector (>=0)        rates  [U,B] bits per full mini-period per RBG
    backlog  [U] bits                        pf_avg [U] bps (PF averaged throughput)
    t_avail  [S] fraction of the mini-period available for data (wake-up overheads removed)
    trace    optional list; per pass, (start [S], duration [S], got [U]) is appended: in that pass
             UE u receives got[u] bits linearly over [start, start + duration] of its sector's
             available time (fractions of the mini-period). Used for per-packet latency.
    Returns served [U] bits, busy [S] fraction, prb_share [U] (fraction of RBG-time).
    """
    U, B = rates.shape
    served = np.zeros(U)
    share = np.zeros(U)
    busy = np.zeros(n_sec)
    if U == 0:
        return served, busy, share
    serv = np.asarray(serv)
    # work on UEs sorted by sector (stable), un-permute the per-UE outputs at the end
    order = np.argsort(serv, kind="stable")
    ident = bool(np.all(order == np.arange(U)))
    if not ident:
        serv = serv[order]
        rates = rates[order]
        backlog = np.asarray(backlog)[order]
        pf_avg = np.asarray(pf_avg)[order]
    seg = _Segments(serv, n_sec)
    bl = backlog.astype(float).copy()
    rem = t_avail.astype(float).copy()
    # PF average expressed in bits per mini-period (rates' unit); pf_avg is bps
    avg = np.maximum(pf_avg, 1.0) * mini_s
    for p in range(max_passes + 1):
        active = bl > 1e-6
        # Only backlogged UEs of sectors with service time left can be served in this pass. The
        # others get R = 0 and x = 0, which leaves every output exactly unchanged (their dt is 0),
        # so the virtual-slot PF loop runs on the live rows only when that removes enough work.
        live = active & (rem[serv] > 0)
        n_live = int(np.count_nonzero(live))
        if n_live >= _SUBSET_FRAC * U:
            R, win = _pf_alloc(seg, rates, avg, active, n_virtual)
        else:
            R, win = np.zeros(U), np.zeros((U, B))
            if n_live:
                rows = np.flatnonzero(live)
                R[rows], win[rows] = _pf_alloc(_Segments(serv[rows], n_sec), rates[rows], avg[rows],
                                               live[rows], n_virtual)
        has = np.bincount(serv, weights=active & (R > 0), minlength=n_sec) > 0
        if not np.any(has & (rem > 1e-12)):
            break
        if p < max_passes:
            tdrain = np.where(R > 0, bl / np.maximum(R, 1e-12), np.inf)
            tmin = seg.full_min(np.where(active, tdrain, np.inf), np.inf)
            dt = np.where(has, np.minimum(tmin, rem), 0.0)
            got = np.minimum(R * dt[serv], bl)
        else:
            # last pass: work-conserving closure - the sector keeps serving its remaining
            # backlog at its current aggregate rate (re-allocating as UEs drain)
            ok = active & (R > 0)
            tot_bl = np.bincount(serv, weights=np.where(ok, bl, 0.0), minlength=n_sec)
            tot_R = np.bincount(serv, weights=np.where(ok, R, 0.0), minlength=n_sec)
            need = np.where(tot_R > 0, tot_bl / np.maximum(tot_R, 1e-12), 0.0)
            dt = np.where(has, np.minimum(need, rem), 0.0)
            frac = np.where(need > 0, np.minimum(rem / np.maximum(need, 1e-12), 1.0), 0.0)
            got = np.where(ok, bl * frac[serv], 0.0)
        if trace is not None:
            g = got.copy()
            if not ident:
                g[order] = got
            trace.append((t_avail - rem, dt.copy(), g))
        served += got
        bl -= got
        share += win.sum(1) / B * dt[serv]
        avg = 0.5 * avg + 0.5 * np.where(dt[serv] > 0, R, avg)
        busy += dt
        rem -= dt
    if not ident:
        out_s, out_h = np.empty(U), np.empty(U)
        out_s[order], out_h[order] = served, share
        served, share = out_s, out_h
    return served, busy, share
