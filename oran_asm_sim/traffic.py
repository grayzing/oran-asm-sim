"""Synthetic downlink traffic, per UE according to its RAN slice:

* eMBB: 3GPP FTP Model 3 (Poisson file arrivals of 0.5 MB, TR 36.814 / TR 38.901 evaluation
  methodology), modulated by a 24 h diurnal profile, per-UE lognormal activity heterogeneity and the
  TVC period ("work" / "evening" etc.) traffic multiplier;
* URLLC: Poisson arrivals of fixed-size small packets (32 bytes), optionally diurnal;
* mMTC: Poisson arrivals of 32-byte packets every ``mmtc_interval_s`` on average, not diurnal.

Without slicing every UE is eMBB."""
from __future__ import annotations

from typing import Optional

import numpy as np

from .config import SlicingConfig, TrafficConfig

EMBB, URLLC, MMTC = 0, 1, 2


class FTP3Traffic:
    def __init__(self, cfg: TrafficConfig, n_ue: int, rng: np.random.Generator,
                 ue_slice: Optional[np.ndarray] = None, slicing: Optional[SlicingConfig] = None):
        self.cfg, self.n, self.rng = cfg, n_ue, rng
        sc = slicing or SlicingConfig()
        self.ue_slice = np.zeros(n_ue, int) if ue_slice is None else np.asarray(ue_slice, int)
        sl = self.ue_slice
        self.is_embb = sl == EMBB
        # per-UE packet / file size [bits] and arrival rate [1/s] at diurnal factor 1
        self.size_bits = np.select([sl == URLLC, sl == MMTC],
                                   [sc.urllc_packet_bits, sc.mmtc_packet_bits], cfg.file_size_bits).astype(float)
        self.base_rate = np.select([sl == URLLC, sl == MMTC],
                                   [sc.urllc_rate_pkts_per_s, 1.0 / sc.mmtc_interval_s],
                                   cfg.peak_rate_files_per_s).astype(float)
        self.diurnal_ue = self.is_embb | ((sl == URLLC) & sc.urllc_diurnal)
        # activity heterogeneity (eMBB only), normalised to mean 1 within the slice
        sigma = np.where(self.is_embb, cfg.activity_sigma, 0.0)
        a = rng.lognormal(0.0, sigma, n_ue)
        self.activity = np.ones(n_ue)
        for k in np.unique(sl):
            m = sl == k
            self.activity[m] = a[m] / a[m].mean()

    def diurnal(self, t_s: float) -> float:
        d = np.asarray(self.cfg.diurnal, float)
        h = (t_s / 3600.0) % 24.0
        i = int(h) % 24
        f = h - int(h)
        return float((1 - f) * d[i] + f * d[(i + 1) % 24])

    def rate_files(self, t_s: float, period_mult: float = 1.0) -> np.ndarray:
        """Arrival rate [files or packets / s] per UE."""
        return np.where(self.diurnal_ue, self.base_rate * self.diurnal(t_s) * period_mult,
                        self.base_rate) * self.activity

    def arrivals(self, t_s: float, dt: float, period_mult: float = 1.0):
        """Returns (n_files [U], bits [U]) arriving in (t, t+dt]."""
        lam = self.rate_files(t_s, period_mult) * dt
        n = self.rng.poisson(lam)
        if self.cfg.file_size_dist == "lognormal":
            s = self.cfg.file_size_lognorm_sigma
            mu = np.log(self.cfg.file_size_bits) - s * s / 2
            # sum of n lognormals ~ approximated per-file draw scaled by n (cheap, mean-exact); eMBB only
            draw = self.rng.lognormal(mu, s, self.n)
            bits = n * np.where(self.is_embb, draw, self.size_bits)
        else:
            bits = n * self.size_bits
        return n, bits.astype(float)

    def mean_offered_bps(self, t_s: float, period_mult: float = 1.0) -> np.ndarray:
        return self.rate_files(t_s, period_mult) * self.size_bits
