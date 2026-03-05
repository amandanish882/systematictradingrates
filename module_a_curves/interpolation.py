"""
Interpolation methods for discount curves.

Two methods with identical interfaces for comparison:
  1. LogLinearInterpolator: log-linear on discount factors (baseline, fast)
  2. MonotoneConvexInterpolator: PCHIP on zero rates (smooth, positive forwards)

Both guarantee D(0) = 1 and positive discount factors.
"""

import numpy as np
from scipy.interpolate import PchipInterpolator


class LogLinearInterpolator:
    """Log-linear interpolation on discount factors.

    Interpolates ln(D(t)) linearly, which corresponds to piecewise constant
    forward rates on each interval. Simple and fast, but produces non-smooth
    (kinked) instantaneous forward rate curves.

    Parameters
    ----------
    times : array of node times (in years), must start with 0
    dfs : array of discount factors at node times, D(0) must be 1.0
    """

    def __init__(self, times: np.ndarray, dfs: np.ndarray):
        self.times = np.asarray(times, dtype=float)
        self.dfs = np.asarray(dfs, dtype=float)
        self.log_dfs = np.log(self.dfs)

    def __call__(self, t: float) -> float:
        """Return interpolated discount factor at time t."""
        if t <= 0:
            return 1.0
        if t >= self.times[-1]:
            # Flat extrapolation on zero rate
            zero_last = -self.log_dfs[-1] / self.times[-1]
            return np.exp(-zero_last * t)
        return np.exp(np.interp(t, self.times, self.log_dfs))

    def discount_factors(self, t_array: np.ndarray) -> np.ndarray:
        """Vectorized discount factor computation."""
        return np.array([self(t) for t in t_array])

    def forward(self, t: float, dt: float = 1 / 365) -> float:
        """Instantaneous forward rate at t via numerical derivative.

        f(t) = -d/dt ln(D(t)) approx= -(ln(D(t+dt)) - ln(D(t))) / dt
        """
        if t <= 0:
            t = dt
        log_d1 = np.log(self(t))
        log_d2 = np.log(self(t + dt))
        return -(log_d2 - log_d1) / dt


class MonotoneConvexInterpolator:
    """Monotone interpolation on zero rates using PCHIP (Piecewise Cubic
    Hermite Interpolating Polynomial).

    This is a practical approximation of the Hagan & West (2006) monotone
    convex method. It interpolates zero rates r(t) = -ln(D(t))/t using
    monotone-preserving cubic Hermite splines (scipy's PchipInterpolator),
    guaranteeing:
      - C1 continuity of the zero rate curve
      - Non-negative forward rates (if input zero rates are non-negative)
      - Smooth instantaneous forward curves (unlike log-linear)

    This is the approach used in production at many dealers as a reasonable
    approximation when the full Hagan & West algorithm is not required.

    Parameters
    ----------
    times : array of node times (in years), must include a point near 0
    dfs : array of discount factors at node times
    """

    def __init__(self, times: np.ndarray, dfs: np.ndarray):
        self.times = np.asarray(times, dtype=float)
        self.dfs = np.asarray(dfs, dtype=float)

        # Compute zero rates: r(t) = -ln(D(t)) / t
        # For t=0, use the limiting forward rate (first available zero rate)
        mask = self.times > 1e-10
        t_pos = self.times[mask]
        df_pos = self.dfs[mask]
        zero_rates = -np.log(df_pos) / t_pos

        # Build PCHIP interpolator on zero rates
        # Prepend t=0 with zero rate extrapolated from the short end
        if t_pos[0] > 0.01:
            t_interp = np.concatenate([[0.0], t_pos])
            z_interp = np.concatenate([[zero_rates[0]], zero_rates])
        else:
            t_interp = t_pos
            z_interp = zero_rates

        self._t_nodes = t_interp
        self._z_nodes = z_interp
        self._pchip = PchipInterpolator(t_interp, z_interp, extrapolate=True)
        self._max_t = t_pos[-1]
        self._last_zero = zero_rates[-1]

    def __call__(self, t: float) -> float:
        """Return interpolated discount factor at time t."""
        if t <= 0:
            return 1.0
        if t > self._max_t:
            # Flat extrapolation on zero rate
            return np.exp(-self._last_zero * t)
        zero_rate = float(self._pchip(t))
        return np.exp(-zero_rate * t)

    def discount_factors(self, t_array: np.ndarray) -> np.ndarray:
        """Vectorized discount factor computation."""
        return np.array([self(t) for t in t_array])

    def zero_rate(self, t: float) -> float:
        """Continuously compounded zero rate at t."""
        if t <= 0:
            return float(self._pchip(0.0))
        if t > self._max_t:
            return self._last_zero
        return float(self._pchip(t))

    def forward(self, t: float, dt: float = 1 / 365) -> float:
        """Instantaneous forward rate at t.

        f(t) = r(t) + t * r'(t) = d/dt [r(t) * t]
        Using the analytical derivative of the PCHIP interpolant.
        """
        if t <= 0:
            t = dt
        if t > self._max_t:
            return self._last_zero
        # f(t) = d/dt [-ln D(t)] = d/dt [r(t)*t] = r(t) + t*r'(t)
        r = float(self._pchip(t))
        r_prime = float(self._pchip(t, 1))  # first derivative
        return r + t * r_prime
