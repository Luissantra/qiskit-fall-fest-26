"""Zero-noise extrapolation and TREX post-processing."""

from __future__ import annotations

import numpy as np
from scipy.optimize import curve_fit


def trex(raw, cal, floor: float = 0.05):
    """TREX: divide each Z-string expectation by its readout attenuation (measured on |0..0>)."""
    cal = np.where(np.abs(cal) < floor, np.sign(cal) * floor + (cal == 0) * floor, cal)
    return raw / cal


def extrapolate(lams, vals, model: str = "linear"):
    """Value at lambda = 0 from values measured at noise factors ``lams``.

    linear:      least-squares line
    richardson:  the polynomial through all points (degree len-1)
    exponential: a * exp(-b * lambda) fitted to the points; falls back to linear if the
                 signal changes sign or does not decay, where an exponential is meaningless.
    """
    lams, vals = np.asarray(lams, float), np.asarray(vals, float)
    if model == "linear":
        return float(np.polyval(np.polyfit(lams, vals, 1), 0.0))
    if model == "richardson":
        return float(np.polyval(np.polyfit(lams, vals, len(lams) - 1), 0.0))
    if model == "exponential":
        if np.any(vals == 0) or np.any(np.sign(vals) != np.sign(vals[0])) or abs(vals[-1]) >= abs(vals[0]):
            return extrapolate(lams, vals, "linear")
        sgn = np.sign(vals[0])
        try:
            (a, b), _ = curve_fit(lambda x, a, b: a * np.exp(-b * x), lams, sgn * vals,
                                  p0=(abs(vals[0]), 0.1), maxfev=4000)
            return float(sgn * a)
        except RuntimeError:
            return extrapolate(lams, vals, "linear")
    raise ValueError(model)


def extrapolate_array(lams, arr, model="linear"):
    """Apply :func:`extrapolate` elementwise over the trailing axes of arr with shape (len(lams), ...)."""
    arr = np.asarray(arr, float)
    flat = arr.reshape(len(lams), -1)
    out = np.array([extrapolate(lams, flat[:, j], model) for j in range(flat.shape[1])])
    return out.reshape(arr.shape[1:])
