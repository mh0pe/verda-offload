"""Eigenstructure (Gersztenkorn-Marfurt C3) lateral trace coherence.

Measures lateral waveform consistency across ``J`` neighboring traces over a
``K``-sample depth/radial window via the dominant-eigenvalue-to-trace ratio of
the local ``J x J`` trace covariance matrix.

Reference
---------
Gersztenkorn, A. & Marfurt, K. J. (1999), "Eigenstructure-based coherence
computations as an aid to 3-D structural and stratigraphic mapping",
*Geophysics* 64(5):1468-1479.
"""

from __future__ import annotations

import numpy as np

__all__ = ["coherence_maps"]


def coherence_maps(
    polar: np.ndarray,
    *,
    j_traces: int = 5,
    k_samples: int = 9,
) -> dict[str, np.ndarray]:
    """Compute Gersztenkorn-Marfurt C3 coherence and comparison arms on a 2-D gather.

    Parameters
    ----------
    polar : (R, T) array_like
        2-D gather with non-periodic sample axis 0 (edge-clamped) and periodic
        trace/angle axis 1 (wrapped).
    j_traces : int, optional
        Odd window width ``J`` along periodic trace axis 1.
    k_samples : int, optional
        Odd window height ``K`` along clamped radial/depth axis 0.

    Returns
    -------
    maps : dict[str, np.ndarray]
        - ``"ratio"``: amplitude-invariant C3 coherence ``lambda_max / trace(C)``
          in ``[0, 1]``.
        - ``"lam_max"``: unnormalized dominant eigenvalue of the ``J x J``
          mean-centered covariance matrix ``C``.
        - ``"raw"``: elementwise magnitude ``abs(polar)``.
    """
    polar_arr = np.asarray(polar, dtype=np.float64)
    if polar_arr.ndim != 2:
        raise ValueError(f"coherence_maps expects a 2-D array, got shape {polar_arr.shape!r}")
    if j_traces < 1 or k_samples < 1:
        raise ValueError(
            f"j_traces and k_samples must be positive integers, got ({j_traces}, {k_samples})"
        )
    r_n, t_n = polar_arr.shape

    j_half = j_traces // 2
    k_half = k_samples // 2

    dt_offsets = np.arange(-j_half, -j_half + j_traces)
    dr_offsets = np.arange(-k_half, -k_half + k_samples)

    r_idx = np.clip(np.arange(r_n)[:, None] + dr_offsets[None, :], 0, r_n - 1)
    t_idx = (np.arange(t_n)[:, None] + dt_offsets[None, :]) % t_n

    r_idx_b = r_idx[:, None, None, :]
    t_idx_b = t_idx[None, :, :, None]
    m = polar_arr[r_idx_b, t_idx_b]

    m_centered = m - m.mean(axis=-1, keepdims=True)
    cov = np.einsum("rtjk,rtik->rtji", m_centered, m_centered)

    eigvals = np.linalg.eigvalsh(cov)
    lam_max = eigvals[..., -1]
    trace = np.trace(cov, axis1=-2, axis2=-1)

    ratio = lam_max / (trace + 1e-30)
    raw = np.abs(polar_arr)

    return {"ratio": ratio, "lam_max": lam_max, "raw": raw}
