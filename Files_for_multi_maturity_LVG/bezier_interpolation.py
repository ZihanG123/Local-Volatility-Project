"""Bézier price interpolation and analytic Dupire derivatives."""
import numpy as np

from calibration import evaluate_curves


def _interpolation_terms(curve_data, days_to_expiry, *, return_auxiliary=False):
    """Reuse maturity secants for slopes, curvature ratios, and interpolation."""
    prices, first_derivatives, second_derivatives = curve_data
    dT = np.diff(days_to_expiry)
    A, A_1, A_2 = (
        np.diff(values, axis=0) / dT[:, None] for values in curve_data
    )
    a, b = A[:-1], A[1:]
    a_1, b_1 = A_1[:-1], A_1[1:]
    a_2, b_2 = A_2[:-1], A_2[1:]
    total = a + b
    interior_curvature = (
        (2*b*b*a_2 + 2*a*a*b_2) / total**2
        - 4*(a*b_1 - b*a_1)**2 / total**3
    )
    m = np.vstack((A[0] / 2, 2 / (1/a + 1/b), A[-1] / 2))
    m_2K = np.vstack((A_2[0] / 2, interior_curvature, A_2[-1] / 2))
    result = m_2K / second_derivatives, m, A, dT
    if return_auxiliary:
        return (*result, m_2K, A_2)
    return result


def find_R1_R2(S0, sigs_nus_compiled, days_to_expiry, strikes):
    curve_data = evaluate_curves(S0, sigs_nus_compiled, np.asarray(strikes, dtype=float))
    R, m, _, _ = _interpolation_terms(curve_data, days_to_expiry)
    return R, m


def bezier_interpolation(prices, curvature, intervals, weight, degrees, terms):
    """Return C, C_T and C_KK for a time chunk using precomputed smile terms."""
    _, slopes, secants, dt, slopes_kk, secants_kk = terms
    i = intervals
    u = weight
    n = degrees[i, None]
    left = (1 - u)**(n - 1)
    right = u**(n - 1)

    def interpolate(values, tangents, rates):
        return values[i] + dt[i, None] * (
            rates[i] * u
            + (tangents[i] - rates[i]) * u * left
            + (rates[i] - tangents[i + 1]) * right * (1 - u)
        )

    time_derivative = (
        secants[i]
        + (slopes[i] - secants[i]) * (1 - u)**(n - 2) * (1 - n*u)
        + (secants[i] - slopes[i + 1]) * u**(n - 2) * (n - 1 - n*u)
    )
    return (
        interpolate(prices, slopes, secants),
        time_derivative,
        interpolate(curvature, slopes_kk, secants_kk),
    )
