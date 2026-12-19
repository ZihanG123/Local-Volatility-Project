"""Optimized and analytical Bézier degree bounds."""
import numpy as np
from scipy.optimize import minimize_scalar

from calibration import V_K, V_K_prime, evaluate_curves, load_c_values


def m_2K_over_second_derivative(
    S0, sigs_nus_compiled, days_to_expiry, strike, maturity_index,
    *, coefficients=None,
):
    """Return ``m_2K / C_KK`` at one strike and one maturity.

    ``maturity_index`` is zero-based. Only the requested strike is evaluated;
    the maturity secants are still formed across all calibrated maturities,
    since the selected maturity's ``m_2K`` depends on its neighboring curves.
    The endpoint and interior formulas match ``_interpolation_terms``.
    """
    days_to_expiry = np.asarray(days_to_expiry, dtype=float)
    maturity_count = len(sigs_nus_compiled)
    if maturity_count != len(days_to_expiry):
        raise ValueError(
            "sigs_nus_compiled and days_to_expiry must have equal lengths"
        )
    if maturity_count < 2:
        raise ValueError("At least two maturities are required")
    if not 0 <= maturity_index < maturity_count:
        raise IndexError(
            f"maturity_index must be between 0 and {maturity_count - 1}"
        )

    left = max(0, maturity_index - 1)
    right = min(maturity_count, maturity_index + 2)
    local_curves = sigs_nus_compiled[left:right]
    local_days_to_expiry = days_to_expiry[left:right]
    local_coefficients = (
        None if coefficients is None else coefficients[left:right]
    )
    curve_data = evaluate_curves(
        S0,
        local_curves,
        np.asarray([strike], dtype=float),
        coefficients=local_coefficients,
    )
    prices, first_derivatives, second_derivatives = (
        values[:, 0] for values in curve_data
    )
    dT = np.diff(local_days_to_expiry)
    if np.any(dT <= 0):
        raise ValueError("days_to_expiry must be strictly increasing")

    A = np.diff(prices) / dT
    A_1 = np.diff(first_derivatives) / dT
    A_2 = np.diff(second_derivatives) / dT
    if maturity_index == 0:
        m_2K = A_2[0] / 2
    elif maturity_index == maturity_count - 1:
        m_2K = A_2[-1] / 2
    else:
        a, b = A[0], A[1]
        a_1, b_1 = A_1[0], A_1[1]
        a_2, b_2 = A_2[0], A_2[1]
        total = a + b
        m_2K = (
            (2 * b * b * a_2 + 2 * a * a * b_2) / total**2
            - 4 * (a * b_1 - b * a_1) ** 2 / total**3
        )
    return float(m_2K / second_derivatives[maturity_index - left])


def _maximize_ratio_on_nu_intervals(
    S0, sigs_nus_compiled, union_nus, days_to_expiry, maturity_index, sign,
    coefficients,
):
    """Maximize ``sign * R`` independently on every union-nu interval."""
    interval_maxima = []
    lower_buffer = 0.1
    kbar = min(
        float(np.asarray(nus, dtype=float)[-1])
        for _, nus in sigs_nus_compiled
    )
    upper_buffer = kbar - lower_buffer

    def objective(strike):
        ratio = m_2K_over_second_derivative(
            S0,
            sigs_nus_compiled,
            days_to_expiry,
            strike,
            maturity_index,
            coefficients=coefficients,
        )
        if not np.isfinite(ratio):
            return np.inf
        return -sign * ratio

    for left, right in zip(union_nus[:-1], union_nus[1:]):
        left = max(float(left), lower_buffer)
        right = min(float(right), upper_buffer)
        if right <= left:
            continue
        result = minimize_scalar(
            objective,
            bounds=(left, right),
            method="bounded",
            options={"xatol": max(1e-10, (right - left) * 1e-8)},
        )
        candidates = [left, right]
        if result.success and np.isfinite(result.x):
            candidates.append(result.x)
        finite_values = [
            sign * m_2K_over_second_derivative(
                S0,
                sigs_nus_compiled,
                days_to_expiry,
                candidate,
                maturity_index,
                coefficients=coefficients,
            )
            for candidate in candidates
        ]
        finite_values = [value for value in finite_values if np.isfinite(value)]
        if finite_values:
            interval_maxima.append(max(finite_values))

    final_max = np.nan if not interval_maxima else float(max(interval_maxima))
    quantity = "R" if sign > 0 else "-R"
    print(
        f"maximize {quantity}: maturity={maturity_index}, "
        f"final max={final_max:.6e}"
    )
    return final_max


def _optimized_interpolation_N(
    S0, sigs_nus_compiled, days_to_expiry
):
    """Compute interpolation exponents from locally optimized R extrema.

    The ratio for maturity ``i`` only depends on its own curve and its
    adjacent maturity curves, so its optimization intervals use that local
    union of nus rather than the union across every maturity.
    """
    maturity_count = len(sigs_nus_compiled)
    coefficients = [
        load_c_values(S0, sigs, nus)
        for sigs, nus in sigs_nus_compiled
    ]
    positive_R = np.empty(maturity_count, dtype=float)
    negative_R = np.empty(maturity_count, dtype=float)
    for maturity_index in range(maturity_count):
        left = max(0, maturity_index - 1)
        right = min(maturity_count, maturity_index + 2)
        local_union_nus = np.unique(np.concatenate([
            np.asarray(nus, dtype=float)
            for _, nus in sigs_nus_compiled[left:right]
        ]))
        positive_R[maturity_index] = _maximize_ratio_on_nu_intervals(
            S0,
            sigs_nus_compiled,
            local_union_nus,
            days_to_expiry,
            maturity_index,
            sign=1.0,
            coefficients=coefficients,
        )
        negative_R[maturity_index] = _maximize_ratio_on_nu_intervals(
            S0,
            sigs_nus_compiled,
            local_union_nus,
            days_to_expiry,
            maturity_index,
            sign=-1.0,
            coefficients=coefficients,
        )

    dT = np.diff(np.asarray(days_to_expiry, dtype=float))
    required_N = np.maximum(
        negative_R[:-1] * dT,
        positive_R[1:] * dT,
    )
    return np.ceil(np.maximum(4.0, required_N)).astype(int)


def _pdf_safe_degree_bound(S0, sigs_nus_compiled, days_to_expiry):
    """Compute the sufficient infinite-tail degree bound from PDF equation (21).

    The common finite point ``B0`` is taken
    to be the largest terminal knot, so every curve is evaluated there using
    its calibrated infinite right tail when necessary.
    """
    maturity_count = len(sigs_nus_compiled)
    if maturity_count < 2:
        empty = np.empty(0, dtype=float)
        return empty, empty, empty

    days_to_expiry = np.asarray(days_to_expiry, dtype=float)
    dT = np.diff(days_to_expiry)
    B0 = max(float(nus[-1]) for _, nus in sigs_nus_compiled)
    coefficients = [
        load_c_values(S0, sigs, nus)
        for sigs, nus in sigs_nus_compiled
    ]

    tail_sigmas = np.asarray([
        float(np.asarray(sigs, dtype=float)[-1])
        for sigs, _ in sigs_nus_compiled
    ])
    min_sigmas = np.asarray([
        np.min(np.asarray(sigs, dtype=float))
        for sigs, _ in sigs_nus_compiled
    ])
    max_sigmas = np.asarray([
        np.max(np.asarray(sigs, dtype=float))
        for sigs, _ in sigs_nus_compiled
    ])
    tail_lambdas = 1.0 / tail_sigmas
    d = np.asarray([
        V_K_prime(
            S0, sigs, nus, *c_vals, np.asarray([0.0]), type="V"
        )[0]
        for (sigs, nus), c_vals in zip(sigs_nus_compiled, coefficients)
    ])
    c_at_B0 = np.asarray([
        V_K(
            S0, sigs, nus, *c_vals, np.asarray([B0]), type="C"
        )[0]
        for (sigs, nus), c_vals in zip(sigs_nus_compiled, coefficients)
    ])

    if (
        not np.all(np.isfinite(d))
        or not np.all(np.isfinite(c_at_B0))
        or np.any(d <= 0.0)
        or np.any(c_at_B0 <= 0.0)
        or np.any(min_sigmas <= 0.0)
        or np.any(tail_sigmas <= 0.0)
    ):
        invalid = np.full(maturity_count - 1, np.nan)
        return invalid, invalid.copy(), invalid.copy()

    L = np.maximum(min_sigmas[:-1] ** -2, min_sigmas[1:] ** -2) * dT
    M = np.empty(maturity_count, dtype=float)
    M[0] = L[0] / 2.0
    M[-1] = L[-1] / 2.0
    if maturity_count > 2:
        M[1:-1] = (
            2.0 * np.maximum(L[:-1], L[1:])
            + (10.0 / 3.0) * (L[:-1] + L[1:])
        )
    Q = M * max_sigmas**2 * np.maximum(1.0 / d, B0 / c_at_B0)

    # Finite-region bounds: Qj, plus the endpoint bounds from equation (20).
    finite_B_minus = Q.copy()
    finite_B_plus = Q.copy()
    finite_B_minus[0] = max(Q[0], 1.0 / (2.0 * dT[0]))
    finite_B_plus[-1] = max(Q[-1], 1.0 / (2.0 * dT[-1]))

    # Tail-only bounds. Endpoint maturities have no additional U bound.
    tail_B_minus = np.zeros(maturity_count, dtype=float)
    tail_B_plus = np.zeros(maturity_count, dtype=float)
    if maturity_count > 2:
        for j in range(1, maturity_count - 1):
            h_minus = dT[j - 1]
            h_plus = dT[j]
            delta_minus = tail_lambdas[j - 1] - tail_lambdas[j]
            delta_plus = tail_lambdas[j] - tail_lambdas[j + 1]
            q0 = c_at_B0[j - 1] / c_at_B0[j]
            v0 = c_at_B0[j + 1] / c_at_B0[j]
            eta = (
                1.0 - q0 / h_minus
                + (v0 - 1.0) / h_plus
            )
            if eta <= 0.0 or not np.isfinite(eta):
                tail_B_minus[j] = np.nan
                tail_B_plus[j] = np.nan
                continue
            D = (
                2.0 * delta_minus * h_minus
                + delta_plus**2 / h_minus
                + 2.0 * delta_plus**2 / h_plus
            )
            H = max(
                (delta_minus + delta_plus) / h_minus,
                delta_plus / h_plus,
            )
            U_plus = (
                2.0 / h_minus
                + delta_plus**2
                + tail_lambdas[j] ** 2
                * (1.0 / (2.0 * h_minus) + 2.0 / h_plus)
            )
            U_minus = (
                2.0 * D * tail_lambdas[j]
                + 1.0 / tail_lambdas[j] ** 2
                * (
                    2.0 * delta_minus**2 / h_minus
                    + 4.0 * H**2 / eta
                )
            )
            tail_B_minus[j] = U_minus
            tail_B_plus[j] = U_plus

    def degrees_from_bounds(B_minus, B_plus):
        required = dT * np.maximum(B_minus[:-1], B_plus[1:])
        if not np.all(np.isfinite(required)):
            return np.full(maturity_count - 1, np.nan)
        return np.floor(np.maximum(4.0, required)).astype(int) + 1

    finite_N = degrees_from_bounds(finite_B_minus, finite_B_plus)
    tail_N = degrees_from_bounds(tail_B_minus, tail_B_plus)
    total_N = np.maximum(finite_N, tail_N)
    return finite_N, tail_N, total_N


def sampled_degrees(ratios, dt):
    """Estimate one degree per maturity interval from the strike grid."""
    bounds = np.maximum(-ratios[:-1].min(axis=1), ratios[1:].max(axis=1)) * dt
    if not np.all(np.isfinite(bounds)):
        raise ValueError("Nonfinite Bézier degree bounds on the supplied strike grid")
    return np.maximum(bounds, 4).astype(int) + 1
