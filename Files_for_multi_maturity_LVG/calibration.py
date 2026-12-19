"""Calibration and evaluation of piecewise hyperbolic-volatility curves."""

import numpy as np

import global_parameters


_MIN_SIGMA = 1e-8
_BISECTION_TOLERANCE = 1e-12


def _propagated_value(sigma, value, slope, distance):
    """Propagate a value/slope pair across one hyperbolic interval."""
    x = distance / sigma
    return value * np.cosh(x) + sigma * slope * np.sinh(x)


def _propagated_slope(sigma, value, slope, distance):
    """Propagate the derivative of a hyperbolic interval."""
    x = distance / sigma
    return value / sigma * np.sinh(x) + slope * np.cosh(x)


def _bisect_monotone(function, low, high, tolerance=_BISECTION_TOLERANCE):
    """Bisect a decreasing scalar function on a bracket."""
    low_value = function(low)
    high_value = function(high)
    if low_value < 0:
        return low
    if high_value > 0:
        return high

    while high - low > tolerance:
        midpoint = 0.5 * (low + high)
        if midpoint == low or midpoint == high:
            break
        if function(midpoint) < 0:
            high = midpoint
        else:
            low = midpoint
    return 0.5 * (low + high)


def load_theta(S, C, K, prev_sigs=None, prev_nus=None):
    """Construct the piecewise sigma and knot arrays for one maturity."""
    # Keep the historical public parameter names for keyword compatibility;
    # use descriptive names internally.
    spot = float(S)
    call_prices = np.asarray(C, dtype=float)
    strikes = np.asarray(K, dtype=float)
    Kbar = strikes[-1]
    Kmin = strikes[0]
    prev_c_vals1, prev_c_vals2 = None, None
    if prev_sigs is not None:
        prev_c_vals1, prev_c_vals2 = load_c_values(spot, prev_sigs, prev_nus)

    def sigma_hat(value, slope, first_distance, second_distance, target):
        def objective(sigma):
            value_at_first = _propagated_value(
                sigma, value, slope, first_distance
            )
            slope_at_first = _propagated_slope(
                sigma, value, slope, first_distance
            )
            return value_at_first + slope_at_first * second_distance - target

        low = _MIN_SIGMA
        high = 1.0
        while objective(high) > 0:
            high *= 2
        return _bisect_monotone(objective, low, high)

    def sigma_tilde(sigma, value, slope, first_distance, second_distance, target):
        value_at_first = _propagated_value(
            sigma, value, slope, first_distance
        )
        slope_at_first = _propagated_slope(
            sigma, value, slope, first_distance
        )

        def objective(next_sigma):
            return _propagated_value(
                next_sigma,
                value_at_first,
                slope_at_first,
                second_distance,
            ) - target

        low = _MIN_SIGMA
        high = 1.0
        while objective(high) > 0:
            high *= 2
        return _bisect_monotone(objective, low, high)

    def calibrate_two_sigmas(value, slope, first_distance, second_distance, target, target_slope):
        def objective(sigma):
            next_sigma = sigma_tilde(
                sigma, value, slope, first_distance, second_distance, target
            )
            value_at_first = _propagated_value(
                sigma, value, slope, first_distance
            )
            slope_at_first = _propagated_slope(
                sigma, value, slope, first_distance
            )
            return target_slope - _propagated_slope(
                next_sigma,
                value_at_first,
                slope_at_first,
                second_distance,
            )

        low = sigma_hat(value, slope, first_distance, second_distance, target)
        high = low + 1
        while objective(high) > 0:
            high *= 2
        result = _bisect_monotone(objective, low, high)
        return result, sigma_tilde(
            result, value, slope, first_distance, second_distance, target
        )

    def calibrate_three_sigmas(value, slope, first_distance, second_distance,
                               third_distance, intermediate_value, target,
                               target_slope):
        sigma1 = sigma_hat(
            value, slope, first_distance, second_distance, intermediate_value
        )
        value_at_first = _propagated_value(
            sigma1, value, slope, first_distance
        )
        slope_at_first = _propagated_slope(
            sigma1, value, slope, first_distance
        )
        sigma2, sigma3 = calibrate_two_sigmas(
            value_at_first,
            slope_at_first,
            second_distance,
            third_distance,
            target,
            target_slope,
        )
        return sigma1, sigma2, sigma3

    def previous_V(strike):
        return V_K(
            spot,
            prev_sigs,
            prev_nus,
            prev_c_vals1,
            prev_c_vals2,
            np.array([strike]),
        )[0]

    def intersection_objective(K_value, A, B, x, side="left"):
        if side == "left":
            return (
                A
                + B * (x - K_value)
                - previous_V(x)
            )
        else:
            return (
                A
                + B * (x - K_value)
                - previous_V(Kbar - x)
            )

    i0 = np.searchsorted(strikes, spot)
    Lt1 = (
        call_prices[i0 - 1]
        + (spot - strikes[i0 - 1])
        * (call_prices[i0 - 1] - call_prices[i0 - 2])
        / (strikes[i0 - 1] - strikes[i0 - 2])
    )
    Lt2 = (
        call_prices[i0]
        + (spot - strikes[i0]) * (call_prices[i0 + 1] - call_prices[i0])
        / (strikes[i0 + 1] - strikes[i0])
    )
    Lt = max(Lt1, Lt2)
    Ut = (
        call_prices[i0 - 1] * (strikes[i0] - spot)
        / (strikes[i0] - strikes[i0 - 1])
        + call_prices[i0] * (spot - strikes[i0 - 1])
        / (strikes[i0] - strikes[i0 - 1])
    )
    Vtemp = 0.5 * Lt + 0.5 * Ut

    left_knots = np.concatenate((strikes[:i0], [spot]))
    left_values = np.concatenate(
        (call_prices[:i0] - spot + strikes[:i0], [Vtemp])
    )
    right_knots = np.concatenate(
        (Kbar - strikes[i0:][::-1], [Kbar - spot])
    )
    right_values = np.concatenate((call_prices[i0:][::-1], [Vtemp]))

    def calibrate_interval(K0, K1, A, V, B, B1, side="left"):
        nu = []
        sigmas = []
        flag = False
        if prev_sigs is not None:
            cross1 = _bisect_monotone(
                lambda x: intersection_objective(K0, A, B, x, side=side),
                K0 + 1e-8,
                K1 - 1e-8,
            )
            cross2 = _bisect_monotone(
                lambda x: -intersection_objective(K1, V, B1, x, side=side),
                K0 + 1e-8,
                K1 - 1e-8,
            )
            flag = cross1 < cross2
        if flag:
            w1 = min((K1 - K0) / 3, cross1 - K0)
            w2 = max((K1 - K0) * 2 / 3, cross2 - K0)
            W = V + B1 * (w2 + K0 - K1)
            sigma1, sigma2, sigma3 = calibrate_three_sigmas(
                A, B, w1, w2 - w1, K1 - K0 - w2, W, V, B1
            )
            nu.extend((K0, K0 + w1, K0 + w2))
            sigmas.extend((sigma1, sigma2, sigma3))
        else:
            w = (V + B * K0 - A - B1 * K1) / (B - B1)
            sigma1, sigma2 = calibrate_two_sigmas(
                A, B, w - K0, K1 - w, V, B1
            )
            nu.extend((K0, w))
            sigmas.extend((sigma1, sigma2))
        return nu, sigmas

    def interpolate_side(K_values, V_values, side="left"):
        nu = []
        sigmas = []
        if side == "right":
            B = 0.5 * (V_values[1] - V_values[0]) / (K_values[1] - K_values[0])
        else:
            B = 0.5 * (V_values[0]/ K_values[0]) + 0.5 * (V_values[1] - V_values[0]) / (K_values[1] - K_values[0])

        if side == "right":
            final_sigma = V_values[0] * global_parameters.alpha * (global_parameters.s**(global_parameters.alpha-1)) / (B * Kbar)
            if prev_sigs is not None: 
                final_sigma = max(final_sigma, prev_sigs[-1])
                B = min(B, V_values[0] * global_parameters.alpha * (global_parameters.s**(global_parameters.alpha-1)) / (prev_sigs[-1] * Kbar))
        else: 
            final_sigma = global_parameters.alpha * (global_parameters.s**(global_parameters.alpha-1)) / ((B * Kmin / V_values[0]) - 1)
            if prev_sigs is not None: 
                final_sigma = max(final_sigma, prev_sigs[0])
                B = min(B, (V_values[0] / Kmin) * (1 + global_parameters.alpha * (global_parameters.s**(global_parameters.alpha-1)) / prev_sigs[0]))

        A = V_values[0]
        V1 = V_values[1]
        V2 = V_values[2]

        for i in range(len(K_values) - 2):
            K0 = K_values[i]
            K1 = K_values[i + 1]
            K2 = K_values[i + 2]
            h_left = K1 - K0
            h_right = K2 - K1
            s_left = (V1 - A) / h_left
            s_right = (V2 - V1) / h_right
            B1 = (h_right * s_left + h_left * s_right) / (h_left + h_right)
            nus_new, sigmas_new = calibrate_interval(
                K0, K1, A, V1, B, B1, side=side
            )
            nu.extend(nus_new)
            sigmas.extend(sigmas_new)
            B = B1
            A = V1
            V1 = V2
            if i + 3 < len(V_values): V2 = V_values[i + 3]
        return nu, sigmas, B, final_sigma

    nu1, sigmas1, B1_last, final_sigma_left = interpolate_side(
        left_knots, left_values, side="left"
    )
    nu2, sigmas2, B2_last, final_sigma_right = interpolate_side(
        right_knots, right_values, side="right"
    )
    # print(nu2, sigmas2, B2_last, final_sigma)
    delta1 = 0.5
    rho = (
        delta1
        + delta1 * (right_values[-2] - right_values[-1])
        / (right_knots[-1] - right_knots[-2])
        + (1.0 - delta1) * (left_values[-1] - left_values[-2])
        / (left_knots[-1] - left_knots[-2])
    )

    nus_new, sigmas_new = calibrate_interval(
        left_knots[-2], left_knots[-1], left_values[-2], left_values[-1],
        B1_last, rho, side="left"
    )
    nu1.extend(nus_new)
    sigmas1.extend(sigmas_new)

    nus_new, sigmas_new = calibrate_interval(
        right_knots[-2], right_knots[-1], right_values[-2], right_values[-1],
        B2_last, 1 - rho, side="right"
    )
    nu2.extend(nus_new)
    sigmas2.extend(sigmas_new)

    # ``final_sigma`` is a scalar endpoint value; make it one-dimensional so
    # it can be concatenated with the calibrated sigma arrays.
    # ``final_sigma_left`` replaces the first left-interior sigma: both
    # There is one sigma for each interval, plus the final right-tail sigma.
    # Therefore nus has one fewer entry than sigs.
    sigs = np.concatenate([
        [final_sigma_left],
        sigmas1,
        sigmas2[::-1],
        [final_sigma_right],
    ])
    nus = np.concatenate([nu1, [spot], Kbar - np.array(nu2[::-1])])
    if len(sigs) != len(nus) + 1:
        raise ValueError(
            "load_theta produced mismatched sigmas and knots: "
            f"len(sigs)={len(sigs)}, len(nus)={len(nus)}"
        )
    return sigs, nus


def load_c_values(S0, sigs, nus):
    if len(sigs) != len(nus) + 1:
        raise ValueError(
            "sigs must have exactly one more entry than nus in load_c_values: "
            f"len(sigs)={len(sigs)}, len(nus)={len(nus)}"
        )
    R1 = np.searchsorted(nus, S0)
    nus1, sigs1 = nus[: R1 + 1], sigs[:R1+1]
    nus2, sigs2 = nus[R1:], sigs[R1 + 1:]

    # c_vals1[0] belongs to the normalized left-tail representation.  Each
    # subsequent pair is anchored at the right endpoint of its interval:
    # c_vals1[i + 1] controls [nus1[i], nus1[i + 1]].
    c_vals1 = [np.array([1.0, 0.0])]
    left_tail_slope = (
        1.0 / nus1[0]
        * (
            1.0
            + global_parameters.alpha
            * global_parameters.s ** (global_parameters.alpha - 1)
            / sigs1[0]
        )
    )

    for i in range(len(sigs1) - 1):
        A = c_vals1[i][0] + c_vals1[i][1]
        if i == 0:
            B = left_tail_slope
        else:
            B = (c_vals1[i][0] - c_vals1[i][1]) / sigs1[i]
        sigma = sigs1[i + 1]
        dist = nus1[i + 1] - nus1[i]
        x = dist / sigma
        cosh_x, sinh_x = np.cosh(x), np.sinh(x)
        propagated_value = A * cosh_x + sigma * B * sinh_x
        propagated_slope = (A / sigma) * sinh_x + B * cosh_x
        c_vals1.append(
            np.array([
                0.5 * (propagated_value + sigma * propagated_slope),
                0.5 * (propagated_value - sigma * propagated_slope),
            ])
        )

    c_vals2 = [None] * len(sigs2)
    # Normalize the right-tail boundary point to one.  The tail slope is
    # supplied separately below when propagating to the previous coefficient;
    # it is not encoded in this terminal normalization pair.
    c_vals2[-1] = np.array([1, 0])

    for i in range(len(sigs2) - 1, 0, -1):
        A = c_vals2[i][0] + c_vals2[i][1]
        if i == len(sigs2) - 1:
            # The PDF tail derivative is negative in increasing original K.
            # The backward recurrence below expects that original-K slope.
            B = -global_parameters.alpha * (
                global_parameters.s ** (global_parameters.alpha - 1)
            ) / (sigs2[-1] * nus2[-1])
        else:
            B = (1 / sigs2[i]) * (-c_vals2[i][0] + c_vals2[i][1])
        dist = nus2[i] - nus2[i - 1]
        sigma = sigs2[i - 1]
        x = dist / sigma
        cosh_x, sinh_x = np.cosh(x), np.sinh(x)
        propagated_value = A * cosh_x - sigma * B * sinh_x
        propagated_slope = -(A / sigma) * sinh_x + B * cosh_x
        c_vals2[i - 1] = np.array([
            0.5 * (propagated_value - sigma * propagated_slope),
            0.5 * (propagated_value + sigma * propagated_slope),
        ])

    c_vals1_tensor = np.stack(c_vals1)
    c_vals2_tensor = np.stack(c_vals2)
    # The final left pair is anchored at S0, so its sum and derivative are
    # directly the value and slope at the right endpoint.
    v1 = c_vals1_tensor[-1, 0] + c_vals1_tensor[-1, 1]
    Dk_v1 = (c_vals1_tensor[-1, 0] - c_vals1_tensor[-1, 1]) / sigs1[-1]
    v2 = c_vals2_tensor[0, 0] + c_vals2_tensor[0, 1]
    Dk_v2 = (1 / sigs2[0]) * (-c_vals2_tensor[0, 0] + c_vals2_tensor[0, 1])
    denom = Dk_v1 * v2 - v1 * Dk_v2
    lam1, lam2 = v2 / denom, v1 / denom
    return c_vals1_tensor * lam1, c_vals2_tensor * lam2


def _interior_V_and_prime(S0, sigs, nus, c_v1, c_v2, strikes):
    """Evaluate the interpolated interior V and its strike derivative."""
    strikes = np.asarray(strikes, dtype=float)
    R1 = np.searchsorted(nus, S0)
    nus1, sigs1 = nus[: R1 + 1], sigs[:R1+1]
    nus2, sigs2 = nus[R1:], sigs[R1 + 1:]

    values = np.empty(strikes.shape, dtype=float)
    derivatives = np.empty(strikes.shape, dtype=float)
    left = strikes < S0

    if np.any(left):
        left_strikes = strikes[left]
        interval = np.clip(
            np.searchsorted(nus1, left_strikes, side="right") - 1,
            0,
            len(c_v1) - 2,
        )
        c_index = interval + 1
        dist = left_strikes - nus1[c_index]
        sigma = sigs1[c_index]
        x = dist / sigma
        cosh_x, sinh_x = np.cosh(x), np.sinh(x)
        c_sum = c_v1[c_index, 0] + c_v1[c_index, 1]
        c_difference = c_v1[c_index, 0] - c_v1[c_index, 1]
        values[left] = c_sum * cosh_x + c_difference * sinh_x
        derivatives[left] = (
            c_difference * cosh_x + c_sum * sinh_x
        ) / sigma

    if np.any(~left):
        right_strikes = strikes[~left]
        idx = np.searchsorted(nus2, right_strikes, side="right")
        dist = right_strikes - nus2[idx - 1]
        sigma = sigs2[idx - 1]
        x = dist / sigma
        cosh_x, sinh_x = np.cosh(x), np.sinh(x)
        c_sum = c_v2[idx - 1, 0] + c_v2[idx - 1, 1]
        c_difference = c_v2[idx - 1, 1] - c_v2[idx - 1, 0]
        values[~left] = c_sum * cosh_x + c_difference * sinh_x
        derivatives[~left] = (c_difference * cosh_x + c_sum * sinh_x) / sigma

    return values, derivatives


def _shifted_log_weibull_terms(z, sigma):
    """Return the PDF's shifted log-Weibull exponent and z-derivative.

    For ``z >= 0`` the PDF defines

        H(z)   = ((s + z)**alpha - s**alpha) / sigma,
        H_z(z) = alpha * (s + z)**(alpha - 1) / sigma.

    ``z`` is the outward log-distance from the relevant boundary: ``log(K/Kbar)``
    on the right and ``log(Kmin/K)`` on the left.
    """
    z = np.asarray(z, dtype=float)
    alpha = float(global_parameters.alpha)
    s = float(global_parameters.s)
    sigma = np.asarray(sigma, dtype=float)
    if np.any(z < 0):
        raise ValueError("The shifted log-Weibull distance z must be non-negative")
    if np.any(sigma <= 0):
        raise ValueError("The shifted log-Weibull decay parameter sigma must be positive")

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        # This is ((s + z)**alpha - s**alpha) / sigma, evaluated with
        # expm1/log1p to preserve precision when z is close to zero.
        H = s**alpha * np.expm1(alpha * np.log1p(z / s)) / sigma
        H_prime = alpha * np.power(s + z, alpha - 1) / sigma
    return H, H_prime


def _shifted_log_weibull_second_derivative(z, sigma):
    """Return the second derivative of the tail exponent with respect to z."""
    z = np.asarray(z, dtype=float)
    alpha = float(global_parameters.alpha)
    s = float(global_parameters.s)
    sigma = np.asarray(sigma, dtype=float)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        return (
            alpha
            * (alpha - 1.0)
            * np.power(s + z, alpha - 2.0)
            / sigma
        )


def V_K(S0, sigs, nus, c_v1, c_v2, strikes, type="V"):
    """Evaluate V or C, including the shifted log-Weibull tails.

    ``sigs[0]`` controls the left tail below ``Kmin=nus[0]`` and
    ``sigs[-1]`` controls the right tail above ``Kbar=nus[-1]``.
    """
    strikes = np.asarray(strikes, dtype=float)
    if np.any(strikes < 0):
        raise ValueError("Strikes must be non-negative.")

    Kmin, Kbar = nus[0], nus[-1]
    values = np.empty(strikes.shape, dtype=float)
    interior = (strikes >= Kmin) & (strikes <= Kbar)
    if np.any(interior):
        values[interior], _ = _interior_V_and_prime(
            S0, sigs, nus, c_v1, c_v2, strikes[interior]
        )
        if type == "C":
            values[interior] += np.maximum(S0 - strikes[interior], 0.0)

    # The tail is attached to the call value at Kmin/Kbar.  V is the put
    # value on the left and the call value on the right.
    boundary = np.array([Kmin, Kbar], dtype=float)
    boundary_V, _ = _interior_V_and_prime(
        S0, sigs, nus, c_v1, c_v2, boundary
    )
    c_right = boundary_V[1]

    left_tail = strikes < Kmin
    if np.any(left_tail):
        K = strikes[left_tail]
        tail_sigma = sigs[0]
        positive_K = np.maximum(K, np.finfo(float).tiny)
        z = np.log(Kmin) - np.log(positive_K)
        H, _ = _shifted_log_weibull_terms(z, tail_sigma)
        with np.errstate(over="ignore", invalid="ignore"):
            put = (boundary_V[0] * K / Kmin) * np.exp(-H)
        put = np.where(K == 0, 0.0, put)
        values[left_tail] = put
        if type == "C":
            values[left_tail] += S0 - K

    right_tail = strikes > Kbar
    if np.any(right_tail):
        K = strikes[right_tail]
        z = np.log(K) - np.log(Kbar)
        H, _ = _shifted_log_weibull_terms(z, sigs[-1])
        with np.errstate(over="ignore", invalid="ignore"):
            values[right_tail] = c_right * np.exp(-H)

    return values


def V_K_prime(S0, sigs, nus, c_v1, c_v2, strikes, type="V"):
    """Evaluate strike derivatives of V or C, including both tail regimes."""
    strikes = np.asarray(strikes, dtype=float)
    if np.any(strikes < 0):
        raise ValueError("Strikes must be non-negative.")

    Kmin, Kbar = nus[0], nus[-1]
    values = np.empty(strikes.shape, dtype=float)
    interior = (strikes >= Kmin) & (strikes <= Kbar)
    if np.any(interior):
        _, values[interior] = _interior_V_and_prime(
            S0, sigs, nus, c_v1, c_v2, strikes[interior]
        )
        if type == "C":
            values[interior & (strikes < S0)] -= 1

    boundary = np.array([Kmin, Kbar], dtype=float)
    boundary_V, _ = _interior_V_and_prime(
        S0, sigs, nus, c_v1, c_v2, boundary
    )
    c_right = boundary_V[1]

    left_tail = strikes < Kmin
    if np.any(left_tail):
        K = strikes[left_tail]
        positive_K = np.maximum(K, np.finfo(float).tiny)
        H, H_prime = _shifted_log_weibull_terms(
            np.log(Kmin / positive_K), sigs[0]
        )
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            put_prime = (boundary_V[0] / Kmin) * np.exp(-H) * (1 + H_prime)
        put_prime = np.where(K == 0, 0.0, put_prime)
        values[left_tail] = put_prime
        if type == "C":
            values[left_tail] -= 1

    right_tail = strikes > Kbar
    if np.any(right_tail):
        K = strikes[right_tail]
        H, H_prime = _shifted_log_weibull_terms(
            np.log(K / Kbar), sigs[-1]
        )
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            values[right_tail] = -c_right * np.exp(-H) * H_prime / K

    return values


def V_K_double_prime(S0, sigs, nus, c_v1, c_v2, strikes, type="V"):
    """Evaluate the second strike derivative of V or C.

    On each finite interval the interpolant satisfies ``V'' = V / sigma**2``.
    The left and right tails use the shifted log-Weibull second derivative.
    At ``S0`` the call's intrinsic term has a kink; this function returns the
    smooth time-value curvature selected by the interior interval convention.
    """
    strikes = np.asarray(strikes, dtype=float)
    if np.any(strikes < 0):
        raise ValueError("Strikes must be non-negative.")

    Kmin, Kbar = nus[0], nus[-1]
    values = np.empty(strikes.shape, dtype=float)
    interior = (strikes >= Kmin) & (strikes <= Kbar)

    if np.any(interior):
        interior_strikes = strikes[interior]
        interior_values, _ = _interior_V_and_prime(
            S0, sigs, nus, c_v1, c_v2, interior_strikes
        )
        R1 = np.searchsorted(nus, S0)
        nus1 = nus[: R1 + 1]
        sigs1 = sigs[: R1 + 1]
        nus2 = nus[R1:]
        sigs2 = sigs[R1 + 1:]
        left = interior_strikes < S0
        interval_sigmas = np.empty(interior_strikes.shape, dtype=float)

        if np.any(left):
            left_interval = np.clip(
                np.searchsorted(nus1, interior_strikes[left], side="right") - 1,
                0,
                len(c_v1) - 2,
            )
            interval_sigmas[left] = sigs1[left_interval + 1]
        if np.any(~left):
            right_interval = np.searchsorted(
                nus2, interior_strikes[~left], side="right"
            ) - 1
            interval_sigmas[~left] = sigs2[right_interval]

        values[interior] = interior_values / interval_sigmas**2

    boundary = np.array([Kmin, Kbar], dtype=float)
    boundary_V, _ = _interior_V_and_prime(
        S0, sigs, nus, c_v1, c_v2, boundary
    )
    c_right = boundary_V[1]
    left_tail = strikes < Kmin
    if np.any(left_tail):
        K = strikes[left_tail]
        positive_K = np.maximum(K, np.finfo(float).tiny)
        z = np.log(Kmin / positive_K)
        H, H_prime = _shifted_log_weibull_terms(z, sigs[0])
        H_second = _shifted_log_weibull_second_derivative(z, sigs[0])
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            put = (boundary_V[0] * K / Kmin) * np.exp(-H)
            values[left_tail] = (
                put
                / positive_K**2
                * (H_prime * (1.0 + H_prime) - H_second)
            )
        values[left_tail] = np.where(K == 0, 0.0, values[left_tail])

    right_tail = strikes > Kbar
    if np.any(right_tail):
        K = strikes[right_tail]
        z = np.log(K / Kbar)
        H, H_prime = _shifted_log_weibull_terms(z, sigs[-1])
        H_second = _shifted_log_weibull_second_derivative(z, sigs[-1])
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            right_value = c_right * np.exp(-H)
            values[right_tail] = (
                right_value
                / K**2
                * (H_prime * (1.0 + H_prime) - H_second)
            )

    return values


def find_min_C2K(S0, sigs_nus_compiled):
    minima = []
    for sigs, nus in sigs_nus_compiled:
        sigs = np.asarray(sigs, dtype=float)
        nus = np.asarray(nus, dtype=float)
        c_v1, c_v2 = load_c_values(S0, sigs, nus)
        curvature = V_K_double_prime(
            S0, sigs, nus, c_v1, c_v2, nus, type="V"
        )
        minima.append(np.nanmin(curvature))

    return np.asarray(minima, dtype=float)


def evaluate_curves(S0, curves, strikes, coefficients=None):
    """Evaluate each maturity once; arrays have shape (maturities, strikes)."""
    if coefficients is None:
        coefficients = [
            load_c_values(S0, sigs, nus) for sigs, nus in curves
        ]
    if len(coefficients) != len(curves):
        raise ValueError("coefficients and curves must have equal lengths")

    prices, first_derivatives, second_derivatives = [], [], []
    for (sigs, nus), curve_coefficients in zip(curves, coefficients):
        price = V_K(
            S0, sigs, nus, *curve_coefficients, strikes, type="C"
        )
        prices.append(price)
        first_derivatives.append(
            V_K_prime(
                S0, sigs, nus, *curve_coefficients, strikes, type="C"
            )
        )
        second_derivatives.append(
            V_K_double_prime(
                S0, sigs, nus, *curve_coefficients, strikes, type="C"
            )
        )
    return tuple(np.asarray(values) for values in
                 (prices, first_derivatives, second_derivatives))

