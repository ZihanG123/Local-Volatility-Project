from calibration import V_K
from calibration import V_K_prime
import numpy as np
from calibration import load_c_values
import global_parameters

try:
    from _optimization_cpp import coordinate_descent as _native_coordinate_descent
except ImportError:
    _native_coordinate_descent = None

def sigma_hat_endpoints(sigs, nus):
    """Return the PDF's boundary-curvature sigma-hat coordinates."""
    sigs = np.asarray(sigs, dtype=float)
    nus = np.asarray(nus, dtype=float)
    alpha = global_parameters.alpha
    s = global_parameters.s
    A = alpha**2 * s ** (2 * alpha - 2)
    B = alpha * s ** (alpha - 2) * (s - alpha + 1)
    denominators = np.asarray([
        A + B * sigs[0],
        A + B * sigs[-1],
    ])
    if np.any(denominators <= 0):
        raise ValueError("Endpoint sigma is outside the convexity domain")
    return np.asarray([
        nus[0] * sigs[0] / np.sqrt(denominators[0]),
        nus[-1] * sigs[-1] / np.sqrt(denominators[1]),
    ])


def sigma_coordinates(sigs, nus):
    """Return sigmas with only the two tail entries converted to sigma-hat."""
    sigmas = np.asarray(sigs, dtype=float).copy()
    sigmas[[0, -1]] = sigma_hat_endpoints(sigmas, nus)
    return sigmas


def left_sigma_hat_lower_bound(nus, c_vals):
    """Return the PDF lower bound preventing a positive left-tail slope."""
    Kmin = float(nus[0])
    time_value = float(c_vals[0][0, 0])
    v = time_value / Kmin
    alpha = global_parameters.alpha
    s = global_parameters.s
    factor = (1.0 - v) * (1.0 - v * (alpha - 1.0) / s)
    if not (0.0 < v < 1.0 and factor > 0.0):
        return np.inf
    return Kmin * v / np.sqrt(factor)


def objective(sigs, nus):
    return np.sum(np.diff(sigma_coordinates(sigs, nus))**2)


def _diagnose_market_constraints(S0, sigs_nus_compiled, bid_ask_compiled):
    """Print detailed diagnostics for initial market-constraint failures."""
    print("Initial market-constraint diagnostics:")
    for maturity, ((sigs, nus), bid_ask) in enumerate(
        zip(sigs_nus_compiled, bid_ask_compiled), start=1
    ):
        try:
            c_vals = load_c_values(S0, sigs, nus)
            model_values = V_K(
                S0,
                sigs,
                nus,
                c_vals[0],
                c_vals[1],
                bid_ask[:, 0],
                type="C",
            )
            lower = bid_ask[:, 1]
            upper = bid_ask[:, 2]
            below = model_values < lower
            above = model_values > upper
            nonfinite = ~np.isfinite(model_values)
            invalid = below | above | nonfinite

            print(
                f"  Maturity {maturity}: "
                f"K range=[{nus[0]:.8g}, {nus[-1]:.8g}], "
                f"sigma range=[{np.min(sigs):.8g}, {np.max(sigs):.8g}], "
                f"invalid points={np.count_nonzero(invalid)}/{len(model_values)}"
            )
            print(
                f"    tails: V(Kmin)={c_vals[0][0, 0]:.8g}, "
                f"V(Kbar)={c_vals[1][-1, 0]:.8g}, "
                f"finite model={np.all(np.isfinite(model_values))}"
            )

            if np.any(invalid):
                violation = np.maximum(lower - model_values, model_values - upper)
                violation[nonfinite] = np.inf
                worst = np.argsort(np.where(np.isfinite(violation), violation, np.inf))[::-1]
                printed = 0
                for row in worst:
                    if not invalid[row]:
                        continue
                    direction = "nonfinite"
                    if below[row]:
                        direction = "below bid"
                    elif above[row]:
                        direction = "above ask"
                    print(
                        f"    {direction}: K={bid_ask[row, 0]:.8g}, "
                        f"model={model_values[row]:.8g}, "
                        f"bid={lower[row]:.8g}, ask={upper[row]:.8g}, "
                        f"difference={violation[row]:.8g}"
                    )
                    printed += 1
                    if printed == 10:
                        break
        except Exception as diagnostic_error:
            print(
                f"  Maturity {maturity}: diagnostic evaluation failed: "
                f"{diagnostic_error}"
            )


def coordinate_descent(
    S0,
    sigs_nus_compiled,
    bid_ask_compiled,
    num_iterations=1,
    num_indices=1,
    num_strikes=75,
):
    """Run the native constrained coordinate-descent optimizer."""
    if _native_coordinate_descent is None:
        raise ImportError(
            "The native CCD optimizer is unavailable. Build the "
            "_optimization_cpp extension before running coordinate_descent."
        )
    try:
        native_result = _native_coordinate_descent(
            S0,
            sigs_nus_compiled,
            bid_ask_compiled,
            num_iterations=num_iterations,
            num_indices=num_indices,
            num_strikes=num_strikes,
            alpha=global_parameters.alpha,
            s=global_parameters.s,
        )
    except ValueError:
        _diagnose_market_constraints(S0, sigs_nus_compiled, bid_ask_compiled)
        raise

    return [
        (np.asarray(sigs, dtype=float), np.asarray(nus, dtype=float))
        for sigs, nus in native_result
    ]


def coordinate_descent_compiled(
    S0,
    sigs_nus_compiled,
    bid_ask_compiled,
    num_iterations=1,
    num_indices=1,
    num_strikes=75,
):
    """Backward-compatible name for the native CCD optimizer."""
    return coordinate_descent(
        S0,
        sigs_nus_compiled,
        bid_ask_compiled,
        num_iterations=num_iterations,
        num_indices=num_indices,
        num_strikes=num_strikes,
    )


def add_nus_uniform(sigs, nus, max_num=1000):
    """Bisect the widest intervals until the knot count reaches ``max_num``.

    Curves use one sigma per knot, with the final sigma representing the
    right-hand tail, so ``sigs`` has one more entry than ``nus``.
    """
    sigs = np.asarray(sigs, dtype=float).copy()
    nus = np.asarray(nus, dtype=float).copy()
    if sigs.size != nus.size + 1:
        raise ValueError("sigs must have exactly one more entry than nus")

    while sigs.size < max_num:
        interval = int(np.argmax(np.diff(nus)))
        midpoint = 0.5 * (nus[interval] + nus[interval + 1])
        nus = np.insert(nus, interval + 1, midpoint)
        sigs = np.insert(sigs, interval + 1, sigs[interval])
    return sigs, nus

def generate_lower_bound(S0, sigs, nus, c_v1, c_v2, num_strikes = 200):
    strikes = np.linspace(nus[0], nus[-1], num_strikes)
    values = V_K(S0, sigs, nus, c_v1, c_v2, strikes, type="C")
    slopes = V_K_prime(S0, sigs, nus, c_v1, c_v2, strikes, type="C")

    slope_differences = slopes[:-1] - slopes[1:]

    intersection_strikes = (
        values[1:]
        - values[:-1]
        + slopes[:-1] * strikes[:-1]
        - slopes[1:] * strikes[1:]
    ) / slope_differences
    intersection_values = values[:-1] + slopes[:-1] * (
        intersection_strikes - strikes[:-1]
    )
    lower_bound = np.column_stack((intersection_strikes, intersection_values))
    return lower_bound

def check_monotonicity(
    S0,
    sigs_nus_compiled,
    c_vals_compiled,
    lower_bounds_compiled,
    test_sigs,
    test_nus,
    test_c_vals,
    index,
    num_strikes=200,
):
    # The tail constraints must be checked at both domain endpoints.  The
    # first coefficient of the first left-tail entry and the first
    # coefficient of the last right-tail entry are the time values at Kmin
    # and Kbar, respectively.
    def tail_time_values(c_vals):
        c_vals_left, c_vals_right = c_vals
        return np.asarray([
            c_vals_left[0, 0],
            c_vals_right[-1, 0],
        ])

    candidate_sigma_hat = sigma_hat_endpoints(test_sigs, test_nus)
    if candidate_sigma_hat[0] < left_sigma_hat_lower_bound(
        test_nus, test_c_vals
    ):
        return False, None

    candidate_lower_bound = None
    if len(sigs_nus_compiled) > 1:
        candidate_lower_bound = generate_lower_bound(
            S0,
            test_sigs,
            test_nus,
            test_c_vals[0],
            test_c_vals[1],
            num_strikes=num_strikes,
        )

    if index > 0:
        previous_sigs, previous_nus = sigs_nus_compiled[index - 1]
        previous_tail_values = tail_time_values(c_vals_compiled[index - 1])
        candidate_tail_values = tail_time_values(test_c_vals)
        if (
            not np.all(np.isfinite(previous_tail_values))
            or not np.all(np.isfinite(candidate_tail_values))
            or np.any(previous_tail_values > candidate_tail_values)
            or np.any(
                sigma_hat_endpoints(previous_sigs, previous_nus)
                > sigma_hat_endpoints(test_sigs, test_nus)
            )
        ):
            return False, candidate_lower_bound
        previous_values = V_K(
            S0,
            previous_sigs,
            previous_nus,
            c_vals_compiled[index - 1][0],
            c_vals_compiled[index - 1][1],
            candidate_lower_bound[:, 0],
            type="C",
        )
        if not np.all(previous_values <= candidate_lower_bound[:, 1]):
            return False, candidate_lower_bound

    if index < len(sigs_nus_compiled) - 1:
        next_sigs, next_nus = sigs_nus_compiled[index + 1]
        next_tail_values = tail_time_values(c_vals_compiled[index + 1])
        candidate_tail_values = tail_time_values(test_c_vals)
        if (
            not np.all(np.isfinite(candidate_tail_values))
            or not np.all(np.isfinite(next_tail_values))
            or np.any(candidate_tail_values > next_tail_values)
            or np.any(
                sigma_hat_endpoints(test_sigs, test_nus)
                > sigma_hat_endpoints(next_sigs, next_nus)
            )
        ):
            return False, candidate_lower_bound
        next_lower_bound = lower_bounds_compiled[index + 1]
        candidate_values = V_K(
            S0,
            test_sigs,
            test_nus,
            test_c_vals[0],
            test_c_vals[1],
            next_lower_bound[:, 0],
            type="C",
        )
        if not np.all(candidate_values <= next_lower_bound[:, 1]):
            return False, candidate_lower_bound

    return True, candidate_lower_bound

def prepare_curve_data(S0, sigs_nus_compiled, num_strikes):
    c_vals_compiled = [
        load_c_values(S0, sigs, nus)
        for sigs, nus in sigs_nus_compiled
    ]
    lower_bounds_compiled = [
        generate_lower_bound(
            S0,
            sigs,
            nus,
            c_vals[0],
            c_vals[1],
            num_strikes=num_strikes,
        )
        for (sigs, nus), c_vals in zip(
            sigs_nus_compiled, c_vals_compiled
        )
    ]
    return c_vals_compiled, lower_bounds_compiled

_MAX_GRID_STRIKES = 10_000


def _grid_is_monotone(S0, sigs_nus_compiled, num_strikes, *, stage, diagnose):
    c_vals_compiled, lower_bounds = prepare_curve_data(
        S0, sigs_nus_compiled, num_strikes
    )
    monotonicity_results = [
        check_monotonicity(
            S0,
            sigs_nus_compiled,
            c_vals_compiled,
            lower_bounds,
            sigs,
            nus,
            c_vals,
            index,
            num_strikes=num_strikes,
        )
        for index, ((sigs, nus), c_vals) in enumerate(
            zip(sigs_nus_compiled, c_vals_compiled)
        )
    ]
    failed_maturities = [
        index + 1
        for index, (is_monotonic, _) in enumerate(monotonicity_results)
        if not is_monotonic
    ]
    if failed_maturities and diagnose:
        print(f"{stage} monotonicity diagnostics ({num_strikes} strikes):")
        for index, ((sigs, nus), c_vals) in enumerate(
            zip(sigs_nus_compiled, c_vals_compiled)
        ):
            candidate_lower_bound = lower_bounds[index]
            checks = []
            if index > 0:
                previous_sigs, previous_nus = sigs_nus_compiled[index - 1]
                previous_values = V_K(
                    S0,
                    previous_sigs,
                    previous_nus,
                    c_vals_compiled[index - 1][0],
                    c_vals_compiled[index - 1][1],
                    candidate_lower_bound[:, 0],
                    type="C",
                )
                checks.append(
                    (
                        "previous curve vs current lower bound",
                        candidate_lower_bound[:, 0],
                        previous_values - candidate_lower_bound[:, 1],
                    )
                )
            if index < len(sigs_nus_compiled) - 1:
                next_lower_bound = lower_bounds[index + 1]
                current_values = V_K(
                    S0,
                    sigs,
                    nus,
                    c_vals[0],
                    c_vals[1],
                    next_lower_bound[:, 0],
                    type="C",
                )
                checks.append(
                    (
                        "current curve vs next lower bound",
                        next_lower_bound[:, 0],
                        current_values - next_lower_bound[:, 1],
                    )
                )
            for description, strikes, violations in checks:
                finite = np.isfinite(violations)
                if not np.any(finite):
                    print(
                        f"  Maturity {index + 1}: {description}: "
                        "no finite comparison values"
                    )
                    continue
                finite_violations = violations[finite]
                finite_strikes = strikes[finite]
                worst_position = int(np.argmax(finite_violations))
                print(
                    f"  Maturity {index + 1}: {description}: "
                    f"max difference={finite_violations[worst_position]:.6e} "
                    f"at strike={finite_strikes[worst_position]:.6f}; "
                    f"nonfinite={np.count_nonzero(~finite)}"
                )
        print(
            f"{stage} monotonicity check failed for maturities: "
            + ", ".join(map(str, failed_maturities))
        )
    return not failed_maturities


def run_optimizer(
    S0,
    sigs_nus_compiled,
    bid_ask_compiled,
):
    """Use the first passing lower-bound grid for both CCD passes."""
    num_strikes = 2
    while not _grid_is_monotone(
        S0, sigs_nus_compiled, num_strikes,
        stage="Initial", diagnose=num_strikes == _MAX_GRID_STRIKES,
    ):
        if num_strikes == _MAX_GRID_STRIKES:
            raise ValueError("Initial monotonicity check failed at 10000 strikes; skipping CCD")
        num_strikes = min(2 * num_strikes, _MAX_GRID_STRIKES)
    print(f"Initial monotonicity check passed: num_strikes={num_strikes}")

    initial_sigs_nus_compiled = [
        (np.array(sigs, copy=True), np.array(nus, copy=True))
        for sigs, nus in sigs_nus_compiled
    ]
    initial_objectives = np.array(
        [objective(sigs, nus) for sigs, nus in initial_sigs_nus_compiled]
    )

    # First pass: optimize the original calibrated grid one coordinate at a time.
    ccd_sigs_nus_compiled = coordinate_descent(
        S0,
        sigs_nus_compiled,
        bid_ask_compiled,
        num_iterations=10,
        num_indices=1,
        num_strikes=num_strikes,
    )

    # Add one knot in every interval, then run a wider-block CCD pass.
    refined_sigs_nus_compiled = [
        add_nus_uniform(
            sigs,
            nus,
            max_num=100,
        )
        for sigs, nus in ccd_sigs_nus_compiled
    ]
    sigs_nus_compiled = coordinate_descent(
        S0,
        refined_sigs_nus_compiled,
        bid_ask_compiled,
        num_iterations=10,
        num_indices=max(
            1,
            max(len(nus) for _, nus in refined_sigs_nus_compiled) // 10,
        ),
        num_strikes=num_strikes,
    )

    _grid_is_monotone(
        S0, sigs_nus_compiled, _MAX_GRID_STRIKES, stage="Final", diagnose=True,
    )
    final_objectives = np.array([objective(sigs, nus) for sigs, nus in sigs_nus_compiled])
    return (
        initial_objectives,
        final_objectives,
        100 * (initial_objectives - final_objectives) / initial_objectives,
        initial_sigs_nus_compiled,
        sigs_nus_compiled,
    )


