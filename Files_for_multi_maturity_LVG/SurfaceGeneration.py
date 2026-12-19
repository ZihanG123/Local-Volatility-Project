"""Build, validate and display calibrated option surfaces."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from backward_extrapolation import _backward_extrapolation_grid
from bezier_interpolation import _interpolation_terms, bezier_interpolation, find_R1_R2
from calibration import evaluate_curves, find_min_C2K
from degree_bounds import _optimized_interpolation_N, sampled_degrees, m_2K_over_second_derivative
from surface_plotting import plot_surface_results, plot_t1_implied_volatility


def linear_interpolation(prices, curvature, intervals, weight, dt, secants):
    """Return C, C_T and C_KK for one chunk of times, with weight shaped (rows, 1)."""
    i = intervals
    return (
        prices[i] + dt[i, None] * secants[i] * weight,
        secants[i],
        (1 - weight) * curvature[i] + weight * curvature[i + 1],
    )


def _dupire_volatility(strikes, time_derivative, curvature):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.sqrt(2 * time_derivative / (strikes[None, :]**2 * curvature))


def get_surface(S0, sigs_nus_compiled, days_to_expiry, strikes, times,
                *, return_prices=False, return_local_vol=False,
                return_linear_local_vol=False,
                chunk_rows=128, use_optimized_N=True, method="linear"):
    """Return prices on (time, strike), optionally followed by maturity prices,
    selected-method local volatility and a linear local volatility comparison.

    Both methods use fixed-smile backward extrapolation before T1. Only
    method="bezier" uses use_optimized_N (False selects sampled bounds).
    """
    if method not in ("linear", "bezier"):
        raise ValueError("method must be 'linear' or 'bezier'")
    if chunk_rows < 1:
        raise ValueError("chunk_rows must be positive")
    strikes = np.asarray(strikes, dtype=float)
    times = np.asarray(times, dtype=float)
    days_to_expiry = np.asarray(days_to_expiry, dtype=float)
    if len(days_to_expiry) < 2 or np.any(np.diff(days_to_expiry) <= 0):
        raise ValueError("days_to_expiry must contain at least two increasing maturities")
    if np.any(times <= 0):
        raise ValueError("Surface times must be strictly positive; T=0 is outside the PDF formula")
    calculation_strikes = strikes
    curve_data = evaluate_curves(S0, sigs_nus_compiled, calculation_strikes)
    prices = curve_data[0]
    second_derivatives = curve_data[2]
    dT = np.diff(days_to_expiry)
    secants = np.diff(prices, axis=0) / dT[:, None]
    if method == "bezier" and np.any(times >= days_to_expiry[0]):
        terms = _interpolation_terms(curve_data, days_to_expiry, return_auxiliary=True)
        degrees = (
            _optimized_interpolation_N(S0, sigs_nus_compiled, days_to_expiry)
            if use_optimized_N else sampled_degrees(terms[0], dT)
        )
    I = np.clip(np.searchsorted(days_to_expiry, times, side="left") - 1,
                0, len(days_to_expiry) - 2)
    u = (times - days_to_expiry[I]) / dT[I]
    result = np.empty((len(times), len(calculation_strikes)))
    local_vol = np.empty_like(result) if return_local_vol else None
    linear_local_vol = (
        np.empty_like(result) if return_linear_local_vol else None
    )
    backward_mask = times < days_to_expiry[0]
    if np.any(backward_mask):
        (
            backward_prices,
            _,
            _,
            backward_local_vol,
        ) = _backward_extrapolation_grid(
            S0,
            calculation_strikes,
            times[backward_mask],
            days_to_expiry[0],
            prices[0],
            curve_data[1][0],
            second_derivatives[0],
        )
        result[backward_mask] = backward_prices
        if return_local_vol:
            local_vol[backward_mask] = backward_local_vol
        if return_linear_local_vol:
            # There is no linear-in-time interpolation before T1; use the
            # analytically generated backward local volatility in this region.
            linear_local_vol[backward_mask] = backward_local_vol

    forward_rows = np.flatnonzero(~backward_mask)
    for start in range(0, len(forward_rows), chunk_rows):
        rows = forward_rows[start:start + chunk_rows]
        intervals = I[rows]
        weight = u[rows, None]
        if method == "linear" or return_linear_local_vol:
            linear = linear_interpolation(
                prices, second_derivatives, intervals, weight, dT, secants
            )
        if method == "bezier":
            values, ct, ckk = bezier_interpolation(
                prices, second_derivatives, intervals, weight, degrees, terms
            )
        else:
            values, ct, ckk = linear
        result[rows] = values
        if return_local_vol:
            local_vol[rows] = _dupire_volatility(strikes, ct, ckk)
        if return_linear_local_vol:
            linear_local_vol[rows] = (
                local_vol[rows] if method == "linear" and return_local_vol
                else _dupire_volatility(strikes, linear[1], linear[2])
            )

    outputs = [result]
    if return_prices:
        outputs.append(prices)
    for label, grid in (("Local", local_vol), ("Linear-interpolation local", linear_local_vol)):
        if grid is not None:
            outputs.append(grid)
            print(f"{label} volatility diagnostics: "
                  f"{np.isfinite(grid).sum()}/{grid.size} finite, "
                  f"{np.isnan(grid).sum()} NaN, {np.isinf(grid).sum()} infinite")
    return tuple(outputs) if len(outputs) > 1 else result


def check_surface(surface, strikes, times, chunk_rows=128, first_maturity=None):
    """Check strict inequalities on the sampled grid, counting equality as failure.

    Checks are chunked to limit temporary memory. When ``first_maturity`` is
    supplied, the backward-extrapolation rows with ``T < T1`` are excluded.
    Passing these checks does not establish the inequalities between sampled
    points.
    """
    strikes = np.asarray(strikes, dtype=float)
    times = np.asarray(times, dtype=float)
    if first_maturity is not None:
        check_start = int(np.searchsorted(times, first_maturity, side="left"))
        if check_start >= len(times):
            raise ValueError("No surface rows are available at or after T1")
        surface = surface[check_start:]
        times = times[check_start:]
    counts = {"increasing in maturity": 0, "decreasing in strike": 0,
              "convex in strike": 0}
    first = {}
    widths = np.diff(strikes)

    def record(name, valid, start):
        bad = ~valid
        count = int(np.count_nonzero(bad))
        counts[name] += count
        if count and name not in first:
            row, col = np.unravel_index(np.argmax(bad), bad.shape)
            first[name] = (start + int(row), int(col))

    for start in range(0, len(times), chunk_rows):
        stop = min(start + chunk_rows, len(times))
        block = surface[start:stop]
        if not np.all(np.isfinite(block)):
            raise ValueError("The generated surface contains non-finite call prices")
        record("decreasing in strike", block[:, 1:] < block[:, :-1], start)
        slopes = np.diff(block, axis=1) / widths[None, :]
        record("convex in strike", slopes[:, 1:] >= slopes[:, :-1], start)
        # Include the comparison crossing each chunk boundary.
        pair_stop = min(stop, len(times) - 1)
        if start < pair_stop:
            record("increasing in maturity",
                   surface[start + 1:pair_stop + 1] > surface[start:pair_stop], start)

    for name, count in counts.items():
        if not count:
            print(f"PASS: strictly {name} on the sampled grid.")
            continue
        row, col = first[name]
        if name == "increasing in maturity":
            location = (f"K={strikes[col]:.10g}, times={times[row:row + 2].tolist()}, "
                        f"prices={surface[row:row + 2, col].tolist()}")
        else:
            size = 3 if name == "convex in strike" else 2
            location = (f"time={times[row]:.10g}, strikes={strikes[col:col + size].tolist()}, "
                        f"prices={surface[row, col:col + size].tolist()}")
            if size == 3:
                local_slopes = np.diff(surface[row, col:col + 3]) / widths[col:col + 2]
                location += f", secant slopes={local_slopes.tolist()}"
        print(f"VIOLATION: strictly {name}: {count:,} failed checks. First: {location}")
    return counts


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent
    results = pd.read_csv(base_dir / "optimization_results.csv", dtype={"target_date": str})
    violations_path = base_dir / "interpolation_violations.csv"
    violation_columns = [
        "index", "target_date", "increasing_in_maturity_violations",
        "decreasing_in_strike_violations", "convex_in_strike_violations",
    ]
    # Start a fresh report for this run, including a header if all rows pass.
    pd.DataFrame(columns=violation_columns).to_csv(violations_path, index=False)

    for index in [0]:
        row = results.iloc[index]
        target_date = pd.to_datetime(row["target_date"], format="%Y%m%d")
        print(f"\nIndex {index} · {target_date:%Y-%m-%d}", flush=True)
        # Preserve the saved expiry order to match the calibrated curves.
        exdates = json.loads(row["exdates"])
        days_to_expiry = (
            pd.to_datetime(exdates, format="%Y%m%d") - target_date
        ).days.to_numpy()
        sigs_nus_final = [
            (np.asarray(curve["sigs"], dtype=float), np.asarray(curve["nus"], dtype=float))
            for curve in json.loads(row["sigs_nus_compiled"])
        ]
        S0 = float(row["spot"])
        Kbar = max(float(nus[-1]) for _, nus in sigs_nus_final)
        strikes = np.linspace(1, Kbar + 500.0, 10000)
        # The PDF formula is valid for strictly positive T below the first
        # calibrated maturity, so include a short-maturity region in the grid.
        times = np.linspace(1e-6, days_to_expiry[-1], 10000)
        (
            surface,
            maturity_prices,
            linear_local_vol,
        ) = get_surface(
            S0,
            sigs_nus_final,
            days_to_expiry,
            strikes,
            times,
            return_prices=True,
            return_linear_local_vol=True,
        )
        counts = check_surface(
            surface,
            strikes,
            times,
            first_maturity=days_to_expiry[0],
        )
        if any(counts.values()):
            pd.DataFrame([{
                "index": index,
                "target_date": row["target_date"],
                "increasing_in_maturity_violations": counts["increasing in maturity"],
                "decreasing_in_strike_violations": counts["decreasing in strike"],
                "convex_in_strike_violations": counts["convex in strike"],
            }], columns=violation_columns).to_csv(
                violations_path, mode="a", header=False, index=False,
            )
        plot_t1_implied_volatility(
            S0,
            sigs_nus_final[0][0],
            sigs_nus_final[0][1],
            days_to_expiry[0],
        )
        plot_surface_results(
            S0,
            sigs_nus_final,
            days_to_expiry,
            strikes,
            times,
            surface,
            maturity_prices,
            None,
            linear_local_vol,
            title_suffix=f" · {target_date:%Y-%m-%d} · row {index}",
        )
        # Release the full grid before allocating the next row's surface.
        del surface, maturity_prices, linear_local_vol
