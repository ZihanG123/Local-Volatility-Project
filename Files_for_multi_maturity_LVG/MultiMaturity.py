import numpy as np
import warnings
import pandas as pd
import json
from pathlib import Path
import global_parameters

from optimization import run_optimizer
import matplotlib.pyplot as plt
from calibration import V_K, load_theta, load_c_values
from data_utils import get_spx_close
from data_utils import process_date_exdate
from initial_point import find_initial_point, find_single_initial_point
from initial_point import smart_K_union
from initial_point import find_bad_constraints
from plotting import plot_V_K, scatter_initial_points
from plot_colors import maturity_colors


RESULT_COLUMNS = [
    "target_date",
    "exdates",
    "removed_maturity_indices",
    "spot",
    "initial_objectives",
    "final_objectives",
    "percent_reductions",
    "initial_sigs_nus_compiled",
    "sigs_nus_compiled",
]


def _results_output_path(output_path=None):
    return (
        Path(output_path)
        if output_path is not None
        else Path(__file__).resolve().parent / "optimization_results.csv"
    )


def ensure_results_csv(output_path=None):
    """Create an empty results CSV with the expected schema if absent."""
    output_file = _results_output_path(output_path)
    if not output_file.exists():
        pd.DataFrame(columns=RESULT_COLUMNS).to_csv(output_file, index=False)
    return output_file


def test_date_index(index, dataframe):
    df = dataframe.copy()
    date_counts = df.groupby("date")["exdate"].nunique()
    valid_dates = sorted(date_counts[date_counts > 0].index.tolist())
    if index >= len(valid_dates):
        print(f"Index {index} out of range for {len(valid_dates)} valid dates.")
        return None

    target_date = valid_dates[index]
    exdates = sorted(df[df["date"] == target_date]["exdate"].unique())
    bid_ask_compiled = []
    strikes = []
    S0 = get_spx_close(target_date)
    print(f"Processing date: {target_date}")

    feasible_exdates = []
    removed_maturity_indices = []
    single_maturity_kbars = []
    for maturity_index, exdate in enumerate(exdates):
        K_curr, C_l, C_h = process_date_exdate(
            dataframe, target_date, exdate, S0
        )
        bid_ask = np.column_stack([K_curr, C_l, C_h])
        margin = 400
        try:
            find_single_initial_point(
                S0,
                K_curr,
                bid_ask,
            )
            feasible_exdates.append(exdate)
            bid_ask_compiled.append(bid_ask)
            strikes.append(K_curr)
            single_maturity_kbars.append(K_curr[-1] + margin)
        except ValueError:
            removed_maturity_indices.append(maturity_index)
            continue
    exdates = np.sort(np.asarray(feasible_exdates))
    if exdates.size == 0:
        print(f"No feasible expirations remain for date {target_date}.")
        return None

    removed_constraints = []

    

    eps = 50
    tolerance = 1e-8
    while eps >= 0:
        K_array = smart_K_union(strikes, eps=eps)
        Kmin = np.min(K_array) * 0.9
        Kbar = np.max(K_array) + 200
        new_col_max = np.full((K_array.shape[0], 1), Kbar)
        new_col_min = np.full((K_array.shape[0], 1), Kmin)
        K_array = np.hstack((new_col_min, K_array, new_col_max))

        try:
            initial_point = find_initial_point(
                S0,
                K_array,
                bid_ask_compiled,
            )
            break
        except ValueError:
            if (eps == 0): eps = -1
            eps = eps // 2
            if eps < 0:
                bid_ask_compiled, removed_strikes, tolerance = find_bad_constraints(S0, K_array, bid_ask_compiled, tolerance)
                removed_constraints.extend(removed_strikes)
                eps = 50
                strikes = [bid_ask[:, 0] for bid_ask in bid_ask_compiled]

    sigs_nus_compiled = []
    prev_sigs, prev_nus = None, None
    target_date_dt = pd.to_datetime(target_date, format="%Y%m%d")
    for i, exdate in enumerate(exdates):
        exdate_dt = pd.to_datetime(exdate, format="%Y%m%d")
        t_to_expiry = len(pd.bdate_range(target_date_dt, exdate_dt)) - 1
        sigs, nus = load_theta(
            S0,
            initial_point[i, :],
            K_array[i, :],
            prev_sigs=prev_sigs,
            prev_nus=prev_nus,
        )
        prev_sigs, prev_nus = sigs, nus
        sigs_nus_compiled.append((sigs, nus))

    for maturity, (sigs, nus) in enumerate(sigs_nus_compiled, start=1):
        if not np.all(np.isfinite(sigs)) or not np.all(np.isfinite(nus)):
            print(
                f"Inf or NaN detected for date {target_date}, "
                f"maturity {maturity}; skipping optimization."
            )
            return None

    for maturity, (sigs, nus) in enumerate(sigs_nus_compiled, start=1):
        c_vals1, c_vals2 = load_c_values(S0, sigs, nus)
        print(
            f"Maturity {maturity}: "
            f"V(Kmin)={c_vals1[0, 0]:.12g}, "
            f"V(Kbar)={c_vals2[-1, 0]:.12g}"
        )

    # Plot all calibrated call curves together, with the market bid/ask bands
    # overlaid as red asymmetric error bars.
    # combined_fig, combined_ax = plt.subplots(figsize=(14, 8))
    # curve_colors = maturity_colors(len(sigs_nus_compiled))
    # right_plot_bound = max(float(nus[-1]) for _, nus in sigs_nus_compiled) + 500.0
    # for maturity, ((sigs, nus), exdate, bid_ask) in enumerate(
    #     zip(sigs_nus_compiled, exdates, bid_ask_compiled)
    # ):
    #     combined_ax.scatter(
    #         K_array[maturity],
    #         initial_point[maturity],
    #         color=curve_colors[maturity],
    #         marker="x",
    #         s=28,
    #         linewidths=1.0,
    #         alpha=0.85,
    #         label=(
    #             "Initial points"
    #             if maturity == 0
    #             else "_nolegend_"
    #         ),
    #     )
    #     plot_V_K(
    #         S0,
    #         sigs,
    #         nus,
    #         left_bound=1,
    #         right_bound=right_plot_bound,
    #         ax=combined_ax,
    #         label=f"{exdate} (maturity {maturity + 1})",
    #         color=curve_colors[maturity],
    #     )
    #     market_strikes = bid_ask[:, 0]
    #     bid_prices = bid_ask[:, 1]
    #     ask_prices = bid_ask[:, 2]
    #     market_mid = 0.5 * (bid_prices + ask_prices)
    #     initial_market_values = np.interp(
    #         market_strikes,
    #         K_array[maturity],
    #         initial_point[maturity],
    #     )
    #     initial_violations = (
    #         (initial_market_values < bid_prices)
    #         | (initial_market_values > ask_prices)
    #     )
    #     c_vals1, c_vals2 = load_c_values(S0, sigs, nus)
    #     calibrated_market_values = V_K(
    #         S0,
    #         sigs,
    #         nus,
    #         c_vals1,
    #         c_vals2,
    #         market_strikes,
    #         type="C",
    #     )
    #     calibrated_initial_values = V_K(
    #         S0,
    #         sigs,
    #         nus,
    #         c_vals1,
    #         c_vals2,
    #         K_array[maturity],
    #         type="C",
    #     )
    #     shared_initial_indices = []
    #     shared_nu_indices = []
    #     for initial_index, strike in enumerate(K_array[maturity]):
    #         matching_nus = np.flatnonzero(np.isclose(nus, strike, rtol=0.0, atol=1e-10))
    #         if matching_nus.size:
    #             shared_initial_indices.append(initial_index)
    #             shared_nu_indices.append(int(matching_nus[0]))

    #     if shared_initial_indices:
    #         split = int(np.searchsorted(nus, S0))
    #         initial_time_values = (
    #             initial_point[maturity, shared_initial_indices]
    #             - np.maximum(S0 - K_array[maturity, shared_initial_indices], 0.0)
    #         )
    #         coefficient_time_values = []
    #         for nu_index in shared_nu_indices:
    #             if nu_index < split:
    #                 # Left finite-interval pairs are anchored at their right
    #                 # knot: c_vals1[j] is anchored at nus[j] for j >= 1.
    #                 coefficient_index = nu_index
    #                 coefficient_time_values.append(
    #                     c_vals1[coefficient_index].sum()
    #                 )
    #             elif nu_index == split:
    #                 coefficient_time_values.append(c_vals1[-1].sum())
    #             else:
    #                 coefficient_time_values.append(
    #                     c_vals2[nu_index - split].sum()
    #                 )
    #         coefficient_time_values = np.asarray(coefficient_time_values)
    #         shared_time_error = np.abs(
    #             coefficient_time_values - initial_time_values
    #         )
    #         print(
    #             f"Maturity {maturity + 1}: shared initial/nus points="
    #             f"{len(shared_initial_indices)}, "
    #             f"max initial-vs-c coefficient time-value error="
    #             f"{np.nanmax(shared_time_error):.6e}"
    #         )
    #     initial_curve_error = np.abs(
    #         calibrated_initial_values - initial_point[maturity]
    #     )
    #     print(
    #         f"Maturity {maturity + 1}: max calibrated-vs-initial "
    #         f"error on K_array = {np.nanmax(initial_curve_error):.6e}"
    #     )
    #     calibrated_violations = (
    #         (calibrated_market_values < bid_prices)
    #         | (calibrated_market_values > ask_prices)
    #     )
    #     combined_ax.errorbar(
    #         market_strikes,
    #         market_mid,
    #         yerr=np.vstack((market_mid - bid_prices, ask_prices - market_mid)),
    #         fmt="none",
    #         ecolor="red",
    #         elinewidth=1.0,
    #         capsize=3,
    #         alpha=0.8,
    #         label="Market bid/ask" if maturity == 0 else "_nolegend_",
    #     )
    #     combined_ax.scatter(
    #         K_array[maturity],
    #         calibrated_initial_values,
    #         color=curve_colors[maturity],
    #         marker=".",
    #         s=18,
    #         alpha=0.65,
    #         label="Calibrated values at initial strikes" if maturity == 0 else "_nolegend_",
    #         zorder=4,
    #     )
    #     if np.any(initial_violations):
    #         combined_ax.scatter(
    #             market_strikes[initial_violations],
    #             initial_market_values[initial_violations],
    #             color="red",
    #             marker="x",
    #             s=65,
    #             linewidths=1.8,
    #             label=(
    #                 "Initial-point violation"
    #                 if maturity == 0
    #                 else "_nolegend_"
    #             ),
    #             zorder=5,
    #         )
    #     if np.any(calibrated_violations):
    #         combined_ax.scatter(
    #             market_strikes[calibrated_violations],
    #             calibrated_market_values[calibrated_violations],
    #             facecolors="none",
    #             edgecolors="red",
    #             marker="o",
    #             s=75,
    #             linewidths=1.8,
    #             label=(
    #                 "Calibrated-curve violation"
    #                 if maturity == 0
    #                 else "_nolegend_"
    #             ),
    #             zorder=5,
    #         )
    # combined_ax.set_title(
    #     f"All calibrated call curves with market bid/ask constraints: {target_date}"
    # )
    # combined_ax.set_xlabel("K")
    # combined_ax.set_ylabel("C(K)")
    # combined_ax.grid(True)
    # combined_ax.legend()
    # combined_fig.tight_layout()
    # plt.show()
    # plt.close(combined_fig)

    # Optional one-at-a-time plot block retained for debugging individual
    # maturities.
    # for maturity, ((sigs, nus), exdate) in enumerate(
    #     zip(sigs_nus_compiled, exdates), start=1
    # ):
    #     calibrated_fig, calibrated_ax = plt.subplots(figsize=(12, 7))
    #     plot_V_K(
    #         S0,
    #         sigs,
    #         nus,
    #         left_bound=1,
    #         right_bound=float(nus[-1] + 500.0),
    #         ax=calibrated_ax,
    #         label=f"{exdate} (maturity {maturity})",
    #     )
    #     calibrated_ax.axvline(
    #         K_array[0, 0],
    #         color="red",
    #         linestyle="--",
    #         linewidth=1.2,
    #         label="Kmin",
    #     )
    #     calibrated_ax.axvline(
    #         K_array[0, -1],
    #         color="red",
    #         linestyle="--",
    #         linewidth=1.2,
    #         label="Kmax",
    #     )
    #     calibrated_ax.set_title(
    #         f"Calibrated call curve after load_theta: {target_date} "
    #         f"(maturity {maturity}, exdate {exdate})"
    #     )
    #     calibrated_fig.tight_layout()
    #     plt.show()
    #     plt.close(calibrated_fig)

    try:
        result = run_optimizer(
            S0,
            sigs_nus_compiled,
            bid_ask_compiled,
        )
        if result is not None:
            return (
                target_date,
                result,
                exdates,
                removed_maturity_indices,
                S0,
            )
        print(
            f"Optimization did not produce a valid result for date "
            f"{target_date}; final monotonicity check failed."
        )
        return None
    except ValueError as error:
        print(f"Optimizer error for date {target_date}: {error}")
        return None


def result_to_csv_row(
    target_date,
    result,
    exdates,
    removed_maturity_indices,
    spot,
):
    (
        initial_objectives,
        final_objectives,
        percent_reductions,
        initial_sigs_nus_compiled,
        sigs_nus_compiled,
    ) = result
    return {
        "target_date": target_date,
        "exdates": json.dumps(np.asarray(exdates).tolist()),
        "removed_maturity_indices": json.dumps(
            np.asarray(removed_maturity_indices, dtype=int).tolist()
        ),
        "spot": float(spot),
        "initial_objectives": json.dumps(
            np.asarray(initial_objectives).tolist()
        ),
        "final_objectives": json.dumps(
            np.asarray(final_objectives).tolist()
        ),
        "percent_reductions": json.dumps(
            np.asarray(percent_reductions).tolist()
        ),
        "initial_sigs_nus_compiled": json.dumps(
            [
                {
                    "sigs": np.asarray(sigs).tolist(),
                    "nus": np.asarray(nus).tolist(),
                }
                for sigs, nus in initial_sigs_nus_compiled
            ]
        ),
        "sigs_nus_compiled": json.dumps(
            [
                {
                    "sigs": np.asarray(sigs).tolist(),
                    "nus": np.asarray(nus).tolist(),
                }
                for sigs, nus in sigs_nus_compiled
            ]
        ),
    }


def save_results_csv(
    results,
    output_path=None,
):
    new_results = pd.DataFrame(results)
    output_file = _results_output_path(output_path)

    if new_results.empty:
        ensure_results_csv(output_file)
        return

    if output_file.exists() and output_file.stat().st_size > 0:
        try:
            existing_results = pd.read_csv(
                output_file,
                dtype={"target_date": str},
            )
        except pd.errors.EmptyDataError:
            existing_results = pd.DataFrame()
        combined_results = pd.concat(
            [existing_results, new_results],
            ignore_index=True,
        )
    else:
        combined_results = new_results

    combined_results["target_date"] = pd.to_datetime(
        combined_results["target_date"].astype(str),
        format="%Y%m%d",
    ).dt.strftime("%Y%m%d")
    combined_results = (
        combined_results
        .drop_duplicates(subset="target_date", keep="last")
        .sort_values("target_date")
        .reset_index(drop=True)
    )
    combined_results.to_csv(output_file, index=False)


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    ensure_results_csv()
    dataframe = pd.read_csv("datasets/SPX_opt_2011_2012.csv")
    results = []
    for i in range(len(dataframe["date"].unique())):
        try:
            result = test_date_index(i, dataframe)
        except ValueError as error:
            print(f"Skipping date index {i}: {error}")
            continue
        if result is not None:
            (
                target_date,
                optimizer_result,
                exdates,
                removed_maturity_indices,
                spot,
            ) = result
            results.append(
                result_to_csv_row(
                    target_date,
                    optimizer_result,
                    exdates,
                    removed_maturity_indices,
                    spot,
                )
            )
            save_results_csv(results)
    # save_results_csv(results)

    
