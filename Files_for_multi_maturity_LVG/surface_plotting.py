"""Matplotlib and Plotly views of calibrated smiles and volatility surfaces."""
import importlib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from backward_extrapolation import _backward_extrapolation_grid, calculate_t1_implied_volatility
from calibration import V_K, evaluate_curves, load_c_values

try:
    go = importlib.import_module("plotly.graph_objects")
except ImportError:  # pragma: no cover - exercised only when the optional dependency is absent
    go = None


def plot_t1_implied_volatility(
    S0, sigs, nus, T1, *, show=True, num_log_moneyness=10000,
):
    """Plot the first calibrated smile, retaining gaps for unresolved strikes."""
    log_moneyness, implied_volatility = calculate_t1_implied_volatility(
        S0, sigs, nus, T1, num_log_moneyness=num_log_moneyness
    )
    figure, axis = plt.subplots(figsize=(12, 9))
    axis.plot(log_moneyness, implied_volatility, linewidth=1.4)
    axis.set_xlim(-20.0, 20.0)
    axis.set_xlabel(r"log-strike $\log(K/S_0)$")
    axis.set_ylabel("Implied volatility")
    axis.set_title("T1 implied-volatility smile")
    axis.grid(True, alpha=0.25)
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    if show:
        plt.show()
    return figure, axis


def plot_interpolation_diagnostics(S0, curves, days_to_expiry, strikes, times, surface,
                                   prices=None):
    """Compare the interpolated surface with linear interpolation in time."""
    if prices is None:
        prices = np.asarray([
            V_K(S0, sigs, nus, *load_c_values(S0, sigs, nus), strikes, type="C")
            for sigs, nus in curves
        ])
    intervals = np.clip(np.searchsorted(days_to_expiry, times, side="right") - 1,
                        0, len(days_to_expiry) - 2)
    u = ((times - days_to_expiry[intervals]) /
         (days_to_expiry[intervals + 1] - days_to_expiry[intervals]))[:, None]
    baseline = (1 - u) * prices[intervals] + u * prices[intervals + 1]
    residual = surface - baseline
    peak_time, peak_strike = np.unravel_index(np.argmax(np.abs(residual)), residual.shape)
    limit = max(float(np.max(np.abs(residual))), np.finfo(float).eps)

    heat_fig, heat_ax = plt.subplots(figsize=(13, 7), constrained_layout=True)
    heat = heat_ax.pcolormesh(strikes, times, residual, shading="auto",
                             cmap="RdBu_r", vmin=-limit, vmax=limit, rasterized=True)
    for maturity in days_to_expiry:
        heat_ax.axhline(maturity, color="black", alpha=0.3, linewidth=0.6)
    heat_ax.plot(strikes[peak_strike], times[peak_time], "kx", label="Largest absolute deviation")
    heat_ax.axvline(S0, color="red", linestyle=":", linewidth=1.5,
                    label=f"Spot = {S0:.2f}")
    heat_ax.set(xlabel="Strike K", ylabel="Days to expiry",
                title="Interpolation minus linear baseline (horizontal lines: calibrated maturities)")
    heat_ax.legend()
    heat_fig.colorbar(heat, ax=heat_ax, label="Call-price difference")

    # Rank multiplicative jumps symmetrically for increases and decreases.
    # Subtract logs to avoid overflow/underflow when forming the ratio.
    jumps = [
        (abs(np.log(float(sigs[i])) - np.log(float(sigs[i - 1]))), float(nus[i - 1]), maturity)
        for maturity, (sigs, nus) in enumerate(curves, start=1)
        for i in range(1, len(sigs))
    ]
    selected = [(int(np.argmin(np.abs(strikes - S0))), "Spot")]
    if jumps:
        jump_size, jump_strike, maturity = max(jumps, key=lambda item: item[0])
        selected.append((
            int(np.argmin(np.abs(strikes - jump_strike))),
            f"Largest multiplicative sigma jump (maturity {maturity}, |log ratio|={jump_size:.2f})",
        ))
    selected.append((int(peak_strike), "Largest absolute deviation"))
    slice_fig, axes = plt.subplots(len(selected), 2, figsize=(14, 3.5 * len(selected)),
                                   squeeze=False, sharex=True, constrained_layout=True)
    for row_index, (k, description) in enumerate(selected):
        price_ax, residual_ax = axes[row_index]
        price_ax.plot(times, surface[:, k], label="Interpolated", linewidth=1.5)
        price_ax.plot(times, baseline[:, k], "--", label="Linear baseline", linewidth=1)
        price_ax.scatter(days_to_expiry, prices[:, k], color="black", s=18,
                         label="Calibrated prices", zorder=3)
        price_ax.set(title=f"{description} · grid strike {strikes[k]:.2f}", ylabel="Call price")
        residual_ax.plot(times, residual[:, k], color="tab:purple")
        residual_ax.axhline(0, color="black", linewidth=0.7)
        residual_ax.set(title="Deviation from linear baseline", ylabel="Price difference")
        for maturity in days_to_expiry:
            residual_ax.axvline(maturity, color="black", alpha=0.2, linewidth=0.6)
        for axis in (price_ax, residual_ax):
            axis.grid(alpha=0.2)
        price_ax.legend(fontsize=8)
    for axis in axes[-1]:
        axis.set_xlabel("Days to expiry")
    return heat_fig, slice_fig


def _export_plotly_surface_html(strikes, times, values, title, zlabel,
                                html_path, log_z=False, mesh_density=1):
    """Export a sampled surface as a self-contained interactive Plotly HTML."""
    if go is None:
        raise ImportError(
            "Plotly is required for HTML surface exports. Install it with "
            "`python -m pip install plotly`."
        )

    strikes = np.asarray(strikes, dtype=float)
    times = np.asarray(times, dtype=float)
    values = np.asarray(values, dtype=float)
    if not 0 < mesh_density <= 1:
        raise ValueError("mesh_density must be in the interval (0, 1]")
    z_values = values if not log_z else np.where(
        values > 0, np.log10(values), np.nan
    )
    green_yellow_red = [
        [0.0, "#2ca25f"],
        [0.5, "#ffffbf"],
        [1.0, "#d73027"],
    ]
    surface = go.Surface(
        x=strikes,
        y=times,
        z=z_values,
        colorscale=green_yellow_red,
        opacity=1.0,
        showscale=True,
        colorbar={"title": f"log10({zlabel})" if log_z else zlabel},
    )

    # Match the PyVista wireframe density: mesh_density is an area fraction,
    # so each axis uses sqrt(mesh_density) of the surface samples.
    axis_fraction = np.sqrt(mesh_density)
    mesh_strike_count = min(
        len(strikes), max(2, int(np.ceil(len(strikes) * axis_fraction)))
    )
    mesh_time_count = min(
        len(times), max(2, int(np.ceil(len(times) * axis_fraction)))
    )
    mesh_strike_indices = np.linspace(
        0, len(strikes) - 1, mesh_strike_count, dtype=int
    )
    mesh_time_indices = np.linspace(
        0, len(times) - 1, mesh_time_count, dtype=int
    )

    # Plotly has no direct structured-grid wireframe primitive, so create one
    # line trace for all strike-direction and time-direction mesh lines.
    mesh_x, mesh_y, mesh_z = [], [], []
    for time_index in mesh_time_indices:
        mesh_x.extend(strikes.tolist() if mesh_density == 1 else strikes[mesh_strike_indices].tolist())
        mesh_y.extend([times[time_index]] * mesh_strike_count)
        mesh_z.extend(z_values[time_index, mesh_strike_indices].tolist())
        mesh_x.append(None)
        mesh_y.append(None)
        mesh_z.append(None)
    for strike_index in mesh_strike_indices:
        mesh_x.extend([strikes[strike_index]] * mesh_time_count)
        mesh_y.extend(times[mesh_time_indices].tolist())
        mesh_z.extend(z_values[mesh_time_indices, strike_index].tolist())
        mesh_x.append(None)
        mesh_y.append(None)
        mesh_z.append(None)
    wireframe = go.Scatter3d(
        x=mesh_x,
        y=mesh_y,
        z=mesh_z,
        mode="lines",
        line={"color": "black", "width": 1},
        hoverinfo="skip",
        showlegend=False,
    )
    figure = go.Figure(data=[surface, wireframe])
    axis_style = {
        "backgroundcolor": "#101820",
        "gridcolor": "#d9e2ec",
        "zerolinecolor": "#d9e2ec",
        "color": "white",
    }
    figure.update_layout(
        title=title,
        paper_bgcolor="#101820",
        plot_bgcolor="#101820",
        font={"color": "white"},
        scene={
            "xaxis": {"title": "Strike K", **axis_style},
            "yaxis": {"title": "Days to expiry", **axis_style},
            "zaxis": {
                "title": f"log10({zlabel})" if log_z else zlabel,
                **axis_style,
            },
            # These are visual multipliers only; the axis coordinates remain
            # the original strike, time, and value coordinates.
            "aspectmode": "manual",
            "aspectratio": {"x": 2, "y": 2, "z": 1},
        },
    )
    if html_path is not None:
        Path(html_path).parent.mkdir(parents=True, exist_ok=True)
        figure.write_html(str(html_path), include_plotlyjs=True, full_html=True)
    return figure


def _plotly_surface(strikes, times, values, title, zlabel, cmap="RdYlGn_r",
                    log_z=False, show=True, show_one_at_a_time=True,
                    mesh_density=1, html_path=None):
    """Create and optionally display/export an interactive Plotly surface."""

    strikes = np.asarray(strikes, dtype=float)
    times = np.asarray(times, dtype=float)
    values = np.asarray(values, dtype=float)
    if values.shape != (len(times), len(strikes)):
        raise ValueError(
            f"Surface values must have shape {(len(times), len(strikes))}; "
            f"got {values.shape}"
        )
    if not 0 < mesh_density <= 1:
        raise ValueError("mesh_density must be in the interval (0, 1]")
    figure = _export_plotly_surface_html(
        strikes, times, values, title, zlabel,
        html_path,
        log_z=log_z,
        mesh_density=mesh_density,
    )
    if show:
        figure.show()
        if show_one_at_a_time:
            figure = None
    return figure


def plot_surface_results(S0, curves, days_to_expiry, strikes, times, surface,
                         maturity_prices=None, local_vol=None,
                         linear_local_vol=None,
                         title_suffix="", show=True, plot_full_grid=False,
                         num_strikes_sampled=300, num_times_sampled=300,
                         show_one_at_a_time=True, mesh_density=1,
                         html_output_dir="."):
    """Display and export linear and backward local volatility, each in two scales."""
    if plot_full_grid:
        strike_indices = np.arange(len(strikes))
        time_indices = np.arange(len(times))
    else:
        if num_strikes_sampled <= 0 or num_times_sampled <= 0:
            raise ValueError(
                "num_strikes_sampled and num_times_sampled must be positive"
            )
        strike_indices = np.linspace(
            0,
            len(strikes) - 1,
            min(num_strikes_sampled, len(strikes)),
            dtype=int,
        )
        time_indices = np.linspace(
            0,
            len(times) - 1,
            min(num_times_sampled, len(times)),
            dtype=int,
        )
    plot_strikes = strikes[strike_indices]
    plot_times = times[time_indices]
    if linear_local_vol is None and local_vol is None:
        return (None,) * 5
    backward_local_vol_fig = backward_local_vol_log_fig = None
    if linear_local_vol is not None or local_vol is not None:
        html_output_dir = Path(html_output_dir).resolve()
        if plot_full_grid:
            linear_strike_indices = strike_indices
        else:
            eligible_strike_indices = np.flatnonzero(
                (strikes >= S0 - 600) & (strikes <= S0 + 600)
            )
            if eligible_strike_indices.size == 0:
                raise ValueError(
                    "The requested strike grid does not contain any points within "
                    "600 of spot."
                )
            sampled_count = min(num_strikes_sampled, eligible_strike_indices.size)
            sampled_positions = np.linspace(
                0, eligible_strike_indices.size - 1, sampled_count, dtype=int
            )
            linear_strike_indices = eligible_strike_indices[sampled_positions]
        linear_strikes = strikes[linear_strike_indices]
        def plot_local_vol_pair(values, title_prefix, html_prefix):
            if values is None:
                return None, None
            nonlog_values = values[
                np.ix_(time_indices, linear_strike_indices)
            ]
            if nonlog_values.shape != (
                len(plot_times), len(linear_strikes)
            ):
                raise ValueError(
                    "local_vol arrays must have shape (time, strike); "
                    f"got {nonlog_values.shape}"
                )
            nonlog_fig = _plotly_surface(
                linear_strikes,
                plot_times,
                nonlog_values,
                f"{title_prefix}{title_suffix}",
                "Local volatility",
                cmap="RdYlGn_r",
                show=show,
                show_one_at_a_time=show_one_at_a_time,
                mesh_density=mesh_density,
                html_path=html_output_dir / f"{html_prefix}.html",
            )

            log_values = values[np.ix_(time_indices, strike_indices)]
            positive_values = np.where(log_values > 0, log_values, np.nan)
            if not np.any(np.isfinite(positive_values)):
                raise ValueError(
                    f"Cannot create a logarithmic {title_prefix.lower()} plot: "
                    "there are no finite positive local-volatility values."
                )
            log_fig = _plotly_surface(
                plot_strikes,
                plot_times,
                positive_values,
                f"{title_prefix} (log){title_suffix}",
                "Local volatility",
                cmap="RdYlGn_r",
                log_z=True,
                show=show,
                show_one_at_a_time=show_one_at_a_time,
                mesh_density=mesh_density,
                html_path=html_output_dir / f"{html_prefix}_log.html",
            )
            return nonlog_fig, log_fig

        # Disabled: this is the local volatility generated from the Bézier
        # interpolation surface.
        # local_vol_fig, local_vol_log_fig = plot_local_vol_pair(
        #     local_vol, "Dupire local volatility", "local_volatility"
        # )
        linear_local_vol_fig, linear_local_vol_log_fig = plot_local_vol_pair(
            linear_local_vol,
            "Dupire local volatility (linear interpolation)",
            "local_volatility_linear",
        )
        # Backward-only local-volatility plots, using the PDF construction
        # directly through T1.  Recompute at T1 so this uses the left-hand
        # backward limit rather than the forward interpolation value.
        backward_times = times[(times > 0) & (times <= days_to_expiry[0])]
        if backward_times.size:
            backward_base = evaluate_curves(S0, curves[:1], linear_strikes)
            _, _, _, backward_local_values = _backward_extrapolation_grid(
                S0,
                linear_strikes,
                backward_times,
                days_to_expiry[0],
                backward_base[0][0],
                backward_base[1][0],
                backward_base[2][0],
            )
            backward_local_vol_fig = _plotly_surface(
                linear_strikes,
                backward_times,
                backward_local_values,
                f"Backward Dupire local volatility (linear interpolation){title_suffix}",
                "Local volatility",
                cmap="RdYlGn_r",
                show=show,
                show_one_at_a_time=show_one_at_a_time,
                mesh_density=mesh_density,
                html_path=html_output_dir / "local_volatility_backward.html",
            )
            backward_positive = np.where(
                backward_local_values > 0, backward_local_values, np.nan
            )
            backward_local_vol_log_fig = _plotly_surface(
                linear_strikes,
                backward_times,
                backward_positive,
                f"Backward Dupire local volatility (linear interpolation, log){title_suffix}",
                "Local volatility",
                cmap="RdYlGn_r",
                log_z=True,
                show=show,
                show_one_at_a_time=show_one_at_a_time,
                mesh_density=mesh_density,
                html_path=html_output_dir / "local_volatility_backward_log.html",
            )

    # Keep the historical positions of the disabled plots.
    return (None,) * 7 + (
        linear_local_vol_fig, linear_local_vol_log_fig,
        backward_local_vol_fig, backward_local_vol_log_fig,
    )
