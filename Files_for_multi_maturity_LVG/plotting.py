import matplotlib.pyplot as plt
import numpy as np

from calibration import load_c_values
from calibration import V_K
from plot_colors import maturity_colors, next_curve_color


def scatter_initial_points(K_array, initial_points, ax=None):
    K_array = np.asarray(K_array)
    initial_points = np.asarray(initial_points)

    if K_array.ndim != 2 or initial_points.ndim != 2:
        raise ValueError("K_array and initial_points must be two-dimensional")
    if K_array.shape != initial_points.shape:
        raise ValueError("K_array and initial_points must have matching shapes")

    if ax is None:
        _, ax = plt.subplots(figsize=(10, 6))
    colors = maturity_colors(K_array.shape[0])
    for maturity in range(K_array.shape[0]):
        ax.scatter(
            K_array[maturity, :],
            initial_points[maturity, :],
            color=colors[maturity],
            label=f"Maturity {maturity + 1}",
        )

    ax.set_xlabel("K")
    ax.set_ylabel("Initial point")
    ax.set_title("Initial points by maturity")
    ax.legend()
    ax.grid(True)
    return ax


def plot_V_K(S0, sigs, nus, left_bound = 0, right_bound = np.inf, ax=None, label=None, color=None):
    c_v1, c_v2 = load_c_values(S0, sigs, nus)
    K_vals = np.linspace(left_bound, right_bound, 1000)
    V_vals = V_K(S0, sigs, nus, c_v1, c_v2, K_vals, type="C")
    finite_values = V_vals[np.isfinite(V_vals)]
    if finite_values.size and np.max(np.abs(finite_values)) > 1e6:
        worst_index = np.nanargmax(np.abs(V_vals))
        print(
            "Large value detected while plotting V(K): "
            f"K={K_vals[worst_index]:.8g}, "
            f"C={V_vals[worst_index]:.8g}, "
            f"min_sigma={np.min(sigs):.8g}, "
            f"max_sigma={np.max(sigs):.8g}, "
            f"min_nu_spacing={np.min(np.diff(nus)):.8g}"
        )
    created_figure = ax is None
    if ax is None:
        _, ax = plt.subplots(figsize=(20, 8))
    ax.scatter(
        K_vals,
        V_vals,
        label=str(label),
        color=next_curve_color(ax) if color is None else color,
        s=8,
    )
    ax.set_xlabel("K")
    ax.set_ylabel("V(K)")
    ax.set_title("Plot of $C(K)$ against $K$")
    ax.legend()
    ax.grid(True)
    if created_figure:
        plt.show()


def plot_sigs(S0, sigs, nus, ax=None, label=None, color=None):
    if ax is None:
        _, ax = plt.subplots(figsize=(20, 8))
    if color is None:
        color = next_curve_color(ax)
    first = True
    # sigs describes intervals: there are len(nus)-1 finite intervals and one
    # final right-tail sigma.  Plot the tail only up to the last knot.
    for i in range(min(len(sigs), len(nus) - 1)):
        if 250 < nus[i]:
            if first:
                ax.plot(
                    [np.log(nus[i] / S0), np.log(nus[i + 1] / S0)],
                    [sigs[i], sigs[i]],
                    lw=0.5,
                    color=color,
                    label=str(label),
                )
                first = False
            else:
                ax.plot(
                    [np.log(nus[i] / S0), np.log(nus[i + 1] / S0)],
                    [sigs[i], sigs[i]],
                    lw=0.5,
                    color=color,
                )
            if i != len(nus) - 2:
                ax.plot(
                    [np.log(nus[i + 1] / S0), np.log(nus[i + 1] / S0)],
                    [sigs[i], sigs[i + 1]],
                    lw=0.5,
                    color=color,
                )
    ax.set_xlabel("ln(K/S0)")
    ax.set_ylabel("sigma")
    ax.set_title("sigma vs log-moneyness")
    ax.legend()
    ax.grid(True)
    if ax is None:
        plt.show()
