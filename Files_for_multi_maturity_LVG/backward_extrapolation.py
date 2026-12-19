"""Black-Scholes inversion and fixed-smile extrapolation before T1."""
import numpy as np
from scipy.special import ndtr
from vollib.black_scholes.implied_volatility import implied_volatility as _vollib_implied_volatility

from calibration import V_K, load_c_values


def _implied_total_std(S0, strikes, call_prices, T1):
    """Invert the first call slice into total implied standard deviations.

    ``vollib`` returns annualized volatility.  Multiplying by ``sqrt(T1)``
    converts it to the total standard deviation used by the PDF.  The OTM put
    is used below spot and the OTM call above spot to avoid intrinsic-value
    cancellation in the inversion.
    """
    strikes = np.asarray(strikes, dtype=float)
    call_prices = np.asarray(call_prices, dtype=float)
    total_std = np.empty(strikes.shape, dtype=float)

    for index, (strike, call_price) in enumerate(zip(strikes, call_prices)):
        if strike <= 0 or not np.isfinite(call_price):
            raise ValueError("Backward extrapolation requires finite positive strikes and prices")
        if strike < S0:
            price = call_price - (S0 - strike)
            flag = "p"
        else:
            price = call_price
            flag = "c"
        if not np.isfinite(price) or price <= 0:
            raise ValueError(
                f"Cannot invert implied volatility at strike {strike}: "
                f"non-positive OTM value {price}"
            )
        try:
            implied_volatility = _vollib_implied_volatility(
                price, S0, strike, T1, 0.0, flag
            )
        except Exception as error:
            raise ValueError(
                f"vollib could not invert the OTM price at strike {strike}: "
                f"{price}"
            ) from error
        if not np.isfinite(implied_volatility) or implied_volatility <= 0:
            raise ValueError(
                f"vollib returned an invalid implied volatility at strike {strike}: "
                f"{implied_volatility}"
            )
        total_std[index] = implied_volatility * np.sqrt(T1)
    return total_std


def _backward_extrapolation_grid(
    S0, strikes, times, T1, base_call, base_call_prime,
    base_call_double_prime,
):
    """Evaluate the PDF's fixed-implied-volatility surface for ``0 < T < T1``."""
    strikes = np.asarray(strikes, dtype=float)
    times = np.asarray(times, dtype=float)
    base_call = np.asarray(base_call, dtype=float)
    base_call_prime = np.asarray(base_call_prime, dtype=float)
    base_call_double_prime = np.asarray(base_call_double_prime, dtype=float)
    if T1 <= 0 or np.any(strikes <= 0):
        raise ValueError("Backward extrapolation requires T1 and strikes to be positive")
    if any(values.shape != strikes.shape for values in (
        base_call, base_call_prime, base_call_double_prime,
    )):
        raise ValueError("Backward-extrapolation base arrays must match strikes")
    if np.any(~np.isfinite(times)) or np.any((times <= 0) | (times > T1)):
        raise ValueError("Backward extrapolation requires 0 < T <= T1")

    total_std = _implied_total_std(S0, strikes, base_call, T1)
    log_moneyness = np.log(S0 / strikes)
    d_minus = log_moneyness / total_std - 0.5 * total_std
    density = np.exp(-0.5 * d_minus**2) / np.sqrt(2.0 * np.pi)
    if np.any(density == 0) or np.any(~np.isfinite(density)):
        raise FloatingPointError(
            "Backward extrapolation encountered an underflowed base density"
        )

    h = (base_call_prime + ndtr(d_minus)) / density
    A = (1.0 + h * log_moneyness / total_std) ** 2
    G = strikes * total_std * base_call_double_prime / density
    D = (total_std * h) ** 2 / 4.0
    if np.any(~np.isfinite([total_std, h, A, G, D])):
        raise FloatingPointError(
            "Backward extrapolation produced nonfinite implied-volatility coefficients"
        )

    u = times[:, None] / T1
    sqrt_u = np.sqrt(u)
    z = total_std[None, :] * sqrt_u
    d_plus = log_moneyness[None, :] / z + 0.5 * z
    d_minus = log_moneyness[None, :] / z - 0.5 * z
    phi_d_minus = np.exp(-0.5 * d_minus**2) / np.sqrt(2.0 * np.pi)
    g = (
        (1.0 - u) * A[None, :]
        + u * G[None, :]
        + u * (1.0 - u) * D[None, :]
    )
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        call = S0 * ndtr(d_plus) - strikes[None, :] * ndtr(d_minus)
        call_double_prime = (
            phi_d_minus
            / (strikes[None, :] * total_std[None, :] * sqrt_u)
            * g
        )
        call_time_derivative = (
            strikes[None, :]
            * phi_d_minus
            * total_std[None, :]
            / (2.0 * T1 * sqrt_u)
        )
        local_vol = total_std[None, :] / np.sqrt(T1 * g)
    return call, call_double_prime, call_time_derivative, local_vol


def calculate_t1_implied_volatility(
    S0, sigs, nus, T1, *, num_log_moneyness=10000,
):
    """Return log-moneyness and the first calibrated slice's implied volatility in the supplied time units.

    A dedicated positive-strike grid is created in log-moneyness space.  Points
    where the tail price is below vollib's resolvable precision are left as
    gaps rather than assigned an artificial implied volatility.
    """
    if T1 <= 0:
        raise ValueError("T1 must be positive for implied-volatility inversion")
    if num_log_moneyness < 2:
        raise ValueError("num_log_moneyness must be at least 2")

    log_moneyness = np.linspace(-20.0, 20.0, num_log_moneyness)
    strikes = S0 * np.exp(log_moneyness)
    c_v1, c_v2 = load_c_values(S0, sigs, nus)
    t1_call_prices = V_K(
        S0, sigs, nus, c_v1, c_v2, strikes, type="C"
    )

    implied_volatility = np.full(strikes.shape, np.nan, dtype=float)
    for index, (strike, call_price) in enumerate(zip(strikes, t1_call_prices)):
        try:
            total_std = _implied_total_std(
                S0,
                np.asarray([strike]),
                np.asarray([call_price]),
                T1,
            )[0]
            implied_volatility[index] = total_std / np.sqrt(T1)
        except (ValueError, FloatingPointError):
            # Extreme tail points can be below vollib's resolvable price
            # precision. Leave those points as gaps rather than inventing an IV.
            continue

    finite = np.isfinite(implied_volatility)
    if not np.any(finite):
        raise ValueError("No finite T1 implied-volatility values could be inverted")

    return log_moneyness, implied_volatility
