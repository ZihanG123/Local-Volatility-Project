#!/usr/bin/env python

import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from data_utils import get_spx_close
from data_utils import process_date_exdate
from plotting import plot_sigs


def load_theta(S, K, C_h, C_l, start_buf, end_buf):
    N = len(K)
    A = np.zeros((N + N + 1, N))
    b = np.zeros(N + N + 1)
    lb = np.zeros(N)
    ub = np.zeros(N)
    L = 0
    Kbar = K[-1] + end_buf

    for i in range(1, N - 1):
        A[i - 1, i - 1] = -1.0 / (K[i] - K[i - 1])
        A[i - 1, i] = 1.0 / (K[i] - K[i - 1]) + 1.0 / (K[i + 1] - K[i])
        A[i - 1, i + 1] = -1.0 / (K[i + 1] - K[i])

    for i in range(N - 1):
        A[N - 1 + i, i] = -1.0
        A[N - 1 + i, i + 1] = 1.0

    for i in range(N):
        lb[i] = max(0.0, S - K[i], C_l[i])
        ub[i] = min(S, C_h[i])

    A[2 * N - 2, N - 1] = -1
    A[2 * N - 1, 0] = -1
    b[2 * N - 1] = K[0] - S
    A[2 * N, 0] = 1.0 / (K[0] - L) + 1.0 / (K[1] - K[0])
    A[2 * N, 1] = -1.0 / (K[1] - K[0])
    b[2 * N] = (S - L) / (K[0] - L)
    A[2 * N + 1, N - 2] = -1.0 / (K[N - 1] - K[N - 2])
    A[2 * N + 1, N - 1] = 1.0 / (Kbar - K[N - 1]) + 1.0 / (K[N - 1] - K[N - 2])
    A[2 * N + 2, 0] = 1
    b[2 * N + 2] = S - L

    A = np.concatenate((A, np.identity(N), -np.identity(N)), axis=0)
    b = np.concatenate((b, ub, -lb))
    C = (lb + ub / 2).flatten()
    E = 1

    def augmented_log(value, epsilon):
        condition_true = np.log(np.maximum(value, epsilon))
        condition_false = np.log(epsilon) + (1 / epsilon) * (value - epsilon)
        return np.where(value >= epsilon, condition_true, condition_false)

    def objective(x):
        slack = b - A @ x
        return -np.sum(augmented_log(slack, E))

    def grad_objective(x):
        slack = b - A @ x
        d_aug_log = np.where(slack >= E, 1.0 / slack, 1.0 / E)
        return A.T @ d_aug_log

    for _ in range(10):
        result = minimize(objective, C, method="BFGS", jac=grad_objective)
        C = result.x
        E /= 10
    return C, np.array([])


def load_c_values(S0, sigs, nus):
    R1 = np.searchsorted(nus, S0)
    sigs1 = sigs[: R1 + 1]
    sigs2 = sigs[R1:]
    nus1 = nus[: R1 + 1]
    nus2 = nus[R1:]

    def compile_C(sigmas, points):
        N = len(sigmas)
        point_diffs = np.diff(points)
        values = np.array([[1, -1]])
        for i in range(1, N - 1):
            m = (sigmas[i] - sigmas[i - 1]) / point_diffs[i - 1]
            d = math.sqrt(1 + 4 / m**2)
            M = (sigmas[i + 1] - sigmas[i]) / point_diffs[i]
            D = math.sqrt(1 + 4 / M**2)
            r1, r2 = (1 + d) / 2, (1 - d) / 2
            r1_new, r2_new = (1 + D) / 2, (1 - D) / 2
            X = (sigmas[i] / sigmas[i - 1]) ** r1
            Y = (sigmas[i] / sigmas[i - 1]) ** r2
            fac = m / M
            A = X * (r1 * fac - r2_new) / (r1_new - r2_new)
            B = Y * (r2 * fac - r2_new) / (r1_new - r2_new)
            C = X * (r1 * fac - r1_new) / (r2_new - r1_new)
            D = Y * (r2 * fac - r1_new) / (r2_new - r1_new)
            matrix = np.array([[A, B], [C, D]])
            values = np.vstack([values, (matrix @ values[-1, :].T).T])
            if i == N - 2:
                X = values[-1, 0] * (sigmas[i + 1] / sigmas[i]) ** r1_new
                Y = values[-1, 1] * (sigmas[i + 1] / sigmas[i]) ** r2_new
                val = X + Y
                slope = X * (r1_new * M / sigmas[i + 1]) + Y * (r2_new * M / sigmas[i + 1])
                return values, val, slope
        return None

    C1, v1, Dk_v1 = compile_C(sigs1, nus1)
    C2, v2, Dk_v2 = compile_C(sigs2[::-1], nus2[::-1])
    denom = Dk_v1 * v2 - v1 * Dk_v2
    lam1, lam2 = v2 / denom, v1 / denom
    return np.vstack([C1 * lam1, [0, 0], C2[::-1] * lam2])


def validate_and_check_market(S0, sigs, nus, bid_ask_arr):
    C_vals = load_c_values(S0, sigs, nus)
    strikes = bid_ask_arr[:, 0]
    lower_bounds = bid_ask_arr[:, 1]
    upper_bounds = bid_ask_arr[:, 2]
    indices = np.searchsorted(nus, strikes)
    valid_match = np.isclose(nus[indices], strikes)
    if not np.all(valid_match):
        return False
    calculated_vals = C_vals[indices, 0] + C_vals[indices, 1]
    calculated_vals = np.where(strikes < S0, calculated_vals + S0 - strikes, calculated_vals)
    return np.all((calculated_vals >= lower_bounds) & (calculated_vals <= upper_bounds))


def objective(sigs, nus):
    return np.log(np.sum(np.diff(np.diff(sigs) / np.diff(nus)) ** 2))


def coordinate_descent(S0, sigs, nus, bid_ask_arr, limit=None, num_iterations=1, num_indices=1, target_left=None, target_right=None):
    sigs = sigs.copy()
    current_loss = objective(sigs, nus)
    loss_check = current_loss
    length = len(sigs) - num_indices + 1

    for i in range(num_iterations * length):
        if not validate_and_check_market(S0, sigs, nus, bid_ask_arr):
            print("Doesn't satisfy!!!!")
        grad_sigs = np.zeros_like(sigs)
        if i % 500 == 499:
            print("Loss:", loss_check)
            if limit is not None and loss_check - objective(sigs, nus) < limit:
                break
            loss_check = objective(sigs, nus)
        target = (sigs[:-2] * np.diff(nus[1:]) + sigs[2:] * np.diff(nus[:-1])) / (nus[2:] - nus[:-2])
        grad_sigs[1:-1] = target - sigs[1:-1]
        grad_sigs[0] = sigs[1] - sigs[0] if target_left is None else target_left - sigs[0]
        grad_sigs[-1] = sigs[-2] - sigs[-1] if target_right is None else target_right - sigs[-1]
        start = i % length
        mask = np.zeros(grad_sigs.shape, dtype=bool)
        mask[range(start, start + num_indices)] = True
        grad_sigs *= mask
        alpha = 1
        for _ in range(5):
            test_sigs = sigs + alpha * grad_sigs
            new_loss = objective(test_sigs, nus)
            if validate_and_check_market(S0, test_sigs, nus, bid_ask_arr) and new_loss < current_loss:
                sigs = test_sigs
                current_loss = new_loss
                break
            alpha *= 0.5
    return sigs


def add_nus_between(sigs, nus, num=10):
    new_nus_2d = np.linspace(nus[:-1], nus[1:], num + 1, endpoint=False, axis=1)
    new_sigs_2d = np.linspace(sigs[:-1], sigs[1:], num + 1, endpoint=False, axis=1)
    return np.append(new_nus_2d.flatten(), nus[-1]), np.append(new_sigs_2d.flatten(), sigs[-1])


def add_nus_uniform(sigs, nus, max_num=1000):
    min_length = np.min(np.diff(nus))
    for _ in range(max_num):
        index = np.argmax(np.diff(nus))
        if (nus[index + 1] - nus[index]) / 2 < min_length:
            break
        nus = np.insert(nus, index + 1, (nus[index + 1] + nus[index]) / 2)
        sigs = np.insert(sigs, index + 1, (sigs[index + 1] + sigs[index]) / 2)
    return sigs, nus


def run_optimizer(S0, init_sigs, init_nus, market_bid_ask, ax=None, label=None, color=None, target_left=None, target_right=None):
    plot_sigs(init_sigs, init_nus, ax=ax, label=label, color=color)
    final_sigs = coordinate_descent(S0, init_sigs, init_nus, market_bid_ask, limit=0.01, num_iterations=1000000)
    final_sigs, final_nus = add_nus_uniform(final_sigs, init_nus)
    final_sigs = coordinate_descent(S0, final_sigs, final_nus, market_bid_ask, limit=0.0001, num_iterations=1000000, num_indices=len(init_nus) // 10)
    plot_sigs(final_sigs, final_nus, ax=ax, label=label, color=color)
    print("Initial:", objective(init_sigs, init_nus), "Final:", objective(final_sigs, final_nus))


def test_index(index, dataframe, start_buf, end_buf):
    unique_date_exdate_combinations = dataframe[["date", "exdate"]].drop_duplicates()
    date = unique_date_exdate_combinations.iloc[index, 0]
    exdate = unique_date_exdate_combinations.iloc[index, 1]
    print("Date:", date, "ExDate:", exdate)
    K, C_l, C_h = process_date_exdate(dataframe, date, exdate, get_spx_close(date))
    S0 = float(get_spx_close(date))
    market_bid_ask = np.column_stack([K, C_l, C_h])
    initial_sigs, initial_nus = load_theta(S0, K, C_h, C_l, start_buf, end_buf)
    if initial_sigs is None:
        return None
    return run_optimizer(S0, initial_sigs, initial_nus, market_bid_ask)


if __name__ == "__main__":
    dataframe = pd.read_csv("datasets/SPX_opt_2011_2012.csv")
    test_index(0, dataframe, 100, 100)
