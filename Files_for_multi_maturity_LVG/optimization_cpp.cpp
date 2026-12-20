#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace py = pybind11;
using Vector = std::vector<double>;
using Coefficients = std::vector<std::array<double, 2>>;

struct Curve {
    Vector sigs;
    Vector nus;
    Coefficients c1;
    Coefficients c2;
};

using Point = std::array<double, 2>;
using LowerBound = std::vector<Point>;

std::array<double, 2> coefficients_from_value_slope(
    double value, double slope, double sigma) {
    return {
        0.5 * (value - sigma * slope),
        0.5 * (value + sigma * slope),
    };
}

Vector read_vector(py::handle object, const std::string& name) {
    using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;
    Array array = Array::ensure(object);
    if (!array || array.ndim() != 1) {
        throw py::value_error(name + " must be a one-dimensional numeric array");
    }
    const auto view = array.unchecked<1>();
    Vector result(static_cast<size_t>(array.shape(0)));
    for (py::ssize_t i = 0; i < array.shape(0); ++i) {
        result[static_cast<size_t>(i)] = view(i);
    }
    return result;
}

std::vector<std::array<double, 3>> read_market(py::handle object) {
    using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;
    Array array = Array::ensure(object);
    if (!array || array.ndim() != 2 || array.shape(1) != 3) {
        throw py::value_error("each bid/ask array must have shape (n, 3)");
    }
    const auto view = array.unchecked<2>();
    std::vector<std::array<double, 3>> result(
        static_cast<size_t>(array.shape(0)));
    for (py::ssize_t i = 0; i < array.shape(0); ++i) {
        result[static_cast<size_t>(i)] = {view(i, 0), view(i, 1), view(i, 2)};
    }
    return result;
}

Coefficients make_coefficients1(double S0, const Vector& sigs, const Vector& nus,
                                size_t split, double alpha, double s) {
    (void)S0;
    const size_t count = split + 1;
    if (split == 0 || split >= nus.size() || count >= sigs.size()) {
        throw py::value_error("curve knots must straddle S0 with intervals on both sides");
    }
    Coefficients result;
    result.reserve(count);

    // c1[0] is the normalized left-tail state.  Each c1[i + 1] is anchored
    // at the right endpoint nus[i + 1] of [nus[i], nus[i + 1]].
    result.push_back({1.0, 0.0});
    const double left_tail_slope =
        (1.0 + alpha * std::pow(s, alpha - 1.0) / sigs[0]) / nus[0];

    for (size_t i = 0; i + 1 < count; ++i) {
        const double a = result[i][0] + result[i][1];
        double b;
        double sigma;
        double dist;
        if (i == 0) {
            b = left_tail_slope;
        } else {
            sigma = sigs[i];
            b = (result[i][0] - result[i][1]) / sigma;
        }
        sigma = sigs[i + 1];
        dist = nus[i + 1] - nus[i];
        const double x = dist / sigma;
        const double cosh_x = std::cosh(x);
        const double sinh_x = std::sinh(x);
        const double value = a * cosh_x + sigma * b * sinh_x;
        const double slope = (a / sigma) * sinh_x + b * cosh_x;
        // Left-side coefficients use c0 - c1 = sigma * dV/dK.
        result.push_back({
            0.5 * (value + sigma * slope),
            0.5 * (value - sigma * slope),
        });
    }
    return result;
}

Coefficients make_coefficients2(double S0, const Vector& sigs, const Vector& nus,
                                size_t split, double alpha, double s) {
    (void)S0;
    // Right coefficients correspond to nus[split:] and sigs[split + 1:].
    // sigs.back() is the separate right-tail sigma.
    const size_t count = nus.size() - split;
    if (count == 0 || split == 0 || split + count > nus.size()) {
        throw py::value_error("curve knots must straddle S0 with intervals on both sides");
    }
    Coefficients result(count);
    // Infinite right tail: match calibration.load_c_values, where the
    // terminal right-tail coefficients are normalized to [1, 0].
    result[count - 1] = {1.0, 0.0};

    for (size_t i = count - 1; i > 0; --i) {
        const double a = result[i][0] + result[i][1];
        double b;
        if (i == count - 1) {
            b = -alpha * std::pow(s, alpha - 1.0) /
                (sigs.back() * nus.back());
        } else {
            b = (-result[i][0] + result[i][1]) / sigs[split + i + 1];
        }
        const double dist = nus[split + i] - nus[split + i - 1];
        const double sigma = sigs[split + i];
        const double x = dist / sigma;
        const double cosh_x = std::cosh(x);
        const double sinh_x = std::sinh(x);
        const double value = a * cosh_x - sigma * b * sinh_x;
        const double slope = -(a / sigma) * sinh_x + b * cosh_x;
        result[i - 1] = coefficients_from_value_slope(value, slope, sigma);
    }
    return result;
}

Curve make_curve(double S0, Vector sigs, Vector nus, double alpha, double s) {
    if (sigs.size() != nus.size() + 1 || sigs.size() < 2 ||
        !std::is_sorted(nus.begin(), nus.end())) {
        throw py::value_error("each curve requires increasing nus and len(sigs) == len(nus) + 1");
    }
    const size_t split = static_cast<size_t>(
        std::lower_bound(nus.begin(), nus.end(), S0) - nus.begin());
    Curve curve{std::move(sigs), std::move(nus), {}, {}};
    curve.c1 = make_coefficients1(S0, curve.sigs, curve.nus, split, alpha, s);
    curve.c2 = make_coefficients2(S0, curve.sigs, curve.nus, split, alpha, s);

    const auto& left = curve.c1.back();
    const double v1 = left[0] + left[1];
    const double dv1 = (left[0] - left[1]) / curve.sigs[split];
    const auto& right = curve.c2.front();
    const double v2 = right[0] + right[1];
    const double dv2 = (-right[0] + right[1]) / curve.sigs[split + 1];
    const double denominator = dv1 * v2 - v1 * dv2;
    const double lambda1 = v2 / denominator;
    const double lambda2 = v1 / denominator;
    for (auto& coeff : curve.c1) {
        coeff[0] *= lambda1;
        coeff[1] *= lambda1;
    }
    for (auto& coeff : curve.c2) {
        coeff[0] *= lambda2;
        coeff[1] *= lambda2;
    }
    return curve;
}

Vector evaluate_interior(const Curve& curve, double S0, const Vector& strikes,
                         bool call_value, bool derivative = false) {
    // Callers provide strikes in increasing order and within the curve domain.
    // Split once at S0 instead of branching or masking every strike.
    const size_t split = static_cast<size_t>(
        std::lower_bound(curve.nus.begin(), curve.nus.end(), S0) - curve.nus.begin());
    Vector values(strikes.size(), 0.0);
    const size_t strike_split = static_cast<size_t>(
        std::lower_bound(strikes.begin(), strikes.end(), S0) - strikes.begin());
    for (size_t i = 0; i < strike_split; ++i) {
        const double strike = strikes[i];
        const auto end = curve.nus.begin() + static_cast<ptrdiff_t>(split + 1);
        size_t index = static_cast<size_t>(
            std::lower_bound(curve.nus.begin(), end, strike) - curve.nus.begin());
        index = std::clamp(index, size_t{1}, curve.c1.size() - 1);
        const size_t interval = index - 1;
        const size_t coeff_index = interval + 1;
        const double dist = strike - curve.nus[index];
        const double sigma = curve.sigs[coeff_index];
        const auto& coeff = curve.c1[coeff_index];
        const double x = dist / sigma;
        const double cosh_x = std::cosh(x);
        const double sinh_x = std::sinh(x);
        const double coeff_sum = coeff[0] + coeff[1];
        const double coeff_difference = coeff[0] - coeff[1];
        if (derivative) {
            values[i] = (coeff_difference * cosh_x +
                         coeff_sum * sinh_x) / sigma;
            if (call_value) values[i] -= 1.0;
        } else {
            values[i] = coeff_sum * cosh_x + coeff_difference * sinh_x;
            if (call_value) values[i] += S0 - strike;
        }
    }
    for (size_t i = strike_split; i < strikes.size(); ++i) {
        const double strike = strikes[i];
        const auto begin = curve.nus.begin() + static_cast<ptrdiff_t>(split);
        size_t index = static_cast<size_t>(
            std::upper_bound(begin, curve.nus.end(), strike) - begin);
        index = std::clamp(index, size_t{1}, curve.c2.size());
        const size_t coeff_index = index - 1;
        const double dist = strike - curve.nus[split + coeff_index];
        const double sigma = curve.sigs[split + coeff_index + 1];
        const auto& coeff = curve.c2[coeff_index];
        const double x = dist / sigma;
        const double cosh_x = std::cosh(x);
        const double sinh_x = std::sinh(x);
        const double coeff_sum = coeff[0] + coeff[1];
        const double coeff_difference = coeff[1] - coeff[0];
        if (derivative) {
            values[i] = (coeff_difference * cosh_x +
                         coeff_sum * sinh_x) / sigma;
        } else {
            values[i] = coeff_sum * cosh_x + coeff_difference * sinh_x;
        }
    }
    return values;
}

double shifted_log_weibull_exponent(double z, double sigma,
                                    double alpha, double s) {
    return std::pow(s, alpha) * std::expm1(
        alpha * std::log1p(z / s)
    ) / sigma;
}

Vector evaluate(const Curve& curve, double S0, const Vector& strikes,
                bool call_value, bool derivative, double alpha, double s) {
    const double Kmin = curve.nus.front();
    const double Kbar = curve.nus.back();
    // The terminal pair stores the tail value, not interior coefficients.
    const std::array<double, 2> boundary_values{curve.c1.front()[0], curve.c2.back()[0]};

    Vector values(strikes.size(), 0.0);
    Vector interior_strikes;
    std::vector<size_t> interior_indices;
    interior_strikes.reserve(strikes.size());
    interior_indices.reserve(strikes.size());
    for (size_t i = 0; i < strikes.size(); ++i) {
        if (strikes[i] >= Kmin && strikes[i] < Kbar) {
            interior_strikes.push_back(strikes[i]);
            interior_indices.push_back(i);
        }
    }
    if (!interior_strikes.empty()) {
        const Vector interior_values = evaluate_interior(
            curve, S0, interior_strikes, call_value, derivative
        );
        for (size_t i = 0; i < interior_values.size(); ++i) {
            values[interior_indices[i]] = interior_values[i];
        }
    }

    for (size_t i = 0; i < strikes.size(); ++i) {
        const double strike = strikes[i];
        if (strike < Kmin) {
            const double positive_strike = std::max(
                strike, std::numeric_limits<double>::min()
            );
            const double z = std::log(Kmin / positive_strike);
            const double sigma = curve.sigs.front();
            const double H = shifted_log_weibull_exponent(z, sigma, alpha, s);
            const double H_prime = alpha * std::pow(s + z, alpha - 1.0) / sigma;
            const double scaled = boundary_values[0] *
                positive_strike / Kmin * std::exp(-H);
            if (derivative) {
                values[i] = strike == 0.0 ? 0.0 :
                    boundary_values[0] / Kmin * std::exp(-H) * (1.0 + H_prime);
                if (call_value) values[i] -= 1.0;
            } else {
                values[i] = strike == 0.0 ? 0.0 : scaled;
                if (call_value) values[i] += S0 - strike;
            }
        } else if (strike >= Kbar) {
            const double z = std::log(strike / Kbar);
            const double sigma = curve.sigs.back();
            const double H = shifted_log_weibull_exponent(z, sigma, alpha, s);
            const double H_prime = alpha * std::pow(s + z, alpha - 1.0) / sigma;
            const double exponential = std::exp(-H);
            if (derivative) {
                values[i] = -boundary_values[1] * exponential * H_prime / strike;
            } else {
                values[i] = boundary_values[1] * exponential;
            }
        }
    }
    return values;
}

LowerBound generate_lower_bound(const Curve& curve, double S0, int num_strikes,
                                double alpha, double s) {
    Vector strikes(static_cast<size_t>(num_strikes));
    for (int i = 0; i < num_strikes; ++i) {
        const double u = static_cast<double>(i) / (num_strikes - 1);
        strikes[static_cast<size_t>(i)] = curve.nus.front() +
            (curve.nus.back() - curve.nus.front()) * u;
    }
    const Vector values = evaluate(curve, S0, strikes, true, false, alpha, s);
    const Vector slopes = evaluate(curve, S0, strikes, true, true, alpha, s);
    LowerBound result;
    result.reserve(static_cast<size_t>(num_strikes - 1));
    for (int i = 0; i + 1 < num_strikes; ++i) {
        const size_t j = static_cast<size_t>(i);
        const double slope_difference = slopes[j] - slopes[j + 1];
        const double intersection_strike =
            (values[j + 1] - values[j] + slopes[j] * strikes[j] -
             slopes[j + 1] * strikes[j + 1]) / slope_difference;
        const double intersection_value = values[j] + slopes[j] *
            (intersection_strike - strikes[j]);
        result.push_back({intersection_strike, intersection_value});
    }
    return result;
}

double objective(const Vector& sigs) {
    double result = 0.0;
    for (size_t i = 0; i + 1 < sigs.size(); ++i) {
        const double difference = sigs[i + 1] - sigs[i];
        result += difference * difference;
    }
    return result;
}

double sigma_hat(double sigma, double K, double A, double B) {
    const double curvature_factor = A + B * sigma;
    if (!(sigma > 0.0) || !(curvature_factor > 0.0)) {
        throw py::value_error("endpoint sigma is outside the convexity domain");
    }
    return K * sigma / std::sqrt(curvature_factor);
}

Vector sigma_hat_endpoints(const Curve& curve, double alpha, double s) {
    const double A = alpha * alpha * std::pow(s, 2.0 * alpha - 2.0);
    const double B = alpha * std::pow(s, alpha - 2.0) *
        (s - alpha + 1.0);
    return {
        sigma_hat(curve.sigs.front(), curve.nus.front(), A, B),
        sigma_hat(curve.sigs.back(), curve.nus.back(), A, B),
    };
}

Vector sigma_coordinates(const Curve& curve, double alpha, double s) {
    Vector result = curve.sigs;
    const Vector endpoints = sigma_hat_endpoints(curve, alpha, s);
    result.front() = endpoints.front();
    result.back() = endpoints.back();
    return result;
}

Vector original_sigma_coordinates(const Vector& sigma_hat,
                                  const Vector& nus,
                                  double alpha, double s) {
    Vector result = sigma_hat;
    const double A = alpha * alpha * std::pow(s, 2.0 * alpha - 2.0);
    const double B = alpha * std::pow(s, alpha - 2.0) *
        (s - alpha + 1.0);
    if (!(sigma_hat.front() > 0.0) || !(sigma_hat.back() > 0.0)) {
        throw py::value_error("invalid sigma-hat endpoint coordinate");
    }
    const auto inverse = [A, B](double hat, double K) {
        const double discriminant = B * B * hat * hat + 4.0 * A * K * K;
        const double root = std::sqrt(discriminant);
        if (B < 0.0) {
            return 2.0 * A * hat / (root - B * hat);
        }
        return hat * (B * hat + root) / (2.0 * K * K);
    };
    result.front() = inverse(sigma_hat.front(), nus.front());
    result.back() = inverse(sigma_hat.back(), nus.back());
    return result;
}

double left_sigma_hat_lower_bound(const Curve& curve, double S0,
                                  double alpha, double s) {
    const Vector boundary_strike{curve.nus.front()};
    const double Kmin = curve.nus.front();
    const double time_value = evaluate(
        curve, S0, boundary_strike, false, false, alpha, s
    ).front();
    const double v = time_value / Kmin;
    const double factor = (1.0 - v) *
        (1.0 - v * (alpha - 1.0) / s);
    if (!(0.0 < v && v < 1.0) || !(factor > 0.0)) {
        return INFINITY;
    }
    return Kmin * v / std::sqrt(factor);
}

bool market_valid(const Curve& curve, double S0,
                  const std::vector<std::array<double, 3>>& market,
                  double alpha, double s) {
    Vector strikes;
    strikes.reserve(market.size());
    for (const auto& row : market) strikes.push_back(row[0]);
    const Vector values = evaluate(curve, S0, strikes, true, false, alpha, s);
    for (size_t i = 0; i < market.size(); ++i) {
        if (values[i] < market[i][1] || values[i] > market[i][2]) return false;
    }
    return true;
}

bool monotonicity_valid(const std::vector<Curve>& curves,
                        const std::vector<LowerBound>& lower_bounds,
                        const Curve& candidate, double S0, size_t index,
                        int num_strikes, LowerBound& candidate_lower_bound,
                        double alpha, double s) {
    const Vector candidate_sigma_hat = sigma_hat_endpoints(candidate, alpha, s);
    if (candidate_sigma_hat[0] < left_sigma_hat_lower_bound(
        candidate, S0, alpha, s)) {
        return false;
    }
    if (curves.size() <= 1) return true;
    const double kmin = curves.front().nus.front();
    double kbar = curves.front().nus.back();
    for (const auto& curve : curves) {
        kbar = std::max(kbar, curve.nus.back());
    }
    const Vector tail_strikes{ kmin, kbar };
    const Vector candidate_tail_values = evaluate(
        candidate, S0, tail_strikes, false, false, alpha, s
    );

    candidate_lower_bound = generate_lower_bound(
        candidate, S0, num_strikes, alpha, s
    );
    if (index > 0) {
        const Curve& previous = curves[index - 1];
        const Vector previous_tail_values = evaluate(
            previous, S0, tail_strikes, false, false, alpha, s
        );
        const Vector previous_sigma_hat = sigma_hat_endpoints(previous, alpha, s);
        if (previous_tail_values[0] > candidate_tail_values[0] ||
            previous_tail_values[1] > candidate_tail_values[1] ||
            previous_sigma_hat[0] > candidate_sigma_hat[0] ||
            previous_sigma_hat[1] > candidate_sigma_hat[1]) {
            return false;
        }
        Vector strikes;
        Vector bound_values;
        for (const auto& point : candidate_lower_bound) {
            strikes.push_back(point[0]);
            bound_values.push_back(point[1]);
        }
        const Vector previous_values = evaluate(
            curves[index - 1], S0, strikes, true, false, alpha, s
        );
        for (size_t i = 0; i < strikes.size(); ++i) {
            if (!(previous_values[i] < bound_values[i])) return false;
        }
    }
    if (index + 1 < curves.size()) {
        const Curve& next = curves[index + 1];
        const Vector next_tail_values = evaluate(
            next, S0, tail_strikes, false, false, alpha, s
        );
        const Vector next_sigma_hat = sigma_hat_endpoints(next, alpha, s);
        if (candidate_tail_values[0] > next_tail_values[0] ||
            candidate_tail_values[1] > next_tail_values[1] ||
            candidate_sigma_hat[0] > next_sigma_hat[0] ||
            candidate_sigma_hat[1] > next_sigma_hat[1]) {
            return false;
        }
        Vector strikes;
        Vector bound_values;
        for (const auto& point : lower_bounds[index + 1]) {
            strikes.push_back(point[0]);
            bound_values.push_back(point[1]);
        }
        const Vector candidate_values = evaluate(
            candidate, S0, strikes, true, false, alpha, s
        );
        for (size_t i = 0; i < strikes.size(); ++i) {
            if (!(candidate_values[i] < bound_values[i])) return false;
        }
    }
    return true;
}

py::array_t<double> to_numpy(const Vector& values) {
    py::array_t<double> result(values.size());
    auto view = result.mutable_unchecked<1>();
    for (size_t i = 0; i < values.size(); ++i) view(static_cast<py::ssize_t>(i)) = values[i];
    return result;
}

py::array_t<double> to_numpy(const LowerBound& values) {
    py::array_t<double> result({static_cast<py::ssize_t>(values.size()), py::ssize_t{2}});
    auto view = result.mutable_unchecked<2>();
    for (size_t i = 0; i < values.size(); ++i) {
        view(static_cast<py::ssize_t>(i), 0) = values[i][0];
        view(static_cast<py::ssize_t>(i), 1) = values[i][1];
    }
    return result;
}

py::list coordinate_descent(double S0, py::sequence sigs_nus_compiled,
                            py::sequence bid_ask_compiled,
                            int num_iterations, int num_indices,
                            int num_strikes, double alpha, double s) {
    const size_t maturity_count = static_cast<size_t>(sigs_nus_compiled.size());
    if (bid_ask_compiled.size() != sigs_nus_compiled.size()) {
        throw py::value_error("sigs_nus_compiled and bid_ask_compiled must have equal lengths");
    }
    std::vector<Curve> curves;
    std::vector<std::vector<std::array<double, 3>>> markets;
    curves.reserve(maturity_count);
    markets.reserve(maturity_count);
    for (size_t i = 0; i < maturity_count; ++i) {
        py::sequence pair = py::reinterpret_borrow<py::sequence>(sigs_nus_compiled[i]);
        if (pair.size() != 2) throw py::value_error("each maturity must contain (sigs, nus)");
        curves.push_back(make_curve(
            S0,
            read_vector(pair[0], "sigs"),
            read_vector(pair[1], "nus"),
            alpha,
            s
        ));
        markets.push_back(read_market(bid_ask_compiled[i]));
    }
    std::vector<LowerBound> lower_bounds(maturity_count);
    if (maturity_count > 1) {
        for (size_t i = 0; i < maturity_count; ++i) {
            lower_bounds[i] = generate_lower_bound(
                curves[i], S0, num_strikes, alpha, s
            );
        }
    }

    for (int iteration = 0; iteration < num_iterations; ++iteration) {
        for (size_t maturity = 0; maturity < maturity_count; ++maturity) {
            Curve& current = curves[maturity];
            double current_loss = objective(
                sigma_coordinates(current, alpha, s)
            );
            if (!market_valid(current, S0, markets[maturity], alpha, s)) {
                Vector market_strikes;
                market_strikes.reserve(markets[maturity].size());
                for (const auto& row : markets[maturity]) {
                    market_strikes.push_back(row[0]);
                }
                const Vector model_values = evaluate(
                    current, S0, market_strikes, true, false, alpha, s
                );
                for (size_t row = 0; row < markets[maturity].size(); ++row) {
                    const double bid = markets[maturity][row][1];
                    const double ask = markets[maturity][row][2];
                    const double model = model_values[row];
                    if (!std::isfinite(model) || model < bid || model > ask) {
                        throw py::value_error(
                            "Initial market constraint failure: maturity=" +
                            std::to_string(maturity + 1) +
                            ", strike=" + std::to_string(market_strikes[row]) +
                            ", model=" + std::to_string(model) +
                            ", bid=" + std::to_string(bid) +
                            ", ask=" + std::to_string(ask)
                        );
                    }
                }
                throw py::value_error(
                    "Initial sigs and nus do not satisfy market constraints"
                );
            }
            if (num_indices < 0) throw py::value_error("num_indices must be nonnegative");
            const int length = static_cast<int>(current.sigs.size()) - num_indices + 1;
            if (length <= 0) continue;

            for (int coordinate = 0; coordinate < length; ++coordinate) {
                const Vector current_sigma_hat = sigma_coordinates(current, alpha, s);
                Vector gradient(current.sigs.size(), 0.0);
                if (current.sigs.size() > 2) {
                    for (size_t j = 1; j + 1 < current.sigs.size(); ++j) {
                        gradient[j] = (current_sigma_hat[j - 1] +
                                       current_sigma_hat[j + 1]) / 2.0 -
                            current_sigma_hat[j];
                    }
                }
                gradient.front() = current_sigma_hat[1] - current_sigma_hat[0];
                gradient.back() = current_sigma_hat[current_sigma_hat.size() - 2] -
                    current_sigma_hat.back();
                const int start = coordinate % length;
                for (size_t j = 0; j < gradient.size(); ++j) {
                    if (static_cast<int>(j) < start ||
                        static_cast<int>(j) >= start + num_indices) {
                        gradient[j] = 0.0;
                    }
                }

                double step_size = 1.0;
                for (int backtrack = 0; backtrack < 5; ++backtrack) {
                    Vector test_sigma_hat = current_sigma_hat;
                    for (size_t j = 0; j < test_sigma_hat.size(); ++j) {
                        test_sigma_hat[j] += step_size * gradient[j];
                    }
                    Vector test_sigs = original_sigma_coordinates(
                        test_sigma_hat, current.nus, alpha, s
                    );
                    const double test_loss = objective(test_sigma_hat);
                    if (test_loss < current_loss) {
                        Curve candidate = make_curve(
                            S0, test_sigs, current.nus, alpha, s
                        );
                        if (market_valid(candidate, S0, markets[maturity], alpha, s)) {
                            LowerBound candidate_lower_bound;
                            if (monotonicity_valid(curves, lower_bounds, candidate,
                                                   S0, maturity, num_strikes,
                                                   candidate_lower_bound,
                                                   alpha, s)) {
                                current = std::move(candidate);
                                current_loss = test_loss;
                                if (maturity_count > 1) {
                                    lower_bounds[maturity] =
                                        std::move(candidate_lower_bound);
                                }
                                break;
                            }
                        }
                    }
                    step_size *= 0.5;
                }
            }
        }
    }

    py::list result;
    for (const auto& curve : curves) {
        result.append(py::make_tuple(to_numpy(curve.sigs), to_numpy(curve.nus)));
    }
    return result;
}

PYBIND11_MODULE(_optimization_cpp, module) {
    module.doc() = "Native coordinate-descent optimizer for CompFi";
    module.def("coordinate_descent", &coordinate_descent,
               py::arg("S0"), py::arg("sigs_nus_compiled"),
               py::arg("bid_ask_compiled"), py::arg("num_iterations") = 1,
               py::arg("num_indices") = 1, py::arg("num_strikes") = 75,
               py::arg("alpha") = 0.5, py::arg("s") = 1.0);
}
