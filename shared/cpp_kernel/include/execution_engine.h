/**
 * execution_engine.h - C++ execution kernel for Treasury futures.
 *
 * High-performance implementations of:
 *   - TWAP schedule generation
 *   - VWAP schedule generation
 *   - Almgren-Chriss market impact model
 *   - Adaptive (sinh) trajectory
 *
 * Header-only; included by pybind_module.cpp for Python bindings.
 */

#ifndef EXECUTION_ENGINE_H
#define EXECUTION_ENGINE_H

#include <vector>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <string>

namespace execution_kernel {

struct FuturesSpec {
    std::string ticker;
    std::string name;
    int tenor;
    double tick_size;
    double contract_size;
    int avg_daily_volume;
    double daily_vol_bps;
};

inline std::vector<FuturesSpec> treasury_futures_specs() {
    return {
        {"ZT", "2-Year T-Note",  2, 1.0/128, 200000.0,  800000, 4.5},
        {"ZF", "5-Year T-Note",  5, 1.0/128, 100000.0,  600000, 7.0},
        {"ZN", "10-Year T-Note", 10, 1.0/64, 100000.0, 1200000, 9.5},
        {"ZB", "30-Year T-Bond", 30, 1.0/32, 100000.0,  350000, 15.0},
    };
}

inline FuturesSpec get_futures_spec(const std::string& ticker) {
    auto specs = treasury_futures_specs();
    for (const auto& s : specs) {
        if (s.ticker == ticker) return s;
    }
    throw std::invalid_argument("Unknown ticker: " + ticker);
}

struct ExecSlice {
    int slice_index;
    double time_fraction;
    int quantity;
    int cumulative_quantity;
    double weight;
};

inline std::vector<ExecSlice> twap_schedule(int total_contracts, int n_slices = 13) {
    std::vector<ExecSlice> result;
    result.reserve(n_slices);
    int base = total_contracts / n_slices;
    int remainder = total_contracts % n_slices;
    int cumulative = 0;
    for (int i = 0; i < n_slices; ++i) {
        int qty = base + (i < remainder ? 1 : 0);
        cumulative += qty;
        result.push_back({i, static_cast<double>(i + 1) / n_slices, qty, cumulative, 1.0 / n_slices});
    }
    return result;
}

inline std::vector<ExecSlice> vwap_schedule(int total_contracts) {
    std::vector<double> profile = {0.12, 0.09, 0.07, 0.06, 0.05, 0.05, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.11};
    double sum = 0.0;
    for (double v : profile) sum += v;
    for (double& v : profile) v /= sum;
    int n = static_cast<int>(profile.size());
    std::vector<int> quantities(n);
    std::vector<double> fracs(n);
    int allocated = 0;
    for (int i = 0; i < n; ++i) {
        double raw = profile[i] * total_contracts;
        quantities[i] = static_cast<int>(std::floor(raw));
        fracs[i] = raw - quantities[i];
        allocated += quantities[i];
    }
    int remaining = total_contracts - allocated;
    std::vector<int> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + remaining, idx.end(),
        [&fracs](int a, int b) { return fracs[a] > fracs[b]; });
    for (int i = 0; i < remaining; ++i) quantities[idx[i]] += 1;
    std::vector<ExecSlice> result;
    result.reserve(n);
    int cumulative = 0;
    for (int i = 0; i < n; ++i) {
        cumulative += quantities[i];
        result.push_back({i, static_cast<double>(i + 1) / n, quantities[i], cumulative, profile[i]});
    }
    return result;
}

inline std::vector<ExecSlice> adaptive_schedule(int total_contracts, double kappa = 1.0, int n_slices = 13) {
    std::vector<double> traj(n_slices + 1);
    if (std::abs(kappa) < 1e-6) {
        for (int i = 0; i <= n_slices; ++i) traj[i] = static_cast<double>(i) / n_slices;
    } else {
        double sinh_k = std::sinh(kappa);
        for (int i = 0; i <= n_slices; ++i) {
            double t = static_cast<double>(i) / n_slices;
            traj[i] = 1.0 - std::sinh(kappa * (1.0 - t)) / sinh_k;
        }
    }
    std::vector<int> quantities(n_slices);
    int allocated = 0;
    for (int i = 0; i < n_slices; ++i) {
        double raw = (traj[i + 1] - traj[i]) * total_contracts;
        quantities[i] = static_cast<int>(std::round(raw));
        allocated += quantities[i];
    }
    quantities[n_slices - 1] += (total_contracts - allocated);
    std::vector<ExecSlice> result;
    result.reserve(n_slices);
    int cumulative = 0;
    for (int i = 0; i < n_slices; ++i) {
        cumulative += quantities[i];
        result.push_back({i, traj[i + 1], quantities[i], cumulative,
            static_cast<double>(quantities[i]) / std::max(total_contracts, 1)});
    }
    return result;
}

struct ImpactCost {
    double permanent_bps;
    double temporary_bps;
    double timing_risk_bps;
    double total_bps;
    double participation_rate;
};

class AlmgrenChrissEngine {
public:
    double gamma;
    double eta;
    double lambda;

    AlmgrenChrissEngine(double gamma_ = 1e-6, double eta_ = 2.5e-4, double lambda_ = 1e-6)
        : gamma(gamma_), eta(eta_), lambda(lambda_) {}

    ImpactCost total_cost(int num_contracts, int daily_volume,
                          double daily_vol_bps, double horizon_minutes = 60.0) const {
        double avail_vol = daily_volume * horizon_minutes / 390.0;
        double participation = (avail_vol > 0) ?
            std::min(static_cast<double>(num_contracts) / avail_vol, 1.0) : 1.0;
        double sigma = daily_vol_bps / 100.0;
        double permanent = gamma * num_contracts * 1e4;
        double temporary = eta * (num_contracts / std::max(horizon_minutes, 1.0)) * 1e4;
        double timing_risk = 0.5 * sigma * std::sqrt(horizon_minutes / 390.0) * 1e4;
        return {permanent, temporary, timing_risk, permanent + temporary + timing_risk, participation};
    }

    double optimal_horizon(int num_contracts, int daily_volume, double daily_vol_bps) const {
        double sigma = daily_vol_bps;
        if (lambda < 1e-15 || sigma < 1e-15 || eta <= 0) return 60.0;
        double kappa = std::sqrt(lambda * sigma * sigma / eta);
        int dv = std::max(daily_volume, 1);
        double arg = 1.0 + kappa * num_contracts / static_cast<double>(dv);
        double T_star = std::acosh(arg) / kappa;
        double T_minutes = T_star * 390.0;
        return std::max(5.0, std::min(T_minutes, 390.0));
    }

    std::vector<double> impact_curve(int num_contracts, int daily_volume,
                                      double daily_vol_bps, int n_points = 20) const {
        std::vector<double> costs;
        costs.reserve(n_points);
        for (int i = 0; i < n_points; ++i) {
            double h = 5.0 + (385.0 * i) / (n_points - 1);
            auto c = total_cost(num_contracts, daily_volume, daily_vol_bps, h);
            costs.push_back(c.total_bps);
        }
        return costs;
    }
};

} // namespace execution_kernel

#endif // EXECUTION_ENGINE_H
