#pragma once

#include <vector>
#include <cmath>
#include <stdexcept>
#include <algorithm>
#include <string>

namespace pricing_kernel {

/**
 * CurveInstrument: a market instrument used in curve construction.
 *
 * Instrument types:
 *   0 = deposit
 *   1 = swap
 */
struct CurveInstrument {
    int instrument_type;        // 0=deposit, 1=swap
    double maturity_years;      // tenor in years
    double rate;                // market quote (decimal, e.g. 0.05 = 5%)
    int day_count;              // 0=ACT/360, 1=ACT/365, 2=30/360
    int payment_frequency;      // payments per year (for swaps)

    CurveInstrument() = default;
    CurveInstrument(int type, double mat, double r, int dc = 0, int freq = 2)
        : instrument_type(type), maturity_years(mat), rate(r),
          day_count(dc), payment_frequency(freq) {}
};

/**
 * DiscountCurve: stores (time, discount_factor) pairs with log-linear
 * interpolation.
 *
 * The core object that flows through the entire pricing system.
 * All discount factors, zero rates, and forward rates are derived from this.
 */
class DiscountCurve {
public:
    DiscountCurve() = default;

    DiscountCurve(const std::vector<double>& times,
                  const std::vector<double>& discount_factors)
        : times_(times), dfs_(discount_factors)
    {
        if (times_.size() != dfs_.size()) {
            throw std::invalid_argument("times and discount_factors must have same size");
        }
        if (times_.empty()) {
            throw std::invalid_argument("curve must have at least one point");
        }
        // Precompute log discount factors for interpolation
        log_dfs_.resize(dfs_.size());
        for (size_t i = 0; i < dfs_.size(); ++i) {
            log_dfs_[i] = std::log(dfs_[i]);
        }
    }

    /** Interpolated discount factor at arbitrary time t. */
    double df(double t) const {
        if (t <= 0.0) return 1.0;
        if (times_.empty()) return 1.0;

        // Flat extrapolation on zero rate beyond last node
        if (t >= times_.back()) {
            double zero_last = -log_dfs_.back() / times_.back();
            return std::exp(-zero_last * t);
        }

        // Binary search for the interval
        auto it = std::lower_bound(times_.begin(), times_.end(), t);
        if (it == times_.begin()) {
            return std::exp(log_dfs_[0] * t / times_[0]);
        }

        size_t idx = static_cast<size_t>(it - times_.begin());
        double t0 = times_[idx - 1];
        double t1 = times_[idx];
        double w = (t - t0) / (t1 - t0);

        double log_df = log_dfs_[idx - 1] * (1.0 - w) + log_dfs_[idx] * w;
        return std::exp(log_df);
    }

    /** Continuously compounded zero rate. */
    double zero_rate(double t) const {
        if (t <= 0.0) return zero_rate(1.0 / 365.0);
        double d = df(t);
        if (d <= 0.0) return 0.0;
        return -std::log(d) / t;
    }

    /** Forward rate between t1 and t2. */
    double forward_rate(double t1, double t2) const {
        if (std::abs(t2 - t1) < 1e-10) return zero_rate(t1);
        double d1 = df(t1);
        double d2 = df(t2);
        if (d1 <= 0.0 || d2 <= 0.0) return 0.0;
        return (std::log(d1) - std::log(d2)) / (t2 - t1);
    }

    /** Par swap rate for a given maturity. */
    double par_rate(double maturity, int frequency = 2) const {
        int n = std::max(1, static_cast<int>(std::round(maturity * frequency)));
        double dt = maturity / n;
        double alpha = dt;  // simplified 30/360
        double annuity = 0.0;
        for (int j = 1; j <= n; ++j) {
            annuity += alpha * df(j * dt);
        }
        if (annuity <= 0.0) return 0.0;
        return (1.0 - df(maturity)) / annuity;
    }

    const std::vector<double>& times() const { return times_; }
    const std::vector<double>& discount_factors() const { return dfs_; }
    size_t size() const { return times_.size(); }

private:
    std::vector<double> times_;
    std::vector<double> dfs_;
    std::vector<double> log_dfs_;
};

/**
 * Bootstrap a discount curve from a set of market instruments.
 *
 * Algorithm:
 *   1. Sort instruments by maturity
 *   2. Deposits: D(t) = 1 / (1 + r * alpha)
 *   3. Swaps: D(t_n) = (1 - S * sum(alpha_j * D(t_j))) / (1 + S * alpha_n)
 */
inline DiscountCurve bootstrap_curve(std::vector<CurveInstrument> instruments) {
    // Sort by maturity
    std::sort(instruments.begin(), instruments.end(),
              [](const CurveInstrument& a, const CurveInstrument& b) {
                  return a.maturity_years < b.maturity_years;
              });

    std::vector<double> times = {0.0};
    std::vector<double> dfs = {1.0};

    for (const auto& inst : instruments) {
        if (inst.instrument_type == 0) {
            // Deposit
            double alpha;
            if (inst.day_count == 0) {  // ACT/360
                alpha = inst.maturity_years * 365.0 / 360.0;
            } else {
                alpha = inst.maturity_years;
            }
            double df_val = 1.0 / (1.0 + inst.rate * alpha);
            times.push_back(inst.maturity_years);
            dfs.push_back(df_val);
        } else if (inst.instrument_type == 1) {
            // Swap: need intermediate DFs
            DiscountCurve partial(times, dfs);

            int freq = inst.payment_frequency;
            int n_periods = std::max(1, static_cast<int>(
                std::round(inst.maturity_years * freq)));
            double dt = inst.maturity_years / n_periods;
            double alpha = dt;  // 30/360 simplified

            // Add intermediate payment date DFs
            for (int j = 1; j < n_periods; ++j) {
                double t_j = j * dt;
                bool exists = false;
                for (size_t k = 0; k < times.size(); ++k) {
                    if (std::abs(t_j - times[k]) < 1e-10) {
                        exists = true;
                        break;
                    }
                }
                if (!exists) {
                    double df_j = partial.df(t_j);
                    times.push_back(t_j);
                    dfs.push_back(df_j);
                    // Re-sort and rebuild partial curve
                    std::vector<std::pair<double, double>> pairs;
                    for (size_t k = 0; k < times.size(); ++k) {
                        pairs.push_back({times[k], dfs[k]});
                    }
                    std::sort(pairs.begin(), pairs.end());
                    times.clear(); dfs.clear();
                    for (const auto& p : pairs) {
                        times.push_back(p.first);
                        dfs.push_back(p.second);
                    }
                    partial = DiscountCurve(times, dfs);
                }
            }

            // Bootstrap the maturity DF
            double pv_sum = 0.0;
            for (int j = 1; j < n_periods; ++j) {
                double t_j = j * dt;
                pv_sum += alpha * partial.df(t_j);
            }
            double df_val = (1.0 - inst.rate * pv_sum) / (1.0 + inst.rate * alpha);
            times.push_back(inst.maturity_years);
            dfs.push_back(df_val);
        }
    }

    // Sort and deduplicate
    std::vector<std::pair<double, double>> pairs;
    for (size_t i = 0; i < times.size(); ++i) {
        pairs.push_back({times[i], dfs[i]});
    }
    std::sort(pairs.begin(), pairs.end());

    std::vector<double> final_times, final_dfs;
    for (const auto& p : pairs) {
        if (final_times.empty() || std::abs(p.first - final_times.back()) > 1e-10) {
            final_times.push_back(p.first);
            final_dfs.push_back(p.second);
        }
    }

    return DiscountCurve(final_times, final_dfs);
}

/**
 * Validate a bootstrapped curve against its input instruments.
 * Returns a vector of repricing errors in basis points.
 */
inline std::vector<double> validate_curve(
    const DiscountCurve& curve,
    const std::vector<CurveInstrument>& instruments)
{
    std::vector<double> errors;
    for (const auto& inst : instruments) {
        double model_rate;
        if (inst.instrument_type == 0) {
            // Deposit: implied rate
            double alpha;
            if (inst.day_count == 0) {
                alpha = inst.maturity_years * 365.0 / 360.0;
            } else {
                alpha = inst.maturity_years;
            }
            double df_val = curve.df(inst.maturity_years);
            model_rate = (1.0 / df_val - 1.0) / alpha;
        } else {
            // Swap: compute par rate
            model_rate = curve.par_rate(inst.maturity_years, inst.payment_frequency);
        }
        errors.push_back((model_rate - inst.rate) * 10000.0);
    }
    return errors;
}

} // namespace pricing_kernel
