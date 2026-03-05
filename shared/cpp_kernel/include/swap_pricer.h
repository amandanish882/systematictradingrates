#pragma once

#include "curve_engine.h"
#include <vector>
#include <cmath>
#include <algorithm>

namespace pricing_kernel {

/**
 * SwapSpec: defines the terms of a plain-vanilla interest rate swap.
 *
 * Direction convention:
 *   0 = receive fixed (pay floating)  -- NPV = fixed_leg_pv - float_leg_pv
 *   1 = pay fixed (receive floating)  -- NPV = float_leg_pv - fixed_leg_pv
 *
 * Day count conventions:
 *   0 = ACT/360
 *   1 = ACT/365
 *   2 = 30/360
 */
struct SwapSpec {
    double notional;
    double fixed_rate;
    double maturity_years;
    int fixed_frequency  = 2;   // semi-annual
    int float_frequency  = 4;   // quarterly
    int fixed_daycount   = 2;   // 30/360
    int float_daycount   = 0;   // ACT/360
    int direction        = 0;   // 0 = receive fixed, 1 = pay fixed
};

/**
 * SwapPricer: prices plain-vanilla interest rate swaps from a DiscountCurve.
 *
 * Header-only implementation.  All methods are inline.
 */
class SwapPricer {
public:
    explicit SwapPricer(const DiscountCurve& curve) : curve_(curve) {}

    // ------------------------------------------------------------------ //
    //  Core pricing
    // ------------------------------------------------------------------ //

    /** Net present value of the swap. */
    inline double price(const SwapSpec& swap) const {
        double fixed_pv = fixed_leg_pv(swap);
        double float_pv = float_leg_pv(swap);

        // direction == 0 => receive fixed: NPV = fixed - float
        // direction == 1 => pay fixed:     NPV = float - fixed
        if (swap.direction == 0) {
            return fixed_pv - float_pv;
        } else {
            return float_pv - fixed_pv;
        }
    }

    /**
     * Present value of the fixed leg.
     *
     * PV = N * S * sum_{i=1}^{n} alpha_i * D(t_i)
     */
    inline double fixed_leg_pv(const SwapSpec& swap) const {
        int n_periods = std::max(1, static_cast<int>(
            std::round(swap.maturity_years * swap.fixed_frequency)));
        double dt = swap.maturity_years / n_periods;
        double alpha = day_count_fraction(dt, swap.fixed_daycount);

        double pv = 0.0;
        for (int i = 1; i <= n_periods; ++i) {
            double t_i = i * dt;
            pv += alpha * curve_.df(t_i);
        }
        return swap.notional * swap.fixed_rate * pv;
    }

    /**
     * Present value of the floating leg.
     *
     * PV = N * sum_{i=1}^{n} fwd_i * alpha_i * D(t_i)
     *
     * where fwd_i = (D(t_{i-1}) / D(t_i) - 1) / alpha_i
     */
    inline double float_leg_pv(const SwapSpec& swap) const {
        int n_periods = std::max(1, static_cast<int>(
            std::round(swap.maturity_years * swap.float_frequency)));
        double dt = swap.maturity_years / n_periods;
        double alpha = day_count_fraction(dt, swap.float_daycount);

        double pv = 0.0;
        for (int i = 1; i <= n_periods; ++i) {
            double t_prev = (i - 1) * dt;
            double t_i    = i * dt;

            double df_prev = curve_.df(t_prev);
            double df_i    = curve_.df(t_i);

            // Forward rate for the period
            double fwd = (df_prev / df_i - 1.0) / alpha;

            pv += fwd * alpha * df_i;
        }
        return swap.notional * pv;
    }

    // ------------------------------------------------------------------ //
    //  Par rate
    // ------------------------------------------------------------------ //

    /**
     * Par swap rate: the fixed rate that makes the swap NPV = 0.
     *
     * par = (1 - D(T)) / annuity
     *
     * where annuity = sum_{i=1}^{n} alpha_i * D(t_i)
     */
    inline double par_rate(double maturity, int frequency = 2) const {
        int n_periods = std::max(1, static_cast<int>(
            std::round(maturity * frequency)));
        double dt = maturity / n_periods;
        double alpha = dt;  // 30/360 convention (period_years)

        double annuity = 0.0;
        for (int i = 1; i <= n_periods; ++i) {
            double t_i = i * dt;
            annuity += alpha * curve_.df(t_i);
        }
        if (annuity <= 0.0) return 0.0;
        return (1.0 - curve_.df(maturity)) / annuity;
    }

    // ------------------------------------------------------------------ //
    //  Risk measures
    // ------------------------------------------------------------------ //

    /**
     * DV01: dollar value of a 1-basis-point parallel shift.
     *
     * Central difference: (price_up - price_down) / 2
     * where up/down shift the curve par rates by +/- bump_bps.
     *
     * The shifted curves are reconstructed from the original curve's par
     * rates at each node, perturbed uniformly, and re-bootstrapped.
     */
    inline double dv01(const SwapSpec& swap, double bump_bps = 1.0) const {
        double bump = bump_bps * 1.0e-4;

        // Reconstruct instruments from the current curve's par rates at
        // every curve node.
        std::vector<CurveInstrument> base_instruments = make_par_instruments();

        // Up-shift
        std::vector<CurveInstrument> up_instruments = base_instruments;
        for (auto& inst : up_instruments) {
            inst.rate += bump;
        }
        DiscountCurve curve_up = bootstrap_curve(up_instruments);
        SwapPricer pricer_up(curve_up);

        // Down-shift
        std::vector<CurveInstrument> dn_instruments = base_instruments;
        for (auto& inst : dn_instruments) {
            inst.rate -= bump;
        }
        DiscountCurve curve_dn = bootstrap_curve(dn_instruments);
        SwapPricer pricer_dn(curve_dn);

        return (pricer_up.price(swap) - pricer_dn.price(swap)) / 2.0;
    }

    /**
     * Key-rate DV01: sensitivity to each instrument in the curve.
     *
     * For each instrument, bump its rate by +/- bump_bps, rebuild the
     * curve, and reprice the swap.  Returns a vector of DV01s aligned
     * with the input instrument vector.
     */
    inline std::vector<double> key_rate_dv01(
        const SwapSpec& swap,
        const std::vector<CurveInstrument>& instruments,
        double bump_bps = 1.0) const
    {
        double bump = bump_bps * 1.0e-4;
        std::vector<double> kr_dv01(instruments.size(), 0.0);

        for (size_t k = 0; k < instruments.size(); ++k) {
            // Up bump on instrument k
            std::vector<CurveInstrument> up_instruments = instruments;
            up_instruments[k].rate += bump;
            DiscountCurve curve_up = bootstrap_curve(up_instruments);
            SwapPricer pricer_up(curve_up);

            // Down bump on instrument k
            std::vector<CurveInstrument> dn_instruments = instruments;
            dn_instruments[k].rate -= bump;
            DiscountCurve curve_dn = bootstrap_curve(dn_instruments);
            SwapPricer pricer_dn(curve_dn);

            kr_dv01[k] = (pricer_up.price(swap) - pricer_dn.price(swap)) / 2.0;
        }

        return kr_dv01;
    }

    // ------------------------------------------------------------------ //
    //  Batch pricing
    // ------------------------------------------------------------------ //

    /** Price a vector of swaps against the same curve. */
    inline std::vector<double> price_batch(const std::vector<SwapSpec>& swaps) const {
        std::vector<double> results;
        results.reserve(swaps.size());
        for (const auto& swap : swaps) {
            results.push_back(price(swap));
        }
        return results;
    }

private:
    const DiscountCurve& curve_;

    // ------------------------------------------------------------------ //
    //  Helpers
    // ------------------------------------------------------------------ //

    /**
     * Day-count fraction for a period of length period_years.
     *
     *   daycount == 0 (ACT/360):  alpha = period_years * 365 / 360
     *   daycount == 1 (ACT/365):  alpha = period_years
     *   daycount == 2 (30/360):   alpha = period_years
     */
    static inline double day_count_fraction(double period_years, int daycount) {
        switch (daycount) {
            case 0:  // ACT/360
                return period_years * 365.0 / 360.0;
            case 1:  // ACT/365
                return period_years;
            case 2:  // 30/360
                return period_years;
            default:
                return period_years;
        }
    }

    /**
     * Build a set of synthetic swap instruments from the current curve's
     * par rates at each curve node.  Used by dv01() to reconstruct a
     * bumpable instrument set when the original instruments are not
     * available.
     */
    inline std::vector<CurveInstrument> make_par_instruments() const {
        const std::vector<double>& ts = curve_.times();
        std::vector<CurveInstrument> instruments;
        instruments.reserve(ts.size());

        for (size_t i = 0; i < ts.size(); ++i) {
            double t = ts[i];
            if (t <= 0.0) continue;

            if (t <= 1.0) {
                // Short end: treat as a deposit (ACT/360)
                double alpha = t * 365.0 / 360.0;
                double df_val = curve_.df(t);
                double rate = (1.0 / df_val - 1.0) / alpha;
                instruments.emplace_back(0, t, rate, 0, 0);
            } else {
                // Longer tenors: treat as a swap (semi-annual, 30/360)
                double rate = curve_.par_rate(t, 2);
                instruments.emplace_back(1, t, rate, 2, 2);
            }
        }

        return instruments;
    }
};

} // namespace pricing_kernel
