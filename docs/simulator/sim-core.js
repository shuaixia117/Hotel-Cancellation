/* Calculation core of the decision simulator.
 *
 * Mirrors src/business.py exactly (tests/test_simulator.py checks the two agree).
 * For a booking with predicted cancellation probability p and room revenue V:
 *   E[incremental profit] = p * e * (1 - r) * m * V - c
 * Rankings are exported from Python (data.json), so both sides target the same bookings.
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.SimCore = factory();
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  function cumulative(data, order) {
    const n = order.length;
    const cumP = new Float64Array(n + 1), cumPV = new Float64Array(n + 1);
    const cumY = new Float64Array(n + 1), cumYV = new Float64Array(n + 1);
    for (let i = 0; i < n; i++) {
      const j = order[i], p = data.p[j], v = data.v[j], y = data.y[j];
      cumP[i + 1] = cumP[i] + p;
      cumPV[i + 1] = cumPV[i] + p * v;
      cumY[i + 1] = cumY[i] + y;
      cumYV[i + 1] = cumYV[i] + y * v;
    }
    return { cumP, cumPV, cumY, cumYV };
  }

  /** Precompute cumulative sums for each ranking strategy. */
  function prepare(data) {
    const n = data.p.length;
    let sumP = 0, sumPV = 0, sumY = 0, sumYV = 0;
    for (let i = 0; i < n; i++) {
      sumP += data.p[i]; sumPV += data.p[i] * data.v[i];
      sumY += data.y[i]; sumYV += data.y[i] * data.v[i];
    }
    return {
      n,
      data,
      strategies: { value: cumulative(data, data.order_value), risk: cumulative(data, data.order_risk) },
      mean: { p: sumP / n, pv: sumPV / n, y: sumY / n, yv: sumYV / n },
    };
  }

  function validate(params) {
    const { c, e, m, r } = params;
    if (!(c >= 0)) throw new Error('cost_per_contact must be >= 0');
    if (!(e >= 0 && e <= 1)) throw new Error('effectiveness must be between 0 and 1');
    if (!(r >= 0 && r <= 1)) throw new Error('replacement_probability must be between 0 and 1');
    if (!(m >= -1 && m <= 1)) throw new Error('margin_rate must be between -1 and 1');
  }

  function k_for(prep, coverage) {
    if (!(coverage >= 0 && coverage <= 1)) throw new Error('coverage must be between 0 and 1');
    return Math.round(coverage * prep.n);
  }

  /** Same outputs as business.simulate_intervention for the top-k bookings of a strategy. */
  function evaluate(prep, strategy, k, params) {
    validate(params);
    const { c, e, m, r } = params;
    const keep = (1 - r) * m;
    const cost = k * c;
    if (strategy === 'random') {   // average over all random selections of k bookings
      const a = prep.mean;
      return result(k, cost, e, keep, a.p * k, a.pv * k, a.y * k, a.yv * k);
    }
    const s = prep.strategies[strategy];
    return result(k, cost, e, keep, s.cumP[k], s.cumPV[k], s.cumY[k], s.cumYV[k]);
  }

  function result(k, cost, e, keep, sumP, sumPV, sumY, sumYV) {
    const expectedContribution = e * keep * sumPV;
    const observedContribution = e * keep * sumYV;
    const gross = keep * sumPV, observedGross = keep * sumYV;
    return {
      targeted_bookings: k,
      expected_prevented_cancellations: e * sumP,
      total_intervention_cost: cost,
      expected_incremental_contribution: expectedContribution,
      expected_net_benefit: expectedContribution - cost,
      expected_break_even_effectiveness: gross > 0 ? cost / gross : NaN,
      observed_cancellations_targeted: sumY,
      outcome_conditioned_net_benefit: observedContribution - cost,
      outcome_conditioned_break_even_effectiveness: observedGross > 0 ? cost / observedGross : NaN,
    };
  }

  /** Decision rule: contact every booking with positive expected incremental profit. */
  function thresholdK(prep, params) {
    validate(params);
    const { c, e, m, r } = params;
    const d = prep.data, order = d.order_value;
    let k = 0;
    for (let i = 0; i < order.length; i++) {
      const j = order[i];
      if (d.p[j] * e * ((1 - r) * m * d.v[j]) - c > 0) k += 1;
    }
    return k;
  }

  /** Expected net benefit at coverage 0..100% for each strategy. */
  function curve(prep, params, steps = 100) {
    const out = [];
    for (let i = 0; i <= steps; i++) {
      const cov = i / steps, k = k_for(prep, cov);
      out.push({
        coverage: cov,
        value: evaluate(prep, 'value', k, params).expected_net_benefit,
        risk: evaluate(prep, 'risk', k, params).expected_net_benefit,
        random: evaluate(prep, 'random', k, params).expected_net_benefit,
      });
    }
    return out;
  }

  return { prepare, evaluate, thresholdK, curve, k_for };
});
