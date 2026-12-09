"""The interactive simulator (docs/simulator/) must reproduce src/business.py exactly."""
import json
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest

from src import business as bz
from src import config

CORE = config.ROOT / 'docs' / 'simulator' / 'sim-core.js'
NODE = shutil.which('node')
COVERAGES = [0.0, 0.05, 0.2, 0.5, 1.0]


def run_js(data_path, scenarios) -> dict:
    """Evaluate every strategy, coverage and scenario with the JavaScript core."""
    assert NODE, 'Node.js is required to test the simulator (it is preinstalled on GitHub runners)'
    script = f"""
    const core = require({json.dumps(str(CORE))});
    const data = require({json.dumps(str(data_path))});
    const prep = core.prepare(data);
    const scenarios = {json.dumps(scenarios)};
    const out = {{}};
    for (const [name, s] of Object.entries(scenarios)) {{
      const p = {{ c: s.cost_per_contact, e: s.effectiveness, m: s.margin_rate, r: s.replacement_probability }};
      out[name] = {{ threshold_k: core.thresholdK(prep, p), rows: [] }};
      for (const strategy of ['value', 'risk', 'random'])
        for (const cov of {json.dumps(COVERAGES)})
          out[name].rows.push({{ strategy, cov, ...core.evaluate(prep, strategy, core.k_for(prep, cov), p) }});
      out[name].threshold = core.evaluate(prep, 'value', out[name].threshold_k, p);
    }}
    console.log(JSON.stringify(out));
    """
    res = subprocess.run([NODE, '-e', script], capture_output=True, text=True, check=True)
    return json.loads(res.stdout)


def synthetic(n=400, seed=0):
    rng = np.random.default_rng(seed)
    return rng.uniform(0.01, 0.95, n), rng.uniform(40, 2500, n).round(2), rng.integers(0, 2, n)


def test_simulator_data_has_consistent_shape():
    p, v, y = synthetic()
    d = bz.simulator_data(p, v, y, {'n': len(p)})
    assert len(d['p']) == len(d['v']) == len(d['y']) == len(p)
    assert sorted(d['order_value']) == list(range(len(p))) == sorted(d['order_risk'])
    assert d['scenarios'] == config.SCENARIOS
    assert d['order_risk'][0] == int(np.argmax(p)) and d['order_value'][0] == int(np.argmax(p * v))


def test_javascript_matches_python_on_synthetic_data(tmp_path):
    p, v, y = synthetic()
    data = bz.simulator_data(p, v, y, {'n': len(p)})
    path = tmp_path / 'data.json'
    path.write_text(json.dumps(data))
    p, v, y = np.array(data['p']), np.array(data['v']), np.array(data['y'])
    js = run_js(path, config.SCENARIOS)
    for scen in bz.scenarios():
        out = js[scen.name]
        python_threshold = bz.threshold_policy(p, v, scen, y)
        assert out['threshold_k'] == python_threshold['targeted_bookings']
        assert out['threshold']['expected_net_benefit'] == pytest.approx(python_threshold['expected_net_benefit'])
        rand = bz.coverage_curve({}, p, v, y, scen, COVERAGES).set_index('coverage')
        for row in out['rows']:
            if row['strategy'] == 'random':
                assert row['expected_net_benefit'] == pytest.approx(rand.loc[row['cov'], 'expected_net_benefit'])
                assert row['outcome_conditioned_net_benefit'] == pytest.approx(rand.loc[row['cov'], 'outcome_conditioned_net_benefit'])
                continue
            score = p * v if row['strategy'] == 'value' else p
            ref = bz.simulate_intervention(score, p, v, scen, row['cov'], y)
            for key in ['targeted_bookings', 'expected_prevented_cancellations', 'total_intervention_cost',
                        'expected_incremental_contribution', 'expected_net_benefit', 'outcome_conditioned_net_benefit']:
                assert row[key] == pytest.approx(ref[key], abs=1e-6), (scen.name, row['strategy'], row['cov'], key)
            for key in ['expected_break_even_effectiveness', 'outcome_conditioned_break_even_effectiveness']:
                if np.isnan(ref[key]):
                    assert row[key] is None   # JSON has no NaN; the page shows a dash
                else:
                    assert row[key] == pytest.approx(ref[key])


def test_published_simulator_data_reproduces_published_results():
    """docs/simulator/data.json, as committed, gives the numbers in results/ and the README."""
    path = config.SIMULATOR_DATA
    data = json.loads(path.read_text())
    assert data['meta']['n'] == len(data['p'])
    js = run_js(path, config.SCENARIOS)
    scen = pd.read_csv(config.RESULTS_DIR / 'business_scenarios.csv').set_index(['scenario', 'coverage'])
    curve = pd.read_csv(config.RESULTS_DIR / 'business_coverage_curve.csv')
    policy = pd.read_csv(config.RESULTS_DIR / 'business_policy.csv').query("stage == 'test'").set_index('scenario')
    for name, out in js.items():
        risk20 = next(r for r in out['rows'] if r['strategy'] == 'risk' and r['cov'] == 0.2)
        value20 = next(r for r in out['rows'] if r['strategy'] == 'value' and r['cov'] == 0.2)
        ref = scen.loc[(name, 0.2)]
        assert risk20['expected_net_benefit'] == pytest.approx(ref['expected_net_benefit'], abs=0.05)
        assert risk20['outcome_conditioned_net_benefit'] == pytest.approx(ref['outcome_conditioned_net_benefit'], abs=0.05)
        ev = curve[(curve['scenario'] == name) & (curve['coverage'] == 0.2) & curve['strategy'].str.startswith('Logistic: expected value')]
        assert value20['expected_net_benefit'] == pytest.approx(ev['expected_net_benefit'].iloc[0], abs=0.05)
        assert out['threshold_k'] == policy.loc[name, 'targeted_bookings']
        assert out['threshold']['expected_net_benefit'] == pytest.approx(policy.loc[name, 'expected_net_benefit'], abs=0.05)
