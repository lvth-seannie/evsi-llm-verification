"""
EVSI and Cost Model, Checked against Numbers Worked out by Hand.

Hand-worked Case (central setting: buf 25, c 6000, p 0.30, r 0.85, tau 1, long_extra 10):
  scheduled arrival day 19, delay 5 days, quote 11,300 usd, lead time 7 days
  arrival:  short 19 + 5 = 24, long 19 + 10 = 29
  Wait:     short 6000 * max(0, 24 - 25) = 0        long 6000 * (29 - 25) = 24,000
  Expedite: 11,300 in both states (the replacement arrives on day 7 or 8, before the stock runs out)

  Without a Report:  Wait 0.3 * 24,000 = 7,200   <   Expedite 11,300   -> Wait, expected cost 7,200
  P(report says long) = 0.85 * 0.3 + 0.15 * 0.7 = 0.36
  P(long | says long)  = 0.255 / 0.36 = 0.7083  -> Wait 17,000 vs Expedite 11,300 -> 11,300
  P(long | says short) = 0.045 / 0.64 = 0.0703  -> Wait  1,687.5                  ->  1,687.5
  
  Expected Cost with the Report = 0.36 * 11,300 + 0.64 * 1,687.5 = 5,148
  EVSI = 7,200 - 5,148 = 2,052 usd
"""
import pytest

import controller as ctl

FACTS = {'delay_days': 5, 'quote_usd': 11300, 'lead_days': 7}
SCHEDULED = 19

def test_cost_table_by_hand(setting):
    table = ctl.cost_table(FACTS, SCHEDULED, setting, order_day=0)
    assert table == {'short': {'wait': 0, 'expedite': 11300},
                     'long': {'wait': 24000, 'expedite': 11300}}

def test_evsi_by_hand(setting):
    assert ctl.evsi(FACTS, SCHEDULED, setting) == pytest.approx(2052.0)

def test_posterior_by_hand():
    assert ctl.posterior_long(0.3, 'long', 0.85) == pytest.approx(0.255 / 0.36)
    assert ctl.posterior_long(0.3, 'short', 0.85) == pytest.approx(0.045 / 0.64)

def test_useless_report_gives_zero_evsi(setting, heldout_cases):
    setting['r'] = 0.5          # the report is right half of the time: it carries no information
    for case in heldout_cases:
        assert ctl.evsi(case['facts'], case['scheduled_days_to_arrival'], setting) == 0.0

def test_perfect_report_gives_the_maximum(setting):
    # perfect report: says long -> Expedite 11,300; says short -> Wait 0
    # expected cost 0.3 * 11,300 = 3,390, so EVSI = 7,200 - 3,390 = 3,810
    values = {}
    for r in [0.5, 0.7, 0.85, 0.95, 1.0]:
        values[r] = ctl.evsi(FACTS, SCHEDULED, {**setting, 'r': r})
    assert values[1.0] == pytest.approx(3810.0)
    assert values[1.0] == max(values.values())
    # a more reliable report is never worth less
    ordered = [values[r] for r in sorted(values)]
    assert ordered == sorted(ordered)

def test_ties_go_to_wait():
    table = {'short': {'wait': 100, 'expedite': 100}, 'long': {'wait': 100, 'expedite': 100}}
    assert ctl.best_action(0.3, table)[0] == 'wait'

def test_report_follows_the_predrawn_number():
    assert ctl.simulate_report('long', 0.10, 0.85) == 'long'     # 0.10 < r: correct
    assert ctl.simulate_report('long', 0.90, 0.85) == 'short'    # 0.90 >= r: wrong
    assert ctl.simulate_report('short', 0.90, 0.85) == 'long'

def test_replacement_after_original_does_not_reduce_downtime(setting):
    # if the original shipment arrives before the replacement, downtime ends with the original
    late_replacement = {**FACTS, 'lead_days': 40}
    cost = ctl.cost_of_action('expedite', 29, late_replacement, setting, order_day=0)
    assert cost == 11300 + 6000 * (29 - 25)