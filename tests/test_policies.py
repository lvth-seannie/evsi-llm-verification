"""
Policy Sanity Checks with Clean Facts.

Expected Cost = Average over the True Delay State (Probability p) and over whether the Report is
right (Probability r). It is computed exactly by going through all four combinations.
"""
import copy
import pytest
import controller as ctl

def expected_total_cost(case, policy, setting):
    total = 0.0
    for state, p_state in [('short', 1 - setting['p']), ('long', setting['p'])]:
        for report_is_right, p_report in [(True, setting['r']), (False, 1 - setting['r'])]:
            scenario = copy.deepcopy(case)
            scenario['true_state'] = state
            scenario['report_uniform'] = 0.0 if report_is_right else 0.999999
            result = ctl.run_case(scenario, case['facts'], policy, setting)
            total += p_state * p_report * result['total_cost_usd']
    return total

def test_evsi_is_never_worse_than_never_or_always(setting, heldout_cases):
    totals = {policy: 0.0 for policy in ctl.POLICIES}
    for case in heldout_cases:
        cost = {policy: expected_total_cost(case, policy, setting) for policy in ctl.POLICIES}
        assert cost['evsi'] <= min(cost['never'], cost['always']) + 0.01, case['case_id']
        for policy in ctl.POLICIES:
            totals[policy] += cost[policy]
    # over all cases, choosing per case must beat both fixed policies
    assert totals['evsi'] < totals['never']
    assert totals['evsi'] < totals['always']

def test_useless_report_is_never_bought(setting, heldout_cases):
    setting['r'] = 0.5
    for case in heldout_cases:
        verify, _ = ctl.decide_verify('evsi', case['facts'], case['scheduled_days_to_arrival'], setting)
        assert verify is False

def test_free_report_always_verify_matches_evsi(setting, heldout_cases):
    setting['f'] = 0
    for case in heldout_cases:
        evsi_cost = expected_total_cost(case, 'evsi', setting)
        always_cost = expected_total_cost(case, 'always', setting)
        assert evsi_cost == pytest.approx(always_cost, abs=0.01), case['case_id']

def test_regret_is_never_negative_with_clean_facts(setting, heldout_cases):
    for case in heldout_cases:
        for policy in ctl.POLICIES:
            assert ctl.run_case(case, case['facts'], policy, setting)['regret_usd'] >= 0

def test_groups_match_the_controller(setting, heldout_cases):
    # the stored group of every case must agree with what the controller computes today
    for case in heldout_cases:
        value = ctl.evsi(case['facts'], case['scheduled_days_to_arrival'], setting)
        assert value == pytest.approx(case['evsi_usd_central'], abs=0.01)
        assert (case['group'] == 'verify_pays') == (value > setting['f'])