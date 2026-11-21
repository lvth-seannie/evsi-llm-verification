"""
EVSI Controller, Simulated Report, Costs and Regret.

The Controller is the same in every input condition. It only ever sees the facts it is given
(clean, LLM-extracted or rule-based), never the true facts or the true delay state.

One case runs like this:
  1. Decide whether to verify (policy: 'evsi', 'never' or 'always').
  2. If verifying: Pay the fee f, receive the simulated report at day tau, update the belief (Bayes' rule).
  3. Choose Wait or Expedite with the lowest expected cost under the current belief (ties go to Wait).
  4. Pay the consequences: The realised cost is computed with the TRUE facts and the TRUE delay state.

Time convention: Day 0 is the decision moment; all times in days from day 0, all costs in usd.

Cost of an action, given the arrival day of the original shipment:
  Wait:      c * max(0, arrival - b)
  Expedite:  quote + c * max(0, min(arrival, order_day + lead_days) - b)
             (downtime ends when the first goods arrive: the original shipment or the replacement)

Regret = Total Cost (including the fee) - Cost of the Best Action If the True State Were Known at Day 0
         (that reference pays no fee).
"""
import config as cfg

STATES = ['short', 'long']
ACTIONS = ['wait', 'expedite']
POLICIES = ['evsi', 'never', 'always']


# ---------------------------------------------------------------------------
# Costs
# ---------------------------------------------------------------------------
def arrival_days(facts, scheduled_days, setting):
    """Day on which the original shipment arrives, in each delay state."""
    return {
        'short': scheduled_days + facts['delay_days'],
        'long': scheduled_days + setting['long_extra'],
    }

def cost_of_action(action, arrival, facts, setting, order_day=0):
    """Cost of one action when the original shipment arrives on day `arrival`.

    `order_day` is the day a replacement would be ordered: 0 without a report, tau after a report.
    """
    stock_runs_out = setting['buf']
    downtime_cost = setting['c']

    if action == 'wait':
        return downtime_cost * max(0, arrival - stock_runs_out)

    replacement_arrival = order_day + facts['lead_days']
    first_goods = min(arrival, replacement_arrival)
    return facts['quote_usd'] + downtime_cost * max(0, first_goods - stock_runs_out)

def cost_table(facts, scheduled_days, setting, order_day=0):
    """Cost of every action in every delay state: table[state][action]."""
    arrivals = arrival_days(facts, scheduled_days, setting)
    table = {}
    for state in STATES:
        table[state] = {}
        for action in ACTIONS:
            table[state][action] = cost_of_action(action, arrivals[state], facts, setting, order_day)
    return table

def best_action(belief_long, table):
    """Action with the lowest expected cost under P(long) = belief_long. Ties go to Wait.

    Returns (action, expected cost of that action).
    """
    expected = {}
    for action in ACTIONS:
        expected[action] = (1 - belief_long) * table['short'][action] + belief_long * table['long'][action]

    if expected['expedite'] < expected['wait']:
        return 'expedite', expected['expedite']
    return 'wait', expected['wait']

# ---------------------------------------------------------------------------
# Report and belief
# ---------------------------------------------------------------------------
def posterior_long(prior_long, report, r):
    """P(long | report) by Bayes' rule. The report is correct with probability r in both states."""
    if report == 'long':
        likelihood_long, likelihood_short = r, 1 - r
    else:
        likelihood_long, likelihood_short = 1 - r, r
    numerator = likelihood_long * prior_long
    return numerator / (numerator + likelihood_short * (1 - prior_long))

def simulate_report(true_state, report_uniform, r):
    """The report states the true state if report_uniform < r, otherwise the other state.
    
    report_uniform is drawn once per case (in cases.py), so every input condition sees the same report.
    """
    if report_uniform < r:
        return true_state
    return 'long' if true_state == 'short' else 'short'

# ---------------------------------------------------------------------------
# Value of The Report and The Verify Decision
# ---------------------------------------------------------------------------
def evsi(facts, scheduled_days, setting):
    """Expected value of sample information: how much the report is expected to save (never below 0)."""
    p, r = setting['p'], setting['r']

    # best expected cost if we decide now, without the report
    _, cost_now = best_action(p, cost_table(facts, scheduled_days, setting, order_day=0))

    # with the report, a replacement can only be ordered at day tau
    table_later = cost_table(facts, scheduled_days, setting, order_day=setting['tau'])
    p_says_long = r * p + (1 - r) * (1 - p)
    _, cost_if_says_long = best_action(posterior_long(p, 'long', r), table_later)
    _, cost_if_says_short = best_action(posterior_long(p, 'short', r), table_later)
    expected_cost_with_report = p_says_long * cost_if_says_long + (1 - p_says_long) * cost_if_says_short

    return max(cost_now - expected_cost_with_report, 0.0)

def decide_verify(policy, facts, scheduled_days, setting):
    """Return (verify?, EVSI). EVSI is computed for every policy, so it can always be logged."""
    value = evsi(facts, scheduled_days, setting)
    if policy == 'evsi':
        return value > setting['f'], value
    if policy == 'never':
        return False, value
    if policy == 'always':
        return True, value
    raise ValueError(f'unknown policy: {policy}')

# ---------------------------------------------------------------------------
# One Full Case
# ---------------------------------------------------------------------------
def run_case(case, believed_facts, policy='evsi', setting=cfg.CENTRAL_SETTING):
    """Run one case. Decisions use `believed_facts`; the realised cost uses the case's true facts and state.

    `believed_facts` must already be validated (validates.validate_and_fallback): numbers for
    delay_days, quote_usd and lead_days.
    """
    scheduled = case['scheduled_days_to_arrival']
    true_facts = case['facts']
    true_state = case['true_state']

    # 1. verify or not
    verify, evsi_value = decide_verify(policy, believed_facts, scheduled, setting)

    # 2. report and belief
    if verify:
        report = simulate_report(true_state, case['report_uniform'], setting['r'])
        belief_long = posterior_long(setting['p'], report, setting['r'])
        order_day = setting['tau']
    else:
        report = None
        belief_long = setting['p']
        order_day = 0

    # 3. final action, chosen with the believed facts
    action, _ = best_action(belief_long, cost_table(believed_facts, scheduled, setting, order_day))

    # 4. realised cost with the true facts and the true state
    true_arrival = arrival_days(true_facts, scheduled, setting)[true_state]
    action_cost = cost_of_action(action, true_arrival, true_facts, setting, order_day)
    fee = setting['f'] if verify else 0
    total_cost = action_cost + fee

    # reference: best action at day 0 if the true state were known, no fee
    hindsight_cost = min(cost_of_action(a, true_arrival, true_facts, setting, 0) for a in ACTIONS)

    return {
        'policy': policy,
        'evsi_usd': round(evsi_value, 2),
        'verify': verify,
        'report': report,
        'belief_long': round(belief_long, 4),
        'action': action,
        'action_cost_usd': round(action_cost, 2),
        'fee_usd': fee,
        'total_cost_usd': round(total_cost, 2),
        'hindsight_cost_usd': round(hindsight_cost, 2),
        'regret_usd': round(total_cost - hindsight_cost, 2),
    }