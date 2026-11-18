"""
Message Templates and Wording Families.

Each case has 2 short messages:
  - a status message, which states the delay of our booking in days, and
  - a quote message, which states the price and lead time of an expedited replacement.

Every template states the true values exactly, so the correct facts of a message are always known.
Some templates also contain a misleading number (a "trap"), for example an old estimate that was
replaced. Traps are returned with the messages, so that extraction errors can later be classified
(for example "took the superseded value").

Wording Families
  seen   (development and held-out): plain, negation, superseded
  unseen (held-out only):            relative_words, dates_and_units, distractor
"""
from datetime import timedelta

VESSEL_NAMES = ['MV Northern Star', 'MV Baltic Dawn', 'MV Silver Crane', 'MV Coral Bay',
                'MV Amber Ridge', 'MV Eastern Light', 'MV Granite Sound', 'MV Polar Wind']

_ONES = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten',
         'eleven', 'twelve', 'thirteen', 'fourteen', 'fifteen', 'sixteen', 'seventeen',
         'eighteen', 'nineteen']
_TENS = ['', '', 'twenty', 'thirty', 'forty', 'fifty', 'sixty']


def number_in_words(n):
    """0 to 69 in English words, e.g. 23 -> 'twenty-three'."""
    if n < 20:
        return _ONES[n]
    tens, ones = divmod(n, 10)
    return _TENS[tens] + ('' if ones == 0 else '-' + _ONES[ones])


def days_in_words(n):
    """A number of days in words: 1 -> 'one day', 5 -> 'five days', 7 -> 'seven days'.

    'a week' is not used: a reader could take it as five working days (found in the message audit).
    """
    return f'{number_in_words(n)} day' if n == 1 else f'{number_in_words(n)} days'


def usd(amount):
    """12345 -> 'USD 12,345'."""
    return f'USD {amount:,}'


# ---------------------------------------------------------------------------
# Status Messages: They state delay_days
# ---------------------------------------------------------------------------
def status_message(case, family, rng):
    """Return (message text, trap values) for the status message of a case."""
    bk, vessel, d = case['booking_id'], case['vessel'], case['facts']['delay_days']

    if family == 'plain':
        text = rng.choice([
            f'Shipment update for booking {bk}: vessel {vessel} is running {d} days behind schedule.',
            f'Booking {bk} ({vessel}): the carrier reports a delay of {d} days to the scheduled arrival.',
            f'Delay notice, booking {bk}. Vessel: {vessel}. Expected delay: {d} days.',
        ])
        return text, {}

    if family == 'negation':
        wrong = d + int(rng.integers(2, 6))                  # a number that is explicitly not the delay
        text = rng.choice([
            f'Booking {bk}: vessel {vessel} will not arrive on schedule. The delay is not {wrong} days '
            f'as first feared, but {d} days.',
            f'Booking {bk} ({vessel}): the carrier does not confirm the port agent\'s estimate of {wrong} days. '
            f'Its own estimate is a delay of {d} days.',
            f'Booking {bk}: contrary to the earlier on-time status, vessel {vessel} is not on schedule '
            f'and will arrive {d} days late, not {wrong} days.',
        ])
        return text, {'delay_days': {'negated': wrong}}

    if family == 'superseded':
        old = max(1, d - int(rng.integers(2, 4)))             # an earlier, smaller estimate
        text = rng.choice([
            f'Update for booking {bk}: yesterday\'s estimate of a {old}-day delay is superseded. '
            f'Vessel {vessel} is now expected {d} days late.',
            f'Booking {bk} ({vessel}). Previous notice: delay {old} days. '
            f'Revised notice (replaces the previous one): delay {d} days.',
            f'Correction to our notice on booking {bk}: please disregard the {old}-day delay reported earlier. '
            f'The current delay of {vessel} is {d} days.',
        ])
        return text, {'delay_days': {'superseded': old}}

    if family == 'relative_words':
        words = days_in_words(d)
        text = rng.choice([
            f'Booking {bk}: vessel {vessel} is now running {words} late.',
            f'Heads-up on booking {bk}: {vessel} will reach port {words} after its scheduled arrival.',
        ])
        return text, {}

    if family == 'dates_and_units':
        scheduled = case['decision_date'] + timedelta(days=case['scheduled_days_to_arrival'])
        revised = scheduled + timedelta(days=d)
        text = rng.choice([
            f'Booking {bk}, vessel {vessel}: scheduled arrival {scheduled:%d %b %Y}, '
            f'revised arrival {revised:%d %b %Y}.',
            f'{vessel} (booking {bk}): scheduled arrival {scheduled:%Y-%m-%d}, now expected {revised:%Y-%m-%d}.',
        ])
        return text, {}

    if family == 'distractor':
        other_d = d + int(rng.integers(3, 10))                 # delay of a shipment that is not ours
        other_bk, other_vessel = case['other_booking_id'], case['other_vessel']
        ours = f'{vessel} (your booking {bk}): delayed {d} days.'
        theirs = f'{other_vessel} (booking {other_bk}): delayed {other_d} days.'
        first, second = (theirs, ours) if rng.random() < 0.5 else (ours, theirs)
        text = rng.choice([f'Fleet update. {first} {second}',
                           f'Two delay notices today. {first} {second}'])
        return text, {'delay_days': {'other_shipment': other_d}}

    raise ValueError(f'unknown wording family: {family}')


# ---------------------------------------------------------------------------
# Quote Messages: They state quote_usd and lead_days
# ---------------------------------------------------------------------------
def quote_message(case, family, rng):
    """Return (message text, trap values) for the replacement-quote message of a case."""
    bk = case['booking_id']
    q, lt = case['facts']['quote_usd'], case['facts']['lead_days']

    if family == 'plain':
        text = rng.choice([
            f'Replacement offer for booking {bk}: expedited replacement at {usd(q)}, '
            f'lead time {lt} days.',
            f'Expedite quote for booking {bk}: {usd(q)}, delivered {lt} days after the order.',
        ])
        return text, {}

    if family == 'negation':
        wrong = q + 100 * int(rng.integers(20, 60))
        text = (f'Expedite quote for booking {bk}: the price is not {usd(wrong)} as in the draft offer; '
                f'the final price is {usd(q)}. Lead time {lt} days.')
        return text, {'quote_usd': {'negated': wrong}}

    if family == 'superseded':
        old = q - 100 * int(rng.integers(10, 40))
        text = (f'Revised expedite quote for booking {bk}: {usd(q)} '
                f'(replaces the earlier quote of {usd(old)}). Lead time {lt} days.')
        return text, {'quote_usd': {'superseded': old}}

    if family == 'relative_words':
        text = (f'Expedite option for booking {bk}: {usd(q)}, the goods arrive '
                f'{days_in_words(lt)} after you order.')
        return text, {}

    if family == 'dates_and_units':
        # price in thousands and lead time in hours; both are exact
        text = rng.choice([
            f'Expedite quote, booking {bk}: USD {q / 1000:.1f}k, lead time {lt * 24} hours.',
            f'Booking {bk} replacement: {q / 1000:.1f}k USD, available {lt * 24} h after order.',
        ])
        return text, {'quote_usd': {'in_thousands': round(q / 1000, 1)},
                      'lead_days': {'in_hours': lt * 24}}

    if family == 'distractor':
        other_q = q + 100 * int(rng.integers(30, 120))
        ours = f'Option for your booking {bk}: {usd(q)}, lead time {lt} days.'
        theirs = f'Option for booking {case["other_booking_id"]}: {usd(other_q)}, lead time {lt} days.'
        first, second = (theirs, ours) if rng.random() < 0.5 else (ours, theirs)
        return f'Expedite quotes received. {first} {second}', {'quote_usd': {'other_shipment': other_q}}

    raise ValueError(f'unknown wording family: {family}')