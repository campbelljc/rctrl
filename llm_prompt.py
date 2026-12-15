# rctrl

"""Shared information levels for RollerCoaster Tycoon LLM prompts."""

import numpy as np

from gen_envs.helpers import prettify_ride_name
from gen_envs.objectives import (
    OBJECTIVE_GUESTS_BY,
    OBJECTIVE_MONTHLY_RIDE_INCOME,
    OPENRCT2_MONEY_SCALE,
)


PROMPT_MODES = ('limited', 'basic_stats', 'basic_and_rolling', 'basic_and_rules', 'basic_and_estimate', 'basic_and_rules_and_rolling')
DEFAULT_PROMPT = 'basic_and_rolling'
ROLLING_METRICS = (
    ('cash', 'cash', '$'),
    ('cash_and_loan', 'available funds', '$'),
    ('monthly_ride_income', 'prior-month ride income', '$'),
    ('num_guests', 'guests', ''),
    ('park_rating', 'rating', ''),
    ('weekly_profit', 'weekly profit', '$'),
)


def validate_prompt(prompt):
    if prompt not in PROMPT_MODES:
        raise ValueError(f"Unknown prompt: {prompt}")
    return prompt


def get_planning_snapshot(env):
    snapshot = {'day': int(env.cur_day)}
    for name, _, prefix in ROLLING_METRICS:
        scale = OPENRCT2_MONEY_SCALE if prefix == '$' else 1
        snapshot[name] = float(env.values.get(name, np.nan)) / scale
    if not env.values.get('weekly_profit_known', True):
        snapshot['weekly_profit'] = np.nan
    return snapshot


def get_rolling_stats_string(history, *, num_weeks=None):
    if len(history) < 2:
        return "Rolling statistics: at least two planning observations are required."
    days = np.array([state['day'] for state in history], dtype=float)
    parts = []
    for name, label, prefix in ROLLING_METRICS:
        values = np.array([state[name] for state in history], dtype=float)
        valid = np.isfinite(values)
        if not valid.any():
            continue
        mean = values[valid].mean()
        x = days[valid] - days[valid].mean()
        denominator = (x * x).sum()
        slope_s = 'unavailable'
        if denominator > 0:
            slope = (x * (values[valid] - mean)).sum() / denominator * 7
            slope_s = f"{prefix}{slope:+.2f} per week"
        parts.append(f"{label} mean {prefix}{mean:.2f}, slope {slope_s}")
    if num_weeks is not None:
        return (
            f"Rolling means and slopes over the past {num_weeks:g} weeks "
            "since the previous plan: " + '; '.join(parts) + '.'
        )
    return (
        f"Rolling means and slopes over the last {len(history)} "
        "planning observations (observation-weighted means): "
        + '; '.join(parts) + '.'
    )


def get_limited_stats_string(env):
    # Match the game's displayed objectives, without derived progress metrics.
    if env.objective_type == OBJECTIVE_GUESTS_BY:
        objective_s = (
            f"To have at least {env.objective_num_guests} guests in your park "
            f"at the end of October, Year {env.objective_num_months//8}, "
            "with a park rating of at least 600."
        )
    elif env.objective_type == OBJECTIVE_MONTHLY_RIDE_INCOME:
        objective_s = (
            "To achieve a monthly income from ride tickets of at least "
            f"${int(env.objective_currency/OPENRCT2_MONEY_SCALE)}."
        )
    else:
        raise ValueError(f"Unsupported objective: {env.objective_type}")
    built_rides_s = '\n'.join([
        f"Ride ID {ride.id}: "
        f"{prettify_ride_name(env.ride_types[ride.ride_types_index].name)}"
        for ride in env.ride_list
    ]) or 'none'
    return f"""
            Scenario name: {env.cur_park_filename}
            Park objective: {objective_s}
            Current day: {env.cur_day}
            Current rides in the park: {built_rides_s}
            Num handymen: {env.values['num_handymans']},
            Num entertainers: {env.values['num_entertainers']},
            Num security guards: {env.values['num_securitys']},
            Num mechanics: {env.values['num_mechanics']}
        """


def get_game_rules_string():
    return """Key game mechanics for the available actions:
Building rides increase the park's guest capacity.
A higher park rating encourages guest spawning.
Ride marketing attracts extra guests.
Build a mix of rides with high excitement and varying intensity, in addition to food and drink stalls and restrooms to meet guests' needs.
Guests prefer rides of good value. High ticket prices discourage purchases and cause complaints. Low prices can improve demand but reduce income.
Long queues and excessive nausea can make guests unhappy.
Handymen clean litter and vomit, mechanics maintain and repair rides, entertainers improve nearby guests' happiness, and security guards deter vandalism. Firing staff saves wages but reduces these services.
Happy guests and clean, reliable rides help sustain the park rating."""
