## rctrl

import math

import numpy as np

from gen_envs.consts import Objective
from gen_envs.scales import STAFF_INTENSITY_INCOME_PER_GUEST, normalize_staff_intensity


__all__ = [
    "MONTHS_PER_YEAR",
    "OBJECTIVE_NONE",
    "OBJECTIVE_GUESTS_BY",
    "OBJECTIVE_PARK_VALUE_BY",
    "OBJECTIVE_HAVE_FUN",
    "OBJECTIVE_BUILD_THE_BEST",
    "OBJECTIVE_10_ROLLERCOASTERS",
    "OBJECTIVE_GUESTS_AND_RATING",
    "OBJECTIVE_MONTHLY_RIDE_INCOME",
    "OBJECTIVE_10_ROLLERCOASTERS_LENGTH",
    "OBJECTIVE_FINISH_5_ROLLERCOASTERS",
    "OBJECTIVE_REPAY_LOAN_AND_PARK_VALUE",
    "OBJECTIVE_MONTHLY_FOOD_INCOME",
    "OBJECTIVE_MAPPING",
    "OBJECTIVE_TYPE_TO_STR",
    "objectives",
    "MAX_NUM_MONTHS",
    "MAX_NUM_MONTHS_FOR_INCOME_OBJECTIVE",
    "MAX_NUM_GUESTS",
    "MAX_NUM_GUESTS_FOR_OBJECTIVE",
    "MAX_MONTHLY_RIDE_INCOME_OBJECTIVE",
    "OPENRCT2_MONEY_SCALE",
    "SCENARIO_GUEST_OBJECTIVE_RANGES",
    "SCENARIO_INCOME_OBJECTIVE_MONTHS",
    "SCENARIO_INCOME_OBJECTIVE_MIN",
    "SCENARIO_INCOME_OBJECTIVE_MAX",
    "SCENARIO_OBJECTIVE_QUANTUM",
    "SCENARIO_INCOME_OBJECTIVE_QUANTUM",
    "SCENARIO_OBJECTIVE_DIFFICULTY_BANDS",
    "SCENARIO_ANCHOR_NUM_MONTHS",
    "SCENARIO_ANCHOR_NUM_GUESTS",
    "SCENARIO_ANCHOR_INCOME",
    "Objective",
    "objective_from_starting_map",
    "sample_scenario_objective",
    "BalancedScenarioObjectiveSampler",
    "AnchoredScenarioObjectiveSampler",
    "staff_intensity_for_objective",
    "goal_capped_progress_reward",
    "objective_failure_potential",
]


MONTHS_PER_YEAR = 8

OBJECTIVE_NONE = 0
OBJECTIVE_GUESTS_BY = 1
OBJECTIVE_PARK_VALUE_BY = 2
OBJECTIVE_HAVE_FUN = 3
OBJECTIVE_BUILD_THE_BEST = 4
OBJECTIVE_10_ROLLERCOASTERS = 5
OBJECTIVE_GUESTS_AND_RATING = 6
OBJECTIVE_MONTHLY_RIDE_INCOME = 7
OBJECTIVE_10_ROLLERCOASTERS_LENGTH = 8
OBJECTIVE_FINISH_5_ROLLERCOASTERS = 9
OBJECTIVE_REPAY_LOAN_AND_PARK_VALUE = 10
OBJECTIVE_MONTHLY_FOOD_INCOME = 11

OBJECTIVE_MAPPING = {
    OBJECTIVE_NONE: 0,
    OBJECTIVE_GUESTS_BY: 1,
    OBJECTIVE_MONTHLY_RIDE_INCOME: 2,
}

OBJECTIVE_TYPE_TO_STR = {
    OBJECTIVE_NONE: 'none',
    OBJECTIVE_GUESTS_BY: 'guests_by',
    OBJECTIVE_MONTHLY_RIDE_INCOME: 'monthly_ride_income',
}

objectives = [
    "OBJECTIVE_NONE",
    "OBJECTIVE_GUESTS_BY",
    "OBJECTIVE_PARK_VALUE_BY",
    "OBJECTIVE_HAVE_FUN",
    "OBJECTIVE_BUILD_THE_BEST",
    "OBJECTIVE_10_ROLLERCOASTERS",
    "OBJECTIVE_GUESTS_AND_RATING",
    "OBJECTIVE_MONTHLY_RIDE_INCOME",
    "OBJECTIVE_10_ROLLERCOASTERS_LENGTH",
    "OBJECTIVE_FINISH_5_ROLLERCOASTERS",
    "OBJECTIVE_REPAY_LOAN_AND_PARK_VALUE",
    "OBJECTIVE_MONTHLY_FOOD_INCOME",
]

MAX_NUM_MONTHS = 48
MAX_NUM_MONTHS_FOR_INCOME_OBJECTIVE = 48
MAX_NUM_GUESTS = 5000
MAX_NUM_GUESTS_FOR_OBJECTIVE = 5000
MAX_MONTHLY_RIDE_INCOME_OBJECTIVE = 700000000
OPENRCT2_MONEY_SCALE = 10

SCENARIO_GUEST_OBJECTIVE_RANGES = ((8, 250, 900), (16, 375, 1500), (24, 500, 2500), (32, 750, 3500), (40, 1000, 4500))
SCENARIO_INCOME_OBJECTIVE_MONTHS = (24, 32, 40, 48)
SCENARIO_INCOME_OBJECTIVE_MIN = 1_000
SCENARIO_INCOME_OBJECTIVE_MAX = 10_000
SCENARIO_OBJECTIVE_QUANTUM = 25
SCENARIO_INCOME_OBJECTIVE_QUANTUM = 250
SCENARIO_OBJECTIVE_DIFFICULTY_BANDS = 3
SCENARIO_ANCHOR_NUM_MONTHS = 32
SCENARIO_ANCHOR_NUM_GUESTS = 3_200
SCENARIO_ANCHOR_INCOME = 10_000


def objective_from_starting_map(starting_map):
    objective_type = starting_map.objective_type
    num_months = starting_map.objective_num_months
    num_guests = starting_map.objective_num_guests
    currency = int(starting_map.objective_currency) / OPENRCT2_MONEY_SCALE
    if num_months == 0 or objective_type == OBJECTIVE_MONTHLY_RIDE_INCOME:
        num_months = MAX_NUM_MONTHS_FOR_INCOME_OBJECTIVE
        num_guests = MAX_NUM_GUESTS
    elif currency == 0:
        currency = 25000
    return Objective(type=objective_type, num_guests=num_guests, num_months=num_months, currency=currency)


def _quantized_random_int(rng, minimum, maximum, quantum, difficulty_band=None):
    assert minimum <= maximum
    assert quantum > 0
    first = math.ceil(minimum / quantum)
    last = math.floor(maximum / quantum)
    assert first <= last
    if difficulty_band is not None:
        assert 0 <= difficulty_band < SCENARIO_OBJECTIVE_DIFFICULTY_BANDS
        count = last - first + 1
        band_first = first + difficulty_band * count // SCENARIO_OBJECTIVE_DIFFICULTY_BANDS
        band_last = first + (difficulty_band + 1) * count // SCENARIO_OBJECTIVE_DIFFICULTY_BANDS - 1
        assert band_first <= band_last
        first, last = band_first, band_last
    return rng.randint(first, last) * quantum


def _sample_scenario_objective_for_stratum(rng, objective_type, num_months, difficulty_band):
    if objective_type == OBJECTIVE_GUESTS_BY:
        guest_ranges = {
            months: (minimum, maximum)
            for months, minimum, maximum in SCENARIO_GUEST_OBJECTIVE_RANGES
        }
        assert num_months in guest_ranges
        minimum_guests, maximum_guests = guest_ranges[num_months]
        num_guests = _quantized_random_int(rng, minimum_guests, maximum_guests, SCENARIO_OBJECTIVE_QUANTUM, difficulty_band)
        currency = 0
    else:
        assert objective_type == OBJECTIVE_MONTHLY_RIDE_INCOME
        assert num_months in SCENARIO_INCOME_OBJECTIVE_MONTHS
        num_guests = 0
        currency = _quantized_random_int(rng, SCENARIO_INCOME_OBJECTIVE_MIN, SCENARIO_INCOME_OBJECTIVE_MAX, SCENARIO_INCOME_OBJECTIVE_QUANTUM, difficulty_band)
    return Objective(type=objective_type, num_guests=num_guests, num_months=num_months, currency=currency)


def sample_scenario_objective(rng):
    objective_type = rng.choice([OBJECTIVE_GUESTS_BY, OBJECTIVE_MONTHLY_RIDE_INCOME])
    if objective_type == OBJECTIVE_GUESTS_BY:
        num_months, _, _ = rng.choice(SCENARIO_GUEST_OBJECTIVE_RANGES)
    else:
        num_months = rng.choice(SCENARIO_INCOME_OBJECTIVE_MONTHS)
    return _sample_scenario_objective_for_stratum(rng, objective_type, num_months, difficulty_band=None)


class BalancedScenarioObjectiveSampler:
    def __init__(self, first_objective_type=OBJECTIVE_GUESTS_BY):
        assert first_objective_type in (OBJECTIVE_GUESTS_BY, OBJECTIVE_MONTHLY_RIDE_INCOME)
        self.next_objective_type = first_objective_type
        self.strata_by_type = {
            OBJECTIVE_GUESTS_BY: [],
            OBJECTIVE_MONTHLY_RIDE_INCOME: [],
        }

    def _refill(self, rng, objective_type):
        if objective_type == OBJECTIVE_GUESTS_BY:
            months_values = [
                months
                for months, _, _ in SCENARIO_GUEST_OBJECTIVE_RANGES
            ]
        else:
            assert objective_type == OBJECTIVE_MONTHLY_RIDE_INCOME
            months_values = list(SCENARIO_INCOME_OBJECTIVE_MONTHS)
        strata = [
            (months, difficulty_band)
            for months in months_values
            for difficulty_band in range(SCENARIO_OBJECTIVE_DIFFICULTY_BANDS)
        ]
        rng.shuffle(strata)
        self.strata_by_type[objective_type] = strata

    def sample(self, rng):
        objective_type = self.next_objective_type
        if objective_type == OBJECTIVE_GUESTS_BY:
            self.next_objective_type = OBJECTIVE_MONTHLY_RIDE_INCOME
        else:
            assert objective_type == OBJECTIVE_MONTHLY_RIDE_INCOME
            self.next_objective_type = OBJECTIVE_GUESTS_BY
        if not self.strata_by_type[objective_type]:
            self._refill(rng, objective_type)
        num_months, difficulty_band = self.strata_by_type[objective_type].pop()
        return _sample_scenario_objective_for_stratum(rng, objective_type, num_months, difficulty_band)


class AnchoredScenarioObjectiveSampler:
    def __init__(self, first_objective_type=OBJECTIVE_GUESTS_BY):
        assert first_objective_type in (OBJECTIVE_GUESTS_BY, OBJECTIVE_MONTHLY_RIDE_INCOME)
        self.first_objective_type = first_objective_type
        self.block_position = 0
        self.broad_sampler = BalancedScenarioObjectiveSampler(first_objective_type)

    def sample(self, rng):
        first_type = self.first_objective_type
        second_type = OBJECTIVE_MONTHLY_RIDE_INCOME if first_type == OBJECTIVE_GUESTS_BY else OBJECTIVE_GUESTS_BY
        objective_type = first_type if self.block_position % 2 == 0 else second_type
        use_anchor = self.block_position < 2
        self.block_position = (self.block_position + 1) % 4
        if not use_anchor:
            objective = self.broad_sampler.sample(rng)
            assert objective.type == objective_type
            return objective
        if objective_type == OBJECTIVE_GUESTS_BY:
            return Objective(type=OBJECTIVE_GUESTS_BY, num_guests=SCENARIO_ANCHOR_NUM_GUESTS, num_months=SCENARIO_ANCHOR_NUM_MONTHS, currency=0)
        assert objective_type == OBJECTIVE_MONTHLY_RIDE_INCOME
        return Objective(type=OBJECTIVE_MONTHLY_RIDE_INCOME, num_guests=0, num_months=SCENARIO_ANCHOR_NUM_MONTHS, currency=SCENARIO_ANCHOR_INCOME)


def staff_intensity_for_objective(total_staff, objective_type, objective_num_guests, objective_currency):
    total_staff = float(total_staff)
    assert total_staff >= 0.0
    if objective_type == OBJECTIVE_GUESTS_BY:
        guest_equivalent_target = float(objective_num_guests)
    else:
        assert objective_type == OBJECTIVE_MONTHLY_RIDE_INCOME
        income_target = float(objective_currency) / float(OPENRCT2_MONEY_SCALE)
        guest_equivalent_target = income_target / STAFF_INTENSITY_INCOME_PER_GUEST
    assert guest_equivalent_target > 0.0
    staff_per_guest_equivalent_target = total_staff / (guest_equivalent_target / 1000.0)
    return normalize_staff_intensity(staff_per_guest_equivalent_target)


def goal_capped_progress_reward(previous_value, current_value, target_value, reference_value):
    values = (previous_value, current_value, target_value, reference_value)
    assert all(np.isfinite(float(value)) for value in values)
    assert target_value > 0.0
    assert reference_value > 0.0
    previous_progress = min(max(float(previous_value), 0.0), target_value)
    current_progress = min(max(float(current_value), 0.0), target_value)
    return (current_progress - previous_progress) / float(reference_value)


def objective_failure_potential(objective_type, target_value, observed_value, episode_done):
    assert objective_type in (OBJECTIVE_GUESTS_BY, OBJECTIVE_MONTHLY_RIDE_INCOME)
    target_value = float(target_value)
    observed_value = float(observed_value)
    assert np.isfinite(target_value) and target_value > 0.0
    assert np.isfinite(observed_value)
    if episode_done:
        return 0.0
    return min(1.0, max(0.0, (target_value - observed_value) / target_value))
