# rctrl

"""Reproducible training objectives and measured Slurm time limits."""

import random

from gen_envs.objectives import (
    AnchoredScenarioObjectiveSampler,
    MONTHS_PER_YEAR,
    OBJECTIVE_MONTHLY_RIDE_INCOME,
)


OBJECTIVE_SEED = 20260929
NUM_EPISODES = 50
JOB_TIME_QUANTUM_SECONDS = 5 * 60
# Maximum completed episode times in seconds from llama-server array 22866927.
OBSERVED_MAX_EPISODE_SECONDS = {
    1: 426,
    2: 854,
    3: 1482,
    4: 2210,
    5: 2454,
    6: 3161,
}


def objective_for_episode(episode_index, seed=OBJECTIVE_SEED):
    if not 0 <= episode_index < NUM_EPISODES:
        raise ValueError(f"Episode index must be between 0 and {NUM_EPISODES - 1}")
    rng = random.Random(seed)
    # The LLM planner uses worker_index=0, which RCTEnv maps to worker 1.
    sampler = AnchoredScenarioObjectiveSampler(OBJECTIVE_MONTHLY_RIDE_INCOME)
    for _ in range(episode_index):
        sampler.sample(rng)
    return sampler.sample(rng)


def job_time_for_year(year):
    observed_seconds = OBSERVED_MAX_EPISODE_SECONDS[year]
    limit_seconds = (5 * observed_seconds + 3) // 4
    limit_seconds = (
        (limit_seconds + JOB_TIME_QUANTUM_SECONDS - 1)
        // JOB_TIME_QUANTUM_SECONDS
        * JOB_TIME_QUANTUM_SECONDS
    )
    hours, remainder = divmod(limit_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def training_episode_groups(episode_indices, seed=OBJECTIVE_SEED):
    grouped_indices = {}
    for episode_index in episode_indices:
        objective = objective_for_episode(episode_index, seed)
        assert objective.num_months % MONTHS_PER_YEAR == 0
        year = objective.num_months // MONTHS_PER_YEAR
        grouped_indices.setdefault(year, []).append(episode_index)
    return tuple(
        (year, tuple(grouped_indices[year]), job_time_for_year(year))
        for year in sorted(grouped_indices)
    )
