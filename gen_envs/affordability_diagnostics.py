# rctrl

"""Episode counters shared by construction, training, and checkpoint evaluation.

Build attempts count actions (including cached rejections), not candidate sites.
Search invalidations count removed entries. Mask counters count checks of existing
failed-search entries; they do not count ride types with no cached evidence.
Training sums completed episodes per reporting interval before calculating rates.
"""

AFFORDABILITY_PREFIX = 'affordability_'
BUILD_COUNTERS = ('build_attempts', 'build_successes', 'build_rejections', 'build_other_failures')
SEARCH_COUNTERS = (
    'search_cache_eligible', 'search_cache_ineligible', 'search_cache_hits',
    'search_cache_budget_retries', 'search_cache_updates',
    'search_cache_geometry_ready', 'search_cache_geometry_hits', 'mask_geometry_exclusions',
    'search_cache_bound_ready', 'search_cache_incomplete_coverage',
    'search_cache_skipped_native', 'search_cache_skipped_state_change',
    'search_cache_invalidated_topology', 'search_cache_invalidated_positions',
    'search_cache_invalidated_state', 'search_cache_invalidated_inventory',
    'search_cache_evictions', 'mask_bound_checks', 'mask_bound_unready',
    'mask_bound_ready', 'mask_budget_reopens', 'mask_queue_exclusions',
)
QUOTE_COUNTERS = (
    'quote_calls', 'quote_cache_hits', 'quote_cache_misses',
    'quote_cache_inserts', 'quote_cache_evictions',
    'quote_cache_invalidation_events', 'quote_cache_invalidated_entries',
)


def affordability_counter_names(ride_names):
    return (
        *BUILD_COUNTERS, *SEARCH_COUNTERS,
        *(f'{counter}_{name}' for name in ride_names for counter in BUILD_COUNTERS),
    )


def affordability_fieldnames(ride_names):
    return tuple(f'{AFFORDABILITY_PREFIX}{name}' for name in (
        'episodes', *affordability_counter_names(ride_names), *QUOTE_COUNTERS,
    ))


def summarize_affordability_diagnostics(values):
    counts = {
        key[len(AFFORDABILITY_PREFIX):]: float(value)
        for key, value in values.items() if key.startswith(AFFORDABILITY_PREFIX)
    }
    if not counts:
        return {}

    def ratio(numerator, denominator):
        total = counts.get(denominator, 0.0)
        return counts.get(numerator, 0.0) / total if total > 0 else None

    by_type = {}
    for key in counts:
        if key.startswith('build_attempts_'):
            name = key[len('build_attempts_'):]
            by_type[name] = {
                counter: counts[f'{counter}_{name}'] for counter in BUILD_COUNTERS
            }
            by_type[name]['rejection_rate'] = ratio(f'build_rejections_{name}', key)
    return {
        'counts': counts,
        'build_rejection_rate': ratio('build_rejections', 'build_attempts'),
        'quote_cache_hit_rate': ratio('quote_cache_hits', 'quote_calls'),
        'search_cache_hit_rate': ratio('search_cache_hits', 'search_cache_eligible'),
        'mask_bound_ready_rate': ratio('mask_bound_ready', 'mask_bound_checks'),
        'by_ride_type': by_type,
    }
