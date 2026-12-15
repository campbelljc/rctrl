## rctrl

import os
import io
import csv
import json
import heapq
import random
import pickle
from pathlib import Path
from pprint import pprint
from functools import cache
from collections import defaultdict, OrderedDict, deque

import zmq
import numpy as np
import gymnasium as gym
from gymnasium.spaces import Box, Dict, Discrete
from scipy.ndimage import distance_transform_edt

from gen_envs.baseline import BaselineMixin, BASELINE_PARAMETERS
from gen_envs.consts import *
from gen_envs.scales import *
from gen_envs.helpers import *
from gen_envs.objectives import *
from paths import BASE_DIR, is_nibi
from gen_envs.target_schema import *
from gen_envs.openrct2.thoughts import *
from gen_envs.openrct2.ride_types import *
from gen_envs.map_support import STARTING_SHOPS_VERSION, get_starting_map_from_park, refresh_starting_map_shops, save_starting_map, load_starting_map
from gen_envs.construction import ConstructionMap, refresh_starting_map_construction, export_construction_data, construction_requests, construction_base_prices
from gen_envs.affordability_diagnostics import AFFORDABILITY_PREFIX, affordability_counter_names
from gen_envs.construction_cache import load_construction_data, store_construction_data
from bridge import Bridge, OpenRCT2PortInUseError, OpenRCT2StartupError
from gen_envs.track_support import TrackPlacementSearch, get_tracks_for_type_for_parksize, get_tracks_for_type_for_yxz

os.makedirs('logs', exist_ok=True)

MAX_PRICED_TRACK_POSITIONS = 8
MAX_RIDE_CLEARANCE_RESULTS = 4096

class RCTEnv(BaselineMixin, gym.Env):
    _initial_simulation_ticks = NUM_TICKS_PER_WEEK // 7
    ride_types = RCT_SMALL_RIDE_TYPES + RCT_VERY_SMALL_RIDE_TYPES + RCT_5x1_RIDE_TYPES + RCT_7x1_RIDE_TYPES + RCT_LARGE_RIDE_TYPES + RCT_SHOP_RIDE_TYPES + RCT_RC_RIDE_TYPES + RCT_DODGEMS_RIDE_TYPES

    def __init__(self, config):
        super().__init__()
        self._initialize_instance_state(config)
        self.__initialize_target_ranges()

        # worker stuff / RNG seed
        self.port_offset = int(os.environ.get('PATHRL_PORT_OFFSET', config.get('port_offset', 0)))
        assert 0 <= self.port_offset <= MAX_PORT_OFFSET
        self.worker_index, starting_ports = self.__get_worker_idx_and_ports(config)
        configured_seed = config.get("seed")
        self.rng = random.Random()
        if configured_seed is not None:
            worker_seed = int(configured_seed) + max(self.worker_index, 0)
            self.rng.seed(worker_seed)
            random.seed(worker_seed)
            np.random.seed(worker_seed)
        self.use_spatial_map = config.get('use_spatial_map', True)
        assert not self.use_usable_path_distance_channel or self.use_spatial_map
        self.minimal_map_size = config['minimal_map_size']
        assert self.minimal_map_size[0] % 3 == 0 and self.minimal_map_size[1] % 3 == 0
        self.bridge = self.__try_to_launch_game(config, starting_ports)

        # training stuff / scenario objective sampling
        self.training = config.get('training', True)
        self._observation_clip_diagnostics = {}
        self._observation_asinh_diagnostics = {}
        self.random_invalid_rides = config.get('random_invalid_rides', False)
        self.random_objective = config.get('random_objective', False)
        self.park_snapshot_filename = config.get('park_snapshot_filename')
        self.path_cost_allowance = float(config.get('path_cost_allowance', PATH_COST_ALLOWANCE))
        self.queue_cost_allowance = float(config.get('queue_cost_allowance', QUEUE_COST_ALLOWANCE))
        self.path_tile_allowance = int(config.get('path_tile_allowance', PATH_TILE_ALLOWANCE))
        assert self.path_cost_allowance >= 0 and self.queue_cost_allowance >= 0 and self.path_tile_allowance >= 0
        first_objective_type = (OBJECTIVE_GUESTS_BY if self.worker_index % 2 == 0 else OBJECTIVE_MONTHLY_RIDE_INCOME)
        self.balanced_scenario_objective_sampler = AnchoredScenarioObjectiveSampler(first_objective_type)
        self.parks = self._get_parks(config)

        # some state vars and config
        self.num_actions, self.action_space = self.get_action_space()
        self.observation_space = self.get_observation_space()
        self.flat_vector = np.zeros((self.num_flat_channels, 1), dtype=np.float32)

        self._configure_baseline(config)

        # reward
        self.use_goal_residual_heads = bool(config.get("use_goal_residual_heads", False))
        self.scenario_objective_reward = 0.0
        self.use_constraint_potential_failure_shaping = config.get("use_constraint_potential_failure_shaping", False)
        self.constraint_target_win_rate = float(config.get("constraint_target_win_rate", 0.9))
        self.constraint_base_win_rate_tolerance = float(config.get("constraint_base_win_rate_tolerance", 0.05))
        self.constraint_initial_multiplier = float(config.get("constraint_initial_multiplier", 1.0))
        self.constraint_max_multiplier = float(config.get("constraint_max_multiplier", 20.0))
        if self.use_fixed_constraint_multiplier:
            assert math.isfinite(self.constraint_initial_multiplier)
            assert 0.0 <= self.constraint_initial_multiplier <= self.constraint_max_multiplier
        self.constraint_objective_scale = float(config.get("constraint_objective_scale", 1.0))
        self.constraint_multipliers = { mode: self.constraint_initial_multiplier for modes in CONSTRAINT_MODES.values() for mode in modes }
        self.constraint_modes = {constraint: None for constraint in CONSTRAINT_MODES}
        self.constraint_episode_objective_days_fractions = {constraint: 0.0 for constraint in CONSTRAINT_MODES}
        self.constraint_episode_rewards = {constraint: 0.0 for constraint in CONSTRAINT_MODES}
        self.constraint_last_failure_penalties = {constraint: 0.0 for constraint in CONSTRAINT_MODES}
        self.constraint_last_objective_rewards = {constraint: 0.0 for constraint in CONSTRAINT_MODES}
        self.constraint_last_failure_costs = {constraint: 0.0 for constraint in CONSTRAINT_MODES}
        self.goal_primary_reward_scale = float(config.get("goal_primary_reward_scale", 1.0))
        self.terminal_objective_success_bonus = float(config.get("terminal_objective_success_bonus", 0.0))

        # logging / stats
        self.cur_episode = -1

    def _initialize_instance_state(self, config, *, saved_build_state=None):
        self.use_usable_path_distance_channel = bool(config.get('use_usable_path_distance_channel', False))
        self.use_cheats = config.get('use_cheats', False)
        self.use_playstyle_goals = bool(config.get("use_playstyle_goals", True))
        self.use_fixed_constraint_multiplier = bool(config.get("use_fixed_constraint_multiplier", False))
        self.litter_reward_multiplier = float(config.get("litter_reward_multiplier", 1.0))
        assert math.isfinite(self.litter_reward_multiplier) and self.litter_reward_multiplier > 0.0
        self.pricing_reward_multiplier = float(config.get("pricing_reward_multiplier", 1.0))
        assert math.isfinite(self.pricing_reward_multiplier) and self.pricing_reward_multiplier > 0.0
        self.guest_happiness_reward_multiplier = float(config.get("guest_happiness_reward_multiplier", 1.0))
        assert math.isfinite(self.guest_happiness_reward_multiplier) and self.guest_happiness_reward_multiplier > 0.0

        # Older checkpoints stored these fields only after the first assignment.
        build_state = {} if saved_build_state is None else saved_build_state
        self._construction_budget = build_state.get('_construction_budget')
        self._ride_clearance_cache = build_state.get('_ride_clearance_cache')
        self._track_placement_searches = build_state.get('_track_placement_searches')
        self._failed_builds = build_state.get('_failed_builds')
        self._mask_build_z = build_state.get('_mask_build_z')
        self._affordability_counts = build_state.get('_affordability_counts')

    def __try_to_launch_game(self, config, starting_ports):
        if not config.get('bind', True):
            return

        def __is_port_collision(error):
            if isinstance(error, OpenRCT2PortInUseError):
                return True
            if isinstance(error, zmq.ZMQError):
                return error.errno == zmq.EADDRINUSE
            return "address already in use" in str(error).lower()

        last_port_error = None
        for starting_port in starting_ports:
            bridge = Bridge(starting_port, headless=config.get('headless', False))
            try:
                bridge.bind()
                bridge.start()
            except (zmq.ZMQError, OpenRCT2StartupError) as error:
                bridge.unbind()
                if not __is_port_collision(error):
                    raise
                last_port_error = error
                print(f"OpenRCT2 port pair {starting_port}/{int(starting_port) + 1} is occupied; trying the next worker-local pair")
                continue
            return bridge

        raise RuntimeError(f"All OpenRCT2 port pairs are occupied: {', '.join(starting_ports)}") from last_port_error

    def __get_worker_idx_and_ports(self, config):
        if hasattr(config, 'worker_index'):
            worker_index = config.worker_index
            port_worker_index = config.worker_index
            vector_index = config.vector_index
        elif 'worker_index' in config:
            if 'vector_index' not in config:
                config['vector_index'] = 0
            worker_index = config['worker_index']
            port_worker_index = config['worker_index']
            vector_index = config['vector_index']
        elif 'port_worker_index' in config:
            worker_index = -1
            port_worker_index = config['port_worker_index']
            vector_index = config.get('vector_index', 0)
        else:
            worker_index = -1
            port_worker_index = None
            vector_index = 0

        starting_ports = openrct2_port_candidates(self.port_offset, port_worker_index, vector_index)
        if worker_index == 0:
            worker_index = 1
        return worker_index, starting_ports

    def _get_parks(self, config):
        parks = []
        os.makedirs(f'{BASE_DIR}/starting_map_data/', exist_ok=True)
        for park_filename in get_parks(config):
            park_name = park_filename.split('/')[-1]
            saved_fname = f'{BASE_DIR}/saved_parks/' + park_name.split('.')[0]+"_rl.park"
            source_park_filename = park_filename
            if not os.path.exists(source_park_filename) and os.path.exists(saved_fname):
                source_park_filename = saved_fname
            if not os.path.exists(f'{BASE_DIR}/starting_map_data/{park_name}.pkl'):
                print("Gathering starting map data for", park_name)
                starting_map = get_starting_map_from_park(self.bridge, source_park_filename, self.minimal_map_size, self.ride_types, self.random_invalid_rides)
                if not os.path.exists(saved_fname):
                    assert self.bridge is not None
                    self.bridge.send_action("save_park", fname=saved_fname)

                starting_map = save_starting_map(starting_map, f'{BASE_DIR}/starting_map_data/{park_name}.pkl')
            else:
                #print("Loading starting map data for", park_name, "at", f'{BASE_DIR}/starting_map_data/{park_name}.pkl')
                starting_map = load_starting_map(f'{BASE_DIR}/starting_map_data/{park_name}.pkl')
                if starting_map.shops_version < STARTING_SHOPS_VERSION:
                    print("Refreshing starting shop data for", park_name)
                    starting_map = refresh_starting_map_shops(self.bridge, source_park_filename, starting_map, self.ride_types)
                    starting_map = save_starting_map(starting_map, f'{BASE_DIR}/starting_map_data/{park_name}.pkl')
            if self.bridge is not None:
                construction_source = saved_fname if self.random_invalid_rides else source_park_filename
                refreshed = refresh_starting_map_construction(self.bridge, construction_source, starting_map, self.ride_types)
                if refreshed is not starting_map:
                    starting_map = refreshed
                    starting_map = save_starting_map(starting_map, f'{BASE_DIR}/starting_map_data/{park_name}.pkl')
            curriculum_num = 1
            if park_name[0].isdigit():
                curriculum_num = int(park_name.split('-')[0])
                park_name = park_name.split('-')[1]
            parks.append(Park(park_filename, starting_map, curriculum_num, saved_fname))
        return parks

    def __initialize_target_ranges(self):
        in_state_targets = [
            Target('ride_type_evenness', 0.0, 1.0, uncapped=True, in_state=True),
            Target('staff_intensity', 0.0, 1.0, in_state=True),
            Target('thrill_ride_frac', 0.0, 1.0, in_state=True),
            Target('litter', 0.0, 1.0, in_state=True),
            Target('build_pace', 0.0, 1.0, in_state=True),
            Target('marketing_pace', 0.0, 1.0, in_state=True),
            Target('avg_happiness', 0.0, 1.0, in_state=True),
            Target('pricing', 0.0, 1.0, in_state=True),
        ]
        targets_by_name = {target.name: target for target in in_state_targets}
        assert len(targets_by_name) == len(in_state_targets)
        assert set(targets_by_name) == set(IN_STATE_TARGET_NAMES)
        self.targets_in_state = [targets_by_name[target_name] for target_name in IN_STATE_TARGET_NAMES]

        self.target_ranges = [
            *self.targets_in_state,
            Target('won_objective', 0, 1, discounted=True),

            Target('park_rating', 0, 1000, uncapped=True, norm_func=lambda x: x/1000),
            Target('park_rating_delta', -100, 100, norm_func=lambda x: math.asinh(float(x) / 100.0)),
            Target('num_guests', 0, MAX_NUM_GUESTS, uncapped=True, maximize=True, discounted=True, terminal_only=True, norm_func=lambda x: x/MAX_NUM_GUESTS),
            Target('num_guests_delta', -100, 100, norm_func=lambda x: math.asinh(float(x) / 100.0)),
            #Target('num_guests_per_day', 0.0, MAX_NUM_GUESTS, norm_func=lambda x: x/self.cur_day),
            Target('monthly_ride_income', 0, MAX_MONTHLY_PROFIT, uncapped=True, maximize=True, discounted=True, norm_func=lambda x: math.asinh(float(x) / MONTHLY_INCOME_SCALE)),
            Target('profit_delta', -5e+4, 1.5e+5, uncapped=True, maximize=True, norm_func=lambda x: math.asinh(float(x) / PROFIT_STEP_SCALE)),

            Target('num_guests_left_park', 0.0, MAX_NUM_GUESTS*2, uncapped=True, norm_func=lambda x: x/(MAX_NUM_GUESTS*2)),
            Target('pct_guests_left_park_of_total', 0.0, 1.0),
            Target('num_guests_left_park_delta_per_day', 0.0, 40, uncapped=True, norm_func=lambda x: x/40),
            Target('pct_guests_left_park_delta_per_day', 0.0, 1.0, uncapped=True),

            *[Target(f'pct_{thought_type}_thoughts', 0, 1, uncapped=True, terminal_only=True) for thought_type in THOUGHT_TYPES],
            *[Target(f'pct_{thought_type}_thoughts_delta', -1.0, 1.0) for thought_type in THOUGHT_TYPES],
            Target('num_marketing_campaigns', 0.0, MAX_MARKETING_CAMPAIGNS, uncapped=True, terminal_only=True, norm_func=lambda x: math.asinh(float(x) / MARKETING_CAMPAIGNS_SCALE)),
            *[Target(f'marketing_{name}_remaining', 0.0, 1.0) for name in MARKETING_CAMPAIGN_TYPES],
            Target('num_added_rides', 1, MAX_NUM_MONTHS * 4, norm_func=lambda x: x/(MAX_NUM_MONTHS * 4)),
            Target('num_added_shops', 1, MAX_NUM_MONTHS * 4, norm_func=lambda x: x/(MAX_NUM_MONTHS * 4)),
            Target('num_gentle_rides', 1, MAX_NUM_MONTHS * 4, norm_func=lambda x: x/(MAX_NUM_MONTHS * 4)),
            Target('num_thrill_rides', 1, MAX_NUM_MONTHS * 4, norm_func=lambda x: x/(MAX_NUM_MONTHS * 4)),
            Target('num_researched_rides', 0, len(self.ride_types), norm_func=lambda x: x/len(self.ride_types)),
            *[Target(f'ride_{ride_type.name}_placed', 0, 1) for ride_type in self.ride_types],
            *[Target(f'num_ride_{ride_type.name}_placed', 0, 150, norm_func=lambda x: math.asinh(float(x) / PLACED_RIDE_SHOP_COUNT_SCALE)) for ride_type in self.ride_types if ride_type.category != 'shop'],
            *[Target(f'num_shop_{ride_type.name}_placed', 0, 150, norm_func=lambda x: math.asinh(float(x) / PLACED_RIDE_SHOP_COUNT_SCALE)) for ride_type in self.ride_types if ride_type.category == 'shop'],
            Target('num_total_staff', 0, TOTAL_STAFF_COUNT_REFERENCE, uncapped=True, norm_func=lambda x: normalize_staff_count(x, TOTAL_STAFF_COUNT_REFERENCE)),
            *[Target(f'num_{worker_type}s', 0, STAFF_COUNT_REFERENCE, uncapped=True, norm_func=lambda x: normalize_staff_count(x, STAFF_COUNT_REFERENCE)) for worker_type in WORKER_TYPES],

            Target('ride_type_coverage', 1, 1),
            Target('ride_type_tv', 0.2, 0.6), # total variation distance from uniform distribution of ride types
            Target('park_footprint_frac', 0.0, 1.0),
            Target('mean_price_multiplier', 0.5, 1.5, norm_func=self._normalize_price_modifier),
            Target('num_litters', 0, MAX_NUM_LITTERS, norm_func=lambda x: x/MAX_NUM_LITTERS),

            Target('park_value', 0, 9e6, norm_func=lambda x: math.asinh(float(x) / PARK_VALUE_SCALE)),
            Target('company_value', -5e5, 2e7, norm_func=lambda x: math.asinh(float(x) / COMPANY_VALUE_SCALE)),
            Target('cash', -5e5, 5e6, norm_func=lambda x: math.asinh(float(x) / CASH_SCALE)),
            Target('loan', 0, 2.5e5, norm_func=lambda x: math.asinh(float(x) / LOAN_SCALE)),
            Target('cash_and_loan', -5e5, 1e7, norm_func=lambda x: math.asinh(float(x) / CASH_AND_LOAN_SCALE)),
            Target('weekly_profit', -5e4, 6e4, uncapped=True, terminal_only=True, maximize=True, norm_func=lambda x: math.asinh(float(x) / WEEKLY_PROFIT_SCALE)),
            Target('weekly_profit_known', 0, 1),
            *[Target(f'finance_{stat_type}', -1e6, 1e6, uncapped=True, norm_func=lambda x, scale=FINANCE_STAT_SCALES[stat_type]: math.asinh(float(x) / scale)) for stat_type in FINANCE_STAT_TYPES],

            Target('day', 0, MAX_NUM_MONTHS * 30, norm_func=lambda x: x / (MAX_NUM_MONTHS * 30)),
            Target('guests_per_toilet', 0, MAX_NUM_GUESTS, uncapped=True, norm_func=lambda x: math.asinh(float(x) / SERVICE_STAT_SCALES['guests_per_toilet'])),
            Target('guests_per_food_drink_stall', 0, MAX_NUM_GUESTS, uncapped=True, norm_func=lambda x: math.asinh(float(x) / SERVICE_STAT_SCALES['guests_per_food_drink_stall'])),
            Target('guests_per_handyman', 0, MAX_NUM_GUESTS, uncapped=True, norm_func=lambda x: math.asinh(float(x) / SERVICE_STAT_SCALES['guests_per_handyman'])),
            Target('guests_per_mechanic', 0, MAX_NUM_GUESTS, uncapped=True, norm_func=lambda x: math.asinh(float(x) / SERVICE_STAT_SCALES['guests_per_mechanic'])),
            Target('avg_path_dist_to_nearest_service', 0.0, 1.0),
            Target('crowded_path_fraction', 0.0, 1.0),
            Target('queue_congestion_mean', 0.0, 1.0),
            Target('queue_congestion_max', 0.0, 1.0),
            Target('shop_coverage_nw', 0.0, 1.0),
            Target('shop_coverage_ne', 0.0, 1.0),
            Target('shop_coverage_sw', 0.0, 1.0),
            Target('shop_coverage_se', 0.0, 1.0),
        ]

        assert tuple(target.name for target in self.target_ranges if target.in_state) == IN_STATE_TARGET_NAMES
        self.observation_metrics = [target for target in self.target_ranges if not (target.name.startswith('pct_') and target.name.endswith('_thoughts_delta')) and target.name not in EXCLUDED_OBSERVATION_METRICS]
        expected_excluded_metrics = (len(THOUGHT_TYPES) + len(EXCLUDED_OBSERVATION_METRICS))
        assert (len(self.target_ranges) - len(self.observation_metrics)) == expected_excluded_metrics
        
        self.grid_channels = {
            'paths': 1, # boolean map of paths
            'queues': 1, # boolean map of queues
            'visit_counts': 1, # path/ride visit counts
            'litter_counts': 1, # path litter counts
            'occupied_map': 1, # boolean map of occupied squares
            'rides': 1,
            'rides_by_type': len(self.ride_types), # one channel per ride; each is a float in [0, 1] corresponding to normalized order of the ride (1st ride: 0.1, e.g.) 
            'ride_stats_mat': len(RIDE_STAT_TYPES), # various ride stats
            'ride_stats_known_mat': len(RIDE_STAT_KNOWN_TYPES),
        }
        if self.use_usable_path_distance_channel:
            self.grid_channels['distance_to_usable_path'] = 1

        self.flat_channels = {
            'flat_values_vec': len(self.observation_metrics), # all current measurements; goal indicators are in coeffs
            'flat_values_rolling_mean': len(self.observation_metrics),
            'flat_values_rolling_slope': len(self.observation_metrics),
            'num_guests_for_objective': 1,
            'currency_for_objective': 1,
            'remaining_guests_for_objective': 1,
            'remaining_monthly_ride_income_for_objective': 1,
            'remaining_months_for_objective': 1,
            'objective_result': 3, # one-hot of result
            'awards': 17, # one value per award; each is award time divided by 5
            'action_budget': 1, # final flat feature consumed by the construction heads
            #'sorted_ride_quantities': len(self.ride_types),
            #'last_delta_days': 1,
        }
        
        self.num_grid_channels = 0
        self.grid_channel_names_to_indices = {}
        for channel_name, size in self.grid_channels.items():
            start_idx = self.num_grid_channels
            end_idx = start_idx + size - 1
            self.grid_channel_names_to_indices[channel_name] = (start_idx, end_idx)
            self.num_grid_channels += size
        
        flat_names_to_indices = {}
        self.num_flat_channels = 0
        self.flat_indices_to_names = {}
        for channel_name, size in self.flat_channels.items():
            start_idx = self.num_flat_channels
            end_idx = start_idx + size - 1
            for i in range(start_idx, start_idx+size):
                self.flat_indices_to_names[i] = channel_name
            flat_names_to_indices[channel_name] = (start_idx, end_idx)
            self.num_flat_channels += size
        assert len(self.flat_indices_to_names) > 0

    def close(self):
        if self.bridge:
            self.bridge.unbind()

    ## SETUP EPISODE

    def __send_and_load_park(self, park):
        assert self.bridge is not None
        if self.park_snapshot_filename is None:
            self.bridge.send_park(park.saved_fname if self.random_invalid_rides else park.filename, cheats=self.use_cheats)
        else:
            self.bridge.send_park(self.park_snapshot_filename, cheats=self.use_cheats, as_scenario=False)
        self.bridge.send_action('pause')
        if self.park_snapshot_filename is None:
            # Scenario loads otherwise seed the simulator from wall-clock time.
            seed0, seed1 = self.rng.getrandbits(32), self.rng.getrandbits(32)
            if seed0 == 0 and seed1 == 0:
                seed1 = 1
            result = self.bridge.send_action('set_training_seed', seed0=seed0, seed1=seed1)
            assert result.rstrip(b'\x00') == b'seeded', f"Could not seed OpenRCT2: {result}"
        self.bridge.send_action("open_park")
        self.bridge.send_action('set_speed', speed=1)
        
        '''
        #cash = float(self.bridge.send_action("get_cash"))
        #loan = float(self.bridge.send_action("get_loan"))
        #max_loan = float(self.bridge.send_action("get_max_loan"))
        #self.initial_cash = (max_loan - loan) + cash

        #message = self.bridge.send_action("get_park_value")
        #self.initial_park_value = float(message) #/ 10
        #message = self.bridge.send_action("get_company_value")
        #self.initial_company_value = float(message) #/ 10
        #message = self.bridge.send_action("get_num_guests")
        #self.initial_num_guests = int(message)
        #message = self.bridge.send_action("get_park_rating")
        #self.initial_park_rating = float(message)
        '''

    def __set_channel_vars(self):
        self.matrix.fill(0)
        self.flat_vector.fill(0)

        cur_num_channels = 0
        for channel_name, size in self.grid_channels.items():
            if size == 1:
                setattr(self, channel_name, self.matrix[:, :, cur_num_channels])
            else:
                setattr(self, channel_name, self.matrix[:, :, cur_num_channels:cur_num_channels+size])
            cur_num_channels += size
        
        cur = 0
        for channel_name, size in self.flat_channels.items():
            view = self.flat_vector[cur:cur + size, 0]
            setattr(self, channel_name, view)
            cur += size

        type_count = len(self.ride_types)
        self.coeffs_vec = np.zeros(self._get_len_coeffs(), dtype=np.float32)
        self.values_vec = self.flat_values_vec
        self.values_rolling_mean = self.flat_values_rolling_mean
        self.values_rolling_slope = self.flat_values_rolling_slope
        self.objective_type_mapped = np.zeros(len(OBJECTIVE_MAPPING), dtype=np.float32)
        self.onehot_month = np.zeros(MAX_NUM_MONTHS, dtype=np.float32)
        self.ride_type_streak_length = np.zeros(1, dtype=np.float32)
        self.ride_type_researched = np.zeros(type_count, dtype=np.float32)
        self.active_marketing_campaign_for_ride_type = np.zeros(type_count, dtype=np.float32)
        self.active_free_ride_campaign_for_ride_type = np.zeros(type_count, dtype=np.float32)
        self.marketing_campaign_remaining = np.zeros(len(MARKETING_CAMPAIGN_TYPES), dtype=np.float32)
        self.marketing_campaign_applicable = np.zeros(len(MARKETING_CAMPAIGN_TYPES), dtype=bool)
        self.ride_type_window_histogram = np.zeros(type_count, dtype=np.float32)

    def __set_objective(self, objective):
        if objective is None and self.random_objective:
            objective = self.balanced_scenario_objective_sampler.sample(self.rng)
        
        objective_currency = float(objective.currency)
        objective_currency = int(round(objective_currency * OPENRCT2_MONEY_SCALE))
        if self.random_objective:
            assert self.bridge is not None
            self.bridge.send_action("set_objective",
                objective_type=objective.type,
                objective_year=round(objective.num_months/MONTHS_PER_YEAR),
                objective_guests=objective.num_guests,
                objective_currency=objective_currency,
            )

        self.objective_type = objective.type
        self.objective_num_guests = objective.num_guests
        self.objective_num_months = objective.num_months
        self.objective_currency = objective_currency
        #print(f"Setting objective for park {self.cur_park_filename}: type {self.objective_type}, guests {self.objective_num_guests}, months {self.objective_num_months}, currency {self.objective_currency}")
        #input()

        self.objective_type_mapped[:] = 0
        assert self.objective_type in OBJECTIVE_MAPPING, f"Unknown objective type: {self.objective_type} for park {self.cur_park_filename}"
        self.objective_type_mapped[OBJECTIVE_MAPPING[self.objective_type]] = 1
        assert 0 <= self.objective_num_guests <= MAX_NUM_GUESTS_FOR_OBJECTIVE, self.objective_num_guests
        self.num_guests_for_objective[:] = self.objective_num_guests / MAX_NUM_GUESTS
        assert self.objective_currency <= MAX_MONTHLY_RIDE_INCOME_OBJECTIVE, self.objective_currency
        normalized_currency = math.asinh(self.objective_currency / MONTHLY_INCOME_SCALE)
        self.currency_for_objective[:] = normalized_currency
        self._record_observation_asinh('objective_currency', self.objective_currency, MONTHLY_INCOME_SCALE, normalized_currency)
    
    def __get_random_starting_rides(self):
        restroom = [(r, ride_data) for r, ride_data in enumerate(self.ride_types) if ride_data.name == 'RIDE_TYPE_TOILETS'][0]
        kiosk = [(r, ride_data) for r, ride_data in enumerate(self.ride_types) if ride_data.name == 'RIDE_TYPE_INFORMATION_KIOSK'][0]
        
        all_rides = list(enumerate(self.ride_types)) + [(-1, ride_data) for ride_data in UNBUILDABLE_RIDES]

        shops = [(r, ride_data) for r, ride_data in enumerate(ALL_SHOP_RIDE_TYPES) if ride_data.name not in ['RIDE_TYPE_TOILETS', 'RIDE_TYPE_INFORMATION_KIOSK']]
        gentle_rides = [(r, ride_data) for r, ride_data in all_rides if ride_data.category == 'gentle']
        thrill_rides = [(r, ride_data) for r, ride_data in all_rides if ride_data.category == 'thrill']
        rollercoasters = [(r, ride_data) for r, ride_data in all_rides if ride_data.category == 'rollercoaster']

        # restroom always present
        selected_rides = [restroom]

        # kiosk usually present
        if self.rng.random() < 0.5:
            selected_rides.append(kiosk)
        
        min_gentle_rides, max_gentle_rides = 1, 5
        min_thrill_rides, max_thrill_rides = 1, 4
        min_rollercoaster_rides, max_rollercoaster_rides = 1, 1 # 3

        selected_rides.extend(self.rng.sample(gentle_rides, self.rng.randint(min_gentle_rides, max_gentle_rides)))
        selected_rides.extend(self.rng.sample(thrill_rides, self.rng.randint(min_thrill_rides, max_thrill_rides)))
        selected_rides.extend(self.rng.sample(rollercoasters, self.rng.randint(min_rollercoaster_rides, max_rollercoaster_rides)))

        # choose between 2 and 9 shops, with the average being 6.5
        sampled_shops = self.rng.sample(shops, self.rng.randint(2, 9))
        # turn them into the all_rides.
        actual_sampled_shops = []
        for _, ride_data in sampled_shops:
            #print("sampled shop", ride_data.name, "shop name", ride_data.shop_name)
            for r, ride_data2 in all_rides:
                if ride_data.game_ride_type == ride_data2.game_ride_type and ride_data2.name == ride_data.name:
                    #print("Matched ride data for sampled shop", ride_data, "to", ride_data2)
                    actual_sampled_shops.append((r, ride_data))
                    break
            #else:
            #    print("Couldn't find ride data for sampled shop", ride_data.name, "and shop name", ride_data.shop_name)
        selected_rides.extend(actual_sampled_shops)

        # note: decreasing max num rides means less rides will be researched.

        # remove all -1s
        selected_rides = [(r, ride_data) for r, ride_data in selected_rides if r != -1]

        return selected_rides

    def __research_ride(self, ride_types_index, ride_data, verbose=False):
        if verbose: print("Trying to research ride type:", ride_data.game_ride_type, "shop name:", ride_data.shop_name, "at index:", ride_types_index)

        if not self._can_research_ride(ride_data):
            return False

        self.last_month_ride_researched = self.cur_month

        if (ride_data.game_ride_type, ride_data.shop_name) in self.available_ride_types:
            if verbose: print("Ride type already researched.")
            return False  # already researched
        
        self.available_ride_types.add((ride_data.game_ride_type, ride_data.shop_name))

        if ride_types_index == -1:
            if verbose: print("Invalid ride types index.")
            return False

        self.available_rides_by_type[ride_data.game_ride_type].append(ride_data) ## must be list, since multiple shops can have same game_ride_type
        self.ride_type_researched[ride_types_index] = 1
        self.ride_research_history[self.cur_month].append(ride_data)

        if verbose:
            print("Researched ride:", ride_data.name, "type:", ride_data.game_ride_type, "shop:", ride_data.shop_name)

        return True

    def _can_research_ride(self, ride_data):
        return True

    def __match_game_ride_type_to_ride_types_list(self, game_ride_type, name):
        for r, ride_data in enumerate(self.ride_types):
            if game_ride_type == ride_data.game_ride_type:
                if ride_data.name in ['RIDE_TYPE_FOOD_STALL', 'RIDE_TYPE_DRINK_STALL', 'RIDE_TYPE_SHOP'] and name != '':
                    # find specific shop from ALL_SHOP_RIDE_TYPES
                    for ride_data2 in ALL_SHOP_RIDE_TYPES:
                        if ride_data2.name == ride_data.name and ride_data2.shop_name == name:
                            return r, ride_data2
                    #else:``
                    #    raise ValueError(f"Couldn't find shop ride data for {ride_data.name} and shop name {name}.")
                return r, ride_data
        return None, None

    def __set_starting_rides(self):
        if self.random_invalid_rides:
            selected_rides = self.__get_random_starting_rides()
            for r, ride_data in selected_rides:
                if self.__research_ride(r, ride_data):
                    self.ride_names_at_start.append(ride_data.name)
        else:
            rides = self.bridge.send_action("get_available_rides")
            rides = json.loads(rides)
            for entry in rides:
                game_ride_type, name = int(entry['type']), entry['name']
                r, ride_data = self.__match_game_ride_type_to_ride_types_list(game_ride_type, name)
                if ride_data is not None:
                    if self.__research_ride(r, ride_data) and ride_data.name not in self.ride_names_at_start:
                        self.ride_names_at_start.append(ride_data.name)
                else:
                    #print("Can't find ride type", entry, "in rides")
                    self.initial_unbuildable_rides.add((game_ride_type, name))

        #print("Starting researched rides:", self.ride_names_at_start)
        assert len(self.available_ride_types) > 0, "Game reports no researched rides? Or error in self.ride_types list."

    def __init_construction(self, starting_map):
        self.construction = None
        park_name = Path(self.chosen_park.filename).name
        construction_filename = f'{BASE_DIR}/starting_map_data/{park_name}.pkl'
        if self.park_snapshot_filename is not None:
            construction_data = export_construction_data(self.bridge,
                construction_requests(self.ride_types, self.size_y, self.size_x))
            construction_data = store_construction_data(construction_data, construction_filename)
        else:
            construction_data = starting_map.construction_data
        construction_data = load_construction_data(construction_data, construction_filename)
        assert construction_data is not None, 'Starting map lacks construction metadata'

        self.construction = ConstructionMap({**construction_data,
            'legacy_construction': self.use_cheats, 'invalid_heights': False}, cache_quotes=True)
        self._failed_builds = {}
        self._failed_build_state = None

        self.ride_prices = construction_base_prices(construction_data, self.ride_types)
        self.ride_base_prices = construction_base_prices(construction_data, self.ride_types, include_supports=False)

    def __apply_starting_map(self):
        starting_map = self.chosen_park.starting_map
        self.cur_park_filename = Path(self.chosen_park.filename).name.split('.')[0]
        self.all_owned_positions = starting_map.all_owned_positions
        self.total_num_rides = starting_map.total_num_rides
        self.owned_map = starting_map.owned_map
        self.surface_owned = starting_map.surface_owned
        self.map_dy, self.map_dx = starting_map.map_dy, starting_map.map_dx
        self.size_y, self.size_x = starting_map.size_y, starting_map.size_x

        self.free_park_entry = starting_map.free_park_entry
        self.no_money = starting_map.no_money

        self.__init_construction(starting_map)
        for y, x, z in starting_map.bad_paths:
            game_x, game_y, game_z = x+self.map_dx, y+self.map_dy, round(z*1000)
            result = self.bridge.send_action("remove_path", x=game_x, y=game_y, z=game_z)
            if result == b'0':
                self.construction.remove_path(game_x, game_y, game_z)

        map_size = (self.size_y, self.size_x)
        self.matrix = np.zeros((*map_size, self.num_grid_channels), dtype=np.float32)
        self.sloped_paths = np.zeros(map_size, dtype=bool)
        self.z_for_path_positions = np.full(map_size, -1, dtype=np.float32)

        self.available_rides_by_type = defaultdict(list)
        self.ride_names_at_start = []
        self.initial_unbuildable_rides = set()

        self.__set_channel_vars()
        self.__set_starting_rides()

        assert np.all(starting_map.zs <= 1000), np.max(starting_map.zs)
        assert np.all(starting_map.water_heights <= 1000), np.max(starting_map.water_heights)
        self.zs = starting_map.zs / 1000
        self.water_heights = starting_map.water_heights / 1000
        self.occupied_map[:] = starting_map.occupied_map

        for y, x, queue, z, is_sloped in starting_map.paths:
            self.__apply_action_build_path(y, x, z=z, queue=queue, apply_in_game=False, is_sloped=is_sloped)

        for ride_index, shop in starting_map.shops.items():
            y, x, z = shop.entrance_pos
            self._apply_action_build_ride(shop.ride_types_index, y, x, z=z,
                price_multiplier=shop.price, apply_in_game=False,
                entry_name=shop.entry_name, ride_index=ride_index)

        for ride_index, ride in starting_map.rides.items():
            y, x, z = ride.entrance_pos
            self._apply_action_build_ride(ride.ride_types_index, y, x, z=z,
                price_multiplier=ride.price, apply_in_game=False, exit_pos=ride.exit_pos,
                ride_positions=ride.positions, entrance_dir=ride.entrance_dir,
                exit_dir=ride.exit_dir, track_dir=ride.track_dir, ride_index=ride_index)

    def __update_targets(self, targets, config_name):
        # called at reset to determine active targets for this episode
        if not self.use_playstyle_goals:
            if targets or config_name not in (None, 'base', 'baseline'):
                raise ValueError("Playstyle goals are disabled; use config_name='base' without targets")
            config_name = 'base'
        if config_name is None:
            assert targets is None
            assert self.training
            config_index = (self.cur_episode + self.worker_index) % len(CONFIG_NAMES)
            config_name = CONFIG_NAMES[config_index]
        elif config_name == 'baseline':
            config_name = 'base'
        self.config_combo_name = config_name
        self.scenario_objective_reward = 0.0

        active_target_names = set()
        self.targets = {
            "num_guests": self.objective_num_guests,
            "monthly_ride_income": self.objective_currency,
        }
        self.constraint_modes = {constraint: None for constraint in CONSTRAINT_MODES}

        modes = get_config_targets(config_name)
        for mode in modes:
            if mode == "base":
                if self.objective_type == OBJECTIVE_GUESTS_BY:
                    active_target_names.add("num_guests")
                else:
                    assert self.objective_type == OBJECTIVE_MONTHLY_RIDE_INCOME
                    active_target_names.add("monthly_ride_income")
                continue

            target_name = get_constraint_targets(mode)
            _, constraint = mode.split("_", 1)
            assert self.constraint_modes[constraint] is None
            self.constraint_modes[constraint] = mode

            target = self.targets_in_state[TARGET_INDICES[target_name]]
            if mode.startswith("high_"):
                self.targets[target_name] = target.max_val
            else:
                assert mode.startswith("low_")
                self.targets[target_name] = target.min_val
            active_target_names.add(target_name)

        if targets is not None:
            active_constraint_targets = active_target_names - set(BASE_TARGET_NAMES)
            invalid_targets = set(targets) - active_constraint_targets
            assert not invalid_targets, f"Targets {sorted(invalid_targets)} are not active constraint targets"
            self.targets.update(targets)

        for target in self.target_ranges:
            target.active = target.name in active_target_names

    def reset(self, *, seed=None, options=None, targets=None, config_name=None, rng=None, objective=None, lean=False):
        super().reset(seed=seed)
        self.lean = bool(lean)
        if rng is not None:
            self.rng = rng
        elif seed is not None:
            reset_seed = int(seed)
            self.rng.seed(reset_seed)
            random.seed(reset_seed)
            np.random.seed(reset_seed)

        # episode stuff
        self._affordability_counts = dict.fromkeys(
            affordability_counter_names(ride.name for ride in self.ride_types), 0)
        self.cur_episode += 1
        self.cur_month = 0
        self.cur_step = 0
        self.sim_result = None
        self.sim_done = False
        self.just_reached_objective_timelimit = False
        for constraint in CONSTRAINT_MODES:
            self.constraint_episode_objective_days_fractions[constraint] = 0.0
            self.constraint_episode_rewards[constraint] = 0.0
            self.constraint_last_failure_penalties[constraint] = 0.0
            self.constraint_last_objective_rewards[constraint] = 0.0
            self.constraint_last_failure_costs[constraint] = 0.0
        self.ride_secret_values_per_day = defaultdict(list)
        self._position_type_mask_dirty = True
        self._shop_nearest_path_cache_dirty = True
        self._shop_nearest_cell_y = None
        self._shop_nearest_cell_x = None
        self._shop_cached_build_z = None
        self._path_ground_clearance = {}
        self._ride_clearance_cache = None
        self._reset_baseline()

        self.errors = {}
        self.on_win_errors = {}

        # rides, paths
        self.ride_list = []
        self._ride_by_index = {}
        self._ride_by_game_type_and_entrance = {}
        self.available_ride_types = set()
        self.ride_type_counts = {i: 0 for i in range(len(self.ride_types))}
        self.ride_type_prices_changed = {i: False for i in range(len(self.ride_types))}
        self.ride_quantities = np.zeros(len(self.ride_types), dtype=np.float32)
        self.ride_types_impossible_to_build = set()
        self.ride_names_unlocked_on_day = defaultdict(list)
        self.ride_research_history = defaultdict(list)
        self.path_positions = []
        self._values_week_hist = deque(maxlen=VALUES_HISTORY_WEEKS)
        self._last_week_idx = None

        # stats
        self.num_marketing_campaigns = 0
        self.marketing_campaign_starts = np.zeros(len(MARKETING_CAMPAIGN_TYPES), dtype=np.int64)
        self.build_pace_step_success = False
        self.marketing_pace_step_success = False
        self.recent_path_visits = deque()
        self.visit_count_samples = 1
        self.crowded_path_fraction = 0.0
        self.num_workers = {worker_type: 0 for worker_type in WORKER_TYPES}
        self.num_fireable_workers = {worker_type: 0 for worker_type in WORKER_TYPES}
        self.action_nums_taken = []
        self.last_action = None
        self.actions_taken = []

        assert len(self.parks) == 1, f"Expected 1 park, but got: {self.parks}"
        self.chosen_park = self.parks[0]
        #print("Chosen park:", self.chosen_park.filename)
        self.__send_and_load_park(self.chosen_park)
        self.cur_day = 0

        self.__apply_starting_map()
        if not self.random_objective:
            objective = objective_from_starting_map(self.chosen_park.starting_map)
        self.__set_objective(objective)

        self.__update_targets(targets, config_name)

        self.start_day = None
        self.deadline_days = int(self.objective_num_months * 30)

        #self.set_up_park()

        self.values = {}
        self.prev_values = {}
        self.prev_thought_counts = {}
        self.thought_counts = {}

        if self._initial_simulation_ticks > 0:
            self._run_simulation(num_ticks=self._initial_simulation_ticks)
        if lean:
            self._update_baseline_state()
            self._fix_baseline_action_mask()
            return None, {}

        self.values = self._get_values()
        self.best_objective_monthly_ride_income = max(0.0, float(self.values['monthly_ride_income']))
        self.update_target_errors()
        self._fix_action_mask()
        
        return self._get_obs(), self._get_info()
    
    ## ACTION SPACE

    def __plot_valid_positions(self, pad=0.5):
        """Redraw the plot and set limits to the tight bbox of the drawn pixels."""
        import matplotlib.pyplot as plt

        # Create/reuse a single figure/axes
        if not hasattr(self, "_va_figax"):
            fig, ax = plt.subplots(figsize=(10, 10))
            self._va_figax = (fig, ax)
            plt.ion()
        else:
            fig, ax = self._va_figax

        ax.cla()

        # --- build masks ---
        paths        = self.paths.astype(bool)
        sloped_paths = self.sloped_paths.astype(bool)
        rides        = self.rides.astype(bool)
        queues       = self.queues.astype(bool)
        occupied_map = self.occupied_map.astype(bool)
        owned_map    = self.owned_map.astype(bool)
        surface_owned = self.surface_owned.astype(bool)

        occupied_squares = paths | sloped_paths | rides | queues | occupied_map
        empty_squares    = (~occupied_squares) & owned_map
        valid_actions    = np.asarray(self.orig_valid_positions, dtype=bool)
        valid_paths = (paths == 1) & ( (surface_owned == 1) | ((self.z_for_path_positions - self.zs) > 5e-4) )

        # --- layers to draw (matrix, color, label) ---
        layers = [
            (valid_paths,      "blue",   "paths"),
            (sloped_paths,     "gold",   "sloped paths"),
            (rides,            "purple", "rides"),
            (valid_actions,    "green",  "valid actions"),
            (occupied_map,     "black",  "occupied map"),
            (empty_squares,    "grey",   "empty owned"),
            (~surface_owned,   "red",    "surface not owned"),
        ]

        # Draw and collect all coordinates to compute bounds
        xs_all, ys_all = [], []
        for mat, color, label in layers:
            mat = np.asarray(mat, bool).reshape(self.matrix.shape[:2])
            ys, xs = np.where(mat)
            if xs.size:
                ax.scatter(xs, ys, color=color, marker='s', s=50, alpha=0.5 if label != 'not owned' else 1, label=label)
                xs_all.append(xs)
                ys_all.append(ys)

        # --- set limits to tight bbox of all drawn points ---
        if xs_all:  # at least one layer had points
            xs_all = np.concatenate(xs_all)
            ys_all = np.concatenate(ys_all)
            xmin, xmax = xs_all.min() - pad, xs_all.max() + pad
            ymin, ymax = ys_all.min() - pad, ys_all.max() + pad
            ax.set_xlim(xmin, xmax)
            ax.set_ylim(ymin, ymax)
        else:
            # Fallback to full map (cell-centered bounds to show full squares)
            ax.set_xlim(-0.5, self.matrix.shape[1] - 0.5)
            ax.set_ylim(-0.5, self.matrix.shape[0] - 0.5)

        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.set_title("Valid Actions")
        ax.legend(loc="upper right", fontsize=8, framealpha=0.3)

        fig.canvas.draw_idle()
        fig.canvas.flush_events()
        plt.pause(0.001)


        # Create/reuse a dedicated figure/axes for this view
        if not hasattr(self, "_va_bin_figax"):
            fig, ax = plt.subplots(figsize=(8, 8))
            self._va_bin_figax = (fig, ax)
            plt.ion()
            # Give the window a distinct title if backend supports it
            try:
                fig.canvas.manager.set_window_title("Valid Actions (binary)")
            except Exception:
                pass
        else:
            fig, ax = self._va_bin_figax

        ax.cla()

        # --- get boolean matrix (any nonzero counts as True) ---
        mat = np.asarray(self.valid_positions.reshape(self.minimal_map_size))
        if mat.ndim != 2:
            # Fallback: flatten anything weird into 2D if needed
            mat = mat.reshape(int(np.prod(mat.shape[:-1])), mat.shape[-1]) if mat.ndim > 2 else mat.reshape(-1, 1)
        mat = mat.astype(bool)

        H, W = mat.shape
        ys, xs = np.where(mat)

        # --- draw ---
        if xs.size:
            ax.scatter(xs, ys, marker='s', s=50, alpha=0.7, color="lime", edgecolors="none", label="valid")
            # Tight bbox with padding
            xmin, xmax = xs.min() - pad, xs.max() + pad
            ymin, ymax = ys.min() - pad, ys.max() + pad
            ax.set_xlim(xmin, xmax)
            ax.set_ylim(ymin, ymax)
        else:
            # Nothing valid: show the full array extent
            ax.set_xlim(-0.5, W - 0.5)
            ax.set_ylim(-0.5, H - 0.5)

        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.set_title("Valid Actions (binary)")
        if xs.size:
            ax.legend(loc="upper right", fontsize=8, framealpha=0.3)

        # Force redraw
        fig.canvas.draw_idle()
        fig.canvas.flush_events()
        plt.pause(0.001)

    def __get_valid_positions(self):
        valid_positions = np.zeros(self.matrix.shape[:2], dtype=bool)

        # :, :, 0 -> set to PATH      :, :, 1 -> set to 0
        paths = (self.paths == 1) & self.__construction_ownership(self.z_for_path_positions)
        sloped_paths = self.sloped_paths.astype(bool)
        rides = self.rides.astype(bool)
        queues = self.queues.astype(bool)
        occupied_map = self.occupied_map.astype(bool)

        # this is the set of squares that are not empty.
        occupied_squares = paths | sloped_paths | rides | queues | occupied_map
        empty_squares = np.logical_not(occupied_squares) & self.owned_map.astype(bool)
        self.empty_squares = np.logical_not(sloped_paths | rides | queues | occupied_map) & self.owned_map.astype(bool)

        valid_positions = empty_squares.copy()

        def dilate8(mask: np.ndarray) -> np.ndarray:
            # pad with False so there is NO wrap-around
            p = np.pad(mask, ((1,1),(1,1)), mode="constant", constant_values=False)
            return (
                p[1:-1,1:-1] | p[:-2,1:-1] | p[2:,1:-1] |
                p[1:-1,:-2]  | p[1:-1,2:]  |
                p[:-2,:-2]   | p[:-2,2:]   | p[2:,:-2] | p[2:,2:]
            )

        expanded_mask = dilate8(occupied_squares)
        valid_positions[expanded_mask] = False

        #valid_positions[self.entrances.astype(bool)] = True
        valid_positions[rides] = False

        # ---- prune cells farther than X from any existing path ----
        RADIUS = 10 #15  # tiles
        if np.any(paths):
            # euclidean dist. to nearest path cell
            dist_to_path = distance_transform_edt(~paths)  # 0 on path cells
            within = dist_to_path <= RADIUS
            
            # only keep positions within the radius
            valid_positions &= within

        self.orig_valid_shop_positions = self.__get_valid_shop_positions()
        self.valid_shop_positions = self.__downsample_positions(self.orig_valid_shop_positions)
        valid_positions_downsampled = self.__downsample_positions(valid_positions)

        if np.sum(valid_positions) > 0:
            assert np.sum(valid_positions_downsampled) > 0, "No valid actions after downsampling."

        return valid_positions, valid_positions_downsampled.reshape(-1)

    def __downsample_positions(self, positions):
        A, B = positions.shape
        y, x = self.minimal_map_size
        assert y <= A and x <= B, "This downsamples only."
        r_edges = np.linspace(0, A, y + 1, dtype=int)
        c_edges = np.linspace(0, B, x + 1, dtype=int)
        tmp = np.logical_or.reduceat(positions, r_edges[:-1], axis=0)
        return np.logical_or.reduceat(tmp, c_edges[:-1], axis=1).reshape(-1)

    def __get_valid_shop_positions(self):
        # Shops need one tile beside a flat path, without the ride mask's
        # surrounding buffer. Concrete shop clearance is checked during planning.
        vals = self.z_for_path_positions[self.z_for_path_positions > 0]
        if vals.size == 0:
            return np.zeros(self.paths.shape, dtype=bool)
        uniques, counts = np.unique(np.round(vals, 3), return_counts=True)
        z = float(uniques[counts.argmax()])
        paths = (
            self.paths.astype(bool) & self.owned_map.astype(bool)
            & ~self.queues.astype(bool) & ~self.sloped_paths.astype(bool)
            & (np.abs(self.z_for_path_positions - z) <= 5e-4)
        )
        p = np.pad(paths, ((1, 1), (1, 1)), mode="constant", constant_values=False)
        adjacent = p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
        return (
            adjacent & self.__construction_ownership(z)
            & ~self.paths.astype(bool) & ~self.sloped_paths.astype(bool)
            & ~self.rides.astype(bool) & ~self.queues.astype(bool)
            & ~self.occupied_map.astype(bool)
        )

    def __get_valid_rides(self):
        valid_rides = np.zeros((len(self.ride_types),), dtype=bool)
        valid_replacement_rides = np.zeros((len(self.ride_types),), dtype=bool)
        self.valid_queue_lengths = np.zeros((len(self.ride_types), len(QUEUE_LINE_LENGTH_BINS)), dtype=bool)
        self.build_cost_estimate = np.zeros(self.valid_queue_lengths.shape, dtype=np.float32)
        queue_tile_allowances = np.asarray(QUEUE_TILE_ALLOWANCES)
        
        available_game_ride_types = {game_ride_type for game_ride_type, _ in self.available_ride_types}
        for r, ride_data in enumerate(self.ride_types):
            if ride_data.game_ride_type in available_game_ride_types and self.ride_type_researched[r] == 1:
                size_too_big = r in self.ride_types_impossible_to_build

                is_shop = ride_data.name in ['RIDE_TYPE_FOOD_STALL', 'RIDE_TYPE_DRINK_STALL', 'RIDE_TYPE_SHOP', 'RIDE_TYPE_TOILETS', 'RIDE_TYPE_CASH_MACHINE', 'RIDE_TYPE_FIRST_AID', 'RIDE_TYPE_INFORMATION_KIOSK']
                price_data = self.ride_prices[ride_data.game_ride_type]
                if isinstance(price_data, dict):
                    if ride_data.name in TRACKED_RIDE_TYPES:
                        tracks = get_tracks_for_type_for_parksize(ride_data, self.size_y, self.size_x)
                        track_stems = {Path(track.td6_filepath).stem for track in tracks}
                        positive_prices = [float(price) for name, price in price_data.items()
                                           if name in track_stems and float(price) > 0]
                        if not positive_prices:
                            continue
                    else:
                        positive_prices = [float(price) for price in price_data.values() if float(price) > 0]
                    if not positive_prices:
                        continue
                    price = min(positive_prices)
                else:
                    price = float(price_data)
                    assert price > 0, f"Ride construction price must be positive: {price}"
                assert type(price) in [int, float], f"Price is not a number: {price} ({ride_data.name})"
                available_cash = self.values['cash_and_loan'] / 10
                # Reserve 1/2/3 queue tiles for the 5/10/15-tile choices.
                # The planned layout's full quote enforces the actual budget.
                path_allowances = np.zeros(len(QUEUE_LINE_LENGTH_BINS)) if is_shop else (
                    self.path_tile_allowance * self.path_cost_allowance
                    + queue_tile_allowances * self.queue_cost_allowance
                )
                if self.use_cheats and not is_shop:
                    additions = self.construction.data['additions']
                    path_allowances = (self.path_tile_allowance * max(
                        additions['rct2.footpath_item.bench1'], additions['rct2.footpath_item.litter1'])
                        + queue_tile_allowances * additions['rct2.footpath_item.qtv1']) / 10
                self.build_cost_estimate[r] = np.ceil((price + path_allowances) * 10)
                self.valid_queue_lengths[r] = (available_cash >= price + path_allowances) & (not size_too_big)
                affordable = np.any(self.valid_queue_lengths[r])
                #print(ride_data.name, price, self.values['cash_and_loan']/10, affordable)

                valid_rides[r] = not size_too_big and affordable
                valid_replacement_rides[r] = available_cash >= price

        if self._failed_builds:
            # Match the policy's float32 observation round trip at affordability boundaries.
            raw_funds = float(self.values['cash_and_loan'])
            raw_reserved = np.r_[0.0, MARKETING_CAMPAIGN_COSTS]
            funds_obs = np.arcsinh(np.float32(raw_funds) / np.float32(ACTION_BUDGET_FUNDS_SCALE))
            decoded_remaining = (np.rint(np.sinh(float(funds_obs)) * ACTION_BUDGET_FUNDS_SCALE)
                                 - raw_reserved)
            for r, length in list(self._failed_builds):
                if length not in QUEUE_LINE_LENGTH_BINS:
                    continue
                entry = self._failed_build_entry(r, length)
                q = QUEUE_LINE_LENGTH_BINS.index(length)
                # An exhausted shorter queue suppresses the longer choices too.
                queues = self.valid_queue_lengths[r, q:]
                if entry is not None and entry['geometry_failed']:
                    self._record_affordability('mask_geometry_exclusions', count=int(queues.sum()))
                    queues[:] = False
                    continue
                failed_budget = None if entry is None else entry['budget']
                self._record_affordability('mask_bound_checks')
                if failed_budget is None:
                    self._record_affordability('mask_bound_unready')
                    continue
                self._record_affordability('mask_bound_ready')
                # Only budgets actually exhausted by the planner are excluded.
                # A higher quote from one site is not a bound.
                lower_bound = np.floor(failed_budget) + 1
                unproven = raw_funds - raw_reserved > failed_budget
                if unproven.any():
                    lower_bound = max(0, min(lower_bound, decoded_remaining[unproven].min() - 1))
                encoded_bound = np.float32(lower_bound)
                if encoded_bound > lower_bound:
                    encoded_bound = np.nextafter(encoded_bound, np.float32(-np.inf))
                while np.rint(np.sinh(float(np.arcsinh(encoded_bound / np.float32(ACTION_BUDGET_COST_SCALE)))) * ACTION_BUDGET_COST_SCALE) > lower_bound:
                    encoded_bound = np.nextafter(encoded_bound, np.float32(-np.inf))
                self.build_cost_estimate[r, q:] = np.maximum(self.build_cost_estimate[r, q:], encoded_bound)
                if self.values['cash_and_loan'] > failed_budget:
                    self._record_affordability('mask_budget_reopens')
                else:
                    self._record_affordability('mask_queue_exclusions', count=int(queues.sum()))
                queues &= self.values['cash_and_loan'] > failed_budget
            valid_rides &= self.valid_queue_lengths.any(axis=1)
        return valid_rides, valid_replacement_rides

    def __update_build_action_masks(self):
        self.valid_positions_for_type = np.repeat(self.valid_positions[None, :], len(self.ride_types), axis=0)
        for r, ride_data in enumerate(self.ride_types):
            if ride_data.category == 'shop':
                self.valid_positions_for_type[r] = self.valid_shop_positions
        self.valid_positions_for_type[~self.valid_rides, :] = False

        self.valid_build_types = self.valid_rides & np.any(self.valid_positions_for_type,axis=1,)
        self.valid_build_positions = np.any(self.valid_positions_for_type[self.valid_build_types], axis=0) if np.any(self.valid_build_types) else np.zeros_like(self.valid_positions, dtype=bool)

    def __update_staff_counts(self, game_state):
        assert 'staff_counts' in game_state, 'OpenRCT2 staff counts are unavailable; rebuild the PathRL engine'
        assert 'fireable_staff_counts' in game_state, 'OpenRCT2 fireable staff counts are unavailable; rebuild the PathRL engine'
        self.num_workers = {worker_type: int(game_state['staff_counts'][worker_type]) for worker_type in WORKER_TYPES}
        self.num_fireable_workers = {worker_type: int(game_state['fireable_staff_counts'][worker_type]) for worker_type in WORKER_TYPES}
        assert all(0 <= self.num_fireable_workers[worker_type] <= self.num_workers[worker_type] for worker_type in WORKER_TYPES)

    def __update_staff_action_masks(self):
        worker_counts = np.array([self.num_fireable_workers[worker_type] for worker_type in STAFF_TYPES])
        cash_ok = self.values['cash_and_loan'] >= 4000
        self.valid_employee_types_hire = np.full(worker_counts.shape, cash_ok, dtype=bool)
        self.valid_employee_types_fire = worker_counts > 0

    def _update_marketing_action_masks(self, rides_sorted=None, ride_mask=None):
        if rides_sorted is None:
            rides_sorted = self._get_sorted_rides_for_slots()
        if ride_mask is None:
            ride_mask = self._get_ride_slot_mask(rides_sorted)
        self.marketing_ride_masks = np.repeat(ride_mask[None, :], len(MARKETING_CAMPAIGN_TYPES), axis=0)
        for i, ride in enumerate(rides_sorted):
            if self.ride_types[ride.ride_types_index].category == 'shop':
                self.marketing_ride_masks[:, i] = False
        # Park advertising has no ride target; slot zero is its canonical placeholder.
        self.marketing_ride_masks[PARK_ADVERTISING] = False
        self.marketing_ride_masks[PARK_ADVERTISING, 0] = True
        self.valid_marketing_campaigns = (
            self.marketing_campaign_applicable
            & (self.marketing_campaign_remaining == 0)
            & (np.asarray(MARKETING_CAMPAIGN_COSTS) <= self.values['cash_and_loan'])
            & self.marketing_ride_masks.any(axis=1)
        )
        self.marketable_rides = self.marketing_ride_masks[0].copy()
        self.marketable_rides &= self.valid_marketing_campaigns[0]

    def _update_mode_action_masks(self):
        self.__update_staff_action_masks()

        rides_sorted = self._get_sorted_rides_for_slots()
        ride_mask = self._get_ride_slot_mask(rides_sorted)
        self.price_changeable_rides = ride_mask.copy()
        for i, ride in enumerate(rides_sorted):
            if ride.price_change_pending:
                self.price_changeable_rides[i] = False
        
        self._update_marketing_action_masks(rides_sorted, ride_mask)

        # replacement rides mask
        # self.replaceable_rides = np.zeros(len(self.ride_types)**2, dtype=bool)
        # for i in range(len(self.ride_types)):
        #     if self.ride_quantities[i] == 0:
        #         continue
        #     ride_data1 = self.ride_types[i]
        #     if ride_data1.name in TRACKED_RIDE_TYPES or ride_data1.category == 'shop':
        #         continue
        #     for j, valid_ride in enumerate(valid_replacement_rides):
        #         if not valid_ride:
        #             continue
        #         ride_data2 = self.ride_types[j]
        #         if ride_data1.size == ride_data2.size:
        #             self.replaceable_rides[i * len(self.ride_types) + j] = True

        mode_validities = {
            'build': np.any(self.valid_build_types),
            'marketing': np.any(self.valid_marketing_campaigns),
            'hire': np.any(self.valid_employee_types_hire),
            'fire': np.any(self.valid_employee_types_fire),
            'price_change': np.any(self.price_changeable_rides),
            'replace_ride': False, #np.any(replaceable_rides),
        }

        assert all(m in mode_validities for m in MODES), f"Missing some keys: {set(MODES) - set(mode_validities.keys())}"

        self.valid_modes = np.ones((len(MODES), len(MODE_ACTIONS)), dtype=bool)
        for mode, mode_index in MODES.items():
            self.valid_modes[mode_index, MODE_ACTIONS['apply']] = mode_validities[mode]

        assert self.valid_modes[:, MODE_ACTIONS['no-op']].all()
        assert self.valid_modes.shape == (len(MODES), len(MODE_ACTIONS))

    def _refresh_build_masks(self, refresh_positions=False):
        if refresh_positions:
            self.orig_valid_positions, self.valid_positions = self.__get_valid_positions()
            self.__refresh_ride_placement_cache()
            self._position_type_mask_dirty = False

        self.valid_rides, _ = self.__get_valid_rides()
        self.__update_build_action_masks()

    def _fix_action_mask(self):
        """
        Updates the following attributes:
            self.valid_modes: per-mode no-op/apply action mask
            self.marketable_rides: marketing ride type action mask
            self.price_changeable_rides: price change ride type action mask
            self.valid_employee_types_hire: employee action mask for hire mode
            self.valid_employee_types_fire: employee action mask for fire mode
            self.orig_valid_positions/self.valid_positions: position action mask
            self.valid_rides: build ride type action mask
            self.valid_positions_for_type/self.valid_build_types/self.valid_build_positions: build action masks per type
        """
        self.orig_valid_positions, self.valid_positions = self.__get_valid_positions()
        self.valid_rides, _ = self.__get_valid_rides()

        if self._position_type_mask_dirty:
            self.__refresh_ride_placement_cache()
            self._position_type_mask_dirty = False
        #self.__plot_valid_positions()

        self.__update_build_action_masks()
        self._update_mode_action_masks()

    def get_action_space(self):
        num_actions = self.minimal_map_size[0] * self.minimal_map_size[1]
        return num_actions, Dict({
            'build_action': Discrete(len(MODE_ACTIONS)),
            'marketing_action': Discrete(len(MODE_ACTIONS)),
            'marketing_ride_slot': Discrete(MAX_RIDE_SLOTS),
            'marketing_campaign_type': Discrete(len(MARKETING_CAMPAIGN_TYPES)),
            'position': Discrete(num_actions),
            'price': Discrete(len(PRICE_BINS)),
            'price_change_action': Discrete(len(MODE_ACTIONS)),
            'price_change_price': Discrete(len(PRICE_BINS)),
            'price_change_ride_slot': Discrete(MAX_RIDE_SLOTS),
            'queue_line_length': Discrete(len(QUEUE_LINE_LENGTH_BINS)),
            'type': Discrete(len(self.ride_types)),
            'fire_action': Discrete(len(MODE_ACTIONS)),
            'fire_employee_type': Discrete(len(STAFF_TYPES)),
            'hire_action': Discrete(len(MODE_ACTIONS)),
            'hire_employee_type': Discrete(len(STAFF_TYPES)),
        })

    ## RIDE PLACEMENT

    def __construction_ownership(self, z):
        if self.use_cheats:
            return self.owned_map.astype(bool)
        # land, or construction rights below ground / at least three native height steps above surface
        native_z = np.rint(np.asarray(z) * 1000)
        ground_z = np.rint(self.zs * 1000)
        return self.owned_map.astype(bool) & (self.surface_owned.astype(bool) | (native_z < ground_z) | (native_z >= ground_z + 24))

    def __get_path_ground_clearance(self, z):
        native_z = round(z * 1000)
        if native_z not in self._path_ground_clearance:
            self._path_ground_clearance[native_z] = self.construction.path_grid(self.map_dx, self.map_dy, self.matrix.shape[1], self.matrix.shape[0], native_z)
        return self._path_ground_clearance[native_z]

    def __ride_ground_clearance(self, ride_data, ride_pos, z, track_dir, track_path=None, entrance=None, exit_pos=None):
        tracked = ride_data.name in TRACKED_RIDE_TYPES
        request = dict(
            tracked=int(tracked), path=track_path or "", ride_type=ride_data.game_ride_type,
            ride_entry_name=ride_data.shop_name if ride_data.category == 'shop' else "default",
            is_shop=int(ride_data.category == 'shop'),
            x=int(ride_pos[1] + self.map_dx), y=int(ride_pos[0] + self.map_dy),
            z=round(z * 1000), track_dir=0 if tracked else max(0, track_dir),
        )
        if entrance is not None and exit_pos is not None:
            request.update(
                entrance_x=int(entrance[1] + self.map_dx), entrance_y=int(entrance[0] + self.map_dy),
                entrance_z=round(z * 1000), exit_x=int(exit_pos[1] + self.map_dx),
                exit_y=int(exit_pos[0] + self.map_dy), exit_z=round(z * 1000),
            )
        clearance_cache = self._ride_clearance_cache
        key = tuple(request.items())
        if clearance_cache is not None and key in clearance_cache:
            return clearance_cache[key]
        clear = self.construction.ride_clearance(request)
        if clearance_cache is not None:
            if len(clearance_cache) >= MAX_RIDE_CLEARANCE_RESULTS:
                del clearance_cache[next(iter(clearance_cache))]
            clearance_cache[key] = clear
        return clear

    def __shop_ground_clearance(self, ride_data, y, x, z, adjacent_path):
        if ride_data is None:
            return True
        py, px = adjacent_path
        direction = 0 if x > px else 2 if x < px else 3 if y > py else 1
        return self.__ride_ground_clearance(ride_data, (y, x), z, direction)

    def __refresh_ride_placement_cache(self):
        self._clear_failed_builds('positions')
        vals = self.z_for_path_positions[self.z_for_path_positions > 0]
        if vals.size == 0:
            self._mask_build_z = None
        else:
            v = np.round(vals, 3)
            uniques, counts = np.unique(v, return_counts=True)
            self._mask_build_z = float(uniques[counts.argmax()])

        tol = 5e-4
        z = self._mask_build_z
        if z is None:
            self._base_empty_for_mask = None
        else:
            pz = self.z_for_path_positions
            self._base_empty_for_mask = (
                self.empty_squares
                & self.owned_map.astype(bool)
                & (self.rides == 0)
                & (self.water_heights < z)
                & ((pz == -1) | (np.abs(pz - z) <= tol))
                & self.__construction_ownership(z)
                & self.__get_path_ground_clearance(z)
            ).copy(order="C")

        self._tracked_priced_tracks_cache = {}
    
    def __mark_path_topology_dirty(self):
        self._clear_failed_builds('topology')
        if self._failed_builds is not None:
            self.construction.invalidate_cache()
        self._position_type_mask_dirty = True
        self._shop_nearest_path_cache_dirty = True
        self._path_ground_clearance.clear()
        if self._ride_clearance_cache is not None:
            self._ride_clearance_cache.clear()
        if self._track_placement_searches is not None:
            self._track_placement_searches.clear()
        self._base_empty_for_mask = None

    def __get_priced_tracks_cached(self, ride_data, y, x, z):
        key = (ride_data.name, y, x, z)
        cached = self._tracked_priced_tracks_cache.get(key)
        if cached is not None:
            del self._tracked_priced_tracks_cache[key]
            self._tracked_priced_tracks_cache[key] = cached
            return cached

        if ride_data.category == 'rollercoaster' and self._track_placement_searches is not None:
            search = self._track_placement_searches.get(ride_data.name)
            if search is None:
                tracks = get_tracks_for_type_for_parksize(ride_data, self.size_y, self.size_x)
                prices_for_type = self.ride_prices[ride_data.game_ride_type]
                prices = {track.td6_filepath: prices_for_type.get(Path(track.td6_filepath).stem, 0)
                          for track in tracks}
                tracks = [track for track in tracks if prices[track.td6_filepath] > 0]
                search = TrackPlacementSearch(tracks, self.size_y, self.size_x, self.owned_map), prices
                self._track_placement_searches[ride_data.name] = search
            placements, prices = search
            priced_tracks = [(track, prices[track.td6_filepath]) for track in placements.get_tracks(y, x, z)]
        else:
            priced_tracks = self.__get_priced_tracks(ride_data, y, x, z)

        if len(self._tracked_priced_tracks_cache) >= MAX_PRICED_TRACK_POSITIONS:
            del self._tracked_priced_tracks_cache[next(iter(self._tracked_priced_tracks_cache))]
        self._tracked_priced_tracks_cache[key] = priced_tracks
        return priced_tracks

    def __get_priced_tracks(self, ride_data, y, x, z):
        tracks = get_tracks_for_type_for_parksize(ride_data, self.size_y, self.size_x)
        tracks = get_tracks_for_type_for_yxz(ride_data, tracks, y, x, z, self.size_y, self.size_x, self.owned_map, self.map_dy, self.map_dx)

        priced_tracks = []
        prices_for_type = self.ride_prices[ride_data.game_ride_type]

        for track in tracks:
            _, _, _, _, _, track_path, _, _, _ = track.placement_info
            track_stem = Path(track_path).stem
            if track_stem not in prices_for_type:
                continue
            track_price = prices_for_type[track_stem]
            if track_price <= 0:
                continue
            priced_tracks.append((track, track_price))

        return priced_tracks

    def __rebuild_shop_nearest_path_cache(self):
        vals = self.z_for_path_positions[self.z_for_path_positions > 0]
        if vals.size == 0:
            self._shop_cached_build_z = None
            self._shop_nearest_cell_y = None
            self._shop_nearest_cell_x = None
            self._shop_nearest_path_cache_dirty = False
            return

        v = np.round(vals, 3)
        uniques, counts = np.unique(v, return_counts=True)
        z = float(uniques[counts.argmax()])
        self._shop_cached_build_z = z

        tol = 5e-4

        valid_path_mask = (
            self.paths.astype(bool)
            & self.owned_map.astype(bool)
            & (~self.queues.astype(bool))
            & (~self.sloped_paths.astype(bool))
            & (np.abs(self.z_for_path_positions - z) <= tol)
        )

        if not np.any(valid_path_mask):
            self._shop_nearest_cell_y = np.full(self.matrix.shape[:2], -1, dtype=np.int32)
            self._shop_nearest_cell_x = np.full(self.matrix.shape[:2], -1, dtype=np.int32)
            self._shop_nearest_path_cache_dirty = False
            return

        # 4-neighbor adjacency to a valid path
        p = np.pad(valid_path_mask, ((1, 1), (1, 1)), mode="constant", constant_values=False)
        adjacent_to_valid_path = p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]

        # Geometry-only shop candidates. we do not include rides/queues/occupied_map
        # cache only has to be rebuilt when real path topology changes
        shop_seed_mask = (
            adjacent_to_valid_path
            & self.owned_map.astype(bool)
            & (~self.paths.astype(bool))
            & (~self.sloped_paths.astype(bool))
        )

        if not np.any(shop_seed_mask):
            self._shop_nearest_cell_y = np.full(self.matrix.shape[:2], -1, dtype=np.int32)
            self._shop_nearest_cell_x = np.full(self.matrix.shape[:2], -1, dtype=np.int32)
            self._shop_nearest_path_cache_dirty = False
            return

        # Nearest seed cell for every map tile
        _, indices = distance_transform_edt(~shop_seed_mask, return_indices=True)
        self._shop_nearest_cell_y = indices[0].astype(np.int32)
        self._shop_nearest_cell_x = indices[1].astype(np.int32)
        self._shop_nearest_path_cache_dirty = False

    def __get_shop_adjacent_path(self, y, x, z):
        for dy, dx in XY_DELTAS:
            ny, nx = y + dy, x + dx
            if not (0 <= ny < self.paths.shape[0] and 0 <= nx < self.paths.shape[1]):
                continue
            if (self.paths[ny, nx] and self.owned_map[ny, nx]
                and not self.queues[ny, nx] and not self.sloped_paths[ny, nx]
                and abs(self.z_for_path_positions[ny, nx] - z) <= 5e-4):
                return (ny, nx)
        return None

    def __find_nearest_path_adjacent(self, target_y: int, target_x: int, target_z: float, ride_data=None):
        H, W = self.paths.shape
        visited = np.zeros((H, W), dtype=bool)
        q = deque()

        sy = min(max(target_y, 0), H - 1)
        sx = min(max(target_x, 0), W - 1)

        owned_at_height = self.__construction_ownership(target_z)
        q.append((sy, sx))
        visited[sy, sx] = True
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]

        while q:
            cy, cx = q.popleft()

            empty = (
                (not self.occupied_map[cy, cx])
                and (not (self.rides[cy, cx] > 0))
                and (self.queues[cy, cx] == 0)
                and (self.sloped_paths[cy, cx] == 0)
                and (self.paths[cy, cx] == 0)
            )
            owned = owned_at_height[cy, cx]

            if empty and owned:
                adjacent_path = self.__get_shop_adjacent_path(cy, cx, target_z)
                if adjacent_path is not None and self.__shop_ground_clearance(ride_data, cy, cx, target_z, adjacent_path):
                    return (cy, cx, float(self.z_for_path_positions[adjacent_path]))

            for dy, dx in directions:
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < H and 0 <= nx < W and not visited[ny, nx]:
                    visited[ny, nx] = True
                    empty2 = (
                        (not self.occupied_map[ny, nx])
                        and (not (self.rides[ny, nx] > 0))
                        and (self.queues[ny, nx] == 0)
                        and (self.sloped_paths[ny, nx] == 0)
                    )
                    owned2 = owned_at_height[ny, nx]
                    if empty2 and owned2:
                        q.append((ny, nx))

        return None

    def __find_nearest_path_adjacent_cached(self, target_y: int, target_x: int, target_z: float, ride_data=None):
        if self._shop_nearest_path_cache_dirty or self._shop_nearest_cell_y is None:
            self.__rebuild_shop_nearest_path_cache()

        if self._shop_nearest_cell_y is None:
            return None

        H, W = self.paths.shape
        sy = min(max(target_y, 0), H - 1)
        sx = min(max(target_x, 0), W - 1)

        cy = int(self._shop_nearest_cell_y[sy, sx])
        cx = int(self._shop_nearest_cell_x[sy, sx])

        cached_z = self._shop_cached_build_z if self._shop_cached_build_z is not None else target_z
        owned_at_height = self.__construction_ownership(cached_z)

        def candidate_is_currently_valid(py, px, pz):
            if py < 0 or py >= H or px < 0 or px >= W:
                return False

            empty = (
                (not self.occupied_map[py, px])
                and (not (self.rides[py, px] > 0))
                and (self.queues[py, px] == 0)
                and (self.sloped_paths[py, px] == 0)
                and (self.paths[py, px] == 0)
            )
            owned = owned_at_height[py, px]
            if not (empty and owned):
                return False

            adjacent_path = self.__get_shop_adjacent_path(py, px, pz)
            return adjacent_path is not None and self.__shop_ground_clearance(ride_data, py, px, pz, adjacent_path)

        if candidate_is_currently_valid(cy, cx, cached_z):
            return (cy, cx, cached_z)

        # Stale due to occupancy/ride/queue changes; do not rebuild the path cache.
        return self.__find_nearest_path_adjacent(target_y, target_x, target_z, ride_data)

    def _flat_ride_entrance(self, position, direction, z, queue_line_length, is_valid_path):
        return position

    def _route_ride_paths(self, first_queue, first_exit_path, z, empty_squares, queue_line_length, find_and_extend_path, flat_ride_direction):
        queue, paths = find_and_extend_path(*first_queue, z, empty_squares, queue_line_length, first_exit_path)
        if queue is None:
            return None
        adjacent_path = queue[-1] if queue else None
        if first_exit_path not in paths:
            paths.append(first_exit_path)
        while queue and self.paths[queue[-1]]:
            queue.pop()
        return queue, paths, adjacent_path

    def __plan_ride_placement(self, ride_types_index, y, x, z, queue_line_length=3, tracked_ride_selection='min_price', verbose=False, selected_ride_data=None):
        assert 0 <= ride_types_index < len(self.ride_types), f"ride type index {ride_types_index} is out of bounds out of the ride types list ({len(self.ride_types)})"
        ride_data = self.ride_types[ride_types_index] if selected_ride_data is None else selected_ride_data
        track_path = None
        ride_pos = None
        entrance_dir = -1
        exit_dir = -1
        self._planning_budget_failure = False
        self._planning_budget_result = None
        self._planning_search_exhausted = True
        construction_quote = None

        if self.rides[y, x] != 0:
            if verbose: print("Tried to place a ride on", (y, x), "but there was already a ride there.")
            return None
        if np.sum(self.paths) == 0:
            if verbose: print("No paths available to place a ride on the map!")
            return None

        if self._mask_build_z is not None:
            z = self._mask_build_z
        else:
            vals = self.z_for_path_positions[self.z_for_path_positions > 0]
            if vals.size == 0:
                if verbose: print("No positive z_for_path_positions values available.")
                return None
            v = np.round(vals, 3)
            uniques, counts = np.unique(v, return_counts=True)
            z = float(uniques[counts.argmax()])

        owned_at_height = self.__construction_ownership(z)

        @cache
        def is_valid_path(py, px, pz):
            if not (0 <= py < self.matrix.shape[0] and 0 <= px < self.matrix.shape[1]):
                return False
            is_path = self.paths[py, px] and not self.sloped_paths[py, px]
            z_close = close(self.z_for_path_positions[py, px], pz) or self.z_for_path_positions[py, px] == -1
            correct_z = is_path and z_close and owned_at_height[py, px]
            return correct_z

        def find_and_extend_path(start_y: int,
                                start_x: int,
                                start_z: int,
                                empty_squares: np.ndarray,
                                N: int,
                                second_start_pos: tuple[int,int] | None,
                                turn_penalty: float = 1.5
                                ) -> tuple[list[tuple[int,int]] | None, list[tuple[int,int]] | None]:
            H, W = empty_squares.shape

            if second_start_pos is not None:
                sy2, sx2 = second_start_pos
                empty_squares[sy2, sx2] = False

            dirs = [(-1, 0), (1,  0), (0, -1), (0,  1)]

            def cost_aware_search(start: tuple[int,int], start_z, is_goal) -> list[tuple[int,int]] | None:
                pq: list[tuple[float,int,int,int|None]] = []
                cost_so_far: dict[tuple[int,int,int|None], float] = {}
                parent: dict[tuple[int,int,int|None], tuple[int,int,int|None]] = {}

                sy, sx = start
                start_state = (sy, sx, None)
                cost_so_far[start_state] = 0.0
                heapq.heappush(pq, (0.0, sy, sx, None))

                while pq:
                    cur_cost, cy, cx, prev_dir = heapq.heappop(pq)

                    if cost_so_far.get((cy, cx, prev_dir), np.inf) < cur_cost:
                        continue

                    if is_goal(cy, cx, start_z):
                        path_rev: list[tuple[int,int]] = []
                        state = (cy, cx, prev_dir)
                        while state is not None:
                            py, px, _ = state
                            path_rev.append((py, px))
                            state = parent.get(state, None)
                        return list(reversed(path_rev))

                    for new_dir, (dy, dx) in enumerate(dirs):
                        ny, nx = cy + dy, cx + dx
                        if not (0 <= ny < H and 0 <= nx < W):
                            continue
                        if is_goal(ny, nx, start_z):
                            pass
                        else:
                            if not empty_squares[ny, nx]:
                                continue

                        add_cost = 1.0
                        if prev_dir is not None and new_dir != prev_dir:
                            add_cost += turn_penalty

                        new_cost = cur_cost + add_cost
                        next_state = (ny, nx, new_dir)

                        if new_cost < cost_so_far.get(next_state, np.inf):
                            cost_so_far[next_state] = new_cost
                            parent[next_state] = (cy, cx, prev_dir)
                            heapq.heappush(pq, (new_cost, ny, nx, new_dir))

                return None

            start = (start_y, start_x)
            full_path = cost_aware_search(start, start_z, is_valid_path)
            if full_path is None:
                if verbose: print("No route to the existing network from", start)
                return None, None

            head = full_path[:N]
            tail = full_path[N:]

            for hy, hx in head:
                empty_squares[hy, hx] = False

            if second_start_pos is not None:
                sy2, sx2 = second_start_pos
                empty_squares[sy2, sx2] = True
                tail_set = set(tail)

                def exit_is_goal(py: int, px: int, pz: int) -> bool:
                    return ((py, px) in tail_set or is_valid_path(py, px, pz)) and (
                        close(self.z_for_path_positions[py, px], pz) or self.z_for_path_positions[py, px] == -1
                    )

                exit_path = cost_aware_search((sy2, sx2), start_z, exit_is_goal)

                if exit_path:
                    rev_exit = list(reversed(exit_path))
                    tail.extend(rev_exit[1:])
                else:
                    if verbose:
                        print("No-op: could not find a path for the exit from entrance", (sy2, sx2), "to exit")
                    return None, None

            return head, tail

        def get_ride_positions(py, px, pz, queue_line_length, ride_size, delta_x, delta_y, base_empty, track):
            assert ride_data.category != 'shop', f"Ride {ride_data.name} is a shop, but should not be placed here."
            assert ride_size != '1x1', f"Ride {ride_data.name} has size 1x1, but should not be placed here."

            track_path = None
            flat_ride_direction = None
            if ride_data.name in TRACKED_RIDE_TYPES:
                entrance, exit_pos, ride_positions, ride_pos, track_dir, track_path, entrance_dir, exit_dir, (delta_y, delta_x) = track.placement_info
            else:
                flat_ride_direction = (delta_x, delta_y)  # row and column increments in the placement grid
                entrance = self._flat_ride_entrance((py, px), flat_ride_direction, pz, queue_line_length, is_valid_path)
                if entrance is None:
                    return -1
                entrance_dir = -1
                exit_dir = -1
                perpendicular_vector = (-delta_y, delta_x)
                track_dir = -1

                if ride_size == '2x2':
                    ride_pos = (entrance[0] + 2 * delta_x, entrance[1] + 2 * delta_y)
                    if (delta_x, delta_y) in [(0, 1), (1, 0)]:
                        ride_pos = (entrance[0] + 1 * delta_x, entrance[1] + 1 * delta_y)
                    if (delta_x, delta_y) not in [(0, -1), (1, 0)]:
                        perpendicular_vector = (-perpendicular_vector[0], -perpendicular_vector[1])
                    CORNER_DELTAS = [(0, 0), (0, 1), (1, 0), (1, 1)]
                    ride_positions = [(ride_pos[0] + dy, ride_pos[1] + dx) for dy, dx in CORNER_DELTAS]

                elif ride_size == '3x3':
                    ride_pos = (entrance[0] + 2 * delta_x, entrance[1] + 2 * delta_y)
                    ride_positions = [(ride_pos[0] + dy, ride_pos[1] + dx) for dy, dx in XY_DELTAS_WITH_DIAGONAL]

                elif ride_size == '4x4':
                    # Dodgems, Flying Saucers and Enterprise share FlatTrack4x4
                    # origins/rotations. Their vertical clearance comes from
                    # the ride-specific native geometry, not the footprint size.
                    if delta_y != 0:
                        track_dir = 1
                    else:
                        track_dir = 2

                    if delta_y == -1:
                        ride_pos = (entrance[0] + 4 * delta_x + perpendicular_vector[0], entrance[1] + 4 * delta_y + perpendicular_vector[1])
                    elif delta_y == 1:
                        ride_pos = (entrance[0] + 1 * delta_x, entrance[1] + 1 * delta_y)
                    elif delta_x == -1:
                        ride_pos = (entrance[0] + 1 * delta_x, entrance[1] + 1 * delta_y)
                    else:
                        assert delta_x == 1
                        ride_pos = (entrance[0] + 4 * delta_x + perpendicular_vector[0], entrance[1] + 4 * delta_y + perpendicular_vector[1])

                    if delta_x == -1:
                        entrance_corner = (entrance[0] + delta_x, entrance[1] + delta_y)
                        other_corner = (entrance_corner[0] - 3, entrance_corner[1] - 3)
                        ride_positions = []
                        for i in range(4):
                            for j in range(4):
                                ride_positions.append((other_corner[0] + i, other_corner[1] + j))
                    elif delta_y == -1:
                        exit_pos = (entrance[0] + perpendicular_vector[0], entrance[1] + perpendicular_vector[1], 0)
                        exit_corner = (exit_pos[0] + delta_x, exit_pos[1] + delta_y)
                        other_corner = (exit_corner[0] - 3, exit_corner[1] - 3)
                        ride_positions = []
                        for i in range(4):
                            for j in range(4):
                                ride_positions.append((other_corner[0] + i, other_corner[1] + j))
                    elif delta_y == 1:
                        entrance_corner = (entrance[0] + delta_x, entrance[1] + delta_y)
                        other_corner = (entrance_corner[0] - 3, entrance_corner[1] + 3)
                        ride_positions = []
                        for ry in range(other_corner[0], other_corner[0] + 4):
                            for rx in range(entrance_corner[1], entrance_corner[1] + 4):
                                ride_positions.append((ry, rx))
                    elif delta_x == 1:
                        exit_pos = (entrance[0] + perpendicular_vector[0], entrance[1] + perpendicular_vector[1], 0)
                        exit_corner = (exit_pos[0] + delta_x, exit_pos[1] + delta_y)
                        other_corner = (exit_corner[0] + 3, exit_corner[1] - 3)
                        ride_positions = []
                        for ry in range(other_corner[0], other_corner[0] + 4):
                            for rx in range(exit_corner[1], exit_corner[1] + 4):
                                ride_positions.append((ry - 3, rx - 3))

                elif ride_size in ['5x1', '7x1']:
                    if delta_y != 0:
                        track_dir = 1
                    else:
                        track_dir = 2
                    if (delta_x, delta_y) == (0, 1):
                        track_dir = 3
                    if (delta_x, delta_y) == (-1, 0):
                        track_dir = 0

                    ride_pos = (entrance[0] + 1 * delta_x, entrance[1] + 1 * delta_y)
                    if ride_size == '5x1' and track_dir == 2 and delta_x == -1:
                        ride_pos = (
                            entrance[0] + perpendicular_vector[0] + 1 * delta_x,
                            entrance[1] + perpendicular_vector[1] + 1 * delta_y,
                        )

                    ride_positions = [
                        (ride_pos[0] - 2 * perpendicular_vector[0], ride_pos[1] - 2 * perpendicular_vector[1]),
                        (ride_pos[0] - 1 * perpendicular_vector[0], ride_pos[1] - 1 * perpendicular_vector[1]),
                        (ride_pos[0], ride_pos[1]),
                        (ride_pos[0] + 1 * perpendicular_vector[0], ride_pos[1] + 1 * perpendicular_vector[1]),
                        (ride_pos[0] + 2 * perpendicular_vector[0], ride_pos[1] + 2 * perpendicular_vector[1]),
                    ]

                else:
                    raise ValueError(f"Unsupported ride size {ride_size} for ride {ride_data.name}")

                exit_pos = (entrance[0] + perpendicular_vector[0], entrance[1] + perpendicular_vector[1], 0)

            if not (0 <= exit_pos[0] < self.matrix.shape[0] and 0 <= exit_pos[1] < self.matrix.shape[1]):
                if verbose: print("No-op: exit position", exit_pos, "is out of bounds for the map size")
                return -1
            if not (0 <= entrance[0] < self.matrix.shape[0] and 0 <= entrance[1] < self.matrix.shape[1]):
                if verbose: print("No-op: entrance position", entrance, "is out of bounds for the map size")
                return -1

            if not positions_empty([], [], entrance, exit_pos, ride_positions, ride_data):
                return -1
            native_ride_pos = ride_pos
            if ride_data.size != '4x4' and ride_data.name not in TRACKED_RIDE_TYPES:
                native_ride_pos = centermost_coord(ride_positions)
            # Reject an invalid footprint before searching for its access paths.
            if not self.__ride_ground_clearance(ride_data, native_ride_pos, pz, track_dir, track_path, entrance, exit_pos):
                return -1

            empty_squares = base_empty.copy()

            empty_squares[exit_pos[0], exit_pos[1]] = False
            empty_squares[entrance[0], entrance[1]] = False

            H, W = empty_squares.shape
            if ride_positions:
                rp = np.asarray(ride_positions, dtype=np.intp)
                ry = rp[:, 0]
                rx = rp[:, 1]
                ok = (0 <= ry) & (ry < H) & (0 <= rx) & (rx < W)
                empty_squares[ry[ok], rx[ok]] = False

            first_queue = (entrance[0] - delta_x, entrance[1] - delta_y)
            first_exit_path = (exit_pos[0] - delta_x, exit_pos[1] - delta_y)

            if not (0 <= first_queue[0] < self.matrix.shape[0] and 0 <= first_queue[1] < self.matrix.shape[1]):
                if verbose: print("No-op: first queue position", first_queue, "is out of bounds for the map size")
                return -1
            if not (0 <= first_exit_path[0] < self.matrix.shape[0] and 0 <= first_exit_path[1] < self.matrix.shape[1]):
                if verbose: print("No-op: first exit path position", first_exit_path, "is out of bounds for the map size")
                return -1
            if not (close(self.z_for_path_positions[first_queue[0], first_queue[1]], pz) or self.z_for_path_positions[first_queue[0], first_queue[1]] == -1):
                if verbose: print("No-op: first queue position", first_queue, "has z", self.z_for_path_positions[first_queue[0], first_queue[1]], "but needs z", pz)
                return -1
            if not (close(self.z_for_path_positions[first_exit_path[0], first_exit_path[1]], pz) or self.z_for_path_positions[first_exit_path[0], first_exit_path[1]] == -1):
                if verbose: print("No-op: first exit path position", first_exit_path, "has z", self.z_for_path_positions[first_exit_path[0], first_exit_path[1]], "but needs z", pz)
                return -1

            for qy, qx in (first_queue, first_exit_path):
                if not is_valid_path(qy, qx, pz) and not base_empty[qy, qx]:
                    return -1

            if queue_line_length is not None:
                routes = self._route_ride_paths(first_queue, first_exit_path, pz, empty_squares, queue_line_length,
                                               find_and_extend_path, flat_ride_direction)
                if routes is None:
                    if verbose: print("No-op: could not find path from queue entrance", first_queue)
                    return -1
                entrance_queue_positions, remaining_path_positions, adjacent_path = routes
            else:
                entrance_queue_positions = []
                remaining_path_positions = []
                adjacent_path = first_queue

            return entrance_queue_positions, remaining_path_positions, entrance, exit_pos, ride_positions, track_dir, adjacent_path, ride_pos, track_path, entrance_dir, exit_dir,

        def positions_empty(queue_positions, exit_queue_positions, entrance, exit_pos, ride_positions, ride_data):
            positions = [
                ('entrance', entrance),
                *[('queue', q) for q in queue_positions],
                *[('exit_queue', q) for q in exit_queue_positions],
                ('exit', exit_pos),
                *[('ride_pos', q) for q in ride_positions],
            ]
            positions = [(s, p[0], p[1]) for s, p in positions if p is not None]
            for s, py, px in positions:
                if py < 0 or py >= self.size_y:
                    if verbose: print(ride_data.name, s, 'out of bounds y', py, self.size_y)
                    return False
                if px < 0 or px >= self.size_x:
                    if verbose: print(ride_data.name, s, 'out of bounds x', px, self.size_x)
                    return False
                if not self.owned_map[py, px]:
                    return False
                if (s in ('entrance', 'exit', 'queue', 'exit_queue') or ride_data.name not in TRACKED_RIDE_TYPES) and not owned_at_height[py, px]:
                    return False
                if s != 'exit_queue' and self.paths[py, px]:
                    if verbose: print(ride_data.name, s, 'obstructed path', py, px)
                    return False
                if self.queues[py, px]:
                    if verbose: print(ride_data.name, s, 'obstructed queue', py, px)
                    return False
                if self.rides[py, px] > 0:
                    if verbose: print(ride_data.name, s, 'obstructed ride position(s)', py, px, self.rides[py, px] > 0)
                    return False
                if z <= self.water_heights[py, px]:
                    if verbose: print(ride_data.name, s, 'too high for water level y', py + self.map_dy, px + self.map_dx, self.water_heights[py, px], z)
                    return False
            return True

        if ride_data.category == 'shop':
            result = self.__find_nearest_path_adjacent_cached(y, x, z, ride_data)
            if result is None:
                if verbose: print("No-op: could not find any path-adjacent position for shop placement at", y, x)
                return None

            py, px, pz = result
            shop_pos = (py, px)
            if self.paths[py, px]:
                return None

            queue_positions, exit_queue_positions = [], []
            entrance = shop_pos
            exit_pos = None
            ride_positions, track_dir, ride_pos = [], -1, None
            adjacent_path = self.__get_shop_adjacent_path(py, px, pz)
            if adjacent_path is None:
                if verbose: print("No-op: could not find adjacent path for shop placement at", py, px)
                return None

            entrance_dir = -1
            exit_dir = -1
            entrance_z = pz

        else:
            if hasattr(self, "_base_empty_for_mask") and self._base_empty_for_mask is not None:
                base_empty = self._base_empty_for_mask
            else:
                tol = 5e-4
                pz = self.z_for_path_positions
                base_empty = (
                    self.empty_squares
                    & self.owned_map
                    & (self.rides == 0)
                    & (self.water_heights < z)
                    & ((pz == -1) | (np.abs(pz - z) <= tol))
                    & self.__construction_ownership(z)
                    & self.__get_path_ground_clearance(z)
                ).copy(order="C")

            affordable_tracks = []
            if ride_data.name in TRACKED_RIDE_TYPES:
                priced_tracks = self.__get_priced_tracks_cached(ride_data, y, x, z)
                cash_limit = self.values['cash_and_loan'] / 10
                if self._construction_budget is not None:
                    cash_limit = min(cash_limit, self._construction_budget / 10)
                # Support estimates can exceed the actual terrain-specific cost.
                # Reject only on bare track cost; full quotes price the layout.
                base_prices = self.ride_base_prices[ride_data.game_ride_type]
                affordable_tracks = [(track, price) for track, price in priced_tracks
                                     if base_prices[Path(track.placement_info[5]).stem] <= cash_limit]
                # Skipping even one design limits any failed-search proof to
                # this budget, including when the affordable designs fail geometry.
                if len(affordable_tracks) < len(priced_tracks):
                    self._planning_budget_failure = True

                if tracked_ride_selection == 'min_price':
                    affordable_tracks.sort(key=lambda t: t[1])
                elif tracked_ride_selection == 'random':
                    self.rng.shuffle(affordable_tracks)
                else:
                    raise ValueError(f"Invalid tracked_ride_selection: {tracked_ride_selection}")
            
            found = None
            directions = [(0, 1), (1, 0), (0, -1), (-1, 0)]
            # Tracked designs supply their own orientation. Try each affordable
            # design once, including alternatives after a clearance or path failure.
            if ride_data.name in TRACKED_RIDE_TYPES:
                candidates = [(0, 0, track) for track, _ in affordable_tracks]
            else:
                candidates = [(dx, dy, None) for dx, dy in directions]
            for dx, dy, track in candidates:
                data = get_ride_positions(y, x, z, queue_line_length, ride_data.size, dx, dy, base_empty, track)
                if data == -1:
                    if verbose: print("No-op: could not get ride positions for action", ride_data.game_ride_type, "at", y, x, dy, dx)
                    continue

                queue_positions, exit_queue_positions, entrance, exit_pos, ride_positions, track_dir, adjacent_path, ride_pos, track_path, entrance_dir, exit_dir = data
                if entrance is None:
                    continue
                if ride_data.size not in ['4x4', '5x1'] and ride_data.name not in TRACKED_RIDE_TYPES:
                    ride_pos = None
                if not positions_empty(queue_positions, exit_queue_positions, entrance, exit_pos, ride_positions, ride_data):
                    continue

                if track is not None:
                    # A design's support/path costs can reverse catalogue price
                    # order. Quote before accepting it, while alternatives at
                    # this location are still available. Masks never call this.
                    placement = dict(tracked=1, path=track_path, ride_type=ride_data.game_ride_type,
                        ride_entry_name='default', track_dir=0,
                        x=ride_pos[1]+self.map_dx, y=ride_pos[0]+self.map_dy, z=round(z*1000),
                        entrance_x=entrance[1]+self.map_dx, entrance_y=entrance[0]+self.map_dy,
                        entrance_z=round(z*1000), entrance_dir=entrance_dir,
                        exit_x=exit_pos[1]+self.map_dx, exit_y=exit_pos[0]+self.map_dy,
                        exit_z=round(z*1000), exit_dir=exit_dir)
                    path_plan = self._construction_path_plan(
                        [(qy, qx, z) for qy, qx in queue_positions],
                        [(qy, qx, z) for qy, qx in exit_queue_positions], ride_positions)
                    construction_quote = self._query_construction_cost(placement, path_plan)
                    if construction_quote['err_no'] != 0:
                        if construction_quote['err_no'] == 4:
                            self._planning_budget_failure = True
                            self._planning_budget_result = construction_quote
                        else:
                            # Unknown quote errors are not geometry/budget proofs.
                            self._planning_search_exhausted = False
                        continue

                found = {
                    "queue_positions": queue_positions,
                    "exit_queue_positions": exit_queue_positions,
                    "entrance": entrance,
                    "exit_pos": exit_pos,
                    "ride_positions": ride_positions,
                    "track_dir": track_dir,
                    "adjacent_path": adjacent_path,
                    "ride_pos": ride_pos,
                    "track_path": track_path,
                    "entrance_dir": entrance_dir,
                    "exit_dir": exit_dir,
                    "entrance_z": z,
                }
                break

            if found is None:
                if verbose: print("No-op: could not find a valid position for ride", ride_data.name, "at", y, x)
                return None

            queue_positions = found["queue_positions"]
            exit_queue_positions = found["exit_queue_positions"]
            entrance = found["entrance"]
            exit_pos = found["exit_pos"]
            ride_positions = found["ride_positions"]
            track_dir = found["track_dir"]
            adjacent_path = found["adjacent_path"]
            ride_pos = found["ride_pos"]
            track_path = found["track_path"]
            entrance_dir = found["entrance_dir"]
            exit_dir = found["exit_dir"]
            entrance_z = found["entrance_z"]

        if exit_pos is not None:
            exit_pos = (exit_pos[0], exit_pos[1], z)
        queue_positions = [(qy, qx, z) for qy, qx in queue_positions]
        exit_queue_positions = [(qy, qx, z) for qy, qx in exit_queue_positions]

        return {
            "z": z,
            "entrance_z": entrance_z,
            "queue_positions": queue_positions,
            "exit_queue_positions": exit_queue_positions,
            "entrance": entrance,
            "exit_pos": exit_pos,
            "ride_positions": ride_positions,
            "track_dir": track_dir,
            "adjacent_path": adjacent_path,
            "ride_pos": ride_pos,
            "track_path": track_path,
            "entrance_dir": entrance_dir,
            "exit_dir": exit_dir,
            "construction_quote": construction_quote,
        }

    ## BUILD AFFORDABILITY AND FAILED SEARCHES

    def _query_construction_cost(self, placement, paths):
        budget = self.values['cash_and_loan']
        if self._construction_budget is not None:
            budget = min(budget, self._construction_budget)
        return self.construction.quote(placement, paths, budget)

    def _record_affordability(self, name, ride_types_index=None, count=1):
        if self._affordability_counts is None:
            return
        self._affordability_counts[name] += count
        if ride_types_index is not None:
            ride_name = self.ride_types[ride_types_index].name
            self._affordability_counts[f'{name}_{ride_name}'] += count

    def affordability_diagnostics(self):
        if self._affordability_counts is None:
            return {}
        counts = {**self._affordability_counts, **self.construction.diagnostics, 'episodes': 1}
        return {f'{AFFORDABILITY_PREFIX}{name}': count for name, count in counts.items()}

    def _clear_failed_builds(self, reason):
        if self._failed_builds is None:
            return
        self._record_affordability(f'search_cache_invalidated_{reason}', count=len(self._failed_builds))
        self._failed_builds.clear()

    def _failed_build_entry(self, ride_types_index, queue_line_length):
        if self._failed_builds is None:
            return None
        state = (self.construction, self.construction.cache_token(), self._mask_build_z)
        if state != self._failed_build_state:
            self._clear_failed_builds('state')
            self._failed_build_state = state
        key = (ride_types_index, queue_line_length)
        entry = self._failed_builds.get(key)
        if entry is not None:
            ride_data = self.ride_types[ride_types_index]
            available = tuple(self.available_rides_by_type[ride_data.game_ride_type])
            if available != entry['available']:
                del self._failed_builds[key]
                self._record_affordability('search_cache_invalidated_inventory')
                return None
        return entry

    def _failed_build_entries(self, ride_types_index, queue_line_length):
        if not self._failed_builds:
            return []
        lengths = (queue_line_length,)
        if queue_line_length in QUEUE_LINE_LENGTH_BINS:
            lengths = QUEUE_LINE_LENGTH_BINS[:QUEUE_LINE_LENGTH_BINS.index(queue_line_length) + 1]
        entries = []
        for length in lengths:
            if (ride_types_index, length) in self._failed_builds:
                entry = self._failed_build_entry(ride_types_index, length)
                if entry is not None:
                    entries.append(entry)
        return entries

    def _required_build_positions(self):
        # Rounded policy starting positions can fall outside the full-resolution fallback mask.
        required = self.orig_valid_positions.copy()
        height, width = required.shape
        min_h, min_w = self.minimal_map_size
        ys, xs = np.divmod(np.flatnonzero(self.valid_positions), min_w)
        ys = np.zeros_like(ys) if min_h <= 1 else np.rint(ys * (height - 1) / (min_h - 1)).astype(int)
        xs = np.zeros_like(xs) if min_w <= 1 else np.rint(xs * (width - 1) / (min_w - 1)).astype(int)
        required[ys, xs] = True
        return required

    def _remember_failed_build(self, ride_types_index, queue_line_length, positions, budget, geometry=False):
        self._record_affordability('search_cache_updates')
        entry = self._failed_build_entry(ride_types_index, queue_line_length)
        key = (ride_types_index, queue_line_length)
        if entry is None:
            required = self._required_build_positions()
            entry = {'available': tuple(self.available_rides_by_type[self.ride_types[ride_types_index].game_ride_type]),
                     'required': required, 'failed_at': np.full(required.shape, -np.inf), 'budget': None,
                     'geometry_failed_at': np.zeros(required.shape, dtype=bool), 'geometry_failed': False}
            self._failed_builds[key] = entry
        ys, xs = np.asarray(positions).T
        if geometry:
            entry['geometry_failed_at'][ys, xs] = True
            was_ready = entry['geometry_failed']
            entry['geometry_failed'] = bool(entry['required'].any()
                and entry['geometry_failed_at'][entry['required']].all())
            if not entry['geometry_failed']:
                self._record_affordability('search_cache_incomplete_coverage')
            elif not was_ready:
                self._record_affordability('search_cache_geometry_ready')
            return
        entry['failed_at'][ys, xs] = np.maximum(entry['failed_at'][ys, xs], budget)
        was_ready = entry['budget'] is not None
        if entry['required'].any():
            proven_budget = entry['failed_at'][entry['required']].min()
            entry['budget'] = float(proven_budget) if np.isfinite(proven_budget) else None
        if entry['budget'] is None:
            self._record_affordability('search_cache_incomplete_coverage')
        elif not was_ready:
            self._record_affordability('search_cache_bound_ready')

    ## ACTION APPLICATION

    def __register_ride(self, ride):
        game_ride_type = self.ride_types[ride.ride_types_index].game_ride_type
        ey, ex, _ = ride.entrance_pos
        self._ride_by_game_type_and_entrance[(game_ride_type, ey, ex)] = ride
        if ride.ride_index is not None:
            self._ride_by_index[int(ride.ride_index)] = ride

    def __unregister_ride(self, ride):
        game_ride_type = self.ride_types[ride.ride_types_index].game_ride_type
        ey, ex, _ = ride.entrance_pos
        key = (game_ride_type, ey, ex)
        if self._ride_by_game_type_and_entrance.get(key) is ride:
            self._ride_by_game_type_and_entrance.pop(key, None)
        if ride.ride_index is not None and self._ride_by_index.get(int(ride.ride_index)) is ride:
            self._ride_by_index.pop(int(ride.ride_index), None)

    def __refresh_ride_occupancy(self):
        self.rides.fill(0)
        self.rides_by_type.fill(0)
        for ride in self.ride_list:
            for pos in ride.all_positions:
                y, x = pos[:2]
                self.rides[y, x] = 1
                self.rides_by_type[y, x, ride.ride_types_index] = 1
        self.__mark_path_topology_dirty()

    def __resolve_action_ride(self, action):
        if 'ride' in action:
            return action['ride']

        assert 'ride_slot' in action, "Expected ride_slot in action dict"
        ride_slot = int(action['ride_slot'])
        rides_sorted = self._get_sorted_rides_for_slots()
        assert 0 <= ride_slot < len(rides_sorted), f"Invalid ride slot: {ride_slot}"
        return rides_sorted[ride_slot]

    def __apply_action_marketing(self, action):
        campaign_type = int(action['campaign_type'])
        if not 0 <= campaign_type < len(MARKETING_CAMPAIGN_TYPES):
            return {'err_no': 1, 'err_msg': 'Invalid marketing campaign type'}
        if not self.valid_marketing_campaigns[campaign_type]:
            return {'err_no': 1, 'err_msg': 'Marketing campaign is unavailable, active, or unaffordable'}
        ride = None
        if campaign_type != PARK_ADVERTISING:
            ride = self.__resolve_action_ride(action)
            if self.ride_types[ride.ride_types_index].category == 'shop':
                return {'err_no': 1, 'err_msg': 'Marketing requires an attraction, not a shop'}
            assert ride.ride_index is not None
        result = json.loads(self.bridge.send_action(
            "start_marketing_campaign",
            campaign_type=MARKETING_CAMPAIGN_IDS[campaign_type],
            ride_index=ride.ride_index if ride is not None else -1,
        ))
        if result['err_no'] != 0:
            print("Error when starting marketing campaign", MARKETING_CAMPAIGN_TYPES[campaign_type], ":", result)
        else:
            self.num_marketing_campaigns += 1
            self.marketing_campaign_starts[campaign_type] += 1
            self._baseline_marketing_cursor = (campaign_type + 1) % len(MARKETING_CAMPAIGN_TYPES)
            if ride is not None:
                ride.num_marketing_campaigns += 1
            self.marketing_pace_step_success = True
        return result

    def __apply_staff_action(self, action, mode, worker_delta):
        assert mode in ('hire', 'fire')
        assert worker_delta in (-1, 1)
        assert 'employee_type' in action, "Expected employee_type in action dict"

        employee_type = int(action['employee_type'])
        reverse_staff_types = {v: k for k, v in STAFF_TYPES.items()}
        assert employee_type in reverse_staff_types, f"Invalid employee_type: {employee_type}"
        worker_s = reverse_staff_types[employee_type]

        if worker_delta < 0:
            assert self.num_fireable_workers[worker_s] > 0, f"No {worker_s} available to fire"

        result = self.bridge.send_action(
            mode,
            worker_type=employee_type,
        )
        result = json.loads(result)
        err_no = result['err_no']
        if err_no != 0:
            verb = 'hiring' if mode == 'hire' else 'firing'
            print(f"Error when {verb}:", result)
        else:
            self.num_workers[worker_s] += worker_delta
            self.num_fireable_workers[worker_s] += worker_delta

        return result

    def __apply_action_hire(self, action):
        return self.__apply_staff_action(action, 'hire', 1)

    def __apply_action_fire(self, action):
        return self.__apply_staff_action(action, 'fire', -1)

    def __apply_action_remove_ride(self, ride_list_index):
        ride_to_delete = self.ride_list[ride_list_index]
        type_to_delete = ride_to_delete.ride_types_index
        assert ride_to_delete.ride_index is not None
        result = self.bridge.send_action("remove_ride", ride_index=ride_to_delete.ride_index)
        result = json.loads(result)
        err_no = result['err_no']
        if err_no != 0:
            print("Error when deleting ride", ride_to_delete.ride_index, "of type", ride_to_delete.ride_types_index, ":", result)
            return result

        self.construction.remove_ride(ride_to_delete.ride_index)
        self.__unregister_ride(ride_to_delete)
        del self.ride_list[ride_list_index]
        self.__refresh_ride_occupancy()

        self.ride_quantities[type_to_delete] = max(0, self.ride_quantities[type_to_delete] - 1)

        return result

    def __can_place_ride_type(self, game_ride_type, shop_name):
        for r, ride_data in enumerate(self.ride_types):
            if ride_data.game_ride_type == game_ride_type: # and (ride_data.name not in ['RIDE_TYPE_FOOD_STALL', 'RIDE_TYPE_DRINK_STALL', 'RIDE_TYPE_SHOP'] or ride_data.shop_name == '' or ride_data.shop_name == shop_name):
                return self.ride_type_researched[r]
        else:
            assert False, f"Invalid ride type: {game_ride_type}"

    def _construction_path_plan(self, queue_positions, exit_queue_positions, ride_positions):
        occupied = {(p[0], p[1]) for p in ride_positions}
        paths = []
        for positions, queue in [(queue_positions, True), (exit_queue_positions, False)]:
            for y, x, z in positions:
                if self.rides[y, x] > 0 or self.paths[y, x] == 1 or (y, x) in occupied:
                    continue
                paths.append(dict(x=int(x+self.map_dx), y=int(y+self.map_dy), z=round(z*1000), queue=int(queue)))
        return paths

    def __place_ride(self, ride_types_index, y, x, price_multiplier, apply_in_game, exit_pos, ride_positions, z, entrance_dir, exit_dir, queue_line_length=3, track_dir=None, entry_name="default", marketing=0, ride_index=None, verbose=False, track_path="", tracked_ride_selection='min_price', eligible_rides=None):
        if not self.rides[y, x] == 0:
            if verbose: print("Tried to place a ride on", (y, x), "but there was already a ride there.")
            return {'err_no': -1, 'err_msg': 'Ride already exists at position', 'geometry_failure': True}
        assert np.sum(self.paths) > 0, "No paths available to place a ride on the map!"

        queue_positions, exit_queue_positions = [], []
        if track_dir is None:
            track_dir = -1
        
        assert 0 <= ride_types_index < len(self.ride_types), f"ride type index {ride_types_index} is out of bounds out of the ride types list ({len(self.ride_types)})"
        ride_data = self.ride_types[ride_types_index]
        action_num = ride_data.game_ride_type

        default_price = ride_data.default_price * 10
        #assert price_multiplier in PRICE_BINS, f"Price multiplier {price_multiplier} not in PRICE_BINS {PRICE_BINS}"
        actual_price = price_multiplier * default_price
        #print(f"Placing ride {ride_data.name} (type {ride_data.game_ride_type}) at ({y}, {x}) with price {actual_price} (input price factor {price}, default price {default_price})")

        construction_quote = None
        if apply_in_game: # adding (and not starting map)
            if eligible_rides is None:
                eligible_rides = self.available_rides_by_type[action_num]
            assert len(eligible_rides) > 0, f"No available rides for type {action_num} ({ride_data.name})"
            if verbose: print(f"Chose type {ride_types_index}; eligible rides: {eligible_rides}")
            ride_data = self.rng.choice(eligible_rides)

            vals = self.z_for_path_positions[self.z_for_path_positions > 0]
            v = np.round(vals, 3)                 # collapse tiny float noise
            uniques, counts = np.unique(v, return_counts=True)
            mode = uniques[counts.argmax()]       # most common > 0 (rounded to 3 dp)
            z = mode #self.z_for_path_positions[self.z_for_path_positions > 0][0] # list(self.z_for_path_positions.values())[0] # self.z_for_path_positions[adjacent_path]
            if verbose: print("Attempting to build", ride_data.name, "at", y, x, z, "self.zs:", self.zs[y, x], "z_for_path:", self.z_for_path_positions[y, x], "surface owned:", self.surface_owned[y, x])

            self._planning_budget_failure = False
            self._planning_search_exhausted = False
            plan = self.__plan_ride_placement(ride_types_index=ride_types_index, y=y, x=x, z=z, queue_line_length=queue_line_length, tracked_ride_selection=tracked_ride_selection, verbose=verbose, selected_ride_data=ride_data)
            if plan is None and self._planning_budget_failure:
                # More money may make a skipped or rejected design buildable.
                result = self._planning_budget_result or {'err_no': 4, 'err_msg': 'No track placement within the remaining construction budget'}
                return {**result, 'search_exhausted': self._planning_search_exhausted}
            if plan is None:
                return {'err_no': -1, 'err_msg': f'No valid position found for {prettify_ride_name(ride_data.name)}.',
                        'geometry_failure': self._planning_search_exhausted}

            construction_quote = plan.get('construction_quote')
            z = plan["z"]
            entrance_z = plan["entrance_z"]
            queue_positions = plan["queue_positions"]
            exit_queue_positions = plan["exit_queue_positions"]
            entrance = plan["entrance"]
            exit_pos = plan["exit_pos"]
            ride_positions = plan["ride_positions"]
            track_dir = plan["track_dir"]
            adjacent_path = plan["adjacent_path"]
            ride_pos = plan["ride_pos"]
            track_path = plan["track_path"]
            entrance_dir = plan["entrance_dir"]
            exit_dir = plan["exit_dir"]

            y, x = entrance[0], entrance[1]

            assert self.__can_place_ride_type(action_num, ride_data.shop_name)
            assert ride_data.category == 'shop' or len(ride_positions) > 0, "(B) ride_positions is empty for ride type " + ride_data.name
        else:
            entrance_z = z
            assert ride_data.category == 'shop' or len(ride_positions) > 0, "(C) ride_positions is empty for ride type " + ride_data.name
            result = {'err_no': 0}

        if ride_data.category == 'shop':
            if apply_in_game:
                # OpenRCT2 directions: 0 = -x, 1 = +y, 2 = +x, 3 = -y.
                # A one-sided shop serves direction 0 rotated by track_dir.
                if x > adjacent_path[1]:
                    track_dir = 0
                elif x < adjacent_path[1]:
                    track_dir = 2
                elif y > adjacent_path[0]:
                    track_dir = 3
                else:
                    track_dir = 1

                shop_placement = dict(
                    tracked=0, ride_type=action_num, ride_entry_name=ride_data.shop_name,
                    is_shop=1, x=x+self.map_dx, y=y+self.map_dy,
                    z=round(entrance_z*1000), track_dir=track_dir,
                )
                quote = self._query_construction_cost(shop_placement, [])
                if quote['err_no'] != 0:
                    return quote

                self._build_search_native_attempted = True
                #self.bridge.send_action('unpause')
                result = self.bridge.send_action("place_ride", verbose=verbose,
                    tracked=0,
                    ride_type=action_num,
                    ride_entry_name=ride_data.shop_name,
                    x=x+self.map_dx,
                    y=y+self.map_dy,
                    z=round(entrance_z*1000),
                    track_dir=track_dir,
                    entrance_x=0,
                    entrance_y=0,
                    entrance_z=0,
                    entrance_dir=0,
                    exit_x=0,
                    exit_y=0,
                    exit_z=0,
                    exit_dir=0,
                    start_campaign=int(marketing),
                    do_not_open=0,
                    remove_all=0,
                    price=actual_price,
                    name=ride_data.name,
                ) #, ride_subtype=self.ride_subtypes[ride_name])
                result = json.loads(result)
                err_no = result['err_no']
                if err_no != 0:
                    return result
                #if err_no == 2:
                #    # too high for supports
                #    #print("Env. failure: Shop placement: too high for supports; actual z:", self.zs[y, x], "and placed:", z, "diff: ", self.zs[y, x] - z)
                #    return -1
                #elif err_no == 4:
                #    # not enough money
                #    #print("Env. failure: Shop placement: Not enough money")
                #    return -2
                #elif err_no != 0:
                #    available_rides = [(ride_data.name, ride_data.shop_name) for ride_data in self.available_rides_by_type.values()]
                #    print(f'Env. failure: Shop placement: error {result} when placing {ride_data.name} ({ride_data.shop_name}) on y+{self.map_dy}:{y+self.map_dy}, x+{self.map_dx}:{x+self.map_dx}; available rides: {available_rides}')
                #    return -1
                
                ride_index = result['ride_index']
                self.construction.commit_ride(shop_placement, ride_index)

                if not self.free_park_entry:
                    assert False, f"Unexpected: shop placement when park does not have free entry ({self.cur_park_filename})"
                
            all_positions = [(y, x, z)]
            
            assert ride_index is not None
            ride = Ride((y, x, z), None, ride_types_index, price_multiplier, positions=[], entrance_dir=entrance_dir, exit_dir=exit_dir, track_dir=track_dir, all_positions=all_positions, ride_index=ride_index, built_day=self.cur_day)
            self.ride_list.append(ride)
            self.__register_ride(ride)
        else: # ride
            if ride_data.name not in TRACKED_RIDE_TYPES:
                entrance = (y, x, entrance_z)
            #else:
            #    entrance = (entrance[0], entrance[1], z)
            adjacent_path = None
            for dy, dx in XY_DELTAS:
                ny, nx = y+dy, x+dx
                if 0 <= ny < self.matrix.shape[0] and 0 <= nx < self.matrix.shape[1] and self.paths[ny, nx] and self.owned_map[ny, nx]:
                    adjacent_path = (ny, nx)
                    break
            
            if ride_positions is None:
                delta_x = entrance[0] - adjacent_path[0]
                delta_y = entrance[1] - adjacent_path[1]
                ride_pos = (entrance[0] + 2 * delta_x, entrance[1] + 2 * delta_y)
                ride_positions = [(ride_pos[0]+dy, ride_pos[1]+dx) for dy, dx in XY_DELTAS_WITH_DIAGONAL]
            else:
                assert len(ride_positions) > 0
                if not apply_in_game or (ride_data.size != '4x4' and ride_data.name not in TRACKED_RIDE_TYPES):
                    ride_pos = centermost_coord(ride_positions)
            
            if exit_pos is None:
                if ride_data.name not in TRACKED_RIDE_TYPES:
                    direction_vector = (entrance[0] - adjacent_path[0], entrance[1] - adjacent_path[1])
                    perpendicular_vector = (-direction_vector[1], direction_vector[0])
                    exit_pos = (y+perpendicular_vector[0], x+perpendicular_vector[1], entrance_z)
                #else:
                #    exit_pos = (exit_pos[0], exit_pos[1], z)
            
            if apply_in_game:
                assert entrance_dir is not None, "need to implement for add..."
                tracked = ride_data.name in TRACKED_RIDE_TYPES
                placement = dict(
                    tracked=int(tracked),
                    path=track_path or "",
                    ride_type=action_num,
                    ride_entry_name="default",
                    x=ride_pos[1]+self.map_dx,
                    y=ride_pos[0]+self.map_dy,
                    z=round(entrance_z*1000),
                    track_dir=0 if tracked else max(0, track_dir),
                    entrance_x=entrance[1]+self.map_dx,
                    entrance_y=entrance[0]+self.map_dy,
                    entrance_z=round(entrance_z*1000),
                    entrance_dir=entrance_dir,
                    exit_x=exit_pos[1]+self.map_dx,
                    exit_y=exit_pos[0]+self.map_dy,
                    exit_z=round(exit_pos[2]*1000),
                    exit_dir=exit_dir,
                    start_campaign=int(marketing),
                    do_not_open=0,
                    remove_all=0,
                    price=actual_price,
                    name=ride_data.name,
                )
                path_plan = self._construction_path_plan(queue_positions, exit_queue_positions, ride_positions)
                result = construction_quote if construction_quote is not None else self._query_construction_cost(placement, path_plan)
                if result['err_no'] != 0:
                    return result
                self._build_search_native_attempted = True
                result = json.loads(self.bridge.send_action("place_ride", verbose=verbose, **placement))
                err_no = result['err_no']
                if err_no not in [0, 4] and ride_data.name in TRACKED_RIDE_TYPES and not is_nibi():
                    # load bad tracks
                    bad_tracks = pickle.load(open(f"{BASE_DIR}/bad_tracks.pkl", "rb"))
                    bad_tracks.append(track_path)
                    if verbose: print("Added bad track:", track_path, "; now have", len(bad_tracks), "bad tracks")
                    pickle.dump(bad_tracks, open(f"{BASE_DIR}/bad_tracks.pkl", "wb"))
                if err_no != 0:
                    return result
                '''
                if err_no == 2:
                    #if adjacent_path is not None:
                    #    z = self.zs[adjacent_path[0], adjacent_path[1]]
                    #    print(f"Env. failure: Ride placement ({self.cur_park_filename}): too high for supports; actual z:", self.zs[ride_pos[0], ride_pos[1]], "and placed:", z, "diff: ", self.zs[y, x] - z)
                    #elif z is not None:
                    #    print(f"Env. failure: Ride placement ({self.cur_park_filename}): too high for supports: z coords for ride positions:", [self.zs[ry, rx] for ry, rx in ride_positions], "diff:", [self.zs[ry, rx] - z for ry, rx in ride_positions])
                    #else:
                    #    print(f"Env. failure: Ride placement ({self.cur_park_filename}): too high for supports at position y", y+self.map_dy, x+self.map_dx, "with z:", self.zs[ride_pos[0], ride_pos[1]])
                    # too high for supports
                    return -1
                elif err_no == 4:
                    # not enough money
                    if verbose:
                        print(f"Env. failure: Ride placement ({self.cur_park_filename}): Not enough money: {result}")
                    #price = self.ride_prices[ride_data.game_ride_type]
                    #if ride_data.name in TRACKED_RIDE_TYPES:
                    #    price = min(price.values())
                    #assert type(price) in [int, float], f"Price is not a number: {price} ({ride_data.name})"
                    #affordable = (self.values['cash_and_loan']/10) >= price
                    #print(f"{ride_data.name}: Affordable: {affordable}, price: {price}, cash_and_loan: {self.values['cash_and_loan']}")

                    return -2
                elif err_no != 0:
                    print(f'Env. failure: Ride placement ({self.cur_park_filename}): error {result} when placing on y+{self.map_dy}:{y+self.map_dy}, x+{self.map_dx}:{x+self.map_dx}') #; rct proc output:\n{self.bridge.get_output()}')
                    return -1
                '''
                ride_index = result['ride_index']
                self.construction.commit_ride(placement, ride_index)

                if not self.free_park_entry:
                    # park has an entrance fee instead, must set to sum of all prices.
                    assert False, f"Unexpected: ride placement with non-free park entry fee ({self.cur_park_filename})"

            assert queue_positions is not None, "queue_positions must not be None for rides"
            assert exit_queue_positions is not None, "exit_queue_positions must not be None for rides"
            assert len(ride_positions) > 0, "ride_positions must not be empty for rides"
            all_positions = [entrance, exit_pos, *queue_positions, *exit_queue_positions, *ride_positions]
            assert ride_index is not None
            ride = Ride(entrance, exit_pos, ride_types_index, price_multiplier, positions=ride_positions, entrance_dir=entrance_dir, exit_dir=exit_dir, track_dir=track_dir, ride_pos=ride_pos, all_positions=all_positions, ride_index=ride_index, track_path=track_path, built_day=self.cur_day)
            self.ride_list.append(ride)
            self.__register_ride(ride)

        if apply_in_game:
            self.total_num_rides += 1

        if len(queue_positions) > 0 or len(exit_queue_positions) > 0:
            for qy, qx, qz in queue_positions:
                if self.__apply_action_build_path(qy, qx, z=qz, queue=True) == -1:
                    raise RuntimeError(f"Preflighted queue placement failed at {(qy, qx, qz)}")

            for qy, qx, qz in exit_queue_positions:
                if self.__apply_action_build_path(qy, qx, z=qz, queue=False) == -1:
                    raise RuntimeError(f"Preflighted path placement failed at {(qy, qx, qz)}")

        self.__refresh_ride_occupancy()

        return result

    def __apply_action_replace_ride(self, action):
        assert 'types_for_replacement' in action, "Expected types_for_replacement in action dict."
        action_idx = action['types_for_replacement']
        type_to_remove = action_idx // len(self.ride_types)  
        type_to_build = action_idx % len(self.ride_types)
        assert 0 <= type_to_remove < len(self.ride_types), f"Invalid ride type: {type_to_remove}"
        assert 0 <= type_to_build < len(self.ride_types), f"Invalid ride type: {type_to_build}"

        rides_of_type = [(i, r) for i, r in enumerate(self.ride_list) if r.ride_types_index == type_to_remove] # and r in self.original_ride_list]
        assert len(rides_of_type) > 0, f"No rides of type {type_to_remove} to delete"
        r_i, ride_to_remove = rides_of_type[0]
        result = self.__apply_action_remove_ride(r_i)
        if result['err_no'] == 0:
            y, x = ride_to_remove.entrance_pos[0], ride_to_remove.entrance_pos[1]

            result = self.__place_ride(
                type_to_build,
                y, x,
                price_multiplier=1, # use default price
                apply_in_game=True,
                exit_pos=ride_to_remove.exit_pos,
                ride_positions=ride_to_remove.positions,
                z=ride_to_remove.entrance_pos[2],
                entrance_dir=ride_to_remove.entrance_dir,
                exit_dir=ride_to_remove.exit_dir,
                queue_line_length=None,
                track_dir=ride_to_remove.track_dir,
                marketing=0,
            )

            if result['err_no'] == 0:
                self.action_nums_taken.append(type_to_build)
                self.ride_type_counts[type_to_build] += 1
        return result

    def __apply_action_change_price(self, action):
        assert 'price' in action, "Expected price in action dict"
        ride = self.__resolve_action_ride(action)
        
        assert 0 <= action['price'] < len(PRICE_BINS), f"Invalid price value: {action['price']}"
        price_multiplier = PRICE_BINS[action['price']]

        ride_data = self.ride_types[ride.ride_types_index]
        assert ride.ride_index is not None

        default_price = ride_data.default_price * 10
        new_price = price_multiplier * default_price

        result = self.bridge.send_action("modify_ride_price", ride_index=ride.ride_index, price=new_price)
        result = json.loads(result)
        err_no = result['err_no']
        if err_no != 0:
            print("Error when changing price for ride", ride.ride_index, "of type", ride.ride_types_index, ":", result)
        else:
            ride.price = price_multiplier
            self.ride_type_prices_changed[ride.ride_types_index] = True
            ride.price_change_pending = True
        
        return result

    def __apply_action_build_path(self, y, x, z=None, queue=False, apply_in_game=True, is_sloped=False):
        assert y >= 0 and x >= 0, f"y, x: {y, x}"
        assert y < self.matrix.shape[0] and x < self.matrix.shape[1], f"y, x: {y, x} vs map_size: {self.matrix.shape}"

        if self.rides[y, x] > 0:
            print(f"Tried to place a path on {x+self.map_dx, y+self.map_dy}, but there was a ride there.")
            #assert False
            return
        if self.paths[y, x] == 1:
            return
        
        if apply_in_game:
            #self.bridge.send_action('unpause')
            result = self.bridge.send_action("place_path",
                x=x+self.map_dx,
                y=y+self.map_dy,
                z=round(z*1000) if z is not None else 0,
                queue=int(queue)
            )
            #self.bridge.send_action('pause')
            if result == b'2':
                # too high for supports
                #if z is not None:
                #    print(f"Path placement ({self.cur_park_filename}): too high for supports; actual z:", self.zs[y, x], "and placed:", z, "diff: ", round(self.zs[y, x] - z, 2), "at position", y+self.map_dy, x+self.map_dx)
                #else:
                #    print(f"Path placement ({self.cur_park_filename}): too high for supports; z:", z, "at position", y+self.map_dy, x+self.map_dx)
                return -1
            elif result != b'0':
                print(f'Warning: path placement error {result} when placing path on y+{self.map_dy}:{y+self.map_dy}, x+{self.map_dx}:{x+self.map_dx}')
                return -1
            self.construction.commit_path(x+self.map_dx, y+self.map_dy, round(z*1000), queue)

        if queue:
            self.queues[y, x] = 1
        else:
            self.paths[y, x] = 1
        if is_sloped:
            self.sloped_paths[y, x] = 1
        self.path_positions.append((y, x))
        self.z_for_path_positions[y, x] = z
        self.__mark_path_topology_dirty()
    
    def __ban_rides_without_shared_footprint(self, ride_types_index):
        ride_data = self.ride_types[ride_types_index]
        # Tracked designs do not share the rectangular footprint in their size label.
        if ride_data.name in TRACKED_RIDE_TYPES or ride_data.size not in SORTED_SIZES:
            return

        height, width = map(int, ride_data.size.split('x'))
        if ride_data.size == '7x1':
            height = 5
        free = self.owned_map.astype(bool) & ~self.paths.astype(bool) & ~self.queues.astype(bool) & (self.rides == 0)
        summed = np.pad(free.astype(np.int64), ((1, 0), (1, 0))).cumsum(axis=0).cumsum(axis=1)
        for h, w in {(height, width), (width, height)}:
            if h > free.shape[0] or w > free.shape[1]:
                continue
            counts = summed[h:, w:] - summed[:-h, w:] - summed[h:, :-w] + summed[:-h, :-w]
            if np.any(counts == h * w):
                return

        for index, other_ride in enumerate(self.ride_types):
            if other_ride.size == ride_data.size and other_ride.name not in TRACKED_RIDE_TYPES:
                self.ride_types_impossible_to_build.add(index)

    def _apply_action_build_ride(self, ride_types_index, y, x, z=None, price_multiplier=1, apply_in_game=True, exit_pos=None, ride_positions=None, entrance_dir=None, exit_dir=None, queue_line_length=3, track_dir=None, entry_name="default", marketing=0, ride_index=None, tracked_ride_selection='min_price', valid_positions=None, eligible_rides=None):
        assert y >= 0 and x >= 0, f"y, x: {y, x}"
        assert y < self.matrix.shape[0] and x < self.matrix.shape[1], f"y, x: {y, x} vs map_size: {self.matrix.shape}"
        if apply_in_game:
            self._record_affordability('build_attempts', ride_types_index)
        cache_failure = (self._failed_builds is not None and type(self) is RCTEnv
                         and apply_in_game and tracked_ride_selection == 'min_price'
                         and valid_positions is None and eligible_rides is None and z is None and ride_positions is None
                         and exit_pos is None and entrance_dir is None and exit_dir is None
                         and track_dir is None and entry_name == 'default' and marketing == 0)
        if cache_failure:
            ride_data = self.ride_types[ride_types_index]
            # Selecting a different entry or using a subclass planner can make
            # another search succeed; a single failed sample proves nothing.
            cache_failure = (ride_data.category != 'shop'
                             and len(self.available_rides_by_type[ride_data.game_ride_type]) == 1)
        if apply_in_game:
            self._record_affordability('search_cache_eligible' if cache_failure else 'search_cache_ineligible')
        if cache_failure:
            budget = self.values['cash_and_loan']
            if self._construction_budget is not None:
                budget = min(budget, self._construction_budget)
            entries = [entry for entry in self._failed_build_entries(ride_types_index, queue_line_length)
                       if entry['required'][y, x]]
            if any(entry['geometry_failed'] for entry in entries):
                self._record_affordability('search_cache_geometry_hits')
                self._record_affordability('build_other_failures', ride_types_index)
                return {'err_no': -1, 'err_msg': 'No placement within previously exhausted geometry search',
                        'geometry_failure': True}
            failed_budget = max((entry['budget'] for entry in entries if entry['budget'] is not None), default=None)
            if failed_budget is not None and budget <= failed_budget:
                self._record_affordability('search_cache_hits')
                self._record_affordability('build_rejections', ride_types_index)
                return {'err_no': 4, 'err_msg': 'No placement within previously exhausted construction budget'}
            if failed_budget is not None and budget > failed_budget:
                self._record_affordability('search_cache_budget_retries')
            construction_state = (self.construction.cache_token(), self._mask_build_z)
        searched_positions = [(y, x)] if cache_failure else None
        self._build_search_native_attempted = False
        # Reuse local clearance answers only while this build searches the
        # unchanged layout. Topology changes invalidate them immediately.
        self._ride_clearance_cache = {}
        self._track_placement_searches = {}
        try:
            result = self.__place_ride(ride_types_index, y, x, price_multiplier, apply_in_game, exit_pos, ride_positions, z, entrance_dir, exit_dir, queue_line_length, track_dir, entry_name, marketing=marketing, ride_index=ride_index, verbose=False, tracked_ride_selection=tracked_ride_selection, eligible_rides=eligible_rides)

            affordability_failure = result if result['err_no'] == 4 else None
            geometry_failure = result['err_no'] == -1 and result.get('geometry_failure', False)
            search_exhausted = (result['err_no'] == 4 or geometry_failure) and result.get('search_exhausted', True)
            if result['err_no'] != 0:
                valid_actions = (self.orig_valid_positions if valid_positions is None else valid_positions).copy()
                valid_actions[y, x] = False
                coords = np.column_stack(np.where(valid_actions))
                alive = np.ones(len(coords), dtype=bool)
                while result['err_no'] != 0 and alive.any():
                    idxs = np.flatnonzero(alive)
                    sub = coords[idxs]
                    krel = np.argmin((sub[:,0]-y)**2 + (sub[:,1]-x)**2)
                    kabs = idxs[krel]
                    y, x = int(coords[kabs, 0]), int(coords[kabs, 1])
                    alive[kabs] = False
                    if searched_positions is not None:
                        searched_positions.append((y, x))
                    result = self.__place_ride(ride_types_index, y, x, price_multiplier, apply_in_game, exit_pos, ride_positions, z, entrance_dir, exit_dir, queue_line_length, track_dir, entry_name, marketing=marketing, ride_index=ride_index, verbose=False, tracked_ride_selection=tracked_ride_selection, eligible_rides=eligible_rides)
                    search_exhausted = (search_exhausted and result.get('search_exhausted', True)
                        and (result['err_no'] == 4 or (result['err_no'] == -1 and result.get('geometry_failure', False))))
                    geometry_failure = geometry_failure and result['err_no'] == -1 and result.get('geometry_failure', False)
                    if result['err_no'] == 4:
                        affordability_failure = result
                # A layout that could be built with more money must not be permanently
                # disabled just because a later candidate failed its geometry checks.
                if result['err_no'] != 0 and affordability_failure is not None:
                    result = affordability_failure
        finally:
            self._ride_clearance_cache = None
            self._track_placement_searches = None

        if (cache_failure and search_exhausted and not self._build_search_native_attempted
                and construction_state == (self.construction.cache_token(), self._mask_build_z)):
            self._remember_failed_build(ride_types_index, queue_line_length, searched_positions,
                                        budget, geometry=geometry_failure)
        elif cache_failure and search_exhausted:
            self._record_affordability('search_cache_skipped_native' if self._build_search_native_attempted
                                       else 'search_cache_skipped_state_change')

        if apply_in_game:
            outcome = ('build_successes' if result['err_no'] == 0 else
                       'build_rejections' if result['err_no'] == 4 else 'build_other_failures')
            self._record_affordability(outcome, ride_types_index)

        if result['err_no'] not in [0, 4]:
            self.__ban_rides_without_shared_footprint(ride_types_index)
            return result # {'err_no': result['err_no'], 'err_msg': result['err_msg'] + " You cannot build this ride type for the remainder of this game."} # couldn't find any place.
        
        if result['err_no'] == 4:
            result['err_msg'] = result['err_msg'].replace("Not enough cash", f"Not enough cash to build {prettify_ride_name(self.ride_types[ride_types_index].name)}")

        if result['err_no'] == 0:
            self.__mark_path_topology_dirty()
        #print("Placed ride at", y, x, "with result", result)
        return result # either 0 (success) or -2 (no cash)

    def __apply_action_build(self, action):
        assert action['mode'] == MODES['build'], f"Unknown action mode: {action['mode']}"
        assert 'position' in action, "Expected position in action dict"
        assert 'type' in action, "Expected type in action dict"

        yx, ride_type = action['position'], action['type']
        assert 0 <= ride_type < len(self.ride_types), f"Invalid ride type: {ride_type}"
        assert self.valid_rides[ride_type], f"Invalid ride type: {ride_type}"
        assert self.valid_build_positions[yx], f"Invalid build position: {yx}"
        A, B = int(self.size_y), int(self.size_x)  # Full-res (target) size
        min_h, min_w = int(self.minimal_map_size[0]), int(self.minimal_map_size[1]) # Minimal grid size (source of the index)
        y_min, x_min = divmod(int(yx), min_w) # Decode yx on the **minimal** grid (use minimal width!)
        if not self.valid_positions_for_type[ride_type, yx]:
            # Legacy policies and external actions may use the shared mask.
            # Resolve category mismatches to the nearest cell for this type.
            positions = np.flatnonzero(self.valid_positions_for_type[ride_type])
            assert len(positions) > 0, f"No valid positions for ride type {ride_type}"
            ys, xs = np.divmod(positions, min_w)
            nearest = np.argmin((ys - y_min)**2 + (xs - x_min)**2)
            y_min, x_min = int(ys[nearest]), int(xs[nearest])

        # Scale to full resolution (map 0..min_h-1 -> 0..A-1, 0..min_w-1 -> 0..B-1)
        y_f = 0.0 if min_h <= 1 else y_min * (A - 1) / (min_h - 1)
        x_f = 0.0 if min_w <= 1 else x_min * (B - 1) / (min_w - 1)

        # Round to nearest int and clamp for safety
        y = max(0, min(int(round(y_f)), A - 1))
        x = max(0, min(int(round(x_f)), B - 1))

        valid_positions = None
        if self.ride_types[ride_type].category == 'shop':
            valid_positions = self.orig_valid_shop_positions
            # Use the same bin boundaries as downsampling. Its representative
            # tile can be occupied even though a shop fits elsewhere in the bin.
            r_edges = np.linspace(0, A, min_h + 1, dtype=int)
            c_edges = np.linspace(0, B, min_w + 1, dtype=int)
            y0, y1 = r_edges[y_min:y_min + 2]
            x0, x1 = c_edges[x_min:x_min + 2]
            coords = np.argwhere(valid_positions[y0:y1, x0:x1]) + (y0, x0)
            assert len(coords) > 0, "Selected shop position has no path-adjacent tile"
            nearest = np.argmin((coords[:, 0] - y)**2 + (coords[:, 1] - x)**2)
            y, x = map(int, coords[nearest])

        assert 'price' in action, "Expected price in action dict"
        assert 0 <= action['price'] < len(PRICE_BINS), f"Invalid price value: {action['price']}"
        price_multiplier = PRICE_BINS[action['price']]

        assert 'queue_line_length' in action, "Expected queue line length"
        assert 0 <= action['queue_line_length'] < len(QUEUE_LINE_LENGTH_BINS), f"Invalid queue line length value: {action['queue_line_length']}"
        assert self.valid_queue_lengths[ride_type, action['queue_line_length']], "Unaffordable queue length for selected ride"
        queue_line_length = QUEUE_LINE_LENGTH_BINS[action['queue_line_length']]

        result = self._apply_action_build_ride(ride_type, y, x, price_multiplier=price_multiplier, queue_line_length=queue_line_length, valid_positions=valid_positions)
        if result['err_no'] == 0: # definitely build action
            self.action_nums_taken.append(ride_type)
            self.ride_type_counts[ride_type] += 1
            self.build_pace_step_success = True
        return result

    def _apply_action(self, action):
        baseline_context = self._take_baseline_context(action)
        self.build_pace_step_success = False
        self.marketing_pace_step_success = False
        self.last_action = action
        self.actions_taken.append((self.cur_day, action))

        rides_sorted = self._get_sorted_rides_for_slots()
        marketing_parameters = {}
        if int(action['marketing_action']) == MODE_ACTIONS['apply']:
            campaign_type = int(action['marketing_campaign_type'])
            marketing_parameters['campaign_type'] = campaign_type
            if campaign_type != PARK_ADVERTISING:
                marketing_slot = int(action['marketing_ride_slot'])
                assert 0 <= marketing_slot < len(rides_sorted), f"Invalid marketing ride slot: {marketing_slot}"
                marketing_parameters['ride'] = rides_sorted[marketing_slot]
        price_change_parameters = {'price': int(action['price_change_price'])}
        if int(action['price_change_action']) == MODE_ACTIONS['apply']:
            price_change_slot = int(action['price_change_ride_slot'])
            assert 0 <= price_change_slot < len(rides_sorted), f"Invalid price-change ride slot: {price_change_slot}"
            price_change_parameters['ride'] = rides_sorted[price_change_slot]

        action_methods = [
            ('build', self.__apply_action_build, {'position': int(action['position']), 'price': int(action['price']), 'queue_line_length': int(action['queue_line_length']), 'type': int(action['type'])}),
            ('marketing', self.__apply_action_marketing, marketing_parameters),
            ('price_change', self.__apply_action_change_price, price_change_parameters),
            ('hire', self.__apply_action_hire, {'employee_type': int(action['hire_employee_type'])}),
            ('fire', self.__apply_action_fire, {'employee_type': int(action['fire_employee_type'])}),
        ]
        if baseline_context is not None and not baseline_context['build_first']:
            action_methods[0], action_methods[1] = action_methods[1], action_methods[0]
        self.bridge.send_action("take_max_loan")
        self.last_parallel_action_results = {}
        reserved_marketing = 0.0
        if baseline_context is None and int(action['marketing_action']) == MODE_ACTIONS['apply']:
            campaign_type = int(action['marketing_campaign_type'])
            if self.valid_marketing_campaigns[campaign_type]:
                reserved_marketing = float(MARKETING_CAMPAIGN_COSTS[campaign_type])
        previous_values = self.values if baseline_context is not None else None
        try:
            for mode_name, method, parameters in action_methods:
                if baseline_context is not None and mode_name == action_methods[1][0]:
                    parameters = self._refresh_baseline_action(action, mode_name, baseline_context)
                action_key = f"{mode_name}_action"
                if int(action[action_key]) == MODE_ACTIONS['no-op']:
                    continue
                mode_action = {'mode': MODES[mode_name], **parameters}
                if mode_name == 'build':
                    self._construction_budget = max(0.0, self.values['cash_and_loan'] - reserved_marketing)
                    try:
                        self.last_parallel_action_results[mode_name] = method(mode_action)
                    finally:
                        self._construction_budget = None
                else:
                    self.last_parallel_action_results[mode_name] = method(mode_action)
        finally:
            # Keep the preceding week's values intact for reward/stat deltas.
            if previous_values is not None:
                self.values = previous_values
        self.bridge.send_action("pay_back_max_loan")

        failed_results = [result for result in self.last_parallel_action_results.values() if result['err_no'] != 0]
        self.last_staff_action_result = next((self.last_parallel_action_results[mode_name] for mode_name in ('hire', 'fire') if mode_name in self.last_parallel_action_results and self.last_parallel_action_results[mode_name]['err_no'] != 0), {'err_no': 0})
        return failed_results[0] if failed_results else {'err_no': 0}

    ## OBSERVATION SPACE

    @staticmethod
    def ride_type_evenness_from_counts(counts):
        counts = np.asarray(counts, dtype=np.float64)
        num_types = counts.shape[0]
        total = float(counts.sum())
        if num_types <= 1 or total == 0.0:
            return 0.0
        probabilities = counts / total
        entropy = -np.sum(probabilities * np.log(probabilities + 1e-12))
        return round(float(entropy / np.log(num_types)), 4)

    @staticmethod
    def predicted_evenness_improvement_target(counts, feasible_types, target_evenness):
        counts = np.asarray(counts, dtype=np.float64)
        feasible_types = np.asarray(feasible_types, dtype=bool)
        if counts.ndim != 1 or feasible_types.shape != counts.shape:
            raise ValueError("Ride-type counts and feasibility mask must have matching one-dimensional shapes")
        target_evenness = float(target_evenness)
        current_evenness = RCTEnv.ride_type_evenness_from_counts(counts)
        current_error = abs(current_evenness - target_evenness)
        improvements = np.zeros(counts.shape, dtype=np.float64)
        for ride_type in np.flatnonzero(feasible_types):
            predicted_counts = counts.copy()
            predicted_counts[ride_type] += 1.0
            predicted_evenness = RCTEnv.ride_type_evenness_from_counts(predicted_counts)
            predicted_error = abs(predicted_evenness - target_evenness)
            improvements[ride_type] = max(current_error - predicted_error, 0.0)
        total_improvement = float(improvements.sum())
        if total_improvement > 0.0:
            improvements /= total_improvement
        return improvements.astype(np.float32)

    def _get_usable_path_distance(self):
        vals = self.z_for_path_positions[self.z_for_path_positions > 0]
        if vals.size == 0:
            return np.ones(self.paths.shape, dtype=np.float32)
        uniques, counts = np.unique(np.round(vals, 3), return_counts=True)
        z = float(uniques[counts.argmax()])
        usable_paths = (
            self.paths.astype(bool) & ~self.queues.astype(bool)
            & ~self.sloped_paths.astype(bool) & self.__construction_ownership(z)
            & (np.abs(self.z_for_path_positions - z) <= 5e-4)
        )
        if not np.any(usable_paths):
            return np.ones(self.paths.shape, dtype=np.float32)
        distance = distance_transform_edt(~usable_paths)
        return np.minimum(distance / USABLE_PATH_DISTANCE_SCALE, 1.0).astype(np.float32)

    def _get_matrix(self):
        if self.use_usable_path_distance_channel:
            channel, _ = self.grid_channel_names_to_indices['distance_to_usable_path']
            self.matrix[:, :, channel] = self._get_usable_path_distance()
        matrix = self.matrix

        if self.matrix.shape[0] > self.minimal_map_size[0] or self.matrix.shape[1] > self.minimal_map_size[1]:
            # downsample the current matrix to the minimal map size
            matrix = resize_bilinear_np_keep_last(matrix, self.minimal_map_size[0], self.minimal_map_size[1])
        
        return matrix

    def _get_len_type_params(self):
        return 13 + len(TYPE_PARAM_STAT_TYPES) + len(RIDE_STAT_KNOWN_TYPES) + len(QUEUE_LINE_LENGTH_BINS)

    def _record_observation_clip(self, feature_name, value, minimum, maximum):
        if not self.training:
            return
        if feature_name not in self._observation_clip_diagnostics:
            self._observation_clip_diagnostics[feature_name] = {'count': 0, 'clipped': 0}
        diagnostics = self._observation_clip_diagnostics[feature_name]
        diagnostics['count'] += 1
        diagnostics['clipped'] += int(value < minimum or value > maximum)

    def _record_observation_asinh(self, feature_name, raw_value, scale, normalized_value):
        if not self.training:
            return
        if isinstance(raw_value, np.ndarray) and raw_value.size == 0:
            return
        if feature_name not in self._observation_asinh_diagnostics:
            self._observation_asinh_diagnostics[feature_name] = {
                'scale': float(scale),
                'count': 0,
                'raw_sum': 0.0,
                'raw_abs_sum': 0.0,
                'raw_sq_sum': 0.0,
                'raw_min': math.inf,
                'raw_max': -math.inf,
                'normalized_abs_sum': 0.0,
                'normalized_sq_sum': 0.0,
                'normalized_abs_max': 0.0,
                'tail_counts': {threshold: 0 for threshold in OBSERVATION_ASINH_ABS_THRESHOLDS},
            }
        diagnostics = self._observation_asinh_diagnostics[feature_name]
        assert diagnostics['scale'] == float(scale)
        if isinstance(raw_value, np.ndarray):
            raw_values = raw_value.astype(np.float64, copy=False)
            normalized_values = np.asarray(normalized_value, dtype=np.float64)
            assert raw_values.shape == normalized_values.shape
            normalized_abs = np.abs(normalized_values)
            diagnostics['count'] += raw_values.size
            diagnostics['raw_sum'] += float(raw_values.sum())
            diagnostics['raw_abs_sum'] += float(np.abs(raw_values).sum())
            diagnostics['raw_sq_sum'] += float(np.square(raw_values).sum())
            diagnostics['raw_min'] = min(diagnostics['raw_min'], float(raw_values.min()))
            diagnostics['raw_max'] = max(diagnostics['raw_max'], float(raw_values.max()))
            diagnostics['normalized_abs_sum'] += float(normalized_abs.sum())
            diagnostics['normalized_sq_sum'] += float(np.square(normalized_values).sum())
            diagnostics['normalized_abs_max'] = max(diagnostics['normalized_abs_max'], float(normalized_abs.max()))
            for threshold in OBSERVATION_ASINH_ABS_THRESHOLDS:
                diagnostics['tail_counts'][threshold] += int(np.count_nonzero(normalized_abs >= threshold))
            return
        raw_value = float(raw_value)
        normalized_value = float(normalized_value)
        raw_abs = abs(raw_value)
        normalized_abs = abs(normalized_value)
        diagnostics['count'] += 1
        diagnostics['raw_sum'] += raw_value
        diagnostics['raw_abs_sum'] += raw_abs
        diagnostics['raw_sq_sum'] += raw_value * raw_value
        diagnostics['raw_min'] = min(diagnostics['raw_min'], raw_value)
        diagnostics['raw_max'] = max(diagnostics['raw_max'], raw_value)
        diagnostics['normalized_abs_sum'] += normalized_abs
        diagnostics['normalized_sq_sum'] += normalized_value * normalized_value
        diagnostics['normalized_abs_max'] = max(diagnostics['normalized_abs_max'], normalized_abs)
        for threshold in OBSERVATION_ASINH_ABS_THRESHOLDS:
            diagnostics['tail_counts'][threshold] += int(normalized_abs >= threshold)

    def drain_observation_diagnostics(self):
        diagnostics = {
            'clipping': self._observation_clip_diagnostics,
            'asinh': self._observation_asinh_diagnostics,
        }
        self._observation_clip_diagnostics = {}
        self._observation_asinh_diagnostics = {}
        return diagnostics

    def _clip_observation_value(self, feature_name, value, minimum, maximum):
        value = float(value)
        if feature_name is not None:
            self._record_observation_clip(feature_name, value, minimum, maximum)
        return max(minimum, min(maximum, value))

    def _normalize_price_modifier(self, value, diagnostic_name=None):
        minimum, maximum = min(PRICE_BINS), max(PRICE_BINS)
        return (float(value) - minimum) / (maximum - minimum)

    def _normalize_ride_stat(self, stat_name, value, diagnostic_name=None, scale_override=None):
        value = float(value)
        if stat_name == "price":
            return self._normalize_price_modifier(value, diagnostic_name)
        if stat_name.startswith("breakdown_"):
            return self._clip_observation_value(diagnostic_name, value, 0.0, 1.0)
        if stat_name in UNBOUNDED_LINEAR_RIDE_STAT_SCALES:
            return value / UNBOUNDED_LINEAR_RIDE_STAT_SCALES[stat_name]
        if stat_name in SELECTIVE_LINEAR_RIDE_STAT_RANGES:
            minimum, maximum = SELECTIVE_LINEAR_RIDE_STAT_RANGES[stat_name]
            bounded = self._clip_observation_value(diagnostic_name, value, minimum, maximum)
            return (bounded - minimum) / (maximum - minimum)

        scale = float(scale_override if scale_override is not None else RIDE_STAT_SCALES[stat_name])
        normalized = math.asinh(value / scale)
        if diagnostic_name is not None:
            self._record_observation_asinh(diagnostic_name, value, scale, normalized)
        return normalized

    def _get_type_param(self):
        def safe_mean(arr):
            return np.mean(arr) if len(arr) > 0 else 0.0

        type_params = np.zeros((len(self.ride_types), self._get_len_type_params()), dtype=np.float32)

        total_ride_quantities = max(1, np.sum(self.ride_quantities))
        for i, ride_data in enumerate(self.ride_types):
            type_params[i, 0] = ride_data.category == 'gentle'
            type_params[i, 1] = ride_data.category == 'thrill'
            type_params[i, 2] = ride_data.category == 'shop'
            type_params[i, 3] = ride_data.category == 'rollercoaster'
            type_params[i, 4] = ride_data.name == "RIDE_TYPE_FOOD_STALL"
            type_params[i, 5] = ride_data.name == "RIDE_TYPE_DRINK_STALL"
            type_params[i, 6] = ride_data.name == "RIDE_TYPE_SHOP"

            type_params[i, 7] = self.ride_type_researched[i]
            type_params[i, 8] = self.ride_quantities[i] / total_ride_quantities
            type_params[i, 9] = self.valid_rides[i]

            for s, stat_type in enumerate(TYPE_PARAM_STAT_TYPES):
                mean = safe_mean(self.ride_stats[i][stat_type])
                type_params[i, 10 + s] = self._normalize_ride_stat(stat_type, mean, f'type_param_{stat_type}')

            known_state_start = 10 + len(TYPE_PARAM_STAT_TYPES)
            for s, stat_type in enumerate(RIDE_STAT_KNOWN_TYPES):
                type_params[i, known_state_start + s] = float(len(self.ride_stats[i][stat_type]) > 0)

            extra_state_start = known_state_start + len(RIDE_STAT_KNOWN_TYPES)
            price_modifiers = self.ride_stats[i]['price']
            mean_price_modifier = safe_mean(price_modifiers)
            type_params[i, extra_state_start] = (
                self._normalize_price_modifier(
                    mean_price_modifier,
                    'type_param_price' if len(price_modifiers) > 0 else None,
                )
            )
            type_params[i, extra_state_start + 1] = self.active_marketing_campaign_for_ride_type[i]
            type_params[i, extra_state_start + 2] = self.active_free_ride_campaign_for_ride_type[i]

        assert not np.any(np.isnan(type_params)), "NaN in type_param: " + str(type_params)

        return type_params

    def _get_len_ride_params(self):
        return 11 + len(TYPE_PARAM_STAT_TYPES) + len(THOUGHT_TYPES) + len(RIDE_STAT_KNOWN_TYPES)

    def _get_ride_slot_mask(self, rides_sorted=None):
        if rides_sorted is None:
            rides_sorted = self._get_sorted_rides_for_slots()
        ride_mask = np.zeros((MAX_RIDE_SLOTS,), dtype=bool)
        ride_mask[:len(rides_sorted)] = True
        return ride_mask

    def _get_ride_table(self, rides_sorted=None):
        ride_table = np.zeros((MAX_RIDE_SLOTS, self._get_len_ride_params()), dtype=np.float32)
        if rides_sorted is None:
            rides_sorted = self._get_sorted_rides_for_slots()
        ride_mask = self._get_ride_slot_mask(rides_sorted)

        max_h = max(1, self.matrix.shape[0] - 1)
        max_w = max(1, self.matrix.shape[1] - 1)
        for i, ride in enumerate(rides_sorted):
            row = ride_table[i]

            ride_type = int(ride.ride_types_index)
            ride_data = self.ride_types[ride_type]

            y, x, z = ride.entrance_pos

            # base features
            row[0]  = float(y) / max_h
            row[1]  = float(x) / max_w
            row[2] = normalize_ride_entrance_z(z)
            row[3]  = float(ride_data.category == 'gentle')
            row[4]  = float(ride_data.category == 'thrill')
            row[5]  = float(ride_data.category == 'shop')
            row[6]  = float(ride_data.category == 'rollercoaster')
            row[7] = self._normalize_price_modifier(ride.price, 'ride_table_price')
            row[8] = math.asinh(float(ride.num_marketing_campaigns) / MARKETING_CAMPAIGNS_SCALE)
            row[9] = float(ride.marketing_pct)
            row[-1] = float(ride.free_ride_marketing_pct)
            ind = 9

            # per-ride stats, normalized the same way as elsewhere
            stats = self.ride_stats_by_id[ride.id]
            for stat_name in TYPE_PARAM_STAT_TYPES:
                if stat_name == 'price':
                    stat_value = float(ride.price)
                else:
                    stat_value = float(stats.get(stat_name, 0))
                ind += 1
                row[ind] = self._normalize_ride_stat(stat_name, stat_value, f'ride_table_{stat_name}')
            
            for thought_name in THOUGHT_TYPES:
                ind += 1
                row[ind] = self.ride_thoughts_by_id[ride.id][thought_name]

            for stat_name in RIDE_STAT_KNOWN_TYPES:
                ind += 1
                row[ind] = float(stat_name in stats)

        assert not np.any(np.isnan(ride_table)), "NaN in ride_table"
        return ride_table, ride_mask

    def _get_ride_slot_type(self, rides_sorted=None):
        ride_slot_type = np.zeros((MAX_RIDE_SLOTS,), dtype=np.int32)
        if rides_sorted is None:
            rides_sorted = self._get_sorted_rides_for_slots()
        for i, ride in enumerate(rides_sorted):
            ride_slot_type[i] = int(ride.ride_types_index)
        return ride_slot_type

    def _get_coeffs_vec(self):
        high_active = [0] * len(self.targets_in_state)
        low_active = [0] * len(self.targets_in_state)
        for mode in get_config_targets(self.config_combo_name):
            if mode == "base":
                continue
            target_index = TARGET_INDICES[get_constraint_targets(mode)]
            target = self.targets_in_state[target_index]
            assert target.active
            if mode.startswith("high_"):
                high_active[target_index] = 1
            else:
                assert mode.startswith("low_")
                low_active[target_index] = 1

        coeff_values = high_active + low_active
        coeffs_vec = np.array(coeff_values + list(self.objective_type_mapped), dtype=np.float32)
        return coeffs_vec

    def _get_len_coeffs(self):
        return COEFF_TARGET_BLOCK_COUNT * len(self.targets_in_state) + len(OBJECTIVE_MAPPING)

    def __validate_observation(self, observation):
        def _minmax(a):
            # For Box.low/high which may be scalars or arrays
            try:
                return float(np.min(a)), float(np.max(a))
            except Exception:
                return float(a), float(a)

        try:
            issues = []
            spaces = self.observation_space.spaces

            # --- Key sanity ---
            expected_keys = set(spaces.keys())
            got_keys = set(observation.keys())
            missing = expected_keys - got_keys
            extra = got_keys - expected_keys
            if missing:
                raise ValueError(f"Missing observation keys: {sorted(missing)}")
            if extra:
                issues.append(f"Unexpected observation keys present: {sorted(extra)}")

            # --- matrix ---
            mat = observation["matrix"]
            mat_space = spaces["matrix"]
            if mat.shape != mat_space.shape:
                raise ValueError(f"matrix shape mismatch: {mat.shape} vs {mat_space.shape}")
            if mat.dtype != mat_space.dtype:
                raise ValueError(f"matrix dtype mismatch: {mat.dtype} vs {mat_space.dtype}")
            if not np.all(np.isfinite(mat)):
                bad = np.argwhere(~np.isfinite(mat))
                shown = bad[:10]
                for i, j, k in shown:
                    issues.append(f"matrix[{i},{j},{k}] is non-finite ({mat[i,j,k]})")
                if bad.shape[0] > 10:
                    issues.append(f"matrix has {bad.shape[0]-10} more non-finite entries")
            lo_m, hi_m = mat_space.low, mat_space.high
            oob = (mat < lo_m) | (mat > hi_m)
            if np.any(oob):
                lo_v, hi_v = _minmax(lo_m), _minmax(hi_m)
                idxs = np.argwhere(oob)
                for i, j, k in idxs[:10]:
                    issues.append(f"matrix[{i},{j},{k}]={mat[i,j,k]} out of [{lo_v[0]},{hi_v[1]}]")
                if idxs.shape[0] > 10:
                    issues.append(f"matrix has {idxs.shape[0]-10} more out-of-bounds entries")

            # --- flat ---
            flat = observation["flat"]
            flat_space = spaces["flat"]
            if flat.shape != flat_space.shape:
                raise ValueError(f"flat shape mismatch: {flat.shape} vs {flat_space.shape}")
            if flat.dtype != flat_space.dtype:
                raise ValueError(f"flat dtype mismatch: {flat.dtype} vs {flat_space.dtype}")
            if not np.all(np.isfinite(flat)):
                bad = np.argwhere(~np.isfinite(flat)).reshape(-1)
                for i in bad[:20]:
                    issues.append(f"flat[{i}] is non-finite ({flat[i]})")
                if bad.size > 20:
                    issues.append(f"flat has {bad.size-20} more non-finite entries")
            lo_f, hi_f = flat_space.low, flat_space.high
            oob_f = (flat < lo_f) | (flat > hi_f)
            if np.any(oob_f):
                lo_v, hi_v = _minmax(lo_f), _minmax(hi_f)
                idxs = np.argwhere(oob_f).reshape(-1)
                # keep your special-case reporting for normalized indices
                shown = 0
                for i in idxs:
                    name = getattr(self, "flat_indices_to_names", {}).get(i, "<unknown>")
                    if shown < 20:
                        issues.append(
                            f"flat[{i}] ({name})={flat[i]} out of [{lo_v[0]},{hi_v[1]}]"
                        )
                        shown += 1
                more = len(idxs) - shown
                if more > 0:
                    issues.append(f"flat has {more} more out-of-bounds entries (non-normed)")

            # --- coeffs ---
            coeffs = observation["coeffs"]
            coeffs_space = spaces["coeffs"]
            if coeffs.shape != coeffs_space.shape:
                raise ValueError(f"coeffs shape mismatch: {coeffs.shape} vs {coeffs_space.shape}")
            if coeffs.dtype != coeffs_space.dtype:
                raise ValueError(f"coeffs dtype mismatch: {coeffs.dtype} vs {coeffs_space.dtype}")
            if not np.all(np.isfinite(coeffs)):
                bad = np.argwhere(~np.isfinite(coeffs)).reshape(-1)
                for i in bad[:10]:
                    issues.append(f"coeffs[{i}] is non-finite ({coeffs[i]})")
                if bad.size > 10:
                    issues.append(f"coeffs has {bad.size-10} more non-finite entries")
            lo_c, hi_c = coeffs_space.low, coeffs_space.high
            oob_c = (coeffs < lo_c) | (coeffs > hi_c)
            if np.any(oob_c):
                lo_v, hi_v = _minmax(lo_c), _minmax(hi_c)
                idxs = np.argwhere(oob_c).reshape(-1)
                for i in idxs[:10]:
                    issues.append(f"coeffs[{i}]={coeffs[i]} out of [{lo_v[0]},{hi_v[1]}]")
                if idxs.size > 10:
                    issues.append(f"coeffs has {idxs.size-10} more out-of-bounds entries")

            # --- type_param ---
            tp = observation["type_param"]
            tp_space = spaces["type_param"]
            if tp.shape != tp_space.shape:
                raise ValueError(f"type_param shape mismatch: {tp.shape} vs {tp_space.shape}")
            if tp.dtype != tp_space.dtype:
                raise ValueError(f"type_param dtype mismatch: {tp.dtype} vs {tp_space.dtype}")
            if not np.all(np.isfinite(tp)):
                bad = np.argwhere(~np.isfinite(tp))
                for i, j in bad[:10]:
                    issues.append(f"type_param[{i},{j}] is non-finite ({tp[i,j]})")
                if bad.shape[0] > 10:
                    issues.append(f"type_param has {bad.shape[0]-10} more non-finite entries")
            lo_t, hi_t = tp_space.low, tp_space.high
            oob_t = (tp < lo_t) | (tp > hi_t)
            if np.any(oob_t):
                lo_v, hi_v = _minmax(lo_t), _minmax(hi_t)
                idxs = np.argwhere(oob_t)
                for i, j in idxs[:10]:
                    issues.append(f"type_param[{i},{j}]={tp[i,j]} out of [{lo_v[0]},{hi_v[1]}]")
                if idxs.shape[0] > 10:
                    issues.append(f"type_param has {idxs.shape[0]-10} more out-of-bounds entries")


            # --- ride_table ---
            rt = observation["ride_table"]
            rt_space = spaces["ride_table"]
            if rt.shape != rt_space.shape:
                raise ValueError(f"ride_table shape mismatch: {rt.shape} vs {rt_space.shape}")
            if rt.dtype != rt_space.dtype:
                raise ValueError(f"ride_table dtype mismatch: {rt.dtype} vs {rt_space.dtype}")
            if not np.all(np.isfinite(rt)):
                bad = np.argwhere(~np.isfinite(rt))
                for i, j in bad[:10]:
                    issues.append(f"ride_table[{i},{j}] is non-finite ({rt[i,j]})")
                if bad.shape[0] > 10:
                    issues.append(f"ride_table has {bad.shape[0]-10} more non-finite entries")
            lo_rt, hi_rt = rt_space.low, rt_space.high
            oob_rt = (rt < lo_rt) | (rt > hi_rt)
            if np.any(oob_rt):
                lo_v, hi_v = _minmax(lo_rt), _minmax(hi_rt)
                idxs = np.argwhere(oob_rt)
                for i, j in idxs[:10]:
                    issues.append(f"ride_table[{i},{j}]={rt[i,j]} out of [{lo_v[0]},{hi_v[1]}]")
                if idxs.shape[0] > 10:
                    issues.append(f"ride_table has {idxs.shape[0]-10} more out-of-bounds entries")

            # --- ride_slot_type ---
            rst = observation["ride_slot_type"]
            rst_space = spaces["ride_slot_type"]
            if rst.shape != rst_space.shape:
                raise ValueError(f"ride_slot_type shape mismatch: {rst.shape} vs {rst_space.shape}")
            if rst.dtype != rst_space.dtype:
                raise ValueError(f"ride_slot_type dtype mismatch: {rst.dtype} vs {rst_space.dtype}")
            if not np.all(np.isfinite(rst)):
                bad = np.argwhere(~np.isfinite(rst)).reshape(-1)
                for i in bad[:10]:
                    issues.append(f"ride_slot_type[{i}] is non-finite ({rst[i]})")
            lo_rst, hi_rst = rst_space.low, rst_space.high
            oob_rst = (rst < lo_rst) | (rst > hi_rst)
            if np.any(oob_rst):
                idxs = np.argwhere(oob_rst).reshape(-1)
                for i in idxs[:10]:
                    issues.append(f"ride_slot_type[{i}]={rst[i]} out of [{int(np.min(lo_rst))},{int(np.max(hi_rst))}]")
                if idxs.size > 10:
                    issues.append(f"ride_slot_type has {idxs.size-10} more out-of-bounds entries")

            # --- ride_mask ---
            rm = observation["ride_mask"]
            rm_space = spaces["ride_mask"]
            if rm.shape != rm_space.shape:
                raise ValueError(f"ride_mask shape mismatch: {rm.shape} vs {rm_space.shape}")
            if not (np.issubdtype(rm.dtype, np.bool_) or
                    np.issubdtype(rm.dtype, np.integer) or
                    np.issubdtype(rm.dtype, np.floating)):
                issues.append(f"ride_mask dtype {rm.dtype} not bool/int/float")
            if not np.all(np.isfinite(rm)):
                bad = np.argwhere(~np.isfinite(rm)).reshape(-1)
                for i in bad[:10]:
                    issues.append(f"ride_mask[{i}] is non-finite ({rm[i]})")
            valid01 = np.logical_or(rm == 0, rm == 1)
            if not np.all(valid01):
                bad = np.argwhere(~valid01).reshape(-1)
                for i in bad[:10]:
                    issues.append(f"ride_mask[{i}]={rm[i]} not in {{0,1}}")

            # --- action_mask (marketing/mode/position/type) ---
            am = observation["action_mask"]
            am_space = spaces["action_mask"].spaces
            if not isinstance(am, dict):
                raise ValueError("action_mask must be a dict")
            for key, subspace in am_space.items():
                if key not in am:
                    raise ValueError(f"action_mask missing key: {key}")
                arr = am[key]
                if arr.shape != subspace.shape:
                    raise ValueError(f"action_mask[{key}] shape mismatch: {arr.shape} vs {subspace.shape}")
                # Be lenient on dtype: allow bool, int, or float as long as values are 0/1
                if not (np.issubdtype(arr.dtype, np.bool_) or
                        np.issubdtype(arr.dtype, np.integer) or
                        np.issubdtype(arr.dtype, np.floating)):
                    issues.append(f"action_mask[{key}] dtype {arr.dtype} not bool/int/float")
                if not np.all(np.isfinite(arr)):
                    bad = np.argwhere(~np.isfinite(arr)).reshape(-1)
                    for i in bad[:10]:
                        issues.append(f"action_mask[{key}][{i}] is non-finite ({arr.reshape(-1)[i]})")
                    if bad.size > 10:
                        issues.append(f"action_mask[{key}] has {bad.size-10} more non-finite entries")
                # Values strictly in {0,1}
                valid01 = np.logical_or(arr == 0, arr == 1)
                if not np.all(valid01):
                    bad = np.argwhere(~valid01)
                    for idx in bad[:10]:
                        idx = tuple(idx)
                        issues.append(f"action_mask[{key}]{idx}={arr[idx]} not in {{0,1}}")
                    if bad.shape[0] > 10:
                        issues.append(f"action_mask[{key}] has {bad.shape[0]-10} more invalid entries")

                # Also enforce Box range [0,1] from space
                lo_a, hi_a = subspace.low, subspace.high
                oob_a = (arr < lo_a) | (arr > hi_a)
                if np.any(oob_a):
                    lo_v, hi_v = _minmax(lo_a), _minmax(hi_a)
                    idxs = np.argwhere(oob_a)
                    for idx in idxs[:10]:
                        idx = tuple(idx)
                        issues.append(f"action_mask[{key}]{idx}={arr[idx]} out of [{lo_v[0]},{hi_v[1]}]")
                    if idxs.shape[0] > 10:
                        issues.append(f"action_mask[{key}] has {idxs.shape[0]-10} more out-of-bounds entries")

            # --- Finish ---
            if issues:
                for line in issues:
                    print(line)
                raise ValueError(f"Observation validation failed with {len(issues)} issue(s).")
            # else:
            #     print("Observation is valid.")
        except ValueError as e:
            raise ValueError(f"Validation error: {e}")
    
    def _get_observation_action_masks(self):
        masks = {
            'employee_type_fire': self.valid_employee_types_fire,
            'employee_type_hire': self.valid_employee_types_hire,
            'mode': self.valid_modes,
            'position': self.valid_build_positions,
            'position_category_mask': np.stack([self.valid_positions, self.valid_shop_positions]),
            'position_category': [ride.category == 'shop' for ride in self.ride_types],
            'ride_slot_marketing': self.marketing_ride_masks,
            'marketing_campaign_type': self.valid_marketing_campaigns,
            'ride_slot_price_change': self.price_changeable_rides,
            'type': self.valid_build_types,
            'queue_line_length': self.valid_queue_lengths,
        }
        # Fallbacks apply only to the observation. Keep the environment's masks intact.
        masks = OrderedDict((name, np.array(values, dtype=bool)) for name, values in masks.items())
        mode_masks = {
            'build': ('position', 'type', 'queue_line_length'),
            'marketing': ('ride_slot_marketing', 'marketing_campaign_type'),
            'price_change': ('ride_slot_price_change',),
        }
        for mode_name, mask_names in mode_masks.items():
            enabled = self.valid_modes[MODES[mode_name], MODE_ACTIONS['apply']]
            for name in mask_names:
                mask = masks[name]
                if enabled:
                    assert mask.any(), f"Inconsistent action mask: {mode_name} mode valid but no valid {name} options."
                else:
                    mask[:] = False
                    mask[..., 0] = True

        for name in ('employee_type_hire', 'employee_type_fire'):
            if not masks[name].any():
                masks[name][0] = True
        return masks

    def _get_obs(self):
        self.coeffs_vec[:] = self._get_coeffs_vec()
        type_param_vec = self._get_type_param().astype(np.float32, copy=False)
        rides_sorted = self._get_sorted_rides_for_slots()
        ride_table, ride_mask = self._get_ride_table(rides_sorted)
        ride_slot_type = self._get_ride_slot_type(rides_sorted)
        action_masks = self._get_observation_action_masks()

        flat = self.flat_vector.reshape(self.num_flat_channels)
        for i in np.flatnonzero(flat > 50):
            print("Flat indices to names:")
            pprint(self.flat_indices_to_names)
            print(f"(_get_obs) Warning: flat_vector index {i} has large value {self.flat_vector[i]}; name: {self.flat_indices_to_names.get(i, '<unknown>')}")

        # Store normalized costs in the encoders and keep execution costs in money units.
        action_budget = np.asarray([self.values['cash_and_loan']], dtype=np.float32)
        normalized_action_budget = np.arcsinh(action_budget / ACTION_BUDGET_FUNDS_SCALE)
        normalized_build_cost = np.arcsinh(self.build_cost_estimate / ACTION_BUDGET_COST_SCALE)
        flat[-1:] = normalized_action_budget
        type_param_vec[:, -len(QUEUE_LINE_LENGTH_BINS):] = normalized_build_cost
        self._record_observation_asinh('action_budget_funds', action_budget, ACTION_BUDGET_FUNDS_SCALE, normalized_action_budget)
        self._record_observation_asinh('build_cost_estimate', self.build_cost_estimate, ACTION_BUDGET_COST_SCALE, normalized_build_cost)

        target_value = self.targets.get("ride_type_evenness")
        if target_value is None:
            diversity_build_type_target = np.zeros(len(self.ride_types), dtype=np.float32)
        else:
            ride_counts = np.asarray(list(self.ride_type_counts.values()), dtype=np.float64)
            diversity_build_type_target = self.predicted_evenness_improvement_target(
                ride_counts, self.valid_build_types, float(target_value))

        obs = {
            "action_mask": action_masks,
            "coeffs": self.coeffs_vec.astype(np.float32, copy=False),
            "diversity_build_type_target": diversity_build_type_target,
            "flat": flat.astype(np.float32, copy=False),
            "researched_rides": self.ride_type_researched.astype(np.float32, copy=False),
            "ride_mask": ride_mask.astype(bool, copy=False),
            "ride_slot_type": ride_slot_type.astype(np.int32, copy=False),
            "ride_table": ride_table.astype(np.float32, copy=False),
            "type_param": type_param_vec,
        }
        if self.use_spatial_map:
            obs["matrix"] = self._get_matrix().astype(np.float32, copy=False)
        # RLlib's observation preprocessor expects sorted top-level keys.
        return OrderedDict(sorted(obs.items()))

    def _get_info(self):
        info = { target.name: self.values[target.name] for target in self.target_ranges }
        info["constraint_maximum_target_win_rate"] = self.constraint_target_win_rate
        if self.use_goal_residual_heads:
            info["scenario_objective_reward"] = self.scenario_objective_reward
        info['litter_constraint_reward_multiplier'] = self.litter_reward_multiplier
        info['pricing_constraint_reward_multiplier'] = self.pricing_reward_multiplier
        info['guest_happiness_constraint_reward_multiplier'] = self.guest_happiness_reward_multiplier
        # Counters are episode totals; retain them only on the terminal info.
        if self._affordability_counts is not None and self.sim_done:
            info.update(self.affordability_diagnostics())
        info.update({f'marketing_{name}_starts': int(self.marketing_campaign_starts[i])
                     for i, name in enumerate(MARKETING_CAMPAIGN_TYPES)})
        for constraint, mode in self.constraint_modes.items():
            if mode is None:
                continue
            days_fraction_field = CONSTRAINT_DAYS_FRACTION_FIELDS[constraint]
            info.update({
                f"{constraint}_constraint_active": 1.0,
                f"{constraint}_constraint_{days_fraction_field}": self.constraint_episode_objective_days_fractions[constraint],
                f"{constraint}_constraint_multiplier": self.constraint_multipliers[mode],
                f"{constraint}_constraint_reward": self.constraint_episode_rewards[constraint],
                f"{constraint}_constraint_objective_reward": self.constraint_last_objective_rewards[constraint],
                f"{constraint}_constraint_failure_cost": self.constraint_last_failure_costs[constraint],
                f"{constraint}_constraint_failure_penalty": self.constraint_last_failure_penalties[constraint],
            })
        return info

    def _get_sorted_rides_for_slots(self):
        def _ride_sort_key(r):
            ride_id = int(r.id) if getattr(r, "id", None) is not None else 10**9
            ey, ex, ez = r.entrance_pos
            return (ride_id, ey, ex, ez, r.ride_types_index)
        return sorted(self.ride_list, key=_ride_sort_key)[:MAX_RIDE_SLOTS]

    def get_observation_space(self):
        action_mask_spaces = {
            "employee_type_fire": Box(low=0, high=1, shape=(len(STAFF_TYPES),), dtype=bool),
            "employee_type_hire": Box(low=0, high=1, shape=(len(STAFF_TYPES),), dtype=bool),
            "mode": Box(low=0, high=1, shape=(len(MODES), len(MODE_ACTIONS)), dtype=bool),
            "position": Box(low=0, high=1, shape=(self.num_actions,), dtype=bool),
            "position_category_mask": Box(low=0, high=1, shape=(2, self.num_actions), dtype=bool),
            "position_category": Box(low=0, high=1, shape=(len(self.ride_types),), dtype=bool),
            "ride_slot_marketing": Box(low=0, high=1, shape=(len(MARKETING_CAMPAIGN_TYPES), MAX_RIDE_SLOTS), dtype=bool),
            "marketing_campaign_type": Box(low=0, high=1, shape=(len(MARKETING_CAMPAIGN_TYPES),), dtype=bool),
            "ride_slot_price_change": Box(low=0, high=1, shape=(MAX_RIDE_SLOTS,), dtype=bool),
            "type": Box(low=0, high=1, shape=(len(self.ride_types),), dtype=bool),
            "queue_line_length": Box(low=0, high=1, shape=(len(self.ride_types), len(QUEUE_LINE_LENGTH_BINS)), dtype=bool),
            #"types_for_replacement": Box(low=0, high=1, shape=(len(self.ride_types)**2,), dtype=bool),
        }
        spaces = {
            "action_mask": Dict(action_mask_spaces),
            "coeffs": Box(0.0, 1.0, shape=(self._get_len_coeffs(),), dtype=np.float32),
            "flat": Box(low=-MAX_CASH, high=MAX_CASH, shape=(self.num_flat_channels,), dtype=np.float32),
            "researched_rides": Box(low=0, high=1, shape=(len(self.ride_types),), dtype=np.float32),
            "ride_mask": Box(low=0, high=1, shape=(MAX_RIDE_SLOTS,), dtype=bool),
            "ride_slot_type": Box(low=0, high=len(self.ride_types)-1, shape=(MAX_RIDE_SLOTS,), dtype=np.int32),
            "ride_table": Box(low=-MAX_CASH, high=MAX_CASH, shape=(MAX_RIDE_SLOTS, self._get_len_ride_params()), dtype=np.float32),
            "diversity_build_type_target": Box(low=0.0, high=1.0, shape=(len(self.ride_types),), dtype=np.float32),
            "type_param": Box(low=-MAX_CASH, high=MAX_CASH, shape=(len(self.ride_types), self._get_len_type_params()), dtype=np.float32),
        }
        if self.use_spatial_map:
            spaces["matrix"] = Box(low=-MAX_CASH, high=MAX_CASH, shape=(*self.minimal_map_size, self.num_grid_channels), dtype=np.float32)
        return Dict(spaces)

    ## STATE UPDATES

    def __update_objective_progress(self, values):
        remaining_guests = 0.0
        remaining_income = 0.0
        if self.objective_type == OBJECTIVE_GUESTS_BY:
            remaining_guests = max(0.0, float(self.objective_num_guests) - float(values['num_guests'])) / MAX_NUM_GUESTS
        elif self.objective_type == OBJECTIVE_MONTHLY_RIDE_INCOME:
            income_shortfall = max(0.0, float(self.objective_currency) - float(values['monthly_ride_income']))
            remaining_income = math.asinh(income_shortfall / MONTHLY_INCOME_SCALE)
            self._record_observation_asinh('remaining_monthly_ride_income_for_objective', income_shortfall, MONTHLY_INCOME_SCALE, remaining_income)
        else:
            raise ValueError(f"Unsupported objective type: {self.objective_type}")
        remaining_months = max(0.0, float(self.objective_num_months) - float(self.cur_month)) / MAX_NUM_MONTHS
        self.remaining_guests_for_objective[0] = remaining_guests
        self.remaining_monthly_ride_income_for_objective[0] = remaining_income
        self.remaining_months_for_objective[0] = remaining_months

    def _update_researched_rides(self):
        assert len(self.available_ride_types) > 0, "available_ride_types should have been initialized before getting researched rides."
        
        if self.random_invalid_rides:
            # add one new ride every month, starting at month 6 (since research can take a while to kick in)
            if self.cur_month >= 5 and self.cur_month > self.last_month_ride_researched:
                # add a new ride
                all_rides = list(enumerate(self.ride_types)) + [(-1, ride_data) for ride_data in UNBUILDABLE_RIDES]
                researchable_rides = [(r, ride_data) for r, ride_data in all_rides if (ride_data.game_ride_type, ride_data.shop_name) not in self.available_ride_types and ride_data.category in ['gentle', 'thrill']]
                if len(researchable_rides) > 0:
                    ride_index, ride_data = self.rng.choice(researchable_rides)
                    if self.__research_ride(ride_index, ride_data):
                        self.ride_names_unlocked_on_day[self.denorm_day].append(ride_data.name)
        else:
            msg = self.bridge.send_action("get_available_rides")
            rides = json.loads(msg)
            for entry in rides:
                game_ride_type, name = int(entry['type']), entry['name']
                r, ride_data = self.__match_game_ride_type_to_ride_types_list(game_ride_type, name)
                if ride_data is not None:
                    if self.__research_ride(r, ride_data):
                        self.ride_names_unlocked_on_day[self.denorm_day].append(ride_data.name)
                else:
                    if (game_ride_type, name) not in self.initial_unbuildable_rides:
                        for ride_data in UNBUILDABLE_RIDES:
                            if ride_data.game_ride_type == game_ride_type: # and (ride_data.name not in ['RIDE_TYPE_FOOD_STALL', 'RIDE_TYPE_DRINK_STALL', 'RIDE_TYPE_SHOP'] or ride_data.shop_name == '' or ride_data.shop_name == name):
                                break
                        #else:
                        #    raise ValueError(f"Unknown researched entry during scenario (this will bias the sample): {entry}")
        
        assert len(self.available_ride_types) > 0, "No available rides!"

        return { 'num_researched_rides': np.sum(self.ride_type_researched) }

    def __update_diversity_values(self):
        # check how many ride types have been built
        ride_diversity = sum(1 for count in self.ride_type_counts.values() if count > 0)
        ride_diversity /= np.sum(self.ride_type_researched) # normalize to [0,1]
        coverage = ride_diversity

        W = len(self.action_nums_taken)+1
        K = len(self.ride_types)
        window = self.action_nums_taken[-W:]
        N = len(window)

        # streak length for the current type (how many identical recent picks)
        streak = 0
        if N > 0:
            last_t = window[-1]
            for t in reversed(window):
                if t == last_t:
                    streak += 1
                else:
                    break
        ride_type_streak_length = streak / float(W)

        # histogram over K (probabilities over the window)
        if N > 0:
            win_np = np.asarray(window, dtype=np.int32)
            counts_W = np.bincount(win_np, minlength=K).astype(np.float32)
            p_W = counts_W / float(N)
        else:
            counts_W = np.zeros(K, dtype=np.float32)
            p_W = counts_W
        ride_type_window_histogram = p_W

        counts = np.array(list(self.ride_type_counts.values()))
        evenness = self.ride_type_evenness_from_counts(counts)

        total = sum(self.ride_type_counts.values())
        if total>0:
            ps = np.array([c/total for c in self.ride_type_counts.values()])
            tv = 0.5 * np.abs(ps - 1/len(ps)).sum()   # in [0,1]
        else:
            tv = 0.0
        tv = 1 - tv

        values = {}
        values['ride_type_coverage'] = coverage
        values['ride_type_evenness'] = evenness
        values['ride_type_tv'] = tv
        self.ride_type_streak_length[:] = ride_type_streak_length
        self.ride_type_window_histogram[:] = ride_type_window_histogram
        return values

    def __update_time_values(self, game_state):
        #assert abs(self.cur_month - num_elapsed_months) <= 1, f"cur_month: {self.cur_month}, num_elapsed_months: {num_elapsed_months}"
        num_elapsed_months = int(game_state['num_months'])
        self.cur_month = num_elapsed_months
        self.onehot_month[:] = 0
        if self.cur_month < MAX_NUM_MONTHS:
            self.onehot_month[self.cur_month] = 1
        else:
            self.onehot_month[-1] = 1

        day, month, year = int(game_state['day']), int(game_state['month']), int(game_state['year'])
        total_days = day + month * 30 + year * (8 * 30)
        self.delta_day = total_days - self.cur_day

        self.prev_day = self.cur_day
        self.cur_day = total_days
        self.denorm_day = total_days
        if self.start_day is None:
            self.start_day = total_days
        
        return { 'day': total_days }

    def __update_ride_stats(self, game_state, total_days):
        def find_ride_for_game_stats(ride_type, ride_index, ride_entrances):
            ride = self._ride_by_index.get(ride_index)
            if ride is not None:
                game_ride_type = self.ride_types[ride.ride_types_index].game_ride_type
                entrance = ride.entrance_pos[:2]
                if game_ride_type == ride_type and entrance in ride_entrances:
                    return ride

            for entrance in ride_entrances:
                ride = self._ride_by_game_type_and_entrance.get((ride_type, entrance[0], entrance[1]))
                if ride is not None:
                    return ride
            return None

        values = {
            'num_added_rides': 0,
            'num_added_shops': 0,
            'num_gentle_rides': 0,
            'num_thrill_rides': 0,
            'thrill_ride_frac': 0.0,
            **{f'ride_{ride_data.name}_placed': 0 for ride_data in self.ride_types},
            **{f'num_ride_{ride_data.name}_placed': 0 for ride_data in self.ride_types if ride_data.category != 'shop'},
            **{f'num_shop_{ride_data.name}_placed': 0 for ride_data in self.ride_types if ride_data.category == 'shop'},
        }
        non_shop_rides = 0
        thrill_rides = 0
        attraction_prices = []

        all_ride_stats = self.bridge.send_action('get_all_ride_stats')
        all_ride_stats = json.loads(all_ride_stats)
        all_ride_stats = all_ride_stats['rides']
        if all_ride_stats is None:
            assert len(self.ride_list) == 0, "ride_stats is None but ride_list is not empty"
            all_ride_stats = []
        
        def has_matching_game_index(ride_stats):
            ride = self._ride_by_index.get(int(ride_stats['ride_index']))
            if ride is None or self.ride_types[ride.ride_types_index].game_ride_type != int(ride_stats['ride_type']):
                return False
            entrances = zip(ride_stats.get('entrance_ys', []), ride_stats.get('entrance_xs', []))
            return any((int(y)-self.map_dy, int(x)-self.map_dx) == ride.entrance_pos[:2] for y, x in entrances)

        # Match valid IDs first so an earlier, overlapping game ride cannot
        # take over another ride's ID through the entrance fallback.
        all_ride_stats.sort(key=has_matching_game_index, reverse=True)

        ride_secret_values_by_id = {}
        matched_ride_ids = set()
        self.ride_stats = {i: {stat_type: [] for stat_type in RIDE_STAT_TYPES} for i in range(len(self.ride_types))}
        self.ride_stats_by_id = {}
        self.ride_thoughts_by_id = {}
        self.rides.fill(0)
        self.rides_by_type.fill(0)
        self.ride_quantities.fill(0)
        for ride_stats in all_ride_stats:
            ride_type = int(ride_stats['ride_type'])
            ride_index = int(ride_stats['ride_index'])
            if 'entrance_ys' not in ride_stats or 'entrance_xs' not in ride_stats:
                #print(f"Warning: Ride {ride_index} has no entrances: {ride_stats}")
                continue
            ride_entrances = list(zip(ride_stats['entrance_ys'], ride_stats['entrance_xs']))
            ride_entrances = [(int(y)-self.map_dy, int(x)-self.map_dx) for y, x in ride_entrances]

            ride = find_ride_for_game_stats(ride_type, ride_index, ride_entrances)
            if ride is None:
                #print(f"Warning: No matching entrances found for ride_type {ride_type} ({RCT_RIDE_TYPES[ride_type]}), entrances {ride_entrances}; skipping...")
                #print("Actual rides in the ride list:")
                #pprint(self.ride_list)
                #input("press enter to continue")
                continue

            if ride.id in matched_ride_ids:
                print(f"Warning: Ignoring duplicate OpenRCT2 ride stats for game ride {ride_index}; already matched Python ride {ride.id} at entrance {ride.entrance_pos[:2]}")
                continue
            matched_ride_ids.add(ride.id)
            
            if ride.ride_index != ride_index:
                print(f"Warning: Updating ride_index for ride {self.ride_types[ride.ride_types_index].name} from {ride.ride_index} to {ride_index}")
                if ride.ride_index is not None and self._ride_by_index.get(int(ride.ride_index)) is ride:
                    self._ride_by_index.pop(int(ride.ride_index), None)
                ride.ride_index = ride_index
                if ride_index is not None:
                    self._ride_by_index[int(ride_index)] = ride
            
            self.ride_stats_by_id[ride.id] = {}
            for s, stat_name in enumerate(RIDE_STAT_TYPES):
                # OpenRCT2's ride-stat payload has no price modifier. The
                # Python Ride value below is the authoritative source.
                if stat_name == 'price':
                    continue
                if stat_name not in ride_stats:
                    #print(f"Warning: stat_name {stat_name} not in ride_stats for ride_type {ride_type} ({RCT_RIDE_TYPES[ride_type]}); skipping stat. Ride stats contains: {ride_stats}")
                    continue
                if stat_name in RIDE_STAT_KNOWN_TYPES and not ride_stats.get(f'{stat_name}_known', True):
                    continue
                
                stat_value = float(ride_stats[stat_name])
                if stat_name in ['max_speed', 'average_speed']:
                    stat_value /= 65536

                #stat_value = normalize_stat(stat_name, float(stat_value))
                #if not (-MAX_VALUE < float(stat_value) < MAX_VALUE):
                #    print(f"Warning: stat_value for {stat_name} is {stat_value}! Setting to {-MAX_VALUE, MAX_VALUE}")
                #    stat_value = max(-MAX_VALUE, min(MAX_VALUE, stat_value))
                
                self.ride_stats[ride.ride_types_index][stat_name].append(stat_value)
                self.ride_stats_by_id[ride.id][stat_name] = stat_value
                diagnostic_name = (f'matrix_ride_stat_{stat_name}' if self.use_spatial_map else None)
                spatial_scale = SPATIAL_RIDE_STAT_SCALES.get(stat_name) if self.use_spatial_map else None
                norm_val = self._normalize_ride_stat(stat_name, stat_value, diagnostic_name, spatial_scale)
            
                for pos in ride.all_positions:
                    ry, rx = pos[0], pos[1]
                    self.ride_stats_mat[ry, rx, s] = norm_val
                    if stat_name in RIDE_STAT_KNOWN_TYPES:
                        known_index = RIDE_STAT_KNOWN_TYPES.index(stat_name)
                        self.ride_stats_known_mat[ry, rx, known_index] = 1.0

            price_modifier_index = RIDE_STAT_TYPES.index('price')
            normalized_price_modifier = self._normalize_price_modifier(ride.price, 'matrix_ride_stat_price' if self.use_spatial_map else None)
            for pos in ride.all_positions:
                ry, rx = pos[0], pos[1]
                self.ride_stats_mat[ry, rx, price_modifier_index] = normalized_price_modifier
            
            self.ride_thoughts_by_id[ride.id] = {}
            counts = ride_stats["ride_thoughts"]
            ids = ride_stats["ride_thought_ids"]
            for thought_name, count in zip(THOUGHT_TYPES, counts):
                self.ride_thoughts_by_id[ride.id][thought_name] =  float(count) / max(200, float(game_state['num_guests']))
            assert len(counts) == len(THOUGHT_TYPES) == len(ids)
            
            for pos in ride.all_positions:
                ry, rx = pos[0], pos[1]
                self.rides[ry, rx] = 1
                self.rides_by_type[ry, rx, ride.ride_types_index] = 1
            
            self.ride_quantities[ride.ride_types_index] += 1

            ride_data = self.ride_types[ride.ride_types_index]
            if ride_data.category == 'shop':
                values[f'num_shop_{ride_data.name}_placed'] += 1
                values['num_added_shops'] += 1
            else:
                values[f'num_ride_{ride_data.name}_placed'] += 1
                non_shop_rides += 1
                attraction_prices.append(float(ride.price))
            
            values[f'ride_{ride_data.name}_placed'] = 1
            values['num_added_rides'] += 1

            if ride_data.category == 'gentle':
                values['num_gentle_rides'] += 1
            elif ride_data.category in ('thrill', 'rollercoaster'):
                values['num_thrill_rides'] += 1
                thrill_rides += 1

            # price
            price_ratio = ride.price
            #if self.ride_types[ride.ride_types_index].default_price == 0:
            #    price_ratio = PRICE_BINS.index(1.0)
            #else:
            #    print("Computing price ratio:", price, self.ride_types[ride.ride_types_index].default_price)
            #    price_ratio = price / (self.ride_types[ride.ride_types_index].default_price)
            #    assert price_ratio in PRICE_BINS, f"Price ratio {price_ratio} not in PRICE_BINS for ride type {ride.ride_types_index}"
            self.ride_stats[ride.ride_types_index]['price'].append(price_ratio)
            
            #assert 'value' in ride_stats, f"ride_stats missing 'value': {ride_stats}"
            if 'value' in ride_stats:
                ride_secret_values_by_id[ride.id] = round(max(0, float(ride_stats['value'])))
            else:
                ride_secret_values_by_id[ride.id] = 0

        missing_rides = [ride for ride in self.ride_list if ride.id not in ride_secret_values_by_id]
        if missing_rides:
            print(f"Warning: OpenRCT2 returned no ride stats for {len(missing_rides)} of {len(self.ride_list)} Python rides on day {total_days}; using zero secret values for ride ids {[ride.id for ride in missing_rides]}")
        self.ride_secret_values_per_day[total_days] = [ride_secret_values_by_id.get(ride.id, 0) for ride in self.ride_list]
        assert len(self.ride_secret_values_per_day[total_days]) == len(self.ride_list)

        values['thrill_ride_frac'] = float(thrill_rides) / max(1.0, float(non_shop_rides))
        # Equal weight per attraction, relative to its own default price.
        # Empty parks are neutral so neither pricing extreme rewards emptiness.
        values['mean_price_multiplier'] = float(np.mean(attraction_prices)) if attraction_prices else 1.0
        values['pricing'] = min(max(self._normalize_price_modifier(values['mean_price_multiplier']), 0.0), 1.0)
        
        return values

    def __update_finance_stats(self, game_state):
        values = {
            'cash': float(game_state['cash']),
            'loan': float(game_state['loan']),
            'cash_and_loan': float(game_state['cash_and_loan']),
            'profit_delta': float(game_state['profit_since_last_state']),
        }

        for stat_name in FINANCE_STAT_TYPES:
            assert stat_name in game_state['finances'], f"stat_name {stat_name} not in finances"
            value = float(game_state['finances'][stat_name])
            values[f'finance_{stat_name}'] = value
        
        return values

    def _update_campaign_stats(self, game_state):
        self.marketing_campaign_applicable[:] = game_state['marketing_campaign_applicable']
        self.marketing_campaign_remaining[:] = 0
        self.active_marketing_campaign_for_ride_type[:] = 0
        self.active_free_ride_campaign_for_ride_type[:] = 0
        for ride in self.ride_list:
            ride.marketing_pct = 0
            ride.free_ride_marketing_pct = 0

        for campaign in game_state['campaigns'] or []:
            engine_type = int(campaign['type'])
            if engine_type not in MARKETING_CAMPAIGN_IDS:
                continue
            campaign_type = MARKETING_CAMPAIGN_IDS.index(engine_type)
            weeks_left = int(campaign['weeks_left'])
            assert weeks_left >= 0
            pct = min(1.0, weeks_left / MARKETING_CAMPAIGN_WEEKS)
            self.marketing_campaign_remaining[campaign_type] = pct
            if campaign_type == PARK_ADVERTISING:
                continue
            ride_index = int(campaign['ride_index'])
            ride = self._ride_by_index.get(ride_index)
            # A loaded park may advertise a ride outside the represented map.
            if ride is None:
                continue
            if campaign_type == 0:
                ride.marketing_pct = pct
                self.active_marketing_campaign_for_ride_type[ride.ride_types_index] = pct
            else:
                ride.free_ride_marketing_pct = pct
                self.active_free_ride_campaign_for_ride_type[ride.ride_types_index] = pct

        return {
            'num_marketing_campaigns': self.num_marketing_campaigns,
            **{f'marketing_{name}_remaining': float(self.marketing_campaign_remaining[i])
               for i, name in enumerate(MARKETING_CAMPAIGN_TYPES)},
        }

    def _read_visit_counts(self):
        payload = json.loads(self.bridge.send_action('get_visit_counts', include_path_crowding=1))
        occupied_samples = 0
        crowded_samples = 0
        for path in payload['path_crowding']:
            y, x = int(path['y']) - self.map_dy, int(path['x']) - self.map_dx
            if not (0 <= y < self.matrix.shape[0] and 0 <= x < self.matrix.shape[1]):
                continue
            occupied = int(path['occupied_samples'])
            crowded = int(path['crowded_samples'])
            assert 0 <= crowded <= occupied
            occupied_samples += occupied
            crowded_samples += crowded
        crowded_fraction = crowded_samples / occupied_samples if occupied_samples else 0.0
        return payload['visit_counts'], crowded_fraction

    def __update_visit_counts(self):
        visit_counts, self.crowded_path_fraction = self._read_visit_counts()
        height, width = self.visit_counts.shape
        data = np.asarray(visit_counts, dtype=np.float32).T
        data = data[self.map_dy:self.map_dy + height, self.map_dx:self.map_dx + width]
        data /= max(1, self.visit_count_samples)
        self.visit_counts[:] = 0
        self.visit_counts[:data.shape[0], :data.shape[1]] = data / (data + VISIT_COUNT_SATURATION_SCALE)
        self.recent_path_visits.append((float(self.cur_day), self.visit_counts > 0))
        cutoff_day = float(self.cur_day) - RECENT_PATH_VISIT_WINDOW_DAYS
        while self.recent_path_visits and self.recent_path_visits[0][0] <= cutoff_day:
            self.recent_path_visits.popleft()

    def __update_litter_counts(self):
        litter = json.loads(self.bridge.send_action('get_litter_counts'))['litter']
        height, width = self.litter_counts.shape
        counts = np.zeros((height, width), dtype=np.int32)
        for x, y in litter or ():
            ly, lx = y // 32 - self.map_dy, x // 32 - self.map_dx
            if 0 <= ly < height and 0 <= lx < width:
                counts[ly, lx] += 1
        self.litter_counts[:] = counts / (counts + LITTER_COUNT_SATURATION_SCALE)

        visited = np.zeros((height, width), dtype=bool)
        for _, weekly_visits in self.recent_path_visits:
            visited |= weekly_visits
        paths = self.paths.astype(bool) | self.sloped_paths.astype(bool) | self.queues.astype(bool)
        visited_counts = counts[visited & paths & self.owned_map.astype(bool)]
        density = 0.0
        if visited_counts.size:
            capped = np.minimum(visited_counts, LITTER_PIECES_PER_TILE_REFERENCE)
            density = float(capped.sum()) / (LITTER_PIECES_PER_TILE_REFERENCE * visited_counts.size)
        return {'num_litters': int(counts.sum()), 'litter': density}

    def __update_service_stats(self, game_state):
        num_guests = float(game_state['num_guests'])
        values = {}

        # ---------- worker / service ratios ----------
        num_toilets = 0
        num_food_drink = 0
        service_positions = []

        for ride in self.ride_list:
            ride_data = self.ride_types[ride.ride_types_index]
            name = ride_data.name

            if name == 'RIDE_TYPE_TOILETS':
                num_toilets += 1
                sy, sx, _ = ride.entrance_pos
                if 0 <= sy < self.matrix.shape[0] and 0 <= sx < self.matrix.shape[1]:
                    service_positions.append((sy, sx))
            elif name in ['RIDE_TYPE_FOOD_STALL', 'RIDE_TYPE_DRINK_STALL']:
                num_food_drink += 1
                sy, sx, _ = ride.entrance_pos
                if 0 <= sy < self.matrix.shape[0] and 0 <= sx < self.matrix.shape[1]:
                    service_positions.append((sy, sx))

        values['guests_per_toilet'] = num_guests / max(1.0, float(num_toilets))
        values['guests_per_food_drink_stall'] = num_guests / max(1.0, float(num_food_drink))
        values['guests_per_handyman'] = num_guests / max(1.0, float(self.num_workers['handyman']))
        values['guests_per_mechanic'] = num_guests / max(1.0, float(self.num_workers['mechanic']))

        # ---------- distance from path network to nearest service ----------
        path_mask = (self.paths.astype(bool) & ~self.sloped_paths.astype(bool))
        if len(service_positions) > 0:
            service_map = np.ones(self.matrix.shape[:2], dtype=np.uint8)
            for sy, sx in service_positions:
                service_map[sy, sx] = 0

            dist_to_service = distance_transform_edt(service_map)

            if np.any(path_mask):
                avg_dist = float(np.mean(dist_to_service[path_mask]))
            else:
                avg_dist = float(max(self.matrix.shape[0], self.matrix.shape[1]))

            # normalize by map diagonal so the feature stays in a reasonable range
            map_diag = math.sqrt(float(self.matrix.shape[0] ** 2 + self.matrix.shape[1] ** 2))
            values['avg_path_dist_to_nearest_service'] = avg_dist / max(1.0, map_diag)
        else:
            values['avg_path_dist_to_nearest_service'] = 1.0

        # Sampled fraction of occupied non-queue path layers with >=10 walking people.
        # The engine includes slopes and separates paths at different elevations.
        values['crowded_path_fraction'] = self.crowded_path_fraction

        # ---------- queue congestion summary ----------
        # proxy: normalized traffic on queue tiles
        queue_mask = self.queues.astype(bool)
        if np.any(queue_mask):
            qvals = self.visit_counts[queue_mask]
            values['queue_congestion_mean'] = float(np.mean(qvals))
            values['queue_congestion_max'] = float(np.max(qvals))
        else:
            values['queue_congestion_mean'] = 0.0
            values['queue_congestion_max'] = 0.0

        # ---------- shop coverage by quadrant ----------
        # fraction of path tiles in each quadrant within SERVICE_COVERAGE_RADIUS tiles
        SERVICE_COVERAGE_RADIUS = 12.0
        quadrant_names = [
            'shop_coverage_nw',
            'shop_coverage_ne',
            'shop_coverage_sw',
            'shop_coverage_se',
        ]
        for name in quadrant_names:
            values[name] = 0.0

        if len(service_positions) > 0 and np.any(path_mask):
            h, w = self.matrix.shape[:2]
            mid_y, mid_x = h // 2, w // 2

            quadrants = [
                (slice(0, mid_y), slice(0, mid_x)),   # NW
                (slice(0, mid_y), slice(mid_x, w)),   # NE
                (slice(mid_y, h), slice(0, mid_x)),   # SW
                (slice(mid_y, h), slice(mid_x, w)),   # SE
            ]

            for qi, (ys, xs) in enumerate(quadrants):
                quad_paths = path_mask[ys, xs]
                if np.any(quad_paths):
                    quad_dist = dist_to_service[ys, xs]
                    covered = (quad_dist <= SERVICE_COVERAGE_RADIUS)
                    values[quadrant_names[qi]] = float(np.mean(covered[quad_paths]))

        return values

    def __update_misc_stats(self, game_state):
        values = {}

        for worker_type in WORKER_TYPES:
            values[f'num_{worker_type}s'] = self.num_workers[worker_type]
        total_staff = sum(self.num_workers[worker_type] for worker_type in WORKER_TYPES)
        values['num_total_staff'] = total_staff

        values['staff_intensity'] = staff_intensity_for_objective(total_staff, self.objective_type, self.objective_num_guests, self.objective_currency)

        for target_name in ['park_rating', 'num_guests', 'monthly_ride_income', 'park_value', 'company_value', 'avg_happiness', 'weekly_profit', 'num_guests_left_park']:
            value = float(game_state[target_name])
            values[target_name] = value
        values['weekly_profit_known'] = float(game_state.get('weekly_profit_known', True))
        values['avg_happiness'] /= 255
        values['num_guests_delta'] = float(game_state['num_guests']) - self.prev_values.get('num_guests', float(game_state['num_guests']))
        if self.prev_values.get('park_rating', 0) == 0:
            prev_park_rating = float(game_state['park_rating'])
        else:
            prev_park_rating = self.prev_values.get('park_rating')
        values['park_rating_delta'] = float(game_state['park_rating']) - prev_park_rating
        #if values['park_rating_delta'] > 500:
        #    print(f"Warning: Large park_rating_delta: {values['park_rating_delta']} (current: {game_state['park_rating']}, previous: {prev_park_rating})")

        num_guests_left_park = float(game_state['num_guests_left_park'])
        d_left = num_guests_left_park - self.prev_values.get('num_guests_left_park', num_guests_left_park)
        assert d_left >= 0, f"num_guests_left_park decreased from {self.prev_values.get('num_guests_left_park', num_guests_left_park)} to {num_guests_left_park}"
        left_per_day = d_left / max(1, self.delta_day)

        values['pct_guests_left_park_of_total'] = num_guests_left_park / (num_guests_left_park + float(values['num_guests']) + 1)
        values['num_guests_left_park_delta_per_day'] = left_per_day
        #values["pct_guests_left_park_delta_per_day"] = left_per_day / max(25.0, float(values['num_guests']))
        den = max(25.0, float(values['num_guests']))
        values["pct_guests_left_park_delta_per_day"] = left_per_day / den # (left_per_day + den)   # in [0,1)
        
        #assert self.cur_day > 0, "cur_day should be > 0 when computing guests_per_day"
        #self.guests_per_day[:] = values['num_guests'] / self.cur_day

        # counts array (compact, no gaps) + ids array telling which thought-id each index corresponds to
        counts = game_state["thoughts"]
        ids    = game_state["thought_ids"]
        for thought_name, count in zip(THOUGHT_TYPES, counts):
            self.thought_counts[thought_name] = float(count)
            values[f"pct_{thought_name}_thoughts"] = float(count) / max(200, float(values['num_guests']))
            values[f"pct_{thought_name}_thoughts_delta"] = (float(count) - self.prev_thought_counts.get(thought_name, float(count))) / max(200, float(values['num_guests']))
        assert len(counts) == len(THOUGHT_TYPES) == len(ids)

        awards = game_state['awards']
        self.awards[:] = 0
        if awards is not None:
            for award in awards:
                award_type, award_time = int(award['type']), int(award['time'])
                assert 0 <= award_time <= 5, f"award_time: {award_time}"
                self.awards[award_type] = award_time / 5

        footprint_mask = (
            self.paths.astype(bool)
            | self.sloped_paths.astype(bool)
            | self.rides.astype(bool)
            | self.queues.astype(bool)
            | self.occupied_map.astype(bool)
        )

        occupied_tiles = float(np.sum(footprint_mask))
        owned_area = float(max(1, np.sum(self.owned_map.astype(bool))))
        values['park_footprint_frac'] = self._clip_observation_value('park_footprint_frac', occupied_tiles / owned_area, 0.0, 1.0)
        
        return values

    def __update_values_roll_stats(self, week_idx: int) -> None:
        # Only append one snapshot per week index.
        if self._last_week_idx is None or week_idx != self._last_week_idx:
            self._values_week_hist.append((int(week_idx), self.values_vec.copy()))
            self._last_week_idx = int(week_idx)

        if len(self._values_week_hist) == 0:
            self.values_rolling_mean[:] = self.values_vec
            self.values_rolling_slope[:] = 0.0
            return

        ys = np.stack([v for (_, v) in self._values_week_hist], axis=0).astype(np.float32)  # (T, K)
        self.values_rolling_mean[:] = ys.mean(axis=0)

        T = ys.shape[0]
        if T < 2:
            self.values_rolling_slope[:] = 0.0
            return

        xs = np.asarray([w for (w, _) in self._values_week_hist], dtype=np.float32)  # (T,)
        x = xs - xs.mean()
        denom = float(np.sum(x * x))
        if denom < 1e-8:
            self.values_rolling_slope[:] = 0.0
            return

        y = ys - ys.mean(axis=0, keepdims=True)  # center per-target
        slope = (x[:, None] * y).sum(axis=0) / denom  # per-week slope for each target
        self.values_rolling_slope[:] = slope

    def _read_game_state_and_time(self):
        game_state = self.bridge.send_action("get_state")
        game_state = json.loads(game_state)
        self.__update_staff_counts(game_state)
        return game_state, self.__update_time_values(game_state)

    def _get_values(self):
        game_state, values = self._read_game_state_and_time()
        values.update(self.__update_ride_stats(game_state, self.cur_day))
        values.update(self.__update_finance_stats(game_state))
        values.update(self.__update_diversity_values())
        values.update(self._update_campaign_stats(game_state))
        values.update(self._update_researched_rides())
        self.__update_visit_counts()
        values.update(self.__update_litter_counts())
        values.update(self.__update_service_stats(game_state))
        values.update(self.__update_misc_stats(game_state))
        values['build_pace'] = float(self.build_pace_step_success)
        values['marketing_pace'] = float(self.marketing_pace_step_success)

        # check if any NaN
        for k, v in values.items():
            if np.isnan(v):
                print(f"Warning: {k} is NaN; setting to 0")
                values[k] = 0.0

        self.__update_objective_progress(values)

        if self.cur_month >= self.objective_num_months:
            self.sim_done = True
            if self.sim_result is None:
                # timelimit reached
                self.sim_result = "lost"
                values['won_objective'] = 0
                self.objective_result[:] = [1, 0, 0]
                self.just_reached_objective_timelimit = True

        if self.sim_result is not None and not self.training:
            # testing, so we can end scenario here since we got a result.
            self.sim_done = True

        if self.sim_result == "lost":
            values['won_objective'] = 0
            self.objective_result[:] = [1, 0, 0]
        elif self.sim_result == "won":
            values['won_objective'] = 1
            self.objective_result[:] = [0, 1, 0]
        else:
            values['won_objective'] = 0
            self.objective_result[:] = [0, 0, 1]

        target_names = [target.name for target in self.target_ranges]
        for name in self.values:
            if name not in target_names:
                print(f"Warning: value {name} not in target_ranges.")
        for target in self.target_ranges:
            if target.name not in values:
                print(f"Warning: target {target.name} not in values.")

        for i, target in enumerate(self.observation_metrics):
            assert target.name in values, f"Target {target.name} not in values: {values.keys()}"
            self.values_vec[i] = target.norm_func(values[target.name])
            asinh_scale = OBSERVATION_ASINH_SCALES.get(target.name)
            if asinh_scale is None and (target.name.startswith('num_ride_') or target.name.startswith('num_shop_')) and target.name.endswith('_placed'):
                asinh_scale = PLACED_RIDE_SHOP_COUNT_SCALE
            if asinh_scale is not None:
                self._record_observation_asinh(target.name, values[target.name], asinh_scale, self.values_vec[i])
            if not (-5 <= self.values_vec[i] <= 5): # and not (target.norm or target.asinh):
                print(f"Warning: values_vec for target {target.name} is {self.values_vec[i]} (raw value: {values[target.name]})")

        self.__update_values_roll_stats(self.cur_day // 7)

        return values

    ## STEP

    def _send_run_sim(self, num_ticks):
        return self.bridge.send_action("run_sim", num_ticks=num_ticks, collect_path_crowding=1)

    def _run_simulation(self, num_ticks=NUM_TICKS_PER_WEEK):
        assert num_ticks > 0
        result = self._send_run_sim(num_ticks)
        result = result.decode('utf-8')
        # OpenRCT2 samples at tick zero and every 32 ticks within each run.
        self.visit_count_samples = (num_ticks + VISIT_COUNT_SAMPLE_INTERVAL - 1) // VISIT_COUNT_SAMPLE_INTERVAL

        if self.sim_result is None:
            if result.startswith('lost'):
                self.sim_result = 'lost'
                self.just_reached_objective_timelimit = True
            elif result.startswith('won'):
                self.sim_result = 'won'
                self.just_reached_objective_timelimit = True
            else:
                assert result.startswith('done'), f"Unexpected result: {result}"
        else:
            # already won or lost -- don't update again
            if not result.startswith(self.sim_result):
                print(f"Already {self.sim_result}; but now {result}")
            assert any(result.startswith(x) for x in ['lost', 'won', 'done']), f"Unexpected result: {result}"
        
        for ride in self.ride_list:
            ride.price_change_pending = False

    def update_target_errors(self):
        # Build the effective active targets for this step.
        effective_targets = []
        for target in self.target_ranges:
            if not target.active:
                continue

            if target.reward_on_win and (not self.just_reached_objective_timelimit):
                continue

            if target.terminal_only and not self.sim_done:
                continue

            effective_targets.append(target)

        self.errors = {}
        self.on_win_errors = {}
        EPS = 1e-9

        for target in effective_targets:
            assert target.min_val < target.max_val
            name = target.name

            # raw values
            actual_raw = float(self.values[name])
            goal_raw = float(self.targets[name])

            # For uncapped metrics, only clamp to bounds if the goal is exactly at that bound.
            # (We no longer clamp overshoot-to-goal; overshoot should yield zero shortfall.)
            if target.uncapped:
                if actual_raw > target.max_val and goal_raw == target.max_val:
                    if name not in ['park_rating', 'ride_type_evenness'] and 'thoughts' not in name:
                        print("Uncapped target exceeded max:", name, actual_raw, goal_raw, "-- setting to max:", target.max_val)
                    actual_raw = target.max_val
                elif actual_raw < target.min_val and goal_raw == target.min_val:
                    print("Uncapped target below min:", name, actual_raw, goal_raw, "-- setting to min:", target.min_val)
                    actual_raw = target.min_val
            else:
                # Bounded metrics: clamp both goal and actual to the declared range
                if actual_raw < target.min_val or actual_raw > target.max_val:
                    clamped = max(target.min_val, min(target.max_val, actual_raw))
                    print(f"[clamp-bounded-actual] {name}: {actual_raw} -> {clamped} in [{target.min_val}, {target.max_val}]")
                    actual_raw = clamped
                if goal_raw < target.min_val or goal_raw > target.max_val:
                    clamped_g = max(target.min_val, min(target.max_val, goal_raw))
                    print(f"[clamp-bounded-goal]   {name}: {goal_raw} -> {clamped_g} in [{target.min_val}, {target.max_val}]")
                    goal_raw = clamped_g

            # --------- Goal-relative shortfall for maximize+uncapped ---------
            if target.maximize and target.uncapped:
                # 0 if actual >= goal; 1 if actual == min; linear in between (per-episode scale)
                denom = max(EPS, goal_raw - target.min_val)
                error = 0.0 if actual_raw >= goal_raw else (goal_raw - actual_raw) / denom

                # Keep your safety clamp convention
                if not (-MAX_VALUE <= error <= MAX_VALUE):
                    print(f"Error: {name} maximize+uncapped error out of range: {error}. Setting within {-MAX_VALUE, MAX_VALUE}.")
                    error = max(-MAX_VALUE, min(MAX_VALUE, error))

            # --------- Normalized absolute difference for bounded/other targets ---------
            else:
                rng = max(EPS, target.max_val - target.min_val)
                target_val = (goal_raw   - target.min_val) / rng
                actual_val = (actual_raw - target.min_val) / rng

                if not (-MAX_VALUE <= target_val <= MAX_VALUE):
                    print(f"Error: {name} target out of range: {target_val}. Setting within {-MAX_VALUE, MAX_VALUE}.")
                    target_val = max(-MAX_VALUE, min(MAX_VALUE, target_val))
                if not (-MAX_VALUE <= actual_val <= MAX_VALUE):
                    print(f"Error: {name} out of range: {actual_val}. Setting within {-MAX_VALUE, MAX_VALUE}.")
                    actual_val = max(-MAX_VALUE, min(MAX_VALUE, actual_val))

                error = abs(target_val - actual_val)

            if target.reward_on_win:
                self.on_win_errors[name] = error
            else:
                self.errors[name] = error

        if self.just_reached_objective_timelimit:
            self.just_reached_objective_timelimit = False

    def _log_state(self):
        LOG_FOLDER = f'{BASE_DIR}/state_logs'
        os.makedirs(LOG_FOLDER, exist_ok=True)
        # get random fname.
        while True:
            num = random.randint(0, 1000000)
            fname = os.path.join(LOG_FOLDER, f'state_{self.worker_index}_{self.cur_day}_{num}.pkl')
            abs_fname = os.path.abspath(fname)
            if not os.path.exists(abs_fname):
                break

        # save all attributes of current class.
        CSV_WRITER_TYPE = type(csv.writer(io.StringIO()))
        data = vars(self)
        data = {k: v for k, v in data.items() if not callable(v) and k not in ['bridge'] and not isinstance(v, (io.IOBase, CSV_WRITER_TYPE))}
        pickle.dump(data, open(abs_fname, 'wb'))

        print("Saved logs to", abs_fname)

    def step(self, action):
        if self.sim_done:
            raise RuntimeError("Episode has ended; call reset() before taking another action")
        if self.baseline:
            # override action with baseline
            action = self.get_baseline_action(self.cur_step, self.baseline_objective)
        transaction_result = self.bridge.send_action("begin_step")
        assert transaction_result.rstrip(b"\x00") == b"ready", f"Could not begin OpenRCT2 step transaction: {transaction_result}"
        try:
            result = self._apply_action(action)
            unexpected_cash_result = None
            if result['err_no'] == 4:
                unexpected_cash_result = result
                if 'build' in self.last_parallel_action_results:
                    build_result = self.last_parallel_action_results['build']
                    if build_result['err_no'] == 4:
                        unexpected_cash_result = build_result
                    else:
                        unexpected_cash_result = None
                else:
                    unexpected_cash_result = None
            if unexpected_cash_result is not None:
                ride_data = self.ride_types[action['type']]
                print(f"Not enough money, even though this ride was marked as affordable: {action}")
                print(f"Ride: {ride_data}")
                price_data = self.ride_prices[ride_data.game_ride_type]
                prices = list(price_data.values()) if isinstance(price_data, dict) else [price_data]
                if prices:
                    print(f"Price: min={min(prices):.2f}, mean={np.mean(prices):.2f}, max={max(prices):.2f}")
                else:
                    print("Price: min=N/A, mean=N/A, max=N/A")
                print(f"Cash and loan: {self.values['cash']}, {self.values['loan']}, {self.values['cash_and_loan']}")
                print(f"Result: {unexpected_cash_result}")

            self._run_simulation()
            self.prev_values = dict(self.values)
            if self.lean:
                self._update_baseline_state()
                self._fix_baseline_action_mask()
            else:
                self.prev_thought_counts = dict(self.thought_counts)
                self.values = self._get_values()
                self.update_target_errors()
                self._fix_action_mask()
        finally:
            # A timeout closes the bridge and terminates the engine. Preserve that
            # exception instead of replacing it with an assertion on a dead socket.
            if self.bridge.bound:
                transaction_result = self.bridge.send_action("end_step")
                assert transaction_result.rstrip(b"\x00") == b"done", f"Could not end OpenRCT2 step transaction: {transaction_result}"

        if self.lean:
            self.cur_step += 1
            return self.sim_done

        terminated, truncated, reward = self.get_done_and_reward(action)
        observation = self._get_obs()
        info = self._get_info()
        info['action_applied'] = result['err_no'] == 0
        info['action_results'] = {
            mode_name: dict(mode_result)
            for mode_name, mode_result in self.last_parallel_action_results.items()
        }
        info['staff_action_applied'] = self.last_staff_action_result['err_no'] == 0
        self.cur_step += 1
        
        #if self.training and random.random() < 0.05:
        #    self._log_state()

        return observation, reward, terminated, truncated, info

    # Reward

    def set_constraint_multipliers(self, constraint, constraint_multipliers):
        assert constraint in CONSTRAINT_MODES
        assert isinstance(constraint_multipliers, dict)
        assert set(constraint_multipliers) == set(CONSTRAINT_MODES[constraint])
        normalized_multipliers = {}
        for mode, value in constraint_multipliers.items():
            # Worker recreation and checkpoint broadcasts must not override a
            # fixed-lambda experiment with an older controller value.
            multiplier = self.constraint_initial_multiplier if self.use_fixed_constraint_multiplier else float(value)
            assert 0.0 <= multiplier <= self.constraint_max_multiplier
            normalized_multipliers[mode] = multiplier
        self.constraint_multipliers.update(normalized_multipliers)

    def __constraint_failure_cost(self):
        won_objective = float(self.values["won_objective"])
        assert 0.0 <= won_objective <= 1.0
        terminal_failure = float(self.sim_done and won_objective < 0.5)
        if not self.use_constraint_potential_failure_shaping:
            return terminal_failure

        if self.objective_type == OBJECTIVE_GUESTS_BY:
            target, metric = self.objective_num_guests, "num_guests"
        else:
            assert self.objective_type == OBJECTIVE_MONTHLY_RIDE_INCOME
            target, metric = self.objective_currency, "monthly_ride_income"
        previous = objective_failure_potential(self.objective_type, target, self.prev_values[metric], episode_done=False)
        current = objective_failure_potential(self.objective_type, target, self.values[metric], episode_done=self.sim_done)
        return terminal_failure + current - previous

    def __constraint_reward_signals(self, constraint, mode, delta_days):
        assert mode in CONSTRAINT_MODES[constraint]
        assert delta_days > 0.0 and self.deadline_days > 0.0
        assert self.constraint_objective_scale > 0.0
        signal = self.values[CONSTRAINT_TARGET_NAMES[constraint]]
        exposure = min(max(signal, 0.0), 1.0) * delta_days / self.deadline_days
        direction = -1.0 if mode.startswith("low_") else 1.0
        reward = direction * self.constraint_objective_scale * exposure
        if constraint == 'litter':
            reward *= self.litter_reward_multiplier
        elif constraint == 'pricing':
            reward *= self.pricing_reward_multiplier
        elif constraint == 'guest_happiness':
            reward *= self.guest_happiness_reward_multiplier
        return reward, exposure

    def __primary_reward(self):
        reward = 0.0
        if "base" in self.config_combo_name:
            if self.objective_type == OBJECTIVE_GUESTS_BY:
                reward = goal_capped_progress_reward(self.prev_values["num_guests"], self.values["num_guests"], self.objective_num_guests, MAX_NUM_GUESTS)
            else:
                assert self.objective_type == OBJECTIVE_MONTHLY_RIDE_INCOME
                previous_income = self.best_objective_monthly_ride_income
                current_income = max(previous_income, float(self.values["monthly_ride_income"]))
                reward = goal_capped_progress_reward(previous_income, current_income, self.objective_currency, SCENARIO_INCOME_OBJECTIVE_MAX * OPENRCT2_MONEY_SCALE)
                self.best_objective_monthly_ride_income = current_income

        reward *= self.goal_primary_reward_scale
        if self.sim_done:
            reward += self.terminal_objective_success_bonus * float(self.values["won_objective"])
        return reward

    def __update_constraint_reward_state(self, constraint, mode, reward, exposure, failure_cost):
        failure_penalty = -self.constraint_multipliers[mode] * failure_cost
        self.constraint_episode_objective_days_fractions[constraint] += exposure
        self.constraint_episode_rewards[constraint] += reward
        self.constraint_last_objective_rewards[constraint] = reward
        self.constraint_last_failure_costs[constraint] = failure_cost
        self.constraint_last_failure_penalties[constraint] = failure_penalty

    def get_done_and_reward(self, action):
        self.scenario_objective_reward = 0.0
        for constraint in CONSTRAINT_MODES:
            self.constraint_last_objective_rewards[constraint] = 0.0
            self.constraint_last_failure_costs[constraint] = 0.0
            self.constraint_last_failure_penalties[constraint] = 0.0

        delta_days = float(self.cur_day) - float(self.prev_day)
        if delta_days <= 0.0:
            return self.sim_done, False, 0.0

        self.scenario_objective_reward = self.__primary_reward()
        active_constraints = [(constraint, mode) for constraint, mode in self.constraint_modes.items() if mode is not None]
        if not active_constraints:
            return self.sim_done, False, float(self.scenario_objective_reward)

        failure_cost = self.__constraint_failure_cost()
        total_reward = 0.0
        for constraint, mode in active_constraints:
            reward, exposure = self.__constraint_reward_signals(constraint, mode, delta_days)
            self.__update_constraint_reward_state(constraint, mode, reward, exposure, failure_cost)
            total_reward += reward
        return self.sim_done, False, float(total_reward)
