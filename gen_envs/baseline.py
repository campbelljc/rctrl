## rctrl

import json

import numpy as np

from gen_envs.consts import (
    MARKETING_CAMPAIGN_TYPES, MODE_ACTIONS, MODES, PARK_ADVERTISING,
    PRICE_BINS, QUEUE_LINE_LENGTH_BINS, STAFF_TYPES,
)
from gen_envs.openrct2.ride_types import BASELINE_RIDE_TYPE_PICK_RATES


BASELINE_PARAMETERS = {
    "guests": {
        "build_step_modulus": 1,
        "hire_step_modulus": 2,
        "marketing_step_modulus": 3,
        "marketing_strategy": "round_robin",
        "handyman_guest_ratio": 100,
        "mechanic_guest_ratio": 150,
        "security_guest_ratio": 150,
        "entertainer_guest_ratio": 50,
        "price": 2,
        "queue_line_length": 1,
        "hire_selection_strategy": "largest_ratio_excess",
        "ride_selection_strategy": "weighted",
    },
    "income": {
        "build_step_modulus": 1,
        "hire_step_modulus": 3,
        "marketing_step_modulus": 6,
        "marketing_strategy": "ride_only",
        "handyman_guest_ratio": 100,
        "mechanic_guest_ratio": 50,
        "security_guest_ratio": 50,
        "entertainer_guest_ratio": 50,
        "price": 2,
        "queue_line_length": 2,
        "hire_selection_strategy": "first_valid",
        "ride_selection_strategy": "weighted",
    },
}


class BaselineMixin:
    """Random and tuned baseline policies for RCTEnv."""

    _baseline_pending_action = None

    def _configure_baseline(self, config):
        self.lean = False
        self.baseline = config.get('baseline', False)
        self.baseline_random = config.get('baseline_random', False)
        self.baseline_objective = config.get('baseline_objective', 'guests')
        assert self.baseline_objective in BASELINE_PARAMETERS

    def _reset_baseline(self):
        self._baseline_pending_action = None
        self._baseline_marketing_cursor = 0

    def __get_random_baseline_action(self):
        def sample_random_baseline_option(valid_options):
            valid_options = list(valid_options)
            assert len(valid_options) > 0
            option = valid_options[self.rng.randint(0, len(valid_options) - 1)]
            return None if option is None else int(option)

        price_change_slots = np.flatnonzero(self.price_changeable_rides)
        valid_hire_types = np.flatnonzero(self.valid_employee_types_hire)
        valid_fire_types = np.flatnonzero(self.valid_employee_types_fire)

        valid_modes = [MODES[mode_name] for mode_name in ('build', 'marketing', 'hire', 'fire') if self.valid_modes[MODES[mode_name], MODE_ACTIONS['apply']]]
        valid_modes.append(None)
        if self.valid_modes[MODES['price_change'], MODE_ACTIONS['apply']]:
            valid_modes.append(MODES['price_change'])

        mode = sample_random_baseline_option(valid_modes)
        action = {
            'ride_slot': 0,
            'marketing_campaign_type': 0,
            'mode': mode,
            'position': 0,
            'price': self.rng.randint(0, len(PRICE_BINS) - 1),
            'queue_line_length': self.rng.randint(0, len(QUEUE_LINE_LENGTH_BINS) - 1),
            'type': 0,
            'employee_type': 0,
        }

        if mode == MODES['build']:
            type_idx = sample_random_baseline_option(np.flatnonzero(self.valid_build_types))
            valid_positions = np.flatnonzero(self.valid_positions_for_type[type_idx])
            action['type'] = type_idx
            action['position'] = sample_random_baseline_option(valid_positions)
            action['queue_line_length'] = sample_random_baseline_option(np.flatnonzero(self.valid_queue_lengths[type_idx]))
        elif mode == MODES['marketing']:
            campaign_type = sample_random_baseline_option(np.flatnonzero(self.valid_marketing_campaigns))
            action['marketing_campaign_type'] = campaign_type
            if campaign_type != PARK_ADVERTISING:
                marketing_slots = np.flatnonzero(self.marketing_ride_masks[campaign_type])
                action['ride_slot'] = sample_random_baseline_option(marketing_slots)
        elif mode == MODES['hire']:
            action['employee_type'] = sample_random_baseline_option(valid_hire_types)
        elif mode == MODES['fire']:
            action['employee_type'] = sample_random_baseline_option(valid_fire_types)
        elif mode == MODES['price_change']:
            action['ride_slot'] = sample_random_baseline_option(price_change_slots)

        return {
            **{f'{mode_name}_action': int(mode == MODES[mode_name]) for mode_name in MODES}, 'fire_employee_type': int(action['employee_type']),
            'hire_employee_type': int(action['employee_type']),
            'marketing_ride_slot': int(action['ride_slot']),
            'marketing_campaign_type': int(action['marketing_campaign_type']),
            'position': int(action['position']),
            'price': int(action['price']),
            'price_change_price': int(action['price']),
            'price_change_ride_slot': int(action['ride_slot']),
            'queue_line_length': int(action['queue_line_length']),
            'type': int(action['type']),
        }

    def _select_baseline_build(self, rng, ride_selection_strategy, queue_line_length):
        if not np.any(self.valid_build_types):
            return {'build_action': MODE_ACTIONS['no-op']}
        valid_type_indices = np.flatnonzero(self.valid_build_types)
        valid_type_pick_rates = np.array([BASELINE_RIDE_TYPE_PICK_RATES[self.ride_types[index].name] for index in valid_type_indices], dtype=np.float64)
        if ride_selection_strategy == "weighted":
            valid_type_probabilities = valid_type_pick_rates / np.sum(valid_type_pick_rates)
            type_idx = rng.choices(valid_type_indices.tolist(), weights=valid_type_probabilities.tolist(), k=1)[0]
        elif ride_selection_strategy == "uniform":
            type_idx = int(valid_type_indices[rng.randint(0, len(valid_type_indices) - 1)])
        elif ride_selection_strategy == "highest_pick_rate":
            type_idx = int(valid_type_indices[np.argmax(valid_type_pick_rates)])

        type_pos_mask = self.valid_positions_for_type[type_idx]
        valid_positions = np.argwhere(type_pos_mask)
        pos_idx = int(valid_positions[rng.randint(0, len(valid_positions) - 1)][0])
        affordable_queues = np.flatnonzero(self.valid_queue_lengths[type_idx])
        assert len(affordable_queues) > 0
        queue_line_length = int(affordable_queues[affordable_queues <= queue_line_length][-1])

        return {'build_action': MODE_ACTIONS['apply'], 'type': int(type_idx),
                'position': int(pos_idx), 'queue_line_length': int(queue_line_length)}

    def _select_baseline_marketing(self, rng, marketing_strategy):
        if marketing_strategy == "round_robin":
            campaign_order = [
                (self._baseline_marketing_cursor + offset) % len(MARKETING_CAMPAIGN_TYPES)
                for offset in range(len(MARKETING_CAMPAIGN_TYPES))
            ]
        else:
            campaign_order = [{"ride_only": 0, "park_only": PARK_ADVERTISING, "free_ride_only": 2}[marketing_strategy]]
        for campaign_type in campaign_order:
            if not self.valid_marketing_campaigns[campaign_type]:
                continue
            marketing_ride_slot = 0
            if campaign_type != PARK_ADVERTISING:
                marketing_slots = np.flatnonzero(self.marketing_ride_masks[campaign_type])
                marketing_ride_slot = int(marketing_slots[rng.randint(0, len(marketing_slots) - 1)])
            return {'marketing_action': MODE_ACTIONS['apply'], 'marketing_campaign_type': int(campaign_type),
                    'marketing_ride_slot': marketing_ride_slot}
        return {'marketing_action': MODE_ACTIONS['no-op']}

    def make_baseline_action(self, rng, build_step_modulus, hire_step_modulus, marketing_step_modulus, handyman_guest_ratio, mechanic_guest_ratio, security_guest_ratio, entertainer_guest_ratio, price, queue_line_length, hire_selection_strategy, ride_selection_strategy, marketing_strategy, step):
        assert marketing_strategy in ["off", "ride_only", "park_only", "free_ride_only", "round_robin"]
        assert marketing_step_modulus > 0
        assert hire_selection_strategy in ["first_valid", "largest_ratio_excess", "round_robin"]
        assert ride_selection_strategy in ["weighted", "uniform", "highest_pick_rate"]

        pos_idx = 0
        type_idx = 0
        employee_type_idx = 0
        marketing_ride_slot = 0
        marketing_campaign_type = 0

        num_guests = float(self.values["num_guests"])
        cash_ok_for_hire = self.values["cash_and_loan"] >= 4000
        worker_order = [name for name, _ in sorted(STAFF_TYPES.items(), key=lambda item: item[1])]
        can_hire_by_type = np.full(len(worker_order), cash_ok_for_hire, dtype=bool)
        need_hire_by_type = np.array([
            (self.num_workers["handyman"] == 0) or (num_guests // max(1, self.num_workers["handyman"]) > handyman_guest_ratio),
            (self.num_workers["mechanic"] == 0) or (num_guests // max(1, self.num_workers["mechanic"]) > mechanic_guest_ratio),
            (self.num_workers["security"] == 0) or (num_guests // max(1, self.num_workers["security"]) > security_guest_ratio),
            (self.num_workers["entertainer"] == 0) or (num_guests // max(1, self.num_workers["entertainer"]) > entertainer_guest_ratio)
        ], dtype=bool)
        valid_hire_types = can_hire_by_type & need_hire_by_type

        should_build = np.any(self.valid_build_types) and step % build_step_modulus == 0
        should_hire = step % hire_step_modulus == 0 and not self.use_cheats and np.any(valid_hire_types)

        requested_queue_line_length = queue_line_length
        if should_build:
            build = self._select_baseline_build(rng, ride_selection_strategy, queue_line_length)
            type_idx = build['type']
            pos_idx = build['position']
            queue_line_length = build['queue_line_length']

        should_market = False
        wants_marketing = marketing_strategy != "off" and step % marketing_step_modulus == 0
        if wants_marketing:
            marketing = self._select_baseline_marketing(rng, marketing_strategy)
            should_market = marketing['marketing_action'] == MODE_ACTIONS['apply']
            if should_market:
                marketing_campaign_type = marketing['marketing_campaign_type']
                marketing_ride_slot = marketing['marketing_ride_slot']

        if should_hire:
            valid_hire_indices = np.flatnonzero(valid_hire_types)
            if hire_selection_strategy == "first_valid":
                employee_type_idx = int(valid_hire_indices[0])
            elif hire_selection_strategy == "largest_ratio_excess":
                worker_counts = np.array([self.num_workers[worker_type] for worker_type in worker_order], dtype=np.float64)
                ratio_thresholds = np.array([handyman_guest_ratio, mechanic_guest_ratio, security_guest_ratio, entertainer_guest_ratio], dtype=np.float64)
                ratio_excess = (num_guests / np.maximum(1.0, worker_counts)) - ratio_thresholds
                ratio_excess[worker_counts == 0] = np.inf
                ratio_excess[~valid_hire_types] = -np.inf
                employee_type_idx = int(np.argmax(ratio_excess))
            elif hire_selection_strategy == "round_robin":
                round_robin_start = (step // hire_step_modulus) % len(worker_order)
                for offset in range(len(worker_order)):
                    candidate = (round_robin_start + offset) % len(worker_order)
                    if valid_hire_types[candidate]:
                        employee_type_idx = candidate
                        break

        action = {
            "build_action": MODE_ACTIONS["apply"] if should_build else MODE_ACTIONS["no-op"],
            "fire_action": MODE_ACTIONS["no-op"],
            "fire_employee_type": 0,
            "hire_action": MODE_ACTIONS["apply"] if should_hire else MODE_ACTIONS["no-op"],
            "hire_employee_type": int(employee_type_idx),
            "marketing_action": MODE_ACTIONS["apply"] if should_market else MODE_ACTIONS["no-op"],
            "marketing_ride_slot": int(marketing_ride_slot),
            "marketing_campaign_type": int(marketing_campaign_type),
            "position": int(pos_idx),
            "price": int(price),
            "price_change_action": MODE_ACTIONS["no-op"],
            "price_change_price": 1,
            "price_change_ride_slot": 0,
            "queue_line_length": int(queue_line_length),
            "type": int(type_idx),
        }

        self._baseline_pending_action = None
        if should_build and wants_marketing:
            # Keep controller-only context out of the public action space. The
            # second choice is refreshed when this action is actually applied.
            self._baseline_pending_action = {
                'action': action, 'rng': rng, 'build_first': rng.randint(0, 1) == 0,
                'ride_selection_strategy': ride_selection_strategy,
                'queue_line_length': requested_queue_line_length,
                'marketing_strategy': marketing_strategy,
            }
        return action

    def get_baseline_action(self, step, objective="guests"):
        assert objective in BASELINE_PARAMETERS
        if self.baseline_random:
            return self.__get_random_baseline_action()

        return self.make_baseline_action(rng=self.rng, step=step, **BASELINE_PARAMETERS[objective])

    def _take_baseline_context(self, action):
        baseline_context = self._baseline_pending_action
        self._baseline_pending_action = None
        if baseline_context is not None and baseline_context['action'] is action:
            return baseline_context
        return None

    def _refresh_baseline_action(self, action, mode_name, baseline_context):
        # The first action has finished (including paths or a failed
        # placement). Select the second using the actual remaining funds.
        game_state = json.loads(self.bridge.send_action("get_state"))
        self.values = {**self.values, **{
            key: float(game_state[key]) for key in ('cash', 'loan', 'cash_and_loan')
        }}
        if mode_name == 'marketing':
            self._update_marketing_action_masks()
            action.update(self._select_baseline_marketing(
                baseline_context['rng'], baseline_context['marketing_strategy']))
            parameters = {'campaign_type': int(action['marketing_campaign_type'])}
            if action['marketing_action'] == MODE_ACTIONS['apply'] and parameters['campaign_type'] != PARK_ADVERTISING:
                rides_sorted = self._get_sorted_rides_for_slots()
                parameters['ride'] = rides_sorted[int(action['marketing_ride_slot'])]
        else:
            self._refresh_build_masks()
            action.update(self._select_baseline_build(
                baseline_context['rng'], baseline_context['ride_selection_strategy'],
                baseline_context['queue_line_length']))
            parameters = {key: int(action[key]) for key in ('position', 'price', 'queue_line_length', 'type')}
        return parameters

    def _update_baseline_state(self):
        # refresh only the state needed by the baseline controller.

        game_state, time_values = self._read_game_state_and_time()
        self.values = {
            "cash": float(game_state["cash"]),
            "loan": float(game_state["loan"]),
            "cash_and_loan": float(game_state["cash_and_loan"]),
            "num_guests": float(game_state["num_guests"]),
            "monthly_ride_income": float(game_state["monthly_ride_income"]),
            **time_values,
        }
        self.values.update(self._update_campaign_stats(game_state))
        self._update_researched_rides()

        if self.cur_month >= self.objective_num_months:
            self.sim_done = True
            if self.sim_result is None:
                self.sim_result = "lost"
                self.just_reached_objective_timelimit = True
                self.objective_result[:] = [1, 0, 0]

        if self.sim_result is not None and not self.training:
            self.sim_done = True

        if self.sim_result == "lost":
            self.objective_result[:] = [1, 0, 0]
        elif self.sim_result == "won":
            self.objective_result[:] = [0, 1, 0]
        else:
            self.objective_result[:] = [0, 0, 1]

    def _fix_baseline_action_mask(self):
        self._refresh_build_masks(refresh_positions=self._position_type_mask_dirty)
        if self.baseline_random:
            self._update_mode_action_masks()
        else:
            self._update_marketing_action_masks()
