## rctrl

import numpy as np
import gymnasium as gym

from ray.rllib.utils.annotations import override
from ray.rllib.core.distribution.distribution import Distribution
from ray.rllib.utils.framework import try_import_torch
torch, _ = try_import_torch()

from gen_envs.consts import *

class RideDistribution(Distribution):
    _park_modes = (MODES['build'], MODES['marketing'], MODES['price_change'])

    def __init__(self, inputs, deterministic=False):
        super().__init__()
        
        if "position_logits" not in inputs:
            # for non-spatial ablations, we will sample from uniform dist.
            inputs = dict(inputs)
            inputs["position_logits"] = inputs["mode_logits"].new_zeros(inputs["position_mask"].shape)
        
        self.inputs = inputs
        self.deterministic = deterministic
        self.batch_shape = inputs["mode_logits"].shape[:-2]
        self.position_category_mask = self._flatten(inputs["position_category_mask"]).bool()
        self.position_category = self._flatten(inputs["position_category"]).long()
        
        # to store distributions to avoid re-doing calculations.
        self._build_distribution_cache = None
        self._staff_distribution_cache = None

        # logits
        self.mode_logits = self._flatten(inputs["mode_logits"])
        self.employee_logits = self._flatten(inputs["employee_logits"])
        self.position_logits = self._flatten(inputs["position_logits"])
        self.price_change_slot_logits = self._flatten(inputs["price_change_slot_logits"])
        self.price_build_logits = self._flatten(inputs["price_build_logits"])
        self.queue_logits = self._flatten(inputs["queue_logits"])
        self.ride_slot_logits = self._flatten(inputs["ride_slot_logits"])
        self.type_logits = self._flatten(inputs["type_logits"])
        self.marketing_campaign_logits = self._flatten(inputs["marketing_campaign_logits"])

        # masks
        self.mode_mask = self._flatten(inputs["mode_mask"]).bool()
        self.employee_fire_mask = self._flatten(inputs["employee_fire_mask"]).bool()
        self.employee_hire_mask = self._flatten(inputs["employee_hire_mask"]).bool()
        self.ride_slot_marketing_mask = self._flatten(inputs["ride_slot_marketing_mask"]).bool()
        self.marketing_campaign_mask = self._flatten(inputs["marketing_campaign_mask"]).bool()
        self.ride_slot_price_change_mask = self._flatten(inputs["ride_slot_price_change_mask"]).bool()
        self.type_mask = self._flatten(inputs["type_mask"]).bool()
        self.queue_mask = self._flatten(inputs["queue_mask"]).bool()

        # shapes
        self.T = self.type_logits.shape[-1]
        self.POS = self.position_logits.shape[-1]
        self.PRICE = self.price_build_logits.shape[-1]
        self.QUEUE = self.queue_logits.shape[-1]
        self.EMPLOYEE_TYPE = self.employee_logits.shape[-1]
        self.R = self.ride_slot_logits.shape[-1]


    ## HELPERS

    @classmethod
    @override(Distribution)
    def from_logits(cls, logits, **kwargs):
        return cls(logits, **kwargs)
    
    def _flatten(self, values):
        return values.reshape(-1, *values.shape[len(self.batch_shape):])

    @staticmethod
    def _categorical(logits):
        return torch.distributions.Categorical(logits=logits, validate_args=False)

    @staticmethod
    def _categorical_distribution_kl(old, new):
        # Categorical KL checks new.probs == 0, which also catches floating
        # point underflow for finite logits. Keep the log-domain ratio instead
        # so sharp policies retain finite KL and its corrective gradient.
        # Zero old mass contributes nothing, including shared -inf masks.
        log_ratio = (old.logits - new.logits).masked_fill(old.probs == 0, 0.0)
        return (old.probs * log_ratio).sum(dim=-1)

    @staticmethod
    def _categorical_kl(old_logits, new_logits):
        old = torch.distributions.Categorical(logits=old_logits, validate_args=False)
        new = torch.distributions.Categorical(logits=new_logits, validate_args=False)
        return RideDistribution._categorical_distribution_kl(old, new)

    @staticmethod
    def _safe_mask(mask):
        return mask | ~mask.any(dim=-1, keepdim=True)

    @classmethod
    def _masked(cls, logits, mask):
        return logits.masked_fill(~cls._safe_mask(mask), -1e9)

    @staticmethod
    def _gather_bank(bank, indices):
        rows = torch.arange(indices.shape[0], device=indices.device)
        return bank[rows, indices.long()]

    def _choose(self, logits):
        if self.deterministic:
            return torch.argmax(logits, dim=-1)
        return self._categorical(logits).sample()

    def _masked_position_logits(self, ride_type):
        logits = self.position_logits
        if logits.ndim == 3:
            logits = self._gather_bank(logits, ride_type)
        category = self._gather_bank(self.position_category, ride_type)
        return self._masked(logits, self._gather_bank(self.position_category_mask, category))

    def _masked_price_change_slots(self):
        return self._masked(self.ride_slot_logits[:, 1], self.ride_slot_price_change_mask)

    def _masked_marketing_ride_bank(self):
        logits = torch.stack([
            self.ride_slot_logits[:, 0],
            torch.zeros_like(self.ride_slot_logits[:, 0]),
            self.ride_slot_logits[:, 2],
        ], dim=1)
        return self._masked(logits, self.ride_slot_marketing_mask) # [batch, campaign type, ride slot]

    def _get_ride_type_weight_per_campaign_type(self):
        probabilities = torch.softmax(self._masked(self.marketing_campaign_logits, self.marketing_campaign_mask), dim=-1)
        has_target = probabilities.new_tensor([1.0, 0.0, 1.0])
        return probabilities * has_target

    def _staff_distribution(self):
        if self._staff_distribution_cache is not None:
            return self._staff_distribution_cache

        # make a list of (hire, fire) combinations, except hiring/firing same type.
        # (0, 0) means no hire/fire. 21 combinations total (four employee types)
        choices = torch.tensor([
            (hire, fire)
            for hire in range(self.EMPLOYEE_TYPE + 1)
            for fire in range(self.EMPLOYEE_TYPE + 1)
            if hire != fire or hire == 0
        ], device=self.mode_logits.device)

        # log probs of hiring/not hiring and of firing/not firing this step.
        staff_modes = [MODES['hire'], MODES['fire']]
        mode_mask = self.mode_mask[:, staff_modes]
        mode = torch.log_softmax(self._masked(self.mode_logits[:, staff_modes], mode_mask), dim=-1)

        # log probs of hiring/firing particular employee types
        employee_mask = torch.stack([self.employee_hire_mask, self.employee_fire_mask], dim=1)
        employee = torch.log_softmax(self._masked(self.employee_logits, employee_mask), dim=-1)
        noop, apply = MODE_ACTIONS['no-op'], MODE_ACTIONS['apply']
        scores = torch.cat([mode[..., noop, None], mode[..., apply, None] + employee], dim=-1)

        # log probs of (hire, fire) action pairs
        hire, fire = choices.unbind(dim=1)
        joint_logits = scores[:, 0, hire] + scores[:, 1, fire]

        mode_mask = self._safe_mask(mode_mask)
        allowed = torch.cat([mode_mask[..., noop, None], mode_mask[..., apply, None] & employee_mask], dim=-1)
        mask = allowed[:, 0, hire] & allowed[:, 1, fire]
        assert mask.any(dim=-1).all(), "Staffing masks allow no legal hire/fire pair"
        joint_logits = joint_logits - joint_logits.masked_fill(~mask, -torch.inf).amax(dim=-1, keepdim=True)

        distribution = self._categorical(joint_logits.masked_fill(~mask, -1e9))
        result = distribution, choices, mask
        # A no-grad rollout can be followed by a differentiable logp on this instance.
        if torch.is_grad_enabled() or not (self.mode_logits.requires_grad or self.employee_logits.requires_grad):
            self._staff_distribution_cache = result
        return result

    def staffing_probabilities(self):
        # prob of hiring and of firing.
        distribution, choices, _ = self._staff_distribution()
        return distribution.probs @ (choices > 0).to(distribution.probs.dtype)

    def _staff_logp(self, actions):
        distribution, choices, _ = self._staff_distribution()
        selections = torch.stack([
            torch.where(actions[name + '_action'].reshape(-1) == MODE_ACTIONS['apply'],
                        actions[name + '_employee_type'].reshape(-1).long() + 1, 0)
            for name in ('hire', 'fire')
        ], dim=-1)
        matches = (selections[:, None] == choices).all(dim=-1)
        index = matches.long().argmax(dim=-1)
        return distribution.log_prob(index).masked_fill(~matches.any(dim=-1), -1e9)

    def _staff_statistics(self, other=None):
        distribution, choices, _ = self._staff_distribution()
        # Keep the existing diagnostics: joint hire/fire mode, then employee
        # choices conditional on that mode. Their sum is the exact joint H/KL.
        groups = (choices[:, 0] > 0).long() + 2 * (choices[:, 1] > 0).long()
        membership = groups[None, :] == torch.arange(4, device=groups.device)[:, None]
        logits = distribution.logits[:, None].masked_fill(~membership[None], -1e9)
        mode = self._categorical(torch.logsumexp(logits, dim=-1))
        conditional = self._categorical(logits)
        if other is None:
            mode_term = mode.entropy()
            employee_terms = conditional.entropy()
        else:
            other_distribution, _, _ = other._staff_distribution()
            other_logits = other_distribution.logits[:, None].masked_fill(~membership[None], -1e9)
            other_mode = self._categorical(torch.logsumexp(other_logits, dim=-1))
            mode_term = self._categorical_distribution_kl(mode, other_mode)
            employee_terms = self._categorical_distribution_kl(conditional, self._categorical(other_logits))
        employee_term = torch.where(mode.probs > 0, mode.probs * employee_terms, 0.0).sum(dim=-1)
        return mode_term, employee_term

    @staticmethod
    def _budget_branch(marketing_action, campaign_type):
        marketing = marketing_action.reshape(-1).long()
        campaign = campaign_type.reshape(-1).long()
        return torch.where(marketing == MODE_ACTIONS["apply"], campaign + 1, torch.zeros_like(campaign))

    def _budget_branch_logp(self):
        mode = torch.log_softmax(self._masked(self.mode_logits, self.mode_mask)[:, MODES["marketing"]], dim=-1)
        campaign = torch.log_softmax(self._masked(self.marketing_campaign_logits, self.marketing_campaign_mask), dim=-1)
        return torch.cat([mode[:, MODE_ACTIONS["no-op"]:MODE_ACTIONS["no-op"]+1],
                          mode[:, MODE_ACTIONS["apply"]:MODE_ACTIONS["apply"]+1] + campaign], dim=-1)

    def _selected_build_logits(self, branch):
        """Gather the build choices available after each row's marketing decision."""
        def selected(name):
            return self._gather_bank(self._flatten(self.inputs["budget_" + name]), branch)

        return {
            "mode": self._masked(self.mode_logits[:, MODES["build"]], selected("build_mode_mask").bool()),
            "type": self._masked(selected("type_logits"), selected("type_mask").bool()),
            "price": selected("price_build_logits"),
            "queue": self._masked(selected("queue_logits"), selected("queue_mask").bool()),
        }

    def build_type_logits_and_mask(self, actions):
        branch = self._budget_branch(actions["marketing_action"], actions["marketing_campaign_type"])
        shape = (*self.batch_shape, self.T)
        logits = self._gather_bank(self._flatten(self.inputs["budget_type_logits"]), branch)
        mask = self._gather_bank(self._flatten(self.inputs["budget_type_mask"]), branch)
        return logits.reshape(shape), mask.reshape(shape)

    def _build_distributions(self):
        if self._build_distribution_cache is not None:
            return self._build_distribution_cache
        build_mask = self._flatten(self.inputs["budget_build_mode_mask"])
        mode = self._masked(self.mode_logits[:, None, MODES["build"]], build_mask)
        ride_type = self._masked(self._flatten(self.inputs["budget_type_logits"]), self._flatten(self.inputs["budget_type_mask"]))
        price = self._flatten(self.inputs["budget_price_build_logits"])
        queue = self._masked(self._flatten(self.inputs["budget_queue_logits"]), self._flatten(self.inputs["budget_queue_mask"]))
        position = self.position_logits[:, None]
        if self.position_logits.ndim == 3:
            mask = torch.gather(self.position_category_mask, 1,
                                self.position_category[:, :, None].expand(-1, -1, self.POS))
            position = self._masked(position, mask[:, None])
        else:
            position = self._masked(position[:, :, None], self.position_category_mask[:, None])
        self._build_distribution_cache = {
            name: self._categorical(logits)
            for name, logits in (("mode", mode), ("type", ride_type), ("price", price), ("queue", queue), ("pos", position))
        }
        return self._build_distribution_cache

    def _build_statistics(self, other=None):
        distributions = self._build_distributions()
        if other is None:
            terms = {name: distribution.entropy() for name, distribution in distributions.items()}
        else:
            other_distributions = other._build_distributions()
            terms = {name: self._categorical_distribution_kl(distribution, other_distributions[name])
                     for name, distribution in distributions.items()}
        probabilities = distributions["type"].probs
        for name in ("price", "queue"):
            terms[name] = (probabilities * terms[name]).sum(dim=-1)
        if self.position_logits.ndim == 3:
            terms["pos"] = (probabilities * terms["pos"]).sum(dim=-1)
        else:
            # Weight each category's spatial distribution by the total
            # probability of its ride types, separately for each budget branch.
            categories = self.position_category[:, None].expand_as(probabilities)
            category_probabilities = probabilities.new_zeros(
                *probabilities.shape[:-1], self.position_category_mask.shape[-2])
            category_probabilities.scatter_add_(-1, categories, probabilities)
            terms["pos"] = torch.where(
                category_probabilities > 0, category_probabilities * terms["pos"], 0.0).sum(dim=-1)
        build_probability = distributions["mode"].probs[..., MODE_ACTIONS['apply']]
        terms.update({name + "_weighted": build_probability * value for name, value in list(terms.items()) if name != "mode"})
        weights = torch.softmax(self._budget_branch_logp(), dim=-1)
        terms = {name: (weights * value).sum(dim=-1) for name, value in terms.items()}
        return terms

    def to_deterministic(self):
        return type(self)(self.inputs, deterministic=True)


    ## SAMPLING

    @override(Distribution)
    def sample(self, *, sample_shape=None, return_logp=False, **kwargs):
        assert sample_shape is None or len(sample_shape) == 0
        marketing = self._choose(self._masked(self.mode_logits, self.mode_mask)[:, MODES["marketing"]])
        campaign = self._choose(self._masked(self.marketing_campaign_logits, self.marketing_campaign_mask))
        branch = self._budget_branch(marketing, campaign)
        build_logits = self._selected_build_logits(branch)
        apply = MODE_ACTIONS['apply']

        build = self._choose(build_logits['mode'])
        ride_type = self._choose(build_logits['type'])
        position = self._choose(self._masked_position_logits(ride_type))
        build_price = self._choose(self._gather_bank(build_logits['price'], ride_type))
        queue = self._choose(self._gather_bank(build_logits['queue'], ride_type))

        marketing_slot = self._choose(self._gather_bank(self._masked_marketing_ride_bank(), campaign))
        price_mode = MODES['price_change']
        price_change = self._choose(self._masked(self.mode_logits[:, price_mode], self.mode_mask[:, price_mode]))
        price_change_slot = self._choose(self._masked_price_change_slots())
        price_change_price = self._choose(self._gather_bank(self.price_change_slot_logits, price_change_slot))
        staff, choices, _ = self._staff_distribution()
        hire, fire = choices[self._choose(staff.logits)].unbind(dim=1)

        zeros = torch.zeros_like(build)
        actions = {
            'build_action': build,
            'marketing_action': marketing,
            'marketing_campaign_type': torch.where(marketing == apply, campaign, zeros),
            'marketing_ride_slot': torch.where((marketing == apply) & (campaign != PARK_ADVERTISING), marketing_slot, zeros),
            'position': torch.where(build == apply, position, zeros),
            'price': torch.where(build == apply, build_price, zeros),
            'price_change_action': price_change,
            'price_change_price': torch.where(price_change == apply, price_change_price, zeros),
            'price_change_ride_slot': torch.where(price_change == apply, price_change_slot, zeros),
            'queue_line_length': torch.where(build == apply, queue, zeros),
            'type': torch.where(build == apply, ride_type, zeros),
            'fire_action': (fire > 0).long(),
            'fire_employee_type': (fire - 1).clamp_min(0),
            'hire_action': (hire > 0).long(),
            'hire_employee_type': (hire - 1).clamp_min(0),
        }
        actions = {name: value.reshape(self.batch_shape) for name, value in actions.items()}
        if return_logp:
            return actions, self._logp_with_build_logits(actions, branch, build_logits)
        return actions

    @override(Distribution)
    def rsample(self, *, sample_shape=None, return_logp=False, **kwargs):
        return self.sample(sample_shape=sample_shape, return_logp=return_logp, **kwargs)

    @override(Distribution)
    def logp(self, actions, **kwargs):
        branch = self._budget_branch(actions["marketing_action"], actions["marketing_campaign_type"])
        return self._logp_with_build_logits(actions, branch, self._selected_build_logits(branch))

    def _logp_with_build_logits(self, actions, branch, build_logits):
        apply = MODE_ACTIONS['apply']
        build = actions['build_action'].reshape(-1).long()
        price_change = actions['price_change_action'].reshape(-1).long()
        ride_type = actions['type'].reshape(-1).long()
        position = actions['position'].reshape(-1).long()
        build_price = actions['price'].reshape(-1).long()
        queue = actions['queue_line_length'].reshape(-1).long()
        marketing_slot = actions['marketing_ride_slot'].reshape(-1).long()
        marketing_campaign = actions['marketing_campaign_type'].reshape(-1).long()
        price_change_slot = actions['price_change_ride_slot'].reshape(-1).long()
        price_change_price = actions['price_change_price'].reshape(-1).long()
        is_build = build == apply
        is_marketing = actions['marketing_action'].reshape(-1) == apply
        is_price_change = price_change == apply

        price_mode = MODES['price_change']
        price_mode_logits = self._masked(self.mode_logits[:, price_mode], self.mode_mask[:, price_mode])
        logp_terms = [
            self._categorical(build_logits['mode']).log_prob(build) + self._categorical(price_mode_logits).log_prob(price_change),
            is_build * self._categorical(build_logits['type']).log_prob(ride_type),
            is_build * self._categorical(self._masked_position_logits(ride_type)).log_prob(position),
            is_build * self._categorical(self._gather_bank(build_logits['price'], ride_type)).log_prob(build_price),
            is_build * self._categorical(self._gather_bank(build_logits['queue'], ride_type)).log_prob(queue),
            (is_marketing & (marketing_campaign != PARK_ADVERTISING)) * self._categorical(self._gather_bank(self._masked_marketing_ride_bank(), marketing_campaign)).log_prob(marketing_slot),
            is_price_change * self._categorical(self._masked_price_change_slots()).log_prob(price_change_slot),
            is_price_change * self._categorical(self._gather_bank(self.price_change_slot_logits, price_change_slot)).log_prob(price_change_price),
            self._staff_logp(actions),
        ]
        branch_logp = self._categorical(self._budget_branch_logp()).log_prob(branch)
        return (branch_logp + sum(logp_terms)).reshape(self.batch_shape)

    def _mode_logits_and_apply_probabilities(self):
        mode_logits = self._masked(self.mode_logits, self.mode_mask)
        probabilities = torch.softmax(mode_logits, dim=-1)
        return mode_logits, probabilities[..., MODE_ACTIONS['apply']]

    def entropy_by_head(self, normalize=False):
        mode_logits, apply_probabilities = self._mode_logits_and_apply_probabilities()
        build = self._build_statistics()
        marketing_probability = apply_probabilities[:, MODES['marketing']]
        price_change_probability = apply_probabilities[:, MODES['price_change']]
        staff_mode_entropy, employee_entropy = self._staff_statistics()

        marketing_slot_entropy = (
            self._get_ride_type_weight_per_campaign_type()
            * self._categorical(self._masked_marketing_ride_bank()).entropy()
        ).sum(dim=-1)
        slot_selection_logits = self._masked_price_change_slots()
        price_change_entropy_by_slot = self._categorical(self.price_change_slot_logits).entropy()
        price_change_entropy = (torch.softmax(slot_selection_logits, dim=-1) * price_change_entropy_by_slot).sum(dim=-1)
        mode_entropy = self._categorical(mode_logits).entropy()
        mode_entropy[:, MODES['build']] = build['mode']

        terms = {
            'mode': mode_entropy[:, self._park_modes].sum(dim=-1) + staff_mode_entropy,
            'marketing_campaign': marketing_probability * self._categorical(self._masked(self.marketing_campaign_logits, self.marketing_campaign_mask)).entropy(),
            'ride_slot': (marketing_probability * marketing_slot_entropy
                           + price_change_probability * self._categorical(slot_selection_logits).entropy()),
            'build_pos': build['pos_weighted'],
            'build_type': build['type_weighted'],
            'build_price': build['price_weighted'],
            'build_queue': build['queue_weighted'],
            'employee_type': employee_entropy,
            'price_change': price_change_probability * price_change_entropy,
        }
        if normalize:
            dimensions = {
                'ride_slot': self.R,
                'marketing_campaign': len(MARKETING_CAMPAIGN_TYPES),
                'build_pos': self.POS,
                'build_type': self.T,
                'build_price': self.PRICE,
                'build_queue': self.QUEUE,
                'employee_type': self.EMPLOYEE_TYPE,
                'price_change': self.PRICE,
            }
            for key, value in terms.items():
                if key == 'mode':
                    denominator = len(MODES) * float(np.log(2))
                else:
                    denominator = float(np.log(dimensions[key]))
                denominator = max(denominator, 1e-6)
                terms[key] = value / denominator
        
        return {key: value.reshape(self.batch_shape) for key, value in terms.items()}

    @override(Distribution)
    def entropy(self, **kwargs):
        return sum(self.entropy_by_head(normalize=False).values())

    def kl_by_head(self, other):
        old_mode, apply_probabilities = self._mode_logits_and_apply_probabilities()
        new_mode = other._masked(other.mode_logits, other.mode_mask)
        build = self._build_statistics(other)
        marketing_probability = apply_probabilities[:, MODES['marketing']]
        price_change_probability = apply_probabilities[:, MODES['price_change']]
        hire_probability, fire_probability = self.staffing_probabilities().unbind(dim=-1)

        marketing_campaign_kl = self._categorical_kl(
            self._masked(self.marketing_campaign_logits, self.marketing_campaign_mask),
            other._masked(other.marketing_campaign_logits, other.marketing_campaign_mask),
        )
        marketing_slot_kl_by_campaign = self._categorical_kl(
            self._masked_marketing_ride_bank(), other._masked_marketing_ride_bank(),
        )
        marketing_slot_kl = (self._get_ride_type_weight_per_campaign_type() * marketing_slot_kl_by_campaign).sum(dim=-1)
        price_change_slot_kl = self._categorical_kl(
            self._masked_price_change_slots(),
            other._masked_price_change_slots(),
        )
        staff_mode_kl, employee_weighted = self._staff_statistics(other)
        price_change_kl_by_slot = self._categorical_kl(
            self.price_change_slot_logits,
            other.price_change_slot_logits,
        )
        price_change_kl = (
            torch.softmax(self._masked_price_change_slots(), dim=-1)
            * price_change_kl_by_slot
        ).sum(dim=-1)
        ride_slot_weighted = (
            marketing_probability * marketing_slot_kl
            + price_change_probability * price_change_slot_kl
        )
        # Preserve the diagnostic's original average of conditional ratios.
        # The weighted loss itself is simply the marginal expectation above.
        weights = torch.softmax(self._budget_branch_logp(), dim=-1)
        price_weighted = price_change_probability * price_change_slot_kl
        targeted_kl = marketing_slot_kl_by_campaign * marketing_slot_kl_by_campaign.new_tensor([1.0, 0.0, 1.0])
        ride_slot_kl = (
            weights[:, 0] * price_weighted / price_change_probability.clamp_min(1e-12)
            + (weights[:, 1:] * (targeted_kl + price_weighted[:, None]) / (1.0 + price_change_probability[:, None])).sum(dim=-1)
        )
        mode_kl = self._categorical_kl(old_mode, new_mode)
        mode_kl[:, MODES['build']] = build['mode']
        terms = {
            'mode': mode_kl[:, self._park_modes].sum(dim=-1) + staff_mode_kl,
            'ride_slot': ride_slot_kl,
            'pos': build['pos'],
            'type': build['type'],
            'employee_type': employee_weighted / (hire_probability + fire_probability).clamp_min(1e-12),
            'price_build_raw': build['price'],
            'queue_build_raw': build['queue'],
            'marketing_campaign_weighted': marketing_probability * marketing_campaign_kl,
            'ride_slot_weighted': ride_slot_weighted,
            'pos_weighted': build['pos_weighted'],
            'type_weighted': build['type_weighted'],
            'price_weighted': build['price_weighted'],
            'queue_weighted': build['queue_weighted'],
            'employee_type_weighted': employee_weighted,
            'price_change_raw': price_change_kl,
            'price_change_weighted': price_change_probability * price_change_kl,
        }

        return {key: value.reshape(self.batch_shape) for key, value in terms.items()}

    @override(Distribution)
    def kl(self, other, *, terms=None, **kwargs):
        return self._total_kl(self.kl_by_head(other) if terms is None else terms)

    @staticmethod
    def _total_kl(terms):
        return (
            terms['mode']
            + terms['marketing_campaign_weighted']
            + terms['ride_slot_weighted']
            + terms['pos_weighted']
            + terms['type_weighted']
            + terms['price_weighted']
            + terms['queue_weighted']
            + terms['employee_type_weighted']
            + terms['price_change_weighted']
        )

    @staticmethod
    @override(Distribution)
    def required_input_dim(space: gym.Space, **kwargs):
        assert isinstance(space, gym.spaces.Dict)
        mode_outputs = len(MODES) * len(MODE_ACTIONS)
        employee_type_outputs = 2 * space['hire_employee_type'].n
        required = (
            mode_outputs
            + employee_type_outputs
            + space['position'].n
            + 2 * space['price'].n * space['type'].n
            + space['queue_line_length'].n * space['type'].n
            + 3 * space['marketing_ride_slot'].n
            + space['marketing_campaign_type'].n
            + space['type'].n
        )
        return required
