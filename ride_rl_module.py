# rctrl

import math

import numpy as np
import gymnasium as gym
from ray.rllib.core.columns import Columns
from ray.rllib.utils.annotations import override
from ray.rllib.core.rl_module.torch import TorchRLModule
from ray.rllib.core.rl_module.apis.value_function_api import ValueFunctionAPI
from ray.rllib.utils.framework import try_import_torch
torch, nn = try_import_torch()

from gen_envs.target_schema import *
from action_dist import RideDistribution
from gen_envs.objectives import OBJECTIVE_MAPPING
from gen_envs.scales import ACTION_BUDGET_FUNDS_SCALE, ACTION_BUDGET_COST_SCALE
from gen_envs.consts import MODES, MODE_ACTIONS, MARKETING_CAMPAIGN_TYPES, MARKETING_CAMPAIGN_COSTS

def _orthogonal(layer, gain=math.sqrt(2.0)):
    nn.init.orthogonal_(layer.weight, gain=gain)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)
    return layer

def _binary_log_odds(layer):
    assert len(MODE_ACTIONS) == 2
    assert MODE_ACTIONS["no-op"] == 0 and MODE_ACTIONS["apply"] == 1
    assert layer.out_features % 2 == 0
    # Initialize the original pairs first to preserve their probabilities and
    # the RNG stream, then remove the common-logit degree of freedom.
    with torch.no_grad():
        weight = layer.weight.reshape(-1, 2, layer.in_features)
        layer.weight = nn.Parameter(weight[:, 1] - weight[:, 0])
        if layer.bias is not None:
            bias = layer.bias.reshape(-1, 2)
            layer.bias = nn.Parameter(bias[:, 1] - bias[:, 0])
    layer.out_features //= 2
    return layer

class ResidualStack(nn.Module):
    def __init__(self, channels, num_blocks):
        super().__init__()
        self.blocks = nn.ModuleList()
        for _ in range(num_blocks):
            self.blocks.append(nn.ModuleList([
                _orthogonal(nn.Conv2d(channels, channels, 3, padding=1)),
                _orthogonal(nn.Conv2d(channels, channels, 3, padding=1)),
            ]))

    def forward(self, inputs):
        output = inputs
        for conv1, conv2 in self.blocks:
            residual = output
            output = torch.relu(conv1(output))
            output = conv2(output)
            output = torch.relu(output + residual)
        return output

class StepEncoder(nn.Module):
    def __init__(self, obs_space, use_spatial_map, map_size, use_global_features=True, use_ride_types_input=True, use_ride_slots=True):
        super().__init__()
        flat_space = obs_space.spaces["flat"]
        ride_table_space = obs_space.spaces["ride_table"]

        self.use_spatial_map = use_spatial_map
        self.use_global_features = use_global_features
        self.use_ride_types_input = use_ride_types_input
        self.use_ride_slots = use_ride_slots
        self.H, self.W = map_size
        self.T, self.F = obs_space.spaces["type_param"].shape
        self.R, self.RF = ride_table_space.shape

        self.flat1 = _orthogonal(nn.Linear(flat_space.shape[0] + obs_space.spaces["coeffs"].shape[0], 64))
        self.flat2 = _orthogonal(nn.Linear(64, 64))
        if use_spatial_map:
            matrix_space = obs_space.spaces["matrix"]
            assert matrix_space.shape[:2] == (self.H, self.W)
            self.C = matrix_space.shape[2]
            self.stem = _orthogonal(nn.Conv2d(self.C + 3, 32, 3, padding=0))
            self.residual = ResidualStack(32, 3)
            self.spatial_norm = nn.LayerNorm(32, eps=1e-5, elementwise_affine=False)

            xs = torch.linspace(-1.0, 1.0, self.W)
            ys = torch.linspace(-1.0, 1.0, self.H)
            yy, xx = torch.meshgrid(ys, xs, indexing="ij")
            self.register_buffer("coords", torch.stack([xx, yy], dim=0)[None])

        self.type1 = _orthogonal(nn.Linear(self.F, 64))
        self.type2 = _orthogonal(nn.Linear(64, 64))
        self.ride1 = _orthogonal(nn.Linear(self.RF, 64))
        self.ride2 = _orthogonal(nn.Linear(64, 64))
        self.ride_type_embed = nn.Embedding(self.T, 64)
        nn.init.normal_(self.ride_type_embed.weight, std=0.02)

        self.post1 = _orthogonal(nn.Linear(66 + 32 + 64 + 64, 64))
        if not use_spatial_map:
            # Preserve seeded initialization while dropping permanently zero inputs.
            self.post1.weight = nn.Parameter(torch.cat([
                self.post1.weight[:, :66], self.post1.weight[:, 98:],
            ], dim=1))
            self.post1.in_features -= 32
        self.post2 = _orthogonal(nn.Linear(64, 64))
        self.post_norm = nn.LayerNorm(64, eps=1e-5, elementwise_affine=False)

    @staticmethod
    def _masked_pool(features, mask):
        weights = mask.to(features.dtype)
        denominator = weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
        return (features * weights[:, :, None]).sum(dim=1) / denominator

    def forward(self, matrix, flat, type_param, position_mask, researched_mask, ride_table, ride_slot_type, ride_mask):
        if self.use_global_features:
            flat_feature = torch.relu(self.flat1(flat))
            flat_feature = torch.relu(self.flat2(flat_feature))
            mask_stats = torch.stack([position_mask.float().mean(dim=(1, 2, 3)), researched_mask.float().mean(dim=1)], dim=1)
            flat_feature = torch.cat([flat_feature, mask_stats], dim=1)
        else:
            flat_feature = flat.new_zeros((flat.shape[0], 66))

        if self.use_spatial_map:
            assert matrix is not None
            image = matrix.permute(0, 3, 1, 2)
            pos = position_mask.permute(0, 3, 1, 2).to(image.dtype)
            coords = self.coords.to(image.dtype).expand(image.shape[0], -1, -1, -1)
            spatial_input = torch.cat([image, pos, coords], dim=1)
            spatial_input = nn.functional.pad(spatial_input, (1, 1, 1, 1), mode="reflect")
            spatial_map = self.residual(torch.relu(self.stem(spatial_input)))
            spatial_feature = spatial_map.permute(0, 2, 3, 1)
            spatial_feature = self.spatial_norm(spatial_feature).mean(dim=(1, 2))
        else:
            spatial_map = None

        if self.use_ride_types_input:
            type_feature = self.type1(type_param)
        else:
            type_feature = type_param.new_zeros((type_param.shape[0], self.T, 64))
        # Keep learned type identities and action selection when properties are omitted.
        type_feature = type_feature + self.ride_type_embed.weight[None]
        type_feature = torch.relu(type_feature)
        type_feature = torch.relu(self.type2(type_feature))
        type_summary = self._masked_pool(type_feature, researched_mask)

        ride_count = ride_table.shape[1]
        assert ride_count <= self.R
        compact_count = ride_count + self.T if ride_count < self.R else self.R
        if self.use_ride_slots:
            slot_type_feature = self.ride_type_embed(ride_slot_type[:, :ride_count].long())
            projected = self.ride1(ride_table)
            ride_feature = torch.relu(projected + slot_type_feature)
            ride_feature = torch.relu(self.ride2(ride_feature))
            pool_weights = ride_mask.to(ride_feature.dtype)
            if ride_count < self.R:
                # Zero observation rows still have learned biases and type identities.
                # Keep one feature per type until the final slot logits are restored.
                zero_feature = torch.relu(self.ride1.bias + self.ride_type_embed.weight)
                zero_feature = torch.relu(self.ride2(zero_feature))
                ride_feature = torch.cat([
                    ride_feature, zero_feature[None].expand(ride_table.shape[0], -1, -1),
                ], dim=1)
                zero_weights = ride_feature.new_zeros((ride_table.shape[0], self.T))
                zero_weights.scatter_add_(1, ride_slot_type[:, ride_count:].long(), pool_weights[:, ride_count:])
                pool_weights = torch.cat([pool_weights[:, :ride_count], zero_weights], dim=1)
            ride_summary = self._masked_pool(ride_feature, pool_weights)
        else:
            ride_feature = ride_table.new_zeros((ride_table.shape[0], compact_count, 64))
            ride_summary = ride_table.new_zeros((ride_table.shape[0], 64))

        features = [flat_feature, type_summary, ride_summary]
        if self.use_spatial_map:
            features.insert(1, spatial_feature)
        merged = torch.cat(features, dim=1)
        post = torch.relu(self.post1(merged))
        post = torch.relu(self.post2(post))
        step_feature = self.post_norm(post)
        return step_feature, spatial_map, type_feature, ride_feature

def _combine_linear_projections(state_projection, context_projection):
    assert state_projection.out_features == context_projection.out_features
    combined = nn.Linear(
        state_projection.in_features + context_projection.in_features,
        state_projection.out_features,
        bias=state_projection.bias is not None or context_projection.bias is not None,
        device=state_projection.weight.device,
        dtype=state_projection.weight.dtype,
    )
    state_size = state_projection.in_features
    with torch.no_grad():
        combined.weight[:, :state_size].copy_(state_projection.weight)
        combined.weight[:, state_size:].copy_(context_projection.weight)
        if combined.bias is not None:
            combined.bias.zero_()
            if state_projection.bias is not None:
                combined.bias.add_(state_projection.bias)
            if context_projection.bias is not None:
                combined.bias.add_(context_projection.bias)
    return combined

class GoalResidualHead(nn.Module):
    def __init__(self, base_head, goal_names, goal_heads=None):
        super().__init__()
        self.base = base_head
        self.goal_names = tuple(goal_names)
        assert self.goal_names[0] == "base"
        self.spatial = isinstance(base_head, nn.Conv2d)
        if self.spatial:
            assert base_head.kernel_size == (1, 1)
            assert base_head.stride == (1, 1)
            assert base_head.padding == (0, 0)
            assert base_head.groups == 1
        else:
            assert isinstance(base_head, nn.Linear)
        goal_heads = {} if goal_heads is None else dict(goal_heads.items())
        heads = [goal_heads.get(name, base_head) for name in self.goal_names[1:]]
        # Preserve the default initial policy, including specialised priors.
        # There is no residual for base episodes; all goals share the base head.
        self.weight = nn.Parameter(torch.stack([
            (head.weight.detach() - base_head.weight.detach()).flatten(1) for head in heads
        ]))
        self.in_features = self.weight.shape[2]
        self.out_features = self.weight.shape[1]
        if base_head.bias is None:
            self.register_parameter("bias", None)
        else:
            self.bias = nn.Parameter(torch.stack([
                head.bias.detach() - base_head.bias.detach() for head in heads
            ]))

    def forward(self, inputs, goal_indices, policy_gradient=None):
        assert goal_indices is not None
        assert goal_indices.shape == (inputs.shape[0],)
        assert policy_gradient in (None, "scenario", "goal")
        base = self.base(inputs)
        if self.spatial:
            inputs = inputs.movedim(1, -1)
        shape = inputs.shape[:-1]
        indices = (goal_indices - 1).clamp_min(0)
        weight = self.weight.index_select(0, indices)
        residual = torch.bmm(inputs.reshape(inputs.shape[0], -1, self.in_features), weight.transpose(1, 2))
        if self.bias is not None:
            residual = residual + self.bias.index_select(0, indices)[:, None]
        residual = residual * (goal_indices > 0)[:, None, None]
        residual = residual.reshape(*shape, self.out_features)
        if self.spatial:
            residual = residual.movedim(-1, 1)
        if policy_gradient == "scenario":
            residual = residual.detach()
        elif policy_gradient == "goal":
            base = base.detach()
        return base + residual

class RideTorchRLModule(TorchRLModule, ValueFunctionAPI):
    @override(TorchRLModule)
    def setup(self):
        module_seed = self.model_config.get("seed")
        if module_seed is not None:
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            torch.use_deterministic_algorithms(True, warn_only=True)
        # Layers initialize on CPU before RLlib moves the module to its device.
        # Preserve the worker's exploration stream, including subclass setup.
        with torch.random.fork_rng(devices=[], device_type="cuda", enabled=module_seed is not None):
            if module_seed is not None:
                torch.random.default_generator.manual_seed(int(module_seed))
            self._setup()

    def _setup(self):
        """Initialize layers; subclasses extend this inside the seeded scope."""
        observation_space = self.observation_space
        action_space = self.action_space

        self.use_spatial_map = self.model_config.get("use_spatial_map", True)
        self.use_ride_slots = self.model_config.get("use_ride_slots", True)
        self.use_global_features = self.model_config.get("use_global_features", True)
        self.use_ride_types_input = self.model_config.get("use_ride_types_input", True)
        self.use_conditional_mode_head = self.model_config.get("use_conditional_mode_head", True)
        self.use_conditional_type_head = self.model_config.get("use_conditional_type_head", True)
        self.use_conditional_price_head = self.model_config.get("use_conditional_price_head", False)
        self.use_parameter_matched_shared_heads = self.model_config.get("use_parameter_matched_shared_heads", False)
        self.use_goal_residual_heads = self.model_config.get("use_goal_residual_heads", False)
        assert not (self.use_goal_residual_heads and self.use_parameter_matched_shared_heads)
        if self.use_parameter_matched_shared_heads:
            assert not self.use_conditional_mode_head
            assert not self.use_conditional_type_head
            assert not self.use_conditional_price_head
        self.use_global_policy_state_spatial_film = self.model_config.get("use_global_policy_state_spatial_film", False)
        self.use_ride_embedding_spatial_query = self.model_config.get("use_ride_embedding_spatial_query", False)
        self.constraint_value_components = ("combined",)
        self.use_executor_goal_conditioning = False
        self.use_six_month_random_executor_goals = False
        self.use_learned_executor_goal_manager = False
        self.use_target_aligned_goal_manager = False
        self.executor_goal_reward_weight = 1.0
        self.executor_goal_reward_weight_max = 1.0
        self.six_month_failure_gae_lambda = float(self.model_config.get("six_month_failure_gae_lambda", self.model_config.get("gae_lambda", 0.95)))
        assert 0.0 < self.six_month_failure_gae_lambda <= 1.0
        self.ppo_schedule_timesteps = int(self.model_config.get("ppo_schedule_timesteps", 250_000))
        assert self.ppo_schedule_timesteps > 0
        self.diversity_aux_loss_coeff = float(self.model_config.get("diversity_aux_loss_coeff", 0.01))
        self.use_diversity_aux_loss_annealing = self.model_config.get("use_diversity_aux_loss_annealing", False)
        assert self.diversity_aux_loss_coeff >= 0.0
        assert not self.use_global_policy_state_spatial_film or self.use_spatial_map
        assert not self.use_ride_embedding_spatial_query or self.use_spatial_map
        if self.use_spatial_map:
            matrix_space = observation_space["matrix"]
            self.H, self.W, self.C = matrix_space.shape
        else:
            map_size = self.model_config["map_size"]
            self.H, self.W = int(map_size[0]), int(map_size[1])
            self.C = 0
        
        self.D_flat = observation_space["flat"].shape[0]
        self.D_coeffs = observation_space["coeffs"].shape[0]
        self._setup_conditioning(observation_space, action_space)
        self.T, self.F = observation_space["type_param"].shape
        self.R, self.RF = observation_space["ride_table"].shape
        self.PRICE = action_space["price"].n
        self.QUEUE = action_space["queue_line_length"].n
        self.EMPLOYEE_TYPE = action_space["hire_employee_type"].n
        self.objective_dim = len(OBJECTIVE_MAPPING)
        self.K = len(TARGET_INDICES)
        self.coeff_target_block_count = COEFF_TARGET_BLOCK_COUNT
        assert self.D_coeffs == self.coeff_target_block_count * self.K + self.objective_dim
        self.step_model = StepEncoder(
            observation_space,
            self.use_spatial_map,
            (self.H, self.W),
            use_global_features=self.use_global_features,
            use_ride_types_input=self.use_ride_types_input,
            use_ride_slots=self.use_ride_slots,
        )
        head_input = 64 + self.conditioning_dim
        if self.use_parameter_matched_shared_heads:
            # The four shared banks match the specialised banks' 32,934
            # parameters exactly, using learned hidden units throughout.
            assert head_input == 83
        self._setup_additional_policy_heads(observation_space, action_space, head_input)
        self.budget_branches = 1 + len(MARKETING_CAMPAIGN_TYPES)
        # Budgets are the flat suffix; queue-specific costs are the type-param suffix.
        assert "action_budget" not in observation_space.spaces
        assert "build_cost_estimate" not in observation_space.spaces

        if self.use_spatial_map:
            self.spatial_depthwise = nn.Conv2d(32, 32, 3, padding=1, groups=32)
            self.spatial_pointwise = nn.Conv2d(32, 16, 1)
            self.spatial_fmap = _orthogonal(nn.Conv2d(16, 1, 1), gain=0.01)
            if self.use_ride_embedding_spatial_query:
                self.ride_position_query = _orthogonal(nn.Linear(64, 16), gain=0.01)
            if self.use_global_policy_state_spatial_film:
                self.spatial_gamma = nn.Linear(head_input, 32)
                self.spatial_beta = nn.Linear(head_input, 32)
                nn.init.zeros_(self.spatial_gamma.weight)
                nn.init.zeros_(self.spatial_gamma.bias)
                nn.init.zeros_(self.spatial_beta.weight)
                nn.init.zeros_(self.spatial_beta.bias)

        if self.use_parameter_matched_shared_heads:
            shared_type_width = int(self.model_config.get("shared_type_head_width", 180))
            assert shared_type_width > 0
            self.type_query = nn.Sequential(
                _orthogonal(nn.Linear(head_input, shared_type_width)),
                nn.ReLU(),
                _orthogonal(nn.Linear(shared_type_width, 64)),
            )
        else:
            self.type_query = _orthogonal(nn.Linear(head_input, 64))
        if self.use_conditional_type_head:
            type_query_directions = {
                "diversity": ("high", "low"),
                "thrill": ("low", "high"),
            }
            self.type_query_heads = nn.ModuleDict({
                constraint: nn.ModuleDict({
                    direction: _orthogonal(nn.Linear(head_input, 64))
                    for direction in directions
                })
                for constraint, directions in type_query_directions.items()
            })

        employee_outputs = self.EMPLOYEE_TYPE * 2
        self.ride_slot_query_heads = nn.ModuleDict({
            action: _orthogonal(nn.Linear(head_input, 64))
            for action in ("marketing", "price_change", "free_ride")
        })
        self.marketing_campaign_head = _orthogonal(nn.Linear(head_input, len(MARKETING_CAMPAIGN_TYPES)), gain=0.01)
        ride_slot_key = _orthogonal(nn.Linear(64, 64, bias=False), gain=0.01)
        with torch.no_grad():
            for query in self.ride_slot_query_heads.values():
                query.weight.copy_(ride_slot_key.weight.T @ query.weight)
                query.bias.copy_(ride_slot_key.weight.T @ query.bias)
        self.logits_employee_type = _orthogonal(nn.Linear(head_input, employee_outputs), gain=0.01)
        
        mode_head_constraints = (
            "staff",
            "litter",
            "build_pace",
            "marketing_pace",
            "guest_happiness",
            "pricing",
        )
        self.special_mode_names = tuple(
            mode for constraint in mode_head_constraints for mode in CONSTRAINT_MODES[constraint]
        )
        self.mode_target_indices = tuple(
            TARGET_INDICES[CONSTRAINT_TARGET_NAMES[constraint]] for constraint in mode_head_constraints
        )
        mode_head_names = ("base", *self.special_mode_names) if self.use_conditional_mode_head else ("base",)
        mode_output_size = len(MODES) * len(MODE_ACTIONS)
        shared_mode_width = int(self.model_config.get("shared_mode_head_width", 63))
        assert shared_mode_width > 0
        self.mode_heads = nn.ModuleDict({
            key: (
                nn.Sequential(
                    _orthogonal(nn.Linear(head_input, shared_mode_width)),
                    nn.ReLU(),
                    _binary_log_odds(_orthogonal(nn.Linear(shared_mode_width, mode_output_size), gain=0.01)),
                )
                if self.use_parameter_matched_shared_heads else
                _binary_log_odds(_orthogonal(nn.Linear(head_input, mode_output_size), gain=0.01))
            )
            for key in mode_head_names
        })
        self.shared_param_proj = _combine_linear_projections(
            _orthogonal(nn.Linear(head_input, 32, bias=False)),
            _orthogonal(nn.Linear(64, 32)),
        )
        self.shared_norm = nn.LayerNorm(32, eps=1e-5)
        self.price_change_ride_proj = _orthogonal(nn.Linear(64, 32, bias=False))
        per_type_output_size = 32
        param_output_sizes = {
            "price_build": self.PRICE,
            "price_change": self.PRICE,
            "queue": self.QUEUE,
        }
        shared_price_widths = {
            "price_build": int(self.model_config.get("shared_price_build_head_width", 8)),
            "price_change": int(self.model_config.get("shared_price_change_head_width", 9)),
        }
        assert all(width > 0 for width in shared_price_widths.values())
        self.param_heads = nn.ModuleDict({
            name: (
                nn.Sequential(
                    _orthogonal(nn.Linear(per_type_output_size, shared_price_widths[name])),
                    nn.ReLU(),
                    _orthogonal(nn.Linear(shared_price_widths[name], output_size), gain=0.01),
                )
                if self.use_parameter_matched_shared_heads and name in ("price_build", "price_change") else
                _orthogonal(nn.Linear(per_type_output_size, output_size), gain=0.01)
            )
            for name, output_size in param_output_sizes.items()
        })
        if self.use_conditional_price_head:
            self.pricing_param_heads = nn.ModuleDict({
                name: nn.ModuleDict({
                    mode: _orthogonal(nn.Linear(per_type_output_size, self.PRICE), gain=0.01)
                    for mode in CONSTRAINT_MODES["pricing"]
                })
                for name in ("price_build", "price_change")
            })

        self.vf_joint = _orthogonal(nn.Linear(64 + self.conditioning_dim, 64))
        self.vf_value = _orthogonal(nn.Linear(64, 1), gain=1.0)
        self.constraint_value_heads = nn.ModuleDict({
            "shared": nn.ModuleDict({"combined": _orthogonal(nn.Linear(64, 1), gain=1.0)})
        })
        self._setup_additional_value_heads()
        self._initialize_mode_priors()
        if self.use_goal_residual_heads:
            self._setup_goal_residual_heads()

    def _setup_goal_residual_heads(self):
        self.goal_head_names = (
            "base", *(mode for modes in CONSTRAINT_MODES.values() for mode in modes),
        )
        self.goal_head_target_indices = tuple(
            TARGET_INDICES[target] for target in CONSTRAINT_TARGET_NAMES.values()
        )
        self.mode_heads = nn.ModuleDict({
            "base": GoalResidualHead(self.mode_heads["base"], self.goal_head_names, self.mode_heads),
        })
        if not self.use_conditional_mode_head:
            with torch.no_grad():
                for index, name in enumerate(self.special_mode_names):
                    self.mode_heads["base"].bias[self.goal_head_names.index(name) - 1].add_(self.shared_mode_prior_offsets[index])
        type_heads = {}
        if self.use_conditional_type_head:
            type_heads = {
                f"{direction}_{constraint}": head
                for constraint, heads in self.type_query_heads.items()
                for direction, head in heads.items()
            }
            del self.type_query_heads
        self.type_query = GoalResidualHead(self.type_query, self.goal_head_names, type_heads)
        self.marketing_campaign_head = GoalResidualHead(self.marketing_campaign_head, self.goal_head_names)
        self.logits_employee_type = GoalResidualHead(self.logits_employee_type, self.goal_head_names)
        self.ride_slot_query_heads = nn.ModuleDict({
            name: GoalResidualHead(head, self.goal_head_names)
            for name, head in self.ride_slot_query_heads.items()
        })
        for name, head in self.param_heads.items():
            pricing_heads = self.pricing_param_heads[name] if self.use_conditional_price_head and name != "queue" else None
            self.param_heads[name] = GoalResidualHead(head, self.goal_head_names, pricing_heads)
        if self.use_conditional_price_head:
            del self.pricing_param_heads
        if self.use_spatial_map:
            self.spatial_fmap = GoalResidualHead(self.spatial_fmap, self.goal_head_names)
            if self.use_ride_embedding_spatial_query:
                self.ride_position_query = GoalResidualHead(self.ride_position_query, self.goal_head_names)

    def _goal_head_indices(self, coeffs):
        high_active, low_active, _ = self._split_coeffs(coeffs)
        active = torch.stack([
            low_active[:, self.goal_head_target_indices], high_active[:, self.goal_head_target_indices],
        ], dim=-1).flatten(start_dim=1) > 0.5
        if (active.sum(dim=1) > 1).any():
            raise ValueError("Goal residual heads require at most one active playstyle goal per observation")
        indices = active.long().argmax(dim=1) + 1
        return torch.where(active.any(dim=1), indices, torch.zeros_like(indices))

    def _policy_head(self, head, inputs, goal_indices, policy_gradient=None):
        return head(inputs, goal_indices, policy_gradient) if self.use_goal_residual_heads else head(inputs)

    def _setup_conditioning(self, observation_space, action_space):
        assert "executor_goal" not in observation_space.spaces
        self.conditioning_dim = self.D_coeffs

    def _setup_additional_policy_heads(self, observation_space, action_space, head_input):
        pass

    def _setup_additional_value_heads(self):
        pass

    def _initialize_mode_priors(self):
        priors = {
            "base": (0.52, 0.06, 0.12, 0.15, 0.02),
            "low_staff": (0.50, 0.06, 0.10, 0.08, 0.10),
            "high_staff": (0.45, 0.06, 0.11, 0.28, 0.01),
            "low_litter": (0.42, 0.05, 0.12, 0.24, 0.01),
            "high_litter": (0.58, 0.07, 0.09, 0.06, 0.06),
            "low_build_pace": (0.20, 0.06, 0.12, 0.15, 0.02),
            "high_build_pace": (0.80, 0.06, 0.12, 0.15, 0.02),
            "low_marketing_pace": (0.52, 0.01, 0.12, 0.15, 0.02),
            "high_marketing_pace": (0.52, 0.40, 0.12, 0.15, 0.02),
            "low_guest_happiness": (0.45, 0.03, 0.18, 0.08, 0.08),
            "high_guest_happiness": (0.60, 0.15, 0.08, 0.28, 0.01),
            "low_pricing": (0.52, 0.06, 0.25, 0.15, 0.02),
            "high_pricing": (0.52, 0.06, 0.25, 0.15, 0.02),
        }
        names = ("base", *self.special_mode_names)
        probabilities = np.array([
            [[1.0 - weight, weight] for weight in priors[name]] for name in names
        ], dtype=np.float32)
        log_probs = np.log(probabilities + 1e-8)
        log_odds = torch.from_numpy(log_probs[..., 1] - log_probs[..., 0])
        with torch.no_grad():
            if self.use_conditional_mode_head:
                for name, bias in zip(names, log_odds):
                    self.mode_heads[name].bias.add_(bias)
            else:
                head = self.mode_heads["base"]
                if self.use_parameter_matched_shared_heads:
                    head = head[-1]
                head.bias.add_(log_odds[0])
                self.register_buffer("shared_mode_prior_offsets", log_odds[1:] - log_odds[0])

    @override(TorchRLModule)
    def get_inference_action_dist_cls(self):
        return RideDistribution

    @override(TorchRLModule)
    def get_exploration_action_dist_cls(self):
        return self.get_inference_action_dist_cls()

    @override(TorchRLModule)
    def get_train_action_dist_cls(self):
        return self.get_inference_action_dist_cls()

    def _compute_conditioning(self, observations, coeffs):
        assert "executor_goal" not in observations
        return coeffs, {}

    def _split_coeffs(self, coeffs):
        assert coeffs.shape[-1] == self.D_coeffs
        high_active = coeffs[..., : self.K]
        low_active = coeffs[..., self.K : 2 * self.K]
        objective = coeffs[..., -self.objective_dim :]
        assert high_active.shape[-1] == self.K
        assert low_active.shape[-1] == self.K
        assert objective.shape[-1] == self.objective_dim
        return high_active, low_active, objective

    def _compute_additional_outputs(self, observations, head_input, vf_hidden, value, extension_context):
        return value, {}, {}

    def _conditional_mode_logits(self, head_input, high_active, low_active, goal_indices=None, policy_gradient=None):
        base = self._policy_head(self.mode_heads["base"], head_input, goal_indices, policy_gradient)
        if self.use_goal_residual_heads:
            return base
        active = torch.stack([
            low_active[:, self.mode_target_indices], high_active[:, self.mode_target_indices],
        ], dim=-1).flatten(start_dim=1)
        weights = (active > 0.5).to(head_input.dtype).unsqueeze(-1)
        count = weights.sum(dim=1)
        if self.use_conditional_mode_head:
            logits = torch.stack([self.mode_heads[name](head_input) for name in self.special_mode_names], dim=1)
            special = (weights * logits).sum(dim=1) / count.clamp_min(1.0)
            return torch.where(count > 0, special, base)
        offsets = (weights * self.shared_mode_prior_offsets).sum(dim=1)
        return base + offsets / count.clamp_min(1.0)

    def _compute_value_outputs(self, observations, head_input, step_feature, conditioning, extension_context):
        # Keep the critic concatenation separate to preserve gradient accumulation order.
        vf_hidden = torch.relu(self.vf_joint(torch.cat([step_feature, conditioning], dim=-1)))

        value = self.vf_value(vf_hidden)
        value, additional_action_dist_inputs, additional_embeddings = self._compute_additional_outputs(observations, head_input, vf_hidden, value, extension_context)

        embeddings = {
            "value": value.squeeze(-1),
        }
        combined_value = self.constraint_value_heads["shared"]["combined"](vf_hidden).squeeze(-1)
        for constraint in CONSTRAINT_MODES:
            embeddings[f"{constraint}_combined_value"] = combined_value
        embeddings.update(additional_embeddings)
        return embeddings, additional_action_dist_inputs

    @staticmethod
    def _restore_ride_slots(values, ride_slot_type, ride_count):
        if ride_count == ride_slot_type.shape[1]:
            return values
        suffix = torch.gather(
            values[:, ride_count:], 1,
            ride_slot_type[:, ride_count:, None].expand(-1, -1, values.shape[-1]),
        )
        return torch.cat([values[:, :ride_count], suffix], dim=1)

    def _budget_masks(self, flat, type_param, masks):
        normalized_budget = flat[:, -1:]
        normalized_build_cost = type_param[:, :, -self.QUEUE:]
        # Subtract and compare internal money units, not nonlinear features.
        # Round away inverse-transform error at exact affordability boundaries.
        funds = (torch.sinh(normalized_budget.double()) * ACTION_BUDGET_FUNDS_SCALE).round()
        build_cost = (torch.sinh(normalized_build_cost.double()) * ACTION_BUDGET_COST_SCALE).round()
        reserved = funds.new_tensor([0, *MARKETING_CAMPAIGN_COSTS])
        remaining = funds - reserved
        budget_queue_mask = (
            masks["queue_line_length"][:, None].bool()
            & (build_cost[:, None] <= remaining[:, :, None, None])
        )
        budget_type_mask = masks["type"][:, None].bool() & budget_queue_mask.any(dim=-1)
        build_mask = masks["mode"][:, None, MODES["build"]].expand(-1, self.budget_branches, -1).clone().bool()
        build_mask[..., MODE_ACTIONS["apply"]] &= budget_type_mask.any(dim=-1)
        build_mask[..., MODE_ACTIONS["no-op"]] |= ~build_mask[..., MODE_ACTIONS["apply"]]
        return {
            "budget_build_mode_mask": build_mask,
            "budget_type_mask": budget_type_mask,
            "budget_queue_mask": budget_queue_mask,
        }

    def _parameter_features(self, head_input, type_feature, ride_feature, ride_slot_type, ride_count):
        repeated_state = head_input[:, None, :].expand(-1, self.T, -1)
        param_input = torch.cat([repeated_state, type_feature], dim=-1)
        shared_projection = self.shared_param_proj(param_input)
        shared = torch.relu(shared_projection)
        shared = self.shared_norm(shared)
        param_features = {name: shared for name in self.param_heads}
        # Preserve park/type context while letting each existing ride choose
        # its own price. Build price and queue heads remain type-conditioned.
        price_slot_type = ride_slot_type
        if ride_count < self.R:
            price_slot_type = torch.cat([
                ride_slot_type[:, :ride_count],
                torch.arange(self.T, device=ride_slot_type.device)[None].expand(head_input.shape[0], -1),
            ], dim=1)
        slot_projection = torch.gather(
            shared_projection, 1,
            price_slot_type[:, :, None].expand(-1, -1, shared_projection.shape[-1]),
        )
        param_features["price_change"] = self.shared_norm(torch.relu(
            slot_projection + self.price_change_ride_proj(ride_feature)
        ))
        return param_features

    def _parameter_logits(self, param_features, ride_slot_type, ride_count, high_active, low_active, goal_indices, policy_gradient):
        param_logits = {
            f"{name}_logits": self._policy_head(head, param_features[name], goal_indices, policy_gradient)
            for name, head in self.param_heads.items()
        }
        if self.use_conditional_price_head and not self.use_goal_residual_heads:
            target_index = TARGET_INDICES["pricing"]
            dtype = param_features["price_build"].dtype
            low = (low_active[:, target_index : target_index + 1, None] > 0.5).to(dtype)
            high = (high_active[:, target_index : target_index + 1, None] > 0.5).to(dtype)
            count = low + high
            for name, heads in self.pricing_param_heads.items():
                low_logits = heads["low_pricing"](param_features[name])
                high_logits = heads["high_pricing"](param_features[name])
                special = (low * low_logits + high * high_logits) / count.clamp_min(1.0)
                param_logits[f"{name}_logits"] = torch.where(
                    count > 0.5, special, param_logits[f"{name}_logits"]
                )
        param_logits["price_change_slot_logits"] = self._restore_ride_slots(
            param_logits.pop("price_change_logits"), ride_slot_type, ride_count,
        )
        return param_logits

    def _type_logits(self, head_input, type_feature, high_active, low_active, goal_indices, policy_gradient):
        state_projection = self._policy_head(self.type_query, head_input, goal_indices, policy_gradient)
        scale = 1.0 / math.sqrt(64.0)
        type_base = torch.einsum("bd,btd->bt", state_projection, type_feature) * scale

        if self.use_conditional_type_head and not self.use_goal_residual_heads:
            special_count = head_input.new_zeros((head_input.shape[0], 1))
            active = torch.maximum(high_active, low_active)
            special_query = head_input.new_zeros((head_input.shape[0], 64))
            for constraint, query_heads in self.type_query_heads.items():
                target_index = TARGET_INDICES[CONSTRAINT_TARGET_NAMES[constraint]]
                target_active = active[:, target_index : target_index + 1]
                target_query = sum(
                    coefficients[:, target_index : target_index + 1] * query_head(head_input)
                    for coefficients, query_head in (
                        (low_active, query_heads["low"]),
                        (high_active, query_heads["high"]),
                    )
                )
                special_count = special_count + target_active
                special_query = special_query + target_active * target_query
            special_query = special_query / special_count.clamp_min(1.0)
            type_special = torch.einsum("bd,btd->bt", special_query, type_feature) * scale
            type_logits = torch.where(
                special_count > 0.5,
                type_special,
                type_base,
            )
        else:
            type_logits = type_base
        return type_logits - type_logits.mean(dim=-1, keepdim=True)

    def _compute(self, batch, value_only=False, route_policy_gradients=False):
        if Columns.OBS not in batch:
            raise KeyError(f"Learner batch is missing {Columns.OBS}; keys={list(batch.keys())}")
        observations = batch[Columns.OBS]
        flat = observations["flat"].float()
        assert flat.ndim == 2
        if self.use_spatial_map:
            matrix = observations["matrix"].float()
            assert matrix.ndim == 4
            assert matrix.shape[0] == flat.shape[0]
        else:
            assert "matrix" not in observations
            matrix = None

        masks = observations["action_mask"]
        coeffs = observations["coeffs"].float()
        goal_indices = self._goal_head_indices(coeffs) if self.use_goal_residual_heads else None
        conditioning, extension_context = self._compute_conditioning(observations, coeffs)
        researched = observations["researched_rides"].float()
        ride_mask = observations["ride_mask"]
        ride_slot_type = observations["ride_slot_type"].long()
        ride_table = observations["ride_table"].float()
        type_param = observations["type_param"].float()
        position_mask_4d = masks["position"].reshape(flat.shape[0], self.H, self.W, 1)

        encoder_flat = torch.cat([flat, coeffs], dim=-1)
        step_feature, spatial, type_feature, ride_feature = self.step_model(
            matrix, encoder_flat, type_param, position_mask_4d, researched, ride_table, ride_slot_type, ride_mask,
        )
        head_input = torch.cat([step_feature, conditioning], dim=-1)
        embeddings, additional_action_dist_inputs = self._compute_value_outputs(
            observations, head_input, step_feature, conditioning, extension_context,
        )
        if value_only:
            return embeddings

        common_inputs = {
            "employee_fire_mask": masks["employee_type_fire"],
            "employee_hire_mask": masks["employee_type_hire"],
            "mode_mask": masks["mode"],
            "position_mask": masks["position"],
            "position_category_mask": masks["position_category_mask"],
            "position_category": masks["position_category"],
            "ride_slot_marketing_mask": masks["ride_slot_marketing"],
            "marketing_campaign_mask": masks["marketing_campaign_type"],
            "ride_slot_price_change_mask": masks["ride_slot_price_change"],
            "type_mask": masks["type"],
            "queue_mask": masks["queue_line_length"],
            "ride_slot_type": ride_slot_type,
            **self._budget_masks(flat, type_param, masks),
            **additional_action_dist_inputs,
        }
        if self.use_spatial_map:
            if self.use_global_policy_state_spatial_film:
                gamma = 1.0 + self.spatial_gamma(head_input)
                beta = self.spatial_beta(head_input)
                spatial = spatial * gamma[:, :, None, None] + beta[:, :, None, None]
            spatial = torch.relu(self.spatial_depthwise(spatial))
            spatial = torch.relu(self.spatial_pointwise(spatial))
        high_active, low_active, _ = self._split_coeffs(coeffs)
        ride_count = ride_table.shape[1]
        param_features = self._parameter_features(head_input, type_feature, ride_feature, ride_slot_type, ride_count)

        output = {Columns.EMBEDDINGS: embeddings}
        # The executed policy uses both gradients. Each reward also has its own readout gradient.
        routes = (None, "scenario", "goal") if route_policy_gradients else (None,)
        for policy_gradient in routes:
            combined_mode_logits = self._conditional_mode_logits(head_input, high_active, low_active, goal_indices, policy_gradient)
            mode_logits = torch.stack([torch.zeros_like(combined_mode_logits), combined_mode_logits], dim=-1)
            employee_logits = self._policy_head(self.logits_employee_type, head_input, goal_indices, policy_gradient)
            scale = 1.0 / math.sqrt(64.0)
            ride_slot_logits = torch.stack([
                torch.einsum("bd,brd->br", self._policy_head(query_head, head_input, goal_indices, policy_gradient), ride_feature) * scale
                for query_head in self.ride_slot_query_heads.values()
            ], dim=-1)
            ride_slot_logits = self._restore_ride_slots(ride_slot_logits, ride_slot_type, ride_count).transpose(1, 2)

            employee_logits = employee_logits.reshape(-1, 2, self.EMPLOYEE_TYPE)
            type_logits = self._type_logits(head_input, type_feature, high_active, low_active, goal_indices, policy_gradient)
            param_logits = self._parameter_logits(
                param_features, ride_slot_type, ride_count, high_active, low_active, goal_indices, policy_gradient,
            )
            inputs = {
                **common_inputs,
                **param_logits,
                "mode_logits": mode_logits,
                "employee_logits": employee_logits,
                "ride_slot_logits": ride_slot_logits,
                "type_logits": type_logits,
                "marketing_campaign_logits": self._policy_head(self.marketing_campaign_head, head_input, goal_indices, policy_gradient),
            }
            if self.use_spatial_map:
                position_base = self._policy_head(self.spatial_fmap, spatial, goal_indices, policy_gradient).squeeze(1)
                position_logits = position_base - position_base.mean(dim=(1, 2), keepdim=True)
                position_logits = position_logits.reshape(-1, self.H * self.W)
                if self.use_ride_embedding_spatial_query:
                    ride_position_adjustment = torch.einsum("btd,bdhw->bthw", self._policy_head(self.ride_position_query, type_feature, goal_indices, policy_gradient), spatial)
                    position_logits = position_logits[:, None] + ride_position_adjustment.flatten(start_dim=2)
                inputs["position_logits"] = position_logits
            # Campaigns share construction scores and differ only in affordability.
            for name in ("type_logits", "price_build_logits", "queue_logits"):
                logits = inputs[name]
                inputs[f"budget_{name}"] = logits[:, None].expand(-1, self.budget_branches, *logits.shape[1:])
            key = Columns.ACTION_DIST_INPUTS if policy_gradient is None else f"{policy_gradient}_action_dist_inputs"
            output[key] = inputs
        return output

    @override(TorchRLModule)
    def _forward(self, batch, **kwargs):
        output = self._compute(batch)
        return {
            Columns.ACTION_DIST_INPUTS: output[Columns.ACTION_DIST_INPUTS],
            Columns.VF_PREDS: output[Columns.EMBEDDINGS]["value"],
        }

    @override(TorchRLModule)
    def _forward_train(self, batch, **kwargs):
        return self._compute(batch, route_policy_gradients=self.use_goal_residual_heads)

    @override(ValueFunctionAPI)
    def compute_values(self, batch, embeddings=None):
        if embeddings is None:
            embeddings = batch.pop("_ride_value_predictions", None)
            if embeddings is None:
                embeddings = self._compute(batch, value_only=True)
        return embeddings["value"]

    def compute_constraint_values(self, batch, constraint):
        assert constraint in CONSTRAINT_MODES
        embeddings = batch.get("_ride_value_predictions")
        if embeddings is None:
            embeddings = self._compute(batch, value_only=True)
        return (embeddings[f"{constraint}_combined_value"],)
