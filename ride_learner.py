# rctrl

from dataclasses import dataclass

import numpy as np
from paths import SlurmTqdm as tqdm
from ray.rllib.core.columns import Columns
from ray.rllib.utils.annotations import override
from ray.rllib.utils.numpy import convert_to_numpy
from ray.rllib.connectors.connector_v2 import ConnectorV2
from ray.rllib.utils.torch_utils import explained_variance
from ray.rllib.evaluation.postprocessing import Postprocessing
from ray.rllib.algorithms.ppo.torch.ppo_torch_learner import PPOTorchLearner
from ray.rllib.utils.postprocessing.value_predictions import compute_value_targets
from ray.rllib.core.learner.learner import ENTROPY_KEY, POLICY_LOSS_KEY, VF_LOSS_KEY
from ray.rllib.connectors.learner.general_advantage_estimation import GeneralAdvantageEstimation
from ray.rllib.connectors.common.batch_individual_items import BatchIndividualItems
from ray.rllib.algorithms.ppo.ppo import LEARNER_RESULTS_KL_KEY, LEARNER_RESULTS_VF_EXPLAINED_VAR_KEY, LEARNER_RESULTS_VF_LOSS_UNCLIPPED_KEY, PPOConfig
from ray.rllib.utils.framework import try_import_torch
torch, _ = try_import_torch()

from gen_envs.consts import MODES, MODE_ACTIONS
from gen_envs.target_schema import TARGET_INDICES, CONSTRAINT_MODES
from gen_envs.objectives import OBJECTIVE_GUESTS_BY, OBJECTIVE_MAPPING, OBJECTIVE_MONTHLY_RIDE_INCOME
from checkpoint_support.checkpoint_rng import get_rng_state, set_rng_state
from ride_observations import BatchRideObservations

def constraint_batch_keys(constraint):
    assert constraint in CONSTRAINT_MODES
    return (
        f"{constraint}_constraint_mask",
        f"{constraint}_constraint_multipliers",
        f"{constraint}_combined_advantages",
        f"{constraint}_combined_value_targets",
        f"{constraint}_combined_old_values",
        f"{constraint}_policy_advantages",
    )

def normalize_advantages(advantages, valid, objective_ids, objective_dim, grouped):
    normalized = advantages.clone()
    valid_advantages = advantages[valid]
    if valid_advantages.numel() == 0:
        return normalized

    global_mean = valid_advantages.mean()
    global_std = valid_advantages.std(unbiased=False)
    if not torch.isfinite(global_std) or global_std < 1e-8:
        global_std = global_std.new_tensor(1.0)

    if not grouped:
        normalized[valid] = (valid_advantages - global_mean) / (global_std + 1e-8)
        return normalized

    valid_indices = torch.nonzero(valid.reshape(-1), as_tuple=False).squeeze(-1)
    normalized_flat = normalized.reshape(-1)
    valid_objectives = objective_ids[valid]

    for objective_id in range(objective_dim):
        objective_mask = valid_objectives == objective_id
        count = int(objective_mask.sum().item())
        if count == 0:
            continue

        values = valid_advantages[objective_mask]
        if count >= 2:
            mean = values.mean()
            std = values.std(unbiased=False)
            if not torch.isfinite(std) or std < 1e-8:
                std = std.new_tensor(1.0)
        else:
            mean = global_mean
            std = global_std

        normalized_flat[valid_indices[objective_mask]] = (values - mean) / (std + 1e-8)

    return normalized

def diversity_auxiliary_loss(diversity_kl, gate, build_taken, valid):
    active_build = (gate * build_taken) > 0.0

    if valid is None:
        valid = torch.ones_like(active_build, dtype=torch.bool)
    active_build = active_build & valid

    active_count = active_build.sum()

    loss = diversity_kl[active_build].sum() / active_count.clamp_min(1)
    return loss, active_count

def build_action_taken(actions):
    if "mode" in actions:
        return (actions["mode"] == MODES["build"]).float().detach()
    assert "build_action" in actions
    return (actions["build_action"] == MODE_ACTIONS["apply"]).float().detach()

@dataclass(frozen=True)
class ConstraintEpisodeSignals:
    mask: np.ndarray
    objective_rewards: np.ndarray
    failure_costs: np.ndarray
    multipliers: np.ndarray
    episode_lens: list[int]

def constraint_episode_signals(episodes, constraint):
    assert constraint in CONSTRAINT_MODES
    active = []
    objective_rewards = []
    failure_costs = []
    multipliers = []
    episode_lens = []

    for episode in episodes:
        episode_len = len(episode)
        assert episode_len >= 1
        infos = episode.get_infos()
        assert len(infos) == episode_len + 1
        for transition in range(episode_len - 1):
            info = infos[transition + 1]
            is_active = info.get(f"{constraint}_constraint_active", 0.0)
            objective_reward = info.get(f"{constraint}_constraint_objective_reward", 0.0)
            failure_cost = info.get(f"{constraint}_constraint_failure_cost", 0.0)
            multiplier = info.get(f"{constraint}_constraint_multiplier", 0.0)
            assert -1.0 <= failure_cost <= 2.0
            if not is_active:
                assert objective_reward == 0.0
                assert failure_cost == 0.0
                assert multiplier == 0.0
            active.append(is_active)
            objective_rewards.append(objective_reward)
            failure_costs.append(failure_cost)
            multipliers.append(multiplier)
        active.append(0.0)
        objective_rewards.append(0.0)
        failure_costs.append(0.0)
        multipliers.append(0.0)
        episode_lens.append(episode_len)

    return ConstraintEpisodeSignals(
        mask=np.asarray(active, dtype=np.bool_),
        objective_rewards=np.asarray(objective_rewards, dtype=np.float32),
        failure_costs=np.asarray(failure_costs, dtype=np.float32),
        multipliers=np.asarray(multipliers, dtype=np.float32),
        episode_lens=episode_lens,
    )

def combined_constraint_targets_and_advantages(values, objective_rewards, failure_costs, multipliers, terminateds, truncateds, gamma, lambda_,):
    # Penalize each transition with its rollout multiplier before GAE. The
    # combined critic also supplies the bootstrap at truncated chunk ends.
    rewards = objective_rewards - multipliers * failure_costs
    targets = compute_value_targets(values, rewards, terminateds, truncateds, gamma, lambda_)
    return targets, targets - values

class PackRideTables(ConnectorV2):
    """Remove only a provably zero suffix before moving the batch to the device."""
    @override(ConnectorV2)
    def __call__(self, *, rl_module, batch, episodes, **kwargs):
        for module_batch in batch.values():
            observations = module_batch[Columns.OBS]
            table = observations["ride_table"]
            occupied = np.flatnonzero(np.any(table != 0, axis=(0, 2)))
            count = int(occupied[-1]) + 1 if len(occupied) else 0
            if count < table.shape[1]:
                observations["ride_table"] = table[:, :count].copy()
        return batch


class PrepareRideValues(ConnectorV2):
    """Share detached predictions through the connector pass, not across updates."""
    @override(ConnectorV2)
    def __call__(self, *, rl_module, batch, episodes, **kwargs):
        def slice_observations(value, start, stop):
            if isinstance(value, dict):
                return {key: slice_observations(item, start, stop) for key, item in value.items()}
            return value[start:stop]

        for module_id, module_batch in batch.items():
            module = rl_module[module_id].unwrapped()
            observations = module_batch[Columns.OBS]
            count = observations["flat"].shape[0]
            chunks = []
            with torch.no_grad():
                for start in tqdm(range(0, count, 256), desc="Prepare critic predictions", disable=count <= 4096):
                    chunk = {Columns.OBS: slice_observations(observations, start, start + 256)}
                    chunks.append(module._compute(chunk, value_only=True))
            module_batch["_ride_value_predictions"] = {
                key: torch.cat([chunk[key] for chunk in chunks]) for key in chunks[0]
            }
        return batch


class ConstraintAdvantageEstimation(ConnectorV2):
    def __init__(self, constraint, gamma=1.0, lambda_=0.95):
        super().__init__()
        assert constraint in CONSTRAINT_MODES
        self.constraint = constraint
        self.gamma = float(gamma)
        self.lambda_ = float(lambda_)

    @override(ConnectorV2)
    def __call__(self, rl_module, batch, episodes, **kwargs):
        single_agent_episodes = list(self.single_agent_episode_iterator(episodes, agents_that_stepped_only=False,))
        for module_id, module_batch in batch.items():
            module = rl_module[module_id].unwrapped()
            if module.is_stateful():
                raise RuntimeError(f"{self.constraint.capitalize()} constraint critics do not support recurrent modules")
            module_episodes = [episode for episode in single_agent_episodes if episode.module_id in (None, module_id)]
            signals = constraint_episode_signals(module_episodes, self.constraint)
            with torch.no_grad():
                prediction, = module.compute_constraint_values(module_batch, self.constraint)
            values = convert_to_numpy(prediction.detach()).astype(np.float32, copy=False)
            assert values.shape == (sum(signals.episode_lens),)
            terminateds = convert_to_numpy(module_batch[Columns.TERMINATEDS]).astype(np.float32, copy=False)
            truncateds = convert_to_numpy(module_batch[Columns.TRUNCATEDS]).astype(np.float32, copy=False)
            targets, policy_advantages = combined_constraint_targets_and_advantages(
                values, signals.objective_rewards, signals.failure_costs,
                signals.multipliers, terminateds, truncateds, self.gamma, self.lambda_,
            )
            device = prediction.device
            module_batch[f"{self.constraint}_constraint_mask"] = torch.as_tensor(signals.mask, device=device)
            module_batch[f"{self.constraint}_constraint_multipliers"] = torch.as_tensor(signals.multipliers, device=device)
            module_batch[f"{self.constraint}_policy_advantages"] = torch.as_tensor(policy_advantages, device=device)
            prefix = f"{self.constraint}_combined"
            module_batch[f"{prefix}_value_targets"] = torch.as_tensor(targets, device=device)
            module_batch[f"{prefix}_advantages"] = module_batch[f"{self.constraint}_policy_advantages"]
            module_batch[f"{prefix}_old_values"] = prediction.detach()
        return batch

class ScenarioObjectiveRewards(ConnectorV2):
    """Feed scenario rewards to the ordinary critic/GAE on every condition."""
    @override(ConnectorV2)
    def __call__(self, *, rl_module, batch, episodes, **kwargs):
        single_agent_episodes = list(self.single_agent_episode_iterator(episodes, agents_that_stepped_only=False))
        for module_id, module_batch in batch.items():
            module = rl_module[module_id].unwrapped()
            assert module.use_goal_residual_heads and not module.is_stateful()
            rewards = []
            for episode in single_agent_episodes:
                if episode.module_id not in (None, module_id):
                    continue
                infos = episode.get_infos()
                assert len(episode) >= 1 and len(infos) == len(episode) + 1
                rewards.extend(info["scenario_objective_reward"] for info in infos[1:len(episode)])
                # AddOneTsToEpisodesAndTruncate supplies a bootstrap-only row.
                rewards.append(0.0)
            reference = module_batch["_ride_value_predictions"]["value"]
            scenario_rewards = reference.new_tensor(rewards)
            assert scenario_rewards.shape == module_batch[Columns.REWARDS].shape
            assert torch.isfinite(scenario_rewards).all()
            module_batch[Columns.REWARDS] = scenario_rewards
            # GAE normalizes its advantages and consumes the prediction cache.
            # Retain the matching critic predictions to recover raw advantages.
            module_batch["_scenario_value_predictions"] = reference.detach()
        return batch


class PrepareRideBatch(ConnectorV2):
    def __init__(self, gamma=1.0, lambda_=0.95,):
        super().__init__()
        self.gamma = float(gamma)
        self.lambda_ = float(lambda_)

    def _prepare_advantages(self, module_id, module, module_batch, episodes, advantages, value_targets, valid, objective_ids, constraint_mask,):
        return advantages, value_targets, valid

    def _normalize_advantages(self, module, module_batch, observations, advantages, advantage_valid, objective_ids, constraint_masks, constraint_mask,):
        normalized_advantages = advantages.clone()
        normalization_masks = [advantage_valid & ~constraint_mask]
        normalization_masks.extend(advantage_valid & family_mask for family_mask in constraint_masks.values())
        for normalization_mask in normalization_masks:
            if normalization_mask.any():
                normalized = normalize_advantages(advantages, normalization_mask, objective_ids, module.objective_dim, grouped=False)
                normalized_advantages[normalization_mask] = normalized[normalization_mask]
        return normalized_advantages

    @override(ConnectorV2)
    def __call__(self, *, rl_module, batch, episodes, metrics=None, **kwargs):
        for module_id, module_batch in batch.items():
            assert Columns.NEXT_OBS not in module_batch
            module = rl_module[module_id].unwrapped()
            observations = module_batch[Columns.OBS]
            coeffs = observations["coeffs"].float()
            advantages = module_batch[Postprocessing.ADVANTAGES]
            value_targets = module_batch[Postprocessing.VALUE_TARGETS]
            if Columns.LOSS_MASK in module_batch:
                valid = module_batch[Columns.LOSS_MASK].bool()
            else:
                valid = torch.ones_like(advantages, dtype=torch.bool)

            for constraint in CONSTRAINT_MODES:
                for key in constraint_batch_keys(constraint):
                    assert key in module_batch, f"Missing constraint signal: {key}"
            constraint_masks = {
                constraint: module_batch[f"{constraint}_constraint_mask"].bool() & valid
                for constraint in CONSTRAINT_MODES
            }
            constraint_count = torch.stack([mask.to(torch.int8) for mask in constraint_masks.values()]).sum(dim=0)
            assert not (constraint_count > 1).any()
            constraint_mask = constraint_count.bool()

            objective_ids = torch.argmax(coeffs[..., -module.objective_dim :], dim=-1)
            advantages, value_targets, advantage_valid = self._prepare_advantages(module_id, module, module_batch, episodes, advantages, value_targets, valid, objective_ids, constraint_mask)
            module_batch[Postprocessing.VALUE_TARGETS] = value_targets
            if module.use_goal_residual_heads:
                # Sum reward components in their original units, before either
                # policy's normalization. Both GAEs use the same gamma/lambda.
                advantages = value_targets - module_batch.pop("_scenario_value_predictions")
                module_batch["scenario_advantages"] = normalize_advantages(
                    advantages, advantage_valid, objective_ids, module.objective_dim,
                    grouped=False,
                )

            advantages = advantages.clone()
            for constraint, family_mask in constraint_masks.items():
                constraint_advantages = module_batch[f"{constraint}_policy_advantages"][family_mask]
                if module.use_goal_residual_heads:
                    advantages[family_mask] += constraint_advantages
                else:
                    advantages[family_mask] = constraint_advantages

            normalized_advantages = self._normalize_advantages(module, module_batch, observations, advantages, advantage_valid, objective_ids, constraint_masks, constraint_mask)
            module_batch[Postprocessing.ADVANTAGES] = normalized_advantages

            if metrics is not None:
                count = advantage_valid.sum().clamp_min(1).float()
                metrics.log_value((module_id, "guest_objective_fraction"), (advantage_valid & (objective_ids == OBJECTIVE_MAPPING[OBJECTIVE_GUESTS_BY])).sum().float()/count, window=1)
                metrics.log_value((module_id, "income_objective_fraction"), (advantage_valid & (objective_ids == OBJECTIVE_MAPPING[OBJECTIVE_MONTHLY_RIDE_INCOME])).sum().float()/count, window=1)
                for constraint, family_mask in constraint_masks.items():
                    metrics.log_value((module_id, f"{constraint}_constraint_step_fraction"), family_mask.sum().float() / count, window=1)
        return batch

class RidePPOTorchLearner(PPOTorchLearner):
    @override(PPOTorchLearner)
    def get_state(self, components=None, *, not_components=None, **kwargs):
        state = super().get_state(components, not_components=not_components, **kwargs)
        if self._check_component("ppo_training_state", components, not_components):
            state["ppo_training_state"] = {
                "kl_coeffs": {
                    module_id: float(self.curr_kl_coeffs_per_module[module_id].item())
                    for module_id in self.module.keys()
                },
                "entropy_coeffs": {
                    module_id: float(self.entropy_coeff_schedulers_per_module[module_id].get_current_value())
                    for module_id in self.module.keys()
                },
                "optimizer_lrs": {
                    name: float(self._optimizer_lr_schedules[optimizer].get_current_value())
                    for name, optimizer in self._named_optimizers.items()
                    if optimizer in self._optimizer_lr_schedules
                },
            }
        if self._check_component("rng_state", components, not_components):
            state["rng_state"] = get_rng_state()
        return state

    @staticmethod
    def _restore_scheduler_value(scheduler, value):
        if scheduler.use_schedule:
            with torch.no_grad():
                scheduler.get_current_value().fill_(value)
        elif float(scheduler.get_current_value()) != value:
            raise ValueError("Checkpoint scheduler value differs from the configured constant")

    @override(PPOTorchLearner)
    def set_state(self, state):
        super().set_state(state)
        if "ppo_training_state" in state:
            training_state = state["ppo_training_state"]
            for module_id, value in training_state["kl_coeffs"].items():
                with torch.no_grad():
                    self.curr_kl_coeffs_per_module[module_id].fill_(value)
            for module_id, value in training_state["entropy_coeffs"].items():
                self._restore_scheduler_value(self.entropy_coeff_schedulers_per_module[module_id], value)
            for name, value in training_state["optimizer_lrs"].items():
                self._restore_scheduler_value(self._optimizer_lr_schedules[self._named_optimizers[name]], value)
        if "rng_state" in state:
            # Restore last, after reconstruction and state loading have finished.
            set_rng_state(state["rng_state"])

    def _diversity_coefficient(self, module_id, module, config):
        if not module.use_diversity_aux_loss_annealing:
            return module.diversity_aux_loss_coeff

        if not (
            isinstance(config.lr, (list, tuple))
            and len(config.lr) == 2
            and config.lr[0][0] == 0
            and config.lr[1][0] > 0
            and config.lr[0][1] > config.lr[1][1]
        ):
            raise ValueError("Diversity annealing requires a two-point decreasing learning-rate schedule starting at step 0")
        optimizers = self.get_optimizers_for_module(module_id)
        assert len(optimizers) == 1
        _, optimizer = optimizers[0]
        # The actual optimizer LR includes stop-timestep capping and checkpoint
        # restoration. Matching its progress also matches RLlib's update timing.
        learning_rate = float(self._get_optimizer_lr(optimizer))
        initial_lr, final_lr = config.lr[0][1], config.lr[1][1]
        remaining = min(1.0, max(0.0, (learning_rate - final_lr) / (initial_lr - final_lr)))
        return module.diversity_aux_loss_coeff * remaining

    def _create_prepare_batch_connector(self):
        return PrepareRideBatch(gamma=self.config.gamma, lambda_=self.config.lambda_)

    def _prepare_loss_context(self, module, batch, observations, valid, constraint_mask, current_distribution, previous_distribution,):
        loss_valid = (valid if valid is not None else torch.ones_like(batch[Postprocessing.ADVANTAGES], dtype=torch.bool))
        return {"base_value_mask": loss_valid if module.use_goal_residual_heads else loss_valid & ~constraint_mask}

    def _mean_kl_loss(self, kl_loss, masked_mean, mean_over, loss_context):
        return masked_mean(kl_loss)

    def _mean_kl_by_head(self, key, values, masked_mean, mean_over, loss_context):
        return masked_mean(values)

    def _policy_loss(self, surrogate_loss, logp_ratio, batch, config, masked_mean, mean_over, loss_context):
        return masked_mean(-surrogate_loss), {}

    def _add_value_loss(self, module, batch, embeddings, config, mean_over, loss_context, mean_value_loss, base_mean_value_loss, zero,):
        return mean_value_loss, {}

    def _diversity_valid(self, valid, observations, loss_context):
        return valid

    def _entropy_weights(self, module):
        return {
            "mode": 1.0,
            "ride_slot": 1.0,
            "marketing_campaign": 1.0,
            # Fixed uniform placement must not reward the decision to build.
            "build_pos": 1.0 if module.use_spatial_map else 0.0,
            "build_type": 1.0,
            "build_price": 1.0,
            "build_queue": 1.0,
            "employee_type": 1.0,
            "price_change": 1.0,
        }

    def _mean_entropy_by_head(self, key, values, masked_mean, mean_over, loss_context):
        return masked_mean(values)

    def _value_explained_variance(self, batch, embeddings, base_value_mask, loss_context, zero,):
        value = embeddings["value"]
        explained = (
            explained_variance(
                batch[Postprocessing.VALUE_TARGETS][base_value_mask],
                value[base_value_mask],
            )
            if base_value_mask.sum() >= 2 else zero)
        return explained, {}

    def _additional_loss_metrics(self, current_distribution, loss_context):
        return {}

    @override(PPOTorchLearner)
    def build(self):
        super().build()
        assert self._learner_connector is not None
        module = self.module["default_policy"].unwrapped()
        self._diversity_coefficient("default_policy", module, self.config)
        self._learner_connector.insert_before(BatchIndividualItems, BatchRideObservations())
        self._learner_connector.insert_before(GeneralAdvantageEstimation, PrepareRideValues())
        for constraint in CONSTRAINT_MODES:
            self._learner_connector.insert_before(
                GeneralAdvantageEstimation,
                ConstraintAdvantageEstimation(
                    constraint,
                    gamma=self.config.gamma,
                    lambda_=self.config.lambda_,
                ),
            )
        if module.use_goal_residual_heads:
            self._learner_connector.insert_before(GeneralAdvantageEstimation, ScenarioObjectiveRewards())
        self._learner_connector.append(self._create_prepare_batch_connector())

    @override(PPOTorchLearner)
    def compute_loss_for_module(self, *, module_id, config: PPOConfig, batch, fwd_out,):
        module = self.module[module_id].unwrapped()
        valid = None
        if Columns.LOSS_MASK in batch:
            valid = batch[Columns.LOSS_MASK].bool()
            valid_count = valid.sum().clamp_min(1)

            def masked_mean(values):
                return values[valid].sum() / valid_count

        else:
            masked_mean = torch.mean

        def mean_over(values, mask):
            return values[mask].sum() / mask.sum().clamp_min(1)

        observations = batch[Columns.OBS]
        loss_valid = (valid if valid is not None else torch.ones_like(batch[Postprocessing.ADVANTAGES], dtype=torch.bool))
        constraint_masks = {
            constraint: batch[f"{constraint}_constraint_mask"].bool() & loss_valid
            for constraint in CONSTRAINT_MODES
        }
        constraint_count = torch.stack([mask.to(torch.int8) for mask in constraint_masks.values()]).sum(dim=0)
        assert not (constraint_count > 1).any()
        constraint_mask = constraint_count.bool()
        distribution_class = module.get_train_action_dist_cls()
        current_distribution = distribution_class.from_logits(fwd_out[Columns.ACTION_DIST_INPUTS])
        previous_distribution = distribution_class.from_logits(batch[Columns.ACTION_DIST_INPUTS])
        loss_context = self._prepare_loss_context(module, batch, observations, valid, constraint_mask, current_distribution, previous_distribution,)
        base_value_mask = loss_context["base_value_mask"]
        logp_ratio = torch.exp(current_distribution.logp(batch[Columns.ACTIONS]) - batch[Columns.ACTION_LOGP])

        kl_terms = previous_distribution.kl_by_head(current_distribution)
        if config.use_kl_loss:
            kl_loss = previous_distribution.kl(current_distribution, terms=kl_terms)
            mean_kl_loss = self._mean_kl_loss(kl_loss, masked_mean, mean_over, loss_context)
        else:
            mean_kl_loss = logp_ratio.new_tensor(0.0)
        kl_by_head = {}
        for key, value in kl_terms.items():
            kl_by_head[key] = self._mean_kl_by_head(key, value, masked_mean, mean_over, loss_context)

        advantages = batch[Postprocessing.ADVANTAGES]
        surrogate_loss = torch.minimum(
            advantages * logp_ratio,
            advantages
            * torch.clamp(
                logp_ratio,
                1.0 - config.clip_param,
                1.0 + config.clip_param,
            ),
        )
        policy_term, policy_metrics = self._policy_loss(
            surrogate_loss,
            logp_ratio,
            batch,
            config,
            masked_mean,
            mean_over,
            loss_context,
        )
        goal_distribution = current_distribution
        if module.use_goal_residual_heads:
            scenario_distribution = distribution_class.from_logits(fwd_out["scenario_action_dist_inputs"])
            goal_distribution = distribution_class.from_logits(fwd_out["goal_action_dist_inputs"])
            scenario_ratio = torch.exp(scenario_distribution.logp(batch[Columns.ACTIONS]) - batch[Columns.ACTION_LOGP])
            goal_ratio = torch.exp(goal_distribution.logp(batch[Columns.ACTIONS]) - batch[Columns.ACTION_LOGP])
            scenario_advantages = batch["scenario_advantages"]
            scenario_surrogate = torch.minimum(
                scenario_advantages * scenario_ratio,
                scenario_advantages * scenario_ratio.clamp(1.0 - config.clip_param, 1.0 + config.clip_param),
            )
            goal_surrogate = torch.minimum(
                advantages * goal_ratio,
                advantages * goal_ratio.clamp(1.0 - config.clip_param, 1.0 + config.clip_param),
            )
            scenario_policy_loss = masked_mean(-scenario_surrogate)
            goal_policy_loss = masked_mean(-goal_surrogate * constraint_mask)
            policy_term = scenario_policy_loss + goal_policy_loss
            policy_metrics.update({
                "scenario_policy_loss": scenario_policy_loss,
                "goal_policy_loss": goal_policy_loss,
            })

        embeddings = fwd_out[Columns.EMBEDDINGS]
        zero = logp_ratio.new_tensor(0.0)
        if config.use_critic:
            assert Columns.VF_PREDS in batch
            values = embeddings["value"]
            targets = batch[Postprocessing.VALUE_TARGETS].float()
            old_values = batch[Columns.VF_PREDS].float()
            clipped_values = old_values + torch.clamp(
                values - old_values,
                min=-config.vf_clip_param,
                max=config.vf_clip_param,
            )
            value_loss = torch.maximum(
                torch.square(values - targets),
                torch.square(clipped_values - targets),
            )
            base_mean_value_loss = mean_over(value_loss, base_value_mask)
        else:
            base_mean_value_loss = zero

        mean_value_loss = base_mean_value_loss
        constraint_metrics = {}
        # Each constraint uses the shared critic to predict its penalized return.
        for constraint, family_mask in constraint_masks.items():
            prefix = f"{constraint}_combined"
            values_for_constraint = embeddings[f"{prefix}_value"]
            targets_for_constraint = batch[f"{prefix}_value_targets"].float()
            constraint_loss = zero
            if config.use_critic:
                old_values_for_constraint = batch[f"{prefix}_old_values"].float()
                clipped = old_values_for_constraint + torch.clamp(values_for_constraint - old_values_for_constraint, min=-config.vf_clip_param, max=config.vf_clip_param,)
                constraint_loss = mean_over(
                    torch.maximum(
                        torch.square(values_for_constraint - targets_for_constraint),
                        torch.square(clipped - targets_for_constraint),
                    ),
                    family_mask,
                )
                mean_value_loss = mean_value_loss + constraint_loss
            constraint_metrics[f"{prefix}_vf_loss"] = constraint_loss
            constraint_metrics[f"{prefix}_advantage_mean"] = mean_over(batch[f"{prefix}_advantages"], family_mask)
            constraint_metrics[f"{prefix}_vf_explained_var"] = (
                explained_variance(
                    targets_for_constraint[family_mask],
                    values_for_constraint[family_mask],
                )
                if family_mask.sum() >= 2
                else zero
            )

            constraint_metrics[f"{constraint}_constraint_step_count"] = family_mask.sum().float()
            constraint_metrics[f"{constraint}_multiplier_mean"] = mean_over(batch[f"{constraint}_constraint_multipliers"], family_mask,)
            constraint_metrics[f"{constraint}_policy_advantage_mean"] = mean_over(batch[f"{constraint}_policy_advantages"], family_mask,)

        mean_value_loss, value_metrics = self._add_value_loss(
            module,
            batch,
            embeddings,
            config,
            mean_over,
            loss_context,
            mean_value_loss,
            base_mean_value_loss,
            zero,
        )

        dist_inputs = fwd_out[Columns.ACTION_DIST_INPUTS]
        type_logits, type_mask = goal_distribution.build_type_logits_and_mask(batch[Columns.ACTIONS])
        type_mask = type_mask.float()
        masked_type_logits = type_logits.masked_fill(type_mask <= 0, -1e9)
        log_probability = torch.log_softmax(masked_type_logits, dim=-1)
        diversity_valid = self._diversity_valid(valid, observations, loss_context)
        coeffs = observations["coeffs"]
        high_active, low_active, _ = module._split_coeffs(coeffs)
        active = torch.maximum(high_active, low_active)
        even_active = (active[..., TARGET_INDICES["ride_type_evenness"]] > 0.5).float()
        valid_types = type_mask.sum(dim=-1)
        gate = (even_active * (valid_types > 0.5).float()).detach()
        target = observations["diversity_build_type_target"].float() * type_mask
        target_mass = target.sum(dim=-1, keepdim=True)
        target = target / target_mass.clamp_min(1e-8)
        gate = gate * (target_mass.squeeze(-1) > 1e-8).float()
        safe_target = target.clamp_min(1e-8)
        diversity_kl = (target * (torch.log(safe_target) - log_probability)).sum(dim=-1)
        gate = gate.detach()
        build_taken = build_action_taken(batch[Columns.ACTIONS])
        diversity_loss, diversity_active_build_count = diversity_auxiliary_loss(diversity_kl, gate, build_taken, diversity_valid,)

        value_term = config.vf_loss_coeff * mean_value_loss
        entropy_coeff = self.entropy_coeff_schedulers_per_module[module_id].get_current_value()
        entropy_weights = self._entropy_weights(module)
        entropy_by_head = current_distribution.entropy_by_head(normalize=True)
        entropy_means = {}
        for key, value in entropy_by_head.items():
            entropy_means[key] = self._mean_entropy_by_head(key, value, masked_mean, mean_over, loss_context)
        entropy_term = logp_ratio.new_tensor(0.0)
        for key, value in entropy_means.items():
            entropy_term = entropy_term - (entropy_coeff * entropy_weights.get(key, 0.0) * value)
        mean_entropy = sum(entropy_means.values())
        kl_term = (
            self.curr_kl_coeffs_per_module[module_id] * mean_kl_loss
            if config.use_kl_loss
            else logp_ratio.new_tensor(0.0)
        )
        diversity_coeff = self._diversity_coefficient(module_id, module, config)
        total_loss = (
            policy_term
            + value_term
            + entropy_term
            + kl_term
            + diversity_coeff * diversity_loss
        )

        value_explained_variance, explained_variance_metrics = (
            self._value_explained_variance(
                batch,
                embeddings,
                base_value_mask,
                loss_context,
                zero,
            )
        )

        metric_values = {
            POLICY_LOSS_KEY: policy_term,
            VF_LOSS_KEY: mean_value_loss,
            LEARNER_RESULTS_VF_LOSS_UNCLIPPED_KEY: mean_value_loss,
            LEARNER_RESULTS_VF_EXPLAINED_VAR_KEY: value_explained_variance,
            ENTROPY_KEY: mean_entropy,
            LEARNER_RESULTS_KL_KEY: mean_kl_loss,
            "diversity_aux": diversity_loss,
            "diversity_aux_weighted": diversity_coeff * diversity_loss,
            "diversity_aux_coeff": diversity_coeff,
            "diversity_aux_active_build_count": diversity_active_build_count.float(),
        }
        metric_values.update(policy_metrics)
        metric_values.update(value_metrics)
        metric_values.update(explained_variance_metrics)
        metric_values.update(self._additional_loss_metrics(current_distribution, loss_context))
        metric_values.update({"base_vf_loss": base_mean_value_loss,})
        for key, value in entropy_means.items():
            metric_values[f"entropy_head/{key}"] = value
        metric_values.update(constraint_metrics)
        for key, value in kl_by_head.items():
            metric_values[f"kl_head/{key}"] = value
        self.metrics.log_dict(metric_values, key=module_id, window=1)
        return total_loss

    @override(PPOTorchLearner)
    def after_gradient_based_update(self, *, timesteps):
        super().after_gradient_based_update(timesteps=timesteps)
        for module in self.module._rl_modules.values():
            for name, parameter in module.named_parameters():
                if not torch.isfinite(parameter).all():
                    raise ValueError(f"Non-finite parameter detected in {name}")
