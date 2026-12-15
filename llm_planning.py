# rctrl

import argparse
import csv
import json
import os
import time
import pickle
import random
from glob import glob
from datetime import datetime

import numpy as np
from openai import OpenAI
from pydantic import ValidationError

from gen_envs.rct import (
    PRICE_BINS,
    QUEUE_LINE_LENGTH_BINS,
    RCTEnv,
)
from env_config import env_config
from gen_envs.consts import (
    NUM_TICKS_PER_WEEK,
    MARKETING_CAMPAIGN_TYPES,
    MARKETING_CAMPAIGN_WEEKS,
    PARK_ADVERTISING,
    MODE_ACTIONS,
    STAFF_TYPES,
)
from gen_envs.objectives import (
    MAX_NUM_MONTHS_FOR_INCOME_OBJECTIVE,
    OBJECTIVE_GUESTS_BY,
    OBJECTIVE_MONTHLY_RIDE_INCOME,
)
from gen_envs.helpers import prettify_ride_name
from llm_planning_models import (
    MAX_PLAN_ACTIONS,
    RCTLLMAction,
    RCTLLMPlan,
    RCTLLMPlanWithoutEstimate,
    RCTPlan,
)
from llm_episode_schedule import objective_for_episode
from llm_result_paths import api_plan_directory, local_model_identity, local_plan_directory, short_component
from llm_client import create_structured_response
from llm_prompt import (
    DEFAULT_PROMPT,
    PROMPT_MODES,
    ROLLING_METRICS,
    get_game_rules_string,
    get_planning_snapshot,
    get_rolling_stats_string,
    validate_prompt,
)
from paths import SlurmTqdm as tqdm, is_nibi

API = True
#API_MODEL = "gpt-5-nano-2025-08-07"
API_MODEL = "gpt-6-luna"
NIBI_LLM_BASE_URL = os.environ.get("NIBI_LLM_BASE_URL", "http://127.0.0.1:8000/v1")
NIBI_LLM_MODEL = os.environ.get("NIBI_LLM_MODEL")
USE_NIBI_LLM = is_nibi()

client = None

PLAN_DAY_LENGTH = 60
PLAN_WEEK_LENGTH = 7
MONTHLY_INCOME_SCALE = 10.0
NIBI_MAX_COMPLETION_TOKENS = 8192
NIBI_LENGTH_RETRY_ATTEMPTS = 1
PLAN_VALIDATION_RETRY_ATTEMPTS = 2


def print_api_request_usage(model, usage):
    print(
        f"API request tokens: input={usage.input_tokens:,}, "
        f"output={usage.output_tokens:,}, total={usage.total_tokens:,}",
        flush=True,
    )
    if model != "gpt-6-luna" and not model.startswith("gpt-6-luna-"):
        print(f"Estimated request cost: unavailable for {model}", flush=True)
        return

    # Standard USD rates per million tokens, verified 2026-10-06:
    # https://developers.openai.com/api/docs/models/gpt-6-luna
    input_rate = 0.10
    cached_input_rate = 0.01
    cache_write_rate = 0.125
    output_rate = 0.50
    if usage.input_tokens > 272_000:
        input_rate *= 2
        cached_input_rate *= 2
        cache_write_rate *= 2
        output_rate *= 1.5
    usage_details = usage.model_dump().get("input_tokens_details") or {}
    cached_tokens = usage_details.get("cached_tokens") or 0
    cache_write_tokens = usage_details.get("cache_write_tokens") or 0
    uncached_tokens = usage.input_tokens - cached_tokens - cache_write_tokens
    input_cost = (
        uncached_tokens * input_rate
        + cached_tokens * cached_input_rate
        + cache_write_tokens * cache_write_rate
    ) / 1_000_000
    output_cost = usage.output_tokens * output_rate / 1_000_000
    print(
        f"Estimated request cost ({model}, standard rates): "
        f"${input_cost + output_cost:.6f} USD "
        f"(input=${input_cost:.6f}, output=${output_cost:.6f})",
        flush=True,
    )


def _to_builtin(value):
    if isinstance(value, np.ndarray):
        return _to_builtin(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {
            str(key): _to_builtin(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_to_builtin(item) for item in value]
    return value


def deprettify_ride_name(ride_name):
    return "RIDE_TYPE_" + ride_name.replace(' ', '_').upper()


class LLMPlanner:
    def __init__(self, prompt=DEFAULT_PROMPT):
        self.prompt = validate_prompt(prompt)
        self.include_rolling = self.prompt in ('basic_and_rolling', 'basic_and_rules_and_rolling')
        self.weekly_snapshots = []
        self.llm_requests = []
        self.planning_state_history = []
        self.episode_seed = None
        self.api_token_budget = None
        self.api_max_output_tokens = None
        self.result_model = None
        self.training_mode = None

    def get_models(self):
        if self.prompt == 'basic_and_estimate':
            return RCTLLMPlan, RCTLLMPlan
        return RCTLLMPlanWithoutEstimate, RCTLLMPlanWithoutEstimate
    
    def send_prompt(self, messages, prompt, tokens):
        global client
        if client is None:
            if USE_NIBI_LLM:
                client = OpenAI(base_url=NIBI_LLM_BASE_URL, api_key="no-key")
            elif API:
                client = OpenAI()
        api_model, local_model = self.get_models()
        tokens_before = dict(tokens)

        if USE_NIBI_LLM:
            prompt += "\n\nOutput JSON only, conforming to the provided schema."
            print("Sending new message:", prompt)
            print("Waiting for response from the Nibi LLM server...")
            model = NIBI_LLM_MODEL
            if model is None:
                models = client.models.list().data
                assert len(models) == 1, "Expected one model from the Nibi LLM server"
                model = models[0].id
            provider = "nibi"
            response_message = None
            for attempt_index in tqdm(
                range(NIBI_LENGTH_RETRY_ATTEMPTS + 1),
                desc="Requesting action plan",
                unit="request",
                leave=False,
            ):
                request_prompt = prompt
                if attempt_index > 0:
                    request_prompt += f"""

Your previous response exceeded the generation limit. Return exactly
{MAX_PLAN_ACTIONS} complete weekly entries, using null action fields for idle
weeks. Prioritize only the highest-impact actions. You may reason carefully,
but reserve enough output tokens to finish the complete JSON object.
"""
                    print(
                        "Retrying the Nibi LLM request with a bounded-plan "
                        "instruction"
                    )
                messages.append({"role": "user", "content": request_prompt})
                response = create_structured_response(
                    client,
                    "chat",
                    model=model,
                    messages=[messages[-1]],
                    max_tokens=NIBI_MAX_COMPLETION_TOKENS,
                    schema=local_model.model_json_schema(),
                )
                print("LLM response object:", response)
                choice = response.choices[0]
                response_message = choice.message.content
                messages.append({
                    "role": "assistant",
                    "content": response_message or "",
                })

                token_usage = {
                    'input': response.usage.prompt_tokens,
                    'output': response.usage.completion_tokens,
                    'total': response.usage.total_tokens,
                }
                for token_type, token_count in token_usage.items():
                    tokens[token_type] += token_count
                self.llm_requests.append({
                    "request_index": len(self.llm_requests),
                    "provider": provider,
                    "model": model,
                    "attempt_index": attempt_index,
                    "prompt": request_prompt,
                    "response": response_message,
                    "finish_reason": choice.finish_reason,
                    "response_repairs": [],
                    "token_usage": token_usage,
                    "cumulative_token_usage": dict(tokens),
                })

                if choice.finish_reason == "length":
                    if attempt_index < NIBI_LENGTH_RETRY_ATTEMPTS:
                        continue
                    raise RuntimeError(
                        "The Nibi LLM response exhausted its generation "
                        "budget before producing a complete structured plan, "
                        "including the bounded retry"
                    )
                if response_message is None or not response_message.strip():
                    raise RuntimeError(
                        "The Nibi LLM returned an empty structured response"
                    )
                print("LLM reply:", response_message)
                break

        elif API:
            prompt += "\n\nAdhere to the provided structured output."
            messages.append({"role": "user", "content": prompt})
            print("Sending new message:", prompt)
            #input("Press enter to continue")
            print("Waiting for response...")
            response = create_structured_response(
                client,
                "openai",
                model=API_MODEL,
                messages=[messages[-1]],
                schema=api_model.model_json_schema(),
                max_tokens=self.api_max_output_tokens,
                token_budget=self.api_token_budget,
            )
            print("LLM response object:", response)
            response_message = response.output_text
            print("LLM reply:", response_message)

            print_api_request_usage(API_MODEL, response.usage)
            tokens['input'] += response.usage.input_tokens
            tokens['output'] += response.usage.output_tokens
            tokens['total'] += response.usage.total_tokens
            provider = "openai"
            model = API_MODEL

        else:
            prompt += "\n\nPlease output in JSON ONLY, according to the following structured output schema: " + str(local_model.model_json_schema())
            messages.append({"role": "user", "content": prompt})
            print("Send the following message:")
            print(prompt)
            load_fname = "plan.txt"
            print("Save the plan to", load_fname)
            while not os.path.exists(load_fname):
                time.sleep(2)
            with open(load_fname, "r") as f:
                response_message = f.read()
            print("Plan loaded; deleting file.")
            os.remove(load_fname)
            provider = "manual"
            model = None

        if USE_NIBI_LLM:
            return response_message

        messages.append({"role": "assistant", "content": response_message})
        token_usage = {
            token_type: tokens[token_type] - tokens_before[token_type]
            for token_type in ('input', 'output', 'total')
        }
        self.llm_requests.append({
            "request_index": len(self.llm_requests),
            "provider": provider,
            "model": model,
            "prompt": messages[-2]["content"],
            "response": response_message,
            "response_repairs": [],
            "token_usage": token_usage,
            "cumulative_token_usage": dict(tokens),
        })

        if API and self.api_max_output_tokens is not None and response.status != "completed":
            raise RuntimeError(
                f"API plan is {response.status}: {response.incomplete_details}. "
                "If the output limit was reached, increase --max-output-tokens."
            )
        return response_message

    def get_state_snapshot(self, env):
        errors = dict(env.errors)
        errors.update(env.on_win_errors)
        return _to_builtin({
            "day": env.cur_day,
            "month": env.cur_month,
            "step": env.cur_step,
            "sim_result": env.sim_result,
            "values": dict(env.values),
            "targets": dict(env.targets),
            "errors": errors,
            "num_workers": dict(env.num_workers),
        })

    def get_action_record(
        self,
        env,
        episode_index,
        action_attempt,
        action,
        env_action,
        result,
        state_before,
        tokens,
        actions_taken_count_before,
        reward=None,
        terminated=False,
        truncated=False,
    ):
        request_index = action.get('_llm_request_index')
        request_tokens = {'input': 0, 'output': 0, 'total': 0}
        if request_index is not None:
            request_tokens = dict(
                self.llm_requests[request_index]['token_usage']
            )
        parallel_results = {}
        if len(env.actions_taken) > actions_taken_count_before:
            parallel_results = dict(env.last_parallel_action_results)
        return _to_builtin({
            "episode": episode_index if episode_index is not None else 0,
            "action_attempt": action_attempt,
            "episode_step_before": state_before["step"],
            "planned_day": int(action['day']),
            "day_before": state_before["day"],
            "day_after": env.cur_day,
            "month_after": env.cur_month,
            "modes": list(action['modes']),
            "llm_action": {
                key: value
                for key, value in action.items()
                if not key.startswith('_')
            },
            "env_action": env_action,
            "result": result,
            "parallel_results": parallel_results,
            "reward": reward,
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "sim_result": env.sim_result,
            "llm_request_index": request_index,
            "request_input_tokens": request_tokens['input'],
            "request_output_tokens": request_tokens['output'],
            "request_total_tokens": request_tokens['total'],
            "cumulative_input_tokens": tokens['input'],
            "cumulative_output_tokens": tokens['output'],
            "cumulative_total_tokens": tokens['total'],
            "state_before": state_before,
            "state_after": self.get_state_snapshot(env),
        })

    def initialize_action_trace(self, actions_fname, fieldnames):
        with open(actions_fname, "w", newline="") as output_file:
            writer = csv.DictWriter(output_file, fieldnames=fieldnames)
            writer.writeheader()

    def append_csv_row(self, output_fname, row, fieldnames):
        csv_row = {}
        for fieldname in fieldnames:
            value = row[fieldname]
            if isinstance(value, (dict, list)):
                value = json.dumps(
                    value,
                    separators=(",", ":"),
                    sort_keys=True,
                )
            csv_row[fieldname] = value
        with open(output_fname, "a", newline="") as output_file:
            writer = csv.DictWriter(output_file, fieldnames=fieldnames)
            writer.writerow(csv_row)

    def get_episode_summary(
        self,
        env,
        park_filename,
        episode_index,
        episode_return,
        action_attempts,
        failed_action_attempts,
        terminated,
        truncated,
        tokens,
    ):
        values = dict(env.values)
        targets = dict(env.targets)
        errors = dict(env.errors)
        errors.update(env.on_win_errors)
        if env.objective_type == OBJECTIVE_GUESTS_BY:
            objective_metric = "num_guests"
            objective_target = float(env.objective_num_guests)
            objective_observed = float(values["num_guests"])
        elif env.objective_type == OBJECTIVE_MONTHLY_RIDE_INCOME:
            objective_metric = "monthly_ride_income"
            objective_target = (
                float(env.objective_currency) / MONTHLY_INCOME_SCALE
            )
            objective_observed = (
                float(values["monthly_ride_income"])
                / MONTHLY_INCOME_SCALE
            )
        else:
            objective_metric = "unsupported"
            objective_target = np.nan
            objective_observed = np.nan
        row = {
            "kind": "llm_planner",
            "prompt": self.prompt,
            "episode": episode_index if episode_index is not None else 0,
            "objective_type": env.objective_type,
            "seed": self.episode_seed,
            "objective_num_guests": env.objective_num_guests,
            "objective_num_months": env.objective_num_months,
            "objective_currency": (
                env.objective_currency / MONTHLY_INCOME_SCALE
            ),
            "park_filename": park_filename,
            "episode_steps": env.cur_step,
            "action_attempts": action_attempts,
            "failed_action_attempts": failed_action_attempts,
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "sim_result": env.sim_result,
            "won_objective": values.get("won_objective", 0.0),
            "objective_metric": objective_metric,
            "objective_target": objective_target,
            "objective_observed": objective_observed,
            "objective_margin": objective_observed - objective_target,
            "return": float(episode_return),
            "final_episode_guests": values.get("num_guests", np.nan),
            "final_episode_park_rating": values.get(
                "park_rating",
                np.nan,
            ),
            "final_episode_monthly_ride_income": (
                values.get("monthly_ride_income", np.nan)
                / MONTHLY_INCOME_SCALE
            ),
            "input_tokens": tokens['input'],
            "output_tokens": tokens['output'],
            "total_tokens": tokens['total'],
            "llm_requests": len(self.llm_requests),
        }
        if USE_NIBI_LLM or not API:
            row["model"] = self.result_model
            row["mode"] = self.training_mode
        for target in env.target_ranges:
            name = target.name
            row[f"value_{name}"] = values.get(name, np.nan)
            row[f"target_{name}"] = targets.get(name, np.nan)
            row[f"error_{name}"] = errors.get(name, np.nan)
        return _to_builtin(row)

    def print_episode_result(self, episode_summary):
        result = {
            "sim_result": episode_summary["sim_result"],
            "won_objective": episode_summary["won_objective"],
            "objective_num_months": episode_summary["objective_num_months"],
            "objective_metric": episode_summary["objective_metric"],
            "objective_target": episode_summary["objective_target"],
            "objective_observed": episode_summary["objective_observed"],
            "objective_margin": episode_summary["objective_margin"],
            "final_episode_guests": episode_summary[
                "final_episode_guests"
            ],
            "final_episode_park_rating": episode_summary[
                "final_episode_park_rating"
            ],
            "final_episode_monthly_ride_income": episode_summary[
                "final_episode_monthly_ride_income"
            ],
            "action_attempts": episode_summary["action_attempts"],
            "failed_action_attempts": episode_summary[
                "failed_action_attempts"
            ],
        }
        print(
            "Episode result:",
            json.dumps(_to_builtin(result), sort_keys=True),
        )

    def append_episode_summary(self, episodes_fname, row):
        fieldnames = list(row)
        output_exists = os.path.exists(episodes_fname)
        with open(episodes_fname, "a", newline="") as output_file:
            writer = csv.DictWriter(output_file, fieldnames=fieldnames)
            if not output_exists:
                writer.writeheader()
            writer.writerow(row)

    def process_action(self, env, action):

        day = int(action['day'])
        if day > env.cur_day:
            days = day - env.cur_day
            print(f"Advancing simulation by {days} days (day {env.cur_day} -> {day})")
            NUM_TICKS_PER_DAY = NUM_TICKS_PER_WEEK // 7
            env._run_simulation(num_ticks=days*NUM_TICKS_PER_DAY)
            env.prev_values = dict(env.values)
            env.prev_thought_counts = dict(env.thought_counts)
            env.values = env._get_values()
            env.update_target_errors()
            env._fix_action_mask()

        selected_modes = set(action['modes'])
        skipped_modes = {}
        env_action = {
            'build_action': MODE_ACTIONS['no-op'],
            'marketing_action': MODE_ACTIONS['no-op'],
            'marketing_campaign_type': 0,
            'marketing_ride_slot': 0,
            'position': 0,
            'price': PRICE_BINS.index(1.0),
            'price_change_action': MODE_ACTIONS['no-op'],
            'price_change_price': PRICE_BINS.index(1.0),
            'price_change_ride_slot': 0,
            'queue_line_length': 0,
            'type': 0,
        }
        env_action.update({
            'fire_action': MODE_ACTIONS['no-op'],
            'fire_employee_type': 0,
            'hire_action': MODE_ACTIONS['no-op'],
            'hire_employee_type': 0,
        })
        if 'fire' in selected_modes:
            worker_type = action['fire_employee_type']
            if env.num_fireable_workers[worker_type] <= 0:
                skipped_modes['fire'] = (
                    f"Cannot fire a {worker_type}: no {worker_type} "
                    "employees are available to fire. Choose another action."
                )
                selected_modes.remove('fire')

        rides_sorted = env._get_sorted_rides_for_slots()
        ride_slots_by_id = {
            int(ride.id): slot for slot, ride in enumerate(rides_sorted)
        }

        if 'build' in selected_modes:
            ride_name = deprettify_ride_name(action['build_ride_type'])
            ride_type = [
                i for i, ride_data in enumerate(env.ride_types)
                if ride_data.name == ride_name
            ][0]
            valid_positions = np.flatnonzero(
                env.valid_positions_for_type[ride_type]
            )
            if len(valid_positions) == 0:
                ride_price = float(np.min(env.build_cost_estimate[ride_type])) / 10
                available_cash = env.values['cash_and_loan'] / 10
                if ride_type in env.ride_types_impossible_to_build:
                    err_msg = (
                        "No spatially feasible position remains for "
                        f"{action['build_ride_type']}"
                    )
                elif available_cash < ride_price:
                    err_msg = (
                        f"Not enough cash to build {action['build_ride_type']}: "
                        f"requires at least ${ride_price:.2f}, but only "
                        f"${int(available_cash)} is currently available"
                    )
                else:
                    err_msg = (
                        f"{action['build_ride_type']} is currently unavailable: "
                        "no valid build position/queue combination. It may be "
                        "unresearched, excluded for this episode, or blocked by "
                        "placement constraints; choose a currently buildable ride."
                    )
                skipped_modes['build'] = err_msg
                selected_modes.remove('build')
            elif not env.valid_queue_lengths[ride_type, QUEUE_LINE_LENGTH_BINS.index(int(action['build_queue_length']))]:
                skipped_modes['build'] = 'This queue length is currently unavailable due to budget or placement constraints; choose an available queue length or another ride'
                selected_modes.remove('build')
            else:
                env_action.update({
                    'build_action': MODE_ACTIONS['apply'],
                    'position': int(np.random.choice(valid_positions)),
                    'price': PRICE_BINS.index(
                        int(action['build_default_price_percent']) / 100
                    ),
                    'queue_line_length': QUEUE_LINE_LENGTH_BINS.index(
                        int(action['build_queue_length'])
                    ),
                    'type': ride_type,
                })

        if 'marketing' in selected_modes:
            campaign_type = MARKETING_CAMPAIGN_TYPES.index(action['marketing_campaign_type'])
            marketing_slot = 0
            err_msg = None
            if not env.valid_marketing_campaigns[campaign_type]:
                err_msg = "Marketing campaign is unavailable, already active, or unaffordable"
            elif campaign_type != PARK_ADVERTISING:
                marketing_ride_id = int(action['marketing_ride_id'])
                if marketing_ride_id not in ride_slots_by_id:
                    err_msg = f"Unknown marketing ride ID {marketing_ride_id}"
                else:
                    marketing_slot = ride_slots_by_id[marketing_ride_id]
                    if not env.marketing_ride_masks[campaign_type, marketing_slot]:
                        err_msg = f"Ride ID {marketing_ride_id} is not eligible for this campaign"
            if err_msg is not None:
                skipped_modes['marketing'] = err_msg
                selected_modes.remove('marketing')
            else:
                env_action.update({
                    'marketing_action': MODE_ACTIONS['apply'],
                    'marketing_campaign_type': campaign_type,
                    'marketing_ride_slot': marketing_slot,
                })

        if 'price_change' in selected_modes:
            price_change_ride_id = int(action['price_change_ride_id'])
            if price_change_ride_id not in ride_slots_by_id:
                skipped_modes['price_change'] = (
                    f"Unknown price-change ride ID {price_change_ride_id}"
                )
                selected_modes.remove('price_change')
            else:
                env_action.update({
                    'price_change_action': MODE_ACTIONS['apply'],
                    'price_change_price': PRICE_BINS.index(
                        int(action['price_change_default_price_percent']) / 100
                    ),
                    'price_change_ride_slot': ride_slots_by_id[
                        price_change_ride_id
                    ],
                })

        if len(selected_modes) == 0:
            return {
                'err_no': 1,
                'err_msg': '; '.join(skipped_modes.values()),
                'skipped_modes': skipped_modes,
            }, env_action

        for staff_mode in ('hire', 'fire'):
            if staff_mode not in selected_modes:
                continue
            worker_type = action[f'{staff_mode}_employee_type']
            employee_type = STAFF_TYPES[worker_type]
            env_action.update({
                f'{staff_mode}_action': MODE_ACTIONS['apply'],
                f'{staff_mode}_employee_type': employee_type,
            })

        print("Taking parallel action:", selected_modes)
        result = env._apply_action(env_action)
        if len(skipped_modes) > 0:
            result = dict(result)
            result['skipped_modes'] = skipped_modes
            if 'build' in skipped_modes and result['err_no'] == 0:
                # Later planned actions may depend on the missing ride.
                result['err_no'] = 1
                result['partial_action_applied'] = True
                applied_modes = [
                    mode for mode in action['modes']
                    if mode in selected_modes and mode != 'no-op'
                ]
                result['err_msg'] = (
                    '; '.join(skipped_modes.values())
                    + '. Other selected modes executed successfully: '
                    + ', '.join(applied_modes)
                )
                return result, env_action
        if result['err_no'] != 0:
            failed_modes = [
                mode_name
                for mode_name, mode_result
                in env.last_parallel_action_results.items()
                if mode_result['err_no'] != 0
            ]
            result = dict(result)
            if (
                'build' in selected_modes
                and ride_type in env.ride_types_impossible_to_build
            ):
                build_error = (
                    "No spatially feasible position remains for "
                    f"{action['build_ride_type']}"
                )
                if result.get('err_msg'):
                    build_error += f". Environment error: {result['err_msg']}"
                result['err_msg'] = build_error
            if not result.get('err_msg'):
                result['err_msg'] = (
                    "Failed parallel modes: " + ", ".join(failed_modes)
                )
        return result, env_action

    def get_thought_percentages(self, env):
        num_guests = max(1, env.values['num_guests'])
        return {
            thought_type: round(count / num_guests * 100)
            for thought_type, count in env.thought_counts.items()
            if count > 0
        }

    def top_guest_thoughts(self, env):
        thought_pcts = self.get_thought_percentages(env)
        top_thoughts = sorted(thought_pcts, key=env.thought_counts.get, reverse=True)[:10]
        min_count = 0.10 * env.values['num_guests']
        thoughts = []
        for thought_type in top_thoughts:
            if env.thought_counts[thought_type] < min_count:
                continue
            pct = thought_pcts[thought_type]
            change_s = ''
            if self.include_rolling and len(self.planning_state_history) >= 2:
                previous = self.planning_state_history[-2]['thought_pcts']
                delta = pct - previous.get(thought_type, 0)
                change_s = f", {delta:+d} percentage points since the last plan"
            thoughts.append(f"{thought_type} ({pct}%{change_s})")
        return "Top 10 guest thoughts: " + (", ".join(thoughts) or "none")

    def record_planning_state(self, env):
        snapshot = get_planning_snapshot(env)
        snapshot['thought_pcts'] = self.get_thought_percentages(env)
        if (
            len(self.planning_state_history) > 0
            and self.planning_state_history[-1]['day'] == snapshot['day']
        ):
            self.planning_state_history[-1] = snapshot
        else:
            self.planning_state_history.append(snapshot)
        if len(self.planning_state_history) > 8:
            del self.planning_state_history[:-8]

    def get_trends_string(self):
        if len(self.planning_state_history) < 2:
            return "Recent trend: no previous planning observation is available."
        previous = self.planning_state_history[-2]
        current = self.planning_state_history[-1]

        trend_parts = []
        for name, label, prefix in ROLLING_METRICS:
            current_value = current[name]
            previous_value = previous[name]
            if np.isnan(current_value) or np.isnan(previous_value):
                continue
            delta = int(round(current_value - previous_value))
            trend_parts.append(f"{label} {prefix}{delta:+d}")
        return "Changes since the last plan: " + ", ".join(trend_parts) + "."

    def get_rolling_stats_string(self):
        return get_rolling_stats_string(self.planning_state_history)

    def get_plan_rolling_stats_string(self):
        previous, current = self.planning_state_history[-2:]
        elapsed_days = current['day'] - previous['day']
        history = [previous, *self.weekly_snapshots, current]
        return get_rolling_stats_string(history, num_weeks=round(elapsed_days / PLAN_WEEK_LENGTH, 2))

    def get_active_marketing_string(self, env):
        campaigns = []
        for campaign_type, name in enumerate(MARKETING_CAMPAIGN_TYPES):
            remaining = float(env.marketing_campaign_remaining[campaign_type])
            if remaining <= 0:
                continue
            weeks_left = int(round(remaining * MARKETING_CAMPAIGN_WEEKS))
            target = ""
            if campaign_type != PARK_ADVERTISING:
                for ride in env.ride_list:
                    pct = ride.marketing_pct if campaign_type == 0 else ride.free_ride_marketing_pct
                    if pct > 0:
                        target = f" for ride ID {ride.id}"
                        break
            campaigns.append(f"{name}{target}: {weeks_left} week(s) left")
        return "; ".join(campaigns) or "none"

    def get_spatially_impossible_ride_names(self, env):
        return [
            prettify_ride_name(env.ride_types[ride_type].name)
            for ride_type in sorted(env.ride_types_impossible_to_build)
            if env.ride_type_researched[ride_type]
        ]

    def get_action_error_context(self, env, result_of_last_action):
        assert 'err_msg' in result_of_last_action, (
            f"Error message not found in result: {result_of_last_action}"
        )
        err_msg = result_of_last_action['err_msg']
        if 'No spatially feasible position' not in err_msg:
            return err_msg

        invalid_ride_types = self.get_spatially_impossible_ride_names(env)
        if len(invalid_ride_types) == 0:
            return err_msg
        return (
            err_msg
            + " Do not attempt these spatially impossible ride types again "
            "in this episode: "
            + ", ".join(invalid_ride_types)
            + "."
        )

    def get_stats_string(self, env, ride_prices):
        values = env.values
        stats_s = f"""Here are the current park statistics:
Scenario name: {env.cur_park_filename}
Current day: {env.cur_day}
Num handymen: {int(values['num_handymans'])}
Num entertainers: {int(values['num_entertainers'])}
Num security guards: {int(values['num_securitys'])}
Num mechanics: {int(values['num_mechanics'])}"""

        ride_strs = []
        for ride in env.ride_list:
            ride_name = prettify_ride_name(env.ride_types[ride.ride_types_index].name)
            ride_s = f"Ride ID {ride.id}: {ride_name}"
            if self.prompt != 'limited':
                ride_stats = env.ride_stats_by_id.get(ride.id, {})
                reliability = ride_stats.get('reliabilityPercentage')
                downtime = ride_stats.get('downtime')
                reliability_s = f"{reliability}%" if reliability is not None else "unknown"
                downtime_s = f"{downtime}%" if downtime is not None else "unknown"
                ride_s += (
                    f", reliability: {reliability_s}, downtime: {downtime_s}, "
                    f"ticket price multiplier x{ride.price}"
                )
            ride_strs.append(ride_s)
        built_rides_s = '\n'.join(ride_strs) or 'none'
        if self.prompt == 'limited':
            return stats_s + f"\nCurrent rides in the park: {built_rides_s}"

        assert env.sim_result not in ['won', 'lost']
        buildable_rides_s = '; '.join([
            self.get_build_cost_string(env, i)
            for i in np.flatnonzero(env.valid_build_types)
        ]) or 'none'
        cash = values.get('cash')
        cash_s = 'unavailable' if cash is None else f"${int(cash/10)}"
        finance_parts = []
        for finance_name in (
            'ride_construction', 'ride_running_costs', 'land_purchase', 'landscaping',
            'shop_stock', 'food_drink_stock', 'staff_wages', 'marketing', 'research', 'loan_interest',
        ):
            value_name = f'finance_{finance_name}'
            if value_name in values:
                label = finance_name.replace('_', ' ')
                finance_parts.append(f"{label} ${int(values[value_name]/10)}")
        finance_s = ', '.join(finance_parts) or 'unavailable'
        weekly_profit = values.get('weekly_profit') if values.get('weekly_profit_known', True) else None
        weekly_profit_s = 'unavailable' if weekly_profit is None else f"${int(weekly_profit/10)}"
        num_guests = int(values['num_guests'])
        ratios = []
        for staff_type, label in (
            ('handyman', 'handyman'), ('entertainer', 'entertainer'),
            ('security', 'security guard'), ('mechanic', 'mechanic'),
        ):
            count = values[f'num_{staff_type}s']
            if count > 0:
                ratios.append(f"{num_guests/count:.0f} guests per {label}")
            else:
                ratios.append(f"no {label} staff")
        litter = values.get('litter')
        litter_s = 'unavailable' if litter is None else f"{float(litter):.2f} out of 1.00 (lower is cleaner)"

        stats_s += f"""

Cash: {cash_s}
Loan: ${int(values.get('loan', 0)/10)}
Available funds including unused loan capacity: ${int(values['cash_and_loan']/10)}
Ride income of past month: ${int(values['monthly_ride_income']/10)}
Weekly profit of past week: {weekly_profit_s}
Expenses of last month, broken down by category: {finance_s}
Num. guests: {num_guests}
Park rating: {int(values['park_rating'])}
Currently buildable rides: {buildable_rides_s}. Note that costs are estimated minimums including path/queue allowances; actual placement can cost more.
Active marketing campaigns: {self.get_active_marketing_string(env)}
Current rides in the park: {built_rides_s}
{self.top_guest_thoughts(env)}
Employee type to guest ratios: {', '.join(ratios)}
Litter: {litter_s},"""
        if self.include_rolling and len(self.planning_state_history) >= 2:
            stats_s += '\n' + self.get_trends_string() + '\n' + self.get_plan_rolling_stats_string()
        return stats_s

    def get_build_cost_string(self, env, ride_type):
        queues = ', '.join([
            f"{QUEUE_LINE_LENGTH_BINS[q]} tiles: ${env.build_cost_estimate[ride_type, q] / 10:.2f}"
            for q in np.flatnonzero(env.valid_queue_lengths[ride_type])
        ])
        return f"{prettify_ride_name(env.ride_types[ride_type].name)} ({queues})"

    def get_actions_string(self, env):
        build_rule = "Only build rides listed as currently buildable."
        if self.prompt == 'limited':
            buildable_rides_s = ', '.join([
                prettify_ride_name(env.ride_types[i].name)
                for i in np.flatnonzero(env.valid_build_types)
            ]) or 'none'
            build_rule = f"Only build rides listed as currently buildable in the current stats: {buildable_rides_s}"

        return f"""Create a plan of actions for the next {PLAN_DAY_LENGTH} days. Provide exactly {MAX_PLAN_ACTIONS} ordered entries, each representing one week. Your selected actions for each week will be executed at the start of the week.

For each week, specify any combination of the following distinct action fields:
- build: one ride or shop type, its default price percentage (50, 100, or 150) and queue line length (5, 10, or 15).
- marketing: campaign type and ride ID. Types include ride advertising ($800), park advertising ($1,400), or free ride vouchers ($200); all run for four weeks. Use an existing ride ID for ride advertising and free ride types. Only one campaign of each type can be active at a time.
- price change: an existing ride ID and a default price percentage of 50, 100, or 150.
- hire: one entertainer, handyman, security guard, or mechanic.
- fire: one entertainer, handyman, security guard, or mechanic.
In each week, you may build at most one ride, start at most one campaign, change at most one price, hire at most one person and fire at most one person. To take no action in a given week, set all five action fields to null. Include all {MAX_PLAN_ACTIONS} weeks even if not taking any action in some.

Note:
- Prioritize the highest-impact actions instead of continuously changing ride prices, and do not change the same ride's price more than once in this plan.
- A marketing campaign lasts for four weeks, so do not restart the same campaign type in the next three weekly entries after starting one. A different campaign type may target the same ride.
- Marketing campaigns for rides and price changes may only use ride IDs explicitly listed under "Current rides in the park".
- Never predict the IDs of rides to be built.
- {build_rule}
- Each month, there are ride and shop operating costs and employee salaries, amongst other costs. Maintain a reserve for operating costs before building."""

    def get_objective_context_string(self, env):
        values = env.values
        if env.objective_type == OBJECTIVE_GUESTS_BY:
            objective_s = (
                f"The scenario objective is to attain at least {env.objective_num_guests} guests by the "
                f"end of year {env.objective_num_months//8} "
                f"({env.objective_num_months} months, "
                f"{env.objective_num_months*30} days) with a minimum park rating of 600."
            )
            if self.prompt == 'limited':
                return objective_s

            current_guests = int(values['num_guests'])
            guest_shortfall = max(0, env.objective_num_guests - current_guests)
            current_rating = int(values['park_rating'])
            rating_margin = current_rating - 600
            days_remaining = max(0, int(env.deadline_days) - int(env.cur_day))
            threshold_s = "met" if guest_shortfall == 0 and rating_margin >= 0 else "not met"
            objective_progress_s = (
                f"Currently, you have {current_guests} guests, a shortfall of {guest_shortfall} guests, "
                f"and your park rating is {current_rating}, a difference of {rating_margin:+d} from the 600 minimum; "
                f"it is currently day {env.cur_day} (month {env.cur_month}); you have {days_remaining} days remaining. "
                f"You have {threshold_s} the requirements so far."
            )
        elif env.objective_type == OBJECTIVE_MONTHLY_RIDE_INCOME:
            income_target = float(env.objective_currency) / MONTHLY_INCOME_SCALE
            objective_s = (
                f"The scenario objective is to attain at least ${int(income_target)} monthly ride income."
            )
            if self.prompt == 'limited':
                return objective_s

            current_income = float(values['monthly_ride_income']) / MONTHLY_INCOME_SCALE
            income_shortfall = max(0.0, income_target - current_income)
            objective_progress_s = (
                f"Currently, you have {current_income} monthly ride income, "
                f"{income_shortfall} less than the target of {income_target:.0f}."
            )
        else:
            raise ValueError(f"Unsupported objective: {env.objective_type}")

        return f"{objective_s}\n\n{objective_progress_s}"

    def get_planning_context_string(self, env, ride_prices):
        sections = [
            self.get_objective_context_string(env),
            self.get_actions_string(env),
        ]
        if self.prompt == 'basic_and_estimate':
            sections.append("With each action, provide an estimate of your remaining cash.")
        sections.append(self.get_stats_string(env, ride_prices))
        if self.prompt in ('basic_and_rules', 'basic_and_rules_and_rolling'):
            sections.append(get_game_rules_string())
        return '\n\n'.join(sections)

    def get_no_op_action(self, env, day):
        day = min(int(day), int(env.deadline_days))
        action = {
            'day': day,
            'remaining_cash': max(0, int(env.values['cash_and_loan']/10)),
            'modes': ['no-op'],
            'build_ride_type': None,
            'build_default_price_percent': None,
            'build_queue_length': None,
            'marketing_ride_id': None,
            'marketing_campaign_type': None,
            'price_change_ride_id': None,
            'price_change_default_price_percent': None,
            'hire_employee_type': None,
            'fire_employee_type': None,
        }
        if len(self.llm_requests) > 0:
            action['_llm_request_index'] = len(self.llm_requests) - 1
        return action

    def convert_llm_action(self, llm_action, day):
        action = {
            'day': day,
            'remaining_cash': llm_action.remaining_cash if isinstance(llm_action, RCTLLMAction) else None,
            'modes': [],
            'build_ride_type': None,
            'build_default_price_percent': None,
            'build_queue_length': None,
            'marketing_ride_id': None,
            'marketing_campaign_type': None,
            'price_change_ride_id': None,
            'price_change_default_price_percent': None,
            'hire_employee_type': None,
            'fire_employee_type': None,
        }
        if llm_action.build is not None:
            action['modes'].append('build')
            action['build_ride_type'] = llm_action.build.ride_type
            action['build_default_price_percent'] = (
                llm_action.build.default_price_percent
            )
            action['build_queue_length'] = llm_action.build.queue_length
        if llm_action.marketing is not None:
            action['modes'].append('marketing')
            action['marketing_ride_id'] = llm_action.marketing.ride_id
            action['marketing_campaign_type'] = llm_action.marketing.campaign_type
        if llm_action.price_change is not None:
            action['modes'].append('price_change')
            action['price_change_ride_id'] = llm_action.price_change.ride_id
            action['price_change_default_price_percent'] = (
                llm_action.price_change.default_price_percent
            )
        if llm_action.hire is not None:
            action['modes'].append('hire')
            action['hire_employee_type'] = llm_action.hire
        if llm_action.fire is not None:
            action['modes'].append('fire')
            action['fire_employee_type'] = llm_action.fire
        if len(action['modes']) == 0:
            action['modes'] = ['no-op']
        return RCTPlan.model_validate({'actions': [action]}).actions[0].model_dump()

    def parse_plan_response(self, response_message, start_day=None):
        plan_data = json.loads(response_message)
        assert len(self.llm_requests) > 0
        request = self.llm_requests[-1]
        if "response_repairs" not in request:
            request["response_repairs"] = []
        if (
            isinstance(plan_data, dict)
            and isinstance(plan_data.get('actions'), list)
            and all(
                isinstance(action, dict) and 'modes' not in action
                for action in plan_data['actions']
            )
        ):
            assert start_day is not None
            _, local_model = self.get_models()
            plan = local_model.model_validate(plan_data)
            actions = [
                self.convert_llm_action(
                    action,
                    int(start_day) + 1 + week_index * PLAN_WEEK_LENGTH,
                )
                for week_index, action in enumerate(plan.actions)
            ]
            request_index = len(self.llm_requests) - 1
            for action in actions:
                action['_llm_request_index'] = request_index
            return actions
        if isinstance(plan_data, dict):
            actions_data = plan_data.get("actions")
            if isinstance(actions_data, list):
                for action_index, action_data in enumerate(actions_data):
                    if not isinstance(action_data, dict):
                        continue
                    modes = action_data.get("modes")
                    if not isinstance(modes, list):
                        continue
                    normalized_modes = []
                    removed_modes = []
                    for mode in modes:
                        if mode in normalized_modes:
                            removed_modes.append(mode)
                        else:
                            normalized_modes.append(mode)
                    if len(removed_modes) > 0:
                        action_data["modes"] = normalized_modes
                        repair = {
                            "type": "duplicate_modes_removed",
                            "action_index": action_index,
                            "original_modes": modes,
                            "removed_modes": removed_modes,
                            "normalized_modes": normalized_modes,
                        }
                        request["response_repairs"].append(repair)
                        print(
                            "Normalized duplicate modes in LLM action "
                            f"{action_index}: {modes} -> {normalized_modes}"
                        )
                    modes = normalized_modes

                    mode_parameter_fields = {
                        'build': (
                            'build_ride_type',
                            'build_default_price_percent',
                            'build_queue_length',
                        ),
                        'marketing': ('marketing_campaign_type', 'marketing_ride_id'),
                        'price_change': (
                            'price_change_ride_id',
                            'price_change_default_price_percent',
                        ),
                        'hire': ('hire_employee_type',),
                        'fire': ('fire_employee_type',),
                    }
                    complete_parameter_modes = []
                    for mode, field_names in mode_parameter_fields.items():
                        field_values = [
                            action_data.get(field_name)
                            for field_name in field_names
                        ]
                        complete = all(
                            field_value is not None
                            for field_value in field_values
                        )
                        if mode == 'marketing':
                            campaign_type = action_data.get('marketing_campaign_type')
                            complete = campaign_type is not None and (
                                campaign_type == 'park_advertising'
                                or action_data.get('marketing_ride_id') is not None
                            )
                        if mode == 'build' and action_data.get(
                            'build_ride_type'
                        ) == 'none':
                            complete = False
                        if complete:
                            complete_parameter_modes.append(mode)

                    parameter_aligned_modes = [
                        mode
                        for mode in modes
                        if mode in complete_parameter_modes
                    ]
                    for mode in complete_parameter_modes:
                        if mode not in parameter_aligned_modes:
                            parameter_aligned_modes.append(mode)

                    cleared_parameter_fields = []
                    for mode, field_names in mode_parameter_fields.items():
                        if mode in parameter_aligned_modes:
                            continue
                        for field_name in field_names:
                            if action_data.get(field_name) is not None:
                                action_data[field_name] = None
                                cleared_parameter_fields.append(field_name)

                    if len(parameter_aligned_modes) == 0:
                        parameter_aligned_modes = ['no-op']

                    if parameter_aligned_modes != modes:
                        repair = {
                            'type': 'modes_aligned_with_parameters',
                            'action_index': action_index,
                            'original_modes': modes,
                            'removed_modes': [
                                mode
                                for mode in modes
                                if mode not in parameter_aligned_modes
                            ],
                            'added_modes': [
                                mode
                                for mode in parameter_aligned_modes
                                if mode not in modes
                            ],
                            'cleared_parameter_fields': (
                                cleared_parameter_fields
                            ),
                            'normalized_modes': parameter_aligned_modes,
                        }
                        request['response_repairs'].append(repair)
                        action_data['modes'] = parameter_aligned_modes
                        print(
                            "Aligned LLM action modes with their parameters "
                            f"for action {action_index}: {modes} -> "
                            f"{parameter_aligned_modes}"
                        )
        plan = RCTPlan.model_validate(plan_data)
        actions = plan.model_dump()['actions']
        request_index = len(self.llm_requests) - 1
        for action in actions:
            action['_llm_request_index'] = request_index
        return actions

    def set_new_plan(self, env, plan, response_message):
        plan[:] = self.parse_plan_response(response_message, env.cur_day)
        horizon_day = min(
            int(env.cur_day) + PLAN_DAY_LENGTH,
            int(env.deadline_days),
        )
        if len(plan) == 0:
            plan[:] = [self.get_no_op_action(env, horizon_day)]
        elif int(plan[-1]['day']) < horizon_day:
            # The eight weekly entries cover 56 days; wait through day 60.
            plan.append(self.get_no_op_action(env, horizon_day))

    def request_new_plan(self, env, plan, messages, prompt, tokens):
        request_prompt = prompt
        for attempt_index in tqdm(
            range(PLAN_VALIDATION_RETRY_ATTEMPTS + 1),
            desc="Validating action plan",
            unit="attempt",
            leave=False,
        ):
            request_start = len(self.llm_requests)
            response_message = self.send_prompt(messages, request_prompt, tokens)
            for request in self.llm_requests[request_start:]:
                request['validation_attempt_index'] = attempt_index
            try:
                self.set_new_plan(env, plan, response_message)
            except (json.JSONDecodeError, ValidationError) as error:
                assert len(self.llm_requests) > request_start
                self.llm_requests[-1]['validation_error'] = str(error)
                if attempt_index == PLAN_VALIDATION_RETRY_ATTEMPTS:
                    raise RuntimeError(
                        f"LLM plan failed validation after {attempt_index + 1} "
                        f"responses: {error}"
                    ) from error
                request_prompt = prompt + f"""

Your previous response failed validation. No actions from that response were
executed. Return a complete corrected plan using the current park state above.
Ride advertising and free-ride vouchers require a nonnegative existing ride ID
listed in the current park state. Never invent IDs for rides to be built.
If no eligible rides exist, use marketing=null or park_advertising with
ride_id=null. Do not change a campaign's target merely to satisfy the schema.

Previous response:
{response_message}

Validation errors:
{error}
"""
            else:
                return

    def get_llm_plan(self, env, plan, result_of_last_action, messages, ride_research_history, prev_ride_research_history, tokens, ride_prices):
        if result_of_last_action['err_no'] == 0 and env.cur_step != 0 and len(plan) > 0:
            if self.include_rolling:
                self.weekly_snapshots.append(get_planning_snapshot(env))
            return

        if self.include_rolling:
            self.record_planning_state(env)
        if result_of_last_action['err_no'] != 0:
            err_msg = self.get_action_error_context(env, result_of_last_action).rstrip('.')
            goal_s = (
                f"On day {env.cur_day}, your action failed with the error {err_msg}. "
                f"Please provide an updated plan for the next eight weeks starting on the same day {env.cur_day}."
            )
        elif env.cur_step == 0:
            goal_s = "You are playing a scenario in RollerCoaster Tycoon with the goal of winning the scenario objective."
        else:
            goal_s = (
                f"Your plan ended on day {env.cur_day}. "
                f"Please provide an updated plan for the next eight weeks starting on day {env.cur_day + 1}."
            )

        prompt = goal_s + '\n\n' + self.get_planning_context_string(env, ride_prices)
        self.weekly_snapshots.clear()
        self.request_new_plan(env, plan, messages, prompt, tokens)

    def get_plan_folder_postfix(self):
        return "cheats" if env_config['use_cheats'] else "nocheats"

    def plan_for_park(
        self,
        park_filename,
        episode_index=None,
        run_id=None,
        train=False,
        objective_seed=None,
        seed=None,
        headless=None,
    ):
        self.training_mode = "train" if train else "test"
        park_basename = os.path.basename(park_filename)
        if API and not USE_NIBI_LLM:
            self.result_model = API_MODEL
            plan_dir = str(api_plan_directory(self.prompt, env_config['use_cheats']))
        else:
            self.result_model = local_model_identity(
                os.environ.get("NIBI_LLM_MODEL_PATH") or NIBI_LLM_MODEL
                or ("unknown-local-model" if USE_NIBI_LLM else "manual")
            )
            plan_dir = str(local_plan_directory(
                self.prompt, self.result_model, train, env_config['use_cheats'],
            ))
            park_basename = short_component(park_basename)
            if run_id is not None:
                run_id = short_component(run_id, limit=64)
        cur_ymd = datetime.now().strftime("%Y%m%d")
        result_suffix = f"_{cur_ymd}"
        if episode_index is not None:
            assert run_id is not None
            result_suffix = f"_{run_id}_episode_{episode_index:03d}"
        os.makedirs(plan_dir, exist_ok=True)
        result_stem = f"{park_basename}{result_suffix}"
        plan_fname = os.path.join(plan_dir, f"{result_stem}.pkl")
        partial_plan_fname = os.path.join(
            plan_dir,
            f"{result_stem}.partial.pkl",
        )
        actions_fname = os.path.join(plan_dir, f"{result_stem}.actions.csv")
        if episode_index is not None:
            episodes_fname = os.path.join(
                plan_dir,
                f"{park_basename}_{run_id}.episodes.csv",
            )
        else:
            episodes_fname = os.path.join(
                plan_dir,
                f"{result_stem}.episodes.csv",
            )
        if os.path.exists(plan_fname):
            return
        
        self.episode_seed = seed
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
        config = dict(env_config)
        if seed is not None:
            config["seed"] = seed
        config["park_filename"] = park_filename
        config["prompt"] = self.prompt
        config["worker_index"] = 0
        config["headless"] = is_nibi() if headless is None else headless
        # --train selects the scenario distribution; planning still stops on a win.
        config["training"] = False
        config["use_playstyle_goals"] = False
        config["use_dataset"] = None
        config["baseline"] = False
        config["random_objective"] = train
        config["random_invalid_rides"] = train
        env = RCTEnv(config)
        reset_options = {} if seed is None else {"seed": seed}
        if train:
            if objective_seed is not None:
                assert episode_index is not None
                objective = objective_for_episode(episode_index, objective_seed)
                env.reset(config_name="base", objective=objective, **reset_options)
            else:
                if episode_index is not None:
                    sampler = env.balanced_scenario_objective_sampler
                    assert sampler is not None
                    if seed is not None:
                        env.rng.seed(seed)
                        random.seed(seed)
                        np.random.seed(seed)
                        # Preserve the advanced objective RNG when resetting.
                        reset_options = {"rng": env.rng}
                    for _ in range(episode_index):
                        sampler.sample(env.rng)
                env.reset(config_name="base", **reset_options)
        else:
            env.reset(config_name="base", **reset_options)
        assert len(env.parks) == 1
        ride_prices = dict(env.ride_prices)

        ride_research_history = env.ride_research_history
        
        plan = []
        messages = []
        result = {'err_no': 0}
        tokens = {'input': 0, 'output': 0, 'total': 0}
        prev_ride_research_history = []
        self.llm_requests = []
        self.planning_state_history = []
        self.weekly_snapshots.clear()
        action_records = []
        action_fieldnames = None
        episode_return = 0.0
        terminated = False
        truncated = False
        action_attempt = 0
        failed_action_attempts = 0

        progress = tqdm(desc="Executing LLM plan", unit="action")
        try:
            while True:
                print("***")

                self.get_llm_plan(env, plan, result, messages, ride_research_history, prev_ride_research_history, tokens, ride_prices)
                action = plan[0]
                print(action)

                state_before = self.get_state_snapshot(env)
                actions_taken_count_before = len(env.actions_taken)
                previous_values = dict(env.values)
                previous_thought_counts = dict(env.thought_counts)
                previous_day = env.cur_day
                result, env_action = self.process_action(env, action)
                print(result)

                #env.last_action = action
                #env.actions_taken.append((env.cur_day, action))

                # A scheduled wait refreshes the state before applying the action.
                # Preserve its elapsed time and profit when refreshing again below.
                elapsed_days = env.cur_day - previous_day
                wait_profit_delta = (
                    float(env.values.get('profit_delta', 0.0))
                    if elapsed_days > 0 else 0.0
                )
                env.prev_values = previous_values
                env.prev_thought_counts = previous_thought_counts
                if elapsed_days > 0:
                    env.cur_day = previous_day
                env.values = env._get_values()
                if elapsed_days > 0:
                    env.values['profit_delta'] = (
                        env.values.get('profit_delta', 0.0)
                        + wait_profit_delta
                    )
                ride_research_history = env.ride_research_history
                env.update_target_errors()
                env._fix_action_mask()

                if result['err_no'] != 0: # error
                    failed_action_attempts += 1
                else:
                    if result.get('skipped_modes'):
                        failed_action_attempts += 1
                    del plan[0]
                    if env.cur_day > int(action['day']):
                        print(f"Env is on day {env.cur_day} but action was scheduled for day {action['day']}; updating plan")
                        delta_days = env.cur_day - int(action['day'])
                        for action_ in plan:
                            action_['day'] = int(action_['day']) + delta_days

                terminated, truncated, reward = env.get_done_and_reward(env_action)
                episode_return += float(reward)
                env._get_obs()
                env._get_info()
                if elapsed_days > 0 or len(env.actions_taken) > actions_taken_count_before:
                    env.cur_step += 1
                action_record = self.get_action_record(
                    env,
                    episode_index,
                    action_attempt,
                    action,
                    env_action,
                    result,
                    state_before,
                    tokens,
                    actions_taken_count_before,
                    reward=reward,
                    terminated=terminated,
                    truncated=truncated,
                )
                action_records.append(action_record)
                if action_fieldnames is None:
                    action_fieldnames = list(action_record)
                    self.initialize_action_trace(
                        actions_fname,
                        action_fieldnames,
                    )
                self.append_csv_row(
                    actions_fname,
                    action_record,
                    action_fieldnames,
                )
                action_attempt += 1
                progress.update()
                if terminated or truncated or env.sim_result in ['won', 'lost'] or env.cur_month > MAX_NUM_MONTHS_FOR_INCOME_OBJECTIVE:
                    print("Episode terminated")
                    break
                if result['err_no'] != 0:
                    continue
                #input(f"Step {env.cur_step}")

            print(f"Token usage: {tokens}")
            episode_summary = self.get_episode_summary(
                env,
                park_filename,
                episode_index,
                episode_return,
                action_attempt,
                failed_action_attempts,
                terminated,
                truncated,
                tokens,
            )
            self.print_episode_result(episode_summary)
            data = {
                "status": "complete",
                "plan": plan,
                "messages": messages,
                "actions_taken": env.actions_taken,
                "action_records": action_records,
                "llm_requests": self.llm_requests,
                "episode_summary": episode_summary,
                "values": env.values,
                "tokens": tokens,
            }
            with open(plan_fname, "wb") as f:
                pickle.dump(data, f)
            self.append_episode_summary(episodes_fname, episode_summary)
            if os.path.exists(partial_plan_fname):
                os.remove(partial_plan_fname)
        except Exception as error:
            partial_episode_summary = self.get_episode_summary(
                env,
                park_filename,
                episode_index,
                episode_return,
                action_attempt,
                failed_action_attempts,
                terminated,
                truncated,
                tokens,
            )
            partial_episode_summary["completed"] = False
            partial_episode_summary["failure_type"] = type(error).__name__
            partial_episode_summary["failure_message"] = str(error)
            partial_data = {
                "status": "failed",
                "failure": {
                    "type": type(error).__name__,
                    "message": str(error),
                },
                "plan": plan,
                "messages": messages,
                "actions_taken": env.actions_taken,
                "action_records": action_records,
                "llm_requests": self.llm_requests,
                "episode_summary": partial_episode_summary,
                "values": env.values,
                "tokens": tokens,
            }
            with open(partial_plan_fname, "wb") as f:
                pickle.dump(partial_data, f)
            print(
                "Saved partial episode instrumentation to",
                partial_plan_fname,
            )
            raise
        finally:
            progress.close()
            env.close()

def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Run LLM planning episodes for one or more parks."
    )
    parser.add_argument(
        "--park-filename",
        help="Park to run; defaults to every SC6 file under llm-partial/.",
    )
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument(
        "--prompt", choices=PROMPT_MODES, default=DEFAULT_PROMPT,
        help="Information included in LLM prompts (default: basic_and_rolling).",
    )
    parser.add_argument(
        "--seed", type=int,
        help="Seed for the environment and Python/NumPy random generators.",
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Sample training objectives and invalid rides without playstyle goals.",
    )
    parser.add_argument(
        "--episode-index",
        type=int,
        help=(
            "Episode index to use when running one episode, such as a Slurm "
            "array task index."
        ),
    )
    parser.add_argument(
        "--run-id",
        help=(
            "Unique output run identifier; defaults to SLURM_JOB_ID or a "
            "timestamp."
        ),
    )
    parser.add_argument(
        "--objective-seed",
        type=int,
        help="Use the fixed training objective assigned to the episode index.",
    )
    args = parser.parse_args(argv)
    if args.episodes <= 0:
        parser.error("--episodes must be positive")
    if args.seed is not None and args.seed < 0:
        parser.error("--seed must be nonnegative")
    if args.episode_index is not None:
        if args.episode_index < 0:
            parser.error("--episode-index must be nonnegative")
        if args.episodes != 1:
            parser.error("--episode-index requires --episodes 1")
    if args.objective_seed is not None and (not args.train or args.episode_index is None):
        parser.error("--objective-seed requires --train and --episode-index")
    return args


if __name__ == "__main__":
    #os.system("pkill -9 OpenRCT2")

    args = parse_args()
    env_config["use_dataset"] = None
    env_config["random_invalid_rides"] = False
    env_config["random_objective"] = False
    planner = LLMPlanner(prompt=args.prompt)
    if args.park_filename:
        run_id = args.run_id or os.environ.get(
            "SLURM_JOB_ID",
            datetime.now().strftime("%Y%m%d_%H%M%S"),
        )
        if args.episode_index is None:
            episode_indices = range(args.episodes)
        else:
            episode_indices = [args.episode_index]
        episodes = tqdm(
            episode_indices,
            desc="LLM planning episodes",
            unit="episode",
        )
        for episode_index in episodes:
            planner.plan_for_park(
                args.park_filename,
                episode_index=episode_index,
                run_id=run_id,
                train=args.train,
                objective_seed=args.objective_seed,
                seed=args.seed,
            )
    else:
        if args.episodes != 1:
            raise ValueError(
                "--park-filename is required when --episodes is greater than 1"
            )
        for park_filename in glob("llm-partial/*.SC6"):
            print(f"Planning for {park_filename}")
            planner.plan_for_park(park_filename, train=args.train, seed=args.seed)
            #input(f"Done with park {park_filename}")
