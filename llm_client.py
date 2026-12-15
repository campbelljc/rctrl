# rctrl

"""Structured requests shared by direct-action and executor-goal planners."""

import math
import time

from openai import APIError, OpenAI
from paths import SlurmTqdm as tqdm


def create_structured_response(
    client,
    provider,
    model,
    messages,
    schema,
    schema_name="plan",
    max_tokens=None,
    reasoning_effort="high",
    strict=False,
    token_budget=None,
):
    if provider == "chat":
        return client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "strict": True,
                    "schema": schema,
                },
            },
        )
    if provider != "openai":
        raise ValueError(f"Unknown LLM provider: {provider}")
    options = {}
    if max_tokens is not None:
        options["max_output_tokens"] = max_tokens
    response_format = {
        "type": "json_schema",
        "name": schema_name,
        "schema": schema,
    }
    if strict:
        response_format["strict"] = True
    options.update({
        "model": model,
        "input": messages,
        "text": {"format": response_format},
        "reasoning": {"effort": reasoning_effort},
    })
    if token_budget is not None:
        return token_budget.create_response(client, **options)
    return client.responses.create(**options)


class StructuredLLMClient:
    def __init__(
        self,
        provider="chat",
        base_url=None,
        model=None,
        max_tokens=4096,
        timeout_seconds=180.0,
        attempts=3,
        reasoning_effort="high",
        client=None,
        on_request=None,
    ):
        if provider not in ("chat", "openai"):
            raise ValueError(f"Unknown LLM provider: {provider}")
        if (
            attempts < 1 or max_tokens < 1
            or not math.isfinite(timeout_seconds) or timeout_seconds <= 0
        ):
            raise ValueError("LLM attempts, token limit and timeout must be positive")
        if provider == "openai" and not model:
            raise ValueError("An explicit model is required for the OpenAI provider")
        self.provider = provider
        self.base_url = base_url
        self.model = model
        self.max_tokens = max_tokens
        self.timeout_seconds = timeout_seconds
        self.attempts = attempts
        self.reasoning_effort = reasoning_effort
        self.client = client
        self.on_request = on_request
        self.requests = []
        self.tokens = {"input": 0, "output": 0, "total": 0}

    def _connect(self):
        if self.client is None:
            options = {
                "timeout": self.timeout_seconds,
                "max_retries": 0,
            }
            if self.provider == "chat":
                options.update({
                    "base_url": self.base_url or "http://127.0.0.1:8000/v1",
                    "api_key": "no-key",
                })
            self.client = OpenAI(**options)
        if self.model is None:
            models = self.client.models.list().data
            if len(models) != 1:
                raise ValueError("Specify --llm-model when the server lists multiple models")
            self.model = models[0].id

    def request(self, prompt, response_model, validate):
        """Validate syntax and state-dependent selection, retrying with feedback."""
        error_message = None
        for attempt in tqdm(
            range(self.attempts),
            desc="Selecting executor goal",
            unit="request",
            leave=False,
        ):
            request_prompt = prompt
            if error_message is not None:
                request_prompt += (
                    "\nThe previous request failed: " + error_message[:1000]
                    + "\nReturn one valid candidate_id and a short reason as complete JSON."
                )
            started = time.monotonic()
            record = {
                "request_index": len(self.requests),
                "attempt_index": attempt,
                "provider": self.provider,
                "model": self.model,
                "prompt": request_prompt,
                "response": None,
                "finish_reason": None,
                "token_usage": {"input": 0, "output": 0, "total": 0},
                "error": None,
            }
            try:
                self._connect()
                record["model"] = self.model
                response = create_structured_response(
                    self.client,
                    self.provider,
                    self.model,
                    [{"role": "user", "content": request_prompt}],
                    response_model.model_json_schema(),
                    schema_name="executor_goal_selection",
                    max_tokens=self.max_tokens,
                    reasoning_effort=self.reasoning_effort,
                    strict=True,
                )
                if self.provider == "chat":
                    if not response.choices:
                        raise ValueError("The server returned no completion choices")
                    choice = response.choices[0]
                    content = choice.message.content
                    finish_reason = choice.finish_reason
                    if response.usage is not None:
                        record["token_usage"] = {
                            "input": response.usage.prompt_tokens,
                            "output": response.usage.completion_tokens,
                            "total": response.usage.total_tokens,
                        }
                else:
                    content = response.output_text
                    finish_reason = response.status
                    if response.usage is not None:
                        record["token_usage"] = {
                            "input": response.usage.input_tokens,
                            "output": response.usage.output_tokens,
                            "total": response.usage.total_tokens,
                        }
                record["response"] = content
                record["finish_reason"] = finish_reason
                if finish_reason not in ("stop", "completed"):
                    raise ValueError(f"Incomplete structured response: {finish_reason}")
                if not content:
                    raise ValueError("Empty structured response")
                selection = response_model.model_validate_json(content)
                validate(selection)
                return selection
            except (APIError, ValueError) as error:
                error_message = str(error)
                record["error"] = error_message
            finally:
                record["latency_seconds"] = time.monotonic() - started
                for key, count in record["token_usage"].items():
                    self.tokens[key] += count
                record["cumulative_token_usage"] = dict(self.tokens)
                self.requests.append(record)
                if self.on_request is not None:
                    self.on_request(record)
        raise RuntimeError(
            f"LLM goal selection failed after {self.attempts} attempts: {error_message}"
        )
