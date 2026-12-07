"""Run the pinned Inspect CLI with an output ceiling for every model."""

import sys
from contextvars import ContextVar
from functools import wraps

from inspect_ai._cli.main import main
from inspect_ai.model import GenerateConfig, Model
from inspect_ai.model._providers import openai, openai_completions

_OUTPUT_TOKEN_FIELDS = ("max_tokens", "max_completion_tokens", "max_output_tokens")


def _clamp_config(config: GenerateConfig, ceiling: int) -> GenerateConfig:
    limit = ceiling if config.max_tokens is None else min(config.max_tokens, ceiling)
    extra_body = dict(config.extra_body or {})
    for field in _OUTPUT_TOKEN_FIELDS:
        value = extra_body.pop(field, None)
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"extra_body.{field} must be a positive integer")
        limit = min(limit, value)

    # Normalize output limits into one field so the client can't replace it
    # when merging extra_body. Inspect picks the appropriate request field.
    return config.model_copy(update={
        "max_tokens": limit,
        "extra_body": extra_body or None,
    })


def _clamp_openai_chat_requests(ceiling: int) -> None:
    generate_completions = openai.generate_completions
    completion_params = openai_completions.completion_params_completions
    call_limit = ContextVar[int | None]("openai_chat_call_limit", default=None)

    @wraps(generate_completions)
    async def generate_with_limit(**kwargs):
        config = _clamp_config(kwargs["config"], ceiling)
        kwargs["config"] = config
        token = call_limit.set(config.max_tokens)
        try:
            return await generate_completions(**kwargs)
        finally:
            call_limit.reset(token)

    @wraps(completion_params)
    def params_with_limit(openai_api, config, tools):
        # The pinned provider raises vision requests to at least 4096 before
        # building the request. Restore this call's limit before serialization.
        limit = call_limit.get()
        if limit is not None:
            config = _clamp_config(config, limit)
        return completion_params(openai_api, config, tools)

    openai.generate_completions = generate_with_limit
    openai_completions.completion_params_completions = params_with_limit


def run(max_tokens: int) -> None:
    resolve_config = Model._resolve_config

    def resolve_with_limit(model: Model, config: GenerateConfig | None) -> GenerateConfig:
        return _clamp_config(resolve_config(model, config), max_tokens)

    # Inspect's --max-tokens only sets defaults. Clamp the merged config before
    # Inspect builds the cache key or sends a request, including for role models.
    # This override is confined to the subprocess that runs this evaluation.
    Model._resolve_config = resolve_with_limit
    _clamp_openai_chat_requests(max_tokens)
    main()


if __name__ == "__main__":
    run(int(sys.argv.pop(1)))
