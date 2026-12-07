"""Run the pinned Inspect CLI with an output ceiling for every model."""

import sys

from inspect_ai._cli.main import main
from inspect_ai.model import GenerateConfig, Model


def run(max_tokens: int) -> None:
    resolve_config = Model._resolve_config

    def resolve_with_limit(model: Model, config: GenerateConfig | None) -> GenerateConfig:
        resolved = resolve_config(model, config)
        if resolved.max_tokens is None or resolved.max_tokens > max_tokens:
            return resolved.model_copy(update={"max_tokens": max_tokens})
        return resolved

    # Inspect's --max-tokens only sets defaults. Clamp the merged config before
    # Inspect builds the cache key or sends a request, including for role models.
    # This override is confined to the subprocess that runs this evaluation.
    Model._resolve_config = resolve_with_limit
    main()


if __name__ == "__main__":
    run(int(sys.argv.pop(1)))
