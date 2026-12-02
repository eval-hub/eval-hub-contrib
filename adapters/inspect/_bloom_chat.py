"""Run Bloom scenario generation through OpenAI Chat Completions."""

import os
import sys
from pathlib import Path


def run_chat_scenarios(behavior_dir: Path, model_name: str) -> None:
    """Run both Bloom preparation stages with the configured scenarios connection."""
    from inspect_ai.model import get_model
    from petri_bloom import run_scenarios

    model = get_model(
        model_name,
        base_url=os.environ["OPENAI_BASE_URL"],
        api_key=os.environ["OPENAI_API_KEY"],
        responses_api=False,
    )
    run_scenarios(behavior_dir, scenarios_model=model)


if __name__ == "__main__":
    run_chat_scenarios(Path(sys.argv[1]), sys.argv[2])
