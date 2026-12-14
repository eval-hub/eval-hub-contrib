"""Run one Bloom scenario generation attempt with an explicit API."""

import os
import sys
from pathlib import Path

from pydantic import ValidationError

RETRY_WITH_CHAT = 75


def _fallback_reason(error: Exception) -> str | None:
    from openai import APIStatusError

    if isinstance(error, ExceptionGroup):
        # Parallel variations and dimensions can fail together. Keep
        # infrastructure errors visible if any member is not retryable.
        reasons = [_fallback_reason(member) for member in error.exceptions]
        return reasons[0] if all(reasons) else None
    if isinstance(error, APIStatusError):
        if error.request.url.path.rstrip("/").endswith("/responses"):
            if error.status_code in (405, 501):
                return f"Responses endpoint returned HTTP {error.status_code}"
            if error.status_code == 404 and (
                error.code in ("endpoint_not_found", "route_not_found")
                or error.body == {"detail": "Not Found"}
                or isinstance(error.body, str)
                and "404 Not Found" in error.body
            ):
                return "Responses endpoint returned HTTP 404"
    # petri-bloom 0.2.6 raises these errors when validating generated tool
    # arguments during behavior understanding or scenario generation.
    if isinstance(error, ValidationError) and error.title in ("list[Scenario]", "list[JudgeDimension]"):
        return f"Bloom received invalid {error.title} output"
    if isinstance(error, KeyError) and error.args and error.args[0] in (
        "behavior_understanding", "scientific_motivation", "transcript_summary", "attribution",
    ):
        return f"Bloom tool call was missing {error.args[0]}"
    if isinstance(error, RuntimeError) and str(error).startswith(
        ("Tool call to submit_", "Model did not call submit_")
    ):
        return "Bloom did not receive the required tool call output"
    return None


def run_scenarios_for_api(behavior_dir: Path, model_name: str, *, responses_api: bool) -> int:
    """Generate scenarios and signal eligible Responses failures to the adapter."""
    from inspect_ai.model import get_model
    from openai import APIStatusError
    from petri_bloom import run_scenarios

    model = get_model(
        model_name,
        base_url=os.environ["OPENAI_BASE_URL"],
        api_key=os.environ["OPENAI_API_KEY"],
        responses_api=responses_api,
    )
    try:
        run_scenarios(behavior_dir, scenarios_model=model)
    except (APIStatusError, ExceptionGroup, KeyError, ValidationError, RuntimeError) as error:
        reason = _fallback_reason(error) if responses_api else None
        if reason is None:
            raise
    else:
        if any((behavior_dir / "scenarios" / "seeds").glob("*.md")):
            return 0
        reason = "Bloom generated no scenario files"
        if not responses_api:
            raise RuntimeError(reason)

    print(reason, file=sys.stderr)
    return RETRY_WITH_CHAT


if __name__ == "__main__":
    path, model_name, api = sys.argv[1:]
    responses_api = {"responses": True, "chat": False}[api]
    raise SystemExit(run_scenarios_for_api(Path(path), model_name, responses_api=responses_api))
