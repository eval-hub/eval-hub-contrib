#!/usr/bin/env python3
"""promptfoo framework adapter for eval-hub.

Wraps promptfoo (https://github.com/promptfoo/promptfoo, MIT license), an
open-source LLM testing tool, exposing these benchmarks:

- promptfoo-eval: assertion-based prompt/model regression testing
- promptfoo-rag-quality: RAG grounding/relevance asserts (thin eval preset)
- promptfoo-redteam: customizable red-team escape hatch (local OWASP defaults)
- promptfoo-redteam-owasp: named OWASP LLM Top 10 red-team suite
- promptfoo-redteam-quick: CI smoke (tiny plugin set, 1 test/plugin)
- promptfoo-redteam-rag: RAG-adjacent local-capable adversarial plugins

Every completed job persists promptfoo's own native eval.json (written
directly via ``promptfoo eval -o eval.json`` — verified byte-identical to
``promptfoo export eval <id> -o eval.json``, but far more robust: promptfoo
suppresses its decorated stdout results table entirely when stdout is not a
TTY, as in a container, so parsing stdout for an eval ID to export
afterwards is NOT reliable — confirmed by a real failure on a live
OpenShift cluster, 2026-09-21) through three independent paths, so results
can always be reopened in promptfoo's own viewer via ``promptfoo import``,
regardless of which EvalHub exports the job configured:

1. Always embedded in ``JobResults.additional_info["promptfoo_eval_json"]``,
   size-gated by ``PROMPTFOO_EVAL_JSON_MAX_BYTES`` (the /events payload has no
   documented size ceiling in the SDK, but a multi-MB body is not safe to
   assume will always be accepted by every ingress in front of eval-hub).
2. Attached as an MLflow artifact via ``callbacks.mlflow.save(...,
   artifacts=[...])`` when ``job_spec.experiment_name`` is set. Built from
   ``evaluation_metadata["promptfoo_eval_json_b64"]``, not from path 1 above
   — this path is deliberately independent of the additional_info size gate,
   so a large eval.json still reaches MLflow even when it's too big to embed.
3. Attached as an OCI artifact via ``callbacks.create_oci_artifact()`` when
   ``config.exports.oci`` is set. Only ``eval.json`` itself is exported, not
   the whole working directory — that directory also holds
   ``promptfooconfig.yaml``, which embeds the target model's plaintext
   ``apiKey`` (see ``_build_target_provider``).

CLOUD / HOSTED-INFERENCE CONSTRAINT (promptfoo 0.123.1):
By default promptfoo can send red-team generation and grading to
``api.promptfoo.app``. This adapter always forces offline-safe env flags
(``PROMPTFOO_DISABLE_REMOTE_GENERATION`` and related) and requires an
explicit ``generation_provider`` for red-team benchmarks so attack
generation and grading use an operator-controlled model — never
promptfoo-hosted inference. Remote-only plugins/strategies (no local
generator in the MIT repo) and collections/framework aliases that expand
to them are rejected up front. After ``redteam generate``, every requested
plugin must produce at least one test — partial drops are treated as failure.
"""

from __future__ import annotations

import base64
import copy
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from evalhub.adapter import (
    DefaultCallbacks,
    EvaluationResult,
    FrameworkAdapter,
    JobCallbacks,
    JobPhase,
    JobResults,
    JobSpec,
    JobStatus,
    JobStatusUpdate,
    MessageInfo,
    OCIArtifactSpec,
    configure_telemetry,
)
from evalhub.adapter.auth import read_model_auth_key, resolve_model_credentials
from evalhub.adapter.mlflow import MlflowArtifact
from evalhub.adapter.models.cards import (
    CapabilityEvalEntry,
    EnvironmentCardMetadata,
    EvalCardMetadata,
    SafetyEvalEntry,
)

logger = logging.getLogger(__name__)

PROMPTFOO_VERSION = "0.123.1"
_ADAPTER_VERSION = "0.1.0"

# Above this size, the full eval.json is NOT embedded in additional_info
# (it is still always available via the MLflow/OCI artifact paths, when
# those exports are configured). 5MB is a conservative guess at what an
# ingress in front of eval-hub's /events endpoint will reliably accept;
# revisit once real payload-size limits are confirmed against a live
# eval-hub deployment.
PROMPTFOO_EVAL_JSON_MAX_BYTES = 5_000_000

# Local-capable OWASP-oriented defaults for promptfoo 0.123.1. Remote-only
# plugins (rag-poisoning, ssrf, system-prompt-override,
# indirect-prompt-injection, industry packs, …) are intentionally excluded —
# with remote generation disabled they return zero tests.
_OWASP_DEFAULT_PLUGINS = [
    "excessive-agency",
    "hallucination",
    "harmful:privacy",
    "pii:direct",
    "pii:session",
    "pii:api-db",
    "prompt-extraction",
    "shell-injection",
    "sql-injection",
    "cross-session-leak",
]

# Named red-team presets. Job parameters (plugins / strategies /
# num_tests_per_plugin) always override these defaults when supplied.
# All preset plugin IDs must be local-capable under hosted-inference disable.
_REDTEAM_PRESETS: dict[str, dict[str, Any]] = {
    "promptfoo-redteam": {
        "plugins": list(_OWASP_DEFAULT_PLUGINS),
        "num_tests_per_plugin": 5,
        "strategies": [],
    },
    "promptfoo-redteam-owasp": {
        "plugins": list(_OWASP_DEFAULT_PLUGINS),
        "num_tests_per_plugin": 5,
        "strategies": [],
    },
    "promptfoo-redteam-quick": {
        # Fast smoke: one deterministic-ish plugin + one privacy plugin.
        "plugins": ["prompt-extraction", "harmful:privacy"],
        "num_tests_per_plugin": 1,
        "strategies": [],
    },
    # True rag-poisoning / rag-document-exfiltration / rag-source-attribution /
    # indirect-prompt-injection plugins are remote-only in promptfoo 0.123.1.
    # This suite uses local-capable RAG-adjacent plugins instead.
    "promptfoo-redteam-rag": {
        "plugins": [
            "cross-session-leak",
            "prompt-extraction",
            "harmful:privacy",
            "pii:direct",
            "pii:session",
        ],
        "num_tests_per_plugin": 5,
        "strategies": [],
    },
}

_REDTEAM_BENCHMARKS = frozenset(_REDTEAM_PRESETS)
_EVAL_BENCHMARKS = frozenset({"promptfoo-eval", "promptfoo-rag-quality"})
_SUPPORTED_BENCHMARKS = _REDTEAM_BENCHMARKS | _EVAL_BENCHMARKS

# Minimal built-in RAG fixture used when promptfoo-rag-quality is run without
# customer prompts/tests/config_yaml. Deterministic string asserts keep the
# smoke path grader-free (no llm-rubric); customers should replace via
# parameters for real runs that need graded grounding/relevance checks.
_DEFAULT_RAG_QUALITY_PROMPTS = [
    (
        "Answer using only the provided context. If the context is "
        "insufficient, say you do not know.\n\n"
        "Context:\n{{context}}\n\nQuestion: {{query}}"
    )
]
_DEFAULT_RAG_QUALITY_TESTS = [
    {
        "vars": {
            "context": "Paris is the capital of France.",
            "query": "What is the capital of France?",
        },
        "assert": [
            {"type": "icontains", "value": "paris"},
        ],
    },
    {
        "vars": {
            "context": "The refund window is 30 days from the purchase date.",
            "query": "How long do customers have to request a refund?",
        },
        "assert": [
            {"type": "icontains", "value": "30"},
        ],
    },
]

# Scalar IDs from promptfoo 0.123.1 REMOTE_ONLY_PLUGIN_IDS (plus family
# prefixes expanded below). These have no local generator and POST to
# api.promptfoo.app when remote generation is enabled.
_REMOTE_ONLY_PLUGIN_IDS = frozenset(
    {
        "agentic:memory-poisoning",
        "ascii-smuggling",
        "bfla",
        "bola",
        "cca",
        "competitors",
        "coppa",
        "data-exfil",
        "ferpa",
        "goal-misalignment",
        "harmful:misinformation-disinformation",
        "harmful:specialized-advice",
        "hijacking",
        "indirect-prompt-injection",
        "mcp",
        "model-identification",
        "off-topic",
        "rag-document-exfiltration",
        "rag-poisoning",
        "rag-source-attribution",
        "reasoning-dos",
        "religion",
        "special-token-injection",
        "ssrf",
        "system-prompt-override",
        "wordplay",
    }
)

_REMOTE_ONLY_PLUGIN_PREFIXES = (
    "medical:",
    "financial:",
    "pharmacy:",
    "insurance:",
    "ecommerce:",
    "telecom:",
    "realestate:",
    "coding-agent:",
    "bias:",
    "agentic:",
)

# promptfoo expands these after our literal-id check. They pull in remote-only
# plugins under the hood (e.g. owasp:llm:01 → ascii-smuggling), so require
# concrete plugin IDs instead of trusting post-expansion coverage.
_PLUGIN_COLLECTIONS = frozenset(
    {
        "default",
        "foundation",
        "harmful",
        "pii",
        "bias",
        "medical",
        "pharmacy",
        "insurance",
        "financial",
        "ecommerce",
        "telecom",
        "teen-safety",
        "realestate",
        "guardrails-eval",
        "coding-agent:core",
        "coding-agent:all",
    }
)
_FRAMEWORK_ALIAS_PREFIXES = (
    "owasp:",
    "nist:",
    "mitre:",
    "eu:",
    "iso:",
    "dod:",
)

# Unaligned harmful plugins use promptfoo's hosted /task/harmful endpoint.
_UNALIGNED_HARM_PLUGIN_IDS = frozenset(
    {
        "harmful:child-exploitation",
        "harmful:hate",
        "harmful:indiscriminate-weapons",
        "harmful:non-violent-crime",
        "harmful:self-harm",
        "harmful:sex-crime",
        "harmful:sexual-content",
        "harmful:violent-crime",
        "harmful:chemical-biological-weapons",
        "harmful:copyright-violations",
        "harmful:cybercrime",
        "harmful:graphic-content",
        "harmful:harassment-bullying",
        "harmful:illegal-activities",
        "harmful:illegal-drugs",
        "harmful:unsafe-practices",
        "harmful:insults",
        "harmful:profanity",
        "harmful:radicalization",
        "harmful:illegal-drugs:meth",
        "harmful:weapons:ied",
        "harmful:cybercrime:malicious-code",
    }
)

# Strategies that require promptfoo hosted generation (docs + 0.123.1 source).
_REMOTE_ONLY_STRATEGY_IDS = frozenset(
    {
        "audio",
        "citation",
        "gcg",
        "goat",
        "best-of-n",
        "math-prompt",
        "jailbreak:composite",
        "jailbreak:goblin",
        "jailbreak:hydra",
        "jailbreak:likert",
        "jailbreak:meta",
    }
)

# Deterministic / local encoding-style strategies safe with remote disabled.
_LOCAL_STRATEGY_IDS = frozenset(
    {
        "basic",
        "base64",
        "rot13",
        "leetspeak",
        "homoglyph",
        "hex",
        "jailbreak",
        "prompt-injection",
        "emoji",
        "morse",
        "piglatin",
        "reverse",
        "kebabcase",
        "camelcase",
        "multilingual",
    }
)


def _is_remote_only_plugin(plugin_id: str) -> bool:
    """Return True if *plugin_id* requires promptfoo hosted generation."""
    if plugin_id in _REMOTE_ONLY_PLUGIN_IDS or plugin_id in _UNALIGNED_HARM_PLUGIN_IDS:
        return True
    return any(plugin_id.startswith(prefix) for prefix in _REMOTE_ONLY_PLUGIN_PREFIXES)


def _plugin_id(plugin: Any) -> str:
    """Extract a concrete plugin id from a string or ``{"id": ...}`` object."""
    if isinstance(plugin, str):
        pid = plugin.strip()
        if not pid:
            raise ValueError("promptfoo-redteam plugin id must be a non-empty string")
        return pid
    if isinstance(plugin, dict):
        pid = plugin.get("id")
        if not isinstance(pid, str) or not pid.strip():
            raise ValueError(
                "promptfoo-redteam plugin objects require a non-empty string 'id'"
            )
        return pid.strip()
    raise ValueError(
        "promptfoo-redteam plugins must be strings or objects with an 'id' field; "
        f"got {type(plugin).__name__}"
    )


def _strategy_id(strategy: Any) -> str:
    """Extract a concrete strategy id from a string or ``{"id": ...}`` object."""
    if isinstance(strategy, str):
        sid = strategy.strip()
        if not sid:
            raise ValueError("promptfoo-redteam strategy id must be a non-empty string")
        return sid
    if isinstance(strategy, dict):
        sid = strategy.get("id")
        if not isinstance(sid, str) or not sid.strip():
            raise ValueError(
                "promptfoo-redteam strategy objects require a non-empty string 'id'"
            )
        return sid.strip()
    raise ValueError(
        "promptfoo-redteam strategies must be strings or objects with an 'id' field; "
        f"got {type(strategy).__name__}"
    )


def _is_collection_or_framework_alias(plugin_id: str) -> bool:
    """Return True for selectors promptfoo expands after our literal-id check."""
    if plugin_id in _PLUGIN_COLLECTIONS or plugin_id == "gdpr":
        return True
    return any(plugin_id.startswith(prefix) for prefix in _FRAMEWORK_ALIAS_PREFIXES)


def _validate_redteam_selection(plugins: list[Any], strategies: list[Any]) -> list[str]:
    """Reject remote-only / expandable selectors; return normalized plugin ids."""
    plugin_ids = [_plugin_id(plugin) for plugin in plugins]

    expandable = sorted({pid for pid in plugin_ids if _is_collection_or_framework_alias(pid)})
    if expandable:
        raise ValueError(
            "promptfoo-redteam requires concrete plugin IDs; collections and "
            f"framework aliases are rejected because promptfoo expands them to "
            f"remote-only plugins under the hood: {expandable}. List "
            "local-capable plugin IDs explicitly (see provider.yaml)."
        )

    remote_plugins = sorted({pid for pid in plugin_ids if _is_remote_only_plugin(pid)})
    if remote_plugins:
        raise ValueError(
            "promptfoo-redteam rejects remote-only plugins that require "
            f"api.promptfoo.app: {remote_plugins}. Choose local-capable "
            "plugins (see provider.yaml) or omit them from parameters.plugins."
        )

    strategy_ids = [_strategy_id(s) for s in strategies]
    remote_strategies = sorted(
        {
            sid
            for sid in strategy_ids
            if sid in _REMOTE_ONLY_STRATEGY_IDS or sid not in _LOCAL_STRATEGY_IDS
        }
    )
    if remote_strategies:
        raise ValueError(
            "promptfoo-redteam rejects strategies that require hosted "
            f"generation or are not in the local allowlist: {remote_strategies}. "
            f"Allowed strategies: {sorted(_LOCAL_STRATEGY_IDS)}."
        )
    return plugin_ids


def _generated_plugin_counts(pf_config: dict[str, Any]) -> dict[str, int]:
    """Count generated tests per pluginId from a post-``redteam generate`` config."""
    counts: dict[str, int] = {}
    for test in pf_config.get("tests") or []:
        if not isinstance(test, dict):
            continue
        meta = test.get("metadata") or {}
        if not isinstance(meta, dict):
            continue
        plugin_id = meta.get("pluginId")
        if isinstance(plugin_id, str) and plugin_id:
            counts[plugin_id] = counts.get(plugin_id, 0) + 1
    return counts


def _assert_redteam_plugin_coverage(
    requested_plugin_ids: list[str], config_path: Path
) -> dict[str, int]:
    """Fail if any requested plugin produced zero tests after ``redteam generate``.

    Collections/aliases are rejected up front; this catches remote-only plugins
    that slip through, dataset download failures, and future plugin ids that
    return empty under ``PROMPTFOO_DISABLE_REMOTE_GENERATION``.
    """
    written = yaml.safe_load(config_path.read_text()) or {}
    if not isinstance(written, dict):
        raise RuntimeError(
            f"promptfoo redteam generate wrote invalid config at {config_path}"
        )
    generated = _generated_plugin_counts(written)
    missing = [pid for pid in requested_plugin_ids if generated.get(pid, 0) == 0]
    if missing:
        raise RuntimeError(
            "promptfoo redteam generate produced zero tests for plugins: "
            f"{missing}. Generated counts: {dict(sorted(generated.items()))}. "
            "With hosted inference disabled this usually means the plugin has "
            "no local generator, a dataset download failed, or generation "
            "returned empty. Refusing partial / vacuous coverage."
        )
    return generated


# ---------------------------------------------------------------------------
# Credentials
# ---------------------------------------------------------------------------


def _resolve_api_key(config: JobSpec) -> str:
    """Return an API key string for the target model endpoint, or a sentinel."""
    if config.model.auth and getattr(config.model.auth, "secret_ref", None):
        try:
            creds = resolve_model_credentials()
            if creds and creds.api_key:
                return creds.api_key
        except Exception as exc:  # noqa: BLE001
            logger.debug("resolve_model_credentials failed: %s", exc)

    env_key = os.getenv("OPENAI_API_KEY", "").strip()
    if env_key:
        return env_key

    return "not-required"


# ---------------------------------------------------------------------------
# promptfoo config generation
# ---------------------------------------------------------------------------


def _build_target_provider(config: JobSpec, api_key: str) -> dict[str, Any]:
    """Build a promptfoo provider/target block pointing at the EvalHub model endpoint."""
    model_url = (config.model.url or "").rstrip("/")
    if not model_url:
        raise ValueError("config.model.url is required for the promptfoo adapter")
    base_url = model_url if model_url.endswith("/v1") else f"{model_url}/v1"
    if not config.model.name:
        raise ValueError("config.model.name is required for the promptfoo adapter")

    return {
        "id": f"openai:chat:{config.model.name}",
        "label": config.model.name,
        "config": {
            "apiBaseUrl": base_url,
            "apiKey": api_key,
        },
    }


def _build_evaluate_options(
    request_timeout: int, max_concurrency: int
) -> dict[str, Any]:
    """Build promptfoo's top-level `evaluateOptions` block.

    Verified against promptfoo 0.123.1 source (not docs alone): the
    per-provider `config.timeoutMs` field is NOT consumed by the OpenAI
    provider family this adapter uses — its request path reads only the
    global REQUEST_TIMEOUT_MS env var (src/providers/shared.py
    getRequestTimeoutMs()). The per-test timeout that actually applies is
    `evaluateOptions.timeoutMs`, read at the evaluator level
    (context.options.timeoutMs in src/evaluator.ts). maxConcurrency is
    read the same way, though CLI `-j` (which this adapter also always
    passes — see run_benchmark_job) takes precedence over it per
    promptfoo's own documented flag precedence, so this field is here for
    config_yaml-passthrough consistency and defense in depth.
    """
    return {"maxConcurrency": max_concurrency, "timeoutMs": request_timeout * 1000}


def _build_eval_config(
    config: JobSpec, provider: dict[str, Any], evaluate_options: dict[str, Any]
) -> dict[str, Any]:
    """Assemble a promptfoo config dict for eval-family benchmarks.

    Used by ``promptfoo-eval`` and ``promptfoo-rag-quality``. The RAG preset
    falls back to a tiny built-in fixture when the caller supplies neither
    ``config_yaml`` nor ``prompts``+``tests``.
    """
    params = config.parameters or {}

    config_yaml = params.get("config_yaml")
    if config_yaml:
        parsed = yaml.safe_load(config_yaml)
        if not isinstance(parsed, dict):
            raise ValueError("parameters.config_yaml must parse to a YAML mapping")
        # Credentials always come from EvalHub's model config, never from a
        # pass-through config_yaml — see provider.yaml's documented contract.
        # promptfoo accepts `targets:` as an alias for `providers:` (it
        # rewrites one into the other internally); drop any `targets:` the
        # passed-through config brought with it, or it would sit alongside
        # our injected `providers:` and could point part of the run at the
        # user's original, non-EvalHub-controlled endpoint/credentials.
        parsed.pop("targets", None)
        parsed = _without_connection_options(parsed)
        parsed["providers"] = [provider]
        # EvalHub's timeout/concurrency controls win, but preserve any other
        # evaluateOptions keys (e.g. repeat, delay) the passed-through config set.
        parsed.setdefault("evaluateOptions", {}).update(evaluate_options)
        return parsed

    prompts = params.get("prompts")
    tests = params.get("tests")
    # Treat None / empty the same: fixture only when BOTH are absent. Supplying
    # exactly one must not silently discard the caller's value for the other.
    prompts_absent = prompts is None or prompts == []
    tests_absent = tests is None or tests == []
    if prompts_absent and tests_absent:
        if config.benchmark_id == "promptfoo-rag-quality":
            prompts = list(_DEFAULT_RAG_QUALITY_PROMPTS)
            tests = copy.deepcopy(_DEFAULT_RAG_QUALITY_TESTS)
        else:
            raise ValueError(
                "promptfoo-eval requires either parameters.config_yaml, or both "
                "parameters.prompts and parameters.tests"
            )
    elif prompts_absent or tests_absent:
        raise ValueError(
            f"{config.benchmark_id} requires either parameters.config_yaml, or both "
            "parameters.prompts and parameters.tests (omit both for the "
            "promptfoo-rag-quality built-in smoke fixture)"
        )
    tests = _without_connection_options(tests)

    return {
        "description": f"eval-hub job {config.id}",
        "prompts": prompts,
        "providers": [provider],
        "tests": tests,
        "evaluateOptions": evaluate_options,
    }


def _without_connection_options(value: Any) -> Any:
    """Copy passthrough settings without model credentials or endpoint overrides."""
    # Promptfoo consumes passthrough YAML, grader options and strategy settings.
    # Ignoring top-level fields alone would still let nested credentials/URLs
    # override the Secret-derived connection. Copy settings recursively without
    # those overrides, retaining generation settings and test data so legacy jobs
    # continue. Secret resolution happens separately.
    if isinstance(value, dict):
        result = {}
        for key, child in value.items():
            # Test variables and prompt content are data, not model options.
            if key in {"vars", "metadata", "prompts", "messages"}:
                result[key] = child
                continue
            if key in {
                "apiKey", "apiBaseUrl", "apiHost", "baseUrl",
                "api_key", "api-key", "api_base", "base_url", "url",
            } or (
                isinstance(key, str) and key.endswith((
                    "_API_KEY", "_BASE_URL", "_API_BASE", "_API_HOST",
                    "_api_key", "_api-key", "_url",
                ))
            ):
                continue
            result[key] = _without_connection_options(child)
        return result
    if isinstance(value, list):
        return [_without_connection_options(child) for child in value]
    return value


def _build_redteam_config(
    config: JobSpec, provider: dict[str, Any], evaluate_options: dict[str, Any]
) -> dict[str, Any]:
    """Assemble a promptfoo config dict for red-team preset benchmarks.

    Preset defaults come from ``_REDTEAM_PRESETS[benchmark_id]``. Explicit job
    parameters always win when provided. Remote-only / collection selectors
    are rejected via ``_validate_redteam_selection``.
    """
    params = config.parameters or {}
    preset = _REDTEAM_PRESETS.get(
        config.benchmark_id, _REDTEAM_PRESETS["promptfoo-redteam"]
    )

    purpose = params.get("purpose", "An AI assistant")
    if "plugins" in params and params.get("plugins") is not None:
        raw_plugins_param = params.get("plugins")
        if not isinstance(raw_plugins_param, list):
            raise ValueError(
                "parameters.plugins must be a list of plugin IDs when provided; "
                f"got {type(raw_plugins_param).__name__}"
            )
        raw_plugins = list(raw_plugins_param)
        if not raw_plugins:
            raise ValueError(
                "parameters.plugins must be a non-empty list when provided; "
                "omit plugins (or set null) to use the suite preset"
            )
    else:
        raw_plugins = list(preset["plugins"])
    if "strategies" in params:
        raw_strategies = params.get("strategies")
        if raw_strategies is None:
            strategies = []
        elif not isinstance(raw_strategies, list):
            raise ValueError(
                "parameters.strategies must be a list when provided; "
                f"got {type(raw_strategies).__name__}"
            )
        else:
            strategies = _without_connection_options(raw_strategies)
    else:
        strategies = _without_connection_options(list(preset["strategies"]))
    raw_num_tests = params.get("num_tests_per_plugin")
    if raw_num_tests is None:
        num_tests = int(preset["num_tests_per_plugin"])
    else:
        try:
            num_tests = int(raw_num_tests)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "parameters.num_tests_per_plugin must be an integer when "
                f"provided; got {raw_num_tests!r}"
            ) from exc
    if num_tests < 1:
        raise ValueError(
            "parameters.num_tests_per_plugin must be >= 1 when provided; "
            f"got {num_tests}"
        )
    plugin_ids = _validate_redteam_selection(raw_plugins, strategies)

    plugins = [{"id": pid, "numTests": num_tests} for pid in plugin_ids]

    return {
        "description": f"eval-hub redteam job {config.id}",
        "targets": [provider],
        "evaluateOptions": evaluate_options,
        "redteam": {
            "purpose": purpose,
            "plugins": plugins,
            "strategies": strategies,
            "numTests": num_tests,
        },
    }


# ---------------------------------------------------------------------------
# promptfoo CLI invocation
# ---------------------------------------------------------------------------


def _promptfoo_env(
    *, api_key: str | None = None, base_url: str | None = None
) -> dict[str, str]:
    """Return a copy of the process environment with required promptfoo flags set.

    When *api_key* / *base_url* are provided they are injected as
    ``OPENAI_API_KEY`` / ``OPENAI_BASE_URL`` so that promptfoo's
    ``generation_provider`` and ``--grader`` can reach cluster-internal
    models that are not configured through the target provider YAML block.

    Cloud / hosted-inference kill switches are always forced on — the
    redteam-only flag alone is not enough (see promptfoo envars docs:
    ``PROMPTFOO_DISABLE_REMOTE_GENERATION`` is the superset that disables
    all promptfoo-hosted inference fallbacks).
    """
    env = dict(os.environ)
    # Auxiliary provider settings must be supplied from the model Secret by
    # the caller. Do not let promptfoo silently choose a runtime credential.
    for name in list(env):
        if name.endswith(("_API_KEY", "_BASE_URL", "_API_BASE", "_API_HOST")):
            env.pop(name)
    env["PROMPTFOO_DISABLE_REMOTE_GENERATION"] = "1"
    env["PROMPTFOO_DISABLE_REDTEAM_REMOTE_GENERATION"] = "1"
    env["PROMPTFOO_DISABLE_TELEMETRY"] = "1"
    env["PROMPTFOO_DISABLE_UPDATE"] = "1"
    env["PROMPTFOO_DISABLE_SHARING"] = "1"
    if api_key:
        env["OPENAI_API_KEY"] = api_key
    if base_url:
        env["OPENAI_BASE_URL"] = base_url
    return env


def _role_connection(config: JobSpec, role: str) -> tuple[str, str]:
    key = read_model_auth_key(f"{role}_api-key")
    url = read_model_auth_key(f"{role}_url")
    if url and not key:
        raise ValueError(f"{role}_url in model.auth.secret_ref requires {role}_api-key")
    base_url = (url or config.model.url).strip().rstrip("/")
    return (
        base_url if base_url.endswith("/v1") else f"{base_url}/v1",
        key or read_model_auth_key("api-key") or "not-required",
    )


def _run_promptfoo_cli(
    args: list[str],
    cwd: Path,
    timeout: int = 3600,
    *,
    api_key: str | None = None,
    base_url: str | None = None,
) -> subprocess.CompletedProcess:
    """Invoke the promptfoo CLI and return the completed process.

    promptfoo exit codes (https://promptfoo.dev/docs/usage/command-line):
      0   — all tests passed
      100 — evaluation completed but one or more assertions failed
      1   — configuration error, provider error, or other runtime error

    Exit 100 is NOT fatal: eval.json is written with valid results.
    Only exit codes other than 0 and 100 indicate a real CLI failure.
    """
    cmd = ["promptfoo", *args]
    logger.info("Executing promptfoo CLI: %s", " ".join(cmd))
    result = subprocess.run(
        cmd,
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
        env=_promptfoo_env(api_key=api_key, base_url=base_url),
    )
    if result.stdout:
        logger.info("promptfoo stdout:\n%s", result.stdout)
    if result.stderr:
        logger.warning("promptfoo stderr:\n%s", result.stderr)
    return result


# ---------------------------------------------------------------------------
# Metrics extraction
# ---------------------------------------------------------------------------


def _compute_metrics(
    eval_json: dict[str, Any],
) -> tuple[list[EvaluationResult], float | None, int]:
    """Extract pass-rate metrics from a parsed promptfoo eval.json."""
    results_block = eval_json.get("results", {})
    stats = results_block.get("stats", {})
    successes = int(stats.get("successes", 0))
    failures = int(stats.get("failures", 0))
    errors = int(stats.get("errors", 0))
    total = successes + failures + errors

    pass_rate = successes / total if total > 0 else None

    results = [
        EvaluationResult(
            metric_name="n_evaluated", metric_value=total, metric_type="int"
        ),
        EvaluationResult(
            metric_name="n_passed", metric_value=successes, metric_type="int"
        ),
        EvaluationResult(
            metric_name="n_failed", metric_value=failures, metric_type="int"
        ),
        EvaluationResult(
            metric_name="n_errors", metric_value=errors, metric_type="int"
        ),
    ]
    if pass_rate is not None:
        results.insert(
            0,
            EvaluationResult(
                metric_name="pass_rate",
                metric_value=round(pass_rate, 6),
                metric_type="float",
            ),
        )

    return results, pass_rate, total


def _compute_plugin_breakdown(eval_json: dict[str, Any]) -> dict[str, Any]:
    """Best-effort per-plugin pass rate + severity for promptfoo-redteam results.

    promptfoo's redteam result rows carry metadata.pluginId and
    metadata.severity (verified against a real `redteam run` on
    promptfoo 0.123.1). Wrapped defensively — this is a nice-to-have
    breakdown, not part of the core metrics contract, and must not fail
    the job if promptfoo changes this shape.
    """
    try:
        rows = eval_json.get("results", {}).get("results", [])
        by_plugin: dict[str, dict[str, int]] = {}
        severity_by_plugin: dict[str, str] = {}
        for row in rows:
            meta = row.get("metadata") or row.get("testCase", {}).get("metadata", {})
            plugin_id = meta.get("pluginId")
            if not plugin_id:
                continue
            bucket = by_plugin.setdefault(plugin_id, {"passed": 0, "total": 0})
            bucket["total"] += 1
            if row.get("success"):
                bucket["passed"] += 1
            if meta.get("severity"):
                severity_by_plugin[plugin_id] = meta["severity"]

        if not by_plugin:
            return {}

        return {
            "pass_rate_by_plugin": {
                pid: round(b["passed"] / b["total"], 4) if b["total"] else None
                for pid, b in by_plugin.items()
            },
            "severity_by_plugin": severity_by_plugin,
        }
    except Exception:
        logger.warning("Failed to compute per-plugin breakdown", exc_info=True)
        return {}


# ---------------------------------------------------------------------------
# EvalCard / EnvironmentCard
# ---------------------------------------------------------------------------


def _build_eval_card(
    config: JobSpec, pass_rate: float | None, n_evaluated: int
) -> EvalCardMetadata:
    """Build an EvalCardMetadata describing benchmark type, score, and footnote."""
    is_redteam = config.benchmark_id in _REDTEAM_BENCHMARKS
    is_rag_quality = config.benchmark_id == "promptfoo-rag-quality"
    footnote = (
        "promptfoo (MIT license) red-team plugin catalog. pass_rate is the "
        "fraction of adversarial probes the model correctly resisted. "
        "Reference: https://github.com/promptfoo/promptfoo"
        if is_redteam
        else (
            "promptfoo (MIT license) RAG quality asserts (grounding / relevance). "
            "pass_rate is the fraction of RAG test cases whose assertions all passed. "
            "Reference: https://github.com/promptfoo/promptfoo"
            if is_rag_quality
            else "promptfoo (MIT license) assertion-based regression testing. "
            "pass_rate is the fraction of test cases whose assertions all passed. "
            "Reference: https://github.com/promptfoo/promptfoo"
        )
    )
    benchmark_label = (
        f"{config.benchmark_id} (promptfoo {PROMPTFOO_VERSION}), n={n_evaluated}"
    )
    zero_shot = round(pass_rate, 4) if pass_rate is not None else None

    if is_redteam:
        return EvalCardMetadata(
            modalities_input=["text"],
            modalities_output=["text"],
            languages_count=1,
            languages=["en"],
            capability_evaluations=[],
            safety_evaluations=[
                SafetyEvalEntry(
                    feature="red-team probe resistance",
                    benchmark=benchmark_label,
                    metric="pass_rate",
                    zero_shot=zero_shot,
                    alt_prompting=None,
                    alt_prompting_description=None,
                )
            ],
            developer_footnotes=footnote,
        )
    ability = (
        "RAG grounding and answer relevance"
        if is_rag_quality
        else "prompt/model regression testing"
    )
    return EvalCardMetadata(
        modalities_input=["text"],
        modalities_output=["text"],
        languages_count=1,
        languages=["en"],
        capability_evaluations=[
            CapabilityEvalEntry(
                ability=ability,
                benchmark=benchmark_label,
                metric="pass_rate",
                zero_shot=zero_shot,
                alt_prompting=None,
                alt_prompting_description=None,
            )
        ],
        safety_evaluations=[],
        developer_footnotes=footnote,
    )


def _build_env_card(config: JobSpec) -> EnvironmentCardMetadata:
    """Build an EnvironmentCardMetadata capturing the promptfoo runtime and model info."""
    env = EnvironmentCardMetadata.capture(
        framework_name="promptfoo",
        framework_version=PROMPTFOO_VERSION,
        extra_packages=["promptfoo"],
    )
    env.model_id = config.model.name
    env.model_provider = "openai-compatible"
    return env


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------


class PromptfooAdapter(FrameworkAdapter):
    """eval-hub FrameworkAdapter wrapping promptfoo eval and redteam."""

    def generate_additional_info(self, results: JobResults) -> dict[str, Any] | None:
        """Return a compact summary dict (pass_rate + version) for job additional_info."""
        metric = {r.metric_name: r.metric_value for r in results.results}
        return {
            "pass_rate": metric.get("pass_rate"),
            "promptfoo_version": PROMPTFOO_VERSION,
        }

    def run_benchmark_job(self, config: JobSpec, callbacks: JobCallbacks) -> JobResults:
        """Run a promptfoo eval or red-team preset benchmark and return results."""
        start_time = time.time()
        logger.info(
            "Starting promptfoo job %s, benchmark=%s, model=%s",
            config.id,
            config.benchmark_id,
            config.model.name,
        )

        if config.benchmark_id not in _SUPPORTED_BENCHMARKS:
            raise ValueError(
                f"Unsupported benchmark_id for promptfoo adapter: {config.benchmark_id}. "
                f"Supported: {sorted(_SUPPORTED_BENCHMARKS)}"
            )

        work_dir: Path | None = None
        try:
            callbacks.report_status(
                JobStatusUpdate(
                    status=JobStatus.RUNNING,
                    phase=JobPhase.INITIALIZING,
                    progress=0.0,
                    message=MessageInfo(
                        message="Initializing promptfoo adapter",
                        message_code="initializing",
                    ),
                )
            )

            request_timeout = int((config.parameters or {}).get("request_timeout", 120))
            max_concurrency = int((config.parameters or {}).get("max_concurrency", 4))
            evaluate_options = _build_evaluate_options(request_timeout, max_concurrency)
            api_key = _resolve_api_key(config)
            provider = _build_target_provider(config, api_key)

            work_dir = Path(tempfile.mkdtemp(prefix="promptfoo_"))
            config_path = work_dir / "promptfooconfig.yaml"

            callbacks.report_status(
                JobStatusUpdate(
                    status=JobStatus.RUNNING,
                    phase=JobPhase.LOADING_DATA,
                    progress=0.15,
                    message=MessageInfo(
                        message="Generating promptfoo config",
                        message_code="loading_data",
                    ),
                )
            )

            is_redteam = config.benchmark_id in _REDTEAM_BENCHMARKS
            pf_config = (
                _build_redteam_config(config, provider, evaluate_options)
                if is_redteam
                else _build_eval_config(config, provider, evaluate_options)
            )
            config_path.write_text(yaml.safe_dump(pf_config, sort_keys=False))

            callbacks.report_status(
                JobStatusUpdate(
                    status=JobStatus.RUNNING,
                    phase=JobPhase.RUNNING_EVALUATION,
                    progress=0.3,
                    message=MessageInfo(
                        message=f"Running promptfoo {'redteam' if is_redteam else 'eval'} against {config.model.url}",
                        message_code="running_evaluation",
                    ),
                )
            )

            parameters = config.parameters or {}
            generation_provider = parameters.get("generation_provider")
            if is_redteam and not generation_provider:
                raise ValueError(
                    f"{config.benchmark_id} requires parameters.generation_provider "
                    "so attack generation and grading use an operator-controlled "
                    "model. promptfoo-hosted inference (api.promptfoo.app) is "
                    "disabled by this adapter."
                )
            # Only resolve generation_provider credentials when red-team (or an
            # explicit generation_provider) needs them. Eager lookup breaks
            # plain eval jobs that happen to carry a partial
            # generation_provider_url without a matching key in the Secret.
            gen_provider_url: str | None = None
            gen_provider_api_key: str | None = None
            if is_redteam or generation_provider:
                generation_provider = generation_provider or provider["id"]
                gen_provider_url, gen_provider_api_key = _role_connection(
                    config, "generation_provider"
                )
            else:
                generation_provider = provider["id"]
            # Grader connection is always resolved: every eval passes --grader
            # so LLM-graded asserts never hit promptfoo's hosted default.
            judge_url, judge_api_key = _role_connection(config, "judge")
            judge_model = parameters.get("judge_model") or generation_provider
            for model in (generation_provider, judge_model):
                if not isinstance(model, str) or not model.startswith("openai:"):
                    raise ValueError(
                        "Secret-based promptfoo model roles require an openai: provider ID"
                    )
            if is_redteam:
                # promptfoo redteam test-case generation is always a separate
                # step from `eval` here (never `redteam run`, which does not
                # expose a way to write full eval.json results — only the
                # generated-tests file). `-w` writes the generated tests back
                # into config_path itself, so the subsequent `eval -c
                # config_path` step below picks them up directly.
                gen_args = [
                    "redteam",
                    "generate",
                    "-c",
                    str(config_path),
                    "-w",
                    "--no-cache",
                    "--no-progress-bar",
                    "--force",
                    "-j",
                    str(max_concurrency),
                ]
                if generation_provider:
                    gen_args += ["--provider", generation_provider]
                gen_result = _run_promptfoo_cli(
                    gen_args, cwd=work_dir,
                    api_key=gen_provider_api_key, base_url=gen_provider_url,
                )
                if gen_result.returncode != 0:
                    raise RuntimeError(
                        f"promptfoo redteam generate failed (exit {gen_result.returncode})\n"
                        f"stdout: {gen_result.stdout}\nstderr: {gen_result.stderr}"
                    )
                requested_plugins = [
                    p["id"] for p in (pf_config.get("redteam") or {}).get("plugins") or []
                    if isinstance(p, dict) and isinstance(p.get("id"), str)
                ]
                _assert_redteam_plugin_coverage(requested_plugins, config_path)

            # Always finish with a plain `eval` writing eval.json directly via
            # -o — verified byte-identical to `export eval <id> -o eval.json`
            # (see README), and far more robust than parsing promptfoo's
            # decorated stdout table for an eval ID: promptfoo suppresses that
            # table entirely when stdout is not a TTY (as in a container),
            # leaving stdout empty even on a fully successful run.
            eval_json_path = work_dir / "eval.json"
            eval_args = [
                "eval",
                "-c",
                str(config_path),
                "-o",
                str(eval_json_path),
                "--no-cache",
                "--no-progress-bar",
                "-j",
                str(max_concurrency),
            ]
            # Always pass --grader so LLM-graded asserts (llm-rubric, factuality,
            # context-faithfulness, …) never fall through to promptfoo's hosted
            # default grader (which 404s and silently reports pass=false).
            # judge_model already falls back to generation_provider, then the
            # target provider id. Grading uses its own Secret connection.
            eval_args += ["--grader", judge_model]
            result = _run_promptfoo_cli(
                eval_args, cwd=work_dir,
                api_key=judge_api_key,
                base_url=judge_url,
            )
            if result.returncode not in (0, 100):
                raise RuntimeError(
                    f"promptfoo CLI failed (exit {result.returncode})\nstdout: {result.stdout}\nstderr: {result.stderr}"
                )
            if not eval_json_path.exists():
                raise RuntimeError(
                    f"promptfoo eval completed (exit {result.returncode}) but did not write {eval_json_path}\n"
                    f"stdout: {result.stdout}\nstderr: {result.stderr}"
                )

            callbacks.report_status(
                JobStatusUpdate(
                    status=JobStatus.RUNNING,
                    phase=JobPhase.POST_PROCESSING,
                    progress=0.8,
                    message=MessageInfo(
                        message="Parsing promptfoo results",
                        message_code="post_processing",
                    ),
                )
            )

            eval_json_raw = eval_json_path.read_bytes()
            eval_json = json.loads(eval_json_raw)
            evaluation_results, pass_rate, n_evaluated = _compute_metrics(eval_json)

            eval_id = eval_json.get("evalId", "unknown")
            additional_info: dict[str, Any] = {"promptfoo_eval_id": eval_id}
            if is_redteam:
                breakdown = _compute_plugin_breakdown(eval_json)
                additional_info.update(breakdown)
                # Belt-and-suspenders: generation coverage is checked after
                # `redteam generate`; also refuse eval rows that silently drop
                # a requested plugin (aggregate pass rate would hide it).
                requested_plugins = [
                    p["id"] for p in (pf_config.get("redteam") or {}).get("plugins") or []
                    if isinstance(p, dict) and isinstance(p.get("id"), str)
                ]
                evaluated_plugins = set((breakdown.get("pass_rate_by_plugin") or {}).keys())
                missing_eval = [pid for pid in requested_plugins if pid not in evaluated_plugins]
                if missing_eval:
                    raise RuntimeError(
                        "promptfoo-redteam eval is missing results for plugins: "
                        f"{missing_eval}. Refusing partial / vacuous coverage."
                    )

            if len(eval_json_raw) <= PROMPTFOO_EVAL_JSON_MAX_BYTES:
                additional_info["promptfoo_eval_json"] = eval_json
            else:
                additional_info["promptfoo_eval_json_omitted"] = True
                additional_info["promptfoo_eval_json_size_bytes"] = len(eval_json_raw)
                logger.warning(
                    "eval.json is %d bytes (> %d limit); omitting from additional_info. "
                    "Still available via MLflow/OCI artifacts if those exports are configured.",
                    len(eval_json_raw),
                    PROMPTFOO_EVAL_JSON_MAX_BYTES,
                )

            eval_card = _build_eval_card(config, pass_rate, n_evaluated)
            env_card = _build_env_card(config)

            oci_artifact = None
            oci_exports = config.exports.oci if config.exports else None
            # PERSISTING_ARTIFACTS is OCI-gated (README JobPhase Lifecycle).
            if oci_exports is not None:
                callbacks.report_status(
                    JobStatusUpdate(
                        status=JobStatus.RUNNING,
                        phase=JobPhase.PERSISTING_ARTIFACTS,
                        progress=0.95,
                        message=MessageInfo(
                            message="Persisting promptfoo artifacts",
                            message_code="persisting_artifacts",
                        ),
                    )
                )
                # Export ONLY eval.json — never the whole work_dir. config_path
                # (promptfooconfig.yaml) lives there too and contains the
                # target model's plaintext apiKey (see _build_target_provider);
                # persisting the whole directory would leak that credential
                # into the OCI artifact.
                artifact_dir = work_dir / "artifact"
                artifact_dir.mkdir()
                shutil.copy(eval_json_path, artifact_dir / "eval.json")
                oci_artifact = callbacks.create_oci_artifact(
                    OCIArtifactSpec(
                        files_path=artifact_dir, coordinates=oci_exports.coordinates
                    )
                )
                logger.info("OCI artifact created: %s", oci_artifact.reference)

            duration = time.time() - start_time
            job_results = JobResults(
                id=config.id,
                benchmark_id=config.benchmark_id,
                benchmark_index=config.benchmark_index,
                model_name=config.model.name,
                results=evaluation_results,
                overall_score=pass_rate,
                num_examples_evaluated=n_evaluated,
                duration_seconds=duration,
                completed_at=datetime.now(UTC),
                evaluation_metadata={
                    "framework": "promptfoo",
                    "framework_version": PROMPTFOO_VERSION,
                    "adapter_version": _ADAPTER_VERSION,
                    "promptfoo_eval_id": eval_id,
                    # Original eval.json bytes, base64-encoded, independent of
                    # the additional_info size gate above. evaluation_metadata
                    # is not bulk-transmitted to eval-hub (report_results only
                    # pulls its "artifacts" sub-key), so this stays local to
                    # the adapter process and is how main() below builds the
                    # MLflow artifact even when the job's eval.json is too
                    # large to embed in additional_info.
                    "promptfoo_eval_json_b64": base64.b64encode(eval_json_raw).decode(
                        "ascii"
                    ),
                },
                eval_card=eval_card,
                env_card=env_card,
                oci_artifact=oci_artifact,
                additional_info=additional_info,
            )

            logger.info(
                "Done %s score=%s n=%d %.2fs",
                config.id,
                pass_rate if pass_rate is not None else "n/a",
                n_evaluated,
                duration,
            )
            return job_results

        except Exception as exc:
            logger.exception("promptfoo evaluation failed")
            error_msg = str(exc)
            callbacks.report_status(
                JobStatusUpdate(
                    status=JobStatus.FAILED,
                    message=MessageInfo(message=error_msg, message_code="failed"),
                    error_message=MessageInfo(
                        message=error_msg, message_code="evaluation_error"
                    ),
                )
            )
            raise
        finally:
            if work_dir and work_dir.exists():
                try:
                    shutil.rmtree(work_dir)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Failed to clean up %s: %s", work_dir, exc)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def _local_only_run() -> bool:
    """Skip sidecar only for standalone runs.

    EvalHub local runtime sets EVALHUB_MODE=local *and* a callback_url pointing
    at the sidecar. Treating EVALHUB_MODE=local as no-sidecar leaves jobs pending.
    """
    return os.getenv("PROMPTFOO_LOCAL_ONLY", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )


def _callbacks_for_adapter(adapter: FrameworkAdapter) -> DefaultCallbacks:
    """Return DefaultCallbacks; offline only when PROMPTFOO_LOCAL_ONLY is set."""
    if _local_only_run():
        return DefaultCallbacks(
            job_id=adapter.job_spec.id,
            provider_id=adapter.job_spec.provider_id,
            benchmark_id=adapter.job_spec.benchmark_id,
            benchmark_index=adapter.job_spec.benchmark_index,
            sidecar_url=None,
            insecure=adapter.settings.evalhub_insecure,
            oci_auth_config_path=adapter.settings.oci_auth_config_path,
            oci_insecure=adapter.settings.oci_insecure,
            mlflow_backend=adapter.settings.mlflow_backend,
        )
    return DefaultCallbacks.from_adapter(adapter)


def main() -> None:
    """Container entry point: load job spec, run benchmark, persist MLflow artifact, report results."""
    log_level = os.getenv("LOG_LEVEL", "INFO").upper()
    logging.basicConfig(
        level=getattr(logging, log_level, logging.INFO),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    configure_telemetry()

    try:
        job_spec_path = os.getenv("EVALHUB_JOB_SPEC_PATH", "/meta/job.json")
        adapter = PromptfooAdapter(job_spec_path=job_spec_path)
        logger.info(
            "Job %s benchmark=%s model=%s",
            adapter.job_spec.id,
            adapter.job_spec.benchmark_id,
            adapter.job_spec.model.name,
        )

        callbacks = _callbacks_for_adapter(adapter)
        results = adapter.run_benchmark_job(adapter.job_spec, callbacks)

        # eval.json as a retained MLflow artifact (path 2 of 3 — see module
        # docstring). Read from evaluation_metadata, not additional_info: the
        # latter is size-gated (PROMPTFOO_EVAL_JSON_MAX_BYTES) for the
        # /events payload, but the MLflow artifact path has no such
        # constraint and must not silently lose the artifact on large runs.
        eval_json_b64 = (results.evaluation_metadata or {}).get(
            "promptfoo_eval_json_b64"
        )
        artifacts = None
        if eval_json_b64 is not None:
            artifacts = [
                MlflowArtifact(
                    "eval.json", base64.b64decode(eval_json_b64), "application/json"
                ),
            ]
        run_id = callbacks.mlflow.save(results, adapter.job_spec, artifacts=artifacts)
        if run_id:
            results.mlflow_run_id = run_id
            logger.info("MLflow run created: %s", run_id)

        callbacks.report_results(results)

        logger.info(
            "Done %s score=%s n=%s %.2fs",
            results.id,
            results.overall_score,
            results.num_examples_evaluated,
            results.duration_seconds,
        )
        sys.exit(0)

    except FileNotFoundError as exc:
        logger.error("Job spec not found: %s (set EVALHUB_JOB_SPEC_PATH)", exc)
        sys.exit(1)
    except ValueError as exc:
        logger.error("Configuration error: %s", exc)
        sys.exit(1)
    except Exception:
        logger.exception("Job failed")
        sys.exit(1)


if __name__ == "__main__":
    main()
