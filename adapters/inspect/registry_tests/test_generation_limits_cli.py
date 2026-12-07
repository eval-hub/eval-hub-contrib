"""Check Inspect CLI HTTP requests, including its independent judge model."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from evalhub.adapter import JobSpec

from _execution import build_command, build_env, run_inspect


@pytest.mark.parametrize(("responses_api", "target"), [
    (False, "smoke-target"),
    (True, "smoke-target"),
    (False, "my-vision-model"),
])
def test_generation_limit_reaches_both_target_calls_and_judge(
    tmp_path, monkeypatch, responses_api, target
):
    pytest.importorskip("inspect_ai")
    pytest.importorskip("openai")
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, self.headers.get("Authorization"), body))
            response = {
                "id": "chatcmpl-test", "object": "chat.completion", "created": 0,
                "model": body["model"],
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "0"},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            }
            if self.path.endswith("/responses"):
                response = {
                    "id": "resp_test", "object": "response", "created_at": 0,
                    "status": "completed", "model": body["model"],
                    "output": [{
                        "id": "msg_test", "type": "message", "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": "0", "annotations": []}],
                    }],
                    "usage": {
                        "input_tokens": 1, "output_tokens": 1, "total_tokens": 2,
                        "input_tokens_details": {"cached_tokens": 0},
                        "output_tokens_details": {"reasoning_tokens": 0},
                    },
                }
            data = json.dumps(response).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    task = tmp_path / "generation_probe.py"
    task.write_text('''from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.model import GenerateConfig, get_model
from inspect_ai.solver import solver

@solver
def target_then_judge():
    async def solve(state, generate):
        await get_model().generate(
            "First target call",
            config=GenerateConfig(
                max_tokens=2048,
                extra_body={"max_tokens": 2048, "max_output_tokens": 2048, "service_tier": "default"},
            ),
        )
        await get_model().generate("Second target call", config=GenerateConfig(max_tokens=64))
        await get_model(role="judge").generate("Judge call", config=GenerateConfig(max_tokens=2048))
        await get_model(role="judge").generate(
            "Judge with a lower extra body limit",
            config=GenerateConfig(extra_body={"max_completion_tokens": 32}),
        )
        await get_model(role="judge").generate("Judge without override")
        state.completed = True
        return state
    return solve

@task
def generation_probe():
    return Task(dataset=[Sample(input="probe")], solver=target_then_judge())
''')
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_port}"
        projected = {"judge_url": f"{base}/judge/v1", "judge_api-key": "judge-test-key"}
        monkeypatch.setattr("_model_auth.read_model_auth_key", projected.get)
        monkeypatch.setattr(
            "_execution.resolve_model_credentials",
            lambda: SimpleNamespace(api_key="target-test-key"),
        )
        adapter_dir = Path(__file__).parents[1]
        config = JobSpec.model_validate_json((adapter_dir / "meta/job.json").read_text())
        config.benchmark_id = "inspect/custom"
        config.model.name = target
        config.model.url = f"{base}/target/v1"
        config.num_examples = 1
        config.parameters = {
            "sandbox": "none", "max_tokens": 1024,
            "preflight": "off", "timeout_s": 30,
            "model_args": {"responses_api": responses_api},
            "model_roles": {"judge": "openai/smoke-judge"},
        }
        env = build_env(config, "standard")
        for name in ("DATA", "CACHE", "CONFIG"):
            env[f"XDG_{name}_HOME"] = str(tmp_path / name.lower())
        log_dir = tmp_path / "logs"
        cmd = build_command(config, "standard", f"{task}@generation_probe", log_dir, None, env)
        cmd += ["--display", "none", "--max-retries", "0", "--timeout", "10"]
        log_file = run_inspect(cmd, env, log_dir)
        assert json.loads(log_file.read_text())["status"] == "success"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    # Inspect may also send a Responses capability probe, outside the task's calls.
    calls = [(path, key, body) for path, key, body in requests
             if any(text in json.dumps(body) for text in
                    ("First target call", "Second target call", "Judge call",
                     "Judge with a lower extra body limit", "Judge without override"))]
    target_path = "/target/v1/responses" if responses_api else "/target/v1/chat/completions"
    assert [(path, key, body["model"]) for path, key, body in calls] == [
        (target_path, "Bearer target-test-key", target),
        (target_path, "Bearer target-test-key", target),
        ("/judge/v1/chat/completions", "Bearer judge-test-key", "smoke-judge"),
        ("/judge/v1/chat/completions", "Bearer judge-test-key", "smoke-judge"),
        ("/judge/v1/chat/completions", "Bearer judge-test-key", "smoke-judge"),
    ]
    for (_, _, body), expected in zip(calls, [1024, 64, 1024, 32, 1024], strict=True):
        limits = [
            body[key] for key in ("max_output_tokens", "max_completion_tokens", "max_tokens")
            if key in body
        ]
        assert limits == [expected]
    assert calls[0][2]["service_tier"] == "default"
