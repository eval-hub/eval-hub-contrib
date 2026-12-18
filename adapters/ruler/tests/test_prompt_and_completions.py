"""Prompt fidelity (answer_prefix) and empty-completion accounting."""

import json
import logging
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from synthetic.constants import TASKS

import main


@pytest.fixture
def adapter():
    return main.RulerAdapter.__new__(main.RulerAdapter)


def write_dataset(tmp_path, samples):
    path = tmp_path / "validation.jsonl"
    path.write_text("".join(json.dumps(sample) + "\n" for sample in samples))
    return path


def response(content, finish_reason="stop"):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content),
                finish_reason=finish_reason,
            )
        ]
    )


def infer(adapter, dataset, pred_file, client):
    return adapter._run_api_inference(
        model_name="test-model",
        data_file=dataset,
        pred_file=pred_file,
        tokens_to_generate=32,
        batch_size=1,
        api_client=client,
        callbacks=MagicMock(),
        total_samples_hint=1,
    )


def sent_prompts(client):
    return [
        call.kwargs["messages"][0]["content"]
        for call in client.chat.completions.create.call_args_list
    ]


# --- answer_prefix ---------------------------------------------------------


@pytest.mark.parametrize("task", sorted(TASKS))
def test_answer_prefix_is_sent_for_every_task_family(adapter, tmp_path, task):
    """Official RULER sends input + answer_prefix; one sample per task family."""
    prefix = TASKS[task]["answer_prefix"]
    sample = {
        "index": 0,
        "input": f"Context and question for {task}.",
        "answer_prefix": prefix,
        "outputs": ["alpha"],
    }
    client = MagicMock()
    client.chat.completions.create.return_value = response("alpha")

    predictions = infer(
        adapter, write_dataset(tmp_path, [sample]), tmp_path / "p.jsonl", client
    )

    assert sent_prompts(client) == [sample["input"] + prefix]
    assert prefix  # the family really has a cue to send
    # The retained diagnostics record the prompt actually sent.
    assert predictions[0]["input"] == sample["input"] + prefix


def test_missing_answer_prefix_sends_input_unchanged(adapter, tmp_path):
    sample = {"index": 0, "input": "Question 0", "outputs": ["alpha"]}
    client = MagicMock()
    client.chat.completions.create.return_value = response("alpha")

    infer(adapter, write_dataset(tmp_path, [sample]), tmp_path / "p.jsonl", client)

    assert sent_prompts(client) == ["Question 0"]


def test_empty_answer_prefix_sends_input_unchanged(adapter, tmp_path):
    sample = {"index": 0, "input": "Question 0", "answer_prefix": "", "outputs": ["a"]}
    client = MagicMock()
    client.chat.completions.create.return_value = response("a")

    infer(adapter, write_dataset(tmp_path, [sample]), tmp_path / "p.jsonl", client)

    assert sent_prompts(client) == ["Question 0"]


# --- empty / truncated completions ------------------------------------------


def test_empty_and_truncated_completions_are_flagged_and_still_scored(
    adapter, tmp_path, caplog
):
    samples = [
        {"index": i, "input": f"Question {i}", "outputs": ["alpha"]} for i in range(5)
    ]
    client = MagicMock()
    client.chat.completions.create.side_effect = [
        response("alpha"),  # normal
        response(None, "length"),  # reasoning model: budget spent, content=None
        response("   ", "stop"),  # whitespace only
        response("alp", "length"),  # truncated but not empty
        response("", "stop"),  # empty string
    ]

    with caplog.at_level(logging.WARNING, logger=main.logger.name):
        predictions = infer(
            adapter, write_dataset(tmp_path, samples), tmp_path / "p.jsonl", client
        )

    # Nothing is dropped: empty answers stay in the sample count as misses.
    assert [p["pred"] for p in predictions] == ["alpha", "", "   ", "alp", ""]
    assert [p["empty_completion"] for p in predictions] == [False, True, True, False, True]
    assert [p["finish_reason"] for p in predictions] == [
        "stop", "length", "stop", "length", "stop",
    ]
    assert adapter._count_incomplete(predictions) == (3, 2)
    assert "3/5 empty completions" in caplog.text
    assert "2/5 stopped at the token limit" in caplog.text


def test_no_warning_when_every_completion_has_text(adapter, tmp_path, caplog):
    samples = [{"index": i, "input": f"Q{i}", "outputs": ["a"]} for i in range(3)]
    client = MagicMock()
    client.chat.completions.create.return_value = response("a")

    with caplog.at_level(logging.WARNING, logger=main.logger.name):
        predictions = infer(
            adapter, write_dataset(tmp_path, samples), tmp_path / "p.jsonl", client
        )

    assert adapter._count_incomplete(predictions) == (0, 0)
    assert "empty completions" not in caplog.text


def test_responses_without_finish_reason_are_tolerated(adapter, tmp_path):
    """Some OpenAI-compatible servers omit finish_reason."""
    no_reason = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="alpha"))]
    )
    client = MagicMock()
    client.chat.completions.create.return_value = no_reason
    sample = {"index": 0, "input": "Q", "outputs": ["alpha"]}

    predictions = infer(
        adapter, write_dataset(tmp_path, [sample]), tmp_path / "p.jsonl", client
    )

    assert predictions[0]["finish_reason"] is None
    assert adapter._count_incomplete(predictions) == (0, 0)


def test_count_incomplete_tolerates_predictions_without_the_new_fields(adapter):
    """Older prediction dicts (and existing fixtures) have no flags."""
    assert adapter._count_incomplete([{"pred": "x"}, {"pred": ""}]) == (0, 0)


# --- results ----------------------------------------------------------------


def test_counts_reach_context_and_task_result_metadata(adapter, monkeypatch):
    monkeypatch.setattr(adapter, "_load_task_config", lambda task: {"task": "niah"})
    monkeypatch.setattr(adapter, "_get_category", lambda task: "retrieval")

    def pred(text, finish_reason, empty):
        return {
            "index": 0,
            "input": "Q",
            "outputs": ["alpha"],
            "pred": text,
            "finish_reason": finish_reason,
            "empty_completion": empty,
        }

    raw = {
        "niah_single_1": {
            4096: [pred("alpha", "stop", False), pred("", "length", True)],
            8192: [pred("", "length", True), pred("", "stop", True)],
        }
    }

    results = {r.metric_name: r for r in adapter._evaluate_predictions(raw)}

    assert results["niah_single_1.ctx_4096.score"].metadata["empty_completions"] == 1
    assert results["niah_single_1.ctx_4096.score"].metadata["truncated_completions"] == 1
    assert results["niah_single_1.ctx_8192.score"].metadata["empty_completions"] == 2
    assert results["niah_single_1.ctx_8192.score"].metadata["truncated_completions"] == 1
    overall = results["niah_single_1.overall"].metadata
    assert overall["empty_completions"] == 3
    assert overall["truncated_completions"] == 2
    # Empty answers are still scored (as misses), so the sample count is unchanged.
    assert results["niah_single_1.overall"].num_samples == 4
