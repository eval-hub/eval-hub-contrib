"""Network-free contract check against the installed, pinned native MTEB API."""

import json
from types import SimpleNamespace

import pytest

import mteb_runner


@pytest.mark.local
def test_native_classification_prediction_hook_and_staged_features(tmp_path):
    """Exercise real classification/scoring with a deterministic in-memory encoder."""
    import mteb
    import numpy as np
    from datasets import ClassLabel, Dataset, DatasetDict

    class Encoder:
        mteb_model_meta = SimpleNamespace(name="contract-encoder", revision="local")

        def similarity(self, left, right):
            return left @ right.T

        def similarity_pairwise(self, left, right):
            return np.sum(left * right, axis=1)

        def encode(self, inputs, **kwargs):
            return np.asarray([[float(text.split('-')[0]), 1.] for batch in inputs for text in batch["text"]])

    task = mteb.get_tasks(tasks=["EmotionClassification"])[0]
    experiments = task.n_experiments
    training = Dataset.from_dict({"text": [f"{i % 2}-{i}" for i in range(80)], "label": [i % 2 for i in range(80)]}).cast_column("label", ClassLabel(names=["sadness", "joy"]))
    native_test = training.select(range(30))
    task.dataset = DatasetDict(train=training, test=native_test)
    task.data_loaded = True
    # Keep native loading local while exercising the real evaluate and save-predictions methods.
    task.load_data = lambda **kwargs: None
    (tmp_path / "test.jsonl").write_text(''.join(json.dumps({"sample_id": str(i), "text": f"{i % 2}-{i}", "label": (i // 3) % 2})+'\n' for i in range(30)))
    mteb_runner._install_staged_data(task, tmp_path)
    for _ in range(2):
        task.load_data()
        assert task.dataset["test"].features["label"].names == ["sadness", "joy"]
    assert task.dataset["train"] is training
    rows = mteb_runner._install_prediction_capture(task, tmp_path)
    scores = task.evaluate(Encoder(), encode_kwargs={"batch_size": 8}, prediction_folder=tmp_path)["default"]
    assert len(rows) == 30
    assert sum(row["prediction"] for row in rows) / len(rows) == pytest.approx(scores["accuracy"])
    reference = json.loads((tmp_path / "sample_references.json").read_text())
    assert len(reference["predictions"]) == experiments
    assert all(len(run) == 30 for run in reference["predictions"])
    assert list(task.dataset["test"]["sample_id"]) == [str(i) for i in range(30)]
