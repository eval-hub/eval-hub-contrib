"""Tests for sample limiting and batch-size forwarding in the MTEB runner."""

import json
import sys
from types import SimpleNamespace
from pathlib import Path

import pytest

import mteb_runner


class Dataset:
    """Small stand-in for a Hugging Face Dataset used by unit tests."""

    def __init__(self, rows):
        self.rows = rows
        self.column_names = list(rows[0]) if rows else []
        self.features = {name: SimpleNamespace(dtype="int64" if type(rows[0][name]) is int else "string") for name in self.column_names}

    @classmethod
    def from_dict(cls, columns):
        row_count = len(next(iter(columns.values()), []))
        return cls(
            [
                {column: values[index] for column, values in columns.items()}
                for index in range(row_count)
            ]
        )

    def select(self, indices):
        return Dataset([self.rows[index] for index in indices])

    def __getitem__(self, key):
        if isinstance(key, int):
            return self.rows[key]
        return [row[key] for row in self.rows]

    def cast_column(self, column, feature):
        self.features[column] = feature
        return self

    def unique(self, column):
        return list(set(self[column]))

    def __len__(self):
        return len(self.rows)


class DatasetDict(dict):
    """Mapping stand-in for the Hugging Face DatasetDict."""


class FakeTask:
    def __init__(self, dataset, name="FakeTask", eval_splits=None, task_type=None):
        self.dataset = dataset
        self.metadata = SimpleNamespace(
            name=name,
            eval_splits=eval_splits or ["test"],
            type=task_type,
        )
        self._source_dataset = dataset
        self.loaded = False

    def load_data(self):
        if not self.loaded:
            self.dataset = self._source_dataset
        self.loaded = True

    def unload_data(self):
        self.dataset = None
        self.loaded = False


def test_limit_task_caps_evaluation_split_and_preserves_training_data():
    task = FakeTask(
        DatasetDict(
            {
                "train": Dataset.from_dict({"text": ["train-1", "train-2"]}),
                "test": Dataset.from_dict({"text": ["test-1", "test-2", "test-3"]}),
            }
        )
    )

    count = mteb_runner._limit_task(task, 2)

    assert count == 2
    assert len(task.dataset["train"]) == 2
    assert len(task.dataset["test"]) == 2


def test_limit_task_supports_subset_then_split_dataset_layout():
    task = FakeTask(
        {
            "subset-a": DatasetDict(
                {"test": Dataset.from_dict({"text": ["a", "b", "c"]})}
            )
        },
        name="NestedTask",
    )

    count = mteb_runner._limit_task(task, 2)

    assert count == 2
    assert len(task.dataset["subset-a"]["test"]) == 2


def test_limit_task_errors_when_metadata_evaluation_split_is_missing():
    task = FakeTask(
        {
            "complete-subset": DatasetDict(
                {"test": Dataset.from_dict({"text": ["a", "b"]})}
            ),
            "missing-subset": DatasetDict(
                {"validation": Dataset.from_dict({"text": ["c"]})}
            ),
        },
        name="MissingSplitTask",
        eval_splits=["test"],
    )

    with pytest.raises(ValueError, match="MissingSplitTask.*validation"):
        mteb_runner._limit_task(task, 1)


def test_limit_retrieval_task_keeps_corpus_and_matching_relevance_data():
    corpus = Dataset.from_dict({"id": ["d1", "d2", "d3"], "text": ["a", "b", "c"]})
    queries = Dataset.from_dict(
        {"id": ["q1", "q2", "q3"], "text": ["one", "two", "three"]}
    )
    task = FakeTask(
        {
            "default": {
                "test": {
                    "corpus": corpus,
                    "queries": queries,
                    "relevant_docs": {
                        "q1": {"d1": 1},
                        "q2": {"d2": 1},
                        "q3": {"d3": 1},
                    },
                    "top_ranked": {"q1": ["d1"], "q2": ["d2"], "q3": ["d3"]},
                }
            }
        },
        name="FakeRetrieval",
    )

    count = mteb_runner._limit_task(task, 1)
    split = task.dataset["default"]["test"]

    assert count == 1
    assert len(split["queries"]) == 1
    assert split["queries"][0]["id"] == "q1"
    assert split["relevant_docs"] == {"q1": {"d1": 1}}
    assert split["top_ranked"] == {"q1": ["d1"]}
    assert len(split["corpus"]) == 3


def test_limit_retrieval_task_samples_only_queries_with_qrels():
    queries = Dataset.from_dict(
        {"id": ["unjudged", "q1", "q2"], "text": ["x", "one", "two"]}
    )
    task = FakeTask(
        {
            "default": {
                "test": {
                    "corpus": Dataset.from_dict({"id": ["d1"], "text": ["doc"]}),
                    "queries": queries,
                    "relevant_docs": {"q1": {"d1": 1}, "q2": {"d1": 1}},
                }
            }
        },
        name="PartialQrelsRetrieval",
    )

    count = mteb_runner._limit_task(task, 1)
    split = task.dataset["default"]["test"]

    assert count == 1
    assert split["queries"][0]["id"] == "q1"
    assert set(split["relevant_docs"]) == {"q1"}


def test_limit_task_reports_unsupported_data_structure():
    task = FakeTask({"test": ["not", "a", "dataset"]}, name="UnsupportedTask")

    with pytest.raises(ValueError, match="UnsupportedTask.*unsupported data structure"):
        mteb_runner._limit_task(task, 1)


def test_sts_task_rejects_one_example_with_actionable_error():
    task = FakeTask(
        DatasetDict({"test": Dataset.from_dict({"text": ["one", "two"]})}),
        name="STSBenchmark",
        task_type="STS",
    )

    with pytest.raises(
        ValueError,
        match="STSBenchmark.*requires num_examples >= 2.*correlation metrics",
    ):
        mteb_runner._limit_task(task, 1)

    assert not task.loaded


def test_run_forwards_batch_size_and_writes_effective_sampling_metadata(
    tmp_path, monkeypatch
):
    tasks = [
        FakeTask(
            DatasetDict(
                {
                    "test": Dataset.from_dict({"text": ["one", "two", "three"]}),
                }
            )
        ),
        FakeTask(
            DatasetDict({"test": Dataset.from_dict({"text": ["four", "five"]})}),
            name="SecondTask",
        ),
    ]
    evaluate_kwargs = {}

    def evaluate(_model, received_tasks, **_kwargs):
        evaluate_kwargs.update(_kwargs)
        for current_task in received_tasks:
            assert all(not task.loaded for task in tasks)
            current_task.load_data()
            assert current_task.loaded
            assert all(not task.loaded for task in tasks if task is not current_task)
            current_task.unload_data()

    model_kwargs = {}

    def get_model(*_args, **kwargs):
        model_kwargs.update(kwargs)
        return object()

    fake_mteb = SimpleNamespace(
        get_tasks=lambda **kwargs: tasks,
        get_model=get_model,
        ResultCache=lambda **kwargs: object(),
        evaluate=evaluate,
    )
    monkeypatch.setitem(sys.modules, "mteb", fake_mteb)

    output_dir = tmp_path / "results"
    output_dir.mkdir()
    config_path = tmp_path / "runner.json"
    config_path.write_text(
        json.dumps(
            {
                "model_name": "test-model",
                "tasks": ["FakeTask"],
                "num_examples": 2,
                "batch_size": 7,
                "device": "cuda:0",
                "output_dir": str(output_dir),
                "verbosity": 0,
            }
        ),
        encoding="utf-8",
    )

    mteb_runner.run(config_path)

    assert evaluate_kwargs["encode_kwargs"] == {"batch_size": 7}
    assert model_kwargs["device"] == "cuda:0"
    sampling_info = json.loads(
        (output_dir / "evalhub_sampling_info.json").read_text(encoding="utf-8")
    )
    assert sampling_info == {
        "num_examples_by_task": {"FakeTask": 2, "SecondTask": 2},
        "total_examples_evaluated": 4,
        "num_tasks_evaluated": 2,
    }
    assert all(not task.loaded for task in tasks)


class ClassificationTask(FakeTask):
    """Model the pinned native prediction callback without downloads."""
    def __init__(self):
        super().__init__({
            "train": Dataset.from_dict({"text": ["train a", "train b"], "label": [0, 1]}),
            "test": Dataset.from_dict({"sample_id": ["a", "b"], "text": ["test a", "test b"], "label": [0, 1]}),
        }, name="EmotionClassification", task_type="Classification")
        self.hf_subsets = ["default"]
        self.input_column_name = "text"
        self.label_column_name = "label"
        self.n_experiments = 2
        self.is_cross_validation = False

    def _save_task_predictions(self, predictions, model, folder, **kwargs):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "EmotionClassification_predictions.json").write_text(json.dumps(predictions))


def test_staged_data_replaces_only_test_split_on_each_load(tmp_path, monkeypatch):
    class StagedDataset(Dataset):
        @classmethod
        def from_list(cls, rows):
            return cls(rows)
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(Dataset=StagedDataset, ClassLabel=type("ClassLabel", (), {})))
    task = ClassificationTask()
    training = task.dataset["train"]
    rows = [{"sample_id": "staged", "text": "staged evaluation", "label": 1}]
    (tmp_path / "test.jsonl").write_text(json.dumps(rows[0]) + "\n")
    mteb_runner._install_staged_data(task, tmp_path)
    for _ in range(2):
        task.load_data()
        assert task.dataset["train"] is training
        assert task.dataset["test"].rows == rows
        task.unload_data()


@pytest.mark.parametrize("records", [[], [{"text": "missing ID", "label": 0}], [
    {"sample_id": "same", "text": "one", "label": 0}, {"sample_id": "same", "text": "two", "label": 1}
]])
def test_invalid_staged_data_does_not_fall_back(tmp_path, monkeypatch, records):
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(Dataset=Dataset, ClassLabel=type("ClassLabel", (), {})))
    (tmp_path / "test.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))
    with pytest.raises(ValueError, match="staged MTEB|Staged MTEB"):
        mteb_runner._install_staged_data(ClassificationTask(), tmp_path)


def test_prediction_capture_preserves_experiments_and_native_files(tmp_path):
    task = ClassificationTask()
    rows = mteb_runner._install_prediction_capture(task, tmp_path)
    task._save_task_predictions([[0, 0], [1, 1]], object(), tmp_path / "native_predictions", hf_subset="default", hf_split="test")
    assert rows == [{"sample_id": "a", "prediction": 0.5}, {"sample_id": "b", "prediction": 0.5}]
    reference = json.loads((tmp_path / "sample_references.json").read_text())
    assert reference["labels"] == [0, 1] and reference["predictions"] == [[0, 0], [1, 1]]
    assert (tmp_path / "native_predictions/EmotionClassification_predictions.json").exists()
    assert "text" not in reference


@pytest.mark.parametrize("predictions", [[[0, 1]], [[0], [1]], [[float("nan"), 1], [0, 1]]])
def test_prediction_capture_rejects_invalid_native_runs(tmp_path, predictions):
    task = ClassificationTask()
    rows = mteb_runner._install_prediction_capture(task, tmp_path)
    with pytest.raises(ValueError, match="Native|Invalid native"):
        task._save_task_predictions(predictions, object(), tmp_path / "native_predictions")
    assert rows == []


def test_sample_runner_enables_native_prediction_folder(tmp_path, monkeypatch):
    task = ClassificationTask()
    def evaluate(model, tasks, **kwargs):
        task.load_data()
        task._save_task_predictions([[0, 0], [1, 1]], model, kwargs["prediction_folder"], hf_split="test", hf_subset="default")
        task.unload_data()
    monkeypatch.setitem(sys.modules, "mteb", SimpleNamespace(
        get_tasks=lambda **kwargs: [task], get_model=lambda *a, **k: object(),
        ResultCache=lambda **kwargs: object(), evaluate=evaluate,
    ))
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"model_name": "test-model", "tasks": ["EmotionClassification"],
                                "batch_size": 2, "save_sample_results": True, "output_dir": str(tmp_path)}))
    mteb_runner.run(path)
    info = json.loads((tmp_path / "evalhub_sampling_info.json").read_text())
    assert info["sample_count"] == 2 and info["sample_mean"] == 0.5
    assert info["sample_metric"] == "EmotionClassification.test.accuracy"
    manifest = json.loads((tmp_path / "evalhub_samples/manifest.json").read_text())
    assert manifest["primary_score"]["metric"] == info["sample_metric"]


@pytest.mark.parametrize("label", ["sadness", True, -1, 2])
def test_staged_classlabel_rejects_invalid_encoding(tmp_path, monkeypatch, label):
    class ClassLabel:
        names = ["sadness", "joy"]
        num_classes = 2
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(ClassLabel=ClassLabel))
    task = ClassificationTask()
    task.dataset["test"].features["label"] = ClassLabel()
    with pytest.raises(ValueError, match="integer class IDs.*sadness.*joy"):
        mteb_runner._validate_staged_labels(task, task.dataset, "test", [{"label": label}])


def test_staged_native_label_features_and_domain(monkeypatch):
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(ClassLabel=type("ClassLabel", (), {})))
    task = ClassificationTask()
    mteb_runner._validate_staged_labels(task, task.dataset, "test", [{"label": 1}])
    for label in ["1", True, 4, 1.0]:
        with pytest.raises(ValueError, match="native int64 labels"):
            mteb_runner._validate_staged_labels(task, task.dataset, "test", [{"label": label}])
    task.dataset["test"].features["label"] = object()
    with pytest.raises(ValueError, match="Cannot establish native.*encoding"):
        mteb_runner._validate_staged_labels(task, task.dataset, "test", [{"label": 1}])


@pytest.mark.parametrize("layout", ["nested", "empty", "ambiguous", "unreadable"])
def test_staged_file_discovery_fails_closed(tmp_path, monkeypatch, layout):
    class StagedDataset(Dataset):
        @classmethod
        def from_list(cls, rows):
            return cls(rows)
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(Dataset=StagedDataset, ClassLabel=type("ClassLabel", (), {})))
    folder = tmp_path / "safety"
    folder.mkdir()
    source = folder / "test.jsonl"
    if layout != "empty":
        source.write_text('{"sample_id":"staged","text":"example","label":1}\n')
    if layout == "ambiguous":
        (tmp_path / "test.jsonl").write_text(source.read_text())
    if layout == "unreadable":
        original = Path.read_text
        def read(path, *args, **kwargs):
            if path == source:
                raise PermissionError(13, "Permission denied")
            return original(path, *args, **kwargs)
        monkeypatch.setattr(Path, "read_text", read)
    task = ClassificationTask()
    if layout == "nested":
        training = task.dataset["train"]
        mteb_runner._install_staged_data(task, tmp_path)
        task.load_data()
        assert task.dataset["test"]["sample_id"] == ["staged"]
        assert task.dataset["train"] is training
    else:
        with pytest.raises(ValueError, match="exactly one test.jsonl|Cannot read staged"):
            mteb_runner._install_staged_data(task, tmp_path)


@pytest.mark.parametrize(("attribute", "value", "message"), [
    ("type", "STS", "got STS"),
    ("is_cross_validation", True, "cross-validation"),
    ("eval_splits", ["test", "validation"], "one evaluation split"),
    ("hf_subsets", ["a", "b"], "one subset"),
    ("input_column_name", ["text", "other"], "one text input column"),
])
def test_classification_mode_reports_specific_rejection(attribute, value, message):
    task = ClassificationTask()
    setattr(task.metadata if attribute in {"type", "eval_splits"} else task, attribute, value)
    with pytest.raises(ValueError, match=message):
        mteb_runner._classification_task(task)
