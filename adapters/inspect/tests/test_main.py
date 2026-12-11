import logging
from unittest.mock import Mock

import pytest

from _execution import InspectCLIError
from main import main


@pytest.mark.parametrize(
    "error, expect_traceback",
    [
        (FileNotFoundError("Missing /meta/job.json"), False),
        (ValueError("Unknown benchmark"), False),
        (InspectCLIError("CLI output"), False),
        (RuntimeError("Unexpected failure"), True),
    ],
)
def test_job_failure_logging(error, expect_traceback, monkeypatch, caplog):
    monkeypatch.setattr("evalhub.adapter.configure_telemetry", lambda: None)
    monkeypatch.setattr("main.InspectAdapter", Mock(side_effect=error))

    with caplog.at_level(logging.INFO), pytest.raises(SystemExit) as exc:
        main()

    assert exc.value.code == 1
    if isinstance(error, InspectCLIError):
        assert "Inspect CLI execution failed." in caplog.text
        assert str(error) not in caplog.text
    else:
        assert str(error) in caplog.text
    assert ("Traceback (most recent call last)" in caplog.text) == expect_traceback
