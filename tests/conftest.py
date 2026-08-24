from __future__ import annotations

import json

import pytest

from tests.helpers import load_golden_dataset


@pytest.fixture(scope="session")
def golden_dataset():
    return load_golden_dataset()


def pytest_sessionfinish(session, exitstatus):
    """Save a small CI-readable baseline summary for every test run."""
    result_dir = session.config.rootpath / "tests" / "results"
    result_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "exitstatus": exitstatus,
        "passed": session.testscollected - session.testsfailed,
        "failed": session.testsfailed,
        "collected": session.testscollected,
    }
    (result_dir / "latest_summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
