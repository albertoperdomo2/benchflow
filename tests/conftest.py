"""Keep local test runs independent of the operator's tracking configuration."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pytest


@pytest.fixture
def discovered_serving_endpoint(monkeypatch):
    """Run managed capture tests through the same endpoint discovery used by Tekton."""
    monkeypatch.setattr(
        "benchflow.toolbox.platform.resolve_target_url",
        lambda *_args, **_kwargs: ("http://serving.test", "/v1/models"),
    )


def pytest_configure(config):
    # MLflow initializes background workers during test collection. Set its
    # defaults before importing test modules or starting a native subprocess.
    store = TemporaryDirectory(prefix="benchflow-test-tracking-")
    environment = pytest.MonkeyPatch()
    config.add_cleanup(store.cleanup)
    config.add_cleanup(environment.undo)
    for name in (
        "MLFLOW_WORKSPACE",
        "MLFLOW_WORKSPACE_STORE_URI",
        "MLFLOW_REGISTRY_URI",
        "MLFLOW_TRACKING_TOKEN",
        "MLFLOW_TRACKING_USERNAME",
        "MLFLOW_TRACKING_PASSWORD",
        "MLFLOW_TRACKING_INSECURE_TLS",
    ):
        environment.delenv(name, raising=False)
    environment.setenv(
        "MLFLOW_TRACKING_URI", f"sqlite:///{Path(store.name) / 'tracking.db'}"
    )
    environment.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
