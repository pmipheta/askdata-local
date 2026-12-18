from __future__ import annotations

import pytest

from askdata.config import Settings
from askdata.store import SAMPLE_CSV_PATH, DatasetStore


@pytest.fixture
def settings(tmp_path):
    return Settings(
        data_dir=tmp_path / "datasets",
        max_upload_mb=1,
        query_timeout_ms=1200,
        max_result_rows=50,
        llm_timeout_s=5.0,
    )


@pytest.fixture
def store(settings):
    return DatasetStore(settings)


@pytest.fixture
def sample_dataset(store):
    return store.create_sample(SAMPLE_CSV_PATH)
