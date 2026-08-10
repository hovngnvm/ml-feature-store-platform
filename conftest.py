import sys
from pathlib import Path
from unittest.mock import MagicMock
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture
def mock_redis():
    """Mock Redis client for tests."""
    client = MagicMock()
    client.ping.return_value = True
    return client


@pytest.fixture
def mock_minio():
    """Mock MinIO client for tests."""
    client = MagicMock()
    client.bucket_exists.return_value = True
    return client
