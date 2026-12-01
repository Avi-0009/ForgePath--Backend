"""Offline lock semantics; the package also tests separate OS processes."""
import pytest
from app.services.storage_ownership import api_storage_ownership, storage_owner, StorageOwnershipError


def test_second_owner_rejected_and_lock_released(tmp_path):
    with storage_owner(tmp_path):
        with pytest.raises(StorageOwnershipError):
            with storage_owner(tmp_path):
                pytest.fail("Two owners of the same directory")
    with storage_owner(tmp_path):
        assert (tmp_path / ".forgepath-api.lock").is_file()


def test_failed_second_lock_releases_first(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    with storage_owner(b):
        with pytest.raises(StorageOwnershipError):
            with api_storage_ownership(a, b):
                pytest.fail("Two owners of b")
        with storage_owner(a):
            pass


def test_aliases_deduplicated(tmp_path):
    with api_storage_ownership(tmp_path, tmp_path / "."):
        pass
