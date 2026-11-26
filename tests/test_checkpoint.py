import pytest

from targeted_mutation_python.checkpoint import Checkpoint


def test_checkpoint_torn_tail_recovery_and_identity(tmp_path):
    path = tmp_path / "state.jsonl"
    with Checkpoint(path, "abc") as journal:
        journal.store("one", {"status": "killed"})
    with path.open("ab") as handle:
        handle.write(b'{"id": "incomplete')
    with Checkpoint(path, "abc") as journal:
        assert journal.records == {"one": {"status": "killed"}}
        journal.store("two", {"status": "input-gap"})
    with Checkpoint(path, "abc") as journal:
        assert set(journal.records) == {"one", "two"}
    with pytest.raises(ValueError, match="identity"):
        with Checkpoint(path, "different"):
            pass


def test_checkpoint_locked_and_corrupt_not_reused(tmp_path):
    path = tmp_path / "state.jsonl"
    with Checkpoint(path, "abc"):
        with pytest.raises(ValueError, match="locked"):
            with Checkpoint(path, "abc"):
                pass
    with path.open("ab") as handle:
        handle.write(b"garbage\n")
    with pytest.raises(ValueError, match="corrupt"):
        with Checkpoint(path, "abc"):
            pass
