"""Adversarial tests for immutable generation publication and activation."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from typer.testing import CliRunner

import emb.generation as generation_module
from emb.generation import (
    LazyEntries,
    open_generation,
    DuplicateEntryIdError,
    EmbeddingValidationError,
    EntryValidationError,
    ManifestDigestMismatchError,
    ManifestValidationError,
    PayloadDigestMismatchError,
    PointerMalformedError,
    PointerNotFoundError,
    RecipeMismatchError,
    UnsafeGenerationIdError,
    activate_generation,
    prune_generations,
    read_active_manifest,
    read_generation,
    validate_generation,
    write_generation,
)
from emb.schema import Entry
from emb.search import SearchEngine
from emb.cli import app


runner = CliRunner()


def _recipe(model: str = "test-model", dimension: int = 4, recipe_id: str = "text-v1"):
    return {
        "recipe_id": recipe_id,
        "model": model,
        "dimension": dimension,
        "backend": "test",
        "task_type": "retrieval_document",
        "normalization": "l2",
        "input_modality": "text",
        "caption_inclusion": False,
        "version": 1,
    }


def _entries(prefix: str = "a"):
    return [
        Entry(id=f"{prefix}-1", text=f"{prefix} first", source="notes"),
        Entry(id=f"{prefix}-2", text=f"{prefix} second", source="docs"),
    ]


def _vectors(rows: int = 2, dimension: int = 4):
    values = np.arange(1, rows * dimension + 1, dtype=np.float32).reshape(rows, dimension)
    return values / np.linalg.norm(values, axis=1, keepdims=True)


def _write(root, generation_id="g1", prefix="a", activate=True):
    return write_generation(
        root,
        _entries(prefix),
        _vectors(),
        generation_id=generation_id,
        lane="text",
        embedding_model="test-model",
        recipes=[_recipe()],
        source_manifest={"fingerprints": {"notes": "n1", "docs": "d1"}},
        generator={
            "app_git_commit": "app-sha",
            "emb_git_commit": "emb-sha",
            "generator_version": "test-v1",
        },
        activate=activate,
    )


def _rewrite_manifest(generation_path, mutate):
    path = generation_path / "generation.json"
    manifest = json.loads(path.read_text())
    mutate(manifest)
    path.write_text(json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n")


def _refresh_file_digest(generation_path, filename):
    def mutate(manifest):
        manifest["files"][filename]["sha256"] = hashlib.sha256(
            (generation_path / filename).read_bytes()
        ).hexdigest()

    _rewrite_manifest(generation_path, mutate)


def test_write_read_and_manifest_is_sole_authority(tmp_path):
    generation = _write(tmp_path)
    assert not (generation.path / "metadata.json").exists()
    entries, embeddings, manifest = read_generation(tmp_path)
    assert [entry.id for entry in entries] == ["a-1", "a-2"]
    assert embeddings.shape == (2, 4)
    assert manifest["recipe_id"] == "text-v1"
    assert manifest["sources"] == {
        "ids": ["docs", "notes"],
        "counts": {"docs": 1, "notes": 1},
        "fingerprints": {"notes": "n1", "docs": "d1"},
    }
    pointer = json.loads((tmp_path / "current.json").read_text())
    assert set(pointer) == {
        "schema_version",
        "generation_id",
        "generation_manifest_sha256",
    }


def test_ordered_digest_is_the_whole_list_json_digest():
    """Streamed, the digest must stay the one every existing manifest carries."""
    rows = [{"id": "a", "text": "é ünïcode", "metadata": {"z": 1, "a": [1, 2]}}, {"id": "b", "text": ""}, {"id": "c"}]
    for case in (rows, rows[:1], []):
        expected = hashlib.sha256(json.dumps(case, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        assert generation_module._ordered_digest(case) == expected


def test_vectors_are_stored_once(tmp_path):
    vectors = _vectors()
    entries = _entries()
    for entry, vector in zip(entries, vectors):
        entry.embedding = vector.tolist()  # as `emb embed` hands them over
    generation = write_generation(
        tmp_path,
        entries,
        vectors,
        generation_id="g1",
        lane="text",
        embedding_model="test-model",
        recipes=[_recipe()],
        generator={"app_git_commit": "app-sha", "emb_git_commit": "emb-sha", "generator_version": "test-v1"},
    )
    rows = [json.loads(line) for line in (generation.path / "entries.jsonl").read_text().splitlines()]
    assert all("embedding" not in row for row in rows)
    read_entries, embeddings, _ = read_generation(tmp_path)
    assert [entry.id for entry in read_entries] == ["a-1", "a-2"]
    np.testing.assert_allclose(embeddings, vectors)


def test_active_manifest_status_read_does_not_load_payloads(tmp_path):
    generation = _write(tmp_path)
    (generation.path / "embeddings.npy").unlink()

    manifest = read_active_manifest(tmp_path)

    assert manifest["generation_id"] == "g1"
    with pytest.raises(PayloadDigestMismatchError):
        read_generation(tmp_path)


def test_interrupted_build_never_changes_active_pointer(tmp_path, monkeypatch):
    _write(tmp_path, "g1", "old")
    old_pointer = (tmp_path / "current.json").read_bytes()
    real_replace = os.replace

    def interrupt_build(source, target):
        if str(source).endswith("g2.building"):
            raise OSError("simulated interruption before publication")
        return real_replace(source, target)

    monkeypatch.setattr("emb.generation.os.replace", interrupt_build)
    with pytest.raises(OSError, match="simulated interruption"):
        _write(tmp_path, "g2", "new")
    assert (tmp_path / "current.json").read_bytes() == old_pointer
    assert (tmp_path / "generations" / "g2.building").is_dir()
    assert [entry.id for entry in read_generation(tmp_path)[0]] == ["old-1", "old-2"]


def test_corrupt_manifest_has_typed_failure(tmp_path):
    generation = _write(tmp_path, activate=False)
    (generation.path / "generation.json").write_text("{not json")
    with pytest.raises(ManifestValidationError) as failure:
        validate_generation(generation.path)
    assert failure.value.reason_code == "MANIFEST_INVALID"


def test_pointer_manifest_digest_mismatch_is_typed(tmp_path):
    _write(tmp_path)
    pointer_path = tmp_path / "current.json"
    pointer = json.loads(pointer_path.read_text())
    pointer["generation_manifest_sha256"] = "0" * 64
    pointer_path.write_text(json.dumps(pointer))
    with pytest.raises(ManifestDigestMismatchError):
        read_generation(tmp_path)


def test_recipe_model_mismatch_is_typed(tmp_path):
    generation = _write(tmp_path, activate=False)
    _rewrite_manifest(
        generation.path,
        lambda manifest: manifest["recipes"][0].update(model="other-model"),
    )
    with pytest.raises(RecipeMismatchError):
        validate_generation(generation.path)


def test_mixed_recipe_requires_per_entry_recipe_ids(tmp_path):
    entries = _entries()
    recipes = [_recipe(recipe_id="text-v1"), _recipe(recipe_id="text-v2")]
    with pytest.raises(RecipeMismatchError, match="must name"):
        write_generation(
            tmp_path,
            entries,
            _vectors(),
            generation_id="mixed",
            lane="media",
            embedding_model="test-model",
            recipes=recipes,
            generator={
                "app_git_commit": "app",
                "emb_git_commit": "emb",
                "generator_version": "test-v1",
            },
        )


def test_duplicate_ids_are_rejected(tmp_path):
    entries = [Entry(id="same", text="first"), Entry(id="same", text="second")]
    with pytest.raises(DuplicateEntryIdError):
        write_generation(
            tmp_path,
            entries,
            _vectors(),
            generation_id="duplicate",
            lane="text",
            embedding_model="test-model",
            recipes=[_recipe()],
            generator={
                "app_git_commit": "app",
                "emb_git_commit": "emb",
                "generator_version": "test-v1",
            },
        )


def test_shape_mismatch_is_rejected(tmp_path):
    generation = _write(tmp_path, activate=False)
    _rewrite_manifest(
        generation.path,
        lambda manifest: manifest["embedding"].update(shape=[3, 4]),
    )
    with pytest.raises(EmbeddingValidationError, match="shape mismatch"):
        validate_generation(generation.path)


def test_count_mismatch_is_rejected(tmp_path):
    generation = _write(tmp_path, activate=False)
    _rewrite_manifest(
        generation.path,
        lambda manifest: manifest.update(entry_count=3),
    )
    with pytest.raises(EntryValidationError, match="entry count mismatch"):
        validate_generation(generation.path)


def test_dtype_mismatch_is_rejected(tmp_path):
    generation = _write(tmp_path, activate=False)
    _rewrite_manifest(
        generation.path,
        lambda manifest: manifest["embedding"].update(dtype="float64"),
    )
    with pytest.raises(EmbeddingValidationError, match="dtype mismatch"):
        validate_generation(generation.path)


def test_nonfinite_vectors_are_rejected_before_publication(tmp_path):
    vectors = _vectors()
    vectors[0, 0] = np.nan
    with pytest.raises(EmbeddingValidationError, match="NaN"):
        write_generation(
            tmp_path,
            _entries(),
            vectors,
            generation_id="nonfinite",
            lane="text",
            embedding_model="test-model",
            recipes=[_recipe()],
            generator={
                "app_git_commit": "app",
                "emb_git_commit": "emb",
                "generator_version": "test-v1",
            },
        )
    assert not (tmp_path / "current.json").exists()


def test_payload_digest_is_checked_before_use(tmp_path):
    generation = _write(tmp_path, activate=False)
    with (generation.path / "embeddings.npy").open("ab") as handle:
        handle.write(b"corruption")
    with pytest.raises(PayloadDigestMismatchError):
        validate_generation(generation.path)


def test_blank_jsonl_row_is_rejected(tmp_path):
    generation = _write(tmp_path, activate=False)
    entries_path = generation.path / "entries.jsonl"
    entries_path.write_bytes(entries_path.read_bytes().replace(b"\n", b"\n\n", 1))
    _refresh_file_digest(generation.path, "entries.jsonl")
    with pytest.raises(EntryValidationError, match="blank JSONL row"):
        validate_generation(generation.path)


def test_pointer_rollback_selects_previous_generation(tmp_path):
    _write(tmp_path, "g1", "old")
    _write(tmp_path, "g2", "new")
    assert [entry.id for entry in read_generation(tmp_path)[0]] == ["new-1", "new-2"]
    activate_generation(tmp_path, "g1")
    assert [entry.id for entry in read_generation(tmp_path)[0]] == ["old-1", "old-2"]


def test_prune_keeps_active_and_newest_inactive(tmp_path):
    for index in range(1, 6):
        _write(tmp_path, f"g{index}", f"p{index}")
    activate_generation(tmp_path, "g2")
    (tmp_path / "generations" / "g9.building").mkdir()
    (tmp_path / "generations" / "unknown").mkdir()

    assert prune_generations(tmp_path, keep_inactive=2) == ["g1", "g3"]
    remaining = sorted(path.name for path in (tmp_path / "generations").iterdir())
    assert remaining == ["g2", "g4", "g5", "g9.building", "unknown"]
    assert [entry.id for entry in read_generation(tmp_path)[0]] == ["p2-1", "p2-2"]
    assert prune_generations(tmp_path, keep_inactive=0) == ["g4", "g5"]


def test_prune_requires_valid_pointer(tmp_path):
    _write(tmp_path, "g1", activate=False)
    with pytest.raises(PointerNotFoundError):
        prune_generations(tmp_path, keep_inactive=0)
    assert (tmp_path / "generations" / "g1").is_dir()


@pytest.mark.parametrize("generation_id", ["../escape", "a/b", "g1.building", ".."])
def test_pointer_rejects_traversal_and_building_targets(tmp_path, generation_id):
    tmp_path.mkdir(exist_ok=True)
    (tmp_path / "current.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "generation_id": generation_id,
                "generation_manifest_sha256": "0" * 64,
            }
        )
    )
    with pytest.raises(UnsafeGenerationIdError):
        read_generation(tmp_path)


def test_pointer_rejects_stored_paths_and_extra_fields(tmp_path):
    (tmp_path / "current.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "generation_id": "g1",
                "generation_manifest_sha256": "0" * 64,
                "path": "/tmp/arbitrary",
            }
        )
    )
    with pytest.raises(PointerMalformedError):
        read_generation(tmp_path)


def test_concurrent_readers_observe_only_complete_generations(tmp_path):
    _write(tmp_path, "g1", "old")
    _write(tmp_path, "g2", "new", activate=False)

    def read_many(_):
        snapshots = []
        for _ in range(40):
            ids = tuple(entry.id for entry in read_generation(tmp_path)[0])
            snapshots.append(ids)
        return snapshots

    with ThreadPoolExecutor(max_workers=8) as pool:
        readers = [pool.submit(read_many, index) for index in range(8)]
        for _ in range(30):
            activate_generation(tmp_path, "g2")
            activate_generation(tmp_path, "g1")
        snapshots = [snapshot for reader in readers for snapshot in reader.result()]

    assert snapshots
    assert set(snapshots) <= {
        ("old-1", "old-2"),
        ("new-1", "new-2"),
    }


def test_search_engine_reads_active_generation(tmp_path):
    _write(tmp_path)
    engine = SearchEngine(tmp_path)
    assert [entry.id for entry in engine.entries] == ["a-1", "a-2"]
    assert engine.metadata["generation_id"] == "g1"


def test_info_reads_generation_manifest(tmp_path):
    _write(tmp_path)
    result = runner.invoke(app, ["info", str(tmp_path)])
    assert result.exit_code == 0
    assert "generation g1" in result.output
    assert "test-model" in result.output
    assert "notes: 1" in result.output


def test_search_open_reads_by_the_stamp_written_at_activation(tmp_path, monkeypatch):
    _write(tmp_path)
    assert [path.name for path in (tmp_path / "quick").iterdir()] == ["g1.npz"]

    def refuse(*args, **kwargs):
        raise AssertionError("a stamped generation was validated again")

    monkeypatch.setattr(generation_module, "validate_generation", refuse)
    monkeypatch.setattr(generation_module, "_sha256_file", refuse)
    entries, embeddings, manifest = open_generation(tmp_path)

    assert isinstance(entries, LazyEntries) and len(entries) == 2
    assert entries[1].id == "a-2" and entries[-2].id == "a-1"
    assert [entry.id for entry in entries[0:2]] == ["a-1", "a-2"]
    with pytest.raises(IndexError):
        entries[2]
    assert entries.source_mask({"docs"}).tolist() == [False, True]
    assert [entry.id for entry in entries.stream()] == ["a-1", "a-2"]
    assert [entry.id for entry in entries] == ["a-1", "a-2"]
    np.testing.assert_array_equal(embeddings, _vectors())
    assert manifest["generation_id"] == "g1"


@pytest.mark.parametrize("payload", ["entries.jsonl", "embeddings.npy"])
def test_payload_changed_after_a_stamped_read_fails_typed(tmp_path, payload):
    _write(tmp_path)
    open_generation(tmp_path)
    path = tmp_path / "generations" / "g1" / payload
    data = bytearray(path.read_bytes())
    data[-2] ^= 1  # the same size
    before = path.stat()
    path.write_bytes(bytes(data))
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 1_000_000_000))

    with pytest.raises(PayloadDigestMismatchError):
        open_generation(tmp_path)
    with pytest.raises(PayloadDigestMismatchError):
        SearchEngine(tmp_path)


def test_first_search_open_without_a_record_validates_and_writes_it(tmp_path, monkeypatch):
    _write(tmp_path)
    shutil.rmtree(tmp_path / "quick")
    calls = []
    real = generation_module.validate_generation
    monkeypatch.setattr(
        generation_module, "validate_generation",
        lambda *args, **kwargs: (calls.append(1), real(*args, **kwargs))[1],
    )

    entries, _, _ = open_generation(tmp_path)
    assert calls == [1] and isinstance(entries, LazyEntries)
    assert (tmp_path / "quick" / "g1.npz").exists()
    open_generation(tmp_path)
    assert calls == [1]

    monkeypatch.setenv("EMB_FULL_VALIDATION", "1")
    assert [entry.id for entry in open_generation(tmp_path)[0]] == ["a-1", "a-2"]
    assert calls == [1, 1]


def test_rows_stay_readable_after_their_generation_is_pruned(tmp_path):
    _write(tmp_path, "g1")
    entries, _, _ = open_generation(tmp_path)
    _write(tmp_path, "g2", prefix="b")
    assert prune_generations(tmp_path, keep_inactive=0) == ["g1"]
    assert not (tmp_path / "generations" / "g1").exists()
    assert entries[0].id == "a-1" and [entry.id for entry in entries.stream()] == ["a-1", "a-2"]


def test_damaged_record_falls_back_to_validation(tmp_path):
    _write(tmp_path)
    record = tmp_path / "quick" / "g1.npz"
    record.write_bytes(b"not an archive")

    entries, _, _ = open_generation(tmp_path)
    assert [entry.id for entry in entries] == ["a-1", "a-2"]
    with np.load(record, allow_pickle=False) as saved:
        assert saved["offsets"].tolist()[0] == 0


def test_activation_replaces_the_earlier_generations_record(tmp_path):
    _write(tmp_path, "g1")
    _write(tmp_path, "g2", prefix="b")
    assert [path.name for path in (tmp_path / "quick").iterdir()] == ["g2.npz"]
    assert [entry.id for entry in open_generation(tmp_path)[0]] == ["b-1", "b-2"]


def test_lane_that_cannot_keep_a_record_still_reads(tmp_path, monkeypatch):
    _write(tmp_path)
    shutil.rmtree(tmp_path / "quick")

    def refuse(*args, **kwargs):
        raise OSError("read-only file system")

    monkeypatch.setattr(generation_module.np, "savez", refuse)
    entries, _, _ = open_generation(tmp_path)
    assert [entry.id for entry in entries] == ["a-1", "a-2"]
    assert list((tmp_path / "quick").iterdir()) == []


def test_write_generation_validates_once_and_standalone_activate_still_validates(tmp_path, monkeypatch):
    """write_generation used to validate staging, then again inside activate_generation,
    and a third time on return (re-hashing 2.2 GB and parsing 505K rows 3x)."""
    calls = []
    real = generation_module.validate_generation
    monkeypatch.setattr(
        generation_module, "validate_generation",
        lambda *args, **kwargs: (calls.append(args[0].name), real(*args, **kwargs))[1],
    )
    gen = _write(tmp_path, "g1", activate=True)
    assert calls == ["g1.building"]
    assert gen.path == tmp_path / "generations" / "g1"
    assert (tmp_path / "quick" / "g1.npz").exists()

    # Standalone activate_generation must still validate independently.
    calls.clear()
    activate_generation(tmp_path, "g1")
    assert calls == ["g1"]
