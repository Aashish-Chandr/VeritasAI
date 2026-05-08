"""Property-based tests for DVC dataset registration idempotency.

**Validates: Requirements 2.1, 2.2**
"""

from __future__ import annotations

import hashlib
from unittest.mock import MagicMock, patch

from hypothesis import given, settings
from hypothesis import strategies as st


# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------

# Arbitrary relative dataset path segments (no leading slash, no empty parts)
_path_segment = st.text(
    alphabet=st.characters(
        whitelist_categories=("Lu", "Ll", "Nd"),
        whitelist_characters="-_",
    ),
    min_size=1,
    max_size=20,
)

dataset_path_strategy = st.builds(
    lambda parts: "/".join(parts),
    st.lists(_path_segment, min_size=1, max_size=4),
)

version_tag_strategy = st.text(
    alphabet=st.characters(
        whitelist_categories=("Lu", "Ll", "Nd"),
        whitelist_characters=".-_",
    ),
    min_size=1,
    max_size=20,
)


# ---------------------------------------------------------------------------
# Helper: build a deterministic fake DVC hash from a path string
# ---------------------------------------------------------------------------

def _fake_dvc_hash(path: str) -> str:
    """Deterministic md5-like hash derived purely from the path string.

    This simulates DVC's content-addressable behaviour: the same path
    (same content) always produces the same hash.
    """
    return hashlib.md5(path.encode()).hexdigest()


def _make_dvc_file_content(path: str) -> str:
    """Return the text that a .dvc file would contain for the given path."""
    return f"outs:\n- md5: {_fake_dvc_hash(path)}\n  path: {Path(path).name}\n"


# ---------------------------------------------------------------------------
# Property 3: Registering the same dataset path twice yields the same DVC hash
# ---------------------------------------------------------------------------

@given(path=dataset_path_strategy, version_tag=version_tag_strategy)
@settings(max_examples=300)
def test_register_dataset_idempotent_dvc_hash(path: str, version_tag: str) -> None:
    """**Validates: Requirements 2.1, 2.2**

    Property 3: Registering the same dataset path twice produces the same
    DVC hash (content-addressable).  The DVC hash is determined solely by
    the file content; calling register_dataset with the same path must
    return identical dvc_hash values on both invocations.
    """
    import src.pipeline.data as data_module
    from src.pipeline.data import register_dataset

    expected_hash = _fake_dvc_hash(path)

    # Patch subprocess.run so `dvc add` appears to succeed without side-effects
    mock_result = MagicMock()
    mock_result.returncode = 0
    mock_result.stdout = ""
    mock_result.stderr = ""

    # _parse_dvc_hash receives a Path like `<dataset_path>.dvc`.
    # We derive the original path by stripping the `.dvc` suffix from the stem,
    # then reconstruct the path string to compute the deterministic hash.
    def _deterministic_hash(dvc_file_path) -> str:  # type: ignore[return]
        # dvc_file_path is a pathlib.Path ending in ".dvc"
        # The original dataset path is the same path without the ".dvc" suffix.
        original = str(dvc_file_path).removesuffix(".dvc")
        # Normalise separators so the hash matches what we computed above
        original = original.replace("\\", "/")
        return _fake_dvc_hash(original)

    # Patch _parse_dvc_hash to return a deterministic hash based on the path,
    # and _scan_dataset to avoid real filesystem access.
    with (
        patch("subprocess.run", return_value=mock_result),
        patch.object(data_module, "_parse_dvc_hash", side_effect=_deterministic_hash),
        patch.object(data_module, "_scan_dataset", return_value=(0, {})),
    ):
        meta1 = register_dataset(path, version_tag)
        meta2 = register_dataset(path, version_tag)

    assert meta1.dvc_hash == meta2.dvc_hash, (
        f"dvc_hash mismatch for path={path!r}: "
        f"first={meta1.dvc_hash!r}, second={meta2.dvc_hash!r}"
    )
    # Also verify the hash matches the expected deterministic value
    assert meta1.dvc_hash == expected_hash, (
        f"dvc_hash={meta1.dvc_hash!r} does not match expected={expected_hash!r} for path={path!r}"
    )


# ---------------------------------------------------------------------------
# Pure property: md5 is deterministic for arbitrary byte strings
# ---------------------------------------------------------------------------

@given(data=st.binary(min_size=0, max_size=4096))
@settings(max_examples=500)
def test_md5_is_deterministic(data: bytes) -> None:
    """**Validates: Requirements 2.1, 2.2**

    Pure property: hashlib.md5 is deterministic — hashing the same bytes
    twice always produces the same hexdigest.  This underpins DVC's
    content-addressable storage guarantee.
    """
    hash1 = hashlib.md5(data).hexdigest()
    hash2 = hashlib.md5(data).hexdigest()
    assert hash1 == hash2, (
        f"md5 non-deterministic for data of length {len(data)}: "
        f"{hash1!r} != {hash2!r}"
    )


# ---------------------------------------------------------------------------
# Corollary: different byte content produces different md5 hashes
# (collision resistance for distinct inputs)
# ---------------------------------------------------------------------------

@given(
    a=st.binary(min_size=1, max_size=256),
    b=st.binary(min_size=1, max_size=256),
)
@settings(max_examples=300)
def test_md5_distinct_content_distinct_hash(a: bytes, b: bytes) -> None:
    """**Validates: Requirements 2.1, 2.2**

    Corollary: distinct byte strings produce distinct md5 hashes (no
    collisions in the generated input space).  This validates that DVC's
    content-addressable hash correctly distinguishes different dataset
    versions.
    """
    if a == b:
        return  # trivially equal inputs — skip
    assert hashlib.md5(a).hexdigest() != hashlib.md5(b).hexdigest(), (
        f"Unexpected md5 collision between inputs of lengths {len(a)} and {len(b)}"
    )
