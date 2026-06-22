import pytest

from langchain_core.utils._merge import merge_dicts


@pytest.mark.parametrize(
    "key",
    [
        "model_name",
        "finish_reason",
        "native_finish_reason",
        "object",
        "system_fingerprint",
        "format",
    ],
)
def test_merge_dicts_dedupes_identical_metadata_strings(key: str) -> None:
    """Identical string metadata values across chunks should not self-concatenate.

    Regression test for https://github.com/langchain-ai/langchain/issues/38366
    """
    left = {key: "stop"}
    right = {key: "stop"}
    merged = merge_dicts(left, right)
    assert merged[key] == "stop"


def test_merge_dicts_still_concatenates_differing_metadata_strings() -> None:
    """Genuinely different values for these keys keep the prior concat behavior."""
    left = {"model_name": "model-a"}
    right = {"model_name": "model-b"}
    merged = merge_dicts(left, right)
    assert merged["model_name"] == "model-amodel-b"


def test_merge_dicts_still_concatenates_unrelated_string_fields() -> None:
    """Non-metadata strings (e.g. streamed content) must keep concatenating."""
    left = {"content": "Hello"}
    right = {"content": " world"}
    merged = merge_dicts(left, right)
    assert merged["content"] == "Hello world"
