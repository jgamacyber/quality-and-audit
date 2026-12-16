import pytest

from crossmap.utils.llm_cache import LLMCache, cache_key


def test_key_is_deterministic_and_sensitive():
    k1 = cache_key("m", "rev1", "p", {"temperature": 0})
    assert k1 == cache_key("m", "rev1", "p", {"temperature": 0})
    assert k1 != cache_key("m", "rev2", "p", {"temperature": 0})
    assert k1 != cache_key("m", "rev1", "p", {"temperature": 0.7})


def test_cache_hits_without_calling_model(tmp_path):
    calls = []

    def fake(prompt, params):
        calls.append(prompt)
        return "resp:" + prompt

    c = LLMCache(tmp_path, "org/model", "abc123def4567890")
    assert c.get_or_call("x", {}, fake) == "resp:x"
    reopened = LLMCache(tmp_path, "org/model", "abc123def4567890")
    assert reopened.get_or_call("x", {}, fake) == "resp:x"
    assert calls == ["x"] and len(reopened) == 1


def test_revision_required(tmp_path):
    with pytest.raises(ValueError):
        LLMCache(tmp_path, "org/model", "")
