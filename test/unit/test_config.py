import pytest

from app.config import Settings


@pytest.mark.unit
def test_openai_defaults_unchanged_without_prefix(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    s = Settings(_env_file=None, llm_api_key="sk-test-openai-key")
    assert s.llm_base_url == "https://api.openai.com/v1"
    assert s.llm_model == "gpt-4o-mini"


@pytest.mark.unit
def test_groq_prefix_auto_configures_base_url_and_model(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    s = Settings(
        _env_file=None,
        llm_api_key="gsk_test_groq_key",
        llm_base_url="",
        llm_model="",
    )
    assert s.llm_base_url == "https://api.groq.com/openai/v1"
    assert s.llm_model == "openai/gpt-oss-20b"


@pytest.mark.unit
def test_explicit_groq_model_override_preserved(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    s = Settings(
        _env_file=None,
        llm_api_key="gsk_test_groq_key",
        llm_model="openai/gpt-oss-120b",
    )
    assert s.llm_base_url == "https://api.groq.com/openai/v1"
    assert s.llm_model == "openai/gpt-oss-120b"
