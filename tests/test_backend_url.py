"""Tests de llmUrl por llamada, transfer-execute y clave de Cartesia por negocio."""

import asyncio
from types import SimpleNamespace

import httpx
import pytest

from pipeline.config import BotConfig, resolve_llm_url
from pipeline.release import _transfer_execute_url
from pipeline.tts import load_tenant_voice, voice_config_url

VELOXIAM = "https://api.veloxiam.com/api/v1/agent-voice/llm-response"
OTHER = "https://api.blazestate.com/api/v1/voice/llm-response"


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("LLM_RESPONSE_URL", VELOXIAM)
    monkeypatch.delenv("LLM_URL_ALLOWED_PREFIXES", raising=False)
    monkeypatch.delenv("TRANSFER_EXECUTE_URL", raising=False)


# --- resolve_llm_url ------------------------------------------------------- #
def test_llm_url_missing_or_invalid_uses_default():
    assert resolve_llm_url(None) == VELOXIAM
    assert resolve_llm_url("") == VELOXIAM
    assert resolve_llm_url("ftp://x/llm-response") == VELOXIAM


def test_llm_url_accepted_without_allowlist():
    assert resolve_llm_url(OTHER) == OTHER


def test_llm_url_allowlist(monkeypatch):
    monkeypatch.setenv("LLM_URL_ALLOWED_PREFIXES", "https://api.veloxiam.com/, https://api.blazestate.com/")
    assert resolve_llm_url(OTHER) == OTHER
    assert resolve_llm_url("https://evil.example/llm-response") == VELOXIAM
    assert resolve_llm_url("https://api.veloxiam.com.evil.example/llm-response") == VELOXIAM


def test_bot_config_from_request_reads_llm_url():
    cfg = BotConfig.from_request({"botId": "b", "voiceId": "v", "llmUrl": OTHER})
    assert cfg.llm_url == OTHER


# --- transfer-execute ------------------------------------------------------ #
def test_transfer_url_follows_call_backend():
    s = SimpleNamespace(llm_url=OTHER)
    assert _transfer_execute_url(s) == "https://api.blazestate.com/api/v1/voice/transfer-execute"


def test_transfer_url_default_backend():
    s = SimpleNamespace(llm_url=VELOXIAM)
    assert _transfer_execute_url(s) == "https://api.veloxiam.com/api/v1/agent-voice/transfer-execute"


def test_explicit_transfer_url_still_wins_without_own_backend(monkeypatch):
    monkeypatch.setenv("TRANSFER_EXECUTE_URL", "https://x.example/transfer")
    # resolve_llm_url rellena llm_url con LLM_RESPONSE_URL cuando no llega llmUrl
    assert _transfer_execute_url(SimpleNamespace(llm_url=VELOXIAM)) == "https://x.example/transfer"
    assert _transfer_execute_url(SimpleNamespace(llm_url="")) == "https://x.example/transfer"
    assert _transfer_execute_url(SimpleNamespace(llm_url=OTHER)).endswith("/voice/transfer-execute")


# --- voice-config ---------------------------------------------------------- #
def test_voice_config_url():
    assert voice_config_url(OTHER) == "https://api.blazestate.com/api/v1/voice/voice-config"
    assert voice_config_url("https://x/other") == ""


def _cfg():
    return BotConfig.from_request({"botId": "bot1", "voiceId": "v-default"})


def _run(cfg, handler):
    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            await load_tenant_voice(cfg, http, OTHER, "call-1")
    asyncio.run(go())


def test_load_tenant_voice_applies_backend_values():
    seen = {}

    def handler(req):
        seen["url"] = str(req.url)
        seen["bot"] = req.headers.get("x-bot-id")
        return httpx.Response(200, json={"cartesiaApiKey": "sk-negocio", "voiceId": "v-neg", "cartesiaModel": "sonic-x"})

    cfg = _cfg()
    _run(cfg, handler)
    assert seen == {"url": "https://api.blazestate.com/api/v1/voice/voice-config", "bot": "bot1"}
    assert (cfg.cartesia_api_key, cfg.voice_id, cfg.cartesia_model) == ("sk-negocio", "v-neg", "sonic-x")


@pytest.mark.parametrize(
    "handler",
    [
        lambda req: httpx.Response(404),
        lambda req: httpx.Response(200, text="no json"),
        lambda req: httpx.Response(200, json=["lista"]),
        lambda req: (_ for _ in ()).throw(httpx.ConnectTimeout("timeout")),
    ],
)
def test_load_tenant_voice_failures_keep_global_key(handler):
    cfg = _cfg()
    _run(cfg, handler)
    assert cfg.cartesia_api_key == "" and cfg.voice_id == "v-default"


def test_key_never_logged(capfd):
    from loguru import logger
    import sys
    sink = logger.add(sys.stderr, level="DEBUG")
    try:
        _run(_cfg(), lambda req: httpx.Response(200, json={"cartesiaApiKey": "sk-SECRETO"}))
        from pipeline.tts import create_tts
        cfg = _cfg(); cfg.cartesia_api_key = "sk-SECRETO"
        create_tts(cfg)
    finally:
        logger.remove(sink)
    out, err = capfd.readouterr()
    assert "sk-SECRETO" not in out + err
    assert "key=negocio" in out + err
