"""TTS con Cartesia, con voz e idioma por bot (multi-tenant).

Cartesia produce audio raw PCM que el transporte WebRTC reempaqueta y envía a
Meta. El barge-in es automático: el servicio cancela la síntesis en curso al
recibir un ``InterruptionFrame`` generado por el VAD del agregador de usuario.
"""

import os

from loguru import logger
from pipecat.services.cartesia.tts import CartesiaTTSService

from pipeline.config import BotConfig
from pipeline.lang import to_language


def create_tts(cfg: BotConfig, sample_rate: int = 16000) -> CartesiaTTSService:
    """Crea el servicio Cartesia TTS con la voz/idioma/modelo del bot.

    ``sample_rate`` por defecto 16000 (WhatsApp/WebRTC). Telefonía Telnyx usa
    8000 (PCMU), por lo que el transporte Telnyx pasa sample_rate=8000.
    """
    if not cfg.voice_id:
        raise RuntimeError(f"Bot {cfg.bot_id} sin voice_id en su configuración.")

    logger.info(
        f"[Cartesia] TTS init — bot_id={cfg.bot_id} voice_id={cfg.voice_id} "
        f"model={cfg.cartesia_model} lang={to_language(cfg.language)} "
        f"sample_rate={sample_rate} key={'negocio' if cfg.cartesia_api_key else 'global'}"
    )

    return CartesiaTTSService(
        api_key=cfg.cartesia_api_key or os.environ["CARTESIA_API_KEY"],
        voice_id=cfg.voice_id,
        model=cfg.cartesia_model,
        sample_rate=sample_rate,
        encoding="pcm_s16le",
        container="raw",
        cartesia_version="2026-03-01",
        params=CartesiaTTSService.InputParams(language=to_language(cfg.language)),
    )


def voice_config_url(llm_url: str) -> str:
    """.../voice/llm-response -> .../voice/voice-config (mismo backend que inició la llamada)."""
    url = (llm_url or "").strip()
    if not url.endswith("/llm-response"):
        return ""
    return url[: -len("llm-response")] + "voice-config"


async def load_tenant_voice(cfg: BotConfig, http, llm_url: str, call_id: str = "") -> None:
    """Pide al backend la clave de Cartesia del negocio (y su voz) con x-bot-id.

    La clave no viaja en la URL del stream (Telnyx la vería). Si el backend no tiene
    este endpoint (p. ej. Veloxiam) o falla, se sigue con CARTESIA_API_KEY del .env.
    """
    url = voice_config_url(llm_url)
    if not url or http is None:
        return
    try:
        resp = await http.post(url, headers={"x-bot-id": cfg.bot_id}, json={"callId": call_id}, timeout=5.0)
        if resp.status_code != 200:
            logger.info(f"[Cartesia] voice-config {resp.status_code} — clave global")
            return
        data = resp.json() or {}
        key = (data.get("cartesiaApiKey") or "").strip()
        if key:
            cfg.cartesia_api_key = key
        voice = (data.get("voiceId") or "").strip()
        if voice:
            cfg.voice_id = voice
        model = (data.get("cartesiaModel") or "").strip()
        if model:
            cfg.cartesia_model = model
    except Exception as e:  # noqa: BLE001
        logger.warning(f"[Cartesia] voice-config falló ({e}) — clave global")
