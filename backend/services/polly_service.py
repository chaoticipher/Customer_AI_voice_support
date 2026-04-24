"""
AWS Polly service — converts text to speech and returns base64-encoded MP3 audio.

The boto3 client is created lazily and reused across requests (module-level singleton).
"""

import base64
import logging
import boto3
from botocore.exceptions import BotoCoreError, ClientError
from backend.config.settings import settings

logger = logging.getLogger(__name__)

# Polly hard limits
_MAX_TEXT_CHARS = 3_000   # neural engine
_STANDARD_MAX   = 1_500   # standard engine safe limit

_polly_client = None


def _get_polly_client():
    """Lazily initialise and cache the boto3 Polly client."""
    global _polly_client
    if _polly_client is None:
        _polly_client = boto3.client(
            "polly",
            aws_access_key_id=settings.AWS_ACCESS_KEY,
            aws_secret_access_key=settings.AWS_SECRET_KEY,
            region_name=settings.AWS_REGION,
        )
        logger.info("AWS Polly client initialised (region: %s)", settings.AWS_REGION)
    return _polly_client


def synthesize_speech(
    text: str,
    voice_id: str | None = None,
    engine: str | None = None,
) -> str | None:
    """
    Convert *text* to speech using AWS Polly.

    Args:
        text:     Plain text to synthesise (SSML not required).
        voice_id: Polly voice ID (defaults to settings.POLLY_VOICE_ID).
        engine:   "neural" or "standard" (defaults to settings.POLLY_ENGINE).

    Returns:
        Base64-encoded MP3 string, or None if synthesis fails.
    """
    if not text or not text.strip():
        return None

    voice_id = voice_id or settings.POLLY_VOICE_ID
    engine   = engine   or settings.POLLY_ENGINE

    # Enforce Polly character limits
    limit = _MAX_TEXT_CHARS if engine == "neural" else _STANDARD_MAX
    if len(text) > limit:
        text = text[:limit]
        logger.warning("Polly text truncated to %d characters.", limit)

    try:
        client = _get_polly_client()
        response = client.synthesize_speech(
            Text=text,
            OutputFormat="mp3",
            VoiceId=voice_id,
            Engine=engine,
            TextType="text",
        )
        audio_stream = response.get("AudioStream")
        if audio_stream:
            audio_bytes = audio_stream.read()
            encoded = base64.b64encode(audio_bytes).decode("utf-8")
            logger.debug("Polly synthesis successful — %d bytes", len(audio_bytes))
            return encoded

        logger.warning("Polly returned no AudioStream.")

    except ClientError as exc:
        error_code = exc.response["Error"]["Code"]
        logger.error("AWS Polly ClientError [%s]: %s", error_code, exc)
        # If the voice/engine combo is not supported, fall back to standard
        if error_code in ("InvalidSsmlException", "TextLengthExceededException"):
            logger.warning("Retrying Polly with standard engine fallback.")
            return _synthesize_fallback(text, voice_id)

    except BotoCoreError as exc:
        logger.error("AWS Polly BotoCoreError: %s", exc)

    except Exception as exc:
        logger.error("Unexpected Polly error: %s", exc, exc_info=True)

    return None


def _synthesize_fallback(text: str, voice_id: str) -> str | None:
    """Retry with the 'standard' engine and a shorter text snippet."""
    try:
        client = _get_polly_client()
        response = client.synthesize_speech(
            Text=text[:_STANDARD_MAX],
            OutputFormat="mp3",
            VoiceId=voice_id,
            Engine="standard",
            TextType="text",
        )
        stream = response.get("AudioStream")
        if stream:
            return base64.b64encode(stream.read()).decode("utf-8")
    except Exception as exc:
        logger.error("Polly fallback also failed: %s", exc)
    return None
