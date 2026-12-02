"""
Groq-based audio transcription service using Whisper.

This service transcribes audio files to text using Groq's Whisper API.
"""

import io
import logging

from groq import Groq

from src.app.core.config import get_settings

logger = logging.getLogger(__name__)


def transcribe_audio(
    audio_data: bytes,
    audio_format: str = "webm",
    language: str | None = None,
) -> str:
    """
    Transcribe audio to text using Groq Whisper.
    
    Args:
        audio_data: Raw audio bytes
        audio_format: Audio format (e.g., "webm", "mp3", "wav")
        language: Optional language code (e.g., "en", "es") for Whisper
        
    Returns:
        Transcribed text
        
    Raises:
        Exception: If Groq API call fails or returns invalid response
    """
    settings = get_settings()
    
    client = Groq(api_key=settings.groq_api_key, timeout=settings.request_timeout_seconds)
    
    try:
        # Create a BytesIO object from the audio data
        audio_file = io.BytesIO(audio_data)
        audio_file.name = f"audio.{audio_format}"
        
        logger.info(f"Audio file size: {len(audio_data)} bytes, format: {audio_format}")
        
        # Call Groq Whisper API
        transcription_kwargs = {
            "model": settings.groq_transcription_model,
            "file": (audio_file.name, audio_file, f"audio/{audio_format}"),
        }
        
        if language:
            transcription_kwargs["language"] = language
        
        logger.info(f"Calling Groq transcription API: {list(transcription_kwargs.keys())}")
        transcript = client.audio.transcriptions.create(**transcription_kwargs)
        
        transcribed_text = transcript.text.strip()
        
        if not transcribed_text:
            raise ValueError("Groq returned empty transcription")
        
        logger.info(f"Transcription successful: {len(transcribed_text)} chars")
        return transcribed_text
        
    except Exception as e:
        logger.error(f"Transcription error: {type(e).__name__}: {str(e)}")
        raise
