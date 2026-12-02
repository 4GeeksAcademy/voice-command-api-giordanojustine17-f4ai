import logging
from typing import Any

from fastapi import APIRouter, HTTPException, status, Request

from src.app.schemas.voice import InstructionRequest, TranscribeFlowResponse
from src.app.services.groq_intent_router import route_instruction as groq_route_instruction
from src.app.services.groq_transcription import transcribe_audio
from src.app.services.task_executor import execute_instruction

logger = logging.getLogger(__name__)

router = APIRouter(tags=["transcribe"])


async def _run_transcribe_flow(transcribed_text: str) -> TranscribeFlowResponse:
    """
    Common flow: route transcription and execute task operation.
    
    Args:
        transcribed_text: The transcribed or manual text to process
        
    Returns:
        TranscribeFlowResponse with transcription, instruction, and result
        
    Raises:
        HTTPException: On validation, routing, or execution errors
    """
    # Route the transcription to determine the task operation
    try:
        instruction = groq_route_instruction(transcribed_text)
    except ValueError as e:
        logger.warning(f"Instruction routing failed: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Could not understand the command: {str(e)}",
        )
    except Exception as e:
        logger.error(f"Groq routing error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Intent routing failed. Groq API may be unavailable.",
        )
    
    # Execute the routed task operation
    task_result: Any = None
    try:
        task_result = execute_instruction(instruction)
        logger.info(f"Task execution successful: {instruction.method} {instruction.endpoint}")
    except ValueError as e:
        logger.warning(f"Task execution validation error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Task execution failed: {str(e)}",
        )
    except Exception as e:
        logger.error(f"Task execution error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Task execution failed: {str(e)}",
        )
    
    return TranscribeFlowResponse(
        transcription=transcribed_text,
        instruction=instruction,
        result=task_result,
    )


@router.get("/")
async def healthcheck() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/transcribe", response_model=TranscribeFlowResponse)
async def transcribe_and_run_flow(request: Request) -> TranscribeFlowResponse:
    """
    Transcribe audio or accept manual transcription, route it to a task operation,
    and execute the corresponding CRUD operation.
    
    Accepts:
    1. JSON body with {'transcription': '...'}, OR
    2. Multipart form data with:
       - 'file' (audio file) + optional 'language' code, OR
       - 'transcription' (manual text)
    
    Returns:
        TranscribeFlowResponse with transcription, instruction, and result
        
    Raises:
        HTTPException 400: If input is invalid or missing
        HTTPException 503: If Groq API is unavailable
    """
    
    transcribed_text: str | None = None
    content_type = request.headers.get("content-type", "").lower()
    
    # Handle JSON requests
    if "application/json" in content_type:
        try:
            body = await request.json()
            if isinstance(body, dict) and "transcription" in body:
                transcribed_text = body["transcription"]
                if isinstance(transcribed_text, str):
                    transcribed_text = transcribed_text.strip()
                    if transcribed_text:
                        logger.info(f"Using manual transcription (JSON): {len(transcribed_text)} chars")
        except Exception as e:
            logger.error(f"Failed to parse JSON body: {str(e)}")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid JSON body",
            )
    
    # Handle multipart form data requests
    elif "multipart/form-data" in content_type:
        logger.info(f"Processing multipart form data request")
        try:
            form_data = await request.form()
            logger.info(f"Form data keys: {list(form_data.keys())}")
            
            # Check for audio file - give priority to file upload
            if "file" in form_data:
                logger.info(f"Found 'file' in form data")
                file = form_data["file"]
                logger.info(f"File type: {type(file).__name__}, has read method: {hasattr(file, 'read')}")
                # Check if it's a file-like object (has read method) rather than str
                if hasattr(file, "read") and hasattr(file, "filename"):
                    try:
                        audio_data = await file.read()
                        logger.info(f"Audio data size: {len(audio_data)}")
                        if not audio_data:
                            raise ValueError("Audio file is empty")
                        
                        # Get filename, with fallback to default
                        filename = file.filename if file.filename else "audio.webm"
                        audio_format = filename.split(".")[-1].lower() if "." in filename else "webm"
                        
                        # Get optional language parameter
                        language = None
                        if "language" in form_data:
                            lang_val = form_data["language"]
                            if isinstance(lang_val, str):
                                language = lang_val.strip() if lang_val else None
                        
                        logger.info(f"Transcribing audio file: {filename} ({len(audio_data)} bytes, format: {audio_format})")
                        transcribed_text = transcribe_audio(audio_data, audio_format, language)
                        logger.info(f"Successfully transcribed audio: {len(transcribed_text)} chars")
                        
                    except ValueError as e:
                        logger.warning(f"Audio transcription validation error: {str(e)}")
                        raise HTTPException(
                            status_code=status.HTTP_400_BAD_REQUEST,
                            detail=f"Invalid audio input: {str(e)}",
                        )
                    except Exception as e:
                        logger.error(f"Audio transcription error: {str(e)}")
                        raise HTTPException(
                            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                            detail="Audio transcription failed. Groq API may be unavailable.",
                        )
                else:
                    logger.warning(f"'file' in form data but doesn't have read/filename attributes")
            else:
                logger.info(f"'file' not found in form data")
            
            # Check for manual transcription text (only if no file)
            if not transcribed_text and "transcription" in form_data:
                text = form_data["transcription"]
                if isinstance(text, str):
                    transcribed_text = text.strip()
                    if transcribed_text:
                        logger.info(f"Using manual transcription (form): {len(transcribed_text)} chars")
        
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Failed to parse form data: {str(e)}")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid form data",
            )
    
    # If no transcription was obtained from either source
    if not transcribed_text:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Request must include either 'file' (audio) or 'transcription' (manual text)",
        )
    
    return await _run_transcribe_flow(transcribed_text)


