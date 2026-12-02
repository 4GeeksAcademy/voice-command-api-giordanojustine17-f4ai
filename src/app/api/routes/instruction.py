import logging

from fastapi import APIRouter, HTTPException, status

from src.app.schemas.voice import InstructionPayload, InstructionRequest
from src.app.services.groq_intent_router import route_instruction as groq_route_instruction

logger = logging.getLogger(__name__)

router = APIRouter(tags=["instruction"])


@router.post("/instruction", response_model=InstructionPayload)
def route_instruction(
    payload: InstructionRequest,
) -> InstructionPayload:
    """
    Route a transcription to the appropriate task endpoint.
    
    This endpoint receives a transcription, calls Groq to interpret the user's intent,
    and returns the routing instruction (endpoint, method, params) WITHOUT executing
    any task actions.
    
    Args:
        payload: InstructionRequest with transcription field
        
    Returns:
        InstructionPayload with endpoint, method, and params
        
    Raises:
        HTTPException 400: If the transcription cannot be routed
        HTTPException 503: If Groq API is unavailable
    """
    try:
        instruction = groq_route_instruction(payload.transcription)
        return instruction
    except ValueError as e:
        logger.warning(f"Failed to route instruction: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Could not route instruction: {str(e)}",
        )
    except Exception as e:
        logger.error(f"Groq API error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Groq API is unavailable. Please try again later.",
        )
