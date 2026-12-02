"""
Groq-based intent routing service.

This service uses Groq LLM to interpret user transcriptions and route them
to the appropriate task endpoint (GET, POST, PUT, PATCH, DELETE).
"""

import json
import logging
from typing import Any

from groq import Groq

from src.app.core.config import get_settings
from src.app.schemas.voice import InstructionPayload

logger = logging.getLogger(__name__)

# Supported task endpoints and their allowed methods
SUPPORTED_ENDPOINTS = {
    "/tasks": ["GET", "POST"],
    "/tasks/{task_id}": ["GET", "PUT", "PATCH", "DELETE"],
}

SYSTEM_PROMPT = """You are an intent router for a task management API. Your job is to understand what the user wants and route their request to the correct endpoint.

The API has the following endpoints:
- GET /tasks - List all tasks
- POST /tasks - Create a new task with { "title": "..." }
- PUT /tasks/{task_id} - Replace a task with { "title": "...", "done": true/false }
- PATCH /tasks/{task_id} - Update a task with optional { "title": "..." } and/or { "done": true/false }
- DELETE /tasks/{task_id} - Delete a task

Rules:
1. Always respond with ONLY valid JSON (no extra text, no markdown).
2. The JSON must have exactly these fields: "endpoint", "method", "params"
3. For endpoints with {task_id}, use the task_id if mentioned; otherwise infer from context (e.g., "Delete task 1" -> task_id=1).
4. If no task_id is provided and one is required, respond with an error message in the JSON: {"error": "Task ID required"}
5. The "params" field must be a JSON object with the request body fields.
6. For GET and DELETE, params should typically be empty {}.
7. For POST, params must include the "title" field extracted from the transcription.
8. For PUT, params must include both "title" and "done" fields.
9. For PATCH, params can include partial fields ("title" and/or "done").

Examples:
- "Create a task called buy groceries" -> {"endpoint": "/tasks", "method": "POST", "params": {"title": "buy groceries"}}
- "Show my tasks" -> {"endpoint": "/tasks", "method": "GET", "params": {}}
- "Mark task 1 as done" -> {"endpoint": "/tasks/{task_id}", "method": "PATCH", "params": {"done": true, "task_id": 1}}
- "Update task 2 to 'buy milk' and mark as done" -> {"endpoint": "/tasks/{task_id}", "method": "PUT", "params": {"title": "buy milk", "done": true, "task_id": 2}}
- "Delete task 3" -> {"endpoint": "/tasks/{task_id}", "method": "DELETE", "params": {"task_id": 3}}

Always respond with valid JSON only."""


def _validate_instruction(instruction: dict[str, Any]) -> tuple[bool, str | None]:
    """
    Validate that the instruction JSON contains supported endpoint and method.
    
    Returns:
        Tuple of (is_valid, error_message)
    """
    # Check for error field (task_id missing scenario)
    if "error" in instruction:
        return False, instruction.get("error")
    
    endpoint = instruction.get("endpoint")
    method = instruction.get("method", "").upper()
    params = instruction.get("params", {})
    
    if not endpoint:
        return False, "Missing 'endpoint' field"
    
    if not method:
        return False, "Missing 'method' field"
    
    # If endpoint contains {task_id} placeholder, it must be in params
    if "{task_id}" in endpoint:
        if "task_id" not in params:
            return False, "Task ID required in params for parameterized endpoint"
        # Validate that task_id is numeric or can be converted
        try:
            int(params["task_id"])
        except (ValueError, TypeError):
            return False, "Task ID must be numeric"
    
    # Check if endpoint is supported
    # For parameterized endpoints, check the template
    endpoint_to_check = endpoint
    if "{task_id}" in endpoint:
        endpoint_to_check = "/tasks/{task_id}"
    
    if endpoint_to_check not in SUPPORTED_ENDPOINTS:
        return False, f"Unsupported endpoint: {endpoint}"
    
    # Check if method is supported for this endpoint
    supported_methods = SUPPORTED_ENDPOINTS.get(endpoint_to_check, [])
    if method not in supported_methods:
        return False, f"Method {method} not allowed for endpoint {endpoint_to_check}"
    
    return True, None


def route_instruction(transcription: str) -> InstructionPayload:
    """
    Route a user transcription to the appropriate task endpoint using Groq.
    
    Args:
        transcription: The user's transcribed speech
        
    Returns:
        InstructionPayload with endpoint, method, and params
        
    Raises:
        ValueError: If Groq returns invalid or unsupported instruction
        Exception: If Groq API call fails
    """
    settings = get_settings()
    
    client = Groq(api_key=settings.groq_api_key, timeout=settings.request_timeout_seconds)
    
    try:
        message = client.chat.completions.create(
            model=settings.groq_model,
            max_tokens=512,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT,
                },
                {
                    "role": "user",
                    "content": f"Route this user request to the correct endpoint: '{transcription}'",
                }
            ],
        )
        
        response_text = message.choices[0].message.content.strip()
        
        # Parse JSON response
        try:
            instruction_dict = json.loads(response_text)
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse Groq response as JSON: {response_text}")
            raise ValueError(f"Invalid JSON response from Groq: {str(e)}") from e
        
        # Validate the instruction
        is_valid, error_msg = _validate_instruction(instruction_dict)
        if not is_valid:
            raise ValueError(f"Invalid instruction from Groq: {error_msg}")
        
        # Extract task_id from params if present and build endpoint
        params = instruction_dict.get("params", {})
        endpoint = instruction_dict.get("endpoint")
        
        if "{task_id}" in endpoint and "task_id" in params:
            task_id = params.pop("task_id")
            endpoint = endpoint.replace("{task_id}", str(task_id))
        
        return InstructionPayload(
            endpoint=endpoint,
            method=instruction_dict.get("method"),
            params=params,
        )
        
    except ValueError:
        raise
    except Exception as e:
        logger.error(f"Groq API error: {str(e)}")
        raise
