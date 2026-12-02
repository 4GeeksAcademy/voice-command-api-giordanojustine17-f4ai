"""
Task execution service that executes CRUD operations on tasks.

This service takes a routed instruction and executes the corresponding
task operation, returning the result.
"""

import logging
from typing import Any

from src.app.schemas.voice import InstructionPayload, Task, TaskCreate, TaskReplace, TaskUpdate
from src.app.api.routes.tasks import tasks, _next_id

logger = logging.getLogger(__name__)


def execute_instruction(instruction: InstructionPayload) -> Any:
    """
    Execute a routed instruction by performing the corresponding task CRUD operation.
    
    Args:
        instruction: InstructionPayload with endpoint, method, and params
        
    Returns:
        The result of the CRUD operation (Task, list of Tasks, or dict message)
        
    Raises:
        ValueError: If the instruction is invalid or cannot be executed
        Exception: If the CRUD operation fails
    """
    endpoint = instruction.endpoint
    method = instruction.method.upper()
    params = instruction.params or {}
    
    logger.info(f"Executing {method} {endpoint} with params: {params}")
    
    try:
        # GET /tasks - List all tasks
        if endpoint == "/tasks" and method == "GET":
            return [Task(**task) for task in tasks]
        
        # POST /tasks - Create a new task
        elif endpoint == "/tasks" and method == "POST":
            title = params.get("title")
            if not title:
                raise ValueError("POST /tasks requires 'title' in params")
            done = params.get("done", False)
            task_create = TaskCreate(title=title, done=done)
            
            # Import here to avoid circular imports
            from src.app.api.routes.tasks import _next_id as next_id_ref
            import src.app.api.routes.tasks as tasks_module
            
            new_task = {
                "id": tasks_module._next_id,
                "title": task_create.title,
                "done": task_create.done,
            }
            tasks_module._next_id += 1
            tasks.append(new_task)
            return Task(**new_task)
        
        # GET /tasks/{task_id} - Get a specific task
        elif endpoint.startswith("/tasks/") and method == "GET":
            task_id = int(endpoint.split("/")[-1])
            for task in tasks:
                if task["id"] == task_id:
                    return Task(**task)
            raise ValueError(f"Task with id {task_id} not found")
        
        # PUT /tasks/{task_id} - Replace a task
        elif endpoint.startswith("/tasks/") and method == "PUT":
            task_id = int(endpoint.split("/")[-1])
            title = params.get("title")
            done = params.get("done")
            
            if title is None or done is None:
                raise ValueError("PUT /tasks/{task_id} requires 'title' and 'done' in params")
            
            task_replace = TaskReplace(title=title, done=done)
            
            for i, task in enumerate(tasks):
                if task["id"] == task_id:
                    updated_task = {
                        "id": task_id,
                        "title": task_replace.title,
                        "done": task_replace.done,
                    }
                    tasks[i] = updated_task
                    return Task(**updated_task)
            
            raise ValueError(f"Task with id {task_id} not found")
        
        # PATCH /tasks/{task_id} - Update a task
        elif endpoint.startswith("/tasks/") and method == "PATCH":
            task_id = int(endpoint.split("/")[-1])
            title = params.get("title")
            done = params.get("done")
            
            task_update = TaskUpdate(title=title, done=done)
            
            for i, task in enumerate(tasks):
                if task["id"] == task_id:
                    if task_update.title is not None:
                        task["title"] = task_update.title
                    if task_update.done is not None:
                        task["done"] = task_update.done
                    tasks[i] = task
                    return Task(**task)
            
            raise ValueError(f"Task with id {task_id} not found")
        
        # DELETE /tasks/{task_id} - Delete a task
        elif endpoint.startswith("/tasks/") and method == "DELETE":
            task_id = int(endpoint.split("/")[-1])
            
            for i, task in enumerate(tasks):
                if task["id"] == task_id:
                    tasks.pop(i)
                    return {"message": f"Task with id {task_id} deleted"}
            
            raise ValueError(f"Task with id {task_id} not found")
        
        else:
            raise ValueError(f"Unsupported endpoint or method: {method} {endpoint}")
    
    except ValueError:
        raise
    except Exception as e:
        logger.error(f"Task execution error: {str(e)}")
        raise
