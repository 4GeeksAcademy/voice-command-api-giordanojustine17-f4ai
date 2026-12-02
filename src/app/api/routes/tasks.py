from fastapi import APIRouter, HTTPException, status

from src.app.schemas.voice import Task, TaskCreate, TaskReplace, TaskUpdate

router = APIRouter(prefix="/tasks", tags=["tasks"])

# In-memory storage for tasks
tasks: list[dict] = []
# Counter to track the next ID (ensures unique IDs even after deletion)
_next_id = 1


@router.get("", response_model=list[Task])
def get_tasks() -> list[Task]:
    return [Task(**task) for task in tasks]


@router.post("", response_model=Task, status_code=status.HTTP_201_CREATED)
def create_task(payload: TaskCreate) -> Task:
    global _next_id
    new_task = {
        "id": _next_id,
        "title": payload.title,
        "done": payload.done,
    }
    _next_id += 1
    tasks.append(new_task)
    return Task(**new_task)


@router.put("/{task_id}", response_model=Task)
def replace_task(
    task_id: int,
    payload: TaskReplace,
) -> Task:
    for i, task in enumerate(tasks):
        if task["id"] == task_id:
            updated_task = {
                "id": task_id,
                "title": payload.title,
                "done": payload.done,
            }
            tasks[i] = updated_task
            return Task(**updated_task)
    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail=f"Task with id {task_id} not found",
    )


@router.patch("/{task_id}", response_model=Task)
def update_task(
    task_id: int,
    payload: TaskUpdate,
) -> Task:
    for i, task in enumerate(tasks):
        if task["id"] == task_id:
            if payload.title is not None:
                task["title"] = payload.title
            if payload.done is not None:
                task["done"] = payload.done
            tasks[i] = task
            return Task(**task)
    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail=f"Task with id {task_id} not found",
    )


@router.delete("/{task_id}")
def delete_task(task_id: int) -> dict[str, str]:
    for i, task in enumerate(tasks):
        if task["id"] == task_id:
            tasks.pop(i)
            return {"message": f"Task with id {task_id} deleted"}
    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail=f"Task with id {task_id} not found",
    )
