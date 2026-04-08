from pydantic import BaseModel
from typing import Any, Dict, List


class Observation(BaseModel):
    task_type: str
    data: Any
    current_step: int
    max_steps: int


class Action(BaseModel):
    action_type: str
    parameters: Dict[str, Any]


class Reward(BaseModel):
    value: float
    reason: str