from abc import ABC, abstractmethod

from models.schemas import Observation

class BaseEnv(ABC):
    def __init__(self):
        self.current_obs: Observation = None
        self.done: bool = False
        self.current_step: int = 0
        self.max_steps: int = 100

    @abstractmethod
    def reset(self) -> Observation:
        pass

    @abstractmethod
    def step(self, action: dict) -> tuple[Observation, float, bool, dict]:
        pass

    def state(self) -> dict:
        return {
            "observation": self.current_obs,
            "done": self.done,
            "current_step": self.current_step,
            "max_steps": self.max_steps
        }
