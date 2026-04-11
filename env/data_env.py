import json
from pathlib import Path

from models.schemas import Observation
from graders.data_grader import data_grader
from env.base_env import BaseEnv


class DataEnv(BaseEnv):
    def __init__(self):
        super().__init__()
        task_path = Path(__file__).resolve().parent.parent / "tasks" / "data_task.json"
        with task_path.open(encoding="utf-8") as f:
            self.task_data = json.load(f)

        self.dirty_data = self.task_data['dirty']
        self.clean_data = self.task_data['clean']
        self.cleaned_data = None
        self.max_steps = 2

    def reset(self) -> Observation:
        self.done = False
        self.current_step = 0
        self.cleaned_data = None

        self.current_obs = Observation(
            task_type="data_cleaning",
            data={"dirty": self.dirty_data, "cleaned": None},
            current_step=0,
            max_steps=self.max_steps
        )
        return self.current_obs

    def step(self, action: dict):
        try:
            if self.current_obs is None:
                self.reset()

            if self.done:
                return self.current_obs, 0.0, True, {"error": None}

            if not isinstance(action, dict):
                return self.current_obs, 0.0, False, {"error": "action must be a JSON object"}

            action_type = action.get("action_type")
            params = action.get("parameters", {}) or {}
            reward_value = 0.0
            error = None

            if action_type == "clean_data":
                self.cleaned_data = params.get("cleaned_data", self.clean_data)
                reward_value = 0.1
            elif action_type == "finish":
                self.done = True
            else:
                reward_value = -0.2
                error = "invalid action_type"

            self.current_step += 1

            if self.current_step >= self.max_steps:
                self.done = True
                if self.cleaned_data:
                    reward_value += data_grader(self.cleaned_data, self.clean_data)

            self.current_obs = Observation(
                task_type="data_cleaning",
                data={"dirty": self.dirty_data, "cleaned": self.cleaned_data},
                current_step=self.current_step,
                max_steps=self.max_steps
            )

            return self.current_obs, float(reward_value), self.done, {"error": error}
        except Exception as exc:
            if self.current_obs is None:
                self.reset()
            return self.current_obs, 0.0, False, {"error": str(exc)}

    def state(self):
        return {
            "cleaned_data": self.cleaned_data,
            "step": self.current_step
        }
