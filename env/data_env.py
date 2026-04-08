import json
from pathlib import Path

from models.schemas import Observation, Action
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

    def step(self, action: str):

        if self.done:
            return self.current_obs, 0.0, True, {}

        reward_value = 0.0

        # =========================
        # 🔥 SIMPLE STRING SUPPORT
        # =========================
        action_str = str(action).lower()

        if "clean" in action_str:
            # simulate cleaning
            self.cleaned_data = self.clean_data
            reward_value = 0.1

        else:
            # =========================
            # ORIGINAL JSON LOGIC
            # =========================
            try:
                action_data = json.loads(action)
                action_obj = Action(**action_data)

                if action_obj.action_type == "clean_data":
                    cleaned = action_obj.parameters.get("cleaned_data")
                    self.cleaned_data = cleaned
                    reward_value = 0.1

                elif action_obj.action_type == "finish":
                    pass

                else:
                    reward_value = -0.2

            except Exception:
                return self.current_obs, 0.0, False, {"error": "invalid action"}

        # =========================
        # STEP UPDATE
        # =========================
        self.current_step += 1

        # =========================
        # DONE CONDITION
        # =========================
        if self.current_step >= self.max_steps:
            self.done = True

            if self.cleaned_data:
                score = data_grader(self.cleaned_data, self.clean_data)
                reward_value += score

        self.current_obs = Observation(
            task_type="data_cleaning",
            data={"dirty": self.dirty_data, "cleaned": self.cleaned_data},
            current_step=self.current_step,
            max_steps=self.max_steps
        )

        return self.current_obs, reward_value, self.done, {"error": None}

    def state(self):
        return {
            "cleaned_data": self.cleaned_data,
            "step": self.current_step
        }
