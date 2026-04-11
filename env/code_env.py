from env.base_env import BaseEnv
from models.schemas import Observation


class CodeEnv(BaseEnv):

    def __init__(self):
        super().__init__()
        self.code = "print('Hello'"
        self.current_step = 0
        self.max_steps = 3
        self.done = False

    def reset(self):
        self.current_step = 0
        self.done = False

        self.current_obs = Observation(
            task_type="code_review",
            data={"code": self.code},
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
            action.get("parameters", {}) or {}
            reward_value = 0.0
            error = None

            if action_type in {"fix_code", "review_code", "finish"}:
                reward_value = 0.1
                if action_type == "finish":
                    self.done = True
            else:
                reward_value = -0.2
                error = "invalid action_type"

            self.current_step += 1

            if self.current_step >= self.max_steps:
                self.done = True
                reward_value += 1.0

            self.current_obs = Observation(
                task_type="code_review",
                data={"code": self.code},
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
            "step": self.current_step
        }
