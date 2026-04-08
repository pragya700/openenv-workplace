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

    def step(self, action: str):

        if self.done:
            return self.current_obs, 0.0, True, {}

        reward_value = 0.0
        action_str = str(action).lower()

        # ✅ SIMPLE STRING SUPPORT
        if "fix" in action_str:
            reward_value = 0.1

        else:
            return self.current_obs, 0.0, False, {"error": "invalid action"}

        # step update
        self.current_step += 1

        # done condition
        if self.current_step >= self.max_steps:
            self.done = True
            reward_value += 1.0  # final reward

        self.current_obs = Observation(
            task_type="code_review",
            data={"code": self.code},
            current_step=self.current_step,
            max_steps=self.max_steps
        )

        return self.current_obs, reward_value, self.done, {"error": None}

    def state(self):
        return {
            "step": self.current_step
        }