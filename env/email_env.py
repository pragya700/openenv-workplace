import json
from pathlib import Path

from models.schemas import Observation
from graders.email_grader import email_grader
from env.base_env import BaseEnv


class EmailEnv(BaseEnv):
    def __init__(self):
        super().__init__()
        task_path = Path(__file__).resolve().parent.parent / "tasks" / "email_task.json"
        with task_path.open(encoding="utf-8") as f:
            self.task_data = json.load(f)

        self.emails = self.task_data['emails']
        self.correct_classifications = {
            email['id']: email['category'] for email in self.emails
        }

        self.classifications = {}
        self.max_steps = len(self.emails) + 1

    def reset(self) -> Observation:
        self.done = False
        self.current_step = 0
        self.classifications = {}

        obs_emails = [
            {"id": e["id"], "subject": e["subject"], "body": e["body"]}
            for e in self.emails
        ]

        self.current_obs = Observation(
            task_type="email_triage",
            data={"emails": obs_emails, "classifications": self.classifications},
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

            if action_type == "classify":
                email_id = params.get("email_id")
                category = params.get("category")

                if email_id in self.classifications:
                    reward_value = -0.1
                    error = "email already classified"
                elif email_id not in self.correct_classifications:
                    reward_value = -0.2
                    error = "invalid email_id"
                elif category not in ["spam", "important", "normal"]:
                    reward_value = -0.2
                    error = "invalid category"
                else:
                    self.classifications[email_id] = category
                    reward_value = 0.1
            elif action_type == "finish":
                self.done = True
            else:
                reward_value = -0.2
                error = "invalid action_type"

            self.current_step += 1

            if len(self.classifications) == len(self.emails) or self.current_step >= self.max_steps:
                self.done = True
                reward_value += email_grader(self.classifications, self.correct_classifications)

            obs_emails = [
                {"id": e["id"], "subject": e["subject"], "body": e["body"]}
                for e in self.emails
            ]

            self.current_obs = Observation(
                task_type="email_triage",
                data={"emails": obs_emails, "classifications": self.classifications},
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
            "classifications": self.classifications,
            "step": self.current_step
        }
