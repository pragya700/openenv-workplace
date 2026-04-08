import json
from pathlib import Path

from models.schemas import Observation, Action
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

    def step(self, action: str):

        if self.done:
            return self.current_obs, 0.0, True, {}

        reward_value = 0.0
        reason = ""

        # =========================
        # 🔥 NEW: HANDLE SIMPLE STRING ACTION
        # =========================
        action_str = str(action).lower()

        if action_str in ["spam", "important", "normal"]:
            # classify next unclassified email
            remaining = [
                e["id"] for e in self.emails if e["id"] not in self.classifications
            ]

            if remaining:
                email_id = remaining[0]
                self.classifications[email_id] = action_str
                reward_value = 0.1
                reason = "classified via simple action"

        elif action_str == "finish":
            reason = "finished via simple action"

        else:
            # =========================
            # ORIGINAL JSON LOGIC
            # =========================
            try:
                action_data = json.loads(action)
                action_obj = Action(**action_data)

                if action_obj.action_type == "classify":
                    email_id = action_obj.parameters.get("email_id")
                    category = action_obj.parameters.get("category")

                    if email_id in self.classifications:
                        reward_value = -0.1
                        reason = "Already classified"

                    elif category not in ["spam", "important", "normal"]:
                        reward_value = -0.2
                        reason = "Invalid category"

                    else:
                        self.classifications[email_id] = category
                        reward_value = 0.1
                        reason = "Classified successfully"

                elif action_obj.action_type == "finish":
                    reason = "finished"

                else:
                    reward_value = -0.2
                    reason = "Invalid action"

            except Exception:
                return self.current_obs, 0.0, False, {"error": "invalid action"}

        # =========================
        # STEP UPDATE
        # =========================
        self.current_step += 1

        # =========================
        # DONE CHECK
        # =========================
        if len(self.classifications) == len(self.emails):
            self.done = True
            score = email_grader(self.classifications, self.correct_classifications)
            reward_value += score
        elif self.current_step >= self.max_steps:
            self.done = True
            score = email_grader(self.classifications, self.correct_classifications)
            reward_value += score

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

        return self.current_obs, reward_value, self.done, {"error": None}

    def state(self):
        return {
            "classifications": self.classifications,
            "step": self.current_step
        }
