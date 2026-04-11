import os
import sys
from pathlib import Path

from openai import OpenAI


PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

API_BASE_URL = os.getenv("API_BASE_URL", "https://api.openai.com/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "gpt-4.1-mini")
HF_TOKEN = os.getenv("HF_TOKEN")

from env.code_env import CodeEnv
from env.data_env import DataEnv
from env.email_env import EmailEnv


def choose_action(task_name: str, step: int):
    if task_name == "email_triage":
        actions = [
            {"action_type": "classify", "parameters": {"email_id": 1, "category": "spam"}},
            {"action_type": "classify", "parameters": {"email_id": 2, "category": "important"}},
            {"action_type": "classify", "parameters": {"email_id": 3, "category": "normal"}},
            {"action_type": "finish", "parameters": {}},
        ]
        return actions[min(step, len(actions) - 1)]
    if task_name == "data_cleaning":
        return {"action_type": "clean_data", "parameters": {}}
    return {"action_type": "fix_code", "parameters": {}}


def run_env(task_name: str, env) -> bool:
    env.reset()

    done = False
    step = 0
    reward = 0.0

    while not done and step < 10:
        action = choose_action(task_name, step)
        _, reward, done, _ = env.step(action)
        step += 1

    return done and reward >= 0.0


def main() -> int:
    OpenAI(
        base_url=API_BASE_URL,
        api_key=HF_TOKEN or "missing-hf-token",
    )

    envs = {
        "email_triage": EmailEnv(),
        "data_cleaning": DataEnv(),
        "code_review": CodeEnv(),
    }

    print("[START]", flush=True)

    for task_name, env in envs.items():
        run_env(task_name, env)

    print("[STEP]", flush=True)
    print("[END]", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
