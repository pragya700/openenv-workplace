import json
from typing import Any

from fastapi import Body, FastAPI
import uvicorn

from env.code_env import CodeEnv
from env.data_env import DataEnv
from env.email_env import EmailEnv


app = FastAPI(title="OpenEnv Hackathon Server")

ENV_CLASSES = {
    "email_triage": EmailEnv,
    "data_cleaning": DataEnv,
    "code_review": CodeEnv,
    "email": EmailEnv,
    "data": DataEnv,
    "code": CodeEnv,
}

ENVS = {}


def get_env(task: str):
    env_cls = ENV_CLASSES.get(task)
    if env_cls is None:
        return None
    if task not in ENVS:
        ENVS[task] = env_cls()
    return ENVS[task]


def to_jsonable(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        value = value.model_dump()
    elif hasattr(value, "dict"):
        value = value.dict()
    return value


def observation_to_json(observation: Any, env: Any, task: str) -> dict[str, Any]:
    observation_dict = to_jsonable(observation)
    if not isinstance(observation_dict, dict):
        observation_dict = {}

    data = getattr(observation, "data", None)
    if data is None:
        data = observation_dict.get("data")
    if data is None:
        data = observation_dict
    if not isinstance(data, dict):
        data = {"value": data}

    task_type = getattr(observation, "task_type", None) or observation_dict.get("task_type") or task

    return {
        "task_type": str(task_type),
        "data": data,
        "current_step": int(getattr(env, "current_step", observation_dict.get("current_step", 0))),
        "max_steps": int(getattr(env, "max_steps", observation_dict.get("max_steps", 0))),
    }


def normalize_action(task: str, action: Any, env: Any) -> dict[str, Any]:
    if isinstance(action, dict) and set(action) == {"action"}:
        action = action["action"]

    if isinstance(action, str):
        try:
            parsed = json.loads(action)
        except json.JSONDecodeError:
            parsed = None

        if isinstance(parsed, dict):
            return parsed

        action_text = action.strip().lower()

        if task in {"data_cleaning", "data"} and action_text == "clean":
            return {"action_type": "clean_data", "parameters": {}}

        if task in {"code_review", "code"} and action_text in {"fix", "review", "finish"}:
            action_type = "finish" if action_text == "finish" else "fix_code"
            return {"action_type": action_type, "parameters": {}}

        if task in {"email_triage", "email"} and action_text in {"spam", "important", "normal"}:
            email_id = None
            for email in getattr(env, "emails", []):
                if email.get("id") not in getattr(env, "classifications", {}):
                    email_id = email.get("id")
                    break
            return {
                "action_type": "classify",
                "parameters": {"email_id": email_id, "category": action_text},
            }

        if action_text == "finish":
            return {"action_type": "finish", "parameters": {}}

        return {"action_type": action_text, "parameters": {}}

    if isinstance(action, dict):
        params = action.get("parameters", {})
        return {
            "action_type": action.get("action_type", ""),
            "parameters": params if isinstance(params, dict) else {},
        }

    return {"action_type": "", "parameters": {}}


@app.get("/")
def health():
    return {"status": "ok"}


@app.post("/reset/{task}")
def reset(task: str, payload: dict = Body(default={})):
    try:
        env = get_env(task)
        if env is None:
            return {
                "observation": None,
                "reward": 0.0,
                "done": True,
                "info": {"error": f"unknown task: {task}"},
            }

        try:
            observation = env.reset(payload)
        except TypeError:
            observation = env.reset()

        return {
            "observation": to_jsonable(observation_to_json(observation, env, task)),
            "reward": 0.0,
            "done": False,
            "info": {},
        }
    except Exception as exc:
        return {
            "observation": None,
            "reward": 0.0,
            "done": True,
            "info": {"error": str(exc)},
        }


@app.post("/step/{task}")
def step(task: str, action: Any = Body(...)):
    try:
        env = get_env(task)
        if env is None:
            return {
                "observation": None,
                "reward": 0.0,
                "done": True,
                "info": {"error": f"unknown task: {task}"},
            }

        if env.current_obs is None:
            env.reset()

        action = normalize_action(task, action, env)
        observation, reward, done, info = env.step(action)
        return {
            "observation": observation_to_json(observation, env, task),
            "reward": float(reward),
            "done": bool(done),
            "info": info if isinstance(info, dict) else {"error": str(info)},
        }
    except Exception as exc:
        return {
            "observation": None,
            "reward": 0.0,
            "done": True,
            "info": {"error": str(exc)},
        }


def main() -> None:
    uvicorn.run("server.app:app", host="0.0.0.0", port=7860, reload=False)


if __name__ == "__main__":
    main()
