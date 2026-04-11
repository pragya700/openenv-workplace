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
        return value.model_dump()
    return value


@app.get("/")
def health():
    try:
        return {"status": "ok"}
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


@app.post("/reset/{task}")
def reset(task: str):
    try:
        env = get_env(task)
        if env is None:
            return {"error": f"unknown task: {task}"}

        observation = env.reset()
        return to_jsonable(observation)
    except Exception as exc:
        return {"error": str(exc)}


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

        if isinstance(action, dict) and set(action) == {"action"}:
            action = action["action"]

        observation, reward, done, info = env.step(action)
        return {
            "observation": to_jsonable(observation),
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
    uvicorn.run("server.app:app", host="0.0.0.0", port=7860)


if __name__ == "__main__":
    main()
