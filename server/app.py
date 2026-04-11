from typing import Any

from fastapi import Body, FastAPI
from fastapi.middleware.cors import CORSMiddleware

from env.code_env import CodeEnv
from env.data_env import DataEnv
from env.email_env import EmailEnv


# ✅ FIX: add root_path for HF proxy
app = FastAPI(
    title="OpenEnv Hackathon Server",
    root_path=""
)

# ✅ FIX: allow all origins (HF proxy issue)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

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


# ✅ Health check
@app.get("/")
def health():
    return {"status": "ok"}


# 🔥 FINAL FIXED RESET (IMPORTANT)
@app.post("/reset/{task}")
def reset(task: str, payload: dict = Body(default={})):
    try:
        env = get_env(task)

        if env is None:
            return {
                "observation": None,
                "reward": 0.0,
                "done": True,
                "info": {"error": f"unknown task: {task}"}
            }

        # ✅ SAFE RESET CALL
        try:
            observation = env.reset(payload)
        except TypeError:
            observation = env.reset()

        return {
            "observation": to_jsonable(observation),
            "reward": 0.0,
            "done": False,
            "info": {}
        }

    except Exception as exc:
        return {
            "observation": None,
            "reward": 0.0,
            "done": True,
            "info": {"error": str(exc)}
        }


# ✅ STEP endpoint (unchanged)
@app.post("/step/{task}")
def step(task: str, action: Any = Body(...)):
    try:
        env = get_env(task)

        if env is None:
            return {
                "observation": None,
                "reward": 0.0,
                "done": True,
                "info": {"error": f"unknown task: {task}"}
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