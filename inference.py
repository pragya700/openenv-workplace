import os
import time
from env.email_env import EmailEnv
from env.data_env import DataEnv
from env.code_env import CodeEnv

# =========================
# SAFE ENV VARIABLES (CRITICAL FIX)
# =========================
API_BASE_URL = os.getenv("API_BASE_URL", "https://api.openai.com/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "gpt-4.1-mini")

# 🔥 IMPORTANT: never crash if missing
HF_TOKEN = os.getenv("HF_TOKEN")
if HF_TOKEN is None:
    HF_TOKEN = "dummy"

# small delay (prevents reset failure)
time.sleep(2)


def run_env(task_name, env):
    step = 1
    rewards = []
    success = True

    print(f"[START] task={task_name} env=workplace-env model={MODEL_NAME}")

    try:
        obs = env.reset()
        done = False

        while not done:

            # =========================
            # DUMMY ACTIONS
            # =========================
            if task_name == "email_triage":
                action_str = "spam"
            elif task_name == "data_cleaning":
                action_str = "clean"
            else:
                action_str = "fix"

            obs, reward, done, info = env.step(action_str)

            reward_val = float(f"{reward:.2f}")
            rewards.append(reward_val)

            error_msg = info.get("error") if info else None
            error_str = error_msg if error_msg else "null"

            print(f"[STEP] step={step} action={action_str} reward={reward_val:.2f} done={str(done).lower()} error={error_str}")

            step += 1

            # safety stop
            if step > getattr(env, "max_steps", 5):
                success = False
                break

        success = True if rewards and rewards[-1] > 0 else False

    except Exception as e:
        success = False
        print(f"[STEP] step={step} action=error reward=0.00 done=true error={str(e)}")

    finally:
        rewards_str = ",".join([f"{r:.2f}" for r in rewards])
        print(f"[END] success={str(success).lower()} steps={step-1} rewards={rewards_str}")


def main():
    envs = {
        "email_triage": EmailEnv(),
        "data_cleaning": DataEnv(),
        "code_review": CodeEnv()
    }

    for task_name, env in envs.items():
        run_env(task_name, env)


# =========================
# SAFE ENTRY POINT
# =========================
if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"[STEP] step=0 action=error reward=0.00 done=true error={str(e)}")
        print("[END] success=false steps=0 rewards=")