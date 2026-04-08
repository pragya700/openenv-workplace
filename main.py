from env.email_env import EmailEnv
from env.data_env import DataEnv
from env.code_env import CodeEnv

def main():
    # Example run
    env = EmailEnv()
    obs = env.reset()
    print("Initial obs:", obs)
    
    # Simulate actions
    actions = [
        '{"action_type":"classify","parameters":{"email_id":1,"category":"spam"}}',
        '{"action_type":"classify","parameters":{"email_id":2,"category":"important"}}',
        '{"action_type":"classify","parameters":{"email_id":3,"category":"normal"}}',
        '{"action_type":"finish","parameters":{}}'
    ]
    
    for action in actions:
        obs, reward, done, info = env.step(action)
        print(f"Action: {action}, Reward: {reward}, Done: {done}")
        if done:
            break

if __name__ == "__main__":
    main()