@'
import argparse
from pathlib import Path
import numpy as np
from stable_baselines3 import PPO

from src.baselines import (
    evaluate_policy,
    threshold_mitigation_policy,
    uniform_mitigation_policy,
    zero_mitigation_policy,
)
from src.carbon_env import UrbanCarbonEnv


def evaluate_ppo_model(model: PPO, env: UrbanCarbonEnv, episodes: int = 5) -> dict:
    """Evaluate a trained PPO policy on UrbanCarbonEnv."""
    episode_rewards = []
    mean_final_carbon = []

    for ep in range(episodes):
        obs, _ = env.reset(seed=200 + ep)
        done = False
        total_reward = 0.0
        last_obs = obs

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            total_reward += float(reward)
            last_obs = obs
            done = terminated or truncated

        episode_rewards.append(total_reward)
        mean_final_carbon.append(float(np.mean(last_obs)))

    return {
        "mean_reward": float(np.mean(episode_rewards)),
        "std_reward": float(np.std(episode_rewards)),
        "mean_final_carbon": float(np.mean(mean_final_carbon)),
    }


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate PPO on UrbanCarbonEnv")
    parser.add_argument("--timesteps", type=int, default=10000)
    parser.add_argument("--num-zones", type=int, default=4)
    parser.add_argument("--output-dir", type=str, default="models")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_env = UrbanCarbonEnv(num_zones=args.num_zones)
    eval_env = UrbanCarbonEnv(num_zones=args.num_zones)

    model = PPO("MlpPolicy", train_env, verbose=1)
    model.learn(total_timesteps=args.timesteps)

    model_path = output_dir / "ppo_ecotwin"
    model.save(str(model_path))

    results = {
        "zero_mitigation": evaluate_policy(eval_env, zero_mitigation_policy),
        "uniform_0.5": evaluate_policy(eval_env, uniform_mitigation_policy, level=0.5),
        "threshold": evaluate_policy(eval_env, threshold_mitigation_policy),
        "ppo": evaluate_ppo_model(model, eval_env),
    }

    print("\n=== Evaluation Summary ===")
    for name, metrics in results.items():
        print(
            f"{name}: mean_reward={metrics['mean_reward']:.2f}, "
            f"std={metrics['std_reward']:.2f}, "
            f"final_carbon={metrics['mean_final_carbon']:.2f}"
        )


if __name__ == "__main__":
    main()
'@ | Set-Content -Path src\train_rl.py -Encoding UTF8