@'
import argparse
import csv
import json
from pathlib import Path
from typing import Callable, Optional
import numpy as np
from stable_baselines3 import PPO

from src.baselines import (
    threshold_mitigation_policy,
    uniform_mitigation_policy,
    zero_mitigation_policy,
)
from src.carbon_env import UrbanCarbonEnv


def rollout_policy(
    env: UrbanCarbonEnv,
    policy_name: str,
    policy_fn: Callable,
    episodes: int = 10,
    seed_offset: int = 300,
) -> tuple[dict, list[dict]]:
    """Run multiple episodes and return summary stats plus per-episode records."""
    records = []
    rewards = []
    final_carbons = []
    mean_carbons = []

    for ep in range(episodes):
        obs, _ = env.reset(seed=seed_offset + ep)
        done = False
        total_reward = 0.0
        step_carbons = []
        last_obs = obs

        while not done:
            action = policy_fn(obs)
            obs, reward, terminated, truncated, _ = env.step(action)
            total_reward += float(reward)
            step_carbons.append(float(np.mean(obs)))
            last_obs = obs
            done = terminated or truncated

        ep_final_carbon = float(np.mean(last_obs))
        ep_mean_carbon = float(np.mean(step_carbons)) if step_carbons else ep_final_carbon

        rewards.append(total_reward)
        final_carbons.append(ep_final_carbon)
        mean_carbons.append(ep_mean_carbon)

        records.append(
            {
                "policy": policy_name,
                "episode": ep + 1,
                "total_reward": round(total_reward, 4),
                "mean_carbon": round(ep_mean_carbon, 4),
                "final_carbon": round(ep_final_carbon, 4),
            }
        )

    summary = {
        "policy": policy_name,
        "episodes": episodes,
        "mean_reward": round(float(np.mean(rewards)), 4),
        "std_reward": round(float(np.std(rewards)), 4),
        "mean_carbon": round(float(np.mean(mean_carbons)), 4),
        "mean_final_carbon": round(float(np.mean(final_carbons)), 4),
    }
    return summary, records


def main():
    parser = argparse.ArgumentParser(description="Evaluate EcoTwin policies and save metrics")
    parser.add_argument("--num-zones", type=int, default=4)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--model-path", type=str, default="models/ppo_ecotwin.zip")
    parser.add_argument("--output-dir", type=str, default="reports")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    env = UrbanCarbonEnv(num_zones=args.num_zones)

    policies: list[tuple[str, Callable]] = [
        ("zero_mitigation", lambda obs: zero_mitigation_policy(obs, env.num_zones)),
        ("uniform_0.5", lambda obs: uniform_mitigation_policy(obs, env.num_zones, level=0.5)),
        ("threshold", lambda obs: threshold_mitigation_policy(obs, env.num_zones)),
    ]

    model_file = Path(args.model_path)
    loaded_model: Optional[PPO] = None
    if model_file.exists():
        loaded_model = PPO.load(str(model_file))
        policies.append(
            ("ppo", lambda obs, m=loaded_model: m.predict(obs, deterministic=True)[0])
        )

    summaries = []
    all_records = []

    for name, fn in policies:
        summary, records = rollout_policy(env, name, fn, episodes=args.episodes)
        summaries.append(summary)
        all_records.extend(records)

    summary_path = output_dir / "evaluation_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2)

    csv_path = output_dir / "episode_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["policy", "episode", "total_reward", "mean_carbon", "final_carbon"],
        )
        writer.writeheader()
        writer.writerows(all_records)

    print(f"Saved summary to {summary_path} and episode metrics to {csv_path}")


if __name__ == "__main__":
    main()
'@ | Set-Content -Path src\evaluate.py -Encoding UTF8