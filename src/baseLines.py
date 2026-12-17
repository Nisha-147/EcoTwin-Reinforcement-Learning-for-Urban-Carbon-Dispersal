@'
import numpy as np


def zero_mitigation_policy(obs: np.ndarray, num_zones: int) -> np.ndarray:
    """Baseline policy that applies zero mitigation action across all zones."""
    return np.zeros(num_zones, dtype=np.float32)


def uniform_mitigation_policy(
    obs: np.ndarray, num_zones: int, level: float = 0.5
) -> np.ndarray:
    """Baseline policy that applies a constant mitigation level to every zone."""
    clipped_level = float(np.clip(level, 0.0, 1.0))
    return np.full(num_zones, clipped_level, dtype=np.float32)


def threshold_mitigation_policy(
    obs: np.ndarray,
    num_zones: int,
    high_threshold: float = 120.0,
    low_threshold: float = 60.0,
) -> np.ndarray:
    """Rule-based policy that scales mitigation when zone carbon crosses thresholds."""
    obs_arr = np.asarray(obs, dtype=np.float32)
    actions = np.zeros(num_zones, dtype=np.float32)

    for idx in range(num_zones):
        level = obs_arr[idx] if idx < len(obs_arr) else 0.0
        if level >= high_threshold:
            actions[idx] = 1.0
        elif level >= low_threshold:
            actions[idx] = 0.5
        else:
            actions[idx] = 0.1

    return actions


def evaluate_policy(env, policy_fn, episodes: int = 5, **policy_kwargs) -> dict:
    """Run episodes on an environment using a given policy function and return summary stats."""
    episode_rewards = []
    mean_final_carbon = []

    for ep in range(episodes):
        obs, _ = env.reset(seed=100 + ep)
        done = False
        total_reward = 0.0
        last_obs = obs

        while not done:
            action = policy_fn(obs, env.num_zones, **policy_kwargs)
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
'@ | Set-Content -Path src\baselines.py -Encoding UTF8