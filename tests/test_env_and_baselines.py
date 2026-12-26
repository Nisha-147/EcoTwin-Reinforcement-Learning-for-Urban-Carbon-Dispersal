import numpy as np

from src.baselines import (
    evaluate_policy,
    threshold_mitigation_policy,
    uniform_mitigation_policy,
    zero_mitigation_policy,
)
from src.carbon_env import UrbanCarbonEnv
from src.data_pipeline import build_dispersal_matrix, generate_synthetic_urban_data
from src.eda_summary import run_eda


def test_env_reset_and_step_shapes():
    env = UrbanCarbonEnv(num_zones=4, max_steps=6)
    obs, info = env.reset(seed=42)
    assert obs.shape == (4,)
    assert isinstance(info, dict)

    action = np.full(4, 0.3, dtype=np.float32)
    next_obs, reward, terminated, truncated, step_info = env.step(action)
    assert next_obs.shape == (4,)
    assert np.isfinite(reward)
    assert not terminated
    assert not truncated
    assert "wind_speed_kmh" in step_info


def test_baselines_and_evaluation():
    env = UrbanCarbonEnv(num_zones=4, max_steps=5)
    for fn in (
        zero_mitigation_policy,
        uniform_mitigation_policy,
        threshold_mitigation_policy,
    ):
        metrics = evaluate_policy(env, fn, episodes=2)
        assert "mean_reward" in metrics
        assert "mean_final_carbon" in metrics
        assert np.isfinite(metrics["mean_reward"])


def test_data_pipeline_and_eda():
    df = generate_synthetic_urban_data(num_zones=4, num_hours=48, seed=7)
    assert len(df) == 4 * 48
    matrix = build_dispersal_matrix(num_zones=4)
    assert matrix.shape == (4, 4)
    assert np.all(np.diag(matrix) == 0.0)

    summary = run_eda(df)
    assert summary["zones"] == 4
    assert len(summary["zone_summary"]) == 4
