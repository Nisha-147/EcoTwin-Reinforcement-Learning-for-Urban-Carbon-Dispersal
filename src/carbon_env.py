@'
import numpy as np
import gymnasium as gym
from gymnasium import spaces


class UrbanCarbonEnv(gym.Env):
    """Basic simulation environment for urban carbon emissions and spatial dispersal."""

    metadata = {"render_modes": ["human"]}

    def __init__(self, num_zones: int = 4, max_steps: int = 24):
        super().__init__()
        self.num_zones = num_zones
        self.max_steps = max_steps
        self.current_step = 0

        # Carbon concentration per urban zone
        self.observation_space = spaces.Box(
            low=0.0, high=500.0, shape=(self.num_zones,), dtype=np.float32
        )

        # Mitigation intensity in [0, 1] for each zone (e.g., traffic/emission control)
        self.action_space = spaces.Box(
            low=0.0, high=1.0, shape=(self.num_zones,), dtype=np.float32
        )

        # Simple neighbor coupling matrix for carbon dispersal across zones
        self.dispersal_matrix = np.full((num_zones, num_zones), 0.05, dtype=np.float32)
        np.fill_diagonal(self.dispersal_matrix, 0.0)
        self.carbon_levels = np.zeros(num_zones, dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.carbon_levels = self.np_random.uniform(
            low=40.0, high=120.0, size=(self.num_zones,)
        ).astype(np.float32)
        return self.carbon_levels.copy(), {}

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float32), 0.0, 1.0)
        self.current_step += 1

        # Base hourly emissions reduced by mitigation action
        base_emissions = self.np_random.uniform(5.0, 15.0, size=(self.num_zones,)).astype(
            np.float32
        )
        effective_emissions = base_emissions * (1.0 - 0.6 * action)

        # Spatial dispersal between zones and natural clearing
        spillover = self.dispersal_matrix @ self.carbon_levels
        natural_decay = 0.08 * self.carbon_levels

        self.carbon_levels = np.clip(
            self.carbon_levels + effective_emissions + spillover - natural_decay,
            0.0,
            500.0,
        ).astype(np.float32)

        # Negative mean carbon acts as penalty; lower carbon gives higher reward
        reward = float(-np.mean(self.carbon_levels) - 2.0 * np.sum(action))
        terminated = False
        truncated = self.current_step >= self.max_steps

        return self.carbon_levels.copy(), reward, terminated, truncated, {}
'@ | Set-Content -Path src\carbon_env.py -Encoding UTF8