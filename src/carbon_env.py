@'
import json
from pathlib import Path
import numpy as np
import gymnasium as gym
from gymnasium import spaces


class UrbanCarbonEnv(gym.Env):
    """Simulation environment for urban carbon emissions, wind clearing, and dispersal."""

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        num_zones: int = 4,
        max_steps: int = 24,
        metadata_path: str = "data/processed/environment_metadata.json",
    ):
        super().__init__()
        self.num_zones = num_zones
        self.max_steps = max_steps
        self.current_step = 0

        self.observation_space = spaces.Box(
            low=0.0, high=500.0, shape=(self.num_zones,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=0.0, high=1.0, shape=(self.num_zones,), dtype=np.float32
        )

        self.dispersal_matrix = self._load_dispersal_matrix(metadata_path, num_zones)
        self.carbon_levels = np.zeros(num_zones, dtype=np.float32)
        self.last_wind_speed = 12.0

    @staticmethod
    def _load_dispersal_matrix(metadata_path: str, num_zones: int) -> np.ndarray:
        path = Path(metadata_path)
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                matrix = np.asarray(data.get("dispersal_matrix", []), dtype=np.float32)
                if matrix.shape == (num_zones, num_zones):
                    return matrix
            except (OSError, ValueError, TypeError):
                pass

        matrix = np.full((num_zones, num_zones), 0.05, dtype=np.float32)
        np.fill_diagonal(matrix, 0.0)
        return matrix

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.last_wind_speed = float(self.np_random.uniform(4.0, 22.0))
        self.carbon_levels = self.np_random.uniform(
            low=40.0, high=120.0, size=(self.num_zones,)
        ).astype(np.float32)
        return self.carbon_levels.copy(), {}

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float32), 0.0, 1.0)
        self.current_step += 1

        self.last_wind_speed = float(np.clip(self.np_random.normal(12.0, 4.0), 1.5, 30.0))
        wind_clearing = float(np.clip(0.05 + 0.004 * self.last_wind_speed, 0.04, 0.20))

        base_emissions = self.np_random.uniform(5.0, 15.0, size=(self.num_zones,)).astype(
            np.float32
        )
        effective_emissions = base_emissions * (1.0 - 0.6 * action)

        spillover = self.dispersal_matrix @ self.carbon_levels
        natural_decay = wind_clearing * self.carbon_levels

        self.carbon_levels = np.clip(
            self.carbon_levels + effective_emissions + spillover - natural_decay,
            0.0,
            500.0,
        ).astype(np.float32)

        reward = float(-np.mean(self.carbon_levels) - 2.0 * np.sum(action))
        terminated = False
        truncated = self.current_step >= self.max_steps

        info = {"wind_speed_kmh": round(self.last_wind_speed, 2)}
        return self.carbon_levels.copy(), reward, terminated, truncated, info
'@ | Set-Content -Path src\carbon_env.py -Encoding UTF8