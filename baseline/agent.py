from pathlib import Path
import json
import numpy as np
from helpers import Policy
from rescue_run.env.training_v2_adapter import TrainingV2ActionAdapter

class Agent:
    def __init__(self, config):
        self.policy = self.load_policy(config)
        self.adapter = TrainingV2ActionAdapter(self.policy, config)

    def load_policy(self, config):
        root = Path(__file__).resolve().parent / "best_weights"
        meta = json.loads((root / "config.json").read_text(encoding="utf-8"))
        with np.load(root / "model.bin", allow_pickle=False) as archive:
            params = {name: archive[name] for name in archive.files}
        if {key:list(a.shape) for key,a in params.items()} != meta["shapes"]:
            raise ValueError("Model shape mismatch")
        return Policy(params)

    def reset(self):
        self.adapter.reset()
        self.policy.reset()

    def act(self, observation):
        return self.adapter.act(observation)
