
import os
import json
from datetime import datetime


class ExperimentLogger:
    def __init__(self, base_dir: str, prefix: str):
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.root = os.path.join(base_dir, f"{prefix}_{ts}")
        os.makedirs(self.root, exist_ok=True)
        self.log_path = os.path.join(self.root, "metrics.jsonl")

    def log(self, metrics: dict) -> None:
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(metrics) + "\n")
