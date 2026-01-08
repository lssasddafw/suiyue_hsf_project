
from dataclasses import dataclass, field
from typing import Dict, List
import numpy as np


@dataclass
class OnlineStats:
    energies: List[float] = field(default_factory=list)


@dataclass
class OnlineUpdateManager:
    ema_beta: float = 0.05
    shadow_update_interval: int = 5
    shadow_stats: Dict[str, OnlineStats] = field(default_factory=dict)
    primary_stats: Dict[str, OnlineStats] = field(default_factory=dict)
    step: int = 0

    def observe(self, layer_name: str, energy: float, accepted: bool):
        if not accepted:
            return
        stats = self.shadow_stats.setdefault(layer_name, OnlineStats())
        stats.energies.append(float(energy))

    def maybe_promote(self):
        self.step += 1
        if self.step % self.shadow_update_interval != 0:
            return
        for layer, shadow in self.shadow_stats.items():
            if not shadow.energies:
                continue
            mean_shadow = float(np.mean(shadow.energies))
            primary = self.primary_stats.setdefault(layer, OnlineStats())
            if primary.energies:
                mean_primary = float(np.mean(primary.energies))
            else:
                mean_primary = mean_shadow
            new_mean = self.ema_beta * mean_shadow + (1 - self.ema_beta) * mean_primary
            primary.energies = [new_mean]
        self.shadow_stats = {}
