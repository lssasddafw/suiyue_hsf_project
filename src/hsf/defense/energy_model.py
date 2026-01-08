
from typing import Dict
import numpy as np
import zlib
from sklearn.mixture import GaussianMixture


class LayerEnergyModel:
    """
    良性分布建模：
      z_k = [log||v||^2, log Var(v), R_k v] ，其中 R_k ~ N(0, 1/d) 固定。
      对 z_k 拟合 GMM，能量 E_k = -log p(z_k)。
      阈值 τ_k 取能量的 q 分位，支持 EMA 更新。
    """

    def __init__(
        self,
        proj_dim: int = 128,
        quantile_q: float = 0.99,
        gmm_components: int = 2,
        gmm_max_iter: int = 50,
        gmm_reg_covar: float = 1e-6,
    ):
        self.proj_dim = proj_dim
        self.quantile_q = quantile_q
        self.gmm_components = gmm_components
        self.gmm_max_iter = gmm_max_iter
        self.gmm_reg_covar = gmm_reg_covar
        self.proj_mats: Dict[str, np.ndarray] = {}
        self.gmms: Dict[str, GaussianMixture] = {}
        self.thresholds: Dict[str, float] = {}

    def _layer_seed(self, layer_name: str) -> int:
        # Stable, cross-process seed (Python's built-in hash is randomized by default).
        return (zlib.crc32(layer_name.encode("utf-8")) & 0xFFFFFFFF) ^ 0xA5A5A5A5

    def _ensure_proj(self, layer_name: str, dim: int):
        if layer_name in self.proj_mats:
            return
        rng = np.random.RandomState(self._layer_seed(layer_name))
        R = rng.normal(loc=0.0, scale=1.0 / (self.proj_dim ** 0.5), size=(self.proj_dim, dim))
        self.proj_mats[layer_name] = R.astype(np.float64)

    def _build_features(self, layer_name: str, grads: np.ndarray) -> np.ndarray:
        """
        grads: [N, D]
        返回 z: [N, proj_dim + 2]  = [log||v||_2, log Var(v), Rv]
        """
        if grads.ndim != 2:
            raise ValueError("grads must be 2D")
        N, D = grads.shape
        grads = grads.astype(np.float64, copy=False)
        self._ensure_proj(layer_name, D)
        R = self.proj_mats[layer_name]
        proj = grads @ R.T  # [N, proj_dim]
        norm = np.linalg.norm(grads, axis=1) + 1e-12
        var = np.var(grads, axis=1) + 1e-12
        scalars = np.stack([np.log(norm), np.log(var)], axis=1)  # [N, 2]
        Z = np.concatenate([scalars, proj], axis=1)
        return Z

    def fit_layer(self, layer_name: str, grads: np.ndarray):
        Z = self._build_features(layer_name, grads)
        gmm = GaussianMixture(
            n_components=self.gmm_components,
            covariance_type="full",
            max_iter=self.gmm_max_iter,
            reg_covar=self.gmm_reg_covar,
            random_state=0,
        )
        gmm.fit(Z)
        self.gmms[layer_name] = gmm
        logp = gmm.score_samples(Z)
        energy = -logp
        tau = np.quantile(energy, self.quantile_q)
        self.thresholds[layer_name] = float(tau)

    def score_layer(self, layer_name: str, grad_vec: np.ndarray) -> float:
        if layer_name not in self.gmms:
            raise RuntimeError(f"Energy model for layer {layer_name} not fitted")
        gmm = self.gmms[layer_name]
        z = self._build_features(layer_name, grad_vec[None, :])  # [1, d]
        logp = gmm.score_samples(z)[0]
        energy = -float(logp)
        return energy

    def update_threshold_ema(self, layer_name: str, energy: float, beta: float = 0.01):
        if layer_name not in self.thresholds:
            self.thresholds[layer_name] = float(energy)
            return
        self.thresholds[layer_name] = (1 - beta) * self.thresholds[layer_name] + beta * float(energy)
