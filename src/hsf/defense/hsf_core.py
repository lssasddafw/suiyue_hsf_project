# src/hsf/defense/hsf_core.py

import bisect
from collections import OrderedDict, deque
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import copy
import numpy as np
import zlib
import torch
import torch.nn as nn
import torch.nn.functional as F

from .boundary import compute_layer_scores, map_layer_to_block, find_boundary


def _rescale_like(g_new: torch.Tensor, g_ref: torch.Tensor, max_ratio: float = 1.2, eps: float = 1e-12) -> torch.Tensor:
    """
    Rescale g_new to avoid exploding relative to g_ref.
    Only caps the *upper* norm ratio; it does not scale gradients up when g_new is too small.
    """
    ref = g_ref.norm(p=2)
    new = g_new.norm(p=2)
    if ref < eps or new < eps:
        return g_new
    max_allowed = ref * max_ratio
    if new > max_allowed:
        return g_new * (max_allowed / new)
    return g_new

class HSFDefense:
    """
    Hierarchical Security Framework (HSF) core.
    Block-level grouping is enforced:
      stem | layer1 | layer2 | layer3 | layer4 | head
    Boundary is defined on blocks; G = groups before boundary, S = from boundary onwards.
    """

    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        boundary_lambda_c: float,
        proj_dim: int,
        quantile_q: float,
        gmm_components: int,
        gmm_max_iter: int,
        ema_beta: float,
        shadow_update_interval: int,
        inertia_gamma: float = 0.1,
        inertia_beta: float = 1.0,
        inertia_buffer: float = 0.1,
        repair_lambda: float = 0.5,
        special_eta_min: float = 0.0,
        special_eta_min_head: Optional[float] = None,
        special_eta_head_mult: float = 1.0,
        trusted_maxlen: int = 200,
        trusted_outlier_alpha: float = 0.05,
        kl_rho: float = 0.5,
        kl_samples: int = 128,
        threshold_eta: float = 0.05,
        proto_xi_scale: float = 1.0,
        mode: str = "full",
        random_boundary_seed: Optional[int] = None,
        boundary_block: Optional[str] = None,
        enforce_interval: int = 1,
        energy_backend: str = "gmm",
        stats_collect_interval: int = 10,
        special_energy_cap: float = 0.3,
        special_repair_blocks: Optional[List[str]] = None,
        special_eta_boundary_mult: float = 1.0,
        cos_sigma_floor: float = 0.05,
        special_cos_cap: float = 1.0,
    ) -> None:
        self.model = model
        self.device = device

        self.boundary_lambda_c = float(boundary_lambda_c)
        self.proj_dim = int(proj_dim)
        self.quantile_q = float(quantile_q)
        self.gmm_components = int(gmm_components)
        self.gmm_max_iter = int(gmm_max_iter)

        self.ema_beta = float(ema_beta)
        self.shadow_update_interval = int(shadow_update_interval)
        self.inertia_gamma = float(inertia_gamma)  # γ_k 最小缩放
        self.inertia_beta = float(inertia_beta)    # β_k 缩放斜率
        self.inertia_buffer = float(inertia_buffer)  # Δ_k 缓冲带宽
        self.repair_lambda = float(repair_lambda)  # λ_k for special layer mixing
        self.special_eta_min = float(special_eta_min)
        self.special_eta_min_head = (
            float(special_eta_min)
            if special_eta_min_head is None
            else float(special_eta_min_head)
        )
        self.special_eta_head_mult = float(special_eta_head_mult)
        self.trusted_maxlen = int(trusted_maxlen)
        self.trusted_outlier_alpha = float(trusted_outlier_alpha)
        self.kl_rho = float(kl_rho)
        self.kl_samples = int(kl_samples)
        self.threshold_eta = float(threshold_eta)
        self.proto_xi_scale = float(proto_xi_scale)
        self.enforce_interval = max(1, int(enforce_interval))
        self.energy_backend = str(energy_backend).lower().strip()
        if self.energy_backend not in {"gmm", "stats"}:
            raise ValueError(f"Unknown energy_backend: {energy_backend!r} (expected 'gmm' or 'stats')")
        self.stats_collect_interval = int(stats_collect_interval)
        self.special_energy_cap = float(np.clip(float(special_energy_cap), 0.0, 1.0))
        self.special_repair_blocks: Optional[Set[str]] = (
            None if special_repair_blocks is None else {str(b) for b in special_repair_blocks}
        )
        self.special_eta_boundary_mult = float(np.clip(float(special_eta_boundary_mult), 0.0, 1.0))
        self.cos_sigma_floor = float(max(float(cos_sigma_floor), 1e-6))
        self.special_cos_cap = float(np.clip(float(special_cos_cap), 0.0, 1.0))

        self.mode = mode.lower()
        self.random_boundary_seed = random_boundary_seed
        if self.mode not in {"full", "global_reject", "global_repair", "random_boundary"}:
            raise ValueError(f"Unknown HSF mode: {self.mode}")

        # Mode wiring (kept minimal; used by ablation scripts):
        # - full: scale(shared)+scale(special)+repair(special)
        # - global_reject: scale(shared)+scale(special), no repair
        # - global_repair: repair(special), no scaling
        # - random_boundary: same as full but boundary is randomized (unless explicitly set)
        self.enable_shared_scale = True
        self.enable_special_scale = True
        self.enable_special_repair = True
        if self.mode == "global_reject":
            self.enable_special_repair = False
        elif self.mode == "global_repair":
            self.enable_shared_scale = False
            self.enable_special_scale = False

        # 默认按 ResNet 分组，遇到 VGG 会在构建映射时替换 block_order
        self.block_order = ["stem", "layer1", "layer2", "layer3", "layer4", "head"]
        self.boundary_block = boundary_block

        # mapping: block -> list of parameter names
        self.layer_param_names: "OrderedDict[str, List[str]]" = self._build_block_param_mapping()
        # Cached block dimensions (flattened grad length), used by fast stats backend.
        self.block_dims: Dict[str, int] = self._build_block_dims()
        # Deterministic per-block sampling plan for stats backend (avoids scanning full gradients).
        self.stats_sample_coords: Dict[str, List[Tuple[str, int]]] = self._build_stats_sample_coords()
        self.boundary_index: Optional[int] = None
        self.general_layers: List[str] = []
        self.special_layers: List[str] = []
        self.shared_layers: List[str] = []  # alias for general_layers

        self.energy_model: Optional[Any] = None
        self.energy_thresholds: Dict[str, float] = {}
        self.prototypes: Dict[str, List[np.ndarray]] = {}
        # Fast stats backend (no sklearn): per-block z=(log||g||, log mean(g^2)) Gaussian stats.
        self.stats_mu: Dict[str, np.ndarray] = {}
        self.stats_sigma: Dict[str, np.ndarray] = {}
        # Sliding-window buffers for stats backend online refresh.
        # Each entry is z = [log||g||, log mean(g^2)].
        self.stats_z_buffers: Dict[str, "deque[np.ndarray]"] = {}
        # Special-block cosine deviation statistics (fit from clean batches only).
        self.cos_mu: Dict[str, float] = {}
        self.cos_sigma: Dict[str, float] = {}
        self.cos_thresholds: Dict[str, float] = {}
        # Per-parameter prototypes for special blocks (torch tensors on device).
        self.proto_params: Dict[str, Dict[str, torch.Tensor]] = {}
        self.lambda_budgets: Dict[str, float] = {}   # λ_k for general layers
        self.epsilons: Dict[str, float] = {}         # ε_k for special layers
        self.trusted_buffers: Dict[str, List[np.ndarray]] = {}
        self._step = 0
        # Shadow copies for EMA smoothing
        self.shadow_thresholds: Dict[str, float] = {}
        self.shadow_prototypes: Dict[str, List[np.ndarray]] = {}
        self.shadow_epsilons: Dict[str, float] = {}
        self.shadow_gmms: Dict[str, Dict[str, np.ndarray]] = {}

        # Per-epoch audit counters (consumed by the training loop for debugging/diagnostics).
        self.reset_audit()

        # Per-step bookkeeping (used to optionally synchronize optimizer state like momentum buffers).
        self._last_block_scale_factors: Dict[str, float] = {}
        self._last_block_repair_strength: Dict[str, float] = {}

    def _block_seed(self, name: str) -> int:
        # Stable, cross-process seed (Python's built-in hash is randomized).
        return (zlib.crc32(name.encode("utf-8")) & 0xFFFFFFFF) ^ 0xC0FFEE

    def _build_block_dims(self) -> Dict[str, int]:
        names_to_params = dict(self.model.named_parameters())
        dims: Dict[str, int] = {}
        for block, param_names in self.layer_param_names.items():
            d = 0
            for pname in param_names:
                p = names_to_params.get(pname, None)
                if p is None:
                    continue
                d += int(p.numel())
            dims[block] = int(d)
        return dims

    def _build_stats_sample_coords(self) -> Dict[str, List[Tuple[str, int]]]:
        """
        Pre-sample a small, fixed set of gradient coordinates per block for the stats backend.

        This avoids scanning full gradients on every step while still providing a stable,
        reproducible feature embedding.
        """
        if self.proj_dim <= 0:
            return {b: [] for b in self.layer_param_names.keys()}

        names_to_params = dict(self.model.named_parameters())
        coords: Dict[str, List[Tuple[str, int]]] = {}

        for block, param_names in self.layer_param_names.items():
            spans: List[Tuple[str, int]] = []  # (pname, end_offset)
            total = 0
            for pname in param_names:
                p = names_to_params.get(pname, None)
                if p is None:
                    continue
                n = int(p.numel())
                if n <= 0:
                    continue
                total += n
                spans.append((pname, total))

            if total <= 0 or not spans:
                coords[block] = []
                continue

            k = min(int(self.proj_dim), total)
            rng = np.random.RandomState(self._block_seed(f"stats:{block}"))
            # No replacement: keep features diverse.
            sampled = np.asarray(rng.choice(total, size=k, replace=False), dtype=np.int64)
            sampled.sort()

            ends = [end for _, end in spans]
            block_coords: List[Tuple[str, int]] = []
            for idx in sampled.tolist():
                j = int(bisect.bisect_right(ends, idx))
                pname, _end = spans[j]
                start = 0 if j == 0 else spans[j - 1][1]
                local = int(idx - start)
                block_coords.append((pname, local))

            coords[block] = block_coords

        return coords

    def reset_audit(self) -> None:
        self._audit: Dict[str, float] = {
            "calls": 0.0,
            "skipped_by_interval": 0.0,
            "stats_refreshed": 0.0,
            "momentum_scaled": 0.0,
            "momentum_zeroed": 0.0,
            "blocks_total": 0.0,
            "blocks_anomalous": 0.0,
            "shared_total": 0.0,
            "shared_anomalous": 0.0,
            "shared_scaled": 0.0,
            "special_total": 0.0,
            "special_anomalous": 0.0,
            "special_scaled": 0.0,
            "special_repaired": 0.0,
            "cos_dev_sum": 0.0,
            "cos_dev_max": float("-inf"),
            "energy_sum": 0.0,
            "energy_max": float("-inf"),
        }
        # Per-block audit (small dicts; safe to log into metrics.jsonl)
        self._audit_blocks_total: Dict[str, float] = {}
        self._audit_blocks_anomalous: Dict[str, float] = {}
        self._audit_blocks_scaled: Dict[str, float] = {}
        self._audit_blocks_repaired: Dict[str, float] = {}

    def _apply_optimizer_momentum(self, optimizer: Optional[object]) -> None:
        """
        Synchronize optimizer momentum buffers with HSF gradient edits.

        Motivation: even if we sanitize p.grad, SGD momentum may still carry stale directions,
        which can keep pushing parameters toward malicious updates.

        - If a block was scaled: scale its momentum_buffer by the same factor.
        - If a block was repaired: damp (or clear) its momentum_buffer to avoid stale directions.
        """
        if optimizer is None:
            return

        state = getattr(optimizer, "state", None)
        if state is None:
            return

        names_to_params = dict(self.model.named_parameters())
        scaled = 0
        zeroed = 0

        # 1) Apply multiplicative scaling (if any)
        for block, scale in self._last_block_scale_factors.items():
            s = float(scale)
            if abs(s - 1.0) < 1e-8:
                continue
            for pname in self.layer_param_names.get(block, []):
                p = names_to_params.get(pname, None)
                if p is None:
                    continue
                st = state.get(p, None)
                if not st:
                    continue
                buf = st.get("momentum_buffer", None)
                if buf is None:
                    continue
                try:
                    buf.mul_(s)
                    scaled += 1
                except Exception:
                    continue

        # 2) Damp/clear momentum for repaired blocks (direction may have changed)
        for block, eta in self._last_block_repair_strength.items():
            e = float(eta)
            if e <= 0.0:
                continue
            for pname in self.layer_param_names.get(block, []):
                p = names_to_params.get(pname, None)
                if p is None:
                    continue
                st = state.get(p, None)
                if not st:
                    continue
                buf = st.get("momentum_buffer", None)
                if buf is None:
                    continue
                try:
                    if e >= 0.5:
                        buf.zero_()
                        zeroed += 1
                    else:
                        buf.mul_(max(0.0, 1.0 - e))
                        scaled += 1
                except Exception:
                    continue

        self._audit["momentum_scaled"] += float(scaled)
        self._audit["momentum_zeroed"] += float(zeroed)

    def consume_audit(self) -> Dict[str, float]:
        a = dict(self._audit)
        blocks_total = a.get("blocks_total", 0.0)
        if blocks_total > 0:
            a["energy_mean"] = a.get("energy_sum", 0.0) / blocks_total
        else:
            a["energy_mean"] = 0.0
            a["energy_max"] = 0.0

        def _rate(num_key: str, den_key: str) -> float:
            den = a.get(den_key, 0.0)
            if den <= 0:
                return 0.0
            return a.get(num_key, 0.0) / den

        a["shared_anomaly_rate"] = _rate("shared_anomalous", "shared_total")
        a["special_anomaly_rate"] = _rate("special_anomalous", "special_total")
        a["special_repair_rate"] = _rate("special_repaired", "special_total")
        if a.get("special_total", 0.0) > 0:
            a["cos_dev_mean"] = a.get("cos_dev_sum", 0.0) / max(a.get("special_total", 1.0), 1.0)
        else:
            a["cos_dev_mean"] = 0.0
            a["cos_dev_max"] = 0.0

        # Avoid propagating -inf when cosine audit is unused.
        if not np.isfinite(a.get("cos_dev_max", 0.0)):
            a["cos_dev_max"] = 0.0

        # Attach per-block diagnostics.
        a["blocks_total_by_name"] = dict(self._audit_blocks_total)
        a["blocks_anomalous_by_name"] = dict(self._audit_blocks_anomalous)
        a["blocks_scaled_by_name"] = dict(self._audit_blocks_scaled)
        a["blocks_repaired_by_name"] = dict(self._audit_blocks_repaired)
        # Derived per-block rates (helpful for quickly spotting "everything anomalous" failure modes).
        block_rates: Dict[str, float] = {}
        for b, tot in self._audit_blocks_total.items():
            if tot <= 0:
                continue
            block_rates[b] = float(self._audit_blocks_anomalous.get(b, 0.0) / tot)
        a["blocks_anomaly_rate_by_name"] = block_rates

        self.reset_audit()

        def _normalize(v: Any) -> Any:
            if isinstance(v, (float, int, np.floating, np.integer)):
                return float(v)
            if isinstance(v, dict):
                out: Dict[str, float] = {}
                for kk, vv in v.items():
                    try:
                        out[str(kk)] = float(vv)
                    except Exception:
                        continue
                return out
            return v

        return {k: _normalize(v) for k, v in a.items()}

    # ------------------------------------------------------------------ #
    # Boundary init and grouping
    # ------------------------------------------------------------------ #
    def initialize_boundary(
        self,
        train_loader,
        num_batches: int = 10,
        boundary_block: Optional[str] = None,
    ) -> None:
        """
        Set boundary at block level.
        If boundary_block is provided (or preset in __init__), use it.
        Otherwise, compute block scores and pick a boundary via change-point detection (SSP rule).
        G = blocks before boundary; S = blocks from boundary (inclusive).
        """
        layer_order: List[str] = list(self.layer_param_names.keys())
        if not layer_order:
            raise RuntimeError("HSFDefense.layer_param_names is empty; no parameters to group.")

        scores = None
        chosen_block = boundary_block or self.boundary_block

        if chosen_block is None and self.mode == "random_boundary":
            rng = np.random.default_rng(int(self.random_boundary_seed or 0))
            if any(b.startswith("block") for b in layer_order):  # VGG
                allowed = [b for b in layer_order if b.startswith("block")]
            else:  # ResNet/default
                allowed = [b for b in layer_order if b in {"layer1", "layer2", "layer3", "layer4"}]
            if not allowed:
                allowed = layer_order[:]
            if len(allowed) >= 3:
                allowed = allowed[1:-1]
            chosen_block = str(rng.choice(np.asarray(allowed, dtype=object)))

        if chosen_block is None:
            # need block scores to decide automatically
            self.model.eval()
            with torch.enable_grad():
                scores = compute_layer_scores(
                    model=self.model,
                    layer_param_names=self.layer_param_names,
                    dataloader=train_loader,
                    device=self.device,
                    lambda_c=self.boundary_lambda_c,
                    max_batches=num_batches,
                )

            # 限制候选边界：ResNet 仅 layer2-4；VGG 仅 block2-5；其它保持原顺序但跳过 stem/head
            if any(b.startswith("block") for b in layer_order):  # VGG
                allowed = [b for b in layer_order if b.startswith("block")]
            else:  # ResNet/default
                allowed = [b for b in layer_order if b in {"stem", "layer1", "layer2", "layer3", "layer4"}]
            if not allowed:
                # fallback: 使用末尾 trunk
                chosen_block = layer_order[-1]
            else:
                candidate_scores = OrderedDict((b, scores.get(b, 0.0)) for b in allowed)
                chosen_block = find_boundary(candidate_scores)
                if len(allowed) >= 3:
                    # Avoid degenerate boundaries at the two ends of the trunk.
                    if chosen_block == allowed[0]:
                        chosen_block = allowed[1]
                    elif chosen_block == allowed[-1]:
                        chosen_block = allowed[-2]

        if chosen_block not in layer_order:
            raise ValueError(f"boundary_block '{chosen_block}' not in grouped blocks {layer_order}")

        self.boundary_block = chosen_block
        self.boundary_index = layer_order.index(chosen_block)
        self.general_layers = layer_order[: self.boundary_index]
        self.special_layers = layer_order[self.boundary_index :]
        self.shared_layers = self.general_layers

        print(
            f"[HSF] initialize_boundary: boundary_block={self.boundary_block}, "
            f"boundary_index={self.boundary_index}, "
            f"|G|={len(self.general_layers)}, |S|={len(self.special_layers)}"
        )

    def get_layer_groups(self) -> Tuple[List[str], List[str]]:
        if self.boundary_index is None:
            raise RuntimeError("HSF boundary not initialized; call initialize_boundary first.")
        return self.general_layers, self.special_layers

    # ------------------------------------------------------------------ #
    # Gradient collection / energy model
    # ------------------------------------------------------------------ #
    def iter_layer_grads(self) -> Iterable[Tuple[str, np.ndarray]]:
        """
        Iterate block-level gradients: (block_name, flat_grad_vector).
        """
        names_to_params = dict(self.model.named_parameters())

        for layer_name, param_names in self.layer_param_names.items():
            vecs = []
            for pname in param_names:
                p = names_to_params.get(pname, None)
                if p is None or p.grad is None:
                    continue
                vecs.append(p.grad.detach().cpu().view(-1))
            if not vecs:
                continue
            g = torch.cat(vecs, dim=0)
            yield layer_name, g.numpy().astype(np.float64)

    def fit_benign_distributions(self, benign_grad_samples: Dict[str, List[np.ndarray]]) -> None:
        """
        Fit per-block energy models using collected benign gradients.
        """
        if self.energy_backend != "gmm":
            raise RuntimeError(
                "fit_benign_distributions() is only supported for energy_backend='gmm'. "
                "For energy_backend='stats', use fit_from_loader(...) to build per-parameter prototypes."
            )
        # Lazy import to avoid importing sklearn in runs that don't use the GMM backend.
        from .energy_model import LayerEnergyModel

        self.energy_model = LayerEnergyModel(
            proj_dim=self.proj_dim,
            gmm_components=self.gmm_components,
            gmm_max_iter=self.gmm_max_iter,
        )

        self.energy_thresholds.clear()
        self.prototypes.clear()
        self.lambda_budgets.clear()
        self.epsilons.clear()

        for layer_name, samples in benign_grad_samples.items():
            if not samples or len(samples) < 2:
                print(f"[HSF] Skip block {layer_name}: too few benign samples ({len(samples)})")
                continue

            X = np.stack(samples, axis=0).astype(np.float64)
            # λ_k: norms quantile（惯性预算）
            norms = np.linalg.norm(X, axis=1)
            self.lambda_budgets[layer_name] = float(np.quantile(norms, self.quantile_q))

            self.energy_model.fit_layer(layer_name, X)

            proto = X.mean(axis=0)
            self.prototypes[layer_name] = [proto]

            # ε_k: prototype distance quantile（可修复半径），基于最近原型
            dists = np.linalg.norm(X - proto, axis=1)
            self.epsilons[layer_name] = float(np.quantile(dists, self.quantile_q))

            energies = np.asarray(
                [self.energy_model.score_layer(layer_name, X[i]) for i in range(X.shape[0])],
                dtype=np.float64,
            )
            tau = float(np.quantile(energies, self.quantile_q))
            self.energy_thresholds[layer_name] = tau
            # 同步初始化内部 energy_model 阈值
            self.energy_model.thresholds[layer_name] = tau
            self.trusted_buffers[layer_name] = []
            # shadow init
            self.shadow_thresholds[layer_name] = tau
            self.shadow_epsilons[layer_name] = self.epsilons[layer_name]
            self.shadow_prototypes[layer_name] = list(self.prototypes[layer_name])
            gmm = self.energy_model.gmms[layer_name]
            self.shadow_gmms[layer_name] = {
                "weights": gmm.weights_.copy(),
                "means": gmm.means_.copy(),
                "covariances": gmm.covariances_.copy(),
                "precisions_cholesky": gmm.precisions_cholesky_.copy(),
            }

            print(
                f"[HSF] Fit block {layer_name}: N={X.shape[0]}, "
                f"dim={X.shape[1]}, tau(q={self.quantile_q})={tau:.4f}"
            )

    def fit_from_loader(self, dataloader, num_batches: int = 8) -> None:
        """
        Fit benign statistics/prototypes from a clean dataloader.

        - energy_backend='stats': fast, GPU-friendly fitting (no sklearn, no dense projection).
        - energy_backend='gmm': collects flat gradients and fits LayerEnergyModel.
        """
        if self.boundary_index is None:
            raise RuntimeError("HSF boundary not initialized; call initialize_boundary first.")

        num_batches = int(num_batches)
        if num_batches <= 0:
            raise ValueError(f"num_batches must be positive (got {num_batches})")

        if self.energy_backend == "stats":
            self._fit_stats_from_loader(dataloader, num_batches=num_batches)
            return

        benign_grads: Dict[str, List[np.ndarray]] = {layer: [] for layer in self.layer_param_names.keys()}
        self.model.train()
        train_iter = iter(dataloader)

        for _ in range(num_batches):
            try:
                x, y = next(train_iter)
            except StopIteration:
                train_iter = iter(dataloader)
                x, y = next(train_iter)

            x = x.to(self.device)
            y = y.to(self.device)
            self.model.zero_grad(set_to_none=True)
            logits = self.model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            for layer_name, g_vec in self.iter_layer_grads():
                benign_grads[layer_name].append(g_vec.copy())

        self.fit_benign_distributions(benign_grads)

    def enforce(self, optimizer: Optional[object] = None) -> None:
        """
        Apply HSF: shared layers inertia scaling by energy; special layers interpolate to prototype and rescale.
        """
        if not self.layer_param_names or not self.energy_thresholds:
            return

        # Reset per-step bookkeeping so optimizer sync only reflects the current enforce() call.
        self._last_block_scale_factors.clear()
        self._last_block_repair_strength.clear()

        self._audit["calls"] += 1.0
        # å‡é¢‘åˆ©ç”¨é˜²å¾¡ï¼Œé˜²æ­¢æ¯ä¸ª batch åšé‡?é‡è®¡ç®—
        if (self._step % self.enforce_interval) != 0:
            self._audit["skipped_by_interval"] += 1.0
            self._step += 1
            return

        if self.energy_backend == "stats":
            self._enforce_stats()
            self._apply_optimizer_momentum(optimizer)
            self._step += 1
            return

        if self.energy_model is None:
            return

        for layer_name in self.layer_param_names.keys():
            flat_grad = self._flatten_layer_grad(layer_name)
            if flat_grad is None or flat_grad.numel() == 0:
                continue

            g_vec = flat_grad.detach().cpu().numpy().astype(np.float64)
            g_applied = g_vec

            if layer_name in self.shared_layers:
                if layer_name not in self.energy_thresholds:
                    continue
                tau = self.energy_thresholds[layer_name]
                delta = self.inertia_buffer
                energy = self.energy_model.score_layer(layer_name, g_vec)
                # æµ…åŠ›ç¼©æ”¾ï¼šä¸?è®¸æ¢¯åº¦è¢«è¿‡åº¦ç‰µæ‹‰ä¸‹æ¥ï¼Œä¿è¯å¯å­¦æ€§
                min_scale = max(float(self.inertia_gamma), 0.05)
                if energy <= tau:
                    g_applied = g_vec
                elif not self.enable_shared_scale:
                    g_applied = g_vec
                elif energy <= tau + delta:
                    scale_raw = 1.0 - self.inertia_beta * (energy - tau) / max(delta, 1e-8)
                    scale = float(np.clip(scale_raw, min_scale, 1.0))
                    self._scale_layer_grad(layer_name, scale)
                    g_applied = g_vec * scale
                else:
                    scale = min_scale
                    self._scale_layer_grad(layer_name, scale)
                    g_applied = g_vec * scale
                if self.ema_beta > 0:
                    self.energy_model.update_threshold_ema(layer_name, energy, beta=self.ema_beta)
            elif layer_name in self.special_layers:
                if self.special_repair_blocks is not None and layer_name not in self.special_repair_blocks:
                    g_applied = g_vec
                else:
                    protos = self.prototypes.get(layer_name, None)
                    eps = self.epsilons.get(layer_name, None)
                    if not protos or eps is None or layer_name not in self.energy_thresholds:
                        g_applied = g_vec
                    else:
                        tau = self.energy_thresholds[layer_name]
                        delta = self.inertia_buffer
                        energy = self.energy_model.score_layer(layer_name, g_vec) if self.energy_model else 0.0

                        dists_proto = [float(np.linalg.norm(g_vec - p)) for p in protos]
                        idx_star = int(np.argmin(dists_proto))
                        p_star = protos[idx_star]
                        dist = dists_proto[idx_star]
                        g_proj = p_star
                        if dist > eps and dist > 0:
                            g_proj = p_star + (g_vec - p_star) * (eps / dist)

                        if energy <= tau:
                            g_applied = g_vec
                        elif not self.enable_special_repair:
                            if not self.enable_special_scale:
                                g_applied = g_vec
                            else:
                                min_scale_special = max(min_scale * 0.5, 0.02)
                                if energy <= tau + delta:
                                    scale_raw = 1.0 - self.inertia_beta * (energy - tau) / max(delta, 1e-8)
                                    scale = float(np.clip(scale_raw, min_scale_special, 1.0))
                                else:
                                    scale = float(min_scale_special)
                                self._scale_layer_grad(layer_name, scale)
                                g_applied = g_vec * scale
                        elif energy <= tau + delta:
                            mix = float(np.clip(self.repair_lambda, 0.0, 1.0))
                            if self.boundary_block is not None and layer_name == self.boundary_block:
                                mix = float(np.clip(mix * float(self.special_eta_boundary_mult), 0.0, 1.0))
                            g_new = (1.0 - mix) * g_vec + mix * g_proj
                            g_applied_t = _rescale_like(
                                torch.from_numpy(g_new),
                                torch.from_numpy(g_vec),
                                max_ratio=1.5,
                            )
                            g_applied = g_applied_t.numpy()
                            self._set_layer_grad_from_vec(layer_name, g_applied)
                            self._last_block_repair_strength[layer_name] = max(
                                float(self._last_block_repair_strength.get(layer_name, 0.0)),
                                float(mix),
                            )
                        else:
                            eta = 0.1
                            if self.boundary_block is not None and layer_name == self.boundary_block:
                                eta = float(np.clip(float(eta) * float(self.special_eta_boundary_mult), 0.0, 1.0))
                            g_mix = (1.0 - eta) * torch.from_numpy(g_vec) + eta * torch.from_numpy(g_proj)
                            g_applied_t = _rescale_like(
                                g_mix,
                                torch.from_numpy(g_vec),
                                max_ratio=1.5,
                            )
                            g_applied = g_applied_t.numpy()
                            self._set_layer_grad_from_vec(layer_name, g_applied)
                            self._last_block_repair_strength[layer_name] = max(
                                float(self._last_block_repair_strength.get(layer_name, 0.0)),
                                float(eta),
                            )

                        if self.energy_model is not None and self.ema_beta > 0:
                            self.energy_model.update_threshold_ema(layer_name, energy, beta=self.ema_beta)

            if self.energy_model is not None and layer_name in self.energy_thresholds:
                energy_applied = self.energy_model.score_layer(layer_name, g_applied) if g_applied is not None else float("inf")
                if energy_applied <= self.energy_thresholds[layer_name] and np.linalg.norm(g_applied) > 0:
                    buf = self.trusted_buffers.setdefault(layer_name, [])
                    buf.append(g_applied)
                    if len(buf) > self.trusted_maxlen:
                        buf.pop(0)

        self._apply_optimizer_momentum(optimizer)

        self._step += 1
        if self.shadow_update_interval > 0 and (self._step % self.shadow_update_interval == 0):
            self._refresh_from_trusted()

    def _block_grad_sumsq_and_dim(
        self, layer_name: str, names_to_params: Dict[str, nn.Parameter]
    ) -> Tuple[Optional[torch.Tensor], int]:
        sum_sq: Optional[torch.Tensor] = None
        dim = 0
        for pname in self.layer_param_names.get(layer_name, []):
            p = names_to_params.get(pname, None)
            if p is None or p.grad is None:
                continue
            g = p.grad.detach()
            sum_sq = torch.sum(g * g) if sum_sq is None else (sum_sq + torch.sum(g * g))
            dim += g.numel()
        return sum_sq, dim

    def _sample_block_grads(
        self,
        block: str,
        names_to_params: Dict[str, nn.Parameter],
        *,
        dtype: torch.dtype,
    ) -> Optional[torch.Tensor]:
        coord = self.stats_sample_coords.get(block, None)
        if not coord:
            return None
        vals: List[torch.Tensor] = []
        for pname, local_idx in coord:
            p = names_to_params.get(pname, None)
            if p is None or p.grad is None:
                vals.append(torch.zeros((), device=self.device, dtype=dtype))
                continue
            g = p.grad.detach()
            if g.dtype != dtype:
                g = g.to(dtype)
            vals.append(g.view(-1)[local_idx])
        if not vals:
            return None
        return torch.stack(vals, dim=0)

    def _sample_block_proto(
        self,
        block: str,
        proto_block: Dict[str, torch.Tensor],
        *,
        dtype: torch.dtype,
    ) -> Optional[torch.Tensor]:
        coord = self.stats_sample_coords.get(block, None)
        if not coord:
            return None
        vals: List[torch.Tensor] = []
        for pname, local_idx in coord:
            proto = proto_block.get(pname, None)
            if proto is None:
                vals.append(torch.zeros((), device=self.device, dtype=dtype))
                continue
            v = proto.detach()
            if v.dtype != dtype:
                v = v.to(dtype)
            vals.append(v.view(-1)[local_idx])
        if not vals:
            return None
        return torch.stack(vals, dim=0)

    def _fit_stats_from_loader(self, dataloader, num_batches: int) -> None:
        """
        Fast benign fitting without sklearn (GPU-friendly).

        Per block, we fit a diagonal Gaussian over a compact feature vector z:

        - z0 = log ||g||_2 (estimated from sampled coordinates)
        - z1 = log mean(g^2) (estimated from sampled coordinates)
        - z2.. = sampled gradient coordinates, normalized by sqrt(mean(g^2))

        Energy is the (diagonal) Mahalanobis distance; threshold is a quantile.

        For special blocks, we also build per-parameter prototype gradients (mean over benign batches),
        used for soft repair via interpolation.
        """
        names_to_params = dict(self.model.named_parameters())

        # Reset state for a fresh fit
        self.energy_model = None
        self.energy_thresholds.clear()
        self.stats_mu.clear()
        self.stats_sigma.clear()
        self.proto_params.clear()
        self.stats_z_buffers.clear()
        self.cos_mu.clear()
        self.cos_sigma.clear()
        self.cos_thresholds.clear()

        # z feature vectors (used for Mahalanobis energy).
        z_values: Dict[str, List[np.ndarray]] = {b: [] for b in self.layer_param_names.keys()}
        g_samp_special: Dict[str, List[np.ndarray]] = {b: [] for b in self.special_layers}

        proto_sums: Dict[str, Dict[str, torch.Tensor]] = {}
        for block in self.special_layers:
            block_sums: Dict[str, torch.Tensor] = {}
            for pname in self.layer_param_names.get(block, []):
                p = names_to_params.get(pname, None)
                if p is None or not p.requires_grad:
                    continue
                block_sums[pname] = torch.zeros_like(p, device=self.device)
            proto_sums[block] = block_sums

        # Cache benign batches to keep the fit deterministic even when the dataloader is shuffled.
        cached_batches: List[Tuple[torch.Tensor, torch.Tensor]] = []
        train_iter = iter(dataloader)
        total_cached = max(1, int(num_batches))
        for _ in range(total_cached):
            try:
                x, y = next(train_iter)
            except StopIteration:
                train_iter = iter(dataloader)
                x, y = next(train_iter)
            cached_batches.append((x, y))

        was_training = bool(self.model.training)
        self.model.train()
        seen = 0
        try:
            with torch.enable_grad():
                for x_cpu, y_cpu in cached_batches:
                    x = x_cpu.to(self.device)
                    y = y_cpu.to(self.device)
                    self.model.zero_grad(set_to_none=True)
                    logits = self.model(x)
                    loss = F.cross_entropy(logits, y)
                    loss.backward()
                    seen += 1

                    # Pass A: build per-parameter prototypes for special blocks (mean benign gradient).
                    for block, block_sums in proto_sums.items():
                        for pname, acc in block_sums.items():
                            p = names_to_params.get(pname, None)
                            if p is None or p.grad is None:
                                continue
                            acc.add_(p.grad.detach())

                    # Pass B: fit per-block diagonal Gaussian statistics on z.
                    for block in self.layer_param_names.keys():
                        dim = int(self.block_dims.get(block, 0))
                        if dim <= 0:
                            continue
                        g_samp = self._sample_block_grads(block, names_to_params, dtype=torch.float32)
                        if g_samp is None or g_samp.numel() <= 0:
                            continue
                        mean_sq = torch.mean(g_samp * g_samp) + 1e-12
                        norm_est = torch.sqrt(mean_sq * float(dim) + 1e-12)
                        z0 = torch.log(norm_est + 1e-12)
                        z1 = torch.log(mean_sq + 1e-12)
                        g_normed = g_samp / torch.sqrt(mean_sq + 1e-12)
                        z = torch.cat([torch.stack([z0, z1]), g_normed], dim=0)
                        z_values[block].append(z.detach().cpu().numpy().astype(np.float64, copy=False))

                        if block in g_samp_special:
                            g_samp_special[block].append(g_samp.detach().cpu().numpy().astype(np.float64, copy=False))
        finally:
            if was_training:
                self.model.train()
            else:
                self.model.eval()
            self.model.zero_grad(set_to_none=True)

        if seen <= 0:
            raise RuntimeError("[HSF][stats] no benign batches seen during fitting")

        for block, block_sums in proto_sums.items():
            if not block_sums:
                continue
            self.proto_params[block] = {pname: (g_sum / float(seen)).detach() for pname, g_sum in block_sums.items()}

        # Fit cosine-deviation thresholds (sampled) for special blocks, to gate repair by direction shift.
        for block in self.special_layers:
            g_list = g_samp_special.get(block, None)
            proto_block = self.proto_params.get(block, None)
            if not g_list or not proto_block or len(g_list) < 2:
                continue
            proto_samp = self._sample_block_proto(block, proto_block, dtype=torch.float32)
            if proto_samp is None or proto_samp.numel() <= 0:
                continue
            p_np = proto_samp.detach().cpu().numpy().astype(np.float64, copy=False)
            p_norm = float(np.linalg.norm(p_np))
            if p_norm <= 1e-12:
                continue
            cos_devs: List[float] = []
            for g_np in g_list:
                g_norm = float(np.linalg.norm(g_np))
                if g_norm <= 1e-12:
                    continue
                cos = float(np.dot(g_np, p_np) / (g_norm * p_norm))
                cos = float(np.clip(cos, -1.0, 1.0))
                cos_dev = float((1.0 - cos) * float(self.proto_xi_scale))
                cos_devs.append(cos_dev)
            if len(cos_devs) < 2:
                continue
            C = np.asarray(cos_devs, dtype=np.float64)
            self.cos_mu[block] = float(C.mean())
            self.cos_sigma[block] = float(max(C.std(), float(self.cos_sigma_floor)))
            self.cos_thresholds[block] = float(np.quantile(C, self.quantile_q))

        for block, zs in z_values.items():
            if len(zs) < 2:
                continue
            Z = np.stack(zs, axis=0)
            mu = Z.mean(axis=0)
            # Avoid degenerate sigma which would explode the Mahalanobis energy.
            sigma_floor = np.full(Z.shape[1], 0.05, dtype=np.float64)
            sigma = np.maximum(Z.std(axis=0), sigma_floor) + 1e-6
            self.stats_mu[block] = mu
            self.stats_sigma[block] = sigma
            energies = np.sum(((Z - mu) / sigma) ** 2, axis=1)
            tau = float(np.quantile(energies, self.quantile_q))
            self.energy_thresholds[block] = tau
            self.stats_z_buffers[block] = deque(zs, maxlen=max(self.trusted_maxlen, 1))
            msg = f"[HSF][stats] Fit block {block}: N={Z.shape[0]}, tau(q={self.quantile_q})={tau:.4f}"
            print(msg)

    def refit_special_prototypes_from_loader(self, dataloader, num_batches: int) -> None:
        """
        Refit *only* special-layer per-parameter prototype gradients from clean batches.

        This is much safer than refitting the full energy statistics on-the-fly (which can
        desync thresholds and destabilize training), while still keeping the repair target
        aligned with the current model state.
        """
        if self.energy_backend != "stats":
            return
        if not self.special_layers:
            return
        num_batches = int(num_batches)
        if num_batches <= 0:
            return

        names_to_params = dict(self.model.named_parameters())

        proto_sums: Dict[str, Dict[str, torch.Tensor]] = {}
        for block in self.special_layers:
            block_sums: Dict[str, torch.Tensor] = {}
            for pname in self.layer_param_names.get(block, []):
                p = names_to_params.get(pname, None)
                if p is None or not p.requires_grad:
                    continue
                block_sums[pname] = torch.zeros_like(p, device=self.device)
            if block_sums:
                proto_sums[block] = block_sums

        if not proto_sums:
            return

        cached_batches: List[Tuple[torch.Tensor, torch.Tensor]] = []
        train_iter = iter(dataloader)
        total_cached = max(1, int(num_batches))
        for _ in range(total_cached):
            try:
                x, y = next(train_iter)
            except StopIteration:
                train_iter = iter(dataloader)
                x, y = next(train_iter)
            cached_batches.append((x, y))

        was_training = bool(self.model.training)
        self.model.train()
        seen = 0
        g_samp_special: Dict[str, List[np.ndarray]] = {b: [] for b in self.special_layers}
        try:
            with torch.enable_grad():
                for x_cpu, y_cpu in cached_batches:
                    x = x_cpu.to(self.device)
                    y = y_cpu.to(self.device)
                    self.model.zero_grad(set_to_none=True)
                    logits = self.model(x)
                    loss = F.cross_entropy(logits, y)
                    loss.backward()
                    seen += 1

                    for block, block_sums in proto_sums.items():
                        for pname, acc in block_sums.items():
                            p = names_to_params.get(pname, None)
                            if p is None or p.grad is None:
                                continue
                            acc.add_(p.grad.detach())

                    # Collect sampled gradients for cosine gating refresh.
                    for block in self.special_layers:
                        g_samp = self._sample_block_grads(block, names_to_params, dtype=torch.float32)
                        if g_samp is None or g_samp.numel() <= 0:
                            continue
                        g_samp_special[block].append(g_samp.detach().cpu().numpy().astype(np.float64, copy=False))
        finally:
            if was_training:
                self.model.train()
            else:
                self.model.eval()
            self.model.zero_grad(set_to_none=True)

        if seen <= 0:
            return

        for block, block_sums in proto_sums.items():
            self.proto_params[block] = {pname: (g_sum / float(seen)).detach() for pname, g_sum in block_sums.items()}

        # Refresh cosine-deviation thresholds (sampled) using the new prototypes.
        for block in self.special_layers:
            g_list = g_samp_special.get(block, None)
            proto_block = self.proto_params.get(block, None)
            if not g_list or not proto_block or len(g_list) < 2:
                continue
            proto_samp = self._sample_block_proto(block, proto_block, dtype=torch.float32)
            if proto_samp is None or proto_samp.numel() <= 0:
                continue
            p_np = proto_samp.detach().cpu().numpy().astype(np.float64, copy=False)
            p_norm = float(np.linalg.norm(p_np))
            if p_norm <= 1e-12:
                continue
            cos_devs: List[float] = []
            for g_np in g_list:
                g_norm = float(np.linalg.norm(g_np))
                if g_norm <= 1e-12:
                    continue
                cos = float(np.dot(g_np, p_np) / (g_norm * p_norm))
                cos = float(np.clip(cos, -1.0, 1.0))
                cos_dev = float((1.0 - cos) * float(self.proto_xi_scale))
                cos_devs.append(cos_dev)
            if len(cos_devs) < 2:
                continue
            C = np.asarray(cos_devs, dtype=np.float64)
            self.cos_mu[block] = float(C.mean())
            self.cos_sigma[block] = float(max(C.std(), float(self.cos_sigma_floor)))
            self.cos_thresholds[block] = float(np.quantile(C, self.quantile_q))

    def _refresh_stats_from_buffers(self) -> None:
        """
        Online refresh for stats backend using a sliding window of recent z features.

        This prevents thresholds/prototypes from going stale as the model learns, while keeping
        the cost tiny (no sklearn, no dense projections).
        """
        eta = float(np.clip(self.threshold_eta, 0.0, 1.0))
        if eta <= 0.0:
            return

        for block, buf in self.stats_z_buffers.items():
            if buf is None or len(buf) < 5:
                continue
            Z = np.stack(list(buf), axis=0)

            mu_old = self.stats_mu.get(block, Z.mean(axis=0))
            sigma_floor = np.full(Z.shape[1], 0.05, dtype=np.float64)
            sigma_old = self.stats_sigma.get(block, np.maximum(Z.std(axis=0), sigma_floor) + 1e-6)
            energies_old = np.sum(((Z - mu_old) / sigma_old) ** 2, axis=1)
            tau_old = self.energy_thresholds.get(block, float(np.quantile(energies_old, self.quantile_q)))

            # Fit updated stats on a "trusted" subset (below the current tau),
            # to reduce contamination from detected anomalies.
            trusted_mask = energies_old <= tau_old

            # If too many points exceed the current threshold, the threshold is stale/too strict.
            # In that case, treat the current window as the new normal to avoid "everything anomalous"
            # collapse that kills training.
            frac_old = float(np.mean(energies_old > tau_old))
            stale = frac_old > 0.2
            Z_fit = Z if stale else (Z[trusted_mask] if int(np.sum(trusted_mask)) >= 5 else Z)
            mu_new = Z_fit.mean(axis=0)
            sigma_new = np.maximum(Z_fit.std(axis=0), sigma_floor) + 1e-6
            energies_fit = np.sum(((Z_fit - mu_new) / sigma_new) ** 2, axis=1)
            tau_new = float(np.quantile(energies_fit, self.quantile_q))

            # If thresholds are stale, jump to the new stats immediately.
            eta_eff = 1.0 if stale else eta

            self.stats_mu[block] = (1.0 - eta_eff) * mu_old + eta_eff * mu_new
            self.stats_sigma[block] = (1.0 - eta_eff) * sigma_old + eta_eff * sigma_new
            self.energy_thresholds[block] = float((1.0 - eta_eff) * tau_old + eta_eff * tau_new)

        self._audit["stats_refreshed"] += 1.0

    def _enforce_stats(self) -> None:
        names_to_params = dict(self.model.named_parameters())
        delta_ratio = float(self.inertia_buffer)
        min_scale = max(float(self.inertia_gamma), 0.05)
        # Special blocks can tolerate slightly stronger shrinkage (they are closer to the decision head),
        # but keep a floor to avoid killing learning.
        min_scale_special = max(min_scale * 0.5, 0.02)
        max_repair_ratio = 1.2
        eps = 1e-12

        def _mix_direction_preserve_norm(g: torch.Tensor, proto: torch.Tensor, eta: float) -> torch.Tensor:
            """
            Mix gradient directions toward the prototype direction while preserving ||g||.
            This is less destructive than directly mixing full vectors (which can change the scale),
            and helps avoid head collapse when eta is large.
            """
            if eta <= 0.0:
                return g
            g_flat = g.view(-1)
            p_flat = proto.view(-1)
            g_norm = torch.norm(g_flat)
            p_norm = torch.norm(p_flat)
            if g_norm <= eps or p_norm <= eps:
                return g
            g_dir = g_flat / g_norm
            p_dir = p_flat / p_norm
            dir_mix = (1.0 - float(eta)) * g_dir + float(eta) * p_dir
            mix_norm = torch.norm(dir_mix)
            if mix_norm <= eps:
                return g
            dir_new = dir_mix / mix_norm
            return (g_norm * dir_new).view_as(g)

        for block in self.layer_param_names.keys():
            mu = self.stats_mu.get(block, None)
            sigma = self.stats_sigma.get(block, None)
            tau = self.energy_thresholds.get(block, None)
            if mu is None or sigma is None or tau is None:
                continue

            dim = int(self.block_dims.get(block, 0))
            if dim <= 0:
                continue

            g_samp = self._sample_block_grads(block, names_to_params, dtype=torch.float32)
            if g_samp is None or g_samp.numel() <= 0:
                continue
            mean_sq = torch.mean(g_samp * g_samp) + 1e-12
            norm_est = torch.sqrt(mean_sq * float(dim) + 1e-12)
            z0 = torch.log(norm_est + 1e-12)
            z1 = torch.log(mean_sq + 1e-12)
            g_normed = g_samp / torch.sqrt(mean_sq + 1e-12)
            z = torch.cat([torch.stack([z0, z1]), g_normed], dim=0)
            mu_t = torch.as_tensor(mu, device=z.device, dtype=z.dtype)
            sigma_t = torch.as_tensor(sigma, device=z.device, dtype=z.dtype)
            energy_t = torch.sum(((z - mu_t) / sigma_t) ** 2)
            energy = float(energy_t.detach().cpu())
            if self.stats_collect_interval > 0 and (self._step % self.stats_collect_interval) == 0:
                try:
                    z_np = z.detach().cpu().numpy().astype(np.float64, copy=False)
                    buf = self.stats_z_buffers.get(block, None)
                    if buf is not None:
                        buf.append(z_np)
                except Exception:
                    # Never let stats buffering break training.
                    pass
            self._audit["blocks_total"] += 1.0
            self._audit_blocks_total[block] = float(self._audit_blocks_total.get(block, 0.0) + 1.0)
            self._audit["energy_sum"] += float(energy)
            if energy > self._audit["energy_max"]:
                self._audit["energy_max"] = float(energy)

            # For stats backend, treat inertia_buffer as a *ratio* relative to the learned threshold,
            # so configs don't have to guess the absolute energy scale.
            delta = max(abs(delta_ratio) * max(float(tau), 1.0), 1e-8)

            if block in self.shared_layers:
                self._audit["shared_total"] += 1.0
                if energy <= tau:
                    continue
                self._audit["shared_anomalous"] += 1.0
                self._audit["blocks_anomalous"] += 1.0
                self._audit_blocks_anomalous[block] = float(self._audit_blocks_anomalous.get(block, 0.0) + 1.0)
                if not self.enable_shared_scale:
                    continue
                if energy <= tau + delta:
                    scale_raw = 1.0 - float(self.inertia_beta) * (energy - tau) / max(delta, 1e-8)
                    scale = float(np.clip(scale_raw, min_scale, 1.0))
                else:
                    scale = min_scale
                self._scale_layer_grad(block, scale)
                self._audit["shared_scaled"] += 1.0
                self._audit_blocks_scaled[block] = float(self._audit_blocks_scaled.get(block, 0.0) + 1.0)
                continue

            if block in self.special_layers:
                self._audit["special_total"] += 1.0
                proto_block = self.proto_params.get(block, None)
                if not proto_block:
                    continue

                # Prefer cosine-deviation gating for special blocks (sampled), fall back to energy gating.
                proto_samp = self._sample_block_proto(block, proto_block, dtype=torch.float32)
                if proto_samp is None or proto_samp.numel() <= 0:
                    continue
                denom = (torch.norm(g_samp) * torch.norm(proto_samp)).clamp_min(1e-12)
                cos = (torch.sum(g_samp * proto_samp) / denom).clamp(min=-1.0, max=1.0)
                cos_dev = float((1.0 - cos).detach().cpu()) * float(self.proto_xi_scale)
                self._audit["cos_dev_sum"] += float(cos_dev)
                if cos_dev > self._audit["cos_dev_max"]:
                    self._audit["cos_dev_max"] = float(cos_dev)

                # Combine (direction) cosine gating with (magnitude/shape) energy gating for robustness.
                w_energy_raw = 0.0 if energy <= tau else float(np.clip((energy - float(tau)) / max(delta, 1e-6), 0.0, 1.0))
                # Energy is a coarse signal (especially early in training); cap its influence so it
                # can't force near-1 repair rates and collapse training.
                w_energy = float(min(w_energy_raw, float(self.special_energy_cap)))

                # Soft reject for special blocks: shrink gradients when energy indicates an outlier update.
                # This is much safer than hard zeroing and helps suppress backdoor-specific updates.
                if self.enable_special_scale and energy > tau:
                    if energy <= tau + delta:
                        scale_raw = 1.0 - float(self.inertia_beta) * (energy - tau) / max(delta, 1e-8)
                        scale = float(np.clip(scale_raw, min_scale_special, 1.0))
                    else:
                        scale = float(min_scale_special)
                    self._scale_layer_grad(block, scale)
                    self._audit["special_scaled"] += 1.0
                    self._audit_blocks_scaled[block] = float(self._audit_blocks_scaled.get(block, 0.0) + 1.0)
                w_cos = 0.0
                cos_tau = self.cos_thresholds.get(block, None)
                if cos_tau is not None and cos_dev > float(cos_tau):
                    cos_sigma = float(self.cos_sigma.get(block, 0.0) or 0.0)
                    cos_sigma = float(max(cos_sigma, float(self.cos_sigma_floor)))
                    w_cos_raw = (cos_dev - float(cos_tau)) / max(cos_sigma, 1e-6)
                    w_cos = float(np.clip(w_cos_raw, 0.0, 1.0))
                    w_cos = float(min(w_cos, float(self.special_cos_cap)))
                w = float(max(w_energy, w_cos))

                eta_max = float(np.clip(self.repair_lambda, 0.0, 1.0))
                eta_min_raw = self.special_eta_min_head if block == "head" else self.special_eta_min
                eta_min = float(np.clip(float(eta_min_raw), 0.0, eta_max))
                eta = float(np.clip(eta_min + (eta_max - eta_min) * float(w), 0.0, 1.0))
                if block == "head" and eta > 0.0:
                    eta = float(np.clip(eta * float(self.special_eta_head_mult), 0.0, 1.0))
                if self.boundary_block is not None and block == self.boundary_block and eta > 0.0:
                    eta = float(np.clip(eta * float(self.special_eta_boundary_mult), 0.0, 1.0))
                if eta <= 0.0:
                    continue
                if self.special_repair_blocks is not None and block not in self.special_repair_blocks:
                    continue
                if not self.enable_special_repair:
                    continue

                if float(w) > 0.0:
                    self._audit["special_anomalous"] += 1.0
                    self._audit["blocks_anomalous"] += 1.0
                    self._audit_blocks_anomalous[block] = float(self._audit_blocks_anomalous.get(block, 0.0) + 1.0)

                for pname in self.layer_param_names.get(block, []):
                    p = names_to_params.get(pname, None)
                    if p is None or p.grad is None:
                        continue
                    proto = proto_block.get(pname, None)
                    if proto is None:
                        continue
                    p.grad.data.copy_(_mix_direction_preserve_norm(p.grad.data, proto, float(eta)))
                self._audit["special_repaired"] += 1.0
                self._audit_blocks_repaired[block] = float(self._audit_blocks_repaired.get(block, 0.0) + 1.0)
                self._last_block_repair_strength[block] = max(
                    float(self._last_block_repair_strength.get(block, 0.0)),
                    float(eta),
                )

                # Conservative magnitude clamp (estimated from the same sampled embedding).
                g_samp2 = self._sample_block_grads(block, names_to_params, dtype=torch.float32)
                if g_samp2 is None or g_samp2.numel() <= 0:
                    continue
                mean_sq2 = torch.mean(g_samp2 * g_samp2) + 1e-12
                norm_est2 = float(torch.sqrt(mean_sq2 * float(dim) + 1e-12).detach().cpu())
                norm_est1 = float(norm_est.detach().cpu())
                if norm_est1 > 0.0 and norm_est2 > norm_est1 * max_repair_ratio:
                    self._scale_layer_grad(block, (norm_est1 * max_repair_ratio) / max(norm_est2, 1e-8))

        # Lightweight online refresh (stats backend only): keep tau/mu/sigma tracking recent training dynamics.
        if self.shadow_update_interval > 0 and self._step > 0 and (self._step % self.shadow_update_interval == 0):
            self._refresh_stats_from_buffers()

# ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #
    def _build_block_param_mapping(self) -> "OrderedDict[str, List[str]]":
        """
        Group model parameters by blocks.
        - ResNet: stem/layer1-4/head（使用 boundary.map_layer_to_block）
        - VGG: block1..block5 based on features[0-30], classifier -> head
        """
        named_params = list(self.model.named_parameters())

        # Detect VGG by presence of "features.<idx>"
        is_vgg = any(n.startswith("features.") for n, _ in named_params)

        if is_vgg:
            self.block_order = ["block1", "block2", "block3", "block4", "block5", "head"]
            mapping: "OrderedDict[str, List[str]]" = OrderedDict((b, []) for b in self.block_order)

            def vgg_block(name: str) -> Optional[str]:
                if name.startswith("features."):
                    try:
                        idx = int(name.split(".")[1])
                    except (ValueError, IndexError):
                        return None
                    if 0 <= idx <= 4:
                        return "block1"
                    if 5 <= idx <= 9:
                        return "block2"
                    if 10 <= idx <= 16:
                        return "block3"
                    if 17 <= idx <= 23:
                        return "block4"
                    if 24 <= idx <= 30:
                        return "block5"
                    return None
                if name.startswith("classifier"):
                    return "head"
                return None

            for pname, p in named_params:
                if not p.requires_grad:
                    continue
                block = vgg_block(pname)
                if block is None:
                    continue
                mapping[block].append(pname)
            return OrderedDict((b, params) for b, params in mapping.items() if params)

        # ResNet / default path
        mapping: "OrderedDict[str, List[str]]" = OrderedDict((b, []) for b in self.block_order)
        for pname, p in named_params:
            if not p.requires_grad:
                continue
            layer_name = ".".join(pname.split(".")[:-1]) or pname
            block = map_layer_to_block(layer_name)
            if block is None:
                continue
            mapping[block].append(pname)
        return OrderedDict((b, params) for b, params in mapping.items() if params)

    def _flatten_layer_grad(self, layer_name: str) -> Optional[torch.Tensor]:
        names_to_params = dict(self.model.named_parameters())
        param_names = self.layer_param_names.get(layer_name, [])
        flats: List[torch.Tensor] = []

        for pname in param_names:
            p = names_to_params.get(pname, None)
            if p is None or p.grad is None:
                continue
            flats.append(p.grad.view(-1))

        if not flats:
            return None

        return torch.cat(flats, dim=0)

    def _zero_layer_grad(self, layer_name: str) -> None:
        names_to_params = dict(self.model.named_parameters())
        for pname in self.layer_param_names.get(layer_name, []):
            p = names_to_params.get(pname, None)
            if p is None or p.grad is None:
                continue
            p.grad.zero_()

    def _refresh_from_trusted(self) -> None:
        """
        在线维护：基于可信集刷新 GMM/阈值/原型，过滤极端值。
        """
        if self.energy_model is None:
            return
        # Lazy imports: only needed for the GMM backend online refresh.
        from sklearn.mixture import GaussianMixture
        from scipy.optimize import linear_sum_assignment
        alpha = self.trusted_outlier_alpha

        def sym_kl(gmm_a, gmm_b, n_samples: int = 128) -> float:
            # Monte Carlo 对称 KL 近似
            Xa, _ = gmm_a.sample(n_samples)
            log_a = gmm_a.score_samples(Xa)
            log_b = gmm_b.score_samples(Xa)
            kl_ab = float(np.mean(log_a - log_b))
            Xb, _ = gmm_b.sample(n_samples)
            log_a2 = gmm_a.score_samples(Xb)
            log_b2 = gmm_b.score_samples(Xb)
            kl_ba = float(np.mean(log_b2 - log_a2))
            return kl_ab + kl_ba
        # 全局一致性门控：先计算候选，若任一层失败则整体回滚
        snapshot = {
            "gmms": copy.deepcopy(self.energy_model.gmms),
            "thresholds": copy.deepcopy(self.energy_model.thresholds),
            "epsilons": copy.deepcopy(self.epsilons),
            "prototypes": copy.deepcopy(self.prototypes),
            "shadow_thresholds": copy.deepcopy(self.shadow_thresholds),
            "shadow_epsilons": copy.deepcopy(self.shadow_epsilons),
            "shadow_prototypes": copy.deepcopy(self.shadow_prototypes),
            "shadow_gmms": copy.deepcopy(self.shadow_gmms),
        }

        candidates = {}
        gating_failed = False

        for layer_name, buf in self.trusted_buffers.items():
            if len(buf) < 3:
                continue
            X = np.stack(buf, axis=0)
            energies = np.asarray([self.energy_model.score_layer(layer_name, x) for x in X], dtype=np.float64)
            if energies.size == 0:
                continue
            # 百分位过滤 outliers
            lo = np.quantile(energies, alpha)
            hi = np.quantile(energies, 1 - alpha)
            keep = (energies >= lo) & (energies <= hi)
            Xf = X[keep]
            if Xf.shape[0] < 2:
                continue
            # 重新拟合 GMM/阈值/原型/eps
            main_gmm_old = self.energy_model.gmms.get(layer_name, None)
            main_tau_old = self.energy_thresholds.get(layer_name, None)
            main_eps_old = self.epsilons.get(layer_name, None)
            main_protos_old = self.prototypes.get(layer_name, None)

            self.energy_model.fit_layer(layer_name, Xf)
            gmm_hat = self.energy_model.gmms[layer_name]
            energy_vals = np.asarray([self.energy_model.score_layer(layer_name, x) for x in Xf], dtype=np.float64)
            tau_hat = float(np.quantile(energy_vals, self.quantile_q))
            # 原型集合：取 GMM 均值在特征空间中最近的样本作为原型
            gmm = gmm_hat
            Z = self.energy_model._build_features(layer_name, Xf)
            protos = []
            for m in range(gmm.means_.shape[0]):
                mu = gmm.means_[m]
                idx = int(np.argmin(np.linalg.norm(Z - mu, axis=1)))
                protos.append(Xf[idx])
            protos_hat = protos
            # ε_k：到最近原型的距离分位数
            dist_near = []
            for x in Xf:
                dist_near.append(np.min([np.linalg.norm(x - p) for p in protos_hat]))
            eps_hat = float(np.quantile(np.asarray(dist_near), self.quantile_q))

            # 一致性检验：对称 KL，超阈值则回滚
            if main_gmm_old is not None:
                d_kl = sym_kl(main_gmm_old, gmm_hat, n_samples=self.kl_samples)
                if d_kl > self.kl_rho:
                    gating_failed = True
                    break
            # 阈值稳定性检验：|τ_hat - τ_main| <= eta * τ_main
            if (
                main_tau_old is not None
                and self.threshold_eta > 0
                and abs(tau_hat - main_tau_old) > self.threshold_eta * max(main_tau_old, 1e-8)
            ):
                gating_failed = True
                break
            # 原型一致性检验：仅对特化层，Hungarian 匹配主/影子原型，平均位移需在 ξ_k 之内
            if (
                layer_name in self.special_layers
                and main_protos_old is not None
                and len(main_protos_old) > 0
                and len(protos_hat) == len(main_protos_old)
                and self.proto_xi_scale > 0
            ):
                P_main = np.stack(main_protos_old, axis=0)
                P_sh = np.stack(protos_hat, axis=0)
                cost = np.linalg.norm(P_main[:, None, :] - P_sh[None, :, :], axis=2)
                row_ind, col_ind = linear_sum_assignment(cost)
                D_proto = float(cost[row_ind, col_ind].mean())
                xi_k = self.proto_xi_scale * (main_eps_old if main_eps_old is not None else eps_hat)
                if D_proto > xi_k:
                    gating_failed = True
                    break

            # Shadow EMA updates
            beta = self.ema_beta if self.ema_beta > 0 else 0.0
            if beta > 0:
                # thresholds
                tau_sh = self.shadow_thresholds.get(layer_name, tau_hat)
                tau_sh = (1 - beta) * tau_sh + beta * tau_hat
                shadow_threshold = tau_sh
                energy_threshold = tau_sh
                # epsilons
                eps_sh = self.shadow_epsilons.get(layer_name, eps_hat)
                eps_sh = (1 - beta) * eps_sh + beta * eps_hat
                shadow_eps = eps_sh
                eps_val = eps_sh
                # prototypes (element-wise interpolation)
                old_protos = self.shadow_prototypes.get(layer_name, protos_hat)
                blended = []
                n = min(len(old_protos), len(protos_hat))
                for i in range(n):
                    blended.append((1 - beta) * old_protos[i] + beta * protos_hat[i])
                if len(protos_hat) > n:
                    blended.extend(protos_hat[n:])
                shadow_protos = blended
                proto_val = blended
                # GMM params EMA (weights/means/covars)
                gmm_prev = self.shadow_gmms.get(layer_name, None)
                if gmm_prev is None:
                    gmm_prev = {
                        "weights": gmm.weights_.copy(),
                        "means": gmm.means_.copy(),
                        "covariances": gmm.covariances_.copy(),
                        "precisions_cholesky": gmm.precisions_cholesky_.copy(),
                    }
                w = (1 - beta) * gmm_prev["weights"] + beta * gmm.weights_
                w = w / (w.sum() + 1e-8)
                means = (1 - beta) * gmm_prev["means"] + beta * gmm.means_
                covs = (1 - beta) * gmm_prev["covariances"] + beta * gmm.covariances_
                # rebuild GMM object
                gmm_blend = GaussianMixture(
                    n_components=gmm.means_.shape[0],
                    covariance_type=gmm.covariance_type,
                    reg_covar=gmm.reg_covar,
                    max_iter=gmm.max_iter,
                )
                gmm_blend.weights_ = w
                gmm_blend.means_ = means
                gmm_blend.covariances_ = covs
                gmm_blend.precisions_cholesky_ = gmm.precisions_cholesky_
                gmm_val = gmm_blend
                shadow_gmm = {
                    "weights": w,
                    "means": means,
                    "covariances": covs,
                    "precisions_cholesky": gmm.precisions_cholesky_.copy(),
                }
            else:
                shadow_threshold = tau_hat
                energy_threshold = tau_hat
                shadow_eps = eps_hat
                eps_val = eps_hat
                shadow_protos = protos_hat
                proto_val = protos_hat
                gmm_val = gmm_hat
                shadow_gmm = {
                    "weights": gmm_hat.weights_.copy(),
                    "means": gmm_hat.means_.copy(),
                    "covariances": gmm_hat.covariances_.copy(),
                    "precisions_cholesky": gmm_hat.precisions_cholesky_.copy(),
                }

            candidates[layer_name] = {
                "gmm": gmm_val,
                "threshold": energy_threshold,
                "eps": eps_val,
                "protos": proto_val,
                "shadow_threshold": shadow_threshold,
                "shadow_eps": shadow_eps,
                "shadow_protos": shadow_protos,
                "shadow_gmm": shadow_gmm,
            }

        # 若任一层 gating 失败，回滚；否则提交所有层的影子到主模型
        if gating_failed:
            # 回滚：恢复主状态，丢弃本轮影子更新
            self.energy_model.gmms = snapshot["gmms"]
            self.energy_model.thresholds = snapshot["thresholds"]
            self.epsilons = snapshot["epsilons"]
            self.prototypes = snapshot["prototypes"]
            self.shadow_thresholds = snapshot["shadow_thresholds"]
            self.shadow_epsilons = snapshot["shadow_epsilons"]
            self.shadow_prototypes = snapshot["shadow_prototypes"]
            self.shadow_gmms = snapshot["shadow_gmms"]
        else:
            for layer_name, vals in candidates.items():
                self.energy_model.gmms[layer_name] = vals["gmm"]
                self.energy_thresholds[layer_name] = vals["threshold"]
                self.energy_model.thresholds[layer_name] = vals["threshold"]
                self.epsilons[layer_name] = vals["eps"]
                self.prototypes[layer_name] = vals["protos"]
                self.shadow_thresholds[layer_name] = vals["shadow_threshold"]
                self.shadow_epsilons[layer_name] = vals["shadow_eps"]
                self.shadow_prototypes[layer_name] = vals["shadow_protos"]
                self.shadow_gmms[layer_name] = vals["shadow_gmm"]

    def _scale_layer_grad(self, layer_name: str, factor: float) -> None:
        names_to_params = dict(self.model.named_parameters())
        param_names = self.layer_param_names.get(layer_name, [])

        f = float(factor)
        self._last_block_scale_factors[layer_name] = float(self._last_block_scale_factors.get(layer_name, 1.0)) * f
        for pname in param_names:
            p = names_to_params.get(pname, None)
            if p is None or p.grad is None:
                continue
            p.grad.mul_(f)

    def _set_layer_grad_from_vec(self, layer_name: str, vec: np.ndarray) -> None:
        names_to_params = dict(self.model.named_parameters())
        param_names = self.layer_param_names.get(layer_name, [])

        v = torch.from_numpy(vec.astype(np.float32))
        offset = 0
        total_len = v.numel()

        for pname in param_names:
            p = names_to_params.get(pname, None)
            if p is None or p.grad is None:
                continue

            numel = p.grad.numel()
            if offset + numel > total_len:
                break

            slice_flat = v[offset : offset + numel]
            slice_view = slice_flat.view_as(p.grad)
            p.grad.copy_(slice_view.to(p.grad.device, dtype=p.grad.dtype))
            offset += numel
