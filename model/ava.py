"""
Adaptive Vertex Allocation (AVA) -- Category-Aware revision (CA-AVA).

Motivation (empirically diagnosed, not speculative): the original AVA
complexity signal was derived solely from the whole-tumor (WT) mask's
connected-component count. Post-hoc analysis of a real GCoN-vs-AGCoN
comparison run (BraTS2019, n=3322) showed that AGCoN's aggregate Dice
deficit relative to GCoN was driven almost entirely (128/130, 98.5%) by
catastrophic single-slice failures on the enhancing-tumor (ET) class --
the smallest, most fragmentation-prone sub-region, whose morphological
complexity does not necessarily track the whole tumor's. A WT-only
complexity signal can therefore under-allocate graph capacity precisely
when ET is fragmented but WT looks simple.

This revision replaces the WT-only complexity target and estimator input
with category-aware versions that are sensitive to whichever sub-region
(WT, TC, or ET) is currently most fragmented, directly targeting the
diagnosed failure mode rather than adjusting the mechanism blindly.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage


class ComplexityEstimator(nn.Module):
    """
    Category-aware complexity estimator (revises Eq. 4).

    Takes BOTH the shared bottleneck feature (as before) and the
    pre-graph, per-class region prediction logits (WT/TC/ET), so the
    estimator has direct visibility into per-class structure rather than
    only a generic pooled feature. `region_pred_channels` is the number
    of class channels in region_pred (3 for WT/TC/ET).
    """

    def __init__(self, in_channels: int, region_pred_channels: int = 3, hidden_dim: int = None):
        super().__init__()
        total_in = in_channels + region_pred_channels
        hidden_dim = hidden_dim or max(4, total_in // 4)
        self.fc1 = nn.Linear(total_in, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 1)

    def forward(self, feat: torch.Tensor, region_pred: torch.Tensor = None) -> torch.Tensor:
        """
        feat: (B, C, H, W) shared bottleneck feature
        region_pred: (B, K, H', W') pre-graph per-class prediction logits
                     (K=3 for WT/TC/ET). If None, falls back to the
                     original WT-only-blind behaviour (zero-padded) for
                     backward compatibility with checkpoints trained
                     before this revision.
        """
        pooled_feat = feat.mean(dim=[2, 3])
        if region_pred is not None:
            pooled_pred = region_pred.mean(dim=[2, 3])
        else:
            pooled_pred = torch.zeros(feat.shape[0], 3, device=feat.device, dtype=feat.dtype)
        combined = torch.cat([pooled_feat, pooled_pred], dim=1)
        h = F.relu(self.fc1(combined))
        c = torch.sigmoid(self.fc2(h)).squeeze(-1)
        return c


def vertex_budget_from_c(c: torch.Tensor, v_min: int, v_max: int) -> torch.Tensor:
    v = v_min + torch.round(c * (v_max - v_min))
    return v.long().clamp(v_min, v_max)


def build_vertex_mask(v_per_sample: torch.Tensor, v_max: int) -> torch.Tensor:
    device = v_per_sample.device
    idx = torch.arange(1, v_max + 1, device=device).unsqueeze(0)
    return (idx <= v_per_sample.unsqueeze(1)).float()


@torch.no_grad()
def connected_component_target(mask_batch: torch.Tensor, v_min: int, v_max: int,
                                cc_min: float = 1.0, cc_max: float = 8.0,
                                category_aware: bool = True) -> torch.Tensor:
    """
    Category-aware complexity target (revises Eq. 5-6).

    mask_batch: (B, 3, H, W) with channels [WT, TC, ET] (matches
    dataset/Dataset.py's channel order), OR (B, H, W) / (B, 1, H, W) for
    backward-compatible WT-only behaviour if category_aware=False.

    When category_aware=True (default, the fix), CC is computed
    separately for each of WT/TC/ET and the target uses the MAX across
    categories -- so a fragmented ET with a simple WT still yields a
    high complexity target, directly addressing the diagnosed failure
    mode where WT-only CC under-allocates vertices for ET.
    """
    if not category_aware or mask_batch.dim() == 3 or mask_batch.shape[1] == 1:
        # Legacy WT-only path, kept for exact backward compatibility.
        if mask_batch.dim() == 4:
            mask_batch = mask_batch[:, 0]
        mask_np = (mask_batch.detach().cpu().numpy() > 0.5)
        structure = np.ones((3, 3), dtype=int)
        cc_counts = []
        for b in range(mask_np.shape[0]):
            _, n = ndimage.label(mask_np[b], structure=structure)
            cc_counts.append(max(n, 1))
        cc = torch.tensor(cc_counts, dtype=torch.float32, device=mask_batch.device)
    else:
        # Category-aware path: max CC across WT, TC, ET channels.
        mask_np = (mask_batch.detach().cpu().numpy() > 0.5)  # (B, 3, H, W)
        structure = np.ones((3, 3), dtype=int)
        B, K = mask_np.shape[0], mask_np.shape[1]
        cc_counts = []
        for b in range(B):
            per_class_cc = []
            for k in range(K):
                _, n = ndimage.label(mask_np[b, k], structure=structure)
                per_class_cc.append(max(n, 1))
            cc_counts.append(max(per_class_cc))  # the key change: MAX across categories
        cc = torch.tensor(cc_counts, dtype=torch.float32, device=mask_batch.device)

    c_target = ((cc - cc_min) / max(cc_max - cc_min, 1e-6)).clamp(0, 1)
    return c_target


def oracle_vertex_budget(mask_batch: torch.Tensor, v_min: int, v_max: int,
                          cc_min: float = 1.0, cc_max: float = 8.0) -> torch.Tensor:
    c_target = connected_component_target(mask_batch, v_min, v_max, cc_min, cc_max)
    return vertex_budget_from_c(c_target, v_min, v_max)


def fixed_vmax_mask(batch_size: int, v_max: int, device) -> torch.Tensor:
    return torch.ones(batch_size, v_max, device=device)


def average_budget_mask(batch_size: int, v_avg: float, v_min: int, v_max: int, device) -> torch.Tensor:
    v_avg_int = int(round(min(max(v_avg, v_min), v_max)))
    v = torch.full((batch_size,), v_avg_int, device=device, dtype=torch.long)
    return build_vertex_mask(v, v_max)


def random_allocation_mask(batch_size: int, v_min: int, v_max: int, device) -> torch.Tensor:
    v = torch.randint(v_min, v_max + 1, (batch_size,), device=device)
    return build_vertex_mask(v, v_max)


class RunningAverage:
    def __init__(self, momentum: float = 0.99, init: float = None):
        self.momentum = momentum
        self.value = init

    def update(self, new_value: float):
        if self.value is None:
            self.value = new_value
        else:
            self.value = self.momentum * self.value + (1 - self.momentum) * new_value
        return self.value


class AVAModule(nn.Module):
    """
    Wraps the category-aware complexity estimator. Now also accepts an
    optional `region_pred` (pre-graph per-class logits) to feed into the
    estimator, and uses category_aware=True target computation by
    default -- this is the CA-AVA revision.
    """

    def __init__(self, in_dim: int, v_min: int, v_max: int, region_pred_channels: int = 3):
        super().__init__()
        self.estimator = ComplexityEstimator(in_dim, region_pred_channels)
        self.v_min, self.v_max = v_min, v_max
        self.register_buffer('running_mean_v', torch.tensor(float(v_min + v_max) / 2))

    def forward(self, F_shared: torch.Tensor, mode: str = 'ava', c_target: torch.Tensor = None,
                region_pred: torch.Tensor = None):
        B = F_shared.shape[0]
        device = F_shared.device
        c_pred = self.estimator(F_shared, region_pred)

        if mode == 'ava':
            V = vertex_budget_from_c(c_pred, self.v_min, self.v_max)
            if self.training:
                with torch.no_grad():
                    self.running_mean_v.mul_(0.99).add_(0.01 * V.float().mean())
        elif mode == 'fixed':
            V = torch.full((B,), self.v_max, device=device, dtype=torch.long)
        elif mode == 'average':
            v_bar = int(round(self.running_mean_v.item()))
            v_bar = max(self.v_min, min(self.v_max, v_bar))
            V = torch.full((B,), v_bar, device=device, dtype=torch.long)
        elif mode == 'random':
            V = torch.randint(self.v_min, self.v_max + 1, (B,), device=device)
        elif mode == 'oracle':
            assert c_target is not None, "oracle mode requires ground-truth c_target"
            V = vertex_budget_from_c(c_target, self.v_min, self.v_max)
        else:
            raise ValueError(f"unknown AVA mode: {mode}")

        mask = build_vertex_mask(V, self.v_max)
        return mask, c_pred, V
