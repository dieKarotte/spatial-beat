"""Loss and matching skeleton for Spatial-BEATs encoder-only training.

This file defines the target contracts and loss interfaces that supervise the
fixed-slot readout heads. The internal matching and loss computation logic is
left unimplemented on purpose.
"""

from dataclasses import dataclass
import itertools
from typing import Dict, List, Optional, TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import Tensor

from spatial_modules import (
    FrameACCDOAPredictionOutput,
    FrameSlotPredictionOutput,
    FrameTrackPredictionOutput,
    MonoTaskPredictionOutput,
    PreTrunkASTPredictionOutput,
    SpatialPredictionOutput,
)

if TYPE_CHECKING:
    from spatial_dataset import SpatialBatch


@dataclass
class SpatialLossConfig:
    """Configuration for slot matching and multi-task losses."""

    num_azi_bins: int = 360
    num_ele_bins: int = 180
    num_distance_bins: int = 21
    distance_bin_size_m: float = 0.5
    target_token_rate: float = 2.5
    max_sources: int = 4

    lambda_activity: float = 1.0
    lambda_azi: float = 1.0
    lambda_ele: float = 1.0
    lambda_dist: float = 1.0
    lambda_cls_aux: float = 1.0
    lambda_temp: float = 0.0
    lambda_direction: float = 0.0

    distance_loss_type: str = "smooth_l1"
    activity_loss_type: str = "bce"
    matching_strategy: str = "per_step_fixed_slot"
    supervision_mode: str = "fixed_slot"
    azi_loss_type: str = "soft_circular_ce"
    ele_loss_type: str = "soft_gaussian_ce"
    azi_soft_label_sigma_deg: float = 10.0
    ele_soft_label_sigma_deg: float = 10.0

    # Frame-level multi-source supervision (routes A/B/C). Only used when
    # supervision_mode is one of {"local_spatial_slot", "local_spatial_track",
    # "local_spatial_accdoa"}; ignored otherwise.
    lambda_frame_activity: float = 1.0
    lambda_frame_class: float = 1.0
    lambda_frame_direction: float = 1.0
    lambda_frame_distance: float = 1.0
    lambda_clip_aux: float = 0.1
    frame_num_slots: int = 4
    frame_accdoa_activity_threshold: float = 0.5


@dataclass
class FixedSlotMatchingResult:
    """Assignment object for fixed-slot supervision.

    Attributes:
        matched_slot_indices:
            [B, N_gt_max, T_s_max] integer slot index selected for each GT source
            at each valid time step. Invalid entries may be filled with -1.
        matched_valid_mask:
            [B, N_gt_max, T_s_max] boolean mask where True marks a valid
            assignment between a GT source and one of the K fixed slots.
        window_mask:
            [B, N_gt_max, T_s_max] boolean mask of weak valid supervision windows.
    """

    matched_slot_indices: Tensor
    matched_valid_mask: Tensor
    window_mask: Tensor


@dataclass
class SpatialLossOutput:
    """Structured multi-task loss output."""

    loss_total: Tensor
    loss_activity: Tensor
    loss_azi: Tensor
    loss_ele: Tensor
    loss_dist: Tensor
    loss_cls_aux: Tensor
    loss_temp: Tensor
    loss_direction: Tensor


@dataclass
class SpatialMetricOutput:
    """Structured validation metrics for matched spatial predictions."""

    activity_acc: Tensor
    activity_precision: Tensor
    activity_recall: Tensor
    class_acc: Tensor
    azi_mae_deg: Tensor
    ele_mae_deg: Tensor
    dist_mae: Tensor
    matched_count: Tensor


def build_time_window_mask(
    source_start_time_seconds: Tensor,
    source_end_time_seconds: Tensor,
    source_valid_mask: Tensor,
    clip_duration_seconds: Tensor,
    target_num_steps: Tensor,
    t_s_max: int,
) -> Tensor:
    """Project weak source time windows to the padded temporal token axis.

    Args:
        source_start_time_seconds:
            [B, N_gt_max] source start times in seconds.
        source_end_time_seconds:
            [B, N_gt_max] source end times in seconds.
        source_valid_mask:
            [B, N_gt_max] boolean mask where True marks real sources.
        clip_duration_seconds:
            [B] valid clip durations.
        target_num_steps:
            [B] per-sample valid temporal token counts:
                T_s_i = round(duration_i * target_token_rate)
        t_s_max:
            Max temporal token length in the current batch.

    Returns:
        Tensor:
            [B, N_gt_max, T_s_max] boolean weak supervision window mask.
    """
    batch_size, num_gt = source_start_time_seconds.shape
    device = source_start_time_seconds.device
    window_mask = torch.zeros(batch_size, num_gt, t_s_max, dtype=torch.bool, device=device)

    for batch_index in range(batch_size):
        valid_steps = int(target_num_steps[batch_index].item())
        valid_steps = max(valid_steps, 1)
        clip_duration = float(max(clip_duration_seconds[batch_index].item(), 1e-6))
        for gt_index in range(num_gt):
            if not bool(source_valid_mask[batch_index, gt_index]):
                continue
            start = float(source_start_time_seconds[batch_index, gt_index].item())
            end = float(source_end_time_seconds[batch_index, gt_index].item())
            start = min(max(start, 0.0), clip_duration)
            end = min(max(end, start), clip_duration)
            start_idx = int(torch.floor(torch.tensor(start / clip_duration * valid_steps)).item())
            end_idx = int(torch.ceil(torch.tensor(end / clip_duration * valid_steps)).item())
            start_idx = max(0, min(start_idx, valid_steps - 1))
            end_idx = max(start_idx + 1, min(end_idx, valid_steps))
            window_mask[batch_index, gt_index, start_idx:end_idx] = True

    return window_mask


def build_primary_source_window_mask(
    batch: "SpatialBatch",
    t_s_max: int,
) -> Tensor:
    """Build a single-source weak time mask for mono_ast supervision.

    This path is intended for ov1-style data where each clip contains exactly
    one source after cropping. The first valid source window is projected to the
    temporal token axis and returned as [B, T_s_max].
    """
    valid_source_counts = batch.source_valid_mask.sum(dim=1)
    if not torch.all(valid_source_counts == 1):
        raise ValueError(
            "mono_ast supervision expects exactly one valid source per sample; "
            f"got counts={valid_source_counts.tolist()}"
        )
    window_mask = build_time_window_mask(
        source_start_time_seconds=batch.source_start_time_seconds[:, :1],
        source_end_time_seconds=batch.source_end_time_seconds[:, :1],
        source_valid_mask=batch.source_valid_mask[:, :1],
        clip_duration_seconds=batch.clip_duration_seconds,
        target_num_steps=batch.target_num_steps,
        t_s_max=t_s_max,
    )
    return window_mask[:, 0]


def discretize_direction_targets(
    source_azimuth_deg: Tensor,
    source_elevation_deg: Tensor,
    num_azi_bins: int,
    num_ele_bins: int,
) -> Dict[str, Tensor]:
    """Convert continuous direction labels to classification bins.

    Args:
        source_azimuth_deg:
            [B, N_gt_max] azimuth values in degrees.
        source_elevation_deg:
            [B, N_gt_max] elevation values in degrees.

    Returns:
        Dict[str, Tensor]:
            Suggested keys:
                - azi_bin_indices: [B, N_gt_max]
                - ele_bin_indices: [B, N_gt_max]
    """
    azi = torch.remainder(source_azimuth_deg, 360.0)
    azi_bin_indices = torch.floor(azi).long().clamp(min=0, max=num_azi_bins - 1)

    ele = torch.clamp(source_elevation_deg + 90.0, min=0.0, max=179.999)
    ele_bin_indices = torch.floor(ele).long().clamp(min=0, max=num_ele_bins - 1)

    return {
        "azi_bin_indices": azi_bin_indices,
        "ele_bin_indices": ele_bin_indices,
    }


def discretize_distance_targets(
    source_distance_m: Tensor,
    num_distance_bins: int,
    distance_bin_size_m: float,
) -> Tensor:
    """Convert continuous distance labels to fixed-width distance bins."""
    dist_bin = torch.round(source_distance_m / max(float(distance_bin_size_m), 1e-6))
    return dist_bin.long().clamp(min=0, max=num_distance_bins - 1)


def _circular_distance_deg(
    a_deg: Tensor,
    b_deg: Tensor,
) -> Tensor:
    """Compute wrapped circular distance in degrees on [0, 360)."""
    return torch.abs(torch.remainder(a_deg - b_deg + 180.0, 360.0) - 180.0)


def _expected_azimuth_deg_from_logits(logits: Tensor) -> Tensor:
    """Compute the circular mean azimuth from classification logits.

    Args:
        logits:
            [..., num_azi_bins]

    Returns:
        Tensor:
            [...] circular-mean azimuth in [0, 360).
    """
    probs = torch.softmax(logits, dim=-1)
    centers_deg = torch.arange(logits.size(-1), device=logits.device, dtype=logits.dtype)
    centers_rad = torch.deg2rad(centers_deg)
    sin_mean = torch.sum(probs * torch.sin(centers_rad), dim=-1)
    cos_mean = torch.sum(probs * torch.cos(centers_rad), dim=-1)
    mean_rad = torch.atan2(sin_mean, cos_mean)
    return torch.remainder(torch.rad2deg(mean_rad), 360.0)


def _expected_elevation_deg_from_logits(logits: Tensor) -> Tensor:
    """Compute the expected elevation in degrees from classification logits."""
    probs = torch.softmax(logits, dim=-1)
    centers_deg = torch.arange(logits.size(-1), device=logits.device, dtype=logits.dtype) - 90.0
    return torch.sum(probs * centers_deg, dim=-1)


def _direction_vector_from_azi_ele_deg(
    azimuth_deg: Tensor,
    elevation_deg: Tensor,
) -> Tensor:
    """Convert spherical azimuth/elevation labels to unit Cartesian vectors."""
    azi_rad = torch.deg2rad(azimuth_deg)
    ele_rad = torch.deg2rad(elevation_deg)
    cos_ele = torch.cos(ele_rad)
    return torch.stack(
        [
            cos_ele * torch.cos(azi_rad),
            cos_ele * torch.sin(azi_rad),
            torch.sin(ele_rad),
        ],
        dim=-1,
    )


def _azi_ele_deg_from_direction_vector(direction: Tensor) -> tuple[Tensor, Tensor]:
    """Convert Cartesian direction vectors to azimuth/elevation in degrees."""
    direction = F.normalize(direction, dim=-1)
    x = direction[..., 0]
    y = direction[..., 1]
    z = torch.clamp(direction[..., 2], min=-1.0, max=1.0)
    azimuth_deg = torch.remainder(torch.rad2deg(torch.atan2(y, x)), 360.0)
    elevation_deg = torch.rad2deg(torch.asin(z))
    return azimuth_deg, elevation_deg


def _build_circular_soft_targets(
    target_deg: Tensor,
    num_bins: int,
    sigma_deg: float,
) -> Tensor:
    """Build circular Gaussian soft labels over azimuth bins."""
    centers_deg = torch.arange(num_bins, device=target_deg.device, dtype=target_deg.dtype)
    delta = _circular_distance_deg(centers_deg.unsqueeze(0), target_deg.unsqueeze(-1))
    sigma = max(float(sigma_deg), 1e-3)
    soft_targets = torch.exp(-0.5 * (delta / sigma) ** 2)
    soft_targets = soft_targets / torch.clamp(soft_targets.sum(dim=-1, keepdim=True), min=1e-8)
    return soft_targets


def _build_gaussian_soft_targets(
    target_deg: Tensor,
    num_bins: int,
    sigma_deg: float,
    offset_deg: float,
) -> Tensor:
    """Build Gaussian soft labels over a linear elevation bin axis."""
    centers_deg = torch.arange(num_bins, device=target_deg.device, dtype=target_deg.dtype) + offset_deg
    delta = centers_deg.unsqueeze(0) - target_deg.unsqueeze(-1)
    sigma = max(float(sigma_deg), 1e-3)
    soft_targets = torch.exp(-0.5 * (delta / sigma) ** 2)
    soft_targets = soft_targets / torch.clamp(soft_targets.sum(dim=-1, keepdim=True), min=1e-8)
    return soft_targets


def _soft_cross_entropy(
    logits: Tensor,
    soft_targets: Tensor,
) -> Tensor:
    """Soft-label cross-entropy loss."""
    log_probs = F.log_softmax(logits, dim=-1)
    return -(soft_targets * log_probs).sum(dim=-1).mean()


def _match_active_sources_to_slots(cost_matrix: Tensor) -> Tensor:
    """Brute-force assignment for up to K=4 slots.

    Args:
        cost_matrix:
            [num_active_gt, K] pairwise costs.

    Returns:
        Tensor:
            [num_active_gt] slot index assigned to each active GT row.
    """
    num_active_gt, num_slots = cost_matrix.shape
    slot_indices = list(range(num_slots))
    best_perm = None
    best_cost = None
    for perm in itertools.permutations(slot_indices, num_active_gt):
        total_cost = 0.0
        for gt_row, slot_idx in enumerate(perm):
            total_cost += float(cost_matrix[gt_row, slot_idx].item())
        if best_cost is None or total_cost < best_cost:
            best_cost = total_cost
            best_perm = perm

    return torch.tensor(best_perm, device=cost_matrix.device, dtype=torch.long)


def _collect_matched_rows(
    matching_result: FixedSlotMatchingResult,
    batch: "SpatialBatch",
    device: torch.device,
) -> Dict[str, object]:
    """Collect matched slot rows and aligned GT targets.

    Returns:
        Dict[str, object]:
            Keys:
                - row_tensor: [N_match, 3] or None
                - gt_index_tensor: [N_match] or None
                - azi_target_deg: [N_match] or None
                - ele_target_deg: [N_match] or None
                - dist_target: [N_match] or None
                - cls_target: [N_match] or None
    """
    matched_rows = []
    matched_gt_indices = []
    matched_azi_targets = []
    matched_ele_targets = []
    matched_dist_targets = []
    matched_cls_targets = []

    for batch_index in range(batch.source_class_indices.size(0)):
        num_gt = batch.source_class_indices.size(1)
        for gt_index in range(num_gt):
            valid_times = torch.nonzero(
                matching_result.matched_valid_mask[batch_index, gt_index],
                as_tuple=False,
            ).flatten()
            for time_index in valid_times:
                slot_index = int(matching_result.matched_slot_indices[batch_index, gt_index, time_index].item())
                if slot_index < 0:
                    continue
                matched_rows.append((batch_index, int(time_index.item()), slot_index))
                matched_gt_indices.append(gt_index)
                matched_azi_targets.append(float(batch.source_azimuth_deg[batch_index, gt_index].item()))
                matched_ele_targets.append(float(batch.source_elevation_deg[batch_index, gt_index].item()))
                matched_dist_targets.append(float(batch.source_distance[batch_index, gt_index].item()))
                matched_cls_targets.append(int(batch.source_class_indices[batch_index, gt_index].item()))

    if not matched_rows:
        return {
            "row_tensor": None,
            "gt_index_tensor": None,
            "azi_target_deg": None,
            "ele_target_deg": None,
            "dist_target": None,
            "cls_target": None,
        }

    return {
        "row_tensor": torch.tensor(matched_rows, device=device, dtype=torch.long),
        "gt_index_tensor": torch.tensor(matched_gt_indices, device=device, dtype=torch.long),
        "azi_target_deg": torch.tensor(matched_azi_targets, device=device, dtype=torch.float32),
        "ele_target_deg": torch.tensor(matched_ele_targets, device=device, dtype=torch.float32),
        "dist_target": torch.tensor(matched_dist_targets, device=device, dtype=torch.float32),
        "cls_target": torch.tensor(matched_cls_targets, device=device, dtype=torch.long),
    }


def match_fixed_slots(
    prediction_output: SpatialPredictionOutput,
    batch: "SpatialBatch",
    temporal_padding_mask: Optional[Tensor],
    config: SpatialLossConfig,
) -> FixedSlotMatchingResult:
    """Match ground-truth sources to K fixed slots at each valid time step.

    Args:
        prediction_output:
            Slot-level prediction tensors with padded time dimension T_s_max.
        batch:
            Collated SpatialBatch with source labels and weak time windows.
        temporal_padding_mask:
            Optional [B, T_s_max] mask where True marks padded time steps.
        config:
            Loss and matching configuration.

    Returns:
        FixedSlotMatchingResult:
            Slot assignment object consumed by the loss computation.
    """
    pred_activity = prediction_output.pred_activity.detach()
    pred_azi_logits = prediction_output.pred_azi_logits.detach()
    pred_ele_logits = prediction_output.pred_ele_logits.detach()
    pred_dist = prediction_output.pred_dist.detach()
    pred_class_logits = prediction_output.pred_class_logits.detach()

    batch_size, t_s_max, num_slots = pred_activity.shape
    _, num_gt = batch.source_class_indices.shape

    window_mask = build_time_window_mask(
        source_start_time_seconds=batch.source_start_time_seconds.to(pred_activity.device),
        source_end_time_seconds=batch.source_end_time_seconds.to(pred_activity.device),
        source_valid_mask=batch.source_valid_mask.to(pred_activity.device),
        clip_duration_seconds=batch.clip_duration_seconds.to(pred_activity.device),
        target_num_steps=batch.target_num_steps.to(pred_activity.device),
        t_s_max=t_s_max,
    )
    matched_slot_indices = torch.full(
        (batch_size, num_gt, t_s_max),
        fill_value=-1,
        dtype=torch.long,
        device=pred_activity.device,
    )
    matched_valid_mask = torch.zeros(
        batch_size,
        num_gt,
        t_s_max,
        dtype=torch.bool,
        device=pred_activity.device,
    )

    for batch_index in range(batch_size):
        valid_steps = int(batch.target_num_steps[batch_index].item())
        for time_index in range(valid_steps):
            if temporal_padding_mask is not None and bool(temporal_padding_mask[batch_index, time_index]):
                continue
            active_gt = torch.nonzero(window_mask[batch_index, :, time_index], as_tuple=False).flatten()
            if active_gt.numel() == 0:
                continue
            if active_gt.numel() > num_slots:
                active_gt = active_gt[:num_slots]

            cost_matrix = torch.zeros(active_gt.numel(), num_slots, device=pred_activity.device)
            for row_index, gt_index in enumerate(active_gt):
                gt_class = int(batch.source_class_indices[batch_index, gt_index].item())
                gt_azi_deg = float(batch.source_azimuth_deg[batch_index, gt_index].item())
                gt_ele_deg = float(batch.source_elevation_deg[batch_index, gt_index].item())
                gt_dist = float(batch.source_distance[batch_index, gt_index].item())

                class_nll = -F.log_softmax(pred_class_logits[batch_index, time_index], dim=-1)[:, gt_class]
                pred_azi_deg = _expected_azimuth_deg_from_logits(pred_azi_logits[batch_index, time_index])
                pred_ele_deg = _expected_elevation_deg_from_logits(pred_ele_logits[batch_index, time_index])
                azi_cost = _circular_distance_deg(
                    pred_azi_deg,
                    torch.full_like(pred_azi_deg, gt_azi_deg),
                ) / 180.0
                ele_cost = torch.abs(pred_ele_deg - gt_ele_deg) / 90.0
                dist_l1 = torch.abs(pred_dist[batch_index, time_index, :, 0] - gt_dist)
                act_cost = 1.0 - torch.sigmoid(pred_activity[batch_index, time_index])

                cost_matrix[row_index] = (
                    act_cost
                    + class_nll
                    + azi_cost
                    + ele_cost
                    + dist_l1
                )

            assignment = _match_active_sources_to_slots(cost_matrix)
            for row_index, gt_index in enumerate(active_gt):
                matched_slot_indices[batch_index, gt_index, time_index] = assignment[row_index]
                matched_valid_mask[batch_index, gt_index, time_index] = True

    return FixedSlotMatchingResult(
        matched_slot_indices=matched_slot_indices,
        matched_valid_mask=matched_valid_mask,
        window_mask=window_mask,
    )


def compute_spatial_losses(
    prediction_output: SpatialPredictionOutput,
    matching_result: FixedSlotMatchingResult,
    batch: "SpatialBatch",
    temporal_padding_mask: Optional[Tensor],
    config: SpatialLossConfig,
) -> SpatialLossOutput:
    """Compute multi-task losses for encoder-only Spatial-BEATs training.

    Expected loss terms:
        - activity / objectness loss
        - azimuth classification loss
        - elevation classification loss
        - distance regression loss
        - auxiliary source class loss
        - optional temporal consistency regularization

    Args:
        prediction_output:
            Slot-level prediction tensors with padded time dimension T_s_max.
        matching_result:
            Output of per-step fixed-slot matching.
        batch:
            Collated source-level targets.
        temporal_padding_mask:
            Optional [B, T_s_max] mask where True marks padded time steps.
        config:
            Multi-task loss configuration.

    Returns:
        SpatialLossOutput:
            Structured total loss and each component loss.
    """
    pred_activity = prediction_output.pred_activity
    pred_azi_logits = prediction_output.pred_azi_logits
    pred_ele_logits = prediction_output.pred_ele_logits
    pred_dist = prediction_output.pred_dist
    pred_class_logits = prediction_output.pred_class_logits

    batch_size, t_s_max, num_slots = pred_activity.shape
    device = pred_activity.device

    valid_time_mask = torch.ones(batch_size, t_s_max, dtype=torch.bool, device=device)
    if temporal_padding_mask is not None:
        valid_time_mask = ~temporal_padding_mask.to(device)

    activity_target = torch.zeros_like(pred_activity)
    activity_valid_mask = valid_time_mask.unsqueeze(-1).expand_as(pred_activity)
    matched = _collect_matched_rows(matching_result=matching_result, batch=batch, device=device)
    row_tensor = matched["row_tensor"]
    azi_target_deg = matched["azi_target_deg"]
    ele_target_deg = matched["ele_target_deg"]
    dist_target = matched["dist_target"]
    cls_target = matched["cls_target"]

    if row_tensor is not None:
        activity_target[row_tensor[:, 0], row_tensor[:, 1], row_tensor[:, 2]] = 1.0

    if config.activity_loss_type == "bce":
        loss_activity_all = F.binary_cross_entropy_with_logits(
            pred_activity,
            activity_target,
            reduction="none",
        )
    else:
        raise ValueError(f"Unsupported activity_loss_type: {config.activity_loss_type}")
    loss_activity = loss_activity_all[activity_valid_mask].mean() if activity_valid_mask.any() else pred_activity.sum() * 0.0

    if row_tensor is not None:
        pred_azi_sel = pred_azi_logits[row_tensor[:, 0], row_tensor[:, 1], row_tensor[:, 2]]
        pred_ele_sel = pred_ele_logits[row_tensor[:, 0], row_tensor[:, 1], row_tensor[:, 2]]
        pred_dist_sel = pred_dist[row_tensor[:, 0], row_tensor[:, 1], row_tensor[:, 2], 0]
        pred_cls_sel = pred_class_logits[row_tensor[:, 0], row_tensor[:, 1], row_tensor[:, 2]]
        assert azi_target_deg is not None and ele_target_deg is not None
        assert dist_target is not None and cls_target is not None
        azi_target_deg = azi_target_deg.to(dtype=pred_azi_sel.dtype)
        ele_target_deg = ele_target_deg.to(dtype=pred_ele_sel.dtype)
        dist_target = dist_target.to(dtype=pred_dist.dtype)

        if config.azi_loss_type == "soft_circular_ce":
            azi_soft_target = _build_circular_soft_targets(
                target_deg=torch.remainder(azi_target_deg, 360.0),
                num_bins=pred_azi_sel.size(-1),
                sigma_deg=config.azi_soft_label_sigma_deg,
            )
            loss_azi = _soft_cross_entropy(pred_azi_sel, azi_soft_target)
        elif config.azi_loss_type == "hard_ce":
            azi_target = torch.remainder(torch.floor(azi_target_deg), pred_azi_sel.size(-1)).long()
            loss_azi = F.cross_entropy(pred_azi_sel, azi_target)
        else:
            raise ValueError(f"Unsupported azi_loss_type: {config.azi_loss_type}")

        if config.ele_loss_type == "soft_gaussian_ce":
            ele_soft_target = _build_gaussian_soft_targets(
                target_deg=torch.clamp(ele_target_deg, min=-90.0, max=89.999),
                num_bins=pred_ele_sel.size(-1),
                sigma_deg=config.ele_soft_label_sigma_deg,
                offset_deg=-90.0,
            )
            loss_ele = _soft_cross_entropy(pred_ele_sel, ele_soft_target)
        elif config.ele_loss_type == "hard_ce":
            ele_target = torch.floor(torch.clamp(ele_target_deg + 90.0, min=0.0, max=179.999)).long()
            loss_ele = F.cross_entropy(pred_ele_sel, ele_target)
        else:
            raise ValueError(f"Unsupported ele_loss_type: {config.ele_loss_type}")

        loss_cls_aux = F.cross_entropy(pred_cls_sel, cls_target)
        loss_dist = F.smooth_l1_loss(pred_dist_sel, dist_target)
    else:
        zero = pred_activity.sum() * 0.0
        loss_azi = zero
        loss_ele = zero
        loss_cls_aux = zero
        loss_dist = zero
    loss_direction = pred_activity.sum() * 0.0

    temporal_smoothness_terms = []
    for batch_index in range(batch_size):
        num_gt = batch.source_class_indices.size(1)
        for gt_index in range(num_gt):
            valid_times = torch.nonzero(
                matching_result.matched_valid_mask[batch_index, gt_index],
                as_tuple=False,
            ).flatten()
            if valid_times.numel() < 2:
                continue
            prev_time = int(valid_times[0].item())
            prev_slot = int(matching_result.matched_slot_indices[batch_index, gt_index, prev_time].item())
            for next_time_tensor in valid_times[1:]:
                next_time = int(next_time_tensor.item())
                next_slot = int(matching_result.matched_slot_indices[batch_index, gt_index, next_time].item())
                prev_dist = pred_dist[batch_index, prev_time, prev_slot, 0]
                next_dist = pred_dist[batch_index, next_time, next_slot, 0]
                prev_act = torch.sigmoid(pred_activity[batch_index, prev_time, prev_slot])
                next_act = torch.sigmoid(pred_activity[batch_index, next_time, next_slot])
                temporal_smoothness_terms.append(torch.abs(next_dist - prev_dist))
                temporal_smoothness_terms.append(torch.abs(next_act - prev_act))
                prev_time, prev_slot = next_time, next_slot

    if temporal_smoothness_terms:
        loss_temp = torch.stack(temporal_smoothness_terms).mean()
    else:
        loss_temp = pred_activity.sum() * 0.0

    loss_total = (
        config.lambda_activity * loss_activity
        + config.lambda_azi * loss_azi
        + config.lambda_ele * loss_ele
        + config.lambda_dist * loss_dist
        + config.lambda_cls_aux * loss_cls_aux
        + config.lambda_temp * loss_temp
        + config.lambda_direction * loss_direction
    )

    return SpatialLossOutput(
        loss_total=loss_total,
        loss_activity=loss_activity,
        loss_azi=loss_azi,
        loss_ele=loss_ele,
        loss_dist=loss_dist,
        loss_cls_aux=loss_cls_aux,
        loss_temp=loss_temp,
        loss_direction=loss_direction,
    )


def compute_mono_ast_losses(
    prediction_output: MonoTaskPredictionOutput,
    batch: "SpatialBatch",
    config: SpatialLossConfig,
) -> SpatialLossOutput:
    """Compute single-source Spatial-AST-style losses without slot matching."""
    valid_source_counts = batch.source_valid_mask.sum(dim=1)
    if not torch.all(valid_source_counts == 1):
        raise ValueError(
            "mono_ast supervision expects exactly one valid source per sample; "
            f"got counts={valid_source_counts.tolist()}"
        )

    cls_target = batch.source_class_indices[:, 0].to(prediction_output.pred_class_logits.device)
    azi_target_deg = batch.source_azimuth_deg[:, 0].to(prediction_output.pred_direction.device)
    ele_target_deg = batch.source_elevation_deg[:, 0].to(prediction_output.pred_direction.device)
    dist_target = batch.source_distance[:, 0].to(prediction_output.pred_distance.device)
    gt_direction = _direction_vector_from_azi_ele_deg(azi_target_deg, ele_target_deg).to(
        prediction_output.pred_direction.dtype
    )

    loss_cls_aux = F.cross_entropy(prediction_output.pred_class_logits, cls_target)
    pred_direction = F.normalize(prediction_output.pred_direction, dim=-1)
    loss_direction = (1.0 - (pred_direction * gt_direction).sum(dim=-1)).mean()
    loss_dist = F.smooth_l1_loss(prediction_output.pred_distance[:, 0], dist_target)

    zero = loss_cls_aux.new_zeros(())
    loss_total = (
        config.lambda_cls_aux * loss_cls_aux
        + config.lambda_direction * loss_direction
        + config.lambda_dist * loss_dist
    )
    return SpatialLossOutput(
        loss_total=loss_total,
        loss_activity=zero,
        loss_azi=zero,
        loss_ele=zero,
        loss_dist=loss_dist,
        loss_cls_aux=loss_cls_aux,
        loss_temp=zero,
        loss_direction=loss_direction,
    )


def compute_mono_ast_validation_metrics(
    prediction_output: MonoTaskPredictionOutput,
    batch: "SpatialBatch",
) -> SpatialMetricOutput:
    """Compute single-source validation metrics for the mono_ast path."""
    valid_source_counts = batch.source_valid_mask.sum(dim=1)
    if not torch.all(valid_source_counts == 1):
        raise ValueError(
            "mono_ast supervision expects exactly one valid source per sample; "
            f"got counts={valid_source_counts.tolist()}"
        )

    cls_target = batch.source_class_indices[:, 0].to(prediction_output.pred_class_logits.device)
    azi_target_deg = batch.source_azimuth_deg[:, 0].to(prediction_output.pred_direction.device)
    ele_target_deg = batch.source_elevation_deg[:, 0].to(prediction_output.pred_direction.device)
    dist_target = batch.source_distance[:, 0].to(prediction_output.pred_distance.device)

    pred_class_idx = prediction_output.pred_class_logits.argmax(dim=-1)
    pred_azi_deg, pred_ele_deg = _azi_ele_deg_from_direction_vector(prediction_output.pred_direction)
    pred_dist = prediction_output.pred_distance[:, 0]

    zero = pred_dist.new_zeros(())
    return SpatialMetricOutput(
        activity_acc=zero,
        activity_precision=zero,
        activity_recall=zero,
        class_acc=(pred_class_idx == cls_target).float().mean(),
        azi_mae_deg=_circular_distance_deg(pred_azi_deg, azi_target_deg).mean(),
        ele_mae_deg=torch.abs(pred_ele_deg - ele_target_deg).mean(),
        dist_mae=torch.abs(pred_dist - dist_target).mean(),
        matched_count=torch.tensor(
            float(prediction_output.pred_class_logits.size(0)),
            device=pred_dist.device,
            dtype=pred_dist.dtype,
        ),
    )


def build_mono_ast_validation_examples(
    prediction_output: MonoTaskPredictionOutput,
    batch: "SpatialBatch",
    max_examples: int = 16,
) -> List[Dict[str, object]]:
    """Build qualitative validation examples for single-source mono_ast runs."""
    pred_azi_deg, pred_ele_deg = _azi_ele_deg_from_direction_vector(prediction_output.pred_direction)
    pred_class_idx = prediction_output.pred_class_logits.argmax(dim=-1)
    pred_class_prob = prediction_output.pred_class_logits.softmax(dim=-1).amax(dim=-1)

    examples: List[Dict[str, object]] = []
    limit = min(int(max_examples), len(batch.sample_ids))
    for idx in range(limit):
        examples.append(
            {
                "sample_id": batch.sample_ids[idx],
                "gt_class_index": int(batch.source_class_indices[idx, 0].item()),
                "gt_class_name": batch.source_class_labels[idx][0] if batch.source_class_labels else None,
                "pred_class_index": int(pred_class_idx[idx].item()),
                "pred_class_confidence": float(pred_class_prob[idx].item()),
                "gt_azimuth_deg": float(batch.source_azimuth_deg[idx, 0].item()),
                "pred_azimuth_deg": float(pred_azi_deg[idx].item()),
                "gt_elevation_deg": float(batch.source_elevation_deg[idx, 0].item()),
                "pred_elevation_deg": float(pred_ele_deg[idx].item()),
                "gt_distance_m": float(batch.source_distance[idx, 0].item()),
                "pred_distance_m": float(prediction_output.pred_distance[idx, 0].item()),
            }
        )
    return examples


def compute_pretrunk_ast_losses(
    prediction_output: PreTrunkASTPredictionOutput,
    batch: "SpatialBatch",
    config: SpatialLossConfig,
) -> SpatialLossOutput:
    """Compute Spatial-AST-style CE losses from task tokens inside the trunk.

    This path is intentionally single-source. It is used to validate whether
    pre-trunk distance/DoA/class task tokens can learn ov1 before reintroducing
    multi-source matching.
    """
    valid_source_counts = batch.source_valid_mask.sum(dim=1)
    if not torch.all(valid_source_counts == 1):
        raise ValueError(
            "pretrunk_ast supervision expects exactly one valid source per sample; "
            f"got counts={valid_source_counts.tolist()}"
        )

    device = prediction_output.pred_class_logits.device
    cls_target = batch.source_class_indices[:, 0].to(device)
    azi_target_deg = batch.source_azimuth_deg[:, 0].to(device)
    ele_target_deg = batch.source_elevation_deg[:, 0].to(device)
    dist_target = batch.source_distance[:, 0].to(device)

    direction_bins = discretize_direction_targets(
        source_azimuth_deg=azi_target_deg,
        source_elevation_deg=ele_target_deg,
        num_azi_bins=config.num_azi_bins,
        num_ele_bins=config.num_ele_bins,
    )
    distance_bins = discretize_distance_targets(
        source_distance_m=dist_target,
        num_distance_bins=config.num_distance_bins,
        distance_bin_size_m=config.distance_bin_size_m,
    )

    loss_cls_aux = F.cross_entropy(prediction_output.pred_class_logits, cls_target)
    loss_dist = F.cross_entropy(prediction_output.pred_distance_logits, distance_bins)
    loss_azi = F.cross_entropy(prediction_output.pred_azi_logits, direction_bins["azi_bin_indices"])
    loss_ele = F.cross_entropy(prediction_output.pred_ele_logits, direction_bins["ele_bin_indices"])
    loss_direction = loss_azi + loss_ele

    zero = loss_cls_aux.new_zeros(())
    loss_total = (
        config.lambda_cls_aux * loss_cls_aux
        + config.lambda_dist * loss_dist
        + config.lambda_azi * loss_azi
        + config.lambda_ele * loss_ele
        + config.lambda_direction * loss_direction
    )
    return SpatialLossOutput(
        loss_total=loss_total,
        loss_activity=zero,
        loss_azi=loss_azi,
        loss_ele=loss_ele,
        loss_dist=loss_dist,
        loss_cls_aux=loss_cls_aux,
        loss_temp=zero,
        loss_direction=loss_direction,
    )


def compute_pretrunk_ast_validation_metrics(
    prediction_output: PreTrunkASTPredictionOutput,
    batch: "SpatialBatch",
    config: SpatialLossConfig,
) -> SpatialMetricOutput:
    """Compute source-level metrics for the pre-trunk Spatial-AST branch."""
    valid_source_counts = batch.source_valid_mask.sum(dim=1)
    if not torch.all(valid_source_counts == 1):
        raise ValueError(
            "pretrunk_ast supervision expects exactly one valid source per sample; "
            f"got counts={valid_source_counts.tolist()}"
        )

    device = prediction_output.pred_class_logits.device
    cls_target = batch.source_class_indices[:, 0].to(device)
    azi_target_deg = batch.source_azimuth_deg[:, 0].to(device)
    ele_target_deg = batch.source_elevation_deg[:, 0].to(device)
    dist_target = batch.source_distance[:, 0].to(device)

    pred_class_idx = prediction_output.pred_class_logits.argmax(dim=-1)
    pred_azi_deg = prediction_output.pred_azi_logits.argmax(dim=-1).to(dtype=azi_target_deg.dtype)
    pred_ele_deg = prediction_output.pred_ele_logits.argmax(dim=-1).to(dtype=ele_target_deg.dtype) - 90.0
    pred_dist = (
        prediction_output.pred_distance_logits.argmax(dim=-1).to(dtype=dist_target.dtype)
        * float(config.distance_bin_size_m)
    )

    zero = dist_target.new_zeros(())
    return SpatialMetricOutput(
        activity_acc=zero,
        activity_precision=zero,
        activity_recall=zero,
        class_acc=(pred_class_idx == cls_target).float().mean(),
        azi_mae_deg=_circular_distance_deg(pred_azi_deg, azi_target_deg).mean(),
        ele_mae_deg=torch.abs(pred_ele_deg - ele_target_deg).mean(),
        dist_mae=torch.abs(pred_dist - dist_target).mean(),
        matched_count=torch.tensor(
            float(prediction_output.pred_class_logits.size(0)),
            device=device,
            dtype=dist_target.dtype,
        ),
    )


def build_pretrunk_ast_validation_examples(
    prediction_output: PreTrunkASTPredictionOutput,
    batch: "SpatialBatch",
    config: SpatialLossConfig,
    max_examples: int = 16,
) -> List[Dict[str, object]]:
    """Build qualitative validation examples for the pre-trunk AST branch."""
    pred_class_idx = prediction_output.pred_class_logits.argmax(dim=-1)
    pred_class_prob = prediction_output.pred_class_logits.softmax(dim=-1).amax(dim=-1)
    pred_azi_deg = prediction_output.pred_azi_logits.argmax(dim=-1)
    pred_ele_deg = prediction_output.pred_ele_logits.argmax(dim=-1) - 90
    pred_dist = (
        prediction_output.pred_distance_logits.argmax(dim=-1).to(dtype=torch.float32)
        * float(config.distance_bin_size_m)
    )

    examples: List[Dict[str, object]] = []
    limit = min(int(max_examples), len(batch.sample_ids))
    for idx in range(limit):
        examples.append(
            {
                "sample_id": batch.sample_ids[idx],
                "gt_class_index": int(batch.source_class_indices[idx, 0].item()),
                "gt_class_name": batch.source_class_labels[idx][0] if batch.source_class_labels else None,
                "pred_class_index": int(pred_class_idx[idx].item()),
                "pred_class_confidence": float(pred_class_prob[idx].item()),
                "gt_azimuth_deg": float(batch.source_azimuth_deg[idx, 0].item()),
                "pred_azimuth_deg": float(pred_azi_deg[idx].item()),
                "gt_elevation_deg": float(batch.source_elevation_deg[idx, 0].item()),
                "pred_elevation_deg": float(pred_ele_deg[idx].item()),
                "gt_distance_m": float(batch.source_distance[idx, 0].item()),
                "pred_distance_m": float(pred_dist[idx].item()),
            }
        )
    return examples


def compute_spatial_validation_metrics(
    prediction_output: SpatialPredictionOutput,
    matching_result: FixedSlotMatchingResult,
    batch: "SpatialBatch",
    temporal_padding_mask: Optional[Tensor],
) -> SpatialMetricOutput:
    """Compute interpretable validation metrics from slot predictions.

    These metrics are meant for monitoring whether the model is learning
    spatial structure, independent of the weighted training loss.
    """
    pred_activity = prediction_output.pred_activity
    pred_azi_logits = prediction_output.pred_azi_logits
    pred_ele_logits = prediction_output.pred_ele_logits
    pred_dist = prediction_output.pred_dist
    pred_class_logits = prediction_output.pred_class_logits

    batch_size, t_s_max, _ = pred_activity.shape
    device = pred_activity.device

    valid_time_mask = torch.ones(batch_size, t_s_max, dtype=torch.bool, device=device)
    if temporal_padding_mask is not None:
        valid_time_mask = ~temporal_padding_mask.to(device)

    activity_target = torch.zeros_like(pred_activity)
    matched = _collect_matched_rows(matching_result=matching_result, batch=batch, device=device)
    row_tensor = matched["row_tensor"]
    if row_tensor is not None:
        activity_target[row_tensor[:, 0], row_tensor[:, 1], row_tensor[:, 2]] = 1.0

    activity_valid_mask = valid_time_mask.unsqueeze(-1).expand_as(pred_activity)
    activity_pred = (torch.sigmoid(pred_activity) >= 0.5).float()
    activity_true = activity_target
    valid_pred = activity_pred[activity_valid_mask]
    valid_true = activity_true[activity_valid_mask]

    if valid_true.numel() > 0:
        activity_acc = (valid_pred == valid_true).float().mean()
        true_positive = ((valid_pred == 1.0) & (valid_true == 1.0)).float().sum()
        pred_positive = (valid_pred == 1.0).float().sum()
        gt_positive = (valid_true == 1.0).float().sum()
        activity_precision = true_positive / torch.clamp(pred_positive, min=1.0)
        activity_recall = true_positive / torch.clamp(gt_positive, min=1.0)
    else:
        zero = pred_activity.sum() * 0.0
        activity_acc = zero
        activity_precision = zero
        activity_recall = zero

    if row_tensor is not None:
        assert matched["azi_target_deg"] is not None
        assert matched["ele_target_deg"] is not None
        assert matched["dist_target"] is not None
        assert matched["cls_target"] is not None
        pred_azi_sel = pred_azi_logits[row_tensor[:, 0], row_tensor[:, 1], row_tensor[:, 2]]
        pred_ele_sel = pred_ele_logits[row_tensor[:, 0], row_tensor[:, 1], row_tensor[:, 2]]
        pred_dist_sel = pred_dist[row_tensor[:, 0], row_tensor[:, 1], row_tensor[:, 2], 0]
        pred_cls_sel = pred_class_logits[row_tensor[:, 0], row_tensor[:, 1], row_tensor[:, 2]]

        azi_target_deg = matched["azi_target_deg"].to(device=device, dtype=pred_azi_sel.dtype)
        ele_target_deg = matched["ele_target_deg"].to(device=device, dtype=pred_ele_sel.dtype)
        dist_target = matched["dist_target"].to(device=device, dtype=pred_dist_sel.dtype)
        cls_target = matched["cls_target"].to(device=device)

        pred_azi_deg = _expected_azimuth_deg_from_logits(pred_azi_sel)
        pred_ele_deg = _expected_elevation_deg_from_logits(pred_ele_sel)
        pred_cls_idx = pred_cls_sel.argmax(dim=-1)

        azi_mae_deg = _circular_distance_deg(pred_azi_deg, azi_target_deg).mean()
        ele_mae_deg = torch.abs(pred_ele_deg - ele_target_deg).mean()
        dist_mae = torch.abs(pred_dist_sel - dist_target).mean()
        class_acc = (pred_cls_idx == cls_target).float().mean()
        matched_count = torch.tensor(float(row_tensor.size(0)), device=device, dtype=pred_activity.dtype)
    else:
        zero = pred_activity.sum() * 0.0
        azi_mae_deg = zero
        ele_mae_deg = zero
        dist_mae = zero
        class_acc = zero
        matched_count = zero

    return SpatialMetricOutput(
        activity_acc=activity_acc,
        activity_precision=activity_precision,
        activity_recall=activity_recall,
        class_acc=class_acc,
        azi_mae_deg=azi_mae_deg,
        ele_mae_deg=ele_mae_deg,
        dist_mae=dist_mae,
        matched_count=matched_count,
    )


def build_validation_examples(
    prediction_output: SpatialPredictionOutput,
    matching_result: FixedSlotMatchingResult,
    batch: "SpatialBatch",
    max_examples: int = 16,
) -> List[Dict[str, object]]:
    """Build a small list of validation examples for qualitative inspection."""
    device = prediction_output.pred_activity.device
    matched = _collect_matched_rows(matching_result=matching_result, batch=batch, device=device)
    row_tensor = matched["row_tensor"]
    gt_index_tensor = matched["gt_index_tensor"]
    if row_tensor is None or gt_index_tensor is None:
        return []

    pred_azi_logits = prediction_output.pred_azi_logits[row_tensor[:, 0], row_tensor[:, 1], row_tensor[:, 2]]
    pred_ele_logits = prediction_output.pred_ele_logits[row_tensor[:, 0], row_tensor[:, 1], row_tensor[:, 2]]
    pred_dist = prediction_output.pred_dist[row_tensor[:, 0], row_tensor[:, 1], row_tensor[:, 2], 0]
    pred_class_logits = prediction_output.pred_class_logits[row_tensor[:, 0], row_tensor[:, 1], row_tensor[:, 2]]
    pred_activity = prediction_output.pred_activity[row_tensor[:, 0], row_tensor[:, 1], row_tensor[:, 2]]

    pred_azi_deg = _expected_azimuth_deg_from_logits(pred_azi_logits)
    pred_ele_deg = _expected_elevation_deg_from_logits(pred_ele_logits)
    pred_class_idx = pred_class_logits.argmax(dim=-1)
    pred_class_prob = pred_class_logits.softmax(dim=-1).amax(dim=-1)
    pred_activity_prob = torch.sigmoid(pred_activity)

    examples: List[Dict[str, object]] = []
    limit = min(int(max_examples), int(row_tensor.size(0)))
    for idx in range(limit):
        batch_index = int(row_tensor[idx, 0].item())
        time_index = int(row_tensor[idx, 1].item())
        slot_index = int(row_tensor[idx, 2].item())
        gt_index = int(gt_index_tensor[idx].item())
        examples.append(
            {
                "sample_id": batch.sample_ids[batch_index],
                "time_index": time_index,
                "slot_index": slot_index,
                "gt_index": gt_index,
                "gt_class_index": int(batch.source_class_indices[batch_index, gt_index].item()),
                "gt_class_label": batch.source_class_labels[batch_index][gt_index],
                "pred_class_index": int(pred_class_idx[idx].item()),
                "pred_class_confidence": float(pred_class_prob[idx].item()),
                "gt_azimuth_deg": float(batch.source_azimuth_deg[batch_index, gt_index].item()),
                "pred_azimuth_deg": float(pred_azi_deg[idx].item()),
                "gt_elevation_deg": float(batch.source_elevation_deg[batch_index, gt_index].item()),
                "pred_elevation_deg": float(pred_ele_deg[idx].item()),
                "gt_distance": float(batch.source_distance[batch_index, gt_index].item()),
                "pred_distance": float(pred_dist[idx].item()),
                "pred_activity_prob": float(pred_activity_prob[idx].item()),
            }
        )
    return examples


# ---------------------------------------------------------------------------
# Frame-level multi-source supervision (routes A/B/C).
#
# These losses operate on the fused ``local_spatial`` embedding sequence and
# are only used when ``supervision_mode`` is one of:
#   * ``local_spatial_slot``   — per-frame K-slot head with per-step Hungarian
#                                matching between slots and active sources.
#   * ``local_spatial_track``  — K track queries with one clip-level match per
#                                track; frame-level supervision on matched
#                                tracks using the source's weak time window.
#   * ``local_spatial_accdoa`` — per-class ACCDOA vector field without
#                                matching (single source per class per frame).
#
# Additional utilities:
#   * ``compute_clip_aux_losses``: reuses the existing mono_ast-style clip
#     head to provide a weak single-source auxiliary gradient. Only applied
#     when every sample in the batch has exactly one active source.
# ---------------------------------------------------------------------------


@dataclass
class FrameMetricOutput:
    """Structured validation metrics for frame-level multi-source heads."""

    activity_acc: Tensor
    activity_precision: Tensor
    activity_recall: Tensor
    class_acc: Tensor
    azi_mae_deg: Tensor
    ele_mae_deg: Tensor
    dist_mae: Tensor
    matched_count: Tensor


def _frame_source_target_tensors(
    batch: "SpatialBatch",
    t_s_max: int,
    device: torch.device,
) -> Dict[str, Tensor]:
    """Build the frame-level source activity/class/direction/distance tensors.

    Returns:
        Dict[str, Tensor] with shapes:
            window_mask: [B, N_gt, T_s]
            source_valid: [B, N_gt]
            source_class: [B, N_gt]
            source_direction: [B, N_gt, 3] (unit vectors)
            source_distance: [B, N_gt]
            source_azimuth_deg: [B, N_gt]
            source_elevation_deg: [B, N_gt]
    """
    source_valid = batch.source_valid_mask.to(device)
    source_class = batch.source_class_indices.to(device)
    azi_deg = batch.source_azimuth_deg.to(device)
    ele_deg = batch.source_elevation_deg.to(device)
    source_direction = _direction_vector_from_azi_ele_deg(azi_deg, ele_deg)
    source_distance = batch.source_distance.to(device)

    window_mask = build_time_window_mask(
        source_start_time_seconds=batch.source_start_time_seconds.to(device),
        source_end_time_seconds=batch.source_end_time_seconds.to(device),
        source_valid_mask=source_valid,
        clip_duration_seconds=batch.clip_duration_seconds.to(device),
        target_num_steps=batch.target_num_steps.to(device),
        t_s_max=t_s_max,
    )
    return {
        "window_mask": window_mask,
        "source_valid": source_valid,
        "source_class": source_class,
        "source_direction": source_direction,
        "source_distance": source_distance,
        "source_azimuth_deg": azi_deg,
        "source_elevation_deg": ele_deg,
    }


def _valid_time_mask(
    temporal_padding_mask: Optional[Tensor],
    batch_size: int,
    t_s_max: int,
    device: torch.device,
) -> Tensor:
    if temporal_padding_mask is None:
        return torch.ones(batch_size, t_s_max, dtype=torch.bool, device=device)
    return ~temporal_padding_mask.to(device=device, dtype=torch.bool)


def _masked_mean(values: Tensor, mask: Tensor, eps: float = 1e-8) -> Tensor:
    mask = mask.to(values.dtype)
    denom = mask.sum().clamp(min=eps)
    return (values * mask).sum() / denom


def compute_clip_aux_losses(
    prediction_output: Optional[MonoTaskPredictionOutput],
    batch: "SpatialBatch",
    config: SpatialLossConfig,
) -> Tensor:
    """Auxiliary clip-level single-source loss on top of frame supervision.

    Returns a scalar. If the prediction is ``None`` or the batch contains any
    clip with not-exactly-one active source, returns a zero-grad zero scalar so
    the caller can add it unconditionally.
    """
    device = batch.source_class_indices.device
    if prediction_output is None:
        return torch.zeros((), device=device)
    valid_counts = batch.source_valid_mask.sum(dim=1)
    if not torch.all(valid_counts == 1):
        # The aux head expects ov1-style supervision; skip silently.
        return prediction_output.pred_class_logits.sum() * 0.0

    cls_target = batch.source_class_indices[:, 0].to(prediction_output.pred_class_logits.device)
    azi_deg = batch.source_azimuth_deg[:, 0].to(prediction_output.pred_direction.device)
    ele_deg = batch.source_elevation_deg[:, 0].to(prediction_output.pred_direction.device)
    dist_t = batch.source_distance[:, 0].to(prediction_output.pred_distance.device)
    gt_direction = _direction_vector_from_azi_ele_deg(azi_deg, ele_deg).to(
        prediction_output.pred_direction.dtype
    )

    loss_cls = F.cross_entropy(prediction_output.pred_class_logits, cls_target)
    pred_direction = F.normalize(prediction_output.pred_direction, dim=-1)
    loss_direction = (1.0 - (pred_direction * gt_direction).sum(dim=-1)).mean()
    loss_dist = F.smooth_l1_loss(prediction_output.pred_distance[:, 0], dist_t)
    return loss_cls + loss_direction + loss_dist


# ---------------------------------------------------------------------------
# Route A — per-frame K-slot head with per-step Hungarian matching.
# ---------------------------------------------------------------------------


def _match_frame_slots_per_step(
    prediction_output: FrameSlotPredictionOutput,
    batch: "SpatialBatch",
    temporal_padding_mask: Optional[Tensor],
    target_direction: Tensor,
    target_distance: Tensor,
    target_class: Tensor,
    window_mask: Tensor,
) -> Tensor:
    """Return matched slot index per (b, gt, t): [B, N_gt, T_s] with -1 when unset.

    Cost combines activity, class NLL, direction cos-distance and distance L1.
    """
    pred_activity = prediction_output.pred_activity.detach()
    pred_class = prediction_output.pred_class_logits.detach()
    pred_direction = prediction_output.pred_direction.detach()
    pred_distance = prediction_output.pred_distance.detach()

    batch_size, t_s_max, num_slots = pred_activity.shape
    num_gt = target_class.size(1)
    device = pred_activity.device
    matched = torch.full(
        (batch_size, num_gt, t_s_max), -1, dtype=torch.long, device=device
    )

    valid_steps_batch = batch.target_num_steps.to(device).tolist()
    pad_mask = temporal_padding_mask.to(device=device, dtype=torch.bool) if temporal_padding_mask is not None else None

    for b in range(batch_size):
        valid_steps = min(int(valid_steps_batch[b]), t_s_max)
        for t in range(valid_steps):
            if pad_mask is not None and bool(pad_mask[b, t]):
                continue
            active_gt = torch.nonzero(window_mask[b, :, t], as_tuple=False).flatten()
            if active_gt.numel() == 0:
                continue
            if active_gt.numel() > num_slots:
                active_gt = active_gt[:num_slots]

            act_cost = 1.0 - torch.sigmoid(pred_activity[b, t])  # [K]
            cost = torch.zeros(active_gt.numel(), num_slots, device=device)
            for row, gt_index in enumerate(active_gt):
                gt_idx = int(gt_index.item())
                gt_class = int(target_class[b, gt_idx].item())
                cls_nll = -F.log_softmax(pred_class[b, t], dim=-1)[:, gt_class]  # [K]
                dir_cos = (
                    pred_direction[b, t] * target_direction[b, gt_idx].unsqueeze(0)
                ).sum(dim=-1)
                dir_cost = 1.0 - dir_cos  # [K]
                dist_cost = torch.abs(
                    pred_distance[b, t] - target_distance[b, gt_idx]
                )  # [K]
                cost[row] = act_cost + cls_nll + dir_cost + dist_cost

            assignment = _match_active_sources_to_slots(cost)
            for row, gt_index in enumerate(active_gt):
                matched[b, int(gt_index.item()), t] = assignment[row]
    return matched


def compute_frame_slot_losses(
    prediction_output: FrameSlotPredictionOutput,
    batch: "SpatialBatch",
    temporal_padding_mask: Optional[Tensor],
    config: SpatialLossConfig,
    clip_aux_prediction: Optional[MonoTaskPredictionOutput] = None,
) -> SpatialLossOutput:
    """Compute Route A (per-frame K-slot) losses."""
    device = prediction_output.pred_activity.device
    batch_size, t_s_max, num_slots = prediction_output.pred_activity.shape
    targets = _frame_source_target_tensors(batch, t_s_max, device)
    window_mask = targets["window_mask"]
    valid_time = _valid_time_mask(temporal_padding_mask, batch_size, t_s_max, device)

    matched_slot = _match_frame_slots_per_step(
        prediction_output=prediction_output,
        batch=batch,
        temporal_padding_mask=temporal_padding_mask,
        target_direction=targets["source_direction"],
        target_distance=targets["source_distance"],
        target_class=targets["source_class"],
        window_mask=window_mask,
    )

    # Activity target: for each (b, t, k) = 1 if some GT is matched to k at (b, t).
    activity_target = torch.zeros_like(prediction_output.pred_activity)
    valid_assign = matched_slot >= 0
    if valid_assign.any():
        idx_b, idx_gt, idx_t = torch.nonzero(valid_assign, as_tuple=True)
        idx_k = matched_slot[idx_b, idx_gt, idx_t]
        activity_target[idx_b, idx_t, idx_k] = 1.0

    activity_mask = valid_time.unsqueeze(-1).expand_as(prediction_output.pred_activity).to(device)
    activity_bce = F.binary_cross_entropy_with_logits(
        prediction_output.pred_activity,
        activity_target,
        reduction="none",
    )
    loss_activity = _masked_mean(activity_bce, activity_mask)

    # Matched-only losses.
    zero = loss_activity.new_zeros(())
    if valid_assign.any():
        idx_b_m, idx_gt_m, idx_t_m = torch.nonzero(valid_assign, as_tuple=True)
        idx_k_m = matched_slot[idx_b_m, idx_gt_m, idx_t_m]

        pred_class_sel = prediction_output.pred_class_logits[idx_b_m, idx_t_m, idx_k_m]
        cls_target = targets["source_class"][idx_b_m, idx_gt_m]
        loss_class = F.cross_entropy(pred_class_sel, cls_target)

        pred_dir_sel = prediction_output.pred_direction[idx_b_m, idx_t_m, idx_k_m]
        tgt_dir_sel = targets["source_direction"][idx_b_m, idx_gt_m].to(pred_dir_sel.dtype)
        pred_dir_sel = F.normalize(pred_dir_sel, dim=-1)
        loss_direction = (1.0 - (pred_dir_sel * tgt_dir_sel).sum(dim=-1)).mean()

        pred_dist_sel = prediction_output.pred_distance[idx_b_m, idx_t_m, idx_k_m]
        tgt_dist_sel = targets["source_distance"][idx_b_m, idx_gt_m].to(pred_dist_sel.dtype)
        loss_distance = F.smooth_l1_loss(pred_dist_sel, tgt_dist_sel)
    else:
        # Ensure graph connectivity to the heads even when no GT is active.
        loss_class = prediction_output.pred_class_logits.sum() * 0.0
        loss_direction = prediction_output.pred_direction.sum() * 0.0
        loss_distance = prediction_output.pred_distance.sum() * 0.0

    loss_clip = compute_clip_aux_losses(clip_aux_prediction, batch, config)
    loss_total = (
        config.lambda_frame_activity * loss_activity
        + config.lambda_frame_class * loss_class
        + config.lambda_frame_direction * loss_direction
        + config.lambda_frame_distance * loss_distance
        + config.lambda_clip_aux * loss_clip
    )
    return SpatialLossOutput(
        loss_total=loss_total,
        loss_activity=loss_activity,
        loss_azi=zero,
        loss_ele=zero,
        loss_dist=loss_distance,
        loss_cls_aux=loss_class,
        loss_temp=loss_clip,
        loss_direction=loss_direction,
    )


def compute_frame_slot_validation_metrics(
    prediction_output: FrameSlotPredictionOutput,
    batch: "SpatialBatch",
    temporal_padding_mask: Optional[Tensor],
    config: SpatialLossConfig,
) -> FrameMetricOutput:
    """Activity/class/angle/distance metrics for route A."""
    device = prediction_output.pred_activity.device
    batch_size, t_s_max, _ = prediction_output.pred_activity.shape
    targets = _frame_source_target_tensors(batch, t_s_max, device)
    window_mask = targets["window_mask"]
    valid_time = _valid_time_mask(temporal_padding_mask, batch_size, t_s_max, device)

    matched_slot = _match_frame_slots_per_step(
        prediction_output=prediction_output,
        batch=batch,
        temporal_padding_mask=temporal_padding_mask,
        target_direction=targets["source_direction"],
        target_distance=targets["source_distance"],
        target_class=targets["source_class"],
        window_mask=window_mask,
    )
    activity_target = torch.zeros_like(prediction_output.pred_activity)
    valid_assign = matched_slot >= 0
    if valid_assign.any():
        idx_b, idx_gt, idx_t = torch.nonzero(valid_assign, as_tuple=True)
        idx_k = matched_slot[idx_b, idx_gt, idx_t]
        activity_target[idx_b, idx_t, idx_k] = 1.0

    activity_mask = valid_time.unsqueeze(-1).expand_as(prediction_output.pred_activity)
    activity_pred = (torch.sigmoid(prediction_output.pred_activity) >= 0.5).float()
    valid_pred = activity_pred[activity_mask]
    valid_true = activity_target[activity_mask]
    if valid_true.numel() > 0:
        activity_acc = (valid_pred == valid_true).float().mean()
        tp = ((valid_pred == 1.0) & (valid_true == 1.0)).float().sum()
        pp = (valid_pred == 1.0).float().sum()
        gp = (valid_true == 1.0).float().sum()
        activity_precision = tp / torch.clamp(pp, min=1.0)
        activity_recall = tp / torch.clamp(gp, min=1.0)
    else:
        z = prediction_output.pred_activity.sum() * 0.0
        activity_acc = z
        activity_precision = z
        activity_recall = z

    if valid_assign.any():
        idx_b_m, idx_gt_m, idx_t_m = torch.nonzero(valid_assign, as_tuple=True)
        idx_k_m = matched_slot[idx_b_m, idx_gt_m, idx_t_m]
        pred_class_idx = prediction_output.pred_class_logits[idx_b_m, idx_t_m, idx_k_m].argmax(dim=-1)
        cls_target = targets["source_class"][idx_b_m, idx_gt_m]
        class_acc = (pred_class_idx == cls_target).float().mean()

        pred_dir = F.normalize(
            prediction_output.pred_direction[idx_b_m, idx_t_m, idx_k_m], dim=-1
        )
        pred_azi_deg, pred_ele_deg = _azi_ele_deg_from_direction_vector(pred_dir)
        azi_tgt = targets["source_azimuth_deg"][idx_b_m, idx_gt_m].to(pred_azi_deg.dtype)
        ele_tgt = targets["source_elevation_deg"][idx_b_m, idx_gt_m].to(pred_ele_deg.dtype)
        azi_mae = _circular_distance_deg(pred_azi_deg, azi_tgt).mean()
        ele_mae = torch.abs(pred_ele_deg - ele_tgt).mean()

        pred_dist = prediction_output.pred_distance[idx_b_m, idx_t_m, idx_k_m]
        dist_tgt = targets["source_distance"][idx_b_m, idx_gt_m].to(pred_dist.dtype)
        dist_mae = torch.abs(pred_dist - dist_tgt).mean()
        matched_count = torch.tensor(
            float(idx_b_m.numel()), device=device, dtype=prediction_output.pred_activity.dtype
        )
    else:
        z = prediction_output.pred_activity.sum() * 0.0
        class_acc = z
        azi_mae = z
        ele_mae = z
        dist_mae = z
        matched_count = z

    return FrameMetricOutput(
        activity_acc=activity_acc,
        activity_precision=activity_precision,
        activity_recall=activity_recall,
        class_acc=class_acc,
        azi_mae_deg=azi_mae,
        ele_mae_deg=ele_mae,
        dist_mae=dist_mae,
        matched_count=matched_count,
    )


def build_frame_slot_validation_examples(
    prediction_output: FrameSlotPredictionOutput,
    batch: "SpatialBatch",
    temporal_padding_mask: Optional[Tensor],
    max_examples: int = 16,
) -> List[Dict[str, object]]:
    """Qualitative per-(clip, time, gt) examples for route A."""
    device = prediction_output.pred_activity.device
    batch_size, t_s_max, _ = prediction_output.pred_activity.shape
    targets = _frame_source_target_tensors(batch, t_s_max, device)
    window_mask = targets["window_mask"]
    matched_slot = _match_frame_slots_per_step(
        prediction_output=prediction_output,
        batch=batch,
        temporal_padding_mask=temporal_padding_mask,
        target_direction=targets["source_direction"],
        target_distance=targets["source_distance"],
        target_class=targets["source_class"],
        window_mask=window_mask,
    )
    examples: List[Dict[str, object]] = []
    valid_assign = matched_slot >= 0
    if not valid_assign.any():
        return examples
    idx_b, idx_gt, idx_t = torch.nonzero(valid_assign, as_tuple=True)
    idx_k = matched_slot[idx_b, idx_gt, idx_t]
    limit = min(int(max_examples), int(idx_b.numel()))
    for i in range(limit):
        b = int(idx_b[i].item())
        gt = int(idx_gt[i].item())
        t = int(idx_t[i].item())
        k = int(idx_k[i].item())
        pred_dir = F.normalize(prediction_output.pred_direction[b, t, k], dim=-1)
        pred_azi_deg, pred_ele_deg = _azi_ele_deg_from_direction_vector(pred_dir)
        pred_cls = int(prediction_output.pred_class_logits[b, t, k].argmax().item())
        examples.append(
            {
                "sample_id": batch.sample_ids[b],
                "time_index": t,
                "slot_index": k,
                "gt_index": gt,
                "gt_class_index": int(batch.source_class_indices[b, gt].item()),
                "pred_class_index": pred_cls,
                "gt_azimuth_deg": float(batch.source_azimuth_deg[b, gt].item()),
                "pred_azimuth_deg": float(pred_azi_deg.item()),
                "gt_elevation_deg": float(batch.source_elevation_deg[b, gt].item()),
                "pred_elevation_deg": float(pred_ele_deg.item()),
                "gt_distance": float(batch.source_distance[b, gt].item()),
                "pred_distance": float(prediction_output.pred_distance[b, t, k].item()),
                "pred_activity_prob": float(
                    torch.sigmoid(prediction_output.pred_activity[b, t, k]).item()
                ),
            }
        )
    return examples


# ---------------------------------------------------------------------------
# Route B — K track queries with clip-level Hungarian matching.
# ---------------------------------------------------------------------------


def _match_frame_tracks_per_clip(
    prediction_output: FrameTrackPredictionOutput,
    target_class: Tensor,
    target_direction: Tensor,
    target_distance: Tensor,
    source_valid: Tensor,
    window_mask: Tensor,
    valid_time: Tensor,
) -> Tensor:
    """Match K tracks to ground-truth sources per clip.

    Returns:
        Tensor [B, N_gt] with the matched track index (0..K-1) or -1.
    """
    pred_activity = prediction_output.pred_activity.detach()  # [B, K, T_s]
    pred_class = prediction_output.pred_class_logits.detach()  # [B, K, T_s, C]
    pred_direction = prediction_output.pred_direction.detach()  # [B, K, T_s, 3]
    pred_distance = prediction_output.pred_distance.detach()  # [B, K, T_s]

    batch_size, num_tracks, t_s_max = pred_activity.shape
    num_gt = target_class.size(1)
    device = pred_activity.device
    matched = torch.full((batch_size, num_gt), -1, dtype=torch.long, device=device)

    for b in range(batch_size):
        active_gt = torch.nonzero(source_valid[b], as_tuple=False).flatten()
        if active_gt.numel() == 0:
            continue
        if active_gt.numel() > num_tracks:
            active_gt = active_gt[:num_tracks]

        cost = torch.zeros(active_gt.numel(), num_tracks, device=device)
        for row, gt_index in enumerate(active_gt):
            gt_idx = int(gt_index.item())
            gt_class = int(target_class[b, gt_idx].item())
            gt_dir = target_direction[b, gt_idx]
            gt_dist = target_distance[b, gt_idx]
            active_t = (window_mask[b, gt_idx] & valid_time[b]).to(torch.bool)
            if not active_t.any():
                # Fallback: use all valid times for this clip.
                active_t = valid_time[b].to(torch.bool)
            t_idx = torch.nonzero(active_t, as_tuple=False).flatten()
            # Per-track aggregated cost over the active window.
            cls_log = F.log_softmax(pred_class[b, :, t_idx, :], dim=-1)  # [K, n_t, C]
            cls_nll = -cls_log[..., gt_class].mean(dim=-1)  # [K]
            dir_cos = (pred_direction[b, :, t_idx, :] * gt_dir.view(1, 1, 3)).sum(dim=-1)
            dir_cost = (1.0 - dir_cos).mean(dim=-1)  # [K]
            dist_cost = torch.abs(pred_distance[b, :, t_idx] - gt_dist).mean(dim=-1)  # [K]
            act_cost = (1.0 - torch.sigmoid(pred_activity[b, :, t_idx])).mean(dim=-1)
            cost[row] = act_cost + cls_nll + dir_cost + dist_cost
        assignment = _match_active_sources_to_slots(cost)
        for row, gt_index in enumerate(active_gt):
            matched[b, int(gt_index.item())] = assignment[row]
    return matched


def compute_frame_track_losses(
    prediction_output: FrameTrackPredictionOutput,
    batch: "SpatialBatch",
    temporal_padding_mask: Optional[Tensor],
    config: SpatialLossConfig,
    clip_aux_prediction: Optional[MonoTaskPredictionOutput] = None,
) -> SpatialLossOutput:
    """Compute Route B (K track queries) losses."""
    device = prediction_output.pred_activity.device
    batch_size, num_tracks, t_s_max = prediction_output.pred_activity.shape
    targets = _frame_source_target_tensors(batch, t_s_max, device)
    window_mask = targets["window_mask"]
    valid_time = _valid_time_mask(temporal_padding_mask, batch_size, t_s_max, device)

    matched_track = _match_frame_tracks_per_clip(
        prediction_output=prediction_output,
        target_class=targets["source_class"],
        target_direction=targets["source_direction"],
        target_distance=targets["source_distance"],
        source_valid=targets["source_valid"],
        window_mask=window_mask,
        valid_time=valid_time,
    )

    # Build per-(b, k, t) activity target: 1 if some GT matched to track k is
    # active at time t in its window, else 0.
    activity_target = torch.zeros_like(prediction_output.pred_activity)
    # Build per-(b, k, t) class target (use -1 for unmatched or inactive).
    class_target = torch.full(
        (batch_size, num_tracks, t_s_max), -1, dtype=torch.long, device=device
    )
    direction_target = torch.zeros_like(prediction_output.pred_direction)
    distance_target = torch.zeros_like(prediction_output.pred_distance)
    supervise_mask = torch.zeros_like(prediction_output.pred_activity, dtype=torch.bool)

    valid_assign = matched_track >= 0
    if valid_assign.any():
        idx_b, idx_gt = torch.nonzero(valid_assign, as_tuple=True)
        idx_k = matched_track[idx_b, idx_gt]
        for i in range(idx_b.numel()):
            b = int(idx_b[i].item())
            gt = int(idx_gt[i].item())
            k = int(idx_k[i].item())
            active_t = window_mask[b, gt] & valid_time[b]
            if not active_t.any():
                continue
            activity_target[b, k, active_t] = 1.0
            class_target[b, k, active_t] = int(targets["source_class"][b, gt].item())
            direction_target[b, k, active_t] = targets["source_direction"][b, gt].to(
                direction_target.dtype
            )
            distance_target[b, k, active_t] = targets["source_distance"][b, gt].to(
                distance_target.dtype
            )
            supervise_mask[b, k, active_t] = True

    activity_mask = valid_time.unsqueeze(1).expand_as(prediction_output.pred_activity)
    activity_bce = F.binary_cross_entropy_with_logits(
        prediction_output.pred_activity,
        activity_target,
        reduction="none",
    )
    loss_activity = _masked_mean(activity_bce, activity_mask)

    if supervise_mask.any():
        class_logits_flat = prediction_output.pred_class_logits[supervise_mask]
        class_target_flat = class_target[supervise_mask]
        loss_class = F.cross_entropy(class_logits_flat, class_target_flat)

        pred_dir_sel = F.normalize(
            prediction_output.pred_direction[supervise_mask], dim=-1
        )
        tgt_dir_sel = direction_target[supervise_mask].to(pred_dir_sel.dtype)
        loss_direction = (1.0 - (pred_dir_sel * tgt_dir_sel).sum(dim=-1)).mean()

        pred_dist_sel = prediction_output.pred_distance[supervise_mask]
        tgt_dist_sel = distance_target[supervise_mask].to(pred_dist_sel.dtype)
        loss_distance = F.smooth_l1_loss(pred_dist_sel, tgt_dist_sel)
    else:
        loss_class = prediction_output.pred_class_logits.sum() * 0.0
        loss_direction = prediction_output.pred_direction.sum() * 0.0
        loss_distance = prediction_output.pred_distance.sum() * 0.0

    loss_clip = compute_clip_aux_losses(clip_aux_prediction, batch, config)
    zero = loss_activity.new_zeros(())
    loss_total = (
        config.lambda_frame_activity * loss_activity
        + config.lambda_frame_class * loss_class
        + config.lambda_frame_direction * loss_direction
        + config.lambda_frame_distance * loss_distance
        + config.lambda_clip_aux * loss_clip
    )
    return SpatialLossOutput(
        loss_total=loss_total,
        loss_activity=loss_activity,
        loss_azi=zero,
        loss_ele=zero,
        loss_dist=loss_distance,
        loss_cls_aux=loss_class,
        loss_temp=loss_clip,
        loss_direction=loss_direction,
    )


def compute_frame_track_validation_metrics(
    prediction_output: FrameTrackPredictionOutput,
    batch: "SpatialBatch",
    temporal_padding_mask: Optional[Tensor],
    config: SpatialLossConfig,
) -> FrameMetricOutput:
    """Metrics for route B."""
    device = prediction_output.pred_activity.device
    batch_size, num_tracks, t_s_max = prediction_output.pred_activity.shape
    targets = _frame_source_target_tensors(batch, t_s_max, device)
    window_mask = targets["window_mask"]
    valid_time = _valid_time_mask(temporal_padding_mask, batch_size, t_s_max, device)
    matched_track = _match_frame_tracks_per_clip(
        prediction_output=prediction_output,
        target_class=targets["source_class"],
        target_direction=targets["source_direction"],
        target_distance=targets["source_distance"],
        source_valid=targets["source_valid"],
        window_mask=window_mask,
        valid_time=valid_time,
    )

    activity_target = torch.zeros_like(prediction_output.pred_activity)
    supervise_mask = torch.zeros_like(prediction_output.pred_activity, dtype=torch.bool)
    gt_class_map = torch.zeros_like(prediction_output.pred_activity, dtype=torch.long)
    gt_azi_map = torch.zeros_like(prediction_output.pred_activity)
    gt_ele_map = torch.zeros_like(prediction_output.pred_activity)
    gt_dist_map = torch.zeros_like(prediction_output.pred_activity)

    valid_assign = matched_track >= 0
    if valid_assign.any():
        idx_b, idx_gt = torch.nonzero(valid_assign, as_tuple=True)
        idx_k = matched_track[idx_b, idx_gt]
        for i in range(idx_b.numel()):
            b = int(idx_b[i].item())
            gt = int(idx_gt[i].item())
            k = int(idx_k[i].item())
            active_t = window_mask[b, gt] & valid_time[b]
            if not active_t.any():
                continue
            activity_target[b, k, active_t] = 1.0
            supervise_mask[b, k, active_t] = True
            gt_class_map[b, k, active_t] = int(targets["source_class"][b, gt].item())
            gt_azi_map[b, k, active_t] = float(targets["source_azimuth_deg"][b, gt].item())
            gt_ele_map[b, k, active_t] = float(targets["source_elevation_deg"][b, gt].item())
            gt_dist_map[b, k, active_t] = float(targets["source_distance"][b, gt].item())

    activity_mask = valid_time.unsqueeze(1).expand_as(prediction_output.pred_activity)
    activity_pred = (torch.sigmoid(prediction_output.pred_activity) >= 0.5).float()
    valid_pred = activity_pred[activity_mask]
    valid_true = activity_target[activity_mask]
    if valid_true.numel() > 0:
        activity_acc = (valid_pred == valid_true).float().mean()
        tp = ((valid_pred == 1.0) & (valid_true == 1.0)).float().sum()
        pp = (valid_pred == 1.0).float().sum()
        gp = (valid_true == 1.0).float().sum()
        activity_precision = tp / torch.clamp(pp, min=1.0)
        activity_recall = tp / torch.clamp(gp, min=1.0)
    else:
        z = prediction_output.pred_activity.sum() * 0.0
        activity_acc = z
        activity_precision = z
        activity_recall = z

    if supervise_mask.any():
        class_pred_idx = prediction_output.pred_class_logits[supervise_mask].argmax(dim=-1)
        class_tgt = gt_class_map[supervise_mask]
        class_acc = (class_pred_idx == class_tgt).float().mean()

        pred_dir = F.normalize(prediction_output.pred_direction[supervise_mask], dim=-1)
        pred_azi_deg, pred_ele_deg = _azi_ele_deg_from_direction_vector(pred_dir)
        azi_tgt = gt_azi_map[supervise_mask].to(pred_azi_deg.dtype)
        ele_tgt = gt_ele_map[supervise_mask].to(pred_ele_deg.dtype)
        azi_mae = _circular_distance_deg(pred_azi_deg, azi_tgt).mean()
        ele_mae = torch.abs(pred_ele_deg - ele_tgt).mean()

        pred_dist = prediction_output.pred_distance[supervise_mask]
        dist_tgt = gt_dist_map[supervise_mask].to(pred_dist.dtype)
        dist_mae = torch.abs(pred_dist - dist_tgt).mean()
        matched_count = torch.tensor(
            float(supervise_mask.sum().item()),
            device=device,
            dtype=prediction_output.pred_activity.dtype,
        )
    else:
        z = prediction_output.pred_activity.sum() * 0.0
        class_acc = z
        azi_mae = z
        ele_mae = z
        dist_mae = z
        matched_count = z

    return FrameMetricOutput(
        activity_acc=activity_acc,
        activity_precision=activity_precision,
        activity_recall=activity_recall,
        class_acc=class_acc,
        azi_mae_deg=azi_mae,
        ele_mae_deg=ele_mae,
        dist_mae=dist_mae,
        matched_count=matched_count,
    )


def build_frame_track_validation_examples(
    prediction_output: FrameTrackPredictionOutput,
    batch: "SpatialBatch",
    temporal_padding_mask: Optional[Tensor],
    max_examples: int = 16,
) -> List[Dict[str, object]]:
    """Qualitative examples for route B, one per matched (clip, track) pair."""
    device = prediction_output.pred_activity.device
    batch_size, num_tracks, t_s_max = prediction_output.pred_activity.shape
    targets = _frame_source_target_tensors(batch, t_s_max, device)
    window_mask = targets["window_mask"]
    valid_time = _valid_time_mask(temporal_padding_mask, batch_size, t_s_max, device)
    matched_track = _match_frame_tracks_per_clip(
        prediction_output=prediction_output,
        target_class=targets["source_class"],
        target_direction=targets["source_direction"],
        target_distance=targets["source_distance"],
        source_valid=targets["source_valid"],
        window_mask=window_mask,
        valid_time=valid_time,
    )
    examples: List[Dict[str, object]] = []
    valid_assign = matched_track >= 0
    if not valid_assign.any():
        return examples
    idx_b, idx_gt = torch.nonzero(valid_assign, as_tuple=True)
    idx_k = matched_track[idx_b, idx_gt]
    limit = min(int(max_examples), int(idx_b.numel()))
    for i in range(limit):
        b = int(idx_b[i].item())
        gt = int(idx_gt[i].item())
        k = int(idx_k[i].item())
        active_t = window_mask[b, gt] & valid_time[b]
        if not active_t.any():
            continue
        first_t = int(torch.nonzero(active_t, as_tuple=False)[0].item())
        pred_dir = F.normalize(prediction_output.pred_direction[b, k, first_t], dim=-1)
        pred_azi_deg, pred_ele_deg = _azi_ele_deg_from_direction_vector(pred_dir)
        pred_cls = int(prediction_output.pred_class_logits[b, k, first_t].argmax().item())
        examples.append(
            {
                "sample_id": batch.sample_ids[b],
                "track_index": k,
                "time_index": first_t,
                "gt_index": gt,
                "gt_class_index": int(batch.source_class_indices[b, gt].item()),
                "pred_class_index": pred_cls,
                "gt_azimuth_deg": float(batch.source_azimuth_deg[b, gt].item()),
                "pred_azimuth_deg": float(pred_azi_deg.item()),
                "gt_elevation_deg": float(batch.source_elevation_deg[b, gt].item()),
                "pred_elevation_deg": float(pred_ele_deg.item()),
                "gt_distance": float(batch.source_distance[b, gt].item()),
                "pred_distance": float(prediction_output.pred_distance[b, k, first_t].item()),
                "pred_activity_prob": float(
                    torch.sigmoid(prediction_output.pred_activity[b, k, first_t]).item()
                ),
            }
        )
    return examples


# ---------------------------------------------------------------------------
# Route C — per-class ACCDOA vector field (no matching).
# ---------------------------------------------------------------------------


def _build_accdoa_targets(
    batch: "SpatialBatch",
    t_s_max: int,
    num_classes: int,
    device: torch.device,
) -> Dict[str, Tensor]:
    """Construct per-(b, t, c) ACCDOA target and per-(b, t, c) activity/distance.

    Assumes ov2/ov3 data contains no same-class overlap within a clip. When a
    class is active at a frame, its ACCDOA target equals the source unit
    direction vector and the distance target is the source distance. Otherwise
    the ACCDOA target is zero and distance is masked out.
    """
    targets = _frame_source_target_tensors(batch, t_s_max, device)
    window_mask = targets["window_mask"]  # [B, N_gt, T_s]
    source_class = targets["source_class"]  # [B, N_gt]
    source_direction = targets["source_direction"]  # [B, N_gt, 3]
    source_distance = targets["source_distance"]  # [B, N_gt]
    source_valid = targets["source_valid"]  # [B, N_gt]

    batch_size = source_class.size(0)
    accdoa_target = torch.zeros(batch_size, t_s_max, num_classes, 3, device=device)
    activity_target = torch.zeros(batch_size, t_s_max, num_classes, device=device)
    distance_target = torch.zeros(batch_size, t_s_max, num_classes, device=device)
    distance_mask = torch.zeros(
        batch_size, t_s_max, num_classes, dtype=torch.bool, device=device
    )

    num_gt = source_class.size(1)
    for b in range(batch_size):
        for gt in range(num_gt):
            if not bool(source_valid[b, gt]):
                continue
            cls = int(source_class[b, gt].item())
            if cls < 0 or cls >= num_classes:
                continue
            active_t = torch.nonzero(window_mask[b, gt], as_tuple=False).flatten()
            if active_t.numel() == 0:
                continue
            dir_vec = source_direction[b, gt].to(accdoa_target.dtype)
            dist_val = source_distance[b, gt].to(distance_target.dtype)
            accdoa_target[b, active_t, cls] = dir_vec
            activity_target[b, active_t, cls] = 1.0
            distance_target[b, active_t, cls] = dist_val
            distance_mask[b, active_t, cls] = True

    return {
        "accdoa_target": accdoa_target,
        "activity_target": activity_target,
        "distance_target": distance_target,
        "distance_mask": distance_mask,
    }


def compute_frame_accdoa_losses(
    prediction_output: FrameACCDOAPredictionOutput,
    batch: "SpatialBatch",
    temporal_padding_mask: Optional[Tensor],
    config: SpatialLossConfig,
    clip_aux_prediction: Optional[MonoTaskPredictionOutput] = None,
) -> SpatialLossOutput:
    """Compute Route C (ACCDOA) losses."""
    device = prediction_output.pred_accdoa.device
    batch_size, t_s_max, num_classes, _ = prediction_output.pred_accdoa.shape
    targets = _build_accdoa_targets(batch, t_s_max, num_classes, device)
    accdoa_target = targets["accdoa_target"]
    distance_target = targets["distance_target"]
    distance_mask = targets["distance_mask"]

    valid_time = _valid_time_mask(temporal_padding_mask, batch_size, t_s_max, device)
    time_mask = valid_time.unsqueeze(-1).unsqueeze(-1).expand_as(prediction_output.pred_accdoa)

    # ACCDOA MSE on all valid (b, t, c) locations — target magnitude encodes
    # activity, direction encodes DoA.
    accdoa_err = (prediction_output.pred_accdoa - accdoa_target) ** 2
    loss_accdoa = _masked_mean(accdoa_err.sum(dim=-1), time_mask[..., 0])

    # Distance loss only where the class is active.
    dist_err = F.smooth_l1_loss(
        prediction_output.pred_distance,
        distance_target,
        reduction="none",
    )
    dist_weight = (distance_mask & valid_time.unsqueeze(-1)).to(dist_err.dtype)
    loss_distance = _masked_mean(dist_err, dist_weight)

    # Split the ACCDOA loss into activity vs direction components (reporting
    # only; both contribute through loss_accdoa already).
    pred_mag = prediction_output.pred_accdoa.norm(dim=-1)  # [B, T, C]
    activity_err = (pred_mag - targets["activity_target"]) ** 2
    loss_activity = _masked_mean(activity_err, valid_time.unsqueeze(-1).expand_as(activity_err))

    # Direction-only cos-distance on active classes.
    direction_weight = (targets["activity_target"] > 0).to(prediction_output.pred_accdoa.dtype)
    direction_weight = direction_weight * valid_time.unsqueeze(-1).to(direction_weight.dtype)
    pred_unit = F.normalize(
        prediction_output.pred_accdoa + 1e-8, dim=-1
    )
    tgt_unit = F.normalize(accdoa_target + 1e-8, dim=-1)
    cos_sim = (pred_unit * tgt_unit).sum(dim=-1)  # [B, T, C]
    loss_direction = _masked_mean(1.0 - cos_sim, direction_weight)

    loss_clip = compute_clip_aux_losses(clip_aux_prediction, batch, config)
    zero = loss_accdoa.new_zeros(())
    # The ACCDOA MSE is the primary driver; use lambda_frame_activity as its
    # weight since it couples activity + direction.
    loss_total = (
        config.lambda_frame_activity * loss_accdoa
        + config.lambda_frame_distance * loss_distance
        + config.lambda_clip_aux * loss_clip
    )
    return SpatialLossOutput(
        loss_total=loss_total,
        loss_activity=loss_activity,
        loss_azi=zero,
        loss_ele=zero,
        loss_dist=loss_distance,
        loss_cls_aux=zero,
        loss_temp=loss_clip,
        loss_direction=loss_direction,
    )


def compute_frame_accdoa_validation_metrics(
    prediction_output: FrameACCDOAPredictionOutput,
    batch: "SpatialBatch",
    temporal_padding_mask: Optional[Tensor],
    config: SpatialLossConfig,
) -> FrameMetricOutput:
    """Metrics for route C. Activity is derived from ACCDOA vector magnitude."""
    device = prediction_output.pred_accdoa.device
    batch_size, t_s_max, num_classes, _ = prediction_output.pred_accdoa.shape
    targets = _build_accdoa_targets(batch, t_s_max, num_classes, device)
    activity_target = targets["activity_target"]
    accdoa_target = targets["accdoa_target"]
    distance_target = targets["distance_target"]
    distance_mask = targets["distance_mask"]

    valid_time = _valid_time_mask(temporal_padding_mask, batch_size, t_s_max, device)
    time_mask = valid_time.unsqueeze(-1).expand_as(activity_target)
    threshold = float(config.frame_accdoa_activity_threshold)
    pred_mag = prediction_output.pred_accdoa.norm(dim=-1)
    pred_active = (pred_mag >= threshold).float()

    valid_pred = pred_active[time_mask]
    valid_true = activity_target[time_mask]
    if valid_true.numel() > 0:
        activity_acc = (valid_pred == valid_true).float().mean()
        tp = ((valid_pred == 1.0) & (valid_true == 1.0)).float().sum()
        pp = (valid_pred == 1.0).float().sum()
        gp = (valid_true == 1.0).float().sum()
        activity_precision = tp / torch.clamp(pp, min=1.0)
        activity_recall = tp / torch.clamp(gp, min=1.0)
    else:
        z = prediction_output.pred_accdoa.sum() * 0.0
        activity_acc = z
        activity_precision = z
        activity_recall = z

    active_mask = (activity_target > 0) & valid_time.unsqueeze(-1)
    if active_mask.any():
        pred_unit = F.normalize(prediction_output.pred_accdoa[active_mask] + 1e-8, dim=-1)
        tgt_unit = F.normalize(accdoa_target[active_mask] + 1e-8, dim=-1)
        pred_azi_deg, pred_ele_deg = _azi_ele_deg_from_direction_vector(pred_unit)
        tgt_azi_deg, tgt_ele_deg = _azi_ele_deg_from_direction_vector(tgt_unit)
        azi_mae = _circular_distance_deg(pred_azi_deg, tgt_azi_deg).mean()
        ele_mae = torch.abs(pred_ele_deg - tgt_ele_deg).mean()

        # Class acc: was the right class activated? Compare argmax of per-frame
        # activity over classes with GT.
        matched_count = torch.tensor(
            float(active_mask.sum().item()),
            device=device,
            dtype=prediction_output.pred_accdoa.dtype,
        )
    else:
        z = prediction_output.pred_accdoa.sum() * 0.0
        azi_mae = z
        ele_mae = z
        matched_count = z

    dist_valid = distance_mask & valid_time.unsqueeze(-1)
    if dist_valid.any():
        dist_mae = torch.abs(
            prediction_output.pred_distance[dist_valid]
            - distance_target[dist_valid]
        ).mean()
    else:
        dist_mae = prediction_output.pred_distance.sum() * 0.0

    # Class accuracy = fraction of active-frame GT classes where the predicted
    # ACCDOA magnitude of that class is >= magnitude of every other class.
    if active_mask.any():
        # Reduce to (b, t) where any class is active, then argmax.
        frame_active = active_mask.any(dim=-1) & valid_time
        if frame_active.any():
            pred_cls_idx = pred_mag[frame_active].argmax(dim=-1)
            # GT: the (b, t) frame has exactly one active class by design; use
            # argmax on activity_target.
            gt_cls_idx = activity_target[frame_active].argmax(dim=-1)
            class_acc = (pred_cls_idx == gt_cls_idx).float().mean()
        else:
            class_acc = prediction_output.pred_accdoa.sum() * 0.0
    else:
        class_acc = prediction_output.pred_accdoa.sum() * 0.0

    return FrameMetricOutput(
        activity_acc=activity_acc,
        activity_precision=activity_precision,
        activity_recall=activity_recall,
        class_acc=class_acc,
        azi_mae_deg=azi_mae,
        ele_mae_deg=ele_mae,
        dist_mae=dist_mae,
        matched_count=matched_count,
    )


def build_frame_accdoa_validation_examples(
    prediction_output: FrameACCDOAPredictionOutput,
    batch: "SpatialBatch",
    temporal_padding_mask: Optional[Tensor],
    config: SpatialLossConfig,
    max_examples: int = 16,
) -> List[Dict[str, object]]:
    """Qualitative examples for route C at sampled (clip, time, class) cells."""
    device = prediction_output.pred_accdoa.device
    batch_size, t_s_max, num_classes, _ = prediction_output.pred_accdoa.shape
    targets = _build_accdoa_targets(batch, t_s_max, num_classes, device)
    activity_target = targets["activity_target"]
    valid_time = _valid_time_mask(temporal_padding_mask, batch_size, t_s_max, device)
    active_mask = (activity_target > 0) & valid_time.unsqueeze(-1)
    if not active_mask.any():
        return []
    idx_b, idx_t, idx_c = torch.nonzero(active_mask, as_tuple=True)
    limit = min(int(max_examples), int(idx_b.numel()))
    examples: List[Dict[str, object]] = []
    for i in range(limit):
        b = int(idx_b[i].item())
        t = int(idx_t[i].item())
        c = int(idx_c[i].item())
        pred_vec = prediction_output.pred_accdoa[b, t, c]
        pred_mag = float(pred_vec.norm().item())
        pred_unit = F.normalize(pred_vec + 1e-8, dim=-1)
        pred_azi_deg, pred_ele_deg = _azi_ele_deg_from_direction_vector(pred_unit)
        # Lookup GT source sharing this class at this (b, t).
        gt_direction = targets["accdoa_target"][b, t, c]
        gt_azi_deg, gt_ele_deg = _azi_ele_deg_from_direction_vector(
            F.normalize(gt_direction + 1e-8, dim=-1)
        )
        examples.append(
            {
                "sample_id": batch.sample_ids[b],
                "time_index": t,
                "class_index": c,
                "pred_activity_mag": pred_mag,
                "pred_azimuth_deg": float(pred_azi_deg.item()),
                "gt_azimuth_deg": float(gt_azi_deg.item()),
                "pred_elevation_deg": float(pred_ele_deg.item()),
                "gt_elevation_deg": float(gt_ele_deg.item()),
                "pred_distance": float(prediction_output.pred_distance[b, t, c].item()),
                "gt_distance": float(targets["distance_target"][b, t, c].item()),
            }
        )
    return examples
