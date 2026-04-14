"""Training skeleton for the simplified Spatial-BEATs pipeline.

This file defines the stage-1 encoder-only training interfaces and the expected
hand-off between dataset, model, and loss modules. Actual optimization and
training logic is intentionally left unimplemented.
"""

import argparse
from dataclasses import asdict, dataclass, field
import copy
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.optim import AdamW, Optimizer
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import ConcatDataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm.auto import tqdm

from spatial_beats import SpatialBEATs, SpatialBEATsConfig, SpatialBEATsOutput
from spatial_dataset import (
    SpatialBatch,
    SpatialDataset,
    SpatialDatasetConfig,
    collate_spatial_batch,
)
from spatial_loss import (
    build_frame_accdoa_validation_examples,
    build_frame_slot_validation_examples,
    build_frame_track_validation_examples,
    build_mono_ast_validation_examples,
    build_pretrunk_ast_validation_examples,
    build_primary_source_window_mask,
    build_validation_examples,
    SpatialLossConfig,
    SpatialLossOutput,
    compute_frame_accdoa_losses,
    compute_frame_accdoa_validation_metrics,
    compute_frame_slot_losses,
    compute_frame_slot_validation_metrics,
    compute_frame_track_losses,
    compute_frame_track_validation_metrics,
    compute_mono_ast_losses,
    compute_mono_ast_validation_metrics,
    compute_pretrunk_ast_losses,
    compute_pretrunk_ast_validation_metrics,
    compute_spatial_validation_metrics,
    compute_spatial_losses,
    match_fixed_slots,
)

FRAME_SUPERVISION_MODES: Tuple[str, ...] = (
    "local_spatial_slot",
    "local_spatial_track",
    "local_spatial_accdoa",
)


DEFAULT_OV1_MANIFEST = "/apdcephfs_cq10/share_1603164/user/schmittzhu/data/metadata/ov1_foa.jsonl"
DEFAULT_OV2_MANIFEST = "/apdcephfs_cq10/share_1603164/user/schmittzhu/data/metadata/ov2_foa.jsonl"
DEFAULT_OV3_MANIFEST = "/apdcephfs_cq10/share_1603164/user/schmittzhu/data/metadata/ov3_foa.jsonl"


def _is_dist_initialized() -> bool:
    return dist.is_available() and dist.is_initialized()


def _get_rank() -> int:
    return dist.get_rank() if _is_dist_initialized() else 0


def _get_world_size() -> int:
    return dist.get_world_size() if _is_dist_initialized() else 1


def _is_main_process() -> bool:
    return _get_rank() == 0


def _log(message: str) -> None:
    if _is_main_process():
        tqdm.write(message)


def _unwrap_model(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, DDP) else model


@dataclass
class TrainSpatialBEATsConfig:
    """High-level training configuration for Spatial-BEATs stage 1.

    Stage 1 goal:
        Train the FOA front-end, BEATs trunk adaptation, temporal readout,
        fixed-slot heads, and optionally only later the LLM projector.

    Qwen-like mel front-end alignment:
        These settings should be copied into SpatialBEATsConfig and
        SpatialDatasetConfig so the acoustic front-end remains consistent:
            - sample_rate = 16000
            - num_mel_bins = 128
            - n_fft = 400
            - win_length = 400
            - hop_length = 160
            - dither = 0.0
    """

    train_manifest_path: str = ""
    val_manifest_path: Optional[str] = None
    test_manifest_path: Optional[str] = None
    train_manifest_paths: Tuple[str, ...] = ()
    val_manifest_paths: Tuple[str, ...] = ()
    test_manifest_paths: Tuple[str, ...] = ()
    pretrained_beats_ckpt: str = "pretrain_ckpt/BEATs_iter3_plus_AS2M.pt/BEATs_iter3_plus_AS2M.pt"
    class_finetuned_ckpt: str = ""
    # Optional path to a prior SpatialBEATs checkpoint (e.g. the ov1
    # local_spatial best.pt). Used by the ov123 frame-level presets to warm
    # start local_spatial_encoder/fusion/aux-head weights.
    init_from_spatial_ckpt: str = ""

    batch_size: int = 32
    num_workers: int = 4
    num_epochs: int = 10
    learning_rate: float = 1e-4
    weight_decay: float = 0.05

    train_projector_in_stage1: bool = False
    unfreeze_full_trunk: bool = True
    freeze_trunk_in_stage1: bool = False
    train_patch_embedding_in_stage1: bool = True
    train_spatial_adapter_in_stage1: bool = True
    freeze_projector_by_default: bool = True
    train_splits: Tuple[str, ...] = ("train",)
    val_splits: Tuple[str, ...] = ("valid",)
    test_splits: Tuple[str, ...] = ("test",)
    output_dir: str = "checkpoints/spatial_beats_stage1"
    save_every_n_epochs: int = 1
    save_last_checkpoint: bool = True
    save_best_checkpoint: bool = True
    best_metric_name: str = "loss_total"
    minimize_best_metric: bool = True
    resume_from_checkpoint: Optional[str] = None
    save_optimizer_state: bool = True
    load_optimizer_state_on_resume: bool = True
    reset_epoch_on_resume: bool = False
    reset_best_metric_on_resume: bool = False
    show_progress_bars: bool = True
    dump_val_predictions: bool = True
    num_val_prediction_examples: int = 16
    distributed: bool = False
    local_rank: int = 0
    distributed_backend: str = "nccl"
    ddp_find_unused_parameters: bool = False

    model: SpatialBEATsConfig = field(default_factory=SpatialBEATsConfig)
    dataset: SpatialDatasetConfig = field(default_factory=SpatialDatasetConfig)
    loss: SpatialLossConfig = field(default_factory=SpatialLossConfig)


def make_ov123_stage1_config(
    ov1_manifest_path: str = DEFAULT_OV1_MANIFEST,
    ov2_manifest_path: str = DEFAULT_OV2_MANIFEST,
    ov3_manifest_path: str = DEFAULT_OV3_MANIFEST,
) -> TrainSpatialBEATsConfig:
    """Build the default stage-1 training config for ov1+ov2+ov3 FOA manifests.

    Design choices:
        - use train/valid/test split filtering from each manifest
        - cap every clip to at most 20 seconds
        - use deterministic start truncation so train/val/test share the same
          sequence policy for mixed-length clips
        - keep projector frozen in stage 1 and focus training on the encoder

    Returns:
        TrainSpatialBEATsConfig:
            Ready-to-run config object for stage-1 Spatial-BEATs training.
    """
    cfg = TrainSpatialBEATsConfig(
        train_manifest_paths=(ov1_manifest_path, ov2_manifest_path, ov3_manifest_path),
        val_manifest_paths=(ov1_manifest_path, ov2_manifest_path, ov3_manifest_path),
        test_manifest_paths=(ov1_manifest_path, ov2_manifest_path, ov3_manifest_path),
        train_splits=("train",),
        val_splits=("valid",),
        test_splits=("test",),
        batch_size=32,
        num_workers=4,
        num_epochs=20,
        learning_rate=1e-4,
        weight_decay=0.05,
        train_projector_in_stage1=False,
        unfreeze_full_trunk=True,
        freeze_projector_by_default=True,
        output_dir="checkpoints/spatial_beats_ov123_stage1",
    )
    cfg.dataset.max_clip_duration_seconds = 20.0
    cfg.dataset.crop_mode = "start"
    cfg.loss.lambda_activity = 20.0
    cfg.loss.lambda_azi = 0.75
    cfg.loss.lambda_ele = 0.75
    cfg.loss.lambda_dist = 0.75
    cfg.loss.lambda_cls_aux = 6.0
    return cfg


def make_ov23_stage1_config(
    ov2_manifest_path: str = DEFAULT_OV2_MANIFEST,
    ov3_manifest_path: str = DEFAULT_OV3_MANIFEST,
) -> TrainSpatialBEATsConfig:
    """Build the safe baseline stage-1 config for ov2+ov3 only."""
    cfg = TrainSpatialBEATsConfig(
        train_manifest_paths=(ov2_manifest_path, ov3_manifest_path),
        val_manifest_paths=(ov2_manifest_path, ov3_manifest_path),
        test_manifest_paths=(ov2_manifest_path, ov3_manifest_path),
        train_splits=("train",),
        val_splits=("valid",),
        test_splits=("test",),
        batch_size=4,
        num_workers=4,
        num_epochs=20,
        learning_rate=1e-4,
        weight_decay=0.05,
        train_projector_in_stage1=False,
        unfreeze_full_trunk=True,
        freeze_projector_by_default=True,
        output_dir="checkpoints/spatial_beats_ov23_stage1",
    )
    cfg.dataset.max_clip_duration_seconds = 20.0
    cfg.dataset.crop_mode = "start"
    cfg.loss.lambda_activity = 2.0
    cfg.loss.lambda_azi = 0.75
    cfg.loss.lambda_ele = 0.75
    cfg.loss.lambda_dist = 0.75
    cfg.loss.lambda_cls_aux = 6.0
    return cfg


def make_ov1_stage1_config(
    ov1_manifest_path: str = DEFAULT_OV1_MANIFEST,
) -> TrainSpatialBEATsConfig:
    """Build the single-source ov1 warmup config used to sanity-check the architecture."""
    cfg = TrainSpatialBEATsConfig(
        train_manifest_paths=(ov1_manifest_path,),
        val_manifest_paths=(ov1_manifest_path,),
        test_manifest_paths=(ov1_manifest_path,),
        train_splits=("train",),
        val_splits=("valid",),
        test_splits=("test",),
        batch_size=8,
        num_workers=4,
        num_epochs=20,
        learning_rate=1e-4,
        weight_decay=0.05,
        train_projector_in_stage1=False,
        unfreeze_full_trunk=True,
        freeze_projector_by_default=True,
        output_dir="checkpoints/spatial_beats_ov1_stage1",
    )
    cfg.dataset.max_clip_duration_seconds = 20.0
    cfg.dataset.crop_mode = "start"
    cfg.loss.lambda_activity = 8.0
    cfg.loss.lambda_azi = 1.0
    cfg.loss.lambda_ele = 1.0
    cfg.loss.lambda_dist = 1.0
    cfg.loss.lambda_cls_aux = 4.0
    return cfg


def make_ov23_spatial_finetune_config(
    ov2_manifest_path: str = DEFAULT_OV2_MANIFEST,
    ov3_manifest_path: str = DEFAULT_OV3_MANIFEST,
) -> TrainSpatialBEATsConfig:
    """Build a spatial-focused finetuning config after warmup.

    Intended use:
        1. warm up the channel-mixer / readout stack with the safer stage-1 run
        2. resume from that checkpoint using this config
        3. shift optimization pressure from class/activity toward spatial errors
    """
    cfg = TrainSpatialBEATsConfig(
        train_manifest_paths=(ov2_manifest_path, ov3_manifest_path),
        val_manifest_paths=(ov2_manifest_path, ov3_manifest_path),
        test_manifest_paths=(ov2_manifest_path, ov3_manifest_path),
        train_splits=("train",),
        val_splits=("valid",),
        test_splits=("test",),
        batch_size=4,
        num_workers=4,
        num_epochs=20,
        learning_rate=3e-5,
        weight_decay=0.05,
        train_projector_in_stage1=False,
        unfreeze_full_trunk=False,
        freeze_projector_by_default=True,
        output_dir="checkpoints/spatial_beats_ov23_spatial_finetune",
        best_metric_name="azi_mae_deg",
        minimize_best_metric=True,
    )
    cfg.dataset.max_clip_duration_seconds = 20.0
    cfg.dataset.crop_mode = "start"
    cfg.loss.lambda_activity = 1.0
    cfg.loss.lambda_azi = 3.0
    cfg.loss.lambda_ele = 2.0
    cfg.loss.lambda_dist = 1.5
    cfg.loss.lambda_cls_aux = 1.0
    cfg.loss.lambda_temp = 0.05
    cfg.loss.azi_soft_label_sigma_deg = 7.5
    cfg.loss.ele_soft_label_sigma_deg = 7.5
    return cfg


def make_ov123_spatial_finetune_config(
    ov1_manifest_path: str = DEFAULT_OV1_MANIFEST,
    ov2_manifest_path: str = DEFAULT_OV2_MANIFEST,
    ov3_manifest_path: str = DEFAULT_OV3_MANIFEST,
) -> TrainSpatialBEATsConfig:
    """Build a spatial-focused finetuning config for ov1+ov2+ov3."""
    cfg = TrainSpatialBEATsConfig(
        train_manifest_paths=(ov1_manifest_path, ov2_manifest_path, ov3_manifest_path),
        val_manifest_paths=(ov1_manifest_path, ov2_manifest_path, ov3_manifest_path),
        test_manifest_paths=(ov1_manifest_path, ov2_manifest_path, ov3_manifest_path),
        train_splits=("train",),
        val_splits=("valid",),
        test_splits=("test",),
        batch_size=8,
        num_workers=4,
        num_epochs=20,
        learning_rate=3e-5,
        weight_decay=0.05,
        train_projector_in_stage1=False,
        unfreeze_full_trunk=False,
        freeze_projector_by_default=True,
        output_dir="checkpoints/spatial_beats_ov123_spatial_finetune",
        best_metric_name="azi_mae_deg",
        minimize_best_metric=True,
    )
    cfg.dataset.max_clip_duration_seconds = 20.0
    cfg.dataset.crop_mode = "start"
    cfg.loss.lambda_activity = 1.0
    cfg.loss.lambda_azi = 3.0
    cfg.loss.lambda_ele = 2.0
    cfg.loss.lambda_dist = 1.5
    cfg.loss.lambda_cls_aux = 1.0
    cfg.loss.lambda_temp = 0.05
    cfg.loss.azi_soft_label_sigma_deg = 7.5
    cfg.loss.ele_soft_label_sigma_deg = 7.5
    return cfg


def make_ov1_spatial_finetune_config(
    ov1_manifest_path: str = DEFAULT_OV1_MANIFEST,
) -> TrainSpatialBEATsConfig:
    """Build a single-source spatial finetuning config for architecture validation."""
    cfg = TrainSpatialBEATsConfig(
        train_manifest_paths=(ov1_manifest_path,),
        val_manifest_paths=(ov1_manifest_path,),
        test_manifest_paths=(ov1_manifest_path,),
        train_splits=("train",),
        val_splits=("valid",),
        test_splits=("test",),
        batch_size=8,
        num_workers=4,
        num_epochs=20,
        learning_rate=3e-5,
        weight_decay=0.05,
        train_projector_in_stage1=False,
        unfreeze_full_trunk=False,
        freeze_projector_by_default=True,
        output_dir="checkpoints/spatial_beats_ov1_spatial_finetune",
        best_metric_name="azi_mae_deg",
        minimize_best_metric=True,
    )
    cfg.dataset.max_clip_duration_seconds = 20.0
    cfg.dataset.crop_mode = "start"
    cfg.loss.lambda_activity = 1.0
    cfg.loss.lambda_azi = 3.0
    cfg.loss.lambda_ele = 2.0
    cfg.loss.lambda_dist = 1.5
    cfg.loss.lambda_cls_aux = 0.5
    cfg.loss.lambda_temp = 0.05
    cfg.loss.azi_soft_label_sigma_deg = 7.5
    cfg.loss.ele_soft_label_sigma_deg = 7.5
    return cfg


def make_ov1_ast_config(
    ov1_manifest_path: str = DEFAULT_OV1_MANIFEST,
) -> TrainSpatialBEATsConfig:
    """Build the simplified single-source Spatial-AST-style ov1 config.

    This preset discards the multi-slot matching recipe entirely and instead
    uses:
        - one class task token
        - one spatial task token
        - direct class / direction / distance supervision
    """
    cfg = TrainSpatialBEATsConfig(
        train_manifest_paths=(ov1_manifest_path,),
        val_manifest_paths=(ov1_manifest_path,),
        test_manifest_paths=(ov1_manifest_path,),
        train_splits=("train",),
        val_splits=("valid",),
        test_splits=("test",),
        batch_size=8,
        num_workers=4,
        num_epochs=20,
        learning_rate=5e-5,
        weight_decay=0.05,
        train_projector_in_stage1=False,
        unfreeze_full_trunk=False,
        freeze_trunk_in_stage1=True,
        train_patch_embedding_in_stage1=False,
        freeze_projector_by_default=True,
        output_dir="checkpoints/spatial_beats_ov1_ast",
        best_metric_name="azi_mae_deg",
        minimize_best_metric=True,
    )
    cfg.model.readout_scheme = "mono_ast"
    cfg.model.mono_task_readout_layers = 1
    cfg.model.patch_adapter_residual_alpha_init = 1.0
    cfg.model.patch_adapter_out_proj_scale_init = 1.0
    cfg.dataset.max_clip_duration_seconds = 20.0
    cfg.dataset.crop_mode = "start"
    cfg.loss.supervision_mode = "mono_ast"
    cfg.loss.lambda_cls_aux = 0.25
    cfg.loss.lambda_direction = 10.0
    cfg.loss.lambda_dist = 2.0
    cfg.loss.lambda_activity = 0.0
    cfg.loss.lambda_azi = 0.0
    cfg.loss.lambda_ele = 0.0
    cfg.loss.lambda_temp = 0.0
    return cfg


def make_ov1_ast_classwarmup_config(
    ov1_manifest_path: str = DEFAULT_OV1_MANIFEST,
) -> TrainSpatialBEATsConfig:
    """Build the class-first warmup config for the mono_ast ov1 path.

    This keeps the patch-delta architecture but uses class-dominant loss so the
    new 65-way source classifier learns a usable decision boundary before the
    spatial-first stage pushes hard on direction and distance.
    """
    cfg = make_ov1_ast_config(ov1_manifest_path=ov1_manifest_path)
    cfg.num_epochs = 8
    cfg.learning_rate = 5e-5
    cfg.output_dir = "checkpoints/spatial_beats_ov1_ast_classwarmup"
    cfg.best_metric_name = "class_acc"
    cfg.minimize_best_metric = False
    cfg.loss.lambda_cls_aux = 6.0
    cfg.loss.lambda_direction = 1.0
    cfg.loss.lambda_dist = 0.5
    return cfg


def make_ov1_ast_spatial_config(
    ov1_manifest_path: str = DEFAULT_OV1_MANIFEST,
) -> TrainSpatialBEATsConfig:
    """Build the spatial-focused follow-up config for the mono_ast ov1 path."""
    cfg = make_ov1_ast_config(ov1_manifest_path=ov1_manifest_path)
    cfg.learning_rate = 3e-5
    cfg.num_epochs = 20
    cfg.output_dir = "checkpoints/spatial_beats_ov1_ast_spatial"
    cfg.loss.lambda_cls_aux = 0.1
    cfg.loss.lambda_direction = 12.0
    cfg.loss.lambda_dist = 2.0
    return cfg


def make_ov1_ast_balanced_config(
    ov1_manifest_path: str = DEFAULT_OV1_MANIFEST,
) -> TrainSpatialBEATsConfig:
    """Build the balanced follow-up config for the mono_ast ov1 path.

    Intended use:
        resume from the spatial-first best checkpoint and recover class
        accuracy without letting classification dominate direction learning.
    """
    cfg = make_ov1_ast_config(ov1_manifest_path=ov1_manifest_path)
    cfg.learning_rate = 3e-5
    cfg.num_epochs = 10
    cfg.output_dir = "checkpoints/spatial_beats_ov1_ast_balanced"
    cfg.best_metric_name = "loss_total"
    cfg.minimize_best_metric = True
    cfg.loss.lambda_cls_aux = 2.0
    cfg.loss.lambda_direction = 8.0
    cfg.loss.lambda_dist = 2.0
    return cfg


def make_ov1_pretrunk_ast_class_config(
    ov1_manifest_path: str = DEFAULT_OV1_MANIFEST,
) -> TrainSpatialBEATsConfig:
    """Build the class-only warmup for the BAT/Spatial-AST-style branch.

    This branch puts distance/DoA/class task tokens inside the BEATs trunk
    before self-attention and uses CE heads, closer to the local Spatial-AST
    implementation than the previous post-trunk mono_ast readout.
    """
    cfg = TrainSpatialBEATsConfig(
        train_manifest_paths=(ov1_manifest_path,),
        val_manifest_paths=(ov1_manifest_path,),
        test_manifest_paths=(ov1_manifest_path,),
        train_splits=("train",),
        val_splits=("valid",),
        test_splits=("test",),
        batch_size=8,
        num_workers=4,
        num_epochs=8,
        learning_rate=5e-5,
        weight_decay=0.05,
        train_projector_in_stage1=False,
        unfreeze_full_trunk=False,
        freeze_trunk_in_stage1=False,
        train_patch_embedding_in_stage1=False,
        freeze_projector_by_default=True,
        output_dir="checkpoints/spatial_beats_ov1_pretrunk_ast_class",
        best_metric_name="class_acc",
        minimize_best_metric=False,
    )
    cfg.model.readout_scheme = "pretrunk_ast"
    cfg.model.patch_adapter_residual_alpha_init = 1.0
    cfg.model.patch_adapter_out_proj_scale_init = 1.0
    cfg.dataset.max_clip_duration_seconds = 20.0
    cfg.dataset.crop_mode = "start"
    cfg.loss.supervision_mode = "pretrunk_ast"
    cfg.loss.num_distance_bins = cfg.model.num_distance_bins
    cfg.loss.distance_bin_size_m = cfg.model.distance_bin_size_m
    cfg.loss.lambda_cls_aux = 6.0
    cfg.loss.lambda_dist = 0.0
    cfg.loss.lambda_azi = 0.0
    cfg.loss.lambda_ele = 0.0
    cfg.loss.lambda_activity = 0.0
    cfg.loss.lambda_temp = 0.0
    cfg.loss.lambda_direction = 0.0
    return cfg


def make_ov1_pretrunk_ast_phase0_config(
    ov1_manifest_path: str = DEFAULT_OV1_MANIFEST,
) -> TrainSpatialBEATsConfig:
    """Build the strict W-only class probe for preprocessing alignment.

    This is intentionally narrower than the class warmup: trunk, pretrained
    patch embedding, and spatial delta adapter are frozen; the spatial delta is
    initialized to zero. Only pre-trunk task tokens and the new 65-way CE head
    are trained.
    """
    cfg = make_ov1_pretrunk_ast_class_config(ov1_manifest_path=ov1_manifest_path)
    cfg.num_epochs = 2
    cfg.learning_rate = 1e-4
    cfg.output_dir = "checkpoints/spatial_beats_ov1_pretrunk_ast_phase0"
    cfg.freeze_trunk_in_stage1 = True
    cfg.unfreeze_full_trunk = False
    cfg.train_patch_embedding_in_stage1 = False
    cfg.train_spatial_adapter_in_stage1 = False
    cfg.model.patch_adapter_residual_alpha_init = 0.0
    cfg.model.patch_adapter_out_proj_scale_init = 0.0
    return cfg


def make_ov1_pretrunk_ast_spatial_config(
    ov1_manifest_path: str = DEFAULT_OV1_MANIFEST,
) -> TrainSpatialBEATsConfig:
    """Build the spatial stage for the BAT/Spatial-AST-style branch."""
    cfg = make_ov1_pretrunk_ast_class_config(ov1_manifest_path=ov1_manifest_path)
    cfg.num_epochs = 12
    cfg.learning_rate = 3e-5
    cfg.output_dir = "checkpoints/spatial_beats_ov1_pretrunk_ast_spatial"
    cfg.best_metric_name = "azi_mae_deg"
    cfg.minimize_best_metric = True
    cfg.loss.lambda_cls_aux = 2.0
    cfg.loss.lambda_dist = 1.0
    cfg.loss.lambda_azi = 2.0
    cfg.loss.lambda_ele = 2.0
    return cfg


def make_ov1_local_spatial_config(
    ov1_manifest_path: str = DEFAULT_OV1_MANIFEST,
) -> TrainSpatialBEATsConfig:
    """Build the W-BEATs semantic + local CNN/attention spatial ov1 config.

    BEATs stays on a clean W-channel path. The separate spatial branch consumes
    [W, X, Y, Z, IVx, IVy, IVz], produces local temporal spatial tokens, and is
    fused with the BEATs temporal sequence only after both are aligned to the
    same target token rate.
    """
    cfg = TrainSpatialBEATsConfig(
        train_manifest_paths=(ov1_manifest_path,),
        val_manifest_paths=(ov1_manifest_path,),
        test_manifest_paths=(ov1_manifest_path,),
        train_splits=("train",),
        val_splits=("valid",),
        test_splits=("test",),
        batch_size=8,
        num_workers=4,
        num_epochs=20,
        learning_rate=1e-4,
        weight_decay=0.05,
        train_projector_in_stage1=False,
        unfreeze_full_trunk=False,
        freeze_trunk_in_stage1=True,
        train_patch_embedding_in_stage1=False,
        train_spatial_adapter_in_stage1=False,
        freeze_projector_by_default=True,
        output_dir="checkpoints/spatial_beats_ov1_local_spatial",
        best_metric_name="azi_mae_deg",
        minimize_best_metric=True,
    )
    cfg.class_finetuned_ckpt = "checkpoints/beats_ov1_event_cls_head_only/best.pt"
    cfg.model.readout_scheme = "local_spatial"
    cfg.model.local_spatial_dim = 256
    cfg.model.local_spatial_layers = 2
    cfg.model.local_spatial_heads = 4
    cfg.model.local_spatial_proj_scale_init = 0.05
    cfg.model.patch_adapter_residual_alpha_init = 0.0
    cfg.model.patch_adapter_out_proj_scale_init = 0.0
    cfg.dataset.max_clip_duration_seconds = 20.0
    cfg.dataset.crop_mode = "start"
    cfg.loss.supervision_mode = "mono_ast"
    cfg.loss.lambda_cls_aux = 1.0
    cfg.loss.lambda_direction = 12.0
    cfg.loss.lambda_dist = 2.0
    cfg.loss.lambda_activity = 0.0
    cfg.loss.lambda_azi = 0.0
    cfg.loss.lambda_ele = 0.0
    cfg.loss.lambda_temp = 0.0
    return cfg


def make_ov1_local_spatial_classwarmup_config(
    ov1_manifest_path: str = DEFAULT_OV1_MANIFEST,
) -> TrainSpatialBEATsConfig:
    """Class-dominant warmup for the local_spatial path.

    Unfreezes top-2 BEATs trunk layers (10, 11) plus layer_norm and
    post_extract_proj so the encoder adapts to the SpatialBEATs mel
    frontend.  Spatial loss is kept alive at reduced weight so the fused
    tokens stay spatially useful while class accuracy ramps up.

    Intended as Stage 1 of a two-stage pipeline:
        Stage 1 (this): class warmup  → best_metric = class_acc
        Stage 2 (ov1_local_spatial_spatial): spatial finetune → best_metric = azi_mae_deg
    """
    cfg = make_ov1_local_spatial_config(ov1_manifest_path=ov1_manifest_path)
    # -- training schedule --
    cfg.num_epochs = 12
    cfg.learning_rate = 5e-5
    cfg.output_dir = "checkpoints/spatial_beats_ov1_local_spatial_classwarmup"
    # -- unfreeze top-2 trunk layers (layers 10, 11 + layer_norm + post_extract_proj) --
    cfg.freeze_trunk_in_stage1 = False
    cfg.unfreeze_full_trunk = False
    # -- class-dominant loss --
    cfg.loss.lambda_cls_aux = 6.0
    cfg.loss.lambda_direction = 1.0
    cfg.loss.lambda_dist = 0.5
    # -- track class accuracy --
    cfg.best_metric_name = "class_acc"
    cfg.minimize_best_metric = False
    return cfg


def make_ov1_local_spatial_spatial_config(
    ov1_manifest_path: str = DEFAULT_OV1_MANIFEST,
) -> TrainSpatialBEATsConfig:
    """Spatial-focused follow-up after class warmup for the local_spatial path.

    Intended as Stage 2 of the two-stage pipeline.  The trunk is re-frozen
    to lock in the classification-adapted features from Stage 1.

    Usage:
        torchrun ... train_spatial_beats.py \\
            --preset ov1_local_spatial_spatial \\
            --resume <stage1_best.pt> \\
            --no-resume-optimizer --reset-epoch-on-resume --reset-best-on-resume
    """
    cfg = make_ov1_local_spatial_config(ov1_manifest_path=ov1_manifest_path)
    cfg.num_epochs = 20
    cfg.learning_rate = 3e-5
    cfg.output_dir = "checkpoints/spatial_beats_ov1_local_spatial_spatial"
    # trunk re-frozen (inherits freeze_trunk_in_stage1=True from base)
    # spatial-dominant loss (same as original ov1_local_spatial)
    cfg.loss.lambda_cls_aux = 1.0
    cfg.loss.lambda_direction = 12.0
    cfg.loss.lambda_dist = 2.0
    cfg.best_metric_name = "azi_mae_deg"
    cfg.minimize_best_metric = True
    return cfg


DEFAULT_OV1_LOCAL_SPATIAL_INIT = "checkpoints/spatial_beats_ov1_local_spatial_run1/best.pt"


def _base_ov123_local_spatial_frame_config(
    ov1_manifest_path: str,
    ov2_manifest_path: str,
    ov3_manifest_path: str,
    output_dir: str,
) -> TrainSpatialBEATsConfig:
    """Shared skeleton for the three ov123 frame-level local_spatial presets.

    All three routes share the local_spatial fusion stack, dataset settings,
    and training schedule. Only the ``readout_scheme`` / ``supervision_mode``
    and the per-route loss weights differ.
    """
    cfg = TrainSpatialBEATsConfig(
        train_manifest_paths=(ov1_manifest_path, ov2_manifest_path, ov3_manifest_path),
        val_manifest_paths=(ov1_manifest_path, ov2_manifest_path, ov3_manifest_path),
        test_manifest_paths=(ov1_manifest_path, ov2_manifest_path, ov3_manifest_path),
        train_splits=("train",),
        val_splits=("valid",),
        test_splits=("test",),
        batch_size=8,
        num_workers=24,
        num_epochs=20,
        learning_rate=1e-4,
        weight_decay=0.05,
        train_projector_in_stage1=False,
        unfreeze_full_trunk=False,
        freeze_trunk_in_stage1=True,
        train_patch_embedding_in_stage1=False,
        train_spatial_adapter_in_stage1=False,
        freeze_projector_by_default=True,
        output_dir=output_dir,
        best_metric_name="class_acc",
        minimize_best_metric=False,
        ddp_find_unused_parameters=True,
    )
    cfg.init_from_spatial_ckpt = DEFAULT_OV1_LOCAL_SPATIAL_INIT
    cfg.class_finetuned_ckpt = "checkpoints/beats_ov1_event_cls_head_only/best.pt"
    cfg.model.local_spatial_dim = 256
    cfg.model.local_spatial_layers = 2
    cfg.model.local_spatial_heads = 4
    cfg.model.local_spatial_proj_scale_init = 0.05
    cfg.model.patch_adapter_residual_alpha_init = 0.0
    cfg.model.patch_adapter_out_proj_scale_init = 0.0
    cfg.dataset.max_clip_duration_seconds = 20.0
    cfg.dataset.crop_mode = "start"
    return cfg


def make_ov123_local_spatial_slot_config(
    ov1_manifest_path: str = DEFAULT_OV1_MANIFEST,
    ov2_manifest_path: str = DEFAULT_OV2_MANIFEST,
    ov3_manifest_path: str = DEFAULT_OV3_MANIFEST,
) -> TrainSpatialBEATsConfig:
    """Route A — per-frame K-slot head with per-step Hungarian matching."""
    cfg = _base_ov123_local_spatial_frame_config(
        ov1_manifest_path=ov1_manifest_path,
        ov2_manifest_path=ov2_manifest_path,
        ov3_manifest_path=ov3_manifest_path,
        output_dir="checkpoints/spatial_beats_ov123_local_spatial_slot",
    )
    cfg.model.readout_scheme = "local_spatial_slot"
    cfg.model.frame_slot_num_slots = 4
    cfg.model.frame_slot_hidden_dim = 192
    cfg.model.frame_slot_dropout = 0.1
    cfg.loss.supervision_mode = "local_spatial_slot"
    cfg.loss.frame_num_slots = cfg.model.frame_slot_num_slots
    cfg.loss.lambda_frame_activity = 1.0
    cfg.loss.lambda_frame_class = 1.0
    cfg.loss.lambda_frame_direction = 4.0
    cfg.loss.lambda_frame_distance = 1.0
    cfg.loss.lambda_clip_aux = 0.1
    return cfg


def make_ov123_local_spatial_track_config(
    ov1_manifest_path: str = DEFAULT_OV1_MANIFEST,
    ov2_manifest_path: str = DEFAULT_OV2_MANIFEST,
    ov3_manifest_path: str = DEFAULT_OV3_MANIFEST,
) -> TrainSpatialBEATsConfig:
    """Route B — K track queries with clip-level Hungarian matching."""
    cfg = _base_ov123_local_spatial_frame_config(
        ov1_manifest_path=ov1_manifest_path,
        ov2_manifest_path=ov2_manifest_path,
        ov3_manifest_path=ov3_manifest_path,
        output_dir="checkpoints/spatial_beats_ov123_local_spatial_track",
    )
    cfg.model.readout_scheme = "local_spatial_track"
    cfg.model.frame_track_num_queries = 4
    cfg.model.frame_track_num_heads = 8
    cfg.model.frame_track_num_track_layers = 2
    cfg.model.frame_track_num_time_layers = 1
    cfg.model.frame_track_max_time_steps = 64
    cfg.model.frame_track_dropout = 0.1
    cfg.loss.supervision_mode = "local_spatial_track"
    cfg.loss.frame_num_slots = cfg.model.frame_track_num_queries
    cfg.loss.lambda_frame_activity = 1.0
    cfg.loss.lambda_frame_class = 1.0
    cfg.loss.lambda_frame_direction = 4.0
    cfg.loss.lambda_frame_distance = 1.0
    cfg.loss.lambda_clip_aux = 0.1
    return cfg


def make_ov123_local_spatial_accdoa_config(
    ov1_manifest_path: str = DEFAULT_OV1_MANIFEST,
    ov2_manifest_path: str = DEFAULT_OV2_MANIFEST,
    ov3_manifest_path: str = DEFAULT_OV3_MANIFEST,
) -> TrainSpatialBEATsConfig:
    """Route C — per-class ACCDOA vector field (no matching)."""
    cfg = _base_ov123_local_spatial_frame_config(
        ov1_manifest_path=ov1_manifest_path,
        ov2_manifest_path=ov2_manifest_path,
        ov3_manifest_path=ov3_manifest_path,
        output_dir="checkpoints/spatial_beats_ov123_local_spatial_accdoa",
    )
    cfg.model.readout_scheme = "local_spatial_accdoa"
    cfg.model.frame_accdoa_hidden_dim = 256
    cfg.model.frame_accdoa_dropout = 0.1
    cfg.loss.supervision_mode = "local_spatial_accdoa"
    cfg.loss.lambda_frame_activity = 4.0
    cfg.loss.lambda_frame_distance = 1.0
    cfg.loss.lambda_clip_aux = 0.1
    cfg.loss.frame_accdoa_activity_threshold = 0.5
    # Route C does not use per-source class CE; route-specific weights map to
    # the ACCDOA-only loss breakdown inside compute_frame_accdoa_losses.
    cfg.loss.lambda_frame_class = 0.0
    cfg.loss.lambda_frame_direction = 0.0
    return cfg


def _resolve_manifest_paths(single_path: Optional[str], multi_paths: Sequence[str]) -> Tuple[str, ...]:
    paths = [path for path in multi_paths if path]
    if not paths and single_path:
        paths = [single_path]
    return tuple(paths)


def initialize_distributed_mode(train_cfg: TrainSpatialBEATsConfig) -> torch.device:
    """Initialize DDP from torchrun environment variables when requested."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(train_cfg.local_rank)))
    train_cfg.distributed = bool(train_cfg.distributed or world_size > 1)

    if train_cfg.distributed:
        backend = train_cfg.distributed_backend
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
            if backend == "auto":
                backend = "nccl"
        else:
            device = torch.device("cpu")
            if backend == "auto":
                backend = "gloo"
        if not _is_dist_initialized():
            dist.init_process_group(backend=backend)
        train_cfg.local_rank = local_rank
        train_cfg.show_progress_bars = train_cfg.show_progress_bars and _is_main_process()
        train_cfg.dataset.show_progress = train_cfg.show_progress_bars
        _log(f"[DDP] Initialized rank={_get_rank()} world_size={_get_world_size()} local_rank={local_rank}")
        return device

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_cfg.dataset.show_progress = train_cfg.show_progress_bars
    return device


def cleanup_distributed() -> None:
    """Tear down the process group after training finishes."""
    if _is_dist_initialized():
        dist.destroy_process_group()


def build_model_config(train_cfg: TrainSpatialBEATsConfig) -> SpatialBEATsConfig:
    """Create the model config used by Spatial-BEATs.

    Responsibilities:
        - propagate Qwen-like low-level mel parameters
        - propagate target token rate and source vocabulary settings
        - keep source_num_classes aligned with final_vocabulary.csv

    Returns:
        SpatialBEATsConfig:
            Model configuration object consumed by SpatialBEATs.
    """
    model_cfg = copy.deepcopy(train_cfg.model)
    dataset_cfg = train_cfg.dataset

    model_cfg.sample_rate = dataset_cfg.mel_config.sample_rate
    model_cfg.num_mel_bins = dataset_cfg.mel_config.num_mel_bins
    model_cfg.n_fft = dataset_cfg.mel_config.n_fft
    model_cfg.win_length = dataset_cfg.mel_config.win_length
    model_cfg.hop_length = dataset_cfg.mel_config.hop_length
    model_cfg.dither = dataset_cfg.mel_config.dither
    model_cfg.waveform_scale = dataset_cfg.mel_config.waveform_scale
    model_cfg.fbank_mean = dataset_cfg.mel_config.fbank_mean
    model_cfg.fbank_std = dataset_cfg.mel_config.fbank_std
    model_cfg.normalize_logmel = dataset_cfg.mel_config.normalize_logmel
    model_cfg.target_token_rate = dataset_cfg.target_token_rate
    model_cfg.max_sources = dataset_cfg.max_sources
    model_cfg.source_vocab_path = dataset_cfg.source_vocab.vocab_path
    model_cfg.source_label_id_field = dataset_cfg.source_vocab.label_id_field
    model_cfg.source_label_name_field = dataset_cfg.source_vocab.label_name_field
    model_cfg.source_num_classes = dataset_cfg.source_vocab.num_classes
    return model_cfg


def build_dataset_config(train_cfg: TrainSpatialBEATsConfig) -> SpatialDatasetConfig:
    """Create the dataset config used by SpatialDataset.

    Responsibilities:
        - keep mel front-end parameters aligned with the model
        - keep target token rate aligned with the model
        - keep source vocabulary path aligned with the model
    """
    dataset_cfg = copy.deepcopy(train_cfg.dataset)
    model_cfg = train_cfg.model

    dataset_cfg.mel_config.sample_rate = model_cfg.sample_rate
    dataset_cfg.mel_config.num_mel_bins = model_cfg.num_mel_bins
    dataset_cfg.mel_config.n_fft = model_cfg.n_fft
    dataset_cfg.mel_config.win_length = model_cfg.win_length
    dataset_cfg.mel_config.hop_length = model_cfg.hop_length
    dataset_cfg.mel_config.dither = model_cfg.dither
    dataset_cfg.mel_config.waveform_scale = model_cfg.waveform_scale
    dataset_cfg.mel_config.fbank_mean = model_cfg.fbank_mean
    dataset_cfg.mel_config.fbank_std = model_cfg.fbank_std
    dataset_cfg.mel_config.normalize_logmel = model_cfg.normalize_logmel
    dataset_cfg.target_token_rate = model_cfg.target_token_rate
    dataset_cfg.max_sources = model_cfg.max_sources
    dataset_cfg.source_vocab.vocab_path = model_cfg.source_vocab_path
    dataset_cfg.source_vocab.label_id_field = model_cfg.source_label_id_field
    dataset_cfg.source_vocab.label_name_field = model_cfg.source_label_name_field
    dataset_cfg.source_vocab.num_classes = model_cfg.source_num_classes
    return dataset_cfg


def build_dataloaders(
    train_cfg: TrainSpatialBEATsConfig,
) -> Tuple[DataLoader, Optional[DataLoader]]:
    """Build training and validation dataloaders.

    Returns:
        Tuple[DataLoader, Optional[DataLoader]]:
            train_loader and optional val_loader.
    """
    dataset_cfg = build_dataset_config(train_cfg)
    train_paths = _resolve_manifest_paths(train_cfg.train_manifest_path, train_cfg.train_manifest_paths)
    if not train_paths:
        raise ValueError("At least one training manifest path must be provided.")
    _log(f"[Train] Build train datasets from {len(train_paths)} manifest(s)")

    train_dataset_cfg = copy.deepcopy(dataset_cfg)
    train_dataset_cfg.allowed_splits = train_cfg.train_splits
    train_datasets = [
        SpatialDataset(manifest_path=path, config=train_dataset_cfg)
        for path in train_paths
    ]
    train_dataset = train_datasets[0] if len(train_datasets) == 1 else ConcatDataset(train_datasets)
    train_sampler = (
        DistributedSampler(train_dataset, shuffle=True)
        if train_cfg.distributed
        else None
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=train_cfg.batch_size,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        num_workers=train_cfg.num_workers,
        collate_fn=lambda samples: collate_spatial_batch(samples, train_dataset_cfg),
    )

    val_loader = None
    val_paths = _resolve_manifest_paths(train_cfg.val_manifest_path, train_cfg.val_manifest_paths)
    if val_paths:
        _log(f"[Train] Build val datasets from {len(val_paths)} manifest(s)")
        val_dataset_cfg = copy.deepcopy(dataset_cfg)
        val_dataset_cfg.allowed_splits = train_cfg.val_splits
        val_datasets = [
            SpatialDataset(manifest_path=path, config=val_dataset_cfg)
            for path in val_paths
        ]
        val_dataset = val_datasets[0] if len(val_datasets) == 1 else ConcatDataset(val_datasets)
        val_sampler = (
            DistributedSampler(val_dataset, shuffle=False)
            if train_cfg.distributed
            else None
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=train_cfg.batch_size,
            shuffle=False,
            sampler=val_sampler,
            num_workers=train_cfg.num_workers,
            collate_fn=lambda samples: collate_spatial_batch(samples, val_dataset_cfg),
        )

    return train_loader, val_loader


def _load_spatial_init_checkpoint(model: SpatialBEATs, checkpoint_path: str) -> None:
    """Warm-start compatible weights from a prior SpatialBEATs checkpoint.

    Used by the ov123 frame-level presets to initialize the trunk + local
    spatial fusion stack + aux clip head from the ov1 local_spatial best.pt.
    Only keys whose names and shapes match the current model are loaded;
    scheme-specific frame-level heads (FrameSlotHead, SourceQueryDecoder,
    FrameTrackPredictionHeads, ACCDOAHeads) are intentionally skipped.
    """
    _log(f"[Train] Warm-starting from spatial checkpoint {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = checkpoint.get("model", checkpoint.get("state_dict", checkpoint))
    current_state = model.state_dict()
    loadable = {
        key: value
        for key, value in state_dict.items()
        if key in current_state and current_state[key].shape == value.shape
    }
    missing, unexpected = model.load_state_dict(loadable, strict=False)
    _log(
        f"[Train] Spatial warm-start loaded={len(loadable)} "
        f"skipped_unexpected={len(unexpected)} remaining_missing={len(missing)}"
    )


def build_model(train_cfg: TrainSpatialBEATsConfig) -> SpatialBEATs:
    """Instantiate the Spatial-BEATs model and load pretrained BEATs weights.

    Responsibilities:
        - create SpatialBEATs from SpatialBEATsConfig
        - call load_beats_pretrained()
        - freeze or unfreeze modules according to stage-1 settings
    """
    model_cfg = build_model_config(train_cfg)
    _log("[Train] Build Spatial-BEATs model")
    model = SpatialBEATs(model_cfg)
    model.load_beats_pretrained(train_cfg.pretrained_beats_ckpt)
    if train_cfg.class_finetuned_ckpt:
        model.load_event_classifier_checkpoint(train_cfg.class_finetuned_ckpt)
    if train_cfg.init_from_spatial_ckpt:
        _load_spatial_init_checkpoint(model, train_cfg.init_from_spatial_ckpt)
    configure_stage1_trainable_parameters(model, train_cfg)
    num_trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    _log(f"[Train] Trainable parameters: {num_trainable}")
    return model


def configure_stage1_trainable_parameters(
    model: SpatialBEATs,
    train_cfg: TrainSpatialBEATsConfig,
) -> None:
    """Set requires_grad flags for encoder-only stage 1.

    Default intent:
        Train:
            - preprocessor
            - patch_embedding
            - temporal_resampler
            - temporal_readout
            - fixed-slot heads
        Optionally train:
            - trunk (full or partial)
        Default do not train:
            - projector
    """
    for param in model.parameters():
        param.requires_grad = False

    always_train_prefixes = (
        "preprocessor",
        "spatial_patch_adapter",
        "patch_embedding",
        "frequency_pool",
        "temporal_resampler",
        "temporal_readout",
        "slot_readout",
        "mono_task_readout",
        "mono_prediction_heads",
        "pretrunk_task_tokens",
        "pretrunk_prediction_heads",
        "local_spatial_encoder",
        "local_spatial_resampler",
        "local_spatial_proj",
        "local_spatial_fusion_norm",
        "local_spatial_prediction_heads",
        "prediction_heads",
    )
    for name, param in model.named_parameters():
        if name.startswith(always_train_prefixes):
            param.requires_grad = True

    if not train_cfg.train_patch_embedding_in_stage1:
        for name, param in model.named_parameters():
            if name.startswith("patch_embedding"):
                param.requires_grad = False

    if not train_cfg.train_spatial_adapter_in_stage1:
        for name, param in model.named_parameters():
            if name.startswith("spatial_patch_adapter"):
                param.requires_grad = False

    if train_cfg.freeze_trunk_in_stage1:
        pass
    elif train_cfg.unfreeze_full_trunk:
        for name, param in model.named_parameters():
            if name.startswith(("layer_norm", "post_extract_proj", "encoder")):
                param.requires_grad = True
    else:
        for name, param in model.named_parameters():
            if (
                name.startswith("post_extract_proj")
                or name.startswith("layer_norm")
                or name.startswith("encoder.layers.10")
                or name.startswith("encoder.layers.11")
                or name.startswith("encoder.layer_norm")
            ):
                param.requires_grad = True

    if train_cfg.train_projector_in_stage1 and not train_cfg.freeze_projector_by_default:
        for name, param in model.named_parameters():
            if name.startswith("projector"):
                param.requires_grad = True

    if train_cfg.model.readout_scheme == "pretrunk_ast":
        # Pre-trunk AST supervision reads distance/DoA/class directly from
        # task tokens that pass through the BEATs trunk. The later temporal
        # readout is still computed for interface compatibility, but it is not
        # connected to the pretrunk_ast loss and must not be trainable under DDP.
        for name, param in model.named_parameters():
            if name.startswith("temporal_readout"):
                param.requires_grad = False

def build_optimizer(
    model: SpatialBEATs,
    train_cfg: TrainSpatialBEATsConfig,
) -> Optimizer:
    """Create the optimizer over the stage-1 trainable parameters."""
    params = [param for param in model.parameters() if param.requires_grad]
    if not params:
        raise ValueError("No trainable parameters were selected for stage-1 training.")
    return AdamW(
        params,
        lr=train_cfg.learning_rate,
        weight_decay=train_cfg.weight_decay,
    )


def _is_better_metric(
    candidate: float,
    best_so_far: Optional[float],
    minimize: bool,
) -> bool:
    """Decide whether the new metric improves over the current best."""
    if best_so_far is None:
        return True
    return candidate < best_so_far if minimize else candidate > best_so_far


def _build_checkpoint_state(
    model: nn.Module,
    optimizer: Optimizer,
    train_cfg: TrainSpatialBEATsConfig,
    epoch: int,
    best_metric_value: Optional[float],
    train_metrics: Dict[str, float],
    val_metrics: Optional[Dict[str, float]],
) -> Dict[str, object]:
    """Build the serialized checkpoint payload."""
    model_to_save = _unwrap_model(model)
    return {
        "epoch": int(epoch),
        "model_state_dict": model_to_save.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if train_cfg.save_optimizer_state else None,
        "best_metric_name": train_cfg.best_metric_name,
        "best_metric_value": best_metric_value,
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
        "train_cfg": asdict(train_cfg),
    }


def save_checkpoint(
    checkpoint_path: str,
    model: nn.Module,
    optimizer: Optimizer,
    train_cfg: TrainSpatialBEATsConfig,
    epoch: int,
    best_metric_value: Optional[float],
    train_metrics: Dict[str, float],
    val_metrics: Optional[Dict[str, float]],
) -> None:
    """Save a full training checkpoint to disk."""
    if not _is_main_process():
        return
    checkpoint = _build_checkpoint_state(
        model=model,
        optimizer=optimizer,
        train_cfg=train_cfg,
        epoch=epoch,
        best_metric_value=best_metric_value,
        train_metrics=train_metrics,
        val_metrics=val_metrics,
    )
    path = Path(checkpoint_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _log(f"[Checkpoint] Save {path}")
    torch.save(checkpoint, path)


def load_checkpoint(
    checkpoint_path: str,
    model: nn.Module,
    optimizer: Optional[Optimizer] = None,
    load_optimizer_state: bool = True,
) -> Tuple[int, Optional[float], Optional[str]]:
    """Load a training checkpoint and restore model and optimizer state.

    Returns:
        Tuple[int, Optional[float], Optional[str]]:
            Next epoch to run, restored best metric value, and the checkpoint's
            best metric name.
    """
    _log(f"[Checkpoint] Load {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    _unwrap_model(model).load_state_dict(checkpoint["model_state_dict"], strict=True)

    if (
        optimizer is not None
        and load_optimizer_state
        and checkpoint.get("optimizer_state_dict") is not None
    ):
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    next_epoch = int(checkpoint.get("epoch", -1)) + 1
    best_metric_value = checkpoint.get("best_metric_value")
    best_metric_name = checkpoint.get("best_metric_name")
    return next_epoch, best_metric_value, best_metric_name


def _select_reference_metrics(
    train_metrics: Dict[str, float],
    val_metrics: Optional[Dict[str, float]],
) -> Dict[str, float]:
    """Pick the metric dictionary used for best-model selection."""
    return val_metrics if val_metrics is not None else train_metrics


def _reduce_metric_sums(
    running: Dict[str, float],
    num_batches: int,
    device: torch.device,
) -> Tuple[Dict[str, float], int]:
    """All-reduce metric sums and batch count across DDP workers."""
    if not _is_dist_initialized():
        return running, num_batches

    keys = list(running.keys())
    values = [running[key] for key in keys] + [float(num_batches)]
    tensor = torch.tensor(values, device=device, dtype=torch.float64)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    reduced_running = {key: float(tensor[idx].item()) for idx, key in enumerate(keys)}
    reduced_batches = int(tensor[-1].item())
    return reduced_running, reduced_batches


def _save_epoch_checkpoints(
    model: SpatialBEATs,
    optimizer: Optimizer,
    train_cfg: TrainSpatialBEATsConfig,
    epoch: int,
    best_metric_value: Optional[float],
    train_metrics: Dict[str, float],
    val_metrics: Optional[Dict[str, float]],
    is_best: bool,
) -> None:
    """Write periodic, last, and best checkpoints for the current epoch."""
    output_dir = Path(train_cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if train_cfg.save_every_n_epochs > 0 and (epoch + 1) % train_cfg.save_every_n_epochs == 0:
        save_checkpoint(
            checkpoint_path=str(output_dir / f"epoch_{epoch:04d}.pt"),
            model=model,
            optimizer=optimizer,
            train_cfg=train_cfg,
            epoch=epoch,
            best_metric_value=best_metric_value,
            train_metrics=train_metrics,
            val_metrics=val_metrics,
        )

    if train_cfg.save_last_checkpoint:
        save_checkpoint(
            checkpoint_path=str(output_dir / "last.pt"),
            model=model,
            optimizer=optimizer,
            train_cfg=train_cfg,
            epoch=epoch,
            best_metric_value=best_metric_value,
            train_metrics=train_metrics,
            val_metrics=val_metrics,
        )

    if train_cfg.save_best_checkpoint and is_best:
        save_checkpoint(
            checkpoint_path=str(output_dir / "best.pt"),
            model=model,
            optimizer=optimizer,
            train_cfg=train_cfg,
            epoch=epoch,
            best_metric_value=best_metric_value,
            train_metrics=train_metrics,
            val_metrics=val_metrics,
        )


def build_train_config_from_args(args: argparse.Namespace) -> TrainSpatialBEATsConfig:
    """Construct the training config from a normal CLI interface."""
    if args.preset == "ov123":
        cfg = make_ov123_stage1_config(
            ov1_manifest_path=args.ov1_manifest,
            ov2_manifest_path=args.ov2_manifest,
            ov3_manifest_path=args.ov3_manifest,
        )
    elif args.preset == "ov23":
        cfg = make_ov23_stage1_config(
            ov2_manifest_path=args.ov2_manifest,
            ov3_manifest_path=args.ov3_manifest,
        )
    elif args.preset == "ov23_spatial":
        cfg = make_ov23_spatial_finetune_config(
            ov2_manifest_path=args.ov2_manifest,
            ov3_manifest_path=args.ov3_manifest,
        )
    elif args.preset == "ov123_spatial":
        cfg = make_ov123_spatial_finetune_config(
            ov1_manifest_path=args.ov1_manifest,
            ov2_manifest_path=args.ov2_manifest,
            ov3_manifest_path=args.ov3_manifest,
        )
    elif args.preset == "ov1":
        cfg = make_ov1_stage1_config(
            ov1_manifest_path=args.ov1_manifest,
        )
    elif args.preset == "ov1_spatial":
        cfg = make_ov1_spatial_finetune_config(
            ov1_manifest_path=args.ov1_manifest,
        )
    elif args.preset == "ov1_ast":
        cfg = make_ov1_ast_config(
            ov1_manifest_path=args.ov1_manifest,
        )
    elif args.preset == "ov1_ast_classwarmup":
        cfg = make_ov1_ast_classwarmup_config(
            ov1_manifest_path=args.ov1_manifest,
        )
    elif args.preset == "ov1_ast_spatial":
        cfg = make_ov1_ast_spatial_config(
            ov1_manifest_path=args.ov1_manifest,
        )
    elif args.preset == "ov1_ast_balanced":
        cfg = make_ov1_ast_balanced_config(
            ov1_manifest_path=args.ov1_manifest,
        )
    elif args.preset == "ov1_pretrunk_ast_class":
        cfg = make_ov1_pretrunk_ast_class_config(
            ov1_manifest_path=args.ov1_manifest,
        )
    elif args.preset == "ov1_pretrunk_ast_phase0":
        cfg = make_ov1_pretrunk_ast_phase0_config(
            ov1_manifest_path=args.ov1_manifest,
        )
    elif args.preset == "ov1_pretrunk_ast_spatial":
        cfg = make_ov1_pretrunk_ast_spatial_config(
            ov1_manifest_path=args.ov1_manifest,
        )
    elif args.preset == "ov1_local_spatial":
        cfg = make_ov1_local_spatial_config(
            ov1_manifest_path=args.ov1_manifest,
        )
    elif args.preset == "ov1_local_spatial_classwarmup":
        cfg = make_ov1_local_spatial_classwarmup_config(
            ov1_manifest_path=args.ov1_manifest,
        )
    elif args.preset == "ov1_local_spatial_spatial":
        cfg = make_ov1_local_spatial_spatial_config(
            ov1_manifest_path=args.ov1_manifest,
        )
    elif args.preset == "ov123_local_spatial_slot":
        cfg = make_ov123_local_spatial_slot_config(
            ov1_manifest_path=args.ov1_manifest,
            ov2_manifest_path=args.ov2_manifest,
            ov3_manifest_path=args.ov3_manifest,
        )
    elif args.preset == "ov123_local_spatial_track":
        cfg = make_ov123_local_spatial_track_config(
            ov1_manifest_path=args.ov1_manifest,
            ov2_manifest_path=args.ov2_manifest,
            ov3_manifest_path=args.ov3_manifest,
        )
    elif args.preset == "ov123_local_spatial_accdoa":
        cfg = make_ov123_local_spatial_accdoa_config(
            ov1_manifest_path=args.ov1_manifest,
            ov2_manifest_path=args.ov2_manifest,
            ov3_manifest_path=args.ov3_manifest,
        )
    else:
        raise ValueError(f"Unsupported preset: {args.preset}")

    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.num_workers is not None:
        cfg.num_workers = args.num_workers
    if args.num_epochs is not None:
        cfg.num_epochs = args.num_epochs
    if args.learning_rate is not None:
        cfg.learning_rate = args.learning_rate
    if args.weight_decay is not None:
        cfg.weight_decay = args.weight_decay
    if args.output_dir is not None:
        cfg.output_dir = args.output_dir
    if args.class_finetuned_ckpt is not None:
        cfg.class_finetuned_ckpt = args.class_finetuned_ckpt
    if args.init_from_spatial_ckpt is not None:
        cfg.init_from_spatial_ckpt = args.init_from_spatial_ckpt
    if args.resume is not None:
        cfg.resume_from_checkpoint = args.resume
    if args.no_resume_optimizer:
        cfg.load_optimizer_state_on_resume = False
    if args.reset_epoch_on_resume:
        cfg.reset_epoch_on_resume = True
    if args.reset_best_on_resume:
        cfg.reset_best_metric_on_resume = True
    if args.crop_mode is not None:
        cfg.dataset.crop_mode = args.crop_mode
    if args.max_clip_duration_seconds is not None:
        cfg.dataset.max_clip_duration_seconds = args.max_clip_duration_seconds
    if args.save_every_n_epochs is not None:
        cfg.save_every_n_epochs = args.save_every_n_epochs
    if args.train_projector_in_stage1:
        cfg.train_projector_in_stage1 = True
        cfg.freeze_projector_by_default = False
    if args.freeze_trunk:
        cfg.unfreeze_full_trunk = False
    if args.no_progress:
        cfg.show_progress_bars = False
    if args.distributed:
        cfg.distributed = True
    if args.local_rank is not None:
        cfg.local_rank = args.local_rank
    if args.distributed_backend is not None:
        cfg.distributed_backend = args.distributed_backend
    if args.ddp_find_unused_parameters:
        cfg.ddp_find_unused_parameters = True

    return cfg


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for direct training launches."""
    parser = argparse.ArgumentParser(description="Train Spatial-BEATs stage 1.")
    parser.add_argument(
        "--preset",
        choices=(
            "ov123",
            "ov23",
            "ov123_spatial",
            "ov23_spatial",
            "ov1",
            "ov1_spatial",
            "ov1_ast",
            "ov1_ast_classwarmup",
            "ov1_ast_spatial",
            "ov1_ast_balanced",
            "ov1_pretrunk_ast_class",
            "ov1_pretrunk_ast_phase0",
            "ov1_pretrunk_ast_spatial",
            "ov1_local_spatial",
            "ov123_local_spatial_slot",
            "ov123_local_spatial_track",
            "ov123_local_spatial_accdoa",
        ),
        default="ov123",
    )
    parser.add_argument("--ov1-manifest", default=DEFAULT_OV1_MANIFEST)
    parser.add_argument("--ov2-manifest", default=DEFAULT_OV2_MANIFEST)
    parser.add_argument("--ov3-manifest", default=DEFAULT_OV3_MANIFEST)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--num-epochs", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--class-finetuned-ckpt", type=str, default=None)
    parser.add_argument(
        "--init-from-spatial-ckpt",
        type=str,
        default=None,
        help="Optional prior SpatialBEATs checkpoint to warm-start the trunk "
        "and local_spatial fusion weights (used by ov123 frame-level presets).",
    )
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--no-resume-optimizer", action="store_true")
    parser.add_argument("--reset-epoch-on-resume", action="store_true")
    parser.add_argument("--reset-best-on-resume", action="store_true")
    parser.add_argument("--crop-mode", choices=("none", "start", "center", "random"), default=None)
    parser.add_argument("--max-clip-duration-seconds", type=float, default=None)
    parser.add_argument("--save-every-n-epochs", type=int, default=None)
    parser.add_argument("--train-projector-in-stage1", action="store_true")
    parser.add_argument("--freeze-trunk", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument("--distributed", action="store_true")
    parser.add_argument("--local-rank", "--local_rank", dest="local_rank", type=int, default=None)
    parser.add_argument("--distributed-backend", type=str, default=None)
    parser.add_argument("--ddp-find-unused-parameters", action="store_true")
    return parser.parse_args()


def _move_batch_to_device(batch: SpatialBatch, device: torch.device) -> SpatialBatch:
    return SpatialBatch(
        waveform=batch.waveform.to(device),
        waveform_padding_mask=batch.waveform_padding_mask.to(device)
        if batch.waveform_padding_mask is not None
        else None,
        clip_duration_seconds=batch.clip_duration_seconds.to(device),
        target_num_steps=batch.target_num_steps.to(device),
        source_class_indices=batch.source_class_indices.to(device),
        source_azimuth_deg=batch.source_azimuth_deg.to(device),
        source_elevation_deg=batch.source_elevation_deg.to(device),
        source_distance=batch.source_distance.to(device),
        source_start_time_seconds=batch.source_start_time_seconds.to(device),
        source_end_time_seconds=batch.source_end_time_seconds.to(device),
        source_valid_mask=batch.source_valid_mask.to(device),
        sample_ids=batch.sample_ids,
        source_class_labels=batch.source_class_labels,
    )


def _init_running_metrics() -> Dict[str, float]:
    """Create a metric accumulator shared across training modes."""
    return {
        "loss_total": 0.0,
        "loss_activity": 0.0,
        "loss_azi": 0.0,
        "loss_ele": 0.0,
        "loss_dist": 0.0,
        "loss_cls_aux": 0.0,
        "loss_temp": 0.0,
        "loss_direction": 0.0,
        "activity_acc": 0.0,
        "activity_precision": 0.0,
        "activity_recall": 0.0,
        "class_acc": 0.0,
        "azi_mae_deg": 0.0,
        "ele_mae_deg": 0.0,
        "dist_mae": 0.0,
        "matched_count": 0.0,
    }


def run_train_step(
    model: SpatialBEATs,
    batch: SpatialBatch,
    loss_cfg: SpatialLossConfig,
) -> Tuple[SpatialBEATsOutput, object, SpatialLossOutput]:
    """Run one forward-and-loss pass for stage-1 encoder-only training.

    Expected flow:
        1. model.forward(batch.waveform, ...)
        2. fixed-slot matching
        3. multi-task spatial loss computation

    Returns:
        Tuple[SpatialBEATsOutput, SpatialLossOutput]:
            Model outputs and structured loss outputs for the current batch.
    """
    mono_window_mask = None
    if loss_cfg.supervision_mode == "mono_ast":
        mono_window_mask = build_primary_source_window_mask(
            batch=batch,
            t_s_max=int(batch.target_num_steps.max().item()),
        ).to(batch.waveform.device)
    model_output = model(
        waveform=batch.waveform,
        padding_mask=batch.waveform_padding_mask,
        clip_duration_seconds=batch.clip_duration_seconds,
        mono_window_mask=mono_window_mask,
    )
    if loss_cfg.supervision_mode == "mono_ast":
        if model_output.mono_prediction_output is None:
            raise RuntimeError("mono_ast supervision requires mono_prediction_output.")
        matching_result = None
        loss_output = compute_mono_ast_losses(
            prediction_output=model_output.mono_prediction_output,
            batch=batch,
            config=loss_cfg,
        )
    elif loss_cfg.supervision_mode == "pretrunk_ast":
        if model_output.pretrunk_prediction_output is None:
            raise RuntimeError("pretrunk_ast supervision requires pretrunk_prediction_output.")
        matching_result = None
        loss_output = compute_pretrunk_ast_losses(
            prediction_output=model_output.pretrunk_prediction_output,
            batch=batch,
            config=loss_cfg,
        )
    elif loss_cfg.supervision_mode == "local_spatial_slot":
        if model_output.frame_slot_prediction_output is None:
            raise RuntimeError("local_spatial_slot supervision requires frame_slot_prediction_output.")
        matching_result = None
        loss_output = compute_frame_slot_losses(
            prediction_output=model_output.frame_slot_prediction_output,
            batch=batch,
            temporal_padding_mask=model_output.temporal_padding_mask,
            config=loss_cfg,
            clip_aux_prediction=model_output.clip_aux_prediction_output,
        )
    elif loss_cfg.supervision_mode == "local_spatial_track":
        if model_output.frame_track_prediction_output is None:
            raise RuntimeError("local_spatial_track supervision requires frame_track_prediction_output.")
        matching_result = None
        loss_output = compute_frame_track_losses(
            prediction_output=model_output.frame_track_prediction_output,
            batch=batch,
            temporal_padding_mask=model_output.temporal_padding_mask,
            config=loss_cfg,
            clip_aux_prediction=model_output.clip_aux_prediction_output,
        )
    elif loss_cfg.supervision_mode == "local_spatial_accdoa":
        if model_output.frame_accdoa_prediction_output is None:
            raise RuntimeError("local_spatial_accdoa supervision requires frame_accdoa_prediction_output.")
        matching_result = None
        loss_output = compute_frame_accdoa_losses(
            prediction_output=model_output.frame_accdoa_prediction_output,
            batch=batch,
            temporal_padding_mask=model_output.temporal_padding_mask,
            config=loss_cfg,
            clip_aux_prediction=model_output.clip_aux_prediction_output,
        )
    else:
        matching_result = match_fixed_slots(
            prediction_output=model_output.prediction_output,
            batch=batch,
            temporal_padding_mask=model_output.temporal_padding_mask,
            config=loss_cfg,
        )
        loss_output = compute_spatial_losses(
            prediction_output=model_output.prediction_output,
            matching_result=matching_result,
            batch=batch,
            temporal_padding_mask=model_output.temporal_padding_mask,
            config=loss_cfg,
        )
    return model_output, matching_result, loss_output


def train_one_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    optimizer: Optimizer,
    train_cfg: TrainSpatialBEATsConfig,
) -> Dict[str, float]:
    """Run one training epoch and return aggregated metrics."""
    model.train()
    device = next(model.parameters()).device
    running = _init_running_metrics()
    num_batches = 0
    progress = tqdm(
        train_loader,
        total=len(train_loader),
        desc="Train",
        leave=False,
        disable=not (train_cfg.show_progress_bars and _is_main_process()),
    )

    for batch in progress:
        batch = _move_batch_to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)
        model_output, matching_result, loss_output = run_train_step(model, batch, train_cfg.loss)
        if train_cfg.loss.supervision_mode == "mono_ast":
            metric_output = compute_mono_ast_validation_metrics(
                prediction_output=model_output.mono_prediction_output,
                batch=batch,
            )
        elif train_cfg.loss.supervision_mode == "pretrunk_ast":
            metric_output = compute_pretrunk_ast_validation_metrics(
                prediction_output=model_output.pretrunk_prediction_output,
                batch=batch,
                config=train_cfg.loss,
            )
        elif train_cfg.loss.supervision_mode == "local_spatial_slot":
            metric_output = compute_frame_slot_validation_metrics(
                prediction_output=model_output.frame_slot_prediction_output,
                batch=batch,
                temporal_padding_mask=model_output.temporal_padding_mask,
                config=train_cfg.loss,
            )
        elif train_cfg.loss.supervision_mode == "local_spatial_track":
            metric_output = compute_frame_track_validation_metrics(
                prediction_output=model_output.frame_track_prediction_output,
                batch=batch,
                temporal_padding_mask=model_output.temporal_padding_mask,
                config=train_cfg.loss,
            )
        elif train_cfg.loss.supervision_mode == "local_spatial_accdoa":
            metric_output = compute_frame_accdoa_validation_metrics(
                prediction_output=model_output.frame_accdoa_prediction_output,
                batch=batch,
                temporal_padding_mask=model_output.temporal_padding_mask,
                config=train_cfg.loss,
            )
        else:
            metric_output = compute_spatial_validation_metrics(
                prediction_output=model_output.prediction_output,
                matching_result=matching_result,
                batch=batch,
                temporal_padding_mask=model_output.temporal_padding_mask,
            )
        loss_output.loss_total.backward()
        optimizer.step()

        running["loss_total"] += float(loss_output.loss_total.item())
        running["loss_activity"] += float(loss_output.loss_activity.item())
        running["loss_azi"] += float(loss_output.loss_azi.item())
        running["loss_ele"] += float(loss_output.loss_ele.item())
        running["loss_dist"] += float(loss_output.loss_dist.item())
        running["loss_cls_aux"] += float(loss_output.loss_cls_aux.item())
        running["loss_temp"] += float(loss_output.loss_temp.item())
        running["loss_direction"] += float(loss_output.loss_direction.item())
        running["activity_acc"] += float(metric_output.activity_acc.item())
        running["activity_precision"] += float(metric_output.activity_precision.item())
        running["activity_recall"] += float(metric_output.activity_recall.item())
        running["class_acc"] += float(metric_output.class_acc.item())
        running["azi_mae_deg"] += float(metric_output.azi_mae_deg.item())
        running["ele_mae_deg"] += float(metric_output.ele_mae_deg.item())
        running["dist_mae"] += float(metric_output.dist_mae.item())
        running["matched_count"] += float(metric_output.matched_count.item())
        num_batches += 1
        progress.set_postfix(
            loss=f"{loss_output.loss_total.item():.4f}",
            cls=f"{metric_output.class_acc.item():.3f}",
            azi=f"{metric_output.azi_mae_deg.item():.1f}",
        )

    running, num_batches = _reduce_metric_sums(running, num_batches, device)
    if num_batches == 0:
        return running
    return {key: value / num_batches for key, value in running.items()}


def evaluate_one_epoch(
    model: nn.Module,
    val_loader: DataLoader,
    train_cfg: TrainSpatialBEATsConfig,
) -> Tuple[Dict[str, float], List[Dict[str, object]]]:
    """Run one validation epoch and return aggregated metrics."""
    model.eval()
    device = next(model.parameters()).device
    running = _init_running_metrics()
    num_batches = 0
    examples: List[Dict[str, object]] = []

    with torch.no_grad():
        progress = tqdm(
            val_loader,
            total=len(val_loader),
            desc="Valid",
            leave=False,
            disable=not (train_cfg.show_progress_bars and _is_main_process()),
        )
        for batch in progress:
            batch = _move_batch_to_device(batch, device)
            model_output, matching_result, loss_output = run_train_step(model, batch, train_cfg.loss)
            if train_cfg.loss.supervision_mode == "mono_ast":
                metric_output = compute_mono_ast_validation_metrics(
                    prediction_output=model_output.mono_prediction_output,
                    batch=batch,
                )
            elif train_cfg.loss.supervision_mode == "pretrunk_ast":
                metric_output = compute_pretrunk_ast_validation_metrics(
                    prediction_output=model_output.pretrunk_prediction_output,
                    batch=batch,
                    config=train_cfg.loss,
                )
            elif train_cfg.loss.supervision_mode == "local_spatial_slot":
                metric_output = compute_frame_slot_validation_metrics(
                    prediction_output=model_output.frame_slot_prediction_output,
                    batch=batch,
                    temporal_padding_mask=model_output.temporal_padding_mask,
                    config=train_cfg.loss,
                )
            elif train_cfg.loss.supervision_mode == "local_spatial_track":
                metric_output = compute_frame_track_validation_metrics(
                    prediction_output=model_output.frame_track_prediction_output,
                    batch=batch,
                    temporal_padding_mask=model_output.temporal_padding_mask,
                    config=train_cfg.loss,
                )
            elif train_cfg.loss.supervision_mode == "local_spatial_accdoa":
                metric_output = compute_frame_accdoa_validation_metrics(
                    prediction_output=model_output.frame_accdoa_prediction_output,
                    batch=batch,
                    temporal_padding_mask=model_output.temporal_padding_mask,
                    config=train_cfg.loss,
                )
            else:
                metric_output = compute_spatial_validation_metrics(
                    prediction_output=model_output.prediction_output,
                    matching_result=matching_result,
                    batch=batch,
                    temporal_padding_mask=model_output.temporal_padding_mask,
                )
            running["loss_total"] += float(loss_output.loss_total.item())
            running["loss_activity"] += float(loss_output.loss_activity.item())
            running["loss_azi"] += float(loss_output.loss_azi.item())
            running["loss_ele"] += float(loss_output.loss_ele.item())
            running["loss_dist"] += float(loss_output.loss_dist.item())
            running["loss_cls_aux"] += float(loss_output.loss_cls_aux.item())
            running["loss_temp"] += float(loss_output.loss_temp.item())
            running["loss_direction"] += float(loss_output.loss_direction.item())
            running["activity_acc"] += float(metric_output.activity_acc.item())
            running["activity_precision"] += float(metric_output.activity_precision.item())
            running["activity_recall"] += float(metric_output.activity_recall.item())
            running["class_acc"] += float(metric_output.class_acc.item())
            running["azi_mae_deg"] += float(metric_output.azi_mae_deg.item())
            running["ele_mae_deg"] += float(metric_output.ele_mae_deg.item())
            running["dist_mae"] += float(metric_output.dist_mae.item())
            running["matched_count"] += float(metric_output.matched_count.item())
            num_batches += 1
            if _is_main_process() and len(examples) < train_cfg.num_val_prediction_examples:
                remaining = train_cfg.num_val_prediction_examples - len(examples)
                if train_cfg.loss.supervision_mode == "mono_ast":
                    examples.extend(
                        build_mono_ast_validation_examples(
                            prediction_output=model_output.mono_prediction_output,
                            batch=batch,
                            max_examples=remaining,
                        )
                    )
                elif train_cfg.loss.supervision_mode == "pretrunk_ast":
                    examples.extend(
                        build_pretrunk_ast_validation_examples(
                            prediction_output=model_output.pretrunk_prediction_output,
                            batch=batch,
                            config=train_cfg.loss,
                            max_examples=remaining,
                        )
                    )
                elif train_cfg.loss.supervision_mode == "local_spatial_slot":
                    examples.extend(
                        build_frame_slot_validation_examples(
                            prediction_output=model_output.frame_slot_prediction_output,
                            batch=batch,
                            temporal_padding_mask=model_output.temporal_padding_mask,
                            max_examples=remaining,
                        )
                    )
                elif train_cfg.loss.supervision_mode == "local_spatial_track":
                    examples.extend(
                        build_frame_track_validation_examples(
                            prediction_output=model_output.frame_track_prediction_output,
                            batch=batch,
                            temporal_padding_mask=model_output.temporal_padding_mask,
                            max_examples=remaining,
                        )
                    )
                elif train_cfg.loss.supervision_mode == "local_spatial_accdoa":
                    examples.extend(
                        build_frame_accdoa_validation_examples(
                            prediction_output=model_output.frame_accdoa_prediction_output,
                            batch=batch,
                            temporal_padding_mask=model_output.temporal_padding_mask,
                            config=train_cfg.loss,
                            max_examples=remaining,
                        )
                    )
                else:
                    examples.extend(
                        build_validation_examples(
                            prediction_output=model_output.prediction_output,
                            matching_result=matching_result,
                            batch=batch,
                            max_examples=remaining,
                        )
                    )
            progress.set_postfix(
                loss=f"{loss_output.loss_total.item():.4f}",
                cls=f"{metric_output.class_acc.item():.3f}",
                azi=f"{metric_output.azi_mae_deg.item():.1f}",
            )

    running, num_batches = _reduce_metric_sums(running, num_batches, device)
    if num_batches == 0:
        return running, examples
    return {key: value / num_batches for key, value in running.items()}, examples


def dump_validation_examples(
    output_dir: str,
    epoch: int,
    examples: Sequence[Dict[str, object]],
) -> None:
    """Write a small set of validation predictions for qualitative inspection."""
    if not _is_main_process() or not examples:
        return
    dump_dir = Path(output_dir) / "val_predictions"
    dump_dir.mkdir(parents=True, exist_ok=True)
    path = dump_dir / f"epoch_{epoch:04d}.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        for example in examples:
            handle.write(json.dumps(example, ensure_ascii=True) + "\n")
    _log(f"[Validation] Dump {path}")


def main(train_cfg: Optional[TrainSpatialBEATsConfig] = None) -> None:
    """Entry point for stage-1 Spatial-BEATs training."""
    train_cfg = train_cfg or TrainSpatialBEATsConfig()
    train_paths = _resolve_manifest_paths(train_cfg.train_manifest_path, train_cfg.train_manifest_paths)
    if not train_paths:
        raise ValueError("At least one train manifest path must be provided.")

    device = initialize_distributed_mode(train_cfg)

    try:
        train_loader, val_loader = build_dataloaders(train_cfg)
        model = build_model(train_cfg)
        _log(f"[Train] Use device: {device}")
        model.to(device)
        if train_cfg.distributed:
            ddp_device_ids = [device.index] if device.type == "cuda" else None
            model = DDP(
                model,
                device_ids=ddp_device_ids,
                output_device=device.index if device.type == "cuda" else None,
                find_unused_parameters=train_cfg.ddp_find_unused_parameters,
            )
        optimizer = build_optimizer(_unwrap_model(model), train_cfg)
        start_epoch = 0
        best_metric_value: Optional[float] = None

        if train_cfg.resume_from_checkpoint:
            start_epoch, best_metric_value, loaded_best_metric_name = load_checkpoint(
                checkpoint_path=train_cfg.resume_from_checkpoint,
                model=model,
                optimizer=optimizer,
                load_optimizer_state=train_cfg.load_optimizer_state_on_resume,
            )
            if train_cfg.reset_epoch_on_resume:
                start_epoch = 0
            if train_cfg.reset_best_metric_on_resume:
                best_metric_value = None
            elif (
                loaded_best_metric_name is not None
                and loaded_best_metric_name != train_cfg.best_metric_name
            ):
                _log(
                    "[Checkpoint] Reset best metric because checkpoint used "
                    f"{loaded_best_metric_name} but current run uses {train_cfg.best_metric_name}"
                )
                best_metric_value = None
            _log(
                f"Resumed from {train_cfg.resume_from_checkpoint} "
                f"at epoch {start_epoch} with best {train_cfg.best_metric_name}={best_metric_value}"
            )

        for epoch in range(start_epoch, train_cfg.num_epochs):
            if isinstance(train_loader.sampler, DistributedSampler):
                train_loader.sampler.set_epoch(epoch)
            if val_loader is not None and isinstance(val_loader.sampler, DistributedSampler):
                val_loader.sampler.set_epoch(epoch)

            _log(f"[Epoch {epoch}] start")
            train_metrics = train_one_epoch(
                model=model,
                train_loader=train_loader,
                optimizer=optimizer,
                train_cfg=train_cfg,
            )
            _log(f"[Epoch {epoch}] train: {train_metrics}")
            val_metrics = None
            val_examples: List[Dict[str, object]] = []
            if val_loader is not None:
                val_metrics, val_examples = evaluate_one_epoch(
                    model=model,
                    val_loader=val_loader,
                    train_cfg=train_cfg,
                )
                _log(f"[Epoch {epoch}] val: {val_metrics}")
                if train_cfg.dump_val_predictions:
                    dump_validation_examples(
                        output_dir=train_cfg.output_dir,
                        epoch=epoch,
                        examples=val_examples,
                    )

            reference_metrics = _select_reference_metrics(train_metrics, val_metrics)
            if train_cfg.best_metric_name not in reference_metrics:
                raise KeyError(
                    f"best_metric_name={train_cfg.best_metric_name} was not found in metrics: "
                    f"{sorted(reference_metrics.keys())}"
                )
            current_metric_value = float(reference_metrics[train_cfg.best_metric_name])
            is_best = _is_better_metric(
                candidate=current_metric_value,
                best_so_far=best_metric_value,
                minimize=train_cfg.minimize_best_metric,
            )
            if is_best:
                best_metric_value = current_metric_value

            _save_epoch_checkpoints(
                model=model,
                optimizer=optimizer,
                train_cfg=train_cfg,
                epoch=epoch,
                best_metric_value=best_metric_value,
                train_metrics=train_metrics,
                val_metrics=val_metrics,
                is_best=is_best,
            )
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main(build_train_config_from_args(parse_args()))
