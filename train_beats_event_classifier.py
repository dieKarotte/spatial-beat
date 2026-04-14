#!/usr/bin/env python3
"""W-channel BEATs event-classification baseline for simulated FOA manifests.

This script intentionally avoids the Spatial-BEATs spatial adapters/readouts. It
answers one question: can pretrained BEATs classify the event label on this data
when using only the FOA W channel and BEATs' original Kaldi fbank front-end?
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover
    tqdm = None

from BEATs import BEATs, BEATsConfig


DEFAULT_OV1_MANIFEST = (
    "/apdcephfs_cq10/share_1603164/user/schmittzhu/data/metadata/ov1_foa.jsonl"
)
DEFAULT_VOCAB = (
    "/apdcephfs_cq12/share_302080740/user/schmittzhu/data/fsd50k/"
    "FSD50K.ground_truth/final_vocabulary.csv"
)
DEFAULT_BEATS_CKPT = (
    "pretrain_ckpt/BEATs_iter3_plus_AS2M.pt/BEATs_iter3_plus_AS2M.pt"
)


def is_dist() -> bool:
    return dist.is_available() and dist.is_initialized()


def get_rank() -> int:
    return dist.get_rank() if is_dist() else 0


def get_world_size() -> int:
    return dist.get_world_size() if is_dist() else 1


def is_main() -> bool:
    return get_rank() == 0


def log(msg: str) -> None:
    if is_main():
        print(msg, flush=True)


def init_distributed() -> tuple[bool, int]:
    if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
        return False, 0
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    return True, local_rank


def slugify(text: Any) -> str:
    return str(text).strip().lower().replace(" ", "_").replace("-", "_")


def load_vocab(vocab_path: str | Path) -> dict[str, int]:
    """Build a permissive label-name -> class-index map from final_vocabulary.csv."""

    vocab_path = Path(vocab_path)
    mapping: dict[str, int] = {}
    with vocab_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row_idx, row in enumerate(reader):
            idx = row_idx
            for key in ("index", "idx", "class_index", "id"):
                val = row.get(key)
                if val is not None and str(val).strip().isdigit():
                    idx = int(val)
                    break
            for val in row.values():
                if val is None:
                    continue
                text = str(val).strip()
                if not text:
                    continue
                mapping[text] = idx
                mapping[slugify(text)] = idx
    if not mapping:
        raise RuntimeError(f"Empty vocabulary mapping from {vocab_path}")
    return mapping


def infer_num_classes(vocab_path: str | Path) -> int:
    max_idx = -1
    with Path(vocab_path).open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row_idx, row in enumerate(reader):
            idx = row_idx
            for key in ("index", "idx", "class_index", "id"):
                val = row.get(key)
                if val is not None and str(val).strip().isdigit():
                    idx = int(val)
                    break
            max_idx = max(max_idx, idx)
    return max_idx + 1


def first_present(entry: dict[str, Any], keys: Iterable[str]) -> Any | None:
    for key in keys:
        if key in entry and entry[key] not in (None, ""):
            return entry[key]
    return None


def extract_audio_path(entry: dict[str, Any]) -> str:
    value = first_present(
        entry,
        (
            "output_foa_path",
            "foa_path",
            "waveform_path",
            "audio_path",
            "path",
            "wav_path",
        ),
    )
    if value is None:
        raise KeyError(f"Cannot find FOA path field in entry keys={sorted(entry.keys())}")
    return str(value)


def extract_label(entry: dict[str, Any]) -> Any:
    value = first_present(
        entry,
        (
            "mono_target_label",
            "target_label",
            "label",
            "class_label",
            "event_label",
            "category",
        ),
    )
    if value is not None:
        return value
    sources = entry.get("sources")
    if isinstance(sources, list) and sources:
        return first_present(
            sources[0],
            (
                "mono_target_label",
                "target_label",
                "label",
                "class_label",
                "event_label",
                "category",
            ),
        )
    raise KeyError(f"Cannot find label field in entry keys={sorted(entry.keys())}")


def resolve_label_id(label: Any, vocab: dict[str, int]) -> int:
    if isinstance(label, int):
        return int(label)
    if isinstance(label, float) and label.is_integer():
        return int(label)
    text = str(label).strip()
    if text.isdigit():
        return int(text)
    for key in (text, slugify(text)):
        if key in vocab:
            return vocab[key]
    raise KeyError(f"Label {label!r} not found in vocabulary")


def select_foa_input(data: torch.Tensor, channel_mode: str) -> torch.Tensor:
    """Select FOA input for the BEATs classification baseline.

    The simulated files use DCASE/FUMA-style storage order [W, Y, Z, X].
    Mono modes return [T]. ``foa4_fusion`` returns [4, T] in [W, X, Y, Z]
    order for a learned fbank-level fusion layer.
    """

    if data.ndim != 2:
        raise RuntimeError(f"Expected [T, C] audio, got {tuple(data.shape)}")
    if data.shape[1] == 1:
        return data[:, 0]
    if data.shape[1] < 4:
        raise RuntimeError(f"Expected FOA [W,Y,Z,X], got shape {tuple(data.shape)}")

    mode = channel_mode.lower()
    if mode == "w":
        return data[:, 0]
    if mode == "y":
        return data[:, 1]
    if mode == "z":
        return data[:, 2]
    if mode == "x":
        return data[:, 3]
    if mode == "mean4":
        return data[:, :4].mean(dim=1)
    if mode == "sum4":
        return data[:, :4].sum(dim=1) / 2.0
    if mode == "foa4_fusion":
        return torch.stack((data[:, 0], data[:, 3], data[:, 1], data[:, 2]), dim=0)
    raise ValueError(
        f"Unsupported channel_mode={channel_mode!r}; "
        "expected one of w/y/z/x/mean4/sum4/foa4_fusion"
    )


def read_foa_as_mono(path: str | Path, channel_mode: str) -> tuple[torch.Tensor, int]:
    """Return one mono waveform in float32 [-1, 1]-style range."""

    path = str(path)
    try:
        import soundfile as sf

        data, sr = sf.read(path, dtype="float32", always_2d=True)
        waveform = select_foa_input(torch.from_numpy(data.copy()), channel_mode)
        return waveform, int(sr)
    except Exception:
        import torchaudio

        wav, sr = torchaudio.load(path)
        if wav.ndim != 2:
            raise RuntimeError(f"Unexpected waveform shape from {path}: {tuple(wav.shape)}")
        waveform = select_foa_input(wav.transpose(0, 1).float(), channel_mode)
        return waveform, int(sr)


@dataclass
class EventSample:
    audio_path: str
    label_id: int
    sample_id: str


class FOAEventDataset(Dataset):
    def __init__(
        self,
        manifest_paths: list[str],
        vocab_path: str,
        split: str,
        max_duration: float = 20.0,
        sample_rate: int = 16000,
        channel_mode: str = "w",
        seed: int = 0,
    ) -> None:
        self.vocab = load_vocab(vocab_path)
        self.sample_rate = sample_rate
        self.channel_mode = channel_mode
        self.max_samples = int(round(max_duration * sample_rate)) if max_duration else None
        self.samples: list[EventSample] = []
        rng = random.Random(seed)

        for manifest_path in manifest_paths:
            manifest_path = str(manifest_path)
            with open(manifest_path, encoding="utf-8") as f:
                for line_idx, line in enumerate(f):
                    if not line.strip():
                        continue
                    entry = json.loads(line)
                    entry_split = entry.get("split")
                    if split and entry_split != split:
                        continue
                    label = extract_label(entry)
                    label_id = resolve_label_id(label, self.vocab)
                    audio_path = extract_audio_path(entry)
                    sample_id = str(
                        entry.get("sample_id")
                        or entry.get("id")
                        or f"{Path(manifest_path).stem}:{line_idx}"
                    )
                    self.samples.append(EventSample(audio_path, label_id, sample_id))
        rng.shuffle(self.samples)
        if not self.samples:
            raise RuntimeError(f"No samples found for split={split} in {manifest_paths}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = self.samples[idx]
        wav, sr = read_foa_as_mono(item.audio_path, self.channel_mode)
        if sr != self.sample_rate:
            raise RuntimeError(f"Expected {self.sample_rate} Hz, got {sr} Hz: {item.audio_path}")
        length = wav.shape[-1]
        if self.max_samples is not None and length > self.max_samples:
            wav = wav[..., : self.max_samples]
            length = self.max_samples
        return {
            "waveform": wav,
            "label": torch.tensor(item.label_id, dtype=torch.long),
            "length": torch.tensor(length, dtype=torch.long),
            "sample_id": item.sample_id,
        }


def collate_batch(samples: list[dict[str, Any]]) -> dict[str, Any]:
    max_len = max(int(s["length"]) for s in samples)
    bsz = len(samples)
    first_waveform = samples[0]["waveform"]
    if first_waveform.ndim == 1:
        waveforms = torch.zeros(bsz, max_len, dtype=torch.float32)
    elif first_waveform.ndim == 2:
        waveforms = torch.zeros(bsz, first_waveform.shape[0], max_len, dtype=torch.float32)
    else:
        raise RuntimeError(f"Unexpected waveform dim: {first_waveform.ndim}")
    padding_mask = torch.ones(bsz, max_len, dtype=torch.bool)
    labels = torch.empty(bsz, dtype=torch.long)
    sample_ids: list[str] = []
    for i, sample in enumerate(samples):
        length = int(sample["length"])
        if sample["waveform"].ndim == 1:
            waveforms[i, :length] = sample["waveform"]
        else:
            waveforms[i, :, :length] = sample["waveform"]
        padding_mask[i, :length] = False
        labels[i] = sample["label"]
        sample_ids.append(str(sample["sample_id"]))
    return {
        "waveform": waveforms,
        "padding_mask": padding_mask,
        "labels": labels,
        "sample_ids": sample_ids,
    }


class BEATsEventClassifier(nn.Module):
    def __init__(
        self,
        checkpoint_path: str,
        num_classes: int,
        dropout: float = 0.1,
        channel_mode: str = "w",
    ) -> None:
        super().__init__()
        self.channel_mode = channel_mode
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        cfg = BEATsConfig(checkpoint["cfg"])
        self.beats = BEATs(cfg)
        missing, unexpected = self.beats.load_state_dict(checkpoint["model"], strict=False)
        if missing:
            log(f"[BEATsCls] missing keys while loading BEATs: {len(missing)}")
        if unexpected:
            log(f"[BEATsCls] unexpected keys while loading BEATs: {len(unexpected)}")
        self.beats.predictor = None
        self.foa_fusion = None
        if channel_mode == "foa4_fusion":
            self.foa_fusion = nn.Sequential(
                nn.Conv2d(4, 1, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(1),
                nn.GELU(),
            )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(cfg.encoder_embed_dim, num_classes)

    def _encode_normalized_fbank(
        self,
        fbank: torch.Tensor,
        padding_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if padding_mask is not None:
            padding_mask = self.beats.forward_padding_mask(fbank, padding_mask)

        features = self.beats.patch_embedding(fbank.unsqueeze(1))
        features = features.reshape(features.shape[0], features.shape[1], -1)
        features = features.transpose(1, 2)
        features = self.beats.layer_norm(features)

        if padding_mask is not None:
            padding_mask = self.beats.forward_padding_mask(features, padding_mask)

        if self.beats.post_extract_proj is not None:
            features = self.beats.post_extract_proj(features)

        x = self.beats.dropout_input(features)
        x, _ = self.beats.encoder(x, padding_mask=padding_mask)
        return x, padding_mask

    def forward(self, waveform: torch.Tensor, padding_mask: torch.Tensor | None) -> torch.Tensor:
        if waveform.ndim == 3:
            if self.foa_fusion is None:
                raise RuntimeError("Received 4-channel input but foa_fusion is disabled")
            batch_size, num_channels, num_samples = waveform.shape
            flat = waveform.reshape(batch_size * num_channels, num_samples)
            fbank = self.beats.preprocess(flat)
            fbank = fbank.reshape(batch_size, num_channels, fbank.shape[1], fbank.shape[2])
            fused_fbank = self.foa_fusion(fbank).squeeze(1)
            features, feature_padding_mask = self._encode_normalized_fbank(
                fused_fbank,
                padding_mask=padding_mask,
            )
        else:
            features, feature_padding_mask = self.beats.extract_features(
                waveform,
                padding_mask=padding_mask,
            )
        if feature_padding_mask is not None:
            valid = ~feature_padding_mask
            denom = valid.sum(dim=1).clamp_min(1).unsqueeze(-1)
            pooled = (features * valid.unsqueeze(-1).to(features.dtype)).sum(dim=1) / denom
        else:
            pooled = features.mean(dim=1)
        return self.classifier(self.dropout(pooled))


def set_trainable(
    model: BEATsEventClassifier,
    unfreeze_top_layers: int,
    unfreeze_all_beats: bool = False,
) -> None:
    for param in model.parameters():
        param.requires_grad = False
    for param in model.classifier.parameters():
        param.requires_grad = True
    if model.foa_fusion is not None:
        for param in model.foa_fusion.parameters():
            param.requires_grad = True
    if unfreeze_all_beats:
        for param in model.beats.parameters():
            param.requires_grad = True
        return
    if unfreeze_top_layers <= 0:
        return
    layers = getattr(model.beats.encoder, "layers", None)
    if layers is None:
        raise RuntimeError("Cannot locate BEATs encoder layers")
    for layer in list(layers)[-unfreeze_top_layers:]:
        for param in layer.parameters():
            param.requires_grad = True
    for name in ("layer_norm",):
        module = getattr(model.beats.encoder, name, None)
        if module is not None:
            for param in module.parameters():
                param.requires_grad = True


def move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        "waveform": batch["waveform"].to(device, non_blocking=True),
        "padding_mask": batch["padding_mask"].to(device, non_blocking=True),
        "labels": batch["labels"].to(device, non_blocking=True),
        "sample_ids": batch["sample_ids"],
    }


@torch.no_grad()
def reduce_metrics(metrics: dict[str, float]) -> dict[str, float]:
    if not is_dist():
        return metrics
    keys = sorted(metrics.keys())
    values = torch.tensor([metrics[k] for k in keys], dtype=torch.float64, device="cuda")
    dist.all_reduce(values, op=dist.ReduceOp.SUM)
    return {k: float(v.item()) for k, v in zip(keys, values)}


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    desc: str,
    show_progress: bool,
) -> dict[str, float]:
    train = optimizer is not None
    model.train(train)
    local = {"loss_sum": 0.0, "correct": 0.0, "count": 0.0}
    iterator = loader
    if show_progress and tqdm is not None:
        iterator = tqdm(loader, desc=desc, disable=not is_main())
    for batch in iterator:
        batch = move_batch(batch, device)
        with torch.set_grad_enabled(train):
            logits = model(batch["waveform"], batch["padding_mask"])
            loss = F.cross_entropy(logits, batch["labels"])
        if train:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                max_norm=5.0,
            )
            optimizer.step()
        pred = logits.argmax(dim=-1)
        correct = (pred == batch["labels"]).sum().item()
        count = batch["labels"].numel()
        local["loss_sum"] += float(loss.item()) * count
        local["correct"] += float(correct)
        local["count"] += float(count)
        if show_progress and tqdm is not None and is_main():
            iterator.set_postfix(loss=float(loss.item()), acc=correct / max(count, 1))
    reduced = reduce_metrics(local)
    return {
        "loss_cls": reduced["loss_sum"] / max(reduced["count"], 1.0),
        "class_acc": reduced["correct"] / max(reduced["count"], 1.0),
        "count": reduced["count"],
    }


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_acc: float,
    args: argparse.Namespace,
) -> None:
    raw_model = model.module if isinstance(model, DistributedDataParallel) else model
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": raw_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "best_acc": best_acc,
            "args": vars(args),
        },
        path,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-manifest", action="append", default=[DEFAULT_OV1_MANIFEST])
    parser.add_argument("--val-manifest", action="append", default=[DEFAULT_OV1_MANIFEST])
    parser.add_argument("--vocab", default=DEFAULT_VOCAB)
    parser.add_argument("--beats-checkpoint", default=DEFAULT_BEATS_CKPT)
    parser.add_argument("--output-dir", default="checkpoints/beats_ov1_event_cls_baseline")
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--val-split", default="valid")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--num-epochs", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--unfreeze-top-layers", type=int, default=0)
    parser.add_argument("--unfreeze-all-beats", action="store_true")
    parser.add_argument(
        "--channel-mode",
        default="w",
        choices=("w", "y", "z", "x", "mean4", "sum4", "foa4_fusion"),
        help=(
            "Input mode. Files are stored as [W,Y,Z,X]. foa4_fusion uses "
            "[W,X,Y,Z] per-channel fbank plus Conv3x3(4,1) before BEATs patching."
        ),
    )
    parser.add_argument("--max-duration", type=float, default=20.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", default="")
    parser.add_argument("--resume-model-only", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument("--ddp-find-unused-parameters", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    distributed, local_rank = init_distributed()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    num_classes = infer_num_classes(args.vocab)
    if is_main():
        log(f"[BEATsCls] num_classes={num_classes}")
        log(f"[BEATsCls] train_manifest={args.train_manifest}")
        log(f"[BEATsCls] val_manifest={args.val_manifest}")

    train_dataset = FOAEventDataset(
        args.train_manifest,
        args.vocab,
        split=args.train_split,
        max_duration=args.max_duration,
        channel_mode=args.channel_mode,
        seed=args.seed,
    )
    val_dataset = FOAEventDataset(
        args.val_manifest,
        args.vocab,
        split=args.val_split,
        max_duration=args.max_duration,
        channel_mode=args.channel_mode,
        seed=args.seed,
    )
    train_sampler = (
        DistributedSampler(train_dataset, shuffle=True, seed=args.seed)
        if distributed
        else None
    )
    val_sampler = (
        DistributedSampler(val_dataset, shuffle=False, seed=args.seed)
        if distributed
        else None
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate_batch,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        sampler=val_sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate_batch,
        drop_last=False,
    )

    model = BEATsEventClassifier(
        args.beats_checkpoint,
        num_classes=num_classes,
        channel_mode=args.channel_mode,
    )
    set_trainable(model, args.unfreeze_top_layers, args.unfreeze_all_beats)
    model.to(device)
    if distributed:
        model = DistributedDataParallel(
            model,
            device_ids=[local_rank],
            find_unused_parameters=args.ddp_find_unused_parameters,
        )
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    log(f"[BEATsCls] trainable={trainable} total={total}")

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    start_epoch = 0
    best_acc = -math.inf
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        raw_model = model.module if isinstance(model, DistributedDataParallel) else model
        raw_model.load_state_dict(ckpt["model"], strict=True)
        if not args.resume_model_only:
            optimizer.load_state_dict(ckpt["optimizer"])
            start_epoch = int(ckpt["epoch"]) + 1
            best_acc = float(ckpt.get("best_acc", best_acc))
        log(
            f"[BEATsCls] resumed from {args.resume}, "
            f"model_only={args.resume_model_only}, start_epoch={start_epoch}"
        )

    out_dir = Path(args.output_dir)
    show_progress = not args.no_progress
    for epoch in range(start_epoch, args.num_epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        log(f"[Epoch {epoch}] start")
        train_metrics = run_epoch(
            model, train_loader, optimizer, device, f"Train {epoch}", show_progress
        )
        val_metrics = run_epoch(
            model, val_loader, None, device, f"Valid {epoch}", show_progress
        )
        log(f"[Epoch {epoch}] train: {train_metrics}")
        log(f"[Epoch {epoch}] val: {val_metrics}")
        if is_main():
            save_checkpoint(out_dir / "last.pt", model, optimizer, epoch, best_acc, args)
            save_checkpoint(out_dir / f"epoch_{epoch:04d}.pt", model, optimizer, epoch, best_acc, args)
            if val_metrics["class_acc"] > best_acc:
                best_acc = val_metrics["class_acc"]
                save_checkpoint(out_dir / "best.pt", model, optimizer, epoch, best_acc, args)
                log(f"[BEATsCls] new best class_acc={best_acc:.4f}")
    if is_dist():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
