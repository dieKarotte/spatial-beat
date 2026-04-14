"""Dataset skeleton for the simplified Spatial-BEATs training pipeline.

This file defines the data interfaces, vocabulary contracts, and batch tensor
shapes for Spatial-BEATs. The actual data loading logic is intentionally left
unimplemented so the I/O structure can be reviewed first.
"""

from dataclasses import dataclass, field
import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch
from torch import Tensor
from torch.utils.data import Dataset
from tqdm.auto import tqdm


@dataclass
class SourceVocabularyConfig:
    """Source vocabulary settings for auxiliary class supervision.

    Default values follow the local FSD50K-derived source vocabulary selected
    for this project.
    """

    vocab_path: str = (
        "/apdcephfs_cq12/share_302080740/user/schmittzhu/data/fsd50k/"
        "FSD50K.ground_truth/final_vocabulary.csv"
    )
    label_id_field: str = "label_id"
    label_name_field: str = "final_label"
    num_classes: int = 65


@dataclass
class QwenLikeMelConfig:
    """Low-level mel parameter contract aligned with Qwen-2.5-Omni.

    Only the front-end acoustic parameters are aligned:
        - sample_rate = 16000
        - num_mel_bins = 128
        - n_fft = 400
        - win_length = 400
        - hop_length = 160
        - dither = 0.0

    The downstream encoder architecture remains Spatial-BEATs, not Qwen.
    """

    sample_rate: int = 16000
    num_mel_bins: int = 128
    n_fft: int = 400
    win_length: int = 400
    hop_length: int = 160
    dither: float = 0.0
    waveform_scale: float = float(2**15)
    fbank_mean: float = 15.41663
    fbank_std: float = 6.55582
    normalize_logmel: bool = True


@dataclass
class SpatialDatasetConfig:
    """Configuration for dataset loading and collation."""

    source_vocab: SourceVocabularyConfig = field(default_factory=SourceVocabularyConfig)
    mel_config: QwenLikeMelConfig = field(default_factory=QwenLikeMelConfig)
    target_token_rate: float = 2.5
    max_sources: int = 4
    padding_side: str = "right"
    padding_value: float = 0.0
    max_clip_duration_seconds: Optional[float] = None
    crop_mode: str = "none"
    allowed_splits: Optional[tuple[str, ...]] = None
    show_progress: bool = True


@dataclass
class SourceEvent:
    """One source-level annotation inside a clip.

    Attributes:
        class_index:
            Integer class index in the final_vocabulary.csv space.
        class_label:
            Human-readable label name from final_vocabulary.csv.
        azimuth_deg:
            Source azimuth in degrees.
        elevation_deg:
            Source elevation in degrees.
        distance:
            Continuous source distance.
        start_time_seconds:
            Weak start time for the source inside the clip.
        end_time_seconds:
            Weak end time for the source inside the clip.
    """

    class_index: int
    class_label: str
    azimuth_deg: float
    elevation_deg: float
    distance: float
    start_time_seconds: float
    end_time_seconds: float


@dataclass
class SpatialSample:
    """One training sample before collation.

    Attributes:
        sample_id:
            Stable identifier for debugging and loss analysis.
        waveform:
            [4, T] FOA waveform ordered as W / X / Y / Z.
        clip_duration_seconds:
            Scalar duration of the valid clip before any batch padding.
        sources:
            Variable-length list of source-level annotations.
    """

    sample_id: str
    waveform: Tensor
    clip_duration_seconds: float
    sources: List[SourceEvent]


@dataclass
class SpatialBatch:
    """Collated batch contract used by Spatial-BEATs.

    Tensor fields:
        waveform:
            [B, 4, T_max_wave] FOA waveform padded across the batch.
        waveform_padding_mask:
            [B, T_max_wave] boolean mask where True marks padded waveform samples.
        clip_duration_seconds:
            [B] valid clip durations in seconds.
        target_num_steps:
            [B] valid temporal token counts after resampling:
                T_s_i = round(duration_i * target_token_rate)
        source_class_indices:
            [B, N_gt_max] class indices in the final_vocabulary.csv space.
        source_azimuth_deg:
            [B, N_gt_max] source azimuth targets.
        source_elevation_deg:
            [B, N_gt_max] source elevation targets.
        source_distance:
            [B, N_gt_max] continuous distance targets.
        source_start_time_seconds:
            [B, N_gt_max] weak start times.
        source_end_time_seconds:
            [B, N_gt_max] weak end times.
        source_valid_mask:
            [B, N_gt_max] boolean mask where True marks real sources.

    Non-tensor fields:
        sample_ids:
            List[str] of length B.
        source_class_labels:
            Optional nested label names aligned with source_class_indices.
    """

    waveform: Tensor
    waveform_padding_mask: Optional[Tensor]
    clip_duration_seconds: Tensor
    target_num_steps: Tensor
    source_class_indices: Tensor
    source_azimuth_deg: Tensor
    source_elevation_deg: Tensor
    source_distance: Tensor
    source_start_time_seconds: Tensor
    source_end_time_seconds: Tensor
    source_valid_mask: Tensor
    sample_ids: List[str]
    source_class_labels: Optional[List[List[str]]]


def load_source_vocabulary(
    config: SourceVocabularyConfig,
    show_progress: bool = True,
) -> Dict[str, Any]:
    """Load the source vocabulary metadata from final_vocabulary.csv.

    Expected CSV fields:
        - label_id
        - final_label

    Returns:
        Dict[str, Any]:
            A structured vocabulary object. Suggested keys:
                - index_to_label
                - label_to_index
                - label_id_to_index
                - raw_rows
    """
    rows: List[Dict[str, Any]] = []
    vocab_path = Path(config.vocab_path)
    with open(vocab_path, "r", encoding="utf-8") as handle:
        total_rows = max(sum(1 for _ in handle) - 1, 0)
    with open(vocab_path, "r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in tqdm(
            reader,
            total=total_rows,
            desc=f"Load vocabulary {vocab_path.name}",
            leave=False,
            disable=not show_progress,
        ):
            rows.append(row)

    rows = sorted(rows, key=lambda row: int(row[config.label_id_field]))
    index_to_label: List[str] = []
    label_to_index: Dict[str, int] = {}
    label_id_to_index: Dict[int, int] = {}

    for index, row in enumerate(rows):
        label_name = str(row[config.label_name_field])
        label_id = int(row[config.label_id_field])
        index_to_label.append(label_name)
        label_to_index[label_name] = index
        label_id_to_index[label_id] = index

    if config.num_classes != len(index_to_label):
        raise ValueError(
            f"Configured source_num_classes={config.num_classes}, "
            f"but vocabulary contains {len(index_to_label)} rows."
        )

    return {
        "index_to_label": index_to_label,
        "label_to_index": label_to_index,
        "label_id_to_index": label_id_to_index,
        "raw_rows": rows,
    }


def compute_target_num_steps(
    clip_duration_seconds: Tensor,
    target_token_rate: float,
) -> Tensor:
    """Convert clip durations into valid temporal token counts.

    Args:
        clip_duration_seconds:
            [B] clip durations in seconds.
        target_token_rate:
            Final spatial token rate, e.g. 2.5 Hz.

    Returns:
        Tensor:
            [B] valid number of temporal steps for each sample:
                T_s_i = round(duration_i * target_token_rate)
    """
    target_num_steps = torch.round(clip_duration_seconds * target_token_rate).long()
    return torch.clamp(target_num_steps, min=1)


def _load_manifest_entries(
    manifest_path: Path,
    show_progress: bool = True,
) -> List[Dict[str, Any]]:
    suffix = manifest_path.suffix.lower()
    if suffix == ".jsonl":
        entries = []
        with open(manifest_path, "r", encoding="utf-8") as handle:
            total_lines = sum(1 for _ in handle)
        with open(manifest_path, "r", encoding="utf-8") as handle:
            for line in tqdm(
                handle,
                total=total_lines,
                desc=f"Load manifest {manifest_path.name}",
                leave=False,
                disable=not show_progress,
            ):
                line = line.strip()
                if not line:
                    continue
                entries.append(json.loads(line))
        return entries
    if suffix == ".json":
        with open(manifest_path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        if isinstance(data, dict) and "data" in data:
            data = data["data"]
        if not isinstance(data, list):
            raise ValueError("JSON manifest must be a list or a dict with a 'data' list.")
        return list(
            tqdm(
                data,
                total=len(data),
                desc=f"Load manifest {manifest_path.name}",
                leave=False,
                disable=not show_progress,
            )
        )
    raise ValueError(f"Unsupported manifest format: {manifest_path}")


def _load_audio_file(path: str, expected_sample_rate: int) -> Tensor:
    try:
        import soundfile as sf  # type: ignore

        waveform, sample_rate = sf.read(path, always_2d=True)
        waveform = torch.from_numpy(waveform.T).float()
    except Exception:
        try:
            from scipy.io import wavfile  # type: ignore

            sample_rate, waveform_np = wavfile.read(path)
            if waveform_np.ndim == 1:
                waveform_np = waveform_np[:, None]
            if not str(waveform_np.dtype).startswith("float"):
                max_val = max(float(torch.iinfo(torch.from_numpy(waveform_np).dtype).max), 1.0)
                waveform = torch.from_numpy(waveform_np.astype("float32")) / max_val
            else:
                waveform = torch.from_numpy(waveform_np.astype("float32"))
            waveform = waveform.transpose(0, 1)
        except Exception as exc:
            try:
                import wave

                with wave.open(path, "rb") as handle:
                    sample_rate = handle.getframerate()
                    num_channels = handle.getnchannels()
                    sample_width = handle.getsampwidth()
                    num_frames = handle.getnframes()
                    raw_bytes = handle.readframes(num_frames)

                if sample_width == 2:
                    dtype = torch.int16
                    max_val = float(torch.iinfo(dtype).max)
                elif sample_width == 4:
                    dtype = torch.int32
                    max_val = float(torch.iinfo(dtype).max)
                else:
                    raise RuntimeError(f"Unsupported PCM sample width: {sample_width} bytes")

                waveform = torch.frombuffer(raw_bytes, dtype=dtype).reshape(num_frames, num_channels)
                waveform = waveform.float().transpose(0, 1) / max_val
            except Exception as wave_exc:
                raise RuntimeError(
                    f"Failed to load audio file '{path}'. Install soundfile/scipy or provide PCM wav."
                ) from wave_exc

    if int(sample_rate) != int(expected_sample_rate):
        raise ValueError(
            f"Expected sample_rate={expected_sample_rate}, but got {sample_rate} for {path}"
        )
    if waveform.ndim != 2:
        raise ValueError(f"Expected audio with shape [C, T], got {tuple(waveform.shape)}")
    if waveform.size(0) != 4 and waveform.size(1) == 4:
        waveform = waveform.transpose(0, 1)
    if waveform.size(0) != 4:
        raise ValueError(f"Expected FOA waveform with 4 channels, got {tuple(waveform.shape)}")
    return waveform.contiguous()


def _resolve_class_index(
    source_entry: Dict[str, Any],
    vocabulary: Dict[str, Any],
) -> int:
    if "class_index" in source_entry:
        return int(source_entry["class_index"])
    if "label_index" in source_entry:
        return int(source_entry["label_index"])
    if "source_label_index" in source_entry:
        return int(source_entry["source_label_index"])
    if "label_id" in source_entry:
        return int(vocabulary["label_id_to_index"][int(source_entry["label_id"])])
    if "class_id" in source_entry:
        return int(vocabulary["label_id_to_index"][int(source_entry["class_id"])])
    for key in (
        "class_label",
        "final_label",
        "label",
        "source_label",
        "mono_target_label",
        "mono_primary_label",
    ):
        if key in source_entry:
            return int(vocabulary["label_to_index"][str(source_entry[key])])
    raise KeyError("Unable to resolve source class index from source entry.")


def _resolve_class_label(
    source_entry: Dict[str, Any],
    vocabulary: Dict[str, Any],
    class_index: int,
) -> str:
    for key in (
        "class_label",
        "final_label",
        "label",
        "source_label",
        "mono_target_label",
        "mono_primary_label",
    ):
        if key in source_entry:
            return str(source_entry[key])
    return str(vocabulary["index_to_label"][class_index])


def _maybe_get_float(source_entry: Dict[str, Any], keys: Sequence[str]) -> Optional[float]:
    for key in keys:
        if key in source_entry:
            value = source_entry[key]
            if value is None:
                continue
            if isinstance(value, str) and not value.strip():
                continue
            try:
                return float(value)
            except (TypeError, ValueError):
                continue
    return None


def _get_float(source_entry: Dict[str, Any], keys: Sequence[str], default: Optional[float] = None) -> float:
    value = _maybe_get_float(source_entry, keys)
    if value is not None:
        return value
    if default is not None:
        return float(default)
    raise KeyError(f"Missing required keys {keys} in source entry.")


def _resolve_distance_m(source_entry: Dict[str, Any], default: float = 1.0) -> float:
    value = _maybe_get_float(source_entry, ("distance", "distance_m"))
    if value is not None:
        return value

    value = _maybe_get_float(
        source_entry,
        ("distance_cm", "rir_distance_cm", "horizontal_distance_cm", "rir_horizontal_distance_cm"),
    )
    if value is not None:
        return value / 100.0

    listener_position = source_entry.get("listener_position_cm", source_entry.get("rir_listener_position_cm"))
    source_position = source_entry.get("source_position_cm", source_entry.get("rir_source_position_cm"))
    if (
        isinstance(listener_position, list | tuple)
        and isinstance(source_position, list | tuple)
        and len(listener_position) >= 3
        and len(source_position) >= 3
    ):
        try:
            return math.sqrt(
                sum(
                    (float(source_position[idx]) - float(listener_position[idx])) ** 2
                    for idx in range(3)
                )
            ) / 100.0
        except (TypeError, ValueError):
            pass

    return float(default)


def _merge_doa_fields(source_entry: Dict[str, Any]) -> Dict[str, Any]:
    doa = source_entry.get("doa")
    if not isinstance(doa, dict):
        return dict(source_entry)
    merged = dict(source_entry)
    if "azimuth_deg" in doa:
        merged["azimuth_deg"] = doa.get("azimuth_deg")
    if "elevation_deg" in doa:
        merged["elevation_deg"] = doa.get("elevation_deg")
    return merged


def _source_has_valid_doa(source_entry: Dict[str, Any]) -> bool:
    merged = _merge_doa_fields(source_entry)
    azimuth = _maybe_get_float(merged, ("azimuth_deg", "azimuth"))
    elevation = _maybe_get_float(merged, ("elevation_deg", "elevation"))
    return azimuth is not None and elevation is not None


def _entry_has_valid_geometry(entry: Dict[str, Any]) -> bool:
    if "sources" in entry and isinstance(entry["sources"], list):
        if not entry["sources"]:
            return False
        return all(isinstance(source_entry, dict) and _source_has_valid_doa(source_entry) for source_entry in entry["sources"])

    source_like = {
        "azimuth_deg": entry.get("rir_doa_azimuth_deg"),
        "elevation_deg": entry.get("rir_doa_elevation_deg"),
    }
    return _source_has_valid_doa(source_like)


def _build_source_event_from_top_level_entry(
    entry: Dict[str, Any],
    vocabulary: Dict[str, Any],
) -> SourceEvent:
    source_like = {
        "final_label": entry.get("mono_target_label", entry.get("mono_primary_label")),
        "azimuth_deg": entry.get("rir_doa_azimuth_deg"),
        "elevation_deg": entry.get("rir_doa_elevation_deg"),
        "distance_cm": entry.get("rir_distance_cm"),
        "horizontal_distance_cm": entry.get("rir_horizontal_distance_cm"),
        "listener_position_cm": entry.get("rir_listener_position_cm"),
        "source_position_cm": entry.get("rir_source_position_cm"),
        "start_time_seconds": 0.0,
        "end_time_seconds": entry.get("output_duration_seconds"),
    }
    class_index = _resolve_class_index(source_like, vocabulary)
    class_label = _resolve_class_label(source_like, vocabulary, class_index)
    return SourceEvent(
        class_index=class_index,
        class_label=class_label,
        azimuth_deg=_get_float(source_like, ("azimuth_deg", "azimuth")),
        elevation_deg=_get_float(source_like, ("elevation_deg", "elevation")),
        distance=_resolve_distance_m(source_like),
        start_time_seconds=float(source_like["start_time_seconds"]),
        end_time_seconds=float(source_like["end_time_seconds"]),
    )


def _build_source_event_from_nested_entry(
    source_entry: Dict[str, Any],
    vocabulary: Dict[str, Any],
    clip_duration_seconds: float,
) -> SourceEvent:
    class_index = _resolve_class_index(source_entry, vocabulary)
    class_label = _resolve_class_label(source_entry, vocabulary, class_index)

    active_time = source_entry.get("active_time")
    full_time = source_entry.get("full_time")
    if active_time is not None:
        start_time_seconds, end_time_seconds = float(active_time[0]), float(active_time[1])
    elif full_time is not None:
        start_time_seconds, end_time_seconds = float(full_time[0]), float(full_time[1])
    else:
        start_time_seconds, end_time_seconds = 0.0, float(clip_duration_seconds)

    doa = source_entry.get("doa", {})
    azimuth_deg = _get_float(
        {**source_entry, **({"azimuth_deg": doa.get("azimuth_deg")} if "azimuth_deg" in doa else {})},
        ("azimuth_deg", "azimuth"),
    )
    elevation_deg = _get_float(
        {**source_entry, **({"elevation_deg": doa.get("elevation_deg")} if "elevation_deg" in doa else {})},
        ("elevation_deg", "elevation"),
    )

    return SourceEvent(
        class_index=class_index,
        class_label=class_label,
        azimuth_deg=azimuth_deg,
        elevation_deg=elevation_deg,
        distance=_resolve_distance_m(source_entry),
        start_time_seconds=start_time_seconds,
        end_time_seconds=end_time_seconds,
    )


def _maybe_crop_sample(
    waveform: Tensor,
    clip_duration_seconds: float,
    sources: List[SourceEvent],
    sample_rate: int,
    max_clip_duration_seconds: Optional[float],
    crop_mode: str,
) -> tuple[Tensor, float, List[SourceEvent]]:
    if max_clip_duration_seconds is None or clip_duration_seconds <= max_clip_duration_seconds:
        return waveform, clip_duration_seconds, sources

    crop_num_samples = int(round(max_clip_duration_seconds * sample_rate))
    total_num_samples = waveform.size(-1)
    if crop_num_samples >= total_num_samples:
        return waveform, clip_duration_seconds, sources

    if crop_mode == "random":
        start_sample = int(torch.randint(0, total_num_samples - crop_num_samples + 1, (1,)).item())
    elif crop_mode == "start":
        start_sample = 0
    elif crop_mode == "center":
        start_sample = max((total_num_samples - crop_num_samples) // 2, 0)
    elif crop_mode == "none":
        return waveform, clip_duration_seconds, sources
    else:
        raise ValueError(f"Unsupported crop_mode: {crop_mode}")

    end_sample = start_sample + crop_num_samples
    crop_start_seconds = start_sample / float(sample_rate)
    crop_end_seconds = end_sample / float(sample_rate)
    cropped_waveform = waveform[:, start_sample:end_sample]

    cropped_sources: List[SourceEvent] = []
    for source in sources:
        new_start = max(source.start_time_seconds, crop_start_seconds)
        new_end = min(source.end_time_seconds, crop_end_seconds)
        if new_end <= new_start:
            continue
        cropped_sources.append(
            SourceEvent(
                class_index=source.class_index,
                class_label=source.class_label,
                azimuth_deg=source.azimuth_deg,
                elevation_deg=source.elevation_deg,
                distance=source.distance,
                start_time_seconds=new_start - crop_start_seconds,
                end_time_seconds=new_end - crop_start_seconds,
            )
        )

    return cropped_waveform, max_clip_duration_seconds, cropped_sources


class SpatialDataset(Dataset):
    """Base dataset interface for Spatial-BEATs.

    A concrete implementation is expected to read manifest-style metadata and
    return SpatialSample objects with FOA waveform plus source-level labels.
    """

    def __init__(
        self,
        manifest_path: str,
        config: SpatialDatasetConfig,
    ) -> None:
        super().__init__()
        self.manifest_path = Path(manifest_path)
        self.config = config
        if self.config.show_progress:
            tqdm.write(f"[SpatialDataset] Initialize from {self.manifest_path}")
        self.vocabulary = load_source_vocabulary(
            config.source_vocab,
            show_progress=self.config.show_progress,
        )
        entries = _load_manifest_entries(
            self.manifest_path,
            show_progress=self.config.show_progress,
        )
        if config.allowed_splits is not None:
            allowed = set(config.allowed_splits)
            entries = [
                entry
                for entry in tqdm(
                    entries,
                    total=len(entries),
                    desc=f"Filter splits {self.manifest_path.name}",
                    leave=False,
                    disable=not self.config.show_progress,
                )
                if entry.get("split") in allowed
            ]
        valid_entries = []
        dropped_invalid_geometry = 0
        for entry in tqdm(
            entries,
            total=len(entries),
            desc=f"Validate geometry {self.manifest_path.name}",
            leave=False,
            disable=not self.config.show_progress,
        ):
            if _entry_has_valid_geometry(entry):
                valid_entries.append(entry)
            else:
                dropped_invalid_geometry += 1
        entries = valid_entries
        self.entries = entries
        if self.config.show_progress:
            tqdm.write(
                f"[SpatialDataset] {self.manifest_path.name}: "
                f"{len(self.entries)} entries after split/geometry filtering"
            )
            if dropped_invalid_geometry:
                tqdm.write(
                    f"[SpatialDataset] {self.manifest_path.name}: "
                    f"dropped {dropped_invalid_geometry} entries with missing DOA geometry"
                )

    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        return len(self.entries)

    def __getitem__(self, index: int) -> SpatialSample:
        """Load one FOA clip and its source-level annotations.

        Returns:
            SpatialSample:
                The uncollated sample object described above.
        """
        entry = self.entries[index]
        waveform_path = (
            entry.get("output_foa_path")
            or entry.get("waveform_path")
            or entry.get("audio_path")
            or entry.get("foa_path")
        )
        if waveform_path is None:
            raise KeyError(
                "Manifest entry must contain output_foa_path/waveform_path/audio_path/foa_path."
            )
        waveform = _load_audio_file(str(waveform_path), self.config.mel_config.sample_rate)

        clip_duration_seconds = entry.get("clip_duration_seconds")
        if clip_duration_seconds is None:
            clip_duration_seconds = entry.get("output_duration_seconds")
        if clip_duration_seconds is None:
            clip_duration_seconds = entry.get("duration")
        if clip_duration_seconds is None:
            clip_duration_seconds = float(waveform.size(-1)) / float(self.config.mel_config.sample_rate)

        sources: List[SourceEvent] = []
        if "sources" in entry and isinstance(entry["sources"], list):
            for source_entry in entry["sources"]:
                sources.append(
                    _build_source_event_from_nested_entry(
                        source_entry=source_entry,
                        vocabulary=self.vocabulary,
                        clip_duration_seconds=float(clip_duration_seconds),
                    )
                )
        else:
            sources.append(
                _build_source_event_from_top_level_entry(
                    entry=entry,
                    vocabulary=self.vocabulary,
                )
            )

        waveform, clip_duration_seconds, sources = _maybe_crop_sample(
            waveform=waveform,
            clip_duration_seconds=float(clip_duration_seconds),
            sources=sources,
            sample_rate=self.config.mel_config.sample_rate,
            max_clip_duration_seconds=self.config.max_clip_duration_seconds,
            crop_mode=self.config.crop_mode,
        )

        sample_id = str(entry.get("scene_id", entry.get("pair_id", entry.get("sample_id", entry.get("id", index)))))
        return SpatialSample(
            sample_id=sample_id,
            waveform=waveform,
            clip_duration_seconds=float(clip_duration_seconds),
            sources=sources,
        )


def collate_spatial_batch(
    samples: Sequence[SpatialSample],
    config: SpatialDatasetConfig,
) -> SpatialBatch:
    """Collate variable-length SpatialSample objects into a padded batch.

    Responsibilities:
        - Pad raw FOA waveforms to T_max_wave
        - Build waveform_padding_mask
        - Pad source annotations to N_gt_max
        - Compute target_num_steps = round(duration_i * target_token_rate)
        - Keep sample_ids and optional class label strings for debugging

    Args:
        samples:
            Sequence of SpatialSample objects.
        config:
            Dataset configuration with vocabulary and token-rate settings.

    Returns:
        SpatialBatch:
            Batch object consumed by the model, dataset utilities, and loss code.
    """
    if len(samples) == 0:
        raise ValueError("collate_spatial_batch received an empty sample list.")

    batch_size = len(samples)
    max_wave_len = max(sample.waveform.size(-1) for sample in samples)
    waveform = torch.full(
        (batch_size, 4, max_wave_len),
        fill_value=float(config.padding_value),
        dtype=torch.float32,
    )
    waveform_padding_mask = torch.ones(batch_size, max_wave_len, dtype=torch.bool)

    clip_duration_seconds = torch.tensor(
        [sample.clip_duration_seconds for sample in samples],
        dtype=torch.float32,
    )
    target_num_steps = compute_target_num_steps(
        clip_duration_seconds=clip_duration_seconds,
        target_token_rate=config.target_token_rate,
    )

    max_num_sources = max(max(len(sample.sources), 1) for sample in samples)
    source_class_indices = torch.zeros(batch_size, max_num_sources, dtype=torch.long)
    source_azimuth_deg = torch.zeros(batch_size, max_num_sources, dtype=torch.float32)
    source_elevation_deg = torch.zeros(batch_size, max_num_sources, dtype=torch.float32)
    source_distance = torch.zeros(batch_size, max_num_sources, dtype=torch.float32)
    source_start_time_seconds = torch.zeros(batch_size, max_num_sources, dtype=torch.float32)
    source_end_time_seconds = torch.zeros(batch_size, max_num_sources, dtype=torch.float32)
    source_valid_mask = torch.zeros(batch_size, max_num_sources, dtype=torch.bool)

    sample_ids: List[str] = []
    source_class_labels: List[List[str]] = []

    for batch_index, sample in enumerate(samples):
        length = sample.waveform.size(-1)
        waveform[batch_index, :, :length] = sample.waveform
        waveform_padding_mask[batch_index, :length] = False
        sample_ids.append(sample.sample_id)

        label_names: List[str] = []
        for source_index, source in enumerate(sample.sources):
            source_class_indices[batch_index, source_index] = int(source.class_index)
            source_azimuth_deg[batch_index, source_index] = float(source.azimuth_deg)
            source_elevation_deg[batch_index, source_index] = float(source.elevation_deg)
            source_distance[batch_index, source_index] = float(source.distance)
            source_start_time_seconds[batch_index, source_index] = float(source.start_time_seconds)
            source_end_time_seconds[batch_index, source_index] = float(source.end_time_seconds)
            source_valid_mask[batch_index, source_index] = True
            label_names.append(source.class_label)
        source_class_labels.append(label_names)

    return SpatialBatch(
        waveform=waveform,
        waveform_padding_mask=waveform_padding_mask,
        clip_duration_seconds=clip_duration_seconds,
        target_num_steps=target_num_steps,
        source_class_indices=source_class_indices,
        source_azimuth_deg=source_azimuth_deg,
        source_elevation_deg=source_elevation_deg,
        source_distance=source_distance,
        source_start_time_seconds=source_start_time_seconds,
        source_end_time_seconds=source_end_time_seconds,
        source_valid_mask=source_valid_mask,
        sample_ids=sample_ids,
        source_class_labels=source_class_labels,
    )
