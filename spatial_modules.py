"""Building blocks for the simplified Spatial-BEATs architecture.

This file only defines module interfaces and shape contracts.
Implementation details are intentionally left as TODOs so the shape flow
can be reviewed before adding the actual logic.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn


@dataclass
class SpatialPredictionOutput:
    """Structured outputs from the fixed-slot supervision heads.

    Attributes:
        pred_activity:
            [B, T_s_max, K] weak activity / objectness logits for each time step
            and fixed source slot.
        pred_azi_logits:
            [B, T_s_max, K, num_azi_bins] azimuth classification logits.
        pred_ele_logits:
            [B, T_s_max, K, num_ele_bins] elevation classification logits.
        pred_dist:
            [B, T_s_max, K, 1] continuous distance regression output.
        pred_class_logits:
            [B, T_s_max, K, num_classes] auxiliary source class logits.
    """

    pred_activity: Tensor
    pred_azi_logits: Tensor
    pred_ele_logits: Tensor
    pred_dist: Tensor
    pred_class_logits: Tensor


@dataclass
class MonoTaskPredictionOutput:
    """Structured outputs from the single-source Spatial-AST-style heads.

    Attributes:
        pred_class_logits:
            [B, num_classes] clip/source-level class logits read from the
            dedicated class task token.
        pred_direction:
            [B, 3] normalized 3D direction vectors predicted from the spatial
            task token in Cartesian coordinates [x, y, z].
        pred_distance:
            [B, 1] continuous source distance prediction in meters.
    """

    pred_class_logits: Tensor
    pred_direction: Tensor
    pred_distance: Tensor


@dataclass
class PreTrunkASTPredictionOutput:
    """Structured outputs from Spatial-AST-style pre-trunk task tokens.

    Attributes:
        pred_class_logits:
            [B, num_classes] class logits from the class task token.
        pred_distance_logits:
            [B, num_distance_bins] distance classification logits.
        pred_azi_logits:
            [B, num_azi_bins] azimuth classification logits.
        pred_ele_logits:
            [B, num_ele_bins] elevation classification logits.
    """

    pred_class_logits: Tensor
    pred_distance_logits: Tensor
    pred_azi_logits: Tensor
    pred_ele_logits: Tensor


class SpatialBEATsPreprocessor(nn.Module):
    """Convert FOA waveform into multi-channel spatial feature maps.

    The default mel front-end settings are intentionally aligned with the
    Qwen-2.5-Omni audio tower / Whisper-style feature extractor at the low-level
    acoustic parameter level:
        - sample_rate = 16000
        - num_mel_bins = 128
        - n_fft = 400
        - win_length = 400
        - hop_length = 160
        - dither = 0.0

    Only the low-level mel parameters are aligned. The overall audio tower
    architecture is not copied, because Spatial-BEATs needs a FOA-specific
    front-end and a BEATs trunk.

    Expected feature channels:
        0: W_logmel
        1: X_logmel
        2: Y_logmel
        3: Z_logmel
        4: IVx
        5: IVy
        6: IVz

    Shape contract:
        Input:
            waveform: [B, 4, T]
                B: batch size
                4: FOA channels stored in DCASE-style waveform order
                   [W, Y, Z, X]. The preprocessor reorders them internally to
                   [W, X, Y, Z] before computing log-mel and intensity cues.
                T: number of waveform samples, e.g. 160000 for 10s @ 16kHz
        Output:
            foa_feat: [B, 7, T_f, num_mel_bins]
                7: feature channels listed above
                T_f: acoustic frame count before patchification
                num_mel_bins: default 128
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        num_mel_bins: int = 128,
        n_fft: int = 400,
        hop_length: int = 160,
        win_length: int = 400,
        frame_length_ms: float = 25.0,
        frame_shift_ms: float = 10.0,
        dither: float = 0.0,
        waveform_scale: float = float(2**15),
        fbank_mean: float = 15.41663,
        fbank_std: float = 6.55582,
        normalize_logmel: bool = True,
    ) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.num_mel_bins = num_mel_bins
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.frame_length_ms = frame_length_ms
        self.frame_shift_ms = frame_shift_ms
        self.dither = dither
        self.waveform_scale = float(waveform_scale)
        self.fbank_mean = float(fbank_mean)
        self.fbank_std = float(fbank_std)
        self.normalize_logmel = bool(normalize_logmel)
        self.register_buffer(
            "mel_filterbank",
            self._build_mel_filterbank(
                sample_rate=sample_rate,
                n_fft=n_fft,
                num_mel_bins=num_mel_bins,
            ),
            persistent=False,
        )
        self.register_buffer(
            "window",
            torch.hann_window(win_length),
            persistent=False,
        )

    @staticmethod
    def _reorder_dcase_wyzx_to_wxyz(waveform: Tensor) -> Tensor:
        """Convert stored DCASE FOA order [W, Y, Z, X] to internal [W, X, Y, Z].

        The simulation pipeline writes FOA as listener-local DCASE order
        [W, Y, Z, X]. The Spatial-BEATs front-end computes spatial cues in a
        canonical internal order [W, X, Y, Z], so waveform channels must be
        permuted before STFT and IV extraction.
        """
        return waveform[:, [0, 3, 1, 2], :]

    @staticmethod
    def _hz_to_mel(freq_hz: Tensor) -> Tensor:
        return 2595.0 * torch.log10(1.0 + freq_hz / 700.0)

    @staticmethod
    def _mel_to_hz(freq_mel: Tensor) -> Tensor:
        return 700.0 * (10.0 ** (freq_mel / 2595.0) - 1.0)

    def _build_mel_filterbank(
        self,
        sample_rate: int,
        n_fft: int,
        num_mel_bins: int,
    ) -> Tensor:
        num_freqs = n_fft // 2 + 1
        min_mel = self._hz_to_mel(torch.tensor(0.0))
        max_mel = self._hz_to_mel(torch.tensor(float(sample_rate) / 2.0))
        mel_points = torch.linspace(min_mel, max_mel, num_mel_bins + 2)
        hz_points = self._mel_to_hz(mel_points)
        fft_freqs = torch.linspace(0.0, float(sample_rate) / 2.0, num_freqs)

        fbanks = torch.zeros(num_freqs, num_mel_bins)
        for i in range(num_mel_bins):
            left = hz_points[i]
            center = hz_points[i + 1]
            right = hz_points[i + 2]

            up_slope = (fft_freqs - left) / (center - left + 1e-8)
            down_slope = (right - fft_freqs) / (right - center + 1e-8)
            fbanks[:, i] = torch.clamp(torch.minimum(up_slope, down_slope), min=0.0)

        return fbanks

    def _compute_channel_logmel(self, waveform: Tensor) -> Tensor:
        batch, channels, num_samples = waveform.shape
        x = waveform.reshape(batch * channels, num_samples) * self.waveform_scale
        window = self.window.to(dtype=waveform.dtype, device=waveform.device)
        stft = torch.stft(
            x,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=window,
            center=True,
            pad_mode="reflect",
            return_complex=True,
        )
        power = stft.abs().pow(2.0)
        mel_filterbank = self.mel_filterbank.to(dtype=power.dtype, device=power.device)
        mel = torch.matmul(power.transpose(1, 2), mel_filterbank).transpose(1, 2)
        logmel = torch.log(torch.clamp(mel, min=1e-10))
        if self.normalize_logmel:
            logmel = (logmel - self.fbank_mean) / (2.0 * self.fbank_std)
        logmel = logmel.reshape(batch, channels, self.num_mel_bins, -1).transpose(2, 3)
        return logmel, stft

    def _compute_intensity_features(self, stft: Tensor, batch_size: int) -> Tensor:
        stft = stft.reshape(batch_size, 4, stft.size(-2), stft.size(-1))
        w = stft[:, 0]
        xyz = stft[:, 1:]
        active_intensity = torch.real(w.unsqueeze(1) * torch.conj(xyz))
        mel_filterbank = self.mel_filterbank.to(dtype=active_intensity.dtype, device=active_intensity.device)
        iv = torch.matmul(active_intensity.transpose(-2, -1), mel_filterbank).transpose(-2, -1)
        iv = iv.transpose(2, 3)
        denom = iv.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6)
        iv = iv / denom
        return iv

    def forward(self, waveform: Tensor) -> Tensor:
        """Build FOA spatial features from waveform.

        Args:
            waveform:
                [B, 4, T] FOA waveform.

        Returns:
            Tensor:
                [B, 7, T_f, num_mel_bins] multi-channel spatial feature map.
        """
        if waveform.ndim != 3 or waveform.size(1) != 4:
            raise ValueError(
                f"Expected waveform with shape [B, 4, T], got {tuple(waveform.shape)}"
            )

        waveform = self._reorder_dcase_wyzx_to_wxyz(waveform)
        logmel, stft = self._compute_channel_logmel(waveform)
        iv = self._compute_intensity_features(stft, batch_size=waveform.size(0))

        foa_feat = torch.cat(
            [
                logmel[:, 0:1],
                logmel[:, 1:2],
                logmel[:, 2:3],
                logmel[:, 3:4],
                iv[:, 0:1],
                iv[:, 1:2],
                iv[:, 2:3],
            ],
            dim=1,
        )
        return foa_feat.contiguous()


class SpatialDeltaPatchAdapter(nn.Module):
    """Build additive patch-token deltas from the full 7-channel FOA feature map.

    This module replaces the previous early 7ch -> 1ch fusion bottleneck.
    The pretrained BEATs patch path now stays:

        W_logmel -> original pretrained single-channel patch embedding

    while the spatial branch produces a residual token update:

        7ch FOA feature map -> spatial adapter -> delta patch tokens

    The two are summed before entering the BEATs trunk:

        patch_tokens = patch_tokens_from_W + delta_patch_tokens

    Shape contract:
        Input:
            foa_feat: [B, 7, T_f, F]
        Output:
            delta_patch_tokens: [B, N_p, embed_dim]
            grid_size: (T_p, F_p)
    """

    def __init__(
        self,
        in_channels: int = 7,
        hidden_channels: int = 32,
        embed_dim: int = 512,
        patch_size: Tuple[int, int] = (16, 16),
        residual_scale_init: float = 0.1,
        out_proj_scale_init: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.residual_scale_init = residual_scale_init
        self.out_proj_scale_init = out_proj_scale_init
        self.pre_mix = nn.Conv2d(in_channels, hidden_channels, kernel_size=1, bias=True)
        self.depthwise_tf = nn.Conv2d(
            hidden_channels,
            hidden_channels,
            kernel_size=3,
            padding=1,
            groups=hidden_channels,
            bias=True,
        )
        self.patch_proj = nn.Conv2d(
            hidden_channels,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
            bias=False,
        )
        self.activation = nn.GELU()
        self.residual_alpha = nn.Parameter(torch.tensor(float(residual_scale_init)))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize the spatial delta path near zero but fully trainable."""
        nn.init.kaiming_uniform_(self.pre_mix.weight, a=5 ** 0.5)
        if self.pre_mix.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.pre_mix.weight)
            bound = 1 / fan_in**0.5 if fan_in > 0 else 0.0
            nn.init.uniform_(self.pre_mix.bias, -bound, bound)

        nn.init.kaiming_uniform_(self.depthwise_tf.weight, a=5 ** 0.5)
        if self.depthwise_tf.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.depthwise_tf.weight)
            bound = 1 / fan_in**0.5 if fan_in > 0 else 0.0
            nn.init.uniform_(self.depthwise_tf.bias, -bound, bound)

        nn.init.kaiming_uniform_(self.patch_proj.weight, a=5 ** 0.5)
        self.patch_proj.weight.data.mul_(self.out_proj_scale_init)

    def forward(self, foa_feat: Tensor) -> Tuple[Tensor, Tuple[int, int]]:
        """Produce additive patch-token deltas from the 7-channel FOA feature map."""
        if foa_feat.ndim != 4 or foa_feat.size(1) != self.in_channels:
            raise ValueError(
                f"Expected foa_feat with shape [B, {self.in_channels}, T_f, F], got {tuple(foa_feat.shape)}"
            )
        mixed = self.pre_mix(foa_feat)
        mixed = self.activation(mixed)
        mixed = self.depthwise_tf(mixed)
        mixed = self.activation(mixed)
        delta_grid = self.patch_proj(mixed)
        t_p, f_p = delta_grid.shape[-2], delta_grid.shape[-1]
        delta_patch_tokens = delta_grid.flatten(2).transpose(1, 2).contiguous()
        delta_patch_tokens = self.residual_alpha * delta_patch_tokens
        return delta_patch_tokens, (t_p, f_p)


class SpatialPatchEmbedding(nn.Module):
    """Patchify the fused single-channel spatial feature map.

    The FOA channels are fused before this point by SpatialChannelMixer so that
    the original pretrained single-channel BEATs patch embedding can be reused
    directly.

    Shape contract:
        Input:
            fused_feat: [B, 1, T_f, F]
        Intermediate:
            patch_grid: [B, embed_dim, T_p, F_p]
        Output:
            patch_tokens: [B, N_p, embed_dim], where N_p = T_p * F_p
            grid_size: (T_p, F_p)
    """

    def __init__(
        self,
        in_channels: int = 1,
        embed_dim: int = 512,
        patch_size: Tuple[int, int] = (16, 16),
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.bias = bias
        self.proj = nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
            bias=bias,
        )

    def forward(self, fused_feat: Tensor) -> Tuple[Tensor, Tuple[int, int]]:
        """Patchify spatial features.

        Args:
            fused_feat:
                [B, 1, T_f, F] fused spatial feature map.

        Returns:
            Tuple[Tensor, Tuple[int, int]]:
                patch_tokens:
                    [B, N_p, embed_dim] flattened patch tokens.
                grid_size:
                    (T_p, F_p) patch grid before flattening.
        """
        if fused_feat.ndim != 4 or fused_feat.size(1) != self.in_channels:
            raise ValueError(
                f"Expected fused_feat with shape [B, {self.in_channels}, T_f, F], got {tuple(fused_feat.shape)}"
            )
        patch_grid = self.proj(fused_feat)
        t_p, f_p = patch_grid.shape[-2], patch_grid.shape[-1]
        patch_tokens = patch_grid.flatten(2).transpose(1, 2).contiguous()
        return patch_tokens, (t_p, f_p)


class FrequencyPool(nn.Module):
    """Collapse the frequency axis of the BEATs patch grid.

    Shape contract:
        Input:
            encoder_memory: [B, N_p, D]
            grid_size: (T_p, F_p)
        Intermediate:
            grid_memory: [B, T_p, F_p, D]
        Output:
            temporal_patch_tokens: [B, T_p, D]
    """

    def __init__(self, mode: str = "mean") -> None:
        super().__init__()
        self.mode = mode

    def forward(self, encoder_memory: Tensor, grid_size: Tuple[int, int]) -> Tensor:
        """Pool BEATs patch features along the frequency dimension.

        Args:
            encoder_memory:
                [B, N_p, D] BEATs encoder output over flattened patches.
            grid_size:
                (T_p, F_p) patch grid shape used to reshape N_p back to 2D.

        Returns:
            Tensor:
                [B, T_p, D] temporal patch sequence before resampling.
        """
        t_p, f_p = grid_size
        batch_size, num_patches, embed_dim = encoder_memory.shape
        if num_patches != t_p * f_p:
            raise ValueError(
                f"grid_size {grid_size} incompatible with num_patches={num_patches}"
            )
        grid_memory = encoder_memory.reshape(batch_size, t_p, f_p, embed_dim)
        if self.mode == "mean":
            return grid_memory.mean(dim=2)
        if self.mode == "max":
            return grid_memory.max(dim=2).values
        raise ValueError(f"Unsupported frequency pooling mode: {self.mode}")


class TemporalResampler(nn.Module):
    """Resample patch-rate temporal tokens to the target token rate.

    Shape contract:
        Input:
            temporal_patch_tokens: [B, T_p, D]
        Output:
            temporal_tokens: [B, T_s_max, D]
            temporal_padding_mask: [B, T_s_max]

    Notes:
        Each sample i has its own valid temporal length:
            T_s_i = round(duration_i * target_token_rate)
        Within one batch, the resampled sequences are padded to:
            T_s_max = max_i T_s_i
        For a 10-second sample at 2.5Hz, T_s_i = 25.
    """

    def __init__(self, target_token_rate: float = 2.5, mode: str = "linear") -> None:
        super().__init__()
        self.target_token_rate = target_token_rate
        self.mode = mode

    def forward(
        self,
        temporal_patch_tokens: Tensor,
        target_num_steps: Tensor,
    ) -> Tuple[Tensor, Tensor]:
        """Resample temporal tokens to a fixed number of steps.

        Args:
            temporal_patch_tokens:
                [B, T_p, D] patch-rate temporal sequence.
            target_num_steps:
                [B] target time lengths for each sample after resampling,
                e.g. 25 for a 10-second sample at 2.5Hz.

        Returns:
            Tuple[Tensor, Tensor]:
                temporal_tokens:
                    [B, T_s_max, D] resampled temporal tokens padded to the
                    max valid length in the batch.
                temporal_padding_mask:
                    [B, T_s_max] boolean mask where True marks padded steps.
        """
        if target_num_steps.ndim != 1:
            raise ValueError("target_num_steps must have shape [B]")
        batch_size, _, embed_dim = temporal_patch_tokens.shape
        if target_num_steps.numel() != batch_size:
            raise ValueError("target_num_steps length must match batch size")

        max_steps = int(target_num_steps.max().item())
        max_steps = max(max_steps, 1)
        device = temporal_patch_tokens.device
        dtype = temporal_patch_tokens.dtype

        outputs = torch.zeros(batch_size, max_steps, embed_dim, device=device, dtype=dtype)
        padding_mask = torch.ones(batch_size, max_steps, device=device, dtype=torch.bool)

        for idx in range(batch_size):
            steps = int(target_num_steps[idx].item())
            steps = max(steps, 1)
            sample = temporal_patch_tokens[idx : idx + 1].transpose(1, 2)
            resized = F.interpolate(
                sample,
                size=steps,
                mode="linear",
                align_corners=False if self.mode == "linear" else None,
            ).transpose(1, 2).squeeze(0)
            outputs[idx, :steps] = resized
            padding_mask[idx, :steps] = False

        return outputs, padding_mask


class ShallowTemporalReadout(nn.Module):
    """Lightweight temporal neck placed after BEATs trunk features.

    The output of this module is the main spatial embedding sequence that will
    later be both supervised by prediction heads and projected to the LLM space.

    Shape contract:
        Input:
            temporal_tokens: [B, T_s_max, D]
        Output:
            spatial_embeddings: [B, T_s_max, D]
    """

    def __init__(
        self,
        embed_dim: int = 768,
        num_layers: int = 1,
        num_heads: int = 12,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.dropout = dropout
        if num_layers > 0:
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=embed_dim,
                nhead=num_heads,
                dim_feedforward=embed_dim * 4,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=False,
            )
            self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        else:
            self.encoder = None
        self.final_norm = nn.LayerNorm(embed_dim)

    def forward(
        self,
        temporal_tokens: Tensor,
        padding_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """Refine the fixed-rate temporal sequence for spatial supervision.

        Args:
            temporal_tokens:
                [B, T_s_max, D] temporal sequence after resampling and padding.
            padding_mask:
                Optional [B, T_s_max] mask for padded time steps.

        Returns:
            Tensor:
                [B, T_s_max, D] spatial embeddings for supervision and projection.
        """
        if self.encoder is None:
            return self.final_norm(temporal_tokens)
        output = self.encoder(
            temporal_tokens,
            src_key_padding_mask=padding_mask,
        )
        return self.final_norm(output)


class LocalSpatialEncoder(nn.Module):
    """CNN + temporal-attention encoder for local FOA spatial cues.

    This branch is intentionally independent from the BEATs semantic trunk. It
    keeps BEATs focused on W-channel event semantics while learning spatial
    cues from the full FOA + IV feature map:

        [W, X, Y, Z, IVx, IVy, IVz] -> CNN/ResNet-like front-end -> time tokens
        -> Transformer attention.

    Shape contract:
        Input:
            foa_feat: [B, 7, T_f, F]
                T_f: STFT/mel frame count
                F: mel bins, default 128
        Output:
            spatial_tokens: [B, T_f, D_s]
                D_s: local spatial hidden dimension.
    """

    def __init__(
        self,
        in_channels: int = 7,
        hidden_dim: int = 256,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.hidden_dim = hidden_dim
        self.cnn = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=(1, 2), padding=1, bias=False),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.Conv2d(128, hidden_dim, kernel_size=3, stride=(1, 2), padding=1, bias=False),
            nn.GroupNorm(16, hidden_dim),
            nn.GELU(),
        )
        if num_layers > 0:
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=num_heads,
                dim_feedforward=hidden_dim * 4,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.temporal_attention = nn.TransformerEncoder(
                encoder_layer,
                num_layers=num_layers,
            )
        else:
            self.temporal_attention = None
        self.final_norm = nn.LayerNorm(hidden_dim)

    def forward(self, foa_feat: Tensor) -> Tensor:
        """Encode local spatial features.

        Args:
            foa_feat:
                [B, 7, T_f, F] FOA feature map in canonical channel order
                [W, X, Y, Z, IVx, IVy, IVz].

        Returns:
            Tensor:
                [B, T_f, D_s] local spatial token sequence.
        """
        if foa_feat.ndim != 4 or foa_feat.size(1) != self.in_channels:
            raise ValueError(
                f"Expected foa_feat with shape [B, {self.in_channels}, T_f, F], got {tuple(foa_feat.shape)}"
            )
        features = self.cnn(foa_feat)
        # Collapse mel/frequency bins after local TF convolution. Time length is
        # preserved because all CNN strides are (1, *).
        spatial_tokens = features.mean(dim=-1).transpose(1, 2).contiguous()
        if self.temporal_attention is not None:
            spatial_tokens = self.temporal_attention(spatial_tokens)
        return self.final_norm(spatial_tokens)


class LocalSpatialPredictionHeads(nn.Module):
    """Attention-pooling heads for the local-spatial fusion branch.

    Shape contract:
        Input:
            fused_tokens: [B, T_s_max, D]
                Temporally aligned fused sequence used for both class and
                spatial prediction.
            padding_mask: optional [B, T_s_max], True means padded.
            active_window_mask: optional [B, T_s_max], True means the weak
                single-source active window.
        Output:
            task_tokens: [B, 2, D]
                [:, 0] class pooled token
                [:, 1] spatial pooled token
            prediction_output:
                MonoTaskPredictionOutput with class logits, Cartesian
                direction vector, and distance.
    """

    def __init__(
        self,
        embed_dim: int = 768,
        num_classes: int = 65,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.class_score = nn.Linear(embed_dim, 1)
        self.spatial_score = nn.Linear(embed_dim, 1)
        self.class_head = nn.Linear(embed_dim, num_classes)
        self.spatial_norm = nn.LayerNorm(embed_dim)
        self.direction_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, 3),
        )
        self.distance_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, 1),
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        # Start from uniform temporal pooling so a finetuned BEATs classifier
        # sees the same kind of mean-pooled semantic feature as the baseline.
        nn.init.zeros_(self.class_score.weight)
        nn.init.zeros_(self.class_score.bias)
        nn.init.zeros_(self.spatial_score.weight)
        nn.init.zeros_(self.spatial_score.bias)

    @staticmethod
    def _build_keep_mask(
        tokens: Tensor,
        padding_mask: Optional[Tensor],
        active_window_mask: Optional[Tensor],
    ) -> Tensor:
        batch_size, num_steps, _ = tokens.shape
        keep_mask = torch.ones(
            batch_size,
            num_steps,
            dtype=torch.bool,
            device=tokens.device,
        )
        if padding_mask is not None:
            keep_mask &= ~padding_mask.to(torch.bool)
        if active_window_mask is not None:
            active_keep_mask = keep_mask & active_window_mask.to(torch.bool)
            has_active = active_keep_mask.any(dim=1, keepdim=True)
            keep_mask = torch.where(has_active, active_keep_mask, keep_mask)
        return keep_mask

    @staticmethod
    def _attention_pool(tokens: Tensor, scores: Tensor, keep_mask: Tensor) -> Tensor:
        scores = scores.squeeze(-1).masked_fill(~keep_mask, torch.finfo(tokens.dtype).min)
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)
        weights = weights.masked_fill(~keep_mask.unsqueeze(-1), 0.0)
        denom = weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
        weights = weights / denom
        return (tokens * weights).sum(dim=1)

    def forward(
        self,
        fused_tokens: Tensor,
        padding_mask: Optional[Tensor] = None,
        active_window_mask: Optional[Tensor] = None,
    ) -> Tuple[Tensor, MonoTaskPredictionOutput]:
        """Pool fused temporal tokens and predict single-source labels."""
        if fused_tokens.ndim != 3 or fused_tokens.size(-1) != self.embed_dim:
            raise ValueError(
                f"Expected fused_tokens with shape [B, T_s, {self.embed_dim}], got {tuple(fused_tokens.shape)}"
            )
        keep_mask = self._build_keep_mask(fused_tokens, padding_mask, active_window_mask)
        class_token = self._attention_pool(
            tokens=fused_tokens,
            scores=self.class_score(fused_tokens),
            keep_mask=keep_mask,
        )
        spatial_token = self._attention_pool(
            tokens=fused_tokens,
            scores=self.spatial_score(fused_tokens),
            keep_mask=keep_mask,
        )
        task_tokens = torch.stack([class_token, spatial_token], dim=1)
        normalized_spatial_token = self.spatial_norm(spatial_token)
        prediction_output = MonoTaskPredictionOutput(
            pred_class_logits=self.class_head(class_token),
            pred_direction=F.normalize(self.direction_head(normalized_spatial_token), dim=-1),
            pred_distance=F.softplus(self.distance_head(normalized_spatial_token)),
        )
        return task_tokens, prediction_output


class MonoTaskTokenReadout(nn.Module):
    """Single-source readout with dedicated class/spatial task tokens.

    This module mirrors the high-level idea used by Spatial-AST:
        - keep the pretrained encoder as the main representation learner
        - append a small number of learnable task tokens
        - let a shallow transformer read task-specific information from the
          temporal embedding sequence

    Shape contract:
        Input:
            spatial_embeddings: [B, T_s_max, D]
            padding_mask: [B, T_s_max] optional padded-step mask
            active_window_mask: [B, T_s_max] optional weak valid-time mask for
                the single source. When provided, tokens outside the active
                window are hidden from the task-token readout.
        Output:
            task_tokens: [B, 2, D]
                [:, 0] class token
                [:, 1] spatial token
    """

    def __init__(
        self,
        embed_dim: int = 768,
        num_layers: int = 1,
        num_heads: int = 12,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.class_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.spatial_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.final_norm = nn.LayerNorm(embed_dim)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.trunc_normal_(self.class_token, std=0.02)
        nn.init.trunc_normal_(self.spatial_token, std=0.02)

    def forward(
        self,
        spatial_embeddings: Tensor,
        padding_mask: Optional[Tensor] = None,
        active_window_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """Read single-source class/spatial tokens from the temporal sequence."""
        batch_size, num_steps, embed_dim = spatial_embeddings.shape
        if embed_dim != self.embed_dim:
            raise ValueError(
                f"Expected embedding dim {self.embed_dim}, got {embed_dim}"
            )

        temporal_keep_mask = torch.ones(
            batch_size,
            num_steps,
            dtype=torch.bool,
            device=spatial_embeddings.device,
        )
        if padding_mask is not None:
            temporal_keep_mask &= ~padding_mask.to(torch.bool)
        if active_window_mask is not None:
            candidate_keep_mask = temporal_keep_mask & active_window_mask.to(torch.bool)
            has_active = candidate_keep_mask.any(dim=1, keepdim=True)
            temporal_keep_mask = torch.where(
                has_active,
                candidate_keep_mask,
                temporal_keep_mask,
            )

        task_tokens = torch.cat(
            [
                self.class_token.expand(batch_size, -1, -1),
                self.spatial_token.expand(batch_size, -1, -1),
            ],
            dim=1,
        )
        readout_tokens = torch.cat([task_tokens, spatial_embeddings], dim=1)
        readout_padding_mask = torch.cat(
            [
                torch.zeros(batch_size, 2, dtype=torch.bool, device=spatial_embeddings.device),
                ~temporal_keep_mask,
            ],
            dim=1,
        )
        output = self.encoder(
            readout_tokens,
            src_key_padding_mask=readout_padding_mask,
        )
        return self.final_norm(output[:, :2])


class MonoTaskPredictionHeads(nn.Module):
    """Single-source heads fed by the class/spatial task tokens.

    Shape contract:
        Input:
            task_tokens: [B, 2, D]
                [:, 0] class token
                [:, 1] spatial token
        Output:
            pred_class_logits: [B, num_classes]
            pred_direction: [B, 3]
            pred_distance: [B, 1]
    """

    def __init__(
        self,
        embed_dim: int = 768,
        num_classes: int = 65,
    ) -> None:
        super().__init__()
        self.class_norm = nn.LayerNorm(embed_dim)
        self.spatial_norm = nn.LayerNorm(embed_dim)
        self.class_head = nn.Linear(embed_dim, num_classes)
        self.direction_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, 3),
        )
        self.distance_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, 1),
        )

    def forward(self, task_tokens: Tensor) -> MonoTaskPredictionOutput:
        """Predict single-source labels and spatial targets from task tokens."""
        if task_tokens.ndim != 3 or task_tokens.size(1) != 2:
            raise ValueError(
                f"Expected task_tokens with shape [B, 2, D], got {tuple(task_tokens.shape)}"
            )
        class_token = self.class_norm(task_tokens[:, 0])
        spatial_token = self.spatial_norm(task_tokens[:, 1])
        pred_class_logits = self.class_head(class_token)
        pred_direction = F.normalize(self.direction_head(spatial_token), dim=-1)
        pred_distance = F.softplus(self.distance_head(spatial_token))
        return MonoTaskPredictionOutput(
            pred_class_logits=pred_class_logits,
            pred_direction=pred_direction,
            pred_distance=pred_distance,
        )


class PreTrunkASTPredictionHeads(nn.Module):
    """Spatial-AST-style heads fed by task tokens that passed through the trunk.

    Token order follows the local Spatial-AST implementation:
        0: distance token
        1: DoA token
        2: class token

    Shape contract:
        Input:
            task_tokens: [B, 3, D]
        Output:
            pred_class_logits: [B, num_classes]
            pred_distance_logits: [B, num_distance_bins]
            pred_azi_logits: [B, num_azi_bins]
            pred_ele_logits: [B, num_ele_bins]
    """

    def __init__(
        self,
        embed_dim: int = 768,
        num_classes: int = 65,
        num_distance_bins: int = 21,
        num_azi_bins: int = 360,
        num_ele_bins: int = 180,
    ) -> None:
        super().__init__()
        self.dist_norm = nn.LayerNorm(embed_dim)
        self.doa_norm = nn.LayerNorm(embed_dim)
        self.class_norm = nn.LayerNorm(embed_dim)
        self.class_head = nn.Linear(embed_dim, num_classes)
        self.distance_head = nn.Linear(embed_dim, num_distance_bins)
        self.azimuth_head = nn.Linear(embed_dim, num_azi_bins)
        self.elevation_head = nn.Linear(embed_dim, num_ele_bins)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.trunc_normal_(self.class_head.weight, std=2e-5)
        nn.init.zeros_(self.class_head.bias)
        nn.init.trunc_normal_(self.distance_head.weight, std=2e-5)
        nn.init.zeros_(self.distance_head.bias)
        nn.init.trunc_normal_(self.azimuth_head.weight, std=2e-5)
        nn.init.zeros_(self.azimuth_head.bias)
        nn.init.trunc_normal_(self.elevation_head.weight, std=2e-5)
        nn.init.zeros_(self.elevation_head.bias)

    def forward(self, task_tokens: Tensor) -> PreTrunkASTPredictionOutput:
        """Predict source class, distance bin, azimuth bin, and elevation bin."""
        if task_tokens.ndim != 3 or task_tokens.size(1) != 3:
            raise ValueError(
                f"Expected task_tokens with shape [B, 3, D], got {tuple(task_tokens.shape)}"
            )
        dist_token = self.dist_norm(task_tokens[:, 0])
        doa_token = self.doa_norm(task_tokens[:, 1])
        class_token = self.class_norm(task_tokens[:, 2])
        return PreTrunkASTPredictionOutput(
            pred_class_logits=self.class_head(class_token),
            pred_distance_logits=self.distance_head(dist_token),
            pred_azi_logits=self.azimuth_head(doa_token),
            pred_ele_logits=self.elevation_head(doa_token),
        )


class FixedSlotReadout(nn.Module):
    """Expand one time-step embedding into K fixed supervision slots.

    This is a simple encoder-only alternative to a query decoder.
    It exists only to expose multi-source supervision during training.

    Shape contract:
        Input:
            spatial_embeddings: [B, T_s_max, D]
        Output:
            slot_latents: [B, T_s_max, K, H]
                K: max number of simultaneous sources
                H: slot hidden size
    """

    def __init__(
        self,
        input_dim: int = 768,
        slot_hidden_dim: int = 768,
        num_slots: int = 4,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.slot_hidden_dim = slot_hidden_dim
        self.num_slots = num_slots
        self.proj = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.GELU(),
            nn.Linear(input_dim, num_slots * slot_hidden_dim),
        )

    def forward(self, spatial_embeddings: Tensor) -> Tensor:
        """Expand per-step embeddings into fixed source slots.

        Args:
            spatial_embeddings:
                [B, T_s_max, D] main spatial embedding sequence.

        Returns:
            Tensor:
                [B, T_s_max, K, H] fixed slot latents used only by supervision heads.
        """
        batch_size, num_steps, _ = spatial_embeddings.shape
        slot_latents = self.proj(spatial_embeddings)
        slot_latents = slot_latents.reshape(
            batch_size,
            num_steps,
            self.num_slots,
            self.slot_hidden_dim,
        )
        return slot_latents


class SpatialPredictionHeads(nn.Module):
    """Predict explicit spatial supervision targets from fixed slot latents.

    Shape contract:
        Input:
            slot_latents: [B, T_s_max, K, H]
        Output:
            pred_activity: [B, T_s_max, K]
            pred_azi_logits: [B, T_s_max, K, num_azi_bins]
            pred_ele_logits: [B, T_s_max, K, num_ele_bins]
            pred_dist: [B, T_s_max, K, 1]
            pred_class_logits: [B, T_s_max, K, num_classes]
    """

    def __init__(
        self,
        slot_hidden_dim: int = 768,
        num_classes: int = 527,
        num_azi_bins: int = 360,
        num_ele_bins: int = 180,
    ) -> None:
        super().__init__()
        self.slot_hidden_dim = slot_hidden_dim
        self.num_classes = num_classes
        self.num_azi_bins = num_azi_bins
        self.num_ele_bins = num_ele_bins
        self.input_norm = nn.LayerNorm(slot_hidden_dim)
        self.activity_head = nn.Linear(slot_hidden_dim, 1)
        self.azi_head = nn.Linear(slot_hidden_dim, num_azi_bins)
        self.ele_head = nn.Linear(slot_hidden_dim, num_ele_bins)
        self.dist_head = nn.Linear(slot_hidden_dim, 1)
        self.class_head = nn.Linear(slot_hidden_dim, num_classes)

    def forward(self, slot_latents: Tensor) -> SpatialPredictionOutput:
        """Apply supervision heads to each fixed slot.

        Args:
            slot_latents:
                [B, T_s_max, K, H] slot features after fixed-slot expansion.

        Returns:
            SpatialPredictionOutput:
                Structured prediction tensors described in the dataclass above.
        """
        normalized = self.input_norm(slot_latents)
        pred_activity = self.activity_head(normalized).squeeze(-1)
        pred_azi_logits = self.azi_head(normalized)
        pred_ele_logits = self.ele_head(normalized)
        pred_dist = self.dist_head(normalized)
        pred_class_logits = self.class_head(normalized)
        return SpatialPredictionOutput(
            pred_activity=pred_activity,
            pred_azi_logits=pred_azi_logits,
            pred_ele_logits=pred_ele_logits,
            pred_dist=pred_dist,
            pred_class_logits=pred_class_logits,
        )


class SpatialTokenProjector(nn.Module):
    """Project spatial embeddings into the hidden size expected by the LLM.

    Shape contract:
        Input:
            spatial_embeddings: [B, T_s_max, D]
        Output:
            llm_spatial_tokens: [B, T_s_max, d_llm]

    Notes:
        The projector consumes the main spatial embedding sequence directly.
        It does not consume fixed slot predictions.
    """

    def __init__(
        self,
        input_dim: int = 768,
        llm_hidden_dim: int = 4096,
        hidden_dim: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.llm_hidden_dim = llm_hidden_dim
        self.hidden_dim = hidden_dim or input_dim
        self.proj = nn.Sequential(
            nn.Linear(input_dim, self.hidden_dim),
            nn.GELU(),
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, llm_hidden_dim),
        )

    def forward(self, spatial_embeddings: Tensor) -> Tensor:
        """Project encoder spatial embeddings to the LLM token space.

        Args:
            spatial_embeddings:
                [B, T_s_max, D] main spatial embedding sequence.

        Returns:
            Tensor:
                [B, T_s_max, d_llm] final spatial tokens sent to the LLM.
        """
        return self.proj(spatial_embeddings)


# ---------------------------------------------------------------------------
# Multi-source frame-level heads for ov1+ov2+ov3 training.
#
# All three heads consume the fused spatial embeddings [B, T_s, D] produced by
# the existing ``local_spatial`` fusion path and preserve the LLM token
# contract ``llm_spatial_tokens = projector(fused_embeddings)``. They differ in
# how they decode per-frame per-source predictions:
#
#   * ``FrameSlotHead``            — per-frame K slot heads (route A).
#   * ``SourceQueryDecoder`` +
#     ``FrameTrackPredictionHeads`` — K track queries with per-(k, t)
#                                      cross-attn readout (route B).
#   * ``ACCDOAHeads``              — per-class ACCDOA vector field (route C).
#
# The heads are additive — existing readout schemes do not reference them.
# ---------------------------------------------------------------------------


@dataclass
class FrameSlotPredictionOutput:
    """Per-frame K-slot predictions consumed by ``readout_scheme='local_spatial_slot'``.

    Attributes:
        pred_activity:
            [B, T_s, K] per-frame per-slot activity logits.
        pred_class_logits:
            [B, T_s, K, num_classes] per-frame per-slot class logits.
        pred_direction:
            [B, T_s, K, 3] per-frame per-slot unit-norm direction vectors.
        pred_distance:
            [B, T_s, K] per-frame per-slot distance in meters (softplus).
    """

    pred_activity: Tensor
    pred_class_logits: Tensor
    pred_direction: Tensor
    pred_distance: Tensor


@dataclass
class FrameTrackPredictionOutput:
    """Per-frame per-track predictions for ``readout_scheme='local_spatial_track'``.

    Attributes:
        pred_activity:
            [B, K, T_s] per-track per-frame activity logits.
        pred_class_logits:
            [B, K, T_s, num_classes] per-track per-frame class logits.
        pred_direction:
            [B, K, T_s, 3] per-track per-frame unit-norm direction vectors.
        pred_distance:
            [B, K, T_s] per-track per-frame distance in meters (softplus).
        track_latents:
            [B, K, D] per-track pooled latent for optional analysis.
    """

    pred_activity: Tensor
    pred_class_logits: Tensor
    pred_direction: Tensor
    pred_distance: Tensor
    track_latents: Tensor


@dataclass
class FrameACCDOAPredictionOutput:
    """Per-frame per-class ACCDOA predictions for ``readout_scheme='local_spatial_accdoa'``.

    Attributes:
        pred_accdoa:
            [B, T_s, num_classes, 3] per-frame per-class activity-coupled
            Cartesian DoA vector. The L2 norm encodes activity, the direction
            encodes DoA.
        pred_distance:
            [B, T_s, num_classes] per-frame per-class distance in meters
            (softplus).
    """

    pred_accdoa: Tensor
    pred_distance: Tensor


class FrameSlotHead(nn.Module):
    """Route A — per-frame K-slot head for multi-source supervision.

    Shape contract:
        Input:
            fused:        [B, T_s, D]
            padding_mask: optional [B, T_s], True marks padded steps.
        Output:
            FrameSlotPredictionOutput with tensors described above.

    Design notes:
        - ``slot_proj`` expands each time step into ``K`` slot latents of size
          ``slot_hidden_dim`` (smaller than ``D`` by default to keep head cheap).
        - Direction uses an L2-normalized 3D vector (1-cos loss downstream) and
          distance uses softplus for a non-negative regression. This keeps the
          head style consistent with the existing ``LocalSpatialPredictionHeads``.
    """

    def __init__(
        self,
        embed_dim: int = 768,
        num_slots: int = 4,
        slot_hidden_dim: int = 192,
        num_classes: int = 65,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_slots = num_slots
        self.slot_hidden_dim = slot_hidden_dim
        self.num_classes = num_classes

        self.input_norm = nn.LayerNorm(embed_dim)
        self.slot_proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, num_slots * slot_hidden_dim),
        )
        self.slot_norm = nn.LayerNorm(slot_hidden_dim)
        self.activity_head = nn.Linear(slot_hidden_dim, 1)
        self.class_head = nn.Linear(slot_hidden_dim, num_classes)
        self.direction_head = nn.Sequential(
            nn.Linear(slot_hidden_dim, slot_hidden_dim),
            nn.GELU(),
            nn.Linear(slot_hidden_dim, 3),
        )
        self.distance_head = nn.Sequential(
            nn.Linear(slot_hidden_dim, slot_hidden_dim),
            nn.GELU(),
            nn.Linear(slot_hidden_dim, 1),
        )

    def forward(
        self,
        fused: Tensor,
        padding_mask: Optional[Tensor] = None,
    ) -> FrameSlotPredictionOutput:
        if fused.ndim != 3 or fused.size(-1) != self.embed_dim:
            raise ValueError(
                f"Expected fused with shape [B, T_s, {self.embed_dim}], got {tuple(fused.shape)}"
            )
        batch_size, num_steps, _ = fused.shape
        x = self.input_norm(fused)
        slot_latents = self.slot_proj(x).reshape(
            batch_size, num_steps, self.num_slots, self.slot_hidden_dim
        )
        slot_latents = self.slot_norm(slot_latents)
        activity = self.activity_head(slot_latents).squeeze(-1)
        class_logits = self.class_head(slot_latents)
        direction = F.normalize(self.direction_head(slot_latents), dim=-1)
        distance = F.softplus(self.distance_head(slot_latents)).squeeze(-1)
        if padding_mask is not None:
            # zero-out activity on padded steps so downstream aggregation is
            # well-defined; loss path also masks these but being defensive here.
            pad_expand = padding_mask.to(torch.bool).unsqueeze(-1)
            activity = activity.masked_fill(pad_expand, 0.0)
        return FrameSlotPredictionOutput(
            pred_activity=activity,
            pred_class_logits=class_logits,
            pred_direction=direction,
            pred_distance=distance,
        )


class SourceQueryDecoder(nn.Module):
    """Route B — K learnable source queries + per-(k, t) cross-attn decoder.

    Two-stage decoding:
        Stage 1 (track-level):
            K queries run a TransformerDecoder over fused ``[B, T_s, D]`` memory
            to produce track latents ``[B, K, D]`` (each track = a putative
            source, identity-persistent over the entire clip).
        Stage 2 (per-frame):
            Expand queries into ``K * T_s`` per-(track, time) queries by adding
            a learned temporal positional embedding. Run a second
            TransformerDecoder over the same memory to produce
            ``[B, K, T_s, D]`` per-track per-frame features.

    Shape contract:
        Input:
            fused:        [B, T_s, D]
            padding_mask: optional [B, T_s] (True marks padded)
        Output:
            track_time_features: [B, K, T_s, D]
            track_latents:       [B, K, D]
    """

    def __init__(
        self,
        embed_dim: int = 768,
        num_queries: int = 4,
        num_heads: int = 8,
        num_track_layers: int = 2,
        num_time_layers: int = 1,
        max_time_steps: int = 64,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_queries = num_queries
        self.max_time_steps = max_time_steps

        self.query = nn.Parameter(torch.zeros(num_queries, embed_dim))
        nn.init.trunc_normal_(self.query, std=0.02)
        self.time_pos = nn.Parameter(torch.zeros(max_time_steps, embed_dim))
        nn.init.trunc_normal_(self.time_pos, std=0.02)

        track_layer = nn.TransformerDecoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.track_decoder = nn.TransformerDecoder(
            track_layer,
            num_layers=num_track_layers,
        )

        time_layer = nn.TransformerDecoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.time_decoder = nn.TransformerDecoder(
            time_layer,
            num_layers=num_time_layers,
        )
        self.out_norm = nn.LayerNorm(embed_dim)

    def _resolve_time_pos(self, num_steps: int) -> Tensor:
        if num_steps <= self.max_time_steps:
            return self.time_pos[:num_steps]
        pos = self.time_pos.transpose(0, 1).unsqueeze(0)
        pos = F.interpolate(pos, size=num_steps, mode="linear", align_corners=False)
        return pos.squeeze(0).transpose(0, 1)

    def forward(
        self,
        fused: Tensor,
        padding_mask: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        if fused.ndim != 3 or fused.size(-1) != self.embed_dim:
            raise ValueError(
                f"Expected fused with shape [B, T_s, {self.embed_dim}], got {tuple(fused.shape)}"
            )
        batch_size, num_steps, _ = fused.shape
        queries = self.query.unsqueeze(0).expand(batch_size, -1, -1).contiguous()
        mem_mask = padding_mask.to(torch.bool) if padding_mask is not None else None
        track_latents = self.track_decoder(
            tgt=queries,
            memory=fused,
            memory_key_padding_mask=mem_mask,
        )
        time_pos = self._resolve_time_pos(num_steps)
        track_time_queries = (
            track_latents.unsqueeze(2)
            + time_pos.unsqueeze(0).unsqueeze(0)
        )
        track_time_queries = track_time_queries.reshape(
            batch_size, self.num_queries * num_steps, self.embed_dim
        )
        refined = self.time_decoder(
            tgt=track_time_queries,
            memory=fused,
            memory_key_padding_mask=mem_mask,
        )
        refined = self.out_norm(refined)
        refined = refined.reshape(
            batch_size, self.num_queries, num_steps, self.embed_dim
        )
        return refined, track_latents


class FrameTrackPredictionHeads(nn.Module):
    """Route B — heads on top of per-track per-frame features from ``SourceQueryDecoder``.

    Shape contract:
        Input:
            track_time_features: [B, K, T_s, D]
        Output:
            FrameTrackPredictionOutput.
    """

    def __init__(
        self,
        embed_dim: int = 768,
        num_classes: int = 65,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_classes = num_classes
        self.input_norm = nn.LayerNorm(embed_dim)
        self.activity_head = nn.Linear(embed_dim, 1)
        self.class_head = nn.Linear(embed_dim, num_classes)
        self.direction_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, 3),
        )
        self.distance_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, 1),
        )

    def forward(
        self,
        track_time_features: Tensor,
        track_latents: Tensor,
    ) -> FrameTrackPredictionOutput:
        if track_time_features.ndim != 4 or track_time_features.size(-1) != self.embed_dim:
            raise ValueError(
                f"Expected track_time_features [B, K, T_s, {self.embed_dim}], got "
                f"{tuple(track_time_features.shape)}"
            )
        x = self.input_norm(track_time_features)
        activity = self.activity_head(x).squeeze(-1)
        class_logits = self.class_head(x)
        direction = F.normalize(self.direction_head(x), dim=-1)
        distance = F.softplus(self.distance_head(x)).squeeze(-1)
        return FrameTrackPredictionOutput(
            pred_activity=activity,
            pred_class_logits=class_logits,
            pred_direction=direction,
            pred_distance=distance,
            track_latents=track_latents,
        )


class ACCDOAHeads(nn.Module):
    """Route C — per-class per-frame ACCDOA head.

    For each (batch, time, class) emits a 3D vector ``v`` whose magnitude
    encodes class activity at that frame and direction encodes DoA. Distance is
    predicted separately per (batch, time, class) with softplus.

    Shape contract:
        Input:
            fused: [B, T_s, D]
        Output:
            FrameACCDOAPredictionOutput with
                pred_accdoa:   [B, T_s, num_classes, 3]
                pred_distance: [B, T_s, num_classes]
    """

    def __init__(
        self,
        embed_dim: int = 768,
        num_classes: int = 65,
        hidden_dim: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim
        self.input_norm = nn.LayerNorm(embed_dim)
        self.doa_head = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes * 3),
        )
        self.distance_head = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )
        self._init_zero_heads()

    def _init_zero_heads(self) -> None:
        # Start the ACCDOA output small so the initial predictions carry no
        # spurious direction/activity and the loss begins close to its
        # "predict nothing active" baseline.
        last_doa = self.doa_head[-1]
        last_dist = self.distance_head[-1]
        nn.init.zeros_(last_doa.weight)
        nn.init.zeros_(last_doa.bias)
        nn.init.zeros_(last_dist.weight)
        nn.init.zeros_(last_dist.bias)

    def forward(self, fused: Tensor) -> FrameACCDOAPredictionOutput:
        if fused.ndim != 3 or fused.size(-1) != self.embed_dim:
            raise ValueError(
                f"Expected fused with shape [B, T_s, {self.embed_dim}], got {tuple(fused.shape)}"
            )
        batch_size, num_steps, _ = fused.shape
        x = self.input_norm(fused)
        accdoa = self.doa_head(x).reshape(batch_size, num_steps, self.num_classes, 3)
        distance = F.softplus(self.distance_head(x))
        return FrameACCDOAPredictionOutput(
            pred_accdoa=accdoa,
            pred_distance=distance,
        )
