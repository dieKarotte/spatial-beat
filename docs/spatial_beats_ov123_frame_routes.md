# Spatial-BEATs ov123 Per-Frame Multi-Source Supervision (Routes A/B/C)

本文档完整记录在 `local_spatial` 融合基础上，为 ov2/ov3（多声源）数据添加的三条并列的 **per-frame 多源监督路线**：

- **Route A** — `local_spatial_slot`：每帧 K 槽 + per-step Hungarian
- **Route B** — `local_spatial_track`：K 条 track query + clip 级 Hungarian（EINV2 风格）
- **Route C** — `local_spatial_accdoa`：per-class ACCDOA 向量场，无需匹配

所有新增内容严格遵循 **"只能以添加的形式完成，不得破坏任何现有代码功能"** 的约束：
原 `local_spatial`、`ov1_*`、`ov123_*`、`ov1_ast_*` 分支完全不动，新路线通过 `readout_scheme ∈ LOCAL_SPATIAL_FRAME_SCHEMES` 与 `supervision_mode ∈ FRAME_SUPERVISION_MODES` 作为平行 elif 分支接入。

---

## 1. 动机与目标

### 1.1 为什么需要 per-frame 多源监督

现有 `local_spatial` 路线（ov1）使用 clip 级单源头（`LocalSpatialPredictionHeads`）：
每条 clip 预测一个方向/距离/类别向量，足以应付 ov1（同一时刻最多一个声源）。

当数据扩展到 ov2/ov3（同一帧可能有 2~3 个并发声源）后：

- clip 级单源头无法同时输出多个源的方位；
- 若把多源标签压成"clip 活跃类别集合"，方向/距离就无处挂载；
- Spatial-BEATs 的下游目标是把 **2.5 Hz 的 fused spatial embedding** 交给 LLM，必须在训练时就让该序列位置携带 per-frame 多源空间信息。

因此需要在 `fused_spatial_embeddings: [B, T=2.5Hz·sec, D]` 之上添加 **per-frame 多源 head + per-frame 多源损失**，并且同一时间保留原 clip 级 aux head 作为稳定分类信号（以 `lambda_clip_aux=0.1` 权重）。

### 1.2 为什么是三条路线并行

每条路线代表不同的 inductive bias：

| Route | 思路 | 与文献对照 | 何时占优 |
|-------|------|-----------|---------|
| A slot | 每帧独立预测 K 个槽，per-step 指派 | DETR-set per-frame | 声源出现/消失很频繁、轨迹短 |
| B track | K 条 clip 级 track query，时间自注意力 | EINV2 track-wise | 声源跨帧连续、轨迹性强 |
| C ACCDOA | per-class 向量场，活跃度耦合到模长 | DCASE SELD baseline | 同帧无同类重叠（ov2/ov3 满足） |

三者都只追加代码、不彼此依赖，可以独立 / 并行训练对比。

---

## 2. 关键约束与已确认设计决策

以下在会话中由用户明确同意：

- `readout_scheme` 新增三个值：`local_spatial_slot` / `local_spatial_track` / `local_spatial_accdoa`
- K = 4（slot 与 track query 数）
- 时间率 2.5 Hz（与 LLM token rate 对齐）
- 方向目标用**单位向量**（不再做方位/仰角分 bin CE）
- Route C 距离采用 **per-class 距离回归**
- 默认从 `checkpoints/spatial_beats_ov1_local_spatial_run1/best.pt` 初始化 trunk + 融合栈
- best 指标优先 `class_acc`，次选方向 error
- 三份独立 shell 脚本，不串 stage
- **绝不** 修改现有 `local_spatial` 路径的任何代码
- **绝不** 修改 `SpatialLossOutput` 数据类字段，只复用现有字段位
- 本地验证只能用 `python3 -c "import ast; ast.parse(...)"`，不允许 `import` 运行时模块

---

## 3. 总体架构

```text
FOA waveform (16kHz, 4ch)
  → SpatialBEATsPreprocessor + SpatialPatchEmbedding
  → BEATs TransformerEncoder (frozen or LoRA)
  → FrequencyPool → TemporalResampler (→ 2.5 Hz)
  → semantic_seq: [B, T, D]
  ──────────────────────────────────────────────────
  LocalSpatialEncoder(local_spatial_dim=256, layers=2, heads=4)
    └─ local_spatial_proj(local) * proj_scale
  fused = LayerNorm(semantic_seq + local_spatial_proj(local))
  ──────────────────────────────────────────────────
  分支（互斥，由 readout_scheme 决定）：
    (a) local_spatial           → LocalSpatialPredictionHeads (clip-level, 原路线，不动)
    (b) local_spatial_slot      → FrameSlotHead(K=4)
    (c) local_spatial_track     → SourceQueryDecoder(K=4) → FrameTrackPredictionHeads
    (d) local_spatial_accdoa    → ACCDOAHeads(num_classes=65)
  并行 clip aux：LocalSpatialPredictionHeads 始终输出，权重 lambda_clip_aux=0.1
```

fused 序列同时是 **LLM token** 的输入，与监督头解耦：监督只是把空间信息"压入" fused。

---

## 4. 代码落位清单

### 4.1 新增/扩展文件

| 文件 | 变更范围 |
|------|---------|
| `spatial_modules.py` | 末尾追加 FrameSlotHead / SourceQueryDecoder / FrameTrackPredictionHeads / ACCDOAHeads 及三个 dataclass 输出 |
| `spatial_beats.py` | 顶部常量 `LOCAL_SPATIAL_FRAME_SCHEMES`，`__init__` 新增 elif 分支，`forward` 新增 elif 分支，`SpatialBEATsOutput` 增加三个 `frame_*_prediction_output` 字段 + `clip_aux_prediction_output` 字段；`load_event_classifier_checkpoint` 把 head 路由到 `local_spatial_prediction_heads.class_head.*`；`extract_features` 对新 schemes 同样走 fused 分支 |
| `spatial_loss.py` | 末尾追加 `FrameMetricOutput` + 三路损失、验证度量、validation examples 构造函数；`SpatialLossConfig` 新增 `lambda_frame_*` / `frame_num_slots` / `frame_accdoa_activity_threshold` 等字段 |
| `train_spatial_beats.py` | 新增 `FRAME_SUPERVISION_MODES`、`DEFAULT_OV1_LOCAL_SPATIAL_INIT`、`_base_ov123_local_spatial_frame_config`、三个 `make_ov123_local_spatial_*` 工厂、`--init-from-spatial-ckpt` CLI、`_load_spatial_init_checkpoint` 帮助函数、三路 dispatch 分支；`build_train_config_from_args` 注册新 preset |
| `run_ov123_local_spatial_slot.sh` | 新建 |
| `run_ov123_local_spatial_track.sh` | 新建 |
| `run_ov123_local_spatial_accdoa.sh` | 新建 |

### 4.2 关键常量

```python
# spatial_beats.py:47
LOCAL_SPATIAL_FRAME_SCHEMES = (
    "local_spatial_slot",
    "local_spatial_track",
    "local_spatial_accdoa",
)

# train_spatial_beats.py
FRAME_SUPERVISION_MODES = ("local_spatial_slot", "local_spatial_track", "local_spatial_accdoa")
DEFAULT_OV1_LOCAL_SPATIAL_INIT = "checkpoints/spatial_beats_ov1_local_spatial_run1/best.pt"
```

---

## 5. 模型层：`spatial_modules.py`

### 5.1 输出 dataclass

- `FrameSlotPredictionOutput`
  - `activity_logits: [B, T, K]`
  - `class_logits: [B, T, K, C]`
  - `direction_unit: [B, T, K, 3]` (已做 L2 归一化)
  - `distance: [B, T, K]`
- `FrameTrackPredictionOutput`（与 Slot 相同字段语义，K 是 track query 数）
- `FrameACCDOAPredictionOutput`
  - `accdoa: [B, T, C, 3]`   # unit_dir × activity
  - `distance: [B, T, C]`
  - `activity_threshold: float` (预测时对 ‖accdoa‖ 做阈值)

### 5.2 head 构造

```python
FrameSlotHead(embed_dim, num_slots=4, slot_hidden_dim=192, num_classes=65, dropout=0.1)
    # 结构: Linear(D → slot_hidden_dim·K) → split → 四个线性分支 (act/cls/dir/dist)

SourceQueryDecoder(embed_dim, num_queries=4, num_heads=8,
                   num_track_layers=2, num_time_layers=1,
                   max_time_steps=64, dropout=0.1)
    # 两级 TransformerDecoder:
    #   level-1 track-attn:  K queries cross-attend to fused[B, T, D]（按时间聚合）
    #   level-2 time-attn:   每个 query 沿时间做 self-attention，再 cross-attn fused
    # 输出 track-time embedding: [B, T, K, D]
FrameTrackPredictionHeads(embed_dim, num_classes=65, dropout=0.1)
    # 输入 track-time embedding，输出与 FrameSlotPredictionOutput 同形

ACCDOAHeads(embed_dim, num_classes=65, hidden_dim=256, dropout=0.1)
    # 输入 fused[B, T, D] → per-(b,t,c) 三维向量 (activity*unit_dir) + 距离 scalar
    # 最后层权重零初始化，保证起步时 ACCDOA ≈ 0（纯活跃度→不主导）
```

所有三个 head 都接入 fused 之上，**不复用 clip-level prediction heads**，保证路线彼此独立。

---

## 6. 模型接入：`spatial_beats.py`

### 6.1 `__init__`

在原 `else: raise ValueError(...)` 之前，插入新的 `elif cfg.readout_scheme in LOCAL_SPATIAL_FRAME_SCHEMES:` 分支：

1. 先实例化 **与 `local_spatial` 分支完全一致的本地空间栈**：
   - `LocalSpatialEncoder`
   - `local_spatial_proj`（带 proj_scale_init）
   - `fused_layer_norm`
   - `LocalSpatialPredictionHeads`（用于 clip aux）
2. 再按 readout_scheme 选一个 frame head：
   - `local_spatial_slot`：`self.frame_slot_head = FrameSlotHead(...)`
   - `local_spatial_track`：`self.source_query_decoder + self.frame_track_prediction_heads`
   - `local_spatial_accdoa`：`self.accdoa_heads`
3. 其他三个 frame head 属性全部显式置 `None`，保证 `hasattr` 检查一致。

### 6.2 `forward`

同样追加一个平行 elif：

```python
elif self.cfg.readout_scheme in LOCAL_SPATIAL_FRAME_SCHEMES:
    fused_spatial_embeddings, frame_clip_aux_output = self.build_local_spatial_fusion(
        semantic_seq=semantic_seq, local_inputs=local_inputs
    )
    # dispatch
    if self.cfg.readout_scheme == "local_spatial_slot":
        frame_slot_prediction_output = self.frame_slot_head(fused=fused_spatial_embeddings)
    elif self.cfg.readout_scheme == "local_spatial_track":
        track_time = self.source_query_decoder(fused=fused_spatial_embeddings)
        frame_track_prediction_output = self.frame_track_prediction_heads(track_time)
    else:  # local_spatial_accdoa
        frame_accdoa_prediction_output = self.accdoa_heads(fused=fused_spatial_embeddings)
    mono_prediction_output = None
```

### 6.3 `SpatialBEATsOutput`

追加四个字段（非侵入、均默认 `None`）：

```python
frame_slot_prediction_output: Optional[FrameSlotPredictionOutput] = None
frame_track_prediction_output: Optional[FrameTrackPredictionOutput] = None
frame_accdoa_prediction_output: Optional[FrameACCDOAPredictionOutput] = None
clip_aux_prediction_output: Optional[MonoTaskPredictionOutput] = None
```

原 `mono_prediction_output` 保持原语义供老路径使用；frame 路径的 clip aux 走 `clip_aux_prediction_output`。

### 6.4 `extract_features`（LLM 侧）

```python
if self.cfg.readout_scheme == "local_spatial" \
        or self.cfg.readout_scheme in LOCAL_SPATIAL_FRAME_SCHEMES:
    return fused_spatial_embeddings  # 给 LLM 用
```

frame 路径下 LLM 拿到的 token 与 `local_spatial` **完全一致**，只是训练信号更丰富。

### 6.5 `load_event_classifier_checkpoint`

对 `local_spatial` 与三条 frame 路线统一把 `classifier.weight/bias` 加载到
`local_spatial_prediction_heads.class_head.*`（用于 clip aux head 的分类权重初始化）。

---

## 7. 损失层：`spatial_loss.py`

### 7.1 `SpatialLossConfig` 新增字段

```python
lambda_frame_activity = 1.0
lambda_frame_class    = 1.0
lambda_frame_direction= 1.0
lambda_frame_distance = 1.0
lambda_clip_aux       = 0.1
frame_num_slots       = 4
frame_accdoa_activity_threshold = 0.5
```

**字段复用映射**（避免修改 `SpatialLossOutput` 数据类）：

| SpatialLossOutput 字段 | frame 路径语义 |
|-----------------------|---------------|
| `loss_activity` | per-frame activity BCE |
| `loss_cls` | per-frame 源类别 CE |
| `loss_dir` | per-frame 1-cos(direction) |
| `loss_dist` | per-frame smooth L1 distance |
| `loss_cls_aux` | matched-track / matched-slot class CE（track/slot 时使用）|
| `loss_temp` | clip aux 总损失（BCE + clip 方向/距离 + clip 源类别 CE）×0.1 |

### 7.2 Helpers

- `_frame_source_target_tensors(batch)` → 把 SpatialDataset 吐出的 per-source 时间窗展开为 `(B, T, N_src)` 激活 mask、单位方向、距离、类别 id、valid mask
- `_valid_time_mask(batch)` → 由 `audio_length` 推 T 轴有效位（尾部 pad）
- `_masked_mean(tensor, mask)` → `sum / mask.sum().clamp_min(1)`
- `compute_clip_aux_losses(clip_aux_output, batch, cfg)` → BCE(clip activity) + clip 方向 1-cos + clip 距离 L1 + clip 类别 CE；总损失乘 `lambda_clip_aux`

### 7.3 Route A — `compute_frame_slot_losses`

1. 激活 BCE：预测 `[B, T, K]` vs target 活跃槽位（由 per-step 匹配后重排）
2. per-step Hungarian：只在"该时刻 active source 数 > 0"的 (b, t) 上建立 cost = w_act + w_cls + w_dir + w_dist 的代价矩阵
3. matched-only：
   - class CE（KxC → C）
   - 1 - cos(dir) 方向损失（L2 归一化后点乘）
   - smooth_l1(distance)
4. 无激活源的 clip 返回 `prediction.sum() * 0.0` 保证 DDP 梯度图连通
5. 输出 `SpatialLossOutput(loss_total, loss_activity=..., loss_cls_aux=..., loss_dir=..., loss_dist=..., loss_temp=clip_aux·0.1)`

### 7.4 Route B — `compute_frame_track_losses`

1. 每条 clip：用 K 条 track query 与 N 条 ground-truth 源做 **clip 级** Hungarian
   - cost 按时间聚合：`sum_t mask_t ·(w_act + w_cls + w_dir + w_dist)`
2. 对 matched track k* ↔ gt n*：
   - 活跃时间内 class CE / 1-cos(dir) / smooth_l1(dist)
   - 非活跃时间仍然监督 activity=0（负例）
3. unmatched track queries：整条轨迹活跃度监督为 0
4. 与 Route A 相同的字段映射

### 7.5 Route C — `compute_frame_accdoa_losses`

1. 构造 target：`target_accdoa[b,t,c,:] = unit_dir · 1[src active of class c at (b,t)]`
2. 损失 = **MSE(accdoa, target_accdoa)** 在 valid time 上
3. 距离只在 active (b,t,c) 单元上 smooth_l1
4. 活跃度/方向分量从 ACCDOA 分解出来报告（logging 用）
5. 推断时：`‖accdoa[b,t,c]‖ > frame_accdoa_activity_threshold` → 活跃，方向取归一化向量
6. 字段映射：`loss_activity` = ACCDOA MSE 总损失；`loss_dir` = norm-of-acc 成分；`loss_dist` = distance L1

### 7.6 验证度量 & examples

三路各自提供：

- `compute_frame_{slot,track,accdoa}_validation_metrics` → 返回
  `FrameMetricOutput(class_acc, angular_error_deg, distance_mae, activity_f1, ...)`
- `build_frame_{slot,track,accdoa}_validation_examples` → 导出 jsonl 行供线下回放

`best_metric_name = "class_acc"`（走 matched 源类别命中率；ACCDOA 时按阈值取活跃源再比类别）。

---

## 8. 训练层：`train_spatial_beats.py`

### 8.1 CLI 扩展

```bash
--preset {... , ov123_local_spatial_slot, ov123_local_spatial_track, ov123_local_spatial_accdoa}
--init-from-spatial-ckpt PATH
```

### 8.2 Preset 工厂

`_base_ov123_local_spatial_frame_config`:

- manifests: ov1 + ov2 + ov3（train / valid / test 全部三份）
- `batch_size=8`，`num_workers=24`，`num_epochs=20`，`learning_rate=1e-4`，`weight_decay=0.05`
- `freeze_trunk_in_stage1=True`（trunk 冻结，只训练 local spatial stack + frame head）
- `ddp_find_unused_parameters=True`（Route A/B 会在无激活源 clip 出现未使用参数）
- `init_from_spatial_ckpt=DEFAULT_OV1_LOCAL_SPATIAL_INIT`
- `class_finetuned_ckpt="checkpoints/beats_ov1_event_cls_head_only/best.pt"`
- `local_spatial_dim=256, layers=2, heads=4, proj_scale_init=0.05`
- `best_metric_name="class_acc"`，`minimize_best_metric=False`

三个工厂只覆盖 `readout_scheme` / `supervision_mode` / 该路径特有 loss 权重：

| Route | `lambda_frame_activity` | `lambda_frame_class` | `lambda_frame_direction` | `lambda_frame_distance` | 其他 |
|-------|------:|------:|------:|------:|---|
| slot    | 1.0 | 1.0 | 4.0 | 1.0 | K=4, hidden=192 |
| track   | 1.0 | 1.0 | 4.0 | 1.0 | K=4, heads=8, track_layers=2, time_layers=1, max_T=64 |
| accdoa  | 4.0 | 0.0 | 0.0 | 1.0 | threshold=0.5（class/dir 融入 ACCDOA MSE，权重归 0 避免重复）|

### 8.3 Checkpoint 热启动

`_load_spatial_init_checkpoint(model, path)`：

- `torch.load(path, map_location='cpu')`
- 逐 key 按 **name + shape** 匹配
- `model.load_state_dict(filtered, strict=False)`
- rank 0 打印匹配 / 跳过数量

调用时机：在 `load_event_classifier_checkpoint` **之后**（分类头权重先覆盖），
以便事件分类头保持冷启动就训过的状态，再用 ov1 local_spatial 的融合栈覆盖。

### 8.4 `run_train_step` dispatch

```python
elif train_cfg.loss.supervision_mode == "local_spatial_slot":
    loss_out = compute_frame_slot_losses(
        prediction=model_output.frame_slot_prediction_output,
        clip_aux_prediction=model_output.clip_aux_prediction_output,
        batch=batch, cfg=train_cfg.loss)
elif train_cfg.loss.supervision_mode == "local_spatial_track":
    loss_out = compute_frame_track_losses(... clip_aux_prediction=...)
elif train_cfg.loss.supervision_mode == "local_spatial_accdoa":
    loss_out = compute_frame_accdoa_losses(... clip_aux_prediction=...)
```

`train_one_epoch` / `evaluate_one_epoch` 中的 metric、example 构造同样分三路 dispatch。

---

## 9. 运行方法

### 9.1 三份 shell 脚本

所有脚本都在 `beats/` 目录下直接调用，默认 8 卡、batch 8、24 workers、20 epoch、lr 1e-4，
并从 `checkpoints/spatial_beats_ov1_local_spatial_run1/best.pt` 热启动。
每个 env var 都可 override。

```bash
# Route A — per-frame K-slot
./run_ov123_local_spatial_slot.sh

# Route B — K track queries
./run_ov123_local_spatial_track.sh

# Route C — per-class ACCDOA
./run_ov123_local_spatial_accdoa.sh
```

### 9.2 常用环境变量

```bash
GPUS=8
BATCH_SIZE=8
NUM_WORKERS=24
NUM_EPOCHS=20
LEARNING_RATE=1e-4
OV1_MANIFEST=/apdcephfs_cq10/.../ov1_foa.jsonl
OV2_MANIFEST=/apdcephfs_cq10/.../ov2_foa.jsonl
OV3_MANIFEST=/apdcephfs_cq10/.../ov3_foa.jsonl
INIT_CKPT=checkpoints/spatial_beats_ov1_local_spatial_run1/best.pt
RUN_ROOT=checkpoints/my_run_name
```

### 9.3 等价 torchrun 直调

```bash
torchrun --nproc_per_node=8 train_spatial_beats.py \
  --preset ov123_local_spatial_slot \
  --output-dir checkpoints/spatial_beats_ov123_local_spatial_slot \
  --init-from-spatial-ckpt checkpoints/spatial_beats_ov1_local_spatial_run1/best.pt \
  --ov1-manifest $OV1_MANIFEST --ov2-manifest $OV2_MANIFEST --ov3-manifest $OV3_MANIFEST \
  --batch-size 8 --num-workers 24 --num-epochs 20 --learning-rate 1e-4 \
  --distributed --ddp-find-unused-parameters
```

---

## 10. 实验设计

### 10.1 对照组

| 实验 | 数据 | Scheme | 备注 |
|------|------|--------|------|
| baseline-ov1 | ov1 | `local_spatial` | 已有 best.pt，作为热启动源 |
| route-A | ov1+ov2+ov3 | `local_spatial_slot` | 本次新建 |
| route-B | ov1+ov2+ov3 | `local_spatial_track` | 本次新建 |
| route-C | ov1+ov2+ov3 | `local_spatial_accdoa` | 本次新建 |

### 10.2 验证指标

每个 epoch 在 `valid` split 上报告：

- **class_acc** — matched-source class top-1（ACCDOA 时按阈值取 active cell）
- **angular_error_deg** — matched source 的方向角误差
- **distance_mae**
- **activity_f1** — per-frame 活跃 source 数的 F1
- clip aux head 的 `class_acc_clip` / `dir_deg_clip` / `dist_mae_clip`（回归 ov1 baseline）

### 10.3 期望与失败判据

- **success**：route-A/B/C 中至少有一条在 `class_acc ≥ baseline-ov1 class_acc × 0.9` 的前提下，
  angular_error_deg 相比 clip-level 单源基线在 ov2/ov3 split 上下降 ≥ 20%
- **loss 诊断红线**：
  - 若 `loss_activity` 在 3 epoch 后仍与随机猜测等价 → 数据 mask 对齐错了
  - 若 `loss_dir` 初期震荡但在 5 epoch 后不降 → 检查方向单位向量归一化与坐标系
  - ACCDOA 若 `loss_total` 长时间跟 distance 同量级 → `lambda_frame_activity` 需上调

### 10.4 实验执行顺序建议

1. 先跑 Route C（最稳，不带匹配）确认 fused + ACCDOA head 能收敛
2. 再跑 Route A（per-step 匹配，DDP 梯度图最复杂）——验证匹配稳定性
3. 最后跑 Route B（需要 track 级长程一致性，训练最重）

### 10.5 与 FSD50K 分类收敛问题的关系

BEATs 是 AudioSet 预训练，ov 合成数据的干声来自 FSD50K，因此 clip 级分类需要 event_cls
ckpt 预热。本路线的做法是：

- `class_finetuned_ckpt` 预加载 ov1 已训好的分类头权重
- `init_from_spatial_ckpt` 进一步把 ov1 `local_spatial` 的融合栈搬过来
- `lambda_clip_aux=0.1` 在训练期提供"持续的分类约束"，防止空间头把语义信号压坏

如果后续 `class_acc` 仍难收敛，可以：

- 暂时把 `lambda_clip_aux` 提到 0.3
- 或先单独跑一个短程 `ov123 local_spatial`（沿用老路径、不开 frame head）作为再热启动源

---

## 11. 本地验证 & 不变量

- 任何代码改动后必须通过：
  ```bash
  python3 -c "import ast; ast.parse(open('spatial_beats.py').read())"
  python3 -c "import ast; ast.parse(open('spatial_loss.py').read())"
  python3 -c "import ast; ast.parse(open('spatial_modules.py').read())"
  python3 -c "import ast; ast.parse(open('train_spatial_beats.py').read())"
  bash -n run_ov123_local_spatial_slot.sh
  bash -n run_ov123_local_spatial_track.sh
  bash -n run_ov123_local_spatial_accdoa.sh
  ```
  本地环境没有 torch，不得尝试 `import spatial_beats`，所有运行期验证只能到 GPU 节点上。
- 不变量：
  - `readout_scheme == "local_spatial"` 的执行路径、输出、权重加载顺序与新增代码前逐字节一致
  - `SpatialLossOutput` 与 `MonoTaskPredictionOutput` 的字段未增减
  - 原有 preset (`ov1`, `ov1_ast*`, `ov1_pretrunk_ast*`, `ov1_local_spatial`, `ov123_*` 老路) 的 CLI 行为不变
  - `extract_features` 对 `local_spatial` 路径返回的张量未变；新增 schemes 返回同形 fused 序列

---

## 12. 相关文件

- [spatial_beats.py](/apdcephfs_cq10/share_1603164/user/schmittzhu/code/unilm/beats/spatial_beats.py)
- [spatial_modules.py](/apdcephfs_cq10/share_1603164/user/schmittzhu/code/unilm/beats/spatial_modules.py)
- [spatial_loss.py](/apdcephfs_cq10/share_1603164/user/schmittzhu/code/unilm/beats/spatial_loss.py)
- [spatial_dataset.py](/apdcephfs_cq10/share_1603164/user/schmittzhu/code/unilm/beats/spatial_dataset.py)
- [train_spatial_beats.py](/apdcephfs_cq10/share_1603164/user/schmittzhu/code/unilm/beats/train_spatial_beats.py)
- [run_ov123_local_spatial_slot.sh](/apdcephfs_cq10/share_1603164/user/schmittzhu/code/unilm/beats/run_ov123_local_spatial_slot.sh)
- [run_ov123_local_spatial_track.sh](/apdcephfs_cq10/share_1603164/user/schmittzhu/code/unilm/beats/run_ov123_local_spatial_track.sh)
- [run_ov123_local_spatial_accdoa.sh](/apdcephfs_cq10/share_1603164/user/schmittzhu/code/unilm/beats/run_ov123_local_spatial_accdoa.sh)
