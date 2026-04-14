# BEATs / Spatial-BEATs 0410 工作记录

本文档总结 2026-04-10 这轮关于 Spatial-BEATs、FOA 数据、BEATs 事件分类、空间分支设计与训练脚本的全部关键上下文，方便交给另一个模型继续检查。

## 1. 总体目标

目标是基于 BEATs 构建一个能处理 FOA 音频的 Spatial-BEATs：

- 输入是 FOA 四声道音频，模拟数据存储顺序为 `[W, Y, Z, X]`。
- 最终希望得到可以输给 LLM 的 spatial tokens。
- 当前优先级不是 LLM，而是先让 encoder 在 ov1 单源数据上同时具备事件分类能力和空间定位能力。
- 数据来自 `/apdcephfs_cq10/share_1603164/user/schmittzhu/data/metadata/ov1_foa.jsonl`，后续还有 `ov2_foa.jsonl`、`ov3_foa.jsonl`。
- 标签最终使用 `/apdcephfs_cq12/share_302080740/user/schmittzhu/data/fsd50k/FSD50K.ground_truth/final_vocabulary.csv`，当前类别数为 65。

## 2. 数据与坐标相关结论

已确认的关键点：

- 模拟 FOA 音频文件存储顺序是 DCASE/FUMA 风格 `[W, Y, Z, X]`。
- 模型内部计算 spatial cue 时应该转成 `[W, X, Y, Z]`。
- `SpatialBEATsPreprocessor` 已经加入 `_reorder_dcase_wyzx_to_wxyz()`，把输入 `[W,Y,Z,X]` 转成内部 `[W,X,Y,Z]`。
- 用 FOA 数据直接算 IV 粗 azimuth 时，实验中 `atan2(+x,+y)` 在 1k 条上表现最好。这个现象之前让人怀疑坐标系，但更核心的训练问题后来集中到模型结构和 BEATs 语义迁移上。
- 用户的 ov1 数据已经整理好，manifest 内有 `split` 字段。训练、valid、test 通过 `train/valid/test` split 划分。
- 训练和推理时最长按 20s，超过截断；batch 内可变长度由 collate padding 和 `clip_duration_seconds/target_num_steps` 处理。

## 3. 早期 Spatial-BEATs 方案与问题

最初方案尝试过：

- `fixed_slot`：固定 K 个 slot 的预测头，配 matching 和 activity/class/azi/ele/dist loss。
- `mono_ast`：后 trunk 的 single-source task-token readout，输出 class / direction / distance。
- `pretrunk_ast`：把 distance / DoA / class task tokens 放到 BEATs trunk 前，类似 Spatial-AST/BAT 的 task token 思路。

主要失败表现：

- 多个 run 中 total loss 有时下降，但 `azi/ele` 基本不动。
- class 能力也不稳定，空间分支很难收敛。
- `pretrunk_ast` 曾经出现 DDP unused parameter 错误，因为某些分支参数没有参与当前 loss，后续通过冻结未用分支或 `find_unused_parameters` 思路处理。

典型日志：

```text
[Epoch 0] train: {'loss_total': 35.4775, 'loss_activity': 0.5503, 'loss_azi': 5.9033, 'loss_ele': 4.5695, 'loss_dist': 0.6497, 'loss_cls_aux': 2.6883, 'loss_temp': 0.0077}
[Epoch 0] val:   {'loss_total': 35.8775, 'loss_activity': 0.5630, 'loss_azi': 5.8994, 'loss_ele': 4.5650, 'loss_dist': 0.6465, 'loss_cls_aux': 2.7140, 'loss_temp': 0.0005}
```

另一个修过 channel 后的 run：

```text
[Epoch 0] val: {'loss_total': 34.8984, 'loss_activity': 0.5585, 'loss_azi': 5.8970, 'loss_ele': 4.5694, 'loss_dist': 0.6417, 'loss_cls_aux': 2.5662, 'loss_temp': 0.0004}
[Epoch 4] val: {'loss_total': 32.7746, 'loss_activity': 0.5474, 'loss_azi': 5.9003, 'loss_ele': 4.5614, 'loss_dist': 0.6430, 'loss_cls_aux': 2.2496, 'loss_temp': 0.0004}
```

解释：total loss 下降主要来自 class aux 下降，`azi/ele/dist` 没有真正收敛。

## 4. 已发现并修过的重要 bug / 设计问题

### 4.1 输入值域与 BEATs 不匹配

原始 BEATs 的 preprocess 是 Kaldi fbank，并做：

```python
fbank = (fbank - 15.41663) / (2 * 6.55582)
```

早期 `SpatialBEATsPreprocessor` 使用 STFT mel 后直接 `log()`，值域和 BEATs patch embedding 预训练分布不匹配。

已改动：

- 加入 `waveform_scale = 2**15`。
- 加入 `fbank_mean = 15.41663`、`fbank_std = 6.55582`。
- `normalize_logmel=True` 时执行 `(logmel - mean) / (2 * std)`。

### 4.2 pretrunk task tokens 被 BEATs pos_conv 污染

BEATs encoder 的 `pos_conv` 是 Conv1d，早期把 task tokens 和 audio patches 拼一起送进去，会让 task token 与邻近 audio patch 通过卷积混合。

已改动：

- `encode_patches_with_pretrunk_task_tokens()` 中只对 audio patch 部分应用 `pos_conv`。
- task tokens 绕过 `pos_conv` 后再拼回去参与 self-attention layers。

### 4.3 FOA channel 顺序

早期没有正确处理 `[W,Y,Z,X]` 到 `[W,X,Y,Z]` 的重排。

已改动：

- `SpatialBEATsPreprocessor._reorder_dcase_wyzx_to_wxyz()`。
- `train_beats_event_classifier.py` 的 `foa4_fusion` 也按 `[W,X,Y,Z]` 返回。

### 4.4 7ch patch adapter / early fusion 问题

最早的 7ch 输入方案相当于让随机 adapter 直接扰动 pretrained BEATs patch input，训练很不稳定。

后来改成：

- base path: `W_logmel -> original single-channel BEATs patch embedding`。
- spatial delta path: `7ch FOA feature -> spatial adapter -> delta_patch_tokens`。
- `patch_tokens = base_patch_tokens + delta_patch_tokens`。

但这条线在空间监督上仍然不可靠，可能因为空间细节经过 BEATs trunk 后仍然被语义化/平滑掉。

## 5. 纯 BEATs 事件分类基线

为了确认 BEATs 在用户数据上的事件分类能力，新增了 `train_beats_event_classifier.py`。

用途：

- 不使用 Spatial-BEATs 的 spatial adapter/readout。
- 用 FOA 的 W channel 和原始 BEATs preprocess 训练 65 类事件分类。
- 验证 BEATs semantic branch 在当前数据上是否有效。

结构：

- `BEATsEventClassifier`
- `beats.extract_features(waveform, padding_mask)`
- mean-pool valid tokens
- `classifier = nn.Linear(cfg.encoder_embed_dim, num_classes)`

支持：

- `--channel-mode w/y/z/x/mean4/sum4/foa4_fusion`
- `--unfreeze-top-layers N`
- `--unfreeze-all-beats`
- DDP / torchrun
- checkpoint / resume / best 保存

重要 bug 修复：

- 4ch waveform 的 `length` 不能用 `wav.numel()`，应该用 `wav.shape[-1]`。
- `collate_batch` 已经按 `[B,4,T]` 正确 padding。

已有 W channel head-only 结果：

```text
[BEATsCls] trainable=49985 total=90361777
[Epoch 0] train: {'loss_cls': 1.4171, 'class_acc': 0.6443, 'count': 182000.0}
[Epoch 0] val:   {'loss_cls': 1.4618, 'class_acc': 0.5990, 'count': 9600.0}
[Epoch 1] train: {'loss_cls': 0.9753, 'class_acc': 0.7317, 'count': 182000.0}
[Epoch 1] val:   {'loss_cls': 1.3971, 'class_acc': 0.6150, 'count': 9600.0}
[Epoch 2] train: {'loss_cls': 0.8813, 'class_acc': 0.7547, 'count': 182000.0}
[Epoch 2] val:   {'loss_cls': 1.3991, 'class_acc': 0.6114, 'count': 9600.0}
```

结论：

- W channel + BEATs 原生 preprocess 能很快得到约 60% valid acc。
- 这说明 BEATs semantic capability 是可用的。
- 单纯把 FOA4 直接用于随机 fusion 会更慢且初始 acc 很低，因为需要对 4 个声道分别算 fbank，且随机 4ch fusion 会破坏 BEATs pretrained input distribution。

## 6. 当前新的架构方向

当前判断：

- 不应该再强行让 7ch 空间输入直接进 BEATs trunk 学空间。
- 更稳妥的结构是：

```text
W channel -> BEATs semantic branch -> semantic temporal tokens
WXYZ + IV/SLASA-lite -> local spatial encoder -> spatial temporal tokens
semantic tokens + spatial tokens -> fusion -> prediction / LLM tokens
```

设计理由：

- BEATs 已经证明可以在 W channel 上提供事件语义。
- DOA/距离更依赖局部多通道相位/强度差，应该让专门的 spatial encoder 学。
- 参考 `/apdcephfs_cq10/share_1603164/user/schmittzhu/code/DCASE2024_seld_baseline/paper_3d_seld` 的思路：使用 CNN/ResNet/Conformer/MLP head 分支处理 DOA/SDE，而不是把所有东西压到一个 BEATs trunk 里。

## 7. 新增 local spatial 分支代码

### 7.1 `spatial_modules.py`

新增 `LocalSpatialEncoder`：

```text
Input:
  foa_feat: [B, 7, T_f, F]
  channel: [W, X, Y, Z, IVx, IVy, IVz]

CNN:
  Conv2d(7, 64, 3, padding=1)
  GroupNorm + GELU
  Conv2d(64, 128, 3, stride=(1,2), padding=1)
  GroupNorm + GELU
  Conv2d(128, D_s, 3, stride=(1,2), padding=1)
  GroupNorm + GELU

Frequency pooling:
  mean over F

Temporal attention:
  TransformerEncoder layers

Output:
  spatial_tokens: [B, T_f, D_s]
```

新增 `LocalSpatialPredictionHeads`：

```text
Input:
  fused_tokens: [B, T_s_max, D]
  padding_mask: [B, T_s_max]
  active_window_mask: [B, T_s_max]

Pooling:
  class attention pool
  spatial attention pool

Output:
  task_tokens: [B, 2, D]
  MonoTaskPredictionOutput:
    pred_class_logits: [B, num_classes]
    pred_direction: [B, 3]
    pred_distance: [B, 1]
```

为了保留 finetuned class 能力，做了特殊初始化：

- `class_score.weight/bias = 0`
- `spatial_score.weight/bias = 0`
- 初始时 attention pooling 等价于均匀 mean-pool。
- class 分支是 `mean/attention pool -> Linear`，不额外加 LayerNorm，尽量贴近 `train_beats_event_classifier.py` baseline。

### 7.2 `spatial_beats.py`

新增 config：

```python
self.local_spatial_dim = 256
self.local_spatial_layers = 2
self.local_spatial_heads = 4
self.local_spatial_dropout = 0.1
self.local_spatial_proj_scale_init = 0.05
```

新增 `readout_scheme="local_spatial"`：

```text
foa_feat [B,7,T_f,F]
W-only base path -> BEATs trunk -> semantic embeddings [B,T_s,D]
local spatial encoder -> [B,T_f,D_s]
TemporalResampler -> [B,T_s,D_s]
Linear(D_s,D) small-scale init -> local_update [B,T_s,D]
fused_embeddings = LayerNorm(semantic_embeddings + local_update)
LocalSpatialPredictionHeads(fused_embeddings) -> mono_prediction_output
projector(fused_embeddings) -> llm_spatial_tokens
```

新增 `build_local_spatial_fusion()`，集中处理 local spatial tokens 的 resample、projection、fusion 和 prediction。

`SpatialBEATsOutput` 新增字段：

- `local_spatial_tokens: Optional[Tensor]`
- `fused_spatial_embeddings: Optional[Tensor]`

## 8. 接入 finetuned class checkpoint

用户提出希望把之前 finetune 过的 class checkpoint 接进来，让初始 class 能力更好。

新增 `SpatialBEATs.load_event_classifier_checkpoint()`：

支持加载 `train_beats_event_classifier.py` 保存的 checkpoint：

```text
beats.patch_embedding.weight -> patch_embedding.proj.weight
beats.patch_embedding.bias   -> patch_embedding.proj.bias
beats.layer_norm.*           -> layer_norm.*
beats.post_extract_proj.*    -> post_extract_proj.*
beats.encoder.*              -> encoder.*
classifier.weight            -> local_spatial_prediction_heads.class_head.weight
classifier.bias              -> local_spatial_prediction_heads.class_head.bias
```

加载日志验证：

```text
[SpatialBEATs] Loading event classifier checkpoint from checkpoints/beats_ov1_event_cls_head_only/best.pt
[SpatialBEATs] Loaded event classifier keys=204 missing_after_partial_load=79 unexpected=0
loaded checkpoints/beats_ov1_event_cls_head_only/best.pt
```

当前默认 class checkpoint：

```text
checkpoints/beats_ov1_event_cls_head_only/best.pt
```

注意：

- 曾尝试读取 `checkpoints/beats_ov1_cls_w_sweep_bs16_v1/01_head_only/best.pt`，出现：

```text
RuntimeError: PytorchStreamReader failed reading file data/15: file read failed
```

所以默认先用可正常读取的 `beats_ov1_event_cls_head_only/best.pt`。

## 9. `train_spatial_beats.py` 新增 preset 和参数

新增 preset：

```text
ov1_local_spatial
```

默认配置：

```python
batch_size = 8
num_workers = 4
num_epochs = 20
learning_rate = 1e-4
weight_decay = 0.05
freeze_trunk_in_stage1 = True
unfreeze_full_trunk = False
train_patch_embedding_in_stage1 = False
train_spatial_adapter_in_stage1 = False
freeze_projector_by_default = True
best_metric_name = "azi_mae_deg"
minimize_best_metric = True
```

loss：

```python
cfg.loss.supervision_mode = "mono_ast"
cfg.loss.lambda_cls_aux = 1.0
cfg.loss.lambda_direction = 12.0
cfg.loss.lambda_dist = 2.0
cfg.loss.lambda_activity = 0.0
cfg.loss.lambda_azi = 0.0
cfg.loss.lambda_ele = 0.0
cfg.loss.lambda_temp = 0.0
```

新增命令行参数：

```text
--class-finetuned-ckpt
```

默认在 `ov1_local_spatial` 中设置：

```python
cfg.class_finetuned_ckpt = "checkpoints/beats_ov1_event_cls_head_only/best.pt"
```

如果传其他路径，会覆盖默认；如果传空字符串，则不加载 class finetune checkpoint。

## 10. 运行 local spatial 实验

推荐先跑：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 --master_port=29531 \
  train_spatial_beats.py \
  --preset ov1_local_spatial \
  --distributed \
  --batch-size 8 \
  --num-workers 4 \
  --num-epochs 20 \
  --output-dir checkpoints/spatial_beats_ov1_local_spatial_clsinit_run1
```

如果有更好的事件分类 checkpoint：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 --master_port=29531 \
  train_spatial_beats.py \
  --preset ov1_local_spatial \
  --distributed \
  --batch-size 8 \
  --num-workers 4 \
  --num-epochs 20 \
  --output-dir checkpoints/spatial_beats_ov1_local_spatial_clsinit_run1 \
  --class-finetuned-ckpt path/to/better/best.pt
```

## 11. 事件分类 unfreeze sweep 脚本修复

用户在跑 W channel sweep 时遇到：

```text
./run_beats_ov1_event_cls_unfreeze_sweep.sh: line 53: freeze-top-layers: command not found
```

当前文件中看到的是 `--unfreeze-top-layers`，但报错很像某次运行中的脚本断行或复制导致 `--un` 丢失、参数被 shell 当命令。

已重写 `run_beats_ov1_event_cls_unfreeze_sweep.sh`，不再跑 head/top4/top12，只跑：

- `01_top8`
- `02_full`

默认参数：

```bash
GPUS=${GPUS:-8}
BATCH_SIZE=${BATCH_SIZE:-8}
NUM_WORKERS=${NUM_WORKERS:-4}
RUN_ROOT=${RUN_ROOT:-checkpoints/beats_ov1_event_cls_top8_full}
CHANNEL_MODE=${CHANNEL_MODE:-w}
MASTER_PORT=${MASTER_PORT:-29501}
BASE_CLASS_CKPT=${BASE_CLASS_CKPT:-checkpoints/beats_ov1_event_cls_head_only/best.pt}
TOP8_EPOCHS=${TOP8_EPOCHS:-10}
FULL_EPOCHS=${FULL_EPOCHS:-10}
TOP8_LR=${TOP8_LR:-5e-5}
FULL_LR=${FULL_LR:-1e-5}
```

流程：

```text
01_top8:
  resume model-only from BASE_CLASS_CKPT if it exists
  --unfreeze-top-layers 8

02_full:
  resume model-only from RUN_ROOT/01_top8/best.pt
  --unfreeze-all-beats
```

已执行：

```bash
bash -n run_beats_ov1_event_cls_unfreeze_sweep.sh
```

语法通过。

W channel 运行命令：

```bash
CHANNEL_MODE=w GPUS=8 BATCH_SIZE=8 MASTER_PORT=29541 \
RUN_ROOT=checkpoints/beats_ov1_cls_w_top8_full_v1 \
./run_beats_ov1_event_cls_unfreeze_sweep.sh
```

指定其他起点：

```bash
BASE_CLASS_CKPT=path/to/best.pt CHANNEL_MODE=w GPUS=8 BATCH_SIZE=8 MASTER_PORT=29541 \
RUN_ROOT=checkpoints/beats_ov1_cls_w_top8_full_v1 \
./run_beats_ov1_event_cls_unfreeze_sweep.sh
```

## 12. 当前可验证状态

已做过的检查：

```bash
/usr/bin/python3 -m py_compile spatial_modules.py spatial_beats.py train_spatial_beats.py
```

通过。

`train_spatial_beats.py --help` 中已经包含：

```text
--preset ... ov1_local_spatial
--class-finetuned-ckpt CLASS_FINETUNED_CKPT
```

用 `spur` 环境做过 local spatial forward smoke test，小模型能跑：

```text
spatial_embeddings: torch.Size([2, 2, 64])
local_spatial_tokens: torch.Size([2, 2, 32])
pred_direction: torch.Size([2, 3])
temporal_padding_mask: torch.Size([2, 2])
```

注意：工具 shell 中 `python` 不在 PATH，使用 `/usr/bin/python3` 做语法检查；`/data/home/schmittzhu/miniconda3/envs/spur/bin/python` 有 torch，可用于模型加载测试。

## 13. 需要 Claude / 后续检查的重点

建议重点检查：

1. `LocalSpatialEncoder` 是否足够表达 DOA。当前是 CNN + TransformerEncoder，还不是完整 Conformer/CRNN；如果空间仍不收敛，可以换成 DCASE paper_3d_seld 风格的 ResNetConformerBackbone。
2. `fused_embeddings = LayerNorm(semantic + local_update)` 是否会轻微破坏 class checkpoint。现在 local projection 小尺度初始化、class pooling 均匀初始化，理论上初始破坏较小。
3. `SpatialBEATs` 的 W branch 是否和 `train_beats_event_classifier.py` 完全一致。当前 SpatialBEATs 使用自实现 STFT mel + BEATs 常数归一化，不是原始 Kaldi fbank，因此即使加载 class checkpoint，也可能与 classifier baseline 有 front-end 差异。
4. 是否应该进一步把 `train_beats_event_classifier.py` 的原始 BEATs preprocess 路径嵌入 SpatialBEATs semantic branch，完全复用 W-class checkpoint 的输入分布。
5. `ov1_local_spatial` 目前冻结 BEATs trunk，只训练 local spatial encoder 和 heads。如果空间 loss 下降但 class 不稳，可以考虑先冻结 class head，或者调低 local spatial update scale；如果空间不动，则需要更强的 spatial-only supervision 或更贴近 SELD 的 spatial branch。
6. 如果出现 DDP unused parameter，优先确认 `readout_scheme="local_spatial"` 时没有未参与 loss 但仍 `requires_grad=True` 的旧分支参数。

## 14. 简短问答记录

Q: 为什么不用 Linear，为什么要 decoder / slot query decoder？

A: 老师的意思是 BEATs 后面只要提供 decode 作用，不一定要 cross-attention decoder。只要能预测空间监督、让 loss 回传训练前面的 BEATs/encoder，后面可以是 transformer / fixed heads / shallow readout。slot query decoder 不是必须。

Q: K=4 多源 slot 怎么聚合？

A: 如果最终主要给 LLM spatial tokens，训练时的 K=4 slot 只是辅助监督，不必把 slot 输出作为最终 token。后续转向 ov1 单源后，先抛弃多源 matching，改用 single-source class/direction/distance。

Q: 角度直接分类是否合理？

A: 角度分类有问题，因为相邻角度惩罚不连续。后来改过 soft/circular angular loss 思路，但实际仍不收敛。现在 local_spatial 分支复用 `mono_ast` 的 Cartesian direction cosine loss，避免 azimuth/elevation bin CE。

Q: 为什么 4ch FOA event classification 比 W 慢很多、初始 acc 低？

A: `foa4_fusion` 对 4 个声道分别算 BEATs fbank，CPU 前端开销约 4 倍；随机 4ch fusion 还会破坏 BEATs 预训练输入分布，所以初始 acc 很低。更合理的是 W semantic branch + 独立 spatial branch。

Q: 现在是不是应该用 W-BEATs class 信息 + WXYZ/IV 空间信息 fusion？

A: 是。当前实现就是这个方向：W path 保留 BEATs semantic，local spatial encoder 从 7ch FOA features 学 DOA/距离，再晚期 fusion。

