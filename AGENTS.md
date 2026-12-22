# VirTues-Xenium 项目说明

## 项目目标

本项目以 VirTues 为基础，为 Xenium 空间数据开发多模态表征模型。目标 tile 同时包含：

- H&E 形态图像
- DAPI 核染图像
- 多个蛋白 marker 强度图
- Xenium transcript 点及其空间坐标、gene 身份和质量分数
- 细胞实例与细胞核标签，供下游任务使用

研究目标是让模型在共同的组织坐标系中学习这些模态的空间关系和生物学关系。预训练计划参考 VirTues 的 masked reconstruction 和按 marker/空间拆分的注意力设计，并扩展到 H&E、DAPI 和 RNA。下游方向包括 cell phenotyping、microenvironment identification、region retrieval，以及在有明确训练目标后进行缺失模态预测。

这些是项目目标。不要把尚未实现的模型能力描述成当前已经具备的功能。

## 目标代码结构

```text
virtues/
  train_xe.py
  data/
    xe_types.py
    xe_datasets.py
    xe_collate.py
    xe_rna_rasterizer.py
  modules/
    xe_tokenizer.py
    xe_pretraining.py

configs/
  xe_pretraining_config.yaml

scripts/xe/
  build_tile_index.py
  partition_transcripts.py
  preprocess_tiles.py

xe/
  paired_points_estimate.py
  intensity_estimate.py
  point_picker/
```

各文件职责如下。

- `xe_types.py` 定义 `Transcripts`、`XeniumTile` 等数据类型和 shape/dtype 约定；当前 `XeniumTile` 只保存稀疏 transcripts、`tile_idx` 和 `mpp`。
- `xe_datasets.py` 根据 tile index 和 transcript Parquet 分区构造一个 `XeniumTile`。
- `xe_collate.py` 拼接每 tile 数量不同的稀疏 transcript 事件和 tile 分辨率信息。
- `xe_rna_rasterizer.py` 将稀疏 transcript 点 rasterize 为 gene-channel × macro-patch 图；当前 macro-patch 为 32×32 px。
- `xe_tokenizer.py` 提供 gene prior embedding 初始化；patch tokenization 和位置编码由 VirTues `MultiplexVirtuesEncoder` 负责。
- `xe_pretraining.py` 使用 `MultiplexVirtues` 做 RNA-only masked reconstruction，组织 gene-channel mask、decoder target 和重建损失。
- `train_xe.py` 读取配置并连接 Dataset、模型、优化器和训练循环。
- `configs/xe_pretraining_config.yaml` 保存数据路径、分辨率、tile/patch 尺寸、批大小和训练参数。
- `scripts/xe/` 中的脚本负责一次性或离线的 tile index 生成、transcript 分区和图像/标签预处理。
- `xe/` 保留配准估计、强度估计和交互式选点等研究工具。

## 数据与坐标约定

- 图像采用 channel-first 形状。H&E 为 `[3,H,W]`，DAPI 为 `[1,H,W]`，蛋白为 `[P,H,W]`。
- 各图像和 segmentation label 使用相同 tile 网格。若 tile 被边缘 padding，保留 `valid_pixel_mask` 或等价有效区域信息。
- transcript 坐标使用 tile-local 微米单位，顺序为 `(x,y)`。图像张量访问顺序仍为 `[channel,y,x]`。
- `gene_indices` 和 `protein_marker_indices` 是各自固定 vocabulary/embedding table 中的索引，不使用每个 tile 单独生成的编号。未映射项使用 `-1`。
- `qv` 保留 Xenium transcript 质量分数。筛选阈值由配置或明确的预处理步骤控制，避免在 Dataset 中静默丢弃事件。
- `cell_instance_mask` 和 `nucleus_mask` 是逐像素整数标签图；当前预训练 sample 不读取它们，下游可从 Zarr 按 `tile_idx` 读取。它们与预训练 reconstruction mask 含义不同，不能共用字段。
- 重采样 label mask 时使用最近邻插值。图像强度使用配置明确的插值和归一化方式。
- `XeniumTile` 保存对齐后的 tile 数据。RNA patch maps 和模型 tokens 在 rasterizer/tokenizer 阶段生成。

## 当前数据流程

当前全片索引配置为 128×128 pixel tile，来源 Xenium 分辨率为 0.2125 µm/px，tile index 中记录了行列、物理原点、有效区域和 tile index。每个 tile 对应的处理后图像保存在 `tile_arrays.zarr`，transcript 按空间 block 保存于 `transcripts_by_block/block_id=.../events.parquet`。

图像 Zarr 包含 H&E、Xenium 通道、细胞实例标签、细胞核标签和 `processed_tiles` 状态。当前预处理代码将 DAPI 放在 Xenium tile channel 的第一个位置，后续为蛋白 marker。运行时应读取 Zarr 属性中的通道名并核对顺序。

最近一次检查的 slide metadata 记录了 90,308 个 tile。transcript 分区 metadata 报告 77,056,936 个事件并标记 complete。具体 tile 是否已经写入图像 Zarr，要查询该 tile 的 `processed_tiles` 值。

数据根目录通过配置传入。不要在通用 Dataset 或模型代码中硬编码 `/home1`、`/yzyStorage` 等机器路径。

## 协作约定

- 开始修改前先检查 `git status` 和目标文件，保留用户正在进行的新增、修改和删除。
- 当前迁移中的文件可能未跟踪，旧路径可能显示为删除。不要自动恢复旧实现或清理这些变更。
- 保持 sample types 的唯一来源在 `xe_types.py`，Dataset 实现在 `xe_datasets.py`，避免重复定义。
- Dataset 负责读取和组装 tile。collate 负责 batch 结构。rasterizer 负责 RNA 点到局部图像的转换。tokenizer 负责模型向量化。pretraining 模块负责 mask 与重建目标。
- 在调试全片流程时优先使用有限 tile 范围。原始 Xenium 文件和大型派生 Zarr/Parquet 数据保留在数据目录，不加入 Git。
- 新代码优先遵循 VirTues 现有接口与依赖。确需改动 encoder 时，说明模态 token 结构、mask 结构和 decoder target 的变化。


## 训练实现进度

2026-12-22 当前 Xenium 侧为 RNA-only 分支：不输入 H&E/DAPI/protein，只保留稀疏 transcripts，并 rasterize 成 gene-channel × macro-patch 图后送入 `MultiplexVirtues`。

2026-12-20 已接通 Xenium 预训练的 IO、tokenizer、模型、损失和训练入口：

- `xe_datasets.py` 从 `tile_arrays.zarr` 和 transcript block Parquet 组装 `XeniumTile`，并生成边缘 tile 的 `valid_pixel_mask`。
- `xe_collate.py` 堆叠图像和标签，并拼接变长 transcript 事件，附带 `transcripts_counts`。
- `xe_rna_rasterizer.py` 将 transcript 点转成 active `(gene, patch)` token 的局部 `4x4` 直方图 `local_images`，以及对应的 `counts`、`qv_mean` 和 patch 坐标。
- `xe_tokenizer.py` 提供 `XeniumImageNormalizer` 和 RNA tokenizer；图像 patch projection 和 channel/position 编码由 VirTues encoder 负责。
- `xe_pretraining.py` 复用 VirTues 的 `MultiplexVirtuesEncoder` / `MultiplexVirtuesDecoder` 处理图像分支，`TransformerEncoder` 处理融合和 RNA decoder，并实现 masked image/RNA 重建与 `XeniumMaskedReconstructionLoss`。
- `train_xe.py` 读取 `configs/xe_pretraining_config.yaml`，支持 bf16/fp16、梯度累积、余弦学习率、周期 checkpoint 和续训。
- 训练入口支持按 32×32 tile 空间 block 留出验证集（`data.val_block_fraction`）、固定 mask seed 的验证评估，以及按 `val_loss` 保存 `checkpoint_best.pt` 和 early stopping。
- 图像归一化统计缓存在配置的 `data.normalization_stats`；缺失时由训练入口基于有限采样 tile 计算。
