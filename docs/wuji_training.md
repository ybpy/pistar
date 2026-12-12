# 天机双臂与 Wuji 灵巧手训练

在仓库根目录按 [环境安装说明](../README.md#base-environment-setup) 准备 PiStar 训练环境。JAX 训练入口支持本地 LeRobot v2.1 和 v3.0 数据。数据映射、机械臂差分和权重迁移参考 [wuji-openpi 的 be6b325 版本](https://github.com/wuji-technology/wuji-openpi/tree/be6b32540546fb4fdd274f5cc86a7f9a67148a4c)，并接入 PiStar 的任务文本和优势标签。

## 运行 15 Hz Sweep 案例

将 `HF_LEROBOT_HOME` 设为数据集的父目录。下列示例假设存在 `/data/lerobot/tianji_wuji_sweep_all61_15hz/meta/info.json`，且该文件中记录的帧率是 15。加载器按元数据中的实际帧率取样。

```bash
export HF_LEROBOT_HOME=/data/lerobot
CONFIG=pi05_tianji_wuji_sweep_all61_15hz
python scripts/compute_norm_stats.py --config-name "$CONFIG"
python scripts/train.py "$CONFIG" --exp-name sweep_15hz_run1
```

此案例用 π0.5 做全参数微调。每个样本取连续 50 步、每步 54 维的原始动作，归一化前不做差分。任务文本来自每条记录的 `task_index`，无需 `adv_ind`。使用 bfloat16、离散状态输入、256 个提示词元、全局批量 128、4 卡 FSDP 和 8 个数据加载进程。训练 2976 步，EMA 衰减为 0.9801，随机种子为 42。学习率计划和优化器沿用 `TrainConfig` 默认值。

在 [训练配置](../src/openpi/training/config.py) 中，`BASE_PARAMS` 默认为 `gs://openpi-assets/checkpoints/pi05_base/params`。使用本地基座时将它改成对应的 `params` 目录。加载器复用形状匹配的参数，只有名称匹配 `action_in_proj`、`action_out_proj` 或 `state_proj` 的形状冲突才会保留新模型的初始化值。其他形状冲突会报错。

## 数据字段

双臂的状态和动作均按「左臂 7、左手 20、右臂 7、右手 20」排列。各数据集的关节顺序和物理单位应一致。加载器不做角度单位换算。

| LeRobot 字段 | 内容 |
| --- | --- |
| `observation.state` | 单帧 54 维关节状态 |
| `action` | 单帧 54 维动作，由加载器按时间组成动作序列 |
| `observation.images.stereo_right` | 头部 RGB 图像，缺少此列时读取 `observation.images.cam_high` |
| `observation.images.cam_left_wrist` | 左腕 RGB 图像 |
| `observation.images.cam_right_wrist` | 右腕 RGB 图像 |
| `task_index` | 对应数据集任务表中的指令编号 |
| `adv_ind` | 仅 PiStar 优势条件训练需要，取值为 `positive`、`negative` 或 `none` |

## 其他训练配置

| 配置名 | 动作长度 | 训练目标 |
| --- | ---: | --- |
| `pi05_tianji_wuji_sweep_all61_15hz` | 50 | 保留原始动作 |
| `pi05_wuji_multi_54d` | 100 | π0.5 微调，双臂取相对当前状态的差值，手指保留绝对目标 |
| `pi05_star_wuji_multi_54d` | 100 | 同样的动作处理，额外使用 `adv_ind` 和 PiStar 训练时的标签丢弃 |

后两项默认读取 `$HF_LEROBOT_HOME/wuji`。如需联合训练多个采集批次，在 `config.py` 的 `_wuji_config` 中替换 `base_config`。加载器按各批次 `meta/info.json` 的 `codebase_version` 选择读取方式，支持同时使用 v2.1 和 v3.0 本地数据。各批次独立读取帧率和任务表，共用一套归一化统计量。

```python
base_config=DataConfig(
    prompt_from_task=True,
    lerobot_datasets=(
        LeRobotDataset("/data/lerobot/session_a", weight=0.6),
        LeRobotDataset("/data/lerobot/session_b", weight=0.4),
    ),
    multi_dataset_mode="weighted",
),
```

`concat` 按帧拼接并忽略权重。`weighted` 按数据集权重有放回抽样，权重非负且总和为 1。统计和训练均使用同一种抽样方式。单臂数据可在 `_wuji_config` 中设置 `arm_mode="single_left"` 或 `"single_right"`，同步调整 `arm_dof` 和 `hand_dof`。训练只读取启用侧腕部图像，另一侧图像被遮蔽。

切换配置或更改数据、关节布局、动作处理方式后，使用对应的 `CONFIG` 重新计算归一化统计量。可运行 `python -m pytest -q src/openpi/policies/wuji_policy_test.py` 检查字段映射、动作目标、采样权重和预训练参数迁移。
