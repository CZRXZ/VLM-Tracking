# VLM-Tracking｜开放语义目标的实时跟踪

**用一句话选中目标。接下来，跟住同一个物体。**

[English](README.md) · [重放马克杯序列，无需 API 密钥](#本地回放) · [接入自己的 RGB-D 数据](docs/quickstart_CN.md#换成自己的录制) · [实验结果](docs/experiments/results_CN.md)

## 遮挡后找回同一只杯子

> 找到桌上的马克杯。

| 第 0 帧 · 画面中央 | 第 12 帧 · 完全遮挡 | 第 26 帧 · 移到左上方 |
| :---: | :---: | :---: |
| ![画面中央的青绿色马克杯被框出，轨迹 ID 为 1](docs/assets/opvp-000.png) | ![马克杯被遮住，画面中不再显示目标框](docs/assets/opvp-012.png) | ![马克杯在左上方重新出现，轨迹 ID 仍为 1](docs/assets/opvp-026.png) |

*原版 OPVP 的 MuJoCo 仿真实验。杯子在完全遮挡期间被移到了左上方。遮挡期间，跟踪器停止输出目标框；到第 26 帧，它已在新位置找回这只杯子，轨迹 ID 仍为 1。*

VLM-Tracking 是从 OPVP 中独立出来的感知模块。你可以用自然语言描述桌上的一个物体，不必先从固定类别表里选一个标签。云端视觉语言模型（VLM）负责指认目标，之后由本地 DINOv2 逐帧跟踪。深度数据和后续视频帧留在本地。

## 为什么选中的是 3 号，跟踪的却是 ID 1？

下图来自同一组实验。上半部分保留了物体之间的位置关系，下半部分把五个候选区域分别放大。模型根据指令选中了 **3 号区域**，也就是那只青绿色马克杯。

<p align="center">
  <img src="docs/assets/opvp-candidates.jpg" width="480" alt="同组 MuJoCo 实验的候选拼图。上方是编号全景，下方是五张局部特写，3 号为马克杯。">
</p>

**区域编号只对应这一帧，轨迹 ID 则贯穿这次跟踪。** 本地程序取出 3 号区域在首帧中的掩膜，用它建立轨迹 1。杯子换了位置，程序也不需要再问云端「哪一个是杯子」。

### 从一句指令到逐帧坐标

![原理示意：云端 VLM 选中 3 号区域，本地跟踪器用 DINOv2 特征持续跟踪这只杯子，轨迹 ID 为 1。](docs/assets/opvp-pipeline-zh.svg)

1. **在桌面上分出候选。** 本地程序用对齐的彩色图和深度图估计桌面，分出物体轮廓，再把编号全景和候选特写拼成一张 RGB 图。
2. **让云端选一次。** 只有明确启用云端指认，程序才会发送这张拼图和指令。模型可以选中一个区域、请求澄清，或回答没找到。只有通过校验的唯一选择才会启动跟踪。
3. **在本地核对身份。** 跟踪器将当前候选的 DINOv2 特征与已保存的外观特征比对，再用首帧中的颜色、轮廓和可用纹理复核。未确认的观测不会写入记忆，也不会被当成当前位置输出。

## 本地回放

直接重放首页这组 **36 帧马克杯序列**。首帧掩膜已经选好杯子，用 CPU 即可运行，不需要 API 密钥、相机或仿真器。

准备 Python 3.10+。以下命令使用 Bash；Windows 用户可直接使用 [PowerShell 步骤](docs/quickstart_CN.md#windows-powershell)。

```bash
git clone https://github.com/CZRXZ/VLM-Tracking.git
cd VLM-Tracking
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

把官方 [DINOv2 ViT-S/14 权重](https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth) 保存到仓库根目录，保留原文件名。下载 [36 帧马克杯序列](https://github.com/CZRXZ/VLM-Tracking/releases/download/v0.1.0-alpha.2/opvp-mug-rgbd-36.zip)（48.5 MiB），解压到仓库根目录下新建的 `mug/` 文件夹。[发布页](https://github.com/CZRXZ/VLM-Tracking/releases/tag/v0.1.0-alpha.2)附有压缩包校验值。

```bash
vlm-tracking replay mug/observations.npz \
  --initial-mask mug/initial_mask.npz \
  --weights ./dinov2_vits14_pretrain.pth --device cpu \
  --output mug-tracks.jsonl --overlays mug-overlays
```

### 杯子重现后，跟踪器什么时候恢复输出？

打开 `mug-overlays/000012.png` 和 `mug-overlays/000026.png`。在公开版 alpha.2 的 CPU 回放中，杯子在第 12–23 帧被完全遮挡，第 24 帧重新出现。连续两次身份复核通过后，跟踪器在第 26 帧用绿色掩膜标出了左上方的杯子。上方三张图保留的是原版 OPVP 的标注样式。

以下节选自 `mug-tracks.jsonl`，仅保留关键字段，三维坐标四舍五入到毫米：

```jsonl
{"frame_id":12,"target":{"track_id":1,"state":"lost","roi_xyxy":null,"point_camera_m":null}}
{"frame_id":26,"target":{"track_id":1,"state":"tracked","event":"reacquired","roi_xyxy":[218,64,395,210],"point_camera_m":[-0.101,-0.098,0.589]}}
```

- **现在能不能用这个位置？** 先看 `state`。`lost` 时即使保留了原 ID，也没有可用的框和三维点。`reacquired` 是恢复跟踪时发生的事件。
- **坐标表示什么？** `roi_xyxy` 是像素框；深度有效时，`point_camera_m` 是相机坐标系下估计的可见表面点，单位为米。它不代表物体中心或完整位姿。

## 改用一句话指定目标

打开[视觉模型接入指南](docs/quickstart_CN.md#接入视觉模型)，按需复制含服务商配置和密钥输入的完整命令。下面只展示回放部分：沿用马克杯序列，把 `--initial-mask` 换成 `--query` 和 `--allow-cloud-frame` 即可：

```bash
vlm-tracking replay mug/observations.npz \
  --query '找到桌上的马克杯。' --allow-cloud-frame \
  --weights ./dinov2_vits14_pretrain.pth --device cpu
```

这次会把首帧 RGB 候选拼图和指令发给你选择的服务商，可能产生费用。之后的跟踪不再调用 VLM。换成[自己的录制](docs/quickstart_CN.md#换成自己的录制)时，确保首帧中目标可见、桌面清晰，彩色图和深度图已对齐。

## 遮挡之后，记忆有多大作用？

在原版 OPVP v2 的腕部视角仿真实验中，目标重现 27 次，完整配置成功恢复了 **26 次**。冻结记忆写入后，成功恢复了 **23 次**。左图来自另一组配对实验，各方法所用的传感器输入不同。

| [方法对比 · 18 条序列](docs/experiments/results_CN.md#方法对比) | [组件消融 · 36 条序列](docs/experiments/results_CN.md#组件消融) |
| :---: | :---: |
| [![三种仿真场景变化下 OPVP 与 SAM 2.1 的跟踪结果](docs/experiments/figures/comparison-zh.png)](docs/experiments/results_CN.md#方法对比) | [![七种配置的可见帧正确率、遮挡误确认与恢复次数](docs/experiments/figures/ablation-zh.png)](docs/experiments/results_CN.md#组件消融) |

[查看 MuJoCo 实验结果、计分规则与 MATLAB 绘图脚本](docs/experiments/results_CN.md)

[入门指南](docs/quickstart_CN.md) · [8 帧自检](docs/quickstart_CN.md#八帧自检) · [输入与输出格式](docs/data-format.md) · [身份复核机制](docs/identity-policy.md) · [Apache-2.0](LICENSE) · [场景素材署名](THIRD_PARTY_NOTICES.md#simulation-images)
