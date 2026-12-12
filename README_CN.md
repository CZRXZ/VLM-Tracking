# VLM-Tracking

**OPVP · 开放语义目标的实时跟踪**

[English](README.md) · [快速体验](#本地回放) · [输入输出格式](docs/data-format.md)

> 找到桌上的马克杯。

VLM-Tracking 是我们从 OPVP 中独立开源的**感知模块**。用一句话指定目标，视觉语言模型只在开始时指认一次。随后，本地 DINOv2 在 RGB-D 序列中逐帧跟踪同一物体，无需持续上传视频。

## 遮挡后找回同一只杯子

| 第 0 帧 · ID 1 | 第 12 帧 · 完全遮挡 | 第 26 帧 · ID 1 |
| :---: | :---: | :---: |
| ![MuJoCo 仿真中，OPVP 框出画面中央的青绿色马克杯](docs/assets/opvp-000.png) | ![遮挡物完全挡住马克杯，OPVP 停止输出目标框](docs/assets/opvp-012.png) | ![马克杯在画面左侧重现，OPVP 恢复跟踪 ID 1](docs/assets/opvp-026.png) |

我们在 MuJoCo 中模拟了一个场景：马克杯被完全挡住，随后在遮挡物后方换了位置。遮挡期间，OPVP 暂停输出目标框。到第 26 帧，它已在画面左上方找回这只杯子，跟踪 ID 仍为 **1**。

## 一句话选中目标

同组实验中，我们把编号全景和五张候选区域特写拼成下图，交给视觉语言模型。模型选中了 **3 号区域** 的青绿色马克杯。这个编号用来选取初始掩膜，本地跟踪器为它分配的轨迹 ID 是 **1**。

<p align="center">
  <img src="docs/assets/opvp-candidates.jpg" width="480" alt="OPVP 的 MuJoCo 仿真候选图，五个区域中 3 号是青绿色马克杯">
</p>

每次确认目标后，OPVP 输出跟踪 ID 和二维边界框。深度有效时，还会输出相机坐标系下的三维表面点。

![原理示意：云端 VLM 选中候选区域 3，本地跟踪器利用 DINOv2 特征跟踪这只杯子，轨迹 ID 为 1。](docs/assets/opvp-pipeline.svg)

*原理示意：云端 VLM 只接收首帧 RGB 候选拼图和指令，深度数据和后续帧始终留在本地。*

## 本地回放

准备 **Python 3.10+** 和官方 [DINOv2 ViT-S/14 权重](https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth)。在运行 `replay` 前，把权重文件放到克隆后的仓库根目录。示例用首帧掩膜指定目标，可直接在 CPU 上运行，无需 API 密钥。

```bash
git clone https://github.com/CZRXZ/VLM-Tracking.git
cd VLM-Tracking
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
vlm-tracking make-example example
vlm-tracking replay example/observations.npz \
  --initial-mask example/initial_mask.npz \
  --weights ./dinov2_vits14_pretrain.pth --device cpu \
  --output tracks.jsonl --overlays overlays
```

`make-example` 在本地生成一段与上图仿真实验不同的示例序列。回放后，打开 `tracks.jsonl` 查看逐帧状态和坐标，或在 `overlays/` 查看标注画面。

换成[自己的 RGB-D 序列](docs/data-format.md#offline-rgb-d)时，可以提供首帧掩膜，也可以[用自然语言指定目标](docs/quickstart.md#connect-a-vision-model)。启用 `--allow-cloud-frame` 后，程序只向配置的服务商发送初始 RGB 候选图和指令。

[回放指南](docs/quickstart.md) · [身份复核机制](docs/identity-policy.md) · [Apache-2.0](LICENSE) · [场景素材署名](THIRD_PARTY_NOTICES.md#simulation-images)
