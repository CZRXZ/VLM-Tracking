# VLM-Tracking

**开放语义目标的实时跟踪**

[English](README.md) · [快速体验](#快速体验) · [接入真机](#接入真机) · [输出格式](docs/data-format.md)

> 跟踪键盘左边的那只杯子。

把杯子移到键盘右边，再把另一个物体放到原处。你想跟住的，仍然是最初指定的那只杯子。

VLM-Tracking 把一句自然语言指令变成持续更新的目标轨迹。云端视觉语言模型只在开始时指认一次目标，随后本地 DINOv2 逐帧跟踪同一实例，无需持续上传视频。

## 从一句指令到三维坐标

| 步骤 | 系统如何工作 |
| --- | --- |
| **选定目标** | 利用 RGB-D 分割桌面物体，把编号全景和局部特写拼成一张图。云端 VLM 根据指令选出对应区域。 |
| **持续跟踪** | 本地视觉特征和外观记忆用于跨视角匹配。遮挡结束后，系统先复核身份，再恢复原跟踪 ID。 |
| **输出位置** | 每次确认目标后，输出跟踪 ID 和二维边界框；有有效深度时，还会给出相机坐标系下的三维表面点。可直接读取 JSONL 记录或保存画面叠图。 |

## 快速体验

使用 **Python 3.10+** 即可在 CPU 上运行内置离线示例，无需相机、API 密钥或模型权重。

```bash
git clone https://github.com/CZRXZ/VLM-Tracking.git
cd VLM-Tracking
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
vlm-tracking smoke
```

内置示例使用合成场景和预设响应。若要用官方 DINOv2 权重运行本地跟踪，见[回放指南](docs/quickstart.md#replay-with-dinov2)。

## 接入真机

连接提供对齐彩色图和深度图的 RealSense 相机，按[配置指南](docs/quickstart.md#connect-a-vision-model)设置视觉模型接口和 DINOv2 权重，然后运行：

```bash
python -m pip install -e ".[realsense]"
vlm-tracking live --query '跟踪键盘左边的那只杯子' \
  --allow-cloud-frame --weights /path/to/dinov2_vits14_pretrain.pth \
  --device cuda --max-frames 300
```

`--allow-cloud-frame` 允许程序把首帧 RGB 候选拼图和指令发送给你配置的服务商。深度数据和后续跟踪画面留在本地。

<img src="docs/assets/wrist-camera-rgb.png" width="440" alt="腕部 RealSense 相机实拍，夹爪两指之间可见棋盘标定板">

*项目手眼标定时，腕部 RealSense 相机采集的原始 RGB 画面。*

[安装与回放](docs/quickstart.md) · [RGB-D 与 JSONL 格式](docs/data-format.md) · [Apache-2.0 许可证](LICENSE) · [第三方说明](THIRD_PARTY_NOTICES.md)
