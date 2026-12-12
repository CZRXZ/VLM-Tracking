# 从一段 RGB-D 录制开始

[返回首页](../README_CN.md) · [English](quickstart.md)

先决定怎样选中目标。两条路线使用同一个本地跟踪器，区别在于首帧。

| 如果你想…… | 选择方式 | 哪些内容会发给服务商 |
| --- | --- | --- |
| 先看本地跟踪，或已有目标掩膜 | `--initial-mask` | 不发送图像或指令 |
| 用一句话选物体 | `--query` 加 `--allow-cloud-frame` | 首帧 RGB 候选拼图和指令，含你提供的补充说明 |

两种方式不能同时使用。以下命令在仓库根目录运行，使用 CPU 和官方 DINOv2 ViT-S/14 权重。

## 先跑通本地示例

**Linux 和 macOS：** 按[首页的 Bash 命令](../README_CN.md#本地回放)安装并运行。用 CUDA 时，先按 [PyTorch 安装说明](https://pytorch.org/get-started/locally/)选择兼容的 PyTorch 和 torchvision，再把回放命令中的 `--device cpu` 改为 `--device cuda`。

### Windows PowerShell

以下示例使用 Python 3.12，可将 `-3.12` 替换为已安装的兼容版本。直接调用虚拟环境内的程序，无需更改 PowerShell 的脚本执行策略。

```powershell
git clone https://github.com/CZRXZ/VLM-Tracking.git
cd VLM-Tracking
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
```

下载 [DINOv2 ViT-S/14 权重](https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth)，保留文件名，放在与 `pyproject.toml` 同一目录。命令会核对权重的 SHA-256。

下载 [36 帧 MuJoCo 马克杯序列](https://github.com/CZRXZ/VLM-Tracking/releases/download/v0.1.0-alpha.2/opvp-mug-rgbd-36.zip)（48.5 MiB），解压到 `mug/`。确认目录下有 `observations.npz` 和 `initial_mask.npz`。重跑时请换用新的输出路径。

```powershell
.\.venv\Scripts\vlm-tracking.exe replay mug/observations.npz `
  --initial-mask mug/initial_mask.npz `
  --weights ./dinov2_vits14_pretrain.pth --device cpu `
  --output mug-tracks.jsonl --overlays mug-overlays
```

查看 `mug-tracks.jsonl` 与 `mug-overlays/000026.png`。给定首帧掩膜后，跟踪器直接在本地启动，无需重发云端请求。我们用公开版 alpha.2 对这帧重新分割，得到五个候选，其中 3 号掩膜与存档逐像素一致。原版 OPVP 实验与本次回放使用相同的输入，叠图样式与确认时刻可以不同。压缩包内含场景署名和许可，ZIP 的 SHA-256 为 `b298ab626090d8d6e1d13853bf40d4f55699b4a76b36c9e4f3fe8bbc813b4179`。

## 八帧自检

如果只想测试安装是否正常，可以不下载马克杯数据，改用命令生成一段红色物体的合成序列。它沿用相同权重，但不是马克杯实验的片段。

**Bash**

```bash
vlm-tracking make-example example
vlm-tracking replay example/observations.npz \
  --initial-mask example/initial_mask.npz \
  --weights ./dinov2_vits14_pretrain.pth --device cpu \
  --output tracks.jsonl --overlays overlays
python scripts/check_synthetic_identity.py tracks.jsonl
```

**Windows PowerShell**

```powershell
.\.venv\Scripts\vlm-tracking.exe make-example example
.\.venv\Scripts\vlm-tracking.exe replay example/observations.npz `
  --initial-mask example/initial_mask.npz `
  --weights ./dinov2_vits14_pretrain.pth --device cpu `
  --output tracks.jsonl --overlays overlays
.\.venv\Scripts\python.exe scripts/check_synthetic_identity.py tracks.jsonl
```

### 判断是否跑对

自检脚本只适用于 `make-example` 生成的八帧序列。它会检查框的位置和轨迹 ID，也会检查红色物体离开时是否误跟蓝色干扰物。通过时会看到：

```text
PASS: eight synthetic frames, no false confirmation, same-ID recovery
```

想重跑时，直接复用 `example/observations.npz`，给 `--output` 和 `--overlays` 换新路径。只看终端结果，可以省略二者。若只想检查安装是否正常，`vlm-tracking smoke` 无需权重或网络，但用的是模拟特征和预设响应。

## 接入视觉模型

先解压上面的马克杯序列。选择支持 Chat Completions 图像输入的服务，替换下方的 HTTPS 基址（以 `/v1` 结尾）和模型名。使用通义千问时，请核对[账号所在区域的接口和视觉模型](https://help.aliyun.com/zh/model-studio/qwen-vl-compatible-with-openai)。

**发送前检查整张首帧。** 服务商会看到编号全景和候选特写，包括目标之外的背景。请只使用允许上传的素材，按服务商规则计费。不要把密钥写进命令行参数或提交到仓库。下面的示例在运行时读取密钥，执行完后不保留新输入的密钥环境变量。

**Bash**

```bash
(
  export VLM_TRACKING_BASE_URL='https://YOUR-PROVIDER/compatible-mode/v1'
  export VLM_TRACKING_MODEL='YOUR-VISION-MODEL'
  read -rsp 'VLM API key: ' VLM_TRACKING_API_KEY; echo
  export VLM_TRACKING_API_KEY
  vlm-tracking replay mug/observations.npz \
    --query '找到桌上的马克杯。' --allow-cloud-frame \
    --weights ./dinov2_vits14_pretrain.pth --device cpu
)
```

**Windows PowerShell**

```powershell
$key = Read-Host 'VLM API key' -AsSecureString
$oldUrl, $oldModel, $oldKey = $env:VLM_TRACKING_BASE_URL, $env:VLM_TRACKING_MODEL, $env:VLM_TRACKING_API_KEY
try {
  $env:VLM_TRACKING_BASE_URL = 'https://YOUR-PROVIDER/compatible-mode/v1'
  $env:VLM_TRACKING_MODEL = 'YOUR-VISION-MODEL'
  $env:VLM_TRACKING_API_KEY = [System.Net.NetworkCredential]::new('', $key).Password
  .\.venv\Scripts\vlm-tracking.exe replay mug/observations.npz `
    --query '找到桌上的马克杯。' --allow-cloud-frame `
    --weights ./dinov2_vits14_pretrain.pth --device cpu
} finally {
  $env:VLM_TRACKING_API_KEY = $oldKey
  $env:VLM_TRACKING_BASE_URL = $oldUrl
  $env:VLM_TRACKING_MODEL = $oldModel
  $key.Dispose()
  Remove-Variable oldKey, oldUrl, oldModel, key
}
```

先看 `grounding` 记录。只有 `selected` 才会开始跟踪。若返回 `clarify`，可在下次调用时加上 `--clarification '靠近画面左边的那个'` 等补充说明；若返回 `not_found`，先检查目标是否在首帧中清晰可见。重新运行这条指认命令会发起新请求，跟踪过程本身不会逐帧请求云端。

## 换成自己的录制

选取一段较短的桌面序列。首帧中应当能看到目标和足够大的桌面。将对齐的 RGB、以米为单位的深度、时间戳、相机内参和深度上限按[输入格式](data-format.md#offline-rgb-d)保存为 `recording/observations.npz`。回放时会将序列载入内存。

提供首帧二值掩膜时，将它保存为 `recording/initial_mask.npz` 中的 `mask` 数组，形状与单帧深度图一致。然后运行：

```bash
vlm-tracking replay recording/observations.npz \
  --initial-mask recording/initial_mask.npz \
  --weights ./dinov2_vits14_pretrain.pth --device cpu \
  --output recording-tracks.jsonl --overlays recording-overlays
```

若要用自然语言指认，沿用上面的服务商示例，将输入路径换成 `recording/observations.npz`，把指令改成录制中真实可见的目标。比如，只有画面里确实有杯子时，才用「找到桌上的马克杯」。

## 读取结果

- `run` 记录初始化方式和编码器；`frame` 记录每帧状态。先检查 `target.state`，再使用坐标。即使是 `tracked`，深度无效时也可能没有三维点。
- `summary` 汇总耗时。加上 `--pace 1` 可按录制时间戳回放；处理跟不上时可能丢帧。这仍是离线回放，不能据此推断相机实时帧率。
- `--overlays` 会将带标记的 RGB 帧写到本地，分享前同样需要检查画面内容。

[字段说明](data-format.md#jsonl-records) · [身份复核](identity-policy.md) · [离线验证](validation-results.md)
