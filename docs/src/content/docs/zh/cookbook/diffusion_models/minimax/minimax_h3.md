---
title: "MiniMax-H3 部署与使用"
sidebar:
  order: 1
---

本指南使用四卡或八卡昇腾 910B2 的 Python 组图路径生成 1344×768 双声道音视频。
将预编码的文本条件发送到 `/v1/video/generation`。使用 `fl2va` 服务时，无图像输入为
T2VA，传首帧或首尾帧为 FL2VA。使用参考素材时请参阅 [Ref2VA RainFusion](#ref2va-rainfusion)。

## 环境准备

按照 xLLM [Ascend NPU 环境指南](/zh/hardware/ascend_npu/)
准备开发环境，并在 xLLM 仓库根目录构建和安装：

```bash
git submodule update --init --recursive
python setup.py install --device npu
```

运行服务前加载 Ascend 环境及依赖库路径，并安装 FFmpeg，确保
`ffmpeg` 和 `ffprobe` 在 `PATH` 中。启用 etcd 时，还需准备
`third_party/Mooncake/mooncake-common/etcd/go.mod` 要求的 Go 工具链。

## 权重准备

使用 `MiniMaxAI/MiniMax-H3` 根目录的 Diffusers 组件格式。
`model_index.json` 的 `_class_name` 应为 `MiniMaxH3ModularPipeline`，
其中声明的组件目录均需保留。准备好 Hugging Face 的 `hf` CLI 后，
将组件下载到自己的权重目录：

```bash
export MODEL_PATH=/path/to/MiniMax-H3

hf download MiniMaxAI/MiniMax-H3 \
  --revision 42ed227ee7df40d41602854ae760620d6eb651fe \
  --local-dir "$MODEL_PATH" \
  --include model_index.json --include 'transformer/*' \
  --include 'transformer_ref/*' --include 'vae/*' --include 'audio_vae/*' \
  --include 'scheduler/*' --include 'audio_scheduler/*' --include 'processor/*' \
  --include 'text_encoder/*' --include 'tokenizer/*'
```

## 文本条件

当前 H3 管线要求调用方提供与模型配套的文本编码器生成的文本条件，
不会仅根据 `input.prompt` 自动执行文本编码。xLLM 当前不提供 H3 文本编码的
预处理命令；以下请求从已有编码器输出开始，不能直接仅用原始文本运行。
先取得配套 H3 编码器生成的特征和 token 标签，再将包含以下字段的 PyTorch
字典保存为 `conditioning.pt`。提示词、特征和标签必须来自同一次编码：

| 字段 | 类型与形状 | 说明 |
| --- | --- | --- |
| `prompt` | 字符串 | 生成该文本条件时使用的提示词 |
| `prompt_embed` | BF16 Tensor，`[1, L, 5120]` | H3 文本特征 |
| `prompt_token_tags` | INT64 Tensor，`[L]` | 编码器输出的 token 标签，取值为 `0` 或 `1` |

HTTP 请求中的 embedding 形状为 `[L, 5120]`，服务端添加 batch 维度。
token 标签放在该张量的 `parameters.prompt_token_tags.int64_tensor_param` 中。
不能用随机张量、其他模型的 embedding 或不匹配的标签代替。

## 启动服务

选择一种布局。四卡可从 TP4/SP1 开始，八卡可从 TP2/SP4 开始。
比较布局时固定权重、提示词特征、种子、缓存策略和视频规格。可见设备请改为实际分配的卡号。

| NPUs | TP | SP | VAE |
| ---: | ---: | ---: | ---: |
| 4 | 4 | 1 | 4 |
| 4 | 2 | 2 | 4 |
| 8 | 2 | 4 | 8 |
| 8 | 8 | 1 | 8 |
| 8 | 4 | 2 | 8 |

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
WORLD=4
TP=4
```

八卡使用下列设置替换上面三项。

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
WORLD=8
TP=2
```

在同一个终端使用前面设置的模型目录启动服务。

```bash
export OMP_NUM_THREADS=8
export HCCL_BUFFSIZE=256

xllm serve \
  --nnodes="$WORLD" --backend=dit --model="$MODEL_PATH" --model_id=minimax-h3 \
  --model_impl=python --dit_h3_task_type=fl2va \
  --tp_size="$TP" --sp_size="$((WORLD / TP))" --vae_size="$WORLD" \
  --cfg_size=1 --dp_size=1 --text_encoder_tp_size="$WORLD" \
  --max_requests_per_batch=1 --enable_graph=false --enable_rolling_load=false \
  --enable_shm=true --input_shm_size=16 --output_shm_size=640 \
  --dit_laser_attention_enabled=true --dit_sparse_attention_enabled=false \
  --dit_minimax_h3_video_vae_fp16=false --enable_cache_dit=true \
  --master_node_addr=127.0.0.1:19885 --host=127.0.0.1 --port=8000 \
  --max_body_size=2147483648 --logtostderr=true
```

在另一终端执行 `curl -fsS http://127.0.0.1:8000/health`，成功后再发送请求。
Python 服务使用常驻权重，全卡分摊视频 VAE 分块，音频在主 rank 解码。
为各 rank 的未压缩输出预留共享内存。要生成 Dense 参照，请在请求中设置
`parameters.enable_cache_dit=false`。

## 生成音视频

在包含 `conditioning.pt` 的目录执行下面的请求。客户端需要安装 PyTorch，
用于读取文本条件；HTTP 和 Base64 处理使用 Python 标准库。

```bash
python - <<'PY'
import base64
import json
import time
import urllib.request
from pathlib import Path

import torch

conditioning = torch.load("conditioning.pt", map_location="cpu", weights_only=True)
embedding = conditioning["prompt_embed"].squeeze(0).float().contiguous()
payload = {
    "model": "minimax-h3",
    "input": {
        "prompt": conditioning["prompt"],
        "prompt_embed": {
            "name": "prompt_embed",
            "datatype": "FP32",
            "shape": list(embedding.shape),
            "contents": {"fp32_contents": embedding.flatten().tolist()},
            "parameters": {"prompt_token_tags": {"int64_tensor_param": conditioning["prompt_token_tags"].tolist()}},
        },
    },
    "parameters": {
        "size": "1344*768",
        "num_inference_steps": 50,
        "seed": 42,
        "num_frames": 124,
        "fps": 24,
        "sampling_rate": 32000,
        "flow_shift": 12.0,
        "guidance_scale": 1.0,
        "num_videos_per_prompt": 1,
        "output_type": "base64",
    },
}
request = urllib.request.Request(
    "http://127.0.0.1:8000/v1/video/generation",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json"},
)
start = time.perf_counter()
with urllib.request.urlopen(request, timeout=3600) as response:
    raw = response.read()
elapsed = time.perf_counter() - start
result = json.loads(raw)
video = result["output"]["results"][0]["video"]["base64"]
Path("output.mp4").write_bytes(base64.b64decode(video, validate=True))
print(f"Backend Latency {elapsed:.3f} s")
PY
```

结果保存在 `output.mp4`，包含视频和 32 kHz 双声道音频。可用以下命令检查媒体信息：

```bash
ffprobe -v error -show_entries \
  stream=codec_type,width,height,nb_frames,r_frame_rate,sample_rate,channels \
  -of json output.mp4
```

使用 FL2VA 关键帧时，在 `input.media_sources` 中先传首帧，可再传一张尾帧。
每项的 `name` 和 `modality` 都设为 `image`。使用 Base64 传输时，将
`type` 设为 `base64`，并将编码后的图像数据填入 `base64` 字段。
生成 prompt embedding 和 token tags 时，使用同一组图片和顺序。
`--model_impl=python` 支持相同的请求格式。各 TP 组的主 rank 启动时将视频编码器权重
保存在主存，在首个关键帧请求时移入 NPU，后续请求复用驻留的编码器。

当前服务仅支持 batch 1 和 `num_videos_per_prompt=1`。分辨率和帧数会按模型要求
对齐，对齐后时长需在 5～15 秒之间；上述请求生成 1344×768、124 帧、24 FPS 的音视频。
其他任务、权重格式、精度和并行布局需单独验证。

## 测量 Backend Latency

排除启动后的首次预热。验收时并发设为 1，每个场景至少重复三次，报告中位数。
从调用同步 HTTP 接口计时到读完响应最后一个字节，包含 DiT、音视频解码、MP4 编码及传输。
预先准备文本条件，停止计时后再解码 Base64 和写盘。正式计时关闭 profiler。

每种卡数和 TP/SP、VAE 布局分别生成 Dense 对照，固定输入和种子。
将基线和候选分别与同一份 Dense 成片比较，检查纹理、运动、拼接边缘、声音起始和音画同步。
核对各 rank 的 `Cache-DiT end` 日志，确认完整步索引一致。
若动态策略的完整步不同，可固定掩码单独比较执行耗时。

## 离线 W8A8 权重

昇腾上的 Python MiniMax-H3 可以加载 INT8 DiT 权重和逐输出通道的 FP32 scale。
在仓库根目录使用 CPU PyTorch 和 safetensors 导出 Diffusers checkpoint：

```bash
python tools/quantize_minimax_h3.py \
  --input-dir /path/to/MiniMax-H3 \
  --output-dir /path/to/MiniMax-H3-W8A8 \
  --component transformer
```

Ref2VA 使用 `--component transformer_ref`。同时传入两个组件选项可一次导出
两套 transformer。导出目录通过符号链接复用原模型的其他组件目录，部署时
需要保留原模型目录。

沿用上面的服务命令和并行配置，指定 `--model_impl=python`、
`--model=/path/to/MiniMax-H3-W8A8` 以及对应的任务。加载器根据所选
transformer 的 `quant_model_description.json` 启用离线 W8A8。使用离线
checkpoint 时设置 `--dit_online_quantization=none`。推理时逐 token 动态
量化激活，W8A8 投影输出为 BF16。

## Laser Attention

启动命令为有效 token 数至少 2,048、头维度不超过 128 的自注意力启用 Laser。
短序列使用常规稠密注意力。Ref2VA 设置 `--dit_laser_attention_enabled=false`。
单独评估 FP16 视频解码时，仅将 `--dit_minimax_h3_video_vae_fp16` 设为 `true`，保持解码器分区关闭。

### MindIE-SD 后端

使用本仓库 A2/A3 Dockerfile 构建的镜像已包含 MindIE-SD 3.3.1。
Python 路径启用 Laser 后默认使用 MindIE-SD，无需通过环境变量指定后端。

Python launcher 和离线 API 会在 NPU 初始化前导入 SDK，确保 CANN 注册其自定义算子。
如果应用自行初始化 NPU，请先导入 `mindiesd`，再调用 `torch.npu.set_device`
或 `torch.npu.init`。

该后端在内部处理 SDK 的 FP16 工作区范围保护，用户保持原始模型输入和 attention scale。

保持 `--model_impl=python --dit_laser_attention_enabled=true`。该设置通过 SDK
的 manual 模式选择 BNSD 布局的 Laser，不受 `MINDIE_SD_FA_TYPE` 影响；
短序列和硬件平台的分派由 SDK 处理。原 Ascend-C 后端仍可选，
在启动 xLLM 或导入其 native extension 前设置
`XLLM_KERNEL_OVERRIDE_LASER_ATTENTION=ascendc` 即可选择；执行错误直接向上传递。

MindIE-SD 3.3.1 在 910B 上的 Laser 路径将 V 转为 FP16，attention 输出保持
query 的 dtype，中间精度与原 Ascend-C 后端不同。输出头和视频 VAE 的精度独立设置；
需要 FP32 视频 VAE 解码时保持 `--dit_minimax_h3_video_vae_fp16=false`。

## Ref2VA RainFusion

在 910B2 上使用 `transformer_ref` 和配套的 Ref2VA 编码器。四卡使用 TP2/SP2，
八卡使用 TP2/SP4、TP4/SP2 或 TP8/SP1。保持 VAE 全卡并行。安装同一 Python 环境的
torch_npu 与 TileLang，确保 PATH 包含 bisheng。修改启动参数如下。

```bash
--dit_h3_task_type=ref2va --dit_minimax_h3_rainfusion_enabled=true \
--dit_laser_attention_enabled=false --dit_sparse_attention_enabled=false \
--dit_minimax_h3_vae_decoder_partition=false
```

按编码时的顺序向 `input.media_sources` 传入最多九张图像、一个视频和一个独立音频。
每项填写 `type=base64`、`modality`（image、video 或 audio）和 `base64`。
图像和视频宽高比须在 1:4 到 4:1 之间。50 步请求在满足形状要求时于零基步
[8, 36) 使用稀疏注意力。查看 `MINIMAX_H3_RF_ADMISSION` 确认实际路径。

## Python eager Cache-DiT

TP 大于 1 且关闭 Cache-DiT 时，权重驻留的 Python eager 路径先计算各层本地 AdaLN 投影，
再在每次 denoiser 调用中合并为一次 gather，保持 FP32 SiLU 和 BF16 调制的运算顺序。
TP 大于 1 且开启 Cache-DiT 时，首尾层的 AdaLN 默认合并为一次 gather，仅在执行中间层时再做一次 gather。

`--model_impl=python` 可启用 Cache-DiT 1.5.1，T2VA 支持上表中的 Python FL2VA 配置。
Ref2VA 支持 4、8 或 16 张昇腾 A3 NPU，分别使用 TP2/SP2/VAE4、TP2/SP4/VAE8 和
TP2/SP8/VAE16。A2/A3 Docker 镜像构建时安装此依赖，版本由 `CACHE_DIT_VERSION`
构建参数控制。

保持 `--enable_graph=false --enable_rolling_load=false`。
Cache-DiT 是近似计算：命中时使用缓存残差或 Taylor 外推替代中间 blocks。
音视频质量需要独立评估。

Cache-DiT 需要显式开启。本文启动命令已开启。未提供配置文件时，MiniMax-H3 使用以下动态参数。
要覆盖部分默认值，使用 `--cache_dit_config=/path/to/cache_dit.json`。

```json
{
  "Fn_compute_blocks": 1,
  "Bn_compute_blocks": 0,
  "max_warmup_steps": 4,
  "residual_diff_threshold": 0.4,
  "max_continuous_cached_steps": 4,
  "enable_taylorseer": true,
  "taylorseer_order": 2
}
```

请求中的 `parameters.cache_dit_params` 优先于服务配置文件。
要复现早期对照方案，设 `Fn_compute_blocks=2` 和 `Bn_compute_blocks=1`。
动态连续命中上限为 0 时每步完整计算，−1 表示不限制。
50 步均衡方案可选用
`"static_step_mask": "11110000100001000001000001000000100000010000010000"`。
1 表示完整计算，0 表示复用。静态掩码覆盖动态判断。改变步数前用空字符串清除掩码。

每个请求从空的残差、导数和步计数开始。缓存步数取实际 scheduler 布局数量，
一个视频/音频双 timestep 布局仍只算一步。各 rank 日志记录有效配置、全算步与命中步、
残差差异和实际 block 调用数。TP/SP 命中决策通过现有 xLLM C++ 通信组归约保持一致。

服务端和 worker 需要使用同一构建版本。
