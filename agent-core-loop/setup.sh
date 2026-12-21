#!/usr/bin/env bash
# 恒源云上机依赖安装（4090 机器，PyTorch 官方镜像）
# 关键：绝不覆盖镜像自带的 CUDA 版 torch。
#   accelerate 依赖 torch>=2.6.0；若镜像 torch 较旧，pip 会自动升级 torch
#   到带 cu13 的新版并下载数 GB nvidia 包 —— 这里用 --no-deps 明确避开。
set -euo pipefail
MIRROR="https://pypi.tuna.tsinghua.edu.cn/simple"
echo "[setup] python: $(python --version 2>&1)"

python -m pip install --upgrade pip -i "$MIRROR" >/dev/null 2>&1 || true

# 0) 探测镜像自带的 torch / CUDA
if python -c "import torch" >/dev/null 2>&1; then
  echo "[setup] 镜像已带 torch: $(python -c 'import torch; print(torch.__version__)')"
  python -c "import torch; print('[setup] torch cuda:', torch.version.cuda, 'available:', torch.cuda.is_available())"
else
  echo "[setup] 镜像无 torch，安装带 CUDA 的版本"
  python -m pip install -i "$MIRROR" torch
fi

# 1) 装依赖但禁止 pip 顺带升级/替换 torch（--no-deps）。
#    再补装这些包运行所需的传递依赖（明确不含 torch）。
python -m pip install -i "$MIRROR" --no-deps \
    transformers accelerate modelscope sentencepiece safetensors
python -m pip install -i "$MIRROR" \
    huggingface_hub tokenizers numpy psutil pyyaml requests tqdm filelock packaging
# transformers 5.x 的 apply_chat_template 要求 jinja2>=3.1.6（镜像常自带 3.1.4）
python -m pip install -i "$MIRROR" -U "jinja2>=3.1.6"

# 2) 卸载 torchvision/torchaudio：镜像自带版本常与升级后的 torch 不匹配
#    （如 torchvision 0.19 配 torch 2.16 -> "operator torchvision::nms does not exist"）。
#    本任务只用文本模型，transformers 会自动跳过图像功能。
python -m pip uninstall -y torchvision torchaudio >/dev/null 2>&1 || true
python -c "from transformers.models.qwen2.modeling_qwen2 import Qwen2ForCausalLM" \
    && echo "[setup] Qwen2 import OK" || echo "[setup] WARN: Qwen2 import failed"

# 2) 验证：torch 版本应与第 0 步一致（没被换掉），cuda 仍可用
echo "[setup] 最终依赖版本："
python -c "
import torch, transformers, modelscope
print('  torch', torch.__version__)
print('  cuda available', torch.cuda.is_available(), 'cuda', torch.version.cuda)
if torch.cuda.is_available(): print('  device', torch.cuda.get_device_name(0))
print('  transformers', transformers.__version__)
print('  modelscope', modelscope.__version__)
"
echo "[setup] DONE"
