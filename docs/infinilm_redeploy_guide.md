# InfiniLM 推理环境重部署经验手册

> 记录日期：2026-12-25
> 适用场景：旧 GPU 服务器即将下线，需要在新的 NVIDIA GPU 服务器上快速复现 Qwen3.8-27B + InfiniLM 推理环境。
> 已验证环境：RTX 5090 32GB（sm_120）、Ubuntu 24.04、CUDA 12.8、Python 3.12.3、系统预装 PyTorch `2.6.0a0+ecf3bae40a.nv25.01`、InfiniLM 上游 commit `1510c26127cefce87056cab15386e75e135e4aad`。

## 0. 先看这里：需要保存的资产

这套环境不是简单 `pip install` 就能复现的：InfiniLM 上游代码和 Qwen3.8-27B 权重之间存在多处不匹配，InfiniOps 还需要离线依赖与 W4 Marlin 算子配置。为避免旧服务器下线后重新踩坑，已把关键资产保存在本仓库：

```text
deploy/infinilm/
├── overlay/        # 已验证的 InfiniLM 修改后源码文件（覆盖到上游源码根目录）
├── scripts/        # 下载、模型转换、兼容性修补、InfiniOps 配置等脚本
└── vendor/         # InfiniOps 离线构建所需的 CUTLASS / nlohmann_json / vLLM marlin 源码包
```

仓库中已有的 `devtools/infinilm_ctl.sh` 可直接用于服务生命周期管理（start/stop/restart/status/health/logs）。

**最重要的经验**：

1. 模型名字叫 Qwen3.8-27B，但 `config.json` 的 `model_type` 是 `qwen3_5`，InfiniLM 走的是 `csrc/models/qwen3_5/` 实现，看到 Qwen3.5 字样是正常的。
2. 不要使用 `--enable-paged-attn`：当前 InfiniOps 构建缺少 `FlashAttnVarlenFunc` 可用实现，paged 路径会报 `no active operator implementation`；当前验证通过的是静态 KV cache 路径。
3. 必须使用 patched 的 InfiniOps 配置 `infiniops_ops_nvidia_infinilm_marlin.json`，并且必须应用 `overlay/` 中的 W4/静态缓存补丁，否则会出现 W4 算子未注册、加载 OOM、显存泄漏或连续请求输出错乱。
4. 静态缓存容量必须至少为 2：row 0 保留为零初始化 recurrent state，row 1 作为请求工作行；`--max-cache-len 8192`。改回容量 1 会导致第二次请求读到上一次请求的 mamba 状态。
5. 系统 PyTorch 通过 venv 的 `system_dist.pth` 复用，不要重新安装 torch；`transformers` 必须打补丁以接受 `torch 2.6.0a0`。

## 1. 新服务器准备

### 1.1 基本检查

```bash
nvidia-smi
nvcc --version
python3 --version
python3 -c 'import torch; print(torch.__version__, torch.__file__, torch.cuda.is_available())'
which cmake ninja gcc g++ git curl
# 旧服务器 xmake 位于 /opt/xmake/bin/xmake；若新机没有需先安装 xmake
ls /opt/xmake/bin/xmake 2>/dev/null || which xmake
df -h /data
```

需要：

- GPU 显存 ≥ 32GB（验证时模型约 20.3 GiB，加上缓存/激活后稳定占用约 22 GiB，空闲约 9–10 GiB）。
- `/data` 磁盘建议 ≥ 80GB：原始权重约 19GB，转换后的 InfiniLM 权重约 21GB，另需源码/构建产物空间。
- CUDA 12.8、Python 3.12、CMake/Ninja；旧环境 `CMAKE_CUDA_ARCHITECTURES=120`（RTX 5090）。如果新 GPU 架构不同，用 `python3 -c 'import torch; print(torch.cuda.get_device_capability())'` 确认并调整架构号（例如 9.0 对应 90，12.0 对应 120）。

### 1.2 配置镜像源（旧服务器经验）

旧服务器访问 GitHub 经常失败，apt/PyPI 使用华为云镜像速度更稳定：

```bash
# 文件内容见 deploy/infinilm/scripts/pip.conf
mkdir -p /root/.config/pip
cp deploy/infinilm/scripts/pip.conf /root/.config/pip/pip.conf
# 也可以放到 /etc/pip.conf
```

ModelScope 下载速度较快；Hugging Face / hf-mirror 在旧服务器上很慢，因此模型下载脚本使用 ModelScope API + 24 线程分块 curl。新服务器如果网络环境不同，可按实际调整。

## 2. 获取 InfiniLM 源码并应用补丁

### 2.1 拉取源码

```bash
git clone https://github.com/InfiniTensor/InfiniLM.git /data/InfiniLM
cd /data/InfiniLM
git checkout 1510c26127cefce87056cab15386e75e135e4aad
git submodule update --init --recursive
```

如果新服务器访问 GitHub 困难：

- 可从本机/WSL 通过 `git bundle` 或压缩包传入；
- 至少需要 `third_party/spdlog`、`third_party/json`、`third_party/InfiniCore`（包含 InfiniRT / InfiniCCL / InfiniOps）；
- 源码必须对应上面的上游 commit 或 compatible 版本，`overlay/` 是按该版本文件整理的。

### 2.2 应用已验证的源码覆盖层

```bash
cd /data/InfiniLM
# 假设本仓库在 /home/mx/projects/InfiniCoder，按实际路径修改
bash /home/mx/projects/InfiniCoder/deploy/infinilm/scripts/apply_overlay.sh /data/InfiniLM
```

等价于：

```bash
cp -a /home/mx/projects/InfiniCoder/deploy/infinilm/overlay/. /data/InfiniLM/
```

`overlay/` 包含的关键修改：

| 类别 | 文件（相对 InfiniLM 根目录） | 作用 |
| --- | --- | --- |
| W4 显存/加载 | `csrc/layers/linear/base_linear.cpp`、`csrc/layers/quantization/w4_execution.{cpp,hpp}`、`csrc/layers/quantization/w4_marlin_adapter.cpp` | 释放原始权重、`empty_parameter` 直接分配、避免准备阶段 OOM |
| W4 别名权重释放 | `csrc/weights/weights.{hpp,cpp}`、`csrc/layers/mlp/mlp.cpp`、`csrc/models/qwen3_5/qwen3_5_attention.cpp`、`csrc/models/qwen3_next/qwen3_next_{attention,gated_deltanet,sparse_moe_block}.cpp`、`csrc/engine/rank_worker.cpp` | W4 commit 后释放融合投影 split view，回收约 7.5 GiB 显存 |
| 静态缓存/混合模型 | `python/infinilm/llm/static_scheduler.py`、`python/infinilm/llm/llm.py`、`python/infinilm/config/engine_config.py`、`csrc/engine/rank_worker.cpp`、`csrc/engine/static_decode_metadata.hpp`、`csrc/global_state/forward_context.hpp`、`csrc/layers/attention/backends/static_attn.cpp` | 缓存容量 2，row 0 为零状态，修复重复请求状态污染；支持单物理行 prefill/decode |
| Qwen3.5 配置解析 | `csrc/models/qwen3_5/qwen3_5_for_causal_lm.cpp` | 从 `text_config` 读取文本配置并校验 `rope_parameters` |
| InfiniOps 诊断 | `third_party/InfiniCore/submodules/InfiniOps/src/operator.h` | 在 “no active operator implementation” 错误中打印 Key 类型，便于定位算子未注册 |

> `scripts/` 目录里还保留了部署过程中用到的历史增量脚本（如 `apply_infinilm_mem_patch.py`、`patch_static_scheduler.py`、`patch_transformers_torch.py`）。**最终状态以 `overlay/` 为准**；已经覆盖 `overlay/` 后不需要再运行这些历史 InfiniLM 补丁脚本，否则可能因模式不匹配或重复修改产生意外结果。

## 3. 创建 Python 虚拟环境

```bash
python3 -m venv /opt/infinilm-env

# 复用系统预装的 NVIDIA PyTorch（路径以实际 torch 安装位置为准）
python3 -c 'import torch, os; print(os.path.dirname(os.path.dirname(torch.__file__)))'
# 旧服务器输出 /usr/local/lib/python3.12/dist-packages
echo /usr/local/lib/python3.12/dist-packages \
  > /opt/infinilm-env/lib/python3.12/site-packages/system_dist.pth
```

安装依赖（使用镜像 `deploy/infinilm/scripts/pip.conf`；旧环境验证过的版本组合如下，若镜像有差异可让 pip 自行解决）：

```bash
/opt/infinilm-env/bin/python -m pip install --upgrade pip setuptools wheel
/opt/infinilm-env/bin/python -m pip install \
  "transformers==5.27.1" "tokenizers==0.23.3" "safetensors==0.8.0" \
  "numpy==2.5.5" "pybind11==3.1.0" "scikit-build-core==1.2.1" \
  "fastapi==0.168.4" "uvicorn==0.58.0" "janus==2.1.1" \
  jinja2 "jsonschema>=4.18" Pillow pyyaml libclang packaging \
  tqdm "typing-extensions" xxhash huggingface_hub
```

检查：

```bash
/opt/infinilm-env/bin/python -c 'import torch, transformers; print(torch.__version__, transformers.__version__)'
```

> 如果新服务器没有系统预装 torch，需要在 venv 内安装与 CUDA 匹配的 PyTorch；建议仍使用 NVIDIA PyTorch 2.6+ / CUDA 12.8 兼容版本。

## 4. 构建 InfiniCore 组件（InfiniRT / InfiniCCL / InfiniOps）

### 4.1 构建 InfiniRT 和 InfiniCCL

旧服务器构建目录为 `/data/build/InfiniRT`、`/data/build/InfiniCCL`，安装前缀 `/opt/infini`：

```bash
export PATH=/usr/local/cuda/bin:$PATH
mkdir -p /data/build /opt/infini

cmake -S /data/InfiniLM/third_party/InfiniCore/submodules/InfiniRT \
  -B /data/build/InfiniRT \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX=/opt/infini \
  -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DWITH_NVIDIA=ON -DWITH_CPU=ON \
  -DINFINI_RT_BUILD_DOCS=OFF -DINFINI_RT_BUILD_TESTING=OFF -DINFINI_RT_BUILD_PERFORMANCE_TESTING=OFF \
  -DWITH_ASCEND=OFF -DWITH_CAMBRICON=OFF -DWITH_HYGON=OFF -DWITH_ILUVATAR=OFF \
  -DWITH_KUNLUN=OFF -DWITH_MARS=OFF -DWITH_METAX=OFF -DWITH_MOORE=OFF -DWITH_THEAD=OFF
cmake --build /data/build/InfiniRT -j
cmake --install /data/build/InfiniRT

cmake -S /data/InfiniLM/third_party/InfiniCore/submodules/InfiniCCL \
  -B /data/build/InfiniCCL \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX=/opt/infini \
  -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DWITH_NVIDIA=ON -DWITH_OMPI=ON -DWITH_MPICH=OFF -DWITH_NCCL=OFF \
  -DWITH_CNCL=OFF -DWITH_HCCL=OFF -DWITH_MCCL=OFF \
  -DWITH_ASCEND=OFF -DWITH_CAMBRICON=OFF -DWITH_HYGON=OFF -DWITH_ILUVATAR=OFF \
  -DWITH_METAX=OFF -DWITH_MOORE=OFF -DWITH_THEAD=OFF
cmake --build /data/build/InfiniCCL -j
cmake --install /data/build/InfiniCCL
```

安装后应存在：

```text
/opt/infini/lib/libinfinirt.so
/opt/infini/lib/libinfiniccl.so
/opt/infini/include/...
```

### 4.2 准备离线 vendor 源码与 patched InfiniOps 配置

把仓库中的 `deploy/infinilm/vendor/` 和 scripts 传到新服务器后执行：

```bash
# 假设 deploy/infinilm 在 /data/InfiniCoder/deploy/infinilm 或 /home/.../deploy/infinilm
bash <repo>/deploy/infinilm/scripts/prepare_vendor_deps.sh /data/deps
```

脚本会解包并得到：

```text
/data/deps/nlohmann_json/                       # nlohmann/json 源码
/data/deps/vllm_marlin/                         # vLLM marlin 最小源码（含 scalar_type.hpp）
/data/deps/cutlass_42/cutlass_library/source/   # CUTLASS 4.2.0.0 头文件/源码
/data/deps/infiniops_ops_nvidia_infinilm_marlin.json
```

> 旧服务器尝试使用 CUTLASS 4.4.1 未果，最终使用 PyPI `nvidia-cutlass 4.2.0.0` 的 `cutlass_library/source` 编译成功。
> `infiniops_ops_nvidia_infinilm_marlin.json` 的关键点是把 `w4_marlin_gemm / w4_marlin_parameters / w4_marlin_repack` 从 `public_api_only` 改为 `implementations: [0]`，否则运行时找不到 W4 Marlin 实现。

### 4.3 构建 InfiniOps

```bash
cd /data/InfiniLM/third_party/InfiniCore/submodules/InfiniOps

CMAKE_ARGS="\
-DCMAKE_BUILD_TYPE=Release \
-DCMAKE_CUDA_ARCHITECTURES=120 \
-DWITH_NVIDIA=ON -DWITH_CPU=ON -DWITH_TORCH=OFF -DWITH_TRITON=OFF \
-DGENERATE_PYTHON_BINDINGS=ON \
-DINFINI_RT_ROOT=/opt/infini \
-DINFINI_RT_LIBRARY=/opt/infini/lib/libinfinirt.so \
-DINFINI_RT_INCLUDE_DIRS=/opt/infini/include \
-DINFINI_OPS_OPS=/data/deps/infiniops_ops_nvidia_infinilm_marlin.json \
-DFETCHCONTENT_SOURCE_DIR_CUTLASS=/data/deps/cutlass_42/cutlass_library/source \
-DFETCHCONTENT_SOURCE_DIR_NLOHMANN_JSON=/data/deps/nlohmann_json \
-DFETCHCONTENT_SOURCE_DIR_VLLM_MARLIN=/data/deps/vllm_marlin" \
/opt/infinilm-env/bin/python -m pip install --no-build-isolation --no-deps -v .

# 让 InfiniLM 能通过 INFINI_ROOT=/opt/infini 找到算子库和头文件
cp -f /opt/infinilm-env/lib/python3.12/site-packages/infini/lib/libinfiniops.so /opt/infini/lib/
cp -a /opt/infinilm-env/lib/python3.12/site-packages/infini/include/. /opt/infini/include/

ls -lh /opt/infini/lib/libinfiniops.so
```

> 如果 `pip install` 没有使用 `CMAKE_ARGS`，参考旧服务器 `/data/build/InfiniOps-offline2/CMakeCache.txt` 的核心配置：`INFINI_OPS_OPS` 指向 patched JSON、三个 `FETCHCONTENT_SOURCE_DIR_*` 指向 vendor 目录、`PYTHON_EXECUTABLE=/opt/infinilm-env/bin/python`、`PYTHON_INCLUDE_DIR=/usr/include/python3.12`、`GENERATE_PYTHON_BINDINGS=ON`、`WITH_NVIDIA=ON`、`WITH_CPU=ON`、`WITH_TORCH=OFF`、`WITH_TRITON=OFF`。

## 5. 构建 InfiniLM 并安装 Python 包

### 5.1 用 xmake 编译 C++ 扩展

```bash
export PATH=/usr/local/cuda/bin:/opt/xmake/bin:$PATH
export INFINI_ROOT=/opt/infini
export PYBIND11_INCLUDE=/opt/infinilm-env/lib/python3.12/site-packages/pybind11/include
export PYTHON_INCLUDE_DIR=/usr/include/python3.12
export LD_LIBRARY_PATH=/opt/infini/lib:${LD_LIBRARY_PATH:-}

cd /data/InfiniLM
XMAKE_ROOT=y xmake f -y -m release --cxx11-abi=1
XMAKE_ROOT=y xmake build -y infinilm_runtime
XMAKE_ROOT=y xmake install infinilm_runtime
XMAKE_ROOT=y xmake build -y _infinilm
XMAKE_ROOT=y xmake install _infinilm
```

旧服务器以 root 执行必须带 `XMAKE_ROOT=y`。确认产物：

```text
/data/InfiniLM/python/_infinilm.cpython-312-x86_64-linux-gnu.so
/data/InfiniLM/python/infinilm/_lib/libinfinilm_runtime.so
```

并把运行时库放到 `_lib`（RPATH 为 `$ORIGIN`；旧服务器也设置了 `LD_LIBRARY_PATH=/opt/infini/lib`）：

```bash
cp -f /opt/infini/lib/libinfinirt.so /opt/infini/lib/libinfiniccl.so /opt/infini/lib/libinfiniops.so \
  /data/InfiniLM/python/infinilm/_lib/
```

> 后续只改 C++ source 时一般只需 `XMAKE_ROOT=y xmake build -y _infinilm`（或同时构建 `infinilm_runtime`），再把 `build/linux/x86_64/release/` 下的 `.so` 安装/复制到 `python/` 和 `python/infinilm/_lib/`。

### 5.2 安装 InfiniLM Python 包

```bash
/opt/infinilm-env/bin/python -m pip install --no-build-isolation -e /data/InfiniLM
```

### 5.3 修补 transformers 兼容性

旧服务器系统 PyTorch 版本为 `2.6.0a0`，会遇到两个问题：

1. `transformers` 在版本判断时用 `version.parse(torch_version) >= "2.6.0"` 会错误禁用 PyTorch；
2. `transformers/distributed/fsdp.py` 导入 `CPUOffloadPolicy / MixedPrecisionPolicy` 在某些 NVIDIA PyTorch 构建中失败。

```bash
/opt/infinilm-env/bin/python <repo>/deploy/infinilm/scripts/patch_transformers_compat.py
```

脚本会分别修改 `transformers/utils/import_utils.py`（使用 `base_version` 比较）和 `transformers/distributed/fsdp.py`（ImportError 时置为 `None`）。若输出 `WARNING: pattern not found`，说明新服务器装的 transformers 版本行号/写法不同，需要按报错手工定位。

## 6. 下载模型与权重转换

### 6.1 下载原始 GPTQ 权重（约 19GB）

```bash
python3 <repo>/deploy/infinilm/scripts/download_ms_model2.py
```

脚本固定参数：

- ModelScope repo：`acaiya/Qwen3.8-27B-W4A16-GPTQ-G128`
- 输出目录：`/data/models/Qwen3.8-27B-GPTQ-G128`
- 行为：拉取文件清单，跳过已存在且大小一致的文件，大文件用 24 线程 curl Range 分块下载。

如果 ModelScope 访问慢或不可用，可手动通过其他方式拷贝同目录结构；确认 `config.json` 和 `model.safetensors.index.json` 完整。

### 6.2 检查/修补模型 config

```bash
python3 <repo>/deploy/infinilm/scripts/ensure_model_config.py \
  /data/models/Qwen3.8-27B-GPTQ-G128
```

脚本确保：

- `text_config.partial_rotary_factor = 0.25`
- 顶层 `rope_parameters` 与 `text_config.rope_parameters` 一致
- `model_type` 应为 `qwen3_5`（不要改）

### 6.3 转换为 InfiniLM 需要的布局

```bash
python3 <repo>/deploy/infinilm/scripts/convert_checkpoint.py
```

转换脚本做的事（按 shard 流式处理，输出约 21GB）：

1. 将每一层 `linear_attn.in_proj_qkv.{qweight,qzeros,scales,g_idx}` 拆成
   `in_proj_q / in_proj_k / in_proj_v`（Qwen3.5 的 fused QKV 与 checkpoint 名称不一致）。
2. 将 `linear_attn.in_proj_z.*` 反量化为 bf16 的 `in_proj_z.weight`：
   - GPTQ nibble 顺序：低 nibble 优先；
   - 公式：`W = (Q - (Z + 1)) * scale`，并按 `g_idx` 取每个输入通道所属的 group；
   - 最后转置为 `[out, in]` 的 bf16。
   - 旧服务器用 `test_dequant.py` 与官方原始 bf16 模型对比验证过该公式。
3. 其余 tensor 原样复制；从源目录复制 `config.json` 等非 safetensors 文件。

执行完成标志为 `CONVERT_DONE`，目标目录：

```text
/data/models/Qwen3.8-27B-GPTQ-G128-iinlm/
```

可选清理：确认新模型可加载后，原始 19GB 目录可以删除以节省磁盘；转换输出 `config.json` 也要运行一次 `ensure_model_config.py` 确认字段存在。

## 7. 启动推理服务

### 7.1 启动命令

推荐用仓库里的生命周期脚本：

```bash
cd <repo>
export MODEL_PATH=/data/models/Qwen3.8-27B-GPTQ-G128-iinlm
export INFINILM_HOME=/data/InfiniLM
export INFINILM_PYTHON=/opt/infinilm-env/bin/python
export LD_LIBRARY_PATH=/opt/infini/lib:${LD_LIBRARY_PATH:-}

./devtools/infinilm_ctl.sh start
./devtools/infinilm_ctl.sh status
./devtools/infinilm_ctl.sh logs 80
```

脚本内部等价启动参数（与已验证环境一致）：

```bash
/opt/infinilm-env/bin/python python/infinilm/server/inference_server.py \
  --device nvidia \
  --model /data/models/Qwen3.8-27B-GPTQ-G128-iinlm \
  --host 127.0.0.1 --port 8000 \
  --dtype bfloat16 \
  --tool-call-parser qwen3_coder \
  --disable-prefix-caching \
  --max-cache-len 8192 \
  --max-new-tokens 512 \
  --temperature 0.0
```

也可以使用仓库根目录 `start_model.sh`：设置 `MODEL_PATH`、`INFINILM_HOME`、`INFINILM_PYTHON`、`LD_LIBRARY_PATH` 后执行 `./start_model.sh`（参数已同步为 `--max-cache-len 8192`、`--max-new-tokens 512`、`--temperature 0.0`、`--tool-call-parser qwen3_coder`）。

### 7.2 启动预期

- 旧服务器加载权重约 60–90 秒；日志中会看到每层一条 `[W4_PREP]` 调试输出，这是 `overlay/` 中诊断补丁的正常输出。
- 启动完成后 `/health` 返回 `{"status":"healthy"}`。
- 旧 RTX 5090 32GB 在 `max_cache_len=8192`、静态缓存 2 行下：启动后 GPU used ≈ 22332 MiB，free ≈ 9819 MiB（约 9.8 GiB 空闲）。
- 若启动日志显示大量 `no active operator implementation`，检查 InfiniOps 是否使用了 patched `INFINI_OPS_OPS` JSON 并重新安装；若日志出现 `allocate ... failed with error code 2` 或显存剩余很少，检查 W4/alias 权重补丁是否确实编译进 `_infinilm.so`。

## 8. 验证链路

### 8.1 本机 HTTP 检查（在服务器上）

```bash
curl -sS http://127.0.0.1:8000/health
curl -sS http://127.0.0.1:8000/v1/models

curl -sS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen3.8-27B-GPTQ-G128-iinlm",
    "messages": [{"role": "user", "content": "请只输出两个字母：OK"}],
    "max_tokens": 32,
    "temperature": 0.0,
    "chat_template_kwargs": {"enable_thinking": false}
  }'
```

预期返回 `OK`。**不要省略 `chat_template_kwargs.enable_thinking=false`**（InfiniCoder 已在 `configs/model.yaml` 默认配置），否则 Qwen3.5 模板可能进入思考模式导致工具调用不稳定。

### 8.2 从 WSL 通过 SSH 隧道访问

服务器仍只暴露 SSH 端口，队友各自在本机建立隧道即可（详见 `docs/deployment.md` 第 6 节）：

```bash
sshpass -p '<服务器密码>' ssh -N \
  -o ServerAliveInterval=30 -p <SSH端口> \
  -L 127.0.0.1:8000:127.0.0.1:8000 \
  <SSH用户名>@<新服务器IP>
```

> 新服务器的实际 IP、SSH 端口和用户名在开通后替换到 `docs/deployment.md` 第 6 节的命令中（密码只私发，不写入仓库）。

WSL 项目 `.env`：

```dotenv
AGENT_LLM_BACKEND=infinilm
INFINILM_BASE_URL=http://127.0.0.1:8000/v1
INFINILM_MODEL=Qwen3.8-27B-GPTQ-G128-iinlm
PYTHON_BIN=python3
```

### 8.3 真实 Agent case 回归

旧服务器验证记录：

- `agent-core-loop/cases/textkit-truncate-feature`：`status=success`，6 步，约 35 秒，8 次工具调用，8 个单元测试全部通过；
- 从 WSL 通过 SSH 隧道运行同一 case 也成功；
- 连续 3 次 `/v1/chat/completions` 请求均返回正确 `OK`（验证静态缓存状态修复）。

新服务器按同样命令跑通后，再开始正式使用：

```bash
rm -rf /tmp/redeploy_case && mkdir -p /tmp/redeploy_case
cp -a agent-core-loop/cases/textkit-truncate-feature/repo /tmp/redeploy_case/repo
bash run_agent.sh \
  --repo-path /tmp/redeploy_case/repo \
  --task-file agent-core-loop/cases/textkit-truncate-feature/task.md \
  --output-dir /tmp/redeploy_case/out
```

## 9. 常见报错与排错索引

| 现象 | 原因 | 处理 |
| --- | --- | --- |
| 看到 `qwen3_5` / `Qwen3_5ForConditionalGeneration` | Qwen3.8-27B 的架构标识就是 `qwen3_5` | 正常，InfiniLM 使用 `csrc/models/qwen3_5/` |
| `no active operator implementation supports these parameters` | InfiniOps 未启用 W4 Marlin 实现，或配置 JSON 错误 | 使用 `infiniops_ops_nvidia_infinilm_marlin.json` 重新构建 InfiniOps；`operator.h` 补丁会打印 Key 类型 |
| 加载权重阶段 OOM / `allocate ... error code 2` | 原始 W4 tensor 未释放、复用池分配过大 | 确认 overlay 中 `w4_execution`、`w4_marlin_adapter`、`base_linear` 生效并重新编译 |
| 推理第 4 步左右 OOM，空闲显存仅 200–300 MiB | 融合投影 split view 占着原始权重（约 7.5 GiB 泄漏） | 确认 overlay 中 `weights.{hpp,cpp}`、`mlp.cpp`、qwen3_5/qwen3_next attention 注册和 `rank_worker` 别名释放生效；重启后应剩约 10 GiB |
| `Request ... exceeds max_cache_len=4096` | 长上下文 + 生成长度超过缓存 | 使用 `--max-cache-len 8192`（当前验证值）；不要减小到 4096 |
| `Request ... has no assigned mamba cache index` | 静态调度器未给请求设置 mamba row | 确认 `static_scheduler.py` 对齐 overlay |
| 第一次请求正常，后续请求复读/输出乱码/大量重复 tool call | 静态缓存 row 0 同时被当作零状态行和结果行，mamba 状态串扰 | 确认 `engine_config.py`/`llm.py` 默认容量 2、`static_scheduler.py` row 0 保留、`static_attn.cpp`/`rank_worker.cpp` 支持单物理行 |
| `Static prefill into a larger cache requires a validated physical row` | 混合模型未生成 static prefill 元数据 | 确认 overlay 的 `rank_worker.cpp` + `static_attn.cpp` + `static_decode_metadata.hpp` 已编译 |
| `Static generic decode cannot ignore physical rows` | decode 单物理行未正确传递 `single_row` | 同上，重新构建 `_infinilm.so` 并重启 |
| `FlashAttnVarlenFunc no active operator implementation` | 使用 `--enable-paged-attn`，但当前 InfiniOps 未提供该算子 | 使用静态 KV cache（不要加 `--enable-paged-attn`） |
| `AsyncLLMEngine is not running or stopping` | 前一次 forward 异常导致引擎循环退出，服务进程还在但 engine 停止 | 查看日志定位首个异常，修复后 `infinilm_ctl.sh restart` |
| `transformers` 把 PyTorch 判定不可用 | `torch 2.6.0a0` 版本比较问题 | 运行 `patch_transformers_compat.py`（修改 `import_utils.py`） |
| FSDP import 报 `CPUOffloadPolicy` 等 | 旧 NVIDIA torch 缺少部分符号 | `patch_transformers_compat.py` 的 fsdp.py try/except |
| `/bin/sh: python: not found`（WSL 跑测试/Agent） | WSL 只装了 `python3`，测试或 Mock 命令硬编码 `python` | 在测试环境加 `python -> python3` 临时 alias，或安装 `python-is-python3`；服务器推理服务不受影响 |
| GitHub 连接超时 / 403 | 服务器/本机网络限制 | 使用已保存的 `vendor/` tarball；pip 走华为镜像；模型走 ModelScope；Git 可尝试 `http.curloptResolve` 或在能联网的机器中转 |
| 模型加载日志中 `[transformers] Unrecognized keys...` / NumPy/SciPy 警告 | 依赖版本警告 | 通常不影响推理；确认服务最终 healthy 即可 |

## 10. 后续可选优化（非当前阻塞）

- 移除文本任务用不到的 vision tower 权重（约 0.86 GiB）。
- 将 `in_proj_z` 从 bf16 改为 W4 量化（约再省 2.5 GiB，需要改 C++ 与模型转换）。
- 补齐 `FlashAttnVarlenFunc` 的构建后尝试 paged attention / 更高并发。
- 当前静态 KV cache 长度 8192、容量 2 行，KV 约 1 GiB；InfiniLM 不支持把 KV cache 放主机内存，`--kv-cache-dtype int8` 尚未在当前静态路径验证。

## 11. 一句话复现顺序

```text
1) 新机检查 GPU/CUDA/Python/torch/磁盘
2) 拉 InfiniLM commit 1510... + submodules，应用 deploy/infinilm/overlay
3) 建 venv /opt/infinilm-env，写 system_dist.pth 指向系统 torch，装依赖
4) prepare_vendor_deps.sh + 编 InfiniRT / InfiniCCL / InfiniOps，装到 /opt/infini
5) xmake 编 InfiniLM（INFINI_ROOT/PYBIND11_INCLUDE/PYTHON_INCLUDE_DIR/xmake --cxx11-abi=1）
6) pip install -e InfiniLM + patch_transformers_compat.py
7) download_ms_model2.py -> ensure_model_config.py -> convert_checkpoint.py
8) infinilm_ctl.sh start，/health + chat + WSL SSH 隧道 + textkit case 回归
```

所有关键补丁文件在 `deploy/infinilm/overlay/`，脚本在 `deploy/infinilm/scripts/`，离线构建源码包在 `deploy/infinilm/vendor/`。如果新服务器基础环境与旧服务器一致（Ubuntu 24.04 / CUDA 12.8 / PyTorch 2.6.0a0 / Python 3.12 / RTX 5090），按本文顺序应能最快复现。
