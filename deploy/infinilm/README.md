# InfiniLM 重部署资产

本目录保存旧 GPU 服务器（RTX 5090 32GB / Ubuntu 24.04 / CUDA 12.8 / PyTorch 2.6.0a0）上已验证的 InfiniLM 部署资产，用于迁移到新服务器。完整步骤和踩坑说明见 [`docs/infinilm_redeploy_guide.md`](../../docs/infinilm_redeploy_guide.md)。

## 目录结构

- `overlay/`：已在旧服务器验证的 InfiniLM 修改后源文件，保持相对仓库根目录的路径结构。
  - 目标上游版本：InfiniLM commit `1510c26127cefce87056cab15386e75e135e4aad`
  - 用法：在目标源码根目录执行 `cp -a deploy/infinilm/overlay/. /data/InfiniLM/`
  - 包含 W4 显存修复、融合投影 alias 权重释放、Qwen3.5 配置解析、静态 KV cache 多请求状态修复、InfiniOps 算子错误诊断。
- `scripts/`：模型下载/转换、依赖与兼容性修补脚本，以及 InfiniOps W4 Marlin 配置。
  - `download_ms_model2.py`：从 ModelScope `acaiya/Qwen3.8-27B-W4A16-GPTQ-G128` 分块下载原始权重。
  - `ensure_model_config.py`：确保 `partial_rotary_factor` 与顶层 `rope_parameters` 字段。
  - `convert_checkpoint.py`：拆分 `in_proj_qkv`、反量化 `in_proj_z` 为 bf16，生成 InfiniLM 权重布局。
  - `prepare_vendor_deps.sh`：解包 `vendor/` 到 `/data/deps` 并放置 patched `infiniops_ops_nvidia_infinilm_marlin.json`。
  - `apply_overlay.sh`：把 `overlay/` 复制到指定 InfiniLM 源码目录。
  - `patch_transformers_compat.py`：修补 `transformers` 对 `torch 2.6.0a0` 的版本判断和 FSDP import。
  - `pip.conf`：华为云 PyPI 镜像配置。
  - 其余 `apply_infinilm_mem_patch.py`、`patch_static_scheduler.py`、`patch_transformers_torch.py`、`patch_op_error.py`、`fix_fsdp_indent.py`、`test_dequant.py`、`calc_pool.py` 为旧服务器部署过程保留的历史增量/诊断脚本；最终状态以 `overlay/` 与 `patch_transformers_compat.py` 为准。
- `vendor/`：InfiniOps 离线构建所需源码包。
  - `cutlass.tar.gz`：CUTLASS 4.2.0.0 的 `cutlass_library/source` 目录内容。
  - `vllm_minimal.tar.gz`：vLLM marlin 最小源码（`csrc/core/scalar_type.hpp` 等）。
  - `nlohmann_json.tar.gz`：nlohmann/json 源码。
- `MODEL_SHA256SUMS`：转换后模型 `Qwen3.8-27B-GPTQ-G128-iinlm` 的权重、配置与 tokenizer 文件 SHA256 校验清单（2026-12-25 于开发服务器计算；在模型目录内执行 `sha256sum -c MODEL_SHA256SUMS` 校验）。

## 快速使用

```bash
# 1. 准备离线源码与 InfiniOps 配置
bash deploy/infinilm/scripts/prepare_vendor_deps.sh /data/deps

# 2. 覆盖 InfiniLM 源码（先 checkout 上游 1510c26...）
bash deploy/infinilm/scripts/apply_overlay.sh /data/InfiniLM

# 3. 其余步骤（venv、InfiniRT/InfiniCCL/InfiniOps 构建、xmake、模型转换、启动）
# 见 docs/infinilm_redeploy_guide.md
```
