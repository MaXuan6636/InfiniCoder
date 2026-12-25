# InfiniLM 部署与端到端验证进展

> 记录日期：2026-12-22
> 分支：`inference`
> 状态：已在真实 GPU 服务器上完成 InfiniLM + InfiniCoder 配置，并通过真实端到端 Agent case 验证。

## 1. 结论摘要

- 在租用的 RTX 5090 32GB（32607 MiB 显存）服务器上完成 InfiniLM 部署，成功加载 Qwen3.8-27B GPTQ 4bit 量化模型。
- 解决 W4 量化模型加载与推理过程中的多个兼容性和显存问题，端到端推理链路可用。
- InfiniCoder 已在服务器 `/data/InfiniCoder` 完成配置，单元测试结果：`41 passed, 1 skipped`。
- 使用真实 InfiniLM 推理服务运行 `textkit-truncate-feature` case 成功：
  - `status=success`，`reason=finish_tool`，`exit_code=0`
  - 6 步、6 次 LLM 调用、8 次工具调用，总耗时 33.77 秒
  - 生成代码通过全部 8 个单元测试
  - `backend=infinilm`，`is_official_backend=true`

## 2. 运行环境

| 项目 | 配置 |
| --- | --- |
| GPU | RTX 5090 32GB（32607 MiB） |
| 系统 | Ubuntu 24.04（容器环境） |
| Python | 3.12 |
| PyTorch | 2.6.0a0+ecf3bae40a.nv25.01（系统预装） |
| CUDA | 12.8 |
| InfiniLM | `/data/InfiniLM`，上游 commit `1510c26127cefce87056cab15386e75e135e4aad` |
| InfiniCoder | `/data/InfiniCoder`，`inference` 分支 |

## 3. 模型与权重准备

- 模型：`Qwen3.8-27B-GPTQ-G128`（ModelScope 下载），转换为 InfiniLM 可加载格式：
  `/data/models/Qwen3.8-27B-GPTQ-G128-iinlm`
- 说明：模型名称是 Qwen3.8-27B，但 `config.json` 的架构标识为 `model_type=qwen3_5`，因此 InfiniLM 使用 `csrc/models/qwen3_5/` 实现。该架构为混合模型：64 层，隐藏维 5120，词表 248320，大部分是 Gated DeltaNet 线性注意力层，每隔 4 层包含一个全注意力层。
- 权重转换与配置修补：
  - 将融合的 `linear_attn.in_proj_qkv.{qweight,qzeros,scales,g_idx}` 拆分为 `in_proj_q / in_proj_k / in_proj_v`。
  - 将 `in_proj_z` 反量化为 bf16 `weight`（公式 `(q - (z + 1)) * scale`，低 nibble 优先）。
  - 在 `config.json` 中补充 `text_config.partial_rotary_factor=0.25`，并将 `text_config.rope_parameters` 同步到顶层 `rope_parameters`。

## 4. InfiniLM / InfiniOps 关键适配与修复

### 4.1 InfiniOps 与 W4 Marlin

- 服务器无法从 GitHub 获取 InfiniOps 构建所需 CUTLASS 版本，改用 PyPI 提供的 CUTLASS 4.2.0.0 头文件完成编译。
- NVIDIA 算子配置中 `w4_marlin_gemm/parameters/repack` 原本标记为 `public_api_only`，服务加载时会因算子未注册失败；在 `/data/deps/infiniops_ops_nvidia_infinilm_marlin.json` 中改为 `implementations: [0]` 后重新编译 InfiniOps 解决。
- W4 权重准备阶段避免使用会按 size-class 取整的复用池分配 packed/scales/zeros，改为 `Tensor::empty_parameter` 直接分配；`W4Execution` 不再持有原始权重 lease，避免准备阶段 OOM。

### 4.2 显存泄漏修复（关键）

- 现象：模型加载完成后仅剩约 239 MiB 显存，长 prompt（约 3600 token）在第 4 步推理时触发 `allocate large/exact block failed with error code 2`，引擎退出。
- 根因：融合投影（QKV、GateUp）加载时，把用于 checkpoint 加载的 split view 注册到了父模块的 `ModelWeights::local_weights_`。W4 重打包后，融合层自身释放了原始权重，但父模块中的 split view 仍引用原始 fused 存储，导致约 **7.5 GiB** 显存无法释放。
- 修复：
  - 在 `ModelWeights` 中增加加载期别名权重表 `alias_weights_`、`bind_alias_weight()` 与递归释放方法 `release_alias_weights()`。
  - Qwen3.5 / Qwen3Next 的 QKV、GateUp 及 MLP 融合投影注册函数改为注册别名权重。
  - `rank_worker` 在 W4 `commit()` 完成后调用 `model_->release_alias_weights()`，同步并 `trimMemory()`。
  - 相关文件：`csrc/weights/weights.{hpp,cpp}`、`csrc/layers/mlp/mlp.cpp`、`csrc/models/qwen3_5/qwen3_5_attention.cpp`、`csrc/models/qwen3_next/qwen3_next_{attention,gated_deltanet,sparse_moe_block}.cpp`、`csrc/engine/rank_worker.cpp`。
- 效果：重启后显存占用从 `31912 / 32607 MiB` 降至 `21466 / 32607 MiB`，空闲显存约 10.7 GiB；跑完真实 case 后仍有约 6.2 GiB 空闲。

### 4.3 其他适配

- **PyTorch 版本门禁**：系统 PyTorch 版本为 `2.6.0a0`，`transformers` 将其判定为低于 2.6 而禁用 PyTorch；改为比较 `version.parse(...).base_version` 后解决。
- **FSDP 导入兼容**：对缺失的 `CPUOffloadPolicy / MixedPrecisionPolicy` 增加 try/except 回退。
- **venv 使用系统 PyTorch**：通过 `/opt/infinilm-env/lib/python3.12/site-packages/system_dist.pth` 暴露 `/usr/local/lib/python3.12/dist-packages`。
- **静态缓存混合模型推理**：`StaticScheduler` 分配静态 cache row 时补充 `req.mamba_cache_index = row`，解决 `Request ... has no assigned mamba cache index`。
- **静态缓存多请求状态修复**：将静态缓存容量设为 2，保留 row 0 为零初始化 recurrent state，请求使用 row 1；同时为混合模型补齐静态 prefill 元数据校验与单物理行 decode 支持。修复前连续请求会复用上一次请求的线性注意力状态，出现复读或乱输出；修复后连续多次请求及 WSL 端到端 case 均正常。
- **注意力后端**：曾尝试 `--enable-paged-attn`，但当前构建缺少 `FlashAttnVarlenFunc` 实现，paged 路径无法运行；当前使用静态 KV cache 路径。
- **Qwen3.5 配置解析**：`qwen3_5_for_causal_lm.cpp` 支持从 `text_config` 读取文本配置并校验顶层 `rope_parameters`。

## 5. InfiniLM 启动配置

服务器上实际启动参数：

```bash
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/opt/infini/lib:${LD_LIBRARY_PATH:-}
MODEL=/data/models/Qwen3.8-27B-GPTQ-G128-iinlm

cd /data/InfiniLM
/opt/infinilm-env/bin/python python/infinilm/server/inference_server.py \
  --device nvidia --model "$MODEL" --host 0.0.0.0 --port 8000 \
  --dtype bfloat16 --tool-call-parser qwen3_coder --disable-prefix-caching \
  --max-cache-len 8192 --max-new-tokens 512 --temperature 0.0
```

说明：

- 使用 `qwen3_coder` 解析器配合 InfiniCoder 的原生工具调用协议。
- 静态 KV cache 长度 8192，容量 2 行（row 0 保留为零状态，row 1 为请求工作行）；16 个全注意力层 KV cache 约 1 GiB，加上线性注意力状态后整体仍较小。
- InfiniLM 当前不支持将 KV cache 放到主机内存，也没有相关 CLI 参数；`--kv-cache-dtype int8` 可用于进一步压缩 KV，但尚未在当前静态注意力路径验证。

## 6. InfiniCoder 配置

- 说明：初期曾在服务器 `/data/InfiniCoder` 克隆验证，后续已清理服务器仓库的跟踪文件改动；服务器仅保留 InfiniLM 推理服务，开发与 Agent 运行统一在本机 WSL 仓库通过 SSH 隧道进行（见 `docs/deployment.md` 第 6 节）。
- 配置 `.env`（被 `.gitignore` 忽略，不纳入仓库），主要项：
  - `AGENT_LLM_BACKEND=infinilm`
  - `MODEL_PATH=/data/models/Qwen3.8-27B-GPTQ-G128-iinlm`
  - `INFINILM_HOME=/data/InfiniLM`
  - `DEVICE=nvidia`、`HOST=127.0.0.1`、`PORT=8000`、`TP_SIZE=1`
  - `INFINILM_PYTHON=/opt/infinilm-env/bin/python`
  - `INFINILM_SERVER_ENTRY=python/infinilm/server/inference_server.py`
  - `INFINILM_BASE_URL=http://127.0.0.1:8000/v1`
  - `INFINILM_MODEL=Qwen3.8-27B-GPTQ-G128-iinlm`
  - `PYTHON_BIN=/opt/infinilm-env/bin/python`
  - `SKIP_INFINILM_INSTALL=1`
  - `LD_LIBRARY_PATH=/opt/infini/lib`
- `configs/model.yaml` 新增（已提交到 `inference` 分支）：
  ```yaml
  model:
    infinilm:
      extra_body:
        chat_template_kwargs:
          enable_thinking: false
  ```
  该配置关闭 Qwen3.5 架构模板的思考模式，使原生工具调用输出更稳定。
- 服务器上执行单元测试：`/opt/infinilm-env/bin/python -m pytest -q tests`
  结果：`41 passed, 1 skipped`。

## 7. 真实端到端验证

运行 `agent-core-loop/cases/textkit-truncate-feature`：

```bash
cd /data/InfiniCoder
./run_agent.sh \
  --repo-path /tmp/infinicoder_case_run/repo \
  --task-file /data/InfiniCoder/agent-core-loop/cases/textkit-truncate-feature/task.md \
  --output-dir /tmp/infinicoder_case_run/out
```

结果与分析：

| 指标 | 结果 |
| --- | --- |
| 最终状态 | `success`（`finish_tool`） |
| 步数 | 6 |
| LLM 调用次数 | 6 |
| Prompt / Completion tokens | 19720 / 699（合计 20419） |
| 工具调用 | 8 次（`list_files` ×1、`read_file` ×3、`apply_patch` ×1、`write_file` ×1、`run_command` ×1、`finish` ×1） |
| 总耗时 | 33.77 秒 |
| 后端标记 | `infinilm`，`is_official_backend=true` |
| 测试验证 | `python -m unittest discover -s . -p "test_*.py"`，8 个测试全部通过 |

执行轨迹概要：

1. 探索仓库并读取 `textkit.py`。
2. 继续读取目标文件内容。
3. 修改 `textkit.py` 新增 `truncate(text, limit)`，新建 `test_truncate.py`。
4. 运行单元测试，全部通过。
5. 读取修改后的文件进行检查。
6. 调用 `finish` 结束任务。

## 8. 当前限制与后续建议

- **远程服务器补丁已归档**：`/data/InfiniLM` 上的 C++ 与 Python 修改已整理到 `deploy/infinilm/overlay/`，模型转换与依赖脚本在 `deploy/infinilm/scripts/` 与 `vendor/`，重部署步骤见 `docs/infinilm_redeploy_guide.md`（原服务器工作区可不再依赖）。
- **注意力后端**：当前仅静态 KV cache 可用；如需更长上下文或更高吞吐，可补齐 `FlashAttnVarlenFunc` 并切换到 paged attention。
- **进一步节省显存（可选）**：
  - 移除纯文本任务不使用的 vision tower 权重（约 0.86 GiB）。
  - 将 `in_proj_z` 从 bf16 改为 W4 量化（约节省 2.5 GiB）。
  - 验证 `--kv-cache-dtype int8` 在静态注意力路径的可用性。
- **凭据管理**：服务器登录凭据与 GitHub token 不应写入仓库或脚本；如需长期使用，应轮换并妥善保存。
- **文档同步**：`docs/deployment.md` 已更新验证状态与待办清单，组委会正式环境确定后继续同步。
