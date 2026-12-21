# 恒源云上：把 Agent 指向云端 7B Qwen 服务（7B 真案例验证）
# 注意：这是开发验证后端，不是正式 InfiniLM，报告里分开写。

export AGENT_BASE_URL="http://127.0.0.1:8000"
export AGENT_MODEL="qwen2.5-7b-cloud"
export AGENT_LLM_BACKEND="cloud"     # 标记非正式后端
export AGENT_MAX_NEW_TOKENS="512"    # 云上有 GPU，可以放宽
export AGENT_TIMEOUT_S="300"
export AGENT_TEMPERATURE="0.0"
export AGENT_MAX_RETRIES="1"
export AGENT_MAX_ITERATIONS="12"
export AGENT_MAX_REPAIR_ROUNDS="3"

# 云端 7B 服务参数
export QWEN_MODEL_PATH="/models/Qwen2.5-7B-Instruct"   # 按实际下载路径改
export QWEN_MODEL_ID="qwen2.5-7b-cloud"
export QWEN_DEVICE="cuda"        # 4090 用 GPU
export QWEN_PORT="8000"
