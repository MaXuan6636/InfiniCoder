# 恒源云上：把 Agent 指向队友 C 部署的 InfiniLM（正式联调）
# 这是正式后端（is_official=true），结果可作正式实验数据。

# 若 InfiniLM 与 Agent 在同一台机器：
export AGENT_BASE_URL="http://127.0.0.1:8000"
# 若在不同机器：export AGENT_BASE_URL="http://<InfiniLM机器IP>:8000"

# 关键：model id = InfiniLM 服务的模型目录 basename（不是 HF 名）
export AGENT_MODEL="Qwen3.8-27B-W4A16"    # 按队友实际 served id 改
export AGENT_LLM_BACKEND="infinilm"        # 正式后端
export AGENT_MAX_NEW_TOKENS="512"
export AGENT_TIMEOUT_S="300"
export AGENT_TEMPERATURE="0.7"
export AGENT_TOP_P="0.8"
export AGENT_MAX_RETRIES="2"
export AGENT_MAX_ITERATIONS="12"
export AGENT_MAX_REPAIR_ROUNDS="3"
