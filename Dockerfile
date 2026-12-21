# InfiniCoder 运行环境（中期框架版，待结合 InfiniLM 正式环境补全）
FROM python:3.11-slim

WORKDIR /opt/infinicoder

RUN apt-get update && apt-get install -y --no-install-recommends \
    git bash curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir -r requirements.txt

COPY agent ./agent
COPY configs ./configs
COPY install.sh start_model.sh run_agent.sh ./
RUN chmod +x install.sh start_model.sh run_agent.sh

# InfiniLM 及其依赖由 install.sh 在目标环境中准备（模型权重需由外部挂载）
ENTRYPOINT ["bash"]
