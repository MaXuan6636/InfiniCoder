# benchmarks

自建评测任务集（成员 B 主导，三人共建）。

## 任务目录格式

```text
benchmarks/tasks/<task-id>/
├── task.md          # 自然语言开发需求（与 --task-file 一致）
├── repo/            # 初始代码仓库（或脚本准备方式说明）
├── test.sh          # 验收测试命令（功能测试 + 兼容性测试）
└── meta.json        # 任务类型（feature / bugfix / refactor）、语言、难度
```

## 评测流程

1. 复制 `repo/` 到临时工作目录。
2. 运行 `./run_agent.sh --repo-path <work> --task-file task.md --output-dir <out>`。
3. 在隔离环境中执行 `test.sh`，记录功能通过率、兼容性通过率、完整任务成功率。
4. 从 `metrics.json` 汇总成功任务平均 Token、平均耗时、异常退出率。

## 评测指标（六项核心指标）

- 功能通过率
- 兼容性通过率
- 完整任务成功率
- 成功任务平均 Token
- 平均执行时间
- 异常退出率

## 已有任务

- `tasks/add-mul-feature/`：Python 小型仓库，新增函数并补充测试。
