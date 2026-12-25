# 中期仓库交付执行方案（成员 C）

适用时间为 12 月 23 日至 25 日中期提交前。按 12 月 24 日完成可评审版本安排，实际截止时间以组委会通知为准。本文是开发交接说明，独立报告的正文只引用公开资料。

**交给执行模型的指令**

> 本文记录阶段执行方案。先确认分支和已有改动，再实现 P0、跑测试、产出可重放的离线演示和结果摘要。能连接已配置的开发服务时补真实对照。根据实际证据同步 README 和 `docs/中期报告.md`，给出变更清单、复现命令、实测结果和未验证项。保留用户及队友已有改动。版本提交、推送和对外提交均以用户明确指示为准。

**01　中期要证明什么**

评审者拿到仓库后，应能通过一条命令看到相同任务在固定策略和新策略下的决策差异，能追踪一次决策从输入状态到实际 HTTP 请求，再到工具结果和下一轮反馈。首个可展示的行为是同一错误在一次编辑后重复出现时，模型获得一次检查假设的提示。若失败集合缩小、仅重跑命令或服务超时，不触发同样的干预。第二个行为是长输入挤占窗口时，策略主动限制输出并保护后续验证额度。

| 优先级 | 成果 | 完成判据 |
| --- | --- | --- |
| P0 必交 | 可选策略、配置、主循环接入、日志 | 默认行为兼容，启用新策略后能在测试服务收到不同请求，代码路径由真实主控调用 |
| P0 必交 | 可重复的测试与演示、独立验收、提交材料 | 无 GPU 也可复跑，成功与失败均留证，README 入口可用，报告数据能逐项解释 |
| P1 有服务优先 | InfiniLM 一次基线与一次新策略对照 | 同一环境、同一任务、不同干净副本、保留外部验收退出码与用量 |
| P1 有余力 | 逐请求思考开关与 B1/A1 消融 | 已确认后端行为与工具回填，并能区分请求值和实际生效值 |
| 后续研究 | 学习型路由、多候选、KV 缓存、算子改造 | 不占用本次核心交付时间 |

建议安排约 30 分钟核查、2 小时策略与测试、2 小时主控和请求集成、1.5 小时演示与证据、1 小时报告与交付复核。服务探活可提前做。若只剩两小时，优先跑通一次真实主控下的闭环，缩减矩阵到 baseline 与 feedback_v1 两组，先固定思考关闭。保留预算边界测试、一次性反馈、外部验收和证据标记。

**02　先核实工作区和基线**

在仓库根目录运行以下命令，保存基线测试数量、失败名称与原因。当前规划基于 inference 分支 8026689 的根目录实现。新分支可能已合入 A 的代码，按功能定位，不依赖固定行号。

~~~bash
git status --short --branch
git log -1 --oneline
git ls-files --stage install.sh start_model.sh run_agent.sh
python3 --version
python3 -m unittest discover -s tests -v
rg -n 'build_options|record_step|failure_fingerprints|trajectory|recipe_policy|generate\(' agent
rg -n 'config|mock|backend' agent/main.py agent/config.py run_agent.sh
cat benchmarks/tasks/add-mul-feature/test.sh agent-core-loop/cases/textkit-truncate-feature/test.sh
~~~

依赖缺失时用临时虚拟环境安装 requirements.txt。先检查是否有仓库协作指引。当前可能存在用户修改的 .gitignore、未跟踪报告和多份草稿。只在根目录 agent/ 实现功能，agent-core-loop/ 仅复用案例。保留团队其他工作线，避免整文件覆盖 controller、配置和报告。记录单元测试中 live 用例跳过的原因。对比前后失败列表，原有失败也要披露。

读代码时把下列位置对照起来。主控生成消息、确定策略、构造工具定义的先后顺序尤其重要。

| 现有位置 | 核对事项 | 建议修改边界 |
| --- | --- | --- |
| agent/recipe/budget_policy.py | build_policy、build_options、现有 baseline 和 stage_aware | 复用配置工厂与旧接口，新增决策方法，明确拒绝未知策略名 |
| configs/agent.yaml、configs/model.yaml、agent/config.py | 默认策略、配置层级、后端覆盖 | 保留默认 baseline，增加可选配置、实验入口和有效值校验 |
| agent/controller.py、agent/budget.py | 当前请求前的预算检查、命令结果处理和退出路径 | 在请求前决策、工具后更新证据、现有落盘路径统计，每次任务重置状态 |
| agent/testing/error_analyzer.py、agent/state.py | 错误指纹与阶段来源 | 消费现有输出，单独构造可比测试信号。现有累计命令失败次数不代表连续测试失败 |
| agent/llm/openai_client.py、agent/llm/infinilm_client.py | 请求白名单和 extra_body 的最终覆盖顺序 | 局部、按请求合并允许字段，禁止策略私有字段进入 HTTP |
| tests/test_pipeline.py、tests/test_native_tool_calls.py、tests/test_infinilm_service.py | 既有接口、回填校验与服务契约 | 增量测试并复用本地测试服务器 |

**03　先写失败测试，再实现独立策略**

建议新增 agent/recipe/feedback.py 和 tests/test_recipe_feedback.py。策略类只处理结构化输入，禁止读取文件、调用模型或执行工具。可用标准库 dataclass。名称可随现有接口调整，保持以下语义。

~~~text
Observation
  stage, last_finish_reason, edit_revision
  test_scope, collected_cases, failed_cases, fingerprint, evidence_complete
  remaining_tokens, remaining_seconds, prompt_tokens, count_source
  context_limit, output_limit, reserve_tokens, safety_margin
Decision
  mode, reason, max_tokens, thinking_requested, action
  intervention, event_key, limits, count_source
action 取 generate / stop_budget / stop_context
mode 取 direct / analyze / reflect
~~~

把历史状态放在单次任务的会话对象，策略判断尽可能是纯函数。用同一输入重复调用不能多次消耗反思机会。只在请求实际发出时登记事件。若已有统一状态对象，添加最少的新字段。第一版支持以下组合，便于控制变量。

| 运行标签 | 配置 | 用途 |
| --- | --- | --- |
| B0 | baseline，思考关闭 | 复现当前默认请求 |
| B2 | stage_aware，思考关闭 | 复用现有阶段额度 |
| V1-budget | feedback_v1，feedback_enabled=false，思考关闭 | 单独观察联合预算 |
| V1-full | feedback_v1，feedback_enabled=true，思考关闭 | 同额度算法下增加反馈干预 |

配置建议放在现有 recipe 节点下。先确认 YAML 读取实际采用的层级。下面数值供离线测试，真实环境在结果中记录有效配置。

~~~yaml
recipe:
  policy: baseline
  feedback_v1:
    feedback_enabled: true
    thinking_mode: "off"
    context_limit: 8192
    output_limit: 512
    reserve_tokens: 1024
    safety_margin: 64
    min_output_tokens: 128
    reserve_seconds: 30
    max_reflections_per_task: 2
~~~

512 是本实验主动设置的输出保护上限。服务启动默认值和客户端 2048 请求的优先级需要实测。预留 1024 是实验参数，无法保证覆盖下一轮完整输入。统计额度裁剪的具体原因。思考模式使用明确枚举字符串，避免 YAML 将 off 解析为布尔值。优先使用已有配置文件覆盖入口，缺失时给实验脚本增加参数，在进程内构建配置副本。禁止原地反复修改共享 YAML。默认启动接口保持可用。

**04　实现联合预算，形成第一个可验收增量**

先用动作对应的阶段额度确定 D。复用现有 stages 额度表，避免再次叠加旧策略按累计失败次数翻倍与四分之一裁剪。H 为实验或已验证服务的单次上限，L 为上下文容量，P 为本轮完整请求输入量，R 为请求前任务余额，V 为验证预留，δ 为估算余量。全部以 Token 计。

~~~text
context_room = L - P - δ
task_room    = R - P - V - δ
M = max(0, min(D, H, context_room, task_room))
~~~

1. 在最终消息、工具定义及反馈提示都已确定后计算 P。优先复用模型同版本 tokenizer 和聊天模板，记录计数来源。离线单测注入固定计数器。没有 tokenizer 时可按紧凑 JSON 的 UTF-8 字节数估计消息和工具，并标 estimated_bytes。字节数可能严重高估，只用于保守预警或单独的估算实验，不能拿它冒充实际 Token。若估算导致正常样例全部中止，切换为显式标记的观测模式，仅执行阶段和单轮上限，同时将未生效的窗口约束标注出来。
2. 预算未启用时对应项视作无上限，已启用且耗尽时立即停止。M 小于 min_output_tokens 时按最紧约束返回明确原因，走主控统一退出与落盘流程。禁止将 0 发给后端或抬到 128 后越界。首版可以直接结束，避免在自动压缩上侵入 A 的模块。
3. 时间不足 reserve_seconds 时不发起额外反思。总时限已耗尽按原预算退出。最后验证或收尾释放预留要有可观测条件，若无法识别则维持保守预留，注明限制。实际扣账只按服务返回的 usage 计算一次。缺少 total 时能从输入和输出重建则重建，否则记为缺失并标明统计不完整。
4. 截断且参数不完整时禁止执行残缺编辑，保留错误分类，提示缩短或拆分下一次编辑。先检查响应结束原因再进入文本协议兜底。原生多工具回填保持配对，避免重复执行已经成功的写操作。

验算必须通过。D=1536、H=2048、L=8192、P=7600、R=12000、V=4000、δ=64 时，窗口剩 528、任务剩 336，输出为 336。只把 R 改为 11700，任务剩 36，低于 128，模型调用次数应为 0。再测试恰好 128、负余额、禁用总预算、消息含中文、工具定义增大、动态提示加入后重算。

**05　实现反馈触发及 HTTP 接入**

先支持一种能可靠解析的测试格式，例如 Python unittest 的 verbose 输出。用测试固定样例实现证据提取，命令执行失败、环境异常、超时、日志截断、收集错误和缺失用例名均判为 unknown。仅有退出码、失败次数或摘要行不足以判断停滞。实际工具输出缺少完整字段时保守降级。若当前工具没有截断标记，增加兼容元数据或仅接收能核实完整性的数据。独立验收结果禁止喂给 Agent。

1. 仅在成功且确有内容变化的写入、补丁或回滚后推进 edit_revision。无法判定时不推进。按命令、工作目录、测试选择参数和已收集用例形成 scope。保存最近两次同范围可比观测，切换任务清空。
2. 对比失败集合。出现新失败优先标 regression，严格缩小判 progress。两次间完成了修改、非空失败集合相同且主指纹相同才判 stalled。相同命令无修改重跑时不新增反思。未知证据打断连续判断。成功测试和实质进展结束当前事件。
3. 同一事件键由范围、失败集合和主指纹构成，排除轮次与编辑序号。反思对同一事件最多一次，另受任务反思次数与时间余量限制。更新后动作必须实际改变请求。第一版可在完整工具回填之后向本轮消息副本附加一句“同一测试在修改后仍以相同方式失败。请检查原假设，选择一个能区分原因的最小验证操作，再决定是否继续修改。” 保留旧消息顺序与工具 ID，避免污染后续历史。禁止记录模型内部推理内容。
4. 在 agent/controller.py 中将上述决策转换为允许的客户端选项。传给 generate 的 max_tokens 必须等于决策结果。保留既有 tools 和 tool_choice。HTTP 测试捕获最终 JSON，确认提示出现且只出现一次，reason、event_key、stage 等内部字段未透传。
5. P1 才实现 thinking_mode=auto。限定 InfiniLM，逐请求复制并合并 chat_template_kwargs，验证 false → true → false 与原生工具回填。服务接受参数仅能证明传输成功。缺少模板行为或可观测用量证据时，实际生效字段为 unknown。没有真实逐轮切换验证时，V1-full 不能标作报告中的 A3。

**06　轨迹、指标与最小测试集**

沿用现有日志格式，优先在已有模型事件加 recipe 字段。若外部消费者对格式敏感，新增独立 recipe.jsonl，用 run_id、step 对齐。每轮记录策略名、阶段、观测分类、动作、原因、额度各项、计数来源、请求上限、是否干预、思考请求值、结束原因、实际用量和延迟。预算退出也写最后一个决策。metrics.json 追加裁剪次数、干预次数、截断次数、用量缺失次数和终止原因。区分逻辑调用与底层 HTTP 重试，无法观测的成本标 unknown。保留 backend 和 is_official_backend，另用 run_kind 区分 offline_fixture、mock_http、infinilm_dev。模拟 HTTP 即使走 InfiniLM 客户端也不得纳入真实结果。

| 用例 | 预期断言 |
| --- | --- |
| 旧配置、未指定策略、未知策略 | 前两项默认行为一致，未知值报明确信息 |
| 失败 A → 修改 → 失败 A → 修改 → 失败 A | 只干预一次，捕获请求可见，任务重启后可重新触发 |
| 失败 A → 重跑 A、测试范围变化、仅日志尾部 | 均不触发 |
| {A,B} → {A} 与 {A,B} → {C} | 分别识别进展和回归 |
| 失败 A → HTTP 504 或工具 400 | 不累计测试停滞，保留原错误语义 |
| 多个原生调用后触发反馈 | 所有 ID 成对，干预在最后一条工具结果之后 |
| 截断残缺工具 JSON | 目标文件未变化，无重复写入 |
| 无 usage、零时间余量、最小额度不足 | 缺失可辨认，跳过反思或直接退出，产物可读 |
| 默认后端回归 | 原有 mock、cloud、原生及文本协议测试仍通过 |

**07　生成一键离线证据**

新增 devtools/run_recipe_demo.py，使用标准库加项目现有依赖。下列命令是待实现的验收接口。脚本运行时打印各组结果摘要和证据目录。通过根目录导入真实 controller、客户端和工具执行器，复用本地模拟服务。可通过 python3 -m 运行，避免路径歧义。离线模式只连接本机临时端口并显式构造无密钥测试配置，防止继承 .env 的真实后端。

~~~bash
python3 -m unittest discover -s tests -v
python3 -m devtools.run_recipe_demo --offline --output-dir /tmp/infinicoder-recipe-demo
~~~

设计一个确定性小仓库，包含旧接口兼容测试、一个存在边界错误的函数和完整 verbose 测试。每组创建独立临时副本。模拟模型按相同脚本执行“运行测试 → 一次无效但真实的代码变更 → 再测同一错误 → 读取调用者 → 正确修复 → 复测 → finish”。无效修改不能改变断言内容或用例集合。验证器在副本外单独运行，检查功能与兼容性。先对未修改副本确认新功能验收失败，防止假阳性。可另加一组可控的预算退出样例。

离线组固定相同工具动作，评估策略行为和请求传输，不能据脚本安排的成功或 Token 差异宣称模型能力提升。两次运行使用不同目录，默认不覆盖旧数据。对每组保留 agent.log、trajectory.jsonl、metrics.json、result.json、测试结果、独立验收输出和代码差异。若新文件未被 git diff 捕获，另行保存新增文件清单和内容差异。对照摘要至少含下列字段。

~~~text
run_kind, task_id, policy, feedback_enabled, model, revision, dirty
agent_exit, acceptance_exit, functional_pass, compatibility_pass
steps, llm_calls, interventions, clamp_count, stop_reason
prompt_tokens, completion_tokens, usage_source, wall_seconds
~~~

脚本验收失败、缺少必要产物或策略动作与预期不符时退出非零，记录具体组别和原因。预期的预算退出由单独的负例断言判断。把可提交的脱敏精简样例放在 examples/recipe_demo/，包括 summary.json、关键轮次决策和复现说明。若含模拟用量，明确标为模拟值。原始轨迹和完整临时仓库保留在输出目录，避免把本地路径、访问凭据、服务器账号、环境文件或无关日志写入交付件。

**08　真实服务可用时的对照**

沿用现有已配置服务，先核实 health、模型标识和原生工具协议。服务不通就记录阻塞，禁止把云端或模拟结果替代真实组。使用 agent-core-loop/cases/textkit-truncate-feature 与 benchmarks/tasks/add-mul-feature，各自先读 test.sh 的工作目录和参数约定，复制 repo 到临时目录，保留任务文件与验收脚本在外部。运行根目录 run_agent.sh 的三个参数，外部验收独立运行并记录退出码。若没有分项结果，分项标为未知。

先跑同任务 B0 与 V1-full。时间允许时加入 B2、V1-budget 和可重复失败任务，记录是否真正触发。每次重置副本，固定模型、温度、总时限与步数、工具集合、输入版本。策略间上限不同须列明，解释干预效果优先比较 V1-budget 与 V1-full。只有一对样本时展示逐任务结果。没有触发就如实报告 0，不为展示效果修改验收条件。真实任务可能耗时较长，先确保离线证据和文档按时交付。

**09　同步报告与仓库，按证据验收**

- README.md 增加一键离线演示、策略配置、输出字段、真实运行条件。保留原统一命令。检查三个脚本可执行位、依赖和从干净副本运行的能力。
- 以 `docs/中期报告.md` 为提交主稿，保留公开参考资料。第 7.4、7.5、7.7 节说明实现、触发限制与未验证项，第 8 章记录离线行为和真实服务结果，第 9 章分列已跑组与计划组。第 6 章和摘要同步实现状态。报告正文不链接仓库文件、内部计划或本文。既有 33.77 s、20,419 Token 属于历史开发案例，不能作为本轮新策略数据，也不能换算 TTFT 或解码速率。
- 提交前运行下列检查，核实未跟踪的新文件也在候选清单内，尤其是中文报告、测试、演示脚本和精简样例。若报告随代码一同交付，确保文件实际进入提交副本。不要用 git add . 批量纳入用户草稿。
- 用候选文件在新临时目录重建一份无 .env 的提交副本，运行同一组单测和离线演示。若仅使用 git archive HEAD，将漏掉未提交成果。可用 git ls-files 与明确选定的新增文件列表复制当前文件内容，保留权限。核查现有部署文档中的私人连接信息，提交副本用通用占位符。不要打包 .git、凭据、原始 Word、缓存、权重和临时工作目录。
- 返回交付摘要，列出策略如何启用、准确测试通过与跳过数、外部验收结果、触发次数、真实服务状态、证据路径和待补项。确认仓库哈希对应哪个版本，工作区有改动时附变更清单。用户另行决定提交渠道和发布时间。

~~~bash
git diff --check
git status --short
python3 -m unittest discover -s tests -v
python3 -m devtools.run_recipe_demo --offline --output-dir /tmp/infinicoder-recipe-review
~~~

**最后自检**　评审者只拿到候选仓库和独立报告，能否运行演示、看到一次具体请求变化、核对修改与外部验收，并准确说出哪些是模拟验证、哪些来自真实推理？四项都有可定位的证据，才将中期实现标为完成。
