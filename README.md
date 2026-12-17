# Harness 自改进的压缩方向

针对当前 **harness 自改进只会膨胀、不会收缩**的问题：AI 每一轮都针对眼前的失败加补丁，
后来的通用机制把老补丁的活接走了，但老补丁仍在被调用、测试仍在通过、经验记录里仍写着"重要"，
于是没有一个系统会删它。本仓库研究的是：**能不能把"已被取代的功能"识别出来并删掉，同时通过率不掉。**

- 不训练模型权重，改的是 harness（提示、工具、控制流、上下文管理）。
- 被测对象是别人的：HGM（Huxley-Gödel Machine）作为主底座，Terminus-2 作为对标锚点。
- 数据集是别人的：SWE-bench Verified 子集 + Polyglot 多语言小题。
- 我们只做外层：压缩判据、实验流程、归因算法。

当前主线代码是 `squeeze/`（压缩方向，2026-12-17，v8）；`evo/` 与 `evo_mcp/` 是前一阶段的实验工具，仍在仓库并带测试。

## 三个指标（非补偿，缺一不可）

| 指标 | 口径 | 要求 |
|---|---|---|
| S 通过率 | strict pass@1，分母固定（题数 × k），超时/缺失记 0 | 非劣（不掉） |
| K 净代码行 | `K_lines_nb`：tokenize 排除空行、注释、docstring | 显著下降 |
| C 成本 | 每步 token、工具调用数、墙钟 | 不升 |

只看物理行下降不算成果——"拆函数"是搬家，只有"合"和"删"才降 K。

## 目录

| 路径 | 内容 |
|---|---|
| `squeeze/` | 当前主线：压缩/简化方向（S0–S4 流程 + 静态门 + 审查门 + 行为测试门 + 程序侧 diff 规范化），仅依赖标准库与 `openai` |
| `evo/` | 前一阶段核心库：判据（gate）、度量（kmetrics）、消融、简化、归因、演化编排 |
| `evo_mcp/` | MCP server（6 只读 + 2 受控写工具） |
| `tests/` | 67 个测试文件（pytest；`test_squeeze_tool.py` 含 46 个 squeeze 用例） |
| `specs/` | 任务集清单与基准规格 |
| `vendor/terminus2/` | 官方 Terminus-2 源码，只读参照，不修改 |
| `configs/` | 外部 MCP server 示例配置 |
| `agents.md` | 工程纪律（改代码前必读） |

`docs/`（架构文档）、`论文准备/`（论文材料）、`runs/`（实验产物）、`external/`（数据集与第三方仓库）
**不在本仓库**，需要时联系维护人。

## 快速开始

```bash
python -m venv .venv
# Windows
.venv/Scripts/python.exe -m pip install -e ".[dev]"
.venv/Scripts/python.exe -m pytest
.venv/Scripts/python.exe -m evo --help
.venv/Scripts/python.exe -m squeeze --help
# Linux/macOS 换成 .venv/bin/python
```

依赖：`radon / PyYAML / filelock / openai`，测试需 `pytest`（`pip install -e ".[dev]"`）；`mcp` 是可选扩展（`pip install -e ".[mcp]"`）。
**不要引入 numpy / pandas / scipy / matplotlib**——统计口径（dS 不对称、噪声带、δ 地板）是手写的，通用库会覆盖语义。

## 外部依赖（本仓库不含，按地址自行拉取）

### 被测底座

| 资源 | 用途 | 地址 |
|---|---|---|
| HGM | 主被测对象（树搜索式自改进 coding agent） | https://github.com/metauto-ai/HGM |
| HGM 论文 | 方法依据（ICLR 2026 oral） | https://arxiv.org/abs/2510.21614 |
| SWE-bench | 真实仓库修复评测 | https://github.com/SWE-bench/SWE-bench |
| SWE-bench Verified 子集 | `small.json`(10) / `medium.json`(50) / `big.json`(140)，随 HGM 仓库提供 | 见 HGM `swe_bench/subsets/` |
| Polyglot | 6 语言小题（java/py/rust/js/go/cpp） | 见 HGM `polyglot/`，`prepare_polyglot_dataset.py` |
| Terminus-2 / Harbor | 对标锚点与执行底座 | https://github.com/laude-institute/harbor |
| Terminal-Bench 2.1 | 泛化性验证集（89 题） | https://github.com/harbor-framework/terminal-bench-2-1 |

### 直接对标工作

| 工作 | 代码 | 我们对照的点 |
|---|---|---|
| RRSI | https://github.com/google-research/rrsi | 评前 critic、噪声地板 δ、成本规则、剪枝窗口 |
| ModularRSI | https://github.com/IQuestLab/ModularRSI | 模块级信用分配、合并复测 |
| HarnessPro | https://github.com/pzs19/HarnessPro | 性能—成本 Pareto |
| RHO | https://github.com/wbopan/retro-harness | 无标签轨迹、核心集 |
| AHE | https://github.com/china-qijizhifeng/agentic-harness-engineering | 组件/经验/决策三层可观测 |
| TTHE | https://github.com/junnie00/TTHE | test-time 演化与泄漏风险 |

论文原文与 22 个对标仓库的快照在本地 `external/`，不入库。

## 数据与凭据

- **不含任何 API key**。运行需要自己的 `DEEPSEEK_API_KEY`，通过环境变量注入，不要写进代码。
- **不含实验产物**。`runs/` 下的轨迹、patch、评测结果全部不入库，需要时单独提供。
- 提交前 `git status` 确认没有 `.env`、`*.pem`、`runs/` 混入。

## 纪律（摘要，完整版见 `agents.md`）

1. 同一条件跑 10 次 = 10/10 才算可复现错误；n<10 不作优化证据。
2. 一次只改一处，改前预注册（主指标 / 不可退项 / 条数）。
3. 泄漏筛查在评测之前，顺序不可换。
4. 判定非补偿：分数、成本、代码量是"与"关系，高分不能补成本超支。
5. 措辞不超证据："没测出影响" ≠ "没用"；任何数字都要能追到一条命令。
