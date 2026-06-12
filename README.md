# fto_screen — FTO 专利粗筛 LLM 批量预分类工具

读取专利导出表，对每件专利调用 LLM 做三分类（不相关 / 保留 / 不确定），产出分类结果表和智慧芽检索式清单。

**核心质量约束**：宁可误判为"保留"，不可把相关件判为"不相关"。所有工程决策在歧义时向这个方向倾斜。

## 功能

- **三分类**：不相关 / 保留 / 不确定，依据注入的标引指南全文
- **独权切分 + 兜底**：自动从权利要求全文提取独立权利要求；切分失败时全文送入并降级判定
- **执行门槛**：仅 `不相关 + confidence=high + 无任何标记` 的件进入可执行清单，其余"不相关"归入待抽检
- **断点续跑**：每件结果立即追加写入 JSONL，中断后重跑自动跳过已完成件
- **金标准评测**：漏检率（双口径）、剔除率、混淆矩阵、漏检件全清单
- **批量打包**：多件专利共享一份 system prompt，根据模型上下文自动计算 batch_size
- **速率限制**：滑动窗口 RPM 限制，适配 coding plan API
- **多 Provider**：支持 Anthropic（含 Ark 代理）和 OpenAI 兼容接口

## 安装

```bash
git clone https://github.com/einburgbu/fto_screen.git
cd fto_screen
pip install -e .
```

安装后即可在任意目录使用 `fto` 命令。

## 快速开始

### 1. 配置 API 凭据

在项目根目录创建 `.env`：

```bash
# Anthropic / Ark 代理
ANTHROPIC_AUTH_TOKEN=你的token
ANTHROPIC_BASE_URL=https://ark.cn-beijing.volces.com/api/coding

# 或 OpenAI 兼容服务
# OPENAI_API_KEY=sk-xxx
# OPENAI_BASE_URL=https://api.deepseek.com
```

### 2. 准备文件

| 文件 | 说明 |
|---|---|
| 专利数据 | `.xlsx` 或 `.csv`，智慧芽导出 |
| 标引指南 | `.md` 文件，全文注入 system prompt |
| `config.yaml` | 列映射 + 运行参数（已提供模板） |

### 3. 运行

```bash
# 检查 prompt 是否正确（不调 API，不花钱）
fto dry-run -i data.csv -n 3

# 小批量试跑
fto run -i data.csv -n 50

# 全量跑
fto run -i data.csv

# 评测（需金标准文件）
fto eval --gold gold.csv
```

## 命令

### `fto run` — 执行批量分类

```bash
fto run -i <文件或目录> [-c config.yaml] [-g 指南.md] [-o output] [-n 50]
```

| 参数 | 说明 |
|---|---|
| `-i, --input` | 专利数据文件或目录（自动扫描 .csv/.xlsx） |
| `-c, --config` | 配置文件，默认 config.yaml |
| `-g, --guide` | 标引指南文件，覆盖配置 |
| `-o, --out` | 输出目录，默认 output |
| `-n, --limit` | 仅处理前 N 件，0=全部 |

输出产物：

- `results.jsonl` — 逐条追加，断点续跑依据
- `results.csv` — 全量结果表（id, title, verdict, confidence, reason, hit_codes 等）
- `irrelevant_for_patsnap.txt` — 可执行不相关清单（智慧芽检索式格式）
- `run.log` — 运行日志

### `fto dry-run` — 检查 prompt，不调 API

```bash
fto dry-run -i data.csv -n 3
```

打印前 N 件的完整 prompt，验证指南注入、独权切分、截断是否正确。**首次使用新数据务必先跑这个。**

### `fto eval` — 金标准评测

```bash
fto eval --gold gold.csv
```

从已有 `results.jsonl` 读取结果与金标准比对，输出：

- `eval_report.md` — 漏检率、剔除率、混淆矩阵
- `missed_cases.csv` — 漏检件全清单

金标准文件格式：CSV，至少两列 `id, human_label`（不相关/低相关/高相关/待澄清）。

### `fto models` — 查看可用模型

```bash
fto models
```

显示 models.yaml 中所有模型的上下文窗口、价格，以及当前配置的 auto batch_size。

## 配置

### 切换模型

改 `config.yaml` 两行即可：

```yaml
llm:
  provider: "openai"        # anthropic | openai
  model: "deepseek-chat"    # 需匹配 models.yaml
```

对应 `.env` 中配好 API 凭据，batch_size 会根据模型上下文自动重算。

### 速率与并发

```yaml
concurrency:
  max_workers: 2     # 并发线程数
  rpm: 10            # 每分钟请求上限（0=不限）
batch_size: 5        # 每批打包件数（0=自动计算）
```

coding plan API 建议 `max_workers: 2, rpm: 10`。batch_size=0 时根据模型 context_window 自动计算。

### 列名映射

智慧芽导出列名变化时改 `config.yaml` 的 `columns` 节：

```yaml
columns:
  id: "公开(公告)号"
  application_no: "申请号"
  title: "标题"
  abstract: "摘要"
  claims: "独立权利要求"
  applicant: "[标]当前申请(专利权)人"
```

## 断点续跑

直接重跑同一命令即可。已成功的件按 id 跳过，"调用失败/解析失败"的件自动重跑。

## 项目结构

```
fto_screen/
├── cli.py                  # typer CLI 入口
├── config.py               # 配置加载（项目根目录自动定位）
├── loader.py               # 数据加载、族去重、失效过滤
├── claims_parser.py        # 独权切分 + 兜底逻辑
├── prompt_builder.py       # system/user prompt 构建、批量打包
├── llm_client.py           # Provider 调度、速率限制、重试
├── validator.py            # JSON 解析、业务校验、执行门槛
├── writer.py               # JSONL 追加、CSV/检索式输出
├── eval.py                 # 金标准评测
└── providers/
    ├── base.py             # LLMProvider 协议 + 工厂
    ├── anthropic_provider.py  # Anthropic / Ark 代理
    └── openai_provider.py     # OpenAI / DeepSeek / vLLM
config.yaml                 # 列映射 + 运行参数
models.yaml                 # 模型参数表（上下文、价格）
pyproject.toml              # 包配置，fto 命令入口
.env                        # API 凭据（不入 Git）
```

## 依赖

- Python 3.10+
- pandas, openpyxl — 数据读取
- anthropic — Anthropic SDK
- pyyaml — 配置加载
- typer — CLI
- python-dotenv — .env 加载
- openai（可选）— OpenAI 兼容 Provider

## License

MIT
