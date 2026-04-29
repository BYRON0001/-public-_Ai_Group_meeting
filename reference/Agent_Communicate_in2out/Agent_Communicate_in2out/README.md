# in2out 项目说明（新接手必读）

## 1. 这个项目在做什么

这个项目把一个多智能体编排输入（`input.json`）转成结构化输出（`output.json`）。

当前版本的核心策略是：

1. 只读取 `input.snapshots` 列表。
2. 按列表顺序一条一条处理（每个 snapshot 当作一个 step）。
3. 每个 step 单独调用一次 LLM，判断：
   - 是否需要 agent 交互；
   - 谁和谁交互；
   - 为什么要交互。
4. 汇总成统一输出：
   - `total_steps`
   - `step_outputs`（与 snapshot 数量一一对应）。

不再使用旧版“先打分选边 + 阈值过滤”的决策流程。

---

## 2. 目录结构与职责

```text
in2out/
├─ fit_runner.py                  # 运行入口（CLI、single/dataset 模式、日志、报表）
├─ orchestrator_fit/
│  ├─ edge_policy.py              # 主业务：step 拆解、逐 step 调 LLM、输出组装
│  ├─ inference.py                # LLM 调用封装（doubao/openai_compatible/ollama）
│  ├─ validator.py                # 输出 schema 校验 + 一致性检查
│  ├─ jsonc.py                    # JSON/JSONC 读写工具
│  └─ __init__.py
├─ config/
│  └─ hyperparams.jsonc           # 默认参数配置
├─ out/                           # 运行产物（prediction/report/summary 等）
└─ README.md
```

---

## 3. 一次运行的完整链路

入口：`fit_runner.py`

1. 读取配置（`config/hyperparams.jsonc` + CLI 覆盖）。
2. 构造 `InferenceConfig`（模型后端、超时、温度、token 等）。
3. 进入预测主流程（`_predict_dataset_output`）。
4. `run_minimal_pipeline`（`orchestrator_fit/edge_policy.py`）执行：
   - `_split_input_into_steps`：按 `snapshots` 顺序拆成 step。
   - `_analyze_step_interaction_with_llm`：每个 step 调一次 LLM。
   - `_normalize_step_interaction_output`：清洗 LLM 返回。
5. 得到 `output_obj`，再走 `validator.py` 做 schema/一致性校验。
6. 写 `output` 和 `report`。

---

## 4. 当前输入/输出格式（重点）

## 4.1 输入（关键字段）

最关键的是：

- `snapshots`: `list`

项目当前按这个列表逐条处理，不依赖其他拆分规则。

## 4.2 输出（当前主格式）

```json
{
  "total_steps": 3,
  "step_outputs": [
    {
      "step": 1,
      "need_interaction": false,
      "interaction_pairs": [],
      "why": "..."
    },
    {
      "step": 2,
      "need_interaction": true,
      "interaction_pairs": [
        {
          "from_agent": "planner",
          "to_agent": "executor",
          "why": "..."
        }
      ],
      "why": "..."
    }
  ]
}
```

约束：

- `total_steps == len(step_outputs)`
- `step_outputs[i].step` 是 step 序号（按 snapshots 顺序，从 1 开始）。
- `need_interaction=true` 时通常应有 `interaction_pairs`。

校验在：`orchestrator_fit/validator.py`

---

## 5. 如何运行

## 5.1 单文件模式

```bash
python fit_runner.py --mode single
```

常用参数：

- `--input`：输入文件路径
- `--output`：输出文件路径
- `--report-output`：校验报告路径
- `--step-concurrency`：step 级并发数（默认 1）

示例：

```bash
python fit_runner.py --mode single --input xxx/input.json --output out/prediction.json --step-concurrency 4
```

## 5.2 批量模式（dataset）

```bash
python fit_runner.py --mode dataset
```

读取 `input_data_dir` 下实例并批量产出结果，写 summary/calibration 报告。

---

## 6. 配置项说明（`config/hyperparams.jsonc`）

高频项：

- 推理后端：
  - `backend`：`doubao` / `openai_compatible` / `ollama`
  - `model`
  - `api_base`
  - `api_key`（建议留空，走 `.env`）
- 生成控制：
  - `temperature`
  - `max_tokens`
  - `timeout_sec`
- 运行控制：
  - `step_concurrency`：单 input 内 step 并发数
  - `max_instances`：batch 最多处理实例数
  - `overwrite`：是否覆盖已有 output
  - `stop_on_error`：遇错是否立刻停
- 路径：
  - `input` / `output` / `report_output`
  - `input_data_dir` / `summary_output` / `calibration_report_output`

说明：

- 旧参数 `edge_topk`、`comm_threshold` 仍保留在 CLI/配置中用于兼容，但当前 step 直连策略不再依赖它们做核心决策。

---

## 7. 如果要修改，改哪里

## 场景 A：改“step 如何从输入里取”

文件：`orchestrator_fit/edge_policy.py`  
函数：`_split_input_into_steps`

当前行为：严格按 `snapshots` 顺序逐条取。  
想改成别的拆分方式（如按 step 分组）就在这里改。

## 场景 B：改“LLM 提示词 / 输出要求”

文件：`orchestrator_fit/edge_policy.py`  
函数：`_analyze_step_interaction_with_llm`

这里控制 system/user prompt、要求返回哪些字段、解释粒度。

## 场景 C：改“LLM 输出清洗规则”

文件：`orchestrator_fit/edge_policy.py`  
函数：`_normalize_step_interaction_output`

例如：

- 去重规则
- 非法 pair 过滤规则
- 默认 `why` 文案

## 场景 D：改并行策略

文件：`orchestrator_fit/edge_policy.py`  
函数：`run_minimal_pipeline`

当前用 `ThreadPoolExecutor` 做 step 并行，且按原顺序回填结果。

## 场景 E：改输出 schema

文件：`orchestrator_fit/validator.py`

- `validate_output_schema`：结构校验
- `check_consistency`：一致性告警

如果新增/删减字段，这里必须同步修改。

## 场景 F：改命令行参数与运行模式

文件：`fit_runner.py`

- `parse_args`：参数定义
- `_predict_dataset_output`：单次预测流程
- `_run_dataset_mode`：批处理流程

## 场景 G：改后端接口或重试策略

文件：`orchestrator_fit/inference.py`

---

## 8. 新人接手建议流程

1. 先跑：
```bash
python fit_runner.py --help
```
2. 再跑一个 single：
```bash
python fit_runner.py --mode single
```
3. 看输出：
   - `out/prediction.json`
   - `out/report.json`
4. 对照代码看主链路：
   - `fit_runner.py -> run_minimal_pipeline -> validator.py`

---

## 9. 常见问题

## Q1: 为什么速度慢？

A: 每个 snapshot 都会触发一次 LLM 调用。  
可先提高 `step_concurrency`，再根据 API 限流调优。

## Q2: 为什么 schema 不通过？

A: 先看 `out/report.json` 的 `prediction_schema_errors`，再对照 `validator.py`。

## Q3: 想快速验证改动是否破坏代码？

A: 跑：

```bash
python -m py_compile fit_runner.py orchestrator_fit/edge_policy.py orchestrator_fit/validator.py
```

