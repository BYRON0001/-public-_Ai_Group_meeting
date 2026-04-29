# AI Meeting Platform

本项目是一个可运行的最小化“AI 多角色会议讨论 + 连续对话”系统，支持：
- 像网页版 AI 助手一样连续提问与回答
- 每个问题先由 Host/Challenger/Provoker/Analyst 等角色进行内部讨论
- 由专门的 Synthesizer AI 汇总各角色核心观点，生成用户可见最终回答
- 前端展示主 Q&A，并以更小字号展示本轮内部讨论过程
- 一键下载简版 Q&A 记录，或下载包含内部讨论的详细记录
- 保留旧版一次性 transcript 讨论、保存、分析与导出接口

如果你是新接手同学，先看本文件跑通，再看 `docs/architecture.md` 和 `docs/how-to-modify.md`。

## 1. 项目在做什么

当前主流程是连续聊天：
1. 用户在前端输入一个问题，并可在高级设置中配置讨论轮数、角色、Provider/Model
2. 前端调用 `POST /api/chat/message`
3. 后端创建或加载 `conversation_id`，读取已有 Q&A 历史
4. 后端先让多角色围绕本轮问题讨论，得到 `discussion_trace`
5. 后端再调用 Synthesizer 汇总角色核心观点，生成用户可见 `answer`
6. 后端保存完整会话轮次到 `outputs/conversations/`
7. 前端追加展示本轮用户问题、AI 最终回答和小字号内部讨论轨迹
8. 用户可调用 `POST /api/chat/export` 下载简版 Q&A 或详细讨论记录

旧版 `POST /api/discussion/run` 仍保留，用于一次性 topic 讨论和兼容既有 transcript 保存/分析/导出流程。

## 2. 目录结构与职责

```text
.
├─ backend/
│  ├─ app/
│  │  ├─ main.py            # FastAPI 应用入口、chat/discussion 路由、异常映射
│  │  ├─ orchestrator.py    # 讨论编排核心；含 chat turn + Synthesizer 汇总流程
│  │  ├─ providers.py       # 模型提供方适配（OpenAI-compatible / Volcano Ark）
│  │  ├─ provider_runtime.py# provider 运行时配置解析（含 API key 优先级）
│  │  ├─ analysis.py        # 旧版 transcript 调用模型生成简要总结
│  │  ├─ storage.py         # transcript/summary/conversation 本地落盘
│  │  ├─ exporter.py        # discussion 与 conversation 的 markdown 导出
│  │  ├─ config_loader.py   # YAML 配置加载与类型校验（含 summarizer 配置）
│  │  └─ schemas.py         # API 请求/响应模型（Pydantic）
│  ├─ tests/
│  │  ├─ test_config_loader.py
│  │  ├─ test_orchestrator.py
│  │  └─ test_storage_and_analysis.py
│  └─ requirements.txt
├─ config/
│  └─ config.yaml
├─ outputs/
│  ├─ conversations/        # 连续聊天会话 json
│  ├─ transcripts/          # 旧版保存的 transcript json
│  └─ summaries/            # 旧版保存的总结 markdown
├─ frontend/
│  ├─ index.html
│  ├─ app.js
│  └─ styles.css
├─ docs/
│  ├─ architecture.md
│  ├─ export-format.md
│  └─ how-to-modify.md
└─ README.md
```

## 3. 快速启动（新人必跑）

### 3.1 环境
- Python 3.10+
- pip
- 浏览器

### 3.2 安装依赖

```bash
pip install -r requirements.txt
```

也可以只装后端依赖：

```bash
pip install -r backend/requirements.txt
```

### 3.3 配置 API Key（开源安全推荐）
推荐方案（`.env` + YAML 分离）：
1. 复制 `.env.example` 为 `.env`
2. 在 `.env` 填入真实密钥（例如 `ARK_API_KEY=...`）
3. 保持 `config/config.yaml` 只存公共超参数，不存真实密钥

```bash
cp .env.example .env
```

Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

可选方案（CI/临时调试）：

```powershell
$env:ARK_API_KEY="your_api_key"
```

密钥优先级（高 -> 低）：
1. 请求覆盖 `provider.api_key`
2. 配置明文 `model_defaults.api_key`（仅建议本地 `config/config.local.yaml`）
3. 环境变量 `model_defaults.api_key_env` 对应值（默认 `ARK_API_KEY`，支持 `.env`）
4. 兜底环境变量（Ark: `ARK_API_KEY`/`API_KEY`）

### 3.4 启动后端

```bash
uvicorn backend.app.main:app --reload --port 8000
```

健康检查：

```bash
curl http://localhost:8000/api/health
```

### 3.5 启动前端
在仓库根目录：

```bash
python -m http.server 8080
```

打开：`http://localhost:8080/frontend/`

### 3.6 跑一遍完整聊天流程
1. 在输入框中填写问题
2. 可选：展开高级设置，设置讨论轮数、角色、Provider/Model
3. 点击 `Send Question`
4. 查看主聊天区的用户问题与 Synthesizer 最终回答
5. 查看右侧/下方小字号内部讨论轨迹
6. 继续输入下一个问题，前端会沿用当前 `conversation_id`
7. 点击 `Download Q&A` 下载从第一轮到当前轮的简版一问一答记录
8. 点击 `Download Details` 下载包含内部角色讨论的完整记录

## 4. 配置文件说明（`config/config.yaml`）

- `app`：服务名、API 前缀、端口、CORS
- `discussion`：默认轮数、最大轮数、prompt 历史窗口
- `model_defaults`：默认 provider/base_url/model/重试/超时
- `export`：旧版 discussion 每角色最多提炼点数、每点最大长度、是否附带 transcript
- `analysis`：旧版 `/api/discussion/analyze` 的 system prompt、user template、段落结构和最大输入长度
- `summarizer`：连续聊天中负责生成用户可见最终回答的 Synthesizer 角色配置
- `roles`：内部讨论角色名和 system prompt

配置加载优先级：
1. `APP_CONFIG_PATH`（如果设置）
2. 基础配置 `config/config.yaml`
3. 本地覆盖 `config/config.local.yaml`（若存在）
4. 环境变量（含仓库根目录 `.env`）用于密钥等敏感项

## 5. API 契约（当前实现）

来自 `backend/app/schemas.py`。

### `POST /api/chat/message`
请求字段：
- `conversation_id`（可选；不传则创建新会话）
- `question`（必填）
- `rounds`（可选；本轮内部讨论轮数）
- `selected_roles`（可选；不传时默认全角色）
- `provider`（可选，用于覆盖默认模型配置）

响应字段：
- `conversation_id`
- `round`
- `question`
- `answer`（Synthesizer 用户可见最终回答）
- `discussion_trace`（内部角色讨论轨迹）
- `qa_history`（累计一问一答历史）
- `provider_type`
- `model`

### `POST /api/chat/export`
请求字段：
- `conversation_id`（可选；提供后可由后端加载持久化会话）
- `format`：`concise` 或 `detailed`
- `qa_history`（可选；简版导出的 Q&A 来源）
- `rounds`（可选；详细导出的完整轮次来源）

响应字段：
- `conversation_id`
- `format`
- `markdown`

### `POST /api/discussion/run`（兼容旧版）
请求字段：
- `topic`（必填）
- `rounds`（可选，默认取配置）
- `selected_roles`（可选，不传时默认全角色）
- `provider`（可选，用于覆盖默认模型配置）

响应字段：
- `topic`
- `rounds`
- `transcript`
- `provider_type`
- `model`

### `POST /api/discussion/export`（兼容旧版）
请求字段：
- `topic`（可空）
- `transcript`（至少 1 条）

响应字段：
- `topic`
- `summary_by_speaker`
- `markdown`

### `POST /api/discussion/save-transcript`（兼容旧版）
请求字段：
- `topic`（可空）
- `transcript`（至少 1 条）
- `file_name`（可空，自定义文件名）

响应字段：
- `topic`
- `file_name`
- `file_path`
- `turn_count`

### `POST /api/discussion/analyze`（兼容旧版）
请求字段：
- `topic`（可空）
- `transcript`（至少 1 条）
- `provider`（可选，覆盖模型配置）
- `file_name`（可选，自定义总结文件名）

响应字段：
- `topic`
- `provider_type`
- `model`
- `summary`
- `file_name`
- `file_path`

### `GET /api/version`
用途：确认当前请求到的后端实例是否是最新代码（排查“旧进程未重启”）。

响应字段：
- `service`
- `version`
- `code_identifier`
- `started_at`

查看方式：

```text
浏览器：
http://127.0.0.1:8000/api/version
```

```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/version
```

```bash
curl http://127.0.0.1:8000/api/version
```

重点看：
- `started_at`：进程启动时间（是否刚重启）
- `code_identifier`：代码标识（是否为当前代码版本）

## 6. 开发与验证

运行测试：

```bash
pytest backend/tests -q
```

## 7. 常见问题

- `422 Unprocessable Entity`
  - 常见原因：请求字段名不匹配；`selected_roles` 传了空数组；`question`/`topic` 为空
- `400 rounds exceeds max_rounds`
  - 请求轮次超过 `discussion.max_rounds`
- `400 Invalid conversation_id`
  - `conversation_id` 包含路径字符或非法字符
- `502 Provider call failed`
  - API key 不存在、`base_url` 不可达、provider 响应结构不匹配
- 下载内容不符合预期
  - 简版导出只包含 Q&A；详细导出才包含 `discussion_trace`

## 8. 下一步阅读

- 体系结构与调用链：`docs/architecture.md`
- 导出规则与示例：`docs/export-format.md`
- 修改指南（按场景）：`docs/how-to-modify.md`
