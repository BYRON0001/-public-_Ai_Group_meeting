# Architecture Notes

本文档描述当前连续聊天主流程，同时保留旧版一次性 discussion 流程的兼容说明。

## 1. 总体分层

- 前端：`frontend/index.html` + `frontend/app.js` + `frontend/styles.css`
- API 层：`backend/app/main.py`
- 编排层：`backend/app/orchestrator.py`
- Provider 层：`backend/app/providers.py` + `backend/app/provider_runtime.py`
- 配置层：`backend/app/config_loader.py` + `config/config.yaml`
- 存储层：`backend/app/storage.py`
- 导出层：`backend/app/exporter.py`

## 2. 连续聊天主流程

1. 用户在前端输入问题并点击 `Send Question`
2. `frontend/app.js` 的 `buildChatPayload()` 构造 `{ question, conversation_id?, rounds?, selected_roles?, provider? }`
3. 前端调用 `POST /api/chat/message`
4. `backend/app/main.py` 创建或加载 `conversation_id` 对应的历史轮次
5. `DiscussionOrchestrator.run_chat_turn()` 先按角色和内部讨论轮数生成 `discussion_trace`
6. 同一个 provider 再使用 `settings.summarizer.system_prompt` 生成用户可见 `answer`
7. 后端把 `ChatRound` 追加保存到 `outputs/conversations/<conversation_id>.json`
8. API 返回 `ChatMessageResponse`：最终回答、内部讨论轨迹、累计 Q&A、provider/model 元数据
9. 前端追加渲染主聊天 Q&A，并在内部讨论面板用小字号展示本轮 trace

## 3. 下载流程

### 3.1 简版 Q&A 下载
1. 用户点击 `Download Q&A`
2. 前端调用 `POST /api/chat/export`，`format=concise`
3. 后端使用 `qa_history` 或根据 `conversation_id` 加载会话
4. `export_conversation()` 输出只包含用户问题与 AI 最终回答的 Markdown

### 3.2 详细记录下载
1. 用户点击 `Download Details`
2. 前端调用 `POST /api/chat/export`，`format=detailed`
3. 后端使用 `rounds` 或根据 `conversation_id` 加载完整会话
4. `export_conversation()` 输出用户问题、最终回答、内部角色讨论和模型元数据

## 4. 兼容旧版 discussion 流程

旧版一次性 topic 讨论仍保留：
1. 客户端调用 `POST /api/discussion/run`
2. `DiscussionOrchestrator.run()` 按“轮次 x 角色”调用 provider
3. 后端返回只包含角色发言的 `transcript`
4. 客户端可继续调用 `/api/discussion/export`、`/api/discussion/save-transcript` 或 `/api/discussion/analyze`

## 5. 关键模块详解

### 5.1 `backend/app/main.py`
职责：
- 创建 FastAPI app
- 加载配置并注入 CORS
- 定义路由：
  - `GET /api/health`
  - `GET /api/version`
  - `POST /api/chat/message`
  - `POST /api/chat/export`
  - `POST /api/discussion/run`
  - `POST /api/discussion/export`
  - `POST /api/discussion/save-transcript`
  - `POST /api/discussion/analyze`
- 异常转换：
  - `ValueError` -> HTTP 400
  - `RuntimeError` -> HTTP 502

### 5.2 `backend/app/orchestrator.py`
`run_chat_turn()` 的核心步骤：
1. 校验本轮内部讨论 `rounds` 不超过 `discussion.max_rounds`
2. `_resolve_roles()` 解析内部讨论角色
3. `_resolve_provider_config()` 合并 provider 默认配置与请求覆盖项
4. 按“内部讨论轮次 x 角色”调用 provider，生成 `discussion_trace`
5. 构造 summarizer prompt，包含当前问题、已有 Q&A 历史和本轮内部讨论
6. 调用 Synthesizer provider，生成用户可见最终回答
7. 返回 `ChatRound`

`run()` 仍用于旧版 `/api/discussion/run`。

### 5.3 `backend/app/storage.py`
职责：
- `save_conversation_rounds()` / `load_conversation_rounds()` 保存和读取连续聊天轮次
- `create_conversation_id()` 生成稳定会话 ID
- `save_transcript_json()` 保存旧版 transcript
- `save_summary_markdown()` 保存旧版分析摘要
- `_conversation_path()` 对 `conversation_id` 做安全校验，避免路径穿越

### 5.4 `backend/app/exporter.py`
职责：
- `export_conversation()` 输出连续聊天的 `concise` 或 `detailed` Markdown
- `export_discussion()` 输出旧版 transcript 的按角色摘要 Markdown

### 5.5 `backend/app/config_loader.py`
职责：
- 用 Pydantic 定义配置模型（app/discussion/model_defaults/export/analysis/summarizer/roles）
- `load_settings()`：读取 YAML 并做结构校验
- `get_settings()`：读取环境变量 `APP_CONFIG_PATH` 并缓存

### 5.6 `frontend/app.js`
职责：
- 维护 `conversationId`、`conversationRounds`、`qaHistory`
- 组装 chat message/export 请求
- 校验后端返回结构
- 分离渲染主聊天 Q&A 与内部讨论 trace
- 触发简版和详细 Markdown 下载

## 6. 配置与代码的对应关系

- `roles` 对应内部讨论角色集合，也对应前端角色复选框值
- `summarizer` 对应最终回答 Synthesizer 的名称与 system prompt
- `discussion.max_rounds` 对应本轮内部讨论轮次上限
- `discussion.turn_history_window` 控制同一问题内部讨论的近期角色发言窗口
- `model_defaults` 对应 provider 默认运行参数
- `export.*` 对应旧版 transcript 导出细节

## 7. 错误定位手册

### 7.1 400 类错误
优先检查：
- `rounds` 是否超 `max_rounds`
- `selected_roles` 是否包含未知 role key
- `conversation_id` 是否包含非法字符

### 7.2 422 校验错误
优先检查：
- 请求字段名是否符合 `schemas.py`
- 前端 payload 是否发了空值（如空 `question` 或 `topic`）

### 7.3 502 Provider 调用失败
优先检查：
- API key 是否存在
- `base_url`/`model` 是否可用
- provider 返回 JSON 是否包含可提取文本

### 7.4 导出内容为空或怪异
优先检查：
- `format=concise` 是否有 `qa_history` 或可加载的 `conversation_id`
- `format=detailed` 是否有完整 `rounds` 或可加载的 `conversation_id`
- 旧版 transcript 是否为空或 content 过短

## 8. 扩展建议

- 增加 provider 时，优先保持 `ChatProvider` 接口不变
- 重大 API 契约变更时，先改 `schemas.py`，再改前后端调用与文档
- 导出算法若升级为 LLM 方案，保留当前规则法作为 fallback
