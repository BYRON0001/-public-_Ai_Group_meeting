# How To Modify This Project

本文档是“改代码不踩坑”的操作手册。
目标是让新同学知道：改一个需求时，应该改哪些文件、按什么顺序改、怎么验证改对了。

## 1. 修改前必读

## 1.1 先确认契约中心
本项目的 API 契约中心是 `backend/app/schemas.py`。
任何请求/响应字段变化，都必须先从这里开始。

## 1.2 三条铁律
1. 先改 schema，再改实现，再改前端，最后改文档
2. 配置项变化必须同步 `config/config.yaml` 和文档
3. 每次改动至少执行一次 `pytest backend/tests -q`

## 2. 推荐修改流程

1. 明确改动范围（前端/后端/配置/文档）
2. 调整 `schemas.py`（若涉及契约）
3. 修改后端业务逻辑
4. 修改前端请求与渲染逻辑
5. 补充或更新测试
6. 更新 `README.md` 和 `docs/*.md`
7. 本地回归运行（run + export 走一遍）

## 3. 常见需求改法

## 3.1 新增一个角色

涉及文件：
- `config/config.yaml`
- `frontend/index.html`
- `frontend/app.js`
- 可选：`frontend/styles.css`
- 文档：`README.md`、`docs/architecture.md`

步骤：
1. 在 `config/config.yaml` 的 `roles` 下新增 `<role_key>`、`name`、`system_prompt`
2. 在 `frontend/index.html` 增加对应 checkbox，`value` 必须等于 `<role_key>`
3. 在 `frontend/app.js` 的 `roleToClass()` 增加映射（如需独立样式）
4. 在 `styles.css` 补角色样式（可选）
5. 跑一次讨论，确认 transcript 中出现新角色

注意：
- 前后端 role key 必须完全一致
- `selected_roles` 不能包含未知 key，否则后端返回 400

## 3.2 新增一个 Provider 类型

涉及文件：
- `backend/app/schemas.py`
- `backend/app/providers.py`
- 可选：`frontend/index.html`
- 可选：`config/config.yaml`
- 文档：`README.md`、`docs/architecture.md`

步骤：
1. 在 `ProviderType` 增加新枚举值
2. 在 `get_provider()` 中返回对应 provider 实现
3. 实现 provider 的 `chat(messages, config)`
4. 若希望 UI 可选，在前端 Provider 下拉框加选项
5. 若做默认 provider，更新 `config/config.yaml`

注意：
- provider 返回内容最终要能解析出文本；否则会触发 502
- 重试策略由 `max_retries` 控制，避免无限重试

## 3.3 修改 Run 或 Export API 字段

涉及文件：
- `backend/app/schemas.py`
- `backend/app/main.py`
- `frontend/app.js`
- 文档：`README.md`、`docs/architecture.md`、`docs/export-format.md`

步骤：
1. 修改 schema
2. 修改后端处理逻辑
3. 修改前端 payload 构造或 response 校验
4. 更新文档样例
5. 回归测试：run + export

注意：
- 不要只改前端字段名，否则会出现 422
- 不要只改后端响应，否则前端校验函数会报错

## 3.4 调整导出规则（摘要提炼/Markdown 模板）

涉及文件：
- `backend/app/exporter.py`
- `config/config.yaml`（如果需要新增阈值）
- `docs/export-format.md`

步骤：
1. 修改 `_extract_core_points()`（提炼逻辑）
2. 修改 `_build_markdown()`（格式模板）
3. 若新增参数，补 `ExportConfig`
4. 更新文档和示例
5. 人工验证导出的 Markdown 结构

## 3.5 修改配置加载行为

涉及文件：
- `backend/app/config_loader.py`
- `backend/tests/test_config_loader.py`
- `config/config.yaml`

步骤：
1. 修改配置模型（字段、默认值、约束）
2. 更新测试覆盖新字段
3. 更新默认配置文件
4. 验证 `APP_CONFIG_PATH` 覆盖能力

## 4. 调试和排错

## 4.1 快速检查命令

```bash
# 跑测试
pytest backend/tests -q

# 启后端
uvicorn backend.app.main:app --reload --port 8000

# 健康检查
curl http://localhost:8000/api/health
```

## 4.2 常见报错对照

- `422 Unprocessable Entity`
  - 多为请求字段不匹配 schema
- `400 Unknown role key`
  - 前端传了后端未配置的 role
- `400 rounds exceeds max_rounds`
  - 请求轮数超过配置上限
- `502 Provider call failed`
  - provider 请求失败或响应结构异常

## 5. 提交前检查清单

- 契约变更是否同步前后端
- 配置变更是否同步默认 YAML
- 文档是否更新
- `pytest backend/tests -q` 是否通过
- 前端 run/export 是否都手工验证过
