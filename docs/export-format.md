# Export Format

当前系统有两类导出：连续聊天导出和兼容旧版 discussion transcript 导出。

## 1. 连续聊天导出

入口：`POST /api/chat/export`

请求字段：
- `conversation_id`：可选；提供后后端会从 `outputs/conversations/` 加载历史
- `format`：`concise` 或 `detailed`
- `qa_history`：可选；简版导出的 Q&A 来源
- `rounds`：可选；详细导出的完整轮次来源

### 1.1 `concise`

目标：下载从第一轮到当前轮的“一问一答”记录，不包含内部角色讨论。

Markdown 结构：

```md
# Conversation Q&A

## Q1
用户问题

## A1
AI 最终回答
```

### 1.2 `detailed`

目标：下载完整讨论内容，包含用户问题、Synthesizer 最终回答、内部角色讨论和模型元数据。

Markdown 结构：

```md
# Detailed AI Meeting Conversation

## Round 1

### User Question
用户问题

### Final AI Answer
AI 最终回答

### Internal Role Discussion
- Discussion round 1 | Host (`host`): ...

### Model Metadata
- Provider: volcano_ark
- Model: doubao-seed-2-0-pro-260215
```

## 2. 旧版 discussion transcript 导出

入口：`POST /api/discussion/export`

请求示例：

```json
{
  "topic": "Should we adopt RAG?",
  "transcript": [
    {
      "round": 1,
      "speaker_key": "host",
      "speaker_name": "Host",
      "content": "Let's define the decision criteria."
    }
  ]
}
```

规则：
- `transcript` 至少 1 条
- 按 `(speaker_key, speaker_name)` 有序分组
- `_extract_core_points()` 使用标点和换行切分内容、去重、限长、限数量
- `export.include_transcript=true` 时附带完整 transcript

Markdown 结构：

```md
# Discussion Export

## Topic
Should we adopt RAG?

## Core Points By Speaker

### Host (`host`)
- Let's define the decision criteria

## Transcript
- Round 1 | Host (`host`): Let's define the decision criteria.
```

## 3. 前端按钮对应关系

- `Download Q&A` -> `/api/chat/export` + `format=concise`
- `Download Details` -> `/api/chat/export` + `format=detailed`
- 旧版 `/api/discussion/export` 仍可供 API 调用或兼容旧 UI 使用
