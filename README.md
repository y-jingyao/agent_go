# agent_go

用 Go 复刻 `@earendil-works/pi-agent-core`（通用 LLM Agent 运行时）的生产使用部分，并自实现 LLM 接入层（仅 OpenAI 兼容协议）。产出单二进制、无 Node.js 运行时依赖的 Agent 核心库。

设计文档见 [`fangan.md`](fangan.md)。

## 目录结构

```
agent_go/
├── llm/            # OpenAI 兼容协议层
│   ├── types.go    #   Model / Context / Message / Tool / Usage / Options
│   ├── stream.go   #   StreamEvent（12 种流式事件）+ StreamFn
│   ├── sse.go      #   SSE 解析
│   ├── partialjson.go  # 流式 partial JSON 修复/补齐
│   ├── openai.go   #   chat/completions 请求构建 + 响应归一化
│   ├── provider.go #   内嵌模型清单 + GetModel / ListModels
│   ├── cost.go     #   计价（含 tiers）
│   ├── tokens.go   #   token 估算
│   └── models.json #   静态模型清单
├── agentcore/      # Agent 运行时
│   ├── types.go    #   AgentTool / AgentEvent / AgentState 等
│   ├── validate.go #   JSON Schema 校验 + 类型 coercion
│   ├── loop.go     #   双层 runLoop / 工具执行管线（串行/并行）
│   └── agent.go    #   Agent：订阅 / 队列 / abort / prompt / continue
└── cmd/pi/         # 交互式手动测试 CLI
```

## 快速开始

### 交互式 CLI（本地手动测试）

```bash
go run ./cmd/pi
```

启动后自动连接本地 `qwen2.5:7b`（`http://192.168.0.100:8080/v1`），进入 REPL：

| 命令 | 作用 |
|---|---|
| `<文本>` | 发起提问（流式输出） |
| `/steer <文本>` | 运行中注入 steering 消息 |
| `/followup <文本>` | 结束后注入 follow-up 消息 |
| `/continue` | 继续当前对话 |
| `/abort` | 中止当前任务 |
| `/reset` | 清空对话与队列 |
| `/state` / `/messages` | 查看状态 / 消息记录 |
| `/tools` | 查看工具列表 |
| `/model <id>` | 切换模型（如 `deepseek/deepseek-v4-pro`） |
| `/thinking <level>` | 设置推理档位 |
| `/help` | 帮助 |
| `/quit` | 退出 |

内置演示工具：`echo`、`add`（参数 coercion）、`time`、`bash`。

### 作为库使用

```go
import (
	"context"

	"github.com/y-jingyao/agent_go/agentcore"
	"github.com/y-jingyao/agent_go/llm"
)

func main() {
	model, _ := llm.GetModel("ollama", "qwen2.5:7b")

	agent := agentcore.NewAgent(agentcore.AgentOptions{
		InitialModel: model,
		StreamFn: func(ctx context.Context, m llm.Model, c llm.Context, o llm.Options) (<-chan llm.StreamEvent, error) {
			o.APIKey = "sk-..."
			return llm.OpenAIStream(ctx, m, c, o)
		},
	})

	agent.Subscribe(func(ctx context.Context, e agentcore.AgentEvent) error {
		if e.Type == "message_update" && e.AssistantMessageEvent != nil {
			// 处理流式增量
		}
		return nil
	})

	_ = agent.PromptText("你好")
}
```

## 模型清单

`llm/models.json` 内置 3 个模型：

| provider | 模型 | base URL |
|---|---|---|
| ollama | qwen2.5:7b | http://192.168.0.100:8080/v1 |
| deepseek | deepseek-v4-flash | https://api.deepseek.com/v1 |
| deepseek | deepseek-v4-pro | https://api.deepseek.com/v1 |

模型字段对齐 `llm.Model`（含 `cost` 单价 + `tiers`、`contextWindow`、`maxTokens`、`reasoning` 等）。

## 已实现特性

- **StreamFn 抽象**：`agentcore` 只依赖注入的 `llm.StreamFn`，与具体 LLM 实现解耦
- **12 种流式事件**：`start` / `text_*` / `thinking_*` / `toolcall_*` / `done` / `error`
- **工具执行管线**：五阶段（PrepareArguments → 校验+coercion → beforeToolCall → execute → afterToolCall），支持串行/并行
- **参数 coercion**：对标 TS 版 `validateToolArguments`，`"42"`→`42`、`7`→`"7"`、删可选 null 等
- **队列与 steering/follow-up**：`one-at-a-time` / `all` 两种 drain 模式
- **abort**：ctx 取消 → `error{aborted}`，上下文保留 partial 消息
- **并发安全**：事件分发串行化，工具 goroutine `recover` panic 转 isError 结果
- **计价 / token 估算**：`CalculateCost`（含 tiers）、`EstimateContextTokens`（chars/4）

## 测试

```bash
go test ./...
go vet ./...
```

- `llm`：`httptest` mock SSE 验证 12 种事件、abort、HTTP 错误、partial JSON 修复、计价、模型清单
- `agentcore`：行为契约测试（事件序列、工具调用、并行顺序、coercion、length 截断、terminate、steering、abort、消息引用同一性）

## 技术方案

实现细节、设计原则与行为契约清单见 [`fangan.md`](fangan.md)（基于对 `pi-mono` v0.84.1 的源码审计）。
