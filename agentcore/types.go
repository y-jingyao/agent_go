package agentcore

import (
	"context"
	"encoding/json"

	"github.com/y-jingyao/agent_go/llm"
)

type ThinkingLevel string

const (
	ThinkingOff     ThinkingLevel = "off"
	ThinkingMinimal ThinkingLevel = "minimal"
	ThinkingLow     ThinkingLevel = "low"
	ThinkingMedium  ThinkingLevel = "medium"
	ThinkingHigh    ThinkingLevel = "high"
	ThinkingXHigh   ThinkingLevel = "xhigh"
	ThinkingMax     ThinkingLevel = "max"
)

type ToolExecutionMode string

const (
	ToolExecutionSequential ToolExecutionMode = "sequential"
	ToolExecutionParallel   ToolExecutionMode = "parallel"
)

type QueueMode string

const (
	QueueAll        QueueMode = "all"
	QueueOneAtATime QueueMode = "one-at-a-time"
)

type AgentMessage = llm.Message

type AgentTool struct {
	Name             string
	Label            string
	Description      string
	Parameters       json.RawMessage
	ExecutionMode    ToolExecutionMode
	PrepareArguments func(args map[string]any) (map[string]any, error)
	Execute          func(toolCallID string, params map[string]any, ctx context.Context, onUpdate func(AgentToolResult)) (AgentToolResult, error)
}

type AgentToolResult struct {
	Content        []llm.ContentBlock
	Details        any
	Usage          *llm.Usage
	AddedToolNames []string
	Terminate      bool
}

type BeforeToolCallContext struct {
	AssistantMessage *AgentMessage
	ToolCall         *llm.ToolCall
	Args             map[string]any
	Context          *AgentContext
}

type BeforeToolCallResult struct {
	Block     bool
	Reason    string
	Terminate bool
}

type AfterToolCallContext struct {
	AssistantMessage *AgentMessage
	ToolCall         *llm.ToolCall
	Args             map[string]any
	Result           AgentToolResult
	IsError          bool
	Context          *AgentContext
}

type AfterToolCallResult struct {
	Content    []llm.ContentBlock
	Details    any
	HasDetails bool
	IsError    *bool
	Usage      *llm.Usage
	Terminate  *bool
}

type ShouldStopAfterTurnContext struct {
	Message     *AgentMessage
	ToolResults []*AgentMessage
	Context     *AgentContext
	NewMessages []*AgentMessage
}

type PrepareNextTurnContext = ShouldStopAfterTurnContext

type AgentLoopTurnUpdate struct {
	Context       *AgentContext
	Model         *llm.Model
	ThinkingLevel *ThinkingLevel
}

type AgentContext struct {
	SystemPrompt string
	Messages     []*AgentMessage
	Tools        []AgentTool
}

type AgentEvent struct {
	Type                  string
	Message               *AgentMessage
	AssistantMessageEvent *llm.StreamEvent
	ToolCallID            string
	ToolName              string
	Args                  any
	PartialResult         any
	Result                any
	IsError               bool
	Messages              []*AgentMessage
	ToolResults           []*AgentMessage
}

type Listener func(ctx context.Context, event AgentEvent) error

type AgentState struct {
	SystemPrompt     string
	Model            llm.Model
	ThinkingLevel    ThinkingLevel
	Tools            []AgentTool
	Messages         []*AgentMessage
	IsStreaming      bool
	StreamingMessage *AgentMessage
	PendingToolCalls map[string]struct{}
	ErrorMessage     string
}
