package llm

import "encoding/json"

type StopReason string

const (
	StopReasonPending  StopReason = "pending"
	StopReasonStop     StopReason = "stop"
	StopReasonLength   StopReason = "length"
	StopReasonToolUse  StopReason = "toolUse"
	StopReasonError    StopReason = "error"
	StopReasonAborted  StopReason = "aborted"
	StopReasonDeferred StopReason = "deferred"
)

type Role string

const (
	RoleUser       Role = "user"
	RoleAssistant  Role = "assistant"
	RoleToolResult Role = "toolResult"
	RoleSystem     Role = "system"
)

type ContentBlock struct {
	Type              string    `json:"type"` // "text" | "image" | "thinking" | "toolCall"
	Text              string    `json:"text,omitempty"`
	TextSignature     string    `json:"textSignature,omitempty"`
	Image             *Image    `json:"image,omitempty"`
	Thinking          string    `json:"thinking,omitempty"`
	ThinkingSignature string    `json:"thinkingSignature,omitempty"`
	Redacted          bool      `json:"redacted,omitempty"`
	ToolCall          *ToolCall `json:"toolCall,omitempty"`
}

type Image struct {
	Data     string `json:"data"`
	MimeType string `json:"mimeType"`
}

type ToolCall struct {
	ID               string         `json:"id"`
	Name             string         `json:"name"`
	Arguments        map[string]any `json:"arguments"`
	ThoughtSignature string         `json:"thoughtSignature,omitempty"`
	Namespace        string         `json:"namespace,omitempty"`
}

type Cost struct {
	Input      float64 `json:"input"`
	Output     float64 `json:"output"`
	CacheRead  float64 `json:"cacheRead"`
	CacheWrite float64 `json:"cacheWrite"`
	Total      float64 `json:"total"`
}

type Usage struct {
	Input        int64 `json:"input"`
	Output       int64 `json:"output"`
	CacheRead    int64 `json:"cacheRead"`
	CacheWrite   int64 `json:"cacheWrite"`
	CacheWrite1h int64 `json:"cacheWrite1h,omitempty"`
	Reasoning    int64 `json:"reasoning,omitempty"`
	TotalTokens  int64 `json:"totalTokens"`
	Cost         Cost  `json:"cost"`
}

type Diagnostic struct {
	Code    string `json:"code"`
	Message string `json:"message"`
}

type DeferredHandle struct {
	Provider    string         `json:"provider"`
	ModelID     string         `json:"modelId"`
	API         string         `json:"api"`
	ID          string         `json:"id"`
	ExpiresAt   int64          `json:"expiresAt,omitempty"`
	PollAfterMs int64          `json:"pollAfterMs,omitempty"`
	Data        map[string]any `json:"data,omitempty"`
}

type Message struct {
	Role           Role            `json:"role"`
	Content        []ContentBlock  `json:"content,omitempty"`
	Timestamp      int64           `json:"timestamp"`
	API            string          `json:"api,omitempty"`
	Provider       string          `json:"provider,omitempty"`
	Model          string          `json:"model,omitempty"`
	ResponseModel  string          `json:"responseModel,omitempty"`
	ResponseID     string          `json:"responseId,omitempty"`
	Diagnostics    []Diagnostic    `json:"diagnostics,omitempty"`
	Usage          Usage           `json:"usage,omitempty"`
	StopReason     StopReason      `json:"stopReason"`
	Deferred       *DeferredHandle `json:"deferred,omitempty"`
	ErrorMessage   string          `json:"errorMessage,omitempty"`
	RawStopReason  string          `json:"rawStopReason,omitempty"`
	EndTurn        bool            `json:"endTurn,omitempty"`
	ToolCallID     string          `json:"toolCallId,omitempty"`
	ToolName       string          `json:"toolName,omitempty"`
	Details        any             `json:"details,omitempty"`
	AddedToolNames []string        `json:"addedToolNames,omitempty"`
	IsError        bool            `json:"isError,omitempty"`
	CustomType     string          `json:"customType,omitempty"`
}

type Tool struct {
	Name        string          `json:"name"`
	Description string          `json:"description"`
	Parameters  json.RawMessage `json:"parameters"`
}

type Context struct {
	SystemPrompt string    `json:"systemPrompt,omitempty"`
	Messages     []Message `json:"messages"`
	Tools        []Tool    `json:"tools,omitempty"`
}

type ModelCostRates struct {
	Input      float64 `json:"input"`
	Output     float64 `json:"output"`
	CacheRead  float64 `json:"cacheRead"`
	CacheWrite float64 `json:"cacheWrite"`
}

type ModelCostTier struct {
	ModelCostRates
	InputTokensAbove int64 `json:"inputTokensAbove"`
}

type ModelCost struct {
	ModelCostRates
	Tiers []ModelCostTier `json:"tiers,omitempty"`
}

type OpenAICompat struct {
	RequiresReasoningContentOnAssistantMessages bool   `json:"requiresReasoningContentOnAssistantMessages,omitempty"`
	ThinkingFormat                              string `json:"thinkingFormat,omitempty"`
}

type Model struct {
	ID               string             `json:"id"`
	Name             string             `json:"name"`
	API              string             `json:"api"`
	Provider         string             `json:"provider"`
	BaseURL          string             `json:"baseUrl"`
	Reasoning        bool               `json:"reasoning"`
	ThinkingLevelMap map[string]*string `json:"thinkingLevelMap,omitempty"`
	Input            []string           `json:"input"`
	Cost             ModelCost          `json:"cost"`
	ContextWindow    int64              `json:"contextWindow"`
	MaxTokens        int64              `json:"maxTokens"`
	SamplingParams   map[string]any     `json:"samplingParams,omitempty"`
	Headers          map[string]string  `json:"headers,omitempty"`
	Compat           OpenAICompat       `json:"compat,omitempty"`
}

type Options struct {
	APIKey          string            `json:"-"`
	Temperature     *float64          `json:"temperature,omitempty"`
	MaxTokens       *int64            `json:"maxTokens,omitempty"`
	Reasoning       string            `json:"-"`
	SessionID       string            `json:"-"`
	Transport       string            `json:"-"`
	ThinkingBudgets map[string]int64  `json:"-"`
	MaxRetryDelayMs int64             `json:"-"`
	MaxRetries      int               `json:"-"`
	TimeoutMs       int64             `json:"-"`
	Headers         map[string]string `json:"-"`
	BaseURL         string            `json:"-"`
	OnPayload       func(payload any)
	OnResponse      func(status int, headers map[string]string)
}
