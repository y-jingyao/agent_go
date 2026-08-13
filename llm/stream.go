package llm

import "context"

type StreamEvent struct {
	Type       string     `json:"type"`
	ContentIdx int        `json:"contentIndex,omitempty"`
	Delta      string     `json:"delta,omitempty"`
	Content    string     `json:"content,omitempty"`
	ToolCall   *ToolCall  `json:"toolCall,omitempty"`
	Partial    *Message   `json:"-"`
	Message    *Message   `json:"-"`
	Error      *Message   `json:"-"`
	Reason     StopReason `json:"reason,omitempty"`
}

type StreamFn func(ctx context.Context, model Model, context Context, opts Options) (<-chan StreamEvent, error)

var defaultStreamFn StreamFn

func SetDefaultStreamFn(fn StreamFn) {
	defaultStreamFn = fn
}

func GetDefaultStreamFn() StreamFn {
	return defaultStreamFn
}
