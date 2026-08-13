package agentcore

import (
	"context"
	"encoding/json"
	"fmt"
	"sync"
	"testing"
	"time"

	"github.com/y-jingyao/agent_go/llm"
)

func testModel() llm.Model {
	return llm.Model{
		ID: "qwen2.5:7b", Name: "Qwen2.5 7B", API: "openai-completions", Provider: "ollama",
		BaseURL: "http://192.168.0.100:8080/v1", Input: []string{"text"}, ContextWindow: 32768, MaxTokens: 8192,
	}
}

func asst(content []llm.ContentBlock, stopReason llm.StopReason) *llm.Message {
	return &llm.Message{
		Role:       llm.RoleAssistant,
		API:        "openai-completions",
		Provider:   "ollama",
		Model:      "qwen2.5:7b",
		Content:    content,
		StopReason: stopReason,
		Timestamp:  time.Now().UnixMilli(),
	}
}

func textEvents(model llm.Model, text string, stopReason llm.StopReason) []llm.StreamEvent {
	mid := len(text) / 2
	block := func(t string) []llm.ContentBlock { return []llm.ContentBlock{{Type: "text", Text: t}} }
	return []llm.StreamEvent{
		{Type: "start", Partial: asst(nil, llm.StopReasonPending)},
		{Type: "text_start", ContentIdx: 0, Partial: asst(block(""), llm.StopReasonPending)},
		{Type: "text_delta", ContentIdx: 0, Delta: text[:mid], Partial: asst(block(text[:mid]), llm.StopReasonPending)},
		{Type: "text_delta", ContentIdx: 0, Delta: text[mid:], Partial: asst(block(text), llm.StopReasonPending)},
		{Type: "text_end", ContentIdx: 0, Content: text, Partial: asst(block(text), llm.StopReasonPending)},
		{Type: "done", Message: asst(block(text), stopReason), Reason: stopReason},
	}
}

func toolCallEvents(model llm.Model, calls []*llm.ToolCall) []llm.StreamEvent {
	blocks := make([]llm.ContentBlock, len(calls))
	for i, c := range calls {
		blocks[i] = llm.ContentBlock{Type: "toolCall", ToolCall: c}
	}
	events := []llm.StreamEvent{{Type: "start", Partial: asst(nil, llm.StopReasonPending)}}
	for i, c := range calls {
		events = append(events,
			llm.StreamEvent{Type: "toolcall_start", ContentIdx: i, Partial: asst(blocks[:i+1], llm.StopReasonPending)},
			llm.StreamEvent{Type: "toolcall_end", ContentIdx: i, ToolCall: c, Partial: asst(blocks[:i+1], llm.StopReasonPending)},
		)
	}
	events = append(events, llm.StreamEvent{Type: "done", Message: asst(blocks, llm.StopReasonToolUse), Reason: llm.StopReasonToolUse})
	return events
}

func scriptedStream(scripts ...[]llm.StreamEvent) llm.StreamFn {
	var mu sync.Mutex
	calls := 0
	return func(ctx context.Context, model llm.Model, context llm.Context, opts llm.Options) (<-chan llm.StreamEvent, error) {
		mu.Lock()
		i := calls
		if i < len(scripts) {
			calls++
		}
		mu.Unlock()
		if i >= len(scripts) {
			i = len(scripts) - 1
		}
		script := scripts[i]
		ch := make(chan llm.StreamEvent, len(script)+1)
		go func() {
			defer close(ch)
			for _, ev := range script {
				select {
				case ch <- ev:
				case <-ctx.Done():
					return
				}
			}
		}()
		return ch, nil
	}
}

func collectEvents(agent *Agent, run func()) []AgentEvent {
	var mu sync.Mutex
	var events []AgentEvent
	agent.Subscribe(func(ctx context.Context, e AgentEvent) error {
		mu.Lock()
		events = append(events, e)
		mu.Unlock()
		return nil
	})
	run()
	return events
}

func typesOf(events []AgentEvent) []string {
	out := make([]string, len(events))
	for i, e := range events {
		out[i] = e.Type
	}
	return out
}

func TestAgentPromptEventSequence(t *testing.T) {
	agent := NewAgent(AgentOptions{
		InitialModel: testModel(),
		StreamFn:     scriptedStream(textEvents(testModel(), "hello world", llm.StopReasonStop)),
	})
	var events []AgentEvent
	_ = collectEvents(agent, func() {})

	if err := agent.PromptText("hi"); err != nil {
		t.Fatalf("prompt: %v", err)
	}

	// capture via second subscriber would miss; re-run with collector
	agent = NewAgent(AgentOptions{
		InitialModel: testModel(),
		StreamFn:     scriptedStream(textEvents(testModel(), "hello world", llm.StopReasonStop)),
	})
	events = collectEvents(agent, func() {
		if err := agent.PromptText("hi"); err != nil {
			t.Fatalf("prompt: %v", err)
		}
	})

	got := typesOf(events)
	want := []string{
		"agent_start", "turn_start",
		"message_start", "message_end", // user prompt
		"message_start",                                                        // assistant partial
		"message_update", "message_update", "message_update", "message_update", // text_start + 2 deltas + text_end
		"message_end", // assistant final
		"turn_end", "agent_end",
	}
	if fmt.Sprint(got) != fmt.Sprint(want) {
		t.Fatalf("events = %v\nwant    %v", got, want)
	}

	state := agent.State()
	if len(state.Messages) != 2 {
		t.Fatalf("state messages = %d, want 2", len(state.Messages))
	}
	if state.Messages[1].Content[0].Text != "hello world" {
		t.Fatalf("assistant text = %q", state.Messages[1].Content[0].Text)
	}
}

func TestAgentToolCallThenStop(t *testing.T) {
	model := testModel()
	var executed []string
	var mu sync.Mutex

	tool := AgentTool{
		Name:        "echo",
		Description: "echo",
		Parameters:  json.RawMessage(`{"type":"object","properties":{"msg":{"type":"string"}},"required":["msg"]}`),
		Execute: func(id string, params map[string]any, ctx context.Context, onUpdate func(AgentToolResult)) (AgentToolResult, error) {
			mu.Lock()
			executed = append(executed, fmt.Sprintf("%v", params["msg"]))
			mu.Unlock()
			return AgentToolResult{Content: []llm.ContentBlock{{Type: "text", Text: "ok"}}}, nil
		},
	}

	call := &llm.ToolCall{ID: "call_1", Name: "echo", Arguments: map[string]any{"msg": "hi"}}
	agent := NewAgent(AgentOptions{
		InitialModel: model,
		InitialTools: []AgentTool{tool},
		StreamFn: scriptedStream(
			toolCallEvents(model, []*llm.ToolCall{call}),
			textEvents(model, "done", llm.StopReasonStop),
		),
	})

	events := collectEvents(agent, func() {
		if err := agent.PromptText("run"); err != nil {
			t.Fatalf("prompt: %v", err)
		}
	})

	var types []string
	for _, e := range events {
		types = append(types, e.Type)
	}
	hasToolEnd := false
	hasToolResult := false
	for _, e := range events {
		if e.Type == "tool_execution_end" {
			hasToolEnd = true
			if e.ToolName != "echo" || e.IsError {
				t.Fatalf("tool_execution_end = %+v", e)
			}
		}
		if e.Type == "message_end" && e.Message != nil && e.Message.Role == llm.RoleToolResult {
			hasToolResult = true
		}
	}
	if !hasToolEnd || !hasToolResult {
		t.Fatalf("missing tool events, types=%v", types)
	}
	mu.Lock()
	got := fmt.Sprint(executed)
	mu.Unlock()
	if got != "[hi]" {
		t.Fatalf("executed = %v", got)
	}

	state := agent.State()
	if len(state.Messages) < 4 {
		t.Fatalf("state messages = %d, want >=4", len(state.Messages))
	}
}

func TestAgentToolValidationCoercion(t *testing.T) {
	model := testModel()
	var received map[string]any

	tool := AgentTool{
		Name:        "t",
		Description: "t",
		Parameters:  json.RawMessage(`{"type":"object","properties":{"n":{"type":"integer"},"s":{"type":"string"}},"required":["n"]}`),
		Execute: func(id string, params map[string]any, ctx context.Context, onUpdate func(AgentToolResult)) (AgentToolResult, error) {
			received = params
			return AgentToolResult{Content: []llm.ContentBlock{{Type: "text", Text: "ok"}}}, nil
		},
	}

	call := &llm.ToolCall{ID: "c1", Name: "t", Arguments: map[string]any{"n": "42", "s": 7}}
	agent := NewAgent(AgentOptions{
		InitialModel: model,
		InitialTools: []AgentTool{tool},
		StreamFn: scriptedStream(
			toolCallEvents(model, []*llm.ToolCall{call}),
			textEvents(model, "done", llm.StopReasonStop),
		),
	})
	if err := agent.PromptText("go"); err != nil {
		t.Fatalf("prompt: %v", err)
	}

	if received == nil {
		t.Fatal("tool not executed")
	}
	if received["n"] != float64(42) {
		t.Fatalf("n = %#v, want 42 (float64)", received["n"])
	}
	if received["s"] != "7" {
		t.Fatalf("s = %#v, want \"7\"", received["s"])
	}
}

func TestAgentLengthTruncationFailsTools(t *testing.T) {
	model := testModel()
	executed := false
	tool := AgentTool{
		Name:        "t",
		Description: "t",
		Parameters:  json.RawMessage(`{"type":"object"}`),
		Execute: func(id string, params map[string]any, ctx context.Context, onUpdate func(AgentToolResult)) (AgentToolResult, error) {
			executed = true
			return AgentToolResult{Content: []llm.ContentBlock{{Type: "text", Text: "ok"}}}, nil
		},
	}

	call := &llm.ToolCall{ID: "c1", Name: "t", Arguments: map[string]any{}}
	events := toolCallEvents(model, []*llm.ToolCall{call})
	events[len(events)-1] = llm.StreamEvent{Type: "done", Message: asst(
		[]llm.ContentBlock{{Type: "toolCall", ToolCall: call}}, llm.StopReasonLength), Reason: llm.StopReasonLength}

	agent := NewAgent(AgentOptions{
		InitialModel: model,
		InitialTools: []AgentTool{tool},
		StreamFn: scriptedStream(
			events,
			textEvents(model, "recovered", llm.StopReasonStop),
		),
	})
	if err := agent.PromptText("go"); err != nil {
		t.Fatalf("prompt: %v", err)
	}
	if executed {
		t.Fatal("tool should not execute on truncated message")
	}
}

func TestAgentParallelToolOrdering(t *testing.T) {
	model := testModel()
	var completionOrder []string
	var mu sync.Mutex

	mk := func(name string, dur time.Duration) AgentTool {
		return AgentTool{
			Name:        name,
			Description: name,
			Parameters:  json.RawMessage(`{"type":"object"}`),
			Execute: func(id string, params map[string]any, ctx context.Context, onUpdate func(AgentToolResult)) (AgentToolResult, error) {
				time.Sleep(dur)
				mu.Lock()
				completionOrder = append(completionOrder, name)
				mu.Unlock()
				return AgentToolResult{Content: []llm.ContentBlock{{Type: "text", Text: name}}}, nil
			},
		}
	}

	slow := &llm.ToolCall{ID: "slow", Name: "slow", Arguments: map[string]any{}}
	fast := &llm.ToolCall{ID: "fast", Name: "fast", Arguments: map[string]any{}}

	agent := NewAgent(AgentOptions{
		InitialModel:  model,
		InitialTools:  []AgentTool{mk("slow", 60*time.Millisecond), mk("fast", 10*time.Millisecond)},
		ToolExecution: ToolExecutionParallel,
		StreamFn: scriptedStream(
			toolCallEvents(model, []*llm.ToolCall{slow, fast}),
			textEvents(model, "done", llm.StopReasonStop),
		),
	})

	var endOrder []string
	var resultOrder []string
	var mu2 sync.Mutex
	agent.Subscribe(func(ctx context.Context, e AgentEvent) error {
		if e.Type == "tool_execution_end" {
			mu2.Lock()
			endOrder = append(endOrder, e.ToolName)
			mu2.Unlock()
		}
		if e.Type == "message_end" && e.Message != nil && e.Message.Role == llm.RoleToolResult {
			mu2.Lock()
			resultOrder = append(resultOrder, e.Message.ToolName)
			mu2.Unlock()
		}
		return nil
	})

	if err := agent.PromptText("go"); err != nil {
		t.Fatalf("prompt: %v", err)
	}

	if fmt.Sprint(endOrder) != "[fast slow]" {
		t.Fatalf("tool_execution_end order = %v, want [fast slow]", endOrder)
	}
	if fmt.Sprint(resultOrder) != "[slow fast]" {
		t.Fatalf("toolResult order = %v, want [slow fast] (source order)", resultOrder)
	}
}

func TestAgentTerminate(t *testing.T) {
	model := testModel()
	calls := 0
	tool := AgentTool{
		Name:        "stop",
		Description: "stop",
		Parameters:  json.RawMessage(`{"type":"object"}`),
		Execute: func(id string, params map[string]any, ctx context.Context, onUpdate func(AgentToolResult)) (AgentToolResult, error) {
			calls++
			return AgentToolResult{Content: []llm.ContentBlock{{Type: "text", Text: "x"}}, Terminate: true}, nil
		},
	}
	call := &llm.ToolCall{ID: "c1", Name: "stop", Arguments: map[string]any{}}

	agent := NewAgent(AgentOptions{
		InitialModel: model,
		InitialTools: []AgentTool{tool},
		StreamFn: scriptedStream(
			toolCallEvents(model, []*llm.ToolCall{call}),
			textEvents(model, "should not reach", llm.StopReasonStop),
		),
	})
	if err := agent.PromptText("go"); err != nil {
		t.Fatalf("prompt: %v", err)
	}
	if calls != 1 {
		t.Fatalf("tool calls = %d, want 1 (terminate should stop loop)", calls)
	}
}

func TestAgentSteering(t *testing.T) {
	model := testModel()
	agent := NewAgent(AgentOptions{
		InitialModel: model,
		StreamFn:     scriptedStream(textEvents(model, "first", llm.StopReasonStop), textEvents(model, "second", llm.StopReasonStop)),
	})
	if err := agent.PromptText("hi"); err != nil {
		t.Fatalf("prompt: %v", err)
	}
	// steering is injected when continue() is called on a trailing assistant message
	agent.Steer(&AgentMessage{Role: llm.RoleUser, Content: []llm.ContentBlock{{Type: "text", Text: "steer"}}, Timestamp: time.Now().UnixMilli()})
	if err := agent.Continue(); err != nil {
		t.Fatalf("continue: %v", err)
	}
	state := agent.State()
	if len(state.Messages) < 4 {
		t.Fatalf("state messages = %d, want >=4", len(state.Messages))
	}
}

func TestAgentAbort(t *testing.T) {
	model := testModel()
	blockCh := make(chan struct{})
	streamFn := func(ctx context.Context, m llm.Model, c llm.Context, o llm.Options) (<-chan llm.StreamEvent, error) {
		ch := make(chan llm.StreamEvent, 4)
		go func() {
			defer close(ch)
			partial := asst([]llm.ContentBlock{{Type: "text", Text: "partial"}}, llm.StopReasonPending)
			ch <- llm.StreamEvent{Type: "start", Partial: partial}
			ch <- llm.StreamEvent{Type: "text_start", ContentIdx: 0, Partial: partial}
			ch <- llm.StreamEvent{Type: "text_delta", ContentIdx: 0, Delta: "partial", Partial: partial}
			close(blockCh)
			<-ctx.Done()
			aborted := asst([]llm.ContentBlock{{Type: "text", Text: "partial"}}, llm.StopReasonAborted)
			aborted.ErrorMessage = "aborted"
			ch <- llm.StreamEvent{Type: "error", Error: aborted, Reason: llm.StopReasonAborted}
		}()
		return ch, nil
	}

	agent := NewAgent(AgentOptions{InitialModel: model, StreamFn: streamFn})
	done := make(chan struct{})
	go func() {
		_ = agent.PromptText("hi")
		close(done)
	}()

	<-blockCh
	agent.Abort()

	select {
	case <-done:
	case <-time.After(3 * time.Second):
		t.Fatal("prompt did not finish after abort")
	}

	state := agent.State()
	if len(state.Messages) < 2 {
		t.Fatalf("state messages = %d, want >=2", len(state.Messages))
	}
	last := state.Messages[len(state.Messages)-1]
	if last.StopReason != llm.StopReasonAborted {
		t.Fatalf("stopReason = %s, want aborted", last.StopReason)
	}
	if state.ErrorMessage != "aborted" {
		t.Fatalf("errorMessage = %q", state.ErrorMessage)
	}
}

func TestValidateToolArguments(t *testing.T) {
	schema := json.RawMessage(`{"type":"object","properties":{"n":{"type":"integer"},"opt":{"type":"string"}},"required":["n"]}`)

	args := map[string]any{"n": "42", "opt": nil}
	out, err := validateToolArguments(schema, args)
	if err != nil {
		t.Fatalf("validate: %v", err)
	}
	if out["n"] != float64(42) {
		t.Fatalf("n = %#v", out["n"])
	}
	if _, exists := out["opt"]; exists {
		t.Fatalf("optional null should be removed: %v", out)
	}

	_, err = validateToolArguments(schema, map[string]any{})
	if err == nil {
		t.Fatal("expected missing required error")
	}
}
