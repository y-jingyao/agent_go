package agentcore

import (
	"context"
	"fmt"
	"sync"
	"time"

	"github.com/y-jingyao/agent_go/llm"
)

type AgentOptions struct {
	InitialSystemPrompt  string
	InitialModel         llm.Model
	InitialThinkingLevel ThinkingLevel
	InitialTools         []AgentTool
	InitialMessages      []*AgentMessage

	ConvertToLlm        func([]*AgentMessage) []llm.Message
	TransformContext    func([]*AgentMessage, context.Context) []*AgentMessage
	StreamFn            llm.StreamFn
	GetApiKey           func(provider string) string
	OnPayload           func(payload any)
	OnResponse          func(status int, headers map[string]string)
	BeforeToolCall      func(BeforeToolCallContext, context.Context) *BeforeToolCallResult
	AfterToolCall       func(AfterToolCallContext, context.Context) *AfterToolCallResult
	ShouldStopAfterTurn func(ShouldStopAfterTurnContext) bool
	PrepareNextTurn     func(PrepareNextTurnContext) *AgentLoopTurnUpdate

	SteeringMode    QueueMode
	FollowUpMode    QueueMode
	SessionID       string
	ThinkingBudgets map[string]int64
	Transport       string
	MaxRetryDelayMs int64
	ToolExecution   ToolExecutionMode
}

type pendingMessageQueue struct {
	mu       sync.Mutex
	messages []*AgentMessage
	mode     QueueMode
}

func newPendingMessageQueue(mode QueueMode) *pendingMessageQueue {
	return &pendingMessageQueue{mode: mode}
}

func (q *pendingMessageQueue) enqueue(m *AgentMessage) {
	q.mu.Lock()
	defer q.mu.Unlock()
	q.messages = append(q.messages, m)
}

func (q *pendingMessageQueue) hasItems() bool {
	q.mu.Lock()
	defer q.mu.Unlock()
	return len(q.messages) > 0
}

func (q *pendingMessageQueue) drain() []*AgentMessage {
	q.mu.Lock()
	defer q.mu.Unlock()
	if q.mode == QueueAll {
		out := q.messages
		q.messages = nil
		return out
	}
	if len(q.messages) == 0 {
		return nil
	}
	first := q.messages[0]
	q.messages = q.messages[1:]
	return []*AgentMessage{first}
}

func (q *pendingMessageQueue) clear() {
	q.mu.Lock()
	defer q.mu.Unlock()
	q.messages = nil
}

type activeRun struct {
	ctx    context.Context
	cancel context.CancelFunc
	done   chan struct{}
}

type listenerEntry struct {
	id int64
	fn Listener
}

type Agent struct {
	mu     sync.Mutex
	emitMu sync.Mutex

	state          AgentState
	listeners      []listenerEntry
	nextListenerID int64
	steeringQueue  *pendingMessageQueue
	followUpQueue  *pendingMessageQueue

	ConvertToLlm        func([]*AgentMessage) []llm.Message
	TransformContext    func([]*AgentMessage, context.Context) []*AgentMessage
	StreamFn            llm.StreamFn
	GetApiKey           func(provider string) string
	OnPayload           func(payload any)
	OnResponse          func(status int, headers map[string]string)
	BeforeToolCall      func(BeforeToolCallContext, context.Context) *BeforeToolCallResult
	AfterToolCall       func(AfterToolCallContext, context.Context) *AfterToolCallResult
	ShouldStopAfterTurn func(ShouldStopAfterTurnContext) bool
	PrepareNextTurn     func(PrepareNextTurnContext) *AgentLoopTurnUpdate

	SessionID       string
	ThinkingBudgets map[string]int64
	Transport       string
	MaxRetryDelayMs int64
	ToolExecution   ToolExecutionMode

	activeRun *activeRun
}

func NewAgent(opts AgentOptions) *Agent {
	a := &Agent{
		state: AgentState{
			SystemPrompt:     opts.InitialSystemPrompt,
			Model:            opts.InitialModel,
			ThinkingLevel:    opts.InitialThinkingLevel,
			Tools:            append([]AgentTool(nil), opts.InitialTools...),
			Messages:         append([]*AgentMessage(nil), opts.InitialMessages...),
			PendingToolCalls: map[string]struct{}{},
		},
		steeringQueue: newPendingMessageQueue(queueModeOrDefault(opts.SteeringMode)),
		followUpQueue: newPendingMessageQueue(queueModeOrDefault(opts.FollowUpMode)),

		ConvertToLlm:        opts.ConvertToLlm,
		TransformContext:    opts.TransformContext,
		StreamFn:            opts.StreamFn,
		GetApiKey:           opts.GetApiKey,
		OnPayload:           opts.OnPayload,
		OnResponse:          opts.OnResponse,
		BeforeToolCall:      opts.BeforeToolCall,
		AfterToolCall:       opts.AfterToolCall,
		ShouldStopAfterTurn: opts.ShouldStopAfterTurn,
		PrepareNextTurn:     opts.PrepareNextTurn,
		SessionID:           opts.SessionID,
		ThinkingBudgets:     opts.ThinkingBudgets,
		Transport:           opts.Transport,
		MaxRetryDelayMs:     opts.MaxRetryDelayMs,
		ToolExecution:       toolExecutionOrDefault(opts.ToolExecution),
	}
	if a.state.ThinkingLevel == "" {
		a.state.ThinkingLevel = ThinkingOff
	}
	return a
}

func queueModeOrDefault(m QueueMode) QueueMode {
	if m == "" {
		return QueueOneAtATime
	}
	return m
}

func toolExecutionOrDefault(m ToolExecutionMode) ToolExecutionMode {
	if m == "" {
		return ToolExecutionParallel
	}
	return m
}

func (a *Agent) State() *AgentState {
	return &a.state
}

func (a *Agent) Subscribe(listener Listener) func() {
	a.mu.Lock()
	defer a.mu.Unlock()
	id := a.nextListenerID
	a.nextListenerID++
	a.listeners = append(a.listeners, listenerEntry{id: id, fn: listener})
	return func() {
		a.mu.Lock()
		defer a.mu.Unlock()
		for i, e := range a.listeners {
			if e.id == id {
				a.listeners = append(a.listeners[:i], a.listeners[i+1:]...)
				return
			}
		}
	}
}

func (a *Agent) Steer(m *AgentMessage) {
	a.steeringQueue.enqueue(m)
}

func (a *Agent) FollowUp(m *AgentMessage) {
	a.followUpQueue.enqueue(m)
}

func (a *Agent) ClearSteeringQueue() {
	a.steeringQueue.clear()
}

func (a *Agent) ClearFollowUpQueue() {
	a.followUpQueue.clear()
}

func (a *Agent) ClearAllQueues() {
	a.steeringQueue.clear()
	a.followUpQueue.clear()
}

func (a *Agent) HasQueuedMessages() bool {
	return a.steeringQueue.hasItems() || a.followUpQueue.hasItems()
}

func (a *Agent) Abort() {
	a.mu.Lock()
	run := a.activeRun
	a.mu.Unlock()
	if run != nil {
		run.cancel()
	}
}

func (a *Agent) Signal() context.Context {
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.activeRun != nil {
		return a.activeRun.ctx
	}
	return nil
}

func (a *Agent) WaitForIdle(ctx context.Context) error {
	a.mu.Lock()
	run := a.activeRun
	a.mu.Unlock()
	if run == nil {
		return nil
	}
	select {
	case <-run.done:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

func (a *Agent) Reset() error {
	a.mu.Lock()
	if a.activeRun != nil {
		a.mu.Unlock()
		return fmt.Errorf("agent is already processing; wait for completion before resetting")
	}
	a.state.Messages = nil
	a.state.IsStreaming = false
	a.state.StreamingMessage = nil
	a.state.PendingToolCalls = map[string]struct{}{}
	a.state.ErrorMessage = ""
	a.mu.Unlock()
	a.ClearAllQueues()
	return nil
}

func (a *Agent) PromptText(text string, images ...llm.ContentBlock) error {
	content := []llm.ContentBlock{{Type: "text", Text: text}}
	content = append(content, images...)
	m := &AgentMessage{Role: llm.RoleUser, Content: content, Timestamp: time.Now().UnixMilli()}
	return a.PromptMessages([]*AgentMessage{m})
}

func (a *Agent) PromptMessage(m *AgentMessage) error {
	return a.PromptMessages([]*AgentMessage{m})
}

func (a *Agent) PromptMessages(msgs []*AgentMessage) error {
	streamFn, err := a.resolveStreamFn()
	if err != nil {
		return err
	}
	return a.runWithLifecycle(func(signal context.Context) error {
		_, err := runAgentLoop(msgs, a.createContextSnapshot(), a.createLoopConfig(false), a.processEvents, signal, streamFn)
		return err
	})
}

func (a *Agent) Continue() error {
	a.mu.Lock()
	var last *AgentMessage
	if len(a.state.Messages) > 0 {
		last = a.state.Messages[len(a.state.Messages)-1]
	}
	a.mu.Unlock()

	if last == nil {
		return fmt.Errorf("no messages to continue from")
	}

	streamFn, err := a.resolveStreamFn()
	if err != nil {
		return err
	}

	if last.Role == llm.RoleAssistant {
		if msgs := a.steeringQueue.drain(); len(msgs) > 0 {
			return a.runWithLifecycle(func(signal context.Context) error {
				_, err := runAgentLoop(msgs, a.createContextSnapshot(), a.createLoopConfig(true), a.processEvents, signal, streamFn)
				return err
			})
		}
		if msgs := a.followUpQueue.drain(); len(msgs) > 0 {
			return a.runWithLifecycle(func(signal context.Context) error {
				_, err := runAgentLoop(msgs, a.createContextSnapshot(), a.createLoopConfig(false), a.processEvents, signal, streamFn)
				return err
			})
		}
		return fmt.Errorf("cannot continue from message role: assistant")
	}

	return a.runWithLifecycle(func(signal context.Context) error {
		_, err := runAgentLoopContinue(a.createContextSnapshot(), a.createLoopConfig(false), a.processEvents, signal, streamFn)
		return err
	})
}

func (a *Agent) resolveStreamFn() (llm.StreamFn, error) {
	if a.StreamFn != nil {
		return a.StreamFn, nil
	}
	if fn := llm.GetDefaultStreamFn(); fn != nil {
		return fn, nil
	}
	return nil, fmt.Errorf("no stream function configured")
}

func (a *Agent) createContextSnapshot() *AgentContext {
	a.mu.Lock()
	defer a.mu.Unlock()
	return &AgentContext{
		SystemPrompt: a.state.SystemPrompt,
		Messages:     append([]*AgentMessage(nil), a.state.Messages...),
		Tools:        append([]AgentTool(nil), a.state.Tools...),
	}
}

func (a *Agent) createLoopConfig(skipInitialSteeringPoll bool) *loopConfig {
	a.mu.Lock()
	model := a.state.Model
	thinkingLevel := a.state.ThinkingLevel
	a.mu.Unlock()

	cfg := &loopConfig{
		Model: model,
		Options: llm.Options{
			SessionID:       a.SessionID,
			Transport:       a.Transport,
			ThinkingBudgets: a.ThinkingBudgets,
			MaxRetryDelayMs: a.MaxRetryDelayMs,
			OnPayload:       a.OnPayload,
			OnResponse:      a.OnResponse,
		},
		ConvertToLlm:        a.ConvertToLlm,
		TransformContext:    a.TransformContext,
		GetApiKey:           a.GetApiKey,
		BeforeToolCall:      a.BeforeToolCall,
		AfterToolCall:       a.AfterToolCall,
		ShouldStopAfterTurn: a.ShouldStopAfterTurn,
		PrepareNextTurn:     a.PrepareNextTurn,
		ToolExecution:       a.ToolExecution,
	}
	if thinkingLevel != ThinkingOff {
		cfg.Options.Reasoning = string(thinkingLevel)
	}

	skip := skipInitialSteeringPoll
	cfg.GetSteeringMessages = func() []*AgentMessage {
		if skip {
			skip = false
			return nil
		}
		return a.steeringQueue.drain()
	}
	cfg.GetFollowUpMessages = func() []*AgentMessage {
		return a.followUpQueue.drain()
	}
	return cfg
}

func (a *Agent) runWithLifecycle(executor func(context.Context) error) error {
	a.mu.Lock()
	if a.activeRun != nil {
		a.mu.Unlock()
		return fmt.Errorf("agent is already processing")
	}
	ctx, cancel := context.WithCancel(context.Background())
	run := &activeRun{ctx: ctx, cancel: cancel, done: make(chan struct{})}
	a.activeRun = run
	a.state.IsStreaming = true
	a.state.StreamingMessage = nil
	a.state.ErrorMessage = ""
	a.mu.Unlock()

	err := executor(ctx)
	if err != nil {
		a.handleRunFailure(ctx.Err() != nil, err)
	}

	a.mu.Lock()
	a.state.IsStreaming = false
	a.state.StreamingMessage = nil
	a.state.PendingToolCalls = map[string]struct{}{}
	a.activeRun = nil
	a.mu.Unlock()
	close(run.done)

	return nil
}

func (a *Agent) handleRunFailure(aborted bool, cause error) {
	stopReason := llm.StopReasonError
	if aborted {
		stopReason = llm.StopReasonAborted
	}
	a.mu.Lock()
	model := a.state.Model
	a.mu.Unlock()

	failure := &AgentMessage{
		Role:         llm.RoleAssistant,
		Content:      []llm.ContentBlock{{Type: "text", Text: ""}},
		API:          model.API,
		Provider:     model.Provider,
		Model:        model.ID,
		Usage:        llm.Usage{},
		StopReason:   stopReason,
		ErrorMessage: cause.Error(),
		Timestamp:    time.Now().UnixMilli(),
	}

	_ = a.processEvents(AgentEvent{Type: "message_start", Message: failure})
	_ = a.processEvents(AgentEvent{Type: "message_end", Message: failure})
	_ = a.processEvents(AgentEvent{Type: "turn_end", Message: failure, ToolResults: nil})
	_ = a.processEvents(AgentEvent{Type: "agent_end", Messages: []*AgentMessage{failure}})
}

func (a *Agent) processEvents(event AgentEvent) error {
	a.mu.Lock()
	switch event.Type {
	case "message_start":
		a.state.StreamingMessage = event.Message
	case "message_update":
		a.state.StreamingMessage = event.Message
	case "message_end":
		a.state.StreamingMessage = nil
		a.state.Messages = append(a.state.Messages, event.Message)
	case "tool_execution_start":
		if a.state.PendingToolCalls == nil {
			a.state.PendingToolCalls = map[string]struct{}{}
		}
		a.state.PendingToolCalls[event.ToolCallID] = struct{}{}
	case "tool_execution_end":
		delete(a.state.PendingToolCalls, event.ToolCallID)
	case "turn_end":
		if event.Message != nil && event.Message.Role == llm.RoleAssistant && event.Message.ErrorMessage != "" {
			a.state.ErrorMessage = event.Message.ErrorMessage
		}
	case "agent_end":
		a.state.StreamingMessage = nil
	}
	var signal context.Context
	if a.activeRun != nil {
		signal = a.activeRun.ctx
	}
	a.mu.Unlock()

	a.emitMu.Lock()
	defer a.emitMu.Unlock()
	for _, e := range a.listeners {
		if err := e.fn(signal, event); err != nil {
			return err
		}
	}
	return nil
}
