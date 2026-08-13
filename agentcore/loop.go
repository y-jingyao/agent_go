package agentcore

import (
	"context"
	"fmt"
	"sync"
	"sync/atomic"
	"time"

	"github.com/y-jingyao/agent_go/llm"
)

type loopConfig struct {
	Model               llm.Model
	Options             llm.Options
	ConvertToLlm        func([]*AgentMessage) []llm.Message
	TransformContext    func([]*AgentMessage, context.Context) []*AgentMessage
	GetApiKey           func(provider string) string
	BeforeToolCall      func(BeforeToolCallContext, context.Context) *BeforeToolCallResult
	AfterToolCall       func(AfterToolCallContext, context.Context) *AfterToolCallResult
	ShouldStopAfterTurn func(ShouldStopAfterTurnContext) bool
	PrepareNextTurn     func(PrepareNextTurnContext) *AgentLoopTurnUpdate
	GetSteeringMessages func() []*AgentMessage
	GetFollowUpMessages func() []*AgentMessage
	ToolExecution       ToolExecutionMode
}

type emitFn func(AgentEvent) error

func runAgentLoop(prompts []*AgentMessage, ctx *AgentContext, config *loopConfig, emit emitFn, signal context.Context, streamFn llm.StreamFn) ([]*AgentMessage, error) {
	newMessages := append([]*AgentMessage(nil), prompts...)
	current := &AgentContext{
		SystemPrompt: ctx.SystemPrompt,
		Messages:     append(append([]*AgentMessage(nil), ctx.Messages...), prompts...),
		Tools:        ctx.Tools,
	}

	if err := emit(AgentEvent{Type: "agent_start"}); err != nil {
		return nil, err
	}
	if err := emit(AgentEvent{Type: "turn_start"}); err != nil {
		return nil, err
	}
	for _, p := range prompts {
		if err := emit(AgentEvent{Type: "message_start", Message: p}); err != nil {
			return nil, err
		}
		if err := emit(AgentEvent{Type: "message_end", Message: p}); err != nil {
			return nil, err
		}
	}

	if err := runLoop(current, newMessages, config, signal, emit, streamFn); err != nil {
		return nil, err
	}
	return newMessages, nil
}

func runAgentLoopContinue(ctx *AgentContext, config *loopConfig, emit emitFn, signal context.Context, streamFn llm.StreamFn) ([]*AgentMessage, error) {
	if len(ctx.Messages) == 0 {
		return nil, fmt.Errorf("cannot continue: no messages in context")
	}
	if ctx.Messages[len(ctx.Messages)-1].Role == llm.RoleAssistant {
		return nil, fmt.Errorf("cannot continue from message role: assistant")
	}

	newMessages := []*AgentMessage{}
	current := &AgentContext{
		SystemPrompt: ctx.SystemPrompt,
		Messages:     append([]*AgentMessage(nil), ctx.Messages...),
		Tools:        ctx.Tools,
	}

	if err := emit(AgentEvent{Type: "agent_start"}); err != nil {
		return nil, err
	}
	if err := emit(AgentEvent{Type: "turn_start"}); err != nil {
		return nil, err
	}

	if err := runLoop(current, newMessages, config, signal, emit, streamFn); err != nil {
		return nil, err
	}
	return newMessages, nil
}

func runLoop(initialContext *AgentContext, newMessages []*AgentMessage, initialConfig *loopConfig, signal context.Context, emit emitFn, streamFn llm.StreamFn) error {
	current := initialContext
	config := initialConfig
	firstTurn := true

	var pendingMessages []*AgentMessage
	if config.GetSteeringMessages != nil {
		pendingMessages = config.GetSteeringMessages()
	}

	for {
		hasMoreToolCalls := true

		for hasMoreToolCalls || len(pendingMessages) > 0 {
			if !firstTurn {
				if err := emit(AgentEvent{Type: "turn_start"}); err != nil {
					return err
				}
			} else {
				firstTurn = false
			}

			if len(pendingMessages) > 0 {
				for _, m := range pendingMessages {
					if err := emit(AgentEvent{Type: "message_start", Message: m}); err != nil {
						return err
					}
					if err := emit(AgentEvent{Type: "message_end", Message: m}); err != nil {
						return err
					}
					current.Messages = append(current.Messages, m)
					newMessages = append(newMessages, m)
				}
				pendingMessages = nil
			}

			message, err := streamAssistantResponse(current, config, signal, emit, streamFn)
			if err != nil {
				return err
			}
			newMessages = append(newMessages, message)

			if message.StopReason == llm.StopReasonError || message.StopReason == llm.StopReasonAborted {
				if err := emit(AgentEvent{Type: "turn_end", Message: message, ToolResults: nil}); err != nil {
					return err
				}
				if err := emit(AgentEvent{Type: "agent_end", Messages: newMessages}); err != nil {
					return err
				}
				return nil
			}

			toolCalls := filterToolCalls(message)
			var toolResults []*AgentMessage
			hasMoreToolCalls = false
			if len(toolCalls) > 0 {
				var batch executedToolBatch
				if message.StopReason == llm.StopReasonLength {
					batch, err = failToolCallsFromTruncatedMessage(toolCalls, emit)
				} else {
					batch, err = executeToolCalls(current, message, config, signal, emit)
				}
				if err != nil {
					return err
				}
				toolResults = batch.messages
				hasMoreToolCalls = !batch.terminate
				for _, r := range toolResults {
					current.Messages = append(current.Messages, r)
					newMessages = append(newMessages, r)
				}
			}

			if err := emit(AgentEvent{Type: "turn_end", Message: message, ToolResults: toolResults}); err != nil {
				return err
			}

			turnCtx := &ShouldStopAfterTurnContext{
				Message:     message,
				ToolResults: toolResults,
				Context:     current,
				NewMessages: newMessages,
			}
			if config.PrepareNextTurn != nil {
				if update := config.PrepareNextTurn(*turnCtx); update != nil {
					if update.Context != nil {
						current = update.Context
					}
					if update.Model != nil {
						config.Model = *update.Model
					}
					if update.ThinkingLevel != nil {
						if *update.ThinkingLevel == ThinkingOff {
							config.Options.Reasoning = ""
						} else {
							config.Options.Reasoning = string(*update.ThinkingLevel)
						}
					}
				}
			}
			if config.ShouldStopAfterTurn != nil && config.ShouldStopAfterTurn(*turnCtx) {
				if err := emit(AgentEvent{Type: "agent_end", Messages: newMessages}); err != nil {
					return err
				}
				return nil
			}

			if config.GetSteeringMessages != nil {
				pendingMessages = config.GetSteeringMessages()
			}
		}

		var followUp []*AgentMessage
		if config.GetFollowUpMessages != nil {
			followUp = config.GetFollowUpMessages()
		}
		if len(followUp) > 0 {
			pendingMessages = followUp
			continue
		}
		break
	}

	return emit(AgentEvent{Type: "agent_end", Messages: newMessages})
}

func streamAssistantResponse(ctx *AgentContext, config *loopConfig, signal context.Context, emit emitFn, streamFn llm.StreamFn) (*AgentMessage, error) {
	messages := ctx.Messages
	if config.TransformContext != nil {
		messages = config.TransformContext(messages, signal)
	}

	var llmMessages []llm.Message
	if config.ConvertToLlm != nil {
		llmMessages = config.ConvertToLlm(messages)
	} else {
		llmMessages = defaultConvertToLlm(messages)
	}

	llmCtx := llm.Context{
		SystemPrompt: ctx.SystemPrompt,
		Messages:     llmMessages,
		Tools:        toLLMTools(ctx.Tools),
	}

	opts := config.Options
	if config.GetApiKey != nil {
		if key := config.GetApiKey(config.Model.Provider); key != "" {
			opts.APIKey = key
		}
	}

	events, err := streamFn(signal, config.Model, llmCtx, opts)
	if err != nil {
		return nil, err
	}

	var partial *AgentMessage
	addedPartial := false

	for ev := range events {
		switch ev.Type {
		case "start":
			partial = ev.Partial
			ctx.Messages = append(ctx.Messages, partial)
			addedPartial = true
			if err := emit(AgentEvent{Type: "message_start", Message: cloneMessage(partial)}); err != nil {
				return nil, err
			}
		case "text_start", "text_delta", "text_end", "thinking_start", "thinking_delta", "thinking_end", "toolcall_start", "toolcall_delta", "toolcall_end":
			if partial != nil {
				partial = ev.Partial
				ctx.Messages[len(ctx.Messages)-1] = partial
				if err := emit(AgentEvent{Type: "message_update", Message: cloneMessage(partial), AssistantMessageEvent: &ev}); err != nil {
					return nil, err
				}
			}
		case "done", "error":
			final := ev.Message
			if final == nil {
				final = ev.Error
			}
			if final == nil {
				final = baseAssistantMessage(config.Model)
			}
			if addedPartial {
				ctx.Messages[len(ctx.Messages)-1] = final
			} else {
				ctx.Messages = append(ctx.Messages, final)
			}
			if !addedPartial {
				if err := emit(AgentEvent{Type: "message_start", Message: cloneMessage(final)}); err != nil {
					return nil, err
				}
			}
			if err := emit(AgentEvent{Type: "message_end", Message: final}); err != nil {
				return nil, err
			}
			return final, nil
		}
	}

	final := baseAssistantMessage(config.Model)
	if signal != nil && signal.Err() != nil {
		final.StopReason = llm.StopReasonAborted
	} else {
		final.StopReason = llm.StopReasonError
	}
	final.ErrorMessage = "stream ended without a terminal event"
	if addedPartial {
		ctx.Messages[len(ctx.Messages)-1] = final
	} else {
		ctx.Messages = append(ctx.Messages, final)
	}
	if !addedPartial {
		if err := emit(AgentEvent{Type: "message_start", Message: cloneMessage(final)}); err != nil {
			return nil, err
		}
	}
	if err := emit(AgentEvent{Type: "message_end", Message: final}); err != nil {
		return nil, err
	}
	return final, nil
}

func baseAssistantMessage(model llm.Model) *AgentMessage {
	return &AgentMessage{
		Role:       llm.RoleAssistant,
		API:        model.API,
		Provider:   model.Provider,
		Model:      model.ID,
		StopReason: llm.StopReasonPending,
		Timestamp:  time.Now().UnixMilli(),
	}
}

func cloneMessage(m *AgentMessage) *AgentMessage {
	if m == nil {
		return nil
	}
	c := *m
	c.Content = append([]llm.ContentBlock(nil), m.Content...)
	return &c
}

func defaultConvertToLlm(messages []*AgentMessage) []llm.Message {
	var out []llm.Message
	for _, m := range messages {
		if m.Role == llm.RoleUser || m.Role == llm.RoleAssistant || m.Role == llm.RoleToolResult {
			out = append(out, *m)
		}
	}
	return out
}

func toLLMTools(tools []AgentTool) []llm.Tool {
	out := make([]llm.Tool, 0, len(tools))
	for _, t := range tools {
		out = append(out, llm.Tool{Name: t.Name, Description: t.Description, Parameters: t.Parameters})
	}
	return out
}

func filterToolCalls(msg *AgentMessage) []*llm.ToolCall {
	var out []*llm.ToolCall
	for i := range msg.Content {
		if msg.Content[i].Type == "toolCall" && msg.Content[i].ToolCall != nil {
			out = append(out, msg.Content[i].ToolCall)
		}
	}
	return out
}

type executedToolBatch struct {
	messages  []*AgentMessage
	terminate bool
}

type preparedOrImmediate struct {
	immediate bool
	prepared  *preparedToolCall
	result    AgentToolResult
	isError   bool
}

type preparedToolCall struct {
	toolCall *llm.ToolCall
	tool     *AgentTool
	args     map[string]any
}

type executedToolCallOutcome struct {
	result  AgentToolResult
	isError bool
}

type finalizedToolCallOutcome struct {
	toolCall *llm.ToolCall
	result   AgentToolResult
	isError  bool
}

func executeToolCalls(ctx *AgentContext, msg *AgentMessage, config *loopConfig, signal context.Context, emit emitFn) (executedToolBatch, error) {
	toolCalls := filterToolCalls(msg)
	hasSequential := false
	for _, tc := range toolCalls {
		for i := range ctx.Tools {
			if ctx.Tools[i].Name == tc.Name && ctx.Tools[i].ExecutionMode == ToolExecutionSequential {
				hasSequential = true
			}
		}
	}
	if config.ToolExecution == ToolExecutionSequential || hasSequential {
		return executeToolCallsSequential(ctx, msg, toolCalls, config, signal, emit)
	}
	return executeToolCallsParallel(ctx, msg, toolCalls, config, signal, emit)
}

func executeToolCallsSequential(ctx *AgentContext, msg *AgentMessage, toolCalls []*llm.ToolCall, config *loopConfig, signal context.Context, emit emitFn) (executedToolBatch, error) {
	var finalized []finalizedToolCallOutcome
	var messages []*AgentMessage

	for _, tc := range toolCalls {
		if err := emit(AgentEvent{Type: "tool_execution_start", ToolCallID: tc.ID, ToolName: tc.Name, Args: tc.Arguments}); err != nil {
			return executedToolBatch{}, err
		}

		prep := prepareToolCall(ctx, msg, tc, config, signal)
		var fin finalizedToolCallOutcome
		if prep.immediate {
			fin = finalizedToolCallOutcome{toolCall: tc, result: prep.result, isError: prep.isError}
		} else {
			executed := executePreparedToolCall(prep.prepared, signal, emit)
			fin = finalizeExecutedToolCall(ctx, msg, prep.prepared, executed, config, signal)
		}

		if err := emitToolExecutionEnd(fin, emit); err != nil {
			return executedToolBatch{}, err
		}
		trm := createToolResultMessage(fin)
		if err := emitToolResultMessage(trm, emit); err != nil {
			return executedToolBatch{}, err
		}
		finalized = append(finalized, fin)
		messages = append(messages, trm)

		if signal != nil && signal.Err() != nil {
			break
		}
	}

	return executedToolBatch{messages: messages, terminate: shouldTerminateToolBatch(finalized)}, nil
}

func executeToolCallsParallel(ctx *AgentContext, msg *AgentMessage, toolCalls []*llm.ToolCall, config *loopConfig, signal context.Context, emit emitFn) (executedToolBatch, error) {
	type entry struct {
		immediate bool
		finalized finalizedToolCallOutcome
		prepared  *preparedToolCall
	}

	entries := make([]entry, 0, len(toolCalls))
	for _, tc := range toolCalls {
		if err := emit(AgentEvent{Type: "tool_execution_start", ToolCallID: tc.ID, ToolName: tc.Name, Args: tc.Arguments}); err != nil {
			return executedToolBatch{}, err
		}

		prep := prepareToolCall(ctx, msg, tc, config, signal)
		if prep.immediate {
			fin := finalizedToolCallOutcome{toolCall: tc, result: prep.result, isError: prep.isError}
			if err := emitToolExecutionEnd(fin, emit); err != nil {
				return executedToolBatch{}, err
			}
			entries = append(entries, entry{immediate: true, finalized: fin})
		} else {
			entries = append(entries, entry{prepared: prep.prepared})
		}

		if signal != nil && signal.Err() != nil {
			break
		}
	}

	results := make([]finalizedToolCallOutcome, len(entries))
	var errMu sync.Mutex
	var firstErr error
	recordErr := func(err error) {
		if err == nil {
			return
		}
		errMu.Lock()
		if firstErr == nil {
			firstErr = err
		}
		errMu.Unlock()
	}

	var wg sync.WaitGroup
	for i, e := range entries {
		if e.immediate {
			results[i] = e.finalized
			continue
		}
		wg.Add(1)
		go func(i int, prepared *preparedToolCall) {
			defer wg.Done()
			defer func() {
				if r := recover(); r != nil {
					results[i] = finalizedToolCallOutcome{
						toolCall: prepared.toolCall,
						result:   createErrorToolResult(fmt.Sprintf("tool panic: %v", r)),
						isError:  true,
					}
				}
			}()
			executed := executePreparedToolCall(prepared, signal, emit)
			fin := finalizeExecutedToolCall(ctx, msg, prepared, executed, config, signal)
			recordErr(emitToolExecutionEnd(fin, emit))
			results[i] = fin
		}(i, e.prepared)
	}
	wg.Wait()

	if firstErr != nil {
		return executedToolBatch{}, firstErr
	}

	var messages []*AgentMessage
	var finalized []finalizedToolCallOutcome
	for i := range results {
		trm := createToolResultMessage(results[i])
		if err := emitToolResultMessage(trm, emit); err != nil {
			return executedToolBatch{}, err
		}
		messages = append(messages, trm)
		finalized = append(finalized, results[i])
	}

	return executedToolBatch{messages: messages, terminate: shouldTerminateToolBatch(finalized)}, nil
}

func prepareToolCall(ctx *AgentContext, msg *AgentMessage, tc *llm.ToolCall, config *loopConfig, signal context.Context) *preparedOrImmediate {
	var tool *AgentTool
	for i := range ctx.Tools {
		if ctx.Tools[i].Name == tc.Name {
			tool = &ctx.Tools[i]
			break
		}
	}
	if tool == nil {
		return &preparedOrImmediate{immediate: true, result: createErrorToolResult("Tool " + tc.Name + " not found"), isError: true}
	}

	preparedCall := *tc
	if tool.PrepareArguments != nil {
		args, err := tool.PrepareArguments(tc.Arguments)
		if err != nil {
			return &preparedOrImmediate{immediate: true, result: createErrorToolResult(err.Error()), isError: true}
		}
		if args != nil {
			preparedCall.Arguments = args
		}
	}

	validated, err := validateToolArguments(tool.Parameters, preparedCall.Arguments)
	if err != nil {
		return &preparedOrImmediate{immediate: true, result: createErrorToolResult(err.Error()), isError: true}
	}

	if config.BeforeToolCall != nil {
		bc := BeforeToolCallContext{AssistantMessage: msg, ToolCall: tc, Args: validated, Context: ctx}
		res := config.BeforeToolCall(bc, signal)
		if signal != nil && signal.Err() != nil {
			return &preparedOrImmediate{immediate: true, result: createErrorToolResult("Operation aborted"), isError: true}
		}
		if res != nil && res.Block {
			reason := res.Reason
			if reason == "" {
				reason = "Tool execution was blocked"
			}
			result := createErrorToolResult(reason)
			if res.Terminate {
				result.Terminate = true
			}
			return &preparedOrImmediate{immediate: true, result: result, isError: true}
		}
	}
	if signal != nil && signal.Err() != nil {
		return &preparedOrImmediate{immediate: true, result: createErrorToolResult("Operation aborted"), isError: true}
	}

	return &preparedOrImmediate{
		prepared: &preparedToolCall{toolCall: tc, tool: tool, args: validated},
	}
}

func executePreparedToolCall(prepared *preparedToolCall, signal context.Context, emit emitFn) executedToolCallOutcome {
	var accepting atomic.Bool
	accepting.Store(true)

	result, err := prepared.tool.Execute(
		prepared.toolCall.ID,
		prepared.args,
		signal,
		func(partial AgentToolResult) {
			if !accepting.Load() {
				return
			}
			_ = emit(AgentEvent{
				Type:          "tool_execution_update",
				ToolCallID:    prepared.toolCall.ID,
				ToolName:      prepared.toolCall.Name,
				Args:          prepared.toolCall.Arguments,
				PartialResult: partial,
			})
		},
	)
	accepting.Store(false)

	if err != nil {
		return executedToolCallOutcome{result: createErrorToolResult(err.Error()), isError: true}
	}
	return executedToolCallOutcome{result: result, isError: false}
}

func finalizeExecutedToolCall(ctx *AgentContext, msg *AgentMessage, prepared *preparedToolCall, executed executedToolCallOutcome, config *loopConfig, signal context.Context) finalizedToolCallOutcome {
	result := executed.result
	isError := executed.isError

	if config.AfterToolCall != nil {
		ac := AfterToolCallContext{
			AssistantMessage: msg,
			ToolCall:         prepared.toolCall,
			Args:             prepared.args,
			Result:           result,
			IsError:          isError,
			Context:          ctx,
		}
		if res := config.AfterToolCall(ac, signal); res != nil {
			if res.Content != nil {
				result.Content = res.Content
			}
			if res.HasDetails {
				result.Details = res.Details
			}
			if res.Usage != nil {
				result.Usage = res.Usage
			}
			if res.Terminate != nil {
				result.Terminate = *res.Terminate
			}
			if res.IsError != nil {
				isError = *res.IsError
			}
		}
	}

	return finalizedToolCallOutcome{toolCall: prepared.toolCall, result: result, isError: isError}
}

func shouldTerminateToolBatch(finalized []finalizedToolCallOutcome) bool {
	if len(finalized) == 0 {
		return false
	}
	for _, f := range finalized {
		if f.result.Terminate != true {
			return false
		}
	}
	return true
}

func createErrorToolResult(message string) AgentToolResult {
	return AgentToolResult{
		Content: []llm.ContentBlock{{Type: "text", Text: message}},
		Details: map[string]any{},
	}
}

func emitToolExecutionEnd(fin finalizedToolCallOutcome, emit emitFn) error {
	return emit(AgentEvent{
		Type:       "tool_execution_end",
		ToolCallID: fin.toolCall.ID,
		ToolName:   fin.toolCall.Name,
		Result:     fin.result,
		IsError:    fin.isError,
	})
}

func createToolResultMessage(fin finalizedToolCallOutcome) *AgentMessage {
	content := fin.result.Content
	if content == nil {
		content = []llm.ContentBlock{}
	}
	m := &AgentMessage{
		Role:           llm.RoleToolResult,
		ToolCallID:     fin.toolCall.ID,
		ToolName:       fin.toolCall.Name,
		Content:        content,
		Details:        fin.result.Details,
		AddedToolNames: fin.result.AddedToolNames,
		IsError:        fin.isError,
		Timestamp:      time.Now().UnixMilli(),
	}
	if fin.result.Usage != nil {
		m.Usage = *fin.result.Usage
	}
	return m
}

func emitToolResultMessage(m *AgentMessage, emit emitFn) error {
	if err := emit(AgentEvent{Type: "message_start", Message: m}); err != nil {
		return err
	}
	return emit(AgentEvent{Type: "message_end", Message: m})
}

func failToolCallsFromTruncatedMessage(toolCalls []*llm.ToolCall, emit emitFn) (executedToolBatch, error) {
	var messages []*AgentMessage
	for _, tc := range toolCalls {
		if err := emit(AgentEvent{Type: "tool_execution_start", ToolCallID: tc.ID, ToolName: tc.Name, Args: tc.Arguments}); err != nil {
			return executedToolBatch{}, err
		}
		fin := finalizedToolCallOutcome{
			toolCall: tc,
			result:   createErrorToolResult("Tool call \"" + tc.Name + "\" was not executed: the response hit the output token limit, so its arguments may be truncated. Re-issue the tool call with complete arguments."),
			isError:  true,
		}
		if err := emitToolExecutionEnd(fin, emit); err != nil {
			return executedToolBatch{}, err
		}
		trm := createToolResultMessage(fin)
		if err := emitToolResultMessage(trm, emit); err != nil {
			return executedToolBatch{}, err
		}
		messages = append(messages, trm)
	}
	return executedToolBatch{messages: messages, terminate: false}, nil
}
