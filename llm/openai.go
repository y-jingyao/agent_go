package llm

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
)

type chatMessage struct {
	Role             string         `json:"role"`
	Content          any            `json:"content,omitempty"`
	ToolCalls        []chatToolCall `json:"tool_calls,omitempty"`
	ToolCallID       string         `json:"tool_call_id,omitempty"`
	ReasoningContent *string        `json:"reasoning_content,omitempty"`
}

type chatToolCall struct {
	ID       string           `json:"id"`
	Type     string           `json:"type"`
	Function chatToolFunction `json:"function"`
}

type chatToolFunction struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

type chatTool struct {
	Type     string              `json:"type"`
	Function chatToolFunctionDef `json:"function"`
}

type chatToolFunctionDef struct {
	Name        string          `json:"name"`
	Description string          `json:"description"`
	Parameters  json.RawMessage `json:"parameters"`
}

type streamOptions struct {
	IncludeUsage bool `json:"include_usage"`
}

type chatCompletionRequest struct {
	Model           string         `json:"model"`
	Messages        []chatMessage  `json:"messages"`
	Tools           []chatTool     `json:"tools,omitempty"`
	Stream          bool           `json:"stream"`
	StreamOptions   *streamOptions `json:"stream_options,omitempty"`
	Temperature     *float64       `json:"temperature,omitempty"`
	MaxTokens       *int64         `json:"max_tokens,omitempty"`
	ReasoningEffort string         `json:"reasoning_effort,omitempty"`
	Thinking        any            `json:"thinking,omitempty"`
	User            string         `json:"user,omitempty"`
}

type chatCompletionChunk struct {
	Model   string `json:"model"`
	Choices []struct {
		Delta struct {
			Role             string  `json:"role"`
			Content          *string `json:"content"`
			ReasoningContent *string `json:"reasoning_content"`
			ToolCalls        []struct {
				Index    int    `json:"index"`
				ID       string `json:"id"`
				Type     string `json:"type"`
				Function struct {
					Name      string `json:"name"`
					Arguments string `json:"arguments"`
				} `json:"function"`
			} `json:"tool_calls"`
		} `json:"delta"`
		FinishReason *string `json:"finish_reason"`
	} `json:"choices"`
	Usage *struct {
		PromptTokens            int64 `json:"prompt_tokens"`
		CompletionTokens        int64 `json:"completion_tokens"`
		TotalTokens             int64 `json:"total_tokens"`
		CompletionTokensDetails *struct {
			ReasoningTokens int64 `json:"reasoning_tokens"`
		} `json:"completion_tokens_details"`
	} `json:"usage"`
}

func OpenAIStream(ctx context.Context, model Model, msgCtx Context, opts Options) (<-chan StreamEvent, error) {
	baseURL := model.BaseURL
	if opts.BaseURL != "" {
		baseURL = opts.BaseURL
	}

	req := buildChatRequest(model, msgCtx, opts)
	if opts.OnPayload != nil {
		opts.OnPayload(req)
	}

	payload, err := json.Marshal(req)
	if err != nil {
		return nil, err
	}

	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, baseURL+"/chat/completions", bytes.NewReader(payload))
	if err != nil {
		return nil, err
	}
	httpReq.Header.Set("Content-Type", "application/json")
	if opts.APIKey != "" {
		httpReq.Header.Set("Authorization", "Bearer "+opts.APIKey)
	}
	for k, v := range model.Headers {
		httpReq.Header.Set(k, v)
	}
	for k, v := range opts.Headers {
		httpReq.Header.Set(k, v)
	}

	client := &http.Client{}
	resp, err := client.Do(httpReq)
	if err != nil {
		reason := StopReasonError
		if ctx.Err() != nil {
			reason = StopReasonAborted
		}
		return errorStream(model, reason, err.Error()), nil
	}

	if opts.OnResponse != nil {
		opts.OnResponse(resp.StatusCode, flattenHeaders(resp.Header))
	}

	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
		resp.Body.Close()
		return errorStream(model, StopReasonError, openAIError(body, resp.StatusCode)), nil
	}

	ch := make(chan StreamEvent, 16)
	go func() {
		defer close(ch)
		defer resp.Body.Close()
		runStream(ctx, model, resp.Body, ch)
	}()
	return ch, nil
}

func buildChatRequest(model Model, context Context, opts Options) chatCompletionRequest {
	compat := resolveCompat(model)
	req := chatCompletionRequest{
		Model:         model.ID,
		Messages:      buildChatMessages(context, compat),
		Stream:        true,
		StreamOptions: &streamOptions{IncludeUsage: true},
		Temperature:   opts.Temperature,
		MaxTokens:     opts.MaxTokens,
	}
	for _, t := range context.Tools {
		req.Tools = append(req.Tools, chatTool{
			Type: "function",
			Function: chatToolFunctionDef{
				Name:        t.Name,
				Description: t.Description,
				Parameters:  t.Parameters,
			},
		})
	}

	reasoningOn := opts.Reasoning != "" && opts.Reasoning != "off"
	if compat.ThinkingFormat == "deepseek" && model.Reasoning {
		if reasoningOn {
			req.Thinking = map[string]string{"type": "enabled"}
		} else if model.ThinkingLevelMap == nil || model.ThinkingLevelMap["off"] != nil {
			req.Thinking = map[string]string{"type": "disabled"}
		}
	} else if reasoningOn {
		req.ReasoningEffort = opts.Reasoning
	}
	if opts.SessionID != "" {
		req.User = opts.SessionID
	}
	return req
}

func resolveCompat(model Model) OpenAICompat {
	detected := detectCompat(model)
	compat := detected
	if model.Compat.RequiresReasoningContentOnAssistantMessages {
		compat.RequiresReasoningContentOnAssistantMessages = true
	}
	if model.Compat.ThinkingFormat != "" {
		compat.ThinkingFormat = model.Compat.ThinkingFormat
	}
	return compat
}

func detectCompat(model Model) OpenAICompat {
	isDeepSeek := model.Provider == "deepseek" || strings.Contains(model.BaseURL, "api.deepseek.com")
	if isDeepSeek {
		return OpenAICompat{
			RequiresReasoningContentOnAssistantMessages: true,
			ThinkingFormat: "deepseek",
		}
	}
	return OpenAICompat{ThinkingFormat: "openai"}
}

func buildChatMessages(context Context, compat OpenAICompat) []chatMessage {
	var out []chatMessage
	if context.SystemPrompt != "" {
		out = append(out, chatMessage{Role: "system", Content: context.SystemPrompt})
	}
	for _, m := range context.Messages {
		switch m.Role {
		case RoleUser:
			out = append(out, chatMessage{Role: "user", Content: buildUserContent(m.Content)})
		case RoleAssistant:
			out = append(out, buildAssistantMessage(m, compat))
		case RoleToolResult:
			out = append(out, chatMessage{
				Role:       "tool",
				ToolCallID: m.ToolCallID,
				Content:    buildTextContent(m.Content),
			})
		}
	}
	return out
}

func buildUserContent(content []ContentBlock) any {
	hasImage := false
	for _, b := range content {
		if b.Type == "image" {
			hasImage = true
			break
		}
	}
	if !hasImage {
		return buildTextContent(content)
	}
	var parts []map[string]any
	for _, b := range content {
		switch b.Type {
		case "text":
			parts = append(parts, map[string]any{"type": "text", "text": b.Text})
		case "image":
			parts = append(parts, map[string]any{
				"type":      "image_url",
				"image_url": map[string]any{"url": "data:" + b.Image.MimeType + ";base64," + b.Image.Data},
			})
		}
	}
	return parts
}

func buildTextContent(content []ContentBlock) string {
	var b bytes.Buffer
	for _, c := range content {
		if c.Type == "text" {
			b.WriteString(c.Text)
		}
	}
	return b.String()
}

func buildAssistantMessage(m Message, compat OpenAICompat) chatMessage {
	cm := chatMessage{Role: "assistant", Content: buildTextContent(m.Content)}

	if compat.RequiresReasoningContentOnAssistantMessages {
		var thinkingTexts []string
		for _, b := range m.Content {
			if b.Type == "thinking" && strings.TrimSpace(b.Thinking) != "" {
				thinkingTexts = append(thinkingTexts, b.Thinking)
			}
		}
		if len(thinkingTexts) > 0 {
			rc := strings.Join(thinkingTexts, "\n")
			cm.ReasoningContent = &rc
		} else {
			empty := ""
			cm.ReasoningContent = &empty
		}
	}

	for _, b := range m.Content {
		if b.Type == "toolCall" && b.ToolCall != nil {
			args, _ := json.Marshal(b.ToolCall.Arguments)
			cm.ToolCalls = append(cm.ToolCalls, chatToolCall{
				ID:   b.ToolCall.ID,
				Type: "function",
				Function: chatToolFunction{
					Name:      b.ToolCall.Name,
					Arguments: string(args),
				},
			})
		}
	}
	return cm
}

type toolStreamState struct {
	id         string
	name       string
	argsBuf    bytes.Buffer
	contentIdx int
}

type streamState struct {
	model       Model
	started     bool
	partial     Message
	textIdx     int
	thinkingIdx int
	nextContent int
	tools       map[int]*toolStreamState
	toolOrder   []int
}

func newStreamState(model Model) *streamState {
	return &streamState{
		model:       model,
		textIdx:     -1,
		thinkingIdx: -1,
		tools:       map[int]*toolStreamState{},
		partial: Message{
			Role:       RoleAssistant,
			API:        model.API,
			Provider:   model.Provider,
			Model:      model.ID,
			StopReason: StopReasonPending,
		},
	}
}

func (st *streamState) clonePartial() *Message {
	c := st.partial
	c.Content = append([]ContentBlock(nil), st.partial.Content...)
	return &c
}

func (st *streamState) startIfNeeded(ch chan<- StreamEvent) {
	if st.started {
		return
	}
	st.started = true
	ch <- StreamEvent{Type: "start", Partial: st.clonePartial()}
}

func (st *streamState) emitText(delta string, ch chan<- StreamEvent) {
	st.startIfNeeded(ch)
	if st.textIdx < 0 {
		st.textIdx = st.nextContent
		st.nextContent++
		st.partial.Content = append(st.partial.Content, ContentBlock{Type: "text"})
		ch <- StreamEvent{Type: "text_start", ContentIdx: st.textIdx, Partial: st.clonePartial()}
	}
	st.partial.Content[st.textIdx].Text += delta
	ch <- StreamEvent{Type: "text_delta", ContentIdx: st.textIdx, Delta: delta, Partial: st.clonePartial()}
}

func (st *streamState) emitThinking(delta string, ch chan<- StreamEvent) {
	st.startIfNeeded(ch)
	if st.thinkingIdx < 0 {
		st.thinkingIdx = st.nextContent
		st.nextContent++
		st.partial.Content = append(st.partial.Content, ContentBlock{Type: "thinking"})
		ch <- StreamEvent{Type: "thinking_start", ContentIdx: st.thinkingIdx, Partial: st.clonePartial()}
	}
	st.partial.Content[st.thinkingIdx].Thinking += delta
	ch <- StreamEvent{Type: "thinking_delta", ContentIdx: st.thinkingIdx, Delta: delta, Partial: st.clonePartial()}
}

func (st *streamState) emitToolCall(index int, id, name, arguments string, ch chan<- StreamEvent) {
	ts := st.tools[index]
	if ts == nil {
		ts = &toolStreamState{contentIdx: st.nextContent, id: id, name: name}
		st.nextContent++
		st.tools[index] = ts
		st.toolOrder = append(st.toolOrder, index)
		st.partial.Content = append(st.partial.Content, ContentBlock{
			Type:     "toolCall",
			ToolCall: &ToolCall{ID: id, Name: name, Arguments: map[string]any{}},
		})
		ch <- StreamEvent{Type: "toolcall_start", ContentIdx: ts.contentIdx, Partial: st.clonePartial()}
	}
	if id != "" {
		ts.id = id
	}
	if name != "" {
		ts.name = name
	}
	if arguments != "" {
		ts.argsBuf.WriteString(arguments)
		block := st.partial.Content[ts.contentIdx]
		block.ToolCall.ID = ts.id
		block.ToolCall.Name = ts.name
		block.ToolCall.Arguments = ParseStreamingJSON(ts.argsBuf.String())
		ch <- StreamEvent{
			Type:       "toolcall_delta",
			ContentIdx: ts.contentIdx,
			Delta:      arguments,
			Partial:    st.clonePartial(),
		}
	}
}

func (st *streamState) emitToolCallEnds(ch chan<- StreamEvent) {
	for _, index := range st.toolOrder {
		ts := st.tools[index]
		if ts == nil {
			continue
		}
		block := st.partial.Content[ts.contentIdx]
		block.ToolCall.ID = ts.id
		block.ToolCall.Name = ts.name
		block.ToolCall.Arguments = ParseStreamingJSON(ts.argsBuf.String())
		ch <- StreamEvent{
			Type:       "toolcall_end",
			ContentIdx: ts.contentIdx,
			ToolCall:   block.ToolCall,
			Partial:    st.clonePartial(),
		}
	}
}

func (st *streamState) finalize(ch chan<- StreamEvent, reason StopReason, errMessage string) {
	if st.textIdx >= 0 {
		ch <- StreamEvent{
			Type:       "text_end",
			ContentIdx: st.textIdx,
			Content:    st.partial.Content[st.textIdx].Text,
			Partial:    st.clonePartial(),
		}
	}
	if st.thinkingIdx >= 0 {
		ch <- StreamEvent{
			Type:       "thinking_end",
			ContentIdx: st.thinkingIdx,
			Content:    st.partial.Content[st.thinkingIdx].Thinking,
			Partial:    st.clonePartial(),
		}
	}
	st.partial.StopReason = reason
	st.partial.ErrorMessage = errMessage
	st.partial.Timestamp = time.Now().UnixMilli()
	st.partial.Usage.Cost = CalculateCost(st.model, st.partial.Usage)
	st.emitToolCallEnds(ch)
}

func runStream(ctx context.Context, model Model, body io.Reader, ch chan<- StreamEvent) {
	st := newStreamState(model)
	finishReason := ""

	err := ParseSSE(body, func(ev SSEEvent) error {
		if ev.Data == "[DONE]" {
			return nil
		}
		var chunk chatCompletionChunk
		if json.Unmarshal([]byte(ev.Data), &chunk) != nil {
			return nil
		}
		if chunk.Model != "" && chunk.Model != model.ID {
			st.partial.ResponseModel = chunk.Model
		}
		if chunk.Usage != nil {
			st.partial.Usage.Input = chunk.Usage.PromptTokens
			st.partial.Usage.Output = chunk.Usage.CompletionTokens
			st.partial.Usage.TotalTokens = chunk.Usage.TotalTokens
			if chunk.Usage.CompletionTokensDetails != nil {
				st.partial.Usage.Reasoning = chunk.Usage.CompletionTokensDetails.ReasoningTokens
			}
		}
		if len(chunk.Choices) == 0 {
			return nil
		}
		delta := chunk.Choices[0].Delta
		if delta.Role != "" {
			st.startIfNeeded(ch)
		}
		if delta.Content != nil && *delta.Content != "" {
			st.emitText(*delta.Content, ch)
		}
		if delta.ReasoningContent != nil && *delta.ReasoningContent != "" {
			st.emitThinking(*delta.ReasoningContent, ch)
		}
		for _, tc := range delta.ToolCalls {
			st.emitToolCall(tc.Index, tc.ID, tc.Function.Name, tc.Function.Arguments, ch)
		}
		if chunk.Choices[0].FinishReason != nil {
			finishReason = *chunk.Choices[0].FinishReason
		}
		return nil
	})

	if err != nil {
		reason := StopReasonError
		if ctx.Err() != nil {
			reason = StopReasonAborted
		}
		st.finalize(ch, reason, err.Error())
		ch <- StreamEvent{Type: "error", Error: st.clonePartial(), Reason: reason}
		return
	}

	reason := mapFinishReason(finishReason)
	st.finalize(ch, reason, "")
	ch <- StreamEvent{Type: "done", Message: st.clonePartial(), Reason: reason}
}

func mapFinishReason(finishReason string) StopReason {
	switch finishReason {
	case "tool_calls":
		return StopReasonToolUse
	case "length":
		return StopReasonLength
	case "stop":
		return StopReasonStop
	default:
		return StopReasonStop
	}
}

func errorStream(model Model, reason StopReason, message string) <-chan StreamEvent {
	m := &Message{
		Role:         RoleAssistant,
		API:          model.API,
		Provider:     model.Provider,
		Model:        model.ID,
		StopReason:   reason,
		ErrorMessage: message,
		Timestamp:    time.Now().UnixMilli(),
	}
	ch := make(chan StreamEvent, 1)
	ch <- StreamEvent{Type: "error", Error: m, Reason: reason}
	close(ch)
	return ch
}

func openAIError(body []byte, status int) string {
	var e struct {
		Error struct {
			Message string `json:"message"`
		} `json:"error"`
	}
	if json.Unmarshal(body, &e) == nil && e.Error.Message != "" {
		return e.Error.Message
	}
	return fmt.Sprintf("http status %d", status)
}

func flattenHeaders(h http.Header) map[string]string {
	out := map[string]string{}
	for k, v := range h {
		if len(v) > 0 {
			out[k] = v[0]
		}
	}
	return out
}
