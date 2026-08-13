package llm

import "testing"

func TestDeepSeekReasoningReplay(t *testing.T) {
	model := Model{ID: "deepseek-v4-pro", Provider: "deepseek", BaseURL: "https://api.deepseek.com/v1", Reasoning: true}
	req := buildChatRequest(model, Context{
		Messages: []Message{
			{Role: RoleAssistant, Content: []ContentBlock{{Type: "thinking", Thinking: "let me think"}, {Type: "text", Text: "answer"}}},
		},
	}, Options{})

	if len(req.Messages) != 1 {
		t.Fatalf("messages = %d, want 1", len(req.Messages))
	}
	am := req.Messages[0]
	if am.ReasoningContent == nil || *am.ReasoningContent != "let me think" {
		t.Fatalf("reasoning_content = %v, want \"let me think\"", am.ReasoningContent)
	}
}

func TestDeepSeekEmptyReasoningContent(t *testing.T) {
	model := Model{ID: "deepseek-v4-pro", Provider: "deepseek", BaseURL: "https://api.deepseek.com/v1", Reasoning: true}
	req := buildChatRequest(model, Context{
		Messages: []Message{
			{Role: RoleAssistant, Content: []ContentBlock{{Type: "text", Text: "answer"}}},
		},
	}, Options{})

	am := req.Messages[0]
	if am.ReasoningContent == nil || *am.ReasoningContent != "" {
		t.Fatalf("reasoning_content = %v, want empty string", am.ReasoningContent)
	}
}

func TestOpenAINoReasoningContent(t *testing.T) {
	model := Model{ID: "gpt-4o", Provider: "openai", BaseURL: "https://api.openai.com/v1", Reasoning: false}
	req := buildChatRequest(model, Context{
		Messages: []Message{
			{Role: RoleAssistant, Content: []ContentBlock{{Type: "text", Text: "hi"}}},
		},
	}, Options{})

	am := req.Messages[0]
	if am.ReasoningContent != nil {
		t.Fatalf("reasoning_content should be nil for openai, got %q", *am.ReasoningContent)
	}
}

func TestDeepSeekThinkingFormat(t *testing.T) {
	model := Model{ID: "deepseek-v4-pro", Provider: "deepseek", BaseURL: "https://api.deepseek.com/v1", Reasoning: true}

	req := buildChatRequest(model, Context{}, Options{Reasoning: "high"})
	if req.Thinking == nil {
		t.Fatalf("thinking should be enabled for deepseek reasoning, got %v", req.Thinking)
	}
	if req.ReasoningEffort != "" {
		t.Fatalf("reasoning_effort should not be set for deepseek, got %q", req.ReasoningEffort)
	}

	reqOff := buildChatRequest(model, Context{}, Options{})
	if reqOff.Thinking == nil {
		t.Fatalf("thinking should be disabled for deepseek when reasoning off")
	}
}

func TestOpenAIReasoningEffort(t *testing.T) {
	model := Model{ID: "gpt-4o", Provider: "openai", BaseURL: "https://api.openai.com/v1", Reasoning: false}
	req := buildChatRequest(model, Context{}, Options{Reasoning: "low"})
	if req.ReasoningEffort != "low" {
		t.Fatalf("reasoning_effort = %q, want low", req.ReasoningEffort)
	}
	if req.Thinking != nil {
		t.Fatalf("thinking should not be set for openai")
	}
}
