package llm

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func collectEvents(t *testing.T, ctx context.Context, model Model, context Context, opts Options) []StreamEvent {
	t.Helper()
	ch, err := OpenAIStream(ctx, model, context, opts)
	if err != nil {
		t.Fatalf("OpenAIStream returned error: %v", err)
	}
	var events []StreamEvent
	for ev := range ch {
		events = append(events, ev)
	}
	return events
}

func newSSEServer(t *testing.T, body string) *httptest.Server {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/chat/completions" {
			t.Errorf("unexpected path: %s", r.URL.Path)
		}
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		fmt.Fprint(w, body)
	}))
	t.Cleanup(srv.Close)
	return srv
}

func newTestModel(baseURL string) Model {
	return Model{
		ID: "qwen2.5:7b", Name: "Qwen2.5 7B", API: "openai-completions", Provider: "ollama",
		BaseURL: baseURL, Input: []string{"text"}, ContextWindow: 32768, MaxTokens: 8192,
		Cost: ModelCost{ModelCostRates: ModelCostRates{}},
	}
}

func TestOpenAIStreamTextAndToolCall(t *testing.T) {
	body := strings.Join([]string{
		`data: {"model":"qwen2.5:7b","choices":[{"delta":{"role":"assistant","content":"Hello"},"finish_reason":null}]}`,
		``,
		`data: {"model":"qwen2.5:7b","choices":[{"delta":{"content":" world"},"finish_reason":null}]}`,
		``,
		`data: {"model":"qwen2.5:7b","choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"get_weather","arguments":""}}]},"finish_reason":null}]}`,
		``,
		`data: {"model":"qwen2.5:7b","choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"city\":\"SF\"}"}}]},"finish_reason":null}]}`,
		``,
		`data: {"model":"qwen2.5:7b","choices":[{"delta":{},"finish_reason":"tool_calls"}]}`,
		``,
		`data: [DONE]`,
		``,
	}, "\n")

	srv := newSSEServer(t, body)
	events := collectEvents(t, context.Background(), newTestModel(srv.URL), Context{}, Options{})

	var types []string
	for _, e := range events {
		types = append(types, e.Type)
	}
	want := []string{"start", "text_start", "text_delta", "text_delta", "toolcall_start", "toolcall_delta", "text_end", "toolcall_end", "done"}
	if len(types) != len(want) {
		t.Fatalf("event count mismatch: got %v want %v", types, want)
	}
	for i := range want {
		if types[i] != want[i] {
			t.Fatalf("event[%d] = %s, want %s (full: %v)", i, types[i], want[i], types)
		}
	}

	done := events[len(events)-1]
	if done.Type != "done" || done.Reason != StopReasonToolUse {
		t.Fatalf("last event = %s reason %s, want done/toolUse", done.Type, done.Reason)
	}
	if done.Message == nil || done.Message.StopReason != StopReasonToolUse {
		t.Fatalf("done message stopReason wrong: %+v", done.Message)
	}
	if len(done.Message.Content) != 2 {
		t.Fatalf("content blocks = %d, want 2", len(done.Message.Content))
	}
	if done.Message.Content[0].Text != "Hello world" {
		t.Fatalf("text = %q", done.Message.Content[0].Text)
	}
	tc := done.Message.Content[1].ToolCall
	if tc == nil || tc.ID != "call_1" || tc.Name != "get_weather" {
		t.Fatalf("tool call = %+v", tc)
	}
	if tc.Arguments["city"] != "SF" {
		t.Fatalf("arguments = %+v", tc.Arguments)
	}
}

func TestOpenAIStreamThinking(t *testing.T) {
	body := strings.Join([]string{
		`data: {"model":"qwen2.5:7b","choices":[{"delta":{"role":"assistant","content":""},"finish_reason":null}]}`,
		``,
		`data: {"model":"qwen2.5:7b","choices":[{"delta":{"reasoning_content":"thinking hard"},"finish_reason":null}]}`,
		``,
		`data: {"model":"qwen2.5:7b","choices":[{"delta":{"content":"answer"},"finish_reason":null}]}`,
		``,
		`data: {"model":"qwen2.5:7b","choices":[{"delta":{},"finish_reason":"stop"}]}`,
		``,
		`data: [DONE]`,
		``,
	}, "\n")

	srv := newSSEServer(t, body)
	events := collectEvents(t, context.Background(), newTestModel(srv.URL), Context{}, Options{})

	var types []string
	for _, e := range events {
		types = append(types, e.Type)
	}
	want := []string{"start", "thinking_start", "thinking_delta", "text_start", "text_delta", "text_end", "thinking_end", "done"}
	if fmt.Sprint(types) != fmt.Sprint(want) {
		t.Fatalf("event types = %v, want %v", types, want)
	}

	done := events[len(events)-1]
	if done.Reason != StopReasonStop {
		t.Fatalf("reason = %s, want stop", done.Reason)
	}
	if done.Message.Content[0].Thinking != "thinking hard" {
		t.Fatalf("thinking = %q", done.Message.Content[0].Thinking)
	}
}

func TestOpenAIStreamHTTPError(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusUnauthorized)
		fmt.Fprint(w, `{"error":{"message":"bad key"}}`)
	}))
	t.Cleanup(srv.Close)

	events := collectEvents(t, context.Background(), newTestModel(srv.URL), Context{}, Options{})
	if len(events) != 1 {
		t.Fatalf("events = %d, want 1", len(events))
	}
	ev := events[0]
	if ev.Type != "error" || ev.Reason != StopReasonError {
		t.Fatalf("event = %s/%s, want error/error", ev.Type, ev.Reason)
	}
	if ev.Error == nil || ev.Error.ErrorMessage != "bad key" {
		t.Fatalf("error message = %+v", ev.Error)
	}
}

func TestOpenAIStreamAborted(t *testing.T) {
	body := `data: {"model":"qwen2.5:7b","choices":[{"delta":{"role":"assistant","content":"partial"},"finish_reason":null}]}` + "\n\n"

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		fmt.Fprint(w, body)
		flusher := w.(http.Flusher)
		flusher.Flush()
		<-r.Context().Done()
	}))
	t.Cleanup(srv.Close)

	ctx, cancel := context.WithCancel(context.Background())
	ch, err := OpenAIStream(ctx, newTestModel(srv.URL), Context{}, Options{})
	if err != nil {
		t.Fatalf("err: %v", err)
	}
	first := <-ch
	if first.Type != "start" {
		t.Fatalf("first = %s", first.Type)
	}
	<-ch // text_start
	<-ch // text_delta
	cancel()

	var last StreamEvent
	for ev := range ch {
		last = ev
	}
	if last.Type != "error" || last.Reason != StopReasonAborted {
		t.Fatalf("last = %s/%s, want error/aborted", last.Type, last.Reason)
	}
}

func TestRepairJSON(t *testing.T) {
	cases := []struct {
		in   string
		want string
	}{
		{`{"a": 1}`, `{"a": 1}`},
		{`{"a":"line\nbreak"}`, `{"a":"line\nbreak"}`},
		{`{"a": "bad\x"}`, `{"a": "bad\\x"}`},
	}
	for _, c := range cases {
		if got := RepairJSON(c.in); got != c.want {
			t.Errorf("RepairJSON(%q) = %q, want %q", c.in, got, c.want)
		}
	}
}

func TestParseStreamingJSONTruncated(t *testing.T) {
	got := ParseStreamingJSON(`{"city":"SF","temp":`)
	if got["city"] != "SF" {
		t.Fatalf("city = %v", got["city"])
	}
}

func TestCompletePartialJSON(t *testing.T) {
	got := CompletePartialJSON(`{"a":{"b":[1,2`)
	if got != `{"a":{"b":[1,2]}}` {
		t.Fatalf("got %q", got)
	}
}

func TestCalculateCost(t *testing.T) {
	model := Model{Cost: ModelCost{ModelCostRates: ModelCostRates{Input: 1.0, Output: 2.0}}}
	usage := Usage{Input: 1000000, Output: 500000}
	cost := CalculateCost(model, usage)
	if cost.Input != 1.0 || cost.Output != 1.0 {
		t.Fatalf("cost = %+v", cost)
	}
	if cost.Total != 2.0 {
		t.Fatalf("total = %v", cost.Total)
	}
}

func TestModelCatalog(t *testing.T) {
	m, ok := GetModel("deepseek", "deepseek-v4-flash")
	if !ok {
		t.Fatal("deepseek-v4-flash not found")
	}
	if m.Provider != "deepseek" || m.BaseURL != "https://api.deepseek.com/v1" {
		t.Fatalf("model = %+v", m)
	}
	q, ok := GetModel("ollama", "qwen2.5:7b")
	if !ok {
		t.Fatal("qwen2.5:7b not found")
	}
	if q.Provider != "ollama" || q.BaseURL != "http://192.168.0.100:8080/v1" {
		t.Fatalf("model = %+v", q)
	}
	if len(ListModels()) != 3 {
		t.Fatalf("models = %d, want 3", len(ListModels()))
	}
}
