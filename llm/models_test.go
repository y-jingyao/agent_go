package llm

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestBuiltinModels(t *testing.T) {
	models := BuiltinModels()

	m, ok := models.GetModel("deepseek", "deepseek-v4-flash")
	if !ok || m.Provider != "deepseek" {
		t.Fatalf("getModel = %+v ok=%v", m, ok)
	}
	if len(models.GetModels("deepseek")) != 2 {
		t.Fatalf("deepseek models = %d, want 2", len(models.GetModels("deepseek")))
	}
	if len(models.GetModels("")) != 3 {
		t.Fatalf("all models = %d, want 3", len(models.GetModels("")))
	}
	if len(models.GetProviders()) != 2 {
		t.Fatalf("providers = %d, want 2", len(models.GetProviders()))
	}
	if err := models.Refresh(context.Background()); err != nil {
		t.Fatalf("refresh: %v", err)
	}
}

func TestModelsComplete(t *testing.T) {
	body := strings.Join([]string{
		`data: {"model":"deepseek-v4-flash","choices":[{"delta":{"role":"assistant","content":"hi"},"finish_reason":null}]}`,
		``,
		`data: {"model":"deepseek-v4-flash","choices":[{"delta":{},"finish_reason":"stop"}]}`,
		``,
		`data: [DONE]`,
		``,
	}, "\n")

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		fmt.Fprint(w, body)
	}))
	t.Cleanup(srv.Close)

	model, _ := BuiltinModels().GetModel("deepseek", "deepseek-v4-flash")
	model.BaseURL = srv.URL

	result, err := BuiltinModels().Complete(context.Background(), model, Context{
		Messages: []Message{{Role: RoleUser, Content: []ContentBlock{{Type: "text", Text: "hello"}}}},
	}, Options{})
	if err != nil {
		t.Fatalf("complete: %v", err)
	}
	if result.StopReason != StopReasonStop {
		t.Fatalf("stopReason = %s", result.StopReason)
	}
	if len(result.Content) == 0 || result.Content[0].Text != "hi" {
		t.Fatalf("content = %+v", result.Content)
	}
}
