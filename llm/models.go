package llm

import (
	"context"
	"fmt"
	"os"
)

type Provider struct {
	ID      string
	Name    string
	BaseURL string
}

type Models struct {
	providers map[string][]Model
}

func BuiltinModels() *Models {
	m := &Models{providers: map[string][]Model{}}
	for k, v := range modelCatalog {
		m.providers[k] = append([]Model(nil), v...)
	}
	return m
}

func (m *Models) GetModel(provider, id string) (Model, bool) {
	for _, model := range m.providers[provider] {
		if model.ID == id {
			return model, true
		}
	}
	return Model{}, false
}

func (m *Models) GetModels(provider string) []Model {
	if provider == "" {
		var out []Model
		for _, models := range m.providers {
			out = append(out, models...)
		}
		return out
	}
	return m.providers[provider]
}

var providerDisplayNames = map[string]string{
	"deepseek":   "DeepSeek",
	"ollama":     "Ollama",
	"qwen":       "Qwen",
	"openai":     "OpenAI",
	"groq":       "Groq",
	"openrouter": "OpenRouter",
}

func (m *Models) GetProviders() []Provider {
	var out []Provider
	for id, models := range m.providers {
		name := providerDisplayNames[id]
		if name == "" {
			name = id
		}
		baseURL := ""
		if len(models) > 0 {
			baseURL = models[0].BaseURL
		}
		out = append(out, Provider{ID: id, Name: name, BaseURL: baseURL})
	}
	return out
}

func (m *Models) Refresh(ctx context.Context) error {
	return nil
}

func (m *Models) CheckAuth(provider string) bool {
	switch provider {
	case "deepseek":
		return os.Getenv("DEEPSEEK_API_KEY") != ""
	case "ollama", "qwen":
		return os.Getenv("QWEN_API_KEY") != ""
	default:
		return os.Getenv("OPENAI_API_KEY") != ""
	}
}

func (m *Models) StreamSimple(ctx context.Context, model Model, context Context, opts Options) (<-chan StreamEvent, error) {
	if model.API == "" || model.API == "openai-completions" {
		return OpenAIStream(ctx, model, context, opts)
	}
	return nil, fmt.Errorf("unsupported api %q (only openai-completions is implemented)", model.API)
}

func (m *Models) Complete(ctx context.Context, model Model, context Context, opts Options) (*Message, error) {
	ch, err := m.StreamSimple(ctx, model, context, opts)
	if err != nil {
		return nil, err
	}
	for ev := range ch {
		switch ev.Type {
		case "done":
			if ev.Message != nil {
				return ev.Message, nil
			}
		case "error":
			if ev.Error != nil {
				return nil, fmt.Errorf("llm error: %s", ev.Error.ErrorMessage)
			}
		}
	}
	return nil, fmt.Errorf("stream ended without a terminal event")
}
