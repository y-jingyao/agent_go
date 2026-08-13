package llm

import (
	_ "embed"
	"encoding/json"
)

//go:embed models.json
var modelCatalogJSON []byte

var modelCatalog map[string][]Model

func init() {
	modelCatalog = map[string][]Model{}
	if err := json.Unmarshal(modelCatalogJSON, &modelCatalog); err != nil {
		modelCatalog = map[string][]Model{}
	}
}

func GetModel(provider, id string) (Model, bool) {
	for _, m := range modelCatalog[provider] {
		if m.ID == id {
			return m, true
		}
	}
	return Model{}, false
}

func ListModels() []Model {
	var out []Model
	for _, models := range modelCatalog {
		out = append(out, models...)
	}
	return out
}

func ListProviderModels(provider string) []Model {
	return modelCatalog[provider]
}

func Providers() []string {
	keys := make([]string, 0, len(modelCatalog))
	for k := range modelCatalog {
		keys = append(keys, k)
	}
	return keys
}
