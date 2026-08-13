package agentcore

import (
	"encoding/json"
	"fmt"
	"strconv"
	"strings"
)

func validateToolArguments(schema json.RawMessage, args map[string]any) (map[string]any, error) {
	if len(schema) == 0 {
		return args, nil
	}
	var schemaObj map[string]any
	if err := json.Unmarshal(schema, &schemaObj); err != nil {
		return args, nil
	}
	cloned := cloneJSON(args)
	normalizeOptionalNulls(cloned, schemaObj)
	coerceWithJSONSchema(cloned, schemaObj)
	if err := checkSchema(cloned, schemaObj, ""); err != nil {
		return nil, err
	}
	return cloned, nil
}

func cloneJSON(v any) map[string]any {
	data, err := json.Marshal(v)
	if err != nil {
		return map[string]any{}
	}
	var out map[string]any
	if err := json.Unmarshal(data, &out); err != nil {
		return map[string]any{}
	}
	return out
}

func getSchemaTypes(schema map[string]any) []string {
	switch t := schema["type"].(type) {
	case string:
		return []string{t}
	case []any:
		var out []string
		for _, v := range t {
			if s, ok := v.(string); ok {
				out = append(out, s)
			}
		}
		return out
	default:
		return nil
	}
}

func asFloat(v any) (float64, bool) {
	switch n := v.(type) {
	case float64:
		return n, true
	case float32:
		return float64(n), true
	case int:
		return float64(n), true
	case int64:
		return float64(n), true
	case int32:
		return float64(n), true
	case json.Number:
		f, err := n.Float64()
		return f, err == nil
	default:
		return 0, false
	}
}

func matchesJSONType(value any, t string) bool {
	switch t {
	case "number":
		_, ok := asFloat(value)
		return ok
	case "integer":
		f, ok := asFloat(value)
		return ok && f == float64(int64(f))
	case "boolean":
		_, ok := value.(bool)
		return ok
	case "string":
		_, ok := value.(string)
		return ok
	case "null":
		return value == nil
	case "array":
		_, ok := value.([]any)
		return ok
	case "object":
		_, ok := value.(map[string]any)
		return ok
	default:
		return false
	}
}

func matchesAnyType(value any, types []string) bool {
	for _, t := range types {
		if matchesJSONType(value, t) {
			return true
		}
	}
	return false
}

func coercePrimitiveByType(value any, t string) (any, bool) {
	switch t {
	case "number":
		if value == nil {
			return float64(0), true
		}
		if s, ok := value.(string); ok && strings.TrimSpace(s) != "" {
			if f, err := strconv.ParseFloat(strings.TrimSpace(s), 64); err == nil {
				return f, true
			}
		}
		if b, ok := value.(bool); ok {
			if b {
				return float64(1), true
			}
			return float64(0), true
		}
	case "integer":
		if value == nil {
			return float64(0), true
		}
		if s, ok := value.(string); ok && strings.TrimSpace(s) != "" {
			if f, err := strconv.ParseFloat(strings.TrimSpace(s), 64); err == nil {
				return float64(int64(f)), true
			}
		}
		if b, ok := value.(bool); ok {
			if b {
				return float64(1), true
			}
			return float64(0), true
		}
	case "boolean":
		if value == nil {
			return false, true
		}
		if s, ok := value.(string); ok {
			if s == "true" {
				return true, true
			}
			if s == "false" {
				return false, true
			}
		}
		if f, ok := asFloat(value); ok {
			if f == 1 {
				return true, true
			}
			if f == 0 {
				return false, true
			}
		}
	case "string":
		if value == nil {
			return "", true
		}
		if f, ok := asFloat(value); ok {
			return strconv.FormatFloat(f, 'f', -1, 64), true
		}
		if b, ok := value.(bool); ok {
			return strconv.FormatBool(b), true
		}
	case "null":
		if value == "" || value == false {
			return nil, true
		}
		if f, ok := asFloat(value); ok && f == 0 {
			return nil, true
		}
	}
	return value, false
}

func coerceWithUnionSchema(value any, schemas []any) any {
	for _, s := range schemas {
		sm, ok := s.(map[string]any)
		if !ok {
			continue
		}
		if checkSchema(value, sm, "") == nil {
			return value
		}
	}
	for _, s := range schemas {
		sm, ok := s.(map[string]any)
		if !ok {
			continue
		}
		candidate := cloneAny(value)
		coerced := coerceWithJSONSchema(candidate, sm)
		if checkSchema(coerced, sm, "") == nil {
			return coerced
		}
	}
	return value
}

func applySchemaObjectCoercion(value map[string]any, schema map[string]any) {
	props, _ := schema["properties"].(map[string]any)
	defined := map[string]bool{}
	for k := range props {
		defined[k] = true
	}
	for k, ps := range props {
		child, exists := value[k]
		if !exists {
			continue
		}
		if sm, ok := ps.(map[string]any); ok {
			value[k] = coerceWithJSONSchema(child, sm)
		}
	}
	if ap, ok := schema["additionalProperties"].(map[string]any); ok {
		for k, child := range value {
			if defined[k] {
				continue
			}
			value[k] = coerceWithJSONSchema(child, ap)
		}
	}
}

func applySchemaArrayCoercion(arr []any, schema map[string]any) {
	if itemsArr, ok := schema["items"].([]any); ok {
		for i := range arr {
			if i >= len(itemsArr) {
				break
			}
			if sm, ok := itemsArr[i].(map[string]any); ok {
				arr[i] = coerceWithJSONSchema(arr[i], sm)
			}
		}
		return
	}
	if sm, ok := schema["items"].(map[string]any); ok {
		for i := range arr {
			arr[i] = coerceWithJSONSchema(arr[i], sm)
		}
	}
}

func coerceWithJSONSchema(value any, schema map[string]any) any {
	next := value
	if allOf, ok := schema["allOf"].([]any); ok {
		for _, nested := range allOf {
			if sm, ok := nested.(map[string]any); ok {
				next = coerceWithJSONSchema(next, sm)
			}
		}
	}
	if anyOf, ok := schema["anyOf"].([]any); ok {
		next = coerceWithUnionSchema(next, anyOf)
	}
	if oneOf, ok := schema["oneOf"].([]any); ok {
		next = coerceWithUnionSchema(next, oneOf)
	}

	types := getSchemaTypes(schema)
	matchesUnion := len(types) > 1 && matchesAnyType(next, types)
	if len(types) > 0 && !matchesUnion {
		for _, t := range types {
			candidate, changed := coercePrimitiveByType(next, t)
			if changed {
				next = candidate
				break
			}
		}
	}

	if containsString(types, "object") {
		if m, ok := next.(map[string]any); ok {
			applySchemaObjectCoercion(m, schema)
		}
	}
	if containsString(types, "array") {
		if arr, ok := next.([]any); ok {
			applySchemaArrayCoercion(arr, schema)
		}
	}
	return next
}

func normalizeOptionalNulls(value any, schema map[string]any) {
	switch v := value.(type) {
	case []any:
		if itemsArr, ok := schema["items"].([]any); ok {
			for i := range v {
				if i >= len(itemsArr) {
					break
				}
				if sm, ok := itemsArr[i].(map[string]any); ok {
					normalizeOptionalNulls(v[i], sm)
				}
			}
		} else if sm, ok := schema["items"].(map[string]any); ok {
			for i := range v {
				normalizeOptionalNulls(v[i], sm)
			}
		}
	case map[string]any:
		props, _ := schema["properties"].(map[string]any)
		required := requiredSet(schema)
		for k, child := range v {
			propSchema, ok := props[k].(map[string]any)
			if !ok {
				continue
			}
			if child == nil && !required[k] && !schemaAcceptsNull(propSchema) {
				delete(v, k)
				continue
			}
			normalizeOptionalNulls(child, propSchema)
		}
	}
}

func schemaAcceptsNull(schema map[string]any) bool {
	types := getSchemaTypes(schema)
	for _, t := range types {
		if t == "null" {
			return true
		}
	}
	return false
}

func requiredSet(schema map[string]any) map[string]bool {
	out := map[string]bool{}
	if req, ok := schema["required"].([]any); ok {
		for _, r := range req {
			if s, ok := r.(string); ok {
				out[s] = true
			}
		}
	}
	return out
}

func containsString(list []string, s string) bool {
	for _, v := range list {
		if v == s {
			return true
		}
	}
	return false
}

func cloneAny(v any) any {
	data, err := json.Marshal(v)
	if err != nil {
		return v
	}
	var out any
	if json.Unmarshal(data, &out) != nil {
		return v
	}
	return out
}

func joinPath(path, name string) string {
	if path == "" {
		return name
	}
	return path + "." + name
}

func orRoot(path string) string {
	if path == "" {
		return "root"
	}
	return path
}

func checkSchema(value any, schema map[string]any, path string) error {
	if required, ok := schema["required"].([]any); ok {
		if m, ok := value.(map[string]any); ok {
			for _, r := range required {
				name, _ := r.(string)
				if _, exists := m[name]; !exists {
					return fmt.Errorf("missing required property %q", joinPath(path, name))
				}
			}
		}
	}

	types := getSchemaTypes(schema)
	if len(types) > 0 && !matchesAnyType(value, types) {
		return fmt.Errorf("%q: expected %s, got %T", orRoot(path), strings.Join(types, "/"), value)
	}

	if enum, ok := schema["enum"].([]any); ok && !containsJSON(enum, value) {
		return fmt.Errorf("%q: value not in enum", orRoot(path))
	}

	switch v := value.(type) {
	case map[string]any:
		props, _ := schema["properties"].(map[string]any)
		for k, ps := range props {
			sm, ok := ps.(map[string]any)
			if !ok {
				continue
			}
			if child, exists := v[k]; exists {
				if err := checkSchema(child, sm, joinPath(path, k)); err != nil {
					return err
				}
			}
		}
		if ap, ok := schema["additionalProperties"].(bool); ok && !ap {
			for k := range v {
				if _, defined := props[k]; !defined {
					return fmt.Errorf("additional property %q not allowed", k)
				}
			}
		}
	case []any:
		if itemsArr, ok := schema["items"].([]any); ok {
			for i := range v {
				if i >= len(itemsArr) {
					break
				}
				if sm, ok := itemsArr[i].(map[string]any); ok {
					if err := checkSchema(v[i], sm, fmt.Sprintf("%s[%d]", path, i)); err != nil {
						return err
					}
				}
			}
		} else if sm, ok := schema["items"].(map[string]any); ok {
			for i := range v {
				if err := checkSchema(v[i], sm, fmt.Sprintf("%s[%d]", path, i)); err != nil {
					return err
				}
			}
		}
	}
	return nil
}

func containsJSON(list []any, value any) bool {
	for _, v := range list {
		if jsonEqual(v, value) {
			return true
		}
	}
	return false
}

func jsonEqual(a, b any) bool {
	ad, _ := json.Marshal(a)
	bd, _ := json.Marshal(b)
	return string(ad) == string(bd)
}
