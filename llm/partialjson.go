package llm

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strings"
)

var validJSONEscapes = map[byte]bool{
	'"': true, '\\': true, '/': true, 'b': true, 'f': true, 'n': true, 'r': true, 't': true, 'u': true,
}

func isHex4(s string) bool {
	if len(s) != 4 {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		if !((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F')) {
			return false
		}
	}
	return true
}

func escapeControlChar(c byte) string {
	switch c {
	case '\b':
		return `\b`
	case '\f':
		return `\f`
	case '\n':
		return `\n`
	case '\r':
		return `\r`
	case '\t':
		return `\t`
	default:
		return fmt.Sprintf(`\u%04x`, c)
	}
}

func RepairJSON(input string) string {
	var b bytes.Buffer
	b.Grow(len(input) + 16)
	inString := false
	for i := 0; i < len(input); i++ {
		c := input[i]
		if !inString {
			b.WriteByte(c)
			if c == '"' {
				inString = true
			}
			continue
		}
		if c == '"' {
			b.WriteByte(c)
			inString = false
			continue
		}
		if c == '\\' {
			if i+1 >= len(input) {
				b.WriteString(`\\`)
				continue
			}
			next := input[i+1]
			if next == 'u' && i+5 < len(input) && isHex4(input[i+2:i+6]) {
				b.WriteString(input[i : i+6])
				i += 5
				continue
			}
			if validJSONEscapes[next] {
				b.WriteByte('\\')
				b.WriteByte(next)
				i++
				continue
			}
			b.WriteString(`\\`)
			continue
		}
		if c < 0x20 {
			b.WriteString(escapeControlChar(c))
		} else {
			b.WriteByte(c)
		}
	}
	return b.String()
}

func ParseJSONWithRepair(input string) (any, error) {
	var v any
	if err := json.Unmarshal([]byte(input), &v); err == nil {
		return v, nil
	}
	repaired := RepairJSON(input)
	if repaired != input {
		if err := json.Unmarshal([]byte(repaired), &v); err == nil {
			return v, nil
		}
	}
	return nil, fmt.Errorf("invalid json")
}

func dropTrailingToken(s string) string {
	s = strings.TrimSpace(s)
	if s == "" {
		return s
	}
	if strings.HasSuffix(s, `"`) {
		if i := strings.LastIndex(s[:len(s)-1], `"`); i >= 0 {
			return s[:i]
		}
	}
	i := len(s) - 1
	for i >= 0 && s[i] != ',' && s[i] != '{' && s[i] != '[' {
		i--
	}
	return s[:i+1]
}

func CompletePartialJSON(input string) string {
	repaired := RepairJSON(input)
	s := strings.TrimSpace(repaired)

	s = strings.TrimSuffix(s, ",")
	s = strings.TrimSpace(s)

	if strings.HasSuffix(s, ":") {
		s = strings.TrimSuffix(s, ":")
		s = strings.TrimSpace(s)
		s = dropTrailingToken(s)
		s = strings.TrimSpace(s)
		s = strings.TrimSuffix(s, ",")
		s = strings.TrimSpace(s)
	}

	var stack []byte
	inString := false
	for i := 0; i < len(s); i++ {
		c := s[i]
		if inString {
			if c == '\\' {
				i++
			} else if c == '"' {
				inString = false
			}
			continue
		}
		switch c {
		case '"':
			inString = true
		case '{', '[':
			stack = append(stack, c)
		case '}', ']':
			if len(stack) > 0 {
				stack = stack[:len(stack)-1]
			}
		}
	}
	var b bytes.Buffer
	b.Grow(len(s) + len(stack) + 1)
	b.WriteString(s)
	if inString {
		b.WriteByte('"')
	}
	for i := len(stack) - 1; i >= 0; i-- {
		if stack[i] == '{' {
			b.WriteByte('}')
		} else {
			b.WriteByte(']')
		}
	}
	return b.String()
}

func ParseStreamingJSON(partial string) map[string]any {
	trimmed := strings.TrimSpace(partial)
	if trimmed == "" {
		return map[string]any{}
	}
	if v, err := ParseJSONWithRepair(trimmed); err == nil {
		if m, ok := v.(map[string]any); ok {
			return m
		}
	}
	if v, err := ParseJSONWithRepair(CompletePartialJSON(trimmed)); err == nil {
		if m, ok := v.(map[string]any); ok {
			return m
		}
	}
	return map[string]any{}
}
