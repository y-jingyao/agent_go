package llm

import (
	"encoding/json"
	"math"
)

const CharsPerToken = 4.0

const EstimatedImageChars = 4800

func CalculateContextTokens(usage Usage) int64 {
	if usage.TotalTokens != 0 {
		return usage.TotalTokens
	}
	return usage.Input + usage.Output + usage.CacheRead + usage.CacheWrite
}

func EstimateTextTokens(text string) int64 {
	return int64(math.Ceil(float64(len(text)) / CharsPerToken))
}

func estimateTextAndImageContentTokens(content []ContentBlock) int64 {
	chars := 0
	for _, b := range content {
		if b.Type == "image" {
			chars += EstimatedImageChars
		} else {
			chars += len(b.Text)
		}
	}
	return int64(math.Ceil(float64(chars) / CharsPerToken))
}

func EstimateMessageTokens(msg Message) int64 {
	switch msg.Role {
	case RoleUser, RoleToolResult:
		return estimateTextAndImageContentTokens(msg.Content)
	}
	chars := 0
	for _, b := range msg.Content {
		switch b.Type {
		case "thinking":
			chars += len(b.Thinking)
		case "toolCall":
			if b.ToolCall != nil {
				chars += len(b.ToolCall.Name)
				if data, err := json.Marshal(b.ToolCall.Arguments); err == nil {
					chars += len(data)
				}
			}
		default:
			chars += len(b.Text)
		}
	}
	return int64(math.Ceil(float64(chars) / CharsPerToken))
}

func EstimateContextTokens(ctx Context) int64 {
	tokens := int64(0)
	if ctx.SystemPrompt != "" {
		tokens += EstimateTextTokens(ctx.SystemPrompt)
	}
	for _, t := range ctx.Tools {
		if data, err := json.Marshal(t); err == nil {
			tokens += EstimateTextTokens(string(data))
		}
	}
	for _, m := range ctx.Messages {
		tokens += EstimateMessageTokens(m)
	}
	return tokens
}
