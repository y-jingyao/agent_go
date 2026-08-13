package main

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"strings"
	"sync"
	"time"

	"github.com/y-jingyao/agent_go/agentcore"
	"github.com/y-jingyao/agent_go/llm"
)

const apiKey = "sk-qwen257binstruct1mq4kmgguf"

var (
	runMu   sync.Mutex
	running bool
	runDone chan struct{}
)

func main() {
	model, ok := llm.GetModel("ollama", "qwen2.5:7b")
	if !ok {
		fmt.Fprintln(os.Stderr, "model qwen2.5:7b not found")
		os.Exit(1)
	}

	agent := agentcore.NewAgent(agentcore.AgentOptions{
		InitialModel:        model,
		InitialTools:        demoTools(),
		InitialSystemPrompt: "你是一个命令行里的测试助手，回答尽量简短。",
		StreamFn: func(ctx context.Context, m llm.Model, c llm.Context, o llm.Options) (<-chan llm.StreamEvent, error) {
			o.APIKey = apiKey
			return llm.OpenAIStream(ctx, m, c, o)
		},
	})

	subscribe(agent)

	fmt.Println("pi 交互式测试工具 (输入 /help 查看命令)")
	scanner := bufio.NewScanner(os.Stdin)

	for {
		runMu.Lock()
		isRunning := running
		runMu.Unlock()

		fmt.Print(promptStr(agent, isRunning))

		if !scanner.Scan() {
			break
		}
		line := strings.TrimSpace(scanner.Text())
		if line == "" {
			continue
		}

		switch {
		case line == "/quit" || line == "/exit":
			if isRunning {
				agent.Abort()
			}
			return

		case line == "/abort":
			if !isRunning {
				fmt.Println("(没有正在运行的任务)")
				continue
			}
			agent.Abort()
			waitDone()

		case line == "/help":
			printHelp()
			continue

		case isRunning && !strings.HasPrefix(line, "/"):
			fmt.Println("(任务运行中，用 /steer 注入消息，或 /abort 中止)")
			continue

		case !isRunning && !strings.HasPrefix(line, "/"):
			startRun(func() error { return agent.PromptText(line) })
			continue
		}

		handleCommand(agent, line, isRunning)
	}
}

func promptStr(agent *agentcore.Agent, isRunning bool) string {
	state := agent.State()
	marker := ">"
	if isRunning {
		marker = "*"
	}
	return fmt.Sprintf("\n%s [%s/%s] ", marker, state.Model.Provider, state.Model.ID)
}

func handleCommand(agent *agentcore.Agent, line string, isRunning bool) {
	parts := strings.Fields(line)
	cmd := parts[0]
	arg := ""
	if len(parts) > 1 {
		arg = strings.Join(parts[1:], " ")
	}

	switch cmd {
	case "/steer":
		if !isRunning {
			fmt.Println("(当前无运行任务，steer 会在下次 continue 时注入)")
		}
		agent.Steer(userMessage(arg))
		fmt.Println("(已入队 steer)")

	case "/followup":
		agent.FollowUp(userMessage(arg))
		fmt.Println("(已入队 followup)")

	case "/continue":
		if isRunning {
			fmt.Println("(任务运行中)")
			return
		}
		startRun(func() error { return agent.Continue() })

	case "/reset":
		if err := agent.Reset(); err != nil {
			fmt.Println("[error]", err)
		} else {
			fmt.Println("(已重置)")
		}

	case "/state":
		printState(agent)

	case "/messages":
		printMessages(agent)

	case "/tools":
		printTools(agent)

	case "/model":
		if arg == "" {
			fmt.Println("用法: /model <id> 或 /model <provider/id>")
			return
		}
		m := resolveModel(arg)
		agent.State().Model = m
		fmt.Printf("(模型切换为 %s/%s)\n", m.Provider, m.ID)

	case "/thinking":
		if arg == "" {
			fmt.Println("用法: /thinking off|minimal|low|medium|high|xhigh|max")
			return
		}
		agent.State().ThinkingLevel = agentcore.ThinkingLevel(arg)
		fmt.Printf("(thinking=%s)\n", arg)

	default:
		fmt.Printf("未知命令 %s，输入 /help 查看\n", cmd)
	}
}

func startRun(fn func() error) {
	runMu.Lock()
	running = true
	runDone = make(chan struct{})
	runMu.Unlock()

	go func() {
		defer func() {
			runMu.Lock()
			running = false
			runMu.Unlock()
			close(runDone)
		}()
		if err := fn(); err != nil {
			fmt.Fprintf(os.Stderr, "\n[error] %v\n", err)
		}
	}()
}

func waitDone() {
	runMu.Lock()
	d := runDone
	runMu.Unlock()
	if d != nil {
		<-d
	}
}

func subscribe(agent *agentcore.Agent) {
	agent.Subscribe(func(ctx context.Context, e agentcore.AgentEvent) error {
		switch e.Type {
		case "message_update":
			if e.AssistantMessageEvent == nil {
				return nil
			}
			switch e.AssistantMessageEvent.Type {
			case "text_delta":
				fmt.Print(e.AssistantMessageEvent.Delta)
			case "thinking_delta":
				fmt.Fprint(os.Stderr, e.AssistantMessageEvent.Delta)
			}
		case "tool_execution_start":
			fmt.Fprintf(os.Stderr, "\n[tool:%s %v]\n", e.ToolName, e.Args)
		case "tool_execution_end":
			status := "ok"
			if e.IsError {
				status = "error"
			}
			fmt.Fprintf(os.Stderr, "[tool:%s -> %s]\n", e.ToolName, status)
		case "message_end":
			if e.Message != nil && e.Message.ErrorMessage != "" {
				fmt.Fprintf(os.Stderr, "\n[error] %s\n", e.Message.ErrorMessage)
			}
		}
		return nil
	})
}

func userMessage(text string) *agentcore.AgentMessage {
	return &agentcore.AgentMessage{
		Role:      llm.RoleUser,
		Content:   []llm.ContentBlock{{Type: "text", Text: text}},
		Timestamp: time.Now().UnixMilli(),
	}
}

func resolveModel(spec string) llm.Model {
	if i := strings.Index(spec, "/"); i >= 0 {
		if m, ok := llm.GetModel(spec[:i], spec[i+1:]); ok {
			return m
		}
	}
	for _, p := range llm.Providers() {
		if m, ok := llm.GetModel(p, spec); ok {
			return m
		}
	}
	return llm.Model{ID: spec, Name: spec, API: "openai-completions", Provider: "custom", BaseURL: "http://192.168.0.100:8080/v1", Input: []string{"text"}}
}

func demoTools() []agentcore.AgentTool {
	return []agentcore.AgentTool{
		{
			Name:        "echo",
			Description: "回显传入的文本",
			Parameters:  json.RawMessage(`{"type":"object","properties":{"text":{"type":"string"}},"required":["text"]}`),
			Execute: func(id string, params map[string]any, ctx context.Context, onUpdate func(agentcore.AgentToolResult)) (agentcore.AgentToolResult, error) {
				text, _ := params["text"].(string)
				return agentcore.AgentToolResult{Content: []llm.ContentBlock{{Type: "text", Text: text}}}, nil
			},
		},
		{
			Name:        "add",
			Description: "两个整数相加",
			Parameters:  json.RawMessage(`{"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"integer"}},"required":["a","b"]}`),
			Execute: func(id string, params map[string]any, ctx context.Context, onUpdate func(agentcore.AgentToolResult)) (agentcore.AgentToolResult, error) {
				a, _ := params["a"].(float64)
				b, _ := params["b"].(float64)
				return agentcore.AgentToolResult{Content: []llm.ContentBlock{{Type: "text", Text: fmt.Sprintf("%d", int(a+b))}}}, nil
			},
		},
		{
			Name:        "time",
			Description: "返回当前时间",
			Parameters:  json.RawMessage(`{"type":"object"}`),
			Execute: func(id string, params map[string]any, ctx context.Context, onUpdate func(agentcore.AgentToolResult)) (agentcore.AgentToolResult, error) {
				return agentcore.AgentToolResult{Content: []llm.ContentBlock{{Type: "text", Text: time.Now().Format(time.RFC3339)}}}, nil
			},
		},
		{
			Name:        "bash",
			Description: "执行一条 shell 命令并返回输出",
			Parameters:  json.RawMessage(`{"type":"object","properties":{"command":{"type":"string"}},"required":["command"]}`),
			Execute: func(id string, params map[string]any, ctx context.Context, onUpdate func(agentcore.AgentToolResult)) (agentcore.AgentToolResult, error) {
				cmd, _ := params["command"].(string)
				execCtx, cancel := context.WithTimeout(ctx, 15*time.Second)
				defer cancel()
				out, err := exec.CommandContext(execCtx, "sh", "-c", cmd).CombinedOutput()
				text := string(out)
				if err != nil {
					if ee, ok := err.(*exec.ExitError); ok {
						text += fmt.Sprintf("\n[exit %d]", ee.ExitCode())
					} else {
						text += "\n[error: " + err.Error() + "]"
					}
				}
				return agentcore.AgentToolResult{Content: []llm.ContentBlock{{Type: "text", Text: text}}}, nil
			},
		},
	}
}

func printHelp() {
	fmt.Println(strings.Join([]string{
		"",
		"命令:",
		"  <文本>            发起一次提问（流式输出）",
		"  /steer <文本>     注入 steering 消息（运行中插话）",
		"  /followup <文本>  注入 follow-up 消息（结束后追问）",
		"  /continue         继续当前对话",
		"  /abort            中止当前任务",
		"  /reset            清空对话与队列",
		"  /state            查看状态",
		"  /messages         查看消息记录",
		"  /tools            查看工具列表",
		"  /model <id>       切换模型（如 deepseek/deepseek-v4-pro）",
		"  /thinking <level> 设置 thinking 档位",
		"  /help             显示本帮助",
		"  /quit             退出",
		"",
		"试试: 用 add 工具算 1+2；用 bash 执行 ls；运行中敲 /steer；长任务敲 /abort",
		"",
	}, "\n"))
}

func printState(agent *agentcore.Agent) {
	s := agent.State()
	fmt.Println("  model:", s.Model.Provider+"/"+s.Model.ID)
	fmt.Println("  thinking:", s.ThinkingLevel)
	fmt.Println("  streaming:", s.IsStreaming)
	fmt.Println("  messages:", len(s.Messages))
	fmt.Println("  pending tools:", len(s.PendingToolCalls))
	if s.ErrorMessage != "" {
		fmt.Println("  error:", s.ErrorMessage)
	}
}

func printMessages(agent *agentcore.Agent) {
	s := agent.State()
	for i, m := range s.Messages {
		fmt.Printf("  [%d] %s", i, m.Role)
		switch m.Role {
		case llm.RoleToolResult:
			fmt.Printf(" %s", m.ToolName)
		case llm.RoleAssistant:
			fmt.Printf(" %s", m.StopReason)
		}
		fmt.Println()
	}
}

func printTools(agent *agentcore.Agent) {
	for _, t := range agent.State().Tools {
		fmt.Printf("  %s: %s\n", t.Name, t.Description)
	}
}
