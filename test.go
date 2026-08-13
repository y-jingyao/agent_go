package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"time"
)

func main() {
	apiKey := "sk-qwen257binstruct1mq4kmgguf"
	url := "http://192.168.0.100:8080/v1/chat/completions"

	payload := map[string]any{
		"model": "qwen2.5:7b",
		"messages": []map[string]string{
			{"role": "user", "content": "hello"},
		},
		"temperature": 0.7,
	}

	body, err := json.Marshal(payload)
	if err != nil {
		fmt.Printf("json marshal error: %v\n", err)
		return
	}

	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewBuffer(body))
	if err != nil {
		fmt.Printf("new request error: %v\n", err)
		return
	}

	req.Header.Set("Authorization", "Bearer "+apiKey)
	req.Header.Set("Content-Type", "application/json")

	client := &http.Client{
		Timeout: 30 * time.Second,
	}

	resp, err := client.Do(req)
	if err != nil {
		fmt.Printf("http do error: %v\n", err)
		return
	}

	defer resp.Body.Close()

	limitedReader := io.LimitReader(resp.Body, 10<<20)
	data, err := io.ReadAll(limitedReader)
	if err != nil {
		fmt.Printf("read body error: %v\n", err)
		return
	}

	fmt.Printf("http status: %d\n", resp.StatusCode)
	fmt.Printf("response body:\n%s\n", string(data))
}
