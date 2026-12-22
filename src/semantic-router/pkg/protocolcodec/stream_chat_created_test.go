package protocolcodec

import (
	"bytes"
	"context"
	"encoding/json"
	"testing"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

func TestChatBufferedReplyCarriesCreatedFromMessagesAndResponses(t *testing.T) {
	before := time.Now().Unix()
	engine := NewBuiltinEngine()
	cases := []struct {
		name        string
		source      llmprotocol.WireFormat
		body        string
		wantCreated int64
	}{
		{
			name:   "messages",
			source: llmprotocol.AnthropicMessagesV1,
			body:   `{"id":"msg_1","type":"message","role":"assistant","model":"m","content":[{"type":"text","text":"hi"}],"stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1}}`,
		},
		{
			name:        "responses",
			source:      llmprotocol.OpenAIResponsesV1,
			body:        `{"id":"resp_1","object":"response","created_at":1700000000,"model":"m","status":"completed","output":[{"type":"message","id":"item_1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"hi"}]}],"usage":{"input_tokens":1,"output_tokens":1,"total_tokens":2}}`,
			wantCreated: 1700000000,
		},
		{
			name:        "chat",
			source:      llmprotocol.OpenAIChatV1,
			body:        `{"id":"chatcmpl-1","object":"chat.completion","created":1700000001,"model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"hi"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}`,
			wantCreated: 1700000001,
		},
	}
	for _, test := range cases {
		t.Run(test.name, func(t *testing.T) {
			result, err := engine.TranslateResponse(test.source, llmprotocol.OpenAIChatV1, []byte(test.body), nil)
			if err != nil {
				t.Fatal(err)
			}
			var reply struct {
				Created int64 `json:"created"`
			}
			if err := json.Unmarshal(result.Body, &reply); err != nil {
				t.Fatalf("reply is not JSON: %v\n%s", err, result.Body)
			}
			if reply.Created <= 0 {
				t.Fatalf("created = %d, want a non-zero timestamp:\n%s", reply.Created, result.Body)
			}
			if test.wantCreated > 0 && reply.Created != test.wantCreated {
				t.Fatalf("created = %d, want backend time %d:\n%s", reply.Created, test.wantCreated, result.Body)
			}
			if test.wantCreated == 0 && reply.Created < before {
				t.Fatalf("created = %d, want the Router time at or after %d:\n%s", reply.Created, before, result.Body)
			}
		})
	}
}

func TestChatStreamChunksCarryCreatedFromMessagesAndResponses(t *testing.T) {
	includeUsage := true
	before := time.Now().Unix()
	cases := []struct {
		name        string
		source      llmprotocol.WireFormat
		stream      string
		wantCreated int64
	}{
		{
			name:   "messages text",
			source: llmprotocol.AnthropicMessagesV1,
			stream: messagesTextStream(),
		},
		{
			name:        "responses text",
			source:      llmprotocol.OpenAIResponsesV1,
			stream:      responsesTextStream(1700000000),
			wantCreated: 1700000000,
		},
		{
			name:        "chat text",
			source:      llmprotocol.OpenAIChatV1,
			stream:      chatTextStream(1700000001),
			wantCreated: 1700000001,
		},
	}
	for _, test := range cases {
		t.Run(test.name, func(t *testing.T) {
			frames := translateToChatStream(t, test.source, test.stream, includeUsage)
			assertChatChunksCreated(t, frames, test.wantCreated, before)
		})
	}
}

func TestChatStreamToolCallFinishAndUsageChunksCarryCreated(t *testing.T) {
	includeUsage := true
	before := time.Now().Unix()

	t.Run("messages tool call", func(t *testing.T) {
		frames := translateToChatStream(t, llmprotocol.AnthropicMessagesV1, messagesToolStream(true), includeUsage)
		assertChatChunksCreated(t, frames, 0, before)
		assertChatStreamHasChunkKinds(t, frames, true, true, true)
	})
	t.Run("messages tool call without argument deltas", func(t *testing.T) {
		frames := translateToChatStream(t, llmprotocol.AnthropicMessagesV1, messagesToolStream(false), includeUsage)
		assertChatChunksCreated(t, frames, 0, before)
		assertChatStreamHasChunkKinds(t, frames, true, true, true)
	})
	t.Run("responses tool call", func(t *testing.T) {
		frames := translateToChatStream(t, llmprotocol.OpenAIResponsesV1, responsesToolStream(1700000100), includeUsage)
		assertChatChunksCreated(t, frames, 1700000100, before)
		assertChatStreamHasChunkKinds(t, frames, true, true, true)
	})
}

func translateToChatStream(t *testing.T, source llmprotocol.WireFormat, payload string, includeUsage bool) [][]byte {
	t.Helper()
	stream, err := NewBuiltinEngine().NewStream(source, llmprotocol.OpenAIChatV1, llmprotocol.StreamContext{
		Context: context.Background(), PublicModel: "m",
		Options: llmprotocol.StreamOptions{IncludeUsage: &includeUsage},
	})
	if err != nil {
		t.Fatal(err)
	}
	frames, _, _, err := stream.Push([]byte(payload))
	if err != nil {
		t.Fatal(err)
	}
	final, _, _, err := stream.Finalize(nil)
	if err != nil {
		t.Fatal(err)
	}
	return append(frames, final...)
}

func assertChatChunksCreated(t *testing.T, frames [][]byte, wantCreated, before int64) {
	t.Helper()
	var created int64
	chunks := 0
	for _, frame := range frames {
		for _, line := range bytes.Split(frame, []byte("\n")) {
			data, found := bytes.CutPrefix(bytes.TrimSpace(line), []byte("data: "))
			if !found || bytes.Equal(data, []byte("[DONE]")) {
				continue
			}
			var chunk struct {
				Object  string `json:"object"`
				Created int64  `json:"created"`
			}
			if err := json.Unmarshal(data, &chunk); err != nil {
				t.Fatalf("chunk is not JSON: %v\n%s", err, data)
			}
			if chunk.Object != "chat.completion.chunk" {
				continue
			}
			chunks++
			if chunk.Created <= 0 {
				t.Fatalf("chunk created = %d, want a non-zero timestamp:\n%s", chunk.Created, data)
			}
			if wantCreated > 0 && chunk.Created != wantCreated {
				t.Fatalf("chunk created = %d, want backend time %d:\n%s", chunk.Created, wantCreated, data)
			}
			if wantCreated == 0 && chunk.Created < before {
				t.Fatalf("chunk created = %d, want the Router time at or after %d:\n%s", chunk.Created, before, data)
			}
			if created == 0 {
				created = chunk.Created
			} else if chunk.Created != created {
				t.Fatalf("chunk created = %d, want the stream's created %d:\n%s", chunk.Created, created, data)
			}
		}
	}
	if chunks == 0 {
		t.Fatalf("stream emitted no chat.completion.chunk frames:\n%s", bytes.Join(frames, nil))
	}
}

func assertChatStreamHasChunkKinds(t *testing.T, frames [][]byte, tool, finish, usage bool) {
	t.Helper()
	var sawTool, sawFinish, sawUsage bool
	for _, frame := range frames {
		for _, line := range bytes.Split(frame, []byte("\n")) {
			data, found := bytes.CutPrefix(bytes.TrimSpace(line), []byte("data: "))
			if !found || bytes.Equal(data, []byte("[DONE]")) {
				continue
			}
			var chunk struct {
				Choices []struct {
					Delta struct {
						ToolCalls []json.RawMessage `json:"tool_calls"`
					} `json:"delta"`
					FinishReason *string `json:"finish_reason"`
				} `json:"choices"`
				Usage json.RawMessage `json:"usage"`
			}
			if err := json.Unmarshal(data, &chunk); err != nil {
				t.Fatalf("chunk is not JSON: %v\n%s", err, data)
			}
			if len(chunk.Choices) == 0 && len(chunk.Usage) > 0 && string(chunk.Usage) != "null" {
				sawUsage = true
			}
			for _, choice := range chunk.Choices {
				if len(choice.Delta.ToolCalls) > 0 {
					sawTool = true
				}
				if choice.FinishReason != nil {
					sawFinish = true
				}
			}
		}
	}
	if tool && !sawTool {
		t.Fatalf("stream emitted no tool call chunk:\n%s", bytes.Join(frames, nil))
	}
	if finish && !sawFinish {
		t.Fatalf("stream emitted no finish chunk:\n%s", bytes.Join(frames, nil))
	}
	if usage && !sawUsage {
		t.Fatalf("stream emitted no usage chunk:\n%s", bytes.Join(frames, nil))
	}
}

func messagesTextStream() string {
	return "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"m\",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{\"input_tokens\":1,\"output_tokens\":0}}}\n\n" +
		"event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n" +
		"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hi\"}}\n\n" +
		"event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n" +
		"event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\",\"stop_sequence\":null},\"usage\":{\"output_tokens\":1}}\n\n" +
		"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"
}

func messagesToolStream(withArgumentDeltas bool) string {
	stream := "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_tool\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"m\",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{\"input_tokens\":4,\"output_tokens\":0}}}\n\n" +
		"event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"call_1\",\"name\":\"lookup\",\"input\":{}}}\n\n"
	if withArgumentDeltas {
		stream += "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"city\\\":\\\"Paris\\\"}\"}}\n\n"
	}
	return stream +
		"event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n" +
		"event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\",\"stop_sequence\":null},\"usage\":{\"output_tokens\":3}}\n\n" +
		"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"
}

func responsesTextStream(createdAt int64) string {
	return "event: response.created\ndata: {\"type\":\"response.created\",\"sequence_number\":0,\"response\":{\"id\":\"resp_1\",\"object\":\"response\",\"created_at\":" + jsonNumber(createdAt) + ",\"model\":\"m\",\"status\":\"in_progress\",\"output\":[]}}\n\n" +
		"event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"sequence_number\":1,\"output_index\":0,\"item\":{\"type\":\"message\",\"id\":\"item_1\",\"role\":\"assistant\",\"status\":\"in_progress\",\"content\":[]}}\n\n" +
		"event: response.content_part.added\ndata: {\"type\":\"response.content_part.added\",\"sequence_number\":2,\"output_index\":0,\"item_id\":\"item_1\",\"content_index\":0,\"part\":{\"type\":\"output_text\",\"text\":\"\",\"annotations\":[]}}\n\n" +
		"event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"sequence_number\":3,\"output_index\":0,\"item_id\":\"item_1\",\"content_index\":0,\"delta\":\"hi\"}\n\n" +
		"event: response.output_text.done\ndata: {\"type\":\"response.output_text.done\",\"sequence_number\":4,\"output_index\":0,\"item_id\":\"item_1\",\"content_index\":0,\"text\":\"hi\"}\n\n" +
		"event: response.content_part.done\ndata: {\"type\":\"response.content_part.done\",\"sequence_number\":5,\"output_index\":0,\"item_id\":\"item_1\",\"content_index\":0,\"part\":{\"type\":\"output_text\",\"text\":\"hi\",\"annotations\":[]}}\n\n" +
		"event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"sequence_number\":6,\"output_index\":0,\"item\":{\"type\":\"message\",\"id\":\"item_1\",\"role\":\"assistant\",\"status\":\"completed\",\"content\":[{\"type\":\"output_text\",\"text\":\"hi\",\"annotations\":[]}]}}\n\n" +
		"event: response.completed\ndata: {\"type\":\"response.completed\",\"sequence_number\":7,\"response\":{\"id\":\"resp_1\",\"object\":\"response\",\"created_at\":" + jsonNumber(createdAt) + ",\"model\":\"m\",\"status\":\"completed\",\"output\":[{\"type\":\"message\",\"id\":\"item_1\",\"role\":\"assistant\",\"status\":\"completed\",\"content\":[{\"type\":\"output_text\",\"text\":\"hi\",\"annotations\":[]}]}],\"usage\":{\"input_tokens\":1,\"output_tokens\":1,\"total_tokens\":2}}}\n\n"
}

func responsesToolStream(createdAt int64) string {
	return "event: response.created\ndata: {\"type\":\"response.created\",\"sequence_number\":0,\"response\":{\"id\":\"resp_tool\",\"object\":\"response\",\"created_at\":" + jsonNumber(createdAt) + ",\"model\":\"m\",\"status\":\"in_progress\",\"output\":[]}}\n\n" +
		"event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"sequence_number\":1,\"output_index\":0,\"item\":{\"type\":\"function_call\",\"id\":\"item_1\",\"call_id\":\"call_1\",\"name\":\"lookup\",\"arguments\":\"\"}}\n\n" +
		"event: response.function_call_arguments.delta\ndata: {\"type\":\"response.function_call_arguments.delta\",\"sequence_number\":2,\"output_index\":0,\"item_id\":\"item_1\",\"delta\":\"{\\\"city\\\":\\\"Paris\\\"}\"}\n\n" +
		"event: response.function_call_arguments.done\ndata: {\"type\":\"response.function_call_arguments.done\",\"sequence_number\":3,\"output_index\":0,\"item_id\":\"item_1\",\"name\":\"lookup\",\"arguments\":\"{\\\"city\\\":\\\"Paris\\\"}\"}\n\n" +
		"event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"sequence_number\":4,\"output_index\":0,\"item\":{\"type\":\"function_call\",\"id\":\"item_1\",\"call_id\":\"call_1\",\"name\":\"lookup\",\"arguments\":\"{\\\"city\\\":\\\"Paris\\\"}\",\"status\":\"completed\"}}\n\n" +
		"event: response.completed\ndata: {\"type\":\"response.completed\",\"sequence_number\":5,\"response\":{\"id\":\"resp_tool\",\"object\":\"response\",\"created_at\":" + jsonNumber(createdAt) + ",\"model\":\"m\",\"status\":\"completed\",\"output\":[{\"type\":\"function_call\",\"id\":\"item_1\",\"call_id\":\"call_1\",\"name\":\"lookup\",\"arguments\":\"{\\\"city\\\":\\\"Paris\\\"}\",\"status\":\"completed\"}],\"usage\":{\"input_tokens\":4,\"output_tokens\":3,\"total_tokens\":7}}}\n\n"
}

func chatTextStream(created int64) string {
	stamp := jsonNumber(created)
	return "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"created\":" + stamp + ",\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"hi\"},\"finish_reason\":null}]}\n\n" +
		"data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"created\":" + stamp + ",\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n" +
		"data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"created\":" + stamp + ",\"model\":\"m\",\"choices\":[],\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":1,\"total_tokens\":2}}\n\n" +
		"data: [DONE]\n\n"
}

func jsonNumber(value int64) string {
	encoded, _ := json.Marshal(value)
	return string(encoded)
}
