package extproc

import (
	"bytes"
	"encoding/json"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

func TestChatClientCreatedTimestampFromMessagesAndResponses(t *testing.T) {
	before := time.Now()
	router := &OpenAIRouter{}

	t.Run("buffered messages", func(t *testing.T) {
		ctx := chatClientContext(t, llmprotocol.AnthropicMessagesV1)
		body := clientResponseBody(t, router.handleNonStreamingResponseBody(extProcResponseFixture(llmprotocol.AnthropicMessagesV1), ctx, 0, false))
		created := chatCompletionCreated(t, body)
		require.GreaterOrEqual(t, created, before.Unix())
		require.LessOrEqual(t, created, time.Now().Unix())
	})
	t.Run("buffered responses", func(t *testing.T) {
		ctx := chatClientContext(t, llmprotocol.OpenAIResponsesV1)
		reply := []byte(`{"id":"response_1","object":"response","created_at":1700000000,"model":"source-model","status":"completed","output":[{"type":"message","id":"output_1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"hello"}]}],"usage":{"input_tokens":2,"output_tokens":1,"total_tokens":3}}`)
		body := clientResponseBody(t, router.handleNonStreamingResponseBody(reply, ctx, 0, false))
		require.Equal(t, int64(1700000000), chatCompletionCreated(t, body))
	})
	t.Run("streamed messages", func(t *testing.T) {
		ctx := chatClientContext(t, llmprotocol.AnthropicMessagesV1)
		ctx.SemanticRequest = &llmprotocol.Request{Stream: true, StreamOptions: llmprotocol.StreamOptions{IncludeUsage: boolPtr(true)}}
		body := clientResponseBody(t, router.handleSemanticStreamingResponseBody(extProcStreamFixture(llmprotocol.AnthropicMessagesV1), true, ctx))
		assertChatStreamCreated(t, body, 0, before)
	})
	t.Run("streamed responses", func(t *testing.T) {
		ctx := chatClientContext(t, llmprotocol.OpenAIResponsesV1)
		ctx.SemanticRequest = &llmprotocol.Request{Stream: true, StreamOptions: llmprotocol.StreamOptions{IncludeUsage: boolPtr(true)}}
		body := clientResponseBody(t, router.handleSemanticStreamingResponseBody(extProcStreamFixture(llmprotocol.OpenAIResponsesV1), true, ctx))
		assertChatStreamCreated(t, body, 100, before)
	})
}

func chatClientContext(t *testing.T, backend llmprotocol.WireFormat) *RequestContext {
	t.Helper()
	return &RequestContext{
		SourceFormat: llmprotocol.OpenAIChatV1, TargetFormat: backend,
		RequestModel: "public-model", TraceContext: t.Context(),
	}
}

func chatCompletionCreated(t *testing.T, body []byte) int64 {
	t.Helper()
	var reply struct {
		Object  string `json:"object"`
		Created int64  `json:"created"`
	}
	require.NoError(t, json.Unmarshal(body, &reply), string(body))
	require.Equal(t, "chat.completion", reply.Object, string(body))
	require.Positive(t, reply.Created, string(body))
	return reply.Created
}

func assertChatStreamCreated(t *testing.T, body []byte, wantCreated int64, before time.Time) {
	t.Helper()
	var created int64
	chunks := 0
	for _, frame := range bytes.Split(body, []byte("\n\n")) {
		_, data, found := bytes.Cut(frame, []byte("data: "))
		if !found || bytes.Equal(bytes.TrimSpace(data), []byte("[DONE]")) {
			continue
		}
		var chunk struct {
			Object  string `json:"object"`
			Created int64  `json:"created"`
		}
		require.NoError(t, json.Unmarshal(data, &chunk), string(data))
		if chunk.Object != "chat.completion.chunk" {
			continue
		}
		chunks++
		require.Positive(t, chunk.Created, string(data))
		if wantCreated > 0 {
			require.Equal(t, wantCreated, chunk.Created, string(data))
		} else {
			require.GreaterOrEqual(t, chunk.Created, before.Unix(), string(data))
			require.LessOrEqual(t, chunk.Created, time.Now().Unix(), string(data))
		}
		if created == 0 {
			created = chunk.Created
			continue
		}
		require.Equal(t, created, chunk.Created, string(data))
	}
	require.Positive(t, chunks, string(body))
}
