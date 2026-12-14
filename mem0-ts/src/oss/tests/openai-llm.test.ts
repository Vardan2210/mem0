/// <reference types="jest" />
/**
 * OpenAI LLM — unit tests (mocked openai).
 *
 * Regression tests for #4707: timeout config was silently ignored,
 * causing add() to hang indefinitely on slow LLM responses.
 */

let capturedConstructorArgs: any;
const mockCreate = jest.fn();

jest.mock("openai", () => {
  return jest.fn().mockImplementation((args: any) => {
    capturedConstructorArgs = args;
    return {
      chat: { completions: { create: mockCreate } },
    };
  });
});

import { OpenAILLM } from "../src/llms/openai";

describe("OpenAILLM (unit)", () => {
  beforeEach(() => {
    capturedConstructorArgs = undefined;
    mockCreate.mockClear();
  });

  it("forwards timeout to the OpenAI client constructor", () => {
    new OpenAILLM({
      apiKey: "test-key",
      baseURL: "http://localhost:8080/v1",
      timeout: 5000,
    });

    expect(capturedConstructorArgs).toMatchObject({
      apiKey: "test-key",
      baseURL: "http://localhost:8080/v1",
      timeout: 5000,
    });
  });

  it("forwards timeout: 0 to the OpenAI client (explicit zero is valid)", () => {
    new OpenAILLM({
      apiKey: "test-key",
      baseURL: "http://localhost:8080/v1",
      timeout: 0,
    });

    expect(capturedConstructorArgs.timeout).toBe(0);
  });

  it("omits timeout from the OpenAI client when not configured", () => {
    new OpenAILLM({
      apiKey: "test-key",
      baseURL: "http://localhost:8080/v1",
    });

    expect(capturedConstructorArgs).toMatchObject({
      apiKey: "test-key",
      baseURL: "http://localhost:8080/v1",
    });
    expect(capturedConstructorArgs).not.toHaveProperty("timeout");
  });

  it("generateResponse() returns text content", async () => {
    mockCreate.mockResolvedValueOnce({
      choices: [
        {
          message: {
            content: '{"facts": ["hello"]}',
            role: "assistant",
            tool_calls: null,
          },
        },
      ],
    });

    const llm = new OpenAILLM({ apiKey: "test-key" });
    const result = await llm.generateResponse([
      { role: "user", content: "Hi" },
    ]);

    expect(mockCreate).toHaveBeenCalledTimes(1);
    expect(result).toBe('{"facts": ["hello"]}');
  });

  it("generateResponse() handles tool calls", async () => {
    mockCreate.mockResolvedValueOnce({
      choices: [
        {
          message: {
            content: "",
            role: "assistant",
            tool_calls: [
              {
                function: {
                  name: "get_weather",
                  arguments: '{"city": "London"}',
                },
              },
            ],
          },
        },
      ],
    });

    const llm = new OpenAILLM({ apiKey: "test-key" });
    const result = await llm.generateResponse(
      [{ role: "user", content: "What is the weather?" }],
      undefined,
      [{ type: "function", function: { name: "get_weather" } }],
    );

    expect(result).toEqual({
      content: "",
      role: "assistant",
      toolCalls: [{ name: "get_weather", arguments: '{"city": "London"}' }],
    });
  });

  it("generateChat() returns LLMResponse shape", async () => {
    mockCreate.mockResolvedValueOnce({
      choices: [
        {
          message: { content: "I can help.", role: "assistant" },
        },
      ],
    });

    const llm = new OpenAILLM({ apiKey: "test-key" });
    const result = await llm.generateChat([
      { role: "user", content: "Help me" },
    ]);

    expect(result).toEqual({
      content: "I can help.",
      role: "assistant",
    });
  });

  // Sampling params in the request body (#8089). OpenAILLM follows
  // _get_supported_params: the default model (gpt-5-mini) is a reasoning model,
  // so it sends no sampling params at all.
  describe("sampling params (#8089)", () => {
    const okResponse = {
      choices: [{ message: { content: "ok", role: "assistant" } }],
    };

    it("sends NO sampling params for the default reasoning model (gpt-5-mini)", async () => {
      mockCreate.mockResolvedValueOnce(okResponse);

      const llm = new OpenAILLM({ apiKey: "test-key" });
      await llm.generateResponse([{ role: "user", content: "Hi" }]);

      const body = mockCreate.mock.calls[0][0];
      expect(body).not.toHaveProperty("temperature");
      expect(body).not.toHaveProperty("top_p");
      expect(body).not.toHaveProperty("max_tokens");
      expect(body).not.toHaveProperty("max_completion_tokens");
    });

    it("forwards temperature / top_p / max_tokens for a non-reasoning model (gpt-4o)", async () => {
      mockCreate.mockResolvedValueOnce(okResponse);

      const llm = new OpenAILLM({
        apiKey: "test-key",
        model: "gpt-4o",
        temperature: 0.7,
        topP: 0.9,
        maxTokens: 512,
      });
      await llm.generateResponse([{ role: "user", content: "Hi" }]);

      expect(mockCreate.mock.calls[0][0]).toMatchObject({
        temperature: 0.7,
        top_p: 0.9,
        max_tokens: 512,
      });
      expect(mockCreate.mock.calls[0][0]).not.toHaveProperty(
        "max_completion_tokens",
      );
    });

    it("uses max_completion_tokens (not max_tokens) for a dotted gpt-5.4-mini", async () => {
      mockCreate.mockResolvedValueOnce(okResponse);

      const llm = new OpenAILLM({ apiKey: "test-key", model: "gpt-5.4-mini" });
      await llm.generateResponse([{ role: "user", content: "Hi" }]);

      const body = mockCreate.mock.calls[0][0];
      expect(body).toMatchObject({
        temperature: 0.1,
        top_p: 0.1,
        max_completion_tokens: 2000,
      });
      expect(body).not.toHaveProperty("max_tokens");
    });

    it("sends reasoning_effort and no temperature for o3-mini with reasoningEffort", async () => {
      mockCreate.mockResolvedValueOnce(okResponse);

      const llm = new OpenAILLM({
        apiKey: "test-key",
        model: "o3-mini",
        reasoningEffort: "high",
      });
      await llm.generateResponse([{ role: "user", content: "Hi" }]);

      const body = mockCreate.mock.calls[0][0];
      expect(body).toMatchObject({ reasoning_effort: "high" });
      expect(body).not.toHaveProperty("temperature");
      expect(body).not.toHaveProperty("top_p");
      expect(body).not.toHaveProperty("max_tokens");
      expect(body).not.toHaveProperty("max_completion_tokens");
    });

    it("sends no sampling params when isReasoningModel:true overrides a normal model (gpt-4o)", async () => {
      mockCreate.mockResolvedValueOnce(okResponse);

      const llm = new OpenAILLM({
        apiKey: "test-key",
        model: "gpt-4o",
        isReasoningModel: true,
      });
      await llm.generateResponse([{ role: "user", content: "Hi" }]);

      const body = mockCreate.mock.calls[0][0];
      expect(body).not.toHaveProperty("temperature");
      expect(body).not.toHaveProperty("top_p");
      expect(body).not.toHaveProperty("max_tokens");
      expect(body).not.toHaveProperty("max_completion_tokens");
      expect(body).not.toHaveProperty("reasoning_effort");
    });
  });
});
