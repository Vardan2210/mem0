/// <reference types="jest" />
/**
 * LLM reranker — sampling-params regression (#8089).
 *
 * RerankerFactory.buildLLMRerankerLLM builds an OpenAILLM with the default
 * model gpt-5-mini and temperature 0.0. Because gpt-5-mini is a reasoning model,
 * _get_supported_params suppresses ALL sampling params — so even the explicit
 * temperature: 0.0 the reranker sets must NOT reach the request body.
 */

const mockCreate = jest.fn();

jest.mock("openai", () => {
  return jest.fn().mockImplementation(() => ({
    chat: { completions: { create: mockCreate } },
  }));
});

import { RerankerFactory } from "../src/utils/factory";

describe("LLM reranker sampling params (#8089)", () => {
  beforeEach(() => {
    mockCreate.mockClear();
    mockCreate.mockResolvedValue({
      choices: [{ message: { content: "0.5", role: "assistant" } }],
    });
  });

  it("sends NO sampling params for the default reranker LLM (reasoning gpt-5-mini)", async () => {
    const reranker = RerankerFactory.create("llm_reranker", {
      apiKey: "test-key",
    });

    await reranker.rerank("q", ["Paris is the capital of France."]);

    expect(mockCreate).toHaveBeenCalledTimes(1);
    const body = mockCreate.mock.calls[0][0];
    expect(body).not.toHaveProperty("temperature");
    expect(body).not.toHaveProperty("top_p");
    expect(body).not.toHaveProperty("max_tokens");
    expect(body).not.toHaveProperty("max_completion_tokens");
  });
});
