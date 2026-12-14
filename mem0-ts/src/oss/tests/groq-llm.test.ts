/// <reference types="jest" />
/**
 * Groq LLM — unit tests (mocked groq-sdk, loaded via loadPeer).
 *
 * #8089: Groq hardcodes common sampling params with no reasoning filter. Its
 * default model (llama3-70b-8192) is non-reasoning, so it sends
 * temperature / top_p / max_tokens.
 */

const mockCreate = jest.fn();

jest.mock("groq-sdk", () => ({
  Groq: jest.fn().mockImplementation(() => ({
    chat: { completions: { create: mockCreate } },
  })),
}));

import { GroqLLM } from "../src/llms/groq";

describe("GroqLLM (unit)", () => {
  beforeEach(() => {
    mockCreate.mockClear();
    delete process.env.GROQ_API_KEY;
    mockCreate.mockResolvedValue({
      choices: [{ message: { content: "ok", role: "assistant" } }],
    });
  });

  it("throws when no API key is provided", () => {
    expect(() => new GroqLLM({})).toThrow("Groq API key is required");
  });

  it("sends temperature / top_p / max_tokens with the default model (llama3-70b-8192)", async () => {
    const llm = new GroqLLM({ apiKey: "test-key" });
    await llm.generateResponse([{ role: "user", content: "Hi" }]);

    const body = mockCreate.mock.calls[0][0];
    expect(body).toMatchObject({
      model: "llama3-70b-8192",
      temperature: 0.1,
      top_p: 0.1,
      max_tokens: 2000,
    });
    expect(body).not.toHaveProperty("max_completion_tokens");
  });

  it("forwards explicit sampling values and preserves an explicit 0", async () => {
    const llm = new GroqLLM({
      apiKey: "test-key",
      temperature: 0,
      topP: 0.5,
      maxTokens: 256,
    });
    await llm.generateChat([{ role: "user", content: "Hi" }]);

    expect(mockCreate.mock.calls[0][0]).toMatchObject({
      temperature: 0,
      top_p: 0.5,
      max_tokens: 256,
    });
  });
});
