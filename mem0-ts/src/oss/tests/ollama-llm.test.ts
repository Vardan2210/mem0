/// <reference types="jest" />
/**
 * Ollama LLM — unit tests (mocked ollama, loaded via loadPeer).
 *
 * #8089: the shared sampling params are remapped onto Ollama's `options`
 * ({ temperature, top_p, num_predict }). Ollama models are non-reasoning, so the
 * 0.1 / 0.1 / 2000 defaults always apply.
 */

const mockChat = jest.fn();
const mockList = jest.fn();
const mockPull = jest.fn();

jest.mock("ollama", () => ({
  Ollama: jest.fn().mockImplementation(() => ({
    chat: mockChat,
    list: mockList,
    pull: mockPull,
  })),
}));

import { OllamaLLM } from "../src/llms/ollama";

describe("OllamaLLM (unit)", () => {
  beforeEach(() => {
    mockChat.mockClear();
    mockList.mockClear();
    mockPull.mockClear();
    // ensureModelExists() lists local models; report the default model present
    // so it never tries to pull.
    mockList.mockResolvedValue({ models: [{ name: "llama3.1:8b" }] });
    mockChat.mockResolvedValue({
      message: { content: "ok", role: "assistant" },
    });
  });

  it("sends options { temperature, top_p, num_predict } with the defaults", async () => {
    const llm = new OllamaLLM({ baseURL: "http://localhost:11434" });
    await llm.generateChat([{ role: "user", content: "Hi" }]);

    const body = mockChat.mock.calls[0][0];
    expect(body.options).toMatchObject({
      temperature: 0.1,
      top_p: 0.1,
      num_predict: 2000,
    });
  });

  it("forwards explicit sampling values (and preserves an explicit 0)", async () => {
    const llm = new OllamaLLM({
      baseURL: "http://localhost:11434",
      temperature: 0,
      topP: 0.7,
      maxTokens: 321,
    });
    await llm.generateResponse([{ role: "user", content: "Hi" }]);

    const body = mockChat.mock.calls[0][0];
    expect(body.options).toMatchObject({
      temperature: 0,
      top_p: 0.7,
      num_predict: 321,
    });
  });
});
