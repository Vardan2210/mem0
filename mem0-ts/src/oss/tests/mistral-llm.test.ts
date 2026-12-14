/// <reference types="jest" />
/**
 * Mistral LLM — unit tests (mocked @mistralai/mistralai, loaded via loadPeer).
 *
 * #8089: the shared sampling params are remapped onto the Mistral SDK's
 * camelCase top-level fields ({ temperature, topP, maxTokens }). Mistral models
 * are non-reasoning, so the 0.1 / 0.1 / 2000 defaults always apply.
 */

const mockComplete = jest.fn();

jest.mock("@mistralai/mistralai", () => ({
  Mistral: jest.fn().mockImplementation(() => ({
    chat: { complete: mockComplete },
  })),
}));

import { MistralLLM } from "../src/llms/mistral";

describe("MistralLLM (unit)", () => {
  beforeEach(() => {
    mockComplete.mockClear();
    mockComplete.mockResolvedValue({
      choices: [{ message: { content: "ok", role: "assistant" } }],
    });
  });

  it("throws when no API key is provided", () => {
    expect(() => new MistralLLM({})).toThrow("Mistral API key is required");
  });

  it("sends top-level temperature / topP / maxTokens with the defaults", async () => {
    const llm = new MistralLLM({ apiKey: "test-key" });
    await llm.generateChat([{ role: "user", content: "Hi" }]);

    expect(mockComplete.mock.calls[0][0]).toMatchObject({
      temperature: 0.1,
      topP: 0.1,
      maxTokens: 2000,
    });
  });

  it("forwards explicit sampling values (and preserves an explicit 0)", async () => {
    const llm = new MistralLLM({
      apiKey: "test-key",
      temperature: 0,
      topP: 0.6,
      maxTokens: 777,
    });
    await llm.generateResponse([{ role: "user", content: "Hi" }]);

    expect(mockComplete.mock.calls[0][0]).toMatchObject({
      temperature: 0,
      topP: 0.6,
      maxTokens: 777,
    });
  });
});
