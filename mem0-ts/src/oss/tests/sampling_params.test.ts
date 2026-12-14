/// <reference types="jest" />
/**
 * Sampling-params helpers — unit tests (#8089).
 *
 * Ports of mem0/llms/base.py's reasoning-model classification and the shared
 * 0.1 / 0.1 / 2000 sampling defaults. These are the single source of truth for
 * every TS provider, so they are tested here in isolation; the provider test
 * files assert that each provider actually threads these values into its
 * request body.
 */

import {
  isReasoningModel,
  usesMaxCompletionTokens,
  resolveSampling,
  buildCommonParams,
  buildSupportedParams,
} from "../src/utils/sampling_params";

describe("isReasoningModel", () => {
  it.each(["o1", "o3", "gpt-5", "gpt-5o", "gpt-6"])(
    "treats the exact reasoning name %s as a reasoning model",
    (model) => {
      expect(isReasoningModel(model)).toBe(true);
    },
  );

  it.each([
    "o1-2024-12-17",
    "o3-mini",
    "gpt-5-mini",
    "gpt-6-terra",
    "gpt-6.1-x",
  ])("treats the reasoning prefix %s as a reasoning model", (model) => {
    expect(isReasoningModel(model)).toBe(true);
  });

  it.each([
    "gpt-4o",
    "gpt-4.1",
    "gpt-3.5-turbo",
    "gpt-5.4-mini", // dotted gpt-5.* is NOT reasoning (only gpt-5-* is)
    "gpt-5.5",
    "deepseek-reasoner",
    "llama3-70b-8192",
  ])("treats the non-reasoning name %s as a normal model", (model) => {
    expect(isReasoningModel(model)).toBe(false);
  });

  it("strips a provider/ prefix before classifying", () => {
    expect(isReasoningModel("openai/o3-mini")).toBe(true);
    expect(isReasoningModel("openrouter/gpt-4o")).toBe(false);
  });

  it("lets an explicit override win over the name heuristic", () => {
    expect(isReasoningModel("gpt-4o", true)).toBe(true); // force on
    expect(isReasoningModel("o3-mini", false)).toBe(false); // force off
    expect(isReasoningModel("o3-mini", null)).toBe(true); // null -> heuristic
    expect(isReasoningModel("gpt-4o", null)).toBe(false); // null -> heuristic
    expect(isReasoningModel("gpt-4o", undefined)).toBe(false); // undefined -> heuristic
  });

  it("classifies a non-string model as non-reasoning", () => {
    expect(isReasoningModel({} as unknown as string)).toBe(false);
  });
});

describe("usesMaxCompletionTokens", () => {
  it.each([
    "gpt-5",
    "gpt-5-mini",
    "gpt-6",
    "gpt-5.4-mini",
    "openai/gpt-5.4-nano",
  ])("returns true for the gpt-5*/gpt-6* family member %s", (model) => {
    expect(usesMaxCompletionTokens(model)).toBe(true);
  });

  it.each(["gpt-4o", "o3-mini", "deepseek-chat"])(
    "returns false for %s",
    (model) => {
      expect(usesMaxCompletionTokens(model)).toBe(false);
    },
  );
});

describe("resolveSampling", () => {
  it("applies the 0.1 / 0.1 / 2000 defaults when nothing is configured", () => {
    expect(resolveSampling({})).toEqual({
      temperature: 0.1,
      topP: 0.1,
      maxTokens: 2000,
    });
  });

  it("forwards explicit values unchanged", () => {
    expect(
      resolveSampling({ temperature: 0.7, topP: 0.9, maxTokens: 500 }),
    ).toEqual({ temperature: 0.7, topP: 0.9, maxTokens: 500 });
  });

  it("preserves an explicit 0 (uses ?? not ||)", () => {
    expect(resolveSampling({ temperature: 0, topP: 0, maxTokens: 0 })).toEqual({
      temperature: 0,
      topP: 0,
      maxTokens: 0,
    });
  });
});

describe("buildCommonParams", () => {
  it("emits temperature + top_p + max_tokens for a normal model", () => {
    expect(buildCommonParams({}, "gpt-4o")).toEqual({
      temperature: 0.1,
      top_p: 0.1,
      max_tokens: 2000,
    });
  });

  it("emits max_completion_tokens (not max_tokens) for gpt-5*", () => {
    expect(buildCommonParams({}, "gpt-5-mini")).toEqual({
      temperature: 0.1,
      top_p: 0.1,
      max_completion_tokens: 2000,
    });
  });

  it("uses max_completion_tokens for dotted gpt-5.4-mini and forwards explicit values", () => {
    expect(
      buildCommonParams(
        { temperature: 0.5, topP: 0.8, maxTokens: 123 },
        "gpt-5.4-mini",
      ),
    ).toEqual({ temperature: 0.5, top_p: 0.8, max_completion_tokens: 123 });
  });

  it("preserves an explicit temperature of 0", () => {
    expect(buildCommonParams({ temperature: 0 }, "llama3-70b-8192")).toEqual({
      temperature: 0,
      top_p: 0.1,
      max_tokens: 2000,
    });
  });
});

describe("buildSupportedParams", () => {
  it("returns {} for a reasoning model with no reasoning effort", () => {
    expect(buildSupportedParams({}, "gpt-5-mini")).toEqual({});
  });

  it("returns { reasoning_effort } for a reasoning model when configured", () => {
    expect(
      buildSupportedParams({ reasoningEffort: "high" }, "o3-mini"),
    ).toEqual({ reasoning_effort: "high" });
  });

  it("returns the common params for a non-reasoning model", () => {
    expect(buildSupportedParams({}, "gpt-4o")).toEqual({
      temperature: 0.1,
      top_p: 0.1,
      max_tokens: 2000,
    });
  });

  it("honours an isReasoningModel:true override on a normal model (-> {})", () => {
    expect(buildSupportedParams({ isReasoningModel: true }, "gpt-4o")).toEqual(
      {},
    );
  });

  it("honours an isReasoningModel:false override on a gpt-5 model (-> common params)", () => {
    expect(
      buildSupportedParams({ isReasoningModel: false }, "gpt-5-mini"),
    ).toEqual({
      temperature: 0.1,
      top_p: 0.1,
      max_completion_tokens: 2000,
    });
  });
});
