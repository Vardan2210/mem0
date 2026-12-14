import { LLMConfig } from "../types";

// Reasoning-model classification tables (single source of truth).
const REASONING_MODELS_EXACT: readonly string[] = [
  "o1",
  "o1-preview",
  "o3-mini",
  "o3",
  "gpt-5",
  "gpt-5o",
  "gpt-5o-mini",
  "gpt-5o-micro",
  "gpt-6",
];
// "gpt-5-" is reasoning, but dotted "gpt-5." (e.g. gpt-5.4-mini) is NOT.
const REASONING_MODEL_PREFIXES: readonly string[] = [
  "o1-",
  "o1.",
  "o3-",
  "o3.",
  "gpt-5-",
  "gpt-6-",
  "gpt-6.",
];
// Whole gpt-5 / gpt-6 family uses max_completion_tokens (incl. dotted gpt-5.4-mini).
const MAX_COMPLETION_TOKEN_PREFIXES: readonly string[] = ["gpt-5", "gpt-6"];

// Lowercase and strip any `provider/` prefix; a non-string model (langchain passes an object) -> "".
function baseModelName(model: string): string {
  if (typeof model !== "string") return "";
  return model.toLowerCase().split("/").pop() ?? "";
}

// An explicit `isReasoningModel` override wins over the name-based heuristic below.
export function isReasoningModel(
  model: string,
  override?: boolean | null,
): boolean {
  if (override !== undefined && override !== null) return override;
  const base = baseModelName(model);
  return (
    REASONING_MODELS_EXACT.includes(base) ||
    REASONING_MODEL_PREFIXES.some((prefix) => base.startsWith(prefix))
  );
}

export function usesMaxCompletionTokens(model: string): boolean {
  const base = baseModelName(model);
  return MAX_COMPLETION_TOKEN_PREFIXES.some((prefix) =>
    base.startsWith(prefix),
  );
}

// Single home of the 0.1 / 0.1 / 2000 defaults; `??` preserves an explicit 0.
export function resolveSampling(config: LLMConfig): {
  temperature: number;
  topP: number;
  maxTokens: number;
} {
  return {
    temperature: config.temperature ?? 0.1,
    topP: config.topP ?? 0.1,
    maxTokens: config.maxTokens ?? 2000,
  };
}

// Always sends temperature + top_p + (max_tokens or max_completion_tokens).
export function buildCommonParams(
  config: LLMConfig,
  model: string,
): Record<string, any> {
  const { temperature, topP, maxTokens } = resolveSampling(config);
  const params: Record<string, any> = { temperature, top_p: topP };
  if (usesMaxCompletionTokens(model)) params.max_completion_tokens = maxTokens;
  else params.max_tokens = maxTokens;
  return params;
}

// Reasoning models get no sampling params (only reasoning_effort if set); others get the common params.
export function buildSupportedParams(
  config: LLMConfig,
  model: string,
): Record<string, any> {
  if (isReasoningModel(model, config.isReasoningModel)) {
    return config.reasoningEffort
      ? { reasoning_effort: config.reasoningEffort }
      : {};
  }
  return buildCommonParams(config, model);
}
