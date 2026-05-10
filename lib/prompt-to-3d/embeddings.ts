import { Mistral } from "@mistralai/mistralai";

import { mulberry32 } from "./math";
import type { MistralEmbeddingOutcome } from "./types";

/** Matches current Mistral embedding endpoint defaults (1024-D). */
export const MISTRAL_EMBED_DIM = 1024;
const MISTRAL_EMBED_MODEL = "mistral-embed";

function deterministicMockEmbedding(prompt: string, dimension: number): number[] {
  const rnd = mulberry32(
    [...prompt].reduce((a, c) => Math.imul(a ^ c.charCodeAt(0), 16777619), 0) >>> 0,
  );
  const vec: number[] = [];
  for (let i = 0; i < dimension; i++) vec.push(Math.tanh(rnd() * 2 - 1));
  const norm = Math.sqrt(vec.reduce((s, v) => s + v * v, 0)) || 1;
  return vec.map((v) => v / norm);
}

/**
 * Text embeddings via Mistral AI (`mistral-embed`). Falls back to a deterministic mock vector
 * when `MISTRAL_API_KEY` is absent or the API fails (demo / offline dev).
 */
export async function embedPromptWithMistral(
  prompt: string,
): Promise<MistralEmbeddingOutcome> {
  const apiKey = process.env.MISTRAL_API_KEY?.trim();
  if (!apiKey) {
    return {
      vector: deterministicMockEmbedding(prompt, MISTRAL_EMBED_DIM),
      source: "mock",
    };
  }

  try {
    const mistral = new Mistral({ apiKey });
    const response = await mistral.embeddings.create({
      model: MISTRAL_EMBED_MODEL,
      inputs: prompt,
    });
    const embedding = response.data?.[0]?.embedding;
    if (!embedding?.length) {
      console.warn(
        "[prompt-to-3d] Mistral embeddings returned empty data; using mock vector.",
      );
      return {
        vector: deterministicMockEmbedding(prompt, MISTRAL_EMBED_DIM),
        source: "mock",
      };
    }
    return { vector: embedding, source: "mistral" };
  } catch (err) {
    console.warn(
      "[prompt-to-3d] Mistral embeddings failed; using mock vector.",
      err,
    );
    return {
      vector: deterministicMockEmbedding(prompt, MISTRAL_EMBED_DIM),
      source: "mock",
    };
  }
}
