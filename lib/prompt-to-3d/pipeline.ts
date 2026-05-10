import { buildConditionSignal } from "./conditioning";
import { embedPromptWithMistral } from "./embeddings";
import { embeddingToLatent } from "./latent";
import { runToyConditionedDiffusion } from "./diffusion";
import type { SemanticPipelineResult } from "./types";
import { tokenizePromptFor3D } from "./tokenize";

/**
 * End-to-end “prompt → semantic features” path aligned with a text-to-3D stack:
 * tokenize → Mistral embeddings → latent → classifier-free style condition → toy diffusion sample.
 */
export async function runSemanticPipelineFor3D(
  prompt: string,
): Promise<SemanticPipelineResult> {
  const tokenization = tokenizePromptFor3D(prompt);
  const embedding = await embedPromptWithMistral(prompt);
  const latent = embeddingToLatent(embedding.vector);
  const conditionSignal = buildConditionSignal(embedding.vector, latent);
  const diffusionSample = runToyConditionedDiffusion(conditionSignal);

  return {
    tokenization,
    embedding,
    latent,
    conditionSignal,
    diffusionSample,
  };
}
