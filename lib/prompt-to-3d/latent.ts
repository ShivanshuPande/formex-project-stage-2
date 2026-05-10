import { mulberry32 } from "./math";

const DEFAULT_LATENT_DIM = 256;

/**
 * Compresses a CLIP-style embedding into a lower-dimensional latent used by the 3D prior.
 * This is a deterministic, differentiable-style map for demonstration (not a trained VAE).
 */
export function embeddingToLatent(
  embedding: readonly number[],
  latentDim = DEFAULT_LATENT_DIM,
): Float32Array {
  const rnd = mulberry32(embedding.length ^ (embedding[0]! * 1e6));
  const latent = new Float32Array(latentDim);

  for (let k = 0; k < latentDim; k++) {
    let acc = 0;
    for (let j = 0; j < embedding.length; j++) {
      const phase = (k + 1) * 0.913 + (j + 1) * 0.271;
      acc += embedding[j]! * Math.sin(phase + rnd() * 0.01);
    }
    latent[k] = Math.tanh(acc / Math.sqrt(embedding.length));
  }

  return latent;
}
