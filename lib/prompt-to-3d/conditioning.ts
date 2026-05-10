import { l2Normalize } from "./math";

function downsampleMean(
  embedding: readonly number[],
  targetLen: number,
): Float32Array {
  if (targetLen <= 0) return new Float32Array();
  const chunk = Math.max(1, Math.ceil(embedding.length / targetLen));
  const out = new Float32Array(targetLen);
  for (let i = 0; i < targetLen; i++) {
    const start = i * chunk;
    let sum = 0;
    let count = 0;
    for (let j = start; j < embedding.length && j < start + chunk; j++) {
      sum += embedding[j]!;
      count++;
    }
    out[i] = count ? sum / count : 0;
  }
  return out;
}

/**
 * Fuses high-level text geometry (embedding) with the shape prior latent to form
 * the diffusion condition vector (FiLM / cross-attention style signal, simplified).
 */
export function buildConditionSignal(
  embedding: readonly number[],
  latent: Float32Array,
): Float32Array {
  const pooled = downsampleMean(embedding, latent.length);
  const fused = new Float32Array(latent.length);
  for (let i = 0; i < fused.length; i++) {
    fused[i] = 0.62 * pooled[i]! + 0.38 * latent[i]!;
  }
  return l2Normalize(fused);
}
