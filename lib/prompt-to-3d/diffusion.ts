import { l2Normalize, mulberry32 } from "./math";

const DEFAULT_STEPS = 32;

/**
 * Toy DDIM-style denoising loop: noise → denoise towards a condition vector.
 * Intended as a stand-in for a real 3D diffusion trunk (triplane / NeRF prior).
 */
export function runToyConditionedDiffusion(
  condition: Float32Array,
  steps = DEFAULT_STEPS,
): Float32Array {
  const dim = condition.length;
  const noise = mulberry32((dim << 16) ^ 0xcafe1234);
  const x = new Float32Array(dim);
  for (let i = 0; i < dim; i++) x[i] = Math.tanh(noise() * 2 - 1);

  for (let t = steps; t >= 1; t--) {
    const alpha = t / steps;
    for (let i = 0; i < dim; i++) {
      const scoreHint = x[i]! - alpha * condition[i]!;
      x[i]! -= 0.07 * scoreHint + 0.02 * (noise() - 0.5) * alpha;
    }
  }

  return l2Normalize(x);
}
