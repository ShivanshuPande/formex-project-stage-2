export type TokenSpan = {
  text: string;
  index: number;
};

export type PromptTokenization = {
  spans: TokenSpan[];
  /** Deterministic pseudo-token ids (for conditioning graph visualization). */
  tokenIds: number[];
};

export type MistralEmbeddingOutcome = {
  vector: number[];
  source: "mistral" | "mock";
};

export type SemanticPipelineResult = {
  tokenization: PromptTokenization;
  embedding: MistralEmbeddingOutcome;
  latent: Float32Array;
  conditionSignal: Float32Array;
  diffusionSample: Float32Array;
};
