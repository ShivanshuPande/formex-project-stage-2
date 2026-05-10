import type { PromptTokenization } from "./types";
import { hashPromptToSeed } from "./math";

/**
 * Lightweight prompt tokenization for the text-to-3D front-end (not Mistral's BPE).
 * Produces human-readable spans suitable for logging and conditioning metadata.
 */
export function tokenizePromptFor3D(prompt: string): PromptTokenization {
  const normalized = prompt.normalize("NFKC").trim();

  const spans: PromptTokenization["spans"] = [];
  if (typeof Intl !== "undefined" && "Segmenter" in Intl) {
    const segmenter = new Intl.Segmenter("en", { granularity: "word" });
    let index = 0;
    for (const { segment, isWordLike } of segmenter.segment(normalized)) {
      if (!segment.trim()) continue;
      if (isWordLike || /[^\s]/.test(segment)) {
        spans.push({ text: segment, index: index++ });
      }
    }
  }

  if (spans.length === 0) {
    const fallback = normalized.match(/[\p{L}\p{N}]+|[^\s\p{L}\p{N}]+/gu) ?? [];
    fallback.forEach((text, i) => {
      if (text.length) spans.push({ text, index: i });
    });
  }

  const base = hashPromptToSeed(normalized);
  const tokenIds = spans.map((s, i) => {
    let h = Math.imul(base ^ (s.text.charCodeAt(0) ?? 0), i + 1);
    h ^= hashPromptToSeed(s.text);
    return h >>> 0;
  });

  return { spans, tokenIds };
}
