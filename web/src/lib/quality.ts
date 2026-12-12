// Port of src/datadiet/stages/quality.py. Same rules, same order, same defaults.

export const STOPWORDS = new Set(
  `a about after all also an and any are as at be been but by can could did do for
  from had has have he her his i if in into is it its just me more my no not of on
  or our she so that the their them there they this to was we were what when which
  who will with would you your`.split(/\s+/),
);

export interface QualityConfig {
  minWords: number;
  maxChars: number;
  maxSymbolRatio: number;
  minAlphaRatio: number;
  minUniqueWordRatio: number;
  maxDupTrigramRatio: number;
  minStopwordRatio: number;
  maxMeanWordLen: number;
}

export const DEFAULT_QUALITY: QualityConfig = {
  minWords: 3,
  maxChars: 20_000,
  maxSymbolRatio: 0.25,
  minAlphaRatio: 0.55,
  minUniqueWordRatio: 0.3,
  maxDupTrigramRatio: 0.35,
  minStopwordRatio: 0.04,
  maxMeanWordLen: 14,
};

export type QualityReason =
  | "too_long"
  | "too_short"
  | "symbol_ratio"
  | "low_alpha_ratio"
  | "long_tokens"
  | "repetition"
  | "not_language";

const IS_SPACE = /\s/u;
const IS_ALNUM = /[\p{L}\p{N}]/u;
const IS_ALPHA = /\p{L}/u;
const TOKEN = /[\p{L}\p{N}]+/gu;

export function qualityReason(text: string, cfg: QualityConfig = DEFAULT_QUALITY): QualityReason | null {
  const stripped = text.trim();
  const chars = Array.from(stripped);
  if (chars.length > cfg.maxChars) return "too_long";
  const words = stripped.length ? stripped.split(/\s+/u) : [];
  if (words.length < cfg.minWords) return "too_short";
  const nonspace = chars.filter((c) => !IS_SPACE.test(c));
  const n = nonspace.length;
  const symbols = nonspace.filter((c) => !IS_ALNUM.test(c)).length;
  if (symbols / n > cfg.maxSymbolRatio) return "symbol_ratio";
  const letters = nonspace.filter((c) => IS_ALPHA.test(c)).length;
  if (letters / n < cfg.minAlphaRatio) return "low_alpha_ratio";
  const tokens = (stripped.match(TOKEN) ?? []).map((t) => t.toLowerCase());
  if (tokens.length === 0) return "low_alpha_ratio";
  const meanLen = tokens.reduce((s, t) => s + Array.from(t).length, 0) / tokens.length;
  if (meanLen > cfg.maxMeanWordLen) return "long_tokens";
  if (tokens.length >= 10 && new Set(tokens).size / tokens.length < cfg.minUniqueWordRatio) return "repetition";
  if (tokens.length >= 6) {
    const grams: string[] = [];
    for (let i = 0; i + 3 <= tokens.length; i++) grams.push(tokens.slice(i, i + 3).join(" "));
    if (1 - new Set(grams).size / grams.length > cfg.maxDupTrigramRatio) return "repetition";
  }
  if (tokens.length >= 8) {
    const sw = tokens.filter((t) => STOPWORDS.has(t)).length;
    if (sw / tokens.length < cfg.minStopwordRatio) return "not_language";
  }
  return null;
}

export const QUALITY_EXPLAIN: Record<QualityReason, string> = {
  too_long: "longer than 20,000 characters",
  too_short: "fewer than 3 words",
  symbol_ratio: "more than 25% of characters are symbols or markup",
  low_alpha_ratio: "fewer than 55% of characters are letters",
  long_tokens: "average token longer than 14 characters (URLs, hashes, base64)",
  repetition: "heavily repeated words or 3-word phrases",
  not_language: "almost no common function words, so probably not prose",
};
