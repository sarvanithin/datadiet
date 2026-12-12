export const pct = (x: number, digits = 1): string => `${(x * 100).toFixed(digits)}%`;
export const pts = (x: number, digits = 1): string => `${x >= 0 ? "+" : "−"}${Math.abs(x * 100).toFixed(digits)}`;
export const int = (x: number): string => Math.round(x).toLocaleString("en-US");

export const DATASET_NAMES: Record<string, string> = { ag_news: "AG News", emotion: "Emotion" };
export const CONDITION_NAMES: Record<string, string> = { clean: "as published", corrupted: "with web-style noise" };
export const MODEL_NAMES: Record<string, string> = { tfidf_lr: "TF-IDF + logistic regression", minilm_lr: "MiniLM embeddings + logistic regression" };
export const METHOD_NAMES: Record<string, string> = {
  random: "Random subset",
  datadiet: "datadiet (all stages)",
  exact: "Exact dedup only",
  minhash: "Near-dup only",
  quality: "Quality filters only",
  labelnoise: "Label-noise filter only",
  diversity: "Diversity selection only",
};

export function el<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  attrs: Record<string, string> = {},
  ...children: (Node | string)[]
): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  node.append(...children);
  return node;
}
