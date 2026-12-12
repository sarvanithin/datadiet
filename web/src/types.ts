// Shape of results/site.json (written by scripts/export_site_data.py).

export interface CI {
  mean: number;
  ci95: number;
  n: number;
}

export interface CurvePoint {
  budget: number;
  n_train: number;
  train_fraction: number;
  accuracy: CI;
  macro_f1: CI;
  delta_accuracy_vs_random: CI;
  delta_macro_f1_vs_random: CI;
}

export type MethodCurves = Record<string, CurvePoint[]>;

export interface MatchEntry {
  full_data_accuracy: number;
  fraction_needed: number | null;
  best_accuracy: number;
  best_at_fraction: number;
}

export interface PR {
  precision: CI;
  recall: CI;
  tp: CI;
  predicted: CI;
  actual: CI;
}

export interface Detection {
  near_dup: PR & { natural_dups_removed: CI; junk_removed: CI; precision_counting_natural_and_junk: CI };
  label_flip_alone: PR;
  label_flip_in_chain: PR;
  junk_quality_alone: PR;
  end_to_end_removed: Record<"flipped" | "junk" | "redundant", CI>;
  composition: Record<"pool" | "filtered", Record<"flipped" | "junk" | "redundant", CI>>;
}

export interface Removal {
  pool_size: number;
  filtered_fraction: CI;
  chain: Record<string, CI>;
  alone: Record<string, CI>;
  label_noise_estimated_rate: CI;
}

export interface Example {
  stage: string;
  rule: string;
  text: string;
  label: string;
  kept_text?: string;
  suggested?: string;
  truly_flipped?: boolean;
}

export interface Timing {
  rows: number;
  seconds_total: number;
  seconds_per_100k_rows: number;
  stages: { stage: string; seconds: number; seconds_per_100k: number; rows_in: number; rows_out: number }[];
  machine: { platform: string; processor: string; cpus: number; python: string };
}

export interface SiteData {
  meta: {
    generated: string;
    seeds: number;
    quick: boolean;
    downloaded: string;
    datasets: Record<string, { url: string; license: string; rows: Record<string, number> }>;
    models: Record<string, string>;
    methods: Record<string, string>;
    corruption_recipe: Record<string, number>;
  };
  timing: Timing;
  summary: Record<string, Record<string, MethodCurves>>;
  match_full_data: Record<string, Record<string, MatchEntry>>;
  detection: Record<string, Detection>;
  removal: Record<string, Removal>;
  examples: Example[];
}
