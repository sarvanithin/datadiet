import "./style.css";
import data from "./data/results.json";
import { learningCurve } from "./chart";
import { mountDemo } from "./demo";
import { CONDITION_NAMES, DATASET_NAMES, el, int, METHOD_NAMES, MODEL_NAMES, pct, pts } from "./format";
import type { CI, CurvePoint, SiteData } from "./types";

const D = data as unknown as SiteData;
const state = { dataset: "ag_news", condition: "corrupted", model: "tfidf_lr" };

const curve = (key: string, model: string, method: string): CurvePoint[] => D.summary[key][model][method];
const at = (points: CurvePoint[], budget: number) => points.find((p) => p.budget === budget)!;
const signif = (c: CI) => Math.abs(c.mean) > c.ci95;

function fillHero(): void {
  const key = "ag_news/corrupted";
  const dd = curve(key, "tfidf_lr", "datadiet");
  const rnd = curve(key, "tfidf_lr", "random");
  const full = at(rnd, 1.0).accuracy.mean;
  const match = D.match_full_data[key]["tfidf_lr/datadiet"];
  const p25 = at(dd, 0.25);
  const det = D.detection[key];
  const set = (id: string, text: string) => (document.getElementById(id)!.textContent = text);
  set("hero-need", match.fraction_needed === null ? "never" : pct(match.fraction_needed, 0));
  set("hero-full", pct(full));
  set("hero-25", pct(p25.accuracy.mean));
  set("hero-25-delta", pts(p25.delta_accuracy_vs_random.mean));
  set("hero-cut", pct(1 - D.removal[key].filtered_fraction.mean, 0));
  const kept = at(dd, 1.0);
  set("hero-kept", pct(kept.accuracy.mean));
  set("hero-all", pct(full));
  set("hero-kept-delta", `${pts(kept.delta_accuracy_vs_random.mean, 2)} \u00b1 ${(kept.delta_accuracy_vs_random.ci95 * 100).toFixed(2)}`);
  set("hero-flip", pct(det.composition.pool.flipped.mean, 0));
  set("hero-flip-after", pct(det.composition.filtered.flipped.mean, 1));
  const cleanDelta = at(curve("ag_news/clean", "tfidf_lr", "datadiet"), 0.25).delta_accuracy_vs_random;
  set("hero-clean", `${pts(cleanDelta.mean, 2)} ± ${(cleanDelta.ci95 * 100).toFixed(2)}`);

  const list = document.getElementById("cut-list")!;
  const stageName: Record<string, string> = {
    minhash_dedup: "near-duplicate",
    exact_dedup: "exact duplicate",
    quality_filter: "quality",
    label_noise: "label noise",
  };
  D.examples.forEach((ex, i) => {
    const why =
      ex.stage === "label_noise"
        ? `labelled ${ex.label}, model says ${ex.suggested}${ex.truly_flipped ? " (it was a planted flip)" : " (not a planted flip: original label)"}`
        : ex.kept_text
          ? `kept instead: “${ex.kept_text.slice(0, 110)}${ex.kept_text.length > 110 ? "…" : ""}”`
          : `rule: ${ex.rule.replace(/_/g, " ")}`;
    list.append(
      el(
        "li",
        { style: `--i: ${i}` },
        el("span", { class: "cut-tag" }, stageName[ex.stage] ?? ex.stage),
        el("span", { class: "cut-text" }, el("span", { class: "strike" }, ex.text.length > 150 ? `${ex.text.slice(0, 149)}…` : ex.text)),
        el("span", { class: "cut-why" }, why),
      ),
    );
  });
}

function segmented(host: HTMLElement, field: keyof typeof state, options: Record<string, string>, onChange: () => void): void {
  host.replaceChildren(
    ...Object.entries(options).map(([value, label]) => {
      const b = el("button", { type: "button", "aria-pressed": String(state[field] === value) }, label);
      b.addEventListener("click", () => {
        state[field] = value;
        host.querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
        onChange();
      });
      return b;
    }),
  );
}

function ciCell(c: CI, digits = 1): HTMLTableCellElement {
  const td = el("td", { class: signif(c) ? (c.mean > 0 ? "pos" : "neg") : "flat" }, `${pts(c.mean, digits)} `, el("small", {}, `±${(c.ci95 * 100).toFixed(digits)}`));
  return td;
}

function renderResults(): void {
  const key = `${state.dataset}/${state.condition}`;
  const rnd = curve(key, state.model, "random");
  const dd = curve(key, state.model, "datadiet");
  const full = at(rnd, 1.0).accuracy.mean;
  learningCurve(
    document.getElementById("chart")!,
    [
      { key: "datadiet", label: "datadiet", cssVar: "--c-curated", points: dd },
      { key: "random", label: "random", cssVar: "--c-random", points: rnd },
    ],
    full,
    `Test accuracy versus share of training pool for ${DATASET_NAMES[state.dataset]} ${CONDITION_NAMES[state.condition]}, ${MODEL_NAMES[state.model]}`,
  );
  const p = at(dd, 0.25);
  const r = at(rnd, 0.25);
  const m = D.match_full_data[key][`${state.model}/datadiet`];
  const mr = D.match_full_data[key][`${state.model}/random`];
  document.getElementById("chart-read")!.textContent =
    `With 25% of the pool, the curated subset scores ${pct(p.accuracy.mean, 2)} and a random subset ${pct(r.accuracy.mean, 2)}: ` +
    `${pts(p.delta_accuracy_vs_random.mean, 2)} points (95% CI ±${(p.delta_accuracy_vs_random.ci95 * 100).toFixed(2)}, paired over ${D.meta.seeds} seeds). ` +
    (m.fraction_needed !== null
      ? `datadiet reaches the full-data score with ${pct(m.fraction_needed, 0)} of the rows.`
      : `datadiet never quite reaches the full-data score; its best is ${pct(m.best_accuracy, 2)}.`) +
    (mr.fraction_needed !== null && mr.fraction_needed < 1 ? ` A random subset gets there with ${pct(mr.fraction_needed, 0)}.` : "");

  const methods = ["datadiet", "exact", "minhash", "quality", "labelnoise", "diversity"].filter((mm) => D.summary[key][state.model][mm]);
  const budgets = [0.1, 0.25, 0.5, 1.0];
  const tbody = document.querySelector("#ablation tbody")!;
  tbody.replaceChildren(
    el("tr", { class: "base" }, el("th", { scope: "row" }, "Random subset, accuracy"), ...budgets.map((b) => el("td", {}, pct(at(rnd, b).accuracy.mean, 2)))),
    ...methods.map((mm) =>
      el("tr", {}, el("th", { scope: "row" }, METHOD_NAMES[mm]), ...budgets.map((b) => ciCell(at(curve(key, state.model, mm), b).delta_accuracy_vs_random, 2))),
    ),
  );
  document.getElementById("ablation-caption")!.textContent =
    `${DATASET_NAMES[state.dataset]} ${CONDITION_NAMES[state.condition]}, ${MODEL_NAMES[state.model]}. ` +
    "Cells are accuracy minus the random subset at the same budget, in points, with the 95% CI of the paired difference. " +
    "Single-stage rows apply that stage, then fill the budget at random. At 100%, filter rows use everything the filter kept." +
    (state.model === "minilm_lr" ? " The MiniLM model was only run for the full pipeline and the label-noise stage, to save CPU." : "");
}

function renderMatch(): void {
  const tbody = document.querySelector("#match tbody")!;
  const rows: HTMLTableRowElement[] = [];
  for (const key of Object.keys(D.match_full_data)) {
    const [ds, cond] = key.split("/");
    for (const model of ["tfidf_lr", "minilm_lr"]) {
      const r = D.match_full_data[key][`${model}/random`];
      const d = D.match_full_data[key][`${model}/datadiet`];
      if (!r || !d) continue;
      rows.push(
        el(
          "tr",
          {},
          el("th", { scope: "row" }, `${DATASET_NAMES[ds]}, ${CONDITION_NAMES[cond]}`),
          el("td", {}, model === "tfidf_lr" ? "TF-IDF" : "MiniLM"),
          el("td", {}, pct(r.full_data_accuracy, 2)),
          el("td", {}, d.fraction_needed === null ? "not reached" : pct(d.fraction_needed, 0)),
          el("td", {}, `${pct(d.best_accuracy, 2)} at ${pct(d.best_at_fraction, 0)}`),
        ),
      );
    }
  }
  tbody.replaceChildren(...rows);
}

function renderDetection(): void {
  const tbody = document.querySelector("#detection tbody")!;
  const rows: HTMLTableRowElement[] = [];
  for (const [key, det] of Object.entries(D.detection)) {
    const ds = DATASET_NAMES[key.split("/")[0]];
    const line = (what: string, p: CI, r: CI, note: string) =>
      el("tr", {}, el("th", { scope: "row" }, `${ds}: ${what}`), el("td", {}, pct(p.mean)), el("td", {}, pct(r.mean)), el("td", { class: "note-cell" }, note));
    rows.push(
      line(
        "planted near-duplicates",
        det.near_dup.precision,
        det.near_dup.recall,
        `${pct(det.near_dup.precision_counting_natural_and_junk.mean)} of removals are planted copies, junk templates, or duplicates already in the public data`,
      ),
      line("flipped labels", det.label_flip_alone.precision, det.label_flip_alone.recall, `label-noise stage run alone on the full noisy pool`),
      line("junk rows", det.junk_quality_alone.precision, det.junk_quality_alone.recall, `quality filters alone; boilerplate templates are left to dedup`),
    );
  }
  tbody.replaceChildren(...rows);
  const t = D.timing;
  document.getElementById("timing")!.textContent =
    `Full pipeline on ${int(t.rows)} rows: ${t.seconds_total.toFixed(0)} s, or ${t.seconds_per_100k_rows.toFixed(0)} s per 100k rows on one ${t.machine.processor} laptop process (${t.machine.cpus} cores available, folds run one at a time). ` +
    t.stages.map((s) => `${s.stage.replace(/_/g, " ")} ${s.seconds_per_100k.toFixed(1)} s`).join(", ") +
    " per 100k.";
}

fillHero();
const rerender = () => renderResults();
segmented(document.getElementById("ctl-dataset")!, "dataset", { ag_news: "AG News", emotion: "Emotion" }, rerender);
segmented(document.getElementById("ctl-condition")!, "condition", { corrupted: "With web-style noise", clean: "As published" }, rerender);
segmented(document.getElementById("ctl-model")!, "model", { tfidf_lr: "TF-IDF + LR", minilm_lr: "MiniLM + LR" }, rerender);
renderResults();
let lastWidth = window.innerWidth;
window.addEventListener("resize", () => {
  if (Math.abs(window.innerWidth - lastWidth) > 40) {
    lastWidth = window.innerWidth;
    renderResults();
  }
});
renderMatch();
renderDetection();
mountDemo(document.getElementById("demo")!);
document.getElementById("generated")!.textContent = `Numbers generated ${D.meta.generated.slice(0, 10)} by scripts/experiment.py, ${D.meta.seeds} seeds.`;
