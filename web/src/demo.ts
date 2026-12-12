// Browser demo: parse pasted or uploaded rows, run the TS port in a worker, show what was cut and why.

import type { CurateResult, Removal } from "./lib/curate";
import { InputError, MAX_ROWS, parseInput, type ParsedInput } from "./lib/parse";
import { QUALITY_EXPLAIN, type QualityReason } from "./lib/quality";
import type { WorkerRequest, WorkerResponse } from "./lib/worker";
import { el, int, pct } from "./format";

const STAGE_LABEL: Record<string, string> = {
  exact_dedup: "Exact duplicates",
  minhash_dedup: "Near-duplicates",
  quality_filter: "Quality filters",
};
const SHOW_PER_GROUP = 60;

function reasonText(r: Removal, texts: string[]): string {
  if (r.reason === "exact_duplicate_of") return `Same text as row ${r.ofRow! + 1} after lowercasing and removing punctuation.`;
  if (r.reason === "near_duplicate_of")
    return `About ${pct(r.similarity ?? 0, 0)} shingle overlap with row ${r.ofRow! + 1}: “${clip(texts[r.ofRow!], 140)}”`;
  return `Failed rule “${r.reason}”: ${QUALITY_EXPLAIN[r.reason as QualityReason]}.`;
}

function clip(s: string, n: number): string {
  return s.length > n ? `${s.slice(0, n - 1)}…` : s;
}

function runWorker(texts: string[], threshold: number): Promise<CurateResult> {
  return new Promise((resolve, reject) => {
    const w = new Worker(new URL("./lib/worker.ts", import.meta.url), { type: "module" });
    w.onmessage = (ev: MessageEvent<WorkerResponse>) => {
      w.terminate();
      if (ev.data.ok) resolve(ev.data.result);
      else reject(new Error(ev.data.error));
    };
    w.onerror = (e) => {
      w.terminate();
      reject(new Error(e.message));
    };
    w.postMessage({ texts, threshold } satisfies WorkerRequest);
  });
}

export function mountDemo(root: HTMLElement): void {
  const input = root.querySelector<HTMLTextAreaElement>("#demo-input")!;
  const file = root.querySelector<HTMLInputElement>("#demo-file")!;
  const sampleBtn = root.querySelector<HTMLButtonElement>("#demo-sample")!;
  const runBtn = root.querySelector<HTMLButtonElement>("#demo-run")!;
  const thr = root.querySelector<HTMLInputElement>("#demo-threshold")!;
  const thrOut = root.querySelector<HTMLOutputElement>("#demo-threshold-out")!;
  const status = root.querySelector<HTMLElement>("#demo-status")!;
  const out = root.querySelector<HTMLElement>("#demo-output")!;

  thr.addEventListener("input", () => (thrOut.value = Number(thr.value).toFixed(2)));

  const loadSample = async () => {
    status.textContent = "Loading sample…";
    const res = await fetch("/demo_sample.jsonl");
    if (!res.ok) {
      status.textContent = "Could not load the sample file. Paste your own rows instead.";
      return false;
    }
    input.value = await res.text();
    status.textContent = "Sample loaded: 850 AG News rows plus planted near-duplicates, junk and flipped labels. Press Run curation.";
    return true;
  };
  sampleBtn.addEventListener("click", () => void loadSample());
  if (new URLSearchParams(location.search).get("demo") === "sample")
    void loadSample().then((ok) => ok && runBtn.click());

  file.addEventListener("change", async () => {
    const f = file.files?.[0];
    if (!f) return;
    if (f.size > 5 * 1024 * 1024) {
      status.textContent = "That file is larger than 5 MB. Upload a smaller slice.";
      return;
    }
    input.value = await f.text();
    status.textContent = `Loaded ${f.name}. Press Run curation.`;
  });

  runBtn.addEventListener("click", async () => {
    let parsed: ParsedInput;
    try {
      parsed = parseInput(input.value);
    } catch (e) {
      status.textContent = e instanceof InputError ? e.message : "Could not read the input.";
      out.replaceChildren();
      return;
    }
    const texts = parsed.rows.map((r) => r[parsed.textColumn] ?? "");
    runBtn.disabled = true;
    status.textContent = `Curating ${int(texts.length)} rows in your browser…`;
    try {
      const t0 = performance.now();
      const result = await runWorker(texts, Number(thr.value));
      const ms = performance.now() - t0;
      status.textContent =
        `Read ${int(texts.length)} rows as ${parsed.format.toUpperCase()}, text column “${parsed.textColumn}”` +
        (parsed.truncated ? `, capped at the first ${int(MAX_ROWS)}` : "") +
        `. Finished in ${(ms / 1000).toFixed(2)} s. Nothing left your machine.`;
      render(out, parsed, texts, result);
    } catch (e) {
      status.textContent = `Curation failed: ${(e as Error).message}`;
    } finally {
      runBtn.disabled = false;
    }
  });
}

function render(out: HTMLElement, parsed: ParsedInput, texts: string[], result: CurateResult): void {
  const n = texts.length;
  const flow = el(
    "ol",
    { class: "flow" },
    el("li", {}, el("span", { class: "flow-n" }, int(n)), " rows in"),
    ...result.stages.map((s) =>
      el(
        "li",
        {},
        el("span", { class: "flow-n" }, `−${int(s.rowsIn - s.rowsOut)}`),
        ` ${STAGE_LABEL[s.stage].toLowerCase()}`,
        el("span", { class: "flow-ms" }, ` ${s.ms.toFixed(0)} ms`),
      ),
    ),
    el("li", { class: "flow-total" }, el("span", { class: "flow-n" }, int(result.kept.length)), ` rows kept (${pct(result.kept.length / n)})`),
  );

  const extras: HTMLElement[] = [];
  if (parsed.labelColumn) {
    const lab = parsed.rows.map((r) => r[parsed.labelColumn!]);
    const conflicts = result.removed.filter((r) => r.ofRow !== undefined && lab[r.row] !== lab[r.ofRow]).length;
    extras.push(
      el(
        "p",
        { class: "note" },
        `${int(conflicts)} of the removed duplicates carried a different “${parsed.labelColumn}” than the row they duplicate. ` +
          "Conflicting labels on the same text are a common sign of label noise; the full pipeline’s label-noise stage handles the rest.",
      ),
    );
  }

  const download = el("button", { type: "button", class: "ghost" }, "Download kept rows (JSONL)");
  download.addEventListener("click", () => {
    const body = result.kept.map((i) => JSON.stringify(parsed.rows[i])).join("\n") + "\n";
    const url = URL.createObjectURL(new Blob([body], { type: "application/x-ndjson" }));
    const a = el("a", { href: url, download: "curated.jsonl" });
    a.click();
    URL.revokeObjectURL(url);
  });

  const groups = new Map<string, Removal[]>();
  for (const r of result.removed) {
    const key = r.stage === "quality_filter" ? `quality_filter:${r.reason}` : r.stage;
    groups.set(key, [...(groups.get(key) ?? []), r]);
  }
  const sorted = [...groups.entries()].sort((a, b) => b[1].length - a[1].length);
  const firstKey = sorted[0]?.[0];
  const lists = sorted
    .map(([key, rows]) => {
      const [stage, rule] = key.split(":");
      const title = rule ? `${STAGE_LABEL[stage]}: ${rule.replace(/_/g, " ")}` : STAGE_LABEL[stage];
      const details = el("details", key === firstKey ? { open: "" } : {}, el("summary", {}, `${title} `, el("span", { class: "count" }, `${int(rows.length)} rows`)));
      const ul = el("ul", { class: "removed" });
      for (const r of rows.slice(0, SHOW_PER_GROUP)) {
        ul.append(
          el(
            "li",
            {},
            el("span", { class: "row-id" }, `row ${r.row + 1}`),
            el("s", {}, clip(texts[r.row], 240)),
            el("span", { class: "why" }, reasonText(r, texts)),
          ),
        );
      }
      if (rows.length > SHOW_PER_GROUP) ul.append(el("li", { class: "more" }, `and ${int(rows.length - SHOW_PER_GROUP)} more`));
      details.append(ul);
      return details;
    });

  out.replaceChildren(
    flow,
    ...extras,
    el("div", { class: "removed-head" }, el("h3", {}, "What was removed, and why"), download),
    ...(lists.length ? lists : [el("p", { class: "note" }, "Nothing was removed. These rows are already free of duplicates and obvious junk.")]),
  );
}
