// Copy the benchmark output produced by scripts/export_site_data.py into the site.
// On a clean checkout (or on the deploy host) the committed copy in src/data is used.
import { copyFileSync, existsSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const pairs = [
  ["../../results/site.json", "../src/data/results.json"],
  ["../../results/demo_sample.jsonl", "../public/demo_sample.jsonl"],
];
for (const [from, to] of pairs) {
  const src = resolve(here, from);
  if (existsSync(src)) {
    copyFileSync(src, resolve(here, to));
    console.log(`synced ${from}`);
  } else {
    console.log(`kept committed copy for ${to} (no ${from})`);
  }
}
