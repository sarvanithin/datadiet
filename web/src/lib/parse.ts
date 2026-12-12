// Input parsing for the browser demo: JSONL, CSV (RFC 4180 quoting) or one text per line.

export const MAX_ROWS = 5000;
export const MAX_BYTES = 5 * 1024 * 1024;

export interface ParsedInput {
  rows: Record<string, string>[];
  columns: string[];
  textColumn: string;
  labelColumn: string | null;
  format: "jsonl" | "csv" | "lines";
  truncated: boolean;
}

export class InputError extends Error {}

export function parseCsv(src: string): string[][] {
  const out: string[][] = [];
  let row: string[] = [];
  let field = "";
  let quoted = false;
  for (let i = 0; i < src.length; i++) {
    const c = src[i];
    if (quoted) {
      if (c === '"') {
        if (src[i + 1] === '"') {
          field += '"';
          i++;
        } else quoted = false;
      } else field += c;
    } else if (c === '"' && field === "") quoted = true;
    else if (c === ",") {
      row.push(field);
      field = "";
    } else if (c === "\n" || c === "\r") {
      if (c === "\r" && src[i + 1] === "\n") i++;
      row.push(field);
      field = "";
      if (row.some((f) => f !== "")) out.push(row);
      row = [];
    } else field += c;
  }
  row.push(field);
  if (row.some((f) => f !== "")) out.push(row);
  return out;
}

function pickColumn(columns: string[], prefer: string[]): string | null {
  for (const p of prefer) {
    const hit = columns.find((c) => c.toLowerCase() === p);
    if (hit) return hit;
  }
  return null;
}

function longestColumn(columns: string[], rows: Record<string, string>[]): string {
  let best = columns[0];
  let bestLen = -1;
  for (const c of columns) {
    const len = rows.slice(0, 200).reduce((s, r) => s + (r[c]?.length ?? 0), 0);
    if (len > bestLen) {
      best = c;
      bestLen = len;
    }
  }
  return best;
}

function finish(rows: Record<string, string>[], format: ParsedInput["format"], truncated: boolean): ParsedInput {
  if (rows.length === 0) throw new InputError("No rows found. Paste JSONL, CSV with a header row, or one text per line.");
  const columns = Array.from(new Set(rows.flatMap((r) => Object.keys(r))));
  const textColumn = pickColumn(columns, ["text", "content", "sentence", "body", "review"]) ?? longestColumn(columns, rows);
  const labelColumn = pickColumn(columns, ["label", "labels", "class", "category", "target"]);
  return { rows, columns, textColumn, labelColumn, format, truncated };
}

export function parseInput(src: string, maxRows = MAX_ROWS): ParsedInput {
  if (new TextEncoder().encode(src).length > MAX_BYTES) throw new InputError("Input is larger than 5 MB. Trim it and try again.");
  const trimmed = src.replace(/^﻿/, "").trim();
  if (!trimmed) throw new InputError("Nothing to curate yet. Paste rows or choose a file.");
  const firstLine = trimmed.split(/\r?\n/, 1)[0].trim();

  if (firstLine.startsWith("{")) {
    const rows: Record<string, string>[] = [];
    const lines = trimmed.split(/\r?\n/);
    let truncated = false;
    for (let n = 0; n < lines.length; n++) {
      const line = lines[n].trim();
      if (!line) continue;
      if (rows.length >= maxRows) {
        truncated = true;
        break;
      }
      let obj: unknown;
      try {
        obj = JSON.parse(line);
      } catch {
        throw new InputError(`Line ${n + 1} is not valid JSON.`);
      }
      if (typeof obj !== "object" || obj === null || Array.isArray(obj)) throw new InputError(`Line ${n + 1} is not a JSON object.`);
      const rec: Record<string, string> = {};
      for (const [k, v] of Object.entries(obj as Record<string, unknown>)) rec[k] = typeof v === "string" ? v : JSON.stringify(v);
      rows.push(rec);
    }
    return finish(rows, "jsonl", truncated);
  }

  if (firstLine.includes(",")) {
    const table = parseCsv(trimmed);
    const header = table[0].map((h, i) => h.trim() || `column_${i + 1}`);
    const body = table.slice(1);
    const truncated = body.length > maxRows;
    const rows = body.slice(0, maxRows).map((cells) => Object.fromEntries(header.map((h, i) => [h, cells[i] ?? ""])));
    return finish(rows, "csv", truncated);
  }

  const lines = trimmed.split(/\r?\n/).filter((l) => l.trim() !== "");
  const truncated = lines.length > maxRows;
  return finish(lines.slice(0, maxRows).map((text) => ({ text })), "lines", truncated);
}
