/// <reference lib="webworker" />
import { curate, DEFAULT_OPTIONS, type CurateResult } from "./curate";

export interface WorkerRequest {
  texts: string[];
  threshold: number;
}
export type WorkerResponse = { ok: true; result: CurateResult } | { ok: false; error: string };

self.onmessage = (ev: MessageEvent<WorkerRequest>) => {
  try {
    const result = curate(ev.data.texts, { ...DEFAULT_OPTIONS, threshold: ev.data.threshold });
    (self as DedicatedWorkerGlobalScope).postMessage({ ok: true, result } satisfies WorkerResponse);
  } catch (e) {
    (self as DedicatedWorkerGlobalScope).postMessage({ ok: false, error: String(e) } satisfies WorkerResponse);
  }
};
