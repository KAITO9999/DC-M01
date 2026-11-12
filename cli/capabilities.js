"use strict";

// Machine-readable index of implemented access paths. This catalog describes
// reachable commands and their honest integration level; it is not a provider
// registry and does not imply that roadmap capabilities are implemented.
const CAPABILITIES = Object.freeze([
  { id: "core.lifecycle", group: "core", title: "Core Runtime lifecycle", command: "npx DC-M core start|status|stop", status: "implemented", integration: "Resident service delegates provider-neutral process/socket lifecycle to src/core_runtime/supervisor.py; provider sessions own request handling." },
  { id: "core.config", group: "core", title: "Runtime configuration", command: "npx DC-M core config", status: "implemented", integration: "Shared settings menu; not provider-specific configuration." },
  { id: "core.providers", group: "core", title: "Provider capability registry", command: "npx DC-M core providers list|show <id>", status: "implemented", integration: "Built-in and hash-trusted dynamic manifests are resolved through ProviderRegistry; ProviderSupervisor owns resident service lifecycle." },
  { id: "ai.native.chat", group: "ai.native", title: "Native AI conversation", command: "npx DC-M ai chat", status: "implemented", integration: "Uses the current resident default (TinyCharGRU)." },
  { id: "ai.native.train", group: "ai.native", title: "Native model training", command: "npx DC-M ai native train [--epochs=N]", status: "implemented", integration: "TinyCharGRU SFT route; approved teacher artifacts are opt-in with --include-approved-teachers." },
  { id: "ai.external.memory", group: "ai.external", title: "External AI memory experiment", command: "npx DC-M ai external memory-test PROMPT", status: "experimental", integration: "DC-M-managed logical memory and persisted observed state; private KV/activations are not imported." },
  { id: "ai.external.benchmark", group: "ai.external", title: "External AI memory comparison", command: "npx DC-M ai external benchmark TASKS.json", status: "experimental", integration: "Paired baseline/logical-memory comparison; exact match and latency metrics. Does not test hidden-state import." },
  { id: "ai.native.teacher-data", group: "ai.native", title: "Teacher artifact intake and validation", command: "npx DC-M ai native teacher list|ingest|approve|reject|training-pairs", status: "experimental", integration: "Stores provenance-tagged candidates; only explicitly approved records appear in training pairs." },
  { id: "foundation.memory", group: "foundation.memory", title: "Memory and state operations", command: "npx DC-M foundation memory ...", status: "implemented", integration: "Routes to existing memory CLI operations." },
  { id: "foundation.memory.history", group: "foundation.memory", title: "Markdown history cache", command: "npx DC-M foundation memory history ...", status: "implemented", integration: "Routes to md-cache." },
  { id: "foundation.memory.compute", group: "foundation.memory", title: "Memory compute experiment", command: "npx DC-M foundation memory compute ...", status: "experimental", integration: "Specialized memory computation; not a general provider runtime." },
  { id: "foundation.compute", group: "foundation.compute", title: "Compute health, status, benchmark and route", command: "npx DC-M foundation compute health|status|benchmark|route", status: "implemented", integration: "Backend availability and parity remain runtime-dependent." },
  { id: "foundation.learning", group: "foundation.learning", title: "Learning, self-reflection and forecast tools", command: "npx DC-M foundation learning self-reflection|forecast|forecast-compare|tool ...", status: "implemented", integration: "Existing control/experiment paths; not autonomous general learning." },
  { id: "foundation.execution", group: "foundation.execution", title: "Bounded action gateway", command: "npx DC-M foundation execution action ACTION [JSON]", status: "implemented", integration: "Allow-listed and audited actions; no model-generated action decoder." },
  { id: "experiments.media", group: "experiments", title: "Media inspection", command: "npx DC-M experiments media inspect PATH", status: "experimental", integration: "Metadata/frame planning route; does not imply connected vision inference." },
  { id: "interface.dashboard", group: "interface", title: "Dashboard", command: "npx DC-M interface dashboard", status: "implemented", integration: "Opens existing local HTML dashboard." },
  { id: "roadmap.provider.lifecycle", group: "roadmap", title: "Provider-neutral lifecycle supervisor", command: null, status: "planned", integration: "Manifest discovery exists; resident provider start/stop and adapter lifecycle are still coupled to TinyCharGRU." },
  { id: "roadmap.distillation", group: "roadmap", title: "Multi-teacher distillation and self-acquired materials", command: null, status: "planned", integration: "Needs provenance, permission, validation, budget, evaluation and rollback gates." },
  { id: "roadmap.external.state", group: "roadmap", title: "Direct external internal-state import", command: null, status: "runtime-limited", integration: "Requires a runtime exposing verifiable cache/state read-write semantics." },
]);

function listCapabilities() {
  return CAPABILITIES.map(item => ({ ...item }));
}

function renderCapabilities(items = listCapabilities(), language = "ja") {
  const labels = language === "en"
    ? { title: "DC-M capabilities (implemented access paths and explicit roadmap)", status: { implemented: "implemented", experimental: "experimental", planned: "planned", "runtime-limited": "runtime-limited" } }
    : { title: "DC-M 機能アクセス一覧（実装経路とロードマップを区別）", status: { implemented: "実装済", experimental: "実験", planned: "計画", "runtime-limited": "実行基盤依存" } };
  const rows = [labels.title, ""];
  for (const item of items) {
    rows.push(`[${labels.status[item.status] || item.status}] ${item.id} — ${item.title}`);
    if (item.command) rows.push(`  ${item.command}`);
    rows.push(`  ${item.integration}`);
  }
  rows.push("", language === "en" ? "Details: `npx DC-M capabilities show <id>`; JSON: `npx DC-M capabilities json`." : "詳細: `npx DC-M capabilities show <id>` / JSON: `npx DC-M capabilities json`");
  return rows.join("\n");
}

module.exports = { listCapabilities, renderCapabilities };
