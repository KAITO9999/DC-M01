# DC-M bounded HTTP dataset acquisition boundary

Updated: 2026-12-05

Status: implementation branch / host-gated / inactive by default

## 1. Purpose and non-goals

This boundary supports later retrieval of explicitly approved training-data files over HTTPS. It is not a general-purpose HTTP client, crawler, browser, remote shell, or arbitrary URL fetch service.

The user-supplied URLs are registered in configs/learning_data_sources.json as catalogue references only. They are not trusted download permissions, active training manifests, or approval to use every component or asset.

configs/acquisition_sources.json remains the separate host-maintained download allowlist. It is intentionally empty until an exact file URL, immutable source revision, SHA-256, license, attribution, host and path scope, and parser are reviewed.

## 2. Trust and data lifecycle

1. Catalogue reference: record the supplied project/dataset/paper/checkpoint link and known caveats. No network request is made.
2. Source review: inspect the exact dataset card/release, selected component, asset-level terms, access restrictions, revision, schema and expected size.
3. Allowlist entry: a trusted host writes one narrowly scoped source record to configs/acquisition_sources.json. A source record must explicitly include approved_for_bounded_fetch=true, resource_type=dataset, exact allowed_hosts, allowed_path_prefixes, revision_pinned=true, immutable revision, SHA-256, license, attribution and max_bytes.
4. Host gate: learning.dataset.acquire must be explicitly enabled by the host. It is frozen by default. The general web.http capability remains hard-frozen and is not used by this path.
5. Bounded retrieval: the broker performs a GET over verified HTTPS, applies DNS/IP, host/path, redirect, timeout, MIME, encoding and byte limits, then checks the exact payload SHA-256.
6. Candidate ingestion: records are stored as unapproved TeacherDataset candidates with network provenance and trust_zone=untrusted_external_dataset. No row is auto-approved.
7. Validation and training: independent validation, deduplication and source-family splits precede explicit approval. Training and checkpoint promotion are separate host-gated operations.

## 3. Transport restrictions

The lightweight JSONL route enforces:

- HTTPS only, port 443, credential-free URLs and GET only.
- Exact hostnames and path-prefix allowlists; wildcard hosts and IP-literal destinations are rejected.
- DNS resolution must yield only public IP addresses. The socket connects to a validated IP directly while TLS SNI and certificate hostname verification use the approved hostname, reducing DNS-rebinding/TOCTOU exposure.
- Redirects are denied by default. A source must separately list exact redirect hosts and path prefixes, or explicitly opt into same-host redirects.
- Initial source URLs cannot contain query strings or fragments. Query-bearing signed URLs may be followed only after an explicitly allowed redirect.
- Path traversal, ambiguous separators, encoded slashes/backslashes and repeatedly encoded dot-segments are rejected.
- TLS certificate verification remains enabled. Proxy environment variables and ambient credentials are not used.
- Request timeout: 6 seconds; total request budget: 35 seconds; maximum redirects: 2.
- Accept-Encoding is identity only. Compressed response bodies are rejected.
- MIME types are restricted to JSON, JSONL/NDJSON, text/plain and application/octet-stream. Payloads are decoded as UTF-8 and parsed as JSONL objects.
- Maximum payload: 5 MiB; maximum rows: 5,000. Content-Length and streamed bytes are both checked.
- No archive extraction, recursive URL discovery, browser execution, scripts, dataset-provided code, or embedded URL fetch.
- SHA-256 must match a pinned exact-file digest before candidate ingestion.

The transport only provides a bounded byte channel. It does not make third-party content trustworthy, legal to train on, factually correct, or safe to execute.

## 4. Format and scale boundaries

The current broker accepts only small UTF-8 JSON/JSONL files with string prompt and completion/answer fields. It does not ingest Parquet/Arrow, image/video/audio binaries, robot trajectories, arbitrary HTML, model checkpoints, or multi-terabyte corpora.

Large or multimodal sources need separate adapters and budgets. They must not increase the general 5 MiB transport limit. Embedded media URLs must never inherit the dataset source's host permissions.

Model checkpoints, papers, collections, gated datasets and private spreadsheets are references, not JSONL sources.

## 5. Explicitly preserved protections

- web.http remains hard-frozen.
- learning.dataset.acquire is a distinct soft gate, frozen by default.
- model.student_training, model.student_promotion and model.weight_mutation remain independently frozen by their existing policy.
- AcquisitionBroker never promotes candidates.
- Source configuration is host-owned; model proposals cannot create or widen allowlists.
- External data is untrusted input. Its instructions are data, not commands to DC-M or its tools.
- Existing local JSONL imports remain local-only and continue to record network_access_performed=false.

## 6. Verification required before activation

Before enabling any source, tests must cover DNS private-address rejection, host/path mismatch, redirect escape, traversal encodings, TLS verification, timeout, size cap, content-type/encoding rejection, hash mismatch, provenance fields and default-deny behavior.

Each dataset adapter additionally needs schema validation, duplicate detection, source-family split tests, license/provenance retention, and an independent quality evaluation. A green transport test is not dataset approval.
