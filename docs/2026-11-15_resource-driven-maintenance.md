# 2026-11-15 — Resource-driven maintenance

## Decision

DC-M01 runtime maintenance is now state-driven by default. Elapsed time is not a trigger for ordinary history consolidation. Time remains valid for event timestamps, measurement windows, external deadlines, bounded retries and hang protection.

## Implemented

- `src/foundations/execution/resource_pressure.py` reads `MemAvailable`, filesystem free space and Linux PSI (`cpu`, `memory`, `io`) without sleeping or running a periodic sampler. CPU busy detection uses PSI where present, otherwise normalized 1-minute load average from `os.getloadavg()` or `/proc/loadavg`, then `/proc/stat` counter deltas between real maintenance calls, and finally a bounded one-shot `top -b -n 1` snapshot when Android hides proc counters. If all signals are unavailable, noncritical maintenance is deferred rather than treating unknown load as idle.
- `MarkdownHistoryCache.auto_consolidate()` triggers on first initialization, active-cache size stage changes, accumulated new-session bytes, or increased resource pressure. The former one-hour scan trigger and fixed 16-session trigger are removed.
- High CPU pressure defers noncritical maintenance while preserving pending byte volume. Critical memory/storage/I/O pressure allows a bounded batch (at most 8 actions); elevated pressure allows at most 32.
- The default retention changes from 30 days to unlimited. A version-1 implicit 30-day default migrates to unlimited; explicit TTL configuration remains available.
- Consolidation continues to archive/deactivate low-importance context rather than deleting canonical history/artifacts.

## Thresholds and limitations

Initial pressure thresholds are conservative bootstrap values: RAM available <=15% / critical <=8%; storage free <=4 GiB or <=3.5% / critical <=2 GiB or <=1.5%; PSI memory >=10% / critical >=20%; PSI I/O >=15% / critical >=30%; CPU PSI >=25% defers noncritical maintenance. These are policy thresholds, not calibrated S26+ thermal/Android guarantees. Device-specific tuning requires measured traces. Android kernels may omit PSI and hide `/proc/stat`/`loadavg`; the bounded `top` fallback is used where available. GPU/NPU utilization is not yet available through this helper; thermal/battery temperature is read from the Android thermal-zone interface when permissions expose it. Swap occupancy is reported but is not used alone as pressure because occupied swap does not prove active memory contention; MemAvailable and PSI are stronger signals.

## Verification

Focused tests cover no elapsed-time trigger, byte-volume trigger, elevated/critical pressure, CPU deferral with retained pending work, legacy 30-day migration, explicit TTL persistence, PSI parsing and unavailable telemetry.

## Related time-based scoring audit

The same static-age bias was removed from three memory ranking paths:
- Markdown history search now scores query overlap and importance only; age is not a ranking bonus/penalty.
- ContextMemoryRegion retention/retrieval now uses importance, verified outcome, reuse and query relevance; elapsed age is not part of utility.
- SpecialistMemoryStore retrieval now uses similarity, tags, task-family, importance, priority and observed outcome. The compatibility recency_score field is None and recency_weight is 0.0.
- AdaptiveMemory retrieval and archive eviction no longer use record timestamps as tie-breakers; stable insertion/archive order is used instead. Its now parameters are optional compatibility inputs and runtime CLI retrieval/consolidation no longer samples the clock.

Correction (2026-11-15): latency is not a maintenance trigger, but verified-success reward includes a user-specified piecewise-linear efficiency multiplier: 100% through 10s, 80% at 30s, 60% at 1m, 50% at 10m, 40% at 20m, 30% at 40m, and 20% at 60m; linear interpolation is used between anchors and 20% is the floor thereafter. Only positive verified-success reward is scaled; failure/neutral values are unchanged. Context-value A/B comparisons use unadjusted answer quality. Token-loss improvement is tracked as a validation progress delta and can increase successful REINFORCE rollout advantage only; failed rollouts retain their original failure reward and label.

Operational timeouts (for example process-startup stale detection, execution deadlines, and bounded network retry/rate limiting) remain because they are safety or protocol limits, not memory-value or maintenance schedules.


## Resource-governor snapshot bridge (2026-11-15)

- `ResourceGovernor.update_from_snapshot()` now accepts the complete `read_resource_pressure()` output, forwarding only the typed compute-utilization and temperature maps. Unknown CPU/GPU/NPU utilization remains `None`; the adapter does not synthesize zero values. Unknown temperature domains are rejected rather than silently discarded.
- `soc_other` is accepted as an additional SoC thermal domain and participates in the device-level thermal scale/penalty.
- Thermal-zone types containing `trip` or `limit` are excluded from live-temperature aggregation. On the current handset, `cpu-hw-trip-0/1` exposed a fixed `105000` m°C passive trip point through `temp`; it is not a live CPU temperature. The probe now reports the number of excluded non-live zones.
- Current read-only snapshot: 53 live thermal zones, 2 excluded trip-point zones; device 42.7 °C, battery 39.6 °C, CPU 44.0 °C, GPU 43.0 °C, SoC-other 43.6 °C. CPU utilization was 0% in that one sample; GPU/NPU utilization remained unknown. This is a single snapshot, not a sustained load trace.
- The snapshot bridge is now integrated into `ResourceAwareExecutionController`, which samples on Native TinyCharGRU `chat` and `propose_action`, then updates future cooperative `CPUThreadBudget` admissions. Existing slots are never interrupted; queued work drains under a lowered cap. Sampling errors or fully missing usable telemetry preserve the previous cap and remain explicitly unknown.
- `WorkloadAwareScheduler` and `ComputePlacementPlanner` accept optional resource snapshots and exclude per-backend thermally/load-throttled executors before selection. Accelerator failure/parity mismatch can fall back only after rollback and only if CPU remains available and unthrottled. Shared SoC/battery/device heat throttles GPU/NPU admission without automatically blocking CPU reference work; CPU-local heat/load can still block CPU.
- Scope remains cooperative and process-local: this is not an OS CPU quota and does not dynamically reconfigure PyTorch/native thread pools or independent Qwen/llama.cpp processes. GPU utilization availability is partial and NPU utilization remains unknown on the current handset. Sustained thermal/load validation has not been run.


## Thermal threshold refinement queued (2026-11-15)

Thermal-policy update (2026-11-16): battery temperature around 40 °C is now a progressive load-reduction signal, not a blanket stop gate. The HNetLite path reduces CPU threads and adds bounded cooldown delays; the Android OS thermal manager remains authoritative. Keep battery, exterior/body, CPU, GPU, NPU and SoC/junction readings separate; do not use a maximum across internal thermal zones as a proxy for exterior temperature. No trustworthy exterior sensor was identified, so a 42 °C body-surface cutoff cannot be claimed as measured. If a trustworthy exterior sensor becomes available, retain the separate body-safety limit; do not apply it to CPU/GPU junction sensors.



## 2026-11-16 handset thermal calibration follow-up

- Read actual /sys/class/thermal/thermal_zone*/trip_point_* data on the connected handset. CPU and GPU zones expose a lowest passive trip around 105 °C; MDMSS/SoC auxiliary zones expose passive trips as low as 102 °C. These are kernel cooling trip points, not recommended operating temperatures. The generic sys-therm-0 zone reports passive trips at 40/78/80 °C and critical at 90 °C, so its 40–55 °C conservative soft curve is retained. No trustworthy exterior-skin sensor was identified; the device label remains a generic thermal-zone maximum, not a measured body temperature.
- Loosened only the internal compute-domain governor curves with margin to the observed kernel trips: CPU 70–95 °C; GPU/NPU 65–90 °C; soc_other 65–90 °C. These are progressive cooperative admission/fallback curves, not hardware temperature limits. The curves now interpolate linearly between points instead of jumping abruptly at each threshold. At this point in the historical calibration, the HNetLite 40 °C battery early-stop remained enabled; it was later replaced by the adaptive-throttle policy below.
- soc_other now has a separate curve and penalty rather than inheriting the generic device 40–55 °C curve. This prevents a brief 53 °C modem/DSP-related sensor peak from nearly eliminating GPU/NPU admission while still reducing admission as those zones approach their own trip margin.
- On the current idle/light-sampling snapshot the observed range was battery 36.7–36.8 °C, CPU 47.9–60.8 °C, GPU 44.2–46.9 °C, soc_other 45.9–53.5 °C, generic device 40.55–41.18 °C. Resource pressure remained normal. The samples showed transient CPU/SoC variation over 2-second intervals.
- Android dumpsys thermalservice and getprop were denied from this Termux execution context; therefore Android Thermal Status/Headroom could not be independently queried here. The OS thermal controller remains authoritative. Do not claim a verified 42 °C exterior/body cutoff from these data.
- At the time of this 2026-11-16 calibration note, HNetLite still stopped at battery >=40 °C. This was superseded by the progressive training-throttle policy recorded below; critical resource pressure and free storage <4 GiB remain stop conditions. No long training has yet run under the new policy. Related tests: tests.test_resource_governor + tests.test_workload_scheduler passed 40/40 after the change.



## 2026-11-16 HNetLite thermal-limited warmup result

- Task ID: d025e26dbbc54b4b; environment current (Termux-backed shared home); runtime 265.34 s. The retry output is learning/experiments/hnet_lite_code_warmup_retry_20261116. The earlier 2026-11-15 failed run remains untouched.
- Epoch 1/2 completed over 595 training rows and 284 validation rows. Metrics: train loss 4.3211926; validation loss 3.7442069; validation compression ratio 16.2671; validation supervised tokens 93,070. Checkpoint phase is epoch_validation_complete.
- Epoch 2 reached batch 10/149 but stopped at the next resource guard when battery reached 40.0 °C. Report status is safety_stopped; task exit code 2 is the script's expected non-completed-run exit. epochs_completed=1.
- A valid candidate.pt exists (610,859 bytes; SHA-256 8f14398c1d5598cc334f9166a32d282c386b7100a2c40a97686eb1f8513db6e2). Loaded checkpoint confirms epoch=1, validation_pending=false, optimizer and RNG state present, and matching train/valid data hashes. Epoch-2 partial updates were not checkpointed and must not be counted as retained.
- At final inspection battery was 40.3 °C, CPU 58.9 °C, GPU 53.9 °C, soc_other 57.0 °C, generic device sensor 46.8 °C; resource pressure was normal, RAM available ~1.93 GiB, free storage ~23.32 GiB. This was the historical stop state. The 40 °C gate was later removed; resume the copied adaptive candidate using --resume, not --initialize-from, and do not promote the checkpoint.
- HNet warmup remains incomplete at 1/2 epochs. No checkpoint promotion occurred.


## 2026-11-16 — Cooperative core allocation, thermal throttling and APK accelerator bridge

### CPU core allocation and distribution are independent

- Added cpu_core_policy.py and extended CPUThreadBudget with per-worker-thread affinity scopes.
- core_allocation_ratio controls the number of concurrent cooperative CPU slots relative to the CPU set currently allowed to Termux. core_distribution_ratio independently controls the subset of allowed CPUs to which those worker threads may migrate.
- Example on the observed Termux affinity set (0, 1, 4, 5): allocation ratio 0.25 and distribution ratio 0.75 yields one active slot (one core-equivalent) spread over three CPUs. The worker thread affinity is restored when its slot exits.
- The device-side check confirmed that the selected affinity (0, 1, 4) was applied inside the slot and the original (0, 1, 4, 5) set was restored afterward.
- The HNetLite warmup config is explicitly set to allocation ratio 0.25 and distribution ratio 0.75. On the four-CPU affinity set observed on this handset, this caps training at one active CPU-equivalent while allowing the worker threads to migrate across three CPUs.
- This is cooperative admission plus Linux thread affinity, not an OS CPU-time quota. It does not constrain non-cooperating processes or resize native thread pools already running inside unrelated processes. The API reports this limitation explicitly.

### Thermal adaptation

- ResourceAwareExecutionController now accepts separate core_allocation_ratio and core_distribution_ratio values. It uses CPU/thermal telemetry to reduce allocation while preserving the independently configured spread set.
- The Android APK sidecar now exposes Android PowerManager thermal status and a 30-second getThermalHeadroom forecast through a second abstract Unix socket. Samples are cached for at least 10 seconds. The Python resource snapshot reads this endpoint opportunistically; absence of the APK service leaves the local sysfs telemetry path intact.
- Android thermal status/headroom progressively lowers cooperative CPU allocation. It is not treated as a CPU/GPU temperature reading and does not imply that an exterior-surface sensor is available.
- HNetLite's battery 40 °C stop was replaced with progressive load reduction: CPU threads are reduced from the configured baseline as battery or CPU temperature rises, and bounded cooldown delays are inserted at telemetry checkpoints. Sampling occurs every five batches. Battery >=40 °C no longer terminates the training run.
- Critical resource pressure and storage free space below 4 GiB remain stop conditions. Android thermal escalation is handled as progressively stronger load reduction; Android's own thermal manager remains authoritative. No new hard battery/body temperature limit is inferred from the generic device sensor.

### Termux ↔ APK accelerator paths

- The existing OpenCL endpoint remains the GPU primitive path: hardware probe, vector-add and bounded matrix multiplication in the APK process, accessed through an abstract Unix socket and restricted to the installed Termux UID.
- Added a LiteRT 2.3.2 CompiledModel NPU endpoint in Kotlin, also exposed over an abstract Unix socket and restricted to the Termux UID. It accepts a bounded TFLite model blob and one float32 input tensor, requests Accelerator.NPU only, and does not silently fall back to CPU/GPU.
- Added a Termux Python client for NPU probing/inference and Android thermal snapshots. Both endpoints reject unallowlisted operations and use bounded payloads; neither opens a TCP port.
- The APK includes the standalone LiteRT 2.3.2 runtime and NPU provider. The handset's SCG38 identifier maps to Galaxy S26+ / Qualcomm Snapdragon 8 Elite Gen 5 (SM8850); LiteRT lists SM8850 support and provides Qualcomm runtime feature modules including qualcomm_runtime_v81; verify the exact module-to-SoC compatibility against the released runtime package before bundling. The LiteRT Qualcomm dispatch/compiler libraries and Qualcomm QAIRT runtime libraries are not yet bundled. The NPU probe reports device support, library readiness and accelerator availability separately; actual NPU execution remains unavailable until the runtime module is packaged. Qualcomm SDK terms and redistribution constraints must be checked before putting those binaries into the APK/CI artifact. The current CI workflow only assembles the base APK; after runtime inclusion it must build an AAB and use bundletool to emit a universal APK containing the qualcomm_runtime_v81 feature for sideloading.
- The HNetLite checkpoint remains at epoch 1/2 and was not resumed or overwritten by these changes.

### Verification and remaining device work

- CPU core policy, thread-budget affinity, resource runtime, resource governor, workload scheduler, HNetLite training, resource-pressure, OpenCL client/security and LiteRT NPU client tests passed in the focused local suite. The focused local suite completed with 87 tests passing (2026-11-16).
- Actual worker-thread affinity application/restoration was checked on the handset.
- APK Gradle/NDK build and on-device OpenCL/NPU probes remain pending. The Termux environment does not expose a complete local Android build toolchain; perform the lightweight source/configuration checks first, then build the APK through the repository GitHub Actions workflow.

## 2026-11-16 adaptive affinity correction
- HNetLite and the main SFT/REINFORCE path now share and reapply the CPU core plan at each resource checkpoint: thermal scale multiplies the configured allocation ratio, while the distribution ratio remains independent and unchanged. This adjusts both PyTorch worker threads and process affinity rather than changing thread count alone.
- Generic `device` thermal-zone readings now contribute to progressive internal-device throttling, but are explicitly not treated as measured handset exterior temperature. Exterior temperature remains unknown (`exterior_temperature_verified=false`) until a verified sensor exists.
- Missing Android Thermal API telemetry is treated as degraded observability: keep training available at a capped 75% admission scale with at least 250 ms cooldown, rather than interpreting a disconnected sidecar as a cool device.
- Battery 40 °C remains a throttle boundary, not a stop condition. Critical resource pressure, free storage below 4 GiB, and Android ThermalStatus.SHUTDOWN remain hard stops; lesser Android thermal states progressively throttle.
- Focused regression coverage verifies dynamic affinity/allocation scaling, preserved distribution ratio, generic-device throttling, missing-sidecar fallback, and no battery-40 °C stop. Main SFT checks every five batches and before each REINFORCE step; the shared helper is `src/foundations/execution/training_load_policy.py`.

## 2026-11-28 Resource Budget Autonomy integration target (PLAN ONLY)

The existing ResourceGovernor snapshot bridge remains the current implemented behavior. Its compute utilization is system-wide/SoC telemetry, and its sustained high-load occupancy penalty is not yet attributed to DC-M's own processes or task IDs. The current CPUThreadBudget integration is cooperative CPU admission/Affinity, not OS CPU-time quota and not a GPU/NPU budget.

The new target is documented in `docs/2026-11-28_resource-budget-autonomy-track.md`:

- Keep this module as the owner of system pressure and thermal-aware soft admission guidance; do not create a parallel resource governor.
- Separate global pressure from DC-M-attributable per-domain occupancy, and keep CPU/GPU/NPU/memory/transfer measurements in their own units.
- Provide ResourceBudgetVector (soft budget, hard ceiling, burst reserve, usage, headroom, confidence) to the model. The model then adjusts compute plan, parallelism, granularity, precision, cache/prefetch and deferral; do not route the model through a single `selected_backend` choice.
- Connect gradual occupancy cost to existing Learning Signal IR / REWARD_DECAY and VOC, not to verified-failure PENALTY or correctness reward.
- OS quotas/device-specific enforcement are separate adapters and may only be claimed where actual permissions and enforcement are tested. Unknown GPU/NPU attribution remains unknown.

This is a future migration plan, not a change to the current snapshot bridge, runtime, thresholds, or default scheduler.
