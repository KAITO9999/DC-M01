# 2026-11-28 — Embedding Representation / Dimensionality / cuVS Research Track

Status: **RESEARCH PLAN ONLY**. This track records candidates and evaluation gates. It does not change the active model, tokenizer, checkpoint, provider, inference route, or training configuration.

## 0. Priority labels

- **FIRST-CANDIDATE GROUP — CCE / FBTT-Embedding:** investigate both as the first implementation-backed candidates for embedding-table representation and compression. Keep their purposes distinct.
- **HIGH PRIORITY / INDEPENDENT TRACK — NVIDIA cuVS:** investigate as a separate vector indexing, quantization, and interoperability adapter track. Do not merge it into H-Net/NCM codec training or treat it as a model inference engine.
- **CROSS-CUTTING RESEARCH — dimensionality / early-capability retention:** investigate before widening Native model representations or promoting larger checkpoints.

## 1. Current DC-M baseline — evidence boundary

The repository currently implements the Native baseline in `src/ai/native/model.py` as:

- `nn.Embedding(vocab_size, embedding_dim)` with a conventional dense embedding table;
- one shared `nn.GRU(embedding_dim, hidden_dim)`;
- one text output projection `nn.Linear(hidden_dim, vocab_size)`;
- optional modality adapters, including an image patch input adapter, that feed the same GRU;
- optional `LatentExpertPool`, disabled by default in the inspected experiment config.

The inspected baseline config `configs/experiment.json` uses embedding_dim=32 and hidden_dim=64, with a 260-entry byte vocabulary in the ByteTokenizer baseline. The current Native checkpoint described by `docs/ACTIVE_PATH.md` is a small development fallback, not the final DC-M architecture. The Native Stage-A target documented in ACTIVE_PATH is embedding_dim=64 / hidden_dim=128 with warm transfer; it is a target/candidate boundary, not evidence that the larger model has been trained and promoted.

The configured resident provider in `configs/runtime.json` is `qwen35-memory`; ACTIVE_PATH describes TinyCharGRU as the Native fallback and Qwen as an external provider route. Keep configured provider state separate from the long-term Native architecture.

### H-Net / NCM implementation boundary

The master plan already has:
- P1-NCM for a learned hierarchical codec/generator/corruption-policy candidate;
- P4 parallel research for H-Net Byte/BPE segmentation and H-Net↔NCM interoperability.

However, the inspected `src/ai/duplex_inference.py` implementation named `NCMInferencePath` is currently a deterministic, difficulty-gated, multi-pass refinement adapter. Its code comments explicitly describe it as NCM-inspired, not a learned NCM model. It is not evidence that the NCM codec/generator from the research plan is trained. H-Net is a research/target track in the master plan, not a demonstrated active path in the inspected Native model source.

Do not conflate:
1. a planned/research architecture;
2. a runtime adapter carrying a similar name;
3. a trained and evaluated model capability.

## 2. FIRST-CANDIDATE GROUP — CCE and FBTT-Embedding

### 2.1 CCE — Clustered Compositional Embeddings

Paper: *Clustering the Sketch: Dynamic Compression for Embedding Tables* (NeurIPS 2023). Official implementation: https://github.com/thomasahle/cce

CCE combines codebook clustering with hashing/sketching and compositional embeddings. It is designed for embedding tables that must remain trainable during training, rather than only compressing a completed table after training. The repository also contains related implementations including ROBE, CompositionalEmbedding, TensorTrainEmbedding, and DeepHashEmbedding.

Investigate CCE first for:
- sparse/dynamic embedding-table updates;
- vocabulary or latent-code growth without allocating a full independent vector for every ID;
- whether hash/sketch composition causes harmful collisions between semantically distinct codes;
- update cost, lookup latency, and quality under continual vocabulary/codebook changes.

Important boundary: this CCE is **Clustered Compositional Embeddings**, not the unrelated NeurIPS 2023 interpretability method **Clustered Compositional Explanations**. CCE was primarily evaluated on categorical/recommendation embedding tables; its compression result does not establish semantic composition or language-model quality.

### 2.2 FBTT-Embedding — Tensor Train embedding compression

Paper: *TT-Rec: Tensor Train Compression for Deep Learning Recommendation Models* (MLSys 2021). Official implementation: https://github.com/facebookresearch/FBTT-Embedding

FBTT-Embedding factorizes large sparse embedding tables using Tensor Train cores and can cache frequently accessed rows in decompressed form. The paper reports strong compression on DLRM recommendation workloads. The repository is archived/read-only (2023-10-31), and its README reports testing with PyTorch 1.6+ and CUDA 10.1.

Investigate it as:
- a Tensor Train parameter-count and memory baseline;
- a comparison for CCE's compositional/hash-based representation;
- a candidate for large latent-code or modality-specific embedding tables if those tables become the actual memory bottleneck.

Compatibility risks:
- The implementation exposes `TTEmbeddingBag` / `TableBatchedTTEmbeddingBag`, not a proven drop-in replacement for DC-M's current `nn.Embedding` lookup semantics.
- It contains C++/CUDA extension code and an older CUDA/PyTorch build target; do not assume direct compatibility with Android/Termux, current PyTorch, or non-NVIDIA accelerators.
- TT factorization compresses table parameters; it does not itself create semantic concepts or solve latent-space alignment.

### 2.3 Why both are first candidates, but not immediate replacements

The current byte-token vocabulary is small (260 base entries), so compression of the present table alone may not repay additional lookup/decompression overhead. The value proposition changes if H-Net/NCM introduces larger learned code vocabularies, multi-level code tables, modality-specific tables, or long-lived memory embeddings.

Use two distinct evaluation lanes:
- **CCE lane:** trainability, dynamic updates, collision behavior, and sparse lookup.
- **FBTT lane:** parameter/memory compression, rank sensitivity, reconstruction/quality retention, and lookup/cache overhead.

Do not select a winner from compression ratio alone.

## 3. HIGH PRIORITY / INDEPENDENT TRACK — NVIDIA cuVS interoperability adapter

Official documentation:
- Product Quantization: https://docs.nvidia.com/cuvs/user-guide/api-guides/preprocessing-guide/product-quantization
- IVF-PQ: https://docs.nvidia.com/cuvs/user-guide/api-guides/indexing-guide/ivf-pq
- Python IVF-PQ API: https://docs.nvidia.com/cuvs/api-reference/python-api-neighbors-ivf-pq

cuVS provides GPU-accelerated vector quantization/compression and approximate nearest-neighbor indexing. Its PQ preprocessing can optionally enable `use_vq=True`: first assign a coarse VQ centroid, then quantize the residual with PQ. IVF-PQ combines coarse clustering and compressed PQ codes for approximate retrieval.

### 3.1 RobustiQ / VBLQ — hierarchical ANN index candidate

Paper: *RobustiQ: A Robust ANN Search Method for Billion-scale Similarity Search on GPUs*, ACM ICMR 2019, DOI: https://doi.org/10.1145/3323873.3325018  
Primary paper: https://users.monash.edu/~yli/assets/pdf/icmr19-sigconf.pdf

RobustiQ is an **index/search structure**, not a learned NCM codec quantizer. Its VBLQ index has three levels:
1. Global VQ partitions the vector space into K coarse regions.
2. First LQ subdivides each region using an n1-nearest-neighbor graph over VQ centroids and line-anchor points.
3. Second LQ subdivides each first-LQ region again, using n2 sampled neighbor nodes and a second set of line anchors.

The resulting index has up to K × n1 × n2 search regions without storing a full D-dimensional centroid for every subregion. The paper also uses PQ to encode the residual from the final anchor and an asymmetric-distance calculation to reduce lookup-table cost. Its reported VBLQ structure is therefore more than “run LQ twice”: it is a coupled index-construction, residual-encoding and query pipeline.

**DC-M boundary**
- Keep RobustiQ/VBLQ in this cuVS/vector-indexing track. Do not add it to the P1-NCM quantizer replacement list (BSQ/LGQ/LFQ), and do not replace NCM's multiscale residual-VQ levels with VBLQ.
- NCM residual-VQ encodes a sequence representation through learned coarse-to-fine residual levels. RobustiQ partitions a vector search space and routes ANN queries through index regions. Their VQ labels do not imply compatible objectives, tensors, training losses or code namespaces.
- The plausible connection is an optional index over a stable vector family: e.g. memory/evidence embeddings, a large NCM latent-vector collection, or (only if measured necessary) approximate candidate lookup for a very large NCM codebook. Preserve exact nearest-neighbor search as the reference and retain the source vectors/decoder path.
- Do not assume VBLQ prevents learned codebook collapse. It may improve search-region granularity/occupancy, but that is distinct from active-code ratio, dead-code ratio, perplexity and per-level residual usage.

**Prototype and acceptance order**
1. Implement a small CPU/reference VBLQ index from the paper equations, using synthetic and project-owned vectors; compare against exact search and the existing VLQ reference where available.
2. Measure whether candidate pruning actually reduces distance work while meeting recall@k and downstream retrieval-quality gates.
3. Only then evaluate a compatible GPU implementation or adapter. cuVS is CUDA/NVIDIA-centered; current Android/Qualcomm acceleration is not assumed.
4. For NCM-codebook lookup, first benchmark exact search after the canonical NCM codec exists. Add VBLQ only if codebook size and measured lookup cost justify ANN approximation; never make approximate lookup the only correctness path.
   - Training-time NCM codebook lookup is not the initial target: codebook vectors can move during optimization, making a prebuilt ANN index stale, while approximate assignments can alter residual targets/gradient behavior. Consider frozen-codec inference only, with exact reranking and periodic index-freshness checks; per-level residual codebooks require separate representation identity.

**Implementation difficulty estimate (inference, not a measured DC-M result)**
- Paper-faithful CPU prototype: **medium** — VQ centroid graph, two LQ assignment stages, λ estimation, residual/PQ encoding and query traversal are well-defined but require careful boundary/degenerate-edge handling.
- Production GPU implementation: **high** — requires efficient batched graph/anchor construction, fused distance/ADC kernels, memory-layout tuning and recall/latency parity tests.
- NCM integration: **medium-high**, and conditional — the index itself is separable, but representation/version identity, residual-level semantics, index rebuilds and approximate-vs-exact lookup validation must be defined. If NCM's codebook is small, exact lookup may be simpler and faster.
- **Dynamic-width lifecycle impact:** Native/embedding width expansion is already an independent DC-M research track. An index built for width D is invalid for width D′, even if the old coordinates are function-preserved. Treat every expansion/projection change as a representation-version transition: retain the old index for the old checkpoint/width, build and validate a new index for the expanded representation, then switch readers only after validation. During transition, route queries only to a matching-width/version index or exact search; do not zero-pad/truncate and assume semantic compatibility. Measure rebuild time, temporary double-memory, migration coverage and old/new retrieval alignment. Frequent width changes raise index lifecycle/migration difficulty to **high**.

The paper reports 2–3× speedup over Faiss with better query accuracy on SIFT1B/DEEP1B under its own GPU setup; these results are not directly transferable to DC-M or Android. The paper/publisher material reviewed here did not expose a verified official RobustiQ source-code repository, so the first prototype should be treated as a paper reimplementation unless a source implementation is independently located.

### Intended DC-M role

Treat cuVS as an **optional vector-space indexing / compression backend behind a model-neutral adapter**, not as:
- an inference engine for H-Net, NCM, GRU, or Qwen;
- a universal conversion between unrelated latent representations;
- a replacement for the Native GRU, H-Net, or NCM codec;
- a second canonical memory or placement ledger.

The adapter should accept typed vector records and preserve at least:
- producer/model/checkpoint fingerprint and representation version;
- representation family (Native hidden/embedding, H-Net chunk/latent, NCM level/code embedding, memory/evidence vector);
- dimensionality, dtype, normalization, distance metric, and modality;
- granularity/level/chunk boundaries and source/evidence references;
- lossy-compression metadata, codebook/index version, and reconstruction/refinement path.

H-Net and NCM code IDs are not automatically comparable vectors. Cross-format retrieval requires either:
1. separate indexes per representation space with explicit query routing; or
2. a trained/validated alignment projection using paired representations and a shared metric space.

Never compare raw vectors from different model versions or latent spaces merely because their dimensions happen to match. Preserve the native representation and decoder path; cuVS retrieval should return references/candidates, not silently replace source state.

### Why this is separate and high priority

This track can provide a common retrieval/lookup surface for several inference and representation formats while allowing each format to keep its own internal state semantics. It therefore belongs beside, not inside, the H-Net/NCM codec track.

The first prototype should use a single representation family and a CPU exact-search reference. Then compare:
- exact search vs cuVS IVF-PQ / other suitable cuVS indexes;
- recall@k, ranking stability, and downstream task quality;
- build/update time, query latency, transfer/synchronization cost, GPU memory, and index size;
- VQ→residual-PQ reconstruction quality vs plain PQ;
- behavior under representation-version changes and index rebuilds.

Platform boundary: cuVS is CUDA/NVIDIA-GPU centered. Do not assume it runs on the current Android/Qualcomm phone or that it accelerates Native inference there. Initial integration target is a compatible NVIDIA CUDA host; CPU reference/fallback remains mandatory.

## 4. Dimensionality problem — distinguish the mechanisms

The phrase “curse of dimensionality” is often used for several different phenomena. Do not treat them as one diagnosis.

### 4.1 Classical statistical/geometric curse

Increasing ambient dimension can increase sample requirements, make data sparse, and weaken distance discrimination. But deep-network representations often occupy a much lower intrinsic-dimensional manifold than their raw width suggests. NeurIPS 2019 work found that representation intrinsic dimension can be orders of magnitude below layer width and changes across layers.

### 4.2 Width-expansion / Subspace Trap

*Escaping the Subspace Trap: The Role of Optimizer Geometry in Model Width Expansion* (ICML 2026, PMLR 306) studies widening a pretrained seed model while preserving its existing function. It reports that continual-pretraining updates can remain trapped in a low-dimensional subspace aligned with the initialization, leaving newly added dimensions underused. The paper attributes this partly to optimizer update geometry: element-wise adaptive optimizers can remain confined, while more isotropic update geometry can activate new dimensions.

This is not exactly “the old capability disappears when dimensions increase.” It is a related failure mode: the expanded model may preserve old behavior yet fail to exploit its new capacity. Separately, a non-function-preserving expansion or poorly mapped checkpoint can damage old behavior directly.

### 4.3 Early curriculum can establish a useful low-dimensional readout

*The curriculum effect in visual learning: The role of readout dimensionality* (PLOS Computational Biology, 2026; DOI 10.1371/journal.pcbi.1014553) reports that easy-to-hard sequential training improved generalization in its visual-perceptual task. Early easy training established a lower-dimensional readout subspace; the paper reports that the influential readout neurons were largely set early and that later hard learning could reuse that subspace. The result is task/domain-specific and should not be generalized automatically to code or language learning, but it directly motivates a DC-M ablation.

NeurIPS 2019, *Intrinsic dimension of data representations in deep neural networks*, also reports that learned representation intrinsic dimension can be much smaller than layer width and that the last hidden layer's intrinsic dimension predicts test accuracy.

### 4.4 Intentionally coarse / rough learning methods worth testing

“Rough” should mean **restricted representational capacity or coarse resolution**, not low-quality labels, corrupted ground truth, or arbitrary noise.

1. **Easy-to-hard curriculum:** begin with simple, high-signal tasks; gradually introduce harder cases. Track whether early task order changes effective rank and transfer.
2. **Nested Dropout:** randomly truncate nested suffixes of representation dimensions so early dimensions must remain useful when later dimensions are absent. This is especially relevant to ordered latent dimensions and variable-width representations. The existing P1-NCM plan already mentions Nested Dropout; reuse that track rather than creating a duplicate mechanism.
3. **Low-dimensional readout/bottleneck:** initially constrain the readout or projection to a small subspace; later allow controlled expansion. Compare frozen, softly regularized, and gradually unfrozen subspaces.
4. **Function-preserving width expansion:** preserve the old model's function when adding dimensions, then separately test whether the new dimensions become active. Function preservation alone does not guarantee that they will learn.
5. **Controlled corruption/noise:** use fixed, typed corruption schedules as a separate robustness objective. Do not confuse this with adding random noise to token IDs or degrading the target labels.
6. **Rank/effective-dimension regularization:** measure and, if justified, constrain effective rank rather than assuming nominal width equals useful capacity.

## 5. DC-M-specific investigation sequence

### R0 — Establish the true baseline
- Record exact active checkpoint, tokenizer, vocabulary size, embedding_dim, hidden_dim, optimizer, initialization, curriculum, and model/provider route.
- Separate the configured external provider from Native candidate checkpoints.
- Evaluate the same task suite at each baseline width with matched data, seeds, token/compute budget, and optimizer.

### R1 — Preserve early capability while widening
- Train a small-width seed on the initial generalizable task family.
- Expand embedding/hidden width using an explicitly documented mapping.
- Measure function/output preservation before further training.
- Continue training with at least two optimizer geometries; inspect whether added dimensions receive non-trivial updates and encode new task information.
- Track old-task retention and new-task acquisition separately.

### R2 — Compare deliberately coarse learning
Ablate:
- ordinary mixed curriculum;
- easy→hard sequential curriculum;
- nested dropout / prefix-width training;
- low-dimensional readout bottleneck;
- bottleneck followed by gradual unfreezing;
- function-preserving expansion with and without optimizer changes.

Measure:
- old-task retention / forgetting;
- unseen-task transfer and sample efficiency;
- effective rank and local intrinsic dimension;
- per-dimension activation, gradient/update norm, and contribution to readout;
- calibration, stability across seeds, and representation alignment;
- latency, memory, and compute.

### R3 — CCE / FBTT comparison
Use a synthetic or real token/code table large enough for compression to matter. Compare dense `nn.Embedding`, CCE, FBTT/TT, and a simple factorized baseline. Use the same model, data split, and optimizer budget. Measure lookup/update throughput, peak memory, compression, quality, collision/reconstruction behavior, and checkpoint compatibility.

### R4 — cuVS adapter prototype
Only after a stable vector record contract exists:
- CPU exact-search baseline;
- one representation family;
- cuVS index/quantization adapter;
- explicit versioning and index invalidation;
- then H-Net/NCM cross-space alignment as a separate experiment.

### R5 — Shared-backbone width and multimodal latent sweep (2026-12-08)

- Evaluate width/depth/head combinations at the planned **20M seed**, intermediate scale and **350M main target**; treat **1B as a hard ceiling**, not a required scale. Report inference-resident parameters separately from training-only encoders/decoders.
- Use both parameter-matched and compute-matched comparisons. Include the existing dense baseline, the planned width-expansion path, and at least one smaller-width model with additional depth or improved sequence efficiency where practical.
- Measure nominal embedding/hidden/latent width separately. Track effective rank, participation ratio, covariance spectrum, per-dimension activation/gradient/update norm, dimension utilization, old-task retention, new-task gain and cross-modal alignment.
- Keep distinct representation families for text/code, 2D image, realistic 3D, anime-style 3D and video. Test whether shared dimensions are genuinely reused across modalities or whether modality-specific subspaces are needed; measure negative transfer and representation interference.
- Color/pixel precision is not latent width. Do not force RGB16 as the universal visual input/output contract. Evaluate color space, gamut, HDR/range, alpha and variable precision while preserving source metadata and round-trip fidelity.
- 3D geometry/topology/material/pose/camera and video time/motion are typed structure, not merely extra image channels. Test their adapters against a shared latent contract without flattening away structural constraints.
- Increase width only when new dimensions become active and provide measurable capability gains at acceptable latency/memory. If the old capability survives but new dimensions remain inactive, test optimizer geometry, curriculum, Nested Dropout and gradual readout unfreezing before widening further.

## 6. Adoption gates

- No replacement of the active embedding layer based only on compression ratio.
- No widening/promotion unless old-task retention and new-task gain are both measured on independent holdouts.
- No claim that increased nominal dimensions equal increased effective representational capacity.
- No mixing H-Net/NCM/Native vectors without explicit representation metadata and validated alignment.
- cuVS remains a separate optional integration track until end-to-end retrieval quality, memory, latency, and platform compatibility are verified.
- CCE and FBTT remain candidates until DC-M-specific tests demonstrate a quality/resource advantage over dense embedding lookup.
