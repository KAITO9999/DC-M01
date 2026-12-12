# DC-M01 GRU-native unified visual model rebuild proposal

> **2026-11-28 superseding architecture notice:** this file is a historical/candidate visual-model track. Its original single-GRU requirement and Qwen-retirement steps are superseded by docs/2026-11-28_unified-inference-architecture.md. Keep the GRU path as a measured candidate/specialist; it is not the whole DC-M architecture or a required universal core. The upper UICL layer composes independently validated methods under the Dynamic Memory / Spatial World contract.

Date: 2026-11-11  
Status: research/design proposal with implementation amendment (2026-11-11 13:37Z).

## User architecture correction — historical decision (2026-11-11; superseded)

The original decision required one TinyCharGRU recurrent core shared across text, source code and visual patch streams. That decision remains useful as the baseline/candidate recorded by this plan, but it is not a permanent system-wide restriction. Current model topology is selected by the higher-level UICL architecture using quality, generalization, resource and integration evidence. SpatialGRU/ConvGRU and alternative recurrent structures remain candidates only when their independent evaluation justifies them.

## 1. Historical target decision — GRU-first visual candidate (superseded system-wide)

This proposal originally explored moving the visual candidate away from Qwen3.5-0.8B / llama.cpp toward one native, GRU-first multimodal model. Under the current UICL target this is one candidate visual route, not the system-wide model foundation. Its intended capabilities were:

- image perception and structured recognition;
- line-art interpretation, region segmentation and paint-bucket colorization;
- layer-aware conversion and editing;
- image construction/generation;
- later, temporally coherent animation.

Within this GRU-first candidate, modality-specific input/output operators were intended to share one learned recurrent state and weight set. UICL does not require this topology; other model/method combinations remain eligible when matched quality, generalization and resource gates justify them.

The desired visual representation is not primarily an RGB image to be iteratively denoised. It should model what an artist is drawing: contours, enclosed regions, object/part identity, palette assignments, layer order, shadow/highlight and spatial relationships. Noise/corruption can be used as an auxiliary robustness objective, not as the defining generation mechanism.

This is a direction change from the Qwen recurrent-conversion track. The earlier Qwen conversion design should be treated as superseded for the main model, not silently mixed into the new architecture.

## 2. Findings in the current repository

### Reusable assets

- `src/foundations/graphics/scene_graph.py` already provides a language-independent graph for text, 2D paths, 3D meshes and animation tracks. It validates and serializes nodes and exports basic SVG. It is a data contract, not a trained generator.
- `src/ai/native/model.py` provides a working TinyCharGRU baseline, explicit GRU state stepping, cached prefix inference and an optional experimental latent-expert pool.
- `src/ai/native/train_sft.py`, `src/ai/native/learning_jobs.py`, `src/ai/native/teacher_data.py` and `src/ai/native/acquisition.py` provide pieces of a training/teacher-data workflow.
- `src/ai/native/lightweight_web_search.py` and `src/ai/native/web_search_policy.py` provide a narrow query-only search route.
- `src/adaptive_scene_sampler.py`, `src/media_observation.py` and `src/media_snapshot.py` are reusable media/scene utilities, but they do not amount to a learned visual encoder.

### Current limitations

- The active TinyCharGRU checkpoint is a tiny character-level numeric-task experiment: vocabulary 26, embedding 32, hidden width 64, and an old task split of 80 training / 20 validation examples. It is not an image model, general language model or reusable visual checkpoint.
- The current model has no learned image encoder, image tokenizer, spatially recurrent visual core, trained layer decoder or image renderer integration.
- The existing scene graph stores visual structure, but no learned model currently predicts it.
- `configs/acquisition_sources.json` currently has an empty source list.
- External data acquisition is not active: `web.http` is hard-frozen, while `web.search.readonly` is a constrained fixed-host query-only exception. Search availability does not imply permission or capability to download arbitrary image data.
- Training and weight promotion are frozen by default and must remain gated by validation.

### Qwen-specific or Qwen-bound assets

Likely Qwen retirement candidates after replacement:

- `configs/model_profiles/qwen35-memory.json`
- `src/qwen35_cache.py`
- `src/qwen35_state.py`
- Qwen-specific branches and naming logic in `src/ai/native/recurrent_conversion.py`
- `tests/test_qwen35_*.py` and Qwen-specific quantization / conversion documentation.

Potentially generic components that must **not** be deleted solely because they were used by Qwen:

- provider interfaces, memory runtime, Duplex/NCM task scheduling and common tool interfaces;
- feature-freeze and safety boundaries;
- `src/foundations/graphics/scene_graph.py`;
- shared training, data provenance, benchmark and checkpoint transaction logic;
- generic llama.cpp adapters until a dependency audit proves they are unused.

The Qwen 0.8B size and tokenizer/architecture constraints should not define the new model's parameter count or vocabulary. Choose capacity from task complexity and measured Android memory/latency, not by inheriting 0.8B.

## 3. Research review and what to borrow

### A. Anime production layers — highest relevance

**Workflow-Aware Structured Layer Decomposition for Illustration Production** (arXiv:2603.14925, 2026-03-16) decomposes anime illustrations into production-oriented layers: line art, flat color, shadow and highlight. The paper argues that object-only masks do not capture the functional layers used by artists. Its line art defines structural topology and boundaries; flat color defines local region color; shadow and highlight are separate rendering functions.

**Decision:** use the four-layer representation as a primary visual target and annotation schema. Do not copy its DiT/diffusion backbone. The paper's dataset is described as a newly constructed workflow-simulated dataset, but its public availability and reuse terms have not been established here. The research paper is a method reference, not an assumed downloadable training corpus.

Paper: https://arxiv.org/abs/2603.14925  
Code link named by the paper: https://github.com/zty0304/Anime-layer-decomposition (repository availability was not confirmed in this audit).

### B. Paint-bucket coloring and semantic region matching

**Paint Bucket Colorization Using Anime Character Color Design Sheets** (arXiv:2410.19424, 2024-10-25) separates keyframe coloring from propagation to consecutive frames. It uses segment parsing, inclusion matching, color warping and semantic color design sheets. This is a much closer match to the desired "understand the enclosed areas, then fill the right areas with exact colors" behavior than generic text-to-image denoising.

The PaintBucket-Character v2 page reports 11,345 training and 3,000 test 3D-rendered frames (about 3 GB). The separate 200-image hand-drawn test set is not distributed because of copyright issues. The repository's source-code license is S-Lab License 1.0, which restricts use to non-commercial purposes. The dataset's own precise use terms should be checked before any acquisition or training; a code license is not automatically a data license.

Paper: https://arxiv.org/abs/2410.19424  
Code and dataset instructions: https://github.com/ykdai/BasicPBC  
Dataset README: https://github.com/ykdai/BasicPBC/blob/main/dataset/README.md

**Decision:** treat it as a candidate benchmark / research reference, not automatically as a freely reusable dataset. Its semantic palette and segment-inclusion ideas are valuable even if the assets cannot be used.

### C. Gap and fill-boundary assistance

**No Pixel Left Behind: Filling Gaps in Anime Colorization** (arXiv:2609.00800, 2026-09-01; CHI 2026) addresses tiny unfilled gaps left by paint-bucket operations. It predicts appropriate colors from surrounding flat-color regions and is designed to assist, not replace, an artist's coloring workflow.

**Decision:** add gap detection and boundary leakage tests to DC-M01's colorization tasks. This should be a small spatial repair ability, not the main image generator. The paper's image assets should not be assumed reusable.

Paper: https://arxiv.org/abs/2609.00800

### D. Recurrent spatial reasoning

**2D Spatial Reasoning with Adaptive Neural Cellular Automata** (arXiv:2610.08518, 2026-10-06) performs repeated reasoning updates over a 2D grid. Its adaptive/deformable neighborhood lets cells select spatial evidence based on the task. This is useful inspiration for preserving topology and propagating relationships across an image. It is not itself an anime image generator or a GRU language model.

**ST-GRU PredRNN-V2** (arXiv:2610.18645, 2026-10-13) replaces spatiotemporal LSTM cells with GRU-style update/reset gating for video prediction. It reports simpler recurrent cells and lower LPIPS than one comparator, but does not beat the original ST-LSTM on all reported measures. It is a recurrent-design reference, not proof that GRU is universally better.

Papers:
- https://arxiv.org/abs/2610.08518
- https://arxiv.org/abs/2610.18645

**Decision:** retain TinyCharGRU's one GRU. Preserve the 2D grid by attaching explicit X/Y position and neighborhood metadata to ordered patch embeddings. The sequence order is an implementation detail; it must not discard region adjacency or contour topology. Do not add a ConvGRU/SpatialGRU as a second recurrent core.

### E. Coarse-to-fine visual representation without mandatory denoising

**DenseAR: Next-Dense-Stride Prediction for Multimodal Autoregressive Visual Modeling** (arXiv:2607.09892, 2026-07-10) predicts sparse positions in one latent grid first, then progressively denser positions. It uses a single backbone for multiple visual tasks. This is a useful strategy for going from global layout to local detail without a large stack of separately scaled image tokens. Its published model is Transformer-based, and its GitHub repository still described the training/inference code as "coming soon" when checked.

Paper: https://arxiv.org/abs/2607.09892  
Repository: https://github.com/uw-cig/DenseAR

**Channel-wise Vector Quantization (CVQ) / Channel-wise Autoregressive Generation (CAR)** (arXiv:2605.26089, revised 2026-06-01) represents visual detail by channels and predicts global structure before progressively finer detail. It uses a Transformer backbone, so the architecture should not be copied wholesale. The channel-wise and nested-dropout ideas are candidates for training targets and ordered representation. The public code repository has an MIT license; that does not grant rights to unrelated image datasets.

Paper: https://arxiv.org/abs/2605.26089  
Code: https://github.com/songweii/CVQ

**Decision:** use a single shared visual state with coarse-to-fine supervision. Compare spatial-grid and channel-wise target layouts experimentally. Do not introduce a diffusion decoder merely because one of the reference papers uses one.

## 4. Proposed model: one shared TinyCharGRU with spatially structured visual I/O

A modality-specific input projection is allowed, but all perception, scene interpretation, transformation and generation must update the same learned recurrent core.

### Input

- Image: RGB, edge/contour and optional alpha channels become a low-resolution 2D feature grid. Coordinates and scale information remain explicit.
- Text: a new language tokenizer / byte-capable token embedding feeds the same latent scene workspace. The old 26-character vocabulary is not suitable.
- Structured hints: reference palette, line mask, color sheet, pose or user edits are represented as typed tokens/fields, not hidden in prompt text.

### Shared recurrent state

The existing TinyCharGRU remains the only recurrent module:

1. A lightweight trainable image stem converts pixels into patch embeddings. This is an input adapter inside the same model, not an external vision model.
2. Patch embeddings are ordered consistently and receive explicit 2D position information. Region adjacency, contour boundaries, object identity and layer order are supplied as structured targets/features rather than erased by flattening.
3. The existing single nn.GRU processes text tokens, code tokens or visual patch tokens. Cross-modal continuation may pass the same GRU hidden state between compatible input adapters.
4. A shared latent scene state represents geometry, semantic parts, material/color and layer relations. All modalities write to and read from this same state.
5. Any future adaptive-neighborhood behavior must be implemented as a non-recurrent input/feature adapter or an operation around this same GRU, never as a second GRU or separate recurrent model.

No Transformer backbone and no separate language/image generator are required for the first native implementation. Learned modality input/output heads remain components of one jointly trained model.

### Output

The model predicts a structured drawing representation, reusing/extending `SceneGraph`:

- closed/open contours and Bézier paths;
- region masks / region IDs and containment / adjacency;
- object/part identity and coordinate relations;
- palette entries and per-region color assignment;
- explicit line-art, flat-color, shadow and highlight layers;
- z-order / occlusion and optional depth/pose;
- optional stroke width, pressure, texture and brush parameters.

A deterministic renderer turns these predicted paths, masks and layers into PNG/SVG/frames. The renderer is not a second learned image generator. The model may additionally predict compact local color/texture fields where vector primitives alone look too rigid.

### "Natural / organic" anime appearance

Do not reduce the output to primitive circles and rectangles. The representation needs:

- smooth Bézier contours with controlled local irregularity;
- line-width variation and joined strokes;
- semantic region-aware fills;
- separate cel shadows and highlights;
- layered occlusion and small texture/stroke parameters;
- consistent object/part identities and palette mapping.

The goal is a learned drawing/painting program that can produce a raster image, not a static scene graph with generic geometric shapes.

### Noise use

Noise, compression artifacts, missing contour segments or slight corruption can be introduced during training to teach robust perception and gap repair. It is auxiliary corruption augmentation. The main generation target remains scene structure → layer/region program → rendered image, rather than repeated RGB denoising.

## 5. Training plan

### Phase A — exact synthetic spatial curriculum

Build a local renderer/generator for vector scenes. Because the renderer knows the source program, each sample can have exact labels:

- contour paths and topology;
- region masks and connected components;
- palette and region-to-color assignment;
- layer order, occlusion and depth;
- object identity, relative position and containment;
- SVG / raster pairs and round-trip render checks.

Start small (e.g. 64×64 or 96×96) and measure. Generate multiple object classes, nested regions, overlapping shapes, open contours, tiny gaps, shadows and highlights. Use procedural variation so the model cannot solve the task by memorizing a few fixed layouts.

### Phase B — visual parsing and paint-bucket conversion

Train image → structured scene/layers, line art → region masks, and line art + color sheet → exact flat-color map. Include explicit error cases: open contours, touching regions, narrow gaps, occlusion, ambiguous color labels and palette mismatch.

### Phase C — reconstruction and conversion

Train structured scene → rendered image and image → structured scene together. Add cycle consistency:

- image → scene → render should preserve the source structure;
- scene → render → scene should preserve IDs, topology and palette;
- recolor/relight should alter only the specified layers or regions.

### Phase D — unified text/image generation

Text or sketch → shared scene state → the same layer-aware drawing representation. The same model should also accept an image and issue a modified scene state for edits. This phase is the point at which "understanding" and "generation" become two directions through one model rather than separate applications.

### Phase E — animation

Only after still-image structure is stable, add frame-to-frame GRU state, optical flow / motion vectors, occlusion tracking and consistent character part IDs. LinkTo-Anime is a possible motion/occlusion data candidate, subject to verifying its license and download terms.

## 6. Data acquisition and provenance

### Start with self-generated exact data

This gives large, legally controlled training sets with perfect masks, coordinates, color values, region identity and layer order. It is the first data route, not a fallback.

### Then add cleared external material

Potential candidate families:

- PaintBucket-Character 3D-rendered examples, conditional on checking the dataset-specific license and use restrictions;
- LinkTo-Anime motion/occlusion sequences, conditional on the dataset license;
- user-owned or commissioned layered illustrations;
- CC0 / public-domain / explicitly ML-permitted layered or line-art material, checked asset-by-asset.

Manga109 should not be treated as an unrestricted training pool; its terms are academic-use constrained. Artist-uploaded web images and search-result thumbnails are not automatically training data.

### Dataset manifest

Every sample should carry at least:

- source URL / source identity and capture date;
- source license and exact license version;
- allowed purpose (train / validation / evaluation / reference-only / rejected);
- author/rights-holder and attribution text when required;
- file hash, dimensions, format and dataset revision;
- annotation schema and annotation origin (synthetic / author / manual / model-proposed);
- approval status and reviewer evidence.

Training ingestion must reject unknown-license and rejected records. Do not promote unreviewed web downloads or teacher-generated annotations automatically.

### Web path

The present `web.search.readonly` route is only a query-search exception. It cannot be treated as general image scraping or bulk dataset downloading. A future acquisition route needs a separate narrow capability with domain allowlists, bounded downloads, content hashing, license metadata, duplicate checks and explicit dataset promotion. Keep arbitrary outbound HTTP frozen. First implement local synthetic generation and provenance validation; then request/enable only the approved acquisition capability.

## 7. Qwen production-retirement and test/teacher retention sequence (supersedes the original 2026-11-11 steps)

Qwen is expected to leave the resident production inference path after a native DC-M recipe passes the integrated acceptance gates. It may remain as an isolated test/reference/teacher model after retirement; retirement does not mean immediate artifact deletion.

1. Record an inventory and SHA-256 manifest for Qwen-specific weights, tokenizer, mmproj, profile, runner, tests, licenses/terms and data lineage.
2. Keep the current repository/branch baseline and unrelated dirty worktree changes intact. Do not reset, stash, commit or publish unrelated work as part of this migration.
3. Establish and evaluate BLT-D, NCM-conditioned BLT-D, H-Net+NCM and other justified native candidates against fixed task suites and independent evaluators.
4. Add/complete the UICL deterministic orchestration contract, then train its strategy policy only after method APIs and verified traces stabilize.
5. Migrate resident production inference only after quality, modality coverage, latency, memory/thermal, reliability, state restore, tool/memory integration, security and rollback gates pass. Disable Qwen as automatic user-facing fallback at this point.
6. Preserve a separate opt-in Qwen test/teacher route only when its regression/reference value and output-use rights are confirmed. Isolate its weights, config, network/API permissions and credentials from production inference.
7. Archive hashes, licenses, test fixtures and provenance. Remove only unused Qwen-specific runtime pieces after dynamic callers, provider registry, CLI, subprocesses, tests, persisted schemas and external integrations are audited. Keep generic provider interfaces and shared foundations.

Qwen teacher output is candidate material, not ground truth. Any training use requires explicit rights review, provenance, independent verification, approved split assignment and human approval where required. The existing TinyCharGRU checkpoint remains its own lineage and must not be represented as a converted or trained visual model.

## 8. Acceptance tests

A phase is not complete because it compiles. Evaluate:

- contour precision/recall and boundary F1;
- connected-component topology and region IoU;
- exact palette / region-color agreement;
- line-color boundary leakage and tiny-gap rate;
- shadow/highlight layer leakage;
- object-part identity, containment and relative-position accuracy;
- image ↔ scene ↔ render round-trip fidelity (PSNR/SSIM/LPIPS as supplemental signals);
- style coherence reviewed by humans on held-out characters/artists;
- temporal identity and occlusion consistency for later animation;
- model parameter count, peak RAM, latency, thermal/power cost and quality per resource.

Split by character/asset/source before training. Near-duplicate frames or adjacent animation frames must not leak across train and validation. Keep a locked holdout set.

## 9. First implementation slice

The first code change should not be a wholesale rewrite. Use a test-first slice:

1. Extend the scene schema with explicit layer, region, palette, contour and z-order semantics, with round-trip and validation tests.
2. Add a deterministic renderer for those nodes and golden-image tests.
3. Extend the existing TinyCharGRU with visual patch I/O and train it on synthetic 2D grids to predict region/contour/layer targets through the same GRU.
4. Generate a synthetic dataset and verify exact labels.
5. Only after this proof works, connect the model to provider/runtime and create the controlled web-data ingestion route.

This produces an observable image/space capability early, before spending resources on a large unstructured training corpus.

## 10. Reference list

- Zhang et al., *Workflow-Aware Structured Layer Decomposition for Illustration Production*, 2026: https://arxiv.org/abs/2603.14925
- Dai et al., *Paint Bucket Colorization Using Anime Character Color Design Sheets*, 2024: https://arxiv.org/abs/2410.19424
- Kono et al., *No Pixel Left Behind: Filling Gaps in Anime Colorization*, 2026: https://arxiv.org/abs/2609.00800
- *2D Spatial Reasoning with Adaptive Neural Cellular Automata*, 2026: https://arxiv.org/abs/2610.08518
- van Haren et al., *ST-GRU PredRNN-V2*, 2026: https://arxiv.org/abs/2610.18645
- Park et al., *Next-Dense-Stride Prediction for Multimodal Autoregressive Visual Modeling*, 2026: https://arxiv.org/abs/2607.09892
- Song et al., *Channel-wise Vector Quantization*, 2026: https://arxiv.org/abs/2605.26089


## 2026-11-13 first implementation slice status

The first structured-visual slice has progressed beyond the original SceneGraph-only proposal:

- `src/foundations/graphics/scene_graph.py`: schema v2 with LAYER / PALETTE / CONTOUR / REGION, z-order/visibility/opacity, semantic region links, deterministic SVG export, and legacy v1 loading.
- `src/foundations/graphics/synthetic_dataset.py`: fixed-seed exact-label scenes, streaming iterator, atomic JSONL writer and SHA-256 fingerprint.
- `src/ai/native/visual_training.py`: deterministic RGB rasterizer, contour/hierarchy/layer/palette target encoding, batch construction and structured loss update.
- `TinyCharGRU.forward_image_tokens`: visual patch adapter feeds the existing single GRU and uses its shared text vocabulary output head. No second GRU or separate visual model was introduced.
- Unit smoke tests confirm deterministic samples/rendering and gradients reaching both the shared GRU and shared output head.

A 3-epoch micro-run on 12 training samples and 4 samples from a separate seed reduced validation loss from 5.5602 to 4.7147 (`reports/visual_structured_smoke_20261113.json`). Still open: meaningful-scale training, broad held-out seed evaluation, scene-complexity generalization, image→structure→SVG cycle consistency, richer multi-object/occlusion/shadow/highlight data, and a unified multi-task training entry. This is a working training path, not a validated visual capability or promoted checkpoint. The cross-project implementation order is `docs/2026-11-13_master-implementation-plan.md` (P2).
