# Upstream research references (isolated)

These directories contain selected upstream model source files for architecture comparison and controlled adaptation. They are **not imported by the active DC-M runtime**.

## NCM

- Upstream: https://github.com/HazyResearch/ncm
- Upstream tree: `af2cf6f63d4b4a1f8b0906a16388d6753f240992`
- License: MIT; see `ncm/LICENSE`
- Included: next-concept generator, Transformer/common blocks, residual quantization, VQ-VAE, VAE, tokenizer adapter/base and minimal utility/registry modules.
- Requirements in upstream: PyTorch, NumPy, OmegaConf, Hydra, Transformers and evaluation/generation packages as listed in `ncm/requirements.txt`.
- The upstream model code uses top-level `models` and `utils` imports. For isolated research, add `third_party/research_refs/ncm` to the process import path only in a dedicated runner; do not add it globally to production.

## H-Net

- Upstream: https://github.com/goombalab/hnet
- Upstream tree: `3673fe1217ebeb0d1438c7c71d58d32bdd190ec2`
- License: MIT; see `hnet/LICENSE`
- Included: H-Net hierarchy, dynamic chunking/routing, sequence modules, configuration and model wrappers.
- The official source uses a Mamba-2-oriented stack and pins Mamba-SSM, Triton, FlashAttention, causal-conv1d, einops and optree. These dependencies are not installed or enabled by this vendoring step.
- For isolated research, add `third_party/research_refs/hnet` to the process import path only in a dedicated runner.

## Integration boundary

The upstream code is retained as a paper-faithful reference, not as the final DC-M composition:
- H-Net's upstream sequence backbone is not Mamba-3.
- NCM's upstream generator is Transformer-based and predicts positions within a level in parallel.
- The intended DC-M composition is H-Net → NCM → H-Net with Mamba-3-based logical sequence/state management, while preserving NCM's within-level parallelism.
- Any Mamba-3 replacement, Block-wise DLM integration, codec change, cache integration or runtime placement is a separately named adaptation and requires parity/quality/latency tests.

No dependency installation, training, checkpoint conversion, provider switch or active-runtime import is performed by this vendoring step.
