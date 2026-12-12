"""Torch-free CPU inference for TinyCharGRU checkpoints (GRU plus optional attention I/O).

Weights are exported once from a torch checkpoint into an .npz sidecar; inference then
needs only NumPy. Latent-MoE checkpoints are not supported and must stay on the torch route.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
PAD_ID, EOS_ID, SEP_ID, UNK_ID = 0, 1, 2, 3
SPECIAL_TOKENS = ["<pad>", "<eos>", "<sep>", "<unk>"]
EXPORT_FORMAT = 1
WEIGHT_KEYS = (
    "embedding.weight",
    "gru.weight_ih_l0",
    "gru.weight_hh_l0",
    "gru.bias_ih_l0",
    "gru.bias_hh_l0",
    "output.weight",
    "output.bias",
)


class NumpyExportError(RuntimeError):
    """The checkpoint or sidecar cannot be used by the NumPy route."""


class StaleExportError(NumpyExportError):
    """The sidecar no longer matches its source checkpoint."""


# Export (torch is imported lazily and only here)

def default_export_path(checkpoint_path: Path) -> Path:
    return checkpoint_path.with_suffix(".numpy.npz")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def export_checkpoint(checkpoint_path: str | Path, export_path: str | Path | None = None) -> Path:
    import torch

    source = Path(checkpoint_path)
    target = Path(export_path) if export_path else default_export_path(source)
    checkpoint = torch.load(source, map_location="cpu", weights_only=False)
    config = dict(checkpoint["model_config"])
    if config.get("latent_moe_enabled"):
        raise NumpyExportError("latent MoE checkpoints are not supported by the NumPy route")
    state = checkpoint["model_state_dict"]
    missing = [key for key in WEIGHT_KEYS if key not in state]
    if missing:
        raise NumpyExportError(f"checkpoint is missing weights: {missing}")
    arrays = {
        key.replace(".", "__"): state[key].detach().cpu().numpy().astype(np.float32)
        for key in WEIGHT_KEYS
    }
    meta = {
        "format": EXPORT_FORMAT,
        "source_sha256": _file_sha256(source),
        "config": config,
        "vocab": list(checkpoint["tokenizer_vocab"]),
    }
    temporary = target.with_name(target.name + ".tmp")
    with open(temporary, "wb") as handle:
        np.savez(handle, meta=np.array(json.dumps(meta, ensure_ascii=False)), **arrays)
    os.replace(temporary, target)
    return target


# Inference

def _sigmoid(values):
    return 1.0 / (1.0 + np.exp(-np.clip(values, -60.0, 60.0)))


class NumpyTinyCharGRU:
    def __init__(self, arrays: dict[str, np.ndarray], meta: dict):
        config = meta["config"]
        vocab = list(meta["vocab"])
        if vocab[:4] != SPECIAL_TOKENS:
            raise NumpyExportError("incompatible tokenizer vocabulary")
        self.vocab = vocab
        self.char_to_id = {char: index for index, char in enumerate(vocab)}
        self.attention = bool(config.get("attention_io_mode", False))
        line_break_ids = {
            self.char_to_id[token]
            for token in ("\n", "\r", "<0x0A>", "<0x0D>")
            if token in self.char_to_id
        }
        self._line_break_token_ids = frozenset(line_break_ids)
        self.last_generation_stop_reason = None
        embedding = arrays["embedding__weight"]
        self.hidden = int(arrays["gru__weight_hh_l0"].shape[1])
        expected = {
            "embedding__weight": (len(vocab), int(config["embedding_dim"])),
            "gru__weight_ih_l0": (3 * self.hidden, embedding.shape[1]),
            "gru__weight_hh_l0": (3 * self.hidden, self.hidden),
            "gru__bias_ih_l0": (3 * self.hidden,),
            "gru__bias_hh_l0": (3 * self.hidden,),
            "output__weight": (len(vocab), self.hidden),
            "output__bias": (len(vocab),),
        }
        for key, shape in expected.items():
            if tuple(arrays[key].shape) != shape:
                raise NumpyExportError(f"{key} has shape {arrays[key].shape}, expected {shape}")
        self._wh = arrays["gru__weight_hh_l0"]
        self._bh = arrays["gru__bias_hh_l0"]
        self._wo = arrays["output__weight"]
        self._bo = arrays["output__bias"]
        # Input projection is token-only, so it is precomputed for the whole vocabulary.
        self._input_projection = np.ascontiguousarray(
            embedding @ arrays["gru__weight_ih_l0"].T + arrays["gru__bias_ih_l0"],
            dtype=np.float32,
        )
        self._use_rust_kernel = os.environ.get("DC_M01_NUMPY_GRU_RUST", "0") == "1"
        self._native_core = None
        if self._use_rust_kernel:
            from src.rust_core import RustControlCore
            self._native_core = RustControlCore()
            if not self._native_core.gru_step_available:
                self._native_core = None
                self._use_rust_kernel = False

    @classmethod
    def load(cls, export_path: str | Path, *, checkpoint_path: str | Path | None = None):
        with np.load(export_path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            arrays = {
                key: np.ascontiguousarray(data[key], dtype=np.float32)
                for key in data.files if key != "meta"
            }
        if meta.get("format") != EXPORT_FORMAT:
            raise NumpyExportError("unsupported export format")
        if checkpoint_path is not None and _file_sha256(Path(checkpoint_path)) != meta["source_sha256"]:
            raise StaleExportError("export does not match the checkpoint; run the export command again")
        return cls(arrays, meta)

    def _step(self, token: int, state: np.ndarray) -> np.ndarray:
        size = self.hidden
        gate_input = self._input_projection[token]
        if self._use_rust_kernel and self._native_core is not None:
            output = np.empty(self.hidden, dtype=np.float32)
            if self._native_core.gru_step_into(
                gate_input, self._wh, self._bh, state, output
            ):
                return output
        gate_hidden = self._wh @ state + self._bh
        reset = _sigmoid(gate_input[:size] + gate_hidden[:size])
        update = _sigmoid(gate_input[size:2 * size] + gate_hidden[size:2 * size])
        candidate = np.tanh(gate_input[2 * size:] + reset * gate_hidden[2 * size:])
        return ((1.0 - update) * candidate + update * state).astype(np.float32, copy=False)

    def _logits(self, states: np.ndarray) -> np.ndarray:
        width = self.hidden
        last = states[-1]
        if self.attention and states.shape[0] > 1:
            heads_count = min(4, width)
            while width % heads_count:
                heads_count -= 1
            head_width = width // heads_count
            heads = states.reshape(states.shape[0], heads_count, head_width)
            scores = np.einsum("hd,thd->ht", heads[-1], heads) / (head_width ** 0.5)
            scores = scores - scores.max(axis=1, keepdims=True)
            weights = np.exp(scores)
            weights = weights / weights.sum(axis=1, keepdims=True)
            context = np.einsum("ht,thd->hd", weights, heads).reshape(width)
            gate = _sigmoid(float((last * context).sum()) / (width ** 0.5))
            last = last + gate * (context - last)
        return self._wo @ last + self._bo

    def _encode(self, prompt: str) -> list[int]:
        return [self.char_to_id.get(char, UNK_ID) for char in prompt] + [SEP_ID]

    def _decode(self, ids: list[int]) -> str:
        output: list[str] = []
        for token in ids:
            if token == EOS_ID:
                break
            if token in (PAD_ID, SEP_ID):
                continue
            if 0 <= token < len(self.vocab):
                text = self.vocab[token]
                output.append("�" if text == "<unk>" else text)
        return "".join(output)

    def _run_prefix(self, ids: list[int], capacity: int):
        states = np.empty((capacity, self.hidden), dtype=np.float32)
        state = np.zeros(self.hidden, dtype=np.float32)
        for count, token in enumerate(ids):
            state = self._step(token, state)
            states[count] = state
        return states, state, len(ids)

    def last_logits(self, prompt: str) -> np.ndarray:
        ids = self._encode(prompt)
        states, _, count = self._run_prefix(ids, len(ids))
        return self._logits(states[:count])

    def generate(self, prompt: str, max_new_tokens: int = 32) -> str:
        from src.ai.native.generation_guard import GenerationCycleGuard

        self.last_generation_stop_reason = None
        cycle_guard = GenerationCycleGuard(
            line_break_token_ids=self._line_break_token_ids
        )
        ids = self._encode(prompt)
        limit = max(0, int(max_new_tokens))
        states, state, count = self._run_prefix(ids, len(ids) + limit + 1)
        generated: list[int] = []
        for _ in range(limit):
            next_id = int(np.argmax(self._logits(states[:count])))
            if next_id == EOS_ID:
                break
            generated.append(next_id)
            cycle = cycle_guard.push(next_id)
            if cycle is not None:
                self.last_generation_stop_reason = cycle
                break
            state = self._step(next_id, state)
            states[count] = state
            count += 1
        return self._decode(generated)


# CLI

def verify(checkpoint_path: Path, export_path: Path, cases: int, seed: int) -> dict:
    """Compare the NumPy route against the torch reference on the same weights."""
    import random

    import torch

    from src.ai.native.model import CharTokenizer, TinyCharGRU

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    tokenizer = CharTokenizer.from_vocab(checkpoint["tokenizer_vocab"])
    from src.ai.native.tokenizer_contract import validate_checkpoint_tokenizer
    validate_checkpoint_tokenizer(checkpoint, tokenizer)
    reference = TinyCharGRU(**checkpoint["model_config"])
    reference.load_state_dict(checkpoint["model_state_dict"])
    reference.eval()
    candidate = NumpyTinyCharGRU.load(export_path, checkpoint_path=checkpoint_path)
    rng = random.Random(seed)
    alphabet = [char for char in tokenizer.id_to_char[4:]] or ["a"]
    identical = 0
    worst = 0.0
    for _ in range(cases):
        prompt = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 12)))
        expected = reference.generate(prompt, tokenizer, max_new_tokens=8)
        identical += int(candidate.generate(prompt, max_new_tokens=8) == expected)
        with torch.no_grad():
            ids = torch.tensor([tokenizer.encode(prompt) + [SEP_ID]], dtype=torch.long)
            logits = reference(ids)[0, -1].numpy()
        worst = max(worst, float(np.abs(logits - candidate.last_logits(prompt)).max()))
    return {"cases": cases, "identical_outputs": identical, "max_abs_logit_diff": worst}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Torch-free TinyCharGRU inference")
    parser.add_argument("command", choices=["export", "infer", "verify"])
    parser.add_argument("prompt", nargs="?", default="")
    parser.add_argument("--checkpoint", default=str(ROOT / "checkpoints" / "dc_m01_tiny.pt"))
    parser.add_argument("--export", dest="export_path", default=None)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--cases", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    checkpoint = Path(args.checkpoint)
    export_path = Path(args.export_path) if args.export_path else default_export_path(checkpoint)
    if args.command == "export":
        print(export_checkpoint(checkpoint, export_path))
    elif args.command == "infer":
        model = NumpyTinyCharGRU.load(export_path, checkpoint_path=checkpoint)
        print(model.generate(args.prompt, max_new_tokens=args.max_new_tokens))
    else:
        report = verify(checkpoint, export_path, args.cases, args.seed)
        print(json.dumps(report))
        return 0 if report["identical_outputs"] == report["cases"] else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
