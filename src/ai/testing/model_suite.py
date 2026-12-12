"""Isolated model/runtime test suite, separate from normal inference endpoints."""
from __future__ import annotations

import json
import shutil
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from src.ai.external.llama_snapshot_store import build_context_fingerprint

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class ModelTestSuite:
    SUITES = (
        {
            "id": "model-inspect",
            "purpose": "model path, file identity and llama.cpp availability",
            "execution": "metadata only",
        },
        {
            "id": "backend-cpu",
            "purpose": "verified CPU generation smoke test",
            "execution": "actual model inference",
        },
        {
            "id": "backend-gpu",
            "purpose": "verified GPU offload smoke test",
            "execution": "actual model inference; fails closed if no GPU",
        },
        {
            "id": "backend-npu",
            "purpose": "QNN/HTP availability test",
            "execution": "actual backend probe; no CPU fallback under NPU label",
        },
        {
            "id": "opaque-slot-state",
            "purpose": "llama-server slot save/erase/restore round trip",
            "execution": "actual local llama-server with the configured GGUF; no model copy",
        },
    )

    def __init__(
        self,
        root: str | Path = PROJECT_ROOT,
        *,
        runner_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.root = Path(root).resolve()
        self.runner_factory = runner_factory

    @classmethod
    def list_suites(cls) -> list[dict[str, str]]:
        return [dict(row) for row in cls.SUITES]

    def inspect(self) -> dict[str, Any]:
        from src.ai.external.llama_inference import model_inspect
        return model_inspect()

    def backend(self, backend: str) -> dict[str, Any]:
        if backend not in {"cpu", "gpu", "npu"}:
            raise ValueError("backend must be cpu, gpu or npu")
        from src.ai.external.llama_inference import probe_backend
        return probe_backend(backend)

    def opaque_slot_state(self, *, context_size: int = 512, max_new_tokens: int = 8) -> dict[str, Any]:
        from src.ai.external.llama_inference import model_inspect
        from src.ai.external.llama_server import LlamaServerRunner

        inspection = model_inspect()
        if not inspection.get("model_found") or not inspection.get("runtime_found"):
            raise RuntimeError("configured external model or llama.cpp runtime is unavailable")
        model_path = inspection.get("model_path")
        if not isinstance(model_path, str) or not model_path:
            raise RuntimeError("model inspection did not provide model_path")
        test_id = f"state-{int(time.time())}-{uuid.uuid4().hex[:8]}"
        test_dir = self.root / "runtime" / "model_tests" / test_id
        test_dir.mkdir(parents=True, exist_ok=False)
        factory = self.runner_factory or LlamaServerRunner
        runner = None
        started = time.perf_counter()
        try:
            runner = factory(
                model_path,
                state_dir=test_dir / "states",
                log_path=test_dir / "llama-server.log",
                context_size=context_size,
                threads=3,
            )
            generated = runner.infer(
                "Return exactly the number 19. No other text.",
                max_new_tokens=max_new_tokens,
            )
            context_fingerprint = build_context_fingerprint(
                [
                    {"role": "user", "content": "Return exactly the number 19. No other text."},
                    {"role": "assistant", "content": str(generated.get("text", ""))},
                ],
                generation_config={
                    "max_new_tokens": max_new_tokens,
                    "purpose": "opaque-slot-state-suite",
                    "completion_mode": True,
                },
                chat_template_sha256=runner.model_sha256,
                tokenizer_sha256=runner.model_sha256,
            )
            saved = runner.save_state(
                "roundtrip", slot_id=0,
                context_fingerprint=context_fingerprint,
                session_id=test_id,
            )
            erased = runner.erase_slot(0)
            restored = runner.restore_state(
                "roundtrip", slot_id=0, context_fingerprint=context_fingerprint,
            )
            deleted = runner.delete_state("roundtrip")
            generation_text = generated.get("text")
            generation_smoke_passed = isinstance(generation_text, str) and bool(generation_text.strip())
            state_roundtrip_passed = (
                isinstance(saved.get("raw_byte_count"), int)
                and not isinstance(saved.get("raw_byte_count"), bool)
                and saved["raw_byte_count"] > 0
                and isinstance(saved.get("stored_byte_count"), int)
                and saved["stored_byte_count"] > 0
                and isinstance(erased.get("n_erased"), int)
                and not isinstance(erased.get("n_erased"), bool)
                and erased["n_erased"] >= 0
                and restored.get("context_verified") is True
                and isinstance(restored.get("restore", {}).get("n_restored"), int)
                and restored["restore"]["n_restored"] > 0
                and isinstance(deleted.get("deleted"), list)
                and bool(deleted["deleted"])
            )
            passed = generation_smoke_passed and state_roundtrip_passed
            report = {
                "suite": "opaque-slot-state",
                "passed": passed,
                "generation_smoke_passed": generation_smoke_passed,
                "state_roundtrip_passed": state_roundtrip_passed,
                "output_content_verified": False,
                "execution_verified": True,
                "model_path": str(model_path),
                "model_sha256": runner.model_sha256,
                "runtime_version": runner.runtime_version,
                "context_size": context_size,
                "generated_text": generated["text"],
                "saved_state": saved,
                "erased_state": erased,
                "restored_state": restored["restore"],
                "deleted_files": deleted["deleted"],
                "elapsed_ms": round((time.perf_counter() - started) * 1000, 3),
                "interpretation": "same-model external opaque slot state roundtrip; not hidden-layer capture and not TinyCharGRU state transfer",
            }
        finally:
            if runner is not None:
                runner.close()
            shutil.rmtree(test_dir, ignore_errors=True)
        output = self.root / "logs" / "model_tests"
        output.mkdir(parents=True, exist_ok=True)
        (output / f"{test_id}.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return report
