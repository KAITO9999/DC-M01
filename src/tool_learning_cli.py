"""Model-mediated forced tool observation and experience recording."""
from __future__ import annotations

import json
from pathlib import Path

from src.self_reflection import _format_number, safe_calculate
from src.tool_learning import ToolExperienceStore, force_calculator


def tool_cli_command(action: str, args: list[str], root: Path) -> None:
    store = ToolExperienceStore(root / "memory" / "tool_experiences.jsonl")
    if action == "status":
        rows = store.list_experiences(limit=1000)
        print(json.dumps({
            "experience_count": len(rows),
            "pending_training": sum(row.get("training_status") == "pending" for row in rows),
            "tools": sorted({row.get("tool") for row in rows}),
        }, ensure_ascii=False, indent=2))
        return
    if action != "force" or len(args) < 2 or args[0] != "calculator":
        raise SystemExit("usage: tool status | tool force calculator EXPRESSION [MODEL_CANDIDATE]")

    import torch

    from src.ai.native.model import CharTokenizer, TinyCharGRU
    expression = args[1]
    supplied_candidate = args[2] if len(args) > 2 else ""
    checkpoint_path = root / "checkpoints" / "dc_m01_tiny.pt"
    if not checkpoint_path.is_file():
        raise SystemExit("model checkpoint not found")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    tokenizer = CharTokenizer.from_vocab(checkpoint["tokenizer_vocab"])
    model = TinyCharGRU(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    torch.set_num_threads(1)

    arithmetic_prompt = f"数値 {expression} に対して応答せよ。"
    encoded_input = tokenizer.encode(arithmetic_prompt)
    unknown_count = sum(token == 3 for token in encoded_input)
    with torch.inference_mode():
        candidate = supplied_candidate.strip() if supplied_candidate else model.generate(
            arithmetic_prompt, tokenizer, max_new_tokens=8
        ).strip()

    # Force the tool regardless of whether the first candidate is correct.
    expected = _format_number(safe_calculate(expression))

    # Feed the verified result back through a familiar, fully representable prompt.
    observation_prompt = f"数値 {expected} に対して応答せよ。"
    observation_tokens = tokenizer.encode(observation_prompt)
    observation_unknown = sum(token == 3 for token in observation_tokens)
    with torch.inference_mode():
        observation_response = model.generate(
            observation_prompt, tokenizer, max_new_tokens=8
        ).strip()

    metadata = {
        "candidate_source": "user_supplied" if supplied_candidate else "model_inference",
        "checkpoint": str(checkpoint_path.relative_to(root)),
        "checkpoint_mutated": False,
        "input_unknown_count": unknown_count,
        "input_token_count": len(encoded_input),
        "input_known_ratio": sum(token != 3 for token in encoded_input) / max(1, len(encoded_input)),
    }
    observation = {
        "prompt": observation_prompt,
        "response": observation_response,
        "unknown_count": observation_unknown,
        "token_count": len(observation_tokens),
        "known_ratio": sum(token != 3 for token in observation_tokens) / max(1, len(observation_tokens)),
        "tool_result_present_in_model_input": expected in observation_prompt,
        "response_matches_tool_result": observation_response == expected,
        "weight_update_applied": False,
    }
    result = force_calculator(
        expression, model_candidate=candidate, store=store,
        model_metadata=metadata, model_observation=observation,
    )
    result["model_observed_tool_result"] = True
    result["learning_note"] = (
        "The verified result was fed back as a second inference prompt and recorded. "
        "This is an observation/demonstration, not a gradient update; supervised tool-policy training remains pending."
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
