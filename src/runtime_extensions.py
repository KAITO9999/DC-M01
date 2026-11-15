"""Runtime state response and adaptive compute-route operations.

Kept outside runtime_cli to separate control-plane responsibilities from model
execution. Snapshot acquisition is intentionally disconnected from media parsing.
"""
from __future__ import annotations

import json
from pathlib import Path

from src.adaptive_core import KVStateCache
from src.ai.native.model import CharTokenizer, TinyCharGRU
from src.canonical_weights import CanonicalWeightStore
from src.capability_routing import (
    TASK_CAPABILITIES,
    BackendCapabilityRegistry,
    BackendRewardRouter,
    RouteBenchmark,
    make_route_profile_id,
)
from src.runtime_backends import RuntimeSettings, detect_backends
from src.state_observation import SnapshotPolicy, StateResponseService

ROOT = Path(__file__).resolve().parents[1]


def load_canonical_checkpoint():
    import torch
    checkpoint_path = ROOT / "checkpoints" / "dc_m01_tiny.pt"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Model checkpoint is not installed: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    tokenizer = CharTokenizer.from_vocab(checkpoint["tokenizer_vocab"])
    model = TinyCharGRU(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    torch.set_num_threads(1)
    return model, tokenizer, CanonicalWeightStore(model, model_id="tiny-char-gru")


def state_response_command(args: list[str]) -> None:
    requested_count = None
    cursor = 0
    while cursor < len(args):
        if args[cursor] == "--snapshot-count" and cursor + 1 < len(args):
            try:
                requested_count = int(args[cursor + 1])
            except ValueError as exc:
                raise SystemExit("snapshot count must be an integer from 12 to 120") from exc
            cursor += 2
        else:
            raise SystemExit("usage: state-response [--snapshot-count 12..120]")
    policy = SnapshotPolicy(ROOT / "configs" / "snapshot_policy.json", default_count=24)
    if requested_count is not None:
        policy.set_count(requested_count)
    _, tokenizer, canonical = load_canonical_checkpoint()
    status = detect_backends(run_compute_probe=False)
    registry = BackendCapabilityRegistry()
    router = BackendRewardRouter(ROOT / "memory" / "backend_route_rewards.json",
                                 ROOT / "memory" / "backend_route_actions.jsonl")
    settings = RuntimeSettings().load()
    service = StateResponseService(
        canonical, snapshot_policy=policy,
        capabilities_provider=lambda: registry.describe(status),
        runtime_provider=lambda: {
            "platform": __import__("platform").platform(),
            "python": __import__("platform").python_version(),
            "configured_backend": settings.get("configured_backend", "CPU"),
            "memory_first": bool(settings.get("memory_first", True)),
            "device_status": status,
        },
    )
    response = service.respond()
    available = registry.available_backends("model_inference", status)
    profile_prompt = "数値 12 に対して応答せよ。" if settings.get("test_model_id") == "numeric-smoke" else "数値 7 に対して応答せよ。"
    profile_id = make_route_profile_id(canonical.snapshot().fingerprint, "model_inference",
                                       input_tokens=len(tokenizer.encode(profile_prompt)), max_new_tokens=24)
    response["adaptive_route"] = router.describe("model_inference", available, profile_id)
    response["snapshot_acquisition"].update({
        "capture_performed": False,
        "note": "State response only; snapshot capture and video/GIF/image integration are disconnected",
    })
    from src.foundations.execution.actions import SafeAgentActionGateway
    response["available_actions"] = SafeAgentActionGateway.action_catalog()
    print(json.dumps(response, ensure_ascii=False, indent=2))


def route_command(action: str, args: list[str], health_callback=None) -> None:
    if action == "auto":
        if health_callback is None:
            raise RuntimeError("health callback is required for route auto")
        try:
            seconds = max(1, min(10, int(args[0]))) if args else 3
        except ValueError as exc:
            raise SystemExit("route auto seconds must be an integer from 1 to 10") from exc
        health_callback("AUTO", seconds)
        return

    model, tokenizer, canonical = load_canonical_checkpoint()
    status = detect_backends(run_compute_probe=True)
    registry = BackendCapabilityRegistry()
    if action == "benchmark":
        try:
            repeats = int(args[0]) if args else 3
        except ValueError as exc:
            raise SystemExit("route benchmark repeats must be an integer from 1 to 10") from exc
        family = "model_inference"
    else:
        family = args[0] if args else "model_inference"
        repeats = 3
    available = registry.available_backends(family, status)
    router = BackendRewardRouter(ROOT / "memory" / "backend_route_rewards.json",
                                 ROOT / "memory" / "backend_route_actions.jsonl")
    prompts = ["数値 7 に対して応答せよ。", "数値 12 に対して応答せよ。", "数値 99 に対して応答せよ。"]
    if family == "model_inference":
        profile_tokens = max(len(tokenizer.encode(prompt)) for prompt in prompts)
        profile = make_route_profile_id(canonical.snapshot().fingerprint, family,
                                        input_tokens=profile_tokens, max_new_tokens=24)
    else:
        profile = make_route_profile_id(canonical.snapshot().fingerprint, family,
                                        input_tokens=0, max_new_tokens=0)

    if action == "status":
        result = {"capabilities": registry.describe(status), "task_family": family,
                  "available_backends": available,
                  "rewards": router.describe(family, available, profile),
                  "model_action_decoder_connected": False}
    elif action == "choose":
        result = {"task_family": family, "available_backends": available,
                  "selected_backend": router.choose(family, available, profile_id=profile),
                  "rewards": router.describe(family, available, profile),
                  "decision_maker": "measured_runtime_policy",
                  "model_action_decoder_connected": False}
    elif action == "benchmark":
        if family != "model_inference":
            raise SystemExit("route benchmark currently supports model_inference only")
        cache = KVStateCache(capacity=32)
        executors = {}
        if "CPU" in available:
            executors["CPU"] = lambda prompt: model.generate_cached(
                prompt, tokenizer, max_new_tokens=24, state_cache=cache)
        if "GPU" in available:
            from src.vulkan_gru_backend import generate as gpu_generate
            executors["GPU"] = lambda prompt: gpu_generate(
                prompt, max_new_tokens=24, canonical_store=canonical, tokenizer=tokenizer)[0]
        result = RouteBenchmark(router).run(
            executors, prompts=prompts, repeats=repeats,
            task_family=family, profile_id=profile,
        )
        result["capabilities"] = registry.describe(status)
        report_path = ROOT / "build" / "backend_route_benchmark.json"
        report_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + chr(10),
            encoding="utf-8",
        )
        result["report_path"] = str(report_path)
    else:
        raise SystemExit("usage: route status [TASK] | choose [TASK] | benchmark [REPEATS] | auto [SECONDS]")
    print(json.dumps(result, ensure_ascii=False, indent=2))


def agent_action_command(action: str, args: list[str]) -> None:
    """CLI harness for the strict allow-list gateway; not a model-generated tool call."""
    from collections.abc import Mapping

    from src.foundations.execution.actions import SafeAgentActionGateway

    if len(args) > 1:
        raise SystemExit('usage: agent-action ACTION [JSON_ARGUMENTS]')
    if args:
        try:
            action_args = json.loads(args[0])
        except json.JSONDecodeError as exc:
            raise SystemExit("agent-action arguments must be one JSON object") from exc
    else:
        action_args = {}
    if not isinstance(action_args, Mapping):
        raise SystemExit("agent-action arguments must be a JSON object")

    _, tokenizer, canonical = load_canonical_checkpoint()
    require_probe = action in {"capabilities.inspect", "route.choose"}
    status = detect_backends(run_compute_probe=require_probe)
    policy = SnapshotPolicy(ROOT / "configs" / "snapshot_policy.json", default_count=24)
    registry = BackendCapabilityRegistry()
    router = BackendRewardRouter(ROOT / "memory" / "backend_route_rewards.json",
                                 ROOT / "memory" / "backend_route_actions.jsonl")
    settings = RuntimeSettings().load()
    service = StateResponseService(
        canonical,
        snapshot_policy=policy,
        capabilities_provider=lambda: registry.describe(status),
        runtime_provider=lambda: {
            "configured_backend": settings.get("configured_backend", "CPU"),
            "memory_first": bool(settings.get("memory_first", True)),
            "device_status": status,
        },
    )
    model_fingerprint = canonical.snapshot().fingerprint
    settings_profile_prompt = "数値 12 に対して応答せよ。" if settings.get("test_model_id") == "numeric-smoke" else "数値 7 に対して応答せよ。"
    def profile_for_task(family: str) -> str:
        if family not in TASK_CAPABILITIES:
            return ""
        if family == "model_inference":
            return make_route_profile_id(model_fingerprint, family,
                                         input_tokens=len(tokenizer.encode(settings_profile_prompt)), max_new_tokens=24)
        return make_route_profile_id(model_fingerprint, family, input_tokens=0, max_new_tokens=0)
    gateway = SafeAgentActionGateway(
        service, registry, router, policy,
        ROOT / "memory" / "agent_action_audit.jsonl",
        backend_status_provider=lambda: status,
        profile_id_provider=profile_for_task,
    )
    result = gateway.execute(
        action, action_args,
        justification="Explicit CLI invocation of a bounded runtime control",
        evidence=["explicit_cli_invocation", "runtime_config_loaded"],
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))



def media_command(args: list[str]) -> None:
    """Inspect media, analyze local visual files, or create/view GIF snapshots."""
    if args and args[0] == "analyze":
        import argparse
        import base64

        from src.benchmark_dashboard import MAX_CHAT_ATTACHMENT_BYTES, chat_request
        from src.media_vision import IMAGE_SUFFIXES, VIDEO_SUFFIXES

        parser = argparse.ArgumentParser(prog="media analyze")
        parser.add_argument("source")
        parser.add_argument("--prompt", default="Analyze the attached image or video. Describe visible content, important changes, and uncertainty.")
        options = parser.parse_args(args[1:])
        original = Path(options.source).expanduser()
        if original.is_symlink():
            raise SystemExit("symbolic-link media inputs are rejected")
        source = original.resolve(strict=True)
        if not source.is_file():
            raise SystemExit("media source must be a local regular file")
        extension = source.suffix.casefold()
        if extension not in IMAGE_SUFFIXES | VIDEO_SUFFIXES:
            raise SystemExit("media analyze supports local PNG/JPEG/WebP/GIF/BMP/TIFF images and MP4/MOV/MKV/WebM/AVI videos")
        if source.stat().st_size > MAX_CHAT_ATTACHMENT_BYTES:
            raise SystemExit(f"media source exceeds the {MAX_CHAT_ATTACHMENT_BYTES}-byte upload limit")
        mime_by_suffix = {
            ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
            ".webp": "image/webp", ".gif": "image/gif", ".bmp": "image/bmp",
            ".tif": "image/tiff", ".tiff": "image/tiff",
            ".mp4": "video/mp4", ".m4v": "video/mp4", ".mov": "video/quicktime",
            ".mkv": "video/x-matroska", ".webm": "video/webm", ".avi": "video/x-msvideo",
        }
        result = chat_request({
            "prompt": options.prompt,
            "attachments": [{
                "name": source.name,
                "type": mime_by_suffix.get(extension, "application/octet-stream"),
                "content_base64": base64.b64encode(source.read_bytes()).decode("ascii"),
            }],
        })
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    if args and args[0] in {"snapshot", "view"}:
        import argparse

        from src.foundations.runtime.feature_freeze import FeatureFreezeController
        from src.media_snapshot import generate_recent_gif, open_gif
        if args[0] == "snapshot":
            parser = argparse.ArgumentParser(prog="media snapshot")
            parser.add_argument("source")
            parser.add_argument("--lookback-seconds", type=float, default=6.0)
            parser.add_argument("--fps", type=int, default=4)
            parser.add_argument("--width", type=int, default=480)
            parser.add_argument("--quality", type=int, choices=(32, 64, 96, 128, 192, 256), default=128)
            parser.add_argument("--output")
            parser.add_argument("--overwrite", action="store_true")
            options = parser.parse_args(args[1:])
            FeatureFreezeController().require_enabled("media.snapshot")
            result = generate_recent_gif(
                options.source, lookback_seconds=options.lookback_seconds, fps=options.fps,
                width=options.width, quality=options.quality, output=options.output,
                overwrite=options.overwrite,
            )
        else:
            parser = argparse.ArgumentParser(prog="media view")
            parser.add_argument("gif")
            options = parser.parse_args(args[1:])
            FeatureFreezeController().require_enabled("media.snapshot")
            result = open_gif(options.gif)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    if len(args) < 2 or args[0] != "inspect":
        raise SystemExit("usage: media analyze PATH [--prompt TEXT] | media inspect PATH [...] | media snapshot PATH [--lookback-seconds 1..30] [--fps 1..12] [--width 160..1280] [--quality 32|64|96|128|192|256] [--output FILE.gif] | media view FILE.gif")
    path = args[1]
    snapshot_limit, sampling_fps_cap, scene_threshold = 120, 120, 0.30
    legacy_count, legacy_range = None, None
    legacy_frames_per_snapshot = 30
    cursor = 2
    while cursor < len(args):
        option = args[cursor]
        if option in {"--snapshot-limit", "--sample-fps", "--max-snapshot-fps", "--scene-threshold", "--snapshot-count", "--snapshot-range", "--frames-per-snapshot"} and cursor + 1 < len(args):
            value = args[cursor + 1]
            try:
                if option == "--snapshot-limit":
                    snapshot_limit = int(value)
                    if not 12 <= snapshot_limit <= 120: raise ValueError
                elif option in {"--sample-fps", "--max-snapshot-fps"}:
                    sampling_fps_cap = int(value)
                    if not 1 <= sampling_fps_cap <= 120: raise ValueError
                elif option == "--scene-threshold":
                    scene_threshold = float(value)
                    if not 0.05 <= scene_threshold <= 0.95: raise ValueError
                elif option == "--snapshot-count":
                    legacy_count = int(value)
                    if not 1 <= legacy_count <= 120: raise ValueError
                elif option == "--snapshot-range":
                    low, high = (int(part) for part in value.split(":", 1))
                    if not 12 <= low <= high <= 120: raise ValueError
                    legacy_range = (low, high)
                else:
                    legacy_frames_per_snapshot = int(value)
                    if not 1 <= legacy_frames_per_snapshot <= 10000: raise ValueError
            except (ValueError, TypeError) as exc:
                raise SystemExit(f"invalid value for {option}: {value}") from exc
            cursor += 2
        elif option == "--snapshot-auto":
            cursor += 1
        else:
            raise SystemExit("unknown media option: " + option)
    try:
        if legacy_count is not None or legacy_range is not None or legacy_frames_per_snapshot != 30:
            from src.media_observation import MediaObservationRoute
            result = MediaObservationRoute().inspect(
                path, snapshot_count=legacy_count,
                snapshot_range=legacy_range or (12, 120),
                frames_per_snapshot=legacy_frames_per_snapshot,
            )
            result["legacy_sampling_mode"] = True
        else:
            from src.adaptive_media_observation import AdaptiveMediaObservationRoute
            result = AdaptiveMediaObservationRoute().inspect(
                path, snapshot_limit=snapshot_limit, sampling_fps_cap=sampling_fps_cap,
                scene_threshold=scene_threshold,
            )
    except (OSError, ValueError, TypeError) as exc:
        print(json.dumps({"status": "error", "message": str(exc)}, ensure_ascii=False))
        raise SystemExit(1) from exc
    print(json.dumps(result, ensure_ascii=False, indent=2))
