import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class CliContractTests(unittest.TestCase):
    def test_cli_has_start_settings_and_explicit_inference_route_toggle(self):
        cli = ROOT / "cli" / "dc-m.js"
        self.assertTrue(cli.exists())
        source = cli.read_text(encoding="utf-8")
        self.assertIn("start", source)
        self.assertIn("-s", source)
        self.assertIn("DC-M_backend", source)
        self.assertIn("--lang=en", source)
        self.assertIn("--lang=ja", source)
        self.assertIn("DCメモリベース推論", source)
        self.assertIn("MODEL_NATIVE [OFF]", source)
        self.assertIn("memory_executor", source)
        self.assertIn("OPENCL", source)
        self.assertIn("OpenCL_Compute", source)
        self.assertIn('command === "train"', source)
        self.assertIn('spawn(process.env.DC_M_PYTHON || "python", ["-m", "src.agent_runtime", "--service"]', source)
        start_block = source[source.index("async function start() {"):source.index("async function settingsMenu() {")]
        self.assertIn("--service", start_block)
        self.assertIn("detached: true", start_block)
        self.assertNotIn("options.train", start_block)
        self.assertIn('command === "interact"', source)
        self.assertIn('command === "stop"', source)
        self.assertIn("Direct training is blocked while the AI runtime is running", source)
        self.assertNotIn("--train", source)
        self.assertIn(":correct <正しい回答>", (ROOT / "src" / "agent_runtime.py").read_text(encoding="utf-8"))
        self.assertIn("memory_first = !Boolean(settings.memory_first)", source)
        self.assertNotIn("DC adaptive memory (selects DC_GPU / DC_NPU / DC_CPU by detection)", source)
        self.assertNotIn("Japanese SFT training", source)

    def test_ui_exposes_adaptive_self_reflection_and_tool_benchmark(self):
        cli = (ROOT / "cli" / "dc-m.js").read_text(encoding="utf-8")
        runtime = (ROOT / "src" / "runtime_cli.py").read_text(encoding="utf-8")
        self.assertIn("AI自律選択 [ADAPTIVE]", cli)
        self.assertIn('settings.reasoning_mode === \"adaptive\" ? \"direct\" : \"adaptive\"', cli)
        self.assertIn("self-reflection", cli)
        self.assertIn("foundation learning self-reflection status|solve|benchmark", cli)
        self.assertIn("self_reflection_command", runtime)
        self.assertIn("resource_status=", runtime)

    def test_cli_exposes_state_response_route_benchmark_and_bounded_agent_actions(self):
        cli = (ROOT / "cli" / "dc-m.js").read_text(encoding="utf-8")
        runtime = (ROOT / "src" / "runtime_cli.py").read_text(encoding="utf-8")
        extensions = (ROOT / "src" / "runtime_extensions.py").read_text(encoding="utf-8")
        gateway = (ROOT / "src" / "foundations" / "execution" / "actions.py").read_text(encoding="utf-8")
        self.assertIn('command === "state-response"', cli)
        self.assertIn('command === "route"', cli)
        self.assertIn('command === "agent-action"', cli)
        self.assertIn('elif command == "state-response"', runtime)
        self.assertIn('elif command == "route"', runtime)
        self.assertIn('elif command == "agent-action"', runtime)
        self.assertIn("SnapshotPolicy", extensions)
        self.assertIn("model_action_decoder_connected", extensions)
        self.assertIn('"state.inspect"', gateway)
        self.assertIn('"snapshot.set_count"', gateway)
        self.assertIn('def action_catalog', gateway)
        self.assertNotIn('"shell.execute"', gateway)

    def test_memory_compute_cli_exposes_japanese_results_and_separate_diagnostics(self):
        cli = (ROOT / "cli" / "dc-m.js").read_text(encoding="utf-8")
        runtime = (ROOT / "src" / "runtime_cli.py").read_text(encoding="utf-8")
        presenter = (ROOT / "src" / "memory_compute_runtime.py").read_text(encoding="utf-8")
        gate = (ROOT / "src" / "memory_compute_agent.py").read_text(encoding="utf-8")
        self.assertIn('command === "memory-compute"', cli)
        self.assertIn('command == "memory-compute"', runtime)
        self.assertIn("実行完了", presenter)
        self.assertIn("runtime_events.jsonl", presenter)
        self.assertIn("def execute_proposal", gate)
        self.assertIn("未対応のタスクです", gate)

    def test_manual_token_candidate_cli_is_explicitly_approval_gated(self):
        cli = (ROOT / "cli" / "dc-m.js").read_text(encoding="utf-8")
        runtime = (ROOT / "src" / "runtime_cli.py").read_text(encoding="utf-8")
        store = (ROOT / "src" / "ai" / "native" / "token_candidates.py").read_text(encoding="utf-8")
        self.assertIn('action === "token-candidates"', cli)
        self.assertIn('command === "token-candidates"', cli)
        self.assertIn('elif command == "token-candidates"', runtime)
        self.assertIn('def approve(', store)
        self.assertIn('status": "candidate"', store)
        self.assertIn('target="approved"', store)
        self.assertIn('approved_tokens(', store)

    def test_health_reward_uses_bounded_success_only_latency_efficiency(self):
        runtime = (ROOT / "src" / "runtime_cli.py").read_text(encoding="utf-8")
        self.assertIn("apply_success_latency_decay(quality_reward, elapsed_ms=last_inference_ms)", runtime)
        self.assertIn("quality_reward:", runtime)
        self.assertIn("latency_multiplier:", runtime)
        self.assertIn("failures_unchanged:true", runtime)
        self.assertNotIn("reward_time_penalty=disabled", runtime)

    def test_startup_health_check_is_separate_and_media_route_is_exposed(self):
        cli = (ROOT / "cli" / "dc-m.js").read_text(encoding="utf-8")
        runtime = (ROOT / "src" / "runtime_cli.py").read_text(encoding="utf-8")
        extensions = (ROOT / "src" / "runtime_extensions.py").read_text(encoding="utf-8")
        media = (ROOT / "src" / "media_observation.py").read_text(encoding="utf-8")
        start_block = cli[cli.index("async function start("):cli.index("async function settingsMenu(")]
        self.assertIn('command === "health"', cli)
        self.assertNotIn('"health", resolved.effective_backend', start_block)
        self.assertIn('command === "start"', cli)
        self.assertIn('command === "train"', cli)
        self.assertIn("ProviderSupervisor", (ROOT / "src" / "agent_runtime.py").read_text(encoding="utf-8"))
        self.assertNotIn("SelfReflectionWorker", (ROOT / "src" / "agent_runtime.py").read_text(encoding="utf-8"))
        self.assertNotIn("start --train", cli)
        self.assertNotIn("学習・起動処理は完了しました。推論ヘルスチェックはまだ実行していません。", cli)
        self.assertIn('command === "media"', cli)
        self.assertIn('elif command == "media"', runtime)
        self.assertIn("def media_command", extensions)
        self.assertIn("class MediaObservationRoute", media)
        self.assertIn("model_vision_connected", media)

    def test_status_watches_live_metrics_until_sigint_without_stopping_runtime(self):
        cli = (ROOT / "cli" / "dc-m.js").read_text(encoding="utf-8")
        self.assertIn("async function watchAgentStatus", cli)
        self.assertIn("setTimeout", cli)
        self.assertIn("process.once(\"SIGINT\"", cli)
        self.assertIn("Ctrl+C", cli)
        self.assertIn("正答率", cli)
        self.assertIn("前回差分", cli)
        self.assertIn("resolveWait", cli)
        self.assertIn('"updated_at": None', (ROOT / "src" / "self_reflection_worker.py").read_text(encoding="utf-8"))
        status_block = cli[cli.index('if (command === "status") {'):cli.index('if (command === "--help"')]
        self.assertIn("await watchAgentStatus", status_block)
        self.assertNotIn('action: "stop"', status_block)

    def test_cli_exposes_foundation_namespaces_and_legacy_aliases(self):
        cli = (ROOT / "cli" / "dc-m.js").read_text(encoding="utf-8")
        self.assertIn("function normalizeCommand", cli)
        self.assertIn("module.exports = { normalizeCommand }", cli)
        self.assertIn('root === "core"', cli)
        self.assertIn('root === "ai"', cli)
        self.assertIn('root === "foundations"', cli)
        self.assertIn('root === "experiments"', cli)
        self.assertIn('command === "smol-memory"', cli)
        self.assertIn("Core Runtime", cli)
        self.assertIn("External AI", cli)
        self.assertIn("TinyCharGRU", cli)
        self.assertIn("compatibility alias", cli)

    def test_package_declares_dc_m_executable(self):
        package = json.loads((ROOT / "package.json").read_text(encoding="utf-8"))
        self.assertIn("DC-M", package["bin"])
        self.assertEqual(package["name"], "dc-m01")

    def test_runtime_config_uses_explicit_compute_backend_and_dc_route_is_on(self):
        config_path = ROOT / "configs" / "runtime.json"
        self.assertTrue(config_path.exists())
        config = json.loads(config_path.read_text(encoding="utf-8"))
        self.assertIn(config["configured_backend"], {"AUTO", "CPU", "GPU", "NPU"})
        self.assertEqual(config["model_id"], "tiny-char-gru")
        self.assertIs(config["memory_first"], True)

    def test_ui_explains_target_count_and_actual_success_count(self):
        trainer = (ROOT / "src" / "ai" / "native" / "train_sft.py").read_text(encoding="utf-8")
        runtime = (ROOT / "src" / "runtime_cli.py").read_text(encoding="utf-8")
        self.assertIn("成功目標回数 / 成功回数", trainer)
        self.assertIn("推論実行目標回数 / 実行成功回数", runtime)
        self.assertIn("required_successes=1", runtime)
        self.assertIn("成功目標回数 / 成功回数（回答完全一致）", runtime)
        self.assertIn("expected_answer=", runtime)
        self.assertIn("context_policy_command", runtime)
        self.assertIn("feedback_command", runtime)
        self.assertIn("ContextFeedbackSession", runtime)
        self.assertIn("exact_match={'PASS' if exact_answer else 'FAIL'}", runtime)
        self.assertIn("実行経路=", runtime)
        self.assertIn("回答正解=", runtime)


if __name__ == "__main__":
    unittest.main()
