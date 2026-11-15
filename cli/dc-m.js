#!/usr/bin/env node
"use strict";

const fs = require("node:fs");
const path = require("node:path");
const readline = require("node:readline");
const net = require("node:net");
const { spawn, spawnSync } = require("node:child_process");

const ROOT = path.resolve(__dirname, "..");
const CONFIG = path.join(ROOT, "configs", "runtime.json");

function loadSettings() {
  try {
    const value = JSON.parse(fs.readFileSync(CONFIG, "utf8"));
    const legacy = { DC_CPU: "CPU", DC_GPU: "GPU", DC_NPU: "NPU" };
    if (legacy[value.configured_backend]) value.configured_backend = legacy[value.configured_backend];
    if (typeof value.memory_first !== "boolean") value.memory_first = true;
    if (!["AUTO", "CPU", "OPENCL"].includes(String(value.memory_executor || "AUTO").toUpperCase())) value.memory_executor = "AUTO";
    else value.memory_executor = String(value.memory_executor || "AUTO").toUpperCase();
    if (!['adaptive', 'direct'].includes(value.reasoning_mode)) value.reasoning_mode = 'adaptive';
    return value;
  } catch {
    return { schema_version: 1, configured_backend: "CPU", model_id: "tiny-char-gru",
      memory_first: true, memory_executor: "AUTO", reasoning_mode: "adaptive", suppress_gpu_warning: false, test_model_id: "standard",
      user_selected_backend: false, fallback_notice_consumed: false };
  }
}
function saveSettings(value) {
  fs.mkdirSync(path.dirname(CONFIG), { recursive: true });
  const temporary = CONFIG + ".tmp";
  fs.writeFileSync(temporary, JSON.stringify(value, null, 2) + "\n", "utf8");
  fs.renameSync(temporary, CONFIG);
}
const LANG_ARG = process.argv.find(arg => arg === "--lang=en" || arg === "--lang=ja");
let UI_LANG = LANG_ARG ? LANG_ARG.slice("--lang=".length) : (loadSettings().ui_language || "ja");
function tr(ja, en) { return UI_LANG === "en" ? en : ja; }

function ask(question) {
  const rl = readline.createInterface({ input: process.stdin, output: process.stdout });
  return new Promise(resolve => rl.question(question, answer => { rl.close(); resolve(answer); }));
}
function runPython(args, timeout = 20000) {
  const command = process.env.DC_M_PYTHON || "python";
  const result = spawnSync(command, args, { cwd: ROOT, encoding: "utf8", timeout, maxBuffer: 1024 * 1024 });
  return { ok: result.status === 0, stdout: result.stdout || "", stderr: result.stderr || "", error: result.error };
}

function writeDiagnostic(event, payload) {
  const target = path.join(ROOT, "logs", "cli_diagnostics.jsonl");
  fs.mkdirSync(path.dirname(target), { recursive: true });
  fs.appendFileSync(target, JSON.stringify({ timestamp: new Date().toISOString(), event, payload }) + "\n", "utf8");
}
function presentBenchmark(result, kind) {
  writeDiagnostic(kind, { stdout: result.stdout, stderr: result.stderr, ok: result.ok });
  if (!result.ok) {
    console.error(tr("ベンチマークに失敗しました。詳細はログに保存しました。", "Benchmark failed; diagnostics were saved."));
    process.exitCode = 1; return;
  }
  let data;
  try { data = JSON.parse(result.stdout); } catch {
    console.log(tr("処理は完了しました。詳細レポートを確認してください。", "Completed. See the detailed report.")); return;
  }
  if (kind === "backend_benchmark") {
    const cpu = data.cpu_inference || {}; const cached = data.cached_state_cpu_inference || {}; const gpu = data.vulkan_inference || null;
    console.log(tr("推論ベンチマーク完了", "Inference benchmark complete"));
    console.log(tr(`通常CPU: 中央値 ${cpu.median_ms ?? "不明"} ms`, `Native CPU: median ${cpu.median_ms ?? "n/a"} ms`));
    console.log(tr(`状態再利用CPU: 中央値 ${cached.median_ms ?? "不明"} ms（通常CPU比 ${cached.speedup_vs_full_prefix_cpu ?? "不明"}倍）`, `Cached-state CPU: median ${cached.median_ms ?? "n/a"} ms (${cached.speedup_vs_full_prefix_cpu ?? "n/a"}x vs CPU)`));
    if (gpu) console.log(tr(`Vulkan GPU: 中央値 ${gpu.median_ms} ms / CPU一致 ${gpu.matches_cpu ? "はい" : "いいえ"}`, `Vulkan GPU: median ${gpu.median_ms} ms / CPU parity ${gpu.matches_cpu ? "yes" : "no"}`));
    else console.log(tr("Vulkan GPU: 利用不可", "Vulkan GPU: unavailable"));
    console.log(tr("詳細: build/backend_benchmark.json", "Details: build/backend_benchmark.json"));
  } else {
    const modes = data.mode_results || {};
    console.log(tr("自省・メモリ再配置ベンチマーク完了", "Self-reflection / memory-reallocation benchmark complete"));
    for (const [key, label] of [["native_cpu", "通常CPU"], ["native_cpu_tool", "CPU＋検証ツール"], ["reallocated_cpu", "メモリ再配置＋CPU＋検証ツール"]]) {
      const row = modes[key]; if (row && row.available) console.log(tr(`${label}: 正答率 ${((row.direct_exact_accuracy ?? 0) * 100).toFixed(1)}% / 推論中央値 ${row.median_inference_ms ?? "不明"} ms / 全体中央値 ${row.median_end_to_end_ms ?? "不明"} ms`, `${key}: direct exact ${(row.direct_exact_accuracy ?? 0) * 100}% / inference median ${row.median_inference_ms ?? "n/a"} ms / end-to-end median ${row.median_end_to_end_ms ?? "n/a"} ms`));
    }
    console.log(tr("注意: ツール補正後の正答率はモデル単体の学習能力を示しません。", "Tool-corrected accuracy is not the model's standalone accuracy."));
    console.log(tr("詳細: build/self_reflection_benchmark.json", "Details: build/self_reflection_benchmark.json"));
  }
  if (result.stderr && result.stderr.trim()) writeDiagnostic(kind + "_stderr", { stderr: result.stderr });
}

function showBanner(settings) {
  console.log(tr("=== DC-M01 / TinyCharGRU ===", "=== DC-M01 / TinyCharGRU ==="));
  console.log(tr("モデルID=", "Model ID=") + settings.model_id);
  console.log(tr("計算バックエンド=", "Compute backend=") + settings.configured_backend);
  console.log(tr("推論経路=", "Inference route=") + (settings.memory_first ? "DC_MEMORY [ON]" : "MODEL_NATIVE [OFF]"));
  console.log(tr("メモリ演算実行者=", "Memory compute executor=") + (settings.memory_executor || "AUTO"));
  console.log(tr("自省スイッチ=", "Self-reflection switch=") + (settings.reasoning_mode === "adaptive" ? tr("AI自律選択 [ADAPTIVE]", "AI-selected [ADAPTIVE]") : tr("直接推論固定 [DIRECT]", "Direct inference only [DIRECT]")));
  console.log(tr("テストプロファイル=", "Test profile=") + settings.test_model_id);
  console.log(tr("UI言語=", "UI language=") + UI_LANG);
}
function showStatus(status, resolution, settings) {
  const describe = value => value === "OK" ? tr("OK / 利用可能", "OK / available")
    : value === "WARNING" ? tr("注意 / 経路の一部が未接続", "Warning / inference path is not fully connected")
    : value === "404_error" ? tr("未検出 / 利用不可", "Not detected / unavailable") : String(value ?? "unknown");
  console.log(tr("=== 検査結果: バックエンド検出 ===", "=== Check results: backend detection ==="));
  console.log(tr("CPU 実行環境: ", "CPU runtime: ") + describe(status.Termux_CPU));
  console.log(tr("Vulkan GPU 経路: ", "Vulkan GPU path: ") + describe(status.Vulkan_GPU));
  console.log(tr("OpenCL演算デバイス: ", "OpenCL compute device: ") + describe(status.OpenCL_Compute));
  console.log(tr("OpenCL / NPU 経路: ", "OpenCL / NPU path: ") + describe(status.OpenCL_NPU));
  console.log(tr("DCメモリ経路: ハードウェア検出対象外（設定経路。実動作は推論チェックで検証）", "DC memory route: app-level setting, not a hardware probe; actual use is checked during inference health test."));
  console.log(tr("計算バックエンド（設定 / 今回）: ", "Compute backend (configured / this run): ") +
    (resolution ? resolution.configured_backend + " / " + resolution.effective_backend : String(status["DC-M_backend"] ?? "unknown")));
  if (settings) console.log(tr("推論経路: ", "Inference route: ") + (settings.memory_first ? "DC_MEMORY [ON]" : "MODEL_NATIVE [OFF]"));
  if (settings) console.log(tr("メモリ演算実行者: ", "Memory compute executor: ") + (settings.memory_executor || "AUTO"));
  if (status["DC-M_backend"] && status["DC-M_backend"] !== "OK") {
    console.log(tr("検出詳細: ", "Detection detail: ") + status["DC-M_backend"]);
  }
  if (resolution && resolution.fallback) {
    console.log(tr("今回のみ代替先を使用します: ", "Temporary fallback for this run: ") + resolution.effective_backend);
    console.log(tr("保存済みの設定は変更していません: ", "Saved setting remains unchanged: ") + resolution.configured_backend);
  }
}
const RUNTIME_DIR = path.join(ROOT, "runtime");
const RUNTIME_SOCKET = path.join(RUNTIME_DIR, "agent.sock");
function runtimeRequest(payload, timeout = 3000) {
  return new Promise((resolve, reject) => {
    const client = net.createConnection(RUNTIME_SOCKET);
    let data = "";
    const timer = setTimeout(() => { client.destroy(); reject(new Error("AIランタイムへの接続がタイムアウトしました。")); }, timeout);
    client.setEncoding("utf8");
    client.on("connect", () => client.write(JSON.stringify(payload) + "\n"));
    client.on("data", chunk => {
      data += chunk;
      const end = data.indexOf("\n");
      if (end >= 0) { clearTimeout(timer); client.end(); try { resolve(JSON.parse(data.slice(0, end))); } catch (error) { reject(error); } }
    });
    client.on("error", error => { clearTimeout(timer); reject(error); });
  });
}
function runTraining(args = []) {
  const settings = loadSettings();
  const aliases = new Map([
    ["-c", "--config"], ["-e", "--epochs"], ["-b", "--batch-size"],
    ["-l", "--learning-rate"], ["-s", "--seed"], ["-i", "--init-checkpoint"],
    ["-q", "--qat-stage"],
  ]);
  const valueOptions = new Set([
    "--config", "--epochs", "--batch-size", "--learning-rate", "--seed",
    "--rl-steps", "--checkpoint-dir", "--logs-dir", "--init-checkpoint",
    "--qat-stage", "--qat-chunk-size", "--qat-chunks-per-step", "--tool-demo-dir",
  ]);
  const booleanOptions = new Set([
    "--include-approved-teachers", "--evidence-weighting",
    "--external-feedback-weighting", "--include-tool-demos",
    "--without-teachers", "--auto-promote", "--direct",
  ]);
  const parsed = new Map();
  const enabled = new Set();
  for (let index = 0; index < args.length; index++) {
    const raw = args[index];
    const equal = raw.indexOf("=");
    const rawName = equal >= 0 ? raw.slice(0, equal) : raw;
    const option = aliases.get(rawName) || rawName;
    if (valueOptions.has(option)) {
      const value = equal >= 0 ? raw.slice(equal + 1) : args[++index];
      if (typeof value !== "string" || !value || value.startsWith("--")) {
        console.error(tr(`引数 ${option} の値がありません。`, `Missing value for ${option}.`));
        process.exitCode = 2; return;
      }
      parsed.set(option, value);
    } else if (booleanOptions.has(option) && equal < 0) {
      enabled.add(option);
    } else {
      console.error(tr(`学習オプションが不明です: ${raw}`, `Unknown training option: ${raw}`));
      process.exitCode = 2; return;
    }
  }
  const direct = enabled.has("--direct");
  const advancedDirectOptions = [
    ...[...parsed.keys()].filter(option => !["--config", "--epochs"].includes(option)),
    ...[...enabled].filter(option => !["--without-teachers", "--auto-promote", "--direct"].includes(option)),
  ];
  if (!direct && advancedDirectOptions.length) {
    console.error(tr(
      `詳細な学習オプション (${advancedDirectOptions.join(", ")}) は --direct が必要です。通常の学習は永続ジョブ経路を使用してください。`,
      `Advanced trainer options (${advancedDirectOptions.join(", ")}) require --direct. The default path uses persistent learning jobs.`,
    ));
    process.exitCode = 2; return;
  }
  if (direct && (enabled.has("--without-teachers") || enabled.has("--auto-promote"))) {
    console.error(tr("--direct では --without-teachers / --auto-promote は使用できません。", "--without-teachers and --auto-promote are not supported with --direct."));
    process.exitCode = 2; return;
  }
  const requested = parsed.get("--epochs");
  const epochs = requested === undefined
    ? (Number.isInteger(settings.startup_training_epochs) ? settings.startup_training_epochs : 20)
    : Number(requested);
  const maxEpochs = direct ? 120 : 10000;
  if (!Number.isInteger(epochs) || epochs < 1 || epochs > maxEpochs) {
    console.error(tr(`エポック数は1〜${maxEpochs}で指定してください。`, `Epochs must be an integer from 1 to ${maxEpochs}.`));
    process.exitCode = 2; return;
  }
  const configPath = parsed.get("--config") || "configs/experiment.json";

  if (!direct) {
    const trainingArgs = [
      "-m", "src.runtime_cli", "learning-jobs", "start",
      "--config", configPath, "--epochs", String(epochs),
    ];
    if (enabled.has("--without-teachers")) trainingArgs.push("--without-teachers");
    if (enabled.has("--auto-promote")) trainingArgs.push("--auto-promote");
    const result = runPython(trainingArgs, 30000);
    if (result.stdout) {
      try {
        const job = JSON.parse(result.stdout);
        console.log(tr(`学習ジョブを開始しました: ${job.id} (${job.state})`, `Learning job started: ${job.id} (${job.state})`));
        console.log(tr(`状態確認: npx DC-M ai native jobs show ${job.id}`, `Check status: npx DC-M ai native jobs show ${job.id}`));
        console.log(tr(`候補重み: ${job.candidate_checkpoint}`, `Candidate checkpoint: ${job.candidate_checkpoint}`));
      } catch {
        process.stdout.write(result.stdout);
      }
    }
    if (result.stderr) process.stderr.write(result.stderr);
    if (!result.ok) {
      console.error(tr("学習ジョブを開始できませんでした。ゲートと設定を確認してください。", "Could not start the learning job. Check feature gates and configuration."));
      process.exitCode = 1;
    }
    return;
  }

  const lock = path.join(RUNTIME_DIR, "agent.lock");
  if (fs.existsSync(lock)) {
    const pid = Number(fs.readFileSync(lock, "utf8").trim());
    try { process.kill(pid, 0); console.error(tr("直接学習はAIランタイム稼働中に実行できません。先に stop してください。", "Direct training is blocked while the AI runtime is running. Stop it first.")); process.exitCode = 2; return; }
    catch { /* stale lock; the runtime process is no longer present */ }
  }
  const trainingArgs = ["-m", "src.train_sft", "--config", configPath,
    "--epochs", String(epochs), "--promote-best"];
  for (const option of valueOptions) {
    if (["--config", "--epochs"].includes(option) || !parsed.has(option)) continue;
    trainingArgs.push(option, parsed.get(option));
  }
  for (const option of ["--include-approved-teachers", "--evidence-weighting", "--external-feedback-weighting", "--include-tool-demos"]) {
    if (enabled.has(option)) trainingArgs.push(option);
  }
  const result = runPython(trainingArgs, 180000);
  if (result.stdout) process.stdout.write(result.stdout);
  if (result.stderr) process.stderr.write(result.stderr);
  if (!result.ok) {
    console.error(tr("直接学習に失敗しました。", "Direct training failed."));
    process.exitCode = 1;
    return;
  }
  console.log(tr("直接学習完了。", "Direct training complete."));
}

async function start() {
  try {
    const current = await runtimeRequest({ action: "status" });
    if (current.state === "running") { console.log(tr("DC-M01 は既に稼働中です。", "DC-M01 is already running.")); return; }
  } catch { /* no active service */ }
  fs.mkdirSync(RUNTIME_DIR, { recursive: true });
  const log = fs.openSync(path.join(ROOT, "logs", "agent_runtime.log"), "a");
  const child = spawn(process.env.DC_M_PYTHON || "python", ["-m", "src.agent_runtime", "--service"], {
    cwd: ROOT, detached: true, stdio: ["ignore", log, log], env: process.env,
  });
  child.unref();
  fs.closeSync(log);
  for (let attempt = 0; attempt < 60; attempt++) {
    try {
      const state = await runtimeRequest({ action: "status" }, 1000);
      if (state.state === "running") { console.log(tr(`DC-M01 起動 / Provider=${state.provider_id || "tinychargru"} / PID=${state.pid} / タスク=${state.task_count}件`, `DC-M01 started / Provider=${state.provider_id || "tinychargru"} / PID=${state.pid} / ${state.task_count} tasks`)); return; }
    } catch { /* wait for model initialization */ }
    await new Promise(resolve => setTimeout(resolve, 500));
  }
  console.error(tr("ランタイムの起動を確認できません。logs/agent_runtime.log を確認してください。", "Could not confirm runtime startup. Check logs/agent_runtime.log."));
  process.exitCode = 1;
}
function formatDelta(current, previous, key) {
  if (!previous) return "—";
  const delta = Number(current?.[key] || 0) - Number(previous?.[key] || 0);
  return (delta >= 0 ? "+" : "") + delta;
}
function renderLiveAgentStatus(state, previous, backendText = "") {
  const worker = state?.worker || {};
  const total = Number(worker.tasks || 0);
  const correct = Number(worker.correct || 0);
  const incorrect = Number(worker.incorrect || 0);
  const accuracy = total ? (correct / total * 100).toFixed(1) : "0.0";
  const previousTotal = Number(previous?.tasks || 0);
  const previousAccuracy = previousTotal ? Number(previous.correct || 0) / previousTotal * 100 : null;
  const currentAccuracy = correct / Math.max(total, 1) * 100;
  const accuracyDelta = previousAccuracy === null ? "—" :
    (currentAccuracy - previousAccuracy >= 0 ? "+" : "") +
    (currentAccuracy - previousAccuracy).toFixed(2) + "pt";
  const lines = [
    tr("=== DC-M01 ランタイム監視 ===", "=== DC-M01 Runtime Monitor ==="),
    tr("AIランタイム: " + (state?.state === "running" ? "稼働中 / PID=" + state.pid : "停止・接続不可"),
       "AI runtime: " + (state?.state === "running" ? "running / PID=" + state.pid : "stopped / disconnected")),
    tr("Provider: " + (state?.provider_id || "tinychargru"),
       "Provider: " + (state?.provider_id || "tinychargru")),
    tr("Self-Reflection: " + (worker.running ? "実行中" : "停止") + " / 周回=" + (worker.cycles || 0),
       "Self-Reflection: " + (worker.running ? "running" : "stopped") + " / cycles=" + (worker.cycles || 0)),
    tr("検査=" + total + "（" + formatDelta(worker, previous, "tasks") + "） / 正答=" + correct + "（" + formatDelta(worker, previous, "correct") + "） / 誤答=" + incorrect + "（" + formatDelta(worker, previous, "incorrect") + "）",
       "checked=" + total + " (" + formatDelta(worker, previous, "tasks") + ") / correct=" + correct + " (" + formatDelta(worker, previous, "correct") + ") / incorrect=" + incorrect + " (" + formatDelta(worker, previous, "incorrect") + ")"),
    tr("累積正答率=" + accuracy + "%（前回差分 " + accuracyDelta + "） / 直近" + (worker.recent_window_size || 0) + "件=" + (Number(worker.recent_accuracy || 0) * 100).toFixed(1) + "% / 更新=" + (worker.updates || 0) + "（" + formatDelta(worker, previous, "updates") + "） / 語彙外=" + (worker.unrepresentable || 0),
       "overall accuracy=" + accuracy + "% (delta " + accuracyDelta + ") / recent " + (worker.recent_window_size || 0) + "=" + (Number(worker.recent_accuracy || 0) * 100).toFixed(1) + "% / updates=" + (worker.updates || 0) + " (" + formatDelta(worker, previous, "updates") + ") / OOV=" + (worker.unrepresentable || 0)),
    tr("Self-Reflectionバッチ=" + (worker.batch_size || 1) + " / エラー=" + (worker.last_batch_error || "なし"),
       "Self-Reflection batch=" + (worker.batch_size || 1) + " / error=" + (worker.last_batch_error || "none")),
    (() => {
      const economy = worker.learning_economy || {};
      const balance = Number(economy.balance || 0);
      const profit = Number(economy.gross_profit || 0);
      const loss = Number(economy.gross_loss || 0);
      const weight = Number(economy.learning_weight || 1);
      const lastEvent = economy.last_event || {};
      const rewardLevel = lastEvent.agent_reward_level ?? "—";
      const rewardCode = lastEvent.qat_reward_code ?? "—";
      return tr(
        "累積損益=" + (balance >= 0 ? "+" : "") + balance.toFixed(2) +
        " / 総利益=" + profit.toFixed(2) + " / 総損失=" + loss.toFixed(2) +
        " / 学習重み=" + weight.toFixed(2) + "x / 最終報酬=" + rewardLevel + " (QAT=" + rewardCode + ")",
        "Cumulative P/L=" + (balance >= 0 ? "+" : "") + balance.toFixed(2) +
        " / gross profit=" + profit.toFixed(2) + " / gross loss=" + loss.toFixed(2) +
        " / learning weight=" + weight.toFixed(2) + "x / last reward=" + rewardLevel + " (QAT=" + rewardCode + ")"
      );
    })(),
    tr("最終処理タスク=" + (worker.last_task ?? "—") + " / 更新時刻=" + (worker.updated_at ? new Date(worker.updated_at * 1000).toLocaleTimeString() : "—"),
       "last task=" + (worker.last_task ?? "—") + " / updated=" + (worker.updated_at ? new Date(worker.updated_at * 1000).toLocaleTimeString() : "—")),
    "",
    backendText,
    "",
    tr("Ctrl+C で監視を終了（AIランタイムと学習は継続）", "Ctrl+C to exit monitor (AI runtime and learning continue)"),
  ];
  const output = lines.join(String.fromCharCode(10));
  if (process.stdout.isTTY) process.stdout.write(String.fromCharCode(27) + "[H" + String.fromCharCode(27) + "[2J" + output + String.fromCharCode(10));
  else console.log(output + String.fromCharCode(10) + "---");
}
async function watchAgentStatus(backendText = "") {
  let stopped = false;
  let previous = null;
  let resolveWait = null;
  const onInterrupt = () => { stopped = true; if (resolveWait) resolveWait(); };
  process.once("SIGINT", onInterrupt);
  try {
    while (!stopped) {
      let state;
      try {
        state = await runtimeRequest({ action: "status" });
      } catch {
        if (!previous) {
          renderLiveAgentStatus({ state: "stopped", worker: {} }, null, backendText);
          return;
        }
        state = { state: "disconnected", worker: previous };
      }
      renderLiveAgentStatus(state, previous, backendText);
      previous = state.worker ? { ...state.worker } : previous;
      if (state.state !== "running") break;
      await new Promise(resolve => {
        const timer = setTimeout(() => { resolveWait = null; resolve(); }, 1000);
        resolveWait = () => { clearTimeout(timer); resolveWait = null; resolve(); };
        if (stopped) resolveWait();
      });
    }
  } finally {
    process.removeListener("SIGINT", onInterrupt);
    if (stopped) {
      const message = tr("監視を終了しました。ランタイムと学習は継続中です。", "Monitor closed. Runtime and learning remain active.");
      if (process.stdout.isTTY) process.stdout.write(String.fromCharCode(10) + message + String.fromCharCode(10));
      else console.log(message);
    }
  }
}
async function interact() {
  let runtimeState;
  try { runtimeState = await runtimeRequest({ action: "status" }); }
  catch { console.error(tr("AIランタイムが起動していません。先に `npx DC-M core start` を実行してください。", "AI runtime is not running. Run `npx DC-M core start` first.")); process.exitCode = 2; return; }
  console.log(tr(`接続しました / Provider=${runtimeState.provider_id || "tinychargru"}。終了: :quit`, `Connected / Provider=${runtimeState.provider_id || "tinychargru"}. Exit: :quit`));
  const rl = readline.createInterface({ input: process.stdin, output: process.stdout, prompt: "ユーザー> " });
  rl.prompt();
  for await (const line of rl) {
    const prompt = line.trim();
    if ([":quit", "quit", "exit", "終了"].includes(prompt.toLowerCase())) { rl.close(); break; }
    if (!prompt) { rl.prompt(); continue; }
    try { const result = await runtimeRequest({ action: "chat", prompt }, 120000); console.log("AI> " + (result.answer ?? result.error)); }
    catch (error) { console.error(error.message); }
    rl.prompt();
  }
}
async function stopRuntime() {
  try { await runtimeRequest({ action: "stop" }); console.log(tr("停止要求を送信しました。", "Stop request sent.")); }
  catch { console.log(tr("AIランタイムは停止中です。", "AI runtime is already stopped.")); }
}
async function settingsMenu() {
  const settings = loadSettings();
  console.log(tr("=== DC-M 設定 ===", "=== DC-M settings ==="));
  console.log(tr("インストール済みモデル: DC-M01 TinyCharGRU", "Installed model: DC-M01 TinyCharGRU"));
  console.log(tr("選択中のProvider: ", "Selected provider: ") + (settings.provider_id || "tinychargru"));
  console.log(tr("Provider切替: npx DC-M core providers select <id>", "Switch provider: npx DC-M core providers select <id>"));
  console.log(tr("テストプロファイル: ", "Test profile: ") + settings.test_model_id);
  console.log(tr("計算バックエンド: ", "Compute backend: ") + settings.configured_backend);
  console.log(tr("推論経路: ", "Inference route: ") + (settings.memory_first ? "DC_MEMORY [ON]" : "MODEL_NATIVE [OFF]"));
  console.log(tr("メモリ演算実行者: ", "Memory compute executor: ") + (settings.memory_executor || "AUTO"));
  console.log(tr("自省スイッチ: ", "Self-reflection switch: ") + (settings.reasoning_mode === "adaptive" ? tr("AI自律選択 [ADAPTIVE]", "AI-selected [ADAPTIVE]") : tr("直接推論固定 [DIRECT]", "Direct inference only [DIRECT]")));
  console.log(tr("\n操作:", "\nActions:"));
  console.log(tr("  1) 計算バックエンドを CPU に設定", "  1) Set compute backend to CPU"));
  console.log(tr("  2) 計算バックエンドを GPU に設定", "  2) Set compute backend to GPU"));
  console.log(tr("  3) DCメモリベース推論 ↔ モデル標準推論の経路設定（自省スイッチとは独立）", "  3) Set DC memory-based ↔ model-native route (independent from self-reflection switch)"));
  console.log(tr("  4) テストプロファイルを切替（standard ↔ numeric-smoke）", "  4) Toggle test profile (standard ↔ numeric-smoke)"));
  console.log(tr("  5) 自省スイッチを切替（AI自律選択 ↔ 直接推論固定）", "  5) Toggle self-reflection (AI adaptive switch ↔ direct-only)"));
  console.log(tr("  6) メモリ演算実行者を設定（AUTO / CPU / OPENCL）", "  6) Set memory compute executor (AUTO / CPU / OPENCL)"));
  if (settings.configured_backend === "NPU") {
    console.log(tr("NPU設定は旧形式互換のため保持されていますが、現行ランタイムにNPU実行器は未統合です。実際の実行はfallbackします。", "The legacy NPU setting is preserved for compatibility, but no NPU executor is integrated; runtime execution will fall back."));
  }
  const selection = await ask(tr("選択 [1-6、Enterで取消]: ", "Select [1-6, Enter cancels]: "));
  if (selection === "") {
    console.log(tr("取消しました。設定は変更していません。", "Cancelled; settings unchanged."));
    return;
  }
  if (selection === "3") {
    settings.memory_first = !Boolean(settings.memory_first);
    saveSettings(settings);
    console.log(tr("推論経路を保存しました: ", "Saved inference route: ") + (settings.memory_first ? "DC_MEMORY [ON]" : "MODEL_NATIVE [OFF]"));
    console.log(settings.memory_first
      ? tr("DC_MEMORY: メモリ再配置・コンテキスト選択の経路。自省スイッチは不確実性や失敗に応じて別途ON/OFFします。", "DC_MEMORY: context-selection and logical-reallocation route. The self-reflection switch separately reacts to uncertainty and failures.")
      : tr("MODEL_NATIVE: DC MemoryWorkspaceを迂回する経路。自省スイッチは設定に従い独立して動作します。", "MODEL_NATIVE: bypasses DC MemoryWorkspace. The self-reflection switch remains independently configured."));
    console.log(tr("計算バックエンド設定は変更していません。", "Compute backend setting was not changed."));
    return;
  }
  if (selection === "4") {
    settings.test_model_id = settings.test_model_id === "numeric-smoke" ? "standard" : "numeric-smoke";
    saveSettings(settings);
    console.log(tr("テストプロファイルを保存しました: ", "Saved test profile: ") + settings.test_model_id);
    return;
  }
  if (selection === "6") {
    const requested = (await ask(tr("実行者 [AUTO/CPU/OPENCL]: ", "Executor [AUTO/CPU/OPENCL]: "))).trim().toUpperCase();
    if (!["AUTO", "CPU", "OPENCL"].includes(requested)) {
      console.log(tr("指定が不正です。設定は変更していません。", "Invalid executor; settings unchanged."));
      return;
    }
    settings.memory_executor = requested;
    saveSettings(settings);
    console.log(tr("メモリ演算実行者を保存しました: ", "Saved memory compute executor: ") + requested);
    console.log(tr("AUTOは実OpenCLデバイスが列挙できる場合のみOpenCLを使用し、それ以外はCPUへ戻ります。", "AUTO uses OpenCL only when a real device is enumerated; otherwise it falls back to CPU."));
    return;
  }
  if (selection === "5") {
    settings.reasoning_mode = settings.reasoning_mode === "adaptive" ? "direct" : "adaptive";
    saveSettings(settings);
    console.log(tr("自省スイッチを保存しました: ", "Saved self-reflection switch: ") +
      (settings.reasoning_mode === "adaptive" ? tr("AI自律選択（不確実性・失敗・メモリ余裕でON/OFF）", "AI adaptive (switches based on uncertainty, failures, and memory headroom)") : tr("直接推論固定", "Direct inference only")));
    return;
  }
  const map = { "1": "CPU", "2": "GPU" };
  if (!map[selection]) {
    console.log(tr("選択が不正です。設定は変更していません。", "Invalid selection; settings unchanged."));
    return;
  }
  settings.configured_backend = map[selection];
  settings.user_selected_backend = true;
  settings.fallback_notice_consumed = false;
  saveSettings(settings);
  console.log(tr("計算バックエンドを保存しました: ", "Saved compute backend: ") + settings.configured_backend);
  console.log(tr("推論経路は独立設定です: ", "Inference route is independent: ") + (settings.memory_first ? "DC_MEMORY [ON]" : "MODEL_NATIVE [OFF]"));
}
function runHealth(args = []) {
  const settings = loadSettings();
  const backend = args[0] || settings.configured_backend || "CPU";
  const seconds = args[1] === undefined ? 5 : Number(args[1]);
  if (!["CPU", "GPU", "NPU", "AUTO"].includes(String(backend).toUpperCase())) {
    console.error(tr("バックエンドは CPU / GPU / NPU / AUTO を指定してください。", "Backend must be CPU / GPU / NPU / AUTO."));
    process.exitCode = 2; return;
  }
  if (!Number.isInteger(seconds) || seconds < 1 || seconds > 10) {
    console.error(tr("実行秒数は1〜10の整数を指定してください。", "Duration must be an integer from 1 to 10 seconds."));
    process.exitCode = 2; return;
  }
  console.log(tr("推論ヘルスチェックを開始します。", "Starting inference health check."));
  const result = runPython(["-m", "src.runtime_cli", "health", String(backend).toUpperCase(), String(seconds)], 30000);
  if (result.stdout) process.stdout.write(result.stdout);
  if (result.stderr) writeDiagnostic("health_stderr", { stderr: result.stderr });
  if (!result.ok) {
    console.error(tr("ヘルスチェックに失敗しました。詳細は logs/cli_diagnostics.jsonl を確認してください。", "Health check failed. See logs/cli_diagnostics.jsonl for diagnostics."));
    process.exitCode = 1;
  } else {
    console.log(tr("ヘルスチェック完了。", "Health check completed."));
  }
}

function runSelfReflectionBenchmark() {
  const result = runPython(["-m", "src.concept_benchmark", "--repeats", "2"], 180000);
  presentBenchmark(result, "self_reflection_benchmark");
}
function runBenchmark() {
  const result = runPython(["-m", "src.runtime_benchmark", "--repeats", "20"], 120000);
  presentBenchmark(result, "backend_benchmark");
}
async function openHtmlDashboard() {
  const port = 8878;
  const url = `http://127.0.0.1:${port}/`;
  const probe = () => new Promise(resolve => {
    const socket = net.createConnection({ host: "127.0.0.1", port });
    socket.setTimeout(350);
    socket.once("connect", () => { socket.destroy(); resolve(true); });
    socket.once("error", () => resolve(false));
    socket.once("timeout", () => { socket.destroy(); resolve(false); });
  });
  if (!(await probe())) {
    fs.mkdirSync(path.join(ROOT, "logs"), { recursive: true });
    const log = fs.openSync(path.join(ROOT, "logs", "benchmark_dashboard_server.log"), "a");
    const child = spawn(process.env.DC_M_PYTHON || "python", ["-m", "src.benchmark_dashboard", "--port", String(port)], {
      cwd: ROOT, detached: true, stdio: ["ignore", log, log], env: process.env,
    });
    child.unref(); fs.closeSync(log);
    let ready = false;
    for (let i = 0; i < 30; i++) {
      await new Promise(resolve => setTimeout(resolve, 200));
      if (await probe()) { ready = true; break; }
    }
    if (!ready) {
      console.error(tr("HTMLサーバーを起動できません。logs/benchmark_dashboard_server.log を確認してください。", "Could not start HTML server; inspect logs/benchmark_dashboard_server.log."));
      process.exitCode = 1; return;
    }
  }
  console.log(tr(`DC-M HTML: ${url}`, `DC-M HTML: ${url}`));
  const opened = spawnSync("termux-open-url", [url], { encoding: "utf8" });
  if (opened.error || opened.status !== 0) console.log(tr("ブラウザを自動起動できない場合は上記URLを開いてください。", "Open the URL above manually if the browser did not launch."));
}

// Normalize the public, capability-oriented command tree into the existing
// implementation entry points. Legacy flat commands remain supported aliases.
// This compatibility alias layer intentionally keeps old entry points stable.
function normalizeCommand(args) {
  const [root, area, action, ...rest] = args;
  if (root === "-c") return normalizeCommand(["core", ...args.slice(1)]);
  if (root === "-m") return normalizeCommand(["foundation", "memory", ...args.slice(1)]);
  if (root === "demo") return ["demo", ...args.slice(1)];
  if (root === "core") {
    if (["start", "status", "stop"].includes(area)) return [area, ...args.slice(2)];
    if (area === "config") return ["settings", ...args.slice(2)];
    if (area === "providers") return ["provider-registry", ...args.slice(2)];
    return ["--help"];
  }
  if (root === "ai") {
    if (area === "chat") return ["interact", ...args.slice(2)];
    if (area === "native" && action === "train") return ["train", ...rest];
    if (area === "native" && action === "status") return ["status", ...rest];
    if (area === "native" && action === "teacher") return ["teacher-data", ...rest];
    if (area === "native" && action === "jobs") return ["learning-jobs", ...rest];
    if (area === "native" && action === "token-candidates") return ["token-candidates", ...rest];
    if (area === "test" || area === "tests") return ["model-tests", action || "list", ...rest];
    if (area === "external" && action === "memory-test") return ["smol-memory", ...rest];
    if (area === "external" && action === "benchmark") return ["external-memory-benchmark", ...rest];
    return ["--help"];
  }
  if (root === "foundation" || root === "foundations") {
    if (area === "memory") {
      if (action === "history") return ["md-cache", ...rest];
      if (action === "compute") return ["memory-compute", ...rest];
      return ["memory", ...args.slice(2)];
    }
    if (area === "compute") {
      if (action === "health") return ["health", ...rest];
      if (action === "status") return ["status", ...rest];
      if (action === "benchmark") return ["benchmark", ...rest];
      if (action === "route") return ["route", ...rest];
      return ["--help"];
    }
    if (area === "learning") {
      if (action === "self-reflection") return ["self-reflection", ...rest];
      if (action === "forecast") return ["forecast", ...rest];
      if (action === "forecast-compare") return ["forecast-compare", ...rest];
      if (action === "tool") return ["tool", ...rest];
      return ["--help"];
    }
    if (area === "execution" && action === "action") return ["agent-action", ...rest];
    if (area === "execution" && action === "demo") return ["demo", ...rest];
    return ["--help"];
  }
  if (root === "experiments") {
    if (area === "external-memory") return ["smol-memory", ...args.slice(2)];
    if (area === "self-reflection") return ["self-reflection", ...args.slice(2)];
    if (area === "media") return ["media", ...args.slice(2)];
    return ["--help"];
  }
  if (root === "interface" && area === "dashboard") return ["html", ...args.slice(2)];
  if (root === "capabilities") return ["capabilities", ...args.slice(1)];
  return args;
}

async function main() {
  const rawArgs = process.argv.slice(2).filter(arg => arg !== "--lang=en" && arg !== "--lang=ja");
  const args = normalizeCommand(rawArgs);
  const command = args[0];
  if (LANG_ARG) {
    const settings = loadSettings();
    settings.ui_language = UI_LANG;
    saveSettings(settings);
  }
  if (command === "capabilities") {
    const { listCapabilities, renderCapabilities } = require("./capabilities");
    const action = args[1] || "list";
    if (action === "list") {
      console.log(renderCapabilities(listCapabilities(), UI_LANG));
      return;
    }
    if (action === "json") {
      console.log(JSON.stringify(listCapabilities(), null, 2));
      return;
    }
    if (action === "show" && args[2]) {
      const item = listCapabilities().find(entry => entry.id === args[2]);
      if (!item) { console.error(tr("機能IDが見つかりません: ", "Unknown capability ID: ") + args[2]); process.exitCode = 2; return; }
      console.log(JSON.stringify(item, null, 2));
      return;
    }
    console.error(tr("使い方: npx DC-M capabilities list|json|show ID", "Usage: npx DC-M capabilities list|json|show ID"));
    process.exitCode = 2;
    return;
  }
  if (command === "freeze") {
    const result = runPython(["-m", "src.runtime_cli", "freeze", ...args.slice(1)], 30000);
    if (result.stdout) process.stdout.write(result.stdout);
    if (result.stderr) process.stderr.write(result.stderr);
    if (!result.ok) process.exitCode = 1;
    return;
  }
  if (command === "-html" || command === "html") return openHtmlDashboard();
  if (command === "start") return start();
  if (command === "interact") return interact();
  if (command === "stop") return stopRuntime();
  if (command === "train") return runTraining(args.slice(1));
  if (command === "-s" || command === "--settings" || command === "settings") return settingsMenu();
  if (command === "benchmark") return runBenchmark();
  if (command === "health") return runHealth(args.slice(1));
  if (command === "tool" || command === "memory-view") {
    const result = runPython(["-m", "src.runtime_cli", command, ...args.slice(1)], 30000);
    if (result.stdout) process.stdout.write(result.stdout);
    if (result.stderr) process.stderr.write(result.stderr);
    if (!result.ok) process.exitCode = 1;
    return;
  }
  if (command === "self-reflection") {
    const action = args[1] || "status";
    if (action === "benchmark") return runSelfReflectionBenchmark();
    const result = runPython(["-m", "src.runtime_cli", "self-reflection", action, ...args.slice(2)], 30000);
    if (result.stdout) process.stdout.write(result.stdout);
    if (result.stderr) process.stderr.write(result.stderr);
    if (!result.ok) process.exitCode = 1;
    return;
  }
  if (command === "memory-compute") {
    const action = args[1] || "status";
    const result = runPython(["-m", "src.runtime_cli", "memory-compute", action, ...args.slice(2)], action === "benchmark" ? 120000 : 30000);
    if (result.stdout) process.stdout.write(result.stdout);
    if (result.stderr) writeDiagnostic("memory_compute_stderr", { stderr: result.stderr });
    if (!result.ok) process.exitCode = 1;
    return;
  }
  if (command === "provider-registry" || command === "teacher-data" || command === "learning-jobs" || command === "token-candidates" || command === "model-tests" || command === "external-memory-benchmark") {
    const result = runPython(["-m", "src.runtime_cli", command, ...args.slice(1)], 30000);
    if (result.stdout) process.stdout.write(result.stdout);
    if (result.stderr) process.stderr.write(result.stderr);
    if (!result.ok) process.exitCode = 1;
    return;
  }
  if (command === "smol-memory") {
    const result = runPython(["-m", "src.runtime_cli", "smol-memory", ...args.slice(1)], 120000);
    if (result.stdout) process.stdout.write(result.stdout);
    if (result.stderr) process.stderr.write(result.stderr);
    if (!result.ok) process.exitCode = 1;
    return;
  }
  if (command === "state-response") {
    const result = runPython(["-m", "src.runtime_cli", "state-response", ...args.slice(1)], 30000);
    if (result.stdout) process.stdout.write(result.stdout);
    if (result.stderr) process.stderr.write(result.stderr);
    if (!result.ok) process.exitCode = 1;
    return;
  }
  if (command === "memory") {
    const result = runPython(["-m", "src.runtime_cli", "memory", ...args.slice(1)], 30000);
    if (result.stdout) process.stdout.write(result.stdout);
    if (result.stderr) process.stderr.write(result.stderr);
    if (!result.ok) process.exitCode = 1;
    return;
  }
  if (command === "md-cache") {
    const result = runPython(["-m", "src.runtime_cli", "md-cache", ...args.slice(1)], 30000);
    if (!result.ok) { console.error(result.stderr || result.stdout); process.exitCode = 1; }
    else process.stdout.write(result.stdout);
    return;
  }
  if (command === "demo") {
    const result = runPython(["-m", "src.runtime_cli", "demo", ...args.slice(1)], 30000);
    if (!result.ok) { console.error(result.stderr || result.stdout); process.exitCode = 1; }
    else process.stdout.write(result.stdout);
    return;
  }
  if (command === "forecast-compare") {
    const result = runPython(["-m", "src.runtime_cli", "forecast-compare", ...args.slice(1)], 30000);
    if (!result.ok) { console.error(result.stderr || result.stdout); process.exitCode = 1; }
    else process.stdout.write(result.stdout);
    return;
  }
  if (command === "forecast") {
    const result = runPython(["-m", "src.runtime_cli", "forecast", ...args.slice(1)], 30000);
    if (result.stdout) process.stdout.write(result.stdout);
    if (result.stderr) process.stderr.write(result.stderr);
    if (!result.ok) process.exitCode = 1;
    return;
  }
  if (command === "media") {
    const result = runPython(["-m", "src.runtime_cli", "media", ...args.slice(1)], 30000);
    if (result.stdout) process.stdout.write(result.stdout);
    if (result.stderr) writeDiagnostic("media_stderr", { stderr: result.stderr });
    if (!result.ok) process.exitCode = 1;
    return;
  }
  if (command === "route") {
    const action = args[1] || "status";
    const timeout = action === "benchmark" ? 180000 : 30000;
    const result = runPython(["-m", "src.runtime_cli", "route", action, ...args.slice(2)], timeout);
    if (result.stdout) process.stdout.write(result.stdout);
    if (result.stderr) process.stderr.write(result.stderr);
    if (!result.ok) process.exitCode = 1;
    return;
  }
  if (command === "agent-action") {
    const action = args[1];
    if (!action) {
      console.error(tr("使い方: npx DC-M agent-action state.inspect|capabilities.inspect|snapshot.set_count|route.choose [JSON]", "Usage: npx DC-M agent-action state.inspect|capabilities.inspect|snapshot.set_count|route.choose [JSON]"));
      process.exitCode = 2;
      return;
    }
    const result = runPython(["-m", "src.runtime_cli", "agent-action", action, ...args.slice(2)], 30000);
    if (result.stdout) process.stdout.write(result.stdout);
    if (result.stderr) process.stderr.write(result.stderr);
    if (!result.ok) process.exitCode = 1;
    return;
  }
  if (command === "status") {
    const settings = loadSettings();
    const result = runPython(["-m", "src.runtime_cli", "session", settings.configured_backend], 30000);
    if (!result.ok) {
      if (result.stderr) process.stderr.write(result.stderr);
      process.exitCode = 2; return;
    }
    let backendText = "";
    try {
      const session = JSON.parse(result.stdout);
      const originalLog = console.log;
      const rows = [];
      console.log = (...values) => rows.push(values.join(" "));
      try { showStatus(session.status, session.resolution, settings); }
      finally { console.log = originalLog; }
      backendText = rows.join(String.fromCharCode(10));
    } catch { console.error(tr("バックエンド検出の応答が不正です。", "Invalid backend detection response.")); process.exitCode = 2; return; }
    await watchAgentStatus(backendText);
    return;
  }
  if (command === "--help" || command === "-h" || !command) {
    console.log(tr(
      `DC-M01 / 機能アクセスコマンド

Core Runtime（基盤サービス）:
  npx DC-M start                           標準起動入口（Core Runtime）\n  npx DC-M -c start|status|stop|config    Core Runtime の短縮入口
  npx DC-M -c providers list|show ID|select ID
  npx DC-M capabilities list|json|show ID
  npx DC-M freeze status | global on|off REASON | set FEATURE on|off REASON

AI Providers（モデル選択）:
  npx DC-M ai chat                         対話（現在の既定Native AI）
  npx DC-M ai native train [--epochs=N] [--config=FILE] [--without-teachers] [--auto-promote] [--direct]
  npx DC-M ai native jobs list|start|show ID|cancel ID|promote ID|rollback ID
  npx DC-M ai native teacher list|ingest JSON|approve ID JSON|reject ID REASON|training-pairs
  npx DC-M ai native status                既定AIランタイム監視
  npx DC-M ai external memory-test PROMPT  外部AI＋DC-Mメモリ実験\n  npx DC-M ai external benchmark TASKS.json  外部AIメモリ比較

Shared Foundations（共通機能）:
  npx DC-M foundation memory ...           記憶・状態
  npx DC-M foundation memory history ...   Markdown履歴キャッシュ
  npx DC-M foundation memory compute ...   メモリ計算実験
  npx DC-M foundation compute health|benchmark|route
  npx DC-M foundation learning self-reflection status|solve|benchmark (forecast|tool ...)
  npx DC-M foundation execution action ACTION [JSON]

Experiments / Interfaces:
  npx DC-M experiments external-memory PROMPT [--state JSON]
  npx DC-M experiments self-reflection ...
  npx DC-M experiments media ...
  npx DC-M interface dashboard
  npx DC-M settings

その他の機能:
  npx DC-M state-response [--snapshot-count 12..120]
  npx DC-M media inspect PATH ...
  npx DC-M forecast --scenario @FILE [--svg OUT.svg] [--compact]
  npx DC-M forecast-compare COMPARISON.json [--svg OUT.svg]
  npx DC-M tool force calculator EXPRESSION [CANDIDATE]
  npx DC-M memory-view list|read ID|status

短縮コマンド:
  npx DC-M -c start|status|stop|config    Core Runtime の短縮形（start は DC-M start と同じ）
  npx DC-M -m history list|recent          記憶履歴の短縮形
  npx DC-M -html                           HTMLダッシュボード（起動・表示。学習HTML取込はDashboard内）
  学習: 既定は永続候補ジョブ。旧同期Trainerは --direct を明示
  学習短縮形: -c CONFIG / -e EPOCHS / -b BATCH / -l RATE / -s SEED / -i CHECKPOINT / -q QAT_STAGE

互換性:
  旧形式の start / interact / status / stop / train / memory / route 等も維持。
  これらは新しい機能カテゴリへの互換エイリアスです。
  --lang=ja / --lang=en は表示言語のみを変更します。`,
      `DC-M01 / Capability-oriented command access

Core Runtime:
  npx DC-M start                           Canonical runtime startup\n  npx DC-M -c status|stop|config           Core Runtime shortcut
  npx DC-M -c providers list|show ID|select ID
  npx DC-M capabilities list|json|show ID
  npx DC-M freeze status | global on|off REASON | set FEATURE on|off REASON

AI Providers:
  npx DC-M ai chat                         Chat with the current default native AI
  npx DC-M ai native train [--epochs=N] [--config=FILE] [--without-teachers] [--auto-promote] [--direct]
  npx DC-M ai native jobs list|start|show ID|cancel ID|promote ID|rollback ID
  npx DC-M ai native teacher list|ingest JSON|approve ID JSON|reject ID REASON|training-pairs
  npx DC-M ai native status                Monitor the default AI runtime
  npx DC-M ai external memory-test PROMPT  External AI + DC-M memory experiment
  npx DC-M ai external benchmark TASKS.json  External memory comparison

Shared Foundations:
  npx DC-M foundation memory ...           Memory and state
  npx DC-M foundation memory history ...   Markdown history cache
  npx DC-M foundation memory compute ...   Memory-compute experiment
  npx DC-M foundation compute health|benchmark|route
  npx DC-M foundation learning self-reflection status|solve|benchmark (forecast|tool ...)
  npx DC-M foundation execution action ACTION [JSON]

Experiments / Interfaces:
  npx DC-M experiments external-memory PROMPT [--state JSON]
  npx DC-M experiments self-reflection ...
  npx DC-M experiments media ...
  npx DC-M interface dashboard
  npx DC-M settings

Other commands:
  npx DC-M state-response [--snapshot-count 12..120]
  npx DC-M media inspect PATH ...
  npx DC-M forecast --scenario @FILE [--svg OUT.svg] [--compact]
  npx DC-M forecast-compare COMPARISON.json [--svg OUT.svg]
  npx DC-M tool force calculator EXPRESSION [CANDIDATE]
  npx DC-M memory-view list|read ID|status

Shortcuts:
  npx DC-M -c start|status|stop|config    Core Runtime shortcut (same as DC-M start)
  npx DC-M -m history list|recent          Memory history shortcut
  npx DC-M -html                           HTML dashboard (start/open; teacher HTML import is inside)
  Training: persistent candidate job by default; add --direct for the legacy synchronous trainer
  Training shortcuts: -c CONFIG / -e EPOCHS / -b BATCH / -l RATE / -s SEED / -i CHECKPOINT / -q QAT_STAGE

Compatibility:
  Legacy flat commands (start / interact / status / stop / train / memory / route, etc.) remain aliases.
  --lang=ja / --lang=en changes presentation language only.`
    ));
    return;
  }
  console.error(tr("不明なコマンド: ", "Unknown command: ") + command);
  process.exitCode = 2;
}
if (require.main === module) {
  main().catch(error => { console.error(error.stack || error); process.exitCode = 1; });
}

module.exports = { normalizeCommand };
