#!/usr/bin/env bash
set -euo pipefail

# KAITO9999/DC-M01 docs/ 一括整理スクリプト
# リポジトリルート（docs/ の親ディレクトリ）で実行してください。

move_if_exists() {
  local src="$1"
  local dst="$2"
  if [ -e "$src" ]; then
    mkdir -p "$(dirname "$dst")"
    if git ls-files --error-unmatch "$src" >/dev/null 2>&1; then
      git mv "$src" "$dst"
    else
      mv "$src" "$dst"
    fi
    echo "MOVED: $src -> $dst"
  fi
}

mkdir -p \
  docs/plans/_master \
  docs/plans/native/P0_P1_P4 \
  docs/plans/native/P1_P2_multimodal \
  docs/plans/native/P3_effective_neuron \
  docs/plans/native/P6_backend \
  docs/plans/research/P1_representation \
  docs/plans/research/P0_P4_unified_roadmap \
  docs/candidates/_registry \
  docs/candidates/native/P0_P4_reasoning_eval \
  docs/candidates/native/P1_benchmark_weight_edit \
  docs/candidates/native/P4_memory_chsr \
  docs/candidates/native/P6_resource_autonomy \
  docs/candidates/native/cross_runtime_arch \
  docs/candidates/research/P0_P4_tool_action \
  docs/candidates/research/P1_latent_and_transfer \
  docs/candidates/research/P1_P3_embedding_neuron \
  docs/candidates/research/P2_P4_multimodal_world \
  docs/candidates/research/P3_P4_memory_calibration \
  docs/candidates/research/P6_execution_backend \
  docs/specs \
  docs/archive/2026-10_initial_architecture \
  docs/archive/2026-11_qwen_mainline_superseded \
  docs/archive/2026-12_ncm_hdlm_superseded \
  docs/archive/extracted_history

# 1. plans/
move_if_exists docs/core_design_philosophy.md docs/plans/_master/core_design_philosophy.md
move_if_exists docs/TERMINAL_GOALS_memory-world-checklist-hyai.md docs/plans/_master/TERMINAL_GOALS_memory-world-checklist-hyai.md
move_if_exists docs/2026-11-13_master-implementation-plan.md docs/plans/_master/2026-11-13_master-implementation-plan.md
move_if_exists docs/EXECUTION_QUEUE.md docs/plans/_master/EXECUTION_QUEUE.md

move_if_exists docs/2026-11-13_language-virtual-linux-demo-learning-plan.md docs/plans/native/P0_P1_P4/2026-11-13_language-virtual-linux-demo-learning-plan.md
move_if_exists docs/2026-11-11_gru-native-multimodal-rebuild-plan.md docs/plans/native/P1_P2_multimodal/2026-11-11_gru-native-multimodal-rebuild-plan.md
move_if_exists docs/2026-11-13_effective-neuron-system-plan.md docs/plans/native/P3_effective_neuron/2026-11-13_effective-neuron-system-plan.md
move_if_exists docs/BACKEND_EXECUTION_MATRIX.md docs/plans/native/P6_backend/BACKEND_EXECUTION_MATRIX.md

move_if_exists docs/2026-12-09_hmdlm-integration.md docs/plans/research/P1_representation/2026-12-09_hmdlm-integration.md
move_if_exists docs/2026-12-02_unified-learning-and-runtime-roadmap.md docs/plans/research/P0_P4_unified_roadmap/2026-12-02_unified-learning-and-runtime-roadmap.md

# 2. candidates/
move_if_exists docs/2026-11-28_research-sources-index.md docs/candidates/_registry/2026-11-28_research-sources-index.md
move_if_exists docs/research-candidates/2026-12-05_research-candidates.md docs/candidates/_registry/2026-12-05_research-candidates.md

move_if_exists docs/2026-12-12_adaptive-thinking-neuralese-and-evaluator-plan.md docs/candidates/native/P0_P4_reasoning_eval/2026-12-12_adaptive-thinking-neuralese-and-evaluator-plan.md
move_if_exists docs/2026-12-08_benchmark-and-weight-edit-plan.md docs/candidates/native/P1_benchmark_weight_edit/2026-12-08_benchmark-and-weight-edit-plan.md
move_if_exists docs/2026-12-08_conversation-history-snapshot-retrieval.md docs/candidates/native/P4_memory_chsr/2026-12-08_conversation-history-snapshot-retrieval.md
move_if_exists docs/2026-11-28_resource-budget-autonomy-track.md docs/candidates/native/P6_resource_autonomy/2026-11-28_resource-budget-autonomy-track.md
move_if_exists docs/2026-11-29_integrated-runtime-reasoning-architecture.md docs/candidates/native/cross_runtime_arch/2026-11-29_integrated-runtime-reasoning-architecture.md

move_if_exists docs/2026-11-28_research-track-flowagent-tool-planning.md docs/candidates/research/P0_P4_tool_action/2026-11-28_research-track-flowagent-tool-planning.md
move_if_exists docs/2026-11-28_research-track-lara-vla-iterative-latent-action.md docs/candidates/research/P0_P4_tool_action/2026-11-28_research-track-lara-vla-iterative-latent-action.md
move_if_exists docs/2026-12-02_diffusion-native-tool-execution-study.md docs/candidates/research/P0_P4_tool_action/2026-12-02_diffusion-native-tool-execution-study.md

move_if_exists docs/2026-11-28_research-track-coconut-continuous-thought.md docs/candidates/research/P1_latent_and_transfer/2026-11-28_research-track-coconut-continuous-thought.md
move_if_exists docs/2026-11-28_research-track-latent-ecot-efficiency.md docs/candidates/research/P1_latent_and_transfer/2026-11-28_research-track-latent-ecot-efficiency.md
move_if_exists docs/2026-12-09_teacher-transfer-and-language-integrity.md docs/candidates/research/P1_latent_and_transfer/2026-12-09_teacher-transfer-and-language-integrity.md

move_if_exists docs/2026-11-28_embedding-representation-and-cuvs-track.md docs/candidates/research/P1_P3_embedding_neuron/2026-11-28_embedding-representation-and-cuvs-track.md
move_if_exists docs/2026-11-13_effective-neuron-research-plan.md docs/candidates/research/P1_P3_embedding_neuron/2026-11-13_effective-neuron-research-plan.md

move_if_exists docs/2026-11-28_research-track-pearl-predictive-embedding.md docs/candidates/research/P2_P4_multimodal_world/2026-11-28_research-track-pearl-predictive-embedding.md

move_if_exists docs/2026-12-09_sequence-memory-inference-candidates.md docs/candidates/research/P3_P4_memory_calibration/2026-12-09_sequence-memory-inference-candidates.md
move_if_exists docs/2026-12-08_knowledge-boundary-and-calibration-plan.md docs/candidates/research/P3_P4_memory_calibration/2026-12-08_knowledge-boundary-and-calibration-plan.md
move_if_exists docs/2026-11-28_self-improvement-learning-track.md docs/candidates/research/P3_P4_memory_calibration/2026-11-28_self-improvement-learning-track.md

move_if_exists docs/2026-11-29_burn-first-native-execution-plan.md docs/candidates/research/P6_execution_backend/2026-11-29_burn-first-native-execution-plan.md

# 3. specs/
move_if_exists docs/ACTIVE_PATH.md docs/specs/ACTIVE_PATH.md
move_if_exists docs/COMMANDS.md docs/specs/COMMANDS.md
move_if_exists docs/FOUNDATION_ARCHITECTURE.md docs/specs/FOUNDATION_ARCHITECTURE.md
move_if_exists docs/PROVIDER_LEARNING_ROUTE.md docs/specs/PROVIDER_LEARNING_ROUTE.md
move_if_exists docs/LEARNING_DATA_CANDIDATES.md docs/specs/LEARNING_DATA_CANDIDATES.md
move_if_exists docs/DELTA_STATE_PROGRESSION.md docs/specs/DELTA_STATE_PROGRESSION.md
move_if_exists docs/2026-11-28_crosscutting-replacement-audit.md docs/specs/2026-11-28_crosscutting-replacement-audit.md
move_if_exists docs/2026-10-31_reward_control.md docs/specs/2026-10-31_reward_control.md
move_if_exists docs/2026-11-05_utf8_memory_layout.md docs/specs/2026-11-05_utf8_memory_layout.md
move_if_exists docs/2026-11-06_evidence_weighting.md docs/specs/2026-11-06_evidence_weighting.md
move_if_exists docs/2026-11-13_p6-local-placement-runtime.md docs/specs/2026-11-13_p6-local-placement-runtime.md

# 4. archive/ (10/29 - 11/29)
for f in \
  architecture_plan.md \
  agent_training_plan_2026-10-30.md \
  implementation_status_2026-10-29.md \
  elite_rl_design.md \
  gpu_feasibility_audit_2026-10-29.md \
  qat_context_memory_design_2026-10-29.md \
  reward_learning_research_2026-10-29.md \
  2026-10-30_learning_economy.md \
  2026-10-30_forecast_attention_staged-memory.md \
  2026-10-30_fps_adaptive_snapshots_and_model_assessment.md \
  2026-10-31_forecast_conservative.json \
  2026-10-31_forecast_moderate.json \
  2026-10-31_forecast_optimistic.json \
  2026-10-31_memory_first_reasoning_opencl.md \
  2026-10-31_research_curve_comparison.md \
  2026-11-04_360m_inference_console.md; do
  move_if_exists "docs/$f" "docs/archive/2026-10_initial_architecture/$f"
done

for f in \
  2026-11-04_qwen35_recurrent_step.md \
  2026-11-05_memory_reasoning_intent_and_priorities.md \
  STRUCTURE_AUDIT_2026-11-05.md \
  2026-11-06_resume-state.md \
  2026-11-08-recurrent-model-conversion.md \
  2026-11-09-memory-first-workbench-expansion.md \
  2026-11-09_memory-first-implementation-roadmap.md \
  2026-11-09_memory-first-implementation-status.md \
  DC-M01_SYSTEM_ARCHITECTURE_REVIEW_2026-11-09.md \
  2026-11-10_qwen35-quantization-assessment.md \
  2026-11-11_tinychargru_unified_multimodal_status.md \
  2026-11-13_architecture-audit.md \
  2026-11-13_design-implementation-reconciliation.md \
  2026-11-13_p6-learning-method-review.md; do
  move_if_exists "docs/$f" "docs/archive/2026-11_qwen_mainline_superseded/$f"
done

for f in \
  2026-11-14_auto-placement-and-training-review.md \
  2026-11-14_batch-memory-and-training-diagnostics.md \
  2026-11-14_qwen35-and-training-review.md \
  2026-11-15_acceleration-and-learning-expansion.md \
  2026-11-15_architecture-and-context-replacement-audit.md \
  2026-11-15_cpu-thread-budget.md \
  2026-11-15_native-model-and-job-management-update.md \
  2026-11-15_ncm-semantic-tokenizer-integration.md \
  2026-11-15_p1-p6-training-research-and-p0-plan.md \
  2026-11-15_resource-driven-maintenance.md \
  2026-11-15_training-pipeline-audit.md \
  2026-11-15_trim-audit.md \
  2026-11-29_unified-hnet-ncm-burn-starpu-execution-plan.md; do
  move_if_exists "docs/$f" "docs/archive/2026-12_ncm_hdlm_superseded/$f"
done

echo "Done. Pending triage files (INDEX.md section 4) remain in docs/ root until finalized."
