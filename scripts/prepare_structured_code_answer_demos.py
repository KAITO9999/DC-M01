"""Create a small family-isolated structured code-answer comparison dataset."""
# ruff: noqa: I001 -- add repository root before importing project modules.
from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ai.native.structured_code_answer import (
    DIFFERENCE_KIND_IDS,
    make_code_comparison_record,
    write_code_comparison_splits,
)


TRAIN_FAMILIES = (
    "sum_even_filter",
    "clamp_upper_bound",
    "stable_deduplicate",
    "merge_sorted_tail",
    "safe_divide_zero",
    "count_frequency",
)
VALID_FAMILIES = ("binary_search_progress", "factorial_boundary")
TEST_FAMILIES = ("chunk_list_boundary", "first_nonempty_branch")


def _case(family: str, variant: int) -> dict[str, Any]:
    suffix = ("", "_items", "_values")[variant]
    if family == "sum_even_filter":
        name = f"sum_even{suffix}"
        candidate = f"def {name}(values):\n    return sum(values)\n"
        reference = f"def {name}(values):\n    return sum(value for value in values if value % 2 == 0)\n"
        return {
            "goal": "Sum only even integer elements.",
            "expected_behavior": ["exclude_odd_values", "empty_returns_zero"],
            "acceptance_tests": ["mixed_parity", "empty_input"],
            "target": f"function.{name}.filter",
            "kind": "wrong_precondition",
            "expected": {"predicate": "even_integer"},
            "actual": {"predicate": "unconditional"},
            "patch_value": "value % 2 == 0",
            "property": "odd_values_excluded",
            "candidate": candidate,
            "reference": reference,
        }
    if family == "clamp_upper_bound":
        name = f"clamp{suffix}"
        candidate = f"def {name}(value, lower, upper):\n    return max(lower, value)\n"
        reference = f"def {name}(value, lower, upper):\n    return min(upper, max(lower, value))\n"
        return {
            "goal": "Clamp a value to the inclusive lower and upper bounds.",
            "expected_behavior": ["apply_lower_bound", "apply_upper_bound"],
            "acceptance_tests": ["below_lower", "inside_range", "above_upper"],
            "target": f"function.{name}.upper_bound",
            "kind": "missing_operation",
            "expected": {"upper_bound": "applied"},
            "actual": {"upper_bound": "missing"},
            "patch_value": "min(upper, max(lower, value))",
            "property": "result_within_bounds",
            "candidate": candidate,
            "reference": reference,
        }
    if family == "stable_deduplicate":
        name = f"stable_unique{suffix}"
        candidate = f"def {name}(values):\n    return list(set(values))\n"
        reference = (
            f"def {name}(values):\n"
            "    result = []\n"
            "    seen = set()\n"
            "    for value in values:\n"
            "        if value not in seen:\n"
            "            seen.add(value)\n"
            "            result.append(value)\n"
            "    return result\n"
        )
        return {
            "goal": "Remove duplicates while preserving first-occurrence order.",
            "expected_behavior": ["remove_duplicate_values", "preserve_first_occurrence_order"],
            "acceptance_tests": ["duplicate_values", "already_unique", "empty_input"],
            "target": f"function.{name}.ordering",
            "kind": "order_loss",
            "expected": {"ordering": "stable_first_occurrence"},
            "actual": {"ordering": "set_iteration_order"},
            "patch_value": "append only when value not in seen",
            "property": "first_occurrence_order_preserved",
            "candidate": candidate,
            "reference": reference,
        }
    if family == "merge_sorted_tail":
        name = f"merge_sorted{suffix}"
        candidate = (
            f"def {name}(left, right):\n"
            "    result = []\n"
            "    i = j = 0\n"
            "    while i < len(left) and j < len(right):\n"
            "        if left[i] <= right[j]:\n"
            "            result.append(left[i]); i += 1\n"
            "        else:\n"
            "            result.append(right[j]); j += 1\n"
            "    result.extend(left[i:])\n"
            "    return result\n"
        )
        reference = candidate.replace(
            "    result.extend(left[i:])\n    return result\n",
            "    result.extend(left[i:])\n    result.extend(right[j:])\n    return result\n",
        )
        return {
            "goal": "Merge two sorted lists and preserve every element.",
            "expected_behavior": ["merge_in_sorted_order", "retain_both_remaining_tails"],
            "acceptance_tests": ["left_tail", "right_tail", "empty_left", "empty_right"],
            "target": f"function.{name}.remaining_tail",
            "kind": "missing_operation",
            "expected": {"remaining_tails": ["left", "right"]},
            "actual": {"remaining_tails": ["left"]},
            "patch_value": "result.extend(right[j:])",
            "property": "all_input_elements_retained",
            "candidate": candidate,
            "reference": reference,
        }
    if family == "safe_divide_zero":
        name = f"safe_divide{suffix}"
        candidate = f"def {name}(numerator, denominator, default=0):\n    return numerator / denominator\n"
        reference = (
            f"def {name}(numerator, denominator, default=0):\n"
            "    if denominator == 0:\n"
            "        return default\n"
            "    return numerator / denominator\n"
        )
        return {
            "goal": "Divide two numbers and return a default when the denominator is zero.",
            "expected_behavior": ["zero_denominator_returns_default", "otherwise_divide"],
            "acceptance_tests": ["zero_denominator", "nonzero_denominator"],
            "target": f"function.{name}.zero_guard",
            "kind": "wrong_precondition",
            "expected": {"zero_denominator": "return_default"},
            "actual": {"zero_denominator": "divide"},
            "patch_value": "if denominator == 0: return default",
            "property": "no_division_by_zero",
            "candidate": candidate,
            "reference": reference,
        }
    if family == "count_frequency":
        name = f"frequency{suffix}"
        candidate = f"def {name}(values):\n    counts = {{}}\n    for value in values:\n        counts[value] = 1\n    return counts\n"
        reference = f"def {name}(values):\n    counts = {{}}\n    for value in values:\n        counts[value] = counts.get(value, 0) + 1\n    return counts\n"
        return {
            "goal": "Count the number of occurrences of every value.",
            "expected_behavior": ["increment_existing_count", "initialize_missing_count"],
            "acceptance_tests": ["repeated_value", "unique_values", "empty_input"],
            "target": f"function.{name}.counter_update",
            "kind": "wrong_operation",
            "expected": {"update": "increment"},
            "actual": {"update": "overwrite_with_one"},
            "patch_value": "counts[value] = counts.get(value, 0) + 1",
            "property": "counts_match_occurrences",
            "candidate": candidate,
            "reference": reference,
        }
    if family == "binary_search_progress":
        name = f"binary_search{suffix}"
        candidate = (
            f"def {name}(values, target):\n"
            "    left, right = 0, len(values) - 1\n"
            "    while left <= right:\n"
            "        middle = (left + right) // 2\n"
            "        if values[middle] == target:\n"
            "            return middle\n"
            "        if values[middle] < target:\n"
            "            left = middle + 1\n"
            "        else:\n"
            "            right = middle\n"
            "    return -1\n"
        )
        reference = candidate.replace("            right = middle\n", "            right = middle - 1\n")
        return {
            "goal": "Find a target in a sorted list and terminate when it is absent.",
            "expected_behavior": ["shrink_search_interval", "return_minus_one_when_absent"],
            "acceptance_tests": ["target_present", "target_absent", "single_element"],
            "target": f"function.{name}.upper_bound_update",
            "kind": "non_progressing_loop",
            "expected": {"upper_bound_update": "middle_minus_one"},
            "actual": {"upper_bound_update": "middle"},
            "patch_value": "right = middle - 1",
            "property": "search_interval_strictly_shrinks",
            "candidate": candidate,
            "reference": reference,
        }
    if family == "factorial_boundary":
        name = f"factorial{suffix}"
        candidate = f"def {name}(n):\n    result = 1\n    for value in range(1, n):\n        result *= value\n    return result\n"
        reference = candidate.replace("range(1, n)", "range(1, n + 1)")
        return {
            "goal": "Compute the factorial of a non-negative integer.",
            "expected_behavior": ["include_upper_input_value", "zero_factorial_is_one"],
            "acceptance_tests": ["zero", "one", "greater_than_one"],
            "target": f"function.{name}.loop_range",
            "kind": "off_by_one",
            "expected": {"range_stop": "n_plus_one"},
            "actual": {"range_stop": "n"},
            "patch_value": "range(1, n + 1)",
            "property": "factorial_includes_n",
            "candidate": candidate,
            "reference": reference,
        }
    if family == "chunk_list_boundary":
        name = f"chunks{suffix}"
        candidate = f"def {name}(values, size):\n    return [values[i:i + size] for i in range(0, len(values), size + 1)]\n"
        reference = candidate.replace("size + 1", "size")
        return {
            "goal": "Split a list into consecutive chunks of the requested positive size.",
            "expected_behavior": ["advance_by_chunk_size", "retain_final_partial_chunk"],
            "acceptance_tests": ["exact_multiple", "partial_final_chunk", "single_chunk"],
            "target": f"function.{name}.range_step",
            "kind": "off_by_one",
            "expected": {"range_step": "size"},
            "actual": {"range_step": "size_plus_one"},
            "patch_value": "range(0, len(values), size)",
            "property": "all_elements_covered_once",
            "candidate": candidate,
            "reference": reference,
        }
    if family == "first_nonempty_branch":
        name = f"first_nonempty{suffix}"
        candidate = f"def {name}(values):\n    if values:\n        return values[0]\n    return None\n"
        reference = (
            f"def {name}(values):\n"
            "    for value in values:\n"
            "        if value:\n"
            "            return value\n"
            "    return None\n"
        )
        return {
            "goal": "Return the first non-empty value, not merely the first list element.",
            "expected_behavior": ["skip_empty_values", "return_none_when_all_empty"],
            "acceptance_tests": ["leading_empty_value", "first_value_nonempty", "all_empty"],
            "target": f"function.{name}.selection_branch",
            "kind": "wrong_branch",
            "expected": {"selection": "first_nonempty_element"},
            "actual": {"selection": "first_element"},
            "patch_value": "iterate and return the first truthy value",
            "property": "leading_empty_values_skipped",
            "candidate": candidate,
            "reference": reference,
        }
    raise ValueError(f"unknown code-answer template family: {family}")


def build_examples() -> list[dict[str, Any]]:
    input_schemas = {
        "sum_even_filter": [{"name": "values", "type": "list[int]", "required": True}],
        "clamp_upper_bound": [
            {"name": "value", "type": "number", "required": True},
            {"name": "lower", "type": "number", "required": True},
            {"name": "upper", "type": "number", "required": True},
        ],
        "stable_deduplicate": [{"name": "values", "type": "list[hashable]", "required": True}],
        "merge_sorted_tail": [
            {"name": "left", "type": "sorted_list[int]", "required": True},
            {"name": "right", "type": "sorted_list[int]", "required": True},
        ],
        "safe_divide_zero": [
            {"name": "numerator", "type": "number", "required": True},
            {"name": "denominator", "type": "number", "required": True},
            {"name": "default", "type": "number", "required": False},
        ],
        "count_frequency": [{"name": "values", "type": "list[hashable]", "required": True}],
        "binary_search_progress": [
            {"name": "values", "type": "sorted_list[int]", "required": True},
            {"name": "target", "type": "int", "required": True},
        ],
        "factorial_boundary": [{"name": "n", "type": "nonnegative_int", "required": True}],
        "chunk_list_boundary": [
            {"name": "values", "type": "list[T]", "required": True},
            {"name": "size", "type": "positive_int", "required": True},
        ],
        "first_nonempty_branch": [{"name": "values", "type": "list[optional[str]]", "required": True}],
    }
    records = []
    split_by_family = {
        **{family: "train" for family in TRAIN_FAMILIES},
        **{family: "valid" for family in VALID_FAMILIES},
        **{family: "test" for family in TEST_FAMILIES},
    }
    for family, split in split_by_family.items():
        for variant in range(3):
            case = _case(family, variant)
            ast.parse(case["candidate"])
            ast.parse(case["reference"])
            task_id = f"{family}-{variant + 1}"
            task = {
                "schema_version": 1,
                "task_id": task_id,
                "language": "python",
                "goal": case["goal"],
                "constraints": [
                    "no_new_dependencies",
                    *(["lower_not_above_upper"] if family == "clamp_upper_bound" else []),
                    *(["input_list_sorted_ascending"] if family in {"merge_sorted_tail", "binary_search_progress"} else []),
                    *(["chunk_size_positive"] if family == "chunk_list_boundary" else []),
                    *(["n_nonnegative"] if family == "factorial_boundary" else []),
                ],
                "inputs": input_schemas[family],
                "expected_behavior": case["expected_behavior"],
                "acceptance_tests": case["acceptance_tests"],
                "stop_conditions": ["no_external_side_effects"],
            }
            answer = {
                "schema_version": 1,
                "verdict_id": 1,
                "differences": [{
                    "kind_id": DIFFERENCE_KIND_IDS[case["kind"]],
                    "target": case["target"],
                    "expected": case["expected"],
                    "actual": case["actual"],
                    "severity_id": 2,
                }],
                "patch": [{
                    "operation_id": 1,
                    "target": case["target"],
                    "value": case["patch_value"],
                }],
                "corrected_answer": case["reference"],
                "verification": {
                    "acceptance_test_ids": case["acceptance_tests"],
                    "expected_property_ids": [case["property"]],
                },
            }
            records.append(make_code_comparison_record(
                task_frame=task,
                candidate_answer=case["candidate"],
                reference_answer=case["reference"],
                answer_frame=answer,
                sample_id=f"code-answer-{family}-{variant + 1}",
                template_family=family,
                split=split,
            ))
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        default="data/demonstrations/structured_code_answer_v1",
    )
    args = parser.parse_args()
    output = Path(args.output).expanduser()
    if not output.is_absolute():
        output = ROOT / output
    manifest = write_code_comparison_splits(build_examples(), output)
    print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
