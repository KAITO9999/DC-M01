//! Small deterministic control-plane and CPU vector primitives shared by Python/native callers.
//! Optional GPU routes live in dedicated feature-gated modules.

use std::slice;

#[cfg(feature = "wgpu-backend")]
pub mod wgpu_backend;

pub const MIN_SNAPSHOT_COUNT: u32 = 12;
pub const MAX_SNAPSHOT_COUNT: u32 = 120;
pub const CPU_BACKEND: i32 = 1;
pub const GPU_BACKEND: i32 = 2;
pub const NPU_BACKEND: i32 = 3;
pub const MAX_VECTOR_LEN: usize = 1_048_576;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RouteCandidate {
    pub backend_code: i32,
    pub eligible: i32,
    pub samples: u32,
    pub median_ms: f64,
    pub reward: f64,
}

pub fn snapshot_count_valid(count: u32) -> bool {
    (MIN_SNAPSHOT_COUNT..=MAX_SNAPSHOT_COUNT).contains(&count)
}

pub fn speed_reward(latency_ms: f64, fastest_ms: f64, verified: bool) -> f64 {
    if !verified
        || !latency_ms.is_finite()
        || !fastest_ms.is_finite()
        || latency_ms <= 0.0
        || fastest_ms <= 0.0
    {
        return -1.0;
    }
    (fastest_ms / latency_ms).clamp(0.0, 1.0)
}

/// Write results into caller-provided memory to avoid allocating an intermediate Vec.
/// Operation IDs: 0 add, 1 sub, 2 mul, 3 div, 4 min, 5 max.
pub fn vector_binary_into(
    operation: i32,
    left: &[f64],
    right: &[f64],
    output: &mut [f64],
) -> Result<(), i32> {
    if left.len() != right.len() || left.len() != output.len() {
        return Err(-4);
    }
    if left.len() > MAX_VECTOR_LEN {
        return Err(-2);
    }
    if !(0..=5).contains(&operation) {
        return Err(-3);
    }
    if left
        .iter()
        .chain(right.iter())
        .any(|value| !value.is_finite())
    {
        return Err(-5);
    }
    if operation == 3 && right.iter().any(|value| *value == 0.0) {
        return Err(-6);
    }

    for index in 0..left.len() {
        let a = left[index];
        let b = right[index];
        let value = match operation {
            0 => a + b,
            1 => a - b,
            2 => a * b,
            3 => a / b,
            4 => a.min(b),
            5 => a.max(b),
            _ => unreachable!(),
        };
        if !value.is_finite() {
            return Err(-7);
        }
        output[index] = value;
    }
    Ok(())
}

pub fn vector_binary(operation: i32, left: &[f64], right: &[f64]) -> Result<Vec<f64>, i32> {
    if left.len() != right.len() {
        return Err(-4);
    }
    let mut output = vec![0.0; left.len()];
    vector_binary_into(operation, left, right, &mut output)?;
    Ok(output)
}

#[unsafe(no_mangle)]
pub extern "C" fn dc_snapshot_count_valid(count: u32) -> u8 {
    u8::from(snapshot_count_valid(count))
}

#[unsafe(no_mangle)]
pub extern "C" fn dc_speed_reward(latency_ms: f64, fastest_ms: f64, verified: i32) -> f64 {
    speed_reward(latency_ms, fastest_ms, verified != 0)
}

/// # Safety
/// candidates must reference count readable RouteCandidate records when count > 0.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dc_choose_route(candidates: *const RouteCandidate, count: usize) -> i32 {
    if count == 0 || candidates.is_null() || count > 4096 {
        return -1;
    }
    // SAFETY: the host FFI contract requires a valid array and this cap bounds traversal.
    let rows = unsafe { slice::from_raw_parts(candidates, count) };
    choose_route(rows)
}

/// # Safety
/// When length > 0, left/right must each reference length readable f64 values and
/// output must reference length writable f64 values. The buffers must not overlap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dc_vector_binary(
    operation: i32,
    left: *const f64,
    right: *const f64,
    output: *mut f64,
    length: usize,
) -> i32 {
    if length == 0 {
        return 0;
    }
    if length > MAX_VECTOR_LEN {
        return -2;
    }
    if left.is_null() || right.is_null() || output.is_null() {
        return -1;
    }
    // SAFETY: validated pointers and bounded length are guaranteed by the C ABI caller contract.
    let left_values = unsafe { slice::from_raw_parts(left, length) };
    let right_values = unsafe { slice::from_raw_parts(right, length) };
    let output_values = unsafe { slice::from_raw_parts_mut(output, length) };
    match vector_binary_into(operation, left_values, right_values, output_values) {
        Ok(()) => 0,
        Err(code) => code,
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NeuronPropagationStats {
    pub edge_visits: u64,
    pub candidate_count: u64,
    pub partial_count: u64,
    pub next_count: u64,
}

/// Propagate one sorted frontier over CSR without materializing NumPy-style
/// repeated-source, contribution, inverse, and bincount arrays.
pub fn effective_neuron_propagate(
    active_ids: &[i32],
    edge_offsets: &[i64],
    edge_targets: &[i32],
    edge_weights: &[f32],
    activations: &mut [f32],
    potentials: &mut [f32],
    bias: &[f32],
    thresholds: &[f32],
    suppressed: &[u8],
    states: &mut [u8],
    state_counts: &mut [i64],
    next_active: &mut [i32],
) -> Result<NeuronPropagationStats, i32> {
    let n = activations.len();
    if n == 0
        || potentials.len() != n
        || bias.len() != n
        || thresholds.len() != n
        || suppressed.len() != n
        || states.len() != n
        || edge_offsets.len() != n + 1
        || state_counts.len() != 4
        || next_active.len() < n
        || edge_targets.len() != edge_weights.len()
    {
        return Err(-4);
    }
    if edge_offsets[0] != 0 || edge_offsets[n] != edge_targets.len() as i64 {
        return Err(-8);
    }
    if edge_offsets.windows(2).any(|w| w[0] < 0 || w[1] < w[0])
        || edge_offsets[n] as usize != edge_targets.len()
        || edge_targets.iter().any(|&v| v < 0 || v as usize >= n)
        || active_ids.iter().any(|&v| v < 0 || v as usize >= n)
        || active_ids.windows(2).any(|w| w[0] >= w[1])
    {
        return Err(-8);
    }
    if activations
        .iter()
        .chain(potentials.iter())
        .chain(bias.iter())
        .chain(thresholds.iter())
        .chain(edge_weights.iter())
        .any(|v| !v.is_finite())
    {
        return Err(-5);
    }

    let mut contributions: Vec<(i32, f64)> = Vec::new();
    for &source in active_ids {
        let source = source as usize;
        let start = edge_offsets[source] as usize;
        let end = edge_offsets[source + 1] as usize;
        for edge in start..end {
            // NumPy multiplies float32 operands before its float64 bincount sum.
            let contribution = activations[source] * edge_weights[edge];
            if !contribution.is_finite() {
                return Err(-7);
            }
            contributions.push((edge_targets[edge], contribution as f64));
        }
    }
    contributions.sort_by_key(|item| item.0);

    let mut stats = NeuronPropagationStats {
        edge_visits: contributions.len() as u64,
        ..NeuronPropagationStats::default()
    };
    let mut index = 0usize;
    let mut total_candidate_count = 0u64;
    while index < contributions.len() {
        let target = contributions[index].0 as usize;
        let mut accumulated = 0.0f64;
        while index < contributions.len() && contributions[index].0 as usize == target {
            accumulated += contributions[index].1;
            index += 1;
        }
        let accumulated = accumulated as f32;
        if !accumulated.is_finite() {
            return Err(-7);
        }
        total_candidate_count += 1;

        let old_state = states[target] as usize;
        if old_state >= 4 {
            return Err(-8);
        }
        if suppressed[target] != 0 {
            activations[target] = 0.0;
            potentials[target] = 0.0;
            if old_state != 3 {
                state_counts[old_state] -= 1;
                state_counts[3] += 1;
                states[target] = 3;
            }
            continue;
        }

        stats.candidate_count += 1;
        let current = potentials[target] + accumulated;
        let activated = (current + bias[target]).tanh();
        if !current.is_finite() || !activated.is_finite() {
            return Err(-7);
        }
        let magnitude = activated.abs();
        let fired = magnitude >= thresholds[target] && magnitude > 1.0e-6;
        let partial = !fired && magnitude > 1.0e-6;
        let new_state = if fired {
            1u8
        } else if partial {
            2u8
        } else {
            0u8
        };
        activations[target] = activated;
        potentials[target] = if partial { current } else { 0.0 };
        if old_state != new_state as usize {
            state_counts[old_state] -= 1;
            state_counts[new_state as usize] += 1;
            states[target] = new_state;
        }
        if partial {
            stats.partial_count += 1;
        }
        if fired {
            potentials[target] = 0.0;
            next_active[stats.next_count as usize] = target as i32;
            stats.next_count += 1;
        }
    }
    if stats.candidate_count == 0 {
        stats.candidate_count = total_candidate_count;
    }
    Ok(stats)
}

/// # Safety
/// Every pointer must reference the documented caller-owned array for its length.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dc_effective_neuron_propagate(
    active_ids: *const i32,
    active_count: usize,
    edge_offsets: *const i64,
    edge_targets: *const i32,
    edge_weights: *const f32,
    edge_count: usize,
    activations: *mut f32,
    potentials: *mut f32,
    bias: *const f32,
    thresholds: *const f32,
    suppressed: *const u8,
    states: *mut u8,
    state_counts: *mut i64,
    next_active: *mut i32,
    next_capacity: usize,
    neuron_count: usize,
    stats_out: *mut NeuronPropagationStats,
) -> i32 {
    if neuron_count == 0
        || neuron_count > i32::MAX as usize
        || active_count > neuron_count
        || edge_count > MAX_VECTOR_LEN.saturating_mul(64)
        || next_capacity < neuron_count
        || active_ids.is_null()
        || edge_offsets.is_null()
        || activations.is_null()
        || potentials.is_null()
        || bias.is_null()
        || thresholds.is_null()
        || suppressed.is_null()
        || states.is_null()
        || state_counts.is_null()
        || next_active.is_null()
        || stats_out.is_null()
        || (edge_count > 0 && (edge_targets.is_null() || edge_weights.is_null()))
    {
        return -1;
    }
    let active = unsafe { slice::from_raw_parts(active_ids, active_count) };
    let offsets = unsafe { slice::from_raw_parts(edge_offsets, neuron_count + 1) };
    let targets = if edge_count == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(edge_targets, edge_count) }
    };
    let weights = if edge_count == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(edge_weights, edge_count) }
    };
    let activation_values = unsafe { slice::from_raw_parts_mut(activations, neuron_count) };
    let potential_values = unsafe { slice::from_raw_parts_mut(potentials, neuron_count) };
    let bias_values = unsafe { slice::from_raw_parts(bias, neuron_count) };
    let threshold_values = unsafe { slice::from_raw_parts(thresholds, neuron_count) };
    let suppressed_values = unsafe { slice::from_raw_parts(suppressed, neuron_count) };
    let state_values = unsafe { slice::from_raw_parts_mut(states, neuron_count) };
    let count_values = unsafe { slice::from_raw_parts_mut(state_counts, 4) };
    let next_values = unsafe { slice::from_raw_parts_mut(next_active, next_capacity) };
    match effective_neuron_propagate(
        active,
        offsets,
        targets,
        weights,
        activation_values,
        potential_values,
        bias_values,
        threshold_values,
        suppressed_values,
        state_values,
        count_values,
        next_values,
    ) {
        Ok(stats) => {
            unsafe {
                *stats_out = stats;
            }
            0
        }
        Err(code) => code,
    }
}

/// Deterministic byte-BPE training. Piece IDs 0..255 are raw bytes and
/// 256+rank are the merged pieces in creation order.
pub fn bpe_train(
    rows: &[&[u8]],
    max_merges: usize,
    min_frequency: usize,
    max_piece_bytes: usize,
) -> Result<Vec<(u32, u32)>, i32> {
    if rows.is_empty()
        || min_frequency < 2
        || !(2..=256).contains(&max_piece_bytes)
        || max_merges > 65_536
    {
        return Err(-3);
    }
    let mut pieces: Vec<Vec<u8>> = (0u16..=255).map(|v| vec![v as u8]).collect();
    let mut known: std::collections::HashSet<Vec<u8>> = pieces.iter().cloned().collect();
    let mut sequences: Vec<Vec<u32>> = rows
        .iter()
        .map(|row| row.iter().map(|value| *value as u32).collect())
        .collect();
    let mut merges = Vec::with_capacity(max_merges);

    while merges.len() < max_merges {
        let mut counts: std::collections::HashMap<(u32, u32), usize> =
            std::collections::HashMap::new();
        for sequence in &sequences {
            for pair in sequence.windows(2) {
                *counts.entry((pair[0], pair[1])).or_insert(0) += 1;
            }
        }
        let mut best: Option<((u32, u32), usize)> = None;
        for (pair, count) in counts {
            if count < min_frequency {
                continue;
            }
            let left = &pieces[pair.0 as usize];
            let right = &pieces[pair.1 as usize];
            if left.len() + right.len() > max_piece_bytes {
                continue;
            }
            let mut merged = Vec::with_capacity(left.len() + right.len());
            merged.extend_from_slice(left);
            merged.extend_from_slice(right);
            if known.contains(&merged) {
                continue;
            }
            let replace = match best {
                None => true,
                Some((best_pair, best_count)) => {
                    count > best_count
                        || (count == best_count && {
                            let best_left = &pieces[best_pair.0 as usize];
                            let best_right = &pieces[best_pair.1 as usize];
                            left < best_left || (left == best_left && right < best_right)
                        })
                }
            };
            if replace {
                best = Some((pair, count));
            }
        }
        let Some((pair, _)) = best else {
            break;
        };
        let mut merged =
            Vec::with_capacity(pieces[pair.0 as usize].len() + pieces[pair.1 as usize].len());
        merged.extend_from_slice(&pieces[pair.0 as usize]);
        merged.extend_from_slice(&pieces[pair.1 as usize]);
        let merged_id = 256 + merges.len() as u32;
        for sequence in &mut sequences {
            let mut rebuilt = Vec::with_capacity(sequence.len());
            let mut index = 0usize;
            while index < sequence.len() {
                if index + 1 < sequence.len()
                    && sequence[index] == pair.0
                    && sequence[index + 1] == pair.1
                {
                    rebuilt.push(merged_id);
                    index += 2;
                } else {
                    rebuilt.push(sequence[index]);
                    index += 1;
                }
            }
            *sequence = rebuilt;
        }
        known.insert(merged.clone());
        pieces.push(merged);
        merges.push(pair);
    }
    Ok(merges)
}

pub fn bpe_encode(data: &[u8], merge_pairs: &[(u32, u32)]) -> Result<Vec<u32>, i32> {
    if merge_pairs.len() > 65_536 {
        return Err(-2);
    }
    let mut ranks = std::collections::HashMap::with_capacity(merge_pairs.len());
    for (rank, pair) in merge_pairs.iter().enumerate() {
        let max_defined = 256 + rank as u32;
        if pair.0 >= max_defined
            || pair.1 >= max_defined
            || ranks.insert(*pair, rank as u32).is_some()
        {
            return Err(-8);
        }
    }
    let mut sequence: Vec<u32> = data.iter().map(|value| *value as u32).collect();
    while sequence.len() > 1 {
        let mut selected: Option<((u32, u32), u32)> = None;
        for pair in sequence.windows(2) {
            let key = (pair[0], pair[1]);
            if let Some(&rank) = ranks.get(&key) {
                if selected.map_or(true, |(_, best_rank)| rank < best_rank) {
                    selected = Some((key, rank));
                }
            }
        }
        let Some(((left, right), rank)) = selected else {
            break;
        };
        let merged_id = 256 + rank;
        let mut rebuilt = Vec::with_capacity(sequence.len());
        let mut index = 0usize;
        while index < sequence.len() {
            if index + 1 < sequence.len() && sequence[index] == left && sequence[index + 1] == right
            {
                rebuilt.push(merged_id);
                index += 2;
            } else {
                rebuilt.push(sequence[index]);
                index += 1;
            }
        }
        sequence = rebuilt;
    }
    Ok(sequence)
}

/// # Safety
/// Corpus and row offsets are caller-owned; output buffers hold max_merges u32s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dc_bpe_train(
    corpus: *const u8,
    corpus_len: usize,
    row_offsets: *const u64,
    row_count: usize,
    min_frequency: usize,
    max_piece_bytes: usize,
    max_merges: usize,
    left_ids: *mut u32,
    right_ids: *mut u32,
    output_count: *mut usize,
) -> i32 {
    if corpus.is_null()
        || row_offsets.is_null()
        || output_count.is_null()
        || row_count == 0
        || row_count > 1_000_000
        || max_merges > 65_536
        || (max_merges > 0 && (left_ids.is_null() || right_ids.is_null()))
    {
        return -1;
    }
    let bytes = if corpus_len == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(corpus, corpus_len) }
    };
    let offsets = unsafe { slice::from_raw_parts(row_offsets, row_count + 1) };
    if offsets[0] != 0
        || offsets[row_count] != corpus_len as u64
        || offsets
            .windows(2)
            .any(|w| w[1] < w[0] || w[1] > corpus_len as u64)
    {
        return -8;
    }
    let rows: Vec<&[u8]> = offsets
        .windows(2)
        .map(|w| &bytes[w[0] as usize..w[1] as usize])
        .collect();
    match bpe_train(&rows, max_merges, min_frequency, max_piece_bytes) {
        Ok(merges) => {
            if max_merges > 0 {
                let left = unsafe { slice::from_raw_parts_mut(left_ids, max_merges) };
                let right = unsafe { slice::from_raw_parts_mut(right_ids, max_merges) };
                for (index, (a, b)) in merges.iter().enumerate() {
                    left[index] = *a;
                    right[index] = *b;
                }
            }
            unsafe {
                *output_count = merges.len();
            }
            0
        }
        Err(code) => code,
    }
}

/// # Safety
/// All input/output pointers reference their stated lengths; output capacity >= data_len.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dc_bpe_encode(
    data: *const u8,
    data_len: usize,
    left_ids: *const u32,
    right_ids: *const u32,
    merge_count: usize,
    output: *mut u32,
    output_capacity: usize,
    output_count: *mut usize,
) -> i32 {
    if (data_len > 0 && (data.is_null() || output.is_null()))
        || (merge_count > 0 && (left_ids.is_null() || right_ids.is_null()))
        || output_count.is_null()
        || output_capacity < data_len
        || merge_count > 65_536
    {
        return -1;
    }
    let bytes = if data_len == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(data, data_len) }
    };
    let left = if merge_count == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(left_ids, merge_count) }
    };
    let right = if merge_count == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(right_ids, merge_count) }
    };
    let pairs: Vec<(u32, u32)> = left.iter().copied().zip(right.iter().copied()).collect();
    match bpe_encode(bytes, &pairs) {
        Ok(tokens) => {
            if !tokens.is_empty() {
                let output_values = unsafe { slice::from_raw_parts_mut(output, output_capacity) };
                output_values[..tokens.len()].copy_from_slice(&tokens);
            }
            unsafe {
                *output_count = tokens.len();
            }
            0
        }
        Err(code) => code,
    }
}

pub fn gru_step(
    gate_input: &[f32],
    weight_hh: &[f32],
    bias_hh: &[f32],
    state: &[f32],
    output: &mut [f32],
) -> Result<(), i32> {
    let hidden = state.len();
    if hidden == 0
        || hidden > 65_536
        || gate_input.len() != 3 * hidden
        || weight_hh.len() != 3 * hidden * hidden
        || bias_hh.len() != 3 * hidden
        || output.len() != hidden
    {
        return Err(-4);
    }
    if gate_input
        .iter()
        .chain(weight_hh.iter())
        .chain(bias_hh.iter())
        .chain(state.iter())
        .any(|value| !value.is_finite())
    {
        return Err(-5);
    }
    for index in 0..hidden {
        let mut reset_hidden = bias_hh[index];
        let mut update_hidden = bias_hh[hidden + index];
        let mut candidate_hidden = bias_hh[2 * hidden + index];
        for column in 0..hidden {
            let value = state[column];
            reset_hidden += weight_hh[index * hidden + column] * value;
            update_hidden += weight_hh[(hidden + index) * hidden + column] * value;
            candidate_hidden += weight_hh[(2 * hidden + index) * hidden + column] * value;
        }
        let reset_value = (gate_input[index] + reset_hidden).clamp(-60.0, 60.0);
        let update_value = (gate_input[hidden + index] + update_hidden).clamp(-60.0, 60.0);
        let reset = 1.0 / (1.0 + (-reset_value).exp());
        let update = 1.0 / (1.0 + (-update_value).exp());
        let candidate = (gate_input[2 * hidden + index] + reset * candidate_hidden).tanh();
        output[index] = (1.0 - update) * candidate + update * state[index];
        if !output[index].is_finite() {
            return Err(-7);
        }
    }
    Ok(())
}

/// # Safety
/// All pointers reference the caller-owned float32 arrays described by hidden.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dc_gru_step(
    gate_input: *const f32,
    weight_hh: *const f32,
    bias_hh: *const f32,
    state: *const f32,
    output: *mut f32,
    hidden: usize,
) -> i32 {
    if hidden == 0
        || hidden > 65_536
        || gate_input.is_null()
        || weight_hh.is_null()
        || bias_hh.is_null()
        || state.is_null()
        || output.is_null()
    {
        return -1;
    }
    let gate = unsafe { slice::from_raw_parts(gate_input, 3 * hidden) };
    let weights = unsafe { slice::from_raw_parts(weight_hh, 3 * hidden * hidden) };
    let bias = unsafe { slice::from_raw_parts(bias_hh, 3 * hidden) };
    let state_values = unsafe { slice::from_raw_parts(state, hidden) };
    let output_values = unsafe { slice::from_raw_parts_mut(output, hidden) };
    match gru_step(gate, weights, bias, state_values, output_values) {
        Ok(()) => 0,
        Err(code) => code,
    }
}

pub fn choose_route(candidates: &[RouteCandidate]) -> i32 {
    candidates
        .iter()
        .filter(|item| {
            item.eligible != 0
                && item.samples > 0
                && item.median_ms.is_finite()
                && item.median_ms > 0.0
                && item.reward.is_finite()
        })
        .max_by(|a, b| {
            a.reward
                .total_cmp(&b.reward)
                .then_with(|| b.median_ms.total_cmp(&a.median_ms))
                .then_with(|| b.backend_code.cmp(&a.backend_code))
        })
        .map(|item| item.backend_code)
        .unwrap_or(-1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snapshot_range_is_inclusive_and_bounded() {
        assert!(snapshot_count_valid(12));
        assert!(snapshot_count_valid(120));
        assert!(!snapshot_count_valid(11));
        assert!(!snapshot_count_valid(121));
    }

    #[test]
    fn unverified_or_invalid_latency_receives_negative_reward() {
        assert_eq!(speed_reward(1.0, 1.0, false), -1.0);
        assert_eq!(speed_reward(f64::NAN, 1.0, true), -1.0);
        assert_eq!(speed_reward(4.0, 2.0, true), 0.5);
    }

    #[test]
    fn chooser_never_selects_unavailable_unmeasured_or_nonfinite_routes() {
        let rows = [
            RouteCandidate {
                backend_code: CPU_BACKEND,
                eligible: 1,
                samples: 10,
                median_ms: 4.0,
                reward: 0.7,
            },
            RouteCandidate {
                backend_code: GPU_BACKEND,
                eligible: 1,
                samples: 10,
                median_ms: 8.0,
                reward: 0.1,
            },
            RouteCandidate {
                backend_code: NPU_BACKEND,
                eligible: 0,
                samples: 10,
                median_ms: 1.0,
                reward: 1.0,
            },
        ];
        assert_eq!(choose_route(&rows), CPU_BACKEND);
        assert_eq!(choose_route(&rows[2..]), -1);
    }

    #[test]
    fn shared_gru_step_handles_zero_weights_and_updates_state() {
        let hidden = 2;
        let gate_input = [0.0f32; 6];
        let weights = [0.0f32; 12];
        let bias = [0.0f32; 6];
        let state = [0.25f32, -0.5];
        let mut output = [0.0f32; 2];
        gru_step(&gate_input, &weights, &bias, &state, &mut output).unwrap();
        let expected = [0.5 * 0.0 + 0.5 * state[0], 0.5 * 0.0 + 0.5 * state[1]];
        assert_eq!(output, expected);
        assert_eq!(
            gru_step(&gate_input, &weights, &bias, &state, &mut []),
            Err(-4)
        );
    }

    #[test]
    fn bpe_train_and_encode_preserve_rank_order_and_byte_fallback() {
        let rows: [&[u8]; 2] = [b"abcabcabc", b"abcabc"];
        let merges = bpe_train(&rows, 10, 2, 256).unwrap();
        assert!(!merges.is_empty());
        let encoded = bpe_encode(b"abcabc", &merges).unwrap();
        assert_eq!(merges, vec![(97, 98), (256, 99), (257, 257)]);
        assert_eq!(encoded, vec![258]);
        let restored = bpe_encode("未知".as_bytes(), &merges).unwrap();
        assert_eq!(
            restored,
            "未知"
                .as_bytes()
                .iter()
                .map(|v| *v as u32)
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn effective_neuron_propagation_matches_csr_reference_state_updates() {
        let active = [0i32, 1];
        let offsets = [0i64, 2, 3, 3, 3];
        let targets = [2i32, 3, 2];
        let weights = [1.0f32, 0.5, 1.0];
        let mut activations = [0.5f32, 0.25, 0.0, 0.0];
        let mut potentials = [0.0f32; 4];
        let bias = [0.0f32; 4];
        let thresholds = [0.1f32; 4];
        let suppressed = [0u8, 0, 0, 1];
        let mut states = [0u8; 4];
        let mut counts = [4i64, 0, 0, 0];
        let mut next = [0i32; 4];
        let stats = effective_neuron_propagate(
            &active,
            &offsets,
            &targets,
            &weights,
            &mut activations,
            &mut potentials,
            &bias,
            &thresholds,
            &suppressed,
            &mut states,
            &mut counts,
            &mut next,
        )
        .unwrap();
        assert_eq!(stats.edge_visits, 3);
        assert_eq!(stats.candidate_count, 1);
        assert_eq!(stats.partial_count, 0);
        assert_eq!(stats.next_count, 1);
        assert_eq!(&next[..1], &[2]);
        assert_eq!(states, [0, 0, 1, 3]);
        assert_eq!(counts, [2, 1, 0, 1]);
        assert_eq!(activations[3], 0.0);
        assert_eq!(potentials[3], 0.0);
    }

    #[test]
    fn vector_binary_supports_all_operations_and_rejects_invalid_inputs() {
        assert_eq!(vector_binary(0, &[2.0], &[3.0]).unwrap(), vec![5.0]);
        assert_eq!(vector_binary(1, &[2.0], &[3.0]).unwrap(), vec![-1.0]);
        assert_eq!(vector_binary(2, &[2.0], &[3.0]).unwrap(), vec![6.0]);
        assert_eq!(vector_binary(3, &[6.0], &[3.0]).unwrap(), vec![2.0]);
        assert_eq!(vector_binary(4, &[2.0], &[3.0]).unwrap(), vec![2.0]);
        assert_eq!(vector_binary(5, &[2.0], &[3.0]).unwrap(), vec![3.0]);
        assert_eq!(vector_binary(3, &[1.0], &[0.0]), Err(-6));
        assert_eq!(vector_binary(0, &[f64::NAN], &[1.0]), Err(-5));
        assert_eq!(vector_binary(8, &[1.0], &[1.0]), Err(-3));
        assert_eq!(vector_binary(0, &[1.0], &[]), Err(-4));
    }

    #[test]
    fn vector_binary_into_writes_to_the_caller_owned_output_buffer() {
        let mut output = [0.0; 3];
        vector_binary_into(0, &[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0], &mut output).unwrap();
        assert_eq!(output, [5.0, 7.0, 9.0]);
        assert_eq!(vector_binary_into(0, &[1.0], &[1.0], &mut []), Err(-4));
    }
}
