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
    if !verified || !latency_ms.is_finite() || !fastest_ms.is_finite()
        || latency_ms <= 0.0 || fastest_ms <= 0.0 {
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
    if left.iter().chain(right.iter()).any(|value| !value.is_finite()) {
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

pub fn choose_route(candidates: &[RouteCandidate]) -> i32 {
    candidates.iter()
        .filter(|item| item.eligible != 0 && item.samples > 0
            && item.median_ms.is_finite() && item.median_ms > 0.0
            && item.reward.is_finite())
        .max_by(|a, b| {
            a.reward.total_cmp(&b.reward)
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
            RouteCandidate { backend_code: CPU_BACKEND, eligible: 1, samples: 10, median_ms: 4.0, reward: 0.7 },
            RouteCandidate { backend_code: GPU_BACKEND, eligible: 1, samples: 10, median_ms: 8.0, reward: 0.1 },
            RouteCandidate { backend_code: NPU_BACKEND, eligible: 0, samples: 10, median_ms: 1.0, reward: 1.0 },
        ];
        assert_eq!(choose_route(&rows), CPU_BACKEND);
        assert_eq!(choose_route(&rows[2..]), -1);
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
