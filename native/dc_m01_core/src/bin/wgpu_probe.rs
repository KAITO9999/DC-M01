use dc_m01_core::wgpu_backend::WgpuVectorExecutor;

fn main() {
    match WgpuVectorExecutor::new_vulkan() {
        Ok(executor) => {
            let report = executor.adapter_report();
            println!("adapter_name={}", report.name);
            println!("backend={}", report.backend);
            println!("device_type={}", report.device_type);
            println!("vendor_id={}", report.vendor);
            println!("device_id={}", report.device);
            println!("driver={}", report.driver);
            println!("driver_info={}", report.driver_info);
            match executor.verify_vector_add() {
                Ok(()) => {
                    println!("vector_add_execution=verified");
                    let left = (0..256)
                        .map(|i| (i as f32 - 80.0) / 17.0)
                        .collect::<Vec<_>>();
                    let right = (0..256)
                        .map(|i| (i as f32 + 1.0) / 11.0)
                        .collect::<Vec<_>>();
                    match executor.vector_binary(2, &left, &right) {
                        Ok(values) => {
                            let max_error = values
                                .iter()
                                .zip(left.iter().zip(right.iter()))
                                .map(|(actual, (a, b))| (actual - (a * b)).abs())
                                .fold(0.0f32, f32::max);
                            println!("vector_mul_length={}", values.len());
                            println!("vector_mul_max_abs_error={max_error}");
                            println!("gpu_candidate_ready=true");
                        }
                        Err(error) => {
                            eprintln!("vector_mul_execution=failed: {error}");
                            std::process::exit(2);
                        }
                    }
                }
                Err(error) => {
                    eprintln!("vector_add_execution=failed: {error}");
                    std::process::exit(2);
                }
            }
        }
        Err(error) => {
            eprintln!("gpu_candidate_ready=false");
            eprintln!("probe_error={error}");
            std::process::exit(1);
        }
    }
}
