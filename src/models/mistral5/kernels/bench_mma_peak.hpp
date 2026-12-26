// src/models/mistral5/kernels/bench_mma_peak.hpp - --bench for the prefill product's block-scaled MXFP4 MMA
// throughput (E4M3 activation x E2M1 weight, UE8M0 scales).
#pragma once

namespace basalt::models::mistral5::mma_peak_detail {

/// Runs the throughput probe on the current device and prints its TFLOPS line.
void run_mma_peak_bench();

}  // namespace basalt::models::mistral5::mma_peak_detail
