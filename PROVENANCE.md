# Provenance and verification

This package was extracted from `experiments/verda_offload` at the 29 December 2026 integration revision `05f95b736c0a2d26c733816f48ee73057acb3122`.

- The C root-finding and sampling kernels come from `hw_offload/join_native.c`. Five joins on December 26 used the optimized orchestration. The job logs do not identify which native fallback was chosen. The included tests check the kernels independently with synthetic links and layer samples.
- The segment reader comes from `verda_fleet/shared_ct_prefetch.py` and includes the repaired descriptor lifetime. The fix was stress-tested over 80,000 synthetic reads with 16 threads. This source package contains the portable file operations. Live shared-disk deployment was outside these tests.
- The estimator comes from `verda_fleet/ram_budget.py` and retains the B200 calibration. Its portable command accepts job specs and local counters. The tests cover planning and reservation behavior.
- The follower comes from `join_unroll_opt/wrap_clamped_tracer.py`. Its tests cover layer selection and connected regions on synthetic volume segments.

Performance and numerical parity of hardware decoder experiments, texture interpolation, TensorRT and FP8 belong to separate evaluations. The source distribution includes no input scans, traces, ink predictions, checkpoint weights or private configuration.
