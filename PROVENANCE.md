# Provenance and verification

This package collects portable tools from the December 2026 Verda tracing and ink-mapping work for the Vesuvius Challenge.

- The C root-finding and sampling kernels used by the optimized join tools are in `native/join_native.c`. Five joins on December 26 used the optimized orchestration. The job logs do not identify which native fallback was chosen. The included tests check the kernels independently with synthetic links and layer samples.
- The portable segment reader in `native/segments.py` includes the repaired descriptor lifetime from the shared CT cache. The fix was stress-tested over 80,000 synthetic reads with 16 threads. This source package contains the portable file operations. Live shared-disk deployment was outside these tests.
- The estimator comes from `verda_fleet/ram_budget.py` and retains the B200 calibration. Its portable command accepts job specs and local counters. The tests cover planning and reservation behavior.
- The follower comes from `join_unroll_opt/wrap_clamped_tracer.py`. Its tests cover layer selection and connected regions on synthetic volume segments.

Performance and numerical parity of hardware decoder experiments, texture interpolation, TensorRT and FP8 belong to separate evaluations. The source distribution includes no input scans, traces, ink predictions, checkpoint weights or private configuration.
