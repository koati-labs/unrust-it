# `unrust-it` Kernel Latency Benchmark Baseline

Reproducible latency regression benchmark suite for the core `unrust-it` robotics kernel.

## Running the Benchmarks

```bash
cargo bench -p unrust-it --bench kernel_latency
```

## Baseline Results (Dual 6-DOF = 12 DOF, 2 Obstacles, Apple Silicon macOS)

| Benchmark | Mean | p50 | p95 | p99 | Target Budget |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `forward_kinematics (12-DOF f64)` | 0.44 µs | 0.46 µs | 0.50 µs | 0.50 µs | < 5 µs |
| `geometric_jacobian (6x12 f64)` | 0.15 µs | 0.17 µs | 0.17 µs | 0.17 µs | < 5 µs |
| `reactive_cbf_servo_step (1 kHz f64)` | 121.00 µs | 83.04 µs | 232.96 µs | 607.42 µs | < 1,000 µs (1 kHz) |
| `cpu_simd_batch_rollout (512 states f32)` | 861.80 µs | 763.75 µs | 1565.54 µs | 1693.67 µs | < 5,000 µs (200 Hz) |

## FFI Examples

### C++17
```bash
cargo build -p unrust-it-ffi
c++ -std=c++17 -Icrates/unrust-it-ffi/include \
    crates/unrust-it-ffi/examples/cpp_servo_demo.cpp \
    -Ltarget/debug -lunrust_it_ffi -Wl,-rpath,target/debug -o target/cpp_servo_demo
./target/cpp_servo_demo
```

### Python (`ctypes`)
```bash
cargo build -p unrust-it-ffi
python3 crates/unrust-it-ffi/examples/python_servo_demo.py
```
