// gpu-tensor-bench: measures the GeForce tensor-core cap before/after gpu_unlock.
// Read-only toward the card: plain CUDA kernels + cuBLAS + NVML reads. No clock/power changes.
// Output: one JSON object on stdout.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <nvml.h>
#include <atomic>
#include <thread>
#include <vector>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <string>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(2); } } while (0)
#define CB(x) do { cublasStatus_t s_ = (x); if (s_ != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "cuBLAS %d at %s:%d\n", (int)s_, __FILE__, __LINE__); exit(2); } } while (0)

// ---------- NVML sampler: average SM clock, power, temp, throttle reasons while a test runs ----------
struct Sample { double mhz = 0, watts = 0, temp = 0; unsigned long long reasons = 0; int n = 0; };
static nvmlDevice_t g_dev;
static bool g_nvml = false;

struct Sampler {
  std::atomic<bool> stop{false};
  Sample s; std::thread t;
  void start() {
    if (!g_nvml) return;
    t = std::thread([this] {
      while (!stop.load()) {
        unsigned int c = 0, p = 0, tc = 0; unsigned long long r = 0;
        if (nvmlDeviceGetClockInfo(g_dev, NVML_CLOCK_SM, &c) == NVML_SUCCESS &&
            nvmlDeviceGetPowerUsage(g_dev, &p) == NVML_SUCCESS &&
            nvmlDeviceGetTemperature(g_dev, NVML_TEMPERATURE_GPU, &tc) == NVML_SUCCESS) {
          nvmlDeviceGetCurrentClocksThrottleReasons(g_dev, &r);
          s.mhz += c; s.watts += p / 1000.0; s.temp += tc; s.reasons |= r; s.n++;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
      }
    });
  }
  Sample finish() {
    if (!g_nvml) return s;
    stop = true; t.join();
    if (s.n) { s.mhz /= s.n; s.watts /= s.n; s.temp /= s.n; }
    return s;
  }
};

// ---------- Part A: raw MMA peak (register-only loop, not memory or power bound by design) ----------
// CHAINS independent accumulators per warp so the tensor pipe stays full.
#define CHAINS 4

__global__ void k_bf16_f32(int iters, float* out, int sink) {
  uint32_t a0 = threadIdx.x * 0x00010001u | 0x3f803f80u, a1 = a0 ^ 1, a2 = a0 ^ 2, a3 = a0 ^ 3, b0 = a0 ^ 4, b1 = a0 ^ 5;
  float c[CHAINS][4] = {};
  for (int i = 0; i < iters; i++) {
#pragma unroll
    for (int k = 0; k < CHAINS; k++)
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                   : "+f"(c[k][0]), "+f"(c[k][1]), "+f"(c[k][2]), "+f"(c[k][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  }
  float acc = 0; for (int k = 0; k < CHAINS; k++) acc += c[k][0] + c[k][1] + c[k][2] + c[k][3];
  if (sink) out[blockIdx.x * blockDim.x + threadIdx.x] = acc;
}

__global__ void k_f16_f32(int iters, float* out, int sink) {
  uint32_t a0 = threadIdx.x * 0x00010001u | 0x3c003c00u, a1 = a0 ^ 1, a2 = a0 ^ 2, a3 = a0 ^ 3, b0 = a0 ^ 4, b1 = a0 ^ 5;
  float c[CHAINS][4] = {};
  for (int i = 0; i < iters; i++) {
#pragma unroll
    for (int k = 0; k < CHAINS; k++)
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                   : "+f"(c[k][0]), "+f"(c[k][1]), "+f"(c[k][2]), "+f"(c[k][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  }
  float acc = 0; for (int k = 0; k < CHAINS; k++) acc += c[k][0] + c[k][1] + c[k][2] + c[k][3];
  if (sink) out[blockIdx.x * blockDim.x + threadIdx.x] = acc;
}

// CONTROL: FP16 accumulate is not capped on GeForce.
__global__ void k_f16_f16(int iters, float* out, int sink) {
  uint32_t a0 = threadIdx.x * 0x00010001u | 0x3c003c00u, a1 = a0 ^ 1, a2 = a0 ^ 2, a3 = a0 ^ 3, b0 = a0 ^ 4, b1 = a0 ^ 5;
  uint32_t c[CHAINS][2] = {};
  for (int i = 0; i < iters; i++) {
#pragma unroll
    for (int k = 0; k < CHAINS; k++)
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                   : "+r"(c[k][0]), "+r"(c[k][1]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  }
  uint32_t acc = 0; for (int k = 0; k < CHAINS; k++) acc ^= c[k][0] ^ c[k][1];
  if (sink) out[blockIdx.x * blockDim.x + threadIdx.x] = (float)acc;
}

__global__ void k_tf32_f32(int iters, float* out, int sink) {
  uint32_t a0 = threadIdx.x | 0x3f800000u, a1 = a0 ^ 1, a2 = a0 ^ 2, a3 = a0 ^ 3, b0 = a0 ^ 4, b1 = a0 ^ 5;
  float c[CHAINS][4] = {};
  for (int i = 0; i < iters; i++) {
#pragma unroll
    for (int k = 0; k < CHAINS; k++)
      asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                   : "+f"(c[k][0]), "+f"(c[k][1]), "+f"(c[k][2]), "+f"(c[k][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  }
  float acc = 0; for (int k = 0; k < CHAINS; k++) acc += c[k][0] + c[k][1] + c[k][2] + c[k][3];
  if (sink) out[blockIdx.x * blockDim.x + threadIdx.x] = acc;
}

// CONTROL: INT8 is not capped.
__global__ void k_s8_s32(int iters, float* out, int sink) {
  uint32_t a0 = threadIdx.x * 0x01010101u, a1 = a0 ^ 1, a2 = a0 ^ 2, a3 = a0 ^ 3, b0 = a0 ^ 4, b1 = a0 ^ 5;
  int c[CHAINS][4] = {};
  for (int i = 0; i < iters; i++) {
#pragma unroll
    for (int k = 0; k < CHAINS; k++)
      asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                   : "+r"(c[k][0]), "+r"(c[k][1]), "+r"(c[k][2]), "+r"(c[k][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  }
  int acc = 0; for (int k = 0; k < CHAINS; k++) acc += c[k][0] + c[k][1] + c[k][2] + c[k][3];
  if (sink) out[blockIdx.x * blockDim.x + threadIdx.x] = (float)acc;
}

typedef void (*mma_kernel)(int, float*, int);
struct MmaTest { const char* name; mma_kernel k; double flops_per_mma; bool capped; };

struct Result { std::string name; std::string part; bool capped; double tflops, mhz, watts, temp, tflops_per_ghz; unsigned long long reasons; };

static Result run_mma(const MmaTest& t, int blocks, int threads, float* out, double seconds) {
  // calibrate iterations to ~seconds of work
  int iters = 256; cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
  for (;;) {
    CK(cudaEventRecord(e0)); t.k<<<blocks, threads>>>(iters, out, 0); CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
    float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
    if (ms > 50 || iters > (1 << 26)) { iters = (int)std::min<double>(iters * (seconds * 1000.0 / ms), 1 << 30); break; }
    iters *= 4;
  }
  t.k<<<blocks, threads>>>(std::max(iters / 8, 1), out, 0); CK(cudaDeviceSynchronize()); // warm clocks
  Sampler sm; sm.start();
  CK(cudaEventRecord(e0)); t.k<<<blocks, threads>>>(iters, out, 1); CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
  Sample s = sm.finish();
  float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); CK(cudaGetLastError());
  double warps = (double)blocks * threads / 32.0;
  double flops = warps * iters * CHAINS * t.flops_per_mma;
  double tf = flops / (ms / 1000.0) / 1e12;
  return {t.name, "mma_peak", t.capped, tf, s.mhz, s.watts, s.temp, s.mhz > 0 ? tf / (s.mhz / 1000.0) : 0, s.reasons};
}

// ---------- Part B: cuBLAS GEMM (what real FP16/BF16 workloads use; power limits apply) ----------
static Result run_gemm(cublasHandle_t h, const char* name, bool capped, cudaDataType_t ab, cudaDataType_t cdt,
                       cublasComputeType_t ct, int n, double seconds) {
  size_t esz = (ab == CUDA_R_32F) ? 4 : 2, csz = (cdt == CUDA_R_32F) ? 4 : 2;
  void *A, *B, *C; CK(cudaMalloc(&A, (size_t)n * n * esz)); CK(cudaMalloc(&B, (size_t)n * n * esz)); CK(cudaMalloc(&C, (size_t)n * n * csz));
  CK(cudaMemset(A, 0x3c, (size_t)n * n * esz)); CK(cudaMemset(B, 0x3c, (size_t)n * n * esz));
  float alpha32 = 1, beta32 = 0; __half alpha16 = __float2half(1.f), beta16 = __float2half(0.f);
  const void* al = (ct == CUBLAS_COMPUTE_16F) ? (const void*)&alpha16 : (const void*)&alpha32;
  const void* be = (ct == CUBLAS_COMPUTE_16F) ? (const void*)&beta16 : (const void*)&beta32;
  auto once = [&] { CB(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, al, A, ab, n, B, ab, n, be, C, cdt, n, ct, CUBLAS_GEMM_DEFAULT)); };
  cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
  once(); CK(cudaDeviceSynchronize());
  CK(cudaEventRecord(e0)); once(); CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
  float ms1; CK(cudaEventElapsedTime(&ms1, e0, e1));
  int reps = std::max(3, (int)(seconds * 1000.0 / std::max(ms1, 0.01f)));
  Sampler sm; sm.start();
  CK(cudaEventRecord(e0)); for (int i = 0; i < reps; i++) once(); CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
  Sample s = sm.finish();
  float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
  double tf = 2.0 * n * n * (double)n * reps / (ms / 1000.0) / 1e12;
  CK(cudaFree(A)); CK(cudaFree(B)); CK(cudaFree(C));
  return {name, "cublas_gemm", capped, tf, s.mhz, s.watts, s.temp, s.mhz > 0 ? tf / (s.mhz / 1000.0) : 0, s.reasons};
}

// ---------- Part C: bit-identity checksum (outputs must not change with the unlock) ----------
__global__ void fill_bf16(__nv_bfloat16* p, size_t n, uint32_t seed) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n) { uint32_t x = (uint32_t)i * 2654435761u ^ seed; x ^= x >> 13; x *= 0x5bd1e995u; x ^= x >> 15;
               p[i] = __float2bfloat16(((x & 0xffff) / 65535.0f) - 0.5f); }
}
static uint64_t checksum_gemm(cublasHandle_t h, int n) {
  size_t nn = (size_t)n * n; __nv_bfloat16 *A, *B; float* C;
  CK(cudaMalloc(&A, nn * 2)); CK(cudaMalloc(&B, nn * 2)); CK(cudaMalloc(&C, nn * 4));
  fill_bf16<<<(unsigned)((nn + 255) / 256), 256>>>(A, nn, 1); fill_bf16<<<(unsigned)((nn + 255) / 256), 256>>>(B, nn, 2);
  float al = 1, be = 0;
  CB(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &al, A, CUDA_R_16BF, n, B, CUDA_R_16BF, n, &be, C, CUDA_R_32F, n,
                  CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
  std::vector<uint32_t> hC(nn); CK(cudaMemcpy(hC.data(), C, nn * 4, cudaMemcpyDeviceToHost));
  uint64_t f = 1469598103934665603ull; for (uint32_t v : hC) { f ^= v; f *= 1099511628211ull; }
  CK(cudaFree(A)); CK(cudaFree(B)); CK(cudaFree(C));
  return f;
}

int main(int argc, char** argv) {
  double secs = 3.0; int gemm_n = 8192;
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--seconds") && i + 1 < argc) secs = atof(argv[++i]);
    else if (!strcmp(argv[i], "--gemm-n") && i + 1 < argc) gemm_n = atoi(argv[++i]);
  }
  cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
  g_nvml = nvmlInit_v2() == NVML_SUCCESS && nvmlDeviceGetHandleByIndex_v2(0, &g_dev) == NVML_SUCCESS;
  char drv[96] = "?", vbios[96] = "?"; unsigned int plimit = 0;
  if (g_nvml) { nvmlSystemGetDriverVersion(drv, sizeof drv); nvmlDeviceGetVbiosVersion(g_dev, vbios, sizeof vbios); nvmlDeviceGetEnforcedPowerLimit(g_dev, &plimit); }

  float* out; int threads = 256, blocks = p.multiProcessorCount * 8;
  CK(cudaMalloc(&out, (size_t)blocks * threads * sizeof(float)));
  MmaTest tests[] = {
    {"bf16_acc_fp32", k_bf16_f32, 2.0 * 16 * 8 * 16, true},
    {"fp16_acc_fp32", k_f16_f32, 2.0 * 16 * 8 * 16, true},
    {"tf32_acc_fp32", k_tf32_f32, 2.0 * 16 * 8 * 8, true},
    {"fp16_acc_fp16", k_f16_f16, 2.0 * 16 * 8 * 16, false},
    {"int8_acc_int32", k_s8_s32, 2.0 * 16 * 8 * 32, false},
  };
  std::vector<Result> rs;
  // Warm-up: bring clocks out of idle so the first measured test is not skewed (a first run straight from idle read 19.6 W on test 1).
  run_mma(tests[3], blocks, threads, out, 2.0);

  // Each test 3 times; keep the run with the median tflops_per_ghz.
  const int REPS = 3;
  auto median_of = [&](auto fn) { std::vector<Result> v; for (int i = 0; i < REPS; i++) v.push_back(fn());
    std::sort(v.begin(), v.end(), [](const Result& a, const Result& b) { return a.tflops_per_ghz < b.tflops_per_ghz; }); return v[REPS / 2]; };
  for (auto& t : tests) rs.push_back(median_of([&] { return run_mma(t, blocks, threads, out, secs); }));

  cublasHandle_t h; CB(cublasCreate(&h));
  rs.push_back(median_of([&] { return run_gemm(h, "gemm_bf16_acc_fp32", true, CUDA_R_16BF, CUDA_R_16BF, CUBLAS_COMPUTE_32F, gemm_n, secs); }));
  rs.push_back(median_of([&] { return run_gemm(h, "gemm_fp16_acc_fp32", true, CUDA_R_16F, CUDA_R_16F, CUBLAS_COMPUTE_32F, gemm_n, secs); }));
  rs.push_back(median_of([&] { return run_gemm(h, "gemm_tf32", true, CUDA_R_32F, CUDA_R_32F, CUBLAS_COMPUTE_32F_FAST_TF32, gemm_n, secs); }));
  rs.push_back(median_of([&] { return run_gemm(h, "gemm_fp16_acc_fp16", false, CUDA_R_16F, CUDA_R_16F, CUBLAS_COMPUTE_16F, gemm_n, secs); }));
  rs.push_back(median_of([&] { return run_gemm(h, "gemm_fp32_plain", false, CUDA_R_32F, CUDA_R_32F, CUBLAS_COMPUTE_32F_PEDANTIC, gemm_n / 2, secs); }));
  uint64_t sum = checksum_gemm(h, 2048);

  // Decisive numbers, per GHz, from pairs that differ ONLY in the capped feature:
  //   mma:  fp16_acc_fp32 / fp16_acc_fp16   (same inputs, accumulate width only)
  //   gemm: gemm_bf16_acc_fp32 / gemm_fp16_acc_fp16
  // ~0.5 = CAPPED, ~1.0 = UNLOCKED. Both pairs must agree.
  auto per_ghz = [&](const char* n) { for (auto& r : rs) if (r.name == n) return r.tflops_per_ghz; return 0.0; };
  auto tflops_of = [&](const char* n) { for (auto& r : rs) if (r.name == n) return r.tflops; return 0.0; };
  double c1 = per_ghz("fp16_acc_fp16"), c2 = per_ghz("gemm_fp16_acc_fp16");
  double ratio = c1 > 0 ? per_ghz("fp16_acc_fp32") / c1 : 0;
  double ratio_gemm = c2 > 0 ? per_ghz("gemm_bf16_acc_fp32") / c2 : 0;
  auto cls = [](double r) { return r == 0 ? 0 : r < 0.65 ? 1 : r > 0.85 ? 2 : 3; };
  int a = cls(ratio), b = cls(ratio_gemm);
  const char* verdict = (a == 0 || b == 0) ? "UNVERIFIED" : (a == 1 && b == 1) ? "CAPPED" : (a == 2 && b == 2) ? "UNLOCKED" : "UNCLEAR";
  // Ceiling for an unlocked card at this power limit: BF16 GEMM can at most reach the uncapped control GEMM.
  double bf_now = tflops_of("gemm_bf16_acc_fp32"), ceiling_pct = bf_now > 0 ? (tflops_of("gemm_fp16_acc_fp16") / bf_now - 1) * 100 : 0;

  printf("{\"gpu\":\"%s\",\"sms\":%d,\"cc\":\"%d.%d\",\"driver\":\"%s\",\"vbios\":\"%s\",\"power_limit_w\":%.0f,\"seconds_per_test\":%.1f,\"gemm_n\":%d,\n \"results\":[\n",
         p.name, p.multiProcessorCount, p.major, p.minor, drv, vbios, plimit / 1000.0, secs, gemm_n);
  for (size_t i = 0; i < rs.size(); i++) {
    auto& r = rs[i];
    printf("  {\"test\":\"%s\",\"part\":\"%s\",\"capped_on_geforce\":%s,\"tflops\":%.2f,\"sm_mhz\":%.0f,\"tflops_per_ghz\":%.2f,\"watts\":%.1f,\"temp_c\":%.0f,\"throttle_reasons\":\"0x%llx\"}%s\n",
           r.name.c_str(), r.part.c_str(), r.capped ? "true" : "false", r.tflops, r.mhz, r.tflops_per_ghz, r.watts, r.temp, r.reasons, i + 1 < rs.size() ? "," : "");
  }
  printf(" ],\n \"mma_capped_vs_control_per_ghz\":%.3f,\"gemm_capped_vs_control_per_ghz\":%.3f,\"verdict\":\"%s\",\n \"gemm_bf16_tflops\":%.2f,\"max_gain_pct_at_this_power_limit\":%.0f,\"bf16_gemm_checksum\":\"%016llx\"}\n",
         ratio, ratio_gemm, verdict, bf_now, ceiling_pct, (unsigned long long)sum);
  return 0;
}
