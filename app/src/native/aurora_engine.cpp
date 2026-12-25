#include "aurora_engine.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <condition_variable>
#include <cstring>
#include <fstream>
#include <mutex>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#if defined(__linux__)
#include <sched.h>
#include <sys/auxv.h>
#include <sys/resource.h>
#endif
#if defined(__ANDROID__)
#include <android/log.h>
#endif
#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define AURORA_NEON 1
#else
#define AURORA_NEON 0
#endif

namespace aurora {

// ---------------------------------------------------------------------------
// Small utilities
// ---------------------------------------------------------------------------

static inline void cpu_relax() {
#if defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#endif
}

static bool g_hasDotprod = false;

#if defined(__linux__)
// Online CPU cores sorted fastest first, from the cpufreq tables.
static const std::vector<int>& allCores() {
    static const std::vector<int> cores = [] {
        std::vector<std::pair<long long, int>> list;
        for (int c = 0; c < 32; c++) {
            char path[128];
            snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", c);
            FILE* f = fopen(path, "r");
            if (!f) continue;
            long long v = 0;
            if (fscanf(f, "%lld", &v) == 1 && v > 0) list.push_back({v, c});
            fclose(f);
        }
        std::sort(list.begin(), list.end(), [](const std::pair<long long, int>& a, const std::pair<long long, int>& b) {
            return a.first > b.first;
        });
        std::vector<int> out;
        for (const auto& e : list) out.push_back(e.second);
        return out;
    }();
    return cores;
}

// Fastest cores (within 80% of the top clock).
static const std::vector<int>& fastCores() {
    static const std::vector<int> cores = [] {
        std::vector<int> out;
        long long maxf = 0;
        const std::vector<int>& all = allCores();
        if (all.empty()) return out;
        {
            char path[128];
            snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", all[0]);
            FILE* f = fopen(path, "r");
            if (f) { if (fscanf(f, "%lld", &maxf) != 1) maxf = 0; fclose(f); }
        }
        for (int c : all) {
            char path[128];
            snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", c);
            FILE* f = fopen(path, "r");
            if (!f) continue;
            long long v = 0;
            if (fscanf(f, "%lld", &v) == 1 && v * 100 >= maxf * 80) out.push_back(c);
            fclose(f);
        }
        return out;
    }();
    return cores;
}

// Give each worker its own core. Use only the fastest cluster when the thread
// count fits in it; use all cores (fastest first) for larger pools.
static void pinCurrentThread(int slot, int total) {
    const std::vector<int>& fast = fastCores();
    const std::vector<int>& all = allCores();
    const std::vector<int>& use = (!fast.empty() && total <= (int)fast.size()) ? fast : all;
    if (use.empty()) return;
    int cpu = use[(size_t)slot % use.size()];
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    sched_setaffinity(0, sizeof(set), &set);
}
#else
static void pinCurrentThread(int, int) {}
#endif

// Raise the calling thread's CPU priority so other work is less likely to preempt it.
static void boostCurrentThread() {
#if defined(__linux__)
    static const int levels[] = {-20, -16, -12, -8, -4};
    for (int nice : levels) {
        if (setpriority(PRIO_PROCESS, 0, nice) == 0) break;
    }
#if defined(__ANDROID__)
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true)) {
        __android_log_print(ANDROID_LOG_INFO, "AuroraNative", "priority boost nice=%d", getpriority(PRIO_PROCESS, 0));
    }
#endif
#endif
}

static int envInt(const char* name, int defVal) {
    const char* e = std::getenv(name);
    if (!e || !*e) return defVal;
    int v = std::atoi(e);
    return v > 0 ? v : defVal;
}

// Fast exp approximations (shared polynomial between scalar and NEON paths).
static inline float fastExpScalar(float x) {
    if (x < -87.f) x = -87.f;
    if (x > 88.f) x = 88.f;
    float nf = std::nearbyint(x * 1.4426950408889634f);
    float r = x - nf * 0.693145751953125f;
    r = r - nf * 1.428606765330187e-6f;
    float p = 1.f / 720.f;
    p = 1.f / 120.f + p * r;
    p = 1.f / 24.f + p * r;
    p = 1.f / 6.f + p * r;
    p = 0.5f + p * r;
    p = 1.f + p * r;
    p = 1.f + p * r;
    return p * std::ldexp(1.f, (int)nf);
}

static inline float fastTanhScalar(float x) {
    float ax = std::fabs(x);
    float t = fastExpScalar(-2.f * ax);
    float r = (1.f - t) / (1.f + t);
    return x < 0.f ? -r : r;
}

static inline float fastSiluScalar(float g) {
    return g / (1.f + fastExpScalar(-g));
}

#if AURORA_NEON
static inline float32x4_t fastExp4(float32x4_t x) {
    x = vmaxq_f32(x, vdupq_n_f32(-87.f));
    x = vminq_f32(x, vdupq_n_f32(88.f));
    float32x4_t nf = vrndnq_f32(vmulq_n_f32(x, 1.4426950408889634f));
    float32x4_t r = vfmaq_n_f32(x, nf, -0.693145751953125f);
    r = vfmaq_n_f32(r, nf, -1.428606765330187e-6f);
    float32x4_t p = vdupq_n_f32(1.f / 720.f);
    p = vfmaq_f32(vdupq_n_f32(1.f / 120.f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.f / 24.f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.f / 6.f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.f), p, r);
    int32x4_t ni = vcvtnq_s32_f32(nf);
    int32x4_t bits = vshlq_n_s32(vaddq_s32(ni, vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(bits));
}

static inline float32x4_t fastTanh4(float32x4_t x) {
    float32x4_t ax = vabsq_f32(x);
    float32x4_t t = fastExp4(vmulq_n_f32(ax, -2.f));
    float32x4_t one = vdupq_n_f32(1.f);
    float32x4_t r = vdivq_f32(vsubq_f32(one, t), vaddq_f32(one, t));
    uint32x4_t neg = vcltq_f32(x, vdupq_n_f32(0.f));
    return vbslq_f32(neg, vnegq_f32(r), r);
}

static inline float32x4_t fastSilu4(float32x4_t g) {
    float32x4_t e = fastExp4(vnegq_f32(g));
    return vdivq_f32(g, vaddq_f32(vdupq_n_f32(1.f), e));
}
#endif

// ---------------------------------------------------------------------------
// Persistent spin-barrier thread pool
// ---------------------------------------------------------------------------

struct ThreadPool {
    int n = 1;
    std::vector<std::thread> threads;
    std::atomic<uint64_t> epoch{0};
    std::atomic<int> remaining{0};
    std::atomic<bool> shutdown{false};
    std::atomic<int> sleepers{0};
    std::mutex mu;
    std::condition_variable cv;
    std::mutex doneMu;
    std::condition_variable doneCv;
    void (*jobFn)(void*) = nullptr;
    void* jobCtx = nullptr;

    ~ThreadPool() { stop(); }

    void ensure(int count) {
        if (n == count && (count <= 1 || !threads.empty())) return;
        init(count);
    }

    void init(int count) {
        stop();
        n = count < 1 ? 1 : count;
        shutdown.store(false, std::memory_order_relaxed);
        epoch.store(0, std::memory_order_relaxed);
        sleepers.store(0, std::memory_order_relaxed);
        if (n <= 1) return;
        threads.reserve(n - 1);
        for (int i = 1; i < n; i++) {
            threads.emplace_back([this, i]() { workerLoop(i); });
        }
    }

    void stop() {
        if (n <= 1 && threads.empty()) { n = 1; return; }
        {
            std::lock_guard<std::mutex> lk(mu);
            shutdown.store(true, std::memory_order_release);
            epoch.fetch_add(1, std::memory_order_release);
            cv.notify_all();
        }
        for (auto& t : threads) {
            if (t.joinable()) t.join();
        }
        threads.clear();
        shutdown.store(false, std::memory_order_relaxed);
        n = 1;
    }

    void workerLoop(int workerIdx) {
        pinCurrentThread(workerIdx, n);
        boostCurrentThread();
        uint64_t seen = 0;
        for (;;) {
            uint64_t e = epoch.load(std::memory_order_acquire);
            if (e == seen) {
                // Stay hot across the many small matvec barriers inside one token, then sleep
                // once the engine goes idle (no new job for a few thousand pauses).
                int spins = 0;
                while ((e = epoch.load(std::memory_order_acquire)) == seen) {
                    if (shutdown.load(std::memory_order_relaxed)) return;
                    cpu_relax();
                    if (++spins < 50000) continue;
                    std::unique_lock<std::mutex> lk(mu);
                    sleepers.fetch_add(1, std::memory_order_seq_cst);
                    cv.wait(lk, [&]() {
                        return epoch.load(std::memory_order_seq_cst) != seen ||
                               shutdown.load(std::memory_order_relaxed);
                    });
                    sleepers.fetch_sub(1, std::memory_order_relaxed);
                    lk.unlock();
                    if (shutdown.load(std::memory_order_relaxed)) return;
                    e = epoch.load(std::memory_order_acquire);
                    spins = 0;
                }
            }
            if (shutdown.load(std::memory_order_relaxed)) return;
            seen = e;
            jobFn(jobCtx);
            if (remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                std::lock_guard<std::mutex> lk(doneMu);
                doneCv.notify_all();
            }
        }
    }

    void run(void (*fn)(void*), void* ctx) {
        if (n <= 1) { fn(ctx); return; }
        jobFn = fn;
        jobCtx = ctx;
        remaining.store(n - 1, std::memory_order_relaxed);
        epoch.fetch_add(1, std::memory_order_seq_cst);
        if (sleepers.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(mu);
            cv.notify_all();
        }
        fn(ctx);
        // Wait for workers finishing their last chunk. Usually the tail is a few microseconds,
        // so spin first; if a worker was preempted, yield our core to it (a blocking wait here
        // would add timer-latency stalls to every one of the ~140 matvec barriers per token).
        int spins = 0;
        while (remaining.load(std::memory_order_acquire) != 0) {
            if (spins < 2048) {
                cpu_relax();
                spins++;
                continue;
            }
            if (spins < 2048 + 1024) {
                std::this_thread::yield();
                spins++;
                continue;
            }
            std::unique_lock<std::mutex> lk(doneMu);
            doneCv.wait_for(lk, std::chrono::microseconds(250),
                            [&]() { return remaining.load(std::memory_order_acquire) == 0; });
            spins = 2048;
        }
    }
};

// ---------------------------------------------------------------------------
// Quantized matvec kernels (int8 weights * int8 activations -> fp32)
// ---------------------------------------------------------------------------

static void qmv_scalar_rows(const int8_t* w, int rowStart, int count,
                            int stride, int cols, int /*nchunks*/,
                            const int8_t* x, const int8_t* xlo,
                            const float* ws, float xs, float* out, int /*stream*/) {
    for (int r = 0; r < count; r++) {
        const int8_t* wr = w + (size_t)(rowStart + r) * stride;
        int32_t sum = 0, sumlo = 0;
        if (xlo) {
            for (int k = 0; k < cols; k++) {
                int32_t wv = (int32_t)wr[k];
                sum += wv * (int32_t)x[k];
                sumlo += wv * (int32_t)xlo[k];
            }
            out[rowStart + r] = ((float)sum + (float)sumlo * (1.f / 128.f)) * (ws[rowStart + r] * xs);
        } else {
            for (int k = 0; k < cols; k++) sum += (int32_t)wr[k] * (int32_t)x[k];
            out[rowStart + r] = (float)sum * (ws[rowStart + r] * xs);
        }
    }
}

#if AURORA_NEON
static inline int32_t widenDot16(int8x16_t wv, int8x16_t xv) {
    int16x8_t xlo = vmovl_s8(vget_low_s8(xv));
    int16x8_t xhi = vmovl_s8(vget_high_s8(xv));
    int16x8_t wlo = vmovl_s8(vget_low_s8(wv));
    int16x8_t whi = vmovl_s8(vget_high_s8(wv));
    int32x4_t p = vmull_s16(vget_low_s16(wlo), vget_low_s16(xlo));
    p = vmlal_s16(p, vget_high_s16(wlo), vget_high_s16(xlo));
    p = vmlal_s16(p, vget_low_s16(whi), vget_low_s16(xhi));
    p = vmlal_s16(p, vget_high_s16(whi), vget_high_s16(xhi));
    return vaddvq_s32(p);
}

static void qmv_neon_rows(const int8_t* w, int rowStart, int count,
                          int stride, int cols, int /*nchunks*/,
                          const int8_t* x, const int8_t* xlo,
                          const float* ws, float xs, float* out, int /*stream*/) {
    const int chunks = (cols + 15) / 16;
    int r = 0;
    for (; r + 4 <= count; r += 4) {
        const int8_t* w0 = w + (size_t)(rowStart + r + 0) * stride;
        const int8_t* w1 = w + (size_t)(rowStart + r + 1) * stride;
        const int8_t* w2 = w + (size_t)(rowStart + r + 2) * stride;
        const int8_t* w3 = w + (size_t)(rowStart + r + 3) * stride;
        int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        int32_t l0 = 0, l1 = 0, l2 = 0, l3 = 0;
        for (int c = 0, k = 0; c < chunks; c++, k += 16) {
            int8x16_t xv = vld1q_s8(x + k);
            int8x16_t wv0 = vld1q_s8(w0 + k);
            int8x16_t wv1 = vld1q_s8(w1 + k);
            int8x16_t wv2 = vld1q_s8(w2 + k);
            int8x16_t wv3 = vld1q_s8(w3 + k);
            s0 += widenDot16(wv0, xv);
            s1 += widenDot16(wv1, xv);
            s2 += widenDot16(wv2, xv);
            s3 += widenDot16(wv3, xv);
            if (xlo) {
                int8x16_t xl = vld1q_s8(xlo + k);
                l0 += widenDot16(wv0, xl);
                l1 += widenDot16(wv1, xl);
                l2 += widenDot16(wv2, xl);
                l3 += widenDot16(wv3, xl);
            }
        }
        int o = rowStart + r;
        if (xlo) {
            out[o + 0] = ((float)s0 + (float)l0 * (1.f / 128.f)) * (ws[o + 0] * xs);
            out[o + 1] = ((float)s1 + (float)l1 * (1.f / 128.f)) * (ws[o + 1] * xs);
            out[o + 2] = ((float)s2 + (float)l2 * (1.f / 128.f)) * (ws[o + 2] * xs);
            out[o + 3] = ((float)s3 + (float)l3 * (1.f / 128.f)) * (ws[o + 3] * xs);
        } else {
            out[o + 0] = (float)s0 * (ws[o + 0] * xs);
            out[o + 1] = (float)s1 * (ws[o + 1] * xs);
            out[o + 2] = (float)s2 * (ws[o + 2] * xs);
            out[o + 3] = (float)s3 * (ws[o + 3] * xs);
        }
    }
    for (; r < count; r++) {
        const int8_t* wr = w + (size_t)(rowStart + r) * stride;
        int32_t sum = 0, sumlo = 0;
        for (int c = 0, k = 0; c < chunks; c++, k += 16) {
            int8x16_t wv = vld1q_s8(wr + k);
            sum += widenDot16(wv, vld1q_s8(x + k));
            if (xlo) sumlo += widenDot16(wv, vld1q_s8(xlo + k));
        }
        int o = rowStart + r;
        if (xlo) out[o] = ((float)sum + (float)sumlo * (1.f / 128.f)) * (ws[o] * xs);
        else out[o] = (float)sum * (ws[o] * xs);
    }
}

__attribute__((target("+dotprod")))
static void qmv_dotprod_rows(const int8_t* w, int rowStart, int count,
                             int stride, int cols, int /*nchunks*/,
                             const int8_t* x, const int8_t* xlo,
                             const float* ws, float xs, float* out, int stream) {
    const int chunks = (cols + 15) / 16;
    const int tailStart = (stride / 64) * 64;
    const int tailChunks = (stride - tailStart) / 16;
    int r = 0;
    if (xlo) {
        for (; r + 8 <= count; r += 8) {
            const int8_t* wr[8];
            int32x4_t a[8], b[8];
            for (int i = 0; i < 8; i++) {
                wr[i] = w + (size_t)(rowStart + r + i) * stride;
                a[i] = vdupq_n_s32(0);
                b[i] = vdupq_n_s32(0);
            }
            int k = 0;
            for (; k < tailStart; k += 64) {
                if (stream) { for (int i = 0; i < 8; i++) __builtin_prefetch(wr[i] + k + 128, 0, 0); }
                else { for (int i = 0; i < 8; i++) __builtin_prefetch(wr[i] + k + 128, 0, 1); }
                int8x16_t x0 = vld1q_s8(x + k), x1 = vld1q_s8(x + k + 16);
                int8x16_t x2 = vld1q_s8(x + k + 32), x3 = vld1q_s8(x + k + 48);
                int8x16_t l0 = vld1q_s8(xlo + k), l1 = vld1q_s8(xlo + k + 16);
                int8x16_t l2 = vld1q_s8(xlo + k + 32), l3 = vld1q_s8(xlo + k + 48);
                for (int i = 0; i < 8; i++) {
                    const int8_t* p = wr[i] + k;
                    int8x16_t w0 = vld1q_s8(p), w1 = vld1q_s8(p + 16);
                    int8x16_t w2 = vld1q_s8(p + 32), w3 = vld1q_s8(p + 48);
                    a[i] = vdotq_s32(a[i], w0, x0);
                    a[i] = vdotq_s32(a[i], w1, x1);
                    a[i] = vdotq_s32(a[i], w2, x2);
                    a[i] = vdotq_s32(a[i], w3, x3);
                    b[i] = vdotq_s32(b[i], w0, l0);
                    b[i] = vdotq_s32(b[i], w1, l1);
                    b[i] = vdotq_s32(b[i], w2, l2);
                    b[i] = vdotq_s32(b[i], w3, l3);
                }
            }
            for (int t = 0; t < tailChunks; t++, k += 16) {
                int8x16_t xv = vld1q_s8(x + k);
                int8x16_t xl = vld1q_s8(xlo + k);
                for (int i = 0; i < 8; i++) {
                    int8x16_t wv = vld1q_s8(wr[i] + k);
                    a[i] = vdotq_s32(a[i], wv, xv);
                    b[i] = vdotq_s32(b[i], wv, xl);
                }
            }
            int o = rowStart + r;
            for (int i = 0; i < 8; i++)
                out[o + i] = ((float)vaddvq_s32(a[i]) + (float)vaddvq_s32(b[i]) * (1.f / 128.f)) * (ws[o + i] * xs);
        }
    } else {
        for (; r + 8 <= count; r += 8) {
            const int8_t* wr[8];
            int32x4_t a[8];
            for (int i = 0; i < 8; i++) {
                wr[i] = w + (size_t)(rowStart + r + i) * stride;
                a[i] = vdupq_n_s32(0);
            }
            int k = 0;
            for (; k < tailStart; k += 64) {
                if (stream) { for (int i = 0; i < 8; i++) __builtin_prefetch(wr[i] + k + 128, 0, 0); }
                else { for (int i = 0; i < 8; i++) __builtin_prefetch(wr[i] + k + 128, 0, 1); }
                int8x16_t x0 = vld1q_s8(x + k), x1 = vld1q_s8(x + k + 16);
                int8x16_t x2 = vld1q_s8(x + k + 32), x3 = vld1q_s8(x + k + 48);
                for (int i = 0; i < 8; i++) {
                    const int8_t* p = wr[i] + k;
                    int8x16_t w0 = vld1q_s8(p), w1 = vld1q_s8(p + 16);
                    int8x16_t w2 = vld1q_s8(p + 32), w3 = vld1q_s8(p + 48);
                    a[i] = vdotq_s32(a[i], w0, x0);
                    a[i] = vdotq_s32(a[i], w1, x1);
                    a[i] = vdotq_s32(a[i], w2, x2);
                    a[i] = vdotq_s32(a[i], w3, x3);
                }
            }
            for (int t = 0; t < tailChunks; t++, k += 16) {
                int8x16_t xv = vld1q_s8(x + k);
                for (int i = 0; i < 8; i++)
                    a[i] = vdotq_s32(a[i], vld1q_s8(wr[i] + k), xv);
            }
            int o = rowStart + r;
            for (int i = 0; i < 8; i++)
                out[o + i] = (float)vaddvq_s32(a[i]) * (ws[o + i] * xs);
        }
    }
    for (; r + 4 <= count; r += 4) {
        const int8_t* w0 = w + (size_t)(rowStart + r + 0) * stride;
        const int8_t* w1 = w + (size_t)(rowStart + r + 1) * stride;
        const int8_t* w2 = w + (size_t)(rowStart + r + 2) * stride;
        const int8_t* w3 = w + (size_t)(rowStart + r + 3) * stride;
        int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0);
        int32x4_t a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
        int32x4_t b0 = vdupq_n_s32(0), b1 = vdupq_n_s32(0);
        int32x4_t b2 = vdupq_n_s32(0), b3 = vdupq_n_s32(0);
        for (int c = 0, k = 0; c < chunks; c++, k += 16) {
            int8x16_t xv = vld1q_s8(x + k);
            int8x16_t xl = xlo ? vld1q_s8(xlo + k) : xv;
            int8x16_t wv0 = vld1q_s8(w0 + k);
            int8x16_t wv1 = vld1q_s8(w1 + k);
            int8x16_t wv2 = vld1q_s8(w2 + k);
            int8x16_t wv3 = vld1q_s8(w3 + k);
            a0 = vdotq_s32(a0, wv0, xv); a1 = vdotq_s32(a1, wv1, xv);
            a2 = vdotq_s32(a2, wv2, xv); a3 = vdotq_s32(a3, wv3, xv);
            if (xlo) {
                b0 = vdotq_s32(b0, wv0, xl);
                b1 = vdotq_s32(b1, wv1, xl);
                b2 = vdotq_s32(b2, wv2, xl);
                b3 = vdotq_s32(b3, wv3, xl);
            }
        }
        int o = rowStart + r;
        if (xlo) {
            out[o + 0] = ((float)vaddvq_s32(a0) + (float)vaddvq_s32(b0) * (1.f / 128.f)) * (ws[o + 0] * xs);
            out[o + 1] = ((float)vaddvq_s32(a1) + (float)vaddvq_s32(b1) * (1.f / 128.f)) * (ws[o + 1] * xs);
            out[o + 2] = ((float)vaddvq_s32(a2) + (float)vaddvq_s32(b2) * (1.f / 128.f)) * (ws[o + 2] * xs);
            out[o + 3] = ((float)vaddvq_s32(a3) + (float)vaddvq_s32(b3) * (1.f / 128.f)) * (ws[o + 3] * xs);
        } else {
            out[o + 0] = (float)vaddvq_s32(a0) * (ws[o + 0] * xs);
            out[o + 1] = (float)vaddvq_s32(a1) * (ws[o + 1] * xs);
            out[o + 2] = (float)vaddvq_s32(a2) * (ws[o + 2] * xs);
            out[o + 3] = (float)vaddvq_s32(a3) * (ws[o + 3] * xs);
        }
    }
    for (; r < count; r++) {
        const int8_t* wr = w + (size_t)(rowStart + r) * stride;
        int32x4_t acc = vdupq_n_s32(0), accl = vdupq_n_s32(0);
        for (int c = 0, k = 0; c < chunks; c++, k += 16) {
            int8x16_t wv = vld1q_s8(wr + k);
            acc = vdotq_s32(acc, wv, vld1q_s8(x + k));
            if (xlo) accl = vdotq_s32(accl, wv, vld1q_s8(xlo + k));
        }
        int o = rowStart + r;
        if (xlo) out[o] = ((float)vaddvq_s32(acc) + (float)vaddvq_s32(accl) * (1.f / 128.f)) * (ws[o] * xs);
        else out[o] = (float)vaddvq_s32(acc) * (ws[o] * xs);
    }
}
#endif

static void qmv_rows(const int8_t* w, int rowStart, int count,
                     int stride, int cols, int nchunks,
                     const int8_t* x, const int8_t* xlo,
                     const float* ws, float xs, float* out, int stream) {
#if AURORA_NEON
    if (g_hasDotprod) {
        qmv_dotprod_rows(w, rowStart, count, stride, cols, nchunks, x, xlo, ws, xs, out, stream);
    } else {
        qmv_neon_rows(w, rowStart, count, stride, cols, nchunks, x, xlo, ws, xs, out, stream);
    }
#else
    qmv_scalar_rows(w, rowStart, count, stride, cols, nchunks, x, xlo, ws, xs, out, stream);
#endif
}

// ---------------------------------------------------------------------------
// Batched (multi-token) quantized matmul kernels for prompt prefill.
// Each weight row is loaded once and dotted against K activation vectors; the
// per-row/per-token arithmetic order matches the single-token kernels above.
// ---------------------------------------------------------------------------

#if AURORA_NEON
template<int K, bool LO>
__attribute__((target("+dotprod")))
static inline void dp_row_k(const int8_t* wr, int chunks,
                            const int8_t* xq, int xstride, const int8_t* xlo,
                            const float* xs, float wscale, float* out, int outStride, int row) {
    int32x4_t a[K];
    int32x4_t b[LO ? K : 1];
    for (int t = 0; t < K; t++) {
        a[t] = vdupq_n_s32(0);
        if constexpr (LO) b[t] = vdupq_n_s32(0);
    }
    for (int c = 0, k = 0; c < chunks; c++, k += 16) {
        int8x16_t wv = vld1q_s8(wr + k);
        for (int t = 0; t < K; t++) {
            a[t] = vdotq_s32(a[t], wv, vld1q_s8(xq + (size_t)t * xstride + k));
            if constexpr (LO) b[t] = vdotq_s32(b[t], wv, vld1q_s8(xlo + (size_t)t * xstride + k));
        }
    }
    for (int t = 0; t < K; t++) {
        float v = (float)vaddvq_s32(a[t]);
        if constexpr (LO) v += (float)vaddvq_s32(b[t]) * (1.f / 128.f);
        out[(size_t)t * outStride + row] = v * (wscale * xs[t]);
    }
}

template<bool LO>
__attribute__((target("+dotprod")))
static inline void dp_batch_row(const int8_t* wr, int chunks,
                                const int8_t* xq, int xstride, const int8_t* xlo,
                                const float* xs, float wscale, float* out, int outStride, int row, int K) {
    int t = 0;
    for (; t + 8 <= K; t += 8)
        dp_row_k<8, LO>(wr, chunks, xq + (size_t)t * xstride, xstride,
                        LO ? xlo + (size_t)t * xstride : nullptr, xs + t, wscale,
                        out + (size_t)t * outStride, outStride, row);
    if (t + 4 <= K) {
        dp_row_k<4, LO>(wr, chunks, xq + (size_t)t * xstride, xstride,
                        LO ? xlo + (size_t)t * xstride : nullptr, xs + t, wscale,
                        out + (size_t)t * outStride, outStride, row);
        t += 4;
    }
    for (; t < K; t++)
        dp_row_k<1, LO>(wr, chunks, xq + (size_t)t * xstride, xstride,
                        LO ? xlo + (size_t)t * xstride : nullptr, xs + t, wscale,
                        out + (size_t)t * outStride, outStride, row);
}

template<int K, bool LO>
static inline void neon_row_k(const int8_t* wr, int chunks,
                              const int8_t* xq, int xstride, const int8_t* xlo,
                              const float* xs, float wscale, float* out, int outStride, int row) {
    int32_t a[K];
    int32_t b[LO ? K : 1];
    for (int t = 0; t < K; t++) { a[t] = 0; if constexpr (LO) b[t] = 0; }
    for (int c = 0, k = 0; c < chunks; c++, k += 16) {
        int8x16_t wv = vld1q_s8(wr + k);
        for (int t = 0; t < K; t++) {
            a[t] += widenDot16(wv, vld1q_s8(xq + (size_t)t * xstride + k));
            if constexpr (LO) b[t] += widenDot16(wv, vld1q_s8(xlo + (size_t)t * xstride + k));
        }
    }
    for (int t = 0; t < K; t++) {
        float v = (float)a[t];
        if constexpr (LO) v += (float)b[t] * (1.f / 128.f);
        out[(size_t)t * outStride + row] = v * (wscale * xs[t]);
    }
}

template<bool LO>
static inline void neon_batch_row(const int8_t* wr, int chunks,
                                  const int8_t* xq, int xstride, const int8_t* xlo,
                                  const float* xs, float wscale, float* out, int outStride, int row, int K) {
    int t = 0;
    for (; t + 8 <= K; t += 8)
        neon_row_k<8, LO>(wr, chunks, xq + (size_t)t * xstride, xstride,
                          LO ? xlo + (size_t)t * xstride : nullptr, xs + t, wscale,
                          out + (size_t)t * outStride, outStride, row);
    if (t + 4 <= K) {
        neon_row_k<4, LO>(wr, chunks, xq + (size_t)t * xstride, xstride,
                          LO ? xlo + (size_t)t * xstride : nullptr, xs + t, wscale,
                          out + (size_t)t * outStride, outStride, row);
        t += 4;
    }
    for (; t < K; t++)
        neon_row_k<1, LO>(wr, chunks, xq + (size_t)t * xstride, xstride,
                          LO ? xlo + (size_t)t * xstride : nullptr, xs + t, wscale,
                          out + (size_t)t * outStride, outStride, row);
}
#endif

static void qmv_batch_rows(const int8_t* w, int rowStart, int count, int stride, int cols,
                           const int8_t* xq, const int8_t* xlo, int xstride, const float* xs,
                           const float* ws, float* out, int outStride, int K) {
    const int chunks = (cols + 15) / 16;
#if AURORA_NEON
    if (g_hasDotprod) {
        if (xlo) {
            for (int r = 0; r < count; r++) {
                int o = rowStart + r;
                dp_batch_row<true>(w + (size_t)o * stride, chunks, xq, xstride, xlo, xs, ws[o], out, outStride, o, K);
            }
        } else {
            for (int r = 0; r < count; r++) {
                int o = rowStart + r;
                dp_batch_row<false>(w + (size_t)o * stride, chunks, xq, xstride, nullptr, xs, ws[o], out, outStride, o, K);
            }
        }
    } else {
        if (xlo) {
            for (int r = 0; r < count; r++) {
                int o = rowStart + r;
                neon_batch_row<true>(w + (size_t)o * stride, chunks, xq, xstride, xlo, xs, ws[o], out, outStride, o, K);
            }
        } else {
            for (int r = 0; r < count; r++) {
                int o = rowStart + r;
                neon_batch_row<false>(w + (size_t)o * stride, chunks, xq, xstride, nullptr, xs, ws[o], out, outStride, o, K);
            }
        }
    }
#else
    (void)chunks;
    for (int r = 0; r < count; r++) {
        int o = rowStart + r;
        const int8_t* wr = w + (size_t)o * stride;
        float wscale = ws[o];
        for (int t = 0; t < K; t++) {
            const int8_t* xt = xq + (size_t)t * xstride;
            int32_t sum = 0, sumlo = 0;
            if (xlo) {
                const int8_t* xl = xlo + (size_t)t * xstride;
                for (int k = 0; k < cols; k++) {
                    int32_t wv = (int32_t)wr[k];
                    sum += wv * (int32_t)xt[k];
                    sumlo += wv * (int32_t)xl[k];
                }
                out[(size_t)t * outStride + o] = ((float)sum + (float)sumlo * (1.f / 128.f)) * (wscale * xs[t]);
            } else {
                for (int k = 0; k < cols; k++) sum += (int32_t)wr[k] * (int32_t)xt[k];
                out[(size_t)t * outStride + o] = (float)sum * (wscale * xs[t]);
            }
        }
    }
#endif
}

// Quantize a float vector to int8 with a symmetric per-vector scale.
static float quantizeVec(const float* x, int n, int8_t* q, int pad) {
    float amax = 0.f;
#if AURORA_NEON
    {
        float32x4_t m0 = vdupq_n_f32(0.f);
        int i = 0;
        for (; i + 4 <= n; i += 4) {
            float32x4_t v = vabsq_f32(vld1q_f32(x + i));
            m0 = vmaxq_f32(m0, v);
        }
        amax = vmaxvq_f32(m0);
        for (; i < n; i++) { float a = std::fabs(x[i]); if (a > amax) amax = a; }
    }
#else
    for (int i = 0; i < n; i++) { float a = std::fabs(x[i]); if (a > amax) amax = a; }
#endif
    float scale = amax > 0.f ? amax / 127.f : 1.f;
    float inv = 1.f / scale;
    int i = 0;
#if AURORA_NEON
    {
        float32x4_t vinv = vdupq_n_f32(inv);
        int32x4_t vmin = vdupq_n_s32(-127), vmax = vdupq_n_s32(127);
        for (; i + 16 <= n; i += 16) {
            int32x4_t q0 = vmaxq_s32(vmin, vminq_s32(vmax, vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + 0), vinv))));
            int32x4_t q1 = vmaxq_s32(vmin, vminq_s32(vmax, vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + 4), vinv))));
            int32x4_t q2 = vmaxq_s32(vmin, vminq_s32(vmax, vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + 8), vinv))));
            int32x4_t q3 = vmaxq_s32(vmin, vminq_s32(vmax, vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + 12), vinv))));
            int16x8_t s01 = vcombine_s16(vmovn_s32(q0), vmovn_s32(q1));
            int16x8_t s23 = vcombine_s16(vmovn_s32(q2), vmovn_s32(q3));
            vst1q_s8(q + i, vcombine_s8(vmovn_s16(s01), vmovn_s16(s23)));
        }
    }
#endif
    for (; i < n; i++) {
        int v = (int)std::nearbyint(x[i] * inv);
        if (v < -127) v = -127;
        if (v > 127) v = 127;
        q[i] = (int8_t)v;
    }
    for (; i < pad; i++) q[i] = 0;
    return scale;
}

#if AURORA_NEON
static inline void splitQuant4(float32x4_t v, float32x4_t vinv, float32x4_t vnegscale,
                               float32x4_t vlowinv, int32x4_t vmin, int32x4_t vmax,
                               int32x4_t& qh, int32x4_t& ql) {
    qh = vmaxq_s32(vmin, vminq_s32(vmax, vcvtnq_s32_f32(vmulq_f32(v, vinv))));
    float32x4_t fh = vcvtq_f32_s32(qh);
    float32x4_t res = vfmaq_f32(v, fh, vnegscale);
    ql = vmaxq_s32(vmin, vminq_s32(vmax, vcvtnq_s32_f32(vmulq_f32(res, vlowinv))));
}
#endif

// Quantize with a high int8 and a residual int8 part:
// x ~= scale * (qHi + qLo / 128), giving ~15 bits of activation precision.
static float quantizeVecSplit(const float* x, int n, int8_t* qhi, int8_t* qlo, int pad) {
    float amax = 0.f;
#if AURORA_NEON
    {
        float32x4_t m0 = vdupq_n_f32(0.f);
        int i = 0;
        for (; i + 4 <= n; i += 4) m0 = vmaxq_f32(m0, vabsq_f32(vld1q_f32(x + i)));
        amax = vmaxvq_f32(m0);
        for (; i < n; i++) { float a = std::fabs(x[i]); if (a > amax) amax = a; }
    }
#else
    for (int i = 0; i < n; i++) { float a = std::fabs(x[i]); if (a > amax) amax = a; }
#endif
    float scale = amax > 0.f ? amax / 127.f : 1.f;
    float inv = 1.f / scale;
    float lowInv = 128.f / scale;
    int i = 0;
#if AURORA_NEON
    {
        float32x4_t vinv = vdupq_n_f32(inv);
        float32x4_t vnegscale = vdupq_n_f32(-scale);
        float32x4_t vlowinv = vdupq_n_f32(lowInv);
        int32x4_t vmin = vdupq_n_s32(-127), vmax = vdupq_n_s32(127);
        for (; i + 16 <= n; i += 16) {
            int32x4_t h0, h1, h2, h3, l0, l1, l2, l3;
            splitQuant4(vld1q_f32(x + i + 0), vinv, vnegscale, vlowinv, vmin, vmax, h0, l0);
            splitQuant4(vld1q_f32(x + i + 4), vinv, vnegscale, vlowinv, vmin, vmax, h1, l1);
            splitQuant4(vld1q_f32(x + i + 8), vinv, vnegscale, vlowinv, vmin, vmax, h2, l2);
            splitQuant4(vld1q_f32(x + i + 12), vinv, vnegscale, vlowinv, vmin, vmax, h3, l3);
            int16x8_t hs01 = vcombine_s16(vmovn_s32(h0), vmovn_s32(h1));
            int16x8_t hs23 = vcombine_s16(vmovn_s32(h2), vmovn_s32(h3));
            vst1q_s8(qhi + i, vcombine_s8(vmovn_s16(hs01), vmovn_s16(hs23)));
            int16x8_t ls01 = vcombine_s16(vmovn_s32(l0), vmovn_s32(l1));
            int16x8_t ls23 = vcombine_s16(vmovn_s32(l2), vmovn_s32(l3));
            vst1q_s8(qlo + i, vcombine_s8(vmovn_s16(ls01), vmovn_s16(ls23)));
        }
    }
#endif
    for (; i < n; i++) {
        float v = x[i];
        int h = (int)std::nearbyint(v * inv);
        if (h < -127) h = -127;
        if (h > 127) h = 127;
        qhi[i] = (int8_t)h;
        float res = v - (float)h * scale;
        int l = (int)std::nearbyint(res * lowInv);
        if (l < -127) l = -127;
        if (l > 127) l = 127;
        qlo[i] = (int8_t)l;
    }
    for (; i < pad; i++) { qhi[i] = 0; qlo[i] = 0; }
    return scale;
}

// ---------------------------------------------------------------------------
// Engine implementation
// ---------------------------------------------------------------------------

struct QMat {
    int rows = 0, cols = 0, stride = 0, nchunks = 0;
    std::vector<int8_t> w;
    std::vector<float> s;
};

struct LayerW {
    const float *ln1 = nullptr, *ln2 = nullptr, *qn = nullptr, *kn = nullptr;
    const float *lam = nullptr, *vl = nullptr, *agw = nullptr, *rb = nullptr, *rbi = nullptr;
    QMat qkv;    // [896, D] = wq, wk, wv
    QMat wo;     // [D, HQ*HD]
    QMat router; // [E, D]
    QMat s13;    // [2*SH, D]
    QMat s2;     // [D, SH]
};

static constexpr int PER_LAYER =
    D + D + (HQ * HD) * D + HD * D + HD * D + D * (HQ * HD) +
    HQ * HD + HD + E * D + E + E + (2 * SH) * D + D * SH + 2 + 2 + HQ * GD;

static void quantizeMat(const float* src, int rows, int cols, QMat& m) {
    m.rows = rows;
    m.cols = cols;
    m.stride = (cols + 15) & ~15;
    m.nchunks = (cols + 15) / 16;
    m.w.assign((size_t)rows * m.stride, 0);
    m.s.resize(rows);
    for (int r = 0; r < rows; r++) {
        const float* row = src + (size_t)r * cols;
        float amax = 0.f;
        for (int c = 0; c < cols; c++) {
            float a = std::fabs(row[c]);
            if (a > amax) amax = a;
        }
        float scale = amax > 0.f ? amax / 127.f : 1.f;
        float inv = 1.f / scale;
        m.s[r] = scale;
        int8_t* dst = m.w.data() + (size_t)r * m.stride;
        for (int c = 0; c < cols; c++) {
            int v = (int)std::nearbyint(row[c] * inv);
            if (v < -127) v = -127;
            if (v > 127) v = 127;
            dst[c] = (int8_t)v;
        }
    }
}

struct Engine::Impl {
    static constexpr int MAXP_ = MAXP;
    static constexpr int EXP_BYTES = 1328 * D + 1328 * 4 + D * FFN + D * 4; // 388544

    std::vector<LayerW> lw;
    const float* finalNorm = nullptr;
    const float* tokEmb = nullptr;
    QMat lmHead;

    std::vector<int8_t> expVec; // host fallback storage
    const int8_t* expPtr = nullptr;
    size_t expBytes = 0;
#if !defined(_WIN32)
    int expFd = -1;
    void* expMap = nullptr;
    size_t expMapLen = 0;
#endif

    std::vector<float> cosT, sinT;
    std::vector<float> Kc, Vc; // [L, MAXP, HD]

    // Scratch buffers (allocated once in load()).
    std::vector<float> x, x0, a, hp, ma, xNext, qkv, attn, v1, rl;
    std::vector<float> s13out, e13a, e13b;
    std::vector<float> shAct, actA, actB;
    std::vector<float> shOut, e2a, e2b;
    std::vector<int8_t> qa, qattn, qm, qsh, qa2a, qa2b, qhp;
    std::vector<int8_t> qa_lo, qattn_lo, qm_lo, qsh_lo, qa2a_lo, qa2b_lo, qhp_lo;
    bool useSplit = true;
    int8_t* routerQScratch = nullptr;

    // Batch-prefill scratch (PBMAX tokens per chunk).
    static constexpr int PBMAX = 32;
    int prefillBatch = 16;
    std::vector<float> bx, bx0, ba, bqkv, battn, bxNext, bm, brl, bs13, be13a, be13b;
    std::vector<float> bv1, bshAct, bactA, bactB, bshOut, be2a, be2b;
    std::vector<int8_t> bqa, bqa_lo, bqattn, bqattn_lo, bqm, bqm_lo, bqsh, bqsh_lo;
    std::vector<int8_t> bqa2a, bqa2a_lo, bqa2b, bqa2b_lo;
    std::vector<float> bSa, bSattn, bSm, bSsh, bSa2a, bSa2b;
    std::vector<int> bE1, bE2;
    std::vector<float> bG1, bG2;
    std::vector<float> bScratch;

    std::vector<int> topIds;
    std::vector<float> topVals;
    std::vector<double> topProbs;
    std::vector<int> repCount;
    bool usePenalty = false;

    int pos = 0;
    uint32_t rng = 12345;
    std::atomic<bool> stopFlag{false};
    bool (*stopCb)(void*) = nullptr;
    void* stopCtx = nullptr;
    TokenCallback tokenCb = nullptr;
    void* tokenCtx = nullptr;
    float topPVal = 1.0f;
    float repeatPenalty = 1.0f;
    bool shouldStop() {
        if (stopFlag.load(std::memory_order_relaxed)) return true;
        return stopCb && stopCb(stopCtx);
    }
    ThreadPool pool;         // decode compute pool
    ThreadPool prefillPool;  // prefill compute pool
    int nthreads = 1;        // decode threads
    int prefillThreads = 1;  // prefill threads (short prompt)
    int longPrefillThreads = 4; // prefill threads when prompt > 128 tokens
    int prefillActive = 1;   // prefill threads for the current generate() call
    bool prof = false;
    uint64_t pt[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint64_t lastPrefillNs = 0, lastDecodeNs = 0;
    int lastPromptTokens = 0, lastGenTokens = 0;

    static uint64_t nowNs() {
        using namespace std::chrono;
        return (uint64_t)duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
    }

    ~Impl() {
        pool.stop();
        prefillPool.stop();
#if !defined(_WIN32)
        if (expMap && expMap != MAP_FAILED) munmap(expMap, expMapLen);
        if (expFd >= 0) close(expFd);
#endif
    }

    void reset() {
        pos = 0;
        std::fill(v1.begin(), v1.end(), 0.f);
        stopFlag.store(false, std::memory_order_relaxed);
    }

    bool mapExperts(const std::string& path, std::string& err) {
        const size_t expected = (size_t)L * E * EXP_BYTES;
        // Keep all expert weights in anonymous RAM, so decode never waits on the
        // storage or on file-backed page faults.
#if !defined(_WIN32)
        int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) { err = "cannot open experts"; return false; }
        struct stat st;
        if (fstat(fd, &st) != 0 || (size_t)st.st_size < expected) {
            close(fd); err = "bad experts file"; return false;
        }
        expVec.resize(expected);
        size_t got = 0;
        while (got < expected) {
            ssize_t r = read(fd, expVec.data() + got, expected - got);
            if (r <= 0) { close(fd); err = "cannot read experts"; return false; }
            got += (size_t)r;
        }
        close(fd);
#else
        std::ifstream fe(path, std::ios::binary);
        if (!fe) { err = "cannot open experts"; return false; }
        expVec.resize(expected);
        fe.read((char*)expVec.data(), (std::streamsize)expected);
        if (!fe) { err = "cannot read experts"; return false; }
#endif
        expPtr = expVec.data();
        expBytes = expected;
        return true;
    }

    Engine* owner = nullptr;
    bool build(const std::string& densePath, const std::string& expPath, const std::string& auxPath) {
        // dense
        std::ifstream f(densePath, std::ios::binary);
        if (!f) { owner->err = "cannot open dense"; return false; }
        f.seekg(0, std::ios::end);
        std::streamoff sz = f.tellg();
        f.seekg(0);
        const size_t needFloats = (size_t)VOC * D + (size_t)L * PER_LAYER + D;
        if (sz < (std::streamoff)(needFloats * sizeof(float))) { owner->err = "bad dense file"; return false; }
        std::vector<float> denseTmp((size_t)sz / sizeof(float));
        f.read((char*)denseTmp.data(), sz);
        if (!f) { owner->err = "cannot read dense"; return false; }
        f.close();

        // aux (kept for compatibility; router tables live in dense too)
        {
            std::ifstream fa(auxPath, std::ios::binary);
            if (!fa) { owner->err = "cannot open aux"; return false; }
            fa.seekg(0, std::ios::end);
            std::streamoff asz = fa.tellg();
            fa.seekg(0);
            owner->aux.resize((size_t)asz / sizeof(float));
            fa.read((char*)owner->aux.data(), asz);
            if (!fa) { owner->err = "cannot read aux"; return false; }
            fa.close();
        }

        std::string err;
        if (!mapExperts(expPath, err)) { owner->err = err; return false; }

        // rope tables
        cosT.resize((size_t)MAXP * 32);
        sinT.resize((size_t)MAXP * 32);
        for (int p = 0; p < MAXP; p++) {
            for (int j = 0; j < 32; j++) {
                double inv = 1.0 / std::pow(10000.0, (2.0 * j) / HD);
                double ang = p * inv;
                cosT[p * 32 + j] = (float)std::cos(ang);
                sinT[p * 32 + j] = (float)std::sin(ang);
            }
        }

        // KV cache
        Kc.assign((size_t)L * MAXP * HD, 0.f);
        Vc.assign((size_t)L * MAXP * HD, 0.f);

        // dense pointers + quantized projections
        const float* base = denseTmp.data();
        tokEmb = base;
        finalNorm = base + (size_t)VOC * D + (size_t)L * PER_LAYER;
        lw.resize(L);
        for (int l = 0; l < L; l++) {
            const float* off = base + (size_t)VOC * D + (size_t)l * PER_LAYER;
            LayerW& o = lw[l];
            o.ln1 = off; off += D;
            o.ln2 = off; off += D;
            const float* wq = off; off += (HQ * HD) * D;
            const float* wk = off; off += HD * D;
            const float* wv = off; off += HD * D;
            const float* wo = off; off += D * (HQ * HD);
            o.qn = off; off += HQ * HD;
            o.kn = off; off += HD;
            const float* rw = off; off += E * D;
            o.rb = off; off += E;
            o.rbi = off; off += E;
            const float* s13 = off; off += (2 * SH) * D;
            const float* s2 = off; off += D * SH;
            o.lam = off; off += 2;
            o.vl = off; off += 2;
            o.agw = off; off += HQ * GD;
            // wq, wk, wv are contiguous: 896 rows of length D
            quantizeMat(wq, (HQ * HD) + HD + HD, D, o.qkv);
            quantizeMat(wo, D, HQ * HD, o.wo);
            quantizeMat(rw, E, D, o.router);
            quantizeMat(s13, 2 * SH, D, o.s13);
            quantizeMat(s2, D, SH, o.s2);
        }
        quantizeMat(tokEmb, VOC, D, lmHead);

        // scratch
        x.assign(D, 0.f); x0.assign(D, 0.f); a.assign(D, 0.f);
        hp.assign(D, 0.f); ma.assign(D, 0.f); xNext.assign(D, 0.f);
        qkv.assign((HQ * HD) + HD + HD, 0.f);
        attn.assign(HQ * HD, 0.f);
        v1.assign(HD, 0.f);
        rl.assign(E, 0.f);
        s13out.assign(2 * SH, 0.f);
        e13a.assign(2 * FFN, 0.f);
        e13b.assign(2 * FFN, 0.f);
        shAct.assign(SH, 0.f);
        actA.assign(FFN, 0.f);
        actB.assign(FFN, 0.f);
        shOut.assign(D, 0.f);
        e2a.assign(D, 0.f);
        e2b.assign(D, 0.f);
        qa.assign(1024, 0);       // D or up to HQ*HD (768)
        qattn.assign(HQ * HD, 0); // 768
        qm.assign(D, 0);
        qsh.assign(SH, 0);
        qa2a.assign((FFN + 15) & ~15, 0);
        qa2b.assign((FFN + 15) & ~15, 0);
        qhp.assign(D, 0);
        qa_lo.assign(1024, 0);
        qattn_lo.assign(HQ * HD, 0);
        qm_lo.assign(D, 0);
        qsh_lo.assign(SH, 0);
        qa2a_lo.assign((FFN + 15) & ~15, 0);
        qa2b_lo.assign((FFN + 15) & ~15, 0);
        qhp_lo.assign(D, 0);
        // batch prefill scratch
        const int B = PBMAX;
        const int QKV = (HQ * HD) + 2 * HD;
        const int FFNP = (FFN + 15) & ~15;
        bx.assign((size_t)B * D, 0.f); bx0.assign((size_t)B * D, 0.f); ba.assign((size_t)B * D, 0.f);
        bqkv.assign((size_t)B * QKV, 0.f); battn.assign((size_t)B * HQ * HD, 0.f);
        bxNext.assign((size_t)B * D, 0.f); bm.assign((size_t)B * D, 0.f);
        brl.assign((size_t)B * E, 0.f); bs13.assign((size_t)B * 2 * SH, 0.f);
        be13a.assign((size_t)B * 2 * FFN, 0.f); be13b.assign((size_t)B * 2 * FFN, 0.f);
        bv1.assign((size_t)B * HD, 0.f);
        bshAct.assign((size_t)B * SH, 0.f); bactA.assign((size_t)B * FFN, 0.f); bactB.assign((size_t)B * FFN, 0.f);
        bshOut.assign((size_t)B * D, 0.f); be2a.assign((size_t)B * D, 0.f); be2b.assign((size_t)B * D, 0.f);
        bqa.assign((size_t)B * D, 0); bqa_lo.assign((size_t)B * D, 0);
        bqattn.assign((size_t)B * HQ * HD, 0); bqattn_lo.assign((size_t)B * HQ * HD, 0);
        bqm.assign((size_t)B * D, 0); bqm_lo.assign((size_t)B * D, 0);
        bqsh.assign((size_t)B * SH, 0); bqsh_lo.assign((size_t)B * SH, 0);
        bqa2a.assign((size_t)B * FFNP, 0); bqa2a_lo.assign((size_t)B * FFNP, 0);
        bqa2b.assign((size_t)B * FFNP, 0); bqa2b_lo.assign((size_t)B * FFNP, 0);
        bSa.assign(B, 0.f); bSattn.assign(B, 0.f); bSm.assign(B, 0.f); bSsh.assign(B, 0.f);
        bSa2a.assign(B, 0.f); bSa2b.assign(B, 0.f);
        bE1.assign(B, 0); bE2.assign(B, 0); bG1.assign(B, 0.f); bG2.assign(B, 0.f);
        bScratch.assign((size_t)B * HQ * MAXP, 0.f);
        repCount.assign(VOC, 0);
        {
            const char* e = std::getenv("AURORA_SPLIT");
            useSplit = !(e && e[0] == '0');
        }
        prefillBatch = envInt("AURORA_PREFILL_B", PBMAX);
        if (prefillBatch < 1) prefillBatch = 1;
        if (prefillBatch > PBMAX) prefillBatch = PBMAX;
        {
            const char* e = std::getenv("AURORA_PREFILL");
            if (e && e[0] == '0') prefillBatch = 1;
        }
        {
            const char* pe = std::getenv("AURORA_PROFILE");
            prof = pe && pe[0] == '1';
        }

        owner->logits.assign(VOC, 0.f);

        reset();

        // Demo config: the file passed is the full dense float32 blob. Keep a copy
        // for compatibility (the hot path only touches tokEmb/norms from it).
        owner->dense.swap(denseTmp);

        // Defaults: 1 thread for decode and short prefill, 4 threads for prefill over 128 tokens.
        unsigned hc = std::thread::hardware_concurrency();
        if (hc == 0) hc = 1;
        int nt = envInt("AURORA_THREADS", 4);
        if (nt < 1) nt = 1;
        int ntp = envInt("AURORA_PREFILL_THREADS", 4);
        if (ntp < 1) ntp = 1;
        int ntpl = envInt("AURORA_PREFILL_LONG_THREADS", 4);
        if (ntpl < 1) ntpl = 1;
        nthreads = nt;
        prefillThreads = ntp;
        longPrefillThreads = ntpl;
        prefillActive = ntp;
        pool.init(nt);
        prefillPool.init(ntp);
        return true;
    }

    // ---- multi-segment row-parallel matvec ----
    struct Seg {
        const int8_t* w;
        int stride;
        int cols;
        int nchunks;
        const float* ws;
        const int8_t* xq;
        const int8_t* xlo;
        float xs;
        float* out;
        int rows;
        int stream;
    };
    struct MatVecJob {
        Seg seg[6];
        int nseg = 0;
        int prefix[7];
        int total = 0;
        int chunk = 8;
        std::atomic<int> next{0};
        void add(const QMat& m, const int8_t* xq, const int8_t* xlo, float xs, float* out) {
            Seg& s = seg[nseg];
            s.w = m.w.data();
            s.stride = m.stride;
            s.cols = m.cols;
            s.nchunks = m.nchunks;
            s.ws = m.s.data();
            s.xq = xq;
            s.xlo = xlo;
            s.xs = xs;
            s.out = out;
            s.rows = m.rows;
            s.stream = 0;
            prefix[nseg] = total;
            total += m.rows;
            nseg++;
            prefix[nseg] = total;
        }
        void addRaw(const int8_t* w, int stride, int cols, int nchunks,
                    const float* ws, const int8_t* xq, const int8_t* xlo,
                    float xs, float* out, int rows, int stream = 0) {
            Seg& s = seg[nseg];
            s.w = w; s.stride = stride; s.cols = cols; s.nchunks = nchunks;
            s.ws = ws; s.xq = xq; s.xlo = xlo; s.xs = xs; s.out = out; s.rows = rows; s.stream = stream;
            prefix[nseg] = total;
            total += rows;
            nseg++;
            prefix[nseg] = total;
        }
    };

    static void matvecJobFn(void* vp) {
        MatVecJob* j = (MatVecJob*)vp;
        for (;;) {
            int start = j->next.fetch_add(j->chunk, std::memory_order_relaxed);
            if (start >= j->total) break;
            int end = start + j->chunk;
            if (end > j->total) end = j->total;
            for (int s = 0; s < j->nseg && start < end; s++) {
                int ps = j->prefix[s], pe = j->prefix[s + 1];
                if (end <= ps || start >= pe) continue;
                int a = start > ps ? start : ps;
                int b = end < pe ? end : pe;
                const Seg& g = j->seg[s];
                qmv_rows(g.w, a - ps, b - a, g.stride, g.cols, g.nchunks,
                         g.xq, g.xlo, g.ws, g.xs, g.out, g.stream);
            }
        }
    }

    void runMatVec(MatVecJob& job) {
        job.next.store(0, std::memory_order_relaxed);
        job.chunk = job.total >= 8192 ? 64 : (job.total >= 2048 ? 32 : (job.total >= 256 ? 16 : 8));
        if (nthreads <= 1 || job.total < 128) {
            for (int s = 0; s < job.nseg; s++) {
                const Seg& g = job.seg[s];
                qmv_rows(g.w, 0, g.rows, g.stride, g.cols, g.nchunks,
                         g.xq, g.xlo, g.ws, g.xs, g.out, g.stream);
            }
            return;
        }
        pool.run(&Engine::Impl::matvecJobFn, &job);
    }

    // ---- batched prompt prefill job (rows of one or more matrices x K token batch) ----
    struct BatchSeg {
        const int8_t* w;
        int stride, cols, chunks;
        const float* ws;
        const int8_t* xq;
        const int8_t* xlo;
        int xstride;
        const float* xs;
        float* out;
        int outStride;
        int rows;
        int K;
    };
    struct BatchJob {
        BatchSeg seg[80];
        int nseg = 0;
        int prefix[81];
        int total = 0;
        int chunk = 4;
        std::atomic<int> next{0};
        void begin() { nseg = 0; total = 0; }
        void add(const QMat& m, const int8_t* xq, const int8_t* xlo, int xstride, const float* xs,
                 float* out, int outStride, int K) {
            addRaw(m.w.data(), m.stride, m.cols, m.nchunks, m.s.data(), xq, xlo, xstride, xs, out, outStride, m.rows, K);
        }
        void addRaw(const int8_t* w, int stride, int cols, int nchunks, const float* ws,
                    const int8_t* xq, const int8_t* xlo, int xstride, const float* xs,
                    float* out, int outStride, int rows, int K) {
            BatchSeg& s = seg[nseg];
            s.w = w; s.stride = stride; s.cols = cols; s.chunks = nchunks; s.ws = ws;
            s.xq = xq; s.xlo = xlo; s.xstride = xstride; s.xs = xs;
            s.out = out; s.outStride = outStride; s.rows = rows; s.K = K;
            prefix[nseg] = total;
            total += rows;
            nseg++;
            prefix[nseg] = total;
        }
    };
    static void batchMatMulJobFn(void* vp) {
        BatchJob* j = (BatchJob*)vp;
        for (;;) {
            int start = j->next.fetch_add(j->chunk, std::memory_order_relaxed);
            if (start >= j->total) break;
            int end = start + j->chunk;
            if (end > j->total) end = j->total;
            for (int s = 0; s < j->nseg && start < end; s++) {
                int ps = j->prefix[s], pe = j->prefix[s + 1];
                if (end <= ps || start >= pe) continue;
                int a = start > ps ? start : ps;
                int b = end < pe ? end : pe;
                const BatchSeg& g = j->seg[s];
                qmv_batch_rows(g.w, a - ps, b - a, g.stride, g.cols, g.xq, g.xlo, g.xstride,
                               g.xs, g.ws, g.out, g.outStride, g.K);
            }
        }
    }
    void runBatch(BatchJob& job) {
        job.next.store(0, std::memory_order_relaxed);
        job.chunk = job.total >= 4096 ? 32 : (job.total >= 512 ? 16 : 4);
        if (prefillActive <= 1 || job.total < 128) {
            for (int s = 0; s < job.nseg; s++) {
                const BatchSeg& g = job.seg[s];
                qmv_batch_rows(g.w, 0, g.rows, g.stride, g.cols, g.xq, g.xlo, g.xstride,
                               g.xs, g.ws, g.out, g.outStride, g.K);
            }
            return;
        }
        prefillPool.run(&Engine::Impl::batchMatMulJobFn, &job);
    }

    // ---- math helpers (NEON-accelerated, scalar fallback) ----
    static void rmsnorm(const float* in, const float* w, float* out, int n) {
#if AURORA_NEON
        float32x4_t s0 = vdupq_n_f32(0.f), s1 = vdupq_n_f32(0.f);
        float32x4_t s2 = vdupq_n_f32(0.f), s3 = vdupq_n_f32(0.f);
        int i = 0;
        for (; i + 16 <= n; i += 16) {
            float32x4_t v0 = vld1q_f32(in + i);
            float32x4_t v1 = vld1q_f32(in + i + 4);
            float32x4_t v2 = vld1q_f32(in + i + 8);
            float32x4_t v3 = vld1q_f32(in + i + 12);
            s0 = vfmaq_f32(s0, v0, v0);
            s1 = vfmaq_f32(s1, v1, v1);
            s2 = vfmaq_f32(s2, v2, v2);
            s3 = vfmaq_f32(s3, v3, v3);
        }
        float sum = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
        for (; i < n; i++) sum += in[i] * in[i];
        float inv = 1.f / std::sqrt(sum / (float)n + 1e-6f);
        float32x4_t vinv = vdupq_n_f32(inv);
        i = 0;
        for (; i + 4 <= n; i += 4) {
            float32x4_t v = vld1q_f32(in + i);
            float32x4_t wv = vld1q_f32(w + i);
            vst1q_f32(out + i, vmulq_f32(vmulq_f32(v, vinv), wv));
        }
        for (; i < n; i++) out[i] = in[i] * inv * w[i];
#else
        double s = 0;
        for (int i = 0; i < n; i++) s += (double)in[i] * in[i];
        float inv = 1.f / std::sqrt((float)(s / n) + 1e-6f);
        for (int i = 0; i < n; i++) out[i] = in[i] * inv * w[i];
#endif
    }

    static void siluMul(const float* g, const float* u, float* out, int n) {
#if AURORA_NEON
        int i = 0;
        for (; i + 4 <= n; i += 4) {
            float32x4_t gv = vld1q_f32(g + i);
            float32x4_t uv = vld1q_f32(u + i);
            vst1q_f32(out + i, vmulq_f32(fastSilu4(gv), uv));
        }
        for (; i < n; i++) out[i] = fastSiluScalar(g[i]) * u[i];
#else
        for (int i = 0; i < n; i++) out[i] = fastSiluScalar(g[i]) * u[i];
#endif
    }

    static void softcapVector(float* v, int n) {
#if AURORA_NEON
        int i = 0;
        float32x4_t c30 = vdupq_n_f32(30.f), inv30 = vdupq_n_f32(1.f / 30.f);
        for (; i + 4 <= n; i += 4) {
            float32x4_t x = vmulq_f32(vld1q_f32(v + i), inv30);
            vst1q_f32(v + i, vmulq_f32(c30, fastTanh4(x)));
        }
        for (; i < n; i++) v[i] = 30.f * fastTanhScalar(v[i] / 30.f);
#else
        for (int i = 0; i < n; i++) v[i] = 30.f * fastTanhScalar(v[i] / 30.f);
#endif
    }

    // ---- attention for one head ----
    static void attnHead(const Impl* im, int l, int h, int p,
                         const float* q, float* out, float* sc) {
        const float* Kbase = im->Kc.data() + (size_t)l * MAXP * HD;
        const float* Vbase = im->Vc.data() + (size_t)l * MAXP * HD;
        const float* qh = q + h * HD;
        const float scale = 0.125f; // 1/sqrt(64)
        float mx = -1e30f;
        int i = 0;
#if AURORA_NEON
        float32x4_t q0 = vld1q_f32(qh + 0), q1 = vld1q_f32(qh + 4);
        float32x4_t q2 = vld1q_f32(qh + 8), q3 = vld1q_f32(qh + 12);
        float32x4_t q4 = vld1q_f32(qh + 16), q5 = vld1q_f32(qh + 20);
        float32x4_t q6 = vld1q_f32(qh + 24), q7 = vld1q_f32(qh + 28);
        float32x4_t q8 = vld1q_f32(qh + 32), q9 = vld1q_f32(qh + 36);
        float32x4_t q10 = vld1q_f32(qh + 40), q11 = vld1q_f32(qh + 44);
        float32x4_t q12 = vld1q_f32(qh + 48), q13 = vld1q_f32(qh + 52);
        float32x4_t q14 = vld1q_f32(qh + 56), q15 = vld1q_f32(qh + 60);
        float32x4_t vscale = vdupq_n_f32(scale);
        for (int s = 0; s <= p; s++) {
            const float* ks = Kbase + (size_t)s * HD;
            float32x4_t a0 = vmulq_f32(q0, vld1q_f32(ks + 0));
            float32x4_t a1 = vmulq_f32(q1, vld1q_f32(ks + 4));
            float32x4_t a2 = vmulq_f32(q2, vld1q_f32(ks + 8));
            float32x4_t a3 = vmulq_f32(q3, vld1q_f32(ks + 12));
            a0 = vfmaq_f32(a0, q4, vld1q_f32(ks + 16));
            a1 = vfmaq_f32(a1, q5, vld1q_f32(ks + 20));
            a2 = vfmaq_f32(a2, q6, vld1q_f32(ks + 24));
            a3 = vfmaq_f32(a3, q7, vld1q_f32(ks + 28));
            a0 = vfmaq_f32(a0, q8, vld1q_f32(ks + 32));
            a1 = vfmaq_f32(a1, q9, vld1q_f32(ks + 36));
            a2 = vfmaq_f32(a2, q10, vld1q_f32(ks + 40));
            a3 = vfmaq_f32(a3, q11, vld1q_f32(ks + 44));
            a0 = vfmaq_f32(a0, q12, vld1q_f32(ks + 48));
            a1 = vfmaq_f32(a1, q13, vld1q_f32(ks + 52));
            a2 = vfmaq_f32(a2, q14, vld1q_f32(ks + 56));
            a3 = vfmaq_f32(a3, q15, vld1q_f32(ks + 60));
            float dot = vaddvq_f32(vmulq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)), vscale));
            sc[s] = dot;
            if (dot > mx) mx = dot;
        }
#else
        for (int s = 0; s <= p; s++) {
            const float* ks = Kbase + (size_t)s * HD;
            float dot = 0.f;
            for (int d = 0; d < HD; d++) dot += qh[d] * ks[d];
            dot *= scale;
            sc[s] = dot;
            if (dot > mx) mx = dot;
        }
#endif
        // softmax
        float sum = 0.f;
        i = 0;
#if AURORA_NEON
        float32x4_t vmx = vdupq_n_f32(mx);
        float32x4_t vsum = vdupq_n_f32(0.f);
        for (; i + 4 <= p + 1; i += 4) {
            float32x4_t ex = fastExp4(vsubq_f32(vld1q_f32(sc + i), vmx));
            vst1q_f32(sc + i, ex);
            vsum = vaddq_f32(vsum, ex);
        }
        sum = vaddvq_f32(vsum);
#endif
        for (; i <= p; i++) {
            float e = fastExpScalar(sc[i] - mx);
            sc[i] = e;
            sum += e;
        }
        float invsum = 1.f / sum;
        // weighted V sum (softmax weights are scaled here, so no extra pass over sc)
        float* oh = out + h * HD;
#if AURORA_NEON
        float32x4_t o0 = vdupq_n_f32(0.f), o1 = vdupq_n_f32(0.f), o2 = vdupq_n_f32(0.f), o3 = vdupq_n_f32(0.f);
        float32x4_t o4 = vdupq_n_f32(0.f), o5 = vdupq_n_f32(0.f), o6 = vdupq_n_f32(0.f), o7 = vdupq_n_f32(0.f);
        float32x4_t o8 = vdupq_n_f32(0.f), o9 = vdupq_n_f32(0.f), o10 = vdupq_n_f32(0.f), o11 = vdupq_n_f32(0.f);
        float32x4_t o12 = vdupq_n_f32(0.f), o13 = vdupq_n_f32(0.f), o14 = vdupq_n_f32(0.f), o15 = vdupq_n_f32(0.f);
        for (int s = 0; s <= p; s++) {
            const float* vs = Vbase + (size_t)s * HD;
            float32x4_t wv = vdupq_n_f32(sc[s] * invsum);
            o0 = vfmaq_f32(o0, vld1q_f32(vs + 0), wv);
            o1 = vfmaq_f32(o1, vld1q_f32(vs + 4), wv);
            o2 = vfmaq_f32(o2, vld1q_f32(vs + 8), wv);
            o3 = vfmaq_f32(o3, vld1q_f32(vs + 12), wv);
            o4 = vfmaq_f32(o4, vld1q_f32(vs + 16), wv);
            o5 = vfmaq_f32(o5, vld1q_f32(vs + 20), wv);
            o6 = vfmaq_f32(o6, vld1q_f32(vs + 24), wv);
            o7 = vfmaq_f32(o7, vld1q_f32(vs + 28), wv);
            o8 = vfmaq_f32(o8, vld1q_f32(vs + 32), wv);
            o9 = vfmaq_f32(o9, vld1q_f32(vs + 36), wv);
            o10 = vfmaq_f32(o10, vld1q_f32(vs + 40), wv);
            o11 = vfmaq_f32(o11, vld1q_f32(vs + 44), wv);
            o12 = vfmaq_f32(o12, vld1q_f32(vs + 48), wv);
            o13 = vfmaq_f32(o13, vld1q_f32(vs + 52), wv);
            o14 = vfmaq_f32(o14, vld1q_f32(vs + 56), wv);
            o15 = vfmaq_f32(o15, vld1q_f32(vs + 60), wv);
        }
        vst1q_f32(oh + 0, o0); vst1q_f32(oh + 4, o1); vst1q_f32(oh + 8, o2); vst1q_f32(oh + 12, o3);
        vst1q_f32(oh + 16, o4); vst1q_f32(oh + 20, o5); vst1q_f32(oh + 24, o6); vst1q_f32(oh + 28, o7);
        vst1q_f32(oh + 32, o8); vst1q_f32(oh + 36, o9); vst1q_f32(oh + 40, o10); vst1q_f32(oh + 44, o11);
        vst1q_f32(oh + 48, o12); vst1q_f32(oh + 52, o13); vst1q_f32(oh + 56, o14); vst1q_f32(oh + 60, o15);
#else
        for (int d = 0; d < HD; d++) oh[d] = 0.f;
        for (int s = 0; s <= p; s++) {
            const float* vs = Vbase + (size_t)s * HD;
            float wgt = sc[s] * invsum;
            for (int d = 0; d < HD; d++) oh[d] += wgt * vs[d];
        }
#endif
    }

    struct AttnJob {
        const Impl* im;
        int l, h, p;
        const float* q;
        float* out;
        std::atomic<int> next{0};
    };
    static void attnJobFn(void* vp) {
        AttnJob* j = (AttnJob*)vp;
        alignas(64) float sc[MAXP];
        for (;;) {
            int h = j->next.fetch_add(1, std::memory_order_relaxed);
            if (h >= HQ) break;
            attnHead(j->im, j->l, h, j->p, j->q, j->out, sc);
        }
    }

    void qkNorm(float* v, const float* w, int heads) {
        for (int hh = 0; hh < heads; hh++) {
            float* p = v + hh * HD;
            const float* ww = w + hh * HD;
            float s = 0.f;
#if AURORA_NEON
            float32x4_t s0 = vdupq_n_f32(0.f), s1 = vdupq_n_f32(0.f);
            float32x4_t s2 = vdupq_n_f32(0.f), s3 = vdupq_n_f32(0.f);
            for (int i = 0; i < HD; i += 16) {
                float32x4_t v0 = vld1q_f32(p + i);
                float32x4_t v1 = vld1q_f32(p + i + 4);
                float32x4_t v2 = vld1q_f32(p + i + 8);
                float32x4_t v3 = vld1q_f32(p + i + 12);
                s0 = vfmaq_f32(s0, v0, v0);
                s1 = vfmaq_f32(s1, v1, v1);
                s2 = vfmaq_f32(s2, v2, v2);
                s3 = vfmaq_f32(s3, v3, v3);
            }
            s = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
#else
            for (int i = 0; i < HD; i++) s += p[i] * p[i];
#endif
            float inv = 1.f / std::sqrt(s / HD + 1e-6f);
#if AURORA_NEON
            float32x4_t vinv = vdupq_n_f32(inv);
            for (int i = 0; i < HD; i += 4) {
                float32x4_t pv = vld1q_f32(p + i);
                float32x4_t wv = vld1q_f32(ww + i);
                vst1q_f32(p + i, vmulq_f32(vmulq_f32(pv, vinv), wv));
            }
#else
            for (int i = 0; i < HD; i++) p[i] = p[i] * inv * ww[i];
#endif
        }
    }

    static void rope1(float* v, const float* cosv, const float* sinv) {
#if AURORA_NEON
        for (int i = 0; i < 32; i += 4) {
            float32x4_t a = vld1q_f32(v + i);
            float32x4_t b = vld1q_f32(v + 32 + i);
            float32x4_t c = vld1q_f32(cosv + i);
            float32x4_t s = vld1q_f32(sinv + i);
            vst1q_f32(v + i, vsubq_f32(vmulq_f32(a, c), vmulq_f32(b, s)));
            vst1q_f32(v + 32 + i, vfmaq_f32(vmulq_f32(b, c), a, s));
        }
#else
        float a[32], b[32];
        for (int i = 0; i < 32; i++) { a[i] = v[i]; b[i] = v[32 + i]; }
        for (int i = 0; i < 32; i++) {
            v[i] = a[i] * cosv[i] - b[i] * sinv[i];
            v[32 + i] = b[i] * cosv[i] + a[i] * sinv[i];
        }
#endif
    }

    struct AttnBatchJob {
        const Impl* im;
        int l, p0, B, qkvStride, outStride;
        const float* qkv;
        float* out;
        float* sc;
        std::atomic<int> next{0};
    };
    static void attnBatchJobFn(void* vp) {
        AttnBatchJob* j = (AttnBatchJob*)vp;
        const int total = j->B * HQ;
        for (;;) {
            int idx = j->next.fetch_add(1, std::memory_order_relaxed);
            if (idx >= total) break;
            int t = idx / HQ, h = idx - t * HQ;
            attnHead(j->im, j->l, h, j->p0 + t,
                     j->qkv + (size_t)t * j->qkvStride,
                     j->out + (size_t)t * j->outStride,
                     j->sc + (size_t)idx * MAXP);
        }
    }

    // Batched prompt prefill: process B (<= PBMAX) tokens at consecutive positions.
    // Only the last token of the final chunk computes the LM head.
    void prefillChunk(const int* ids, int B, bool needLogits) {
        const int p0 = pos;
        const int QKV = (HQ * HD) + 2 * HD;
        const int FFNP = (FFN + 15) & ~15;
        const size_t layerExpertStride = (size_t)E * EXP_BYTES;
        for (int t = 0; t < B; t++) {
            const float* emb = tokEmb + (size_t)ids[t] * D;
            std::memcpy(bx.data() + (size_t)t * D, emb, D * sizeof(float));
            std::memcpy(bx0.data() + (size_t)t * D, emb, D * sizeof(float));
        }
        BatchJob job;
        const int8_t* loA = useSplit ? bqa_lo.data() : nullptr;
        const int8_t* loAttn = useSplit ? bqattn_lo.data() : nullptr;
        const int8_t* loM = useSplit ? bqm_lo.data() : nullptr;
        const int8_t* loSh = useSplit ? bqsh_lo.data() : nullptr;
        for (int l = 0; l < L; l++) {
            const LayerW& w = lw[l];
            // x = lam0*x + lam1*x0; a = rmsnorm(x, ln1); quantize a
            for (int t = 0; t < B; t++) {
                float* xt = bx.data() + (size_t)t * D;
                const float* x0t = bx0.data() + (size_t)t * D;
                const float l0 = w.lam[0], l1 = w.lam[1];
#if AURORA_NEON
                for (int i = 0; i < D; i += 4) {
                    float32x4_t xv = vld1q_f32(xt + i);
                    float32x4_t x0v = vld1q_f32(x0t + i);
                    vst1q_f32(xt + i, vfmaq_n_f32(vmulq_n_f32(xv, l0), x0v, l1));
                }
#else
                for (int i = 0; i < D; i++) xt[i] = l0 * xt[i] + l1 * x0t[i];
#endif
                float* at = ba.data() + (size_t)t * D;
                rmsnorm(xt, w.ln1, at, D);
                int8_t* qh = bqa.data() + (size_t)t * D;
                if (useSplit) bSa[t] = quantizeVecSplit(at, D, qh, bqa_lo.data() + (size_t)t * D, D);
                else bSa[t] = quantizeVec(at, D, qh, D);
            }
            // q,k,v = qkv * a
            job.begin();
            job.add(w.qkv, bqa.data(), loA, D, bSa.data(), bqkv.data(), QKV, B);
            runBatch(job);
            // v mixing, qk norm, rope, KV cache write
            for (int t = 0; t < B; t++) {
                float* qkvt = bqkv.data() + (size_t)t * QKV;
                float* qptr = qkvt;
                float* kptr = qkvt + HQ * HD;
                float* vptr = kptr + HD;
                float* v1t = bv1.data() + (size_t)t * HD;
                if (l == 0) {
                    std::memcpy(v1t, vptr, HD * sizeof(float));
                } else {
                    const float cv0 = w.vl[0], cv1 = w.vl[1];
#if AURORA_NEON
                    for (int i = 0; i < HD; i += 4) {
                        float32x4_t vv = vld1q_f32(vptr + i);
                        float32x4_t v1v = vld1q_f32(v1t + i);
                        vst1q_f32(vptr + i, vfmaq_n_f32(vmulq_n_f32(vv, cv0), v1v, cv1));
                    }
#else
                    for (int d = 0; d < HD; d++) vptr[d] = cv0 * vptr[d] + cv1 * v1t[d];
#endif
                }
                qkNorm(qptr, w.qn, HQ);
                qkNorm(kptr, w.kn, 1);
                const int p = p0 + t;
                const float* cosv = cosT.data() + (size_t)p * 32;
                const float* sinv = sinT.data() + (size_t)p * 32;
                for (int hh = 0; hh < HQ; hh++) rope1(qptr + hh * HD, cosv, sinv);
                rope1(kptr, cosv, sinv);
                float* Kl = Kc.data() + (size_t)l * MAXP * HD;
                float* Vl = Vc.data() + (size_t)l * MAXP * HD;
                std::memcpy(Kl + (size_t)p * HD, kptr, HD * sizeof(float));
                std::memcpy(Vl + (size_t)p * HD, vptr, HD * sizeof(float));
            }
            // causal attention for every (token, head)
            {
                AttnBatchJob aj;
                aj.im = this; aj.l = l; aj.p0 = p0; aj.B = B;
                aj.qkv = bqkv.data(); aj.qkvStride = QKV;
                aj.out = battn.data(); aj.outStride = HQ * HD;
                aj.sc = bScratch.data();
                aj.next.store(0, std::memory_order_relaxed);
                if (nthreads <= 1 || B * HQ < 2) attnBatchJobFn(&aj);
                else pool.run(&Impl::attnBatchJobFn, &aj);
            }
            // head gate + quantize attn
            for (int t = 0; t < B; t++) {
                const float* at = ba.data() + (size_t)t * D;
                float* att = battn.data() + (size_t)t * HQ * HD;
                for (int hh = 0; hh < HQ; hh++) {
                    float s = 0.f;
                    const float* ag = w.agw + hh * GD;
                    for (int k = 0; k < GD; k++) s += ag[k] * at[k];
                    float gate = 2.f / (1.f + fastExpScalar(-s));
                    float* oh = att + hh * HD;
                    for (int d = 0; d < HD; d++) oh[d] *= gate;
                }
                int8_t* qh = bqattn.data() + (size_t)t * (HQ * HD);
                if (useSplit) bSattn[t] = quantizeVecSplit(att, HQ * HD, qh, bqattn_lo.data() + (size_t)t * (HQ * HD), HQ * HD);
                else bSattn[t] = quantizeVec(att, HQ * HD, qh, HQ * HD);
            }
            // xNext = x + wo * attn; m = rmsnorm(xNext, ln2); quantize m
            job.begin();
            job.add(w.wo, bqattn.data(), loAttn, HQ * HD, bSattn.data(), bxNext.data(), D, B);
            runBatch(job);
            for (int t = 0; t < B; t++) {
                float* xn = bxNext.data() + (size_t)t * D;
                const float* xt = bx.data() + (size_t)t * D;
                for (int i = 0; i < D; i++) xn[i] += xt[i];
                float* mt = bm.data() + (size_t)t * D;
                rmsnorm(xn, w.ln2, mt, D);
                int8_t* qh = bqm.data() + (size_t)t * D;
                if (useSplit) bSm[t] = quantizeVecSplit(mt, D, qh, bqm_lo.data() + (size_t)t * D, D);
                else bSm[t] = quantizeVec(mt, D, qh, D);
            }
            // router logits + top-2 routing per token
            job.begin();
            job.add(w.router, bqm.data(), loM, D, bSm.data(), brl.data(), E, B);
            runBatch(job);
            for (int t = 0; t < B; t++) {
                float* rlt = brl.data() + (size_t)t * E;
                int t1 = 0, t2 = 1;
                float bv1 = -1e30f, bv2 = -1e30f, mx = -1e30f;
                for (int e = 0; e < E; e++) {
                    float r = rlt[e] + w.rb[e];
                    if (r > mx) mx = r;
                    float biased = r + w.rbi[e];
                    if (biased > bv1) { bv2 = bv1; t2 = t1; bv1 = biased; t1 = e; }
                    else if (biased > bv2) { bv2 = biased; t2 = e; }
                }
                float sumr = 0.f, pr[E];
                for (int e = 0; e < E; e++) { pr[e] = fastExpScalar(rlt[e] + w.rb[e] - mx); sumr += pr[e]; }
                float g1 = pr[t1] / sumr, g2 = pr[t2] / sumr;
                float gs = g1 + g2;
                if (gs < 1e-20f) gs = 1e-20f;
                bE1[t] = t1; bE2[t] = t2; bG1[t] = g1 / gs; bG2[t] = g2 / gs;
            }
            // shared gate/up (batched) + routed expert gate/up (per token)
            job.begin();
            job.add(w.s13, bqm.data(), loM, D, bSm.data(), bs13.data(), 2 * SH, B);
            {
                const size_t layerBase = (size_t)l * layerExpertStride;
                for (int t = 0; t < B; t++) {
                    const int8_t* base1 = expPtr + layerBase + (size_t)bE1[t] * EXP_BYTES;
                    const int8_t* base2 = expPtr + layerBase + (size_t)bE2[t] * EXP_BYTES;
                    const int8_t* xq = bqm.data() + (size_t)t * D;
                    const int8_t* xlo = useSplit ? bqm_lo.data() + (size_t)t * D : nullptr;
                    job.addRaw(base1, D, D, 12, (const float*)(base1 + 1328 * D), xq, xlo, D, &bSm[t],
                               be13a.data() + (size_t)t * 2 * FFN, 0, 2 * FFN, 1);
                    job.addRaw(base2, D, D, 12, (const float*)(base2 + 1328 * D), xq, xlo, D, &bSm[t],
                               be13b.data() + (size_t)t * 2 * FFN, 0, 2 * FFN, 1);
                }
            }
            runBatch(job);
            // activations + quantize
            for (int t = 0; t < B; t++) {
                float* sh = bs13.data() + (size_t)t * 2 * SH;
                float* sha = bshAct.data() + (size_t)t * SH;
                siluMul(sh, sh + SH, sha, SH);
                int8_t* qsh = bqsh.data() + (size_t)t * SH;
                if (useSplit) bSsh[t] = quantizeVecSplit(sha, SH, qsh, bqsh_lo.data() + (size_t)t * SH, SH);
                else bSsh[t] = quantizeVec(sha, SH, qsh, SH);
                float* ea = be13a.data() + (size_t)t * 2 * FFN;
                float* acta = bactA.data() + (size_t)t * FFN;
                siluMul(ea, ea + FFN, acta, FFN);
                int8_t* qa2 = bqa2a.data() + (size_t)t * FFNP;
                if (useSplit) bSa2a[t] = quantizeVecSplit(acta, FFN, qa2, bqa2a_lo.data() + (size_t)t * FFNP, FFNP);
                else bSa2a[t] = quantizeVec(acta, FFN, qa2, FFNP);
                float* eb = be13b.data() + (size_t)t * 2 * FFN;
                float* actb = bactB.data() + (size_t)t * FFN;
                siluMul(eb, eb + FFN, actb, FFN);
                int8_t* qb2 = bqa2b.data() + (size_t)t * FFNP;
                if (useSplit) bSa2b[t] = quantizeVecSplit(actb, FFN, qb2, bqa2b_lo.data() + (size_t)t * FFNP, FFNP);
                else bSa2b[t] = quantizeVec(actb, FFN, qb2, FFNP);
            }
            // shared down (batched) + routed expert down (per token)
            job.begin();
            job.add(w.s2, bqsh.data(), loSh, SH, bSsh.data(), bshOut.data(), D, B);
            {
                const size_t layerBase = (size_t)l * layerExpertStride;
                for (int t = 0; t < B; t++) {
                    const int8_t* base1 = expPtr + layerBase + (size_t)bE1[t] * EXP_BYTES;
                    const int8_t* base2 = expPtr + layerBase + (size_t)bE2[t] * EXP_BYTES;
                    const int8_t* w2e1 = base1 + 1328 * D + 1328 * 4;
                    const int8_t* w2e2 = base2 + 1328 * D + 1328 * 4;
                    job.addRaw(w2e1, FFN, FFN, (FFN + 15) / 16, (const float*)(w2e1 + D * FFN),
                               bqa2a.data() + (size_t)t * FFNP,
                               useSplit ? bqa2a_lo.data() + (size_t)t * FFNP : nullptr, FFNP, &bSa2a[t],
                               be2a.data() + (size_t)t * D, 0, D, 1);
                    job.addRaw(w2e2, FFN, FFN, (FFN + 15) / 16, (const float*)(w2e2 + D * FFN),
                               bqa2b.data() + (size_t)t * FFNP,
                               useSplit ? bqa2b_lo.data() + (size_t)t * FFNP : nullptr, FFNP, &bSa2b[t],
                               be2b.data() + (size_t)t * D, 0, D, 1);
                }
            }
            runBatch(job);
            // x = xNext + shared + g1*e1 + g2*e2
            for (int t = 0; t < B; t++) {
                const float* xn = bxNext.data() + (size_t)t * D;
                const float* sh = bshOut.data() + (size_t)t * D;
                const float* e1 = be2a.data() + (size_t)t * D;
                const float* e2 = be2b.data() + (size_t)t * D;
                float* xt = bx.data() + (size_t)t * D;
                const float g1 = bG1[t], g2 = bG2[t];
#if AURORA_NEON
                for (int i = 0; i < D; i += 4) {
                    float32x4_t v = vld1q_f32(xn + i);
                    v = vaddq_f32(v, vld1q_f32(sh + i));
                    v = vfmaq_n_f32(v, vld1q_f32(e1 + i), g1);
                    v = vfmaq_n_f32(v, vld1q_f32(e2 + i), g2);
                    vst1q_f32(xt + i, v);
                }
#else
                for (int i = 0; i < D; i++) xt[i] = xn[i] + sh[i] + g1 * e1[i] + g2 * e2[i];
#endif
            }
        }
        pos = p0 + B;
        if (needLogits) {
            const float* xl = bx.data() + (size_t)(B - 1) * D;
            rmsnorm(xl, finalNorm, hp.data(), D);
            const float shp = useSplit ? quantizeVecSplit(hp.data(), D, qhp.data(), qhp_lo.data(), D)
                                       : quantizeVec(hp.data(), D, qhp.data(), D);
            job.begin();
            job.add(lmHead, qhp.data(), useSplit ? qhp_lo.data() : nullptr, D, &shp,
                    owner->logits.data(), VOC, 1);
            runBatch(job);
            softcapVector(owner->logits.data(), VOC);
        }
    }

    void penalizeLogits() {
        const float pen = repeatPenalty;
        float* lg = owner->logits.data();
        for (int i = 0; i < VOC; i++) {
            if (repCount[i] > 0) lg[i] = lg[i] > 0.f ? lg[i] / pen : lg[i] * pen;
        }
    }

    // top-k / top-p / temperature sampling from owner->logits
    int sampleImpl(float temp, int topK, float topP, uint32_t& rng) {
        float* lg = owner->logits.data();
        if (temp <= 0.01f) {
            int best = 0;
            float bv = lg[0];
            for (int i = 1; i < VOC; i++) if (lg[i] > bv) { bv = lg[i]; best = i; }
            return best;
        }
        const int k = std::max(1, std::min(topK, VOC));
        if ((int)topIds.size() < k) {
            topIds.resize(k);
            topVals.resize(k);
            topProbs.resize(k);
        }
        int* ids = topIds.data();
        float* vals = topVals.data();
        int cnt = 0;
        for (int i = 0; i < VOC; i++) {
            if (i == PAD) continue;
            float v = lg[i];
            if (cnt < k) {
                ids[cnt] = i; vals[cnt] = v; cnt++;
                int j = cnt - 1;
                while (j > 0 && vals[j] > vals[j - 1]) {
                    std::swap(vals[j], vals[j - 1]);
                    std::swap(ids[j], ids[j - 1]);
                    j--;
                }
            } else if (v > vals[k - 1]) {
                ids[k - 1] = i; vals[k - 1] = v;
                int j = k - 1;
                while (j > 0 && vals[j] > vals[j - 1]) {
                    std::swap(vals[j], vals[j - 1]);
                    std::swap(ids[j], ids[j - 1]);
                    j--;
                }
            }
        }
        double* p = topProbs.data();
        double mx = -1e30;
        const double invT = 1.0 / temp;
        for (int i = 0; i < cnt; i++) {
            p[i] = (double)vals[i] * invT;
            if (p[i] > mx) mx = p[i];
        }
        double sum = 0;
        for (int i = 0; i < cnt; i++) { p[i] = std::exp(p[i] - mx); sum += p[i]; }
        int keep = cnt;
        if (topP < 0.999f && cnt > 1) {
            double cum = 0, target = (double)topP * sum;
            keep = 0;
            while (keep < cnt && cum < target) { cum += p[keep]; keep++; }
            if (keep < 1) keep = 1;
        }
        double keepSum = 0;
        for (int i = 0; i < keep; i++) keepSum += p[i];
        rng = rng * 1664525u + 1013904223u;
        double r = (double)(rng >> 8) / (double)(1 << 24) * keepSum;
        double acc = 0;
        for (int i = 0; i < keep; i++) { acc += p[i]; if (r <= acc) return ids[i]; }
        return ids[keep - 1];
    }

    void stepImpl(int tid) {
        int p = pos;
        uint64_t _tp = prof ? nowNs() : 0;
        const float* cosv = cosT.data() + p * 32;
        const float* sinv = sinT.data() + p * 32;
        const int eSize = EXP_BYTES;
        const size_t layerExpertStride = (size_t)E * eSize;
        const float* emb = tokEmb + (size_t)tid * D;
        for (int i = 0; i < D; i++) { x[i] = emb[i]; x0[i] = emb[i]; }

        MatVecJob job;
        for (int l = 0; l < L; l++) {
            const LayerW& w = lw[l];
            // x = lam0*x + lam1*x0
            {
                float l0 = w.lam[0], l1 = w.lam[1];
#if AURORA_NEON
                for (int i = 0; i < D; i += 4) {
                    float32x4_t xv = vld1q_f32(x.data() + i);
                    float32x4_t x0v = vld1q_f32(x0.data() + i);
                    vst1q_f32(x.data() + i, vfmaq_n_f32(vmulq_n_f32(xv, l0), x0v, l1));
                }
#else
                for (int i = 0; i < D; i++) x[i] = l0 * x[i] + l1 * x0[i];
#endif
            }
            // a = rmsnorm(x, ln1)
            rmsnorm(x.data(), w.ln1, a.data(), D);
            float sa;
            const int8_t* saLo = nullptr;
            if (useSplit) { sa = quantizeVecSplit(a.data(), D, qa.data(), qa_lo.data(), (D + 15) & ~15); saLo = qa_lo.data(); }
            else sa = quantizeVec(a.data(), D, qa.data(), (D + 15) & ~15);

            // q,k,v = qkv * a
            job.nseg = 0; job.total = 0;
            job.add(w.qkv, qa.data(), saLo, sa, qkv.data());
            runMatVec(job);
            if (prof) { pt[0] += nowNs() - _tp; _tp = nowNs(); }

            float* qptr = qkv.data();
            float* kptr = qkv.data() + HQ * HD;
            float* vptr = kptr + HD;

            // v mixing with layer-0 v
            if (l == 0) {
                for (int d = 0; d < HD; d++) v1[d] = vptr[d];
            } else {
                float cv0 = w.vl[0], cv1 = w.vl[1];
#if AURORA_NEON
                for (int i = 0; i < HD; i += 4) {
                    float32x4_t vv = vld1q_f32(vptr + i);
                    float32x4_t v1v = vld1q_f32(v1.data() + i);
                    vst1q_f32(vptr + i, vfmaq_n_f32(vmulq_n_f32(vv, cv0), v1v, cv1));
                }
#else
                for (int d = 0; d < HD; d++) vptr[d] = cv0 * vptr[d] + cv1 * v1[d];
#endif
            }

            qkNorm(qptr, w.qn, HQ);
            qkNorm(kptr, w.kn, 1);
            for (int hh = 0; hh < HQ; hh++) rope1(qptr + hh * HD, cosv, sinv);
            rope1(kptr, cosv, sinv);

            float* Kl = Kc.data() + (size_t)l * MAXP * HD;
            float* Vl = Vc.data() + (size_t)l * MAXP * HD;
            float* Krow = Kl + (size_t)p * HD;
            float* Vrow = Vl + (size_t)p * HD;
            std::memcpy(Krow, kptr, HD * sizeof(float));
            std::memcpy(Vrow, vptr, HD * sizeof(float));

            // attention
            // Small KV lengths cost less than a thread-pool barrier, so run them inline.
            if (p < 48 || nthreads <= 1) {
                alignas(64) float sc[MAXP];
                for (int hh = 0; hh < HQ; hh++) attnHead(this, l, hh, p, qptr, attn.data(), sc);
            } else {
                AttnJob aj;
                aj.im = this; aj.l = l; aj.p = p; aj.q = qptr; aj.out = attn.data();
                aj.next.store(0, std::memory_order_relaxed);
                pool.run(&Impl::attnJobFn, &aj);
            }
            // gate
            for (int hh = 0; hh < HQ; hh++) {
                float s = 0.f;
                const float* ag = w.agw + hh * GD;
                for (int k = 0; k < GD; k++) s += ag[k] * a[k];
                float gate = 2.f / (1.f + fastExpScalar(-s));
                float* oh = attn.data() + hh * HD;
#if AURORA_NEON
                float32x4_t vg = vdupq_n_f32(gate);
                for (int d = 0; d < HD; d += 4) vst1q_f32(oh + d, vmulq_f32(vld1q_f32(oh + d), vg));
#else
                for (int d = 0; d < HD; d++) oh[d] *= gate;
#endif
            }
            // xNext = x + wo * attn
            float sattn;
            const int8_t* sattnLo = nullptr;
            if (useSplit) { sattn = quantizeVecSplit(attn.data(), HQ * HD, qattn.data(), qattn_lo.data(), HQ * HD); sattnLo = qattn_lo.data(); }
            else sattn = quantizeVec(attn.data(), HQ * HD, qattn.data(), HQ * HD);
            job.nseg = 0; job.total = 0;
            job.add(w.wo, qattn.data(), sattnLo, sattn, xNext.data());
            runMatVec(job);
            if (prof) { pt[1] += nowNs() - _tp; _tp = nowNs(); }
            {
                const float* xa = x.data();
                const float* xw = xNext.data();
                for (int i = 0; i < D; i++) xNext[i] = xa[i] + xw[i];
            }
            // m = rmsnorm(xNext, ln2)
            rmsnorm(xNext.data(), w.ln2, ma.data(), D);
            float sm;
            const int8_t* smLo = nullptr;
            if (useSplit) { sm = quantizeVecSplit(ma.data(), D, qm.data(), qm_lo.data(), (D + 15) & ~15); smLo = qm_lo.data(); }
            else sm = quantizeVec(ma.data(), D, qm.data(), (D + 15) & ~15);

            // router
            {
                job.nseg = 0; job.total = 0;
                job.add(w.router, qm.data(), smLo, sm, rl.data());
                runMatVec(job);
                if (prof) { pt[2] += nowNs() - _tp; _tp = nowNs(); }
                // + router_b
                for (int e = 0; e < E; e++) rl[e] += w.rb[e];
            }
            int t1 = 0, t2 = 1;
            float bv1 = -1e30f, bv2 = -1e30f;
            float mx = -1e30f;
            for (int e = 0; e < E; e++) {
                float r = rl[e];
                if (r > mx) mx = r;
                float biased = r + w.rbi[e];
                if (biased > bv1) { bv2 = bv1; t2 = t1; bv1 = biased; t1 = e; }
                else if (biased > bv2) { bv2 = biased; t2 = e; }
            }
            float sumr = 0.f;
            float pr[E];
            for (int e = 0; e < E; e++) { pr[e] = fastExpScalar(rl[e] - mx); sumr += pr[e]; }
            float g1 = pr[t1] / sumr, g2 = pr[t2] / sumr;
            float gs = g1 + g2;
            if (gs < 1e-20f) gs = 1e-20f;
            g1 /= gs; g2 /= gs;

            // expert weights for this layer
            size_t layerBase = (size_t)l * layerExpertStride;
            const int8_t* base1 = expPtr + layerBase + (size_t)t1 * eSize;
            const int8_t* base2 = expPtr + layerBase + (size_t)t2 * eSize;
            const float* s13e1 = (const float*)(base1 + 1328 * D);
            const float* s13e2 = (const float*)(base2 + 1328 * D);
            const int8_t* w2e1 = base1 + 1328 * D + 1328 * 4;
            const int8_t* w2e2 = base2 + 1328 * D + 1328 * 4;
            const float* s2e1 = (const float*)(w2e1 + D * FFN);
            const float* s2e2 = (const float*)(w2e2 + D * FFN);

            // shared gate/up + expert gate/up
            job.nseg = 0; job.total = 0;
            job.add(w.s13, qm.data(), smLo, sm, s13out.data());
            job.addRaw(base1, D, D, 12, s13e1, qm.data(), smLo, sm, e13a.data(), 2 * FFN, 1);
            job.addRaw(base2, D, D, 12, s13e2, qm.data(), smLo, sm, e13b.data(), 2 * FFN, 1);
            runMatVec(job);
            if (prof) { pt[3] += nowNs() - _tp; _tp = nowNs(); }

            // activations
            siluMul(s13out.data(), s13out.data() + SH, shAct.data(), SH);
            siluMul(e13a.data(), e13a.data() + FFN, actA.data(), FFN);
            siluMul(e13b.data(), e13b.data() + FFN, actB.data(), FFN);
            float ssh;
            const int8_t* sshLo = nullptr;
            if (useSplit) { ssh = quantizeVecSplit(shAct.data(), SH, qsh.data(), qsh_lo.data(), SH); sshLo = qsh_lo.data(); }
            else ssh = quantizeVec(shAct.data(), SH, qsh.data(), SH);
            float sa2a, sa2b;
            const int8_t* sa2aLo = nullptr;
            const int8_t* sa2bLo = nullptr;
            if (useSplit) {
                sa2a = quantizeVecSplit(actA.data(), FFN, qa2a.data(), qa2a_lo.data(), (FFN + 15) & ~15);
                sa2aLo = qa2a_lo.data();
                sa2b = quantizeVecSplit(actB.data(), FFN, qa2b.data(), qa2b_lo.data(), (FFN + 15) & ~15);
                sa2bLo = qa2b_lo.data();
            } else {
                sa2a = quantizeVec(actA.data(), FFN, qa2a.data(), (FFN + 15) & ~15);
                sa2b = quantizeVec(actB.data(), FFN, qa2b.data(), (FFN + 15) & ~15);
            }

            // shared down + expert down
            job.nseg = 0; job.total = 0;
            job.add(w.s2, qsh.data(), sshLo, ssh, shOut.data());
            job.addRaw(w2e1, FFN, FFN, (FFN + 15) / 16, s2e1, qa2a.data(), sa2aLo, sa2a, e2a.data(), D, 1);
            job.addRaw(w2e2, FFN, FFN, (FFN + 15) / 16, s2e2, qa2b.data(), sa2bLo, sa2b, e2b.data(), D, 1);
            runMatVec(job);
            if (prof) { pt[4] += nowNs() - _tp; _tp = nowNs(); }

            // x = xNext + shared + g1*e1 + g2*e2
            {
                const float* xn = xNext.data();
                const float* sh = shOut.data();
                const float* e1 = e2a.data();
                const float* e2 = e2b.data();
#if AURORA_NEON
                for (int i = 0; i < D; i += 4) {
                    float32x4_t v = vld1q_f32(xn + i);
                    v = vaddq_f32(v, vld1q_f32(sh + i));
                    v = vfmaq_n_f32(v, vld1q_f32(e1 + i), g1);
                    v = vfmaq_n_f32(v, vld1q_f32(e2 + i), g2);
                    vst1q_f32(x.data() + i, v);
                }
#else
                for (int i = 0; i < D; i++) x[i] = xn[i] + sh[i] + g1 * e1[i] + g2 * e2[i];
#endif
            }
        }
        if (prof) { pt[5] += nowNs() - _tp; _tp = nowNs(); }
        pos = p + 1;

        // final norm + lm head
        rmsnorm(x.data(), finalNorm, hp.data(), D);
        float shp;
        const int8_t* shpLo = nullptr;
        if (useSplit) { shp = quantizeVecSplit(hp.data(), D, qhp.data(), qhp_lo.data(), (D + 15) & ~15); shpLo = qhp_lo.data(); }
        else shp = quantizeVec(hp.data(), D, qhp.data(), (D + 15) & ~15);
        job.nseg = 0; job.total = 0;
        job.add(lmHead, qhp.data(), shpLo, shp, owner->logits.data());
        runMatVec(job);
        if (prof) { pt[6] += nowNs() - _tp; _tp = nowNs(); }
        softcapVector(owner->logits.data(), VOC);
    }
};

// ---------------------------------------------------------------------------
// Engine public API
// ---------------------------------------------------------------------------

Engine::Engine() : impl(new Impl()) {}
Engine::~Engine() = default;

bool Engine::load(const std::string& densePath, const std::string& expPath, const std::string& auxPath) {
    loaded = false;
    err.clear();
    g_hasDotprod = false;
#if defined(__aarch64__) && defined(__linux__)
    {
        unsigned long hw = getauxval(AT_HWCAP);
        // HWCAP_ASIMDDP: int8 dot product instructions
        g_hasDotprod = (hw & (1UL << 20)) != 0;
    }
#endif
    impl->owner = this;
    if (!impl->build(densePath, expPath, auxPath)) return false;
    loaded = true;
    return true;
}

void Engine::reset() { if (impl) impl->reset(); }

int Engine::step(int tid) {
    if (!loaded) return -1;
    if (impl->pos >= MAXP - 1) return -2;
    if (tid < 0 || tid >= VOC) return -3;
    impl->stepImpl(tid);
    return 0;
}

int Engine::sample(float temp, int topK, uint32_t& rng) {
    if (!impl) return 0;
    return impl->sampleImpl(temp, topK, impl->topPVal, rng);
}

std::vector<int> Engine::generate(const std::vector<int>& promptIds, int maxNew, float temp, int topK, bool& stopped) {
    if (!loaded) { stopped = true; return {}; }
    pinCurrentThread(0, impl->nthreads);
    boostCurrentThread();
    impl->reset();
    stopped = false;
    const int limit = MAXP - 1;
    if (maxNew <= 0 || maxNew > limit) maxNew = limit;
    std::vector<int> out;
    out.reserve(std::min(maxNew, 512));
    uint64_t t0 = Impl::nowNs();
    size_t n = promptIds.size();
    if (n > (size_t)limit) { n = (size_t)limit; stopped = true; }
    // Short prompts use the normal prefill thread count; prompts over 128 tokens
    // use the long-prompt prefill thread count.
    impl->prefillActive = (n > (size_t)LONG_PREFILL_TOKENS) ? impl->longPrefillThreads : impl->prefillThreads;
    impl->prefillPool.ensure(impl->prefillActive);
    for (size_t off = 0; off < n && !stopped; ) {
        if (impl->shouldStop()) { stopped = true; break; }
        int b = (int)std::min<size_t>((size_t)impl->prefillBatch, n - off);
        impl->prefillChunk(promptIds.data() + off, b, off + b == n);
        off += b;
    }
    uint64_t t1 = Impl::nowNs();
    uint32_t rng = impl->rng;
    int gen = 0;
    impl->usePenalty = impl->repeatPenalty > 1.001f;
    if (impl->usePenalty) {
        impl->repCount.assign(VOC, 0);
        for (size_t i = 0; i < n; i++) {
            int id = promptIds[i];
            if (id >= 0 && id < VOC) impl->repCount[id]++;
        }
    }
    while (!stopped && gen < maxNew && impl->pos < limit) {
        if (impl->shouldStop()) { stopped = true; break; }
        if (impl->usePenalty) impl->penalizeLogits();
        int nid = impl->sampleImpl(temp, topK, impl->topPVal, rng);
        if (nid == EOS1 || nid == EOS0) break;
        gen++;
        out.push_back(nid);
        if (impl->usePenalty && nid >= 0 && nid < VOC) impl->repCount[nid]++;
        if (impl->tokenCb) impl->tokenCb(impl->tokenCtx, nid);
        if (gen >= maxNew || impl->pos >= limit) break;
        if (impl->shouldStop()) { stopped = true; break; }
        int r = step(nid);
        if (r != 0) { stopped = true; break; }
    }
    uint64_t t2 = Impl::nowNs();
    if (impl->prof) {
        double n = gen > 1 ? (double)gen : 1.0;
        printf("PROFILE per-token ms: qkv=%.3f attn+wo=%.3f router=%.3f gateup=%.3f down=%.3f combine=%.3f lm=%.3f total=%.3f\n",
               impl->pt[0] / 1e6 / n, impl->pt[1] / 1e6 / n, impl->pt[2] / 1e6 / n,
               impl->pt[3] / 1e6 / n, impl->pt[4] / 1e6 / n, impl->pt[5] / 1e6 / n,
               impl->pt[6] / 1e6 / n,
               (impl->pt[0] + impl->pt[1] + impl->pt[2] + impl->pt[3] + impl->pt[4] + impl->pt[5] + impl->pt[6]) / 1e6 / n);
        for (int i = 0; i < 8; i++) impl->pt[i] = 0;
    }
    impl->rng = rng;
    impl->lastPrefillNs = t1 - t0;
    impl->lastDecodeNs = t2 - t1;
    impl->lastPromptTokens = (int)n;
    impl->lastGenTokens = (int)out.size();
    return out;
}
void Engine::lastTimings(uint64_t& prefillNs, uint64_t& decodeNs, int& promptTokens, int& genTokens) const {
    prefillNs = impl ? impl->lastPrefillNs : 0;
    decodeNs = impl ? impl->lastDecodeNs : 0;
    promptTokens = impl ? impl->lastPromptTokens : 0;
    genTokens = impl ? impl->lastGenTokens : 0;
}

void Engine::setStopped(bool v) { if (impl) impl->stopFlag.store(v, std::memory_order_relaxed); }
void Engine::setStopCallback(bool (*cb)(void*), void* ctx) {
    if (impl) { impl->stopCb = cb; impl->stopCtx = ctx; }
}
void Engine::setTokenCallback(TokenCallback cb, void* ctx) {
    if (impl) { impl->tokenCb = cb; impl->tokenCtx = ctx; }
}
void Engine::setTopP(float topP) {
    if (!impl) return;
    if (topP <= 0.f || topP > 1.f) topP = 1.f;
    impl->topPVal = topP;
}
void Engine::setRepeatPenalty(float repeatPenalty) {
    if (!impl) return;
    if (repeatPenalty < 1.f) repeatPenalty = 1.f;
    if (repeatPenalty > 4.f) repeatPenalty = 4.f;
    impl->repeatPenalty = repeatPenalty;
}
static int clampThreads(int n) {
    unsigned hc = std::thread::hardware_concurrency();
    if (hc == 0) hc = 1;
    if (n < 1) n = 1;
    if (n > (int)hc) n = (int)hc;
    if (n > 16) n = 16;
    return n;
}
void Engine::setDecodeThreads(int n) {
    if (!impl) return;
    n = clampThreads(n);
    if (n == impl->nthreads) return;
    impl->nthreads = n;
    impl->pool.init(n);
}
void Engine::setPrefillThreads(int n) {
    if (!impl) return;
    n = clampThreads(n);
    impl->prefillThreads = n;
    if (impl->prefillActive == n) return;
    impl->prefillActive = n;
    impl->prefillPool.init(n);
}
void Engine::setLongPrefillThreads(int n) {
    if (!impl) return;
    impl->longPrefillThreads = clampThreads(n);
}
void Engine::setThreads(int n) {
    setPrefillThreads(n);
    setDecodeThreads(n);
}
int Engine::prefillThreadCount() const { return impl ? impl->prefillThreads : 1; }
int Engine::decodeThreadCount() const { return impl ? impl->nthreads : 1; }
int Engine::longPrefillThreadCount() const { return impl ? impl->longPrefillThreads : 4; }
void Engine::setPrefillBatch(int b) {
    if (!impl) return;
    if (b < 1) b = 1;
    if (b > Impl::PBMAX) b = Impl::PBMAX;
    impl->prefillBatch = b;
}
int Engine::prefillBatchSize() const { return impl ? impl->prefillBatch : 1; }
bool Engine::isStopped() const { return impl && impl->shouldStop(); }
int Engine::threadCount() const { return impl ? impl->nthreads : 1; }
int Engine::contextPos() const { return impl ? impl->pos : 0; }

float rmsnorm_inplace(std::vector<float>& x, const float* w, int n, float eps) {
    double s = 0;
    for (int i = 0; i < n; i++) s += (double)x[i] * x[i];
    float inv = 1.f / std::sqrt((float)(s / n) + eps);
    for (int i = 0; i < n; i++) x[i] = x[i] * inv * w[i];
    return inv;
}

} // namespace aurora
