#ifndef AURORA_ENGINE_H
#define AURORA_ENGINE_H

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace aurora {

// Config (Aurora2.5-400M)
constexpr int D = 192;
constexpr int L = 16;
constexpr int HQ = 4;
constexpr int HKV = 1;
constexpr int HD = 64;
constexpr int E = 64;
constexpr int FFN = 664;
constexpr int SH = 256;
constexpr int VOC = 16384;
constexpr int GD = 12;
constexpr int MAXP = 2048;
constexpr int BOS = 0, EOS1 = 1, EOS0 = 0, PAD = 2;

struct Engine {
    // Kept public for compatibility with the host test/benchmark harness.
    std::vector<float> dense;   // original float32 dense weights
    std::vector<float> aux;     // router bias tables (kept for compatibility)
    std::vector<float> logits;  // last produced logits (softcapped)

    bool loaded = false;
    std::string err;

    Engine();
    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    bool load(const std::string& densePath, const std::string& expPath, const std::string& auxPath);
    void reset();
    // Feed one token at current pos and produce logits. Returns 0 on ok.
    int step(int tid);
    // Sample from current logits.
    int sample(float temp, int topK, uint32_t& rng);
    // Reset, prefill prompt and decode up to maxNew tokens (maxNew <= 0: until EOS / context full).
    std::vector<int> generate(const std::vector<int>& promptIds, int maxNew, float temp, int topK, bool& stopped);

    // Optional: request early stop from another thread (e.g. JNI cancel).
    void setStopped(bool v);
    // Optional polled stop callback (called between tokens on the generate thread).
    void setStopCallback(bool (*cb)(void*), void* ctx);
    // Optional streaming callback: invoked on the generate thread once per generated token.
    typedef void (*TokenCallback)(void* ctx, int tokenId);
    void setTokenCallback(TokenCallback cb, void* ctx);
    // Sampling controls used by generate() (defaults: topP = 1.0, repeatPenalty = 1.0).
    void setTopP(float topP);
    void setRepeatPenalty(float repeatPenalty);
    // Runtime tuning knobs (do not change output values, only speed).
    void setThreads(int n);          // sets prefill and decode threads to the same value
    void setPrefillThreads(int n);   // CPU threads used for prompt prefill (128 tokens or less)
    void setDecodeThreads(int n);    // CPU threads used for answer decode
    void setLongPrefillThreads(int n); // CPU threads used for prefill over 128 tokens
    int prefillThreadCount() const;
    int decodeThreadCount() const;
    int longPrefillThreadCount() const;
    static constexpr int LONG_PREFILL_TOKENS = 128;
    void setPrefillBatch(int b);
    int prefillBatchSize() const;
    bool isStopped() const;
    int threadCount() const;         // decode thread count (kept for compatibility)
    // Tokens currently held in the KV cache and the usable context limit (MAXP - 1).
    int contextPos() const;
    static constexpr int CONTEXT_LIMIT = MAXP - 1;
    // Timings of the last generate() call (nanoseconds and token counts).
    void lastTimings(uint64_t& prefillNs, uint64_t& decodeNs, int& promptTokens, int& genTokens) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

// helpers (exposed for tests)
float rmsnorm_inplace(std::vector<float>& x, const float* w, int n, float eps=1e-6f);

} // namespace aurora

#endif
