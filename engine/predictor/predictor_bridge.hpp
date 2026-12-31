// Shallow Infra W4 — GPU router-probability ring + CPU expert-prediction
// sidecar bridge.
//
// Data path (hot path is non-blocking):
//   W3 GPU router produces per-layer softmax probs in device memory.
//   W5 calls submitAsync(token_idx, layer, probs_dev, n_experts, dtype), which
//   enqueues an async D2H copy into a fixed host ring slot on the copy stream
//   and returns immediately (no host sync, no per-token stall).
//   The sidecar consumer thread polls completed slots, decodes the probs, runs
//   a pluggable predictor (built-in top-k argmax, mock function, or a file /
//   pipe JSONL replay source) and publishes per-layer candidate expert sets
//   into a double-buffered prediction slot set.  W5 reads the latest set at
//   token boundaries via latestLayer()/latestPredictions().
//
// When no prediction is available the bridge simply returns an empty map; it
// never blocks inference.  Sources:
//   * MockPredictionSource  — scripted in-memory maps (tests / CPU sidecar);
//   * FilePredictionSource — JSONL {"step":k,"layer":l,"top":[...]} or simple
//     text "<layer>:<e1>,<e2>", streamed from a regular file (append-tail),
//     a FIFO or a pipe path (POSIX non-blocking fd);
//   * IProbabilityPredictor — custom function over latest probs.
//
// The prediction map type is deliberately a local std::map<int, vector<uint16_t>>
// identical in layout to si::ExpertPredictionMap in qwen4.hpp (W5 may alias it
// when integrating; this header does not include the W5-owned qwen4.hpp).
#pragma once

#include "gpu/gpu.hpp"
#include "session/kv_page_store.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace si {

using ExpertPredictionMap = std::map<int, std::vector<uint16_t>>;

struct PredictorConfig {
    int ring_slots = 256;          // fixed SPSC ring capacity
    int max_experts = 0;           // spec.moe.n_experts (required, > 0)
    int predict_k = 8;             // top-k candidates per layer for argmax
    int consumer_poll_us = 1000;   // sidecar sleep between iterations
    // W9 admission: drop published candidates whose router probability is below
    // this threshold (0.0 = disabled, legacy top-k publication).  Filtering is
    // applied in the consumer thread before publish, so the A-line latestLayer
    // read path and the async/non-blocking contract are unchanged.  Env:
    // SI_W5_PREDICT_MIN_PROB.
    double min_confidence = 0.0;
};

// ---------------------------------------------------------------------------
// Sources / predictors
// ---------------------------------------------------------------------------
class IPredictionSource {
public:
    virtual ~IPredictionSource() = default;
    // Non-blocking: pop one complete prediction record.  Returns false when
    // no record is currently available.  step is the source's step counter
    // (0 when unknown).
    virtual bool poll(ExpertPredictionMap & out, uint64_t & step) = 0;
    virtual bool eof() const = 0;
    virtual const char * kind() const = 0;
};

class IProbabilityPredictor {
public:
    virtual ~IProbabilityPredictor() = default;
    // latest[layer] = f32 probs (length n_experts) from the newest ring slots.
    virtual void predict(const std::map<int, std::vector<float>> & latest,
                         uint64_t token_idx, ExpertPredictionMap & out) = 0;
    // D async/v1 predictor provenance (e.g. "TopKArgmaxPredictor",
    // "MlpSidecarPredictor").  Default keeps external/test mocks compiling.
    virtual const char * kind() const { return "unknown"; }
    // Parameter count for the async/v1 predictor block (0 when unknown).
    virtual uint64_t parameterCount() const { return 0; }
};

// Deterministic top-k argmax over the newest probs per layer.
class TopKArgmaxPredictor : public IProbabilityPredictor {
public:
    explicit TopKArgmaxPredictor(int k) : k_(k > 0 ? k : 1) {}
    void predict(const std::map<int, std::vector<float>> & latest,
                 uint64_t token_idx, ExpertPredictionMap & out) override;
    const char * kind() const override { return "TopKArgmaxPredictor"; }
    uint64_t parameterCount() const override { return 0; }

private:
    int k_;
};

// Scripted in-memory source for tests / mock sidecar.
class MockPredictionSource : public IPredictionSource {
public:
    void enqueue(ExpertPredictionMap prediction, uint64_t step = 0);
    bool poll(ExpertPredictionMap & out, uint64_t & step) override;
    bool eof() const override;
    void markEof();
    const char * kind() const override { return "mock"; }

private:
    mutable std::mutex mtx_;
    std::deque<std::pair<uint64_t, ExpertPredictionMap>> queue_;
    bool eof_ = false;
};

// File / FIFO / pipe source.  See parseLine() for the accepted formats.
class FilePredictionSource : public IPredictionSource {
public:
    explicit FilePredictionSource(const std::string & path);
    ~FilePredictionSource() override;

    bool poll(ExpertPredictionMap & out, uint64_t & step) override;
    bool eof() const override;
    const char * kind() const override { return "file"; }

    // Parse one JSONL or text line into a single-layer prediction map.
    // Returns false for blank / unparseable lines.
    static bool parseLine(const std::string & line, ExpertPredictionMap & out,
                          uint64_t & step);

private:
    int fd_ = -1;
    std::string path_;
    std::string line_buf_;
    bool eof_ = false;
    bool is_fifo_ = false;
    uint64_t last_step_ = 0;
    std::deque<std::pair<uint64_t, ExpertPredictionMap>> queue_;

    bool readAvailable();
};

// ---------------------------------------------------------------------------
// Double-buffered published predictions (consumer writes inactive buffer,
// atomically swaps the active index; W5 reads a mutex-protected snapshot).
// ---------------------------------------------------------------------------
class PredictionSlots {
public:
    void publish(const ExpertPredictionMap & prediction);
    ExpertPredictionMap snapshot() const;
    bool getLayer(int layer, std::vector<uint16_t> & out) const;
    uint64_t version() const { return version_.load(std::memory_order_acquire); }

private:
    std::array<ExpertPredictionMap, 2> buffers_;
    std::atomic<int> active_{0};
    std::atomic<uint64_t> version_{0};
    mutable std::mutex mtx_;
};

// ---------------------------------------------------------------------------
// Bridge
// ---------------------------------------------------------------------------
class PredictorBridge {
public:
    // gpu == nullptr -> mock host-memory backend (CPU tests).
    PredictorBridge(PredictorConfig cfg, GpuHandle * gpu = nullptr);
    PredictorBridge(PredictorConfig cfg, std::shared_ptr<ICopyBackend> shared_backend);
    ~PredictorBridge();

    PredictorBridge(const PredictorBridge &) = delete;
    PredictorBridge & operator=(const PredictorBridge &) = delete;

    const PredictorConfig & config() const { return cfg_; }
    ICopyBackend & backend() { return *be_; }

    void setSource(std::unique_ptr<IPredictionSource> source);
    void setProbabilityPredictor(std::unique_ptr<IProbabilityPredictor> predictor);
    // D async/v1 predictor provenance (set at configuration time, read at stats).
    const char * probabilityPredictorKind() const;
    uint64_t probabilityPredictorParams() const;

    // Producer: async D2H probs -> ring.  dtype 0=f32, 1=f16.  Returns the
    // ring sequence id (0 on rejection / failure).
    uint64_t submitAsync(uint64_t token_idx, int layer, const void * probs_dev,
                          int n_experts, int dtype = 0);
    // Test / host producer: copy f32 probs directly into a ready slot.
    uint64_t submitHostProbs(uint64_t token_idx, int layer, const float * probs,
                             int n_experts);

    // Consumer lifecycle.  runOnce() is the deterministic single-iteration
    // entry point used by CPU tests; start() runs it on a sidecar thread.
    void start();
    void stop();
    bool running() const { return running_.load(std::memory_order_acquire); }
    void runOnce();

    // Published predictions (double buffer).
    PredictionSlots & slots() { return slots_; }
    const PredictionSlots & slots() const { return slots_; }
    ExpertPredictionMap latestPredictions() const { return slots_.snapshot(); }
    bool latestLayer(int layer, std::vector<uint16_t> & out) const {
        return slots_.getLayer(layer, out);
    }

    // Feedback: compare actual top-k experts for a layer against the latest
    // published prediction and accumulate hit counters.
    void noteActualExperts(int layer, const std::vector<uint16_t> & actual);
    // Feedback against a specific forecast snapshot.  The W4 MoE path captures
    // the forecast before submitting the current token's probabilities, avoiding
    // a race with the asynchronous sidecar publishing current-token probs.
    void evaluateActualExperts(int layer, const std::vector<uint16_t> & actual,
                               const std::vector<uint16_t> * forecast);

    struct Stats {
        uint64_t submitted = 0;
        uint64_t consumed = 0;
        uint64_t dropped = 0;
        uint64_t published = 0;
        uint64_t source_records = 0;
        uint64_t hits = 0;
        uint64_t compared = 0;
        uint64_t confidence_filtered = 0; // candidates dropped by min_confidence
        uint64_t latency_sum_us = 0;
        uint64_t latency_max_us = 0;
        uint64_t last_dwell_us = 0;
        int ring_capacity = 0;
        int ring_occupancy = 0;
        bool thread_running = false;
    };
    Stats stats() const;
    void resetStats();

    int ringCapacity() const { return cfg_.ring_slots; }
    int ringOccupancy() const;

private:
    struct RingSlot {
        uint64_t seq = 0;
        uint64_t token_idx = 0;
        int32_t layer = -1;
        int32_t n_experts = 0;
        int32_t dtype = 0;
        int32_t reserved = 0;
        uint64_t event = 0;
        uint64_t submit_ns = 0;
        // Publication state (SPSC).  0 = free / reusable; 1 = claimed by the
        // producer while d2hAsync() is being enqueued (NOT published, the
        // consumer must not read event/payload); 2 = Ready.  The producer
        // release-stores 2 only AFTER d2hAsync() has enqueued the D2H memcpy
        // and recorded its completion event on the copy stream; the consumer
        // acquire-loads 2 before touching event/payload and polls the event
        // non-blockingly.  See PredictorBridge::submitAsync/processReadySlots.
        std::atomic<uint32_t> state{0};
    };

    PredictorConfig cfg_;
    std::shared_ptr<ICopyBackend> be_;

    std::vector<uint8_t> ring_storage_;
    size_t slot_bytes_ = 0;
    RingSlot * ring_ = nullptr;
    std::atomic<uint64_t> head_{0};
    std::atomic<uint64_t> tail_{0};

    std::unique_ptr<IPredictionSource> source_;
    std::unique_ptr<IProbabilityPredictor> prob_predictor_;
    PredictionSlots slots_;

    std::mutex latest_mtx_;
    std::map<int, std::vector<float>> latest_probs_;

    std::thread thread_;
    std::atomic<bool> running_{false};
    std::atomic<bool> stop_requested_{false};

    mutable std::mutex stats_mtx_;
    Stats stats_;

    void consumerLoop();
    void processReadySlots();
    void pollSource();
    void publishMap(const ExpertPredictionMap & m, uint64_t token_idx);
    RingSlot * slotAt(uint64_t index);
    static uint64_t nowNs();
};

} // namespace si
