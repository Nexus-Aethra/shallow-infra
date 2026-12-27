// W4 PredictorBridge core: SPSC probs ring, async D2H submission, sidecar
// consumer loop, double-buffered prediction slots and stats.  File/mock
// sources live in predictor_sources.cpp.
#include "predictor_bridge.hpp"

#include "quant.hpp"

#include <algorithm>
#include <cstring>
#include <set>
#include <stdexcept>

namespace si {

// ---------------------------------------------------------------------------
// PredictionSlots (double buffer)
// ---------------------------------------------------------------------------
void PredictionSlots::publish(const ExpertPredictionMap & prediction) {
    std::lock_guard<std::mutex> lk(mtx_);
    const int w = 1 - active_.load(std::memory_order_relaxed);
    buffers_[static_cast<size_t>(w)] = prediction;
    active_.store(w, std::memory_order_release);
    version_.fetch_add(1, std::memory_order_release);
}

ExpertPredictionMap PredictionSlots::snapshot() const {
    std::lock_guard<std::mutex> lk(mtx_);
    return buffers_[static_cast<size_t>(active_.load(std::memory_order_acquire))];
}

bool PredictionSlots::getLayer(int layer, std::vector<uint16_t> & out) const {
    std::lock_guard<std::mutex> lk(mtx_);
    const auto & buf = buffers_[static_cast<size_t>(active_.load(std::memory_order_acquire))];
    auto it = buf.find(layer);
    if (it == buf.end()) return false;
    out = it->second;
    return true;
}

// ---------------------------------------------------------------------------
// TopKArgmaxPredictor
// ---------------------------------------------------------------------------
void TopKArgmaxPredictor::predict(const std::map<int, std::vector<float>> & latest,
                                  uint64_t /*token_idx*/, ExpertPredictionMap & out) {
    for (const auto & kv : latest) {
        const std::vector<float> & probs = kv.second;
        if (probs.empty()) continue;
        std::vector<int> idx(probs.size());
        for (size_t i = 0; i < idx.size(); ++i) idx[i] = static_cast<int>(i);
        const int k = std::min(k_, static_cast<int>(probs.size()));
        std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                          [&](int a, int b) {
                              if (probs[a] != probs[b]) return probs[a] > probs[b];
                              return a < b; // deterministic tie-break
                          });
        std::vector<uint16_t> top;
        top.reserve(k);
        for (int i = 0; i < k; ++i) top.push_back(static_cast<uint16_t>(idx[i]));
        out[kv.first] = std::move(top);
    }
}

// ---------------------------------------------------------------------------
// Bridge construction
// ---------------------------------------------------------------------------
PredictorBridge::PredictorBridge(PredictorConfig cfg, GpuHandle * gpu)
    : cfg_(std::move(cfg)), be_(make_default_copy_backend(gpu)) {
    if (cfg_.ring_slots <= 0 || cfg_.max_experts <= 0 || cfg_.predict_k <= 0)
        throw std::invalid_argument("PredictorBridge: ring_slots/max_experts/predict_k must be > 0");
    slot_bytes_ = (sizeof(RingSlot) +
                   static_cast<size_t>(cfg_.max_experts) * sizeof(float) + 63u) &
                  ~size_t(63u);
    ring_storage_.assign(static_cast<size_t>(cfg_.ring_slots) * slot_bytes_, 0);
    ring_ = reinterpret_cast<RingSlot *>(ring_storage_.data());
    for (int i = 0; i < cfg_.ring_slots; ++i)
        new (slotAt(i)) RingSlot();
    std::lock_guard<std::mutex> lk(stats_mtx_);
    stats_.ring_capacity = cfg_.ring_slots;
}

PredictorBridge::PredictorBridge(PredictorConfig cfg,
                                 std::shared_ptr<ICopyBackend> shared_backend)
    : cfg_(std::move(cfg)), be_(std::move(shared_backend)) {
    if (!be_) throw std::invalid_argument("PredictorBridge: null shared backend");
    if (cfg_.ring_slots <= 0 || cfg_.max_experts <= 0 || cfg_.predict_k <= 0)
        throw std::invalid_argument("PredictorBridge: invalid config");
    slot_bytes_ = (sizeof(RingSlot) +
                   static_cast<size_t>(cfg_.max_experts) * sizeof(float) + 63u) &
                  ~size_t(63u);
    ring_storage_.assign(static_cast<size_t>(cfg_.ring_slots) * slot_bytes_, 0);
    ring_ = reinterpret_cast<RingSlot *>(ring_storage_.data());
    for (int i = 0; i < cfg_.ring_slots; ++i)
        new (slotAt(i)) RingSlot();
    std::lock_guard<std::mutex> lk(stats_mtx_);
    stats_.ring_capacity = cfg_.ring_slots;
}

PredictorBridge::~PredictorBridge() {
    stop();
    for (int i = 0; i < cfg_.ring_slots; ++i) {
        RingSlot * s = slotAt(i);
        if (s->event) be_->eventRelease(s->event);
        s->~RingSlot();
    }
}

PredictorBridge::RingSlot * PredictorBridge::slotAt(uint64_t index) {
    return reinterpret_cast<RingSlot *>(
        ring_storage_.data() + (index % static_cast<uint64_t>(cfg_.ring_slots)) * slot_bytes_);
}

uint64_t PredictorBridge::nowNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

void PredictorBridge::setSource(std::unique_ptr<IPredictionSource> source) {
    source_ = std::move(source);
}
void PredictorBridge::setProbabilityPredictor(std::unique_ptr<IProbabilityPredictor> predictor) {
    prob_predictor_ = std::move(predictor);
}

// ---------------------------------------------------------------------------
// Producer
// ---------------------------------------------------------------------------
uint64_t PredictorBridge::submitAsync(uint64_t token_idx, int layer,
                                      const void * probs_dev, int n_experts, int dtype) {
    if (!probs_dev || n_experts <= 0 || n_experts > cfg_.max_experts ||
        (dtype != 0 && dtype != 1))
        return 0;
    const uint64_t h = head_.load(std::memory_order_relaxed);
    const uint64_t t = tail_.load(std::memory_order_acquire);
    if (h - t >= static_cast<uint64_t>(cfg_.ring_slots)) {
        std::lock_guard<std::mutex> lk(stats_mtx_);
        ++stats_.dropped;
        return 0; // ring full: drop newest, never block inference
    }
    RingSlot * s = slotAt(h);
    if (s->state.load(std::memory_order_acquire) != 0) {
        std::lock_guard<std::mutex> lk(stats_mtx_);
        ++stats_.dropped;
        return 0;
    }
    const size_t elem_bytes = dtype == 1 ? sizeof(uint16_t) : sizeof(float);
    const size_t bytes = static_cast<size_t>(n_experts) * elem_bytes;
    uint8_t * payload = reinterpret_cast<uint8_t *>(s) + sizeof(RingSlot);

    s->seq = h + 1;
    s->token_idx = token_idx;
    s->layer = layer;
    s->n_experts = n_experts;
    s->dtype = dtype;
    s->event = 0;
    s->submit_ns = nowNs();
    s->state.store(1, std::memory_order_release);

    const uint64_t ev = be_->d2hAsync(payload, probs_dev, bytes);
    if (!ev) {
        s->state.store(0, std::memory_order_release);
        std::lock_guard<std::mutex> lk(stats_mtx_);
        ++stats_.dropped;
        return 0;
    }
    s->event = ev;
    head_.store(h + 1, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(stats_mtx_);
        ++stats_.submitted;
    }
    return s->seq;
}

uint64_t PredictorBridge::submitHostProbs(uint64_t token_idx, int layer,
                                          const float * probs, int n_experts) {
    if (!probs || n_experts <= 0 || n_experts > cfg_.max_experts) return 0;
    const uint64_t h = head_.load(std::memory_order_relaxed);
    const uint64_t t = tail_.load(std::memory_order_acquire);
    if (h - t >= static_cast<uint64_t>(cfg_.ring_slots)) {
        std::lock_guard<std::mutex> lk(stats_mtx_);
        ++stats_.dropped;
        return 0;
    }
    RingSlot * s = slotAt(h);
    if (s->state.load(std::memory_order_acquire) != 0) return 0;
    uint8_t * payload = reinterpret_cast<uint8_t *>(s) + sizeof(RingSlot);
    std::memcpy(payload, probs, static_cast<size_t>(n_experts) * sizeof(float));
    s->seq = h + 1;
    s->token_idx = token_idx;
    s->layer = layer;
    s->n_experts = n_experts;
    s->dtype = 0;
    s->event = 0;
    s->submit_ns = nowNs();
    s->state.store(2, std::memory_order_release);
    head_.store(h + 1, std::memory_order_release);
    std::lock_guard<std::mutex> lk(stats_mtx_);
    ++stats_.submitted;
    return s->seq;
}

// ---------------------------------------------------------------------------
// Consumer
// ---------------------------------------------------------------------------
void PredictorBridge::publishMap(const ExpertPredictionMap & m, uint64_t /*token_idx*/) {
    if (m.empty()) return;
    slots_.publish(m);
    std::lock_guard<std::mutex> lk(stats_mtx_);
    ++stats_.published;
}

void PredictorBridge::processReadySlots() {
    uint64_t t = tail_.load(std::memory_order_acquire);
    const uint64_t h = head_.load(std::memory_order_acquire);
    while (t < h) {
        RingSlot * s = slotAt(t);
        uint32_t st = s->state.load(std::memory_order_acquire);
        if (st == 1) {
            if (s->event && !be_->eventReady(s->event)) break; // in order
            if (s->event) {
                be_->eventRelease(s->event);
                s->event = 0;
            }
            s->state.store(2, std::memory_order_release);
            st = 2;
        }
        if (st != 2) break;

        std::vector<float> probs(s->n_experts);
        const uint8_t * payload = reinterpret_cast<const uint8_t *>(s) + sizeof(RingSlot);
        if (s->dtype == 1) {
            const auto * hp = reinterpret_cast<const uint16_t *>(payload);
            for (int i = 0; i < s->n_experts; ++i) probs[i] = fp16_to_f32(hp[i]);
        } else {
            std::memcpy(probs.data(), payload,
                        static_cast<size_t>(s->n_experts) * sizeof(float));
        }

        {
            std::lock_guard<std::mutex> lk(latest_mtx_);
            latest_probs_[s->layer] = std::move(probs);
        }
        if (prob_predictor_) {
            std::map<int, std::vector<float>> snap;
            {
                std::lock_guard<std::mutex> lk(latest_mtx_);
                snap = latest_probs_;
            }
            ExpertPredictionMap out;
            prob_predictor_->predict(snap, s->token_idx, out);
            if (!out.empty()) publishMap(out, s->token_idx);
        }

        const uint64_t dwell_us = (nowNs() - s->submit_ns) / 1000;
        {
            std::lock_guard<std::mutex> lk(stats_mtx_);
            ++stats_.consumed;
            stats_.last_dwell_us = dwell_us;
            stats_.latency_sum_us += dwell_us;
            stats_.latency_max_us = std::max(stats_.latency_max_us, dwell_us);
        }

        s->state.store(0, std::memory_order_release);
        ++t;
        tail_.store(t, std::memory_order_release);
    }
}

void PredictorBridge::pollSource() {
    if (!source_) return;
    ExpertPredictionMap m;
    uint64_t step = 0;
    while (source_->poll(m, step)) {
        {
            std::lock_guard<std::mutex> lk(stats_mtx_);
            ++stats_.source_records;
        }
        publishMap(m, 0);
        m.clear();
    }
}

void PredictorBridge::runOnce() {
    processReadySlots();
    pollSource();
}

void PredictorBridge::consumerLoop() {
    while (!stop_requested_.load(std::memory_order_acquire)) {
        runOnce();
        const int us = cfg_.consumer_poll_us > 0 ? cfg_.consumer_poll_us : 1000;
        std::this_thread::sleep_for(std::chrono::microseconds(us));
    }
    // Final drain so stop() does not lose completed slots.
    runOnce();
}

void PredictorBridge::start() {
    if (running_.exchange(true)) return;
    stop_requested_.store(false);
    thread_ = std::thread(&PredictorBridge::consumerLoop, this);
    std::lock_guard<std::mutex> lk(stats_mtx_);
    stats_.thread_running = true;
}

void PredictorBridge::stop() {
    if (!running_.exchange(false)) {
        if (thread_.joinable()) thread_.join();
        return;
    }
    stop_requested_.store(true);
    if (thread_.joinable()) thread_.join();
    std::lock_guard<std::mutex> lk(stats_mtx_);
    stats_.thread_running = false;
}

// ---------------------------------------------------------------------------
// Feedback / stats
// ---------------------------------------------------------------------------
void PredictorBridge::evaluateActualExperts(
        int layer, const std::vector<uint16_t> & actual,
        const std::vector<uint16_t> * forecast) {
    std::vector<uint16_t> predicted;
    if (forecast == nullptr) {
        if (!slots_.getLayer(layer, predicted)) return;
        forecast = &predicted;
    }
    if (forecast->empty() || actual.empty()) return;

    std::set<uint16_t> pset(forecast->begin(), forecast->end());
    uint64_t inter = 0;
    for (uint16_t e : actual)
        if (pset.count(e)) ++inter;
    std::lock_guard<std::mutex> lk(stats_mtx_);
    stats_.hits += inter;
    stats_.compared += actual.size();
}

void PredictorBridge::noteActualExperts(int layer, const std::vector<uint16_t> & actual) {
    evaluateActualExperts(layer, actual, nullptr);
}

int PredictorBridge::ringOccupancy() const {
    const uint64_t h = head_.load(std::memory_order_acquire);
    const uint64_t t = tail_.load(std::memory_order_acquire);
    return static_cast<int>(h - t);
}

PredictorBridge::Stats PredictorBridge::stats() const {
    std::lock_guard<std::mutex> lk(stats_mtx_);
    Stats s = stats_;
    s.ring_occupancy = ringOccupancy();
    s.thread_running = running_.load(std::memory_order_acquire);
    return s;
}

void PredictorBridge::resetStats() {
    std::lock_guard<std::mutex> lk(stats_mtx_);
    stats_ = Stats{};
    stats_.ring_capacity = cfg_.ring_slots;
}

} // namespace si
