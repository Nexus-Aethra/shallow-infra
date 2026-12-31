// W4 PredictorBridge CPU tests (mock backend): host/async/f16 probs ring,
// deterministic top-k predictor, mock + file/FIFO sources, double-buffered
// slots, ring overflow drop policy, hit feedback and sidecar thread lifecycle.
#include "../predictor/predictor_bridge.hpp"

#include "w4_test_util.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

using namespace si;

namespace {

PredictorConfig makeCfg(int ring = 32, int k = 3) {
    PredictorConfig c;
    c.ring_slots = ring;
    c.max_experts = 12;
    c.predict_k = k;
    c.consumer_poll_us = 1000;
    return c;
}

std::vector<float> probsWithPeak(int peak, float peak_v = 0.9f) {
    std::vector<float> p(12, 0.01f);
    p[peak] = peak_v;
    return p;
}

// Gates D2H completion events: eventReady() reports false until the test
// releases the gate (or eventSync() drains it).  Counts teardown sync calls so
// the destructor drain path (W7 issue c) is observable.
class GateCopyBackend final : public ICopyBackend {
public:
    explicit GateCopyBackend(std::shared_ptr<ICopyBackend> inner)
        : inner_(std::move(inner)) {}

    void releaseAll() {
        std::lock_guard<std::mutex> lk(mtx_);
        gated_.clear();
    }
    uint64_t syncCount() const { return sync_count_; }
    uint64_t copySyncCount() const { return copy_sync_count_; }
    uint64_t releaseCount() const { return release_count_; }
    uint64_t readyPolls() const { return ready_polls_; }

    const char * name() const override { return "gate"; }
    void * alloc(size_t n) override { return inner_->alloc(n); }
    void * allocZero(size_t n) override { return inner_->allocZero(n); }
    void free_buf(void * p, size_t n) override { inner_->free_buf(p, n); }
    uint64_t h2dAsync(void * d, const void * s, size_t n) override {
        return inner_->h2dAsync(d, s, n);
    }
    uint64_t d2hAsync(void * d, const void * s, size_t n) override {
        const uint64_t e = inner_->d2hAsync(d, s, n);
        if (e) {
            std::lock_guard<std::mutex> lk(mtx_);
            gated_.insert(e);
        }
        return e;
    }
    uint64_t d2dAsync(void * d, const void * s, size_t n) override {
        return inner_->d2dAsync(d, s, n);
    }
    bool eventReady(uint64_t e) override {
        ++ready_polls_;
        std::lock_guard<std::mutex> lk(mtx_);
        if (gated_.count(e)) return false;
        return inner_->eventReady(e);
    }
    bool eventSync(uint64_t e) override {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            gated_.erase(e);
        }
        ++sync_count_;
        return inner_->eventSync(e);
    }
    void eventRelease(uint64_t e) override {
        ++release_count_;
        std::lock_guard<std::mutex> lk(mtx_);
        gated_.erase(e);
        inner_->eventRelease(e);
    }
    bool eventWaitCompute(uint64_t e) override { return inner_->eventWaitCompute(e); }
    bool eventWaitCopy(uint64_t e) override { return inner_->eventWaitCopy(e); }
    bool copySync() override { ++copy_sync_count_; return inner_->copySync(); }
    bool computeSync() override { return inner_->computeSync(); }
    uint64_t computeMarker() override { return inner_->computeMarker(); }
    void * computeStream() override { return inner_->computeStream(); }
    void * copyStream() override { return inner_->copyStream(); }
    uint64_t bytesLive() const override { return inner_->bytesLive(); }
    uint64_t h2dBytes() const override { return inner_->h2dBytes(); }
    uint64_t d2hBytes() const override { return inner_->d2hBytes(); }
    uint64_t copyOps() const override { return inner_->copyOps(); }

private:
    std::shared_ptr<ICopyBackend> inner_;
    std::mutex mtx_;
    std::set<uint64_t> gated_;
    std::atomic<uint64_t> sync_count_{0};
    std::atomic<uint64_t> copy_sync_count_{0};
    std::atomic<uint64_t> release_count_{0};
    std::atomic<uint64_t> ready_polls_{0};
};

void test_topk_host_probs() {
    PredictorBridge br(makeCfg(), nullptr);
    br.setProbabilityPredictor(std::make_unique<TopKArgmaxPredictor>(3));

    auto p0 = probsWithPeak(7);
    auto p2 = probsWithPeak(3);
    W4_CHECK(br.submitHostProbs(100, 0, p0.data(), 12) != 0);
    W4_CHECK(br.submitHostProbs(101, 2, p2.data(), 12) != 0);
    W4_CHECK_EQ(br.stats().submitted, 2u);

    br.runOnce();
    std::vector<uint16_t> top;
    W4_CHECK(br.latestLayer(0, top));
    W4_CHECK_EQ(top.size(), size_t(3));
    W4_CHECK_EQ(top[0], uint16_t(7));
    W4_CHECK(br.latestLayer(2, top));
    W4_CHECK_EQ(top[0], uint16_t(3));
    W4_CHECK_EQ(br.stats().consumed, 2u);
    W4_CHECK(br.stats().published >= 1u);
    W4_CHECK_EQ(br.ringOccupancy(), 0);

    // Deterministic tie-break: all equal -> lowest expert ids first.
    PredictorBridge br2(makeCfg(), nullptr);
    br2.setProbabilityPredictor(std::make_unique<TopKArgmaxPredictor>(3));
    std::vector<float> flat(12, 0.5f);
    br2.submitHostProbs(1, 5, flat.data(), 12);
    br2.runOnce();
    W4_CHECK(br2.latestLayer(5, top));
    W4_CHECK_EQ(top.size(), size_t(3));
    W4_CHECK(top[0] == 0 && top[1] == 1 && top[2] == 2);
}

// W9 admission: min_confidence trims low-probability candidates before
// publication while preserving rank order and the async/non-blocking path.
void test_min_confidence_filter() {
    PredictorConfig cfg = makeCfg(32, 3);
    cfg.min_confidence = 0.5;
    PredictorBridge br(cfg, nullptr);
    br.setProbabilityPredictor(std::make_unique<TopKArgmaxPredictor>(3));

    auto p = probsWithPeak(7, 0.9f); // top-3: 7(0.9), 0(0.01), 1(0.01)
    W4_CHECK(br.submitHostProbs(1, 0, p.data(), 12) != 0);
    br.runOnce();

    std::vector<uint16_t> top;
    W4_CHECK(br.latestLayer(0, top));
    W4_CHECK_EQ(top.size(), size_t(1));
    W4_CHECK_EQ(top[0], uint16_t(7));
    W4_CHECK_EQ(br.stats().confidence_filtered, uint64_t(2));

    // Default (threshold 0) keeps the full top-k.
    PredictorBridge br2(makeCfg(32, 3), nullptr);
    br2.setProbabilityPredictor(std::make_unique<TopKArgmaxPredictor>(3));
    br2.submitHostProbs(1, 0, p.data(), 12);
    br2.runOnce();
    W4_CHECK(br2.latestLayer(0, top));
    W4_CHECK_EQ(top.size(), size_t(3));
    W4_CHECK_EQ(br2.stats().confidence_filtered, uint64_t(0));
}

void test_async_and_f16() {
    std::shared_ptr<ICopyBackend> be = make_mock_copy_backend();
    PredictorBridge br(makeCfg(), be);
    br.setProbabilityPredictor(std::make_unique<TopKArgmaxPredictor>(2));

    // Async f32 D2H path from a mock device buffer.
    std::vector<float> host = probsWithPeak(9);
    void * dev = be->alloc(host.size() * sizeof(float));
    const uint64_t up = be->h2dAsync(dev, host.data(), host.size() * sizeof(float));
    W4_CHECK(be->eventSync(up));
    W4_CHECK(br.submitAsync(7, 1, dev, 12, 0) != 0);
    br.runOnce();
    std::vector<uint16_t> top;
    W4_CHECK(br.latestLayer(1, top));
    W4_CHECK_EQ(top[0], uint16_t(9));
    be->free_buf(dev, host.size() * sizeof(float));

    // f16 path: 1.0f == 0x3C00, peak at expert 4.
    std::vector<uint16_t> half(12, 0x0000);
    half[4] = 0x3C00;
    void * hdev = be->alloc(half.size() * sizeof(uint16_t));
    const uint64_t up2 = be->h2dAsync(hdev, half.data(), half.size() * sizeof(uint16_t));
    W4_CHECK(be->eventSync(up2));
    W4_CHECK(br.submitAsync(8, 3, hdev, 12, 1) != 0);
    br.runOnce();
    W4_CHECK(br.latestLayer(3, top));
    W4_CHECK_EQ(top[0], uint16_t(4));
    be->free_buf(hdev, half.size() * sizeof(uint16_t));
}

void test_mock_source_and_slots() {
    PredictorBridge br(makeCfg(), nullptr);
    auto src = std::make_unique<MockPredictionSource>();
    src->enqueue(ExpertPredictionMap{{1, {2, 3}}, {4, {5}}}, 11);
    br.setSource(std::move(src));
    br.runOnce();

    std::vector<uint16_t> top;
    W4_CHECK(br.latestLayer(1, top));
    W4_CHECK(top.size() == 2 && top[0] == 2 && top[1] == 3);
    W4_CHECK(br.latestLayer(4, top));
    W4_CHECK(top.size() == 1 && top[0] == 5);
    W4_CHECK_EQ(br.stats().source_records, 1u);
    W4_CHECK_EQ(br.stats().published, 1u);

    // Feedback hit statistics against the published prediction {2,3} for
    // layer 1 (must run before the second publish below overwrites it).
    br.noteActualExperts(1, {2, 9, 3});
    const auto st = br.stats();
    W4_CHECK_EQ(st.hits, 2u); // 2 and 3 predicted
    W4_CHECK_EQ(st.compared, 3u);

    // Double-buffer version increments and snapshot isolation.
    const uint64_t v1 = br.slots().version();
    ExpertPredictionMap m2{{1, {9, 8, 7}}};
    br.slots().publish(m2);
    W4_CHECK(br.slots().version() == v1 + 1);
    W4_CHECK(br.slots().snapshot().at(1).size() == 3);
}

void test_file_source_parsing_and_stream() {
    ExpertPredictionMap m;
    uint64_t step = 0;
    W4_CHECK(FilePredictionSource::parseLine(
        R"({"step":42,"layer":7,"top":[3,1,2]})", m, step));
    W4_CHECK_EQ(step, 42u);
    W4_CHECK(m.at(7) == (std::vector<uint16_t>{3, 1, 2}));

    m.clear();
    W4_CHECK(FilePredictionSource::parseLine("2:9,4,1", m, step));
    W4_CHECK_EQ(step, 0u);
    W4_CHECK(m.at(2) == (std::vector<uint16_t>{9, 4, 1}));

    m.clear();
    W4_CHECK(!FilePredictionSource::parseLine("", m, step));
    W4_CHECK(!FilePredictionSource::parseLine("# comment", m, step));
    W4_CHECK(!FilePredictionSource::parseLine("not-a-line", m, step));

    // Regular file with JSONL + text lines, then append-tail.
    char tmpl[] = "/tmp/w4_pred_XXXXXX";
    const int fd = mkstemp(tmpl);
    W4_CHECK(fd >= 0);
    close(fd);
    {
        std::ofstream f(tmpl, std::ios::trunc);
        f << R"({"step":1,"layer":0,"top":[1,2]})" << "\n";
        f << "3:5,6\n";
    }
    {
        FilePredictionSource src(tmpl);
        ExpertPredictionMap got;
        uint64_t stp = 0;
        W4_CHECK(src.poll(got, stp));
        W4_CHECK(got.at(0) == (std::vector<uint16_t>{1, 2}));
        W4_CHECK(src.poll(got, stp));
        W4_CHECK(got.at(3) == (std::vector<uint16_t>{5, 6}));
        W4_CHECK(!src.poll(got, stp));

        // Append after EOF: regular files are tail-followed.
        {
            std::ofstream f(tmpl, std::ios::app);
            f << R"({"step":2,"layer":9,"top":[0,11]})" << "\n";
        }
        W4_CHECK(src.poll(got, stp));
        W4_CHECK(got.at(9) == (std::vector<uint16_t>{0, 11}));
    }
    std::remove(tmpl);
}

void test_fifo_source() {
    const std::string path = "/tmp/w4_pred_fifo_" + std::to_string(getpid());
    W4_CHECK(mkfifo(path.c_str(), 0600) == 0);
    std::atomic<bool> writer_done{false};
    std::thread writer([&] {
        int fd = ::open(path.c_str(), O_WRONLY);
        if (fd < 0) return;
        const char * l1 = "1:10,11\n";
        const char * l2 = R"({"step":5,"layer":2,"top":[7,8]})" "\n";
        ssize_t w1 = ::write(fd, l1, std::strlen(l1));
        (void)w1;
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        ssize_t w2 = ::write(fd, l2, std::strlen(l2));
        (void)w2;
        ::close(fd);
        writer_done.store(true);
    });

    FilePredictionSource src(path);
    ExpertPredictionMap got;
    uint64_t step = 0;
    bool first = false, second = false;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (std::chrono::steady_clock::now() < deadline && !(first && second)) {
        if (src.poll(got, step)) {
            if (got.count(1) && got.at(1) == (std::vector<uint16_t>{10, 11})) first = true;
            if (got.count(2) && got.at(2) == (std::vector<uint16_t>{7, 8})) second = true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    W4_CHECK(first);
    W4_CHECK(second);
    writer.join();
    W4_CHECK(writer_done.load());
    std::remove(path.c_str());
}

void test_ring_overflow_and_thread() {
    PredictorBridge br(makeCfg(4, 2), nullptr);
    std::vector<float> p = probsWithPeak(1);
    for (int i = 0; i < 10; ++i) br.submitHostProbs(i, 0, p.data(), 12);
    const auto st = br.stats();
    W4_CHECK_EQ(st.submitted, 4u);
    W4_CHECK(st.dropped >= 6u);
    br.runOnce();
    W4_CHECK_EQ(br.ringOccupancy(), 0);

    // Sidecar thread lifecycle with a scripted source.
    PredictorBridge br2(makeCfg(16, 2), nullptr);
    auto src = std::make_unique<MockPredictionSource>();
    src->enqueue(ExpertPredictionMap{{0, {1, 2}}}, 1);
    br2.setSource(std::move(src));
    br2.start();
    W4_CHECK(br2.running());
    std::this_thread::sleep_for(std::chrono::milliseconds(60));
    br2.stop();
    W4_CHECK(!br2.running());
    W4_CHECK(br2.stats().source_records >= 1u);

    // Empty bridge never blocks.
    PredictorBridge br3(makeCfg(), nullptr);
    br3.runOnce();
    W4_CHECK(br3.latestPredictions().empty());
}

// W7 issue (b): while the D2H event is not ready the consumer must not reap
// the slot (no torn payload read); once released it drains exactly once.
void test_async_event_gate_orders_consumption() {
    auto gate = std::make_shared<GateCopyBackend>(make_mock_copy_backend());
    PredictorConfig cfg = makeCfg(32, 3);
    cfg.consumer_poll_us = 2000;
    PredictorBridge br(cfg, gate);
    br.setProbabilityPredictor(std::make_unique<TopKArgmaxPredictor>(3));
    br.start();

    std::vector<float> host = probsWithPeak(5);
    void * dev = gate->alloc(host.size() * sizeof(float));
    const uint64_t up = gate->h2dAsync(dev, host.data(), host.size() * sizeof(float));
    W4_CHECK(gate->eventSync(up));
    W4_CHECK(br.submitAsync(11, 0, dev, 12, 0) != 0);

    // Gate held: sidecar polls (ready_polls grows) but must not consume.
    for (int i = 0; i < 20; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    W4_CHECK(gate->readyPolls() > 0);
    W4_CHECK_EQ(br.stats().submitted, 1u);
    W4_CHECK_EQ(br.stats().consumed, 0u);
    W4_CHECK_EQ(gate->releaseCount(), 0u);

    gate->releaseAll();
    for (int i = 0; i < 100 && br.stats().consumed == 0; ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    W4_CHECK_EQ(br.stats().consumed, 1u);
    W4_CHECK_EQ(gate->releaseCount(), 1u);

    std::vector<uint16_t> top;
    W4_CHECK(br.latestLayer(0, top));
    W4_CHECK_EQ(top.size(), size_t(3));
    W4_CHECK_EQ(top[0], uint16_t(5));

    br.stop();
    gate->free_buf(dev, host.size() * sizeof(float));
}

// W7 issue (c): destroying a bridge with a still-pending D2H event must wait
// on the event and drain the copy stream before releasing the ring.
void test_destructor_drains_pending_d2h() {
    auto gate = std::make_shared<GateCopyBackend>(make_mock_copy_backend());
    PredictorConfig cfg = makeCfg(32, 3);
    cfg.consumer_poll_us = 2000;
    std::vector<float> host = probsWithPeak(2);
    void * dev = nullptr;
    {
        PredictorBridge br(cfg, gate);
        br.start();
        dev = gate->alloc(host.size() * sizeof(float));
        const uint64_t up = gate->h2dAsync(dev, host.data(), host.size() * sizeof(float));
        W4_CHECK(gate->eventSync(up));
        const uint64_t sync_before_submit = gate->syncCount(); // H2D setup sync
        W4_CHECK(br.submitAsync(12, 0, dev, 12, 0) != 0);
        for (int i = 0; i < 20; ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        W4_CHECK_EQ(br.stats().consumed, 0u);
        // ~PredictorBridge runs stop() + per-event eventSync/release + copySync.
        W4_CHECK_EQ(gate->syncCount(), sync_before_submit); // no sync before dtor
    }
    // Source buffer is released only after the bridge (and its pending D2H)
    // is fully drained, matching the async-copy lifetime contract.
    gate->free_buf(dev, host.size() * sizeof(float));
    W4_CHECK_EQ(gate->syncCount(), 2u); // one H2D setup + one pending D2H drain
    W4_CHECK_EQ(gate->releaseCount(), 1u);
    W4_CHECK(gate->copySyncCount() >= 1u);
}

} // namespace

int main(int argc, char ** argv) {
    (void)argc;
    (void)argv;
    test_topk_host_probs();
    test_min_confidence_filter();
    test_async_and_f16();
    test_async_event_gate_orders_consumption();
    test_destructor_drains_pending_d2h();
    test_mock_source_and_slots();
    test_file_source_parsing_and_stream();
    test_fifo_source();
    test_ring_overflow_and_thread();
    return w4test::finish("test_predictor_bridge");
}
